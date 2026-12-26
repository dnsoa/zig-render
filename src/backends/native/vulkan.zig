//! Header-free Native Vulkan 1.1+ 2D Vector, Partial-Tile & Zero-Copy Video Backend (N4).
//!
//! Zero `<vulkan/vulkan.h>`, zero runtime `shaderc`/`glslang` dependencies:
//! - Dynamically loads `vkGetInstanceProcAddr` (`vulkan-1.dll`, `libvulkan.so.1`,
//!   `libvulkan.1.dylib` / `libMoltenVK.dylib`) or uses a host-supplied loader;
//! - Offline-compiled and `SPV_ENV_VULKAN_1_1`-validated SPIR-V bytecode driving
//!   host-visible coherent `GpuVertex` + `std430` `GpuPrim` / `GpuClip` SSBOs,
//!   128B-compliant Push Constants, 8-deep pooled offscreen layers, separable
//!   two-pass Gaussian `BackdropFilter`, and 64px-aligned `vkCmdCopyImage` dirty tiles;
//! - Cross-platform zero-copy hardware video import:
//!   * Linux `DMABUF` (`VK_EXT_external_memory_dma_buf` + `VK_EXT_image_drm_format_modifier`
//!     + `VkSamplerYcbcrConversion`, `dup`-safe FD ownership),
//!   * Android `AHardwareBuffer` (`VK_ANDROID_external_memory_android_hardware_buffer`
//!     + `VkExternalFormatANDROID` + `VkSamplerYcbcrConversion`),
//!   * Windows DXGI NT Handle (`VK_KHR_external_memory_win32` + `VkWin32KeyedMutexAcquireReleaseInfoKHR`),
//!   * CPU `NV12` / `BGRA8` / `RGBA8` planar upload fallback.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../../core/geom.zig");
const ext = @import("../../core/external_texture.zig");
const color_mod = @import("../../core/color.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const n2d = @import("native_2d.zig");

const is_windows = builtin.target.os.tag == .windows;
const is_linux = builtin.target.os.tag == .linux and builtin.target.abi != .android;
const is_android = builtin.target.abi == .android;
const is_apple = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
const vk_cc: std.builtin.CallingConvention = if (is_windows) .winapi else .c;

// ---- Core Vulkan 1.1+ Constants & ABI-Verified Structs ----------------------

pub const VkInstance = *opaque {};
pub const VkPhysicalDevice = *opaque {};
pub const VkDevice = *opaque {};
pub const VkQueue = *opaque {};
pub const VkCommandBuffer = *opaque {};

pub const VK_SUCCESS: i32 = 0;
pub const VK_INCOMPLETE: i32 = 5;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: i32 = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: i32 = -2;
pub const VK_ERROR_DEVICE_LOST: i32 = -4;
pub const VK_SUBOPTIMAL_KHR: i32 = 1000001003;
pub const VK_ERROR_OUT_OF_DATE_KHR: i32 = -1000001004;
pub const VK_ERROR_OUT_OF_POOL_MEMORY: i32 = -1000069000;
pub const VK_TRUE: u32 = 1;
pub const VK_FALSE: u32 = 0;
pub const VK_WHOLE_SIZE: u64 = ~@as(u64, 0);
pub const VK_QUEUE_FAMILY_IGNORED: u32 = ~@as(u32, 0);
pub const VK_QUEUE_FAMILY_EXTERNAL: u32 = ~@as(u32, 1);
pub const VK_QUEUE_FAMILY_FOREIGN_EXT: u32 = ~@as(u32, 2);
pub const VK_SUBPASS_EXTERNAL: u32 = ~@as(u32, 0);

pub const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);

const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: u32 = 0x00000001;
const VK_QUEUE_GRAPHICS_BIT: u32 = 0x00000001;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO: u32 = 37;
const VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO: u32 = 38;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO: u32 = 43;
const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;

const VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1000001000;
const VK_STRUCTURE_TYPE_PRESENT_INFO_KHR: u32 = 1000001001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: u32 = 1000071004;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT: u32 = 1000157000;
const VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR: u32 = 1000077000;
const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT: u32 = 0x00000010;
const VK_SEMAPHORE_IMPORT_TEMPORARY_BIT: u32 = 0x00000001;
const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: u32 = 1000072001;
const VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR: u32 = 1000073000;
const VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: u32 = 1000074000;
const VK_STRUCTURE_TYPE_WIN32_KEYED_MUTEX_ACQUIRE_RELEASE_INFO_KHR: u32 = 1000075000;
const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: u32 = 1000127001;
const VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID: u32 = 1000129001;
const VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID: u32 = 1000129002;
const VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID: u32 = 1000129003;
const VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID: u32 = 1000129005;
const VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO: u32 = 1000156000;
const VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO: u32 = 1000156001;
const VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO: u32 = 1000156002;
const VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO: u32 = 1000156003;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES: u32 = 1000156004;
const VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO: u32 = 1000157001;
const VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2: u32 = 1000146001;
const VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2: u32 = 1000146003;
const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT: u32 = 1000158004;

pub const VK_FORMAT_UNDEFINED: u32 = 0;
pub const VK_FORMAT_R8_UNORM: u32 = 9;
pub const VK_FORMAT_R8G8_UNORM: u32 = 16;
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 64;
pub const VK_FORMAT_R16_UNORM: u32 = 70;
pub const VK_FORMAT_R16G16_UNORM: u32 = 77;
pub const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub const VK_FORMAT_R32_UINT: u32 = 98;
pub const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
pub const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1000156003;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: u32 = 1000156009;

pub const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: u32 = 2;
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
pub const VK_IMAGE_LAYOUT_PREINITIALIZED: u32 = 8;
pub const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: u32 = 1000001002;

const VK_IMAGE_TYPE_2D: u32 = 1;
const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
const VK_IMAGE_TILING_LINEAR: u32 = 1;
const VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: u32 = 1000158000;
const VK_IMAGE_CREATE_DISJOINT_BIT: u32 = 0x00000200;

const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x00000001;
const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x00000002;
const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x00000004;
const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x00000010;

const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x00000001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x00000002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x00000020;
const VK_BUFFER_USAGE_VERTEX_BUFFER_BIT: u32 = 0x00000080;

const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x00000001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x00000002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x00000004;

const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x00000001;
const VK_IMAGE_ASPECT_PLANE_0_BIT: u32 = 0x00000010;
const VK_IMAGE_ASPECT_PLANE_1_BIT: u32 = 0x00000020;
const VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT: u32 = 0x00000080;
const VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT: u32 = 0x00000100;

const VK_SAMPLE_COUNT_1_BIT: u32 = 0x00000001;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

const VK_FILTER_NEAREST: u32 = 0;
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;

const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x00000001;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x00000010;
const VK_SHADER_STAGE_ALL_GRAPHICS: u32 = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
const VK_ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
const VK_ATTACHMENT_STORE_OP_STORE: u32 = 0;
const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;

const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
const VK_POLYGON_MODE_FILL: u32 = 0;
const VK_CULL_MODE_NONE: u32 = 0;
const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;

const VK_BLEND_FACTOR_ZERO: u32 = 0;
const VK_BLEND_FACTOR_ONE: u32 = 1;
const VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: u32 = 3;
const VK_BLEND_FACTOR_DST_COLOR: u32 = 4;
const VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: u32 = 7;
const VK_BLEND_FACTOR_DST_ALPHA: u32 = 8;
const VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: u32 = 9;
const VK_BLEND_OP_ADD: u32 = 0;
const VK_COLOR_COMPONENT_ALL: u32 = 0x0000000F;

const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;

const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x00000002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x00000001;

const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x00000001;
const VK_PIPELINE_STAGE_VERTEX_INPUT_BIT: u32 = 0x00000004;
const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: u32 = 0x00000080;
const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: u32 = 0x00000400;
const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x00001000;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x00002000;
const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x00004000;

const VK_ACCESS_SHADER_READ_BIT: u32 = 0x00000020;
const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: u32 = 0x00000080;
const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: u32 = 0x00000100;
const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x00000800;
const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x00001000;
const VK_ACCESS_HOST_READ_BIT: u32 = 0x00002000;

const VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT: u32 = 0x00000008;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: u32 = 0x00000200;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID: u32 = 0x00000400;

const VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709: u32 = 2;
const VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601: u32 = 3;
const VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020: u32 = 4;
const VK_SAMPLER_YCBCR_RANGE_ITU_FULL: u32 = 0;
const VK_SAMPLER_YCBCR_RANGE_ITU_NARROW: u32 = 1;
const VK_CHROMA_LOCATION_MIDPOINT: u32 = 1;

const MAX_LAYER_STACK: usize = 8;

pub const VkApplicationInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_APPLICATION_INFO, pNext: ?*const anyopaque = null, pApplicationName: ?[*:0]const u8 = null, applicationVersion: u32 = 0, pEngineName: ?[*:0]const u8 = "zig-render", engineVersion: u32 = 1, apiVersion: u32 = VK_API_VERSION_1_1 };

pub const VkInstanceCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, pApplicationInfo: ?*const VkApplicationInfo = null, enabledLayerCount: u32 = 0, ppEnabledLayerNames: ?[*]const [*:0]const u8 = null, enabledExtensionCount: u32 = 0, ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null };

pub const VkExtensionProperties = extern struct { extensionName: [256]u8, specVersion: u32 };

pub const VkExtent3D = extern struct { width: u32, height: u32, depth: u32 = 1 };

pub const VkExtent2D = extern struct { width: u32, height: u32 };

pub const VkOffset2D = extern struct { x: i32 = 0, y: i32 = 0 };

pub const VkOffset3D = extern struct { x: i32 = 0, y: i32 = 0, z: i32 = 0 };

pub const VkRect2D = extern struct { offset: VkOffset2D = .{}, extent: VkExtent2D };

pub const VkViewport = extern struct { x: f32 = 0, y: f32 = 0, width: f32, height: f32, minDepth: f32 = 0.0, maxDepth: f32 = 1.0 };

pub const VkQueueFamilyProperties = extern struct { queueFlags: u32, queueCount: u32, timestampValidBits: u32, minImageTransferGranularity: VkExtent3D };

pub const VkMemoryType = extern struct { propertyFlags: u32, heapIndex: u32 };

pub const VkMemoryHeap = extern struct { size: u64, flags: u32 };

pub const VkPhysicalDeviceMemoryProperties = extern struct { memoryTypeCount: u32, memoryTypes: [32]VkMemoryType, memoryHeapCount: u32, memoryHeaps: [16]VkMemoryHeap };

pub const VkPhysicalDeviceProperties = extern struct { apiVersion: u32, driverVersion: u32, vendorID: u32, deviceID: u32, deviceType: u32, deviceName: [256]u8, pipelineCacheUUID: [16]u8, limits_raw: [63]u64, sparse_raw: [5]u32 };

pub const VkPhysicalDeviceSamplerYcbcrConversionFeatures = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, pNext: ?*anyopaque = null, samplerYcbcrConversion: u32 = 0 };

pub const VkPhysicalDeviceFeatures2 = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, pNext: ?*anyopaque = null, features: [55]u32 = @splat(0) };

pub const VkPhysicalDeviceProperties2 = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, pNext: ?*anyopaque = null, properties: VkPhysicalDeviceProperties };

pub const VkPhysicalDeviceIDProperties = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, pNext: ?*anyopaque = null, deviceUUID: [16]u8 = @splat(0), driverUUID: [16]u8 = @splat(0), deviceLUID: [8]u8 = @splat(0), deviceNodeMask: u32 = 0, deviceLUIDValid: u32 = 0 };

pub const VkPhysicalDeviceDrmPropertiesEXT = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT, pNext: ?*anyopaque = null, hasPrimary: u32 = 0, hasRender: u32 = 0, primaryMajor: i64 = 0, primaryMinor: i64 = 0, renderMajor: i64 = 0, renderMinor: i64 = 0 };

pub const VkImportSemaphoreFdInfoKHR = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, pNext: ?*anyopaque = null, semaphore: u64, flags: u32 = 0, handleType: u32, fd: i32 };

pub const VkDeviceQueueCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, queueFamilyIndex: u32, queueCount: u32 = 1, pQueuePriorities: [*]const f32 };

pub const VkDeviceCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, queueCreateInfoCount: u32, pQueueCreateInfos: [*]const VkDeviceQueueCreateInfo, enabledLayerCount: u32 = 0, ppEnabledLayerNames: ?[*]const [*:0]const u8 = null, enabledExtensionCount: u32 = 0, ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null, pEnabledFeatures: ?*const anyopaque = null };

pub const VkBufferCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, size: u64, usage: u32, sharingMode: u32 = VK_SHARING_MODE_EXCLUSIVE, queueFamilyIndexCount: u32 = 0, pQueueFamilyIndices: ?[*]const u32 = null };

pub const VkImageCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, imageType: u32 = VK_IMAGE_TYPE_2D, format: u32, extent: VkExtent3D, mipLevels: u32 = 1, arrayLayers: u32 = 1, samples: u32 = VK_SAMPLE_COUNT_1_BIT, tiling: u32 = VK_IMAGE_TILING_OPTIMAL, usage: u32, sharingMode: u32 = VK_SHARING_MODE_EXCLUSIVE, queueFamilyIndexCount: u32 = 0, pQueueFamilyIndices: ?[*]const u32 = null, initialLayout: u32 = VK_IMAGE_LAYOUT_UNDEFINED };

pub const VkComponentMapping = extern struct { r: u32 = 0, g: u32 = 0, b: u32 = 0, a: u32 = 0 };

pub const VkImageSubresourceRange = extern struct { aspectMask: u32 = VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: u32 = 0, levelCount: u32 = 1, baseArrayLayer: u32 = 0, layerCount: u32 = 1 };

pub const VkImageSubresourceLayers = extern struct { aspectMask: u32 = VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: u32 = 0, baseArrayLayer: u32 = 0, layerCount: u32 = 1 };

pub const VkImageViewCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, image: u64, viewType: u32 = VK_IMAGE_VIEW_TYPE_2D, format: u32, components: VkComponentMapping = .{}, subresourceRange: VkImageSubresourceRange = .{} };

pub const VkMemoryRequirements = extern struct { size: u64, alignment: u64, memoryTypeBits: u32 };

pub const VkMemoryAllocateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pNext: ?*const anyopaque = null, allocationSize: u64, memoryTypeIndex: u32 };

pub const VkMappedMemoryRange = extern struct { sType: u32 = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, pNext: ?*const anyopaque = null, memory: u64, offset: u64 = 0, size: u64 = VK_WHOLE_SIZE };

pub const VkSamplerCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, magFilter: u32 = VK_FILTER_LINEAR, minFilter: u32 = VK_FILTER_LINEAR, mipmapMode: u32 = VK_SAMPLER_MIPMAP_MODE_NEAREST, addressModeU: u32 = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, addressModeV: u32 = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, addressModeW: u32 = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, mipLodBias: f32 = 0, anisotropyEnable: u32 = VK_FALSE, maxAnisotropy: f32 = 1.0, compareEnable: u32 = VK_FALSE, compareOp: u32 = 0, minLod: f32 = 0, maxLod: f32 = 0, borderColor: u32 = 0, unnormalizedCoordinates: u32 = VK_FALSE };

pub const VkDescriptorSetLayoutBinding = extern struct { binding: u32, descriptorType: u32, descriptorCount: u32 = 1, stageFlags: u32, pImmutableSamplers: ?[*]const u64 = null };

pub const VkDescriptorSetLayoutCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, bindingCount: u32, pBindings: [*]const VkDescriptorSetLayoutBinding };

pub const VkDescriptorPoolSize = extern struct { type: u32, descriptorCount: u32 };

pub const VkDescriptorPoolCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, maxSets: u32, poolSizeCount: u32, pPoolSizes: [*]const VkDescriptorPoolSize };

pub const VkDescriptorSetAllocateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pNext: ?*const anyopaque = null, descriptorPool: u64, descriptorSetCount: u32 = 1, pSetLayouts: [*]const u64 };

pub const VkDescriptorImageInfo = extern struct { sampler: u64, imageView: u64, imageLayout: u32 = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

pub const VkDescriptorBufferInfo = extern struct { buffer: u64, offset: u64 = 0, range: u64 };

pub const VkWriteDescriptorSet = extern struct { sType: u32 = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, pNext: ?*const anyopaque = null, dstSet: u64, dstBinding: u32, dstArrayElement: u32 = 0, descriptorCount: u32 = 1, descriptorType: u32, pImageInfo: ?[*]const VkDescriptorImageInfo = null, pBufferInfo: ?[*]const VkDescriptorBufferInfo = null, pTexelBufferView: ?[*]const u64 = null };

pub const VkPushConstantRange = extern struct { stageFlags: u32, offset: u32 = 0, size: u32 };

pub const VkPipelineLayoutCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, setLayoutCount: u32, pSetLayouts: ?[*]const u64 = null, pushConstantRangeCount: u32 = 0, pPushConstantRanges: ?[*]const VkPushConstantRange = null };

pub const VkAttachmentDescription = extern struct {
    flags: u32 = 0,
    format: u32,
    samples: u32 = VK_SAMPLE_COUNT_1_BIT,
    loadOp: u32,
    storeOp: u32 = VK_ATTACHMENT_STORE_OP_STORE,
    stencilLoadOp: u32 = 2, // DONT_CARE
    stencilStoreOp: u32 = 1, // DONT_CARE
    initialLayout: u32,
    finalLayout: u32,
};

pub const VkAttachmentReference = extern struct { attachment: u32 = 0, layout: u32 = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };

pub const VkSubpassDescription = extern struct { flags: u32 = 0, pipelineBindPoint: u32 = VK_PIPELINE_BIND_POINT_GRAPHICS, inputAttachmentCount: u32 = 0, pInputAttachments: ?*const VkAttachmentReference = null, colorAttachmentCount: u32 = 1, pColorAttachments: *const VkAttachmentReference, pResolveAttachments: ?*const VkAttachmentReference = null, pDepthStencilAttachment: ?*const VkAttachmentReference = null, preserveAttachmentCount: u32 = 0, pPreserveAttachments: ?[*]const u32 = null };

pub const VkSubpassDependency = extern struct { srcSubpass: u32, dstSubpass: u32, srcStageMask: u32, dstStageMask: u32, srcAccessMask: u32, dstAccessMask: u32, dependencyFlags: u32 = 0 };

pub const VkRenderPassCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, attachmentCount: u32 = 1, pAttachments: *const VkAttachmentDescription, subpassCount: u32 = 1, pSubpasses: *const VkSubpassDescription, dependencyCount: u32 = 0, pDependencies: ?[*]const VkSubpassDependency = null };

pub const VkFramebufferCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, renderPass: u64, attachmentCount: u32 = 1, pAttachments: *const u64, width: u32, height: u32, layers: u32 = 1 };

pub const VkShaderModuleCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, codeSize: usize, pCode: [*]const u32 };

pub const VkPipelineShaderStageCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, stage: u32, module: u64, pName: [*:0]const u8 = "main", pSpecializationInfo: ?*const anyopaque = null };

pub const VkVertexInputBindingDescription = extern struct { binding: u32 = 0, stride: u32, inputRate: u32 = 0 };

pub const VkVertexInputAttributeDescription = extern struct { location: u32, binding: u32 = 0, format: u32, offset: u32 };

pub const VkPipelineVertexInputStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, vertexBindingDescriptionCount: u32 = 0, pVertexBindingDescriptions: ?[*]const VkVertexInputBindingDescription = null, vertexAttributeDescriptionCount: u32 = 0, pVertexAttributeDescriptions: ?[*]const VkVertexInputAttributeDescription = null };

pub const VkPipelineInputAssemblyStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, topology: u32 = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, primitiveRestartEnable: u32 = VK_FALSE };

pub const VkPipelineViewportStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, viewportCount: u32 = 1, pViewports: ?*const VkViewport = null, scissorCount: u32 = 1, pScissors: ?*const VkRect2D = null };

pub const VkPipelineRasterizationStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, depthClampEnable: u32 = VK_FALSE, rasterizerDiscardEnable: u32 = VK_FALSE, polygonMode: u32 = VK_POLYGON_MODE_FILL, cullMode: u32 = VK_CULL_MODE_NONE, frontFace: u32 = VK_FRONT_FACE_COUNTER_CLOCKWISE, depthBiasEnable: u32 = VK_FALSE, depthBiasConstantFactor: f32 = 0, depthBiasClamp: f32 = 0, depthBiasSlopeFactor: f32 = 0, lineWidth: f32 = 1.0 };

pub const VkPipelineMultisampleStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, rasterizationSamples: u32 = VK_SAMPLE_COUNT_1_BIT, sampleShadingEnable: u32 = VK_FALSE, minSampleShading: f32 = 1.0, pSampleMask: ?*const u32 = null, alphaToCoverageEnable: u32 = VK_FALSE, alphaToOneEnable: u32 = VK_FALSE };

pub const VkPipelineColorBlendAttachmentState = extern struct { blendEnable: u32 = VK_FALSE, srcColorBlendFactor: u32 = VK_BLEND_FACTOR_ONE, dstColorBlendFactor: u32 = VK_BLEND_FACTOR_ZERO, colorBlendOp: u32 = VK_BLEND_OP_ADD, srcAlphaBlendFactor: u32 = VK_BLEND_FACTOR_ONE, dstAlphaBlendFactor: u32 = VK_BLEND_FACTOR_ZERO, alphaBlendOp: u32 = VK_BLEND_OP_ADD, colorWriteMask: u32 = VK_COLOR_COMPONENT_ALL };

pub const VkPipelineColorBlendStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, logicOpEnable: u32 = VK_FALSE, logicOp: u32 = 0, attachmentCount: u32 = 1, pAttachments: *const VkPipelineColorBlendAttachmentState, blendConstants: [4]f32 = .{ 1, 1, 1, 1 } };

pub const VkPipelineDynamicStateCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, dynamicStateCount: u32, pDynamicStates: [*]const u32 };

pub const VkGraphicsPipelineCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0, stageCount: u32 = 2, pStages: [*]const VkPipelineShaderStageCreateInfo, pVertexInputState: *const VkPipelineVertexInputStateCreateInfo, pInputAssemblyState: *const VkPipelineInputAssemblyStateCreateInfo, pTessellationState: ?*const anyopaque = null, pViewportState: *const VkPipelineViewportStateCreateInfo, pRasterizationState: *const VkPipelineRasterizationStateCreateInfo, pMultisampleState: *const VkPipelineMultisampleStateCreateInfo, pDepthStencilState: ?*const anyopaque = null, pColorBlendState: *const VkPipelineColorBlendStateCreateInfo, pDynamicState: *const VkPipelineDynamicStateCreateInfo, layout: u64, renderPass: u64, subpass: u32 = 0, basePipelineHandle: u64 = 0, basePipelineIndex: i32 = -1 };

pub const VkCommandPoolCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex: u32 };

pub const VkCommandBufferAllocateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, pNext: ?*const anyopaque = null, commandPool: u64, level: u32 = VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount: u32 = 1 };

pub const VkCommandBufferBeginInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ?*const anyopaque = null, flags: u32 = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ?*const anyopaque = null };

pub const VkClearColorValue = extern struct { float32: [4]f32 = .{ 0, 0, 0, 0 } };

pub const VkClearValue = extern struct { color: VkClearColorValue = .{} };

pub const VkRenderPassBeginInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, pNext: ?*const anyopaque = null, renderPass: u64, framebuffer: u64, renderArea: VkRect2D, clearValueCount: u32 = 1, pClearValues: *const VkClearValue };

pub const VkImageMemoryBarrier = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, pNext: ?*const anyopaque = null, srcAccessMask: u32, dstAccessMask: u32, oldLayout: u32, newLayout: u32, srcQueueFamilyIndex: u32 = VK_QUEUE_FAMILY_IGNORED, dstQueueFamilyIndex: u32 = VK_QUEUE_FAMILY_IGNORED, image: u64, subresourceRange: VkImageSubresourceRange = .{} };

pub const VkBufferImageCopy = extern struct { bufferOffset: u64 = 0, bufferRowLength: u32 = 0, bufferImageHeight: u32 = 0, imageSubresource: VkImageSubresourceLayers = .{}, imageOffset: VkOffset3D = .{}, imageExtent: VkExtent3D };

pub const VkImageCopy = extern struct { srcSubresource: VkImageSubresourceLayers = .{}, srcOffset: VkOffset3D, dstSubresource: VkImageSubresourceLayers = .{}, dstOffset: VkOffset3D, extent: VkExtent3D };

pub const VkFenceCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0 };

pub const VkSemaphoreCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, pNext: ?*const anyopaque = null, flags: u32 = 0 };

pub const VkSubmitInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SUBMIT_INFO, pNext: ?*const anyopaque = null, waitSemaphoreCount: u32 = 0, pWaitSemaphores: ?[*]const u64 = null, pWaitDstStageMask: ?[*]const u32 = null, commandBufferCount: u32 = 1, pCommandBuffers: ?*const VkCommandBuffer = null, signalSemaphoreCount: u32 = 0, pSignalSemaphores: ?[*]const u64 = null };

pub const VkPresentInfoKHR = extern struct { sType: u32 = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, pNext: ?*const anyopaque = null, waitSemaphoreCount: u32 = 0, pWaitSemaphores: ?[*]const u64 = null, swapchainCount: u32 = 1, pSwapchains: *const u64, pImageIndices: *const u32, pResults: ?*i32 = null };

pub const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: u32 = 0;
pub const VK_PRESENT_MODE_IMMEDIATE_KHR: u32 = 0;
pub const VK_PRESENT_MODE_MAILBOX_KHR: u32 = 1;
pub const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
pub const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 0x1;
pub const VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR: u32 = 0x2;

pub const VkSurfaceCapabilitiesKHR = extern struct {
    minImageCount: u32 = 0,
    maxImageCount: u32 = 0,
    currentExtent: VkExtent2D = .{ .width = 0, .height = 0 },
    minImageExtent: VkExtent2D = .{ .width = 0, .height = 0 },
    maxImageExtent: VkExtent2D = .{ .width = 0, .height = 0 },
    maxImageArrayLayers: u32 = 0,
    supportedTransforms: u32 = 0,
    currentTransform: u32 = 0,
    supportedCompositeAlpha: u32 = 0,
    supportedUsageFlags: u32 = 0,
};

pub const VkSurfaceFormatKHR = extern struct {
    format: u32 = 0,
    colorSpace: u32 = 0,
};

pub const VkSwapchainCreateInfoKHR = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    surface: u64,
    minImageCount: u32,
    imageFormat: u32,
    imageColorSpace: u32,
    imageExtent: VkExtent2D,
    imageArrayLayers: u32 = 1,
    imageUsage: u32,
    imageSharingMode: u32 = VK_SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
    preTransform: u32,
    compositeAlpha: u32,
    presentMode: u32,
    clipped: u32 = VK_TRUE,
    oldSwapchain: u64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(VkSurfaceCapabilitiesKHR) == 52);
    std.debug.assert(@sizeOf(VkSurfaceFormatKHR) == 8);
    std.debug.assert(@sizeOf(VkSwapchainCreateInfoKHR) == 104);
}

// ---- External Memory & YCbCr Zero-Copy Extension Structs --------------------

pub const VkExternalMemoryImageCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, pNext: ?*const anyopaque = null, handleTypes: u32 };

pub const VkMemoryDedicatedAllocateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, pNext: ?*const anyopaque = null, image: u64 = 0, buffer: u64 = 0 };

pub const VkSubresourceLayout = extern struct { offset: u64 = 0, size: u64 = 0, rowPitch: u64 = 0, arrayPitch: u64 = 0, depthPitch: u64 = 0 };

pub const VkImageDrmFormatModifierExplicitCreateInfoEXT = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT, pNext: ?*const anyopaque = null, drmFormatModifier: u64, drmFormatModifierPlaneCount: u32, pPlaneLayouts: [*]const VkSubresourceLayout };

pub const VkImportMemoryFdInfoKHR = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, pNext: ?*const anyopaque = null, handleType: u32, fd: c_int };

pub const VkImagePlaneMemoryRequirementsInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, pNext: ?*const anyopaque = null, planeAspect: u32 };

pub const VkImageMemoryRequirementsInfo2 = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, pNext: ?*const anyopaque = null, image: u64 };

pub const VkMemoryRequirements2 = extern struct { sType: u32 = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, pNext: ?*anyopaque = null, memoryRequirements: VkMemoryRequirements = .{ .size = 0, .alignment = 0, .memoryTypeBits = 0 } };

pub const VkBindImagePlaneMemoryInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, pNext: ?*const anyopaque = null, planeAspect: u32 };

pub const VkBindImageMemoryInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, pNext: ?*const anyopaque = null, image: u64, memory: u64, memoryOffset: u64 = 0 };

pub const VkImportAndroidHardwareBufferInfoANDROID = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, pNext: ?*const anyopaque = null, buffer: *anyopaque };

pub const VkAndroidHardwareBufferFormatPropertiesANDROID = extern struct { sType: u32 = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID, pNext: ?*anyopaque = null, format: u32 = 0, externalFormat: u64 = 0, formatFeatures: u32 = 0, samplerYcbcrConversionComponents: VkComponentMapping = .{}, suggestedYcbcrModel: u32 = 0, suggestedYcbcrRange: u32 = 0, suggestedXChromaOffset: u32 = 0, suggestedYChromaOffset: u32 = 0 };

pub const VkAndroidHardwareBufferPropertiesANDROID = extern struct { sType: u32 = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, pNext: ?*anyopaque = null, allocationSize: u64 = 0, memoryTypeBits: u32 = 0 };

pub const VkExternalFormatANDROID = extern struct { sType: u32 = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID, pNext: ?*const anyopaque = null, externalFormat: u64 };

pub const VkImportMemoryWin32HandleInfoKHR = extern struct { sType: u32 = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, pNext: ?*const anyopaque = null, handleType: u32, handle: *anyopaque, name: ?[*:0]const u16 = null };

pub const VkWin32KeyedMutexAcquireReleaseInfoKHR = extern struct { sType: u32 = VK_STRUCTURE_TYPE_WIN32_KEYED_MUTEX_ACQUIRE_RELEASE_INFO_KHR, pNext: ?*const anyopaque = null, acquireCount: u32, pAcquireSyncs: [*]const u64, pAcquireKeys: [*]const u64, pAcquireTimeouts: [*]const u32, releaseCount: u32, pReleaseSyncs: [*]const u64, pReleaseKeys: [*]const u64 };

pub const VkSamplerYcbcrConversionCreateInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO, pNext: ?*const anyopaque = null, format: u32, ycbcrModel: u32, ycbcrRange: u32, components: VkComponentMapping = .{}, xChromaOffset: u32 = VK_CHROMA_LOCATION_MIDPOINT, yChromaOffset: u32 = VK_CHROMA_LOCATION_MIDPOINT, chromaFilter: u32 = VK_FILTER_LINEAR, forceExplicitReconstruction: u32 = VK_FALSE };

pub const VkSamplerYcbcrConversionInfo = extern struct { sType: u32 = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, pNext: ?*const anyopaque = null, conversion: u64 };

// ---- Push Constant Blocks (All <= 128B Vulkan Minimum Guarantee) ------------

pub const DrawPush = extern struct { target_origin: [2]f32, target_size: [2]f32, tex_uv_scale: [2]f32, _pad0: [2]f32 = .{ 0, 0 } };

pub const BlurPush = extern struct { dst_size: [2]f32, target_tex_size: [2]f32, inv_src_size: [2]f32, src_offset: [2]f32, src_min: [2]f32, src_max: [2]f32, dir: [2]f32, sigma: f32, radius: i32 };

pub const BlendPush = extern struct { dst_rect: [4]f32, inv_parent_size: [2]f32, inv_src_size: [2]f32, inv_dst_size: [2]f32, mode: i32, linear_mode: i32 };

pub const VideoPush = extern struct {
    viewport: [2]f32,
    flags0: u32 = 0,
    flags1: u32 = 0,
    dst_rect: [4]f32,
    clip_rect: [4]f32,
    radii: [4]f32,
    rgb_rect: [4]f32 = .{ 0, 0, 1, 1 },
    alpha_rect: [4]f32 = .{ 0, 0, 1, 1 },
    sdr_white_nits: f32 = 203.0,
    max_headroom: f32 = 1.0,
    p010_scale: f32 = 1.0,
    _pad_v2: f32 = 0.0,

    pub inline fn packFlags0(
        mode: u32,
        color_matrix: u32,
        full_range: bool,
        rotation: u32,
        mirror_x: bool,
        backing_linear: bool,
        alpha_layout: u32,
    ) u32 {
        return (mode & 7) |
            ((color_matrix & 3) << 3) |
            (@as(u32, @intFromBool(full_range)) << 5) |
            ((rotation & 3) << 6) |
            (@as(u32, @intFromBool(mirror_x)) << 8) |
            (@as(u32, @intFromBool(backing_linear)) << 9) |
            ((alpha_layout & 7) << 10);
    }

    pub inline fn packFlags1(src_p: u32, src_t: u32, dst_p: u32, dst_t: u32) u32 {
        return (src_p & 7) | ((src_t & 7) << 3) | ((dst_p & 7) << 6) | ((dst_t & 7) << 9);
    }

    pub inline fn setMode(self: *VideoPush, mode: u32) void {
        self.flags0 = (self.flags0 & ~@as(u32, 7)) | (mode & 7);
    }
};

comptime {
    std.debug.assert(@sizeOf(DrawPush) == 32);
    std.debug.assert(@sizeOf(BlurPush) == 64);
    std.debug.assert(@sizeOf(BlendPush) == 48);
    std.debug.assert(@sizeOf(VideoPush) == 112);
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(VkPhysicalDeviceProperties) == 824);
        std.debug.assert(@sizeOf(VkPhysicalDeviceMemoryProperties) == 520);
        std.debug.assert(@sizeOf(VkGraphicsPipelineCreateInfo) == 144);
        std.debug.assert(@sizeOf(VkImageCreateInfo) == 88);
        std.debug.assert(@sizeOf(VkImageViewCreateInfo) == 80);
        std.debug.assert(@sizeOf(VkSamplerCreateInfo) == 80);
        std.debug.assert(@sizeOf(VkSubmitInfo) == 72);
        std.debug.assert(@sizeOf(VkImageMemoryBarrier) == 72);
        std.debug.assert(@sizeOf(VkImageCopy) == 68);
        std.debug.assert(@sizeOf(VkRenderPassBeginInfo) == 64);
        std.debug.assert(@sizeOf(VkWriteDescriptorSet) == 64);
        std.debug.assert(@sizeOf(VkBufferCreateInfo) == 56);
        std.debug.assert(@sizeOf(VkBufferImageCopy) == 56);
    }
}

// ---- Dynamic `vkGetInstanceProcAddr` Loader & Dispatch Tables ---------------

pub const PfnGetInstanceProcAddr = *const fn (?VkInstance, [*:0]const u8) callconv(vk_cc) ?*const anyopaque;
pub const PfnGetDeviceProcAddr = *const fn (VkDevice, [*:0]const u8) callconv(vk_cc) ?*const anyopaque;

const Win32VkLoader = if (is_windows) struct {
    extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
} else struct {};

const PosixVkLoader = if (!is_windows and builtin.link_libc) struct {
    extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
    extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
} else struct {};

var g_vk_loader_state: std.atomic.Value(u8) = .init(0);
var g_vk_gipa: ?PfnGetInstanceProcAddr = null;

pub fn resolveSystemGetInstanceProcAddr() ?PfnGetInstanceProcAddr {
    while (true) {
        switch (g_vk_loader_state.load(.acquire)) {
            2 => return g_vk_gipa,
            3 => return null,
            0 => {
                if (g_vk_loader_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    var found: ?PfnGetInstanceProcAddr = null;
                    if (comptime is_windows) {
                        const wname = std.unicode.utf8ToUtf16LeStringLiteral("vulkan-1.dll");
                        if (Win32VkLoader.LoadLibraryW(wname)) |h| {
                            if (Win32VkLoader.GetProcAddress(h, "vkGetInstanceProcAddr")) |sym| {
                                found = @ptrCast(@alignCast(sym));
                            }
                        }
                    } else if (comptime builtin.link_libc) {
                        const rtld_now: c_int = 0x2;
                        const candidates: []const [*:0]const u8 = if (is_apple)
                            &.{
                                "libvulkan.1.dylib",
                                "libvulkan.dylib",
                                "libMoltenVK.dylib",
                                "/opt/homebrew/lib/libvulkan.1.dylib",
                                "/opt/homebrew/lib/libMoltenVK.dylib",
                                "/usr/local/lib/libvulkan.1.dylib",
                                "/usr/local/lib/libMoltenVK.dylib",
                            }
                        else if (is_android)
                            &.{"libvulkan.so"}
                        else
                            &.{ "libvulkan.so.1", "libvulkan.so" };

                        for (candidates) |path| {
                            if (PosixVkLoader.dlopen(path, rtld_now)) |h| {
                                if (PosixVkLoader.dlsym(h, "vkGetInstanceProcAddr") orelse
                                    PosixVkLoader.dlsym(h, "vk_icdGetInstanceProcAddr")) |sym|
                                {
                                    found = @ptrCast(@alignCast(sym));
                                    break;
                                }
                            }
                        }
                    }
                    if (found != null) {
                        g_vk_gipa = found;
                        g_vk_loader_state.store(2, .release);
                        return found;
                    }
                    g_vk_loader_state.store(3, .release);
                    return null;
                }
            },
            else => std.atomic.spinLoopHint(),
        }
    }
}

const GlobalFns = struct {
    enumerateInstanceExtensionProperties: *const fn (?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(vk_cc) i32,
    createInstance: *const fn (*const VkInstanceCreateInfo, ?*const anyopaque, *?VkInstance) callconv(vk_cc) i32,

    fn load(gipa: PfnGetInstanceProcAddr) ?GlobalFns {
        return .{
            .enumerateInstanceExtensionProperties = @ptrCast(@alignCast(gipa(null, "vkEnumerateInstanceExtensionProperties") orelse return null)),
            .createInstance = @ptrCast(@alignCast(gipa(null, "vkCreateInstance") orelse return null)),
        };
    }
};

const InstanceFns = struct {
    destroyInstance: *const fn (VkInstance, ?*const anyopaque) callconv(vk_cc) void,
    enumeratePhysicalDevices: *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(vk_cc) i32,
    getPhysicalDeviceProperties: *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties) callconv(vk_cc) void,
    getPhysicalDeviceMemoryProperties: *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(vk_cc) void,
    getPhysicalDeviceQueueFamilyProperties: *const fn (VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(vk_cc) void,
    enumerateDeviceExtensionProperties: *const fn (VkPhysicalDevice, ?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(vk_cc) i32,
    createDevice: *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *?VkDevice) callconv(vk_cc) i32,
    getDeviceProcAddr: PfnGetDeviceProcAddr,
    getPhysicalDeviceFeatures2: ?*const fn (VkPhysicalDevice, *VkPhysicalDeviceFeatures2) callconv(vk_cc) void = null,
    getPhysicalDeviceProperties2: ?*const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties2) callconv(vk_cc) void = null,
    getPhysicalDeviceSurfaceSupportKHR: ?*const fn (VkPhysicalDevice, u32, u64, *u32) callconv(vk_cc) i32 = null,
    getPhysicalDeviceSurfaceCapabilitiesKHR: ?*const fn (VkPhysicalDevice, u64, *VkSurfaceCapabilitiesKHR) callconv(vk_cc) i32 = null,
    getPhysicalDeviceSurfaceFormatsKHR: ?*const fn (VkPhysicalDevice, u64, *u32, ?[*]VkSurfaceFormatKHR) callconv(vk_cc) i32 = null,
    getPhysicalDeviceSurfacePresentModesKHR: ?*const fn (VkPhysicalDevice, u64, *u32, ?[*]u32) callconv(vk_cc) i32 = null,

    fn load(gipa: PfnGetInstanceProcAddr, inst: VkInstance) ?InstanceFns {
        return .{
            .destroyInstance = @ptrCast(@alignCast(gipa(inst, "vkDestroyInstance") orelse return null)),
            .enumeratePhysicalDevices = @ptrCast(@alignCast(gipa(inst, "vkEnumeratePhysicalDevices") orelse return null)),
            .getPhysicalDeviceProperties = @ptrCast(@alignCast(gipa(inst, "vkGetPhysicalDeviceProperties") orelse return null)),
            .getPhysicalDeviceMemoryProperties = @ptrCast(@alignCast(gipa(inst, "vkGetPhysicalDeviceMemoryProperties") orelse return null)),
            .getPhysicalDeviceQueueFamilyProperties = @ptrCast(@alignCast(gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return null)),
            .enumerateDeviceExtensionProperties = @ptrCast(@alignCast(gipa(inst, "vkEnumerateDeviceExtensionProperties") orelse return null)),
            .createDevice = @ptrCast(@alignCast(gipa(inst, "vkCreateDevice") orelse return null)),
            .getDeviceProcAddr = @ptrCast(@alignCast(gipa(inst, "vkGetDeviceProcAddr") orelse return null)),
            .getPhysicalDeviceFeatures2 = if (gipa(inst, "vkGetPhysicalDeviceFeatures2") orelse gipa(inst, "vkGetPhysicalDeviceFeatures2KHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
            .getPhysicalDeviceProperties2 = if (gipa(inst, "vkGetPhysicalDeviceProperties2") orelse gipa(inst, "vkGetPhysicalDeviceProperties2KHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
            .getPhysicalDeviceSurfaceSupportKHR = if (gipa(inst, "vkGetPhysicalDeviceSurfaceSupportKHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
            .getPhysicalDeviceSurfaceCapabilitiesKHR = if (gipa(inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
            .getPhysicalDeviceSurfaceFormatsKHR = if (gipa(inst, "vkGetPhysicalDeviceSurfaceFormatsKHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
            .getPhysicalDeviceSurfacePresentModesKHR = if (gipa(inst, "vkGetPhysicalDeviceSurfacePresentModesKHR")) |p|
                @ptrCast(@alignCast(p))
            else
                null,
        };
    }
};

pub const DeviceFns = struct {
    destroyDevice: *const fn (VkDevice, ?*const anyopaque) callconv(vk_cc) void,
    getDeviceQueue: *const fn (VkDevice, u32, u32, *?VkQueue) callconv(vk_cc) void,
    deviceWaitIdle: *const fn (VkDevice) callconv(vk_cc) i32,
    queueSubmit: *const fn (VkQueue, u32, [*]const VkSubmitInfo, u64) callconv(vk_cc) i32,
    queueWaitIdle: *const fn (VkQueue) callconv(vk_cc) i32,

    allocateMemory: *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    freeMemory: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    mapMemory: *const fn (VkDevice, u64, u64, u64, u32, *?*anyopaque) callconv(vk_cc) i32,
    unmapMemory: *const fn (VkDevice, u64) callconv(vk_cc) void,
    flushMappedMemoryRanges: *const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(vk_cc) i32,
    invalidateMappedMemoryRanges: *const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(vk_cc) i32,

    createBuffer: *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyBuffer: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    getBufferMemoryRequirements: *const fn (VkDevice, u64, *VkMemoryRequirements) callconv(vk_cc) void,
    bindBufferMemory: *const fn (VkDevice, u64, u64, u64) callconv(vk_cc) i32,

    createImage: *const fn (VkDevice, *const VkImageCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyImage: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    getImageMemoryRequirements: *const fn (VkDevice, u64, *VkMemoryRequirements) callconv(vk_cc) void,
    bindImageMemory: *const fn (VkDevice, u64, u64, u64) callconv(vk_cc) i32,
    createImageView: *const fn (VkDevice, *const VkImageViewCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyImageView: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,

    createSampler: *const fn (VkDevice, *const VkSamplerCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroySampler: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,

    createShaderModule: *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyShaderModule: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,

    createDescriptorSetLayout: *const fn (VkDevice, *const VkDescriptorSetLayoutCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyDescriptorSetLayout: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    createDescriptorPool: *const fn (VkDevice, *const VkDescriptorPoolCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyDescriptorPool: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    resetDescriptorPool: *const fn (VkDevice, u64, u32) callconv(vk_cc) i32,
    allocateDescriptorSets: *const fn (VkDevice, *const VkDescriptorSetAllocateInfo, [*]u64) callconv(vk_cc) i32,
    updateDescriptorSets: *const fn (VkDevice, u32, [*]const VkWriteDescriptorSet, u32, ?*const anyopaque) callconv(vk_cc) void,

    createPipelineLayout: *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyPipelineLayout: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    createRenderPass: *const fn (VkDevice, *const VkRenderPassCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyRenderPass: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    createFramebuffer: *const fn (VkDevice, *const VkFramebufferCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyFramebuffer: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    createGraphicsPipelines: *const fn (VkDevice, u64, u32, [*]const VkGraphicsPipelineCreateInfo, ?*const anyopaque, [*]u64) callconv(vk_cc) i32,
    destroyPipeline: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,

    createCommandPool: *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyCommandPool: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    allocateCommandBuffers: *const fn (VkDevice, *const VkCommandBufferAllocateInfo, *?VkCommandBuffer) callconv(vk_cc) i32,
    resetCommandBuffer: *const fn (VkCommandBuffer, u32) callconv(vk_cc) i32,
    beginCommandBuffer: *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(vk_cc) i32,
    endCommandBuffer: *const fn (VkCommandBuffer) callconv(vk_cc) i32,

    createFence: *const fn (VkDevice, *const VkFenceCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroyFence: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,
    waitForFences: *const fn (VkDevice, u32, [*]const u64, u32, u64) callconv(vk_cc) i32,
    resetFences: *const fn (VkDevice, u32, [*]const u64) callconv(vk_cc) i32,
    getFenceStatus: ?*const fn (VkDevice, u64) callconv(vk_cc) i32 = null,
    createSemaphore: *const fn (VkDevice, *const VkSemaphoreCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32,
    destroySemaphore: *const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void,

    cmdBeginRenderPass: *const fn (VkCommandBuffer, *const VkRenderPassBeginInfo, u32) callconv(vk_cc) void,
    cmdEndRenderPass: *const fn (VkCommandBuffer) callconv(vk_cc) void,
    cmdBindPipeline: *const fn (VkCommandBuffer, u32, u64) callconv(vk_cc) void,
    cmdSetViewport: *const fn (VkCommandBuffer, u32, u32, *const VkViewport) callconv(vk_cc) void,
    cmdSetScissor: *const fn (VkCommandBuffer, u32, u32, *const VkRect2D) callconv(vk_cc) void,
    cmdBindVertexBuffers: *const fn (VkCommandBuffer, u32, u32, *const u64, *const u64) callconv(vk_cc) void,
    cmdBindDescriptorSets: *const fn (VkCommandBuffer, u32, u64, u32, u32, *const u64, u32, ?[*]const u32) callconv(vk_cc) void,
    cmdPushConstants: *const fn (VkCommandBuffer, u64, u32, u32, u32, *const anyopaque) callconv(vk_cc) void,
    cmdDraw: *const fn (VkCommandBuffer, u32, u32, u32, u32) callconv(vk_cc) void,
    cmdPipelineBarrier: *const fn (VkCommandBuffer, u32, u32, u32, u32, ?*const anyopaque, u32, ?*const anyopaque, u32, [*]const VkImageMemoryBarrier) callconv(vk_cc) void,
    cmdCopyBufferToImage: *const fn (VkCommandBuffer, u64, u64, u32, u32, [*]const VkBufferImageCopy) callconv(vk_cc) void,
    cmdCopyImageToBuffer: *const fn (VkCommandBuffer, u64, u32, u64, u32, [*]const VkBufferImageCopy) callconv(vk_cc) void,
    cmdCopyImage: *const fn (VkCommandBuffer, u64, u32, u64, u32, u32, [*]const VkImageCopy) callconv(vk_cc) void,

    // Optional Vulkan 1.1+ / extension entrypoints
    createSwapchainKHR: ?*const fn (VkDevice, *const VkSwapchainCreateInfoKHR, ?*const anyopaque, *u64) callconv(vk_cc) i32 = null,
    destroySwapchainKHR: ?*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void = null,
    getSwapchainImagesKHR: ?*const fn (VkDevice, u64, *u32, ?[*]u64) callconv(vk_cc) i32 = null,
    acquireNextImageKHR: ?*const fn (VkDevice, u64, u64, u64, u64, *u32) callconv(vk_cc) i32 = null,
    queuePresentKHR: ?*const fn (VkQueue, *const VkPresentInfoKHR) callconv(vk_cc) i32 = null,
    createSamplerYcbcrConversion: ?*const fn (VkDevice, *const VkSamplerYcbcrConversionCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32 = null,
    destroySamplerYcbcrConversion: ?*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void = null,
    getImageMemoryRequirements2: ?*const fn (VkDevice, *const VkImageMemoryRequirementsInfo2, *VkMemoryRequirements2) callconv(vk_cc) void = null,
    bindImageMemory2: ?*const fn (VkDevice, u32, [*]const VkBindImageMemoryInfo) callconv(vk_cc) i32 = null,
    getAndroidHardwareBufferPropertiesANDROID: ?*const fn (VkDevice, *anyopaque, *VkAndroidHardwareBufferPropertiesANDROID) callconv(vk_cc) i32 = null,
    importSemaphoreFdKHR: ?*const fn (VkDevice, *const VkImportSemaphoreFdInfoKHR, ?*const anyopaque) callconv(vk_cc) i32 = null,

    fn load(gdpa: PfnGetDeviceProcAddr, dev: VkDevice) ?DeviceFns {
        const req = struct {
            fn f(comptime T: type, loader: PfnGetDeviceProcAddr, d: VkDevice, name: [*:0]const u8) ?T {
                return if (loader(d, name)) |p| @ptrCast(@alignCast(p)) else null;
            }
        }.f;
        return .{
            .destroyDevice = req(*const fn (VkDevice, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyDevice") orelse return null,
            .getDeviceQueue = req(*const fn (VkDevice, u32, u32, *?VkQueue) callconv(vk_cc) void, gdpa, dev, "vkGetDeviceQueue") orelse return null,
            .deviceWaitIdle = req(*const fn (VkDevice) callconv(vk_cc) i32, gdpa, dev, "vkDeviceWaitIdle") orelse return null,
            .queueSubmit = req(*const fn (VkQueue, u32, [*]const VkSubmitInfo, u64) callconv(vk_cc) i32, gdpa, dev, "vkQueueSubmit") orelse return null,
            .queueWaitIdle = req(*const fn (VkQueue) callconv(vk_cc) i32, gdpa, dev, "vkQueueWaitIdle") orelse return null,
            .allocateMemory = req(*const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkAllocateMemory") orelse return null,
            .freeMemory = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkFreeMemory") orelse return null,
            .mapMemory = req(*const fn (VkDevice, u64, u64, u64, u32, *?*anyopaque) callconv(vk_cc) i32, gdpa, dev, "vkMapMemory") orelse return null,
            .unmapMemory = req(*const fn (VkDevice, u64) callconv(vk_cc) void, gdpa, dev, "vkUnmapMemory") orelse return null,
            .flushMappedMemoryRanges = req(*const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(vk_cc) i32, gdpa, dev, "vkFlushMappedMemoryRanges") orelse return null,
            .invalidateMappedMemoryRanges = req(*const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(vk_cc) i32, gdpa, dev, "vkInvalidateMappedMemoryRanges") orelse return null,
            .createBuffer = req(*const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateBuffer") orelse return null,
            .destroyBuffer = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyBuffer") orelse return null,
            .getBufferMemoryRequirements = req(*const fn (VkDevice, u64, *VkMemoryRequirements) callconv(vk_cc) void, gdpa, dev, "vkGetBufferMemoryRequirements") orelse return null,
            .bindBufferMemory = req(*const fn (VkDevice, u64, u64, u64) callconv(vk_cc) i32, gdpa, dev, "vkBindBufferMemory") orelse return null,
            .createImage = req(*const fn (VkDevice, *const VkImageCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateImage") orelse return null,
            .destroyImage = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyImage") orelse return null,
            .getImageMemoryRequirements = req(*const fn (VkDevice, u64, *VkMemoryRequirements) callconv(vk_cc) void, gdpa, dev, "vkGetImageMemoryRequirements") orelse return null,
            .bindImageMemory = req(*const fn (VkDevice, u64, u64, u64) callconv(vk_cc) i32, gdpa, dev, "vkBindImageMemory") orelse return null,
            .createImageView = req(*const fn (VkDevice, *const VkImageViewCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateImageView") orelse return null,
            .destroyImageView = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyImageView") orelse return null,
            .createSampler = req(*const fn (VkDevice, *const VkSamplerCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateSampler") orelse return null,
            .destroySampler = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroySampler") orelse return null,
            .createShaderModule = req(*const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateShaderModule") orelse return null,
            .destroyShaderModule = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyShaderModule") orelse return null,
            .createDescriptorSetLayout = req(*const fn (VkDevice, *const VkDescriptorSetLayoutCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateDescriptorSetLayout") orelse return null,
            .destroyDescriptorSetLayout = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyDescriptorSetLayout") orelse return null,
            .createDescriptorPool = req(*const fn (VkDevice, *const VkDescriptorPoolCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateDescriptorPool") orelse return null,
            .destroyDescriptorPool = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyDescriptorPool") orelse return null,
            .resetDescriptorPool = req(*const fn (VkDevice, u64, u32) callconv(vk_cc) i32, gdpa, dev, "vkResetDescriptorPool") orelse return null,
            .allocateDescriptorSets = req(*const fn (VkDevice, *const VkDescriptorSetAllocateInfo, [*]u64) callconv(vk_cc) i32, gdpa, dev, "vkAllocateDescriptorSets") orelse return null,
            .updateDescriptorSets = req(*const fn (VkDevice, u32, [*]const VkWriteDescriptorSet, u32, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkUpdateDescriptorSets") orelse return null,
            .createPipelineLayout = req(*const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreatePipelineLayout") orelse return null,
            .destroyPipelineLayout = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyPipelineLayout") orelse return null,
            .createRenderPass = req(*const fn (VkDevice, *const VkRenderPassCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateRenderPass") orelse return null,
            .destroyRenderPass = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyRenderPass") orelse return null,
            .createFramebuffer = req(*const fn (VkDevice, *const VkFramebufferCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateFramebuffer") orelse return null,
            .destroyFramebuffer = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyFramebuffer") orelse return null,
            .createGraphicsPipelines = req(*const fn (VkDevice, u64, u32, [*]const VkGraphicsPipelineCreateInfo, ?*const anyopaque, [*]u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateGraphicsPipelines") orelse return null,
            .destroyPipeline = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyPipeline") orelse return null,
            .createCommandPool = req(*const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateCommandPool") orelse return null,
            .destroyCommandPool = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyCommandPool") orelse return null,
            .allocateCommandBuffers = req(*const fn (VkDevice, *const VkCommandBufferAllocateInfo, *?VkCommandBuffer) callconv(vk_cc) i32, gdpa, dev, "vkAllocateCommandBuffers") orelse return null,
            .resetCommandBuffer = req(*const fn (VkCommandBuffer, u32) callconv(vk_cc) i32, gdpa, dev, "vkResetCommandBuffer") orelse return null,
            .beginCommandBuffer = req(*const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(vk_cc) i32, gdpa, dev, "vkBeginCommandBuffer") orelse return null,
            .endCommandBuffer = req(*const fn (VkCommandBuffer) callconv(vk_cc) i32, gdpa, dev, "vkEndCommandBuffer") orelse return null,
            .createFence = req(*const fn (VkDevice, *const VkFenceCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateFence") orelse return null,
            .destroyFence = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroyFence") orelse return null,
            .waitForFences = req(*const fn (VkDevice, u32, [*]const u64, u32, u64) callconv(vk_cc) i32, gdpa, dev, "vkWaitForFences") orelse return null,
            .resetFences = req(*const fn (VkDevice, u32, [*]const u64) callconv(vk_cc) i32, gdpa, dev, "vkResetFences") orelse return null,
            .getFenceStatus = req(*const fn (VkDevice, u64) callconv(vk_cc) i32, gdpa, dev, "vkGetFenceStatus"),
            .createSemaphore = req(*const fn (VkDevice, *const VkSemaphoreCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateSemaphore") orelse return null,
            .destroySemaphore = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroySemaphore") orelse return null,
            .cmdBeginRenderPass = req(*const fn (VkCommandBuffer, *const VkRenderPassBeginInfo, u32) callconv(vk_cc) void, gdpa, dev, "vkCmdBeginRenderPass") orelse return null,
            .cmdEndRenderPass = req(*const fn (VkCommandBuffer) callconv(vk_cc) void, gdpa, dev, "vkCmdEndRenderPass") orelse return null,
            .cmdBindPipeline = req(*const fn (VkCommandBuffer, u32, u64) callconv(vk_cc) void, gdpa, dev, "vkCmdBindPipeline") orelse return null,
            .cmdSetViewport = req(*const fn (VkCommandBuffer, u32, u32, *const VkViewport) callconv(vk_cc) void, gdpa, dev, "vkCmdSetViewport") orelse return null,
            .cmdSetScissor = req(*const fn (VkCommandBuffer, u32, u32, *const VkRect2D) callconv(vk_cc) void, gdpa, dev, "vkCmdSetScissor") orelse return null,
            .cmdBindVertexBuffers = req(*const fn (VkCommandBuffer, u32, u32, *const u64, *const u64) callconv(vk_cc) void, gdpa, dev, "vkCmdBindVertexBuffers") orelse return null,
            .cmdBindDescriptorSets = req(*const fn (VkCommandBuffer, u32, u64, u32, u32, *const u64, u32, ?[*]const u32) callconv(vk_cc) void, gdpa, dev, "vkCmdBindDescriptorSets") orelse return null,
            .cmdPushConstants = req(*const fn (VkCommandBuffer, u64, u32, u32, u32, *const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkCmdPushConstants") orelse return null,
            .cmdDraw = req(*const fn (VkCommandBuffer, u32, u32, u32, u32) callconv(vk_cc) void, gdpa, dev, "vkCmdDraw") orelse return null,
            .cmdPipelineBarrier = req(*const fn (VkCommandBuffer, u32, u32, u32, u32, ?*const anyopaque, u32, ?*const anyopaque, u32, [*]const VkImageMemoryBarrier) callconv(vk_cc) void, gdpa, dev, "vkCmdPipelineBarrier") orelse return null,
            .cmdCopyBufferToImage = req(*const fn (VkCommandBuffer, u64, u64, u32, u32, [*]const VkBufferImageCopy) callconv(vk_cc) void, gdpa, dev, "vkCmdCopyBufferToImage") orelse return null,
            .cmdCopyImageToBuffer = req(*const fn (VkCommandBuffer, u64, u32, u64, u32, [*]const VkBufferImageCopy) callconv(vk_cc) void, gdpa, dev, "vkCmdCopyImageToBuffer") orelse return null,
            .cmdCopyImage = req(*const fn (VkCommandBuffer, u64, u32, u64, u32, u32, [*]const VkImageCopy) callconv(vk_cc) void, gdpa, dev, "vkCmdCopyImage") orelse return null,

            .createSwapchainKHR = req(*const fn (VkDevice, *const VkSwapchainCreateInfoKHR, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateSwapchainKHR"),
            .destroySwapchainKHR = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroySwapchainKHR"),
            .getSwapchainImagesKHR = req(*const fn (VkDevice, u64, *u32, ?[*]u64) callconv(vk_cc) i32, gdpa, dev, "vkGetSwapchainImagesKHR"),
            .acquireNextImageKHR = req(*const fn (VkDevice, u64, u64, u64, u64, *u32) callconv(vk_cc) i32, gdpa, dev, "vkAcquireNextImageKHR"),
            .queuePresentKHR = req(*const fn (VkQueue, *const VkPresentInfoKHR) callconv(vk_cc) i32, gdpa, dev, "vkQueuePresentKHR"),
            .createSamplerYcbcrConversion = req(*const fn (VkDevice, *const VkSamplerYcbcrConversionCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateSamplerYcbcrConversion") orelse
                req(*const fn (VkDevice, *const VkSamplerYcbcrConversionCreateInfo, ?*const anyopaque, *u64) callconv(vk_cc) i32, gdpa, dev, "vkCreateSamplerYcbcrConversionKHR"),
            .destroySamplerYcbcrConversion = req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroySamplerYcbcrConversion") orelse
                req(*const fn (VkDevice, u64, ?*const anyopaque) callconv(vk_cc) void, gdpa, dev, "vkDestroySamplerYcbcrConversionKHR"),
            .getImageMemoryRequirements2 = req(*const fn (VkDevice, *const VkImageMemoryRequirementsInfo2, *VkMemoryRequirements2) callconv(vk_cc) void, gdpa, dev, "vkGetImageMemoryRequirements2") orelse
                req(*const fn (VkDevice, *const VkImageMemoryRequirementsInfo2, *VkMemoryRequirements2) callconv(vk_cc) void, gdpa, dev, "vkGetImageMemoryRequirements2KHR"),
            .bindImageMemory2 = req(*const fn (VkDevice, u32, [*]const VkBindImageMemoryInfo) callconv(vk_cc) i32, gdpa, dev, "vkBindImageMemory2") orelse
                req(*const fn (VkDevice, u32, [*]const VkBindImageMemoryInfo) callconv(vk_cc) i32, gdpa, dev, "vkBindImageMemory2KHR"),
            .getAndroidHardwareBufferPropertiesANDROID = req(*const fn (VkDevice, *anyopaque, *VkAndroidHardwareBufferPropertiesANDROID) callconv(vk_cc) i32, gdpa, dev, "vkGetAndroidHardwareBufferPropertiesANDROID"),
            .importSemaphoreFdKHR = req(*const fn (VkDevice, *const VkImportSemaphoreFdInfoKHR, ?*const anyopaque) callconv(vk_cc) i32, gdpa, dev, "vkImportSemaphoreFdKHR"),
        };
    }
};

// ---- Precompiled & Khronos SPV_ENV_VULKAN_1_1-Validated SPIR-V Shaders ------
// Canonical GLSL 450 sources live in `shaders/vk_*.{vert,frag}`; regenerate &
// validate with `shaders/compile_spirv.sh` (requires Vulkan SDK).

pub const kSpv_2d_vert = [_]u32{ 0x07230203, 0x00010300, 0x000d000b, 0x0000003d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000d000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000027, 0x00000030, 0x00000031, 0x00000033, 0x00000035, 0x00000038, 0x0000003a, 0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00050048, 0x0000000d, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000d, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000000d, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x0000000d, 0x00000003, 0x00000023, 0x00000018, 0x00030047, 0x0000000d, 0x00000002, 0x00050048, 0x00000025, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000025, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000025, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000025, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000025, 0x00000002, 0x00040047, 0x00000030, 0x0000001e, 0x00000000, 0x00040047, 0x00000031, 0x0000001e, 0x00000001, 0x00040047, 0x00000033, 0x0000001e, 0x00000001, 0x00040047, 0x00000035, 0x0000001e, 0x00000002, 0x00030047, 0x00000038, 0x0000000e, 0x00040047, 0x00000038, 0x0000001e, 0x00000002, 0x00040047, 0x0000003a, 0x0000001e, 0x00000003, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x0000000a, 0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0006001e, 0x0000000d, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00040020, 0x0000000e, 0x00000009, 0x0000000d, 0x0004003b, 0x0000000e, 0x0000000f, 0x00000009, 0x00040015, 0x00000010, 0x00000020, 0x00000001, 0x0004002b, 0x00000010, 0x00000011, 0x00000000, 0x00040020, 0x00000012, 0x00000009, 0x00000007, 0x0004002b, 0x00000010, 0x00000018, 0x00000001, 0x0004002b, 0x00000006, 0x0000001c, 0x40000000, 0x0004002b, 0x00000006, 0x0000001e, 0x3f800000, 0x00040017, 0x00000021, 0x00000006, 0x00000004, 0x00040015, 0x00000022, 0x00000020, 0x00000000, 0x0004002b, 0x00000022, 0x00000023, 0x00000001, 0x0004001c, 0x00000024, 0x00000006, 0x00000023, 0x0006001e, 0x00000025, 0x00000021, 0x00000006, 0x00000024, 0x00000024, 0x00040020, 0x00000026, 0x00000003, 0x00000025, 0x0004003b, 0x00000026, 0x00000027, 0x00000003, 0x0004002b, 0x00000006, 0x00000029, 0x00000000, 0x00040020, 0x0000002d, 0x00000003, 0x00000021, 0x00040020, 0x0000002f, 0x00000003, 0x00000007, 0x0004003b, 0x0000002f, 0x00000030, 0x00000003, 0x0004003b, 0x0000000a, 0x00000031, 0x00000001, 0x0004003b, 0x0000002d, 0x00000033, 0x00000003, 0x00040020, 0x00000034, 0x00000001, 0x00000021, 0x0004003b, 0x00000034, 0x00000035, 0x00000001, 0x00040020, 0x00000037, 0x00000003, 0x00000022, 0x0004003b, 0x00000037, 0x00000038, 0x00000003, 0x00040020, 0x00000039, 0x00000001, 0x00000022, 0x0004003b, 0x00000039, 0x0000003a, 0x00000001, 0x0005002c, 0x00000007, 0x0000003c, 0x0000001e, 0x0000001e, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c, 0x0000000b, 0x00050041, 0x00000012, 0x00000013, 0x0000000f, 0x00000011, 0x0004003d, 0x00000007, 0x00000014, 0x00000013, 0x00050083, 0x00000007, 0x00000015, 0x0000000c, 0x00000014, 0x00050041, 0x00000012, 0x00000019, 0x0000000f, 0x00000018, 0x0004003d, 0x00000007, 0x0000001a, 0x00000019, 0x00050088, 0x00000007, 0x0000001b, 0x00000015, 0x0000001a, 0x0005008e, 0x00000007, 0x0000001d, 0x0000001b, 0x0000001c, 0x00050083, 0x00000007, 0x00000020, 0x0000001d, 0x0000003c, 0x00050051, 0x00000006, 0x0000002a, 0x00000020, 0x00000000, 0x00050051, 0x00000006, 0x0000002b, 0x00000020, 0x00000001, 0x00070050, 0x00000021, 0x0000002c, 0x0000002a, 0x0000002b, 0x00000029, 0x0000001e, 0x00050041, 0x0000002d, 0x0000002e, 0x00000027, 0x00000011, 0x0003003e, 0x0000002e, 0x0000002c, 0x0004003d, 0x00000007, 0x00000032, 0x00000031, 0x0003003e, 0x00000030, 0x00000032, 0x0004003d, 0x00000021, 0x00000036, 0x00000035, 0x0003003e, 0x00000033, 0x00000036, 0x0004003d, 0x00000022, 0x0000003b, 0x0000003a, 0x0003003e, 0x00000038, 0x0000003b, 0x000100fd, 0x00010038 }; // 344 words

pub const kSpv_2d_frag = [_]u32{ 0x07230203, 0x00010000, 0x0008000b, 0x00000949, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000531, 0x00000557, 0x0000056a, 0x0000057c, 0x0000058f, 0x00030010, 0x00000004, 0x00000007, 0x00050048, 0x00000288, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000288, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x00000288, 0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x00000288, 0x00000003, 0x00000023, 0x00000030, 0x00050048, 0x00000288, 0x00000004, 0x00000023, 0x00000038, 0x00050048, 0x00000288, 0x00000005, 0x00000023, 0x0000003c, 0x00040047, 0x00000289, 0x00000006, 0x00000040, 0x00030047, 0x0000028a, 0x00000003, 0x00040048, 0x0000028a, 0x00000000, 0x00000018, 0x00050048, 0x0000028a, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000028c, 0x00000018, 0x00040047, 0x0000028c, 0x00000021, 0x00000002, 0x00040047, 0x0000028c, 0x00000022, 0x00000000, 0x00050048, 0x0000052b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000052b, 0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x0000052b, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x0000052b, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000052b, 0x00000004, 0x00000023, 0x00000010, 0x00050048, 0x0000052b, 0x00000005, 0x00000023, 0x00000020, 0x00050048, 0x0000052b, 0x00000006, 0x00000023, 0x00000030, 0x00050048, 0x0000052b, 0x00000007, 0x00000023, 0x00000040, 0x00050048, 0x0000052b, 0x00000008, 0x00000023, 0x00000050, 0x00050048, 0x0000052b, 0x00000009, 0x00000023, 0x00000060, 0x00050048, 0x0000052b, 0x0000000a, 0x00000023, 0x00000070, 0x00040047, 0x0000052c, 0x00000006, 0x00000080, 0x00030047, 0x0000052d, 0x00000003, 0x00040048, 0x0000052d, 0x00000000, 0x00000018, 0x00050048, 0x0000052d, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000052f, 0x00000018, 0x00040047, 0x0000052f, 0x00000021, 0x00000001, 0x00040047, 0x0000052f, 0x00000022, 0x00000000, 0x00030047, 0x00000531, 0x0000000e, 0x00040047, 0x00000531, 0x0000001e, 0x00000002, 0x00030047, 0x0000054d, 0x00000002, 0x00050048, 0x0000054d, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000054d, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000054d, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x0000054d, 0x00000003, 0x00000023, 0x00000018, 0x00040047, 0x00000557, 0x0000000b, 0x0000000f, 0x00040047, 0x0000056a, 0x0000001e, 0x00000000, 0x00040047, 0x0000057c, 0x0000001e, 0x00000001, 0x00040047, 0x0000058f, 0x0000001e, 0x00000000, 0x00040047, 0x000005f8, 0x00000021, 0x00000000, 0x00040047, 0x000005f8, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040021, 0x00000008, 0x00000006, 0x00000007, 0x00040017, 0x0000000c, 0x00000006, 0x00000003, 0x00040020, 0x0000000d, 0x00000007, 0x0000000c, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x00040020, 0x0000000f, 0x00000007, 0x0000000e, 0x00050021, 0x00000010, 0x0000000c, 0x0000000d, 0x0000000f, 0x00040017, 0x00000015, 0x00000006, 0x00000002, 0x00040020, 0x00000016, 0x00000007, 0x00000015, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040020, 0x00000018, 0x00000007, 0x00000017, 0x00060021, 0x00000019, 0x00000006, 0x00000016, 0x00000018, 0x00000018, 0x000b0021, 0x00000022, 0x00000006, 0x00000016, 0x00000007, 0x0000000f, 0x00000018, 0x00000018, 0x00000007, 0x00000018, 0x00000018, 0x00050021, 0x0000002d, 0x00000006, 0x00000016, 0x0000000f, 0x00080021, 0x00000032, 0x00000017, 0x00000018, 0x00000018, 0x0000000f, 0x0000000d, 0x0000000d, 0x000b0021, 0x0000003a, 0x00000017, 0x00000018, 0x0000000f, 0x00000018, 0x00000018, 0x00000018, 0x00000018, 0x00000018, 0x0000000f, 0x0004002b, 0x00000006, 0x00000047, 0x00000000, 0x00020014, 0x00000048, 0x0004002b, 0x00000006, 0x0000004a, 0xbf800000, 0x0004002b, 0x00000006, 0x0000004b, 0x3f800000, 0x0004002b, 0x00000006, 0x00000052, 0x3d25aee6, 0x0004002b, 0x00000006, 0x00000058, 0x414eb852, 0x0004002b, 0x00000006, 0x0000005c, 0x3d6147ae, 0x0004002b, 0x00000006, 0x0000005e, 0x3f870a3d, 0x0004002b, 0x00000006, 0x00000060, 0x4019999a, 0x0004002b, 0x0000000e, 0x00000069, 0x00000000, 0x00040015, 0x00000071, 0x00000020, 0x00000000, 0x0004002b, 0x00000071, 0x00000072, 0x00000000, 0x0004002b, 0x00000071, 0x00000077, 0x00000001, 0x0004002b, 0x00000071, 0x0000007c, 0x00000002, 0x0004002b, 0x0000000e, 0x00000082, 0x00000002, 0x0004002b, 0x00000006, 0x00000086, 0x3f528ce0, 0x0004002b, 0x00000006, 0x0000008a, 0x3e35cc85, 0x0004002b, 0x00000006, 0x0000008f, 0x3d07f689, 0x0004002b, 0x00000006, 0x00000093, 0x3f778096, 0x0004002b, 0x00000006, 0x00000098, 0x3c8bf105, 0x0004002b, 0x00000006, 0x0000009c, 0x3d944517, 0x0004002b, 0x00000006, 0x000000a1, 0x3f6917d5, 0x0004002b, 0x0000000e, 0x000000a9, 0x00000003, 0x0004002b, 0x00000006, 0x000000ad, 0x3f209d8b, 0x0004002b, 0x00000006, 0x000000b1, 0x3ea897c8, 0x0004002b, 0x00000006, 0x000000b6, 0x3d316914, 0x0004002b, 0x00000006, 0x000000bb, 0x3d8d82e3, 0x0004002b, 0x00000006, 0x000000bf, 0x3f6b6700, 0x0004002b, 0x00000006, 0x000000c4, 0x3c3a28f1, 0x0004002b, 0x00000006, 0x000000c9, 0x3c864742, 0x0004002b, 0x00000006, 0x000000cd, 0x3db44051, 0x0004002b, 0x00000006, 0x000000d2, 0x3f6545bc, 0x0004002b, 0x00000006, 0x000000df, 0x3f000000, 0x0005002c, 0x00000015, 0x000000e1, 0x00000047, 0x00000047, 0x0004002b, 0x00000071, 0x00000109, 0x00000003, 0x0004002b, 0x00000006, 0x00000133, 0x3e8e8987, 0x0004002b, 0x00000006, 0x00000134, 0x3e6beb18, 0x0004002b, 0x00000006, 0x00000135, 0x3a7ecdd1, 0x0004002b, 0x00000006, 0x00000136, 0x3d9ff716, 0x0004002b, 0x00000006, 0x00000152, 0x38d1b717, 0x0004002b, 0x00000006, 0x00000156, 0x3dcccccd, 0x0004002b, 0x00000006, 0x00000178, 0x40400000, 0x0004002b, 0x00000006, 0x0000018c, 0x3fb504f3, 0x0004002b, 0x00000006, 0x0000019a, 0x40e00000, 0x0004002b, 0x0000000e, 0x000001a4, 0x00000007, 0x0004002b, 0x00000006, 0x0000022a, 0xbf000000, 0x0004002b, 0x0000000e, 0x00000234, 0x00000001, 0x0004002b, 0x00000006, 0x00000239, 0x40206c99, 0x0004002b, 0x0000000e, 0x00000280, 0x00000020, 0x0008001e, 0x00000285, 0x00000017, 0x00000017, 0x00000017, 0x00000015, 0x00000006, 0x0000000e, 0x00040020, 0x00000286, 0x00000007, 0x00000285, 0x0008001e, 0x00000288, 0x00000017, 0x00000017, 0x00000017, 0x00000015, 0x00000006, 0x0000000e, 0x0003001d, 0x00000289, 0x00000288, 0x0003001e, 0x0000028a, 0x00000289, 0x00040020, 0x0000028b, 0x00000002, 0x0000028a, 0x0004003b, 0x0000028b, 0x0000028c, 0x00000002, 0x00040020, 0x0000028e, 0x00000002, 0x00000288, 0x0004002b, 0x0000000e, 0x0000029a, 0x00000004, 0x0004002b, 0x0000000e, 0x0000029d, 0x00000005, 0x0007002c, 0x00000017, 0x000002f3, 0x00000047, 0x00000047, 0x00000047, 0x00000047, 0x0004002b, 0x0000000e, 0x00000349, 0x00000006, 0x0004002b, 0x00000006, 0x00000366, 0x40000000, 0x0004002b, 0x0000000e, 0x000003c0, 0x00000008, 0x0004002b, 0x0000000e, 0x000003e1, 0x00000009, 0x0004002b, 0x0000000e, 0x00000402, 0x0000000a, 0x0004002b, 0x0000000e, 0x00000417, 0x0000000b, 0x0004002b, 0x0000000e, 0x0000042e, 0x0000000c, 0x0004002b, 0x0000000e, 0x00000443, 0x0000000d, 0x0004002b, 0x0000000e, 0x00000458, 0x0000000e, 0x0004002b, 0x0000000e, 0x00000476, 0x0000000f, 0x0004002b, 0x00000006, 0x000004a7, 0xc77fe000, 0x0004002b, 0x00000006, 0x000004ac, 0x477fe000, 0x0004002b, 0x00000006, 0x000004be, 0x3727c5ac, 0x0006002c, 0x0000000c, 0x000004cc, 0x00000047, 0x00000047, 0x00000047, 0x000d001e, 0x00000528, 0x0000000e, 0x0000000e, 0x00000006, 0x0000000e, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00040020, 0x00000529, 0x00000007, 0x00000528, 0x000d001e, 0x0000052b, 0x0000000e, 0x0000000e, 0x00000006, 0x0000000e, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x00000017, 0x0003001d, 0x0000052c, 0x0000052b, 0x0003001e, 0x0000052d, 0x0000052c, 0x00040020, 0x0000052e, 0x00000002, 0x0000052d, 0x0004003b, 0x0000052e, 0x0000052f, 0x00000002, 0x00040020, 0x00000530, 0x00000001, 0x00000071, 0x0004003b, 0x00000530, 0x00000531, 0x00000001, 0x00040020, 0x00000533, 0x00000002, 0x0000052b, 0x0006001e, 0x0000054d, 0x00000015, 0x00000015, 0x00000015, 0x00000015, 0x00040020, 0x0000054e, 0x00000009, 0x0000054d, 0x0004003b, 0x0000054e, 0x0000054f, 0x00000009, 0x00040020, 0x00000550, 0x00000009, 0x00000006, 0x00040020, 0x00000556, 0x00000001, 0x00000017, 0x0004003b, 0x00000556, 0x00000557, 0x00000001, 0x00040020, 0x0000055a, 0x00000009, 0x00000015, 0x00040020, 0x00000569, 0x00000003, 0x00000017, 0x0004003b, 0x00000569, 0x0000056a, 0x00000003, 0x0004003b, 0x00000556, 0x0000057c, 0x00000001, 0x00040020, 0x0000057d, 0x00000001, 0x00000006, 0x00040020, 0x0000058e, 0x00000001, 0x00000015, 0x0004003b, 0x0000058e, 0x0000058f, 0x00000001, 0x0004002b, 0x00000006, 0x000005f1, 0x358637bd, 0x00090019, 0x000005f5, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x000005f6, 0x000005f5, 0x00040020, 0x000005f7, 0x00000000, 0x000005f6, 0x0004003b, 0x000005f7, 0x000005f8, 0x00000000, 0x0004002b, 0x00000006, 0x000005fb, 0x437f0000, 0x0004002b, 0x00000006, 0x000005fe, 0x43800000, 0x00040020, 0x00000622, 0x00000007, 0x00000048, 0x0003002a, 0x00000048, 0x00000624, 0x00030029, 0x00000048, 0x00000647, 0x0004002b, 0x0000000e, 0x00000788, 0x00000080, 0x0006002c, 0x0000000c, 0x0000079f, 0x0000004b, 0x0000004b, 0x0000004b, 0x0004002b, 0x0000000e, 0x000007d4, 0x00000040, 0x0004002b, 0x0000000e, 0x00000823, 0x00000010, 0x0004002b, 0x00000006, 0x000008f6, 0x3e22f983, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000529, 0x0000052a, 0x00000007, 0x0004003b, 0x0000000f, 0x0000054c, 0x00000007, 0x0004003b, 0x00000016, 0x00000555, 0x00000007, 0x0004003b, 0x00000007, 0x0000055e, 0x00000007, 0x0004003b, 0x00000016, 0x0000055f, 0x00000007, 0x0004003b, 0x0000000f, 0x00000561, 0x00000007, 0x0004003b, 0x00000007, 0x0000056c, 0x00000007, 0x0004003b, 0x00000018, 0x00000570, 0x00000007, 0x0004003b, 0x00000007, 0x00000571, 0x00000007, 0x0004003b, 0x00000007, 0x0000058d, 0x00000007, 0x0004003b, 0x00000016, 0x00000590, 0x00000007, 0x0004003b, 0x00000018, 0x00000592, 0x00000007, 0x0004003b, 0x00000018, 0x00000595, 0x00000007, 0x0004003b, 0x00000007, 0x000005a8, 0x00000007, 0x0004003b, 0x00000007, 0x000005ad, 0x00000007, 0x0004003b, 0x00000016, 0x000005ae, 0x00000007, 0x0004003b, 0x00000018, 0x000005b0, 0x00000007, 0x0004003b, 0x00000018, 0x000005b3, 0x00000007, 0x0004003b, 0x00000007, 0x000005b7, 0x00000007, 0x0004003b, 0x00000007, 0x000005cb, 0x00000007, 0x0004003b, 0x00000016, 0x000005cc, 0x00000007, 0x0004003b, 0x00000018, 0x000005ce, 0x00000007, 0x0004003b, 0x00000018, 0x000005d1, 0x00000007, 0x0004003b, 0x00000016, 0x000005de, 0x00000007, 0x0004003b, 0x00000007, 0x000005e6, 0x00000007, 0x0004003b, 0x00000007, 0x0000060f, 0x00000007, 0x0004003b, 0x00000016, 0x00000610, 0x00000007, 0x0004003b, 0x00000018, 0x00000612, 0x00000007, 0x0004003b, 0x00000018, 0x00000615, 0x00000007, 0x0004003b, 0x00000007, 0x00000621, 0x00000007, 0x0004003b, 0x00000622, 0x00000623, 0x00000007, 0x0004003b, 0x00000007, 0x0000062a, 0x00000007, 0x0004003b, 0x00000007, 0x0000062e, 0x00000007, 0x0004003b, 0x00000007, 0x00000632, 0x00000007, 0x0004003b, 0x00000016, 0x00000649, 0x00000007, 0x0004003b, 0x00000007, 0x00000651, 0x00000007, 0x0004003b, 0x00000007, 0x00000654, 0x00000007, 0x0004003b, 0x00000016, 0x00000659, 0x00000007, 0x0004003b, 0x00000007, 0x0000065f, 0x00000007, 0x0004003b, 0x00000007, 0x00000667, 0x00000007, 0x0004003b, 0x00000007, 0x0000066f, 0x00000007, 0x0004003b, 0x00000007, 0x00000681, 0x00000007, 0x0004003b, 0x00000007, 0x00000691, 0x00000007, 0x0004003b, 0x00000007, 0x0000069d, 0x00000007, 0x0004003b, 0x00000007, 0x000006a0, 0x00000007, 0x0004003b, 0x00000007, 0x000006a6, 0x00000007, 0x0004003b, 0x00000007, 0x000006ac, 0x00000007, 0x0004003b, 0x00000007, 0x000006b0, 0x00000007, 0x0004003b, 0x00000007, 0x000006e1, 0x00000007, 0x0004003b, 0x00000016, 0x000006e2, 0x00000007, 0x0004003b, 0x00000007, 0x000006e4, 0x00000007, 0x0004003b, 0x0000000f, 0x000006e7, 0x00000007, 0x0004003b, 0x00000018, 0x000006ea, 0x00000007, 0x0004003b, 0x00000018, 0x000006ed, 0x00000007, 0x0004003b, 0x00000007, 0x000006f0, 0x00000007, 0x0004003b, 0x00000018, 0x000006f3, 0x00000007, 0x0004003b, 0x00000018, 0x000006f6, 0x00000007, 0x0004003b, 0x00000016, 0x00000705, 0x00000007, 0x0004003b, 0x00000016, 0x0000070b, 0x00000007, 0x0004003b, 0x00000007, 0x00000713, 0x00000007, 0x0004003b, 0x00000007, 0x00000717, 0x00000007, 0x0004003b, 0x00000007, 0x0000071a, 0x00000007, 0x0004003b, 0x00000007, 0x00000725, 0x00000007, 0x0004003b, 0x00000007, 0x0000072f, 0x00000007, 0x0004003b, 0x0000000f, 0x00000740, 0x00000007, 0x0004003b, 0x00000007, 0x00000748, 0x00000007, 0x0004003b, 0x00000016, 0x00000749, 0x00000007, 0x0004003b, 0x00000018, 0x0000074b, 0x00000007, 0x0004003b, 0x00000018, 0x0000074e, 0x00000007, 0x0004003b, 0x00000016, 0x0000075b, 0x00000007, 0x0004003b, 0x00000016, 0x00000760, 0x00000007, 0x0004003b, 0x00000018, 0x0000077f, 0x00000007, 0x0004003b, 0x00000007, 0x00000790, 0x00000007, 0x0004003b, 0x0000000d, 0x00000794, 0x00000007, 0x0004003b, 0x0000000d, 0x00000797, 0x00000007, 0x0004003b, 0x0000000d, 0x000007a1, 0x00000007, 0x0004003b, 0x0000000f, 0x000007a2, 0x00000007, 0x0004003b, 0x00000018, 0x000007af, 0x00000007, 0x0004003b, 0x0000000f, 0x000007b1, 0x00000007, 0x0004003b, 0x00000018, 0x000007b4, 0x00000007, 0x0004003b, 0x00000018, 0x000007b7, 0x00000007, 0x0004003b, 0x00000018, 0x000007ba, 0x00000007, 0x0004003b, 0x00000018, 0x000007bd, 0x00000007, 0x0004003b, 0x00000018, 0x000007c0, 0x00000007, 0x0004003b, 0x0000000f, 0x000007c3, 0x00000007, 0x0004003b, 0x00000018, 0x000007cb, 0x00000007, 0x0004003b, 0x00000018, 0x000007d9, 0x00000007, 0x0004003b, 0x00000007, 0x000007e4, 0x00000007, 0x0004003b, 0x0000000d, 0x000007e8, 0x00000007, 0x0004003b, 0x0000000d, 0x000007eb, 0x00000007, 0x0004003b, 0x0000000d, 0x000007f4, 0x00000007, 0x0004003b, 0x0000000f, 0x000007f5, 0x00000007, 0x0004003b, 0x0000000d, 0x00000804, 0x00000007, 0x0004003b, 0x0000000d, 0x00000809, 0x00000007, 0x0004003b, 0x0000000d, 0x0000080c, 0x00000007, 0x0004003b, 0x0000000f, 0x0000080f, 0x00000007, 0x0004003b, 0x00000018, 0x0000084f, 0x00000007, 0x0004003b, 0x0000000f, 0x00000851, 0x00000007, 0x0004003b, 0x00000018, 0x00000854, 0x00000007, 0x0004003b, 0x00000018, 0x00000857, 0x00000007, 0x0004003b, 0x00000018, 0x0000085a, 0x00000007, 0x0004003b, 0x00000018, 0x0000085d, 0x00000007, 0x0004003b, 0x00000018, 0x00000860, 0x00000007, 0x0004003b, 0x0000000f, 0x00000863, 0x00000007, 0x0004003b, 0x00000018, 0x00000870, 0x00000007, 0x0004003b, 0x00000018, 0x0000087c, 0x00000007, 0x0004003b, 0x00000007, 0x00000887, 0x00000007, 0x0004003b, 0x0000000d, 0x0000088b, 0x00000007, 0x0004003b, 0x0000000d, 0x0000088e, 0x00000007, 0x0004003b, 0x0000000d, 0x00000897, 0x00000007, 0x0004003b, 0x0000000f, 0x00000898, 0x00000007, 0x0004003b, 0x00000018, 0x000008a5, 0x00000007, 0x0004003b, 0x00000018, 0x000008a6, 0x00000007, 0x0004003b, 0x0000000f, 0x000008a8, 0x00000007, 0x0004003b, 0x00000018, 0x000008ab, 0x00000007, 0x0004003b, 0x00000018, 0x000008ae, 0x00000007, 0x0004003b, 0x00000018, 0x000008b1, 0x00000007, 0x0004003b, 0x00000018, 0x000008b4, 0x00000007, 0x0004003b, 0x00000018, 0x000008b7, 0x00000007, 0x0004003b, 0x0000000f, 0x000008ba, 0x00000007, 0x0004003b, 0x00000007, 0x000008cc, 0x00000007, 0x0004003b, 0x00000016, 0x000008cd, 0x00000007, 0x0004003b, 0x00000018, 0x000008cf, 0x00000007, 0x0004003b, 0x00000018, 0x000008d2, 0x00000007, 0x0004003b, 0x00000016, 0x000008df, 0x00000007, 0x0004003b, 0x00000007, 0x000008e5, 0x00000007, 0x0004003b, 0x00000007, 0x000008ee, 0x00000007, 0x0004003b, 0x00000007, 0x00000900, 0x00000007, 0x0004003b, 0x0000000f, 0x00000917, 0x00000007, 0x0004003d, 0x00000071, 0x00000532, 0x00000531, 0x00060041, 0x00000533, 0x00000534, 0x0000052f, 0x00000069, 0x00000532, 0x0004003d, 0x0000052b, 0x00000535, 0x00000534, 0x00050051, 0x0000000e, 0x00000536, 0x00000535, 0x00000000, 0x00050041, 0x0000000f, 0x00000537, 0x0000052a, 0x00000069, 0x0003003e, 0x00000537, 0x00000536, 0x00050051, 0x0000000e, 0x00000538, 0x00000535, 0x00000001, 0x00050041, 0x0000000f, 0x00000539, 0x0000052a, 0x00000234, 0x0003003e, 0x00000539, 0x00000538, 0x00050051, 0x00000006, 0x0000053a, 0x00000535, 0x00000002, 0x00050041, 0x00000007, 0x0000053b, 0x0000052a, 0x00000082, 0x0003003e, 0x0000053b, 0x0000053a, 0x00050051, 0x0000000e, 0x0000053c, 0x00000535, 0x00000003, 0x00050041, 0x0000000f, 0x0000053d, 0x0000052a, 0x000000a9, 0x0003003e, 0x0000053d, 0x0000053c, 0x00050051, 0x00000017, 0x0000053e, 0x00000535, 0x00000004, 0x00050041, 0x00000018, 0x0000053f, 0x0000052a, 0x0000029a, 0x0003003e, 0x0000053f, 0x0000053e, 0x00050051, 0x00000017, 0x00000540, 0x00000535, 0x00000005, 0x00050041, 0x00000018, 0x00000541, 0x0000052a, 0x0000029d, 0x0003003e, 0x00000541, 0x00000540, 0x00050051, 0x00000017, 0x00000542, 0x00000535, 0x00000006, 0x00050041, 0x00000018, 0x00000543, 0x0000052a, 0x00000349, 0x0003003e, 0x00000543, 0x00000542, 0x00050051, 0x00000017, 0x00000544, 0x00000535, 0x00000007, 0x00050041, 0x00000018, 0x00000545, 0x0000052a, 0x000001a4, 0x0003003e, 0x00000545, 0x00000544, 0x00050051, 0x00000017, 0x00000546, 0x00000535, 0x00000008, 0x00050041, 0x00000018, 0x00000547, 0x0000052a, 0x000003c0, 0x0003003e, 0x00000547, 0x00000546, 0x00050051, 0x00000017, 0x00000548, 0x00000535, 0x00000009, 0x00050041, 0x00000018, 0x00000549, 0x0000052a, 0x000003e1, 0x0003003e, 0x00000549, 0x00000548, 0x00050051, 0x00000017, 0x0000054a, 0x00000535, 0x0000000a, 0x00050041, 0x00000018, 0x0000054b, 0x0000052a, 0x00000402, 0x0003003e, 0x0000054b, 0x0000054a, 0x00060041, 0x00000550, 0x00000551, 0x0000054f, 0x000000a9, 0x00000077, 0x0004003d, 0x00000006, 0x00000552, 0x00000551, 0x00050081, 0x00000006, 0x00000553, 0x00000552, 0x000000df, 0x0004006e, 0x0000000e, 0x00000554, 0x00000553, 0x0003003e, 0x0000054c, 0x00000554, 0x0004003d, 0x00000017, 0x00000558, 0x00000557, 0x0007004f, 0x00000015, 0x00000559, 0x00000558, 0x00000558, 0x00000000, 0x00000001, 0x00050041, 0x0000055a, 0x0000055b, 0x0000054f, 0x00000069, 0x0004003d, 0x00000015, 0x0000055c, 0x0000055b, 0x00050081, 0x00000015, 0x0000055d, 0x00000559, 0x0000055c, 0x0003003e, 0x00000555, 0x0000055d, 0x0004003d, 0x00000015, 0x00000560, 0x00000555, 0x0003003e, 0x0000055f, 0x00000560, 0x00050041, 0x0000000f, 0x00000562, 0x0000052a, 0x00000234, 0x0004003d, 0x0000000e, 0x00000563, 0x00000562, 0x0003003e, 0x00000561, 0x00000563, 0x00060039, 0x00000006, 0x00000564, 0x00000030, 0x0000055f, 0x00000561, 0x0003003e, 0x0000055e, 0x00000564, 0x0004003d, 0x00000006, 0x00000565, 0x0000055e, 0x000500bc, 0x00000048, 0x00000566, 0x00000565, 0x00000047, 0x000300f7, 0x00000568, 0x00000000, 0x000400fa, 0x00000566, 0x00000567, 0x00000568, 0x000200f8, 0x00000567, 0x0003003e, 0x0000056a, 0x000002f3, 0x000100fd, 0x000200f8, 0x00000568, 0x00050041, 0x00000007, 0x0000056d, 0x0000052a, 0x00000082, 0x0004003d, 0x00000006, 0x0000056e, 0x0000056d, 0x0007000c, 0x00000006, 0x0000056f, 0x00000001, 0x00000028, 0x0000056e, 0x00000152, 0x0003003e, 0x0000056c, 0x0000056f, 0x0003003e, 0x00000570, 0x000002f3, 0x0003003e, 0x00000571, 0x00000047, 0x00050041, 0x0000000f, 0x00000572, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x00000573, 0x00000572, 0x000500aa, 0x00000048, 0x00000574, 0x00000573, 0x00000069, 0x000300f7, 0x00000576, 0x00000000, 0x000400fa, 0x00000574, 0x00000575, 0x00000587, 0x000200f8, 0x00000575, 0x00050041, 0x0000000f, 0x00000577, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000578, 0x00000577, 0x000500aa, 0x00000048, 0x00000579, 0x00000578, 0x00000234, 0x000300f7, 0x0000057b, 0x00000000, 0x000400fa, 0x00000579, 0x0000057a, 0x00000585, 0x000200f8, 0x0000057a, 0x00050041, 0x0000057d, 0x0000057e, 0x0000057c, 0x00000109, 0x0004003d, 0x00000006, 0x0000057f, 0x0000057e, 0x0008000c, 0x00000006, 0x00000580, 0x00000001, 0x0000002b, 0x0000057f, 0x00000047, 0x0000004b, 0x0003003e, 0x00000571, 0x00000580, 0x00050041, 0x00000018, 0x00000581, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x00000582, 0x00000581, 0x0004003d, 0x00000006, 0x00000583, 0x00000571, 0x0005008e, 0x00000017, 0x00000584, 0x00000582, 0x00000583, 0x0003003e, 0x00000570, 0x00000584, 0x000200f9, 0x0000057b, 0x000200f8, 0x00000585, 0x0003003e, 0x00000571, 0x0000004b, 0x0004003d, 0x00000017, 0x00000586, 0x0000057c, 0x0003003e, 0x00000570, 0x00000586, 0x000200f9, 0x0000057b, 0x000200f8, 0x0000057b, 0x000200f9, 0x00000576, 0x000200f8, 0x00000587, 0x00050041, 0x0000000f, 0x00000588, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x00000589, 0x00000588, 0x000500aa, 0x00000048, 0x0000058a, 0x00000589, 0x00000234, 0x000300f7, 0x0000058c, 0x00000000, 0x000400fa, 0x0000058a, 0x0000058b, 0x000005a2, 0x000200f8, 0x0000058b, 0x0004003d, 0x00000015, 0x00000591, 0x0000058f, 0x0003003e, 0x00000590, 0x00000591, 0x00050041, 0x00000018, 0x00000593, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x00000594, 0x00000593, 0x0003003e, 0x00000592, 0x00000594, 0x00050041, 0x00000018, 0x00000596, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x00000597, 0x00000596, 0x0003003e, 0x00000595, 0x00000597, 0x00070039, 0x00000006, 0x00000598, 0x0000001d, 0x00000590, 0x00000592, 0x00000595, 0x0004003d, 0x00000006, 0x00000599, 0x0000056c, 0x00050088, 0x00000006, 0x0000059a, 0x00000598, 0x00000599, 0x00050083, 0x00000006, 0x0000059b, 0x000000df, 0x0000059a, 0x0008000c, 0x00000006, 0x0000059c, 0x00000001, 0x0000002b, 0x0000059b, 0x00000047, 0x0000004b, 0x0003003e, 0x0000058d, 0x0000059c, 0x0004003d, 0x00000006, 0x0000059d, 0x0000058d, 0x0003003e, 0x00000571, 0x0000059d, 0x00050041, 0x00000018, 0x0000059e, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x0000059f, 0x0000059e, 0x0004003d, 0x00000006, 0x000005a0, 0x0000058d, 0x0005008e, 0x00000017, 0x000005a1, 0x0000059f, 0x000005a0, 0x0003003e, 0x00000570, 0x000005a1, 0x000200f9, 0x0000058c, 0x000200f8, 0x000005a2, 0x00050041, 0x0000000f, 0x000005a3, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x000005a4, 0x000005a3, 0x000500aa, 0x00000048, 0x000005a5, 0x000005a4, 0x00000082, 0x000300f7, 0x000005a7, 0x00000000, 0x000400fa, 0x000005a5, 0x000005a6, 0x000005c5, 0x000200f8, 0x000005a6, 0x00060041, 0x00000007, 0x000005a9, 0x0000052a, 0x000001a4, 0x00000072, 0x0004003d, 0x00000006, 0x000005aa, 0x000005a9, 0x00050085, 0x00000006, 0x000005ab, 0x000005aa, 0x000000df, 0x0007000c, 0x00000006, 0x000005ac, 0x00000001, 0x00000028, 0x000005ab, 0x00000047, 0x0003003e, 0x000005a8, 0x000005ac, 0x0004003d, 0x00000015, 0x000005af, 0x0000058f, 0x0003003e, 0x000005ae, 0x000005af, 0x00050041, 0x00000018, 0x000005b1, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000005b2, 0x000005b1, 0x0003003e, 0x000005b0, 0x000005b2, 0x00050041, 0x00000018, 0x000005b4, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000005b5, 0x000005b4, 0x0003003e, 0x000005b3, 0x000005b5, 0x00070039, 0x00000006, 0x000005b6, 0x0000001d, 0x000005ae, 0x000005b0, 0x000005b3, 0x0003003e, 0x000005ad, 0x000005b6, 0x0004003d, 0x00000006, 0x000005b8, 0x000005ad, 0x0006000c, 0x00000006, 0x000005b9, 0x00000001, 0x00000004, 0x000005b8, 0x0004003d, 0x00000006, 0x000005ba, 0x000005a8, 0x00050083, 0x00000006, 0x000005bb, 0x000005b9, 0x000005ba, 0x0004003d, 0x00000006, 0x000005bc, 0x0000056c, 0x00050088, 0x00000006, 0x000005bd, 0x000005bb, 0x000005bc, 0x00050083, 0x00000006, 0x000005be, 0x000000df, 0x000005bd, 0x0008000c, 0x00000006, 0x000005bf, 0x00000001, 0x0000002b, 0x000005be, 0x00000047, 0x0000004b, 0x0003003e, 0x000005b7, 0x000005bf, 0x0004003d, 0x00000006, 0x000005c0, 0x000005b7, 0x0003003e, 0x00000571, 0x000005c0, 0x00050041, 0x00000018, 0x000005c1, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x000005c2, 0x000005c1, 0x0004003d, 0x00000006, 0x000005c3, 0x000005b7, 0x0005008e, 0x00000017, 0x000005c4, 0x000005c2, 0x000005c3, 0x0003003e, 0x00000570, 0x000005c4, 0x000200f9, 0x000005a7, 0x000200f8, 0x000005c5, 0x00050041, 0x0000000f, 0x000005c6, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x000005c7, 0x000005c6, 0x000500aa, 0x00000048, 0x000005c8, 0x000005c7, 0x000000a9, 0x000300f7, 0x000005ca, 0x00000000, 0x000400fa, 0x000005c8, 0x000005c9, 0x00000609, 0x000200f8, 0x000005c9, 0x0004003d, 0x00000015, 0x000005cd, 0x0000058f, 0x0003003e, 0x000005cc, 0x000005cd, 0x00050041, 0x00000018, 0x000005cf, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000005d0, 0x000005cf, 0x0003003e, 0x000005ce, 0x000005d0, 0x00050041, 0x00000018, 0x000005d2, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000005d3, 0x000005d2, 0x0003003e, 0x000005d1, 0x000005d3, 0x00070039, 0x00000006, 0x000005d4, 0x0000001d, 0x000005cc, 0x000005ce, 0x000005d1, 0x0004003d, 0x00000006, 0x000005d5, 0x0000056c, 0x00050088, 0x00000006, 0x000005d6, 0x000005d4, 0x000005d5, 0x00050083, 0x00000006, 0x000005d7, 0x000000df, 0x000005d6, 0x0008000c, 0x00000006, 0x000005d8, 0x00000001, 0x0000002b, 0x000005d7, 0x00000047, 0x0000004b, 0x0003003e, 0x000005cb, 0x000005d8, 0x0004003d, 0x00000006, 0x000005d9, 0x000005cb, 0x0003003e, 0x00000571, 0x000005d9, 0x0004003d, 0x00000006, 0x000005da, 0x000005cb, 0x000500ba, 0x00000048, 0x000005db, 0x000005da, 0x00000047, 0x000300f7, 0x000005dd, 0x00000000, 0x000400fa, 0x000005db, 0x000005dc, 0x000005dd, 0x000200f8, 0x000005dc, 0x00050041, 0x00000018, 0x000005df, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000005e0, 0x000005df, 0x0007004f, 0x00000015, 0x000005e1, 0x000005e0, 0x000005e0, 0x00000002, 0x00000003, 0x00050041, 0x00000018, 0x000005e2, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000005e3, 0x000005e2, 0x0007004f, 0x00000015, 0x000005e4, 0x000005e3, 0x000005e3, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x000005e5, 0x000005e1, 0x000005e4, 0x0003003e, 0x000005de, 0x000005e5, 0x0004003d, 0x00000015, 0x000005e7, 0x0000058f, 0x00050041, 0x00000018, 0x000005e8, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000005e9, 0x000005e8, 0x0007004f, 0x00000015, 0x000005ea, 0x000005e9, 0x000005e9, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x000005eb, 0x000005e7, 0x000005ea, 0x0004003d, 0x00000015, 0x000005ec, 0x000005de, 0x00050094, 0x00000006, 0x000005ed, 0x000005eb, 0x000005ec, 0x0004003d, 0x00000015, 0x000005ee, 0x000005de, 0x0004003d, 0x00000015, 0x000005ef, 0x000005de, 0x00050094, 0x00000006, 0x000005f0, 0x000005ee, 0x000005ef, 0x0007000c, 0x00000006, 0x000005f2, 0x00000001, 0x00000028, 0x000005f0, 0x000005f1, 0x00050088, 0x00000006, 0x000005f3, 0x000005ed, 0x000005f2, 0x0008000c, 0x00000006, 0x000005f4, 0x00000001, 0x0000002b, 0x000005f3, 0x00000047, 0x0000004b, 0x0003003e, 0x000005e6, 0x000005f4, 0x0004003d, 0x000005f6, 0x000005f9, 0x000005f8, 0x0004003d, 0x00000006, 0x000005fa, 0x000005e6, 0x00050085, 0x00000006, 0x000005fc, 0x000005fa, 0x000005fb, 0x00050081, 0x00000006, 0x000005fd, 0x000005fc, 0x000000df, 0x00050088, 0x00000006, 0x000005ff, 0x000005fd, 0x000005fe, 0x00060041, 0x00000007, 0x00000600, 0x0000052a, 0x000003c0, 0x00000077, 0x0004003d, 0x00000006, 0x00000601, 0x00000600, 0x00050050, 0x00000015, 0x00000602, 0x000005ff, 0x00000601, 0x00050057, 0x00000017, 0x00000603, 0x000005f9, 0x00000602, 0x00060041, 0x00000007, 0x00000604, 0x0000052a, 0x000003c0, 0x00000072, 0x0004003d, 0x00000006, 0x00000605, 0x00000604, 0x0004003d, 0x00000006, 0x00000606, 0x000005cb, 0x00050085, 0x00000006, 0x00000607, 0x00000605, 0x00000606, 0x0005008e, 0x00000017, 0x00000608, 0x00000603, 0x00000607, 0x0003003e, 0x00000570, 0x00000608, 0x000200f9, 0x000005dd, 0x000200f8, 0x000005dd, 0x000200f9, 0x000005ca, 0x000200f8, 0x00000609, 0x00050041, 0x0000000f, 0x0000060a, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x0000060b, 0x0000060a, 0x000500aa, 0x00000048, 0x0000060c, 0x0000060b, 0x0000029a, 0x000300f7, 0x0000060e, 0x00000000, 0x000400fa, 0x0000060c, 0x0000060d, 0x000006db, 0x000200f8, 0x0000060d, 0x0004003d, 0x00000015, 0x00000611, 0x0000058f, 0x0003003e, 0x00000610, 0x00000611, 0x00050041, 0x00000018, 0x00000613, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x00000614, 0x00000613, 0x0003003e, 0x00000612, 0x00000614, 0x00050041, 0x00000018, 0x00000616, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x00000617, 0x00000616, 0x0003003e, 0x00000615, 0x00000617, 0x00070039, 0x00000006, 0x00000618, 0x0000001d, 0x00000610, 0x00000612, 0x00000615, 0x0004003d, 0x00000006, 0x00000619, 0x0000056c, 0x00050088, 0x00000006, 0x0000061a, 0x00000618, 0x00000619, 0x00050083, 0x00000006, 0x0000061b, 0x000000df, 0x0000061a, 0x0008000c, 0x00000006, 0x0000061c, 0x00000001, 0x0000002b, 0x0000061b, 0x00000047, 0x0000004b, 0x0003003e, 0x0000060f, 0x0000061c, 0x0004003d, 0x00000006, 0x0000061d, 0x0000060f, 0x000500ba, 0x00000048, 0x0000061e, 0x0000061d, 0x00000047, 0x000300f7, 0x00000620, 0x00000000, 0x000400fa, 0x0000061e, 0x0000061f, 0x00000620, 0x000200f8, 0x0000061f, 0x0003003e, 0x00000621, 0x00000047, 0x0003003e, 0x00000623, 0x00000624, 0x00060041, 0x00000007, 0x00000625, 0x0000052a, 0x000003e1, 0x00000109, 0x0004003d, 0x00000006, 0x00000626, 0x00000625, 0x000500b8, 0x00000048, 0x00000627, 0x00000626, 0x000000df, 0x000300f7, 0x00000629, 0x00000000, 0x000400fa, 0x00000627, 0x00000628, 0x00000648, 0x000200f8, 0x00000628, 0x00060041, 0x00000007, 0x0000062b, 0x0000052a, 0x000001a4, 0x0000007c, 0x0004003d, 0x00000006, 0x0000062c, 0x0000062b, 0x0007000c, 0x00000006, 0x0000062d, 0x00000001, 0x00000028, 0x0000062c, 0x000005f1, 0x0003003e, 0x0000062a, 0x0000062d, 0x00060041, 0x00000007, 0x0000062f, 0x0000052a, 0x000001a4, 0x00000109, 0x0004003d, 0x00000006, 0x00000630, 0x0000062f, 0x000500ba, 0x00000048, 0x00000631, 0x00000630, 0x00000047, 0x000300f7, 0x00000634, 0x00000000, 0x000400fa, 0x00000631, 0x00000633, 0x00000637, 0x000200f8, 0x00000633, 0x00060041, 0x00000007, 0x00000635, 0x0000052a, 0x000001a4, 0x00000109, 0x0004003d, 0x00000006, 0x00000636, 0x00000635, 0x0003003e, 0x00000632, 0x00000636, 0x000200f9, 0x00000634, 0x000200f8, 0x00000637, 0x00060041, 0x00000007, 0x00000638, 0x0000052a, 0x000001a4, 0x0000007c, 0x0004003d, 0x00000006, 0x00000639, 0x00000638, 0x0003003e, 0x00000632, 0x00000639, 0x000200f9, 0x00000634, 0x000200f8, 0x00000634, 0x0004003d, 0x00000006, 0x0000063a, 0x00000632, 0x0007000c, 0x00000006, 0x0000063b, 0x00000001, 0x00000028, 0x0000063a, 0x000005f1, 0x0003003e, 0x0000062e, 0x0000063b, 0x0004003d, 0x00000015, 0x0000063c, 0x0000058f, 0x00050041, 0x00000018, 0x0000063d, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x0000063e, 0x0000063d, 0x0007004f, 0x00000015, 0x0000063f, 0x0000063e, 0x0000063e, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x00000640, 0x0000063c, 0x0000063f, 0x0004003d, 0x00000006, 0x00000641, 0x0000062a, 0x0004003d, 0x00000006, 0x00000642, 0x0000062e, 0x00050050, 0x00000015, 0x00000643, 0x00000641, 0x00000642, 0x00050088, 0x00000015, 0x00000644, 0x00000640, 0x00000643, 0x0006000c, 0x00000006, 0x00000645, 0x00000001, 0x00000042, 0x00000644, 0x0008000c, 0x00000006, 0x00000646, 0x00000001, 0x0000002b, 0x00000645, 0x00000047, 0x0000004b, 0x0003003e, 0x00000621, 0x00000646, 0x0003003e, 0x00000623, 0x00000647, 0x000200f9, 0x00000629, 0x000200f8, 0x00000648, 0x00050041, 0x00000018, 0x0000064a, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x0000064b, 0x0000064a, 0x0007004f, 0x00000015, 0x0000064c, 0x0000064b, 0x0000064b, 0x00000000, 0x00000001, 0x00050041, 0x00000018, 0x0000064d, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x0000064e, 0x0000064d, 0x0007004f, 0x00000015, 0x0000064f, 0x0000064e, 0x0000064e, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x00000650, 0x0000064c, 0x0000064f, 0x0003003e, 0x00000649, 0x00000650, 0x00060041, 0x00000007, 0x00000652, 0x0000052a, 0x000003e1, 0x0000007c, 0x0004003d, 0x00000006, 0x00000653, 0x00000652, 0x0003003e, 0x00000651, 0x00000653, 0x00060041, 0x00000007, 0x00000655, 0x0000052a, 0x000001a4, 0x0000007c, 0x0004003d, 0x00000006, 0x00000656, 0x00000655, 0x0004003d, 0x00000006, 0x00000657, 0x00000651, 0x00050083, 0x00000006, 0x00000658, 0x00000656, 0x00000657, 0x0003003e, 0x00000654, 0x00000658, 0x0004003d, 0x00000015, 0x0000065a, 0x0000058f, 0x00050041, 0x00000018, 0x0000065b, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x0000065c, 0x0000065b, 0x0007004f, 0x00000015, 0x0000065d, 0x0000065c, 0x0000065c, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x0000065e, 0x0000065a, 0x0000065d, 0x0003003e, 0x00000659, 0x0000065e, 0x0004003d, 0x00000015, 0x00000660, 0x00000649, 0x0004003d, 0x00000015, 0x00000661, 0x00000649, 0x00050094, 0x00000006, 0x00000662, 0x00000660, 0x00000661, 0x0004003d, 0x00000006, 0x00000663, 0x00000654, 0x0004003d, 0x00000006, 0x00000664, 0x00000654, 0x00050085, 0x00000006, 0x00000665, 0x00000663, 0x00000664, 0x00050083, 0x00000006, 0x00000666, 0x00000662, 0x00000665, 0x0003003e, 0x0000065f, 0x00000666, 0x0004003d, 0x00000015, 0x00000668, 0x00000659, 0x0004003d, 0x00000015, 0x00000669, 0x00000649, 0x00050094, 0x00000006, 0x0000066a, 0x00000668, 0x00000669, 0x0004003d, 0x00000006, 0x0000066b, 0x00000651, 0x0004003d, 0x00000006, 0x0000066c, 0x00000654, 0x00050085, 0x00000006, 0x0000066d, 0x0000066b, 0x0000066c, 0x00050081, 0x00000006, 0x0000066e, 0x0000066a, 0x0000066d, 0x0003003e, 0x00000667, 0x0000066e, 0x0004003d, 0x00000015, 0x00000670, 0x00000659, 0x0004003d, 0x00000015, 0x00000671, 0x00000659, 0x00050094, 0x00000006, 0x00000672, 0x00000670, 0x00000671, 0x0004003d, 0x00000006, 0x00000673, 0x00000651, 0x0004003d, 0x00000006, 0x00000674, 0x00000651, 0x00050085, 0x00000006, 0x00000675, 0x00000673, 0x00000674, 0x00050083, 0x00000006, 0x00000676, 0x00000672, 0x00000675, 0x0003003e, 0x0000066f, 0x00000676, 0x0004003d, 0x00000006, 0x00000677, 0x0000065f, 0x0006000c, 0x00000006, 0x00000678, 0x00000001, 0x00000004, 0x00000677, 0x000500b8, 0x00000048, 0x00000679, 0x00000678, 0x000005f1, 0x000300f7, 0x0000067b, 0x00000000, 0x000400fa, 0x00000679, 0x0000067a, 0x00000690, 0x000200f8, 0x0000067a, 0x0004003d, 0x00000006, 0x0000067c, 0x00000667, 0x0006000c, 0x00000006, 0x0000067d, 0x00000001, 0x00000004, 0x0000067c, 0x000500ba, 0x00000048, 0x0000067e, 0x0000067d, 0x000005f1, 0x000300f7, 0x00000680, 0x00000000, 0x000400fa, 0x0000067e, 0x0000067f, 0x00000680, 0x000200f8, 0x0000067f, 0x0004003d, 0x00000006, 0x00000682, 0x0000066f, 0x0004003d, 0x00000006, 0x00000683, 0x00000667, 0x00050085, 0x00000006, 0x00000684, 0x00000366, 0x00000683, 0x00050088, 0x00000006, 0x00000685, 0x00000682, 0x00000684, 0x0003003e, 0x00000681, 0x00000685, 0x0004003d, 0x00000006, 0x00000686, 0x00000651, 0x0004003d, 0x00000006, 0x00000687, 0x00000681, 0x0004003d, 0x00000006, 0x00000688, 0x00000654, 0x00050085, 0x00000006, 0x00000689, 0x00000687, 0x00000688, 0x00050081, 0x00000006, 0x0000068a, 0x00000686, 0x00000689, 0x000500be, 0x00000048, 0x0000068b, 0x0000068a, 0x00000047, 0x000300f7, 0x0000068d, 0x00000000, 0x000400fa, 0x0000068b, 0x0000068c, 0x0000068d, 0x000200f8, 0x0000068c, 0x0004003d, 0x00000006, 0x0000068e, 0x00000681, 0x0008000c, 0x00000006, 0x0000068f, 0x00000001, 0x0000002b, 0x0000068e, 0x00000047, 0x0000004b, 0x0003003e, 0x00000621, 0x0000068f, 0x0003003e, 0x00000623, 0x00000647, 0x000200f9, 0x0000068d, 0x000200f8, 0x0000068d, 0x000200f9, 0x00000680, 0x000200f8, 0x00000680, 0x000200f9, 0x0000067b, 0x000200f8, 0x00000690, 0x0004003d, 0x00000006, 0x00000692, 0x00000667, 0x0004003d, 0x00000006, 0x00000693, 0x00000667, 0x00050085, 0x00000006, 0x00000694, 0x00000692, 0x00000693, 0x0004003d, 0x00000006, 0x00000695, 0x0000065f, 0x0004003d, 0x00000006, 0x00000696, 0x0000066f, 0x00050085, 0x00000006, 0x00000697, 0x00000695, 0x00000696, 0x00050083, 0x00000006, 0x00000698, 0x00000694, 0x00000697, 0x0003003e, 0x00000691, 0x00000698, 0x0004003d, 0x00000006, 0x00000699, 0x00000691, 0x000500be, 0x00000048, 0x0000069a, 0x00000699, 0x00000047, 0x000300f7, 0x0000069c, 0x00000000, 0x000400fa, 0x0000069a, 0x0000069b, 0x0000069c, 0x000200f8, 0x0000069b, 0x0004003d, 0x00000006, 0x0000069e, 0x00000691, 0x0006000c, 0x00000006, 0x0000069f, 0x00000001, 0x0000001f, 0x0000069e, 0x0003003e, 0x0000069d, 0x0000069f, 0x0004003d, 0x00000006, 0x000006a1, 0x00000667, 0x0004003d, 0x00000006, 0x000006a2, 0x0000069d, 0x00050081, 0x00000006, 0x000006a3, 0x000006a1, 0x000006a2, 0x0004003d, 0x00000006, 0x000006a4, 0x0000065f, 0x00050088, 0x00000006, 0x000006a5, 0x000006a3, 0x000006a4, 0x0003003e, 0x000006a0, 0x000006a5, 0x0004003d, 0x00000006, 0x000006a7, 0x00000667, 0x0004003d, 0x00000006, 0x000006a8, 0x0000069d, 0x00050083, 0x00000006, 0x000006a9, 0x000006a7, 0x000006a8, 0x0004003d, 0x00000006, 0x000006aa, 0x0000065f, 0x00050088, 0x00000006, 0x000006ab, 0x000006a9, 0x000006aa, 0x0003003e, 0x000006a6, 0x000006ab, 0x0004003d, 0x00000006, 0x000006ad, 0x000006a0, 0x0004003d, 0x00000006, 0x000006ae, 0x000006a6, 0x0007000c, 0x00000006, 0x000006af, 0x00000001, 0x00000028, 0x000006ad, 0x000006ae, 0x0003003e, 0x000006ac, 0x000006af, 0x0004003d, 0x00000006, 0x000006b1, 0x000006a0, 0x0004003d, 0x00000006, 0x000006b2, 0x000006a6, 0x0007000c, 0x00000006, 0x000006b3, 0x00000001, 0x00000025, 0x000006b1, 0x000006b2, 0x0003003e, 0x000006b0, 0x000006b3, 0x0004003d, 0x00000006, 0x000006b4, 0x00000651, 0x0004003d, 0x00000006, 0x000006b5, 0x000006ac, 0x0004003d, 0x00000006, 0x000006b6, 0x00000654, 0x00050085, 0x00000006, 0x000006b7, 0x000006b5, 0x000006b6, 0x00050081, 0x00000006, 0x000006b8, 0x000006b4, 0x000006b7, 0x000500be, 0x00000048, 0x000006b9, 0x000006b8, 0x00000047, 0x000300f7, 0x000006bb, 0x00000000, 0x000400fa, 0x000006b9, 0x000006ba, 0x000006be, 0x000200f8, 0x000006ba, 0x0004003d, 0x00000006, 0x000006bc, 0x000006ac, 0x0008000c, 0x00000006, 0x000006bd, 0x00000001, 0x0000002b, 0x000006bc, 0x00000047, 0x0000004b, 0x0003003e, 0x00000621, 0x000006bd, 0x0003003e, 0x00000623, 0x00000647, 0x000200f9, 0x000006bb, 0x000200f8, 0x000006be, 0x0004003d, 0x00000006, 0x000006bf, 0x00000651, 0x0004003d, 0x00000006, 0x000006c0, 0x000006b0, 0x0004003d, 0x00000006, 0x000006c1, 0x00000654, 0x00050085, 0x00000006, 0x000006c2, 0x000006c0, 0x000006c1, 0x00050081, 0x00000006, 0x000006c3, 0x000006bf, 0x000006c2, 0x000500be, 0x00000048, 0x000006c4, 0x000006c3, 0x00000047, 0x000300f7, 0x000006c6, 0x00000000, 0x000400fa, 0x000006c4, 0x000006c5, 0x000006c6, 0x000200f8, 0x000006c5, 0x0004003d, 0x00000006, 0x000006c7, 0x000006b0, 0x0008000c, 0x00000006, 0x000006c8, 0x00000001, 0x0000002b, 0x000006c7, 0x00000047, 0x0000004b, 0x0003003e, 0x00000621, 0x000006c8, 0x0003003e, 0x00000623, 0x00000647, 0x000200f9, 0x000006c6, 0x000200f8, 0x000006c6, 0x000200f9, 0x000006bb, 0x000200f8, 0x000006bb, 0x000200f9, 0x0000069c, 0x000200f8, 0x0000069c, 0x000200f9, 0x0000067b, 0x000200f8, 0x0000067b, 0x000200f9, 0x00000629, 0x000200f8, 0x00000629, 0x0004003d, 0x00000048, 0x000006c9, 0x00000623, 0x000300f7, 0x000006cb, 0x00000000, 0x000400fa, 0x000006c9, 0x000006ca, 0x000006cb, 0x000200f8, 0x000006ca, 0x0004003d, 0x00000006, 0x000006cc, 0x0000060f, 0x0003003e, 0x00000571, 0x000006cc, 0x0004003d, 0x000005f6, 0x000006cd, 0x000005f8, 0x0004003d, 0x00000006, 0x000006ce, 0x00000621, 0x00050085, 0x00000006, 0x000006cf, 0x000006ce, 0x000005fb, 0x00050081, 0x00000006, 0x000006d0, 0x000006cf, 0x000000df, 0x00050088, 0x00000006, 0x000006d1, 0x000006d0, 0x000005fe, 0x00060041, 0x00000007, 0x000006d2, 0x0000052a, 0x000003c0, 0x00000077, 0x0004003d, 0x00000006, 0x000006d3, 0x000006d2, 0x00050050, 0x00000015, 0x000006d4, 0x000006d1, 0x000006d3, 0x00050057, 0x00000017, 0x000006d5, 0x000006cd, 0x000006d4, 0x00060041, 0x00000007, 0x000006d6, 0x0000052a, 0x000003c0, 0x00000072, 0x0004003d, 0x00000006, 0x000006d7, 0x000006d6, 0x0004003d, 0x00000006, 0x000006d8, 0x0000060f, 0x00050085, 0x00000006, 0x000006d9, 0x000006d7, 0x000006d8, 0x0005008e, 0x00000017, 0x000006da, 0x000006d5, 0x000006d9, 0x0003003e, 0x00000570, 0x000006da, 0x000200f9, 0x000006cb, 0x000200f8, 0x000006cb, 0x000200f9, 0x00000620, 0x000200f8, 0x00000620, 0x000200f9, 0x0000060e, 0x000200f8, 0x000006db, 0x00050041, 0x0000000f, 0x000006dc, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x000006dd, 0x000006dc, 0x000500aa, 0x00000048, 0x000006de, 0x000006dd, 0x0000029d, 0x000300f7, 0x000006e0, 0x00000000, 0x000400fa, 0x000006de, 0x000006df, 0x000006ff, 0x000200f8, 0x000006df, 0x0004003d, 0x00000015, 0x000006e3, 0x0000058f, 0x0003003e, 0x000006e2, 0x000006e3, 0x00050041, 0x00000007, 0x000006e5, 0x0000052a, 0x00000082, 0x0004003d, 0x00000006, 0x000006e6, 0x000006e5, 0x0003003e, 0x000006e4, 0x000006e6, 0x00050041, 0x0000000f, 0x000006e8, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x000006e9, 0x000006e8, 0x0003003e, 0x000006e7, 0x000006e9, 0x00050041, 0x00000018, 0x000006eb, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000006ec, 0x000006eb, 0x0003003e, 0x000006ea, 0x000006ec, 0x00050041, 0x00000018, 0x000006ee, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000006ef, 0x000006ee, 0x0003003e, 0x000006ed, 0x000006ef, 0x00060041, 0x00000007, 0x000006f1, 0x0000052a, 0x000001a4, 0x00000072, 0x0004003d, 0x00000006, 0x000006f2, 0x000006f1, 0x0003003e, 0x000006f0, 0x000006f2, 0x00050041, 0x00000018, 0x000006f4, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x000006f5, 0x000006f4, 0x0003003e, 0x000006f3, 0x000006f5, 0x00050041, 0x00000018, 0x000006f7, 0x0000052a, 0x00000402, 0x0004003d, 0x00000017, 0x000006f8, 0x000006f7, 0x0003003e, 0x000006f6, 0x000006f8, 0x000c0039, 0x00000006, 0x000006f9, 0x0000002b, 0x000006e2, 0x000006e4, 0x000006e7, 0x000006ea, 0x000006ed, 0x000006f0, 0x000006f3, 0x000006f6, 0x0003003e, 0x000006e1, 0x000006f9, 0x0004003d, 0x00000006, 0x000006fa, 0x000006e1, 0x0003003e, 0x00000571, 0x000006fa, 0x00050041, 0x00000018, 0x000006fb, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x000006fc, 0x000006fb, 0x0004003d, 0x00000006, 0x000006fd, 0x000006e1, 0x0005008e, 0x00000017, 0x000006fe, 0x000006fc, 0x000006fd, 0x0003003e, 0x00000570, 0x000006fe, 0x000200f9, 0x000006e0, 0x000200f8, 0x000006ff, 0x00050041, 0x0000000f, 0x00000700, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x00000701, 0x00000700, 0x000500aa, 0x00000048, 0x00000702, 0x00000701, 0x00000349, 0x000300f7, 0x00000704, 0x00000000, 0x000400fa, 0x00000702, 0x00000703, 0x0000073a, 0x000200f8, 0x00000703, 0x0004003d, 0x00000015, 0x00000706, 0x0000058f, 0x00050041, 0x00000018, 0x00000707, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x00000708, 0x00000707, 0x0007004f, 0x00000015, 0x00000709, 0x00000708, 0x00000708, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x0000070a, 0x00000706, 0x00000709, 0x0003003e, 0x00000705, 0x0000070a, 0x00050041, 0x00000018, 0x0000070c, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x0000070d, 0x0000070c, 0x0007004f, 0x00000015, 0x0000070e, 0x0000070d, 0x0000070d, 0x00000002, 0x00000003, 0x00050041, 0x00000018, 0x0000070f, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x00000710, 0x0000070f, 0x0007004f, 0x00000015, 0x00000711, 0x00000710, 0x00000710, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x00000712, 0x0000070e, 0x00000711, 0x0003003e, 0x0000070b, 0x00000712, 0x0004003d, 0x00000015, 0x00000714, 0x0000070b, 0x0004003d, 0x00000015, 0x00000715, 0x0000070b, 0x00050094, 0x00000006, 0x00000716, 0x00000714, 0x00000715, 0x0003003e, 0x00000713, 0x00000716, 0x0004003d, 0x00000006, 0x00000718, 0x00000713, 0x000500ba, 0x00000048, 0x00000719, 0x00000718, 0x000005f1, 0x000300f7, 0x0000071c, 0x00000000, 0x000400fa, 0x00000719, 0x0000071b, 0x00000723, 0x000200f8, 0x0000071b, 0x0004003d, 0x00000015, 0x0000071d, 0x00000705, 0x0004003d, 0x00000015, 0x0000071e, 0x0000070b, 0x00050094, 0x00000006, 0x0000071f, 0x0000071d, 0x0000071e, 0x0004003d, 0x00000006, 0x00000720, 0x00000713, 0x00050088, 0x00000006, 0x00000721, 0x0000071f, 0x00000720, 0x0008000c, 0x00000006, 0x00000722, 0x00000001, 0x0000002b, 0x00000721, 0x00000047, 0x0000004b, 0x0003003e, 0x0000071a, 0x00000722, 0x000200f9, 0x0000071c, 0x000200f8, 0x00000723, 0x0003003e, 0x0000071a, 0x00000047, 0x000200f9, 0x0000071c, 0x000200f8, 0x0000071c, 0x0004003d, 0x00000006, 0x00000724, 0x0000071a, 0x0003003e, 0x00000717, 0x00000724, 0x0004003d, 0x00000015, 0x00000726, 0x00000705, 0x0004003d, 0x00000015, 0x00000727, 0x0000070b, 0x0004003d, 0x00000006, 0x00000728, 0x00000717, 0x0005008e, 0x00000015, 0x00000729, 0x00000727, 0x00000728, 0x00050083, 0x00000015, 0x0000072a, 0x00000726, 0x00000729, 0x0006000c, 0x00000006, 0x0000072b, 0x00000001, 0x00000042, 0x0000072a, 0x00060041, 0x00000007, 0x0000072c, 0x0000052a, 0x000003c0, 0x00000072, 0x0004003d, 0x00000006, 0x0000072d, 0x0000072c, 0x00050083, 0x00000006, 0x0000072e, 0x0000072b, 0x0000072d, 0x0003003e, 0x00000725, 0x0000072e, 0x0004003d, 0x00000006, 0x00000730, 0x00000725, 0x0004003d, 0x00000006, 0x00000731, 0x0000056c, 0x00050088, 0x00000006, 0x00000732, 0x00000730, 0x00000731, 0x00050083, 0x00000006, 0x00000733, 0x000000df, 0x00000732, 0x0008000c, 0x00000006, 0x00000734, 0x00000001, 0x0000002b, 0x00000733, 0x00000047, 0x0000004b, 0x0003003e, 0x0000072f, 0x00000734, 0x0004003d, 0x00000006, 0x00000735, 0x0000072f, 0x0003003e, 0x00000571, 0x00000735, 0x00050041, 0x00000018, 0x00000736, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x00000737, 0x00000736, 0x0004003d, 0x00000006, 0x00000738, 0x0000072f, 0x0005008e, 0x00000017, 0x00000739, 0x00000737, 0x00000738, 0x0003003e, 0x00000570, 0x00000739, 0x000200f9, 0x00000704, 0x000200f8, 0x0000073a, 0x00050041, 0x0000000f, 0x0000073b, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x0000073c, 0x0000073b, 0x000500aa, 0x00000048, 0x0000073d, 0x0000073c, 0x000001a4, 0x000300f7, 0x0000073f, 0x00000000, 0x000400fa, 0x0000073d, 0x0000073e, 0x0000086a, 0x000200f8, 0x0000073e, 0x00050041, 0x0000000f, 0x00000741, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000742, 0x00000741, 0x000500c7, 0x0000000e, 0x00000743, 0x00000742, 0x000000a9, 0x0003003e, 0x00000740, 0x00000743, 0x0004003d, 0x0000000e, 0x00000744, 0x00000740, 0x000500aa, 0x00000048, 0x00000745, 0x00000744, 0x00000082, 0x000300f7, 0x00000747, 0x00000000, 0x000400fa, 0x00000745, 0x00000746, 0x0000077a, 0x000200f8, 0x00000746, 0x0004003d, 0x00000015, 0x0000074a, 0x0000058f, 0x0003003e, 0x00000749, 0x0000074a, 0x00050041, 0x00000018, 0x0000074c, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x0000074d, 0x0000074c, 0x0003003e, 0x0000074b, 0x0000074d, 0x00050041, 0x00000018, 0x0000074f, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x00000750, 0x0000074f, 0x0003003e, 0x0000074e, 0x00000750, 0x00070039, 0x00000006, 0x00000751, 0x0000001d, 0x00000749, 0x0000074b, 0x0000074e, 0x0004003d, 0x00000006, 0x00000752, 0x0000056c, 0x00050088, 0x00000006, 0x00000753, 0x00000751, 0x00000752, 0x00050083, 0x00000006, 0x00000754, 0x000000df, 0x00000753, 0x0008000c, 0x00000006, 0x00000755, 0x00000001, 0x0000002b, 0x00000754, 0x00000047, 0x0000004b, 0x0003003e, 0x00000748, 0x00000755, 0x0004003d, 0x00000006, 0x00000756, 0x00000748, 0x0003003e, 0x00000571, 0x00000756, 0x0004003d, 0x00000006, 0x00000757, 0x00000748, 0x000500ba, 0x00000048, 0x00000758, 0x00000757, 0x00000047, 0x000300f7, 0x0000075a, 0x00000000, 0x000400fa, 0x00000758, 0x00000759, 0x0000075a, 0x000200f8, 0x00000759, 0x00050041, 0x00000018, 0x0000075c, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x0000075d, 0x0000075c, 0x0007004f, 0x00000015, 0x0000075e, 0x0000075d, 0x0000075d, 0x00000002, 0x00000003, 0x0005008e, 0x00000015, 0x0000075f, 0x0000075e, 0x000000df, 0x0003003e, 0x0000075b, 0x0000075f, 0x0004003d, 0x00000015, 0x00000761, 0x00000555, 0x00050041, 0x00000018, 0x00000762, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x00000763, 0x00000762, 0x0007004f, 0x00000015, 0x00000764, 0x00000763, 0x00000763, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x00000765, 0x00000761, 0x00000764, 0x00050041, 0x00000018, 0x00000766, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x00000767, 0x00000766, 0x0007004f, 0x00000015, 0x00000768, 0x00000767, 0x00000767, 0x00000002, 0x00000003, 0x00050085, 0x00000015, 0x00000769, 0x00000765, 0x00000768, 0x0004003d, 0x00000015, 0x0000076a, 0x0000075b, 0x0004003d, 0x00000015, 0x0000076b, 0x0000075b, 0x00050050, 0x00000015, 0x0000076c, 0x0000004b, 0x0000004b, 0x00050083, 0x00000015, 0x0000076d, 0x0000076c, 0x0000076b, 0x0008000c, 0x00000015, 0x0000076e, 0x00000001, 0x0000002b, 0x00000769, 0x0000076a, 0x0000076d, 0x0003003e, 0x00000760, 0x0000076e, 0x0004003d, 0x000005f6, 0x0000076f, 0x000005f8, 0x0004003d, 0x00000015, 0x00000770, 0x00000760, 0x00050041, 0x0000055a, 0x00000771, 0x0000054f, 0x00000082, 0x0004003d, 0x00000015, 0x00000772, 0x00000771, 0x00050085, 0x00000015, 0x00000773, 0x00000770, 0x00000772, 0x00050057, 0x00000017, 0x00000774, 0x0000076f, 0x00000773, 0x00060041, 0x00000007, 0x00000775, 0x0000052a, 0x00000349, 0x00000109, 0x0004003d, 0x00000006, 0x00000776, 0x00000775, 0x0004003d, 0x00000006, 0x00000777, 0x00000748, 0x00050085, 0x00000006, 0x00000778, 0x00000776, 0x00000777, 0x0005008e, 0x00000017, 0x00000779, 0x00000774, 0x00000778, 0x0003003e, 0x00000570, 0x00000779, 0x000200f9, 0x0000075a, 0x000200f8, 0x0000075a, 0x000200f9, 0x00000747, 0x000200f8, 0x0000077a, 0x0004003d, 0x0000000e, 0x0000077b, 0x00000740, 0x000500aa, 0x00000048, 0x0000077c, 0x0000077b, 0x00000234, 0x000300f7, 0x0000077e, 0x00000000, 0x000400fa, 0x0000077c, 0x0000077d, 0x000007ca, 0x000200f8, 0x0000077d, 0x0003003e, 0x00000571, 0x0000004b, 0x0004003d, 0x000005f6, 0x00000780, 0x000005f8, 0x0004003d, 0x00000015, 0x00000781, 0x0000058f, 0x00050041, 0x0000055a, 0x00000782, 0x0000054f, 0x00000082, 0x0004003d, 0x00000015, 0x00000783, 0x00000782, 0x00050085, 0x00000015, 0x00000784, 0x00000781, 0x00000783, 0x00050057, 0x00000017, 0x00000785, 0x00000780, 0x00000784, 0x0003003e, 0x0000077f, 0x00000785, 0x00050041, 0x0000000f, 0x00000786, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000787, 0x00000786, 0x000500c7, 0x0000000e, 0x00000789, 0x00000787, 0x00000788, 0x000500ab, 0x00000048, 0x0000078a, 0x00000789, 0x00000069, 0x0004003d, 0x0000000e, 0x0000078b, 0x0000054c, 0x000500ad, 0x00000048, 0x0000078c, 0x0000078b, 0x00000069, 0x000500a7, 0x00000048, 0x0000078d, 0x0000078a, 0x0000078c, 0x000300f7, 0x0000078f, 0x00000000, 0x000400fa, 0x0000078d, 0x0000078e, 0x0000078f, 0x000200f8, 0x0000078e, 0x00050041, 0x00000007, 0x00000791, 0x0000077f, 0x00000109, 0x0004003d, 0x00000006, 0x00000792, 0x00000791, 0x0008000c, 0x00000006, 0x00000793, 0x00000001, 0x0000002b, 0x00000792, 0x00000047, 0x0000004b, 0x0003003e, 0x00000790, 0x00000793, 0x0004003d, 0x00000006, 0x00000795, 0x00000790, 0x000500ba, 0x00000048, 0x00000796, 0x00000795, 0x000004be, 0x000300f7, 0x00000799, 0x00000000, 0x000400fa, 0x00000796, 0x00000798, 0x000007a5, 0x000200f8, 0x00000798, 0x0004003d, 0x00000017, 0x0000079a, 0x0000077f, 0x0008004f, 0x0000000c, 0x0000079b, 0x0000079a, 0x0000079a, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x0000079c, 0x00000790, 0x00060050, 0x0000000c, 0x0000079d, 0x0000079c, 0x0000079c, 0x0000079c, 0x00050088, 0x0000000c, 0x0000079e, 0x0000079b, 0x0000079d, 0x0008000c, 0x0000000c, 0x000007a0, 0x00000001, 0x0000002b, 0x0000079e, 0x000004cc, 0x0000079f, 0x0003003e, 0x000007a1, 0x000007a0, 0x0004003d, 0x0000000e, 0x000007a3, 0x0000054c, 0x0003003e, 0x000007a2, 0x000007a3, 0x00060039, 0x0000000c, 0x000007a4, 0x00000013, 0x000007a1, 0x000007a2, 0x0003003e, 0x00000797, 0x000007a4, 0x000200f9, 0x00000799, 0x000200f8, 0x000007a5, 0x0003003e, 0x00000797, 0x000004cc, 0x000200f9, 0x00000799, 0x000200f8, 0x00000799, 0x0004003d, 0x0000000c, 0x000007a6, 0x00000797, 0x0003003e, 0x00000794, 0x000007a6, 0x0004003d, 0x0000000c, 0x000007a7, 0x00000794, 0x0004003d, 0x00000006, 0x000007a8, 0x00000790, 0x0005008e, 0x0000000c, 0x000007a9, 0x000007a7, 0x000007a8, 0x0004003d, 0x00000006, 0x000007aa, 0x00000790, 0x00050051, 0x00000006, 0x000007ab, 0x000007a9, 0x00000000, 0x00050051, 0x00000006, 0x000007ac, 0x000007a9, 0x00000001, 0x00050051, 0x00000006, 0x000007ad, 0x000007a9, 0x00000002, 0x00070050, 0x00000017, 0x000007ae, 0x000007ab, 0x000007ac, 0x000007ad, 0x000007aa, 0x0003003e, 0x0000077f, 0x000007ae, 0x000200f9, 0x0000078f, 0x000200f8, 0x0000078f, 0x0004003d, 0x00000017, 0x000007b0, 0x0000077f, 0x0003003e, 0x000007af, 0x000007b0, 0x00050041, 0x0000000f, 0x000007b2, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x000007b3, 0x000007b2, 0x0003003e, 0x000007b1, 0x000007b3, 0x00050041, 0x00000018, 0x000007b5, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000007b6, 0x000007b5, 0x0003003e, 0x000007b4, 0x000007b6, 0x00050041, 0x00000018, 0x000007b8, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000007b9, 0x000007b8, 0x0003003e, 0x000007b7, 0x000007b9, 0x00050041, 0x00000018, 0x000007bb, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000007bc, 0x000007bb, 0x0003003e, 0x000007ba, 0x000007bc, 0x00050041, 0x00000018, 0x000007be, 0x0000052a, 0x000003c0, 0x0004003d, 0x00000017, 0x000007bf, 0x000007be, 0x0003003e, 0x000007bd, 0x000007bf, 0x00050041, 0x00000018, 0x000007c1, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x000007c2, 0x000007c1, 0x0003003e, 0x000007c0, 0x000007c2, 0x0004003d, 0x0000000e, 0x000007c4, 0x0000054c, 0x0003003e, 0x000007c3, 0x000007c4, 0x000c0039, 0x00000017, 0x000007c5, 0x00000043, 0x000007af, 0x000007b1, 0x000007b4, 0x000007b7, 0x000007ba, 0x000007bd, 0x000007c0, 0x000007c3, 0x0003003e, 0x0000077f, 0x000007c5, 0x0004003d, 0x00000017, 0x000007c6, 0x0000077f, 0x00060041, 0x00000007, 0x000007c7, 0x0000052a, 0x00000349, 0x00000109, 0x0004003d, 0x00000006, 0x000007c8, 0x000007c7, 0x0005008e, 0x00000017, 0x000007c9, 0x000007c6, 0x000007c8, 0x0003003e, 0x00000570, 0x000007c9, 0x000200f9, 0x0000077e, 0x000200f8, 0x000007ca, 0x0003003e, 0x00000571, 0x0000004b, 0x0004003d, 0x000005f6, 0x000007cc, 0x000005f8, 0x0004003d, 0x00000015, 0x000007cd, 0x0000058f, 0x00050041, 0x0000055a, 0x000007ce, 0x0000054f, 0x00000082, 0x0004003d, 0x00000015, 0x000007cf, 0x000007ce, 0x00050085, 0x00000015, 0x000007d0, 0x000007cd, 0x000007cf, 0x00050057, 0x00000017, 0x000007d1, 0x000007cc, 0x000007d0, 0x0003003e, 0x000007cb, 0x000007d1, 0x00050041, 0x0000000f, 0x000007d2, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x000007d3, 0x000007d2, 0x000500c7, 0x0000000e, 0x000007d5, 0x000007d3, 0x000007d4, 0x000500ab, 0x00000048, 0x000007d6, 0x000007d5, 0x00000069, 0x000300f7, 0x000007d8, 0x00000000, 0x000400fa, 0x000007d6, 0x000007d7, 0x00000803, 0x000200f8, 0x000007d7, 0x0004003d, 0x00000017, 0x000007da, 0x000007cb, 0x0003003e, 0x000007d9, 0x000007da, 0x00050041, 0x0000000f, 0x000007db, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x000007dc, 0x000007db, 0x000500c7, 0x0000000e, 0x000007dd, 0x000007dc, 0x00000788, 0x000500ab, 0x00000048, 0x000007de, 0x000007dd, 0x00000069, 0x0004003d, 0x0000000e, 0x000007df, 0x0000054c, 0x000500ad, 0x00000048, 0x000007e0, 0x000007df, 0x00000069, 0x000500a7, 0x00000048, 0x000007e1, 0x000007de, 0x000007e0, 0x000300f7, 0x000007e3, 0x00000000, 0x000400fa, 0x000007e1, 0x000007e2, 0x000007e3, 0x000200f8, 0x000007e2, 0x00050041, 0x00000007, 0x000007e5, 0x000007d9, 0x00000109, 0x0004003d, 0x00000006, 0x000007e6, 0x000007e5, 0x0008000c, 0x00000006, 0x000007e7, 0x00000001, 0x0000002b, 0x000007e6, 0x00000047, 0x0000004b, 0x0003003e, 0x000007e4, 0x000007e7, 0x0004003d, 0x00000006, 0x000007e9, 0x000007e4, 0x000500ba, 0x00000048, 0x000007ea, 0x000007e9, 0x000004be, 0x000300f7, 0x000007ed, 0x00000000, 0x000400fa, 0x000007ea, 0x000007ec, 0x000007f9, 0x000200f8, 0x000007ec, 0x0004003d, 0x00000017, 0x000007ee, 0x000007d9, 0x0008004f, 0x0000000c, 0x000007ef, 0x000007ee, 0x000007ee, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000007f0, 0x000007e4, 0x00060050, 0x0000000c, 0x000007f1, 0x000007f0, 0x000007f0, 0x000007f0, 0x00050088, 0x0000000c, 0x000007f2, 0x000007ef, 0x000007f1, 0x0008000c, 0x0000000c, 0x000007f3, 0x00000001, 0x0000002b, 0x000007f2, 0x000004cc, 0x0000079f, 0x0003003e, 0x000007f4, 0x000007f3, 0x0004003d, 0x0000000e, 0x000007f6, 0x0000054c, 0x0003003e, 0x000007f5, 0x000007f6, 0x00060039, 0x0000000c, 0x000007f7, 0x00000013, 0x000007f4, 0x000007f5, 0x0007000c, 0x0000000c, 0x000007f8, 0x00000001, 0x00000028, 0x000004cc, 0x000007f7, 0x0003003e, 0x000007eb, 0x000007f8, 0x000200f9, 0x000007ed, 0x000200f8, 0x000007f9, 0x0003003e, 0x000007eb, 0x000004cc, 0x000200f9, 0x000007ed, 0x000200f8, 0x000007ed, 0x0004003d, 0x0000000c, 0x000007fa, 0x000007eb, 0x0003003e, 0x000007e8, 0x000007fa, 0x0004003d, 0x0000000c, 0x000007fb, 0x000007e8, 0x0004003d, 0x00000006, 0x000007fc, 0x000007e4, 0x0005008e, 0x0000000c, 0x000007fd, 0x000007fb, 0x000007fc, 0x0004003d, 0x00000006, 0x000007fe, 0x000007e4, 0x00050051, 0x00000006, 0x000007ff, 0x000007fd, 0x00000000, 0x00050051, 0x00000006, 0x00000800, 0x000007fd, 0x00000001, 0x00050051, 0x00000006, 0x00000801, 0x000007fd, 0x00000002, 0x00070050, 0x00000017, 0x00000802, 0x000007ff, 0x00000800, 0x00000801, 0x000007fe, 0x0003003e, 0x000007d9, 0x00000802, 0x000200f9, 0x000007e3, 0x000200f8, 0x000007e3, 0x000200f9, 0x000007d8, 0x000200f8, 0x00000803, 0x00050041, 0x0000000f, 0x00000805, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000806, 0x00000805, 0x000500c7, 0x0000000e, 0x00000807, 0x00000806, 0x00000788, 0x000500ab, 0x00000048, 0x00000808, 0x00000807, 0x00000069, 0x000300f7, 0x0000080b, 0x00000000, 0x000400fa, 0x00000808, 0x0000080a, 0x00000813, 0x000200f8, 0x0000080a, 0x0004003d, 0x00000017, 0x0000080d, 0x000007cb, 0x0008004f, 0x0000000c, 0x0000080e, 0x0000080d, 0x0000080d, 0x00000000, 0x00000001, 0x00000002, 0x0003003e, 0x0000080c, 0x0000080e, 0x0004003d, 0x0000000e, 0x00000810, 0x0000054c, 0x0003003e, 0x0000080f, 0x00000810, 0x00060039, 0x0000000c, 0x00000811, 0x00000013, 0x0000080c, 0x0000080f, 0x0007000c, 0x0000000c, 0x00000812, 0x00000001, 0x00000028, 0x000004cc, 0x00000811, 0x0003003e, 0x00000809, 0x00000812, 0x000200f9, 0x0000080b, 0x000200f8, 0x00000813, 0x0004003d, 0x00000017, 0x00000814, 0x000007cb, 0x0008004f, 0x0000000c, 0x00000815, 0x00000814, 0x00000814, 0x00000000, 0x00000001, 0x00000002, 0x0003003e, 0x00000809, 0x00000815, 0x000200f9, 0x0000080b, 0x000200f8, 0x0000080b, 0x0004003d, 0x0000000c, 0x00000816, 0x00000809, 0x0003003e, 0x00000804, 0x00000816, 0x0004003d, 0x0000000c, 0x00000817, 0x00000804, 0x00050041, 0x00000007, 0x00000818, 0x000007cb, 0x00000109, 0x0004003d, 0x00000006, 0x00000819, 0x00000818, 0x0005008e, 0x0000000c, 0x0000081a, 0x00000817, 0x00000819, 0x00050041, 0x00000007, 0x0000081b, 0x000007cb, 0x00000109, 0x0004003d, 0x00000006, 0x0000081c, 0x0000081b, 0x00050051, 0x00000006, 0x0000081d, 0x0000081a, 0x00000000, 0x00050051, 0x00000006, 0x0000081e, 0x0000081a, 0x00000001, 0x00050051, 0x00000006, 0x0000081f, 0x0000081a, 0x00000002, 0x00070050, 0x00000017, 0x00000820, 0x0000081d, 0x0000081e, 0x0000081f, 0x0000081c, 0x0003003e, 0x000007d9, 0x00000820, 0x000200f9, 0x000007d8, 0x000200f8, 0x000007d8, 0x00050041, 0x0000000f, 0x00000821, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000822, 0x00000821, 0x000500c7, 0x0000000e, 0x00000824, 0x00000822, 0x00000823, 0x000500ab, 0x00000048, 0x00000825, 0x00000824, 0x00000069, 0x000300f7, 0x00000827, 0x00000000, 0x000400fa, 0x00000825, 0x00000826, 0x00000827, 0x000200f8, 0x00000826, 0x00050041, 0x0000000f, 0x00000828, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000829, 0x00000828, 0x000500c7, 0x0000000e, 0x0000082a, 0x00000829, 0x00000280, 0x000500ab, 0x00000048, 0x0000082b, 0x0000082a, 0x00000069, 0x000300f7, 0x0000082d, 0x00000000, 0x000400fa, 0x0000082b, 0x0000082c, 0x0000084b, 0x000200f8, 0x0000082c, 0x0004003d, 0x00000017, 0x0000082e, 0x000007d9, 0x0008004f, 0x0000000c, 0x0000082f, 0x0000082e, 0x0000082e, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x00000830, 0x0000057c, 0x0008004f, 0x0000000c, 0x00000831, 0x00000830, 0x00000830, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000000c, 0x00000832, 0x0000082f, 0x00000831, 0x00050041, 0x00000007, 0x00000833, 0x000007d9, 0x00000109, 0x0004003d, 0x00000006, 0x00000834, 0x00000833, 0x0004003d, 0x00000017, 0x00000835, 0x000007d9, 0x0008004f, 0x0000000c, 0x00000836, 0x00000835, 0x00000835, 0x00000000, 0x00000001, 0x00000002, 0x00060050, 0x0000000c, 0x00000837, 0x00000834, 0x00000834, 0x00000834, 0x00050083, 0x0000000c, 0x00000838, 0x00000837, 0x00000836, 0x0007000c, 0x0000000c, 0x00000839, 0x00000001, 0x00000028, 0x00000838, 0x000004cc, 0x00050041, 0x00000018, 0x0000083a, 0x0000052a, 0x00000349, 0x0004003d, 0x00000017, 0x0000083b, 0x0000083a, 0x0008004f, 0x0000000c, 0x0000083c, 0x0000083b, 0x0000083b, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000000c, 0x0000083d, 0x00000839, 0x0000083c, 0x00050041, 0x0000057d, 0x0000083e, 0x0000057c, 0x00000109, 0x0004003d, 0x00000006, 0x0000083f, 0x0000083e, 0x0005008e, 0x0000000c, 0x00000840, 0x0000083d, 0x0000083f, 0x00050081, 0x0000000c, 0x00000841, 0x00000832, 0x00000840, 0x00050041, 0x00000007, 0x00000842, 0x000007d9, 0x00000109, 0x0004003d, 0x00000006, 0x00000843, 0x00000842, 0x00050041, 0x0000057d, 0x00000844, 0x0000057c, 0x00000109, 0x0004003d, 0x00000006, 0x00000845, 0x00000844, 0x00050085, 0x00000006, 0x00000846, 0x00000843, 0x00000845, 0x00050051, 0x00000006, 0x00000847, 0x00000841, 0x00000000, 0x00050051, 0x00000006, 0x00000848, 0x00000841, 0x00000001, 0x00050051, 0x00000006, 0x00000849, 0x00000841, 0x00000002, 0x00070050, 0x00000017, 0x0000084a, 0x00000847, 0x00000848, 0x00000849, 0x00000846, 0x0003003e, 0x000007d9, 0x0000084a, 0x000200f9, 0x0000082d, 0x000200f8, 0x0000084b, 0x0004003d, 0x00000017, 0x0000084c, 0x000007d9, 0x0004003d, 0x00000017, 0x0000084d, 0x0000057c, 0x00050085, 0x00000017, 0x0000084e, 0x0000084c, 0x0000084d, 0x0003003e, 0x000007d9, 0x0000084e, 0x000200f9, 0x0000082d, 0x000200f8, 0x0000082d, 0x000200f9, 0x00000827, 0x000200f8, 0x00000827, 0x0004003d, 0x00000017, 0x00000850, 0x000007d9, 0x0003003e, 0x0000084f, 0x00000850, 0x00050041, 0x0000000f, 0x00000852, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000853, 0x00000852, 0x0003003e, 0x00000851, 0x00000853, 0x00050041, 0x00000018, 0x00000855, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x00000856, 0x00000855, 0x0003003e, 0x00000854, 0x00000856, 0x00050041, 0x00000018, 0x00000858, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x00000859, 0x00000858, 0x0003003e, 0x00000857, 0x00000859, 0x00050041, 0x00000018, 0x0000085b, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x0000085c, 0x0000085b, 0x0003003e, 0x0000085a, 0x0000085c, 0x00050041, 0x00000018, 0x0000085e, 0x0000052a, 0x000003c0, 0x0004003d, 0x00000017, 0x0000085f, 0x0000085e, 0x0003003e, 0x0000085d, 0x0000085f, 0x00050041, 0x00000018, 0x00000861, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x00000862, 0x00000861, 0x0003003e, 0x00000860, 0x00000862, 0x0004003d, 0x0000000e, 0x00000864, 0x0000054c, 0x0003003e, 0x00000863, 0x00000864, 0x000c0039, 0x00000017, 0x00000865, 0x00000043, 0x0000084f, 0x00000851, 0x00000854, 0x00000857, 0x0000085a, 0x0000085d, 0x00000860, 0x00000863, 0x0003003e, 0x000007d9, 0x00000865, 0x0004003d, 0x00000017, 0x00000866, 0x000007d9, 0x00060041, 0x00000007, 0x00000867, 0x0000052a, 0x00000349, 0x00000109, 0x0004003d, 0x00000006, 0x00000868, 0x00000867, 0x0005008e, 0x00000017, 0x00000869, 0x00000866, 0x00000868, 0x0003003e, 0x00000570, 0x00000869, 0x000200f9, 0x0000077e, 0x000200f8, 0x0000077e, 0x000200f9, 0x00000747, 0x000200f8, 0x00000747, 0x000200f9, 0x0000073f, 0x000200f8, 0x0000086a, 0x00050041, 0x0000000f, 0x0000086b, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x0000086c, 0x0000086b, 0x000500aa, 0x00000048, 0x0000086d, 0x0000086c, 0x000003c0, 0x000300f7, 0x0000086f, 0x00000000, 0x000400fa, 0x0000086d, 0x0000086e, 0x000008c6, 0x000200f8, 0x0000086e, 0x0004003d, 0x000005f6, 0x00000871, 0x000005f8, 0x0004003d, 0x00000015, 0x00000872, 0x0000058f, 0x00050057, 0x00000017, 0x00000873, 0x00000871, 0x00000872, 0x0003003e, 0x00000870, 0x00000873, 0x00050041, 0x00000007, 0x00000874, 0x00000870, 0x00000109, 0x0004003d, 0x00000006, 0x00000875, 0x00000874, 0x0003003e, 0x00000571, 0x00000875, 0x00050041, 0x0000000f, 0x00000876, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x00000877, 0x00000876, 0x000500c7, 0x0000000e, 0x00000878, 0x00000877, 0x00000234, 0x000500ab, 0x00000048, 0x00000879, 0x00000878, 0x00000069, 0x000300f7, 0x0000087b, 0x00000000, 0x000400fa, 0x00000879, 0x0000087a, 0x000008c1, 0x000200f8, 0x0000087a, 0x0004003d, 0x00000017, 0x0000087d, 0x00000870, 0x0003003e, 0x0000087c, 0x0000087d, 0x00050041, 0x0000000f, 0x0000087e, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x0000087f, 0x0000087e, 0x000500c7, 0x0000000e, 0x00000880, 0x0000087f, 0x00000788, 0x000500ab, 0x00000048, 0x00000881, 0x00000880, 0x00000069, 0x0004003d, 0x0000000e, 0x00000882, 0x0000054c, 0x000500ad, 0x00000048, 0x00000883, 0x00000882, 0x00000069, 0x000500a7, 0x00000048, 0x00000884, 0x00000881, 0x00000883, 0x000300f7, 0x00000886, 0x00000000, 0x000400fa, 0x00000884, 0x00000885, 0x00000886, 0x000200f8, 0x00000885, 0x00050041, 0x00000007, 0x00000888, 0x00000870, 0x00000109, 0x0004003d, 0x00000006, 0x00000889, 0x00000888, 0x0008000c, 0x00000006, 0x0000088a, 0x00000001, 0x0000002b, 0x00000889, 0x00000047, 0x0000004b, 0x0003003e, 0x00000887, 0x0000088a, 0x0004003d, 0x00000006, 0x0000088c, 0x00000887, 0x000500ba, 0x00000048, 0x0000088d, 0x0000088c, 0x000004be, 0x000300f7, 0x00000890, 0x00000000, 0x000400fa, 0x0000088d, 0x0000088f, 0x0000089b, 0x000200f8, 0x0000088f, 0x0004003d, 0x00000017, 0x00000891, 0x00000870, 0x0008004f, 0x0000000c, 0x00000892, 0x00000891, 0x00000891, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000893, 0x00000887, 0x00060050, 0x0000000c, 0x00000894, 0x00000893, 0x00000893, 0x00000893, 0x00050088, 0x0000000c, 0x00000895, 0x00000892, 0x00000894, 0x0008000c, 0x0000000c, 0x00000896, 0x00000001, 0x0000002b, 0x00000895, 0x000004cc, 0x0000079f, 0x0003003e, 0x00000897, 0x00000896, 0x0004003d, 0x0000000e, 0x00000899, 0x0000054c, 0x0003003e, 0x00000898, 0x00000899, 0x00060039, 0x0000000c, 0x0000089a, 0x00000013, 0x00000897, 0x00000898, 0x0003003e, 0x0000088e, 0x0000089a, 0x000200f9, 0x00000890, 0x000200f8, 0x0000089b, 0x0003003e, 0x0000088e, 0x000004cc, 0x000200f9, 0x00000890, 0x000200f8, 0x00000890, 0x0004003d, 0x0000000c, 0x0000089c, 0x0000088e, 0x0003003e, 0x0000088b, 0x0000089c, 0x0004003d, 0x0000000c, 0x0000089d, 0x0000088b, 0x0004003d, 0x00000006, 0x0000089e, 0x00000887, 0x0005008e, 0x0000000c, 0x0000089f, 0x0000089d, 0x0000089e, 0x0004003d, 0x00000006, 0x000008a0, 0x00000887, 0x00050051, 0x00000006, 0x000008a1, 0x0000089f, 0x00000000, 0x00050051, 0x00000006, 0x000008a2, 0x0000089f, 0x00000001, 0x00050051, 0x00000006, 0x000008a3, 0x0000089f, 0x00000002, 0x00070050, 0x00000017, 0x000008a4, 0x000008a1, 0x000008a2, 0x000008a3, 0x000008a0, 0x0003003e, 0x0000087c, 0x000008a4, 0x000200f9, 0x00000886, 0x000200f8, 0x00000886, 0x0004003d, 0x00000017, 0x000008a7, 0x0000087c, 0x0003003e, 0x000008a6, 0x000008a7, 0x00050041, 0x0000000f, 0x000008a9, 0x0000052a, 0x000000a9, 0x0004003d, 0x0000000e, 0x000008aa, 0x000008a9, 0x0003003e, 0x000008a8, 0x000008aa, 0x00050041, 0x00000018, 0x000008ac, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000008ad, 0x000008ac, 0x0003003e, 0x000008ab, 0x000008ad, 0x00050041, 0x00000018, 0x000008af, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000008b0, 0x000008af, 0x0003003e, 0x000008ae, 0x000008b0, 0x00050041, 0x00000018, 0x000008b2, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000008b3, 0x000008b2, 0x0003003e, 0x000008b1, 0x000008b3, 0x00050041, 0x00000018, 0x000008b5, 0x0000052a, 0x000003c0, 0x0004003d, 0x00000017, 0x000008b6, 0x000008b5, 0x0003003e, 0x000008b4, 0x000008b6, 0x00050041, 0x00000018, 0x000008b8, 0x0000052a, 0x000003e1, 0x0004003d, 0x00000017, 0x000008b9, 0x000008b8, 0x0003003e, 0x000008b7, 0x000008b9, 0x0004003d, 0x0000000e, 0x000008bb, 0x0000054c, 0x0003003e, 0x000008ba, 0x000008bb, 0x000c0039, 0x00000017, 0x000008bc, 0x00000043, 0x000008a6, 0x000008a8, 0x000008ab, 0x000008ae, 0x000008b1, 0x000008b4, 0x000008b7, 0x000008ba, 0x0003003e, 0x000008a5, 0x000008bc, 0x0004003d, 0x00000017, 0x000008bd, 0x000008a5, 0x00050041, 0x0000057d, 0x000008be, 0x0000057c, 0x00000109, 0x0004003d, 0x00000006, 0x000008bf, 0x000008be, 0x0005008e, 0x00000017, 0x000008c0, 0x000008bd, 0x000008bf, 0x0003003e, 0x00000570, 0x000008c0, 0x000200f9, 0x0000087b, 0x000200f8, 0x000008c1, 0x0004003d, 0x00000017, 0x000008c2, 0x0000057c, 0x00050041, 0x00000007, 0x000008c3, 0x00000870, 0x00000109, 0x0004003d, 0x00000006, 0x000008c4, 0x000008c3, 0x0005008e, 0x00000017, 0x000008c5, 0x000008c2, 0x000008c4, 0x0003003e, 0x00000570, 0x000008c5, 0x000200f9, 0x0000087b, 0x000200f8, 0x0000087b, 0x000200f9, 0x0000086f, 0x000200f8, 0x000008c6, 0x00050041, 0x0000000f, 0x000008c7, 0x0000052a, 0x00000069, 0x0004003d, 0x0000000e, 0x000008c8, 0x000008c7, 0x000500aa, 0x00000048, 0x000008c9, 0x000008c8, 0x000003e1, 0x000300f7, 0x000008cb, 0x00000000, 0x000400fa, 0x000008c9, 0x000008ca, 0x000008cb, 0x000200f8, 0x000008ca, 0x0004003d, 0x00000015, 0x000008ce, 0x0000058f, 0x0003003e, 0x000008cd, 0x000008ce, 0x00050041, 0x00000018, 0x000008d0, 0x0000052a, 0x0000029a, 0x0004003d, 0x00000017, 0x000008d1, 0x000008d0, 0x0003003e, 0x000008cf, 0x000008d1, 0x00050041, 0x00000018, 0x000008d3, 0x0000052a, 0x0000029d, 0x0004003d, 0x00000017, 0x000008d4, 0x000008d3, 0x0003003e, 0x000008d2, 0x000008d4, 0x00070039, 0x00000006, 0x000008d5, 0x0000001d, 0x000008cd, 0x000008cf, 0x000008d2, 0x0004003d, 0x00000006, 0x000008d6, 0x0000056c, 0x00050088, 0x00000006, 0x000008d7, 0x000008d5, 0x000008d6, 0x00050083, 0x00000006, 0x000008d8, 0x000000df, 0x000008d7, 0x0008000c, 0x00000006, 0x000008d9, 0x00000001, 0x0000002b, 0x000008d8, 0x00000047, 0x0000004b, 0x0003003e, 0x000008cc, 0x000008d9, 0x0004003d, 0x00000006, 0x000008da, 0x000008cc, 0x0003003e, 0x00000571, 0x000008da, 0x0004003d, 0x00000006, 0x000008db, 0x000008cc, 0x000500ba, 0x00000048, 0x000008dc, 0x000008db, 0x00000047, 0x000300f7, 0x000008de, 0x00000000, 0x000400fa, 0x000008dc, 0x000008dd, 0x000008de, 0x000200f8, 0x000008dd, 0x0004003d, 0x00000015, 0x000008e0, 0x0000058f, 0x00050041, 0x00000018, 0x000008e1, 0x0000052a, 0x000001a4, 0x0004003d, 0x00000017, 0x000008e2, 0x000008e1, 0x0007004f, 0x00000015, 0x000008e3, 0x000008e2, 0x000008e2, 0x00000000, 0x00000001, 0x00050083, 0x00000015, 0x000008e4, 0x000008e0, 0x000008e3, 0x0003003e, 0x000008df, 0x000008e4, 0x00050041, 0x00000007, 0x000008e6, 0x000008df, 0x00000072, 0x0004003d, 0x00000006, 0x000008e7, 0x000008e6, 0x0006000c, 0x00000006, 0x000008e8, 0x00000001, 0x00000004, 0x000008e7, 0x00050041, 0x00000007, 0x000008e9, 0x000008df, 0x00000077, 0x0004003d, 0x00000006, 0x000008ea, 0x000008e9, 0x0006000c, 0x00000006, 0x000008eb, 0x00000001, 0x00000004, 0x000008ea, 0x00050081, 0x00000006, 0x000008ec, 0x000008e8, 0x000008eb, 0x000500ba, 0x00000048, 0x000008ed, 0x000008ec, 0x000005f1, 0x000300f7, 0x000008f0, 0x00000000, 0x000400fa, 0x000008ed, 0x000008ef, 0x000008f8, 0x000200f8, 0x000008ef, 0x00050041, 0x00000007, 0x000008f1, 0x000008df, 0x00000077, 0x0004003d, 0x00000006, 0x000008f2, 0x000008f1, 0x00050041, 0x00000007, 0x000008f3, 0x000008df, 0x00000072, 0x0004003d, 0x00000006, 0x000008f4, 0x000008f3, 0x0007000c, 0x00000006, 0x000008f5, 0x00000001, 0x00000019, 0x000008f2, 0x000008f4, 0x00050085, 0x00000006, 0x000008f7, 0x000008f5, 0x000008f6, 0x0003003e, 0x000008ee, 0x000008f7, 0x000200f9, 0x000008f0, 0x000200f8, 0x000008f8, 0x0003003e, 0x000008ee, 0x00000047, 0x000200f9, 0x000008f0, 0x000200f8, 0x000008f0, 0x0004003d, 0x00000006, 0x000008f9, 0x000008ee, 0x0003003e, 0x000008e5, 0x000008f9, 0x0004003d, 0x00000006, 0x000008fa, 0x000008e5, 0x000500b8, 0x00000048, 0x000008fb, 0x000008fa, 0x00000047, 0x000300f7, 0x000008fd, 0x00000000, 0x000400fa, 0x000008fb, 0x000008fc, 0x000008fd, 0x000200f8, 0x000008fc, 0x0004003d, 0x00000006, 0x000008fe, 0x000008e5, 0x00050081, 0x00000006, 0x000008ff, 0x000008fe, 0x0000004b, 0x0003003e, 0x000008e5, 0x000008ff, 0x000200f9, 0x000008fd, 0x000200f8, 0x000008fd, 0x0004003d, 0x00000006, 0x00000901, 0x000008e5, 0x00060041, 0x00000007, 0x00000902, 0x0000052a, 0x000001a4, 0x0000007c, 0x0004003d, 0x00000006, 0x00000903, 0x00000902, 0x00050083, 0x00000006, 0x00000904, 0x00000901, 0x00000903, 0x00060041, 0x00000007, 0x00000905, 0x0000052a, 0x000001a4, 0x00000109, 0x0004003d, 0x00000006, 0x00000906, 0x00000905, 0x00050085, 0x00000006, 0x00000907, 0x00000904, 0x00000906, 0x0008000c, 0x00000006, 0x00000908, 0x00000001, 0x0000002b, 0x00000907, 0x00000047, 0x0000004b, 0x0003003e, 0x00000900, 0x00000908, 0x0004003d, 0x000005f6, 0x00000909, 0x000005f8, 0x0004003d, 0x00000006, 0x0000090a, 0x00000900, 0x00050085, 0x00000006, 0x0000090b, 0x0000090a, 0x000005fb, 0x00050081, 0x00000006, 0x0000090c, 0x0000090b, 0x000000df, 0x00050088, 0x00000006, 0x0000090d, 0x0000090c, 0x000005fe, 0x00060041, 0x00000007, 0x0000090e, 0x0000052a, 0x000003c0, 0x00000077, 0x0004003d, 0x00000006, 0x0000090f, 0x0000090e, 0x00050050, 0x00000015, 0x00000910, 0x0000090d, 0x0000090f, 0x00050057, 0x00000017, 0x00000911, 0x00000909, 0x00000910, 0x00060041, 0x00000007, 0x00000912, 0x0000052a, 0x000003c0, 0x00000072, 0x0004003d, 0x00000006, 0x00000913, 0x00000912, 0x0004003d, 0x00000006, 0x00000914, 0x000008cc, 0x00050085, 0x00000006, 0x00000915, 0x00000913, 0x00000914, 0x0005008e, 0x00000017, 0x00000916, 0x00000911, 0x00000915, 0x0003003e, 0x00000570, 0x00000916, 0x000200f9, 0x000008de, 0x000200f8, 0x000008de, 0x000200f9, 0x000008cb, 0x000200f8, 0x000008cb, 0x000200f9, 0x0000086f, 0x000200f8, 0x0000086f, 0x000200f9, 0x0000073f, 0x000200f8, 0x0000073f, 0x000200f9, 0x00000704, 0x000200f8, 0x00000704, 0x000200f9, 0x000006e0, 0x000200f8, 0x000006e0, 0x000200f9, 0x0000060e, 0x000200f8, 0x0000060e, 0x000200f9, 0x000005ca, 0x000200f8, 0x000005ca, 0x000200f9, 0x000005a7, 0x000200f8, 0x000005a7, 0x000200f9, 0x0000058c, 0x000200f8, 0x0000058c, 0x000200f9, 0x00000576, 0x000200f8, 0x00000576, 0x00060041, 0x00000550, 0x00000918, 0x0000054f, 0x000000a9, 0x00000072, 0x0004003d, 0x00000006, 0x00000919, 0x00000918, 0x00050081, 0x00000006, 0x0000091a, 0x00000919, 0x000000df, 0x0004006e, 0x0000000e, 0x0000091b, 0x0000091a, 0x0003003e, 0x00000917, 0x0000091b, 0x0004003d, 0x0000000e, 0x0000091c, 0x00000917, 0x000500aa, 0x00000048, 0x0000091d, 0x0000091c, 0x00000234, 0x000300f7, 0x0000091f, 0x00000000, 0x000400fa, 0x0000091d, 0x0000091e, 0x0000091f, 0x000200f8, 0x0000091e, 0x0004003d, 0x00000006, 0x00000920, 0x00000571, 0x0004003d, 0x00000006, 0x00000921, 0x0000055e, 0x00050085, 0x00000006, 0x00000922, 0x00000920, 0x00000921, 0x00070050, 0x00000017, 0x00000923, 0x00000047, 0x00000047, 0x00000047, 0x00000922, 0x0003003e, 0x0000056a, 0x00000923, 0x000100fd, 0x000200f8, 0x0000091f, 0x0004003d, 0x0000000e, 0x00000925, 0x00000917, 0x000500aa, 0x00000048, 0x00000926, 0x00000925, 0x00000082, 0x000300f7, 0x00000928, 0x00000000, 0x000400fa, 0x00000926, 0x00000927, 0x00000928, 0x000200f8, 0x00000927, 0x0004003d, 0x00000006, 0x00000929, 0x00000571, 0x00050041, 0x00000007, 0x0000092a, 0x00000570, 0x00000109, 0x0004003d, 0x00000006, 0x0000092b, 0x0000092a, 0x00050083, 0x00000006, 0x0000092c, 0x00000929, 0x0000092b, 0x0004003d, 0x00000006, 0x0000092d, 0x0000055e, 0x00050085, 0x00000006, 0x0000092e, 0x0000092c, 0x0000092d, 0x0007000c, 0x00000006, 0x0000092f, 0x00000001, 0x00000028, 0x00000047, 0x0000092e, 0x00070050, 0x00000017, 0x00000930, 0x00000047, 0x00000047, 0x00000047, 0x0000092f, 0x0003003e, 0x0000056a, 0x00000930, 0x000100fd, 0x000200f8, 0x00000928, 0x0004003d, 0x0000000e, 0x00000932, 0x00000917, 0x000500aa, 0x00000048, 0x00000933, 0x00000932, 0x000000a9, 0x000300f7, 0x00000935, 0x00000000, 0x000400fa, 0x00000933, 0x00000934, 0x00000935, 0x000200f8, 0x00000934, 0x0004003d, 0x00000017, 0x00000936, 0x00000570, 0x0008004f, 0x0000000c, 0x00000937, 0x00000936, 0x00000936, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000938, 0x0000055e, 0x0005008e, 0x0000000c, 0x00000939, 0x00000937, 0x00000938, 0x0004003d, 0x00000006, 0x0000093a, 0x00000571, 0x00050041, 0x00000007, 0x0000093b, 0x00000570, 0x00000109, 0x0004003d, 0x00000006, 0x0000093c, 0x0000093b, 0x00050083, 0x00000006, 0x0000093d, 0x0000093a, 0x0000093c, 0x0004003d, 0x00000006, 0x0000093e, 0x0000055e, 0x00050085, 0x00000006, 0x0000093f, 0x0000093d, 0x0000093e, 0x0007000c, 0x00000006, 0x00000940, 0x00000001, 0x00000028, 0x00000047, 0x0000093f, 0x00050051, 0x00000006, 0x00000941, 0x00000939, 0x00000000, 0x00050051, 0x00000006, 0x00000942, 0x00000939, 0x00000001, 0x00050051, 0x00000006, 0x00000943, 0x00000939, 0x00000002, 0x00070050, 0x00000017, 0x00000944, 0x00000941, 0x00000942, 0x00000943, 0x00000940, 0x0003003e, 0x0000056a, 0x00000944, 0x000100fd, 0x000200f8, 0x00000935, 0x0004003d, 0x00000017, 0x00000946, 0x00000570, 0x0004003d, 0x00000006, 0x00000947, 0x0000055e, 0x0005008e, 0x00000017, 0x00000948, 0x00000946, 0x00000947, 0x0003003e, 0x0000056a, 0x00000948, 0x000100fd, 0x00010038, 0x00050036, 0x00000006, 0x0000000a, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x00000009, 0x000200f8, 0x0000000b, 0x0004003b, 0x00000007, 0x00000045, 0x00000007, 0x0004003b, 0x00000007, 0x0000004d, 0x00000007, 0x0004003b, 0x00000007, 0x00000050, 0x00000007, 0x0004003b, 0x00000007, 0x00000054, 0x00000007, 0x0004003d, 0x00000006, 0x00000046, 0x00000009, 0x000500b8, 0x00000048, 0x00000049, 0x00000046, 0x00000047, 0x000600a9, 0x00000006, 0x0000004c, 0x00000049, 0x0000004a, 0x0000004b, 0x0003003e, 0x00000045, 0x0000004c, 0x0004003d, 0x00000006, 0x0000004e, 0x00000009, 0x0006000c, 0x00000006, 0x0000004f, 0x00000001, 0x00000004, 0x0000004e, 0x0003003e, 0x0000004d, 0x0000004f, 0x0004003d, 0x00000006, 0x00000051, 0x0000004d, 0x000500bc, 0x00000048, 0x00000053, 0x00000051, 0x00000052, 0x000300f7, 0x00000056, 0x00000000, 0x000400fa, 0x00000053, 0x00000055, 0x0000005a, 0x000200f8, 0x00000055, 0x0004003d, 0x00000006, 0x00000057, 0x0000004d, 0x00050088, 0x00000006, 0x00000059, 0x00000057, 0x00000058, 0x0003003e, 0x00000054, 0x00000059, 0x000200f9, 0x00000056, 0x000200f8, 0x0000005a, 0x0004003d, 0x00000006, 0x0000005b, 0x0000004d, 0x00050081, 0x00000006, 0x0000005d, 0x0000005b, 0x0000005c, 0x00050088, 0x00000006, 0x0000005f, 0x0000005d, 0x0000005e, 0x0007000c, 0x00000006, 0x00000061, 0x00000001, 0x0000001a, 0x0000005f, 0x00000060, 0x0003003e, 0x00000054, 0x00000061, 0x000200f9, 0x00000056, 0x000200f8, 0x00000056, 0x0004003d, 0x00000006, 0x00000062, 0x00000054, 0x0003003e, 0x00000050, 0x00000062, 0x0004003d, 0x00000006, 0x00000063, 0x00000045, 0x0004003d, 0x00000006, 0x00000064, 0x00000050, 0x00050085, 0x00000006, 0x00000065, 0x00000063, 0x00000064, 0x000200fe, 0x00000065, 0x00010038, 0x00050036, 0x0000000c, 0x00000013, 0x00000000, 0x00000010, 0x00030037, 0x0000000d, 0x00000011, 0x00030037, 0x0000000f, 0x00000012, 0x000200f8, 0x00000014, 0x0004003b, 0x0000000d, 0x0000006f, 0x00000007, 0x0004003b, 0x00000007, 0x00000070, 0x00000007, 0x0004003b, 0x00000007, 0x00000076, 0x00000007, 0x0004003b, 0x00000007, 0x0000007b, 0x00000007, 0x0004003d, 0x0000000e, 0x00000068, 0x00000012, 0x000500b3, 0x00000048, 0x0000006a, 0x00000068, 0x00000069, 0x000300f7, 0x0000006c, 0x00000000, 0x000400fa, 0x0000006a, 0x0000006b, 0x0000006c, 0x000200f8, 0x0000006b, 0x0004003d, 0x0000000c, 0x0000006d, 0x00000011, 0x000200fe, 0x0000006d, 0x000200f8, 0x0000006c, 0x00050041, 0x00000007, 0x00000073, 0x00000011, 0x00000072, 0x0004003d, 0x00000006, 0x00000074, 0x00000073, 0x0003003e, 0x00000070, 0x00000074, 0x00050039, 0x00000006, 0x00000075, 0x0000000a, 0x00000070, 0x00050041, 0x00000007, 0x00000078, 0x00000011, 0x00000077, 0x0004003d, 0x00000006, 0x00000079, 0x00000078, 0x0003003e, 0x00000076, 0x00000079, 0x00050039, 0x00000006, 0x0000007a, 0x0000000a, 0x00000076, 0x00050041, 0x00000007, 0x0000007d, 0x00000011, 0x0000007c, 0x0004003d, 0x00000006, 0x0000007e, 0x0000007d, 0x0003003e, 0x0000007b, 0x0000007e, 0x00050039, 0x00000006, 0x0000007f, 0x0000000a, 0x0000007b, 0x00060050, 0x0000000c, 0x00000080, 0x00000075, 0x0000007a, 0x0000007f, 0x0003003e, 0x0000006f, 0x00000080, 0x0004003d, 0x0000000e, 0x00000081, 0x00000012, 0x000500aa, 0x00000048, 0x00000083, 0x00000081, 0x00000082, 0x000300f7, 0x00000085, 0x00000000, 0x000400fa, 0x00000083, 0x00000084, 0x00000085, 0x000200f8, 0x00000084, 0x00050041, 0x00000007, 0x00000087, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x00000088, 0x00000087, 0x00050085, 0x00000006, 0x00000089, 0x00000086, 0x00000088, 0x00050041, 0x00000007, 0x0000008b, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x0000008c, 0x0000008b, 0x00050085, 0x00000006, 0x0000008d, 0x0000008a, 0x0000008c, 0x00050081, 0x00000006, 0x0000008e, 0x00000089, 0x0000008d, 0x00050041, 0x00000007, 0x00000090, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x00000091, 0x00000090, 0x00050085, 0x00000006, 0x00000092, 0x0000008f, 0x00000091, 0x00050041, 0x00000007, 0x00000094, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x00000095, 0x00000094, 0x00050085, 0x00000006, 0x00000096, 0x00000093, 0x00000095, 0x00050081, 0x00000006, 0x00000097, 0x00000092, 0x00000096, 0x00050041, 0x00000007, 0x00000099, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x0000009a, 0x00000099, 0x00050085, 0x00000006, 0x0000009b, 0x00000098, 0x0000009a, 0x00050041, 0x00000007, 0x0000009d, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x0000009e, 0x0000009d, 0x00050085, 0x00000006, 0x0000009f, 0x0000009c, 0x0000009e, 0x00050081, 0x00000006, 0x000000a0, 0x0000009b, 0x0000009f, 0x00050041, 0x00000007, 0x000000a2, 0x0000006f, 0x0000007c, 0x0004003d, 0x00000006, 0x000000a3, 0x000000a2, 0x00050085, 0x00000006, 0x000000a4, 0x000000a1, 0x000000a3, 0x00050081, 0x00000006, 0x000000a5, 0x000000a0, 0x000000a4, 0x00060050, 0x0000000c, 0x000000a6, 0x0000008e, 0x00000097, 0x000000a5, 0x000200fe, 0x000000a6, 0x000200f8, 0x00000085, 0x0004003d, 0x0000000e, 0x000000a8, 0x00000012, 0x000500aa, 0x00000048, 0x000000aa, 0x000000a8, 0x000000a9, 0x000300f7, 0x000000ac, 0x00000000, 0x000400fa, 0x000000aa, 0x000000ab, 0x000000ac, 0x000200f8, 0x000000ab, 0x00050041, 0x00000007, 0x000000ae, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x000000af, 0x000000ae, 0x00050085, 0x00000006, 0x000000b0, 0x000000ad, 0x000000af, 0x00050041, 0x00000007, 0x000000b2, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x000000b3, 0x000000b2, 0x00050085, 0x00000006, 0x000000b4, 0x000000b1, 0x000000b3, 0x00050081, 0x00000006, 0x000000b5, 0x000000b0, 0x000000b4, 0x00050041, 0x00000007, 0x000000b7, 0x0000006f, 0x0000007c, 0x0004003d, 0x00000006, 0x000000b8, 0x000000b7, 0x00050085, 0x00000006, 0x000000b9, 0x000000b6, 0x000000b8, 0x00050081, 0x00000006, 0x000000ba, 0x000000b5, 0x000000b9, 0x00050041, 0x00000007, 0x000000bc, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x000000bd, 0x000000bc, 0x00050085, 0x00000006, 0x000000be, 0x000000bb, 0x000000bd, 0x00050041, 0x00000007, 0x000000c0, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x000000c1, 0x000000c0, 0x00050085, 0x00000006, 0x000000c2, 0x000000bf, 0x000000c1, 0x00050081, 0x00000006, 0x000000c3, 0x000000be, 0x000000c2, 0x00050041, 0x00000007, 0x000000c5, 0x0000006f, 0x0000007c, 0x0004003d, 0x00000006, 0x000000c6, 0x000000c5, 0x00050085, 0x00000006, 0x000000c7, 0x000000c4, 0x000000c6, 0x00050081, 0x00000006, 0x000000c8, 0x000000c3, 0x000000c7, 0x00050041, 0x00000007, 0x000000ca, 0x0000006f, 0x00000072, 0x0004003d, 0x00000006, 0x000000cb, 0x000000ca, 0x00050085, 0x00000006, 0x000000cc, 0x000000c9, 0x000000cb, 0x00050041, 0x00000007, 0x000000ce, 0x0000006f, 0x00000077, 0x0004003d, 0x00000006, 0x000000cf, 0x000000ce, 0x00050085, 0x00000006, 0x000000d0, 0x000000cd, 0x000000cf, 0x00050081, 0x00000006, 0x000000d1, 0x000000cc, 0x000000d0, 0x00050041, 0x00000007, 0x000000d3, 0x0000006f, 0x0000007c, 0x0004003d, 0x00000006, 0x000000d4, 0x000000d3, 0x00050085, 0x00000006, 0x000000d5, 0x000000d2, 0x000000d4, 0x00050081, 0x00000006, 0x000000d6, 0x000000d1, 0x000000d5, 0x00060050, 0x0000000c, 0x000000d7, 0x000000ba, 0x000000c8, 0x000000d6, 0x000200fe, 0x000000d7, 0x000200f8, 0x000000ac, 0x0004003d, 0x0000000c, 0x000000d9, 0x0000006f, 0x000200fe, 0x000000d9, 0x00010038, 0x00050036, 0x00000006, 0x0000001d, 0x00000000, 0x00000019, 0x00030037, 0x00000016, 0x0000001a, 0x00030037, 0x00000018, 0x0000001b, 0x00030037, 0x00000018, 0x0000001c, 0x000200f8, 0x0000001e, 0x0004003b, 0x00000016, 0x000000dc, 0x00000007, 0x0004003b, 0x00000016, 0x000000e3, 0x00000007, 0x0004003b, 0x00000016, 0x000000e8, 0x00000007, 0x0004003b, 0x00000007, 0x000000ec, 0x00000007, 0x0004003b, 0x00000007, 0x000000f0, 0x00000007, 0x0004003b, 0x00000007, 0x000000f6, 0x00000007, 0x0004003b, 0x00000007, 0x00000103, 0x00000007, 0x0004003b, 0x00000016, 0x00000115, 0x00000007, 0x0004003d, 0x00000017, 0x000000dd, 0x0000001b, 0x0007004f, 0x00000015, 0x000000de, 0x000000dd, 0x000000dd, 0x00000002, 0x00000003, 0x0005008e, 0x00000015, 0x000000e0, 0x000000de, 0x000000df, 0x0007000c, 0x00000015, 0x000000e2, 0x00000001, 0x00000028, 0x000000e0, 0x000000e1, 0x0003003e, 0x000000dc, 0x000000e2, 0x0004003d, 0x00000017, 0x000000e4, 0x0000001b, 0x0007004f, 0x00000015, 0x000000e5, 0x000000e4, 0x000000e4, 0x00000000, 0x00000001, 0x0004003d, 0x00000015, 0x000000e6, 0x000000dc, 0x00050081, 0x00000015, 0x000000e7, 0x000000e5, 0x000000e6, 0x0003003e, 0x000000e3, 0x000000e7, 0x0004003d, 0x00000015, 0x000000e9, 0x0000001a, 0x0004003d, 0x00000015, 0x000000ea, 0x000000e3, 0x00050083, 0x00000015, 0x000000eb, 0x000000e9, 0x000000ea, 0x0003003e, 0x000000e8, 0x000000eb, 0x00050041, 0x00000007, 0x000000ed, 0x000000e8, 0x00000077, 0x0004003d, 0x00000006, 0x000000ee, 0x000000ed, 0x000500b8, 0x00000048, 0x000000ef, 0x000000ee, 0x00000047, 0x000300f7, 0x000000f2, 0x00000000, 0x000400fa, 0x000000ef, 0x000000f1, 0x000000ff, 0x000200f8, 0x000000f1, 0x00050041, 0x00000007, 0x000000f3, 0x000000e8, 0x00000072, 0x0004003d, 0x00000006, 0x000000f4, 0x000000f3, 0x000500b8, 0x00000048, 0x000000f5, 0x000000f4, 0x00000047, 0x000300f7, 0x000000f8, 0x00000000, 0x000400fa, 0x000000f5, 0x000000f7, 0x000000fb, 0x000200f8, 0x000000f7, 0x00050041, 0x00000007, 0x000000f9, 0x0000001c, 0x00000072, 0x0004003d, 0x00000006, 0x000000fa, 0x000000f9, 0x0003003e, 0x000000f6, 0x000000fa, 0x000200f9, 0x000000f8, 0x000200f8, 0x000000fb, 0x00050041, 0x00000007, 0x000000fc, 0x0000001c, 0x00000077, 0x0004003d, 0x00000006, 0x000000fd, 0x000000fc, 0x0003003e, 0x000000f6, 0x000000fd, 0x000200f9, 0x000000f8, 0x000200f8, 0x000000f8, 0x0004003d, 0x00000006, 0x000000fe, 0x000000f6, 0x0003003e, 0x000000f0, 0x000000fe, 0x000200f9, 0x000000f2, 0x000200f8, 0x000000ff, 0x00050041, 0x00000007, 0x00000100, 0x000000e8, 0x00000072, 0x0004003d, 0x00000006, 0x00000101, 0x00000100, 0x000500be, 0x00000048, 0x00000102, 0x00000101, 0x00000047, 0x000300f7, 0x00000105, 0x00000000, 0x000400fa, 0x00000102, 0x00000104, 0x00000108, 0x000200f8, 0x00000104, 0x00050041, 0x00000007, 0x00000106, 0x0000001c, 0x0000007c, 0x0004003d, 0x00000006, 0x00000107, 0x00000106, 0x0003003e, 0x00000103, 0x00000107, 0x000200f9, 0x00000105, 0x000200f8, 0x00000108, 0x00050041, 0x00000007, 0x0000010a, 0x0000001c, 0x00000109, 0x0004003d, 0x00000006, 0x0000010b, 0x0000010a, 0x0003003e, 0x00000103, 0x0000010b, 0x000200f9, 0x00000105, 0x000200f8, 0x00000105, 0x0004003d, 0x00000006, 0x0000010c, 0x00000103, 0x0003003e, 0x000000f0, 0x0000010c, 0x000200f9, 0x000000f2, 0x000200f8, 0x000000f2, 0x0004003d, 0x00000006, 0x0000010d, 0x000000f0, 0x0003003e, 0x000000ec, 0x0000010d, 0x0004003d, 0x00000006, 0x0000010e, 0x000000ec, 0x00050041, 0x00000007, 0x0000010f, 0x000000dc, 0x00000072, 0x0004003d, 0x00000006, 0x00000110, 0x0000010f, 0x00050041, 0x00000007, 0x00000111, 0x000000dc, 0x00000077, 0x0004003d, 0x00000006, 0x00000112, 0x00000111, 0x0007000c, 0x00000006, 0x00000113, 0x00000001, 0x00000025, 0x00000110, 0x00000112, 0x0008000c, 0x00000006, 0x00000114, 0x00000001, 0x0000002b, 0x0000010e, 0x00000047, 0x00000113, 0x0003003e, 0x000000ec, 0x00000114, 0x0004003d, 0x00000015, 0x00000116, 0x000000e8, 0x0006000c, 0x00000015, 0x00000117, 0x00000001, 0x00000004, 0x00000116, 0x0004003d, 0x00000015, 0x00000118, 0x000000dc, 0x00050083, 0x00000015, 0x00000119, 0x00000117, 0x00000118, 0x0004003d, 0x00000006, 0x0000011a, 0x000000ec, 0x00050050, 0x00000015, 0x0000011b, 0x0000011a, 0x0000011a, 0x00050081, 0x00000015, 0x0000011c, 0x00000119, 0x0000011b, 0x0003003e, 0x00000115, 0x0000011c, 0x00050041, 0x00000007, 0x0000011d, 0x00000115, 0x00000072, 0x0004003d, 0x00000006, 0x0000011e, 0x0000011d, 0x00050041, 0x00000007, 0x0000011f, 0x00000115, 0x00000077, 0x0004003d, 0x00000006, 0x00000120, 0x0000011f, 0x0007000c, 0x00000006, 0x00000121, 0x00000001, 0x00000028, 0x0000011e, 0x00000120, 0x0007000c, 0x00000006, 0x00000122, 0x00000001, 0x00000025, 0x00000121, 0x00000047, 0x0004003d, 0x00000015, 0x00000123, 0x00000115, 0x00050050, 0x00000015, 0x00000124, 0x00000047, 0x00000047, 0x0007000c, 0x00000015, 0x00000125, 0x00000001, 0x00000028, 0x00000123, 0x00000124, 0x0006000c, 0x00000006, 0x00000126, 0x00000001, 0x00000042, 0x00000125, 0x00050081, 0x00000006, 0x00000127, 0x00000122, 0x00000126, 0x0004003d, 0x00000006, 0x00000128, 0x000000ec, 0x00050083, 0x00000006, 0x00000129, 0x00000127, 0x00000128, 0x000200fe, 0x00000129, 0x00010038, 0x00050036, 0x00000006, 0x00000020, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x0000001f, 0x000200f8, 0x00000021, 0x0004003b, 0x00000007, 0x0000012c, 0x00000007, 0x0004003b, 0x00000007, 0x0000012f, 0x00000007, 0x0004003b, 0x00000007, 0x00000132, 0x00000007, 0x0004003b, 0x00000007, 0x00000143, 0x00000007, 0x0004003d, 0x00000006, 0x0000012d, 0x0000001f, 0x0006000c, 0x00000006, 0x0000012e, 0x00000001, 0x00000006, 0x0000012d, 0x0003003e, 0x0000012c, 0x0000012e, 0x0004003d, 0x00000006, 0x00000130, 0x0000001f, 0x0006000c, 0x00000006, 0x00000131, 0x00000001, 0x00000004, 0x00000130, 0x0003003e, 0x0000012f, 0x00000131, 0x0004003d, 0x00000006, 0x00000137, 0x0000012f, 0x00050085, 0x00000006, 0x00000138, 0x00000136, 0x00000137, 0x00050081, 0x00000006, 0x00000139, 0x00000135, 0x00000138, 0x0004003d, 0x00000006, 0x0000013a, 0x0000012f, 0x00050085, 0x00000006, 0x0000013b, 0x00000139, 0x0000013a, 0x00050081, 0x00000006, 0x0000013c, 0x00000134, 0x0000013b, 0x0004003d, 0x00000006, 0x0000013d, 0x0000012f, 0x00050085, 0x00000006, 0x0000013e, 0x0000013c, 0x0000013d, 0x00050081, 0x00000006, 0x0000013f, 0x00000133, 0x0000013e, 0x0004003d, 0x00000006, 0x00000140, 0x0000012f, 0x00050085, 0x00000006, 0x00000141, 0x0000013f, 0x00000140, 0x00050081, 0x00000006, 0x00000142, 0x0000004b, 0x00000141, 0x0003003e, 0x00000132, 0x00000142, 0x0004003d, 0x00000006, 0x00000144, 0x00000132, 0x0004003d, 0x00000006, 0x00000145, 0x00000132, 0x00050085, 0x00000006, 0x00000146, 0x00000144, 0x00000145, 0x0003003e, 0x00000143, 0x00000146, 0x0004003d, 0x00000006, 0x00000147, 0x0000012c, 0x0004003d, 0x00000006, 0x00000148, 0x00000143, 0x0004003d, 0x00000006, 0x00000149, 0x00000143, 0x00050085, 0x00000006, 0x0000014a, 0x00000148, 0x00000149, 0x00050088, 0x00000006, 0x0000014b, 0x0000004b, 0x0000014a, 0x00050083, 0x00000006, 0x0000014c, 0x0000004b, 0x0000014b, 0x00050085, 0x00000006, 0x0000014d, 0x00000147, 0x0000014c, 0x000200fe, 0x0000014d, 0x00010038, 0x00050036, 0x00000006, 0x0000002b, 0x00000000, 0x00000022, 0x00030037, 0x00000016, 0x00000023, 0x00030037, 0x00000007, 0x00000024, 0x00030037, 0x0000000f, 0x00000025, 0x00030037, 0x00000018, 0x00000026, 0x00030037, 0x00000018, 0x00000027, 0x00030037, 0x00000007, 0x00000028, 0x00030037, 0x00000018, 0x00000029, 0x00030037, 0x00000018, 0x0000002a, 0x000200f8, 0x0000002c, 0x0004003b, 0x00000007, 0x00000150, 0x00000007, 0x0004003b, 0x00000007, 0x00000154, 0x00000007, 0x0004003b, 0x00000016, 0x0000015a, 0x00000007, 0x0004003b, 0x00000018, 0x0000015c, 0x00000007, 0x0004003b, 0x00000018, 0x0000015e, 0x00000007, 0x0004003b, 0x00000016, 0x00000166, 0x00000007, 0x0004003b, 0x00000016, 0x0000016b, 0x00000007, 0x0004003b, 0x00000007, 0x00000172, 0x00000007, 0x0004003b, 0x00000007, 0x0000017d, 0x00000007, 0x0004003b, 0x00000007, 0x0000018b, 0x00000007, 0x0004003b, 0x00000007, 0x00000190, 0x00000007, 0x0004003b, 0x00000007, 0x00000196, 0x00000007, 0x0004003b, 0x00000007, 0x0000019c, 0x00000007, 0x0004003b, 0x0000000f, 0x0000019d, 0x00000007, 0x0004003b, 0x00000007, 0x000001a6, 0x00000007, 0x0004003b, 0x00000007, 0x000001ae, 0x00000007, 0x0004003b, 0x00000007, 0x000001b1, 0x00000007, 0x0004003b, 0x00000007, 0x000001b4, 0x00000007, 0x0004003b, 0x00000007, 0x000001bf, 0x00000007, 0x0004003b, 0x00000007, 0x000001cb, 0x00000007, 0x0004003b, 0x00000007, 0x000001e1, 0x00000007, 0x0004003b, 0x00000007, 0x000001e4, 0x00000007, 0x0004003b, 0x00000007, 0x000001ef, 0x00000007, 0x0004003b, 0x00000007, 0x000001fa, 0x00000007, 0x0004003b, 0x00000007, 0x0000020f, 0x00000007, 0x0004003b, 0x00000007, 0x00000216, 0x00000007, 0x0004003b, 0x00000007, 0x0000021e, 0x00000007, 0x0004003b, 0x00000007, 0x00000222, 0x00000007, 0x0004003b, 0x00000016, 0x00000243, 0x00000007, 0x0004003b, 0x00000018, 0x00000245, 0x00000007, 0x0004003b, 0x00000018, 0x00000247, 0x00000007, 0x0004003b, 0x00000007, 0x00000255, 0x00000007, 0x0004003b, 0x00000016, 0x00000256, 0x00000007, 0x0004003b, 0x00000018, 0x00000258, 0x00000007, 0x0004003b, 0x00000018, 0x0000025a, 0x00000007, 0x0004003b, 0x00000016, 0x00000268, 0x00000007, 0x0004003b, 0x00000018, 0x0000026a, 0x00000007, 0x0004003b, 0x00000018, 0x0000026c, 0x00000007, 0x0004003d, 0x00000006, 0x00000151, 0x00000024, 0x0007000c, 0x00000006, 0x00000153, 0x00000001, 0x00000028, 0x00000151, 0x00000152, 0x0003003e, 0x00000150, 0x00000153, 0x0003003e, 0x00000154, 0x00000047, 0x0004003d, 0x00000006, 0x00000155, 0x00000028, 0x000500bc, 0x00000048, 0x00000157, 0x00000155, 0x00000156, 0x000300f7, 0x00000159, 0x00000000, 0x000400fa, 0x00000157, 0x00000158, 0x00000165, 0x000200f8, 0x00000158, 0x0004003d, 0x00000015, 0x0000015b, 0x00000023, 0x0003003e, 0x0000015a, 0x0000015b, 0x0004003d, 0x00000017, 0x0000015d, 0x00000026, 0x0003003e, 0x0000015c, 0x0000015d, 0x0004003d, 0x00000017, 0x0000015f, 0x00000027, 0x0003003e, 0x0000015e, 0x0000015f, 0x00070039, 0x00000006, 0x00000160, 0x0000001d, 0x0000015a, 0x0000015c, 0x0000015e, 0x0004003d, 0x00000006, 0x00000161, 0x00000150, 0x00050088, 0x00000006, 0x00000162, 0x00000160, 0x00000161, 0x00050083, 0x00000006, 0x00000163, 0x000000df, 0x00000162, 0x0008000c, 0x00000006, 0x00000164, 0x00000001, 0x0000002b, 0x00000163, 0x00000047, 0x0000004b, 0x0003003e, 0x00000154, 0x00000164, 0x000200f9, 0x00000159, 0x000200f8, 0x00000165, 0x0004003d, 0x00000017, 0x00000167, 0x00000026, 0x0007004f, 0x00000015, 0x00000168, 0x00000167, 0x00000167, 0x00000002, 0x00000003, 0x0005008e, 0x00000015, 0x00000169, 0x00000168, 0x000000df, 0x0007000c, 0x00000015, 0x0000016a, 0x00000001, 0x00000028, 0x00000169, 0x000000e1, 0x0003003e, 0x00000166, 0x0000016a, 0x0004003d, 0x00000015, 0x0000016c, 0x00000023, 0x0004003d, 0x00000017, 0x0000016d, 0x00000026, 0x0007004f, 0x00000015, 0x0000016e, 0x0000016d, 0x0000016d, 0x00000000, 0x00000001, 0x0004003d, 0x00000015, 0x0000016f, 0x00000166, 0x00050081, 0x00000015, 0x00000170, 0x0000016e, 0x0000016f, 0x00050083, 0x00000015, 0x00000171, 0x0000016c, 0x00000170, 0x0003003e, 0x0000016b, 0x00000171, 0x00050041, 0x00000007, 0x00000173, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x00000174, 0x00000173, 0x0004007f, 0x00000006, 0x00000175, 0x00000174, 0x00050041, 0x00000007, 0x00000176, 0x0000016b, 0x00000077, 0x0004003d, 0x00000006, 0x00000177, 0x00000176, 0x0004003d, 0x00000006, 0x00000179, 0x00000028, 0x00050085, 0x00000006, 0x0000017a, 0x00000178, 0x00000179, 0x00050083, 0x00000006, 0x0000017b, 0x00000177, 0x0000017a, 0x0007000c, 0x00000006, 0x0000017c, 0x00000001, 0x00000028, 0x00000175, 0x0000017b, 0x0003003e, 0x00000172, 0x0000017c, 0x00050041, 0x00000007, 0x0000017e, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x0000017f, 0x0000017e, 0x00050041, 0x00000007, 0x00000180, 0x0000016b, 0x00000077, 0x0004003d, 0x00000006, 0x00000181, 0x00000180, 0x0004003d, 0x00000006, 0x00000182, 0x00000028, 0x00050085, 0x00000006, 0x00000183, 0x00000178, 0x00000182, 0x00050081, 0x00000006, 0x00000184, 0x00000181, 0x00000183, 0x0007000c, 0x00000006, 0x00000185, 0x00000001, 0x00000025, 0x0000017f, 0x00000184, 0x0003003e, 0x0000017d, 0x00000185, 0x0004003d, 0x00000006, 0x00000186, 0x0000017d, 0x0004003d, 0x00000006, 0x00000187, 0x00000172, 0x000500ba, 0x00000048, 0x00000188, 0x00000186, 0x00000187, 0x000300f7, 0x0000018a, 0x00000000, 0x000400fa, 0x00000188, 0x00000189, 0x0000018a, 0x000200f8, 0x00000189, 0x0004003d, 0x00000006, 0x0000018d, 0x00000028, 0x00050085, 0x00000006, 0x0000018e, 0x0000018c, 0x0000018d, 0x00050088, 0x00000006, 0x0000018f, 0x0000004b, 0x0000018e, 0x0003003e, 0x0000018b, 0x0000018f, 0x00050041, 0x00000007, 0x00000191, 0x00000166, 0x00000072, 0x0004003d, 0x00000006, 0x00000192, 0x00000191, 0x00050041, 0x00000007, 0x00000193, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x00000194, 0x00000193, 0x0007000c, 0x00000006, 0x00000195, 0x00000001, 0x00000025, 0x00000192, 0x00000194, 0x0003003e, 0x00000190, 0x00000195, 0x0004003d, 0x00000006, 0x00000197, 0x0000017d, 0x0004003d, 0x00000006, 0x00000198, 0x00000172, 0x00050083, 0x00000006, 0x00000199, 0x00000197, 0x00000198, 0x00050088, 0x00000006, 0x0000019b, 0x00000199, 0x0000019a, 0x0003003e, 0x00000196, 0x0000019b, 0x0003003e, 0x0000019c, 0x00000047, 0x0003003e, 0x0000019d, 0x00000069, 0x000200f9, 0x0000019e, 0x000200f8, 0x0000019e, 0x000400f6, 0x000001a0, 0x000001a1, 0x00000000, 0x000200f9, 0x000001a2, 0x000200f8, 0x000001a2, 0x0004003d, 0x0000000e, 0x000001a3, 0x0000019d, 0x000500b1, 0x00000048, 0x000001a5, 0x000001a3, 0x000001a4, 0x000400fa, 0x000001a5, 0x0000019f, 0x000001a0, 0x000200f8, 0x0000019f, 0x0004003d, 0x00000006, 0x000001a7, 0x00000172, 0x0004003d, 0x0000000e, 0x000001a8, 0x0000019d, 0x0004006f, 0x00000006, 0x000001a9, 0x000001a8, 0x00050081, 0x00000006, 0x000001aa, 0x000001a9, 0x000000df, 0x0004003d, 0x00000006, 0x000001ab, 0x00000196, 0x00050085, 0x00000006, 0x000001ac, 0x000001aa, 0x000001ab, 0x00050081, 0x00000006, 0x000001ad, 0x000001a7, 0x000001ac, 0x0003003e, 0x000001a6, 0x000001ad, 0x0004003d, 0x00000006, 0x000001af, 0x000001a6, 0x0006000c, 0x00000006, 0x000001b0, 0x00000001, 0x00000004, 0x000001af, 0x0003003e, 0x000001ae, 0x000001b0, 0x0004003d, 0x00000006, 0x000001b2, 0x000001a6, 0x000500b8, 0x00000048, 0x000001b3, 0x000001b2, 0x00000047, 0x000300f7, 0x000001b6, 0x00000000, 0x000400fa, 0x000001b3, 0x000001b5, 0x000001b9, 0x000200f8, 0x000001b5, 0x00050041, 0x00000007, 0x000001b7, 0x00000027, 0x00000072, 0x0004003d, 0x00000006, 0x000001b8, 0x000001b7, 0x0003003e, 0x000001b4, 0x000001b8, 0x000200f9, 0x000001b6, 0x000200f8, 0x000001b9, 0x00050041, 0x00000007, 0x000001ba, 0x00000027, 0x00000109, 0x0004003d, 0x00000006, 0x000001bb, 0x000001ba, 0x0003003e, 0x000001b4, 0x000001bb, 0x000200f9, 0x000001b6, 0x000200f8, 0x000001b6, 0x0004003d, 0x00000006, 0x000001bc, 0x000001b4, 0x0004003d, 0x00000006, 0x000001bd, 0x00000190, 0x0008000c, 0x00000006, 0x000001be, 0x00000001, 0x0000002b, 0x000001bc, 0x00000047, 0x000001bd, 0x0003003e, 0x000001b1, 0x000001be, 0x00050041, 0x00000007, 0x000001c0, 0x00000166, 0x00000072, 0x0004003d, 0x00000006, 0x000001c1, 0x000001c0, 0x0004007f, 0x00000006, 0x000001c2, 0x000001c1, 0x0003003e, 0x000001bf, 0x000001c2, 0x0004003d, 0x00000006, 0x000001c3, 0x000001ae, 0x00050041, 0x00000007, 0x000001c4, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x000001c5, 0x000001c4, 0x0004003d, 0x00000006, 0x000001c6, 0x000001b1, 0x00050083, 0x00000006, 0x000001c7, 0x000001c5, 0x000001c6, 0x000500ba, 0x00000048, 0x000001c8, 0x000001c3, 0x000001c7, 0x000300f7, 0x000001ca, 0x00000000, 0x000400fa, 0x000001c8, 0x000001c9, 0x000001ca, 0x000200f8, 0x000001c9, 0x0004003d, 0x00000006, 0x000001cc, 0x000001ae, 0x00050041, 0x00000007, 0x000001cd, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x000001ce, 0x000001cd, 0x0004003d, 0x00000006, 0x000001cf, 0x000001b1, 0x00050083, 0x00000006, 0x000001d0, 0x000001ce, 0x000001cf, 0x00050083, 0x00000006, 0x000001d1, 0x000001cc, 0x000001d0, 0x0003003e, 0x000001cb, 0x000001d1, 0x00050041, 0x00000007, 0x000001d2, 0x00000166, 0x00000072, 0x0004003d, 0x00000006, 0x000001d3, 0x000001d2, 0x0004003d, 0x00000006, 0x000001d4, 0x000001b1, 0x00050083, 0x00000006, 0x000001d5, 0x000001d3, 0x000001d4, 0x0004003d, 0x00000006, 0x000001d6, 0x000001b1, 0x0004003d, 0x00000006, 0x000001d7, 0x000001b1, 0x00050085, 0x00000006, 0x000001d8, 0x000001d6, 0x000001d7, 0x0004003d, 0x00000006, 0x000001d9, 0x000001cb, 0x0004003d, 0x00000006, 0x000001da, 0x000001cb, 0x00050085, 0x00000006, 0x000001db, 0x000001d9, 0x000001da, 0x00050083, 0x00000006, 0x000001dc, 0x000001d8, 0x000001db, 0x0007000c, 0x00000006, 0x000001dd, 0x00000001, 0x00000028, 0x00000047, 0x000001dc, 0x0006000c, 0x00000006, 0x000001de, 0x00000001, 0x0000001f, 0x000001dd, 0x00050081, 0x00000006, 0x000001df, 0x000001d5, 0x000001de, 0x0004007f, 0x00000006, 0x000001e0, 0x000001df, 0x0003003e, 0x000001bf, 0x000001e0, 0x000200f9, 0x000001ca, 0x000200f8, 0x000001ca, 0x0004003d, 0x00000006, 0x000001e2, 0x000001a6, 0x000500b8, 0x00000048, 0x000001e3, 0x000001e2, 0x00000047, 0x000300f7, 0x000001e6, 0x00000000, 0x000400fa, 0x000001e3, 0x000001e5, 0x000001e9, 0x000200f8, 0x000001e5, 0x00050041, 0x00000007, 0x000001e7, 0x00000027, 0x00000077, 0x0004003d, 0x00000006, 0x000001e8, 0x000001e7, 0x0003003e, 0x000001e4, 0x000001e8, 0x000200f9, 0x000001e6, 0x000200f8, 0x000001e9, 0x00050041, 0x00000007, 0x000001ea, 0x00000027, 0x0000007c, 0x0004003d, 0x00000006, 0x000001eb, 0x000001ea, 0x0003003e, 0x000001e4, 0x000001eb, 0x000200f9, 0x000001e6, 0x000200f8, 0x000001e6, 0x0004003d, 0x00000006, 0x000001ec, 0x000001e4, 0x0004003d, 0x00000006, 0x000001ed, 0x00000190, 0x0008000c, 0x00000006, 0x000001ee, 0x00000001, 0x0000002b, 0x000001ec, 0x00000047, 0x000001ed, 0x0003003e, 0x000001e1, 0x000001ee, 0x00050041, 0x00000007, 0x000001f0, 0x00000166, 0x00000072, 0x0004003d, 0x00000006, 0x000001f1, 0x000001f0, 0x0003003e, 0x000001ef, 0x000001f1, 0x0004003d, 0x00000006, 0x000001f2, 0x000001ae, 0x00050041, 0x00000007, 0x000001f3, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x000001f4, 0x000001f3, 0x0004003d, 0x00000006, 0x000001f5, 0x000001e1, 0x00050083, 0x00000006, 0x000001f6, 0x000001f4, 0x000001f5, 0x000500ba, 0x00000048, 0x000001f7, 0x000001f2, 0x000001f6, 0x000300f7, 0x000001f9, 0x00000000, 0x000400fa, 0x000001f7, 0x000001f8, 0x000001f9, 0x000200f8, 0x000001f8, 0x0004003d, 0x00000006, 0x000001fb, 0x000001ae, 0x00050041, 0x00000007, 0x000001fc, 0x00000166, 0x00000077, 0x0004003d, 0x00000006, 0x000001fd, 0x000001fc, 0x0004003d, 0x00000006, 0x000001fe, 0x000001e1, 0x00050083, 0x00000006, 0x000001ff, 0x000001fd, 0x000001fe, 0x00050083, 0x00000006, 0x00000200, 0x000001fb, 0x000001ff, 0x0003003e, 0x000001fa, 0x00000200, 0x00050041, 0x00000007, 0x00000201, 0x00000166, 0x00000072, 0x0004003d, 0x00000006, 0x00000202, 0x00000201, 0x0004003d, 0x00000006, 0x00000203, 0x000001e1, 0x00050083, 0x00000006, 0x00000204, 0x00000202, 0x00000203, 0x0004003d, 0x00000006, 0x00000205, 0x000001e1, 0x0004003d, 0x00000006, 0x00000206, 0x000001e1, 0x00050085, 0x00000006, 0x00000207, 0x00000205, 0x00000206, 0x0004003d, 0x00000006, 0x00000208, 0x000001fa, 0x0004003d, 0x00000006, 0x00000209, 0x000001fa, 0x00050085, 0x00000006, 0x0000020a, 0x00000208, 0x00000209, 0x00050083, 0x00000006, 0x0000020b, 0x00000207, 0x0000020a, 0x0007000c, 0x00000006, 0x0000020c, 0x00000001, 0x00000028, 0x00000047, 0x0000020b, 0x0006000c, 0x00000006, 0x0000020d, 0x00000001, 0x0000001f, 0x0000020c, 0x00050081, 0x00000006, 0x0000020e, 0x00000204, 0x0000020d, 0x0003003e, 0x000001ef, 0x0000020e, 0x000200f9, 0x000001f9, 0x000200f8, 0x000001f9, 0x0004003d, 0x00000006, 0x00000210, 0x000001ef, 0x00050041, 0x00000007, 0x00000211, 0x0000016b, 0x00000072, 0x0004003d, 0x00000006, 0x00000212, 0x00000211, 0x00050083, 0x00000006, 0x00000213, 0x00000210, 0x00000212, 0x0004003d, 0x00000006, 0x00000214, 0x0000018b, 0x00050085, 0x00000006, 0x00000215, 0x00000213, 0x00000214, 0x0003003e, 0x00000216, 0x00000215, 0x00050039, 0x00000006, 0x00000217, 0x00000020, 0x00000216, 0x0004003d, 0x00000006, 0x00000218, 0x000001bf, 0x00050041, 0x00000007, 0x00000219, 0x0000016b, 0x00000072, 0x0004003d, 0x00000006, 0x0000021a, 0x00000219, 0x00050083, 0x00000006, 0x0000021b, 0x00000218, 0x0000021a, 0x0004003d, 0x00000006, 0x0000021c, 0x0000018b, 0x00050085, 0x00000006, 0x0000021d, 0x0000021b, 0x0000021c, 0x0003003e, 0x0000021e, 0x0000021d, 0x00050039, 0x00000006, 0x0000021f, 0x00000020, 0x0000021e, 0x00050083, 0x00000006, 0x00000220, 0x00000217, 0x0000021f, 0x00050085, 0x00000006, 0x00000221, 0x000000df, 0x00000220, 0x0003003e, 0x0000020f, 0x00000221, 0x0004003d, 0x00000006, 0x00000223, 0x000001a6, 0x00050041, 0x00000007, 0x00000224, 0x0000016b, 0x00000077, 0x0004003d, 0x00000006, 0x00000225, 0x00000224, 0x00050083, 0x00000006, 0x00000226, 0x00000223, 0x00000225, 0x0004003d, 0x00000006, 0x00000227, 0x00000028, 0x00050088, 0x00000006, 0x00000228, 0x00000226, 0x00000227, 0x0003003e, 0x00000222, 0x00000228, 0x0004003d, 0x00000006, 0x00000229, 0x0000020f, 0x0004003d, 0x00000006, 0x0000022b, 0x00000222, 0x00050085, 0x00000006, 0x0000022c, 0x0000022a, 0x0000022b, 0x0004003d, 0x00000006, 0x0000022d, 0x00000222, 0x00050085, 0x00000006, 0x0000022e, 0x0000022c, 0x0000022d, 0x0006000c, 0x00000006, 0x0000022f, 0x00000001, 0x0000001b, 0x0000022e, 0x00050085, 0x00000006, 0x00000230, 0x00000229, 0x0000022f, 0x0004003d, 0x00000006, 0x00000231, 0x0000019c, 0x00050081, 0x00000006, 0x00000232, 0x00000231, 0x00000230, 0x0003003e, 0x0000019c, 0x00000232, 0x000200f9, 0x000001a1, 0x000200f8, 0x000001a1, 0x0004003d, 0x0000000e, 0x00000233, 0x0000019d, 0x00050080, 0x0000000e, 0x00000235, 0x00000233, 0x00000234, 0x0003003e, 0x0000019d, 0x00000235, 0x000200f9, 0x0000019e, 0x000200f8, 0x000001a0, 0x0004003d, 0x00000006, 0x00000236, 0x0000019c, 0x0004003d, 0x00000006, 0x00000237, 0x00000196, 0x00050085, 0x00000006, 0x00000238, 0x00000236, 0x00000237, 0x0004003d, 0x00000006, 0x0000023a, 0x00000028, 0x00050085, 0x00000006, 0x0000023b, 0x00000239, 0x0000023a, 0x00050088, 0x00000006, 0x0000023c, 0x00000238, 0x0000023b, 0x0008000c, 0x00000006, 0x0000023d, 0x00000001, 0x0000002b, 0x0000023c, 0x00000047, 0x0000004b, 0x0003003e, 0x00000154, 0x0000023d, 0x000200f9, 0x0000018a, 0x000200f8, 0x0000018a, 0x000200f9, 0x00000159, 0x000200f8, 0x00000159, 0x0004003d, 0x0000000e, 0x0000023e, 0x00000025, 0x000500aa, 0x00000048, 0x0000023f, 0x0000023e, 0x00000069, 0x000300f7, 0x00000241, 0x00000000, 0x000400fa, 0x0000023f, 0x00000240, 0x00000250, 0x000200f8, 0x00000240, 0x0004003d, 0x00000006, 0x00000242, 0x00000154, 0x0004003d, 0x00000015, 0x00000244, 0x00000023, 0x0003003e, 0x00000243, 0x00000244, 0x0004003d, 0x00000017, 0x00000246, 0x00000029, 0x0003003e, 0x00000245, 0x00000246, 0x0004003d, 0x00000017, 0x00000248, 0x0000002a, 0x0003003e, 0x00000247, 0x00000248, 0x00070039, 0x00000006, 0x00000249, 0x0000001d, 0x00000243, 0x00000245, 0x00000247, 0x0004003d, 0x00000006, 0x0000024a, 0x00000150, 0x00050088, 0x00000006, 0x0000024b, 0x00000249, 0x0000024a, 0x00050081, 0x00000006, 0x0000024c, 0x000000df, 0x0000024b, 0x0008000c, 0x00000006, 0x0000024d, 0x00000001, 0x0000002b, 0x0000024c, 0x00000047, 0x0000004b, 0x00050085, 0x00000006, 0x0000024e, 0x00000242, 0x0000024d, 0x000200fe, 0x0000024e, 0x000200f8, 0x00000250, 0x0004003d, 0x0000000e, 0x00000251, 0x00000025, 0x000500aa, 0x00000048, 0x00000252, 0x00000251, 0x00000082, 0x000300f7, 0x00000254, 0x00000000, 0x000400fa, 0x00000252, 0x00000253, 0x00000254, 0x000200f8, 0x00000253, 0x0004003d, 0x00000015, 0x00000257, 0x00000023, 0x0003003e, 0x00000256, 0x00000257, 0x0004003d, 0x00000017, 0x00000259, 0x00000029, 0x0003003e, 0x00000258, 0x00000259, 0x0004003d, 0x00000017, 0x0000025b, 0x0000002a, 0x0003003e, 0x0000025a, 0x0000025b, 0x00070039, 0x00000006, 0x0000025c, 0x0000001d, 0x00000256, 0x00000258, 0x0000025a, 0x0004003d, 0x00000006, 0x0000025d, 0x00000150, 0x00050088, 0x00000006, 0x0000025e, 0x0000025c, 0x0000025d, 0x00050083, 0x00000006, 0x0000025f, 0x000000df, 0x0000025e, 0x0008000c, 0x00000006, 0x00000260, 0x00000001, 0x0000002b, 0x0000025f, 0x00000047, 0x0000004b, 0x0003003e, 0x00000255, 0x00000260, 0x0004003d, 0x00000006, 0x00000261, 0x00000154, 0x0004003d, 0x00000006, 0x00000262, 0x00000255, 0x00050083, 0x00000006, 0x00000263, 0x00000261, 0x00000262, 0x0007000c, 0x00000006, 0x00000264, 0x00000001, 0x00000028, 0x00000047, 0x00000263, 0x000200fe, 0x00000264, 0x000200f8, 0x00000254, 0x000200f9, 0x00000241, 0x000200f8, 0x00000241, 0x0004003d, 0x00000006, 0x00000266, 0x00000154, 0x00050083, 0x00000006, 0x00000267, 0x0000004b, 0x00000266, 0x0004003d, 0x00000015, 0x00000269, 0x00000023, 0x0003003e, 0x00000268, 0x00000269, 0x0004003d, 0x00000017, 0x0000026b, 0x00000029, 0x0003003e, 0x0000026a, 0x0000026b, 0x0004003d, 0x00000017, 0x0000026d, 0x0000002a, 0x0003003e, 0x0000026c, 0x0000026d, 0x00070039, 0x00000006, 0x0000026e, 0x0000001d, 0x00000268, 0x0000026a, 0x0000026c, 0x0004003d, 0x00000006, 0x0000026f, 0x00000150, 0x00050088, 0x00000006, 0x00000270, 0x0000026e, 0x0000026f, 0x00050083, 0x00000006, 0x00000271, 0x000000df, 0x00000270, 0x0008000c, 0x00000006, 0x00000272, 0x00000001, 0x0000002b, 0x00000271, 0x00000047, 0x0000004b, 0x00050085, 0x00000006, 0x00000273, 0x00000267, 0x00000272, 0x000200fe, 0x00000273, 0x00010038, 0x00050036, 0x00000006, 0x00000030, 0x00000000, 0x0000002d, 0x00030037, 0x00000016, 0x0000002e, 0x00030037, 0x0000000f, 0x0000002f, 0x000200f8, 0x00000031, 0x0004003b, 0x00000007, 0x00000276, 0x00000007, 0x0004003b, 0x0000000f, 0x00000277, 0x00000007, 0x0004003b, 0x0000000f, 0x00000279, 0x00000007, 0x0004003b, 0x00000286, 0x00000287, 0x00000007, 0x0004003b, 0x00000016, 0x0000029f, 0x00000007, 0x0004003b, 0x00000007, 0x000002bd, 0x00000007, 0x0004003b, 0x00000016, 0x000002be, 0x00000007, 0x0004003b, 0x00000018, 0x000002c0, 0x00000007, 0x0004003b, 0x00000018, 0x000002c3, 0x00000007, 0x0003003e, 0x00000276, 0x0000004b, 0x0004003d, 0x0000000e, 0x00000278, 0x0000002f, 0x0003003e, 0x00000277, 0x00000278, 0x0003003e, 0x00000279, 0x00000069, 0x000200f9, 0x0000027a, 0x000200f8, 0x0000027a, 0x000400f6, 0x0000027c, 0x0000027d, 0x00000000, 0x000200f9, 0x0000027e, 0x000200f8, 0x0000027e, 0x0004003d, 0x0000000e, 0x0000027f, 0x00000279, 0x000500b1, 0x00000048, 0x00000281, 0x0000027f, 0x00000280, 0x0004003d, 0x0000000e, 0x00000282, 0x00000277, 0x000500af, 0x00000048, 0x00000283, 0x00000282, 0x00000069, 0x000500a7, 0x00000048, 0x00000284, 0x00000281, 0x00000283, 0x000400fa, 0x00000284, 0x0000027b, 0x0000027c, 0x000200f8, 0x0000027b, 0x0004003d, 0x0000000e, 0x0000028d, 0x00000277, 0x00060041, 0x0000028e, 0x0000028f, 0x0000028c, 0x00000069, 0x0000028d, 0x0004003d, 0x00000288, 0x00000290, 0x0000028f, 0x00050051, 0x00000017, 0x00000291, 0x00000290, 0x00000000, 0x00050041, 0x00000018, 0x00000292, 0x00000287, 0x00000069, 0x0003003e, 0x00000292, 0x00000291, 0x00050051, 0x00000017, 0x00000293, 0x00000290, 0x00000001, 0x00050041, 0x00000018, 0x00000294, 0x00000287, 0x00000234, 0x0003003e, 0x00000294, 0x00000293, 0x00050051, 0x00000017, 0x00000295, 0x00000290, 0x00000002, 0x00050041, 0x00000018, 0x00000296, 0x00000287, 0x00000082, 0x0003003e, 0x00000296, 0x00000295, 0x00050051, 0x00000015, 0x00000297, 0x00000290, 0x00000003, 0x00050041, 0x00000016, 0x00000298, 0x00000287, 0x000000a9, 0x0003003e, 0x00000298, 0x00000297, 0x00050051, 0x00000006, 0x00000299, 0x00000290, 0x00000004, 0x00050041, 0x00000007, 0x0000029b, 0x00000287, 0x0000029a, 0x0003003e, 0x0000029b, 0x00000299, 0x00050051, 0x0000000e, 0x0000029c, 0x00000290, 0x00000005, 0x00050041, 0x0000000f, 0x0000029e, 0x00000287, 0x0000029d, 0x0003003e, 0x0000029e, 0x0000029c, 0x00060041, 0x00000007, 0x000002a0, 0x00000287, 0x00000082, 0x00000072, 0x0004003d, 0x00000006, 0x000002a1, 0x000002a0, 0x00050041, 0x00000007, 0x000002a2, 0x0000002e, 0x00000072, 0x0004003d, 0x00000006, 0x000002a3, 0x000002a2, 0x00050085, 0x00000006, 0x000002a4, 0x000002a1, 0x000002a3, 0x00060041, 0x00000007, 0x000002a5, 0x00000287, 0x00000082, 0x0000007c, 0x0004003d, 0x00000006, 0x000002a6, 0x000002a5, 0x00050041, 0x00000007, 0x000002a7, 0x0000002e, 0x00000077, 0x0004003d, 0x00000006, 0x000002a8, 0x000002a7, 0x00050085, 0x00000006, 0x000002a9, 0x000002a6, 0x000002a8, 0x00050081, 0x00000006, 0x000002aa, 0x000002a4, 0x000002a9, 0x00060041, 0x00000007, 0x000002ab, 0x00000287, 0x000000a9, 0x00000072, 0x0004003d, 0x00000006, 0x000002ac, 0x000002ab, 0x00050081, 0x00000006, 0x000002ad, 0x000002aa, 0x000002ac, 0x00060041, 0x00000007, 0x000002ae, 0x00000287, 0x00000082, 0x00000077, 0x0004003d, 0x00000006, 0x000002af, 0x000002ae, 0x00050041, 0x00000007, 0x000002b0, 0x0000002e, 0x00000072, 0x0004003d, 0x00000006, 0x000002b1, 0x000002b0, 0x00050085, 0x00000006, 0x000002b2, 0x000002af, 0x000002b1, 0x00060041, 0x00000007, 0x000002b3, 0x00000287, 0x00000082, 0x00000109, 0x0004003d, 0x00000006, 0x000002b4, 0x000002b3, 0x00050041, 0x00000007, 0x000002b5, 0x0000002e, 0x00000077, 0x0004003d, 0x00000006, 0x000002b6, 0x000002b5, 0x00050085, 0x00000006, 0x000002b7, 0x000002b4, 0x000002b6, 0x00050081, 0x00000006, 0x000002b8, 0x000002b2, 0x000002b7, 0x00060041, 0x00000007, 0x000002b9, 0x00000287, 0x000000a9, 0x00000077, 0x0004003d, 0x00000006, 0x000002ba, 0x000002b9, 0x00050081, 0x00000006, 0x000002bb, 0x000002b8, 0x000002ba, 0x00050050, 0x00000015, 0x000002bc, 0x000002ad, 0x000002bb, 0x0003003e, 0x0000029f, 0x000002bc, 0x0004003d, 0x00000015, 0x000002bf, 0x0000029f, 0x0003003e, 0x000002be, 0x000002bf, 0x00050041, 0x00000018, 0x000002c1, 0x00000287, 0x00000069, 0x0004003d, 0x00000017, 0x000002c2, 0x000002c1, 0x0003003e, 0x000002c0, 0x000002c2, 0x00050041, 0x00000018, 0x000002c4, 0x00000287, 0x00000234, 0x0004003d, 0x00000017, 0x000002c5, 0x000002c4, 0x0003003e, 0x000002c3, 0x000002c5, 0x00070039, 0x00000006, 0x000002c6, 0x0000001d, 0x000002be, 0x000002c0, 0x000002c3, 0x0003003e, 0x000002bd, 0x000002c6, 0x0004003d, 0x00000006, 0x000002c7, 0x000002bd, 0x00050041, 0x00000007, 0x000002c8, 0x00000287, 0x0000029a, 0x0004003d, 0x00000006, 0x000002c9, 0x000002c8, 0x0007000c, 0x00000006, 0x000002ca, 0x00000001, 0x00000028, 0x000002c9, 0x00000152, 0x00050088, 0x00000006, 0x000002cb, 0x000002c7, 0x000002ca, 0x00050083, 0x00000006, 0x000002cc, 0x000000df, 0x000002cb, 0x0008000c, 0x00000006, 0x000002cd, 0x00000001, 0x0000002b, 0x000002cc, 0x00000047, 0x0000004b, 0x0004003d, 0x00000006, 0x000002ce, 0x00000276, 0x00050085, 0x00000006, 0x000002cf, 0x000002ce, 0x000002cd, 0x0003003e, 0x00000276, 0x000002cf, 0x0004003d, 0x00000006, 0x000002d0, 0x00000276, 0x000500bc, 0x00000048, 0x000002d1, 0x000002d0, 0x00000047, 0x000300f7, 0x000002d3, 0x00000000, 0x000400fa, 0x000002d1, 0x000002d2, 0x000002d3, 0x000200f8, 0x000002d2, 0x000200fe, 0x00000047, 0x000200f8, 0x000002d3, 0x00050041, 0x0000000f, 0x000002d5, 0x00000287, 0x0000029d, 0x0004003d, 0x0000000e, 0x000002d6, 0x000002d5, 0x0003003e, 0x00000277, 0x000002d6, 0x000200f9, 0x0000027d, 0x000200f8, 0x0000027d, 0x0004003d, 0x0000000e, 0x000002d7, 0x00000279, 0x00050080, 0x0000000e, 0x000002d8, 0x000002d7, 0x00000234, 0x0003003e, 0x00000279, 0x000002d8, 0x000200f9, 0x0000027a, 0x000200f8, 0x0000027c, 0x0004003d, 0x00000006, 0x000002d9, 0x00000276, 0x000200fe, 0x000002d9, 0x00010038, 0x00050036, 0x00000017, 0x00000038, 0x00000000, 0x00000032, 0x00030037, 0x00000018, 0x00000033, 0x00030037, 0x00000018, 0x00000034, 0x00030037, 0x0000000f, 0x00000035, 0x00030037, 0x0000000d, 0x00000036, 0x00030037, 0x0000000d, 0x00000037, 0x000200f8, 0x00000039, 0x0004003b, 0x00000007, 0x000002dc, 0x00000007, 0x0004003b, 0x00000007, 0x000002df, 0x00000007, 0x0004003b, 0x00000007, 0x000002e2, 0x00000007, 0x0004003b, 0x00000007, 0x000002e5, 0x00000007, 0x0004003b, 0x00000007, 0x000002e8, 0x00000007, 0x0004003b, 0x0000000d, 0x00000365, 0x00000007, 0x0004003b, 0x0000000d, 0x0000036d, 0x00000007, 0x0004003b, 0x0000000d, 0x0000037f, 0x00000007, 0x0004003b, 0x00000007, 0x00000385, 0x00000007, 0x0004003b, 0x00000007, 0x00000393, 0x00000007, 0x0004003b, 0x00000007, 0x000003a1, 0x00000007, 0x00050041, 0x00000007, 0x000002dd, 0x00000033, 0x00000109, 0x0004003d, 0x00000006, 0x000002de, 0x000002dd, 0x0003003e, 0x000002dc, 0x000002de, 0x00050041, 0x00000007, 0x000002e0, 0x00000034, 0x00000109, 0x0004003d, 0x00000006, 0x000002e1, 0x000002e0, 0x0003003e, 0x000002df, 0x000002e1, 0x0004003d, 0x00000006, 0x000002e3, 0x000002dc, 0x00050083, 0x00000006, 0x000002e4, 0x0000004b, 0x000002e3, 0x0003003e, 0x000002e2, 0x000002e4, 0x0004003d, 0x00000006, 0x000002e6, 0x000002df, 0x00050083, 0x00000006, 0x000002e7, 0x0000004b, 0x000002e6, 0x0003003e, 0x000002e5, 0x000002e7, 0x0004003d, 0x00000006, 0x000002e9, 0x000002dc, 0x0004003d, 0x00000006, 0x000002ea, 0x000002df, 0x0004003d, 0x00000006, 0x000002eb, 0x000002e2, 0x00050085, 0x00000006, 0x000002ec, 0x000002ea, 0x000002eb, 0x00050081, 0x00000006, 0x000002ed, 0x000002e9, 0x000002ec, 0x0008000c, 0x00000006, 0x000002ee, 0x00000001, 0x0000002b, 0x000002ed, 0x00000047, 0x0000004b, 0x0003003e, 0x000002e8, 0x000002ee, 0x0004003d, 0x0000000e, 0x000002ef, 0x00000035, 0x000500aa, 0x00000048, 0x000002f0, 0x000002ef, 0x00000069, 0x000300f7, 0x000002f2, 0x00000000, 0x000400fa, 0x000002f0, 0x000002f1, 0x000002f2, 0x000200f8, 0x000002f1, 0x000200fe, 0x000002f3, 0x000200f8, 0x000002f2, 0x0004003d, 0x0000000e, 0x000002f5, 0x00000035, 0x000500aa, 0x00000048, 0x000002f6, 0x000002f5, 0x00000234, 0x000300f7, 0x000002f8, 0x00000000, 0x000400fa, 0x000002f6, 0x000002f7, 0x000002f8, 0x000200f8, 0x000002f7, 0x0004003d, 0x00000017, 0x000002f9, 0x00000033, 0x000200fe, 0x000002f9, 0x000200f8, 0x000002f8, 0x0004003d, 0x0000000e, 0x000002fb, 0x00000035, 0x000500aa, 0x00000048, 0x000002fc, 0x000002fb, 0x00000082, 0x000300f7, 0x000002fe, 0x00000000, 0x000400fa, 0x000002fc, 0x000002fd, 0x000002fe, 0x000200f8, 0x000002fd, 0x0004003d, 0x00000017, 0x000002ff, 0x00000033, 0x0008004f, 0x0000000c, 0x00000300, 0x000002ff, 0x000002ff, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x00000301, 0x00000034, 0x0008004f, 0x0000000c, 0x00000302, 0x00000301, 0x00000301, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000303, 0x000002e2, 0x0005008e, 0x0000000c, 0x00000304, 0x00000302, 0x00000303, 0x00050081, 0x0000000c, 0x00000305, 0x00000300, 0x00000304, 0x0004003d, 0x0000000c, 0x00000306, 0x00000036, 0x0004003d, 0x0000000c, 0x00000307, 0x00000037, 0x0008000c, 0x0000000c, 0x00000308, 0x00000001, 0x0000002b, 0x00000305, 0x00000306, 0x00000307, 0x0004003d, 0x00000006, 0x00000309, 0x000002e8, 0x00050051, 0x00000006, 0x0000030a, 0x00000308, 0x00000000, 0x00050051, 0x00000006, 0x0000030b, 0x00000308, 0x00000001, 0x00050051, 0x00000006, 0x0000030c, 0x00000308, 0x00000002, 0x00070050, 0x00000017, 0x0000030d, 0x0000030a, 0x0000030b, 0x0000030c, 0x00000309, 0x000200fe, 0x0000030d, 0x000200f8, 0x000002fe, 0x0004003d, 0x0000000e, 0x0000030f, 0x00000035, 0x000500aa, 0x00000048, 0x00000310, 0x0000030f, 0x000000a9, 0x000300f7, 0x00000312, 0x00000000, 0x000400fa, 0x00000310, 0x00000311, 0x00000312, 0x000200f8, 0x00000311, 0x0004003d, 0x00000017, 0x00000313, 0x00000034, 0x0004003d, 0x00000006, 0x00000314, 0x000002e2, 0x0005008e, 0x00000017, 0x00000315, 0x00000313, 0x00000314, 0x000200fe, 0x00000315, 0x000200f8, 0x00000312, 0x0004003d, 0x0000000e, 0x00000317, 0x00000035, 0x000500aa, 0x00000048, 0x00000318, 0x00000317, 0x0000029a, 0x000300f7, 0x0000031a, 0x00000000, 0x000400fa, 0x00000318, 0x00000319, 0x0000031a, 0x000200f8, 0x00000319, 0x0004003d, 0x00000017, 0x0000031b, 0x00000033, 0x0008004f, 0x0000000c, 0x0000031c, 0x0000031b, 0x0000031b, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x0000031d, 0x00000034, 0x0008004f, 0x0000000c, 0x0000031e, 0x0000031d, 0x0000031d, 0x00000000, 0x00000001, 0x00000002, 0x00050081, 0x0000000c, 0x0000031f, 0x0000031c, 0x0000031e, 0x0004003d, 0x0000000c, 0x00000320, 0x00000036, 0x0004003d, 0x0000000c, 0x00000321, 0x00000037, 0x0008000c, 0x0000000c, 0x00000322, 0x00000001, 0x0000002b, 0x0000031f, 0x00000320, 0x00000321, 0x0004003d, 0x00000006, 0x00000323, 0x000002dc, 0x0004003d, 0x00000006, 0x00000324, 0x000002df, 0x00050081, 0x00000006, 0x00000325, 0x00000323, 0x00000324, 0x0007000c, 0x00000006, 0x00000326, 0x00000001, 0x00000025, 0x0000004b, 0x00000325, 0x00050051, 0x00000006, 0x00000327, 0x00000322, 0x00000000, 0x00050051, 0x00000006, 0x00000328, 0x00000322, 0x00000001, 0x00050051, 0x00000006, 0x00000329, 0x00000322, 0x00000002, 0x00070050, 0x00000017, 0x0000032a, 0x00000327, 0x00000328, 0x00000329, 0x00000326, 0x000200fe, 0x0000032a, 0x000200f8, 0x0000031a, 0x0004003d, 0x0000000e, 0x0000032c, 0x00000035, 0x000500aa, 0x00000048, 0x0000032d, 0x0000032c, 0x0000029d, 0x000300f7, 0x0000032f, 0x00000000, 0x000400fa, 0x0000032d, 0x0000032e, 0x0000032f, 0x000200f8, 0x0000032e, 0x0004003d, 0x00000017, 0x00000330, 0x00000033, 0x0008004f, 0x0000000c, 0x00000331, 0x00000330, 0x00000330, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000332, 0x000002e5, 0x0005008e, 0x0000000c, 0x00000333, 0x00000331, 0x00000332, 0x0004003d, 0x00000017, 0x00000334, 0x00000034, 0x0008004f, 0x0000000c, 0x00000335, 0x00000334, 0x00000334, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000336, 0x000002e2, 0x0005008e, 0x0000000c, 0x00000337, 0x00000335, 0x00000336, 0x00050081, 0x0000000c, 0x00000338, 0x00000333, 0x00000337, 0x0004003d, 0x00000017, 0x00000339, 0x00000033, 0x0008004f, 0x0000000c, 0x0000033a, 0x00000339, 0x00000339, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x0000033b, 0x00000034, 0x0008004f, 0x0000000c, 0x0000033c, 0x0000033b, 0x0000033b, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000000c, 0x0000033d, 0x0000033a, 0x0000033c, 0x00050081, 0x0000000c, 0x0000033e, 0x00000338, 0x0000033d, 0x0004003d, 0x0000000c, 0x0000033f, 0x00000036, 0x0004003d, 0x0000000c, 0x00000340, 0x00000037, 0x0008000c, 0x0000000c, 0x00000341, 0x00000001, 0x0000002b, 0x0000033e, 0x0000033f, 0x00000340, 0x0004003d, 0x00000006, 0x00000342, 0x000002e8, 0x00050051, 0x00000006, 0x00000343, 0x00000341, 0x00000000, 0x00050051, 0x00000006, 0x00000344, 0x00000341, 0x00000001, 0x00050051, 0x00000006, 0x00000345, 0x00000341, 0x00000002, 0x00070050, 0x00000017, 0x00000346, 0x00000343, 0x00000344, 0x00000345, 0x00000342, 0x000200fe, 0x00000346, 0x000200f8, 0x0000032f, 0x0004003d, 0x0000000e, 0x00000348, 0x00000035, 0x000500aa, 0x00000048, 0x0000034a, 0x00000348, 0x00000349, 0x000300f7, 0x0000034c, 0x00000000, 0x000400fa, 0x0000034a, 0x0000034b, 0x0000034c, 0x000200f8, 0x0000034b, 0x0004003d, 0x00000017, 0x0000034d, 0x00000033, 0x0008004f, 0x0000000c, 0x0000034e, 0x0000034d, 0x0000034d, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x0000034f, 0x00000034, 0x0008004f, 0x0000000c, 0x00000350, 0x0000034f, 0x0000034f, 0x00000000, 0x00000001, 0x00000002, 0x00050081, 0x0000000c, 0x00000351, 0x0000034e, 0x00000350, 0x0004003d, 0x00000017, 0x00000352, 0x00000033, 0x0008004f, 0x0000000c, 0x00000353, 0x00000352, 0x00000352, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000017, 0x00000354, 0x00000034, 0x0008004f, 0x0000000c, 0x00000355, 0x00000354, 0x00000354, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000000c, 0x00000356, 0x00000353, 0x00000355, 0x00050083, 0x0000000c, 0x00000357, 0x00000351, 0x00000356, 0x0004003d, 0x0000000c, 0x00000358, 0x00000036, 0x0004003d, 0x0000000c, 0x00000359, 0x00000037, 0x0008000c, 0x0000000c, 0x0000035a, 0x00000001, 0x0000002b, 0x00000357, 0x00000358, 0x00000359, 0x0004003d, 0x00000006, 0x0000035b, 0x000002e8, 0x00050051, 0x00000006, 0x0000035c, 0x0000035a, 0x00000000, 0x00050051, 0x00000006, 0x0000035d, 0x0000035a, 0x00000001, 0x00050051, 0x00000006, 0x0000035e, 0x0000035a, 0x00000002, 0x00070050, 0x00000017, 0x0000035f, 0x0000035c, 0x0000035d, 0x0000035e, 0x0000035b, 0x000200fe, 0x0000035f, 0x000200f8, 0x0000034c, 0x0004003d, 0x0000000e, 0x00000361, 0x00000035, 0x000500aa, 0x00000048, 0x00000362, 0x00000361, 0x000001a4, 0x000300f7, 0x00000364, 0x00000000, 0x000400fa, 0x00000362, 0x00000363, 0x00000364, 0x000200f8, 0x00000363, 0x0004003d, 0x00000017, 0x00000367, 0x00000033, 0x0008004f, 0x0000000c, 0x00000368, 0x00000367, 0x00000367, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x0000000c, 0x00000369, 0x00000368, 0x00000366, 0x0004003d, 0x00000017, 0x0000036a, 0x00000034, 0x0008004f, 0x0000000c, 0x0000036b, 0x0000036a, 0x0000036a, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000000c, 0x0000036c, 0x00000369, 0x0000036b, 0x0003003e, 0x00000365, 0x0000036c, 0x0004003d, 0x00000006, 0x0000036e, 0x000002df, 0x0004003d, 0x00000006, 0x0000036f, 0x000002dc, 0x00050085, 0x00000006, 0x00000370, 0x0000036e, 0x0000036f, 0x0004003d, 0x00000006, 0x00000371, 0x000002dc, 0x0004003d, 0x00000017, 0x00000372, 0x00000033, 0x0008004f, 0x0000000c, 0x00000373, 0x00000372, 0x00000372, 0x00000000, 0x00000001, 0x00000002, 0x00060050, 0x0000000c, 0x00000374, 0x00000371, 0x00000371, 0x00000371, 0x00050083, 0x0000000c, 0x00000375, 0x00000374, 0x00000373, 0x0005008e, 0x0000000c, 0x00000376, 0x00000375, 0x00000366, 0x0004003d, 0x00000006, 0x00000377, 0x000002df, 0x0004003d, 0x00000017, 0x00000378, 0x00000034, 0x0008004f, 0x0000000c, 0x00000379, 0x00000378, 0x00000378, 0x00000000, 0x00000001, 0x00000002, 0x00060050, 0x0000000c, 0x0000037a, 0x00000377, 0x00000377, 0x00000377, 0x00050083, 0x0000000c, 0x0000037b, 0x0000037a, 0x00000379, 0x00050085, 0x0000000c, 0x0000037c, 0x00000376, 0x0000037b, 0x00060050, 0x0000000c, 0x0000037d, 0x00000370, 0x00000370, 0x00000370, 0x00050083, 0x0000000c, 0x0000037e, 0x0000037d, 0x0000037c, 0x0003003e, 0x0000036d, 0x0000037e, 0x00050041, 0x00000007, 0x00000380, 0x00000034, 0x00000072, 0x0004003d, 0x00000006, 0x00000381, 0x00000380, 0x00050085, 0x00000006, 0x00000382, 0x00000366, 0x00000381, 0x0004003d, 0x00000006, 0x00000383, 0x000002df, 0x000500bc, 0x00000048, 0x00000384, 0x00000382, 0x00000383, 0x000300f7, 0x00000387, 0x00000000, 0x000400fa, 0x00000384, 0x00000386, 0x0000038a, 0x000200f8, 0x00000386, 0x00050041, 0x00000007, 0x00000388, 0x00000365, 0x00000072, 0x0004003d, 0x00000006, 0x00000389, 0x00000388, 0x0003003e, 0x00000385, 0x00000389, 0x000200f9, 0x00000387, 0x000200f8, 0x0000038a, 0x00050041, 0x00000007, 0x0000038b, 0x0000036d, 0x00000072, 0x0004003d, 0x00000006, 0x0000038c, 0x0000038b, 0x0003003e, 0x00000385, 0x0000038c, 0x000200f9, 0x00000387, 0x000200f8, 0x00000387, 0x0004003d, 0x00000006, 0x0000038d, 0x00000385, 0x00050041, 0x00000007, 0x0000038e, 0x00000034, 0x00000077, 0x0004003d, 0x00000006, 0x0000038f, 0x0000038e, 0x00050085, 0x00000006, 0x00000390, 0x00000366, 0x0000038f, 0x0004003d, 0x00000006, 0x00000391, 0x000002df, 0x000500bc, 0x00000048, 0x00000392, 0x00000390, 0x00000391, 0x000300f7, 0x00000395, 0x00000000, 0x000400fa, 0x00000392, 0x00000394, 0x00000398, 0x000200f8, 0x00000394, 0x00050041, 0x00000007, 0x00000396, 0x00000365, 0x00000077, 0x0004003d, 0x00000006, 0x00000397, 0x00000396, 0x0003003e, 0x00000393, 0x00000397, 0x000200f9, 0x00000395, 0x000200f8, 0x00000398, 0x00050041, 0x00000007, 0x00000399, 0x0000036d, 0x00000077, 0x0004003d, 0x00000006, 0x0000039a, 0x00000399, 0x0003003e, 0x00000393, 0x0000039a, 0x000200f9, 0x00000395, 0x000200f8, 0x00000395, 0x0004003d, 0x00000006, 0x0000039b, 0x00000393, 0x00050041, 0x00000007, 0x0000039c, 0x00000034, 0x0000007c, 0x0004003d, 0x00000006, 0x0000039d, 0x0000039c, 0x00050085, 0x00000006, 0x0000039e, 0x00000366, 0x0000039d, 0x0004003d, 0x00000006, 0x0000039f, 0x000002df, 0x000500bc, 0x00000048, 0x000003a0, 0x0000039e, 0x0000039f, 0x000300f7, 0x000003a3, 0x00000000, 0x000400fa, 0x000003a0, 0x000003a2, 0x000003a6, 0x000200f8, 0x000003a2, 0x00050041, 0x00000007, 0x000003a4, 0x00000365, 0x0000007c, 0x0004003d, 0x00000006, 0x000003a5, 0x000003a4, 0x0003003e, 0x000003a1, 0x000003a5, 0x000200f9, 0x000003a3, 0x000200f8, 0x000003a6, 0x00050041, 0x00000007, 0x000003a7, 0x0000036d, 0x0000007c, 0x0004003d, 0x00000006, 0x000003a8, 0x000003a7, 0x0003003e, 0x000003a1, 0x000003a8, 0x000200f9, 0x000003a3, 0x000200f8, 0x000003a3, 0x0004003d, 0x00000006, 0x000003a9, 0x000003a1, 0x00060050, 0x0000000c, 0x000003aa, 0x0000038d, 0x0000039b, 0x000003a9, 0x0003003e, 0x0000037f, 0x000003aa, 0x0004003d, 0x00000017, 0x000003ab, 0x00000033, 0x0008004f, 0x0000000c, 0x000003ac, 0x000003ab, 0x000003ab, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003ad, 0x000002e5, 0x0005008e, 0x0000000c, 0x000003ae, 0x000003ac, 0x000003ad, 0x0004003d, 0x00000017, 0x000003af, 0x00000034, 0x0008004f, 0x0000000c, 0x000003b0, 0x000003af, 0x000003af, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003b1, 0x000002e2, 0x0005008e, 0x0000000c, 0x000003b2, 0x000003b0, 0x000003b1, 0x00050081, 0x0000000c, 0x000003b3, 0x000003ae, 0x000003b2, 0x0004003d, 0x0000000c, 0x000003b4, 0x0000037f, 0x00050081, 0x0000000c, 0x000003b5, 0x000003b3, 0x000003b4, 0x0004003d, 0x0000000c, 0x000003b6, 0x00000036, 0x0004003d, 0x0000000c, 0x000003b7, 0x00000037, 0x0008000c, 0x0000000c, 0x000003b8, 0x00000001, 0x0000002b, 0x000003b5, 0x000003b6, 0x000003b7, 0x0004003d, 0x00000006, 0x000003b9, 0x000002e8, 0x00050051, 0x00000006, 0x000003ba, 0x000003b8, 0x00000000, 0x00050051, 0x00000006, 0x000003bb, 0x000003b8, 0x00000001, 0x00050051, 0x00000006, 0x000003bc, 0x000003b8, 0x00000002, 0x00070050, 0x00000017, 0x000003bd, 0x000003ba, 0x000003bb, 0x000003bc, 0x000003b9, 0x000200fe, 0x000003bd, 0x000200f8, 0x00000364, 0x0004003d, 0x0000000e, 0x000003bf, 0x00000035, 0x000500aa, 0x00000048, 0x000003c1, 0x000003bf, 0x000003c0, 0x000300f7, 0x000003c3, 0x00000000, 0x000400fa, 0x000003c1, 0x000003c2, 0x000003c3, 0x000200f8, 0x000003c2, 0x0004003d, 0x00000017, 0x000003c4, 0x00000033, 0x0008004f, 0x0000000c, 0x000003c5, 0x000003c4, 0x000003c4, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003c6, 0x000002e5, 0x0005008e, 0x0000000c, 0x000003c7, 0x000003c5, 0x000003c6, 0x0004003d, 0x00000017, 0x000003c8, 0x00000034, 0x0008004f, 0x0000000c, 0x000003c9, 0x000003c8, 0x000003c8, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003ca, 0x000002e2, 0x0005008e, 0x0000000c, 0x000003cb, 0x000003c9, 0x000003ca, 0x00050081, 0x0000000c, 0x000003cc, 0x000003c7, 0x000003cb, 0x0004003d, 0x00000017, 0x000003cd, 0x00000033, 0x0008004f, 0x0000000c, 0x000003ce, 0x000003cd, 0x000003cd, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003cf, 0x000002df, 0x0005008e, 0x0000000c, 0x000003d0, 0x000003ce, 0x000003cf, 0x0004003d, 0x00000017, 0x000003d1, 0x00000034, 0x0008004f, 0x0000000c, 0x000003d2, 0x000003d1, 0x000003d1, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003d3, 0x000002dc, 0x0005008e, 0x0000000c, 0x000003d4, 0x000003d2, 0x000003d3, 0x0007000c, 0x0000000c, 0x000003d5, 0x00000001, 0x00000025, 0x000003d0, 0x000003d4, 0x00050081, 0x0000000c, 0x000003d6, 0x000003cc, 0x000003d5, 0x0004003d, 0x0000000c, 0x000003d7, 0x00000036, 0x0004003d, 0x0000000c, 0x000003d8, 0x00000037, 0x0008000c, 0x0000000c, 0x000003d9, 0x00000001, 0x0000002b, 0x000003d6, 0x000003d7, 0x000003d8, 0x0004003d, 0x00000006, 0x000003da, 0x000002e8, 0x00050051, 0x00000006, 0x000003db, 0x000003d9, 0x00000000, 0x00050051, 0x00000006, 0x000003dc, 0x000003d9, 0x00000001, 0x00050051, 0x00000006, 0x000003dd, 0x000003d9, 0x00000002, 0x00070050, 0x00000017, 0x000003de, 0x000003db, 0x000003dc, 0x000003dd, 0x000003da, 0x000200fe, 0x000003de, 0x000200f8, 0x000003c3, 0x0004003d, 0x0000000e, 0x000003e0, 0x00000035, 0x000500aa, 0x00000048, 0x000003e2, 0x000003e0, 0x000003e1, 0x000300f7, 0x000003e4, 0x00000000, 0x000400fa, 0x000003e2, 0x000003e3, 0x000003e4, 0x000200f8, 0x000003e3, 0x0004003d, 0x00000017, 0x000003e5, 0x00000033, 0x0008004f, 0x0000000c, 0x000003e6, 0x000003e5, 0x000003e5, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003e7, 0x000002e5, 0x0005008e, 0x0000000c, 0x000003e8, 0x000003e6, 0x000003e7, 0x0004003d, 0x00000017, 0x000003e9, 0x00000034, 0x0008004f, 0x0000000c, 0x000003ea, 0x000003e9, 0x000003e9, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003eb, 0x000002e2, 0x0005008e, 0x0000000c, 0x000003ec, 0x000003ea, 0x000003eb, 0x00050081, 0x0000000c, 0x000003ed, 0x000003e8, 0x000003ec, 0x0004003d, 0x00000017, 0x000003ee, 0x00000033, 0x0008004f, 0x0000000c, 0x000003ef, 0x000003ee, 0x000003ee, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003f0, 0x000002df, 0x0005008e, 0x0000000c, 0x000003f1, 0x000003ef, 0x000003f0, 0x0004003d, 0x00000017, 0x000003f2, 0x00000034, 0x0008004f, 0x0000000c, 0x000003f3, 0x000003f2, 0x000003f2, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003f4, 0x000002dc, 0x0005008e, 0x0000000c, 0x000003f5, 0x000003f3, 0x000003f4, 0x0007000c, 0x0000000c, 0x000003f6, 0x00000001, 0x00000028, 0x000003f1, 0x000003f5, 0x00050081, 0x0000000c, 0x000003f7, 0x000003ed, 0x000003f6, 0x0004003d, 0x0000000c, 0x000003f8, 0x00000036, 0x0004003d, 0x0000000c, 0x000003f9, 0x00000037, 0x0008000c, 0x0000000c, 0x000003fa, 0x00000001, 0x0000002b, 0x000003f7, 0x000003f8, 0x000003f9, 0x0004003d, 0x00000006, 0x000003fb, 0x000002e8, 0x00050051, 0x00000006, 0x000003fc, 0x000003fa, 0x00000000, 0x00050051, 0x00000006, 0x000003fd, 0x000003fa, 0x00000001, 0x00050051, 0x00000006, 0x000003fe, 0x000003fa, 0x00000002, 0x00070050, 0x00000017, 0x000003ff, 0x000003fc, 0x000003fd, 0x000003fe, 0x000003fb, 0x000200fe, 0x000003ff, 0x000200f8, 0x000003e4, 0x0004003d, 0x0000000e, 0x00000401, 0x00000035, 0x000500aa, 0x00000048, 0x00000403, 0x00000401, 0x00000402, 0x000300f7, 0x00000405, 0x00000000, 0x000400fa, 0x00000403, 0x00000404, 0x00000405, 0x000200f8, 0x00000404, 0x0004003d, 0x00000017, 0x00000406, 0x00000033, 0x0008004f, 0x0000000c, 0x00000407, 0x00000406, 0x00000406, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000408, 0x000002df, 0x0005008e, 0x0000000c, 0x00000409, 0x00000407, 0x00000408, 0x0004003d, 0x0000000c, 0x0000040a, 0x00000036, 0x0004003d, 0x0000000c, 0x0000040b, 0x00000037, 0x0008000c, 0x0000000c, 0x0000040c, 0x00000001, 0x0000002b, 0x00000409, 0x0000040a, 0x0000040b, 0x0004003d, 0x00000006, 0x0000040d, 0x000002dc, 0x0004003d, 0x00000006, 0x0000040e, 0x000002df, 0x00050085, 0x00000006, 0x0000040f, 0x0000040d, 0x0000040e, 0x0008000c, 0x00000006, 0x00000410, 0x00000001, 0x0000002b, 0x0000040f, 0x00000047, 0x0000004b, 0x00050051, 0x00000006, 0x00000411, 0x0000040c, 0x00000000, 0x00050051, 0x00000006, 0x00000412, 0x0000040c, 0x00000001, 0x00050051, 0x00000006, 0x00000413, 0x0000040c, 0x00000002, 0x00070050, 0x00000017, 0x00000414, 0x00000411, 0x00000412, 0x00000413, 0x00000410, 0x000200fe, 0x00000414, 0x000200f8, 0x00000405, 0x0004003d, 0x0000000e, 0x00000416, 0x00000035, 0x000500aa, 0x00000048, 0x00000418, 0x00000416, 0x00000417, 0x000300f7, 0x0000041a, 0x00000000, 0x000400fa, 0x00000418, 0x00000419, 0x0000041a, 0x000200f8, 0x00000419, 0x0004003d, 0x00000017, 0x0000041b, 0x00000033, 0x0008004f, 0x0000000c, 0x0000041c, 0x0000041b, 0x0000041b, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x0000041d, 0x000002df, 0x0005008e, 0x0000000c, 0x0000041e, 0x0000041c, 0x0000041d, 0x0004003d, 0x00000017, 0x0000041f, 0x00000034, 0x0008004f, 0x0000000c, 0x00000420, 0x0000041f, 0x0000041f, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000421, 0x000002e2, 0x0005008e, 0x0000000c, 0x00000422, 0x00000420, 0x00000421, 0x00050081, 0x0000000c, 0x00000423, 0x0000041e, 0x00000422, 0x0004003d, 0x0000000c, 0x00000424, 0x00000036, 0x0004003d, 0x0000000c, 0x00000425, 0x00000037, 0x0008000c, 0x0000000c, 0x00000426, 0x00000001, 0x0000002b, 0x00000423, 0x00000424, 0x00000425, 0x0004003d, 0x00000006, 0x00000427, 0x000002df, 0x00050051, 0x00000006, 0x00000428, 0x00000426, 0x00000000, 0x00050051, 0x00000006, 0x00000429, 0x00000426, 0x00000001, 0x00050051, 0x00000006, 0x0000042a, 0x00000426, 0x00000002, 0x00070050, 0x00000017, 0x0000042b, 0x00000428, 0x00000429, 0x0000042a, 0x00000427, 0x000200fe, 0x0000042b, 0x000200f8, 0x0000041a, 0x0004003d, 0x0000000e, 0x0000042d, 0x00000035, 0x000500aa, 0x00000048, 0x0000042f, 0x0000042d, 0x0000042e, 0x000300f7, 0x00000431, 0x00000000, 0x000400fa, 0x0000042f, 0x00000430, 0x00000431, 0x000200f8, 0x00000430, 0x0004003d, 0x00000017, 0x00000432, 0x00000033, 0x0008004f, 0x0000000c, 0x00000433, 0x00000432, 0x00000432, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000434, 0x000002e5, 0x0005008e, 0x0000000c, 0x00000435, 0x00000433, 0x00000434, 0x0004003d, 0x00000017, 0x00000436, 0x00000034, 0x0008004f, 0x0000000c, 0x00000437, 0x00000436, 0x00000436, 0x00000000, 0x00000001, 0x00000002, 0x00050081, 0x0000000c, 0x00000438, 0x00000435, 0x00000437, 0x0004003d, 0x0000000c, 0x00000439, 0x00000036, 0x0004003d, 0x0000000c, 0x0000043a, 0x00000037, 0x0008000c, 0x0000000c, 0x0000043b, 0x00000001, 0x0000002b, 0x00000438, 0x00000439, 0x0000043a, 0x0004003d, 0x00000006, 0x0000043c, 0x000002e8, 0x00050051, 0x00000006, 0x0000043d, 0x0000043b, 0x00000000, 0x00050051, 0x00000006, 0x0000043e, 0x0000043b, 0x00000001, 0x00050051, 0x00000006, 0x0000043f, 0x0000043b, 0x00000002, 0x00070050, 0x00000017, 0x00000440, 0x0000043d, 0x0000043e, 0x0000043f, 0x0000043c, 0x000200fe, 0x00000440, 0x000200f8, 0x00000431, 0x0004003d, 0x0000000e, 0x00000442, 0x00000035, 0x000500aa, 0x00000048, 0x00000444, 0x00000442, 0x00000443, 0x000300f7, 0x00000446, 0x00000000, 0x000400fa, 0x00000444, 0x00000445, 0x00000446, 0x000200f8, 0x00000445, 0x0004003d, 0x00000017, 0x00000447, 0x00000034, 0x0008004f, 0x0000000c, 0x00000448, 0x00000447, 0x00000447, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000449, 0x000002dc, 0x0005008e, 0x0000000c, 0x0000044a, 0x00000448, 0x00000449, 0x0004003d, 0x0000000c, 0x0000044b, 0x00000036, 0x0004003d, 0x0000000c, 0x0000044c, 0x00000037, 0x0008000c, 0x0000000c, 0x0000044d, 0x00000001, 0x0000002b, 0x0000044a, 0x0000044b, 0x0000044c, 0x0004003d, 0x00000006, 0x0000044e, 0x000002df, 0x0004003d, 0x00000006, 0x0000044f, 0x000002dc, 0x00050085, 0x00000006, 0x00000450, 0x0000044e, 0x0000044f, 0x0008000c, 0x00000006, 0x00000451, 0x00000001, 0x0000002b, 0x00000450, 0x00000047, 0x0000004b, 0x00050051, 0x00000006, 0x00000452, 0x0000044d, 0x00000000, 0x00050051, 0x00000006, 0x00000453, 0x0000044d, 0x00000001, 0x00050051, 0x00000006, 0x00000454, 0x0000044d, 0x00000002, 0x00070050, 0x00000017, 0x00000455, 0x00000452, 0x00000453, 0x00000454, 0x00000451, 0x000200fe, 0x00000455, 0x000200f8, 0x00000446, 0x0004003d, 0x0000000e, 0x00000457, 0x00000035, 0x000500aa, 0x00000048, 0x00000459, 0x00000457, 0x00000458, 0x000300f7, 0x0000045b, 0x00000000, 0x000400fa, 0x00000459, 0x0000045a, 0x0000045b, 0x000200f8, 0x0000045a, 0x0004003d, 0x00000017, 0x0000045c, 0x00000033, 0x0008004f, 0x0000000c, 0x0000045d, 0x0000045c, 0x0000045c, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x0000045e, 0x000002e5, 0x0005008e, 0x0000000c, 0x0000045f, 0x0000045d, 0x0000045e, 0x0004003d, 0x00000017, 0x00000460, 0x00000034, 0x0008004f, 0x0000000c, 0x00000461, 0x00000460, 0x00000460, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000462, 0x000002e2, 0x0005008e, 0x0000000c, 0x00000463, 0x00000461, 0x00000462, 0x00050081, 0x0000000c, 0x00000464, 0x0000045f, 0x00000463, 0x0004003d, 0x0000000c, 0x00000465, 0x00000036, 0x0004003d, 0x0000000c, 0x00000466, 0x00000037, 0x0008000c, 0x0000000c, 0x00000467, 0x00000001, 0x0000002b, 0x00000464, 0x00000465, 0x00000466, 0x0004003d, 0x00000006, 0x00000468, 0x000002dc, 0x0004003d, 0x00000006, 0x00000469, 0x000002e5, 0x00050085, 0x00000006, 0x0000046a, 0x00000468, 0x00000469, 0x0004003d, 0x00000006, 0x0000046b, 0x000002df, 0x0004003d, 0x00000006, 0x0000046c, 0x000002e2, 0x00050085, 0x00000006, 0x0000046d, 0x0000046b, 0x0000046c, 0x00050081, 0x00000006, 0x0000046e, 0x0000046a, 0x0000046d, 0x0008000c, 0x00000006, 0x0000046f, 0x00000001, 0x0000002b, 0x0000046e, 0x00000047, 0x0000004b, 0x00050051, 0x00000006, 0x00000470, 0x00000467, 0x00000000, 0x00050051, 0x00000006, 0x00000471, 0x00000467, 0x00000001, 0x00050051, 0x00000006, 0x00000472, 0x00000467, 0x00000002, 0x00070050, 0x00000017, 0x00000473, 0x00000470, 0x00000471, 0x00000472, 0x0000046f, 0x000200fe, 0x00000473, 0x000200f8, 0x0000045b, 0x0004003d, 0x0000000e, 0x00000475, 0x00000035, 0x000500aa, 0x00000048, 0x00000477, 0x00000475, 0x00000476, 0x000300f7, 0x00000479, 0x00000000, 0x000400fa, 0x00000477, 0x00000478, 0x00000479, 0x000200f8, 0x00000478, 0x0004003d, 0x00000017, 0x0000047a, 0x00000033, 0x0008004f, 0x0000000c, 0x0000047b, 0x0000047a, 0x0000047a, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x0000047c, 0x000002e5, 0x0005008e, 0x0000000c, 0x0000047d, 0x0000047b, 0x0000047c, 0x0004003d, 0x00000017, 0x0000047e, 0x00000034, 0x0008004f, 0x0000000c, 0x0000047f, 0x0000047e, 0x0000047e, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000480, 0x000002e2, 0x0005008e, 0x0000000c, 0x00000481, 0x0000047f, 0x00000480, 0x00050081, 0x0000000c, 0x00000482, 0x0000047d, 0x00000481, 0x0004003d, 0x00000017, 0x00000483, 0x00000033, 0x0008004f, 0x0000000c, 0x00000484, 0x00000483, 0x00000483, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000485, 0x000002df, 0x0005008e, 0x0000000c, 0x00000486, 0x00000484, 0x00000485, 0x0004003d, 0x00000017, 0x00000487, 0x00000034, 0x0008004f, 0x0000000c, 0x00000488, 0x00000487, 0x00000487, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000489, 0x000002dc, 0x0005008e, 0x0000000c, 0x0000048a, 0x00000488, 0x00000489, 0x00050083, 0x0000000c, 0x0000048b, 0x00000486, 0x0000048a, 0x0006000c, 0x0000000c, 0x0000048c, 0x00000001, 0x00000004, 0x0000048b, 0x00050081, 0x0000000c, 0x0000048d, 0x00000482, 0x0000048c, 0x0004003d, 0x0000000c, 0x0000048e, 0x00000036, 0x0004003d, 0x0000000c, 0x0000048f, 0x00000037, 0x0008000c, 0x0000000c, 0x00000490, 0x00000001, 0x0000002b, 0x0000048d, 0x0000048e, 0x0000048f, 0x0004003d, 0x00000006, 0x00000491, 0x000002e8, 0x00050051, 0x00000006, 0x00000492, 0x00000490, 0x00000000, 0x00050051, 0x00000006, 0x00000493, 0x00000490, 0x00000001, 0x00050051, 0x00000006, 0x00000494, 0x00000490, 0x00000002, 0x00070050, 0x00000017, 0x00000495, 0x00000492, 0x00000493, 0x00000494, 0x00000491, 0x000200fe, 0x00000495, 0x000200f8, 0x00000479, 0x0004003d, 0x00000017, 0x00000497, 0x00000034, 0x000200fe, 0x00000497, 0x00010038, 0x00050036, 0x00000017, 0x00000043, 0x00000000, 0x0000003a, 0x00030037, 0x00000018, 0x0000003b, 0x00030037, 0x0000000f, 0x0000003c, 0x00030037, 0x00000018, 0x0000003d, 0x00030037, 0x00000018, 0x0000003e, 0x00030037, 0x00000018, 0x0000003f, 0x00030037, 0x00000018, 0x00000040, 0x00030037, 0x00000018, 0x00000041, 0x00030037, 0x0000000f, 0x00000042, 0x000200f8, 0x00000044, 0x0004003b, 0x0000000f, 0x0000049a, 0x00000007, 0x0004003b, 0x00000007, 0x000004a4, 0x00000007, 0x0004003b, 0x00000007, 0x000004a9, 0x00000007, 0x0004003b, 0x0000000d, 0x000004ae, 0x00000007, 0x0004003b, 0x0000000d, 0x000004b1, 0x00000007, 0x0004003b, 0x00000007, 0x000004b8, 0x00000007, 0x0004003b, 0x0000000d, 0x000004bc, 0x00000007, 0x0004003b, 0x0000000d, 0x000004c0, 0x00000007, 0x0004003b, 0x00000018, 0x000004ce, 0x00000007, 0x0004003b, 0x0000000d, 0x000004d5, 0x00000007, 0x0004003b, 0x00000007, 0x000004ec, 0x00000007, 0x0004003b, 0x00000018, 0x000004fd, 0x00000007, 0x0004003b, 0x00000018, 0x0000050a, 0x00000007, 0x0004003b, 0x0000000f, 0x00000517, 0x00000007, 0x0004003b, 0x00000018, 0x0000051b, 0x00000007, 0x0004003b, 0x00000018, 0x0000051d, 0x00000007, 0x0004003b, 0x0000000f, 0x0000051f, 0x00000007, 0x0004003b, 0x0000000d, 0x00000521, 0x00000007, 0x0004003b, 0x0000000d, 0x00000523, 0x00000007, 0x0004003d, 0x0000000e, 0x0000049b, 0x0000003c, 0x000500c3, 0x0000000e, 0x0000049c, 0x0000049b, 0x00000082, 0x000500c7, 0x0000000e, 0x0000049d, 0x0000049c, 0x000000a9, 0x0003003e, 0x0000049a, 0x0000049d, 0x0004003d, 0x0000000e, 0x0000049e, 0x0000049a, 0x000500aa, 0x00000048, 0x0000049f, 0x0000049e, 0x00000069, 0x000300f7, 0x000004a1, 0x00000000, 0x000400fa, 0x0000049f, 0x000004a0, 0x000004a1, 0x000200f8, 0x000004a0, 0x0004003d, 0x00000017, 0x000004a2, 0x0000003b, 0x000200fe, 0x000004a2, 0x000200f8, 0x000004a1, 0x0004003d, 0x0000000e, 0x000004a5, 0x00000042, 0x000500ad, 0x00000048, 0x000004a6, 0x000004a5, 0x00000069, 0x000600a9, 0x00000006, 0x000004a8, 0x000004a6, 0x000004a7, 0x00000047, 0x0003003e, 0x000004a4, 0x000004a8, 0x0004003d, 0x0000000e, 0x000004aa, 0x00000042, 0x000500ad, 0x00000048, 0x000004ab, 0x000004aa, 0x00000069, 0x000600a9, 0x00000006, 0x000004ad, 0x000004ab, 0x000004ac, 0x0000004b, 0x0003003e, 0x000004a9, 0x000004ad, 0x0004003d, 0x00000006, 0x000004af, 0x000004a4, 0x00060050, 0x0000000c, 0x000004b0, 0x000004af, 0x000004af, 0x000004af, 0x0003003e, 0x000004ae, 0x000004b0, 0x0004003d, 0x00000006, 0x000004b2, 0x000004a9, 0x00060050, 0x0000000c, 0x000004b3, 0x000004b2, 0x000004b2, 0x000004b2, 0x0003003e, 0x000004b1, 0x000004b3, 0x0004003d, 0x0000000e, 0x000004b4, 0x0000049a, 0x000500aa, 0x00000048, 0x000004b5, 0x000004b4, 0x00000234, 0x000300f7, 0x000004b7, 0x00000000, 0x000400fa, 0x000004b5, 0x000004b6, 0x000004b7, 0x000200f8, 0x000004b6, 0x00050041, 0x00000007, 0x000004b9, 0x0000003b, 0x00000109, 0x0004003d, 0x00000006, 0x000004ba, 0x000004b9, 0x0008000c, 0x00000006, 0x000004bb, 0x00000001, 0x0000002b, 0x000004ba, 0x00000047, 0x0000004b, 0x0003003e, 0x000004b8, 0x000004bb, 0x0004003d, 0x00000006, 0x000004bd, 0x000004b8, 0x000500ba, 0x00000048, 0x000004bf, 0x000004bd, 0x000004be, 0x000300f7, 0x000004c2, 0x00000000, 0x000400fa, 0x000004bf, 0x000004c1, 0x000004cb, 0x000200f8, 0x000004c1, 0x0004003d, 0x00000017, 0x000004c3, 0x0000003b, 0x0008004f, 0x0000000c, 0x000004c4, 0x000004c3, 0x000004c3, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000004c5, 0x000004b8, 0x00060050, 0x0000000c, 0x000004c6, 0x000004c5, 0x000004c5, 0x000004c5, 0x00050088, 0x0000000c, 0x000004c7, 0x000004c4, 0x000004c6, 0x0004003d, 0x0000000c, 0x000004c8, 0x000004ae, 0x0004003d, 0x0000000c, 0x000004c9, 0x000004b1, 0x0008000c, 0x0000000c, 0x000004ca, 0x00000001, 0x0000002b, 0x000004c7, 0x000004c8, 0x000004c9, 0x0003003e, 0x000004c0, 0x000004ca, 0x000200f9, 0x000004c2, 0x000200f8, 0x000004cb, 0x0003003e, 0x000004c0, 0x000004cc, 0x000200f9, 0x000004c2, 0x000200f8, 0x000004c2, 0x0004003d, 0x0000000c, 0x000004cd, 0x000004c0, 0x0003003e, 0x000004bc, 0x000004cd, 0x0004003d, 0x0000000c, 0x000004cf, 0x000004bc, 0x0004003d, 0x00000006, 0x000004d0, 0x000004b8, 0x00050051, 0x00000006, 0x000004d1, 0x000004cf, 0x00000000, 0x00050051, 0x00000006, 0x000004d2, 0x000004cf, 0x00000001, 0x00050051, 0x00000006, 0x000004d3, 0x000004cf, 0x00000002, 0x00070050, 0x00000017, 0x000004d4, 0x000004d1, 0x000004d2, 0x000004d3, 0x000004d0, 0x0003003e, 0x000004ce, 0x000004d4, 0x0004003d, 0x00000017, 0x000004d6, 0x0000003d, 0x0004003d, 0x00000017, 0x000004d7, 0x000004ce, 0x00050094, 0x00000006, 0x000004d8, 0x000004d6, 0x000004d7, 0x00050041, 0x00000007, 0x000004d9, 0x00000041, 0x00000072, 0x0004003d, 0x00000006, 0x000004da, 0x000004d9, 0x00050081, 0x00000006, 0x000004db, 0x000004d8, 0x000004da, 0x0004003d, 0x00000017, 0x000004dc, 0x0000003e, 0x0004003d, 0x00000017, 0x000004dd, 0x000004ce, 0x00050094, 0x00000006, 0x000004de, 0x000004dc, 0x000004dd, 0x00050041, 0x00000007, 0x000004df, 0x00000041, 0x00000077, 0x0004003d, 0x00000006, 0x000004e0, 0x000004df, 0x00050081, 0x00000006, 0x000004e1, 0x000004de, 0x000004e0, 0x0004003d, 0x00000017, 0x000004e2, 0x0000003f, 0x0004003d, 0x00000017, 0x000004e3, 0x000004ce, 0x00050094, 0x00000006, 0x000004e4, 0x000004e2, 0x000004e3, 0x00050041, 0x00000007, 0x000004e5, 0x00000041, 0x0000007c, 0x0004003d, 0x00000006, 0x000004e6, 0x000004e5, 0x00050081, 0x00000006, 0x000004e7, 0x000004e4, 0x000004e6, 0x00060050, 0x0000000c, 0x000004e8, 0x000004db, 0x000004e1, 0x000004e7, 0x0004003d, 0x0000000c, 0x000004e9, 0x000004ae, 0x0004003d, 0x0000000c, 0x000004ea, 0x000004b1, 0x0008000c, 0x0000000c, 0x000004eb, 0x00000001, 0x0000002b, 0x000004e8, 0x000004e9, 0x000004ea, 0x0003003e, 0x000004d5, 0x000004eb, 0x0004003d, 0x00000017, 0x000004ed, 0x00000040, 0x0004003d, 0x00000017, 0x000004ee, 0x000004ce, 0x00050094, 0x00000006, 0x000004ef, 0x000004ed, 0x000004ee, 0x00050041, 0x00000007, 0x000004f0, 0x00000041, 0x00000109, 0x0004003d, 0x00000006, 0x000004f1, 0x000004f0, 0x00050081, 0x00000006, 0x000004f2, 0x000004ef, 0x000004f1, 0x0008000c, 0x00000006, 0x000004f3, 0x00000001, 0x0000002b, 0x000004f2, 0x00000047, 0x0000004b, 0x0003003e, 0x000004ec, 0x000004f3, 0x0004003d, 0x0000000c, 0x000004f4, 0x000004d5, 0x0004003d, 0x00000006, 0x000004f5, 0x000004ec, 0x0005008e, 0x0000000c, 0x000004f6, 0x000004f4, 0x000004f5, 0x0004003d, 0x00000006, 0x000004f7, 0x000004ec, 0x00050051, 0x00000006, 0x000004f8, 0x000004f6, 0x00000000, 0x00050051, 0x00000006, 0x000004f9, 0x000004f6, 0x00000001, 0x00050051, 0x00000006, 0x000004fa, 0x000004f6, 0x00000002, 0x00070050, 0x00000017, 0x000004fb, 0x000004f8, 0x000004f9, 0x000004fa, 0x000004f7, 0x000200fe, 0x000004fb, 0x000200f8, 0x000004b7, 0x0004003d, 0x00000017, 0x000004fe, 0x00000041, 0x0008004f, 0x0000000c, 0x000004ff, 0x000004fe, 0x000004fe, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x0000000c, 0x00000500, 0x000004ae, 0x0004003d, 0x0000000c, 0x00000501, 0x000004b1, 0x0008000c, 0x0000000c, 0x00000502, 0x00000001, 0x0000002b, 0x000004ff, 0x00000500, 0x00000501, 0x00050041, 0x00000007, 0x00000503, 0x00000041, 0x00000109, 0x0004003d, 0x00000006, 0x00000504, 0x00000503, 0x0008000c, 0x00000006, 0x00000505, 0x00000001, 0x0000002b, 0x00000504, 0x00000047, 0x0000004b, 0x00050051, 0x00000006, 0x00000506, 0x00000502, 0x00000000, 0x00050051, 0x00000006, 0x00000507, 0x00000502, 0x00000001, 0x00050051, 0x00000006, 0x00000508, 0x00000502, 0x00000002, 0x00070050, 0x00000017, 0x00000509, 0x00000506, 0x00000507, 0x00000508, 0x00000505, 0x0003003e, 0x000004fd, 0x00000509, 0x0004003d, 0x00000017, 0x0000050b, 0x0000003b, 0x0008004f, 0x0000000c, 0x0000050c, 0x0000050b, 0x0000050b, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x0000000c, 0x0000050d, 0x000004ae, 0x0004003d, 0x0000000c, 0x0000050e, 0x000004b1, 0x0008000c, 0x0000000c, 0x0000050f, 0x00000001, 0x0000002b, 0x0000050c, 0x0000050d, 0x0000050e, 0x00050041, 0x00000007, 0x00000510, 0x0000003b, 0x00000109, 0x0004003d, 0x00000006, 0x00000511, 0x00000510, 0x0008000c, 0x00000006, 0x00000512, 0x00000001, 0x0000002b, 0x00000511, 0x00000047, 0x0000004b, 0x00050051, 0x00000006, 0x00000513, 0x0000050f, 0x00000000, 0x00050051, 0x00000006, 0x00000514, 0x0000050f, 0x00000001, 0x00050051, 0x00000006, 0x00000515, 0x0000050f, 0x00000002, 0x00070050, 0x00000017, 0x00000516, 0x00000513, 0x00000514, 0x00000515, 0x00000512, 0x0003003e, 0x0000050a, 0x00000516, 0x0004003d, 0x0000000e, 0x00000518, 0x0000003c, 0x000500c3, 0x0000000e, 0x00000519, 0x00000518, 0x000003c0, 0x000500c7, 0x0000000e, 0x0000051a, 0x00000519, 0x00000476, 0x0003003e, 0x00000517, 0x0000051a, 0x0004003d, 0x00000017, 0x0000051c, 0x000004fd, 0x0003003e, 0x0000051b, 0x0000051c, 0x0004003d, 0x00000017, 0x0000051e, 0x0000050a, 0x0003003e, 0x0000051d, 0x0000051e, 0x0004003d, 0x0000000e, 0x00000520, 0x00000517, 0x0003003e, 0x0000051f, 0x00000520, 0x0004003d, 0x0000000c, 0x00000522, 0x000004ae, 0x0003003e, 0x00000521, 0x00000522, 0x0004003d, 0x0000000c, 0x00000524, 0x000004b1, 0x0003003e, 0x00000523, 0x00000524, 0x00090039, 0x00000017, 0x00000525, 0x00000038, 0x0000051b, 0x0000051d, 0x0000051f, 0x00000521, 0x00000523, 0x000200fe, 0x00000525, 0x00010038 }; // 12544 words

pub const kSpv_blur_vert = [_]u32{ 0x07230203, 0x00010300, 0x000d000b, 0x0000003a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x00000033, 0x00040047, 0x00000016, 0x0000000b, 0x0000002a, 0x00050048, 0x0000001c, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001c, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000001c, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x0000001c, 0x00000003, 0x00000023, 0x00000018, 0x00050048, 0x0000001c, 0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x0000001c, 0x00000005, 0x00000023, 0x00000028, 0x00050048, 0x0000001c, 0x00000006, 0x00000023, 0x00000030, 0x00050048, 0x0000001c, 0x00000007, 0x00000023, 0x00000038, 0x00050048, 0x0000001c, 0x00000008, 0x00000023, 0x0000003c, 0x00030047, 0x0000001c, 0x00000002, 0x00050048, 0x00000031, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000031, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000031, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000031, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000031, 0x00000002, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a, 0x0000000b, 0x00000006, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b, 0x0004002b, 0x00000006, 0x0000000d, 0x00000000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x3f800000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0005002c, 0x00000007, 0x00000012, 0x0000000f, 0x0000000f, 0x0009002c, 0x0000000c, 0x00000013, 0x0000000e, 0x00000010, 0x00000011, 0x00000011, 0x00000010, 0x00000012, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x00040020, 0x00000015, 0x00000001, 0x00000014, 0x0004003b, 0x00000015, 0x00000016, 0x00000001, 0x00040020, 0x00000018, 0x00000007, 0x0000000c, 0x000b001e, 0x0000001c, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000006, 0x00000014, 0x00040020, 0x0000001d, 0x00000009, 0x0000001c, 0x0004003b, 0x0000001d, 0x0000001e, 0x00000009, 0x0004002b, 0x00000014, 0x0000001f, 0x00000000, 0x00040020, 0x00000020, 0x00000009, 0x00000007, 0x0004002b, 0x00000014, 0x00000026, 0x00000001, 0x0004002b, 0x00000006, 0x0000002a, 0x40000000, 0x00040017, 0x0000002e, 0x00000006, 0x00000004, 0x0004002b, 0x0000000a, 0x0000002f, 0x00000001, 0x0004001c, 0x00000030, 0x00000006, 0x0000002f, 0x0006001e, 0x00000031, 0x0000002e, 0x00000006, 0x00000030, 0x00000030, 0x00040020, 0x00000032, 0x00000003, 0x00000031, 0x0004003b, 0x00000032, 0x00000033, 0x00000003, 0x00040020, 0x00000038, 0x00000003, 0x0000002e, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000018, 0x00000019, 0x00000007, 0x0004003d, 0x00000014, 0x00000017, 0x00000016, 0x0003003e, 0x00000019, 0x00000013, 0x00050041, 0x00000008, 0x0000001a, 0x00000019, 0x00000017, 0x0004003d, 0x00000007, 0x0000001b, 0x0000001a, 0x00050041, 0x00000020, 0x00000021, 0x0000001e, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022, 0x00000021, 0x00050085, 0x00000007, 0x00000023, 0x0000001b, 0x00000022, 0x00050041, 0x00000020, 0x00000027, 0x0000001e, 0x00000026, 0x0004003d, 0x00000007, 0x00000028, 0x00000027, 0x00050088, 0x00000007, 0x00000029, 0x00000023, 0x00000028, 0x0005008e, 0x00000007, 0x0000002b, 0x00000029, 0x0000002a, 0x00050083, 0x00000007, 0x0000002d, 0x0000002b, 0x00000012, 0x00050051, 0x00000006, 0x00000035, 0x0000002d, 0x00000000, 0x00050051, 0x00000006, 0x00000036, 0x0000002d, 0x00000001, 0x00070050, 0x0000002e, 0x00000037, 0x00000035, 0x00000036, 0x0000000d, 0x0000000f, 0x00050041, 0x00000038, 0x00000039, 0x00000033, 0x0000001f, 0x0003003e, 0x00000039, 0x00000037, 0x000100fd, 0x00010038 }; // 336 words

pub const kSpv_blur_frag = [_]u32{ 0x07230203, 0x00010300, 0x000d000b, 0x00000092, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000008a, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x0000000c, 0x0000000b, 0x0000000f, 0x00050048, 0x00000010, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000010, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000010, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000010, 0x00000003, 0x00000023, 0x00000018, 0x00050048, 0x00000010, 0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x00000010, 0x00000005, 0x00000023, 0x00000028, 0x00050048, 0x00000010, 0x00000006, 0x00000023, 0x00000030, 0x00050048, 0x00000010, 0x00000007, 0x00000023, 0x00000038, 0x00050048, 0x00000010, 0x00000008, 0x00000023, 0x0000003c, 0x00030047, 0x00000010, 0x00000002, 0x00040047, 0x0000002a, 0x00000022, 0x00000000, 0x00040047, 0x0000002a, 0x00000021, 0x00000000, 0x00040047, 0x0000008a, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040017, 0x0000000a, 0x00000006, 0x00000004, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x00040015, 0x0000000f, 0x00000020, 0x00000001, 0x000b001e, 0x00000010, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000007, 0x00000006, 0x0000000f, 0x00040020, 0x00000011, 0x00000009, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000009, 0x0004002b, 0x0000000f, 0x00000013, 0x00000003, 0x00040020, 0x00000014, 0x00000009, 0x00000007, 0x0004002b, 0x00000006, 0x0000001a, 0x40000000, 0x0004002b, 0x0000000f, 0x0000001b, 0x00000007, 0x00040020, 0x0000001c, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000023, 0x38d1b717, 0x00090019, 0x00000027, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x00000028, 0x00000027, 0x00040020, 0x00000029, 0x00000000, 0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000000, 0x0004002b, 0x0000000f, 0x0000002d, 0x00000004, 0x0004002b, 0x0000000f, 0x00000030, 0x00000005, 0x0004002b, 0x0000000f, 0x00000034, 0x00000002, 0x0004002b, 0x00000006, 0x0000003a, 0x3f800000, 0x0004002b, 0x0000000f, 0x0000003d, 0x00000001, 0x0004002b, 0x0000000f, 0x00000044, 0x00000040, 0x00020014, 0x00000045, 0x0004002b, 0x0000000f, 0x00000048, 0x00000008, 0x00040020, 0x00000049, 0x00000009, 0x0000000f, 0x0004002b, 0x0000000f, 0x0000005c, 0x00000006, 0x00040020, 0x00000089, 0x00000003, 0x0000000a, 0x0004003b, 0x00000089, 0x0000008a, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c, 0x0007004f, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x00000000, 0x00000001, 0x00050041, 0x00000014, 0x00000015, 0x00000012, 0x00000013, 0x0004003d, 0x00000007, 0x00000016, 0x00000015, 0x00050081, 0x00000007, 0x00000017, 0x0000000e, 0x00000016, 0x00050041, 0x0000001c, 0x0000001d, 0x00000012, 0x0000001b, 0x0004003d, 0x00000006, 0x0000001e, 0x0000001d, 0x00050085, 0x00000006, 0x0000001f, 0x0000001a, 0x0000001e, 0x00050085, 0x00000006, 0x00000022, 0x0000001f, 0x0000001e, 0x0007000c, 0x00000006, 0x00000024, 0x00000001, 0x00000028, 0x00000022, 0x00000023, 0x0004003d, 0x00000028, 0x0000002b, 0x0000002a, 0x00050041, 0x00000014, 0x0000002e, 0x00000012, 0x0000002d, 0x0004003d, 0x00000007, 0x0000002f, 0x0000002e, 0x00050041, 0x00000014, 0x00000031, 0x00000012, 0x00000030, 0x0004003d, 0x00000007, 0x00000032, 0x00000031, 0x0008000c, 0x00000007, 0x00000033, 0x00000001, 0x0000002b, 0x00000017, 0x0000002f, 0x00000032, 0x00050041, 0x00000014, 0x00000035, 0x00000012, 0x00000034, 0x0004003d, 0x00000007, 0x00000036, 0x00000035, 0x00050085, 0x00000007, 0x00000037, 0x00000033, 0x00000036, 0x00050057, 0x0000000a, 0x00000038, 0x0000002b, 0x00000037, 0x000200f9, 0x0000003e, 0x000200f8, 0x0000003e, 0x000700f5, 0x00000006, 0x00000091, 0x0000003a, 0x00000005, 0x00000086, 0x00000041, 0x000700f5, 0x0000000a, 0x00000090, 0x00000038, 0x00000005, 0x00000082, 0x00000041, 0x000700f5, 0x0000000f, 0x0000008f, 0x0000003d, 0x00000005, 0x00000088, 0x00000041, 0x000500b3, 0x00000045, 0x00000046, 0x0000008f, 0x00000044, 0x000400f6, 0x00000040, 0x00000041, 0x00000000, 0x000400fa, 0x00000046, 0x0000003f, 0x00000040, 0x000200f8, 0x0000003f, 0x00050041, 0x00000049, 0x0000004a, 0x00000012, 0x00000048, 0x0004003d, 0x0000000f, 0x0000004b, 0x0000004a, 0x000500ad, 0x00000045, 0x0000004c, 0x0000008f, 0x0000004b, 0x000300f7, 0x0000004e, 0x00000000, 0x000400fa, 0x0000004c, 0x0000004d, 0x0000004e, 0x000200f8, 0x0000004d, 0x000200f9, 0x00000040, 0x000200f8, 0x0000004e, 0x0004006f, 0x00000006, 0x00000052, 0x0000008f, 0x00050085, 0x00000006, 0x00000056, 0x00000052, 0x00000052, 0x0004007f, 0x00000006, 0x00000057, 0x00000056, 0x00050088, 0x00000006, 0x00000059, 0x00000057, 0x00000024, 0x0006000c, 0x00000006, 0x0000005a, 0x00000001, 0x0000001b, 0x00000059, 0x00050041, 0x00000014, 0x0000005d, 0x00000012, 0x0000005c, 0x0004003d, 0x00000007, 0x0000005e, 0x0000005d, 0x0005008e, 0x00000007, 0x00000060, 0x0000005e, 0x00000052, 0x00050081, 0x00000007, 0x00000064, 0x00000017, 0x00000060, 0x0008000c, 0x00000007, 0x00000069, 0x00000001, 0x0000002b, 0x00000064, 0x0000002f, 0x00000032, 0x00050085, 0x00000007, 0x0000006c, 0x00000069, 0x00000036, 0x00050057, 0x0000000a, 0x0000006d, 0x0000002b, 0x0000006c, 0x0005008e, 0x0000000a, 0x0000006f, 0x0000006d, 0x0000005a, 0x00050081, 0x0000000a, 0x00000071, 0x00000090, 0x0000006f, 0x00050083, 0x00000007, 0x00000075, 0x00000017, 0x00000060, 0x0008000c, 0x00000007, 0x0000007a, 0x00000001, 0x0000002b, 0x00000075, 0x0000002f, 0x00000032, 0x00050085, 0x00000007, 0x0000007d, 0x0000007a, 0x00000036, 0x00050057, 0x0000000a, 0x0000007e, 0x0000002b, 0x0000007d, 0x0005008e, 0x0000000a, 0x00000080, 0x0000007e, 0x0000005a, 0x00050081, 0x0000000a, 0x00000082, 0x00000071, 0x00000080, 0x0008000c, 0x00000006, 0x00000086, 0x00000001, 0x00000032, 0x0000001a, 0x0000005a, 0x00000091, 0x000200f9, 0x00000041, 0x000200f8, 0x00000041, 0x00050080, 0x0000000f, 0x00000088, 0x0000008f, 0x0000003d, 0x000200f9, 0x0000003e, 0x000200f8, 0x00000040, 0x00070050, 0x0000000a, 0x0000008d, 0x00000091, 0x00000091, 0x00000091, 0x00000091, 0x00050088, 0x0000000a, 0x0000008e, 0x00000090, 0x0000008d, 0x0003003e, 0x0000008a, 0x0000008e, 0x000100fd, 0x00010038 }; // 543 words
pub const kSpv_blend_vert = [_]u32{ 0x07230203, 0x00010300, 0x000d000b, 0x00000044, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x0000003b, 0x00000043, 0x00040047, 0x00000016, 0x0000000b, 0x0000002a, 0x00050048, 0x0000001d, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001d, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000001d, 0x00000002, 0x00000023, 0x00000018, 0x00050048, 0x0000001d, 0x00000003, 0x00000023, 0x00000020, 0x00050048, 0x0000001d, 0x00000004, 0x00000023, 0x00000028, 0x00050048, 0x0000001d, 0x00000005, 0x00000023, 0x0000002c, 0x00030047, 0x0000001d, 0x00000002, 0x00050048, 0x00000039, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000039, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000039, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000039, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000039, 0x00000002, 0x00040047, 0x00000043, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a, 0x0000000b, 0x00000006, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b, 0x0004002b, 0x00000006, 0x0000000d, 0x00000000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x3f800000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0005002c, 0x00000007, 0x00000012, 0x0000000f, 0x0000000f, 0x0009002c, 0x0000000c, 0x00000013, 0x0000000e, 0x00000010, 0x00000011, 0x00000011, 0x00000010, 0x00000012, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x00040020, 0x00000015, 0x00000001, 0x00000014, 0x0004003b, 0x00000015, 0x00000016, 0x00000001, 0x00040020, 0x00000018, 0x00000007, 0x0000000c, 0x00040017, 0x0000001c, 0x00000006, 0x00000004, 0x0008001e, 0x0000001d, 0x0000001c, 0x00000007, 0x00000007, 0x00000007, 0x00000014, 0x00000014, 0x00040020, 0x0000001e, 0x00000009, 0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000009, 0x0004002b, 0x00000014, 0x00000020, 0x00000000, 0x00040020, 0x00000021, 0x00000009, 0x0000001c, 0x0004002b, 0x00000014, 0x0000002e, 0x00000001, 0x00040020, 0x0000002f, 0x00000009, 0x00000007, 0x0004002b, 0x00000006, 0x00000033, 0x40000000, 0x0004002b, 0x0000000a, 0x00000037, 0x00000001, 0x0004001c, 0x00000038, 0x00000006, 0x00000037, 0x0006001e, 0x00000039, 0x0000001c, 0x00000006, 0x00000038, 0x00000038, 0x00040020, 0x0000003a, 0x00000003, 0x00000039, 0x0004003b, 0x0000003a, 0x0000003b, 0x00000003, 0x00040020, 0x00000040, 0x00000003, 0x0000001c, 0x00040020, 0x00000042, 0x00000003, 0x00000007, 0x0004003b, 0x00000042, 0x00000043, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000018, 0x00000019, 0x00000007, 0x0004003d, 0x00000014, 0x00000017, 0x00000016, 0x0003003e, 0x00000019, 0x00000013, 0x00050041, 0x00000008, 0x0000001a, 0x00000019, 0x00000017, 0x0004003d, 0x00000007, 0x0000001b, 0x0000001a, 0x00050041, 0x00000021, 0x00000022, 0x0000001f, 0x00000020, 0x0004003d, 0x0000001c, 0x00000023, 0x00000022, 0x0007004f, 0x00000007, 0x00000024, 0x00000023, 0x00000023, 0x00000002, 0x00000003, 0x00050085, 0x00000007, 0x00000025, 0x0000001b, 0x00000024, 0x0007004f, 0x00000007, 0x00000029, 0x00000023, 0x00000023, 0x00000000, 0x00000001, 0x0008000c, 0x00000007, 0x0000002b, 0x00000001, 0x00000032, 0x0000001b, 0x00000024, 0x00000029, 0x00050041, 0x0000002f, 0x00000030, 0x0000001f, 0x0000002e, 0x0004003d, 0x00000007, 0x00000031, 0x00000030, 0x00050085, 0x00000007, 0x00000032, 0x0000002b, 0x00000031, 0x0005008e, 0x00000007, 0x00000034, 0x00000032, 0x00000033, 0x00050083, 0x00000007, 0x00000036, 0x00000034, 0x00000012, 0x00050051, 0x00000006, 0x0000003d, 0x00000036, 0x00000000, 0x00050051, 0x00000006, 0x0000003e, 0x00000036, 0x00000001, 0x00070050, 0x0000001c, 0x0000003f, 0x0000003d, 0x0000003e, 0x0000000d, 0x0000000f, 0x00050041, 0x00000040, 0x00000041, 0x0000003b, 0x00000020, 0x0003003e, 0x00000041, 0x0000003f, 0x0003003e, 0x00000043, 0x00000025, 0x000100fd, 0x00010038 }; // 360 words
pub const kSpv_blend_frag = [_]u32{ 0x07230203, 0x00010300, 0x000d000b, 0x00000112, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000011, 0x000000ea, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x0000000d, 0x00000022, 0x00000000, 0x00040047, 0x0000000d, 0x00000021, 0x00000000, 0x00040047, 0x00000011, 0x0000001e, 0x00000000, 0x00050048, 0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000014, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x00000014, 0x00000002, 0x00000023, 0x00000018, 0x00050048, 0x00000014, 0x00000003, 0x00000023, 0x00000020, 0x00050048, 0x00000014, 0x00000004, 0x00000023, 0x00000028, 0x00050048, 0x00000014, 0x00000005, 0x00000023, 0x0000002c, 0x00030047, 0x00000014, 0x00000002, 0x00040047, 0x0000001e, 0x00000022, 0x00000000, 0x00040047, 0x0000001e, 0x00000021, 0x00000001, 0x00040047, 0x000000ea, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00090019, 0x0000000a, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x0000000b, 0x0000000a, 0x00040020, 0x0000000c, 0x00000000, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000000, 0x00040017, 0x0000000f, 0x00000006, 0x00000002, 0x00040020, 0x00000010, 0x00000001, 0x0000000f, 0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x00040015, 0x00000013, 0x00000020, 0x00000001, 0x0008001e, 0x00000014, 0x00000007, 0x0000000f, 0x0000000f, 0x0000000f, 0x00000013, 0x00000013, 0x00040020, 0x00000015, 0x00000009, 0x00000014, 0x0004003b, 0x00000015, 0x00000016, 0x00000009, 0x0004002b, 0x00000013, 0x00000017, 0x00000002, 0x00040020, 0x00000018, 0x00000009, 0x0000000f, 0x0004003b, 0x0000000c, 0x0000001e, 0x00000000, 0x0004002b, 0x00000013, 0x00000021, 0x00000003, 0x0004002b, 0x00000013, 0x00000028, 0x00000005, 0x00040020, 0x00000029, 0x00000009, 0x00000013, 0x0004002b, 0x00000013, 0x0000002c, 0x00000000, 0x00020014, 0x0000002d, 0x0004002b, 0x00000006, 0x0000002f, 0xc77fe000, 0x0004002b, 0x00000006, 0x00000030, 0x00000000, 0x0004002b, 0x00000006, 0x00000036, 0x477fe000, 0x0004002b, 0x00000006, 0x00000037, 0x3f800000, 0x00040017, 0x00000039, 0x00000006, 0x00000003, 0x0004002b, 0x00000013, 0x00000070, 0x00000004, 0x0004002b, 0x00000006, 0x00000077, 0x40000000, 0x0004002b, 0x00000013, 0x000000c2, 0x00000001, 0x00040020, 0x000000e9, 0x00000003, 0x00000007, 0x0004003b, 0x000000e9, 0x000000ea, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000b, 0x0000000e, 0x0000000d, 0x0004003d, 0x0000000f, 0x00000012, 0x00000011, 0x00050041, 0x00000018, 0x00000019, 0x00000016, 0x00000017, 0x0004003d, 0x0000000f, 0x0000001a, 0x00000019, 0x00050085, 0x0000000f, 0x0000001b, 0x00000012, 0x0000001a, 0x00050057, 0x00000007, 0x0000001c, 0x0000000e, 0x0000001b, 0x0004003d, 0x0000000b, 0x0000001f, 0x0000001e, 0x00050041, 0x00000018, 0x00000022, 0x00000016, 0x00000021, 0x0004003d, 0x0000000f, 0x00000023, 0x00000022, 0x00050085, 0x0000000f, 0x00000024, 0x00000012, 0x00000023, 0x00050057, 0x00000007, 0x00000025, 0x0000001f, 0x00000024, 0x00050041, 0x00000029, 0x0000002a, 0x00000016, 0x00000028, 0x0004003d, 0x00000013, 0x0000002b, 0x0000002a, 0x000500ad, 0x0000002d, 0x0000002e, 0x0000002b, 0x0000002c, 0x000600a9, 0x00000006, 0x00000031, 0x0000002e, 0x0000002f, 0x00000030, 0x000600a9, 0x00000006, 0x00000038, 0x0000002e, 0x00000036, 0x00000037, 0x00060050, 0x00000039, 0x0000003d, 0x00000031, 0x00000031, 0x00000031, 0x00060050, 0x00000039, 0x00000040, 0x00000038, 0x00000038, 0x00000038, 0x0008004f, 0x00000039, 0x00000043, 0x0000001c, 0x0000001c, 0x00000000, 0x00000001, 0x00000002, 0x0008000c, 0x00000039, 0x00000046, 0x00000001, 0x0000002b, 0x00000043, 0x0000003d, 0x00000040, 0x00050051, 0x00000006, 0x0000004a, 0x0000001c, 0x00000003, 0x0008000c, 0x00000006, 0x0000004b, 0x00000001, 0x0000002b, 0x0000004a, 0x00000030, 0x00000037, 0x00050051, 0x00000006, 0x0000004c, 0x00000046, 0x00000000, 0x00050051, 0x00000006, 0x0000004d, 0x00000046, 0x00000001, 0x00050051, 0x00000006, 0x0000004e, 0x00000046, 0x00000002, 0x00070050, 0x00000007, 0x0000004f, 0x0000004c, 0x0000004d, 0x0000004e, 0x0000004b, 0x0008004f, 0x00000039, 0x00000052, 0x00000025, 0x00000025, 0x00000000, 0x00000001, 0x00000002, 0x0008000c, 0x00000039, 0x00000055, 0x00000001, 0x0000002b, 0x00000052, 0x0000003d, 0x00000040, 0x00050051, 0x00000006, 0x00000057, 0x00000025, 0x00000003, 0x0008000c, 0x00000006, 0x00000058, 0x00000001, 0x0000002b, 0x00000057, 0x00000030, 0x00000037, 0x00050051, 0x00000006, 0x00000059, 0x00000055, 0x00000000, 0x00050051, 0x00000006, 0x0000005a, 0x00000055, 0x00000001, 0x00050051, 0x00000006, 0x0000005b, 0x00000055, 0x00000002, 0x00070050, 0x00000007, 0x0000005c, 0x00000059, 0x0000005a, 0x0000005b, 0x00000058, 0x00050083, 0x00000006, 0x00000065, 0x00000037, 0x0000004b, 0x00050083, 0x00000006, 0x00000068, 0x00000037, 0x00000058, 0x0008000c, 0x00000006, 0x0000006e, 0x00000001, 0x00000032, 0x00000058, 0x00000065, 0x0000004b, 0x0008000c, 0x00000006, 0x0000006f, 0x00000001, 0x0000002b, 0x0000006e, 0x00000030, 0x00000037, 0x00050041, 0x00000029, 0x00000071, 0x00000016, 0x00000070, 0x0004003d, 0x00000013, 0x00000072, 0x00000071, 0x000500aa, 0x0000002d, 0x00000073, 0x00000072, 0x0000002c, 0x000300f7, 0x00000075, 0x00000000, 0x000400fa, 0x00000073, 0x00000074, 0x000000bf, 0x000200f8, 0x00000074, 0x0008004f, 0x00000039, 0x00000079, 0x0000004f, 0x0000004f, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x0000007a, 0x00000079, 0x00000077, 0x0008004f, 0x00000039, 0x0000007c, 0x0000005c, 0x0000005c, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x00000039, 0x0000007d, 0x0000007a, 0x0000007c, 0x00050085, 0x00000006, 0x00000081, 0x00000058, 0x0000004b, 0x00060050, 0x00000039, 0x00000085, 0x0000004b, 0x0000004b, 0x0000004b, 0x00050083, 0x00000039, 0x00000086, 0x00000085, 0x00000079, 0x0005008e, 0x00000039, 0x00000087, 0x00000086, 0x00000077, 0x00060050, 0x00000039, 0x0000008b, 0x00000058, 0x00000058, 0x00000058, 0x00050083, 0x00000039, 0x0000008c, 0x0000008b, 0x0000007c, 0x00060050, 0x00000039, 0x0000008e, 0x00000081, 0x00000081, 0x00000081, 0x0004007f, 0x00000039, 0x00000111, 0x00000087, 0x0008000c, 0x00000039, 0x0000008f, 0x00000001, 0x00000032, 0x00000111, 0x0000008c, 0x0000008e, 0x00050085, 0x00000006, 0x00000094, 0x00000077, 0x00000059, 0x000500bc, 0x0000002d, 0x00000096, 0x00000094, 0x00000058, 0x000300f7, 0x00000099, 0x00000000, 0x000400fa, 0x00000096, 0x00000098, 0x0000009c, 0x000200f8, 0x00000098, 0x00050051, 0x00000006, 0x0000009b, 0x0000007d, 0x00000000, 0x000200f9, 0x00000099, 0x000200f8, 0x0000009c, 0x00050051, 0x00000006, 0x0000009e, 0x0000008f, 0x00000000, 0x000200f9, 0x00000099, 0x000200f8, 0x00000099, 0x000700f5, 0x00000006, 0x0000010b, 0x0000009b, 0x00000098, 0x0000009e, 0x0000009c, 0x00050085, 0x00000006, 0x000000a3, 0x00000077, 0x0000005a, 0x000500bc, 0x0000002d, 0x000000a5, 0x000000a3, 0x00000058, 0x000300f7, 0x000000a8, 0x00000000, 0x000400fa, 0x000000a5, 0x000000a7, 0x000000ab, 0x000200f8, 0x000000a7, 0x00050051, 0x00000006, 0x000000aa, 0x0000007d, 0x00000001, 0x000200f9, 0x000000a8, 0x000200f8, 0x000000ab, 0x00050051, 0x00000006, 0x000000ad, 0x0000008f, 0x00000001, 0x000200f9, 0x000000a8, 0x000200f8, 0x000000a8, 0x000700f5, 0x00000006, 0x0000010c, 0x000000aa, 0x000000a7, 0x000000ad, 0x000000ab, 0x00050085, 0x00000006, 0x000000b2, 0x00000077, 0x0000005b, 0x000500bc, 0x0000002d, 0x000000b4, 0x000000b2, 0x00000058, 0x000300f7, 0x000000b7, 0x00000000, 0x000400fa, 0x000000b4, 0x000000b6, 0x000000ba, 0x000200f8, 0x000000b6, 0x00050051, 0x00000006, 0x000000b9, 0x0000007d, 0x00000002, 0x000200f9, 0x000000b7, 0x000200f8, 0x000000ba, 0x00050051, 0x00000006, 0x000000bc, 0x0000008f, 0x00000002, 0x000200f9, 0x000000b7, 0x000200f8, 0x000000b7, 0x000700f5, 0x00000006, 0x0000010d, 0x000000b9, 0x000000b6, 0x000000bc, 0x000000ba, 0x00060050, 0x00000039, 0x000000be, 0x0000010b, 0x0000010c, 0x0000010d, 0x000200f9, 0x00000075, 0x000200f8, 0x000000bf, 0x000500aa, 0x0000002d, 0x000000c3, 0x00000072, 0x000000c2, 0x000300f7, 0x000000c5, 0x00000000, 0x000400fa, 0x000000c3, 0x000000c4, 0x000000cf, 0x000200f8, 0x000000c4, 0x0008004f, 0x00000039, 0x000000c7, 0x0000004f, 0x0000004f, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000c9, 0x000000c7, 0x00000058, 0x0008004f, 0x00000039, 0x000000cb, 0x0000005c, 0x0000005c, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000cd, 0x000000cb, 0x0000004b, 0x0007000c, 0x00000039, 0x000000ce, 0x00000001, 0x00000025, 0x000000c9, 0x000000cd, 0x000200f9, 0x000000c5, 0x000200f8, 0x000000cf, 0x000500aa, 0x0000002d, 0x000000d2, 0x00000072, 0x00000017, 0x000300f7, 0x000000d4, 0x00000000, 0x000400fa, 0x000000d2, 0x000000d3, 0x000000de, 0x000200f8, 0x000000d3, 0x0008004f, 0x00000039, 0x000000d6, 0x0000004f, 0x0000004f, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000d8, 0x000000d6, 0x00000058, 0x0008004f, 0x00000039, 0x000000da, 0x0000005c, 0x0000005c, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000dc, 0x000000da, 0x0000004b, 0x0007000c, 0x00000039, 0x000000dd, 0x00000001, 0x00000028, 0x000000d8, 0x000000dc, 0x000200f9, 0x000000d4, 0x000200f8, 0x000000de, 0x0008004f, 0x00000039, 0x000000e0, 0x0000004f, 0x0000004f, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000e2, 0x000000e0, 0x00000058, 0x0008004f, 0x00000039, 0x000000e4, 0x0000005c, 0x0000005c, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000e6, 0x000000e4, 0x0000004b, 0x00050083, 0x00000039, 0x000000e7, 0x000000e2, 0x000000e6, 0x0006000c, 0x00000039, 0x000000e8, 0x00000001, 0x00000004, 0x000000e7, 0x000200f9, 0x000000d4, 0x000200f8, 0x000000d4, 0x000700f5, 0x00000039, 0x00000110, 0x000000dd, 0x000000d3, 0x000000e8, 0x000000de, 0x000200f9, 0x000000c5, 0x000200f8, 0x000000c5, 0x000700f5, 0x00000039, 0x0000010f, 0x000000ce, 0x000000c4, 0x00000110, 0x000000d4, 0x000200f9, 0x00000075, 0x000200f8, 0x00000075, 0x000700f5, 0x00000039, 0x0000010e, 0x000000be, 0x000000b7, 0x0000010f, 0x000000c5, 0x0008004f, 0x00000039, 0x000000ec, 0x0000004f, 0x0000004f, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000ee, 0x000000ec, 0x00000068, 0x0008004f, 0x00000039, 0x000000f0, 0x0000005c, 0x0000005c, 0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x00000039, 0x000000f2, 0x000000f0, 0x00000065, 0x00050081, 0x00000039, 0x000000f3, 0x000000ee, 0x000000f2, 0x00050081, 0x00000039, 0x000000f5, 0x000000f3, 0x0000010e, 0x0008000c, 0x00000039, 0x000000f8, 0x00000001, 0x0000002b, 0x000000f5, 0x0000003d, 0x00000040, 0x00050051, 0x00000006, 0x000000fa, 0x000000f8, 0x00000000, 0x00050051, 0x00000006, 0x000000fb, 0x000000f8, 0x00000001, 0x00050051, 0x00000006, 0x000000fc, 0x000000f8, 0x00000002, 0x00070050, 0x00000007, 0x000000fd, 0x000000fa, 0x000000fb, 0x000000fc, 0x0000006f, 0x0003003e, 0x000000ea, 0x000000fd, 0x000100fd, 0x00010038 }; // 924 words

pub const kSpv_vid_vert = [_]u32{ 0x07230203, 0x00010000, 0x0008000b, 0x00000045, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x0000003b, 0x00000043, 0x00040047, 0x00000016, 0x0000000b, 0x0000002a, 0x00030047, 0x0000001e, 0x00000002, 0x00050048, 0x0000001e, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001e, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000001e, 0x00000002, 0x00000023, 0x0000000c, 0x00050048, 0x0000001e, 0x00000003, 0x00000023, 0x00000010, 0x00030047, 0x00000039, 0x00000002, 0x00050048, 0x00000039, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000039, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000039, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000039, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000043, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a, 0x0000000b, 0x00000006, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b, 0x0004002b, 0x00000006, 0x0000000d, 0x00000000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x3f800000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0005002c, 0x00000007, 0x00000012, 0x0000000f, 0x0000000f, 0x0009002c, 0x0000000c, 0x00000013, 0x0000000e, 0x00000010, 0x00000011, 0x00000011, 0x00000010, 0x00000012, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x00040020, 0x00000015, 0x00000001, 0x00000014, 0x0004003b, 0x00000015, 0x00000016, 0x00000001, 0x00040020, 0x00000018, 0x00000007, 0x0000000c, 0x00040017, 0x0000001d, 0x00000006, 0x00000004, 0x0006001e, 0x0000001e, 0x00000007, 0x0000000a, 0x0000000a, 0x0000001d, 0x00040020, 0x0000001f, 0x00000009, 0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000009, 0x0004002b, 0x00000014, 0x00000021, 0x00000003, 0x00040020, 0x00000022, 0x00000009, 0x0000001d, 0x0004002b, 0x00000014, 0x0000002e, 0x00000000, 0x00040020, 0x0000002f, 0x00000009, 0x00000007, 0x0004002b, 0x00000006, 0x00000033, 0x40000000, 0x0004002b, 0x0000000a, 0x00000037, 0x00000001, 0x0004001c, 0x00000038, 0x00000006, 0x00000037, 0x0006001e, 0x00000039, 0x0000001d, 0x00000006, 0x00000038, 0x00000038, 0x00040020, 0x0000003a, 0x00000003, 0x00000039, 0x0004003b, 0x0000003a, 0x0000003b, 0x00000003, 0x00040020, 0x00000040, 0x00000003, 0x0000001d, 0x00040020, 0x00000042, 0x00000003, 0x00000007, 0x0004003b, 0x00000042, 0x00000043, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003b, 0x00000018, 0x00000019, 0x00000007, 0x0004003b, 0x00000008, 0x0000001c, 0x00000007, 0x0004003b, 0x00000008, 0x0000002c, 0x00000007, 0x0004003d, 0x00000014, 0x00000017, 0x00000016, 0x0003003e, 0x00000019, 0x00000013, 0x00050041, 0x00000008, 0x0000001a, 0x00000019, 0x00000017, 0x0004003d, 0x00000007, 0x0000001b, 0x0000001a, 0x0003003e, 0x00000009, 0x0000001b, 0x00050041, 0x00000022, 0x00000023, 0x00000020, 0x00000021, 0x0004003d, 0x0000001d, 0x00000024, 0x00000023, 0x0007004f, 0x00000007, 0x00000025, 0x00000024, 0x00000024, 0x00000000, 0x00000001, 0x0004003d, 0x00000007, 0x00000026, 0x00000009, 0x00050041, 0x00000022, 0x00000027, 0x00000020, 0x00000021, 0x0004003d, 0x0000001d, 0x00000028, 0x00000027, 0x0007004f, 0x00000007, 0x00000029, 0x00000028, 0x00000028, 0x00000002, 0x00000003, 0x00050085, 0x00000007, 0x0000002a, 0x00000026, 0x00000029, 0x00050081, 0x00000007, 0x0000002b, 0x00000025, 0x0000002a, 0x0003003e, 0x0000001c, 0x0000002b, 0x0004003d, 0x00000007, 0x0000002d, 0x0000001c, 0x00050041, 0x0000002f, 0x00000030, 0x00000020, 0x0000002e, 0x0004003d, 0x00000007, 0x00000031, 0x00000030, 0x00050088, 0x00000007, 0x00000032, 0x0000002d, 0x00000031, 0x0005008e, 0x00000007, 0x00000034, 0x00000032, 0x00000033, 0x00050050, 0x00000007, 0x00000035, 0x0000000f, 0x0000000f, 0x00050083, 0x00000007, 0x00000036, 0x00000034, 0x00000035, 0x0003003e, 0x0000002c, 0x00000036, 0x0004003d, 0x00000007, 0x0000003c, 0x0000002c, 0x00050051, 0x00000006, 0x0000003d, 0x0000003c, 0x00000000, 0x00050051, 0x00000006, 0x0000003e, 0x0000003c, 0x00000001, 0x00070050, 0x0000001d, 0x0000003f, 0x0000003d, 0x0000003e, 0x0000000d, 0x0000000f, 0x00050041, 0x00000040, 0x00000041, 0x0000003b, 0x0000002e, 0x0003003e, 0x00000041, 0x0000003f, 0x0004003d, 0x00000007, 0x00000044, 0x00000009, 0x0003003e, 0x00000043, 0x00000044, 0x000100fd, 0x00010038 }; // 396 words

pub const kSpv_vid_frag = [_]u32{ 0x07230203, 0x00010000, 0x0008000b, 0x00000669, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x00000032, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x000003e0, 0x000003f4, 0x00000416, 0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x0000038c, 0x00000002, 0x00050048, 0x0000038c, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000038c, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000038c, 0x00000002, 0x00000023, 0x0000000c, 0x00050048, 0x0000038c, 0x00000003, 0x00000023, 0x00000010, 0x00050048, 0x0000038c, 0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x0000038c, 0x00000005, 0x00000023, 0x00000030, 0x00050048, 0x0000038c, 0x00000006, 0x00000023, 0x00000040, 0x00050048, 0x0000038c, 0x00000007, 0x00000023, 0x00000050, 0x00050048, 0x0000038c, 0x00000008, 0x00000023, 0x00000060, 0x00050048, 0x0000038c, 0x00000009, 0x00000023, 0x00000064, 0x00050048, 0x0000038c, 0x0000000a, 0x00000023, 0x00000068, 0x00050048, 0x0000038c, 0x0000000b, 0x00000023, 0x0000006c, 0x00040047, 0x000003dd, 0x00000021, 0x00000000, 0x00040047, 0x000003dd, 0x00000022, 0x00000000, 0x00040047, 0x000003e0, 0x0000001e, 0x00000000, 0x00040047, 0x000003f4, 0x0000001e, 0x00000000, 0x00040047, 0x00000416, 0x0000000b, 0x0000000f, 0x00040047, 0x00000569, 0x00000021, 0x00000001, 0x00040047, 0x00000569, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040021, 0x00000008, 0x00000006, 0x00000007, 0x00050021, 0x0000000f, 0x00000006, 0x00000007, 0x00000007, 0x00040017, 0x0000001e, 0x00000006, 0x00000003, 0x00040020, 0x0000001f, 0x00000007, 0x0000001e, 0x00040015, 0x00000020, 0x00000020, 0x00000001, 0x00040020, 0x00000021, 0x00000007, 0x00000020, 0x00060021, 0x00000022, 0x0000001e, 0x0000001f, 0x00000021, 0x00000007, 0x00040021, 0x0000002d, 0x0000001e, 0x0000001f, 0x00060021, 0x00000031, 0x0000001e, 0x0000001f, 0x00000021, 0x00000021, 0x000a0021, 0x00000037, 0x0000001e, 0x0000001f, 0x00000021, 0x00000021, 0x00000021, 0x00000021, 0x00000007, 0x00000007, 0x00040017, 0x00000041, 0x00000006, 0x00000002, 0x00040020, 0x00000042, 0x00000007, 0x00000041, 0x00040017, 0x00000043, 0x00000006, 0x00000004, 0x00040020, 0x00000044, 0x00000007, 0x00000043, 0x00060021, 0x00000045, 0x00000006, 0x00000042, 0x00000044, 0x00000044, 0x0004002b, 0x00000006, 0x00000050, 0x3d25aee6, 0x00020014, 0x00000051, 0x0004002b, 0x00000006, 0x00000057, 0x414eb852, 0x0004002b, 0x00000006, 0x0000005b, 0x3d6147ae, 0x0004002b, 0x00000006, 0x0000005d, 0x3f870a3d, 0x0004002b, 0x00000006, 0x0000005f, 0x4019999a, 0x0004002b, 0x00000006, 0x00000063, 0x00000000, 0x0004002b, 0x00000006, 0x00000074, 0x3b4d2e1c, 0x0004002b, 0x00000006, 0x0000007d, 0x3ed55555, 0x0004002b, 0x00000006, 0x00000090, 0x3f800000, 0x0004002b, 0x00000006, 0x00000099, 0x3c4fcdac, 0x0004002b, 0x00000006, 0x0000009d, 0x3f560000, 0x0004002b, 0x00000006, 0x000000a1, 0x4196d000, 0x0004002b, 0x00000006, 0x000000a2, 0x41958000, 0x0004002b, 0x00000006, 0x000000a6, 0x358637bd, 0x0004002b, 0x00000006, 0x000000ac, 0x40c8e06b, 0x0004002b, 0x00000006, 0x000000af, 0x461c4000, 0x0004002b, 0x00000006, 0x000000b2, 0x42a00000, 0x0004002b, 0x00000006, 0x000000c5, 0x3e232000, 0x0004002b, 0x00000006, 0x000000ce, 0x429db000, 0x0004002b, 0x00000006, 0x000000d6, 0x3f000000, 0x0004002b, 0x00000006, 0x000000de, 0x40400000, 0x0004002b, 0x00000006, 0x000000e2, 0x3f0f564f, 0x0004002b, 0x00000006, 0x000000e4, 0x3e371ff0, 0x0004002b, 0x00000006, 0x000000e7, 0x3e91c020, 0x0004002b, 0x00000006, 0x000000e9, 0x41400000, 0x0004002b, 0x00000006, 0x000000f2, 0x3daaaaab, 0x0004002b, 0x00000020, 0x00000105, 0x00000001, 0x0004002b, 0x00000020, 0x0000010c, 0x00000002, 0x00040015, 0x00000111, 0x00000020, 0x00000000, 0x0004002b, 0x00000111, 0x00000112, 0x00000000, 0x0004002b, 0x00000111, 0x00000119, 0x00000001, 0x0004002b, 0x00000111, 0x00000120, 0x00000002, 0x0004002b, 0x00000020, 0x00000129, 0x00000003, 0x0004002b, 0x00000006, 0x0000013c, 0x3e86809d, 0x0004002b, 0x00000006, 0x00000140, 0x3f2d9168, 0x0004002b, 0x00000006, 0x00000145, 0x3d72e48f, 0x0004002b, 0x00000006, 0x0000014d, 0x3e4ccccd, 0x0004002b, 0x00000006, 0x0000014f, 0x447a0000, 0x0006002c, 0x0000001e, 0x0000018f, 0x00000063, 0x00000063, 0x00000063, 0x0004002b, 0x00000006, 0x0000019e, 0x33d6bf95, 0x0004002b, 0x00000006, 0x000001a5, 0xbe2aaaab, 0x0004002b, 0x00000006, 0x000001d7, 0x3f400000, 0x0004002b, 0x00000006, 0x000001de, 0x3e800000, 0x0004002b, 0x00000020, 0x000001f0, 0x00000000, 0x0004002b, 0x00000006, 0x00000205, 0x3f9ccad6, 0x0004002b, 0x00000006, 0x00000209, 0x3e6656b9, 0x0004002b, 0x00000006, 0x0000020e, 0xbd2c43db, 0x0004002b, 0x00000006, 0x00000212, 0x3f856221, 0x0004002b, 0x00000006, 0x00000217, 0xbca0df08, 0x0004002b, 0x00000006, 0x0000021b, 0x3da10bf7, 0x0004002b, 0x00000006, 0x00000220, 0x3f8c943a, 0x0004002b, 0x00000006, 0x0000022b, 0x3fd48af8, 0x0004002b, 0x00000006, 0x0000022f, 0x3f166fa6, 0x0004002b, 0x00000006, 0x00000234, 0x3d953254, 0x0004002b, 0x00000006, 0x00000239, 0xbdff1455, 0x0004002b, 0x00000006, 0x0000023d, 0x3f9102dd, 0x0004002b, 0x00000006, 0x00000242, 0x3c08cbec, 0x0004002b, 0x00000006, 0x00000247, 0xbc94b0fd, 0x0004002b, 0x00000006, 0x0000024b, 0x3dcdfc4f, 0x0004002b, 0x00000006, 0x00000250, 0x3f8f3289, 0x0004002b, 0x00000006, 0x0000025a, 0x3f528ce0, 0x0004002b, 0x00000006, 0x0000025e, 0x3e35cc85, 0x0004002b, 0x00000006, 0x00000263, 0x3d07f689, 0x0004002b, 0x00000006, 0x00000267, 0x3f778096, 0x0004002b, 0x00000006, 0x0000026c, 0x3c8bf105, 0x0004002b, 0x00000006, 0x00000270, 0x3d944517, 0x0004002b, 0x00000006, 0x00000275, 0x3f6917d5, 0x0004002b, 0x00000006, 0x00000280, 0x3f209d8c, 0x0004002b, 0x00000006, 0x00000284, 0x3ea897a6, 0x0004002b, 0x00000006, 0x00000289, 0x3d31699a, 0x0004002b, 0x00000006, 0x0000028e, 0x3d8d82ba, 0x0004002b, 0x00000006, 0x00000292, 0x3f6b66f9, 0x0004002b, 0x00000006, 0x00000297, 0x3c3a2454, 0x0004002b, 0x00000006, 0x0000029c, 0x3c8647ad, 0x0004002b, 0x00000006, 0x000002a0, 0x3db44044, 0x0004002b, 0x00000006, 0x000002a5, 0x3f6545b7, 0x0004002b, 0x00000006, 0x000002bb, 0x3f8020c5, 0x0006002c, 0x0000001e, 0x000002f0, 0x00000090, 0x00000090, 0x00000090, 0x0004002b, 0x00000006, 0x0000031d, 0x3f8147ae, 0x0005002c, 0x00000041, 0x00000340, 0x00000063, 0x00000063, 0x0004002b, 0x00000111, 0x00000368, 0x00000003, 0x000e001e, 0x0000038c, 0x00000041, 0x00000111, 0x00000111, 0x00000043, 0x00000043, 0x00000043, 0x00000043, 0x00000043, 0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x0000038d, 0x00000009, 0x0000038c, 0x0004003b, 0x0000038d, 0x0000038e, 0x00000009, 0x00040020, 0x0000038f, 0x00000009, 0x00000111, 0x0004002b, 0x00000111, 0x00000392, 0x00000007, 0x0004002b, 0x00000020, 0x0000039e, 0x00000005, 0x0004002b, 0x00000020, 0x000003a5, 0x00000006, 0x0004002b, 0x00000020, 0x000003ac, 0x00000008, 0x0004002b, 0x00000020, 0x000003b3, 0x00000009, 0x0004002b, 0x00000020, 0x000003ba, 0x0000000a, 0x00090019, 0x000003da, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x000003db, 0x000003da, 0x00040020, 0x000003dc, 0x00000000, 0x000003db, 0x0004003b, 0x000003dc, 0x000003dd, 0x00000000, 0x00040020, 0x000003df, 0x00000001, 0x00000041, 0x0004003b, 0x000003df, 0x000003e0, 0x00000001, 0x0004002b, 0x00000006, 0x000003ef, 0x3727c5ac, 0x00040020, 0x000003f3, 0x00000003, 0x00000043, 0x0004003b, 0x000003f3, 0x000003f4, 0x00000003, 0x0007002c, 0x00000043, 0x000003f5, 0x00000063, 0x00000063, 0x00000063, 0x00000063, 0x00040020, 0x00000404, 0x00000009, 0x00000006, 0x00040020, 0x00000415, 0x00000001, 0x00000043, 0x0004003b, 0x00000415, 0x00000416, 0x00000001, 0x0004002b, 0x00000020, 0x00000417, 0x00000004, 0x00040020, 0x0000041c, 0x00000009, 0x00000043, 0x00040020, 0x00000455, 0x00000007, 0x00000051, 0x00040017, 0x0000045f, 0x00000020, 0x00000002, 0x0005002c, 0x00000041, 0x00000462, 0x00000090, 0x00000090, 0x0005002c, 0x00000041, 0x0000046e, 0x000000d6, 0x000000d6, 0x0004002b, 0x00000020, 0x00000481, 0x00000007, 0x0004003b, 0x000003dc, 0x00000569, 0x00000000, 0x0004002b, 0x00000006, 0x00000577, 0x447fc000, 0x0004002b, 0x00000006, 0x0000057b, 0x42800000, 0x0004002b, 0x00000006, 0x0000057d, 0x445b0000, 0x0004002b, 0x00000006, 0x00000587, 0x44000000, 0x0004002b, 0x00000006, 0x0000058e, 0x44600000, 0x0004002b, 0x00000006, 0x000005cb, 0x3d808081, 0x0004002b, 0x00000006, 0x000005cd, 0x3f950a85, 0x0004002b, 0x00000006, 0x000005d7, 0x3f008081, 0x0004002b, 0x00000006, 0x000005dd, 0x3f91b6db, 0x0004002b, 0x00000006, 0x00000608, 0x3fb374bc, 0x0004002b, 0x00000006, 0x0000060d, 0x3eb03298, 0x0004002b, 0x00000006, 0x00000611, 0x3f36d19e, 0x0004002b, 0x00000006, 0x00000616, 0x3fe2d0e5, 0x0004002b, 0x00000006, 0x00000621, 0x3fbcbfb1, 0x0004002b, 0x00000006, 0x00000626, 0x3e288095, 0x0004002b, 0x00000006, 0x0000062a, 0x3f124431, 0x0004002b, 0x00000006, 0x0000062f, 0x3ff0d1b7, 0x0004002b, 0x00000006, 0x00000636, 0x3fc9930c, 0x0004002b, 0x00000006, 0x0000063b, 0x3e3fd1dd, 0x0004002b, 0x00000006, 0x0000063f, 0x3eefadf3, 0x0004002b, 0x00000006, 0x00000644, 0x3fed844d, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000021, 0x0000038b, 0x00000007, 0x0004003b, 0x00000021, 0x00000395, 0x00000007, 0x0004003b, 0x00000021, 0x0000039b, 0x00000007, 0x0004003b, 0x00000021, 0x000003a2, 0x00000007, 0x0004003b, 0x00000021, 0x000003a9, 0x00000007, 0x0004003b, 0x00000021, 0x000003b0, 0x00000007, 0x0004003b, 0x00000021, 0x000003b7, 0x00000007, 0x0004003b, 0x00000021, 0x000003be, 0x00000007, 0x0004003b, 0x00000021, 0x000003c3, 0x00000007, 0x0004003b, 0x00000021, 0x000003c9, 0x00000007, 0x0004003b, 0x00000021, 0x000003cf, 0x00000007, 0x0004003b, 0x00000044, 0x000003d9, 0x00000007, 0x0004003b, 0x00000007, 0x000003ea, 0x00000007, 0x0004003b, 0x0000001f, 0x000003f7, 0x00000007, 0x0004003b, 0x0000001f, 0x000003fe, 0x00000007, 0x0004003b, 0x0000001f, 0x000003ff, 0x00000007, 0x0004003b, 0x00000021, 0x00000401, 0x00000007, 0x0004003b, 0x00000007, 0x00000403, 0x00000007, 0x0004003b, 0x00000007, 0x00000414, 0x00000007, 0x0004003b, 0x00000042, 0x00000418, 0x00000007, 0x0004003b, 0x00000044, 0x0000041b, 0x00000007, 0x0004003b, 0x00000044, 0x0000041f, 0x00000007, 0x0004003b, 0x00000042, 0x0000042a, 0x00000007, 0x0004003b, 0x00000455, 0x00000456, 0x00000007, 0x0004003b, 0x00000042, 0x0000045c, 0x00000007, 0x0004003b, 0x00000042, 0x00000464, 0x00000007, 0x0004003b, 0x00000042, 0x00000466, 0x00000007, 0x0004003b, 0x00000042, 0x00000468, 0x00000007, 0x0004003b, 0x00000042, 0x0000046d, 0x00000007, 0x0004003b, 0x00000042, 0x00000476, 0x00000007, 0x0004003b, 0x00000042, 0x0000047e, 0x00000007, 0x0004003b, 0x00000044, 0x000004d3, 0x00000007, 0x0004003b, 0x00000007, 0x000004db, 0x00000007, 0x0004003b, 0x0000001f, 0x000004fe, 0x00000007, 0x0004003b, 0x0000001f, 0x00000501, 0x00000007, 0x0004003b, 0x0000001f, 0x0000050b, 0x00000007, 0x0004003b, 0x0000001f, 0x0000050c, 0x00000007, 0x0004003b, 0x00000021, 0x0000050e, 0x00000007, 0x0004003b, 0x00000021, 0x00000510, 0x00000007, 0x0004003b, 0x00000021, 0x00000512, 0x00000007, 0x0004003b, 0x00000021, 0x00000514, 0x00000007, 0x0004003b, 0x00000007, 0x00000516, 0x00000007, 0x0004003b, 0x00000007, 0x00000519, 0x00000007, 0x0004003b, 0x00000007, 0x0000051d, 0x00000007, 0x0004003b, 0x0000001f, 0x0000052a, 0x00000007, 0x0004003b, 0x0000001f, 0x0000052b, 0x00000007, 0x0004003b, 0x00000021, 0x0000052e, 0x00000007, 0x0004003b, 0x00000021, 0x00000530, 0x00000007, 0x0004003b, 0x00000021, 0x00000532, 0x00000007, 0x0004003b, 0x00000021, 0x00000534, 0x00000007, 0x0004003b, 0x00000007, 0x00000536, 0x00000007, 0x0004003b, 0x00000007, 0x00000539, 0x00000007, 0x0004003b, 0x00000007, 0x0000053d, 0x00000007, 0x0004003b, 0x00000007, 0x0000053f, 0x00000007, 0x0004003b, 0x00000007, 0x0000054a, 0x00000007, 0x0004003b, 0x00000007, 0x00000558, 0x00000007, 0x0004003b, 0x00000007, 0x00000559, 0x00000007, 0x0004003b, 0x00000007, 0x0000055a, 0x00000007, 0x0004003b, 0x00000007, 0x0000055b, 0x00000007, 0x0004003b, 0x00000007, 0x00000560, 0x00000007, 0x0004003b, 0x00000042, 0x00000568, 0x00000007, 0x0004003b, 0x00000007, 0x00000573, 0x00000007, 0x0004003b, 0x00000007, 0x00000582, 0x00000007, 0x0004003b, 0x00000007, 0x00000593, 0x00000007, 0x0004003b, 0x00000007, 0x000005a3, 0x00000007, 0x0004003b, 0x00000007, 0x000005ad, 0x00000007, 0x0004003b, 0x00000007, 0x000005b9, 0x00000007, 0x0004003b, 0x00000042, 0x000005be, 0x00000007, 0x0004003b, 0x00000007, 0x000005c5, 0x00000007, 0x0004003b, 0x00000007, 0x000005d2, 0x00000007, 0x0004003b, 0x00000007, 0x000005e2, 0x00000007, 0x0004003b, 0x00000007, 0x000005f1, 0x00000007, 0x0004003b, 0x00000007, 0x000005f8, 0x00000007, 0x0004003b, 0x0000001f, 0x00000606, 0x00000007, 0x0004003b, 0x0000001f, 0x0000064b, 0x00000007, 0x0004003b, 0x0000001f, 0x0000064c, 0x00000007, 0x0004003b, 0x00000021, 0x0000064e, 0x00000007, 0x0004003b, 0x00000021, 0x00000650, 0x00000007, 0x0004003b, 0x00000021, 0x00000652, 0x00000007, 0x0004003b, 0x00000021, 0x00000654, 0x00000007, 0x0004003b, 0x00000007, 0x00000656, 0x00000007, 0x0004003b, 0x00000007, 0x00000659, 0x00000007, 0x0004003b, 0x00000007, 0x0000065d, 0x00000007, 0x00050041, 0x0000038f, 0x00000390, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x00000391, 0x00000390, 0x000500c7, 0x00000111, 0x00000393, 0x00000391, 0x00000392, 0x0004007c, 0x00000020, 0x00000394, 0x00000393, 0x0003003e, 0x0000038b, 0x00000394, 0x00050041, 0x0000038f, 0x00000396, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x00000397, 0x00000396, 0x000500c2, 0x00000111, 0x00000398, 0x00000397, 0x00000129, 0x000500c7, 0x00000111, 0x00000399, 0x00000398, 0x00000368, 0x0004007c, 0x00000020, 0x0000039a, 0x00000399, 0x0003003e, 0x00000395, 0x0000039a, 0x00050041, 0x0000038f, 0x0000039c, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x0000039d, 0x0000039c, 0x000500c2, 0x00000111, 0x0000039f, 0x0000039d, 0x0000039e, 0x000500c7, 0x00000111, 0x000003a0, 0x0000039f, 0x00000119, 0x0004007c, 0x00000020, 0x000003a1, 0x000003a0, 0x0003003e, 0x0000039b, 0x000003a1, 0x00050041, 0x0000038f, 0x000003a3, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x000003a4, 0x000003a3, 0x000500c2, 0x00000111, 0x000003a6, 0x000003a4, 0x000003a5, 0x000500c7, 0x00000111, 0x000003a7, 0x000003a6, 0x00000368, 0x0004007c, 0x00000020, 0x000003a8, 0x000003a7, 0x0003003e, 0x000003a2, 0x000003a8, 0x00050041, 0x0000038f, 0x000003aa, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x000003ab, 0x000003aa, 0x000500c2, 0x00000111, 0x000003ad, 0x000003ab, 0x000003ac, 0x000500c7, 0x00000111, 0x000003ae, 0x000003ad, 0x00000119, 0x0004007c, 0x00000020, 0x000003af, 0x000003ae, 0x0003003e, 0x000003a9, 0x000003af, 0x00050041, 0x0000038f, 0x000003b1, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x000003b2, 0x000003b1, 0x000500c2, 0x00000111, 0x000003b4, 0x000003b2, 0x000003b3, 0x000500c7, 0x00000111, 0x000003b5, 0x000003b4, 0x00000119, 0x0004007c, 0x00000020, 0x000003b6, 0x000003b5, 0x0003003e, 0x000003b0, 0x000003b6, 0x00050041, 0x0000038f, 0x000003b8, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x000003b9, 0x000003b8, 0x000500c2, 0x00000111, 0x000003bb, 0x000003b9, 0x000003ba, 0x000500c7, 0x00000111, 0x000003bc, 0x000003bb, 0x00000392, 0x0004007c, 0x00000020, 0x000003bd, 0x000003bc, 0x0003003e, 0x000003b7, 0x000003bd, 0x00050041, 0x0000038f, 0x000003bf, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003c0, 0x000003bf, 0x000500c7, 0x00000111, 0x000003c1, 0x000003c0, 0x00000392, 0x0004007c, 0x00000020, 0x000003c2, 0x000003c1, 0x0003003e, 0x000003be, 0x000003c2, 0x00050041, 0x0000038f, 0x000003c4, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003c5, 0x000003c4, 0x000500c2, 0x00000111, 0x000003c6, 0x000003c5, 0x00000129, 0x000500c7, 0x00000111, 0x000003c7, 0x000003c6, 0x00000392, 0x0004007c, 0x00000020, 0x000003c8, 0x000003c7, 0x0003003e, 0x000003c3, 0x000003c8, 0x00050041, 0x0000038f, 0x000003ca, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003cb, 0x000003ca, 0x000500c2, 0x00000111, 0x000003cc, 0x000003cb, 0x000003a5, 0x000500c7, 0x00000111, 0x000003cd, 0x000003cc, 0x00000392, 0x0004007c, 0x00000020, 0x000003ce, 0x000003cd, 0x0003003e, 0x000003c9, 0x000003ce, 0x00050041, 0x0000038f, 0x000003d0, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003d1, 0x000003d0, 0x000500c2, 0x00000111, 0x000003d2, 0x000003d1, 0x000003b3, 0x000500c7, 0x00000111, 0x000003d3, 0x000003d2, 0x00000392, 0x0004007c, 0x00000020, 0x000003d4, 0x000003d3, 0x0003003e, 0x000003cf, 0x000003d4, 0x0004003d, 0x00000020, 0x000003d5, 0x0000038b, 0x000500aa, 0x00000051, 0x000003d6, 0x000003d5, 0x0000010c, 0x000300f7, 0x000003d8, 0x00000000, 0x000400fa, 0x000003d6, 0x000003d7, 0x000003d8, 0x000200f8, 0x000003d7, 0x0004003d, 0x000003db, 0x000003de, 0x000003dd, 0x0004003d, 0x00000041, 0x000003e1, 0x000003e0, 0x00050057, 0x00000043, 0x000003e2, 0x000003de, 0x000003e1, 0x0003003e, 0x000003d9, 0x000003e2, 0x0004003d, 0x00000020, 0x000003e3, 0x000003b0, 0x000500ab, 0x00000051, 0x000003e4, 0x000003e3, 0x000001f0, 0x0004003d, 0x00000020, 0x000003e5, 0x000003cf, 0x000500ab, 0x00000051, 0x000003e6, 0x000003e5, 0x00000105, 0x000500a7, 0x00000051, 0x000003e7, 0x000003e4, 0x000003e6, 0x000300f7, 0x000003e9, 0x00000000, 0x000400fa, 0x000003e7, 0x000003e8, 0x000003e9, 0x000200f8, 0x000003e8, 0x00050041, 0x00000007, 0x000003eb, 0x000003d9, 0x00000368, 0x0004003d, 0x00000006, 0x000003ec, 0x000003eb, 0x0008000c, 0x00000006, 0x000003ed, 0x00000001, 0x0000002b, 0x000003ec, 0x00000063, 0x00000090, 0x0003003e, 0x000003ea, 0x000003ed, 0x0004003d, 0x00000006, 0x000003ee, 0x000003ea, 0x000500bc, 0x00000051, 0x000003f0, 0x000003ee, 0x000003ef, 0x000300f7, 0x000003f2, 0x00000000, 0x000400fa, 0x000003f0, 0x000003f1, 0x000003f6, 0x000200f8, 0x000003f1, 0x0003003e, 0x000003f4, 0x000003f5, 0x000200f9, 0x000003f2, 0x000200f8, 0x000003f6, 0x0004003d, 0x00000043, 0x000003f8, 0x000003d9, 0x0008004f, 0x0000001e, 0x000003f9, 0x000003f8, 0x000003f8, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000003fa, 0x000003ea, 0x00060050, 0x0000001e, 0x000003fb, 0x000003fa, 0x000003fa, 0x000003fa, 0x00050088, 0x0000001e, 0x000003fc, 0x000003f9, 0x000003fb, 0x0007000c, 0x0000001e, 0x000003fd, 0x00000001, 0x00000028, 0x0000018f, 0x000003fc, 0x0003003e, 0x000003f7, 0x000003fd, 0x0004003d, 0x0000001e, 0x00000400, 0x000003f7, 0x0003003e, 0x000003ff, 0x00000400, 0x0004003d, 0x00000020, 0x00000402, 0x000003cf, 0x0003003e, 0x00000401, 0x00000402, 0x00050041, 0x00000404, 0x00000405, 0x0000038e, 0x000003ac, 0x0004003d, 0x00000006, 0x00000406, 0x00000405, 0x0003003e, 0x00000403, 0x00000406, 0x00070039, 0x0000001e, 0x00000407, 0x0000002b, 0x000003ff, 0x00000401, 0x00000403, 0x0008000c, 0x0000001e, 0x00000408, 0x00000001, 0x0000002b, 0x00000407, 0x0000018f, 0x000002f0, 0x0003003e, 0x000003fe, 0x00000408, 0x0004003d, 0x0000001e, 0x00000409, 0x000003fe, 0x0004003d, 0x00000006, 0x0000040a, 0x000003ea, 0x0005008e, 0x0000001e, 0x0000040b, 0x00000409, 0x0000040a, 0x0004003d, 0x00000006, 0x0000040c, 0x000003ea, 0x00050051, 0x00000006, 0x0000040d, 0x0000040b, 0x00000000, 0x00050051, 0x00000006, 0x0000040e, 0x0000040b, 0x00000001, 0x00050051, 0x00000006, 0x0000040f, 0x0000040b, 0x00000002, 0x00070050, 0x00000043, 0x00000410, 0x0000040d, 0x0000040e, 0x0000040f, 0x0000040c, 0x0003003e, 0x000003f4, 0x00000410, 0x000200f9, 0x000003f2, 0x000200f8, 0x000003f2, 0x000100fd, 0x000200f8, 0x000003e9, 0x0004003d, 0x00000043, 0x00000412, 0x000003d9, 0x0003003e, 0x000003f4, 0x00000412, 0x000100fd, 0x000200f8, 0x000003d8, 0x0004003d, 0x00000043, 0x00000419, 0x00000416, 0x0007004f, 0x00000041, 0x0000041a, 0x00000419, 0x00000419, 0x00000000, 0x00000001, 0x0003003e, 0x00000418, 0x0000041a, 0x00050041, 0x0000041c, 0x0000041d, 0x0000038e, 0x00000417, 0x0004003d, 0x00000043, 0x0000041e, 0x0000041d, 0x0003003e, 0x0000041b, 0x0000041e, 0x00050041, 0x0000041c, 0x00000420, 0x0000038e, 0x0000039e, 0x0004003d, 0x00000043, 0x00000421, 0x00000420, 0x0003003e, 0x0000041f, 0x00000421, 0x00070039, 0x00000006, 0x00000422, 0x00000049, 0x00000418, 0x0000041b, 0x0000041f, 0x00050083, 0x00000006, 0x00000423, 0x000000d6, 0x00000422, 0x0008000c, 0x00000006, 0x00000424, 0x00000001, 0x0000002b, 0x00000423, 0x00000063, 0x00000090, 0x0003003e, 0x00000414, 0x00000424, 0x0004003d, 0x00000006, 0x00000425, 0x00000414, 0x000500bc, 0x00000051, 0x00000426, 0x00000425, 0x00000063, 0x000300f7, 0x00000428, 0x00000000, 0x000400fa, 0x00000426, 0x00000427, 0x00000428, 0x000200f8, 0x00000427, 0x0003003e, 0x000003f4, 0x000003f5, 0x000100fd, 0x000200f8, 0x00000428, 0x0004003d, 0x00000041, 0x0000042b, 0x000003e0, 0x0003003e, 0x0000042a, 0x0000042b, 0x0004003d, 0x00000020, 0x0000042c, 0x000003a9, 0x000500ab, 0x00000051, 0x0000042d, 0x0000042c, 0x000001f0, 0x000300f7, 0x0000042f, 0x00000000, 0x000400fa, 0x0000042d, 0x0000042e, 0x0000042f, 0x000200f8, 0x0000042e, 0x00050041, 0x00000007, 0x00000430, 0x0000042a, 0x00000112, 0x0004003d, 0x00000006, 0x00000431, 0x00000430, 0x00050083, 0x00000006, 0x00000432, 0x00000090, 0x00000431, 0x00050041, 0x00000007, 0x00000433, 0x0000042a, 0x00000112, 0x0003003e, 0x00000433, 0x00000432, 0x000200f9, 0x0000042f, 0x000200f8, 0x0000042f, 0x0004003d, 0x00000020, 0x00000434, 0x000003a2, 0x000500aa, 0x00000051, 0x00000435, 0x00000434, 0x00000105, 0x000300f7, 0x00000437, 0x00000000, 0x000400fa, 0x00000435, 0x00000436, 0x0000043e, 0x000200f8, 0x00000436, 0x00050041, 0x00000007, 0x00000438, 0x0000042a, 0x00000119, 0x0004003d, 0x00000006, 0x00000439, 0x00000438, 0x00050041, 0x00000007, 0x0000043a, 0x0000042a, 0x00000112, 0x0004003d, 0x00000006, 0x0000043b, 0x0000043a, 0x00050083, 0x00000006, 0x0000043c, 0x00000090, 0x0000043b, 0x00050050, 0x00000041, 0x0000043d, 0x00000439, 0x0000043c, 0x0003003e, 0x0000042a, 0x0000043d, 0x000200f9, 0x00000437, 0x000200f8, 0x0000043e, 0x0004003d, 0x00000020, 0x0000043f, 0x000003a2, 0x000500aa, 0x00000051, 0x00000440, 0x0000043f, 0x0000010c, 0x000300f7, 0x00000442, 0x00000000, 0x000400fa, 0x00000440, 0x00000441, 0x0000044a, 0x000200f8, 0x00000441, 0x00050041, 0x00000007, 0x00000443, 0x0000042a, 0x00000112, 0x0004003d, 0x00000006, 0x00000444, 0x00000443, 0x00050083, 0x00000006, 0x00000445, 0x00000090, 0x00000444, 0x00050041, 0x00000007, 0x00000446, 0x0000042a, 0x00000119, 0x0004003d, 0x00000006, 0x00000447, 0x00000446, 0x00050083, 0x00000006, 0x00000448, 0x00000090, 0x00000447, 0x00050050, 0x00000041, 0x00000449, 0x00000445, 0x00000448, 0x0003003e, 0x0000042a, 0x00000449, 0x000200f9, 0x00000442, 0x000200f8, 0x0000044a, 0x0004003d, 0x00000020, 0x0000044b, 0x000003a2, 0x000500aa, 0x00000051, 0x0000044c, 0x0000044b, 0x00000129, 0x000300f7, 0x0000044e, 0x00000000, 0x000400fa, 0x0000044c, 0x0000044d, 0x0000044e, 0x000200f8, 0x0000044d, 0x00050041, 0x00000007, 0x0000044f, 0x0000042a, 0x00000119, 0x0004003d, 0x00000006, 0x00000450, 0x0000044f, 0x00050083, 0x00000006, 0x00000451, 0x00000090, 0x00000450, 0x00050041, 0x00000007, 0x00000452, 0x0000042a, 0x00000112, 0x0004003d, 0x00000006, 0x00000453, 0x00000452, 0x00050050, 0x00000041, 0x00000454, 0x00000451, 0x00000453, 0x0003003e, 0x0000042a, 0x00000454, 0x000200f9, 0x0000044e, 0x000200f8, 0x0000044e, 0x000200f9, 0x00000442, 0x000200f8, 0x00000442, 0x000200f9, 0x00000437, 0x000200f8, 0x00000437, 0x0004003d, 0x00000020, 0x00000457, 0x000003b7, 0x000500af, 0x00000051, 0x00000458, 0x00000457, 0x00000105, 0x0004003d, 0x00000020, 0x00000459, 0x000003b7, 0x000500b3, 0x00000051, 0x0000045a, 0x00000459, 0x00000417, 0x000500a7, 0x00000051, 0x0000045b, 0x00000458, 0x0000045a, 0x0003003e, 0x00000456, 0x0000045b, 0x0004003d, 0x000003db, 0x0000045d, 0x000003dd, 0x00040064, 0x000003da, 0x0000045e, 0x0000045d, 0x00050067, 0x0000045f, 0x00000460, 0x0000045e, 0x000001f0, 0x0004006f, 0x00000041, 0x00000461, 0x00000460, 0x0007000c, 0x00000041, 0x00000463, 0x00000001, 0x00000028, 0x00000461, 0x00000462, 0x0003003e, 0x0000045c, 0x00000463, 0x0004003d, 0x00000041, 0x00000465, 0x0000042a, 0x0003003e, 0x00000464, 0x00000465, 0x0004003d, 0x00000041, 0x00000467, 0x0000042a, 0x0003003e, 0x00000466, 0x00000467, 0x0004003d, 0x00000041, 0x00000469, 0x0000042a, 0x0003003e, 0x00000468, 0x00000469, 0x0004003d, 0x00000051, 0x0000046a, 0x00000456, 0x000300f7, 0x0000046c, 0x00000000, 0x000400fa, 0x0000046a, 0x0000046b, 0x0000046c, 0x000200f8, 0x0000046b, 0x0004003d, 0x00000041, 0x0000046f, 0x0000045c, 0x00050088, 0x00000041, 0x00000470, 0x0000046e, 0x0000046f, 0x00050041, 0x0000041c, 0x00000471, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x00000472, 0x00000471, 0x0007004f, 0x00000041, 0x00000473, 0x00000472, 0x00000472, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x00000474, 0x00000473, 0x000000d6, 0x0007000c, 0x00000041, 0x00000475, 0x00000001, 0x00000025, 0x00000470, 0x00000474, 0x0003003e, 0x0000046d, 0x00000475, 0x0004003d, 0x00000041, 0x00000477, 0x0000045c, 0x00050088, 0x00000041, 0x00000478, 0x00000462, 0x00000477, 0x00050041, 0x0000041c, 0x00000479, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x0000047a, 0x00000479, 0x0007004f, 0x00000041, 0x0000047b, 0x0000047a, 0x0000047a, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x0000047c, 0x0000047b, 0x000000d6, 0x0007000c, 0x00000041, 0x0000047d, 0x00000001, 0x00000025, 0x00000478, 0x0000047c, 0x0003003e, 0x00000476, 0x0000047d, 0x0004003d, 0x00000041, 0x0000047f, 0x0000045c, 0x00050088, 0x00000041, 0x00000480, 0x0000046e, 0x0000047f, 0x00050041, 0x0000041c, 0x00000482, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x00000483, 0x00000482, 0x0007004f, 0x00000041, 0x00000484, 0x00000483, 0x00000483, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x00000485, 0x00000484, 0x000000d6, 0x0007000c, 0x00000041, 0x00000486, 0x00000001, 0x00000025, 0x00000480, 0x00000485, 0x0003003e, 0x0000047e, 0x00000486, 0x00050041, 0x0000041c, 0x00000487, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x00000488, 0x00000487, 0x0007004f, 0x00000041, 0x00000489, 0x00000488, 0x00000488, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x0000048a, 0x0000042a, 0x00050041, 0x0000041c, 0x0000048b, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x0000048c, 0x0000048b, 0x0007004f, 0x00000041, 0x0000048d, 0x0000048c, 0x0000048c, 0x00000002, 0x00000003, 0x00050085, 0x00000041, 0x0000048e, 0x0000048a, 0x0000048d, 0x00050081, 0x00000041, 0x0000048f, 0x00000489, 0x0000048e, 0x00050041, 0x0000041c, 0x00000490, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x00000491, 0x00000490, 0x0007004f, 0x00000041, 0x00000492, 0x00000491, 0x00000491, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x00000493, 0x0000046d, 0x00050081, 0x00000041, 0x00000494, 0x00000492, 0x00000493, 0x00050041, 0x0000041c, 0x00000495, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x00000496, 0x00000495, 0x0007004f, 0x00000041, 0x00000497, 0x00000496, 0x00000496, 0x00000000, 0x00000001, 0x00050041, 0x0000041c, 0x00000498, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x00000499, 0x00000498, 0x0007004f, 0x00000041, 0x0000049a, 0x00000499, 0x00000499, 0x00000002, 0x00000003, 0x00050081, 0x00000041, 0x0000049b, 0x00000497, 0x0000049a, 0x0004003d, 0x00000041, 0x0000049c, 0x0000046d, 0x00050083, 0x00000041, 0x0000049d, 0x0000049b, 0x0000049c, 0x0008000c, 0x00000041, 0x0000049e, 0x00000001, 0x0000002b, 0x0000048f, 0x00000494, 0x0000049d, 0x0003003e, 0x00000464, 0x0000049e, 0x00050041, 0x0000041c, 0x0000049f, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x000004a0, 0x0000049f, 0x0007004f, 0x00000041, 0x000004a1, 0x000004a0, 0x000004a0, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x000004a2, 0x0000042a, 0x00050041, 0x0000041c, 0x000004a3, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x000004a4, 0x000004a3, 0x0007004f, 0x00000041, 0x000004a5, 0x000004a4, 0x000004a4, 0x00000002, 0x00000003, 0x00050085, 0x00000041, 0x000004a6, 0x000004a2, 0x000004a5, 0x00050081, 0x00000041, 0x000004a7, 0x000004a1, 0x000004a6, 0x00050041, 0x0000041c, 0x000004a8, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x000004a9, 0x000004a8, 0x0007004f, 0x00000041, 0x000004aa, 0x000004a9, 0x000004a9, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x000004ab, 0x00000476, 0x00050081, 0x00000041, 0x000004ac, 0x000004aa, 0x000004ab, 0x00050041, 0x0000041c, 0x000004ad, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x000004ae, 0x000004ad, 0x0007004f, 0x00000041, 0x000004af, 0x000004ae, 0x000004ae, 0x00000000, 0x00000001, 0x00050041, 0x0000041c, 0x000004b0, 0x0000038e, 0x000003a5, 0x0004003d, 0x00000043, 0x000004b1, 0x000004b0, 0x0007004f, 0x00000041, 0x000004b2, 0x000004b1, 0x000004b1, 0x00000002, 0x00000003, 0x00050081, 0x00000041, 0x000004b3, 0x000004af, 0x000004b2, 0x0004003d, 0x00000041, 0x000004b4, 0x00000476, 0x00050083, 0x00000041, 0x000004b5, 0x000004b3, 0x000004b4, 0x0008000c, 0x00000041, 0x000004b6, 0x00000001, 0x0000002b, 0x000004a7, 0x000004ac, 0x000004b5, 0x0003003e, 0x00000466, 0x000004b6, 0x00050041, 0x0000041c, 0x000004b7, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x000004b8, 0x000004b7, 0x0007004f, 0x00000041, 0x000004b9, 0x000004b8, 0x000004b8, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x000004ba, 0x0000042a, 0x00050041, 0x0000041c, 0x000004bb, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x000004bc, 0x000004bb, 0x0007004f, 0x00000041, 0x000004bd, 0x000004bc, 0x000004bc, 0x00000002, 0x00000003, 0x00050085, 0x00000041, 0x000004be, 0x000004ba, 0x000004bd, 0x00050081, 0x00000041, 0x000004bf, 0x000004b9, 0x000004be, 0x00050041, 0x0000041c, 0x000004c0, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x000004c1, 0x000004c0, 0x0007004f, 0x00000041, 0x000004c2, 0x000004c1, 0x000004c1, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x000004c3, 0x0000047e, 0x00050081, 0x00000041, 0x000004c4, 0x000004c2, 0x000004c3, 0x00050041, 0x0000041c, 0x000004c5, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x000004c6, 0x000004c5, 0x0007004f, 0x00000041, 0x000004c7, 0x000004c6, 0x000004c6, 0x00000000, 0x00000001, 0x00050041, 0x0000041c, 0x000004c8, 0x0000038e, 0x00000481, 0x0004003d, 0x00000043, 0x000004c9, 0x000004c8, 0x0007004f, 0x00000041, 0x000004ca, 0x000004c9, 0x000004c9, 0x00000002, 0x00000003, 0x00050081, 0x00000041, 0x000004cb, 0x000004c7, 0x000004ca, 0x0004003d, 0x00000041, 0x000004cc, 0x0000047e, 0x00050083, 0x00000041, 0x000004cd, 0x000004cb, 0x000004cc, 0x0008000c, 0x00000041, 0x000004ce, 0x00000001, 0x0000002b, 0x000004bf, 0x000004c4, 0x000004cd, 0x0003003e, 0x00000468, 0x000004ce, 0x000200f9, 0x0000046c, 0x000200f8, 0x0000046c, 0x0004003d, 0x00000020, 0x000004cf, 0x0000038b, 0x000500aa, 0x00000051, 0x000004d0, 0x000004cf, 0x00000105, 0x000300f7, 0x000004d2, 0x00000000, 0x000400fa, 0x000004d0, 0x000004d1, 0x000004d2, 0x000200f8, 0x000004d1, 0x0004003d, 0x000003db, 0x000004d4, 0x000003dd, 0x0004003d, 0x00000041, 0x000004d5, 0x00000464, 0x00050057, 0x00000043, 0x000004d6, 0x000004d4, 0x000004d5, 0x0003003e, 0x000004d3, 0x000004d6, 0x0004003d, 0x00000020, 0x000004d7, 0x000003b7, 0x000500aa, 0x00000051, 0x000004d8, 0x000004d7, 0x0000039e, 0x000300f7, 0x000004da, 0x00000000, 0x000400fa, 0x000004d8, 0x000004d9, 0x000004da, 0x000200f8, 0x000004d9, 0x00050041, 0x00000007, 0x000004dc, 0x000004d3, 0x00000368, 0x0004003d, 0x00000006, 0x000004dd, 0x000004dc, 0x0008000c, 0x00000006, 0x000004de, 0x00000001, 0x0000002b, 0x000004dd, 0x00000063, 0x00000090, 0x0003003e, 0x000004db, 0x000004de, 0x0004003d, 0x00000020, 0x000004df, 0x000003be, 0x000500b3, 0x00000051, 0x000004e0, 0x000004df, 0x00000105, 0x0004003d, 0x00000020, 0x000004e1, 0x000003c9, 0x000500b3, 0x00000051, 0x000004e2, 0x000004e1, 0x00000105, 0x000500a7, 0x00000051, 0x000004e3, 0x000004e0, 0x000004e2, 0x0004003d, 0x00000020, 0x000004e4, 0x000003c3, 0x000500aa, 0x00000051, 0x000004e5, 0x000004e4, 0x000001f0, 0x000500a7, 0x00000051, 0x000004e6, 0x000004e3, 0x000004e5, 0x0004003d, 0x00000020, 0x000004e7, 0x000003cf, 0x000500aa, 0x00000051, 0x000004e8, 0x000004e7, 0x000001f0, 0x000500a7, 0x00000051, 0x000004e9, 0x000004e6, 0x000004e8, 0x000300f7, 0x000004eb, 0x00000000, 0x000400fa, 0x000004e9, 0x000004ea, 0x000004eb, 0x000200f8, 0x000004ea, 0x00050041, 0x00000404, 0x000004ec, 0x0000038e, 0x000003b3, 0x0004003d, 0x00000006, 0x000004ed, 0x000004ec, 0x000500bc, 0x00000051, 0x000004ee, 0x000004ed, 0x000002bb, 0x000200f9, 0x000004eb, 0x000200f8, 0x000004eb, 0x000700f5, 0x00000051, 0x000004ef, 0x000004e9, 0x000004d9, 0x000004ee, 0x000004ea, 0x000300f7, 0x000004f1, 0x00000000, 0x000400fa, 0x000004ef, 0x000004f0, 0x000004f1, 0x000200f8, 0x000004f0, 0x0004003d, 0x00000043, 0x000004f2, 0x000004d3, 0x0008004f, 0x0000001e, 0x000004f3, 0x000004f2, 0x000004f2, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x000004f4, 0x00000414, 0x0005008e, 0x0000001e, 0x000004f5, 0x000004f3, 0x000004f4, 0x0004003d, 0x00000006, 0x000004f6, 0x000004db, 0x0004003d, 0x00000006, 0x000004f7, 0x00000414, 0x00050085, 0x00000006, 0x000004f8, 0x000004f6, 0x000004f7, 0x00050051, 0x00000006, 0x000004f9, 0x000004f5, 0x00000000, 0x00050051, 0x00000006, 0x000004fa, 0x000004f5, 0x00000001, 0x00050051, 0x00000006, 0x000004fb, 0x000004f5, 0x00000002, 0x00070050, 0x00000043, 0x000004fc, 0x000004f9, 0x000004fa, 0x000004fb, 0x000004f8, 0x0003003e, 0x000003f4, 0x000004fc, 0x000100fd, 0x000200f8, 0x000004f1, 0x0004003d, 0x00000006, 0x000004ff, 0x000004db, 0x000500ba, 0x00000051, 0x00000500, 0x000004ff, 0x000003ef, 0x000300f7, 0x00000503, 0x00000000, 0x000400fa, 0x00000500, 0x00000502, 0x00000509, 0x000200f8, 0x00000502, 0x0004003d, 0x00000043, 0x00000504, 0x000004d3, 0x0008004f, 0x0000001e, 0x00000505, 0x00000504, 0x00000504, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000006, 0x00000506, 0x000004db, 0x00060050, 0x0000001e, 0x00000507, 0x00000506, 0x00000506, 0x00000506, 0x00050088, 0x0000001e, 0x00000508, 0x00000505, 0x00000507, 0x0003003e, 0x00000501, 0x00000508, 0x000200f9, 0x00000503, 0x000200f8, 0x00000509, 0x0003003e, 0x00000501, 0x0000018f, 0x000200f9, 0x00000503, 0x000200f8, 0x00000503, 0x0004003d, 0x0000001e, 0x0000050a, 0x00000501, 0x0003003e, 0x000004fe, 0x0000050a, 0x0004003d, 0x0000001e, 0x0000050d, 0x000004fe, 0x0003003e, 0x0000050c, 0x0000050d, 0x0004003d, 0x00000020, 0x0000050f, 0x000003be, 0x0003003e, 0x0000050e, 0x0000050f, 0x0004003d, 0x00000020, 0x00000511, 0x000003c3, 0x0003003e, 0x00000510, 0x00000511, 0x0004003d, 0x00000020, 0x00000513, 0x000003c9, 0x0003003e, 0x00000512, 0x00000513, 0x0004003d, 0x00000020, 0x00000515, 0x000003cf, 0x0003003e, 0x00000514, 0x00000515, 0x00050041, 0x00000404, 0x00000517, 0x0000038e, 0x000003ac, 0x0004003d, 0x00000006, 0x00000518, 0x00000517, 0x0003003e, 0x00000516, 0x00000518, 0x00050041, 0x00000404, 0x0000051a, 0x0000038e, 0x000003b3, 0x0004003d, 0x00000006, 0x0000051b, 0x0000051a, 0x0003003e, 0x00000519, 0x0000051b, 0x000b0039, 0x0000001e, 0x0000051c, 0x0000003f, 0x0000050c, 0x0000050e, 0x00000510, 0x00000512, 0x00000514, 0x00000516, 0x00000519, 0x0003003e, 0x0000050b, 0x0000051c, 0x0004003d, 0x00000006, 0x0000051e, 0x000004db, 0x0004003d, 0x00000006, 0x0000051f, 0x00000414, 0x00050085, 0x00000006, 0x00000520, 0x0000051e, 0x0000051f, 0x0003003e, 0x0000051d, 0x00000520, 0x0004003d, 0x0000001e, 0x00000521, 0x0000050b, 0x0004003d, 0x00000006, 0x00000522, 0x0000051d, 0x0005008e, 0x0000001e, 0x00000523, 0x00000521, 0x00000522, 0x0004003d, 0x00000006, 0x00000524, 0x0000051d, 0x00050051, 0x00000006, 0x00000525, 0x00000523, 0x00000000, 0x00050051, 0x00000006, 0x00000526, 0x00000523, 0x00000001, 0x00050051, 0x00000006, 0x00000527, 0x00000523, 0x00000002, 0x00070050, 0x00000043, 0x00000528, 0x00000525, 0x00000526, 0x00000527, 0x00000524, 0x0003003e, 0x000003f4, 0x00000528, 0x000100fd, 0x000200f8, 0x000004da, 0x0004003d, 0x00000043, 0x0000052c, 0x000004d3, 0x0008004f, 0x0000001e, 0x0000052d, 0x0000052c, 0x0000052c, 0x00000000, 0x00000001, 0x00000002, 0x0003003e, 0x0000052b, 0x0000052d, 0x0004003d, 0x00000020, 0x0000052f, 0x000003be, 0x0003003e, 0x0000052e, 0x0000052f, 0x0004003d, 0x00000020, 0x00000531, 0x000003c3, 0x0003003e, 0x00000530, 0x00000531, 0x0004003d, 0x00000020, 0x00000533, 0x000003c9, 0x0003003e, 0x00000532, 0x00000533, 0x0004003d, 0x00000020, 0x00000535, 0x000003cf, 0x0003003e, 0x00000534, 0x00000535, 0x00050041, 0x00000404, 0x00000537, 0x0000038e, 0x000003ac, 0x0004003d, 0x00000006, 0x00000538, 0x00000537, 0x0003003e, 0x00000536, 0x00000538, 0x00050041, 0x00000404, 0x0000053a, 0x0000038e, 0x000003b3, 0x0004003d, 0x00000006, 0x0000053b, 0x0000053a, 0x0003003e, 0x00000539, 0x0000053b, 0x000b0039, 0x0000001e, 0x0000053c, 0x0000003f, 0x0000052b, 0x0000052e, 0x00000530, 0x00000532, 0x00000534, 0x00000536, 0x00000539, 0x0003003e, 0x0000052a, 0x0000053c, 0x0004003d, 0x00000051, 0x0000053e, 0x00000456, 0x000300f7, 0x00000541, 0x00000000, 0x000400fa, 0x0000053e, 0x00000540, 0x00000546, 0x000200f8, 0x00000540, 0x0004003d, 0x000003db, 0x00000542, 0x000003dd, 0x0004003d, 0x00000041, 0x00000543, 0x00000468, 0x00050057, 0x00000043, 0x00000544, 0x00000542, 0x00000543, 0x00050051, 0x00000006, 0x00000545, 0x00000544, 0x00000000, 0x0003003e, 0x0000053f, 0x00000545, 0x000200f9, 0x00000541, 0x000200f8, 0x00000546, 0x00050041, 0x00000007, 0x00000547, 0x000004d3, 0x00000368, 0x0004003d, 0x00000006, 0x00000548, 0x00000547, 0x0003003e, 0x0000053f, 0x00000548, 0x000200f9, 0x00000541, 0x000200f8, 0x00000541, 0x0004003d, 0x00000006, 0x00000549, 0x0000053f, 0x0003003e, 0x0000053d, 0x00000549, 0x0004003d, 0x00000006, 0x0000054b, 0x0000053d, 0x0008000c, 0x00000006, 0x0000054c, 0x00000001, 0x0000002b, 0x0000054b, 0x00000063, 0x00000090, 0x0004003d, 0x00000006, 0x0000054d, 0x00000414, 0x00050085, 0x00000006, 0x0000054e, 0x0000054c, 0x0000054d, 0x0003003e, 0x0000054a, 0x0000054e, 0x0004003d, 0x0000001e, 0x0000054f, 0x0000052a, 0x0004003d, 0x00000006, 0x00000550, 0x0000054a, 0x0005008e, 0x0000001e, 0x00000551, 0x0000054f, 0x00000550, 0x0004003d, 0x00000006, 0x00000552, 0x0000054a, 0x00050051, 0x00000006, 0x00000553, 0x00000551, 0x00000000, 0x00050051, 0x00000006, 0x00000554, 0x00000551, 0x00000001, 0x00050051, 0x00000006, 0x00000555, 0x00000551, 0x00000002, 0x00070050, 0x00000043, 0x00000556, 0x00000553, 0x00000554, 0x00000555, 0x00000552, 0x0003003e, 0x000003f4, 0x00000556, 0x000100fd, 0x000200f8, 0x000004d2, 0x0003003e, 0x00000558, 0x00000063, 0x0003003e, 0x00000559, 0x00000063, 0x0003003e, 0x0000055a, 0x00000063, 0x0003003e, 0x0000055b, 0x00000090, 0x0004003d, 0x00000020, 0x0000055c, 0x0000038b, 0x000500aa, 0x00000051, 0x0000055d, 0x0000055c, 0x00000129, 0x000300f7, 0x0000055f, 0x00000000, 0x000400fa, 0x0000055d, 0x0000055e, 0x000005b8, 0x000200f8, 0x0000055e, 0x0004003d, 0x000003db, 0x00000561, 0x000003dd, 0x0004003d, 0x00000041, 0x00000562, 0x00000464, 0x00050057, 0x00000043, 0x00000563, 0x00000561, 0x00000562, 0x00050051, 0x00000006, 0x00000564, 0x00000563, 0x00000000, 0x00050041, 0x00000404, 0x00000565, 0x0000038e, 0x000003ba, 0x0004003d, 0x00000006, 0x00000566, 0x00000565, 0x00050085, 0x00000006, 0x00000567, 0x00000564, 0x00000566, 0x0003003e, 0x00000560, 0x00000567, 0x0004003d, 0x000003db, 0x0000056a, 0x00000569, 0x0004003d, 0x00000041, 0x0000056b, 0x00000466, 0x00050057, 0x00000043, 0x0000056c, 0x0000056a, 0x0000056b, 0x0007004f, 0x00000041, 0x0000056d, 0x0000056c, 0x0000056c, 0x00000000, 0x00000001, 0x00050041, 0x00000404, 0x0000056e, 0x0000038e, 0x000003ba, 0x0004003d, 0x00000006, 0x0000056f, 0x0000056e, 0x0005008e, 0x00000041, 0x00000570, 0x0000056d, 0x0000056f, 0x0003003e, 0x00000568, 0x00000570, 0x0004003d, 0x00000020, 0x00000571, 0x0000039b, 0x000500ab, 0x00000051, 0x00000572, 0x00000571, 0x000001f0, 0x000300f7, 0x00000575, 0x00000000, 0x000400fa, 0x00000572, 0x00000574, 0x00000579, 0x000200f8, 0x00000574, 0x0004003d, 0x00000006, 0x00000576, 0x00000560, 0x00050088, 0x00000006, 0x00000578, 0x00000576, 0x00000577, 0x0003003e, 0x00000573, 0x00000578, 0x000200f9, 0x00000575, 0x000200f8, 0x00000579, 0x0004003d, 0x00000006, 0x0000057a, 0x00000560, 0x00050083, 0x00000006, 0x0000057c, 0x0000057a, 0x0000057b, 0x00050088, 0x00000006, 0x0000057e, 0x0000057c, 0x0000057d, 0x0003003e, 0x00000573, 0x0000057e, 0x000200f9, 0x00000575, 0x000200f8, 0x00000575, 0x0004003d, 0x00000006, 0x0000057f, 0x00000573, 0x0003003e, 0x00000558, 0x0000057f, 0x0004003d, 0x00000020, 0x00000580, 0x0000039b, 0x000500ab, 0x00000051, 0x00000581, 0x00000580, 0x000001f0, 0x000300f7, 0x00000584, 0x00000000, 0x000400fa, 0x00000581, 0x00000583, 0x0000058a, 0x000200f8, 0x00000583, 0x00050041, 0x00000007, 0x00000585, 0x00000568, 0x00000112, 0x0004003d, 0x00000006, 0x00000586, 0x00000585, 0x00050083, 0x00000006, 0x00000588, 0x00000586, 0x00000587, 0x00050088, 0x00000006, 0x00000589, 0x00000588, 0x00000577, 0x0003003e, 0x00000582, 0x00000589, 0x000200f9, 0x00000584, 0x000200f8, 0x0000058a, 0x00050041, 0x00000007, 0x0000058b, 0x00000568, 0x00000112, 0x0004003d, 0x00000006, 0x0000058c, 0x0000058b, 0x00050083, 0x00000006, 0x0000058d, 0x0000058c, 0x00000587, 0x00050088, 0x00000006, 0x0000058f, 0x0000058d, 0x0000058e, 0x0003003e, 0x00000582, 0x0000058f, 0x000200f9, 0x00000584, 0x000200f8, 0x00000584, 0x0004003d, 0x00000006, 0x00000590, 0x00000582, 0x0003003e, 0x00000559, 0x00000590, 0x0004003d, 0x00000020, 0x00000591, 0x0000039b, 0x000500ab, 0x00000051, 0x00000592, 0x00000591, 0x000001f0, 0x000300f7, 0x00000595, 0x00000000, 0x000400fa, 0x00000592, 0x00000594, 0x0000059a, 0x000200f8, 0x00000594, 0x00050041, 0x00000007, 0x00000596, 0x00000568, 0x00000119, 0x0004003d, 0x00000006, 0x00000597, 0x00000596, 0x00050083, 0x00000006, 0x00000598, 0x00000597, 0x00000587, 0x00050088, 0x00000006, 0x00000599, 0x00000598, 0x00000577, 0x0003003e, 0x00000593, 0x00000599, 0x000200f9, 0x00000595, 0x000200f8, 0x0000059a, 0x00050041, 0x00000007, 0x0000059b, 0x00000568, 0x00000119, 0x0004003d, 0x00000006, 0x0000059c, 0x0000059b, 0x00050083, 0x00000006, 0x0000059d, 0x0000059c, 0x00000587, 0x00050088, 0x00000006, 0x0000059e, 0x0000059d, 0x0000058e, 0x0003003e, 0x00000593, 0x0000059e, 0x000200f9, 0x00000595, 0x000200f8, 0x00000595, 0x0004003d, 0x00000006, 0x0000059f, 0x00000593, 0x0003003e, 0x0000055a, 0x0000059f, 0x0004003d, 0x00000051, 0x000005a0, 0x00000456, 0x000300f7, 0x000005a2, 0x00000000, 0x000400fa, 0x000005a0, 0x000005a1, 0x000005a2, 0x000200f8, 0x000005a1, 0x0004003d, 0x000003db, 0x000005a4, 0x000003dd, 0x0004003d, 0x00000041, 0x000005a5, 0x00000468, 0x00050057, 0x00000043, 0x000005a6, 0x000005a4, 0x000005a5, 0x00050051, 0x00000006, 0x000005a7, 0x000005a6, 0x00000000, 0x00050041, 0x00000404, 0x000005a8, 0x0000038e, 0x000003ba, 0x0004003d, 0x00000006, 0x000005a9, 0x000005a8, 0x00050085, 0x00000006, 0x000005aa, 0x000005a7, 0x000005a9, 0x0003003e, 0x000005a3, 0x000005aa, 0x0004003d, 0x00000020, 0x000005ab, 0x0000039b, 0x000500ab, 0x00000051, 0x000005ac, 0x000005ab, 0x000001f0, 0x000300f7, 0x000005af, 0x00000000, 0x000400fa, 0x000005ac, 0x000005ae, 0x000005b2, 0x000200f8, 0x000005ae, 0x0004003d, 0x00000006, 0x000005b0, 0x000005a3, 0x00050088, 0x00000006, 0x000005b1, 0x000005b0, 0x00000577, 0x0003003e, 0x000005ad, 0x000005b1, 0x000200f9, 0x000005af, 0x000200f8, 0x000005b2, 0x0004003d, 0x00000006, 0x000005b3, 0x000005a3, 0x00050083, 0x00000006, 0x000005b4, 0x000005b3, 0x0000057b, 0x00050088, 0x00000006, 0x000005b5, 0x000005b4, 0x0000057d, 0x0003003e, 0x000005ad, 0x000005b5, 0x000200f9, 0x000005af, 0x000200f8, 0x000005af, 0x0004003d, 0x00000006, 0x000005b6, 0x000005ad, 0x0008000c, 0x00000006, 0x000005b7, 0x00000001, 0x0000002b, 0x000005b6, 0x00000063, 0x00000090, 0x0003003e, 0x0000055b, 0x000005b7, 0x000200f9, 0x000005a2, 0x000200f8, 0x000005a2, 0x000200f9, 0x0000055f, 0x000200f8, 0x000005b8, 0x0004003d, 0x000003db, 0x000005ba, 0x000003dd, 0x0004003d, 0x00000041, 0x000005bb, 0x00000464, 0x00050057, 0x00000043, 0x000005bc, 0x000005ba, 0x000005bb, 0x00050051, 0x00000006, 0x000005bd, 0x000005bc, 0x00000000, 0x0003003e, 0x000005b9, 0x000005bd, 0x0004003d, 0x000003db, 0x000005bf, 0x00000569, 0x0004003d, 0x00000041, 0x000005c0, 0x00000466, 0x00050057, 0x00000043, 0x000005c1, 0x000005bf, 0x000005c0, 0x0007004f, 0x00000041, 0x000005c2, 0x000005c1, 0x000005c1, 0x00000000, 0x00000001, 0x0003003e, 0x000005be, 0x000005c2, 0x0004003d, 0x00000020, 0x000005c3, 0x0000039b, 0x000500ab, 0x00000051, 0x000005c4, 0x000005c3, 0x000001f0, 0x000300f7, 0x000005c7, 0x00000000, 0x000400fa, 0x000005c4, 0x000005c6, 0x000005c9, 0x000200f8, 0x000005c6, 0x0004003d, 0x00000006, 0x000005c8, 0x000005b9, 0x0003003e, 0x000005c5, 0x000005c8, 0x000200f9, 0x000005c7, 0x000200f8, 0x000005c9, 0x0004003d, 0x00000006, 0x000005ca, 0x000005b9, 0x00050083, 0x00000006, 0x000005cc, 0x000005ca, 0x000005cb, 0x00050085, 0x00000006, 0x000005ce, 0x000005cc, 0x000005cd, 0x0003003e, 0x000005c5, 0x000005ce, 0x000200f9, 0x000005c7, 0x000200f8, 0x000005c7, 0x0004003d, 0x00000006, 0x000005cf, 0x000005c5, 0x0003003e, 0x00000558, 0x000005cf, 0x0004003d, 0x00000020, 0x000005d0, 0x0000039b, 0x000500ab, 0x00000051, 0x000005d1, 0x000005d0, 0x000001f0, 0x000300f7, 0x000005d4, 0x00000000, 0x000400fa, 0x000005d1, 0x000005d3, 0x000005d9, 0x000200f8, 0x000005d3, 0x00050041, 0x00000007, 0x000005d5, 0x000005be, 0x00000112, 0x0004003d, 0x00000006, 0x000005d6, 0x000005d5, 0x00050083, 0x00000006, 0x000005d8, 0x000005d6, 0x000005d7, 0x0003003e, 0x000005d2, 0x000005d8, 0x000200f9, 0x000005d4, 0x000200f8, 0x000005d9, 0x00050041, 0x00000007, 0x000005da, 0x000005be, 0x00000112, 0x0004003d, 0x00000006, 0x000005db, 0x000005da, 0x00050083, 0x00000006, 0x000005dc, 0x000005db, 0x000005d7, 0x00050085, 0x00000006, 0x000005de, 0x000005dc, 0x000005dd, 0x0003003e, 0x000005d2, 0x000005de, 0x000200f9, 0x000005d4, 0x000200f8, 0x000005d4, 0x0004003d, 0x00000006, 0x000005df, 0x000005d2, 0x0003003e, 0x00000559, 0x000005df, 0x0004003d, 0x00000020, 0x000005e0, 0x0000039b, 0x000500ab, 0x00000051, 0x000005e1, 0x000005e0, 0x000001f0, 0x000300f7, 0x000005e4, 0x00000000, 0x000400fa, 0x000005e1, 0x000005e3, 0x000005e8, 0x000200f8, 0x000005e3, 0x00050041, 0x00000007, 0x000005e5, 0x000005be, 0x00000119, 0x0004003d, 0x00000006, 0x000005e6, 0x000005e5, 0x00050083, 0x00000006, 0x000005e7, 0x000005e6, 0x000005d7, 0x0003003e, 0x000005e2, 0x000005e7, 0x000200f9, 0x000005e4, 0x000200f8, 0x000005e8, 0x00050041, 0x00000007, 0x000005e9, 0x000005be, 0x00000119, 0x0004003d, 0x00000006, 0x000005ea, 0x000005e9, 0x00050083, 0x00000006, 0x000005eb, 0x000005ea, 0x000005d7, 0x00050085, 0x00000006, 0x000005ec, 0x000005eb, 0x000005dd, 0x0003003e, 0x000005e2, 0x000005ec, 0x000200f9, 0x000005e4, 0x000200f8, 0x000005e4, 0x0004003d, 0x00000006, 0x000005ed, 0x000005e2, 0x0003003e, 0x0000055a, 0x000005ed, 0x0004003d, 0x00000051, 0x000005ee, 0x00000456, 0x000300f7, 0x000005f0, 0x00000000, 0x000400fa, 0x000005ee, 0x000005ef, 0x000005f0, 0x000200f8, 0x000005ef, 0x0004003d, 0x000003db, 0x000005f2, 0x000003dd, 0x0004003d, 0x00000041, 0x000005f3, 0x00000468, 0x00050057, 0x00000043, 0x000005f4, 0x000005f2, 0x000005f3, 0x00050051, 0x00000006, 0x000005f5, 0x000005f4, 0x00000000, 0x0003003e, 0x000005f1, 0x000005f5, 0x0004003d, 0x00000020, 0x000005f6, 0x0000039b, 0x000500ab, 0x00000051, 0x000005f7, 0x000005f6, 0x000001f0, 0x000300f7, 0x000005fa, 0x00000000, 0x000400fa, 0x000005f7, 0x000005f9, 0x000005fc, 0x000200f8, 0x000005f9, 0x0004003d, 0x00000006, 0x000005fb, 0x000005f1, 0x0003003e, 0x000005f8, 0x000005fb, 0x000200f9, 0x000005fa, 0x000200f8, 0x000005fc, 0x0004003d, 0x00000006, 0x000005fd, 0x000005f1, 0x00050083, 0x00000006, 0x000005fe, 0x000005fd, 0x000005cb, 0x00050085, 0x00000006, 0x000005ff, 0x000005fe, 0x000005cd, 0x0003003e, 0x000005f8, 0x000005ff, 0x000200f9, 0x000005fa, 0x000200f8, 0x000005fa, 0x0004003d, 0x00000006, 0x00000600, 0x000005f8, 0x0008000c, 0x00000006, 0x00000601, 0x00000001, 0x0000002b, 0x00000600, 0x00000063, 0x00000090, 0x0003003e, 0x0000055b, 0x00000601, 0x000200f9, 0x000005f0, 0x000200f8, 0x000005f0, 0x000200f9, 0x0000055f, 0x000200f8, 0x0000055f, 0x0004003d, 0x00000020, 0x00000602, 0x00000395, 0x000500aa, 0x00000051, 0x00000603, 0x00000602, 0x00000105, 0x000300f7, 0x00000605, 0x00000000, 0x000400fa, 0x00000603, 0x00000604, 0x0000061b, 0x000200f8, 0x00000604, 0x0004003d, 0x00000006, 0x00000607, 0x00000558, 0x0004003d, 0x00000006, 0x00000609, 0x0000055a, 0x00050085, 0x00000006, 0x0000060a, 0x00000608, 0x00000609, 0x00050081, 0x00000006, 0x0000060b, 0x00000607, 0x0000060a, 0x0004003d, 0x00000006, 0x0000060c, 0x00000558, 0x0004003d, 0x00000006, 0x0000060e, 0x00000559, 0x00050085, 0x00000006, 0x0000060f, 0x0000060d, 0x0000060e, 0x00050083, 0x00000006, 0x00000610, 0x0000060c, 0x0000060f, 0x0004003d, 0x00000006, 0x00000612, 0x0000055a, 0x00050085, 0x00000006, 0x00000613, 0x00000611, 0x00000612, 0x00050083, 0x00000006, 0x00000614, 0x00000610, 0x00000613, 0x0004003d, 0x00000006, 0x00000615, 0x00000558, 0x0004003d, 0x00000006, 0x00000617, 0x00000559, 0x00050085, 0x00000006, 0x00000618, 0x00000616, 0x00000617, 0x00050081, 0x00000006, 0x00000619, 0x00000615, 0x00000618, 0x00060050, 0x0000001e, 0x0000061a, 0x0000060b, 0x00000614, 0x00000619, 0x0003003e, 0x00000606, 0x0000061a, 0x000200f9, 0x00000605, 0x000200f8, 0x0000061b, 0x0004003d, 0x00000020, 0x0000061c, 0x00000395, 0x000500aa, 0x00000051, 0x0000061d, 0x0000061c, 0x0000010c, 0x000300f7, 0x0000061f, 0x00000000, 0x000400fa, 0x0000061d, 0x0000061e, 0x00000634, 0x000200f8, 0x0000061e, 0x0004003d, 0x00000006, 0x00000620, 0x00000558, 0x0004003d, 0x00000006, 0x00000622, 0x0000055a, 0x00050085, 0x00000006, 0x00000623, 0x00000621, 0x00000622, 0x00050081, 0x00000006, 0x00000624, 0x00000620, 0x00000623, 0x0004003d, 0x00000006, 0x00000625, 0x00000558, 0x0004003d, 0x00000006, 0x00000627, 0x00000559, 0x00050085, 0x00000006, 0x00000628, 0x00000626, 0x00000627, 0x00050083, 0x00000006, 0x00000629, 0x00000625, 0x00000628, 0x0004003d, 0x00000006, 0x0000062b, 0x0000055a, 0x00050085, 0x00000006, 0x0000062c, 0x0000062a, 0x0000062b, 0x00050083, 0x00000006, 0x0000062d, 0x00000629, 0x0000062c, 0x0004003d, 0x00000006, 0x0000062e, 0x00000558, 0x0004003d, 0x00000006, 0x00000630, 0x00000559, 0x00050085, 0x00000006, 0x00000631, 0x0000062f, 0x00000630, 0x00050081, 0x00000006, 0x00000632, 0x0000062e, 0x00000631, 0x00060050, 0x0000001e, 0x00000633, 0x00000624, 0x0000062d, 0x00000632, 0x0003003e, 0x00000606, 0x00000633, 0x000200f9, 0x0000061f, 0x000200f8, 0x00000634, 0x0004003d, 0x00000006, 0x00000635, 0x00000558, 0x0004003d, 0x00000006, 0x00000637, 0x0000055a, 0x00050085, 0x00000006, 0x00000638, 0x00000636, 0x00000637, 0x00050081, 0x00000006, 0x00000639, 0x00000635, 0x00000638, 0x0004003d, 0x00000006, 0x0000063a, 0x00000558, 0x0004003d, 0x00000006, 0x0000063c, 0x00000559, 0x00050085, 0x00000006, 0x0000063d, 0x0000063b, 0x0000063c, 0x00050083, 0x00000006, 0x0000063e, 0x0000063a, 0x0000063d, 0x0004003d, 0x00000006, 0x00000640, 0x0000055a, 0x00050085, 0x00000006, 0x00000641, 0x0000063f, 0x00000640, 0x00050083, 0x00000006, 0x00000642, 0x0000063e, 0x00000641, 0x0004003d, 0x00000006, 0x00000643, 0x00000558, 0x0004003d, 0x00000006, 0x00000645, 0x00000559, 0x00050085, 0x00000006, 0x00000646, 0x00000644, 0x00000645, 0x00050081, 0x00000006, 0x00000647, 0x00000643, 0x00000646, 0x00060050, 0x0000001e, 0x00000648, 0x00000639, 0x00000642, 0x00000647, 0x0003003e, 0x00000606, 0x00000648, 0x000200f9, 0x0000061f, 0x000200f8, 0x0000061f, 0x000200f9, 0x00000605, 0x000200f8, 0x00000605, 0x0004003d, 0x0000001e, 0x00000649, 0x00000606, 0x0008000c, 0x0000001e, 0x0000064a, 0x00000001, 0x0000002b, 0x00000649, 0x0000018f, 0x000002f0, 0x0003003e, 0x00000606, 0x0000064a, 0x0004003d, 0x0000001e, 0x0000064d, 0x00000606, 0x0003003e, 0x0000064c, 0x0000064d, 0x0004003d, 0x00000020, 0x0000064f, 0x000003be, 0x0003003e, 0x0000064e, 0x0000064f, 0x0004003d, 0x00000020, 0x00000651, 0x000003c3, 0x0003003e, 0x00000650, 0x00000651, 0x0004003d, 0x00000020, 0x00000653, 0x000003c9, 0x0003003e, 0x00000652, 0x00000653, 0x0004003d, 0x00000020, 0x00000655, 0x000003cf, 0x0003003e, 0x00000654, 0x00000655, 0x00050041, 0x00000404, 0x00000657, 0x0000038e, 0x000003ac, 0x0004003d, 0x00000006, 0x00000658, 0x00000657, 0x0003003e, 0x00000656, 0x00000658, 0x00050041, 0x00000404, 0x0000065a, 0x0000038e, 0x000003b3, 0x0004003d, 0x00000006, 0x0000065b, 0x0000065a, 0x0003003e, 0x00000659, 0x0000065b, 0x000b0039, 0x0000001e, 0x0000065c, 0x0000003f, 0x0000064c, 0x0000064e, 0x00000650, 0x00000652, 0x00000654, 0x00000656, 0x00000659, 0x0003003e, 0x0000064b, 0x0000065c, 0x0004003d, 0x00000006, 0x0000065e, 0x0000055b, 0x0004003d, 0x00000006, 0x0000065f, 0x00000414, 0x00050085, 0x00000006, 0x00000660, 0x0000065e, 0x0000065f, 0x0003003e, 0x0000065d, 0x00000660, 0x0004003d, 0x0000001e, 0x00000661, 0x0000064b, 0x0004003d, 0x00000006, 0x00000662, 0x0000065d, 0x0005008e, 0x0000001e, 0x00000663, 0x00000661, 0x00000662, 0x0004003d, 0x00000006, 0x00000664, 0x0000065d, 0x00050051, 0x00000006, 0x00000665, 0x00000663, 0x00000000, 0x00050051, 0x00000006, 0x00000666, 0x00000663, 0x00000001, 0x00050051, 0x00000006, 0x00000667, 0x00000663, 0x00000002, 0x00070050, 0x00000043, 0x00000668, 0x00000665, 0x00000666, 0x00000667, 0x00000664, 0x0003003e, 0x000003f4, 0x00000668, 0x000100fd, 0x00010038, 0x00050036, 0x00000006, 0x0000000a, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x00000009, 0x000200f8, 0x0000000b, 0x0004003b, 0x00000007, 0x0000004b, 0x00000007, 0x0004003b, 0x00000007, 0x0000004e, 0x00000007, 0x0004003b, 0x00000007, 0x00000053, 0x00000007, 0x0004003b, 0x00000007, 0x00000065, 0x00000007, 0x0004003d, 0x00000006, 0x0000004c, 0x00000009, 0x0006000c, 0x00000006, 0x0000004d, 0x00000001, 0x00000004, 0x0000004c, 0x0003003e, 0x0000004b, 0x0000004d, 0x0004003d, 0x00000006, 0x0000004f, 0x0000004b, 0x000500bc, 0x00000051, 0x00000052, 0x0000004f, 0x00000050, 0x000300f7, 0x00000055, 0x00000000, 0x000400fa, 0x00000052, 0x00000054, 0x00000059, 0x000200f8, 0x00000054, 0x0004003d, 0x00000006, 0x00000056, 0x0000004b, 0x00050088, 0x00000006, 0x00000058, 0x00000056, 0x00000057, 0x0003003e, 0x00000053, 0x00000058, 0x000200f9, 0x00000055, 0x000200f8, 0x00000059, 0x0004003d, 0x00000006, 0x0000005a, 0x0000004b, 0x00050081, 0x00000006, 0x0000005c, 0x0000005a, 0x0000005b, 0x00050088, 0x00000006, 0x0000005e, 0x0000005c, 0x0000005d, 0x0007000c, 0x00000006, 0x00000060, 0x00000001, 0x0000001a, 0x0000005e, 0x0000005f, 0x0003003e, 0x00000053, 0x00000060, 0x000200f9, 0x00000055, 0x000200f8, 0x00000055, 0x0004003d, 0x00000006, 0x00000061, 0x00000053, 0x0003003e, 0x0000004e, 0x00000061, 0x0004003d, 0x00000006, 0x00000062, 0x00000009, 0x000500b8, 0x00000051, 0x00000064, 0x00000062, 0x00000063, 0x000300f7, 0x00000067, 0x00000000, 0x000400fa, 0x00000064, 0x00000066, 0x0000006a, 0x000200f8, 0x00000066, 0x0004003d, 0x00000006, 0x00000068, 0x0000004e, 0x0004007f, 0x00000006, 0x00000069, 0x00000068, 0x0003003e, 0x00000065, 0x00000069, 0x000200f9, 0x00000067, 0x000200f8, 0x0000006a, 0x0004003d, 0x00000006, 0x0000006b, 0x0000004e, 0x0003003e, 0x00000065, 0x0000006b, 0x000200f9, 0x00000067, 0x000200f8, 0x00000067, 0x0004003d, 0x00000006, 0x0000006c, 0x00000065, 0x000200fe, 0x0000006c, 0x00010038, 0x00050036, 0x00000006, 0x0000000d, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x0000000c, 0x000200f8, 0x0000000e, 0x0004003b, 0x00000007, 0x0000006f, 0x00000007, 0x0004003b, 0x00000007, 0x00000072, 0x00000007, 0x0004003b, 0x00000007, 0x00000076, 0x00000007, 0x0004003b, 0x00000007, 0x00000084, 0x00000007, 0x0004003d, 0x00000006, 0x00000070, 0x0000000c, 0x0006000c, 0x00000006, 0x00000071, 0x00000001, 0x00000004, 0x00000070, 0x0003003e, 0x0000006f, 0x00000071, 0x0004003d, 0x00000006, 0x00000073, 0x0000006f, 0x000500bc, 0x00000051, 0x00000075, 0x00000073, 0x00000074, 0x000300f7, 0x00000078, 0x00000000, 0x000400fa, 0x00000075, 0x00000077, 0x0000007b, 0x000200f8, 0x00000077, 0x0004003d, 0x00000006, 0x00000079, 0x0000006f, 0x00050085, 0x00000006, 0x0000007a, 0x00000079, 0x00000057, 0x0003003e, 0x00000076, 0x0000007a, 0x000200f9, 0x00000078, 0x000200f8, 0x0000007b, 0x0004003d, 0x00000006, 0x0000007c, 0x0000006f, 0x0007000c, 0x00000006, 0x0000007e, 0x00000001, 0x0000001a, 0x0000007c, 0x0000007d, 0x00050085, 0x00000006, 0x0000007f, 0x0000005d, 0x0000007e, 0x00050083, 0x00000006, 0x00000080, 0x0000007f, 0x0000005b, 0x0003003e, 0x00000076, 0x00000080, 0x000200f9, 0x00000078, 0x000200f8, 0x00000078, 0x0004003d, 0x00000006, 0x00000081, 0x00000076, 0x0003003e, 0x00000072, 0x00000081, 0x0004003d, 0x00000006, 0x00000082, 0x0000000c, 0x000500b8, 0x00000051, 0x00000083, 0x00000082, 0x00000063, 0x000300f7, 0x00000086, 0x00000000, 0x000400fa, 0x00000083, 0x00000085, 0x00000089, 0x000200f8, 0x00000085, 0x0004003d, 0x00000006, 0x00000087, 0x00000072, 0x0004007f, 0x00000006, 0x00000088, 0x00000087, 0x0003003e, 0x00000084, 0x00000088, 0x000200f9, 0x00000086, 0x000200f8, 0x00000089, 0x0004003d, 0x00000006, 0x0000008a, 0x00000072, 0x0003003e, 0x00000084, 0x0000008a, 0x000200f9, 0x00000086, 0x000200f8, 0x00000086, 0x0004003d, 0x00000006, 0x0000008b, 0x00000084, 0x000200fe, 0x0000008b, 0x00010038, 0x00050036, 0x00000006, 0x00000012, 0x00000000, 0x0000000f, 0x00030037, 0x00000007, 0x00000010, 0x00030037, 0x00000007, 0x00000011, 0x000200f8, 0x00000013, 0x0004003b, 0x00000007, 0x0000008e, 0x00000007, 0x0004003b, 0x00000007, 0x00000097, 0x00000007, 0x0004003b, 0x00000007, 0x0000009b, 0x00000007, 0x0004003b, 0x00000007, 0x000000a0, 0x00000007, 0x0004003b, 0x00000007, 0x000000a8, 0x00000007, 0x0004003d, 0x00000006, 0x0000008f, 0x00000010, 0x0008000c, 0x00000006, 0x00000091, 0x00000001, 0x0000002b, 0x0000008f, 0x00000063, 0x00000090, 0x0003003e, 0x0000008e, 0x00000091, 0x0004003d, 0x00000006, 0x00000092, 0x0000008e, 0x000500bc, 0x00000051, 0x00000093, 0x00000092, 0x00000063, 0x000300f7, 0x00000095, 0x00000000, 0x000400fa, 0x00000093, 0x00000094, 0x00000095, 0x000200f8, 0x00000094, 0x000200fe, 0x00000063, 0x000200f8, 0x00000095, 0x0004003d, 0x00000006, 0x00000098, 0x0000008e, 0x0007000c, 0x00000006, 0x0000009a, 0x00000001, 0x0000001a, 0x00000098, 0x00000099, 0x0003003e, 0x00000097, 0x0000009a, 0x0004003d, 0x00000006, 0x0000009c, 0x00000097, 0x00050083, 0x00000006, 0x0000009e, 0x0000009c, 0x0000009d, 0x0007000c, 0x00000006, 0x0000009f, 0x00000001, 0x00000028, 0x0000009e, 0x00000063, 0x0003003e, 0x0000009b, 0x0000009f, 0x0004003d, 0x00000006, 0x000000a3, 0x00000097, 0x00050085, 0x00000006, 0x000000a4, 0x000000a2, 0x000000a3, 0x00050083, 0x00000006, 0x000000a5, 0x000000a1, 0x000000a4, 0x0007000c, 0x00000006, 0x000000a7, 0x00000001, 0x00000028, 0x000000a5, 0x000000a6, 0x0003003e, 0x000000a0, 0x000000a7, 0x0004003d, 0x00000006, 0x000000a9, 0x0000009b, 0x0004003d, 0x00000006, 0x000000aa, 0x000000a0, 0x00050088, 0x00000006, 0x000000ab, 0x000000a9, 0x000000aa, 0x0007000c, 0x00000006, 0x000000ad, 0x00000001, 0x0000001a, 0x000000ab, 0x000000ac, 0x0003003e, 0x000000a8, 0x000000ad, 0x0004003d, 0x00000006, 0x000000ae, 0x000000a8, 0x00050085, 0x00000006, 0x000000b0, 0x000000ae, 0x000000af, 0x0004003d, 0x00000006, 0x000000b1, 0x00000011, 0x0007000c, 0x00000006, 0x000000b3, 0x00000001, 0x00000028, 0x000000b1, 0x000000b2, 0x00050088, 0x00000006, 0x000000b4, 0x000000b0, 0x000000b3, 0x000200fe, 0x000000b4, 0x00010038, 0x00050036, 0x00000006, 0x00000016, 0x00000000, 0x0000000f, 0x00030037, 0x00000007, 0x00000014, 0x00030037, 0x00000007, 0x00000015, 0x000200f8, 0x00000017, 0x0004003b, 0x00000007, 0x000000bc, 0x00000007, 0x0004003b, 0x00000007, 0x000000c3, 0x00000007, 0x0004003d, 0x00000006, 0x000000b7, 0x00000014, 0x000500bc, 0x00000051, 0x000000b8, 0x000000b7, 0x00000063, 0x000300f7, 0x000000ba, 0x00000000, 0x000400fa, 0x000000b8, 0x000000b9, 0x000000ba, 0x000200f8, 0x000000b9, 0x000200fe, 0x00000063, 0x000200f8, 0x000000ba, 0x0004003d, 0x00000006, 0x000000bd, 0x00000014, 0x0004003d, 0x00000006, 0x000000be, 0x00000015, 0x0007000c, 0x00000006, 0x000000bf, 0x00000001, 0x00000028, 0x000000be, 0x000000b2, 0x00050085, 0x00000006, 0x000000c0, 0x000000bd, 0x000000bf, 0x00050088, 0x00000006, 0x000000c1, 0x000000c0, 0x000000af, 0x0008000c, 0x00000006, 0x000000c2, 0x00000001, 0x0000002b, 0x000000c1, 0x00000063, 0x00000090, 0x0003003e, 0x000000bc, 0x000000c2, 0x0004003d, 0x00000006, 0x000000c4, 0x000000bc, 0x0007000c, 0x00000006, 0x000000c6, 0x00000001, 0x0000001a, 0x000000c4, 0x000000c5, 0x0003003e, 0x000000c3, 0x000000c6, 0x0004003d, 0x00000006, 0x000000c7, 0x000000c3, 0x00050085, 0x00000006, 0x000000c8, 0x000000a1, 0x000000c7, 0x00050081, 0x00000006, 0x000000c9, 0x0000009d, 0x000000c8, 0x0004003d, 0x00000006, 0x000000ca, 0x000000c3, 0x00050085, 0x00000006, 0x000000cb, 0x000000a2, 0x000000ca, 0x00050081, 0x00000006, 0x000000cc, 0x00000090, 0x000000cb, 0x00050088, 0x00000006, 0x000000cd, 0x000000c9, 0x000000cc, 0x0007000c, 0x00000006, 0x000000cf, 0x00000001, 0x0000001a, 0x000000cd, 0x000000ce, 0x000200fe, 0x000000cf, 0x00010038, 0x00050036, 0x00000006, 0x00000019, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x00000018, 0x000200f8, 0x0000001a, 0x0004003b, 0x00000007, 0x000000d2, 0x00000007, 0x0004003b, 0x00000007, 0x000000d8, 0x00000007, 0x0004003d, 0x00000006, 0x000000d3, 0x00000018, 0x0008000c, 0x00000006, 0x000000d4, 0x00000001, 0x0000002b, 0x000000d3, 0x00000063, 0x00000090, 0x0003003e, 0x000000d2, 0x000000d4, 0x0004003d, 0x00000006, 0x000000d5, 0x000000d2, 0x000500bc, 0x00000051, 0x000000d7, 0x000000d5, 0x000000d6, 0x000300f7, 0x000000da, 0x00000000, 0x000400fa, 0x000000d7, 0x000000d9, 0x000000e0, 0x000200f8, 0x000000d9, 0x0004003d, 0x00000006, 0x000000db, 0x000000d2, 0x0004003d, 0x00000006, 0x000000dc, 0x000000d2, 0x00050085, 0x00000006, 0x000000dd, 0x000000db, 0x000000dc, 0x00050088, 0x00000006, 0x000000df, 0x000000dd, 0x000000de, 0x0003003e, 0x000000d8, 0x000000df, 0x000200f9, 0x000000da, 0x000200f8, 0x000000e0, 0x0004003d, 0x00000006, 0x000000e1, 0x000000d2, 0x00050083, 0x00000006, 0x000000e3, 0x000000e1, 0x000000e2, 0x00050088, 0x00000006, 0x000000e5, 0x000000e3, 0x000000e4, 0x0006000c, 0x00000006, 0x000000e6, 0x00000001, 0x0000001b, 0x000000e5, 0x00050081, 0x00000006, 0x000000e8, 0x000000e6, 0x000000e7, 0x00050088, 0x00000006, 0x000000ea, 0x000000e8, 0x000000e9, 0x0003003e, 0x000000d8, 0x000000ea, 0x000200f9, 0x000000da, 0x000200f8, 0x000000da, 0x0004003d, 0x00000006, 0x000000eb, 0x000000d8, 0x000200fe, 0x000000eb, 0x00010038, 0x00050036, 0x00000006, 0x0000001c, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x0000001b, 0x000200f8, 0x0000001d, 0x0004003b, 0x00000007, 0x000000ee, 0x00000007, 0x0004003b, 0x00000007, 0x000000f4, 0x00000007, 0x0004003d, 0x00000006, 0x000000ef, 0x0000001b, 0x0008000c, 0x00000006, 0x000000f0, 0x00000001, 0x0000002b, 0x000000ef, 0x00000063, 0x00000090, 0x0003003e, 0x000000ee, 0x000000f0, 0x0004003d, 0x00000006, 0x000000f1, 0x000000ee, 0x000500bc, 0x00000051, 0x000000f3, 0x000000f1, 0x000000f2, 0x000300f7, 0x000000f6, 0x00000000, 0x000400fa, 0x000000f3, 0x000000f5, 0x000000fa, 0x000200f8, 0x000000f5, 0x0004003d, 0x00000006, 0x000000f7, 0x000000ee, 0x00050085, 0x00000006, 0x000000f8, 0x000000de, 0x000000f7, 0x0006000c, 0x00000006, 0x000000f9, 0x00000001, 0x0000001f, 0x000000f8, 0x0003003e, 0x000000f4, 0x000000f9, 0x000200f9, 0x000000f6, 0x000200f8, 0x000000fa, 0x0004003d, 0x00000006, 0x000000fb, 0x000000ee, 0x00050085, 0x00000006, 0x000000fc, 0x000000e9, 0x000000fb, 0x00050083, 0x00000006, 0x000000fd, 0x000000fc, 0x000000e7, 0x0006000c, 0x00000006, 0x000000fe, 0x00000001, 0x0000001c, 0x000000fd, 0x00050085, 0x00000006, 0x000000ff, 0x000000e4, 0x000000fe, 0x00050081, 0x00000006, 0x00000100, 0x000000ff, 0x000000e2, 0x0003003e, 0x000000f4, 0x00000100, 0x000200f9, 0x000000f6, 0x000200f8, 0x000000f6, 0x0004003d, 0x00000006, 0x00000101, 0x000000f4, 0x000200fe, 0x00000101, 0x00010038, 0x00050036, 0x0000001e, 0x00000026, 0x00000000, 0x00000022, 0x00030037, 0x0000001f, 0x00000023, 0x00030037, 0x00000021, 0x00000024, 0x00030037, 0x00000007, 0x00000025, 0x000200f8, 0x00000027, 0x0004003b, 0x00000007, 0x00000110, 0x00000007, 0x0004003b, 0x00000007, 0x00000115, 0x00000007, 0x0004003b, 0x00000007, 0x00000118, 0x00000007, 0x0004003b, 0x00000007, 0x0000011c, 0x00000007, 0x0004003b, 0x00000007, 0x0000011f, 0x00000007, 0x0004003b, 0x00000007, 0x00000123, 0x00000007, 0x0004003b, 0x0000001f, 0x0000012d, 0x00000007, 0x0004003b, 0x00000007, 0x0000012e, 0x00000007, 0x0004003b, 0x00000007, 0x00000132, 0x00000007, 0x0004003b, 0x00000007, 0x00000136, 0x00000007, 0x0004003b, 0x00000007, 0x0000013b, 0x00000007, 0x0004003b, 0x00000007, 0x00000156, 0x00000007, 0x0004003b, 0x00000007, 0x0000015a, 0x00000007, 0x0004003b, 0x00000007, 0x0000015e, 0x00000007, 0x0004003d, 0x00000020, 0x00000104, 0x00000024, 0x000500aa, 0x00000051, 0x00000106, 0x00000104, 0x00000105, 0x000300f7, 0x00000108, 0x00000000, 0x000400fa, 0x00000106, 0x00000107, 0x00000108, 0x000200f8, 0x00000107, 0x0004003d, 0x0000001e, 0x00000109, 0x00000023, 0x000200fe, 0x00000109, 0x000200f8, 0x00000108, 0x0004003d, 0x00000020, 0x0000010b, 0x00000024, 0x000500aa, 0x00000051, 0x0000010d, 0x0000010b, 0x0000010c, 0x000300f7, 0x0000010f, 0x00000000, 0x000400fa, 0x0000010d, 0x0000010e, 0x0000010f, 0x000200f8, 0x0000010e, 0x00050041, 0x00000007, 0x00000113, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000114, 0x00000113, 0x0003003e, 0x00000110, 0x00000114, 0x0004003d, 0x00000006, 0x00000116, 0x00000025, 0x0003003e, 0x00000115, 0x00000116, 0x00060039, 0x00000006, 0x00000117, 0x00000012, 0x00000110, 0x00000115, 0x00050041, 0x00000007, 0x0000011a, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x0000011b, 0x0000011a, 0x0003003e, 0x00000118, 0x0000011b, 0x0004003d, 0x00000006, 0x0000011d, 0x00000025, 0x0003003e, 0x0000011c, 0x0000011d, 0x00060039, 0x00000006, 0x0000011e, 0x00000012, 0x00000118, 0x0000011c, 0x00050041, 0x00000007, 0x00000121, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000122, 0x00000121, 0x0003003e, 0x0000011f, 0x00000122, 0x0004003d, 0x00000006, 0x00000124, 0x00000025, 0x0003003e, 0x00000123, 0x00000124, 0x00060039, 0x00000006, 0x00000125, 0x00000012, 0x0000011f, 0x00000123, 0x00060050, 0x0000001e, 0x00000126, 0x00000117, 0x0000011e, 0x00000125, 0x000200fe, 0x00000126, 0x000200f8, 0x0000010f, 0x0004003d, 0x00000020, 0x00000128, 0x00000024, 0x000500aa, 0x00000051, 0x0000012a, 0x00000128, 0x00000129, 0x000300f7, 0x0000012c, 0x00000000, 0x000400fa, 0x0000012a, 0x0000012b, 0x0000012c, 0x000200f8, 0x0000012b, 0x00050041, 0x00000007, 0x0000012f, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000130, 0x0000012f, 0x0003003e, 0x0000012e, 0x00000130, 0x00050039, 0x00000006, 0x00000131, 0x00000019, 0x0000012e, 0x00050041, 0x00000007, 0x00000133, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x00000134, 0x00000133, 0x0003003e, 0x00000132, 0x00000134, 0x00050039, 0x00000006, 0x00000135, 0x00000019, 0x00000132, 0x00050041, 0x00000007, 0x00000137, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000138, 0x00000137, 0x0003003e, 0x00000136, 0x00000138, 0x00050039, 0x00000006, 0x00000139, 0x00000019, 0x00000136, 0x00060050, 0x0000001e, 0x0000013a, 0x00000131, 0x00000135, 0x00000139, 0x0003003e, 0x0000012d, 0x0000013a, 0x00050041, 0x00000007, 0x0000013d, 0x0000012d, 0x00000112, 0x0004003d, 0x00000006, 0x0000013e, 0x0000013d, 0x00050085, 0x00000006, 0x0000013f, 0x0000013c, 0x0000013e, 0x00050041, 0x00000007, 0x00000141, 0x0000012d, 0x00000119, 0x0004003d, 0x00000006, 0x00000142, 0x00000141, 0x00050085, 0x00000006, 0x00000143, 0x00000140, 0x00000142, 0x00050081, 0x00000006, 0x00000144, 0x0000013f, 0x00000143, 0x00050041, 0x00000007, 0x00000146, 0x0000012d, 0x00000120, 0x0004003d, 0x00000006, 0x00000147, 0x00000146, 0x00050085, 0x00000006, 0x00000148, 0x00000145, 0x00000147, 0x00050081, 0x00000006, 0x00000149, 0x00000144, 0x00000148, 0x0007000c, 0x00000006, 0x0000014a, 0x00000001, 0x00000028, 0x00000149, 0x000000a6, 0x0003003e, 0x0000013b, 0x0000014a, 0x0004003d, 0x0000001e, 0x0000014b, 0x0000012d, 0x0004003d, 0x00000006, 0x0000014c, 0x0000013b, 0x0007000c, 0x00000006, 0x0000014e, 0x00000001, 0x0000001a, 0x0000014c, 0x0000014d, 0x0004003d, 0x00000006, 0x00000150, 0x00000025, 0x0007000c, 0x00000006, 0x00000151, 0x00000001, 0x00000028, 0x00000150, 0x000000b2, 0x00050088, 0x00000006, 0x00000152, 0x0000014f, 0x00000151, 0x00050085, 0x00000006, 0x00000153, 0x0000014e, 0x00000152, 0x0005008e, 0x0000001e, 0x00000154, 0x0000014b, 0x00000153, 0x000200fe, 0x00000154, 0x000200f8, 0x0000012c, 0x00050041, 0x00000007, 0x00000157, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000158, 0x00000157, 0x0003003e, 0x00000156, 0x00000158, 0x00050039, 0x00000006, 0x00000159, 0x0000000a, 0x00000156, 0x00050041, 0x00000007, 0x0000015b, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x0000015c, 0x0000015b, 0x0003003e, 0x0000015a, 0x0000015c, 0x00050039, 0x00000006, 0x0000015d, 0x0000000a, 0x0000015a, 0x00050041, 0x00000007, 0x0000015f, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000160, 0x0000015f, 0x0003003e, 0x0000015e, 0x00000160, 0x00050039, 0x00000006, 0x00000161, 0x0000000a, 0x0000015e, 0x00060050, 0x0000001e, 0x00000162, 0x00000159, 0x0000015d, 0x00000161, 0x000200fe, 0x00000162, 0x00010038, 0x00050036, 0x0000001e, 0x0000002b, 0x00000000, 0x00000022, 0x00030037, 0x0000001f, 0x00000028, 0x00030037, 0x00000021, 0x00000029, 0x00030037, 0x00000007, 0x0000002a, 0x000200f8, 0x0000002c, 0x0004003b, 0x00000007, 0x0000016f, 0x00000007, 0x0004003b, 0x00000007, 0x00000172, 0x00000007, 0x0004003b, 0x00000007, 0x00000175, 0x00000007, 0x0004003b, 0x00000007, 0x00000178, 0x00000007, 0x0004003b, 0x00000007, 0x0000017b, 0x00000007, 0x0004003b, 0x00000007, 0x0000017e, 0x00000007, 0x0004003b, 0x00000007, 0x00000187, 0x00000007, 0x0004003b, 0x0000001f, 0x0000018b, 0x00000007, 0x0004003b, 0x00000007, 0x00000191, 0x00000007, 0x0004003b, 0x00000007, 0x000001a3, 0x00000007, 0x0004003b, 0x00000007, 0x000001ab, 0x00000007, 0x0004003b, 0x00000007, 0x000001b1, 0x00000007, 0x0004003b, 0x00000007, 0x000001b7, 0x00000007, 0x0004003b, 0x00000007, 0x000001bb, 0x00000007, 0x0004003b, 0x00000007, 0x000001bf, 0x00000007, 0x0004003b, 0x00000007, 0x000001c3, 0x00000007, 0x0004003d, 0x00000020, 0x00000165, 0x00000029, 0x000500aa, 0x00000051, 0x00000166, 0x00000165, 0x00000105, 0x000300f7, 0x00000168, 0x00000000, 0x000400fa, 0x00000166, 0x00000167, 0x00000168, 0x000200f8, 0x00000167, 0x0004003d, 0x0000001e, 0x00000169, 0x00000028, 0x000200fe, 0x00000169, 0x000200f8, 0x00000168, 0x0004003d, 0x00000020, 0x0000016b, 0x00000029, 0x000500aa, 0x00000051, 0x0000016c, 0x0000016b, 0x0000010c, 0x000300f7, 0x0000016e, 0x00000000, 0x000400fa, 0x0000016c, 0x0000016d, 0x0000016e, 0x000200f8, 0x0000016d, 0x00050041, 0x00000007, 0x00000170, 0x00000028, 0x00000112, 0x0004003d, 0x00000006, 0x00000171, 0x00000170, 0x0003003e, 0x0000016f, 0x00000171, 0x0004003d, 0x00000006, 0x00000173, 0x0000002a, 0x0003003e, 0x00000172, 0x00000173, 0x00060039, 0x00000006, 0x00000174, 0x00000016, 0x0000016f, 0x00000172, 0x00050041, 0x00000007, 0x00000176, 0x00000028, 0x00000119, 0x0004003d, 0x00000006, 0x00000177, 0x00000176, 0x0003003e, 0x00000175, 0x00000177, 0x0004003d, 0x00000006, 0x00000179, 0x0000002a, 0x0003003e, 0x00000178, 0x00000179, 0x00060039, 0x00000006, 0x0000017a, 0x00000016, 0x00000175, 0x00000178, 0x00050041, 0x00000007, 0x0000017c, 0x00000028, 0x00000120, 0x0004003d, 0x00000006, 0x0000017d, 0x0000017c, 0x0003003e, 0x0000017b, 0x0000017d, 0x0004003d, 0x00000006, 0x0000017f, 0x0000002a, 0x0003003e, 0x0000017e, 0x0000017f, 0x00060039, 0x00000006, 0x00000180, 0x00000016, 0x0000017b, 0x0000017e, 0x00060050, 0x0000001e, 0x00000181, 0x00000174, 0x0000017a, 0x00000180, 0x000200fe, 0x00000181, 0x000200f8, 0x0000016e, 0x0004003d, 0x00000020, 0x00000183, 0x00000029, 0x000500aa, 0x00000051, 0x00000184, 0x00000183, 0x00000129, 0x000300f7, 0x00000186, 0x00000000, 0x000400fa, 0x00000184, 0x00000185, 0x00000186, 0x000200f8, 0x00000185, 0x0004003d, 0x00000006, 0x00000188, 0x0000002a, 0x0007000c, 0x00000006, 0x00000189, 0x00000001, 0x00000028, 0x00000188, 0x000000b2, 0x00050088, 0x00000006, 0x0000018a, 0x00000189, 0x0000014f, 0x0003003e, 0x00000187, 0x0000018a, 0x0004003d, 0x0000001e, 0x0000018c, 0x00000028, 0x0004003d, 0x00000006, 0x0000018d, 0x00000187, 0x0005008e, 0x0000001e, 0x0000018e, 0x0000018c, 0x0000018d, 0x0007000c, 0x0000001e, 0x00000190, 0x00000001, 0x00000028, 0x0000018e, 0x0000018f, 0x0003003e, 0x0000018b, 0x00000190, 0x00050041, 0x00000007, 0x00000192, 0x0000018b, 0x00000112, 0x0004003d, 0x00000006, 0x00000193, 0x00000192, 0x00050085, 0x00000006, 0x00000194, 0x0000013c, 0x00000193, 0x00050041, 0x00000007, 0x00000195, 0x0000018b, 0x00000119, 0x0004003d, 0x00000006, 0x00000196, 0x00000195, 0x00050085, 0x00000006, 0x00000197, 0x00000140, 0x00000196, 0x00050081, 0x00000006, 0x00000198, 0x00000194, 0x00000197, 0x00050041, 0x00000007, 0x00000199, 0x0000018b, 0x00000120, 0x0004003d, 0x00000006, 0x0000019a, 0x00000199, 0x00050085, 0x00000006, 0x0000019b, 0x00000145, 0x0000019a, 0x00050081, 0x00000006, 0x0000019c, 0x00000198, 0x0000019b, 0x0003003e, 0x00000191, 0x0000019c, 0x0004003d, 0x00000006, 0x0000019d, 0x00000191, 0x000500bc, 0x00000051, 0x0000019f, 0x0000019d, 0x0000019e, 0x000300f7, 0x000001a1, 0x00000000, 0x000400fa, 0x0000019f, 0x000001a0, 0x000001a1, 0x000200f8, 0x000001a0, 0x000200fe, 0x0000018f, 0x000200f8, 0x000001a1, 0x0004003d, 0x00000006, 0x000001a4, 0x00000191, 0x0007000c, 0x00000006, 0x000001a6, 0x00000001, 0x0000001a, 0x000001a4, 0x000001a5, 0x0003003e, 0x000001a3, 0x000001a6, 0x00050041, 0x00000007, 0x000001a7, 0x0000018b, 0x00000112, 0x0004003d, 0x00000006, 0x000001a8, 0x000001a7, 0x0004003d, 0x00000006, 0x000001a9, 0x000001a3, 0x00050085, 0x00000006, 0x000001aa, 0x000001a8, 0x000001a9, 0x0003003e, 0x000001ab, 0x000001aa, 0x00050039, 0x00000006, 0x000001ac, 0x0000001c, 0x000001ab, 0x00050041, 0x00000007, 0x000001ad, 0x0000018b, 0x00000119, 0x0004003d, 0x00000006, 0x000001ae, 0x000001ad, 0x0004003d, 0x00000006, 0x000001af, 0x000001a3, 0x00050085, 0x00000006, 0x000001b0, 0x000001ae, 0x000001af, 0x0003003e, 0x000001b1, 0x000001b0, 0x00050039, 0x00000006, 0x000001b2, 0x0000001c, 0x000001b1, 0x00050041, 0x00000007, 0x000001b3, 0x0000018b, 0x00000120, 0x0004003d, 0x00000006, 0x000001b4, 0x000001b3, 0x0004003d, 0x00000006, 0x000001b5, 0x000001a3, 0x00050085, 0x00000006, 0x000001b6, 0x000001b4, 0x000001b5, 0x0003003e, 0x000001b7, 0x000001b6, 0x00050039, 0x00000006, 0x000001b8, 0x0000001c, 0x000001b7, 0x00060050, 0x0000001e, 0x000001b9, 0x000001ac, 0x000001b2, 0x000001b8, 0x000200fe, 0x000001b9, 0x000200f8, 0x00000186, 0x00050041, 0x00000007, 0x000001bc, 0x00000028, 0x00000112, 0x0004003d, 0x00000006, 0x000001bd, 0x000001bc, 0x0003003e, 0x000001bb, 0x000001bd, 0x00050039, 0x00000006, 0x000001be, 0x0000000d, 0x000001bb, 0x00050041, 0x00000007, 0x000001c0, 0x00000028, 0x00000119, 0x0004003d, 0x00000006, 0x000001c1, 0x000001c0, 0x0003003e, 0x000001bf, 0x000001c1, 0x00050039, 0x00000006, 0x000001c2, 0x0000000d, 0x000001bf, 0x00050041, 0x00000007, 0x000001c4, 0x00000028, 0x00000120, 0x0004003d, 0x00000006, 0x000001c5, 0x000001c4, 0x0003003e, 0x000001c3, 0x000001c5, 0x00050039, 0x00000006, 0x000001c6, 0x0000000d, 0x000001c3, 0x00060050, 0x0000001e, 0x000001c7, 0x000001be, 0x000001c2, 0x000001c6, 0x000200fe, 0x000001c7, 0x00010038, 0x00050036, 0x0000001e, 0x0000002f, 0x00000000, 0x0000002d, 0x00030037, 0x0000001f, 0x0000002e, 0x000200f8, 0x00000030, 0x0004003b, 0x0000001f, 0x000001ca, 0x00000007, 0x0004003b, 0x00000007, 0x000001cd, 0x00000007, 0x0004003b, 0x00000007, 0x000001dd, 0x00000007, 0x0004003d, 0x0000001e, 0x000001cb, 0x0000002e, 0x0007000c, 0x0000001e, 0x000001cc, 0x00000001, 0x00000028, 0x000001cb, 0x0000018f, 0x0003003e, 0x000001ca, 0x000001cc, 0x00050041, 0x00000007, 0x000001ce, 0x000001ca, 0x00000112, 0x0004003d, 0x00000006, 0x000001cf, 0x000001ce, 0x00050041, 0x00000007, 0x000001d0, 0x000001ca, 0x00000119, 0x0004003d, 0x00000006, 0x000001d1, 0x000001d0, 0x00050041, 0x00000007, 0x000001d2, 0x000001ca, 0x00000120, 0x0004003d, 0x00000006, 0x000001d3, 0x000001d2, 0x0007000c, 0x00000006, 0x000001d4, 0x00000001, 0x00000028, 0x000001d1, 0x000001d3, 0x0007000c, 0x00000006, 0x000001d5, 0x00000001, 0x00000028, 0x000001cf, 0x000001d4, 0x0003003e, 0x000001cd, 0x000001d5, 0x0004003d, 0x00000006, 0x000001d6, 0x000001cd, 0x000500bc, 0x00000051, 0x000001d8, 0x000001d6, 0x000001d7, 0x000300f7, 0x000001da, 0x00000000, 0x000400fa, 0x000001d8, 0x000001d9, 0x000001da, 0x000200f8, 0x000001d9, 0x0004003d, 0x0000001e, 0x000001db, 0x000001ca, 0x000200fe, 0x000001db, 0x000200f8, 0x000001da, 0x0004003d, 0x00000006, 0x000001df, 0x000001cd, 0x00050083, 0x00000006, 0x000001e0, 0x000001df, 0x000001d7, 0x0004003d, 0x00000006, 0x000001e1, 0x000001cd, 0x00050083, 0x00000006, 0x000001e2, 0x000001e1, 0x000000d6, 0x00050088, 0x00000006, 0x000001e3, 0x000001e0, 0x000001e2, 0x00050085, 0x00000006, 0x000001e4, 0x000001de, 0x000001e3, 0x00050081, 0x00000006, 0x000001e5, 0x000001d7, 0x000001e4, 0x0003003e, 0x000001dd, 0x000001e5, 0x0004003d, 0x0000001e, 0x000001e6, 0x000001ca, 0x0004003d, 0x00000006, 0x000001e7, 0x000001dd, 0x0004003d, 0x00000006, 0x000001e8, 0x000001cd, 0x00050088, 0x00000006, 0x000001e9, 0x000001e7, 0x000001e8, 0x0005008e, 0x0000001e, 0x000001ea, 0x000001e6, 0x000001e9, 0x000200fe, 0x000001ea, 0x00010038, 0x00050036, 0x0000001e, 0x00000035, 0x00000000, 0x00000031, 0x00030037, 0x0000001f, 0x00000032, 0x00030037, 0x00000021, 0x00000033, 0x00030037, 0x00000021, 0x00000034, 0x000200f8, 0x00000036, 0x0004003b, 0x00000021, 0x000001ed, 0x00000007, 0x0004003b, 0x00000021, 0x000001f3, 0x00000007, 0x0004003b, 0x0000001f, 0x000001ff, 0x00000007, 0x0004003d, 0x00000020, 0x000001ee, 0x00000033, 0x000500aa, 0x00000051, 0x000001ef, 0x000001ee, 0x00000105, 0x0004003d, 0x00000020, 0x000001f1, 0x00000033, 0x000600a9, 0x00000020, 0x000001f2, 0x000001ef, 0x000001f0, 0x000001f1, 0x0003003e, 0x000001ed, 0x000001f2, 0x0004003d, 0x00000020, 0x000001f4, 0x00000034, 0x000500aa, 0x00000051, 0x000001f5, 0x000001f4, 0x00000105, 0x0004003d, 0x00000020, 0x000001f6, 0x00000034, 0x000600a9, 0x00000020, 0x000001f7, 0x000001f5, 0x000001f0, 0x000001f6, 0x0003003e, 0x000001f3, 0x000001f7, 0x0004003d, 0x00000020, 0x000001f8, 0x000001ed, 0x0004003d, 0x00000020, 0x000001f9, 0x000001f3, 0x000500aa, 0x00000051, 0x000001fa, 0x000001f8, 0x000001f9, 0x000300f7, 0x000001fc, 0x00000000, 0x000400fa, 0x000001fa, 0x000001fb, 0x000001fc, 0x000200f8, 0x000001fb, 0x0004003d, 0x0000001e, 0x000001fd, 0x00000032, 0x000200fe, 0x000001fd, 0x000200f8, 0x000001fc, 0x0004003d, 0x0000001e, 0x00000200, 0x00000032, 0x0003003e, 0x000001ff, 0x00000200, 0x0004003d, 0x00000020, 0x00000201, 0x000001ed, 0x000500aa, 0x00000051, 0x00000202, 0x00000201, 0x0000010c, 0x000300f7, 0x00000204, 0x00000000, 0x000400fa, 0x00000202, 0x00000203, 0x00000226, 0x000200f8, 0x00000203, 0x00050041, 0x00000007, 0x00000206, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000207, 0x00000206, 0x00050085, 0x00000006, 0x00000208, 0x00000205, 0x00000207, 0x00050041, 0x00000007, 0x0000020a, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000020b, 0x0000020a, 0x00050085, 0x00000006, 0x0000020c, 0x00000209, 0x0000020b, 0x00050083, 0x00000006, 0x0000020d, 0x00000208, 0x0000020c, 0x00050041, 0x00000007, 0x0000020f, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000210, 0x0000020f, 0x00050085, 0x00000006, 0x00000211, 0x0000020e, 0x00000210, 0x00050041, 0x00000007, 0x00000213, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x00000214, 0x00000213, 0x00050085, 0x00000006, 0x00000215, 0x00000212, 0x00000214, 0x00050081, 0x00000006, 0x00000216, 0x00000211, 0x00000215, 0x00050041, 0x00000007, 0x00000218, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000219, 0x00000218, 0x00050085, 0x00000006, 0x0000021a, 0x00000217, 0x00000219, 0x00050041, 0x00000007, 0x0000021c, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000021d, 0x0000021c, 0x00050085, 0x00000006, 0x0000021e, 0x0000021b, 0x0000021d, 0x00050083, 0x00000006, 0x0000021f, 0x0000021a, 0x0000021e, 0x00050041, 0x00000007, 0x00000221, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000222, 0x00000221, 0x00050085, 0x00000006, 0x00000223, 0x00000220, 0x00000222, 0x00050081, 0x00000006, 0x00000224, 0x0000021f, 0x00000223, 0x00060050, 0x0000001e, 0x00000225, 0x0000020d, 0x00000216, 0x00000224, 0x0003003e, 0x000001ff, 0x00000225, 0x000200f9, 0x00000204, 0x000200f8, 0x00000226, 0x0004003d, 0x00000020, 0x00000227, 0x000001ed, 0x000500aa, 0x00000051, 0x00000228, 0x00000227, 0x00000129, 0x000300f7, 0x0000022a, 0x00000000, 0x000400fa, 0x00000228, 0x00000229, 0x0000022a, 0x000200f8, 0x00000229, 0x00050041, 0x00000007, 0x0000022c, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x0000022d, 0x0000022c, 0x00050085, 0x00000006, 0x0000022e, 0x0000022b, 0x0000022d, 0x00050041, 0x00000007, 0x00000230, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x00000231, 0x00000230, 0x00050085, 0x00000006, 0x00000232, 0x0000022f, 0x00000231, 0x00050083, 0x00000006, 0x00000233, 0x0000022e, 0x00000232, 0x00050041, 0x00000007, 0x00000235, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000236, 0x00000235, 0x00050085, 0x00000006, 0x00000237, 0x00000234, 0x00000236, 0x00050083, 0x00000006, 0x00000238, 0x00000233, 0x00000237, 0x00050041, 0x00000007, 0x0000023a, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x0000023b, 0x0000023a, 0x00050085, 0x00000006, 0x0000023c, 0x00000239, 0x0000023b, 0x00050041, 0x00000007, 0x0000023e, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000023f, 0x0000023e, 0x00050085, 0x00000006, 0x00000240, 0x0000023d, 0x0000023f, 0x00050081, 0x00000006, 0x00000241, 0x0000023c, 0x00000240, 0x00050041, 0x00000007, 0x00000243, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000244, 0x00000243, 0x00050085, 0x00000006, 0x00000245, 0x00000242, 0x00000244, 0x00050083, 0x00000006, 0x00000246, 0x00000241, 0x00000245, 0x00050041, 0x00000007, 0x00000248, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000249, 0x00000248, 0x00050085, 0x00000006, 0x0000024a, 0x00000247, 0x00000249, 0x00050041, 0x00000007, 0x0000024c, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000024d, 0x0000024c, 0x00050085, 0x00000006, 0x0000024e, 0x0000024b, 0x0000024d, 0x00050083, 0x00000006, 0x0000024f, 0x0000024a, 0x0000024e, 0x00050041, 0x00000007, 0x00000251, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000252, 0x00000251, 0x00050085, 0x00000006, 0x00000253, 0x00000250, 0x00000252, 0x00050081, 0x00000006, 0x00000254, 0x0000024f, 0x00000253, 0x00060050, 0x0000001e, 0x00000255, 0x00000238, 0x00000246, 0x00000254, 0x0003003e, 0x000001ff, 0x00000255, 0x000200f9, 0x0000022a, 0x000200f8, 0x0000022a, 0x000200f9, 0x00000204, 0x000200f8, 0x00000204, 0x0004003d, 0x00000020, 0x00000256, 0x000001f3, 0x000500aa, 0x00000051, 0x00000257, 0x00000256, 0x0000010c, 0x000300f7, 0x00000259, 0x00000000, 0x000400fa, 0x00000257, 0x00000258, 0x00000259, 0x000200f8, 0x00000258, 0x00050041, 0x00000007, 0x0000025b, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000025c, 0x0000025b, 0x00050085, 0x00000006, 0x0000025d, 0x0000025a, 0x0000025c, 0x00050041, 0x00000007, 0x0000025f, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000260, 0x0000025f, 0x00050085, 0x00000006, 0x00000261, 0x0000025e, 0x00000260, 0x00050081, 0x00000006, 0x00000262, 0x0000025d, 0x00000261, 0x00050041, 0x00000007, 0x00000264, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000265, 0x00000264, 0x00050085, 0x00000006, 0x00000266, 0x00000263, 0x00000265, 0x00050041, 0x00000007, 0x00000268, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000269, 0x00000268, 0x00050085, 0x00000006, 0x0000026a, 0x00000267, 0x00000269, 0x00050081, 0x00000006, 0x0000026b, 0x00000266, 0x0000026a, 0x00050041, 0x00000007, 0x0000026d, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000026e, 0x0000026d, 0x00050085, 0x00000006, 0x0000026f, 0x0000026c, 0x0000026e, 0x00050041, 0x00000007, 0x00000271, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000272, 0x00000271, 0x00050085, 0x00000006, 0x00000273, 0x00000270, 0x00000272, 0x00050081, 0x00000006, 0x00000274, 0x0000026f, 0x00000273, 0x00050041, 0x00000007, 0x00000276, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x00000277, 0x00000276, 0x00050085, 0x00000006, 0x00000278, 0x00000275, 0x00000277, 0x00050081, 0x00000006, 0x00000279, 0x00000274, 0x00000278, 0x00060050, 0x0000001e, 0x0000027a, 0x00000262, 0x0000026b, 0x00000279, 0x000200fe, 0x0000027a, 0x000200f8, 0x00000259, 0x0004003d, 0x00000020, 0x0000027c, 0x000001f3, 0x000500aa, 0x00000051, 0x0000027d, 0x0000027c, 0x00000129, 0x000300f7, 0x0000027f, 0x00000000, 0x000400fa, 0x0000027d, 0x0000027e, 0x0000027f, 0x000200f8, 0x0000027e, 0x00050041, 0x00000007, 0x00000281, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000282, 0x00000281, 0x00050085, 0x00000006, 0x00000283, 0x00000280, 0x00000282, 0x00050041, 0x00000007, 0x00000285, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000286, 0x00000285, 0x00050085, 0x00000006, 0x00000287, 0x00000284, 0x00000286, 0x00050081, 0x00000006, 0x00000288, 0x00000283, 0x00000287, 0x00050041, 0x00000007, 0x0000028a, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x0000028b, 0x0000028a, 0x00050085, 0x00000006, 0x0000028c, 0x00000289, 0x0000028b, 0x00050081, 0x00000006, 0x0000028d, 0x00000288, 0x0000028c, 0x00050041, 0x00000007, 0x0000028f, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000290, 0x0000028f, 0x00050085, 0x00000006, 0x00000291, 0x0000028e, 0x00000290, 0x00050041, 0x00000007, 0x00000293, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000294, 0x00000293, 0x00050085, 0x00000006, 0x00000295, 0x00000292, 0x00000294, 0x00050081, 0x00000006, 0x00000296, 0x00000291, 0x00000295, 0x00050041, 0x00000007, 0x00000298, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x00000299, 0x00000298, 0x00050085, 0x00000006, 0x0000029a, 0x00000297, 0x00000299, 0x00050081, 0x00000006, 0x0000029b, 0x00000296, 0x0000029a, 0x00050041, 0x00000007, 0x0000029d, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000029e, 0x0000029d, 0x00050085, 0x00000006, 0x0000029f, 0x0000029c, 0x0000029e, 0x00050041, 0x00000007, 0x000002a1, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x000002a2, 0x000002a1, 0x00050085, 0x00000006, 0x000002a3, 0x000002a0, 0x000002a2, 0x00050081, 0x00000006, 0x000002a4, 0x0000029f, 0x000002a3, 0x00050041, 0x00000007, 0x000002a6, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x000002a7, 0x000002a6, 0x00050085, 0x00000006, 0x000002a8, 0x000002a5, 0x000002a7, 0x00050081, 0x00000006, 0x000002a9, 0x000002a4, 0x000002a8, 0x00060050, 0x0000001e, 0x000002aa, 0x0000028d, 0x0000029b, 0x000002a9, 0x000200fe, 0x000002aa, 0x000200f8, 0x0000027f, 0x0004003d, 0x0000001e, 0x000002ac, 0x000001ff, 0x000200fe, 0x000002ac, 0x00010038, 0x00050036, 0x0000001e, 0x0000003f, 0x00000000, 0x00000037, 0x00030037, 0x0000001f, 0x00000038, 0x00030037, 0x00000021, 0x00000039, 0x00030037, 0x00000021, 0x0000003a, 0x00030037, 0x00000021, 0x0000003b, 0x00030037, 0x00000021, 0x0000003c, 0x00030037, 0x00000007, 0x0000003d, 0x00030037, 0x00000007, 0x0000003e, 0x000200f8, 0x00000040, 0x0004003b, 0x0000001f, 0x000002e6, 0x00000007, 0x0004003b, 0x0000001f, 0x000002ec, 0x00000007, 0x0004003b, 0x0000001f, 0x000002f5, 0x00000007, 0x0004003b, 0x0000001f, 0x000002f6, 0x00000007, 0x0004003b, 0x00000021, 0x000002f8, 0x00000007, 0x0004003b, 0x00000007, 0x000002fa, 0x00000007, 0x0004003b, 0x0000001f, 0x000002fd, 0x00000007, 0x0004003b, 0x0000001f, 0x000002fe, 0x00000007, 0x0004003b, 0x00000021, 0x00000300, 0x00000007, 0x0004003b, 0x00000021, 0x00000302, 0x00000007, 0x0004003b, 0x0000001f, 0x00000324, 0x00000007, 0x0004003b, 0x0000001f, 0x00000332, 0x00000007, 0x0004003b, 0x00000021, 0x00000334, 0x00000007, 0x0004003b, 0x00000007, 0x00000336, 0x00000007, 0x0004003d, 0x00000020, 0x000002af, 0x00000039, 0x000500b3, 0x00000051, 0x000002b0, 0x000002af, 0x00000105, 0x0004003d, 0x00000020, 0x000002b1, 0x0000003b, 0x000500b3, 0x00000051, 0x000002b2, 0x000002b1, 0x00000105, 0x000500a7, 0x00000051, 0x000002b3, 0x000002b0, 0x000002b2, 0x0004003d, 0x00000020, 0x000002b4, 0x0000003a, 0x000500aa, 0x00000051, 0x000002b5, 0x000002b4, 0x000001f0, 0x000500a7, 0x00000051, 0x000002b6, 0x000002b3, 0x000002b5, 0x0004003d, 0x00000020, 0x000002b7, 0x0000003c, 0x000500aa, 0x00000051, 0x000002b8, 0x000002b7, 0x000001f0, 0x000500a7, 0x00000051, 0x000002b9, 0x000002b6, 0x000002b8, 0x0004003d, 0x00000006, 0x000002ba, 0x0000003e, 0x000500bc, 0x00000051, 0x000002bc, 0x000002ba, 0x000002bb, 0x000500a7, 0x00000051, 0x000002bd, 0x000002b9, 0x000002bc, 0x000300f7, 0x000002bf, 0x00000000, 0x000400fa, 0x000002bd, 0x000002be, 0x000002bf, 0x000200f8, 0x000002be, 0x00050041, 0x00000007, 0x000002c0, 0x00000038, 0x00000112, 0x0004003d, 0x00000006, 0x000002c1, 0x000002c0, 0x000500be, 0x00000051, 0x000002c2, 0x000002c1, 0x00000063, 0x000200f9, 0x000002bf, 0x000200f8, 0x000002bf, 0x000700f5, 0x00000051, 0x000002c3, 0x000002bd, 0x00000040, 0x000002c2, 0x000002be, 0x000300f7, 0x000002c5, 0x00000000, 0x000400fa, 0x000002c3, 0x000002c4, 0x000002c5, 0x000200f8, 0x000002c4, 0x00050041, 0x00000007, 0x000002c6, 0x00000038, 0x00000112, 0x0004003d, 0x00000006, 0x000002c7, 0x000002c6, 0x000500bc, 0x00000051, 0x000002c8, 0x000002c7, 0x00000090, 0x000200f9, 0x000002c5, 0x000200f8, 0x000002c5, 0x000700f5, 0x00000051, 0x000002c9, 0x000002c3, 0x000002bf, 0x000002c8, 0x000002c4, 0x000300f7, 0x000002cb, 0x00000000, 0x000400fa, 0x000002c9, 0x000002ca, 0x000002cb, 0x000200f8, 0x000002ca, 0x00050041, 0x00000007, 0x000002cc, 0x00000038, 0x00000119, 0x0004003d, 0x00000006, 0x000002cd, 0x000002cc, 0x000500be, 0x00000051, 0x000002ce, 0x000002cd, 0x00000063, 0x000200f9, 0x000002cb, 0x000200f8, 0x000002cb, 0x000700f5, 0x00000051, 0x000002cf, 0x000002c9, 0x000002c5, 0x000002ce, 0x000002ca, 0x000300f7, 0x000002d1, 0x00000000, 0x000400fa, 0x000002cf, 0x000002d0, 0x000002d1, 0x000200f8, 0x000002d0, 0x00050041, 0x00000007, 0x000002d2, 0x00000038, 0x00000119, 0x0004003d, 0x00000006, 0x000002d3, 0x000002d2, 0x000500bc, 0x00000051, 0x000002d4, 0x000002d3, 0x00000090, 0x000200f9, 0x000002d1, 0x000200f8, 0x000002d1, 0x000700f5, 0x00000051, 0x000002d5, 0x000002cf, 0x000002cb, 0x000002d4, 0x000002d0, 0x000300f7, 0x000002d7, 0x00000000, 0x000400fa, 0x000002d5, 0x000002d6, 0x000002d7, 0x000200f8, 0x000002d6, 0x00050041, 0x00000007, 0x000002d8, 0x00000038, 0x00000120, 0x0004003d, 0x00000006, 0x000002d9, 0x000002d8, 0x000500be, 0x00000051, 0x000002da, 0x000002d9, 0x00000063, 0x000200f9, 0x000002d7, 0x000200f8, 0x000002d7, 0x000700f5, 0x00000051, 0x000002db, 0x000002d5, 0x000002d1, 0x000002da, 0x000002d6, 0x000300f7, 0x000002dd, 0x00000000, 0x000400fa, 0x000002db, 0x000002dc, 0x000002dd, 0x000200f8, 0x000002dc, 0x00050041, 0x00000007, 0x000002de, 0x00000038, 0x00000120, 0x0004003d, 0x00000006, 0x000002df, 0x000002de, 0x000500bc, 0x00000051, 0x000002e0, 0x000002df, 0x00000090, 0x000200f9, 0x000002dd, 0x000200f8, 0x000002dd, 0x000700f5, 0x00000051, 0x000002e1, 0x000002db, 0x000002d7, 0x000002e0, 0x000002dc, 0x000300f7, 0x000002e3, 0x00000000, 0x000400fa, 0x000002e1, 0x000002e2, 0x000002e3, 0x000200f8, 0x000002e2, 0x0004003d, 0x0000001e, 0x000002e4, 0x00000038, 0x000200fe, 0x000002e4, 0x000200f8, 0x000002e3, 0x0004003d, 0x00000020, 0x000002e7, 0x0000003a, 0x000500aa, 0x00000051, 0x000002e8, 0x000002e7, 0x0000010c, 0x0004003d, 0x00000020, 0x000002e9, 0x0000003a, 0x000500aa, 0x00000051, 0x000002ea, 0x000002e9, 0x00000129, 0x000500a6, 0x00000051, 0x000002eb, 0x000002e8, 0x000002ea, 0x000300f7, 0x000002ee, 0x00000000, 0x000400fa, 0x000002eb, 0x000002ed, 0x000002f2, 0x000200f8, 0x000002ed, 0x0004003d, 0x0000001e, 0x000002ef, 0x00000038, 0x0008000c, 0x0000001e, 0x000002f1, 0x00000001, 0x0000002b, 0x000002ef, 0x0000018f, 0x000002f0, 0x0003003e, 0x000002ec, 0x000002f1, 0x000200f9, 0x000002ee, 0x000200f8, 0x000002f2, 0x0004003d, 0x0000001e, 0x000002f3, 0x00000038, 0x0003003e, 0x000002ec, 0x000002f3, 0x000200f9, 0x000002ee, 0x000200f8, 0x000002ee, 0x0004003d, 0x0000001e, 0x000002f4, 0x000002ec, 0x0003003e, 0x000002e6, 0x000002f4, 0x0004003d, 0x0000001e, 0x000002f7, 0x000002e6, 0x0003003e, 0x000002f6, 0x000002f7, 0x0004003d, 0x00000020, 0x000002f9, 0x0000003a, 0x0003003e, 0x000002f8, 0x000002f9, 0x0004003d, 0x00000006, 0x000002fb, 0x0000003d, 0x0003003e, 0x000002fa, 0x000002fb, 0x00070039, 0x0000001e, 0x000002fc, 0x00000026, 0x000002f6, 0x000002f8, 0x000002fa, 0x0003003e, 0x000002f5, 0x000002fc, 0x0004003d, 0x0000001e, 0x000002ff, 0x000002f5, 0x0003003e, 0x000002fe, 0x000002ff, 0x0004003d, 0x00000020, 0x00000301, 0x00000039, 0x0003003e, 0x00000300, 0x00000301, 0x0004003d, 0x00000020, 0x00000303, 0x0000003b, 0x0003003e, 0x00000302, 0x00000303, 0x00070039, 0x0000001e, 0x00000304, 0x00000035, 0x000002fe, 0x00000300, 0x00000302, 0x0003003e, 0x000002fd, 0x00000304, 0x0004003d, 0x00000006, 0x00000305, 0x0000003e, 0x000500bc, 0x00000051, 0x00000306, 0x00000305, 0x000002bb, 0x000300f7, 0x00000308, 0x00000000, 0x000400fa, 0x00000306, 0x00000307, 0x00000308, 0x000200f8, 0x00000307, 0x0004003d, 0x00000020, 0x00000309, 0x0000003a, 0x000500aa, 0x00000051, 0x0000030a, 0x00000309, 0x0000010c, 0x0004003d, 0x00000020, 0x0000030b, 0x0000003a, 0x000500aa, 0x00000051, 0x0000030c, 0x0000030b, 0x00000129, 0x000500a6, 0x00000051, 0x0000030d, 0x0000030a, 0x0000030c, 0x000400a8, 0x00000051, 0x0000030e, 0x0000030d, 0x000300f7, 0x00000310, 0x00000000, 0x000400fa, 0x0000030e, 0x0000030f, 0x00000310, 0x000200f8, 0x0000030f, 0x0004003d, 0x00000020, 0x00000311, 0x0000003a, 0x000500aa, 0x00000051, 0x00000312, 0x00000311, 0x00000105, 0x000300f7, 0x00000314, 0x00000000, 0x000400fa, 0x00000312, 0x00000313, 0x00000314, 0x000200f8, 0x00000313, 0x00050041, 0x00000007, 0x00000315, 0x000002fd, 0x00000112, 0x0004003d, 0x00000006, 0x00000316, 0x00000315, 0x00050041, 0x00000007, 0x00000317, 0x000002fd, 0x00000119, 0x0004003d, 0x00000006, 0x00000318, 0x00000317, 0x00050041, 0x00000007, 0x00000319, 0x000002fd, 0x00000120, 0x0004003d, 0x00000006, 0x0000031a, 0x00000319, 0x0007000c, 0x00000006, 0x0000031b, 0x00000001, 0x00000028, 0x00000318, 0x0000031a, 0x0007000c, 0x00000006, 0x0000031c, 0x00000001, 0x00000028, 0x00000316, 0x0000031b, 0x000500ba, 0x00000051, 0x0000031e, 0x0000031c, 0x0000031d, 0x000200f9, 0x00000314, 0x000200f8, 0x00000314, 0x000700f5, 0x00000051, 0x0000031f, 0x00000312, 0x0000030f, 0x0000031e, 0x00000313, 0x000200f9, 0x00000310, 0x000200f8, 0x00000310, 0x000700f5, 0x00000051, 0x00000320, 0x0000030d, 0x00000307, 0x0000031f, 0x00000314, 0x000200f9, 0x00000308, 0x000200f8, 0x00000308, 0x000700f5, 0x00000051, 0x00000321, 0x00000306, 0x000002ee, 0x00000320, 0x00000310, 0x000300f7, 0x00000323, 0x00000000, 0x000400fa, 0x00000321, 0x00000322, 0x00000323, 0x000200f8, 0x00000322, 0x0004003d, 0x0000001e, 0x00000325, 0x000002fd, 0x0003003e, 0x00000324, 0x00000325, 0x00050039, 0x0000001e, 0x00000326, 0x0000002f, 0x00000324, 0x0003003e, 0x000002fd, 0x00000326, 0x000200f9, 0x00000323, 0x000200f8, 0x00000323, 0x0004003d, 0x0000001e, 0x00000327, 0x000002fd, 0x0004003d, 0x00000006, 0x00000328, 0x0000003e, 0x0007000c, 0x00000006, 0x00000329, 0x00000001, 0x00000028, 0x00000328, 0x00000090, 0x00060050, 0x0000001e, 0x0000032a, 0x00000329, 0x00000329, 0x00000329, 0x0008000c, 0x0000001e, 0x0000032b, 0x00000001, 0x0000002b, 0x00000327, 0x0000018f, 0x0000032a, 0x0003003e, 0x000002fd, 0x0000032b, 0x0004003d, 0x00000020, 0x0000032c, 0x0000003c, 0x000500aa, 0x00000051, 0x0000032d, 0x0000032c, 0x00000105, 0x000300f7, 0x0000032f, 0x00000000, 0x000400fa, 0x0000032d, 0x0000032e, 0x0000032f, 0x000200f8, 0x0000032e, 0x0004003d, 0x0000001e, 0x00000330, 0x000002fd, 0x000200fe, 0x00000330, 0x000200f8, 0x0000032f, 0x0004003d, 0x0000001e, 0x00000333, 0x000002fd, 0x0003003e, 0x00000332, 0x00000333, 0x0004003d, 0x00000020, 0x00000335, 0x0000003c, 0x0003003e, 0x00000334, 0x00000335, 0x0004003d, 0x00000006, 0x00000337, 0x0000003d, 0x0003003e, 0x00000336, 0x00000337, 0x00070039, 0x0000001e, 0x00000338, 0x0000002b, 0x00000332, 0x00000334, 0x00000336, 0x0008000c, 0x0000001e, 0x00000339, 0x00000001, 0x0000002b, 0x00000338, 0x0000018f, 0x000002f0, 0x000200fe, 0x00000339, 0x00010038, 0x00050036, 0x00000006, 0x00000049, 0x00000000, 0x00000045, 0x00030037, 0x00000042, 0x00000046, 0x00030037, 0x00000044, 0x00000047, 0x00030037, 0x00000044, 0x00000048, 0x000200f8, 0x0000004a, 0x0004003b, 0x00000042, 0x0000033c, 0x00000007, 0x0004003b, 0x00000042, 0x00000342, 0x00000007, 0x0004003b, 0x00000042, 0x00000347, 0x00000007, 0x0004003b, 0x00000007, 0x0000034b, 0x00000007, 0x0004003b, 0x00000007, 0x0000034f, 0x00000007, 0x0004003b, 0x00000007, 0x00000355, 0x00000007, 0x0004003b, 0x00000007, 0x00000362, 0x00000007, 0x0004003b, 0x00000042, 0x00000374, 0x00000007, 0x0004003d, 0x00000043, 0x0000033d, 0x00000047, 0x0007004f, 0x00000041, 0x0000033e, 0x0000033d, 0x0000033d, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x0000033f, 0x0000033e, 0x000000d6, 0x0007000c, 0x00000041, 0x00000341, 0x00000001, 0x00000028, 0x0000033f, 0x00000340, 0x0003003e, 0x0000033c, 0x00000341, 0x0004003d, 0x00000043, 0x00000343, 0x00000047, 0x0007004f, 0x00000041, 0x00000344, 0x00000343, 0x00000343, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x00000345, 0x0000033c, 0x00050081, 0x00000041, 0x00000346, 0x00000344, 0x00000345, 0x0003003e, 0x00000342, 0x00000346, 0x0004003d, 0x00000041, 0x00000348, 0x00000046, 0x0004003d, 0x00000041, 0x00000349, 0x00000342, 0x00050083, 0x00000041, 0x0000034a, 0x00000348, 0x00000349, 0x0003003e, 0x00000347, 0x0000034a, 0x00050041, 0x00000007, 0x0000034c, 0x00000347, 0x00000119, 0x0004003d, 0x00000006, 0x0000034d, 0x0000034c, 0x000500b8, 0x00000051, 0x0000034e, 0x0000034d, 0x00000063, 0x000300f7, 0x00000351, 0x00000000, 0x000400fa, 0x0000034e, 0x00000350, 0x0000035e, 0x000200f8, 0x00000350, 0x00050041, 0x00000007, 0x00000352, 0x00000347, 0x00000112, 0x0004003d, 0x00000006, 0x00000353, 0x00000352, 0x000500b8, 0x00000051, 0x00000354, 0x00000353, 0x00000063, 0x000300f7, 0x00000357, 0x00000000, 0x000400fa, 0x00000354, 0x00000356, 0x0000035a, 0x000200f8, 0x00000356, 0x00050041, 0x00000007, 0x00000358, 0x00000048, 0x00000112, 0x0004003d, 0x00000006, 0x00000359, 0x00000358, 0x0003003e, 0x00000355, 0x00000359, 0x000200f9, 0x00000357, 0x000200f8, 0x0000035a, 0x00050041, 0x00000007, 0x0000035b, 0x00000048, 0x00000119, 0x0004003d, 0x00000006, 0x0000035c, 0x0000035b, 0x0003003e, 0x00000355, 0x0000035c, 0x000200f9, 0x00000357, 0x000200f8, 0x00000357, 0x0004003d, 0x00000006, 0x0000035d, 0x00000355, 0x0003003e, 0x0000034f, 0x0000035d, 0x000200f9, 0x00000351, 0x000200f8, 0x0000035e, 0x00050041, 0x00000007, 0x0000035f, 0x00000347, 0x00000112, 0x0004003d, 0x00000006, 0x00000360, 0x0000035f, 0x000500be, 0x00000051, 0x00000361, 0x00000360, 0x00000063, 0x000300f7, 0x00000364, 0x00000000, 0x000400fa, 0x00000361, 0x00000363, 0x00000367, 0x000200f8, 0x00000363, 0x00050041, 0x00000007, 0x00000365, 0x00000048, 0x00000120, 0x0004003d, 0x00000006, 0x00000366, 0x00000365, 0x0003003e, 0x00000362, 0x00000366, 0x000200f9, 0x00000364, 0x000200f8, 0x00000367, 0x00050041, 0x00000007, 0x00000369, 0x00000048, 0x00000368, 0x0004003d, 0x00000006, 0x0000036a, 0x00000369, 0x0003003e, 0x00000362, 0x0000036a, 0x000200f9, 0x00000364, 0x000200f8, 0x00000364, 0x0004003d, 0x00000006, 0x0000036b, 0x00000362, 0x0003003e, 0x0000034f, 0x0000036b, 0x000200f9, 0x00000351, 0x000200f8, 0x00000351, 0x0004003d, 0x00000006, 0x0000036c, 0x0000034f, 0x0003003e, 0x0000034b, 0x0000036c, 0x0004003d, 0x00000006, 0x0000036d, 0x0000034b, 0x00050041, 0x00000007, 0x0000036e, 0x0000033c, 0x00000112, 0x0004003d, 0x00000006, 0x0000036f, 0x0000036e, 0x00050041, 0x00000007, 0x00000370, 0x0000033c, 0x00000119, 0x0004003d, 0x00000006, 0x00000371, 0x00000370, 0x0007000c, 0x00000006, 0x00000372, 0x00000001, 0x00000025, 0x0000036f, 0x00000371, 0x0008000c, 0x00000006, 0x00000373, 0x00000001, 0x0000002b, 0x0000036d, 0x00000063, 0x00000372, 0x0003003e, 0x0000034b, 0x00000373, 0x0004003d, 0x00000041, 0x00000375, 0x00000347, 0x0006000c, 0x00000041, 0x00000376, 0x00000001, 0x00000004, 0x00000375, 0x0004003d, 0x00000041, 0x00000377, 0x0000033c, 0x00050083, 0x00000041, 0x00000378, 0x00000376, 0x00000377, 0x0004003d, 0x00000006, 0x00000379, 0x0000034b, 0x00050050, 0x00000041, 0x0000037a, 0x00000379, 0x00000379, 0x00050081, 0x00000041, 0x0000037b, 0x00000378, 0x0000037a, 0x0003003e, 0x00000374, 0x0000037b, 0x00050041, 0x00000007, 0x0000037c, 0x00000374, 0x00000112, 0x0004003d, 0x00000006, 0x0000037d, 0x0000037c, 0x00050041, 0x00000007, 0x0000037e, 0x00000374, 0x00000119, 0x0004003d, 0x00000006, 0x0000037f, 0x0000037e, 0x0007000c, 0x00000006, 0x00000380, 0x00000001, 0x00000028, 0x0000037d, 0x0000037f, 0x0007000c, 0x00000006, 0x00000381, 0x00000001, 0x00000025, 0x00000380, 0x00000063, 0x0004003d, 0x00000041, 0x00000382, 0x00000374, 0x00050050, 0x00000041, 0x00000383, 0x00000063, 0x00000063, 0x0007000c, 0x00000041, 0x00000384, 0x00000001, 0x00000028, 0x00000382, 0x00000383, 0x0006000c, 0x00000006, 0x00000385, 0x00000001, 0x00000042, 0x00000384, 0x00050081, 0x00000006, 0x00000386, 0x00000381, 0x00000385, 0x0004003d, 0x00000006, 0x00000387, 0x0000034b, 0x00050083, 0x00000006, 0x00000388, 0x00000386, 0x00000387, 0x000200fe, 0x00000388, 0x00010038 }; // 8373 words

pub const kSpv_ycbcr_frag = [_]u32{ 0x07230203, 0x00010000, 0x0008000b, 0x00000496, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x00000032, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x000003bf, 0x000003d4, 0x000003d9, 0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x0000038c, 0x00000002, 0x00050048, 0x0000038c, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000038c, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000038c, 0x00000002, 0x00000023, 0x0000000c, 0x00050048, 0x0000038c, 0x00000003, 0x00000023, 0x00000010, 0x00050048, 0x0000038c, 0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x0000038c, 0x00000005, 0x00000023, 0x00000030, 0x00050048, 0x0000038c, 0x00000006, 0x00000023, 0x00000040, 0x00050048, 0x0000038c, 0x00000007, 0x00000023, 0x00000050, 0x00050048, 0x0000038c, 0x00000008, 0x00000023, 0x00000060, 0x00050048, 0x0000038c, 0x00000009, 0x00000023, 0x00000064, 0x00050048, 0x0000038c, 0x0000000a, 0x00000023, 0x00000068, 0x00050048, 0x0000038c, 0x0000000b, 0x00000023, 0x0000006c, 0x00040047, 0x000003bf, 0x0000000b, 0x0000000f, 0x00040047, 0x000003d4, 0x0000001e, 0x00000000, 0x00040047, 0x000003d9, 0x0000001e, 0x00000000, 0x00040047, 0x0000040f, 0x00000021, 0x00000000, 0x00040047, 0x0000040f, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040021, 0x00000008, 0x00000006, 0x00000007, 0x00050021, 0x0000000f, 0x00000006, 0x00000007, 0x00000007, 0x00040017, 0x0000001e, 0x00000006, 0x00000003, 0x00040020, 0x0000001f, 0x00000007, 0x0000001e, 0x00040015, 0x00000020, 0x00000020, 0x00000001, 0x00040020, 0x00000021, 0x00000007, 0x00000020, 0x00060021, 0x00000022, 0x0000001e, 0x0000001f, 0x00000021, 0x00000007, 0x00040021, 0x0000002d, 0x0000001e, 0x0000001f, 0x00060021, 0x00000031, 0x0000001e, 0x0000001f, 0x00000021, 0x00000021, 0x000a0021, 0x00000037, 0x0000001e, 0x0000001f, 0x00000021, 0x00000021, 0x00000021, 0x00000021, 0x00000007, 0x00000007, 0x00040017, 0x00000041, 0x00000006, 0x00000002, 0x00040020, 0x00000042, 0x00000007, 0x00000041, 0x00040017, 0x00000043, 0x00000006, 0x00000004, 0x00040020, 0x00000044, 0x00000007, 0x00000043, 0x00060021, 0x00000045, 0x00000006, 0x00000042, 0x00000044, 0x00000044, 0x0004002b, 0x00000006, 0x00000050, 0x3d25aee6, 0x00020014, 0x00000051, 0x0004002b, 0x00000006, 0x00000057, 0x414eb852, 0x0004002b, 0x00000006, 0x0000005b, 0x3d6147ae, 0x0004002b, 0x00000006, 0x0000005d, 0x3f870a3d, 0x0004002b, 0x00000006, 0x0000005f, 0x4019999a, 0x0004002b, 0x00000006, 0x00000063, 0x00000000, 0x0004002b, 0x00000006, 0x00000074, 0x3b4d2e1c, 0x0004002b, 0x00000006, 0x0000007d, 0x3ed55555, 0x0004002b, 0x00000006, 0x00000090, 0x3f800000, 0x0004002b, 0x00000006, 0x00000099, 0x3c4fcdac, 0x0004002b, 0x00000006, 0x0000009d, 0x3f560000, 0x0004002b, 0x00000006, 0x000000a1, 0x4196d000, 0x0004002b, 0x00000006, 0x000000a2, 0x41958000, 0x0004002b, 0x00000006, 0x000000a6, 0x358637bd, 0x0004002b, 0x00000006, 0x000000ac, 0x40c8e06b, 0x0004002b, 0x00000006, 0x000000af, 0x461c4000, 0x0004002b, 0x00000006, 0x000000b2, 0x42a00000, 0x0004002b, 0x00000006, 0x000000c5, 0x3e232000, 0x0004002b, 0x00000006, 0x000000ce, 0x429db000, 0x0004002b, 0x00000006, 0x000000d6, 0x3f000000, 0x0004002b, 0x00000006, 0x000000de, 0x40400000, 0x0004002b, 0x00000006, 0x000000e2, 0x3f0f564f, 0x0004002b, 0x00000006, 0x000000e4, 0x3e371ff0, 0x0004002b, 0x00000006, 0x000000e7, 0x3e91c020, 0x0004002b, 0x00000006, 0x000000e9, 0x41400000, 0x0004002b, 0x00000006, 0x000000f2, 0x3daaaaab, 0x0004002b, 0x00000020, 0x00000105, 0x00000001, 0x0004002b, 0x00000020, 0x0000010c, 0x00000002, 0x00040015, 0x00000111, 0x00000020, 0x00000000, 0x0004002b, 0x00000111, 0x00000112, 0x00000000, 0x0004002b, 0x00000111, 0x00000119, 0x00000001, 0x0004002b, 0x00000111, 0x00000120, 0x00000002, 0x0004002b, 0x00000020, 0x00000129, 0x00000003, 0x0004002b, 0x00000006, 0x0000013c, 0x3e86809d, 0x0004002b, 0x00000006, 0x00000140, 0x3f2d9168, 0x0004002b, 0x00000006, 0x00000145, 0x3d72e48f, 0x0004002b, 0x00000006, 0x0000014d, 0x3e4ccccd, 0x0004002b, 0x00000006, 0x0000014f, 0x447a0000, 0x0006002c, 0x0000001e, 0x0000018f, 0x00000063, 0x00000063, 0x00000063, 0x0004002b, 0x00000006, 0x0000019e, 0x33d6bf95, 0x0004002b, 0x00000006, 0x000001a5, 0xbe2aaaab, 0x0004002b, 0x00000006, 0x000001d7, 0x3f400000, 0x0004002b, 0x00000006, 0x000001de, 0x3e800000, 0x0004002b, 0x00000020, 0x000001f0, 0x00000000, 0x0004002b, 0x00000006, 0x00000205, 0x3f9ccad6, 0x0004002b, 0x00000006, 0x00000209, 0x3e6656b9, 0x0004002b, 0x00000006, 0x0000020e, 0xbd2c43db, 0x0004002b, 0x00000006, 0x00000212, 0x3f856221, 0x0004002b, 0x00000006, 0x00000217, 0xbca0df08, 0x0004002b, 0x00000006, 0x0000021b, 0x3da10bf7, 0x0004002b, 0x00000006, 0x00000220, 0x3f8c943a, 0x0004002b, 0x00000006, 0x0000022b, 0x3fd48af8, 0x0004002b, 0x00000006, 0x0000022f, 0x3f166fa6, 0x0004002b, 0x00000006, 0x00000234, 0x3d953254, 0x0004002b, 0x00000006, 0x00000239, 0xbdff1455, 0x0004002b, 0x00000006, 0x0000023d, 0x3f9102dd, 0x0004002b, 0x00000006, 0x00000242, 0x3c08cbec, 0x0004002b, 0x00000006, 0x00000247, 0xbc94b0fd, 0x0004002b, 0x00000006, 0x0000024b, 0x3dcdfc4f, 0x0004002b, 0x00000006, 0x00000250, 0x3f8f3289, 0x0004002b, 0x00000006, 0x0000025a, 0x3f528ce0, 0x0004002b, 0x00000006, 0x0000025e, 0x3e35cc85, 0x0004002b, 0x00000006, 0x00000263, 0x3d07f689, 0x0004002b, 0x00000006, 0x00000267, 0x3f778096, 0x0004002b, 0x00000006, 0x0000026c, 0x3c8bf105, 0x0004002b, 0x00000006, 0x00000270, 0x3d944517, 0x0004002b, 0x00000006, 0x00000275, 0x3f6917d5, 0x0004002b, 0x00000006, 0x00000280, 0x3f209d8c, 0x0004002b, 0x00000006, 0x00000284, 0x3ea897a6, 0x0004002b, 0x00000006, 0x00000289, 0x3d31699a, 0x0004002b, 0x00000006, 0x0000028e, 0x3d8d82ba, 0x0004002b, 0x00000006, 0x00000292, 0x3f6b66f9, 0x0004002b, 0x00000006, 0x00000297, 0x3c3a2454, 0x0004002b, 0x00000006, 0x0000029c, 0x3c8647ad, 0x0004002b, 0x00000006, 0x000002a0, 0x3db44044, 0x0004002b, 0x00000006, 0x000002a5, 0x3f6545b7, 0x0004002b, 0x00000006, 0x000002bb, 0x3f8020c5, 0x0006002c, 0x0000001e, 0x000002f0, 0x00000090, 0x00000090, 0x00000090, 0x0004002b, 0x00000006, 0x0000031d, 0x3f8147ae, 0x0005002c, 0x00000041, 0x00000340, 0x00000063, 0x00000063, 0x0004002b, 0x00000111, 0x00000368, 0x00000003, 0x000e001e, 0x0000038c, 0x00000041, 0x00000111, 0x00000111, 0x00000043, 0x00000043, 0x00000043, 0x00000043, 0x00000043, 0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x0000038d, 0x00000009, 0x0000038c, 0x0004003b, 0x0000038d, 0x0000038e, 0x00000009, 0x00040020, 0x0000038f, 0x00000009, 0x00000111, 0x0004002b, 0x00000020, 0x00000392, 0x00000006, 0x0004002b, 0x00000020, 0x00000399, 0x00000008, 0x0004002b, 0x00000020, 0x000003a0, 0x0000000a, 0x0004002b, 0x00000111, 0x000003a2, 0x00000007, 0x0004002b, 0x00000020, 0x000003b9, 0x00000009, 0x00040020, 0x000003be, 0x00000001, 0x00000043, 0x0004003b, 0x000003be, 0x000003bf, 0x00000001, 0x0004002b, 0x00000020, 0x000003c0, 0x00000004, 0x0004002b, 0x00000020, 0x000003c1, 0x00000005, 0x00040020, 0x000003c6, 0x00000009, 0x00000043, 0x00040020, 0x000003d3, 0x00000003, 0x00000043, 0x0004003b, 0x000003d3, 0x000003d4, 0x00000003, 0x0007002c, 0x00000043, 0x000003d5, 0x00000063, 0x00000063, 0x00000063, 0x00000063, 0x00040020, 0x000003d8, 0x00000001, 0x00000041, 0x0004003b, 0x000003d8, 0x000003d9, 0x00000001, 0x00040020, 0x00000404, 0x00000007, 0x00000051, 0x00090019, 0x0000040c, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x0000040d, 0x0000040c, 0x00040020, 0x0000040e, 0x00000000, 0x0000040d, 0x0004003b, 0x0000040e, 0x0000040f, 0x00000000, 0x00040017, 0x00000412, 0x00000020, 0x00000002, 0x0005002c, 0x00000041, 0x00000415, 0x00000090, 0x00000090, 0x0005002c, 0x00000041, 0x00000427, 0x000000d6, 0x000000d6, 0x0004002b, 0x00000020, 0x0000042a, 0x00000007, 0x00040020, 0x00000472, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000484, 0x3e59b3d0, 0x0004002b, 0x00000006, 0x00000485, 0x3f371759, 0x0004002b, 0x00000006, 0x00000486, 0x3d93dd98, 0x0006002c, 0x0000001e, 0x00000487, 0x00000484, 0x00000485, 0x00000486, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000021, 0x0000038b, 0x00000007, 0x0004003b, 0x00000021, 0x00000396, 0x00000007, 0x0004003b, 0x00000021, 0x0000039d, 0x00000007, 0x0004003b, 0x00000021, 0x000003a5, 0x00000007, 0x0004003b, 0x00000021, 0x000003aa, 0x00000007, 0x0004003b, 0x00000021, 0x000003b0, 0x00000007, 0x0004003b, 0x00000021, 0x000003b6, 0x00000007, 0x0004003b, 0x00000007, 0x000003bd, 0x00000007, 0x0004003b, 0x00000042, 0x000003c2, 0x00000007, 0x0004003b, 0x00000044, 0x000003c5, 0x00000007, 0x0004003b, 0x00000044, 0x000003c9, 0x00000007, 0x0004003b, 0x00000042, 0x000003d7, 0x00000007, 0x0004003b, 0x00000404, 0x00000405, 0x00000007, 0x0004003b, 0x00000042, 0x0000040b, 0x00000007, 0x0004003b, 0x00000042, 0x00000417, 0x00000007, 0x0004003b, 0x00000042, 0x00000419, 0x00000007, 0x0004003b, 0x00000042, 0x0000041e, 0x00000007, 0x0004003b, 0x00000042, 0x00000426, 0x00000007, 0x0004003b, 0x0000001f, 0x00000460, 0x00000007, 0x0004003b, 0x0000001f, 0x00000466, 0x00000007, 0x0004003b, 0x0000001f, 0x00000467, 0x00000007, 0x0004003b, 0x00000021, 0x00000469, 0x00000007, 0x0004003b, 0x00000021, 0x0000046b, 0x00000007, 0x0004003b, 0x00000021, 0x0000046d, 0x00000007, 0x0004003b, 0x00000021, 0x0000046f, 0x00000007, 0x0004003b, 0x00000007, 0x00000471, 0x00000007, 0x0004003b, 0x00000007, 0x00000475, 0x00000007, 0x0004003b, 0x00000007, 0x00000479, 0x00000007, 0x0004003b, 0x0000001f, 0x0000047d, 0x00000007, 0x0004003b, 0x00000007, 0x0000048a, 0x00000007, 0x00050041, 0x0000038f, 0x00000390, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x00000391, 0x00000390, 0x000500c2, 0x00000111, 0x00000393, 0x00000391, 0x00000392, 0x000500c7, 0x00000111, 0x00000394, 0x00000393, 0x00000368, 0x0004007c, 0x00000020, 0x00000395, 0x00000394, 0x0003003e, 0x0000038b, 0x00000395, 0x00050041, 0x0000038f, 0x00000397, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x00000398, 0x00000397, 0x000500c2, 0x00000111, 0x0000039a, 0x00000398, 0x00000399, 0x000500c7, 0x00000111, 0x0000039b, 0x0000039a, 0x00000119, 0x0004007c, 0x00000020, 0x0000039c, 0x0000039b, 0x0003003e, 0x00000396, 0x0000039c, 0x00050041, 0x0000038f, 0x0000039e, 0x0000038e, 0x00000105, 0x0004003d, 0x00000111, 0x0000039f, 0x0000039e, 0x000500c2, 0x00000111, 0x000003a1, 0x0000039f, 0x000003a0, 0x000500c7, 0x00000111, 0x000003a3, 0x000003a1, 0x000003a2, 0x0004007c, 0x00000020, 0x000003a4, 0x000003a3, 0x0003003e, 0x0000039d, 0x000003a4, 0x00050041, 0x0000038f, 0x000003a6, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003a7, 0x000003a6, 0x000500c7, 0x00000111, 0x000003a8, 0x000003a7, 0x000003a2, 0x0004007c, 0x00000020, 0x000003a9, 0x000003a8, 0x0003003e, 0x000003a5, 0x000003a9, 0x00050041, 0x0000038f, 0x000003ab, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003ac, 0x000003ab, 0x000500c2, 0x00000111, 0x000003ad, 0x000003ac, 0x00000129, 0x000500c7, 0x00000111, 0x000003ae, 0x000003ad, 0x000003a2, 0x0004007c, 0x00000020, 0x000003af, 0x000003ae, 0x0003003e, 0x000003aa, 0x000003af, 0x00050041, 0x0000038f, 0x000003b1, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003b2, 0x000003b1, 0x000500c2, 0x00000111, 0x000003b3, 0x000003b2, 0x00000392, 0x000500c7, 0x00000111, 0x000003b4, 0x000003b3, 0x000003a2, 0x0004007c, 0x00000020, 0x000003b5, 0x000003b4, 0x0003003e, 0x000003b0, 0x000003b5, 0x00050041, 0x0000038f, 0x000003b7, 0x0000038e, 0x0000010c, 0x0004003d, 0x00000111, 0x000003b8, 0x000003b7, 0x000500c2, 0x00000111, 0x000003ba, 0x000003b8, 0x000003b9, 0x000500c7, 0x00000111, 0x000003bb, 0x000003ba, 0x000003a2, 0x0004007c, 0x00000020, 0x000003bc, 0x000003bb, 0x0003003e, 0x000003b6, 0x000003bc, 0x0004003d, 0x00000043, 0x000003c3, 0x000003bf, 0x0007004f, 0x00000041, 0x000003c4, 0x000003c3, 0x000003c3, 0x00000000, 0x00000001, 0x0003003e, 0x000003c2, 0x000003c4, 0x00050041, 0x000003c6, 0x000003c7, 0x0000038e, 0x000003c0, 0x0004003d, 0x00000043, 0x000003c8, 0x000003c7, 0x0003003e, 0x000003c5, 0x000003c8, 0x00050041, 0x000003c6, 0x000003ca, 0x0000038e, 0x000003c1, 0x0004003d, 0x00000043, 0x000003cb, 0x000003ca, 0x0003003e, 0x000003c9, 0x000003cb, 0x00070039, 0x00000006, 0x000003cc, 0x00000049, 0x000003c2, 0x000003c5, 0x000003c9, 0x00050083, 0x00000006, 0x000003cd, 0x000000d6, 0x000003cc, 0x0008000c, 0x00000006, 0x000003ce, 0x00000001, 0x0000002b, 0x000003cd, 0x00000063, 0x00000090, 0x0003003e, 0x000003bd, 0x000003ce, 0x0004003d, 0x00000006, 0x000003cf, 0x000003bd, 0x000500bc, 0x00000051, 0x000003d0, 0x000003cf, 0x00000063, 0x000300f7, 0x000003d2, 0x00000000, 0x000400fa, 0x000003d0, 0x000003d1, 0x000003d2, 0x000200f8, 0x000003d1, 0x0003003e, 0x000003d4, 0x000003d5, 0x000100fd, 0x000200f8, 0x000003d2, 0x0004003d, 0x00000041, 0x000003da, 0x000003d9, 0x0003003e, 0x000003d7, 0x000003da, 0x0004003d, 0x00000020, 0x000003db, 0x00000396, 0x000500ab, 0x00000051, 0x000003dc, 0x000003db, 0x000001f0, 0x000300f7, 0x000003de, 0x00000000, 0x000400fa, 0x000003dc, 0x000003dd, 0x000003de, 0x000200f8, 0x000003dd, 0x00050041, 0x00000007, 0x000003df, 0x000003d7, 0x00000112, 0x0004003d, 0x00000006, 0x000003e0, 0x000003df, 0x00050083, 0x00000006, 0x000003e1, 0x00000090, 0x000003e0, 0x00050041, 0x00000007, 0x000003e2, 0x000003d7, 0x00000112, 0x0003003e, 0x000003e2, 0x000003e1, 0x000200f9, 0x000003de, 0x000200f8, 0x000003de, 0x0004003d, 0x00000020, 0x000003e3, 0x0000038b, 0x000500aa, 0x00000051, 0x000003e4, 0x000003e3, 0x00000105, 0x000300f7, 0x000003e6, 0x00000000, 0x000400fa, 0x000003e4, 0x000003e5, 0x000003ed, 0x000200f8, 0x000003e5, 0x00050041, 0x00000007, 0x000003e7, 0x000003d7, 0x00000119, 0x0004003d, 0x00000006, 0x000003e8, 0x000003e7, 0x00050041, 0x00000007, 0x000003e9, 0x000003d7, 0x00000112, 0x0004003d, 0x00000006, 0x000003ea, 0x000003e9, 0x00050083, 0x00000006, 0x000003eb, 0x00000090, 0x000003ea, 0x00050050, 0x00000041, 0x000003ec, 0x000003e8, 0x000003eb, 0x0003003e, 0x000003d7, 0x000003ec, 0x000200f9, 0x000003e6, 0x000200f8, 0x000003ed, 0x0004003d, 0x00000020, 0x000003ee, 0x0000038b, 0x000500aa, 0x00000051, 0x000003ef, 0x000003ee, 0x0000010c, 0x000300f7, 0x000003f1, 0x00000000, 0x000400fa, 0x000003ef, 0x000003f0, 0x000003f9, 0x000200f8, 0x000003f0, 0x00050041, 0x00000007, 0x000003f2, 0x000003d7, 0x00000112, 0x0004003d, 0x00000006, 0x000003f3, 0x000003f2, 0x00050083, 0x00000006, 0x000003f4, 0x00000090, 0x000003f3, 0x00050041, 0x00000007, 0x000003f5, 0x000003d7, 0x00000119, 0x0004003d, 0x00000006, 0x000003f6, 0x000003f5, 0x00050083, 0x00000006, 0x000003f7, 0x00000090, 0x000003f6, 0x00050050, 0x00000041, 0x000003f8, 0x000003f4, 0x000003f7, 0x0003003e, 0x000003d7, 0x000003f8, 0x000200f9, 0x000003f1, 0x000200f8, 0x000003f9, 0x0004003d, 0x00000020, 0x000003fa, 0x0000038b, 0x000500aa, 0x00000051, 0x000003fb, 0x000003fa, 0x00000129, 0x000300f7, 0x000003fd, 0x00000000, 0x000400fa, 0x000003fb, 0x000003fc, 0x000003fd, 0x000200f8, 0x000003fc, 0x00050041, 0x00000007, 0x000003fe, 0x000003d7, 0x00000119, 0x0004003d, 0x00000006, 0x000003ff, 0x000003fe, 0x00050083, 0x00000006, 0x00000400, 0x00000090, 0x000003ff, 0x00050041, 0x00000007, 0x00000401, 0x000003d7, 0x00000112, 0x0004003d, 0x00000006, 0x00000402, 0x00000401, 0x00050050, 0x00000041, 0x00000403, 0x00000400, 0x00000402, 0x0003003e, 0x000003d7, 0x00000403, 0x000200f9, 0x000003fd, 0x000200f8, 0x000003fd, 0x000200f9, 0x000003f1, 0x000200f8, 0x000003f1, 0x000200f9, 0x000003e6, 0x000200f8, 0x000003e6, 0x0004003d, 0x00000020, 0x00000406, 0x0000039d, 0x000500af, 0x00000051, 0x00000407, 0x00000406, 0x00000105, 0x0004003d, 0x00000020, 0x00000408, 0x0000039d, 0x000500b3, 0x00000051, 0x00000409, 0x00000408, 0x000003c0, 0x000500a7, 0x00000051, 0x0000040a, 0x00000407, 0x00000409, 0x0003003e, 0x00000405, 0x0000040a, 0x0004003d, 0x0000040d, 0x00000410, 0x0000040f, 0x00040064, 0x0000040c, 0x00000411, 0x00000410, 0x00050067, 0x00000412, 0x00000413, 0x00000411, 0x000001f0, 0x0004006f, 0x00000041, 0x00000414, 0x00000413, 0x0007000c, 0x00000041, 0x00000416, 0x00000001, 0x00000028, 0x00000414, 0x00000415, 0x0003003e, 0x0000040b, 0x00000416, 0x0004003d, 0x00000041, 0x00000418, 0x000003d7, 0x0003003e, 0x00000417, 0x00000418, 0x0004003d, 0x00000041, 0x0000041a, 0x000003d7, 0x0003003e, 0x00000419, 0x0000041a, 0x0004003d, 0x00000051, 0x0000041b, 0x00000405, 0x000300f7, 0x0000041d, 0x00000000, 0x000400fa, 0x0000041b, 0x0000041c, 0x0000041d, 0x000200f8, 0x0000041c, 0x0004003d, 0x00000041, 0x0000041f, 0x0000040b, 0x00050088, 0x00000041, 0x00000420, 0x00000415, 0x0000041f, 0x00050041, 0x000003c6, 0x00000421, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x00000422, 0x00000421, 0x0007004f, 0x00000041, 0x00000423, 0x00000422, 0x00000422, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x00000424, 0x00000423, 0x000000d6, 0x0007000c, 0x00000041, 0x00000425, 0x00000001, 0x00000025, 0x00000420, 0x00000424, 0x0003003e, 0x0000041e, 0x00000425, 0x0004003d, 0x00000041, 0x00000428, 0x0000040b, 0x00050088, 0x00000041, 0x00000429, 0x00000427, 0x00000428, 0x00050041, 0x000003c6, 0x0000042b, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x0000042c, 0x0000042b, 0x0007004f, 0x00000041, 0x0000042d, 0x0000042c, 0x0000042c, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x0000042e, 0x0000042d, 0x000000d6, 0x0007000c, 0x00000041, 0x0000042f, 0x00000001, 0x00000025, 0x00000429, 0x0000042e, 0x0003003e, 0x00000426, 0x0000042f, 0x00050041, 0x000003c6, 0x00000430, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x00000431, 0x00000430, 0x0007004f, 0x00000041, 0x00000432, 0x00000431, 0x00000431, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x00000433, 0x000003d7, 0x00050041, 0x000003c6, 0x00000434, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x00000435, 0x00000434, 0x0007004f, 0x00000041, 0x00000436, 0x00000435, 0x00000435, 0x00000002, 0x00000003, 0x00050085, 0x00000041, 0x00000437, 0x00000433, 0x00000436, 0x00050081, 0x00000041, 0x00000438, 0x00000432, 0x00000437, 0x00050041, 0x000003c6, 0x00000439, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x0000043a, 0x00000439, 0x0007004f, 0x00000041, 0x0000043b, 0x0000043a, 0x0000043a, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x0000043c, 0x0000041e, 0x00050081, 0x00000041, 0x0000043d, 0x0000043b, 0x0000043c, 0x00050041, 0x000003c6, 0x0000043e, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x0000043f, 0x0000043e, 0x0007004f, 0x00000041, 0x00000440, 0x0000043f, 0x0000043f, 0x00000000, 0x00000001, 0x00050041, 0x000003c6, 0x00000441, 0x0000038e, 0x00000392, 0x0004003d, 0x00000043, 0x00000442, 0x00000441, 0x0007004f, 0x00000041, 0x00000443, 0x00000442, 0x00000442, 0x00000002, 0x00000003, 0x00050081, 0x00000041, 0x00000444, 0x00000440, 0x00000443, 0x0004003d, 0x00000041, 0x00000445, 0x0000041e, 0x00050083, 0x00000041, 0x00000446, 0x00000444, 0x00000445, 0x0008000c, 0x00000041, 0x00000447, 0x00000001, 0x0000002b, 0x00000438, 0x0000043d, 0x00000446, 0x0003003e, 0x00000417, 0x00000447, 0x00050041, 0x000003c6, 0x00000448, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x00000449, 0x00000448, 0x0007004f, 0x00000041, 0x0000044a, 0x00000449, 0x00000449, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x0000044b, 0x000003d7, 0x00050041, 0x000003c6, 0x0000044c, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x0000044d, 0x0000044c, 0x0007004f, 0x00000041, 0x0000044e, 0x0000044d, 0x0000044d, 0x00000002, 0x00000003, 0x00050085, 0x00000041, 0x0000044f, 0x0000044b, 0x0000044e, 0x00050081, 0x00000041, 0x00000450, 0x0000044a, 0x0000044f, 0x00050041, 0x000003c6, 0x00000451, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x00000452, 0x00000451, 0x0007004f, 0x00000041, 0x00000453, 0x00000452, 0x00000452, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x00000454, 0x00000426, 0x00050081, 0x00000041, 0x00000455, 0x00000453, 0x00000454, 0x00050041, 0x000003c6, 0x00000456, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x00000457, 0x00000456, 0x0007004f, 0x00000041, 0x00000458, 0x00000457, 0x00000457, 0x00000000, 0x00000001, 0x00050041, 0x000003c6, 0x00000459, 0x0000038e, 0x0000042a, 0x0004003d, 0x00000043, 0x0000045a, 0x00000459, 0x0007004f, 0x00000041, 0x0000045b, 0x0000045a, 0x0000045a, 0x00000002, 0x00000003, 0x00050081, 0x00000041, 0x0000045c, 0x00000458, 0x0000045b, 0x0004003d, 0x00000041, 0x0000045d, 0x00000426, 0x00050083, 0x00000041, 0x0000045e, 0x0000045c, 0x0000045d, 0x0008000c, 0x00000041, 0x0000045f, 0x00000001, 0x0000002b, 0x00000450, 0x00000455, 0x0000045e, 0x0003003e, 0x00000419, 0x0000045f, 0x000200f9, 0x0000041d, 0x000200f8, 0x0000041d, 0x0004003d, 0x0000040d, 0x00000461, 0x0000040f, 0x0004003d, 0x00000041, 0x00000462, 0x00000417, 0x00050057, 0x00000043, 0x00000463, 0x00000461, 0x00000462, 0x0008004f, 0x0000001e, 0x00000464, 0x00000463, 0x00000463, 0x00000000, 0x00000001, 0x00000002, 0x0008000c, 0x0000001e, 0x00000465, 0x00000001, 0x0000002b, 0x00000464, 0x0000018f, 0x000002f0, 0x0003003e, 0x00000460, 0x00000465, 0x0004003d, 0x0000001e, 0x00000468, 0x00000460, 0x0003003e, 0x00000467, 0x00000468, 0x0004003d, 0x00000020, 0x0000046a, 0x000003a5, 0x0003003e, 0x00000469, 0x0000046a, 0x0004003d, 0x00000020, 0x0000046c, 0x000003aa, 0x0003003e, 0x0000046b, 0x0000046c, 0x0004003d, 0x00000020, 0x0000046e, 0x000003b0, 0x0003003e, 0x0000046d, 0x0000046e, 0x0004003d, 0x00000020, 0x00000470, 0x000003b6, 0x0003003e, 0x0000046f, 0x00000470, 0x00050041, 0x00000472, 0x00000473, 0x0000038e, 0x00000399, 0x0004003d, 0x00000006, 0x00000474, 0x00000473, 0x0003003e, 0x00000471, 0x00000474, 0x00050041, 0x00000472, 0x00000476, 0x0000038e, 0x000003b9, 0x0004003d, 0x00000006, 0x00000477, 0x00000476, 0x0003003e, 0x00000475, 0x00000477, 0x000b0039, 0x0000001e, 0x00000478, 0x0000003f, 0x00000467, 0x00000469, 0x0000046b, 0x0000046d, 0x0000046f, 0x00000471, 0x00000475, 0x0003003e, 0x00000466, 0x00000478, 0x0003003e, 0x00000479, 0x00000090, 0x0004003d, 0x00000051, 0x0000047a, 0x00000405, 0x000300f7, 0x0000047c, 0x00000000, 0x000400fa, 0x0000047a, 0x0000047b, 0x0000047c, 0x000200f8, 0x0000047b, 0x0004003d, 0x0000040d, 0x0000047e, 0x0000040f, 0x0004003d, 0x00000041, 0x0000047f, 0x00000419, 0x00050057, 0x00000043, 0x00000480, 0x0000047e, 0x0000047f, 0x0008004f, 0x0000001e, 0x00000481, 0x00000480, 0x00000480, 0x00000000, 0x00000001, 0x00000002, 0x0008000c, 0x0000001e, 0x00000482, 0x00000001, 0x0000002b, 0x00000481, 0x0000018f, 0x000002f0, 0x0003003e, 0x0000047d, 0x00000482, 0x0004003d, 0x0000001e, 0x00000483, 0x0000047d, 0x00050094, 0x00000006, 0x00000488, 0x00000483, 0x00000487, 0x0008000c, 0x00000006, 0x00000489, 0x00000001, 0x0000002b, 0x00000488, 0x00000063, 0x00000090, 0x0003003e, 0x00000479, 0x00000489, 0x000200f9, 0x0000047c, 0x000200f8, 0x0000047c, 0x0004003d, 0x00000006, 0x0000048b, 0x00000479, 0x0004003d, 0x00000006, 0x0000048c, 0x000003bd, 0x00050085, 0x00000006, 0x0000048d, 0x0000048b, 0x0000048c, 0x0003003e, 0x0000048a, 0x0000048d, 0x0004003d, 0x0000001e, 0x0000048e, 0x00000466, 0x0004003d, 0x00000006, 0x0000048f, 0x0000048a, 0x0005008e, 0x0000001e, 0x00000490, 0x0000048e, 0x0000048f, 0x0004003d, 0x00000006, 0x00000491, 0x0000048a, 0x00050051, 0x00000006, 0x00000492, 0x00000490, 0x00000000, 0x00050051, 0x00000006, 0x00000493, 0x00000490, 0x00000001, 0x00050051, 0x00000006, 0x00000494, 0x00000490, 0x00000002, 0x00070050, 0x00000043, 0x00000495, 0x00000492, 0x00000493, 0x00000494, 0x00000491, 0x0003003e, 0x000003d4, 0x00000495, 0x000100fd, 0x00010038, 0x00050036, 0x00000006, 0x0000000a, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x00000009, 0x000200f8, 0x0000000b, 0x0004003b, 0x00000007, 0x0000004b, 0x00000007, 0x0004003b, 0x00000007, 0x0000004e, 0x00000007, 0x0004003b, 0x00000007, 0x00000053, 0x00000007, 0x0004003b, 0x00000007, 0x00000065, 0x00000007, 0x0004003d, 0x00000006, 0x0000004c, 0x00000009, 0x0006000c, 0x00000006, 0x0000004d, 0x00000001, 0x00000004, 0x0000004c, 0x0003003e, 0x0000004b, 0x0000004d, 0x0004003d, 0x00000006, 0x0000004f, 0x0000004b, 0x000500bc, 0x00000051, 0x00000052, 0x0000004f, 0x00000050, 0x000300f7, 0x00000055, 0x00000000, 0x000400fa, 0x00000052, 0x00000054, 0x00000059, 0x000200f8, 0x00000054, 0x0004003d, 0x00000006, 0x00000056, 0x0000004b, 0x00050088, 0x00000006, 0x00000058, 0x00000056, 0x00000057, 0x0003003e, 0x00000053, 0x00000058, 0x000200f9, 0x00000055, 0x000200f8, 0x00000059, 0x0004003d, 0x00000006, 0x0000005a, 0x0000004b, 0x00050081, 0x00000006, 0x0000005c, 0x0000005a, 0x0000005b, 0x00050088, 0x00000006, 0x0000005e, 0x0000005c, 0x0000005d, 0x0007000c, 0x00000006, 0x00000060, 0x00000001, 0x0000001a, 0x0000005e, 0x0000005f, 0x0003003e, 0x00000053, 0x00000060, 0x000200f9, 0x00000055, 0x000200f8, 0x00000055, 0x0004003d, 0x00000006, 0x00000061, 0x00000053, 0x0003003e, 0x0000004e, 0x00000061, 0x0004003d, 0x00000006, 0x00000062, 0x00000009, 0x000500b8, 0x00000051, 0x00000064, 0x00000062, 0x00000063, 0x000300f7, 0x00000067, 0x00000000, 0x000400fa, 0x00000064, 0x00000066, 0x0000006a, 0x000200f8, 0x00000066, 0x0004003d, 0x00000006, 0x00000068, 0x0000004e, 0x0004007f, 0x00000006, 0x00000069, 0x00000068, 0x0003003e, 0x00000065, 0x00000069, 0x000200f9, 0x00000067, 0x000200f8, 0x0000006a, 0x0004003d, 0x00000006, 0x0000006b, 0x0000004e, 0x0003003e, 0x00000065, 0x0000006b, 0x000200f9, 0x00000067, 0x000200f8, 0x00000067, 0x0004003d, 0x00000006, 0x0000006c, 0x00000065, 0x000200fe, 0x0000006c, 0x00010038, 0x00050036, 0x00000006, 0x0000000d, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x0000000c, 0x000200f8, 0x0000000e, 0x0004003b, 0x00000007, 0x0000006f, 0x00000007, 0x0004003b, 0x00000007, 0x00000072, 0x00000007, 0x0004003b, 0x00000007, 0x00000076, 0x00000007, 0x0004003b, 0x00000007, 0x00000084, 0x00000007, 0x0004003d, 0x00000006, 0x00000070, 0x0000000c, 0x0006000c, 0x00000006, 0x00000071, 0x00000001, 0x00000004, 0x00000070, 0x0003003e, 0x0000006f, 0x00000071, 0x0004003d, 0x00000006, 0x00000073, 0x0000006f, 0x000500bc, 0x00000051, 0x00000075, 0x00000073, 0x00000074, 0x000300f7, 0x00000078, 0x00000000, 0x000400fa, 0x00000075, 0x00000077, 0x0000007b, 0x000200f8, 0x00000077, 0x0004003d, 0x00000006, 0x00000079, 0x0000006f, 0x00050085, 0x00000006, 0x0000007a, 0x00000079, 0x00000057, 0x0003003e, 0x00000076, 0x0000007a, 0x000200f9, 0x00000078, 0x000200f8, 0x0000007b, 0x0004003d, 0x00000006, 0x0000007c, 0x0000006f, 0x0007000c, 0x00000006, 0x0000007e, 0x00000001, 0x0000001a, 0x0000007c, 0x0000007d, 0x00050085, 0x00000006, 0x0000007f, 0x0000005d, 0x0000007e, 0x00050083, 0x00000006, 0x00000080, 0x0000007f, 0x0000005b, 0x0003003e, 0x00000076, 0x00000080, 0x000200f9, 0x00000078, 0x000200f8, 0x00000078, 0x0004003d, 0x00000006, 0x00000081, 0x00000076, 0x0003003e, 0x00000072, 0x00000081, 0x0004003d, 0x00000006, 0x00000082, 0x0000000c, 0x000500b8, 0x00000051, 0x00000083, 0x00000082, 0x00000063, 0x000300f7, 0x00000086, 0x00000000, 0x000400fa, 0x00000083, 0x00000085, 0x00000089, 0x000200f8, 0x00000085, 0x0004003d, 0x00000006, 0x00000087, 0x00000072, 0x0004007f, 0x00000006, 0x00000088, 0x00000087, 0x0003003e, 0x00000084, 0x00000088, 0x000200f9, 0x00000086, 0x000200f8, 0x00000089, 0x0004003d, 0x00000006, 0x0000008a, 0x00000072, 0x0003003e, 0x00000084, 0x0000008a, 0x000200f9, 0x00000086, 0x000200f8, 0x00000086, 0x0004003d, 0x00000006, 0x0000008b, 0x00000084, 0x000200fe, 0x0000008b, 0x00010038, 0x00050036, 0x00000006, 0x00000012, 0x00000000, 0x0000000f, 0x00030037, 0x00000007, 0x00000010, 0x00030037, 0x00000007, 0x00000011, 0x000200f8, 0x00000013, 0x0004003b, 0x00000007, 0x0000008e, 0x00000007, 0x0004003b, 0x00000007, 0x00000097, 0x00000007, 0x0004003b, 0x00000007, 0x0000009b, 0x00000007, 0x0004003b, 0x00000007, 0x000000a0, 0x00000007, 0x0004003b, 0x00000007, 0x000000a8, 0x00000007, 0x0004003d, 0x00000006, 0x0000008f, 0x00000010, 0x0008000c, 0x00000006, 0x00000091, 0x00000001, 0x0000002b, 0x0000008f, 0x00000063, 0x00000090, 0x0003003e, 0x0000008e, 0x00000091, 0x0004003d, 0x00000006, 0x00000092, 0x0000008e, 0x000500bc, 0x00000051, 0x00000093, 0x00000092, 0x00000063, 0x000300f7, 0x00000095, 0x00000000, 0x000400fa, 0x00000093, 0x00000094, 0x00000095, 0x000200f8, 0x00000094, 0x000200fe, 0x00000063, 0x000200f8, 0x00000095, 0x0004003d, 0x00000006, 0x00000098, 0x0000008e, 0x0007000c, 0x00000006, 0x0000009a, 0x00000001, 0x0000001a, 0x00000098, 0x00000099, 0x0003003e, 0x00000097, 0x0000009a, 0x0004003d, 0x00000006, 0x0000009c, 0x00000097, 0x00050083, 0x00000006, 0x0000009e, 0x0000009c, 0x0000009d, 0x0007000c, 0x00000006, 0x0000009f, 0x00000001, 0x00000028, 0x0000009e, 0x00000063, 0x0003003e, 0x0000009b, 0x0000009f, 0x0004003d, 0x00000006, 0x000000a3, 0x00000097, 0x00050085, 0x00000006, 0x000000a4, 0x000000a2, 0x000000a3, 0x00050083, 0x00000006, 0x000000a5, 0x000000a1, 0x000000a4, 0x0007000c, 0x00000006, 0x000000a7, 0x00000001, 0x00000028, 0x000000a5, 0x000000a6, 0x0003003e, 0x000000a0, 0x000000a7, 0x0004003d, 0x00000006, 0x000000a9, 0x0000009b, 0x0004003d, 0x00000006, 0x000000aa, 0x000000a0, 0x00050088, 0x00000006, 0x000000ab, 0x000000a9, 0x000000aa, 0x0007000c, 0x00000006, 0x000000ad, 0x00000001, 0x0000001a, 0x000000ab, 0x000000ac, 0x0003003e, 0x000000a8, 0x000000ad, 0x0004003d, 0x00000006, 0x000000ae, 0x000000a8, 0x00050085, 0x00000006, 0x000000b0, 0x000000ae, 0x000000af, 0x0004003d, 0x00000006, 0x000000b1, 0x00000011, 0x0007000c, 0x00000006, 0x000000b3, 0x00000001, 0x00000028, 0x000000b1, 0x000000b2, 0x00050088, 0x00000006, 0x000000b4, 0x000000b0, 0x000000b3, 0x000200fe, 0x000000b4, 0x00010038, 0x00050036, 0x00000006, 0x00000016, 0x00000000, 0x0000000f, 0x00030037, 0x00000007, 0x00000014, 0x00030037, 0x00000007, 0x00000015, 0x000200f8, 0x00000017, 0x0004003b, 0x00000007, 0x000000bc, 0x00000007, 0x0004003b, 0x00000007, 0x000000c3, 0x00000007, 0x0004003d, 0x00000006, 0x000000b7, 0x00000014, 0x000500bc, 0x00000051, 0x000000b8, 0x000000b7, 0x00000063, 0x000300f7, 0x000000ba, 0x00000000, 0x000400fa, 0x000000b8, 0x000000b9, 0x000000ba, 0x000200f8, 0x000000b9, 0x000200fe, 0x00000063, 0x000200f8, 0x000000ba, 0x0004003d, 0x00000006, 0x000000bd, 0x00000014, 0x0004003d, 0x00000006, 0x000000be, 0x00000015, 0x0007000c, 0x00000006, 0x000000bf, 0x00000001, 0x00000028, 0x000000be, 0x000000b2, 0x00050085, 0x00000006, 0x000000c0, 0x000000bd, 0x000000bf, 0x00050088, 0x00000006, 0x000000c1, 0x000000c0, 0x000000af, 0x0008000c, 0x00000006, 0x000000c2, 0x00000001, 0x0000002b, 0x000000c1, 0x00000063, 0x00000090, 0x0003003e, 0x000000bc, 0x000000c2, 0x0004003d, 0x00000006, 0x000000c4, 0x000000bc, 0x0007000c, 0x00000006, 0x000000c6, 0x00000001, 0x0000001a, 0x000000c4, 0x000000c5, 0x0003003e, 0x000000c3, 0x000000c6, 0x0004003d, 0x00000006, 0x000000c7, 0x000000c3, 0x00050085, 0x00000006, 0x000000c8, 0x000000a1, 0x000000c7, 0x00050081, 0x00000006, 0x000000c9, 0x0000009d, 0x000000c8, 0x0004003d, 0x00000006, 0x000000ca, 0x000000c3, 0x00050085, 0x00000006, 0x000000cb, 0x000000a2, 0x000000ca, 0x00050081, 0x00000006, 0x000000cc, 0x00000090, 0x000000cb, 0x00050088, 0x00000006, 0x000000cd, 0x000000c9, 0x000000cc, 0x0007000c, 0x00000006, 0x000000cf, 0x00000001, 0x0000001a, 0x000000cd, 0x000000ce, 0x000200fe, 0x000000cf, 0x00010038, 0x00050036, 0x00000006, 0x00000019, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x00000018, 0x000200f8, 0x0000001a, 0x0004003b, 0x00000007, 0x000000d2, 0x00000007, 0x0004003b, 0x00000007, 0x000000d8, 0x00000007, 0x0004003d, 0x00000006, 0x000000d3, 0x00000018, 0x0008000c, 0x00000006, 0x000000d4, 0x00000001, 0x0000002b, 0x000000d3, 0x00000063, 0x00000090, 0x0003003e, 0x000000d2, 0x000000d4, 0x0004003d, 0x00000006, 0x000000d5, 0x000000d2, 0x000500bc, 0x00000051, 0x000000d7, 0x000000d5, 0x000000d6, 0x000300f7, 0x000000da, 0x00000000, 0x000400fa, 0x000000d7, 0x000000d9, 0x000000e0, 0x000200f8, 0x000000d9, 0x0004003d, 0x00000006, 0x000000db, 0x000000d2, 0x0004003d, 0x00000006, 0x000000dc, 0x000000d2, 0x00050085, 0x00000006, 0x000000dd, 0x000000db, 0x000000dc, 0x00050088, 0x00000006, 0x000000df, 0x000000dd, 0x000000de, 0x0003003e, 0x000000d8, 0x000000df, 0x000200f9, 0x000000da, 0x000200f8, 0x000000e0, 0x0004003d, 0x00000006, 0x000000e1, 0x000000d2, 0x00050083, 0x00000006, 0x000000e3, 0x000000e1, 0x000000e2, 0x00050088, 0x00000006, 0x000000e5, 0x000000e3, 0x000000e4, 0x0006000c, 0x00000006, 0x000000e6, 0x00000001, 0x0000001b, 0x000000e5, 0x00050081, 0x00000006, 0x000000e8, 0x000000e6, 0x000000e7, 0x00050088, 0x00000006, 0x000000ea, 0x000000e8, 0x000000e9, 0x0003003e, 0x000000d8, 0x000000ea, 0x000200f9, 0x000000da, 0x000200f8, 0x000000da, 0x0004003d, 0x00000006, 0x000000eb, 0x000000d8, 0x000200fe, 0x000000eb, 0x00010038, 0x00050036, 0x00000006, 0x0000001c, 0x00000000, 0x00000008, 0x00030037, 0x00000007, 0x0000001b, 0x000200f8, 0x0000001d, 0x0004003b, 0x00000007, 0x000000ee, 0x00000007, 0x0004003b, 0x00000007, 0x000000f4, 0x00000007, 0x0004003d, 0x00000006, 0x000000ef, 0x0000001b, 0x0008000c, 0x00000006, 0x000000f0, 0x00000001, 0x0000002b, 0x000000ef, 0x00000063, 0x00000090, 0x0003003e, 0x000000ee, 0x000000f0, 0x0004003d, 0x00000006, 0x000000f1, 0x000000ee, 0x000500bc, 0x00000051, 0x000000f3, 0x000000f1, 0x000000f2, 0x000300f7, 0x000000f6, 0x00000000, 0x000400fa, 0x000000f3, 0x000000f5, 0x000000fa, 0x000200f8, 0x000000f5, 0x0004003d, 0x00000006, 0x000000f7, 0x000000ee, 0x00050085, 0x00000006, 0x000000f8, 0x000000de, 0x000000f7, 0x0006000c, 0x00000006, 0x000000f9, 0x00000001, 0x0000001f, 0x000000f8, 0x0003003e, 0x000000f4, 0x000000f9, 0x000200f9, 0x000000f6, 0x000200f8, 0x000000fa, 0x0004003d, 0x00000006, 0x000000fb, 0x000000ee, 0x00050085, 0x00000006, 0x000000fc, 0x000000e9, 0x000000fb, 0x00050083, 0x00000006, 0x000000fd, 0x000000fc, 0x000000e7, 0x0006000c, 0x00000006, 0x000000fe, 0x00000001, 0x0000001c, 0x000000fd, 0x00050085, 0x00000006, 0x000000ff, 0x000000e4, 0x000000fe, 0x00050081, 0x00000006, 0x00000100, 0x000000ff, 0x000000e2, 0x0003003e, 0x000000f4, 0x00000100, 0x000200f9, 0x000000f6, 0x000200f8, 0x000000f6, 0x0004003d, 0x00000006, 0x00000101, 0x000000f4, 0x000200fe, 0x00000101, 0x00010038, 0x00050036, 0x0000001e, 0x00000026, 0x00000000, 0x00000022, 0x00030037, 0x0000001f, 0x00000023, 0x00030037, 0x00000021, 0x00000024, 0x00030037, 0x00000007, 0x00000025, 0x000200f8, 0x00000027, 0x0004003b, 0x00000007, 0x00000110, 0x00000007, 0x0004003b, 0x00000007, 0x00000115, 0x00000007, 0x0004003b, 0x00000007, 0x00000118, 0x00000007, 0x0004003b, 0x00000007, 0x0000011c, 0x00000007, 0x0004003b, 0x00000007, 0x0000011f, 0x00000007, 0x0004003b, 0x00000007, 0x00000123, 0x00000007, 0x0004003b, 0x0000001f, 0x0000012d, 0x00000007, 0x0004003b, 0x00000007, 0x0000012e, 0x00000007, 0x0004003b, 0x00000007, 0x00000132, 0x00000007, 0x0004003b, 0x00000007, 0x00000136, 0x00000007, 0x0004003b, 0x00000007, 0x0000013b, 0x00000007, 0x0004003b, 0x00000007, 0x00000156, 0x00000007, 0x0004003b, 0x00000007, 0x0000015a, 0x00000007, 0x0004003b, 0x00000007, 0x0000015e, 0x00000007, 0x0004003d, 0x00000020, 0x00000104, 0x00000024, 0x000500aa, 0x00000051, 0x00000106, 0x00000104, 0x00000105, 0x000300f7, 0x00000108, 0x00000000, 0x000400fa, 0x00000106, 0x00000107, 0x00000108, 0x000200f8, 0x00000107, 0x0004003d, 0x0000001e, 0x00000109, 0x00000023, 0x000200fe, 0x00000109, 0x000200f8, 0x00000108, 0x0004003d, 0x00000020, 0x0000010b, 0x00000024, 0x000500aa, 0x00000051, 0x0000010d, 0x0000010b, 0x0000010c, 0x000300f7, 0x0000010f, 0x00000000, 0x000400fa, 0x0000010d, 0x0000010e, 0x0000010f, 0x000200f8, 0x0000010e, 0x00050041, 0x00000007, 0x00000113, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000114, 0x00000113, 0x0003003e, 0x00000110, 0x00000114, 0x0004003d, 0x00000006, 0x00000116, 0x00000025, 0x0003003e, 0x00000115, 0x00000116, 0x00060039, 0x00000006, 0x00000117, 0x00000012, 0x00000110, 0x00000115, 0x00050041, 0x00000007, 0x0000011a, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x0000011b, 0x0000011a, 0x0003003e, 0x00000118, 0x0000011b, 0x0004003d, 0x00000006, 0x0000011d, 0x00000025, 0x0003003e, 0x0000011c, 0x0000011d, 0x00060039, 0x00000006, 0x0000011e, 0x00000012, 0x00000118, 0x0000011c, 0x00050041, 0x00000007, 0x00000121, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000122, 0x00000121, 0x0003003e, 0x0000011f, 0x00000122, 0x0004003d, 0x00000006, 0x00000124, 0x00000025, 0x0003003e, 0x00000123, 0x00000124, 0x00060039, 0x00000006, 0x00000125, 0x00000012, 0x0000011f, 0x00000123, 0x00060050, 0x0000001e, 0x00000126, 0x00000117, 0x0000011e, 0x00000125, 0x000200fe, 0x00000126, 0x000200f8, 0x0000010f, 0x0004003d, 0x00000020, 0x00000128, 0x00000024, 0x000500aa, 0x00000051, 0x0000012a, 0x00000128, 0x00000129, 0x000300f7, 0x0000012c, 0x00000000, 0x000400fa, 0x0000012a, 0x0000012b, 0x0000012c, 0x000200f8, 0x0000012b, 0x00050041, 0x00000007, 0x0000012f, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000130, 0x0000012f, 0x0003003e, 0x0000012e, 0x00000130, 0x00050039, 0x00000006, 0x00000131, 0x00000019, 0x0000012e, 0x00050041, 0x00000007, 0x00000133, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x00000134, 0x00000133, 0x0003003e, 0x00000132, 0x00000134, 0x00050039, 0x00000006, 0x00000135, 0x00000019, 0x00000132, 0x00050041, 0x00000007, 0x00000137, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000138, 0x00000137, 0x0003003e, 0x00000136, 0x00000138, 0x00050039, 0x00000006, 0x00000139, 0x00000019, 0x00000136, 0x00060050, 0x0000001e, 0x0000013a, 0x00000131, 0x00000135, 0x00000139, 0x0003003e, 0x0000012d, 0x0000013a, 0x00050041, 0x00000007, 0x0000013d, 0x0000012d, 0x00000112, 0x0004003d, 0x00000006, 0x0000013e, 0x0000013d, 0x00050085, 0x00000006, 0x0000013f, 0x0000013c, 0x0000013e, 0x00050041, 0x00000007, 0x00000141, 0x0000012d, 0x00000119, 0x0004003d, 0x00000006, 0x00000142, 0x00000141, 0x00050085, 0x00000006, 0x00000143, 0x00000140, 0x00000142, 0x00050081, 0x00000006, 0x00000144, 0x0000013f, 0x00000143, 0x00050041, 0x00000007, 0x00000146, 0x0000012d, 0x00000120, 0x0004003d, 0x00000006, 0x00000147, 0x00000146, 0x00050085, 0x00000006, 0x00000148, 0x00000145, 0x00000147, 0x00050081, 0x00000006, 0x00000149, 0x00000144, 0x00000148, 0x0007000c, 0x00000006, 0x0000014a, 0x00000001, 0x00000028, 0x00000149, 0x000000a6, 0x0003003e, 0x0000013b, 0x0000014a, 0x0004003d, 0x0000001e, 0x0000014b, 0x0000012d, 0x0004003d, 0x00000006, 0x0000014c, 0x0000013b, 0x0007000c, 0x00000006, 0x0000014e, 0x00000001, 0x0000001a, 0x0000014c, 0x0000014d, 0x0004003d, 0x00000006, 0x00000150, 0x00000025, 0x0007000c, 0x00000006, 0x00000151, 0x00000001, 0x00000028, 0x00000150, 0x000000b2, 0x00050088, 0x00000006, 0x00000152, 0x0000014f, 0x00000151, 0x00050085, 0x00000006, 0x00000153, 0x0000014e, 0x00000152, 0x0005008e, 0x0000001e, 0x00000154, 0x0000014b, 0x00000153, 0x000200fe, 0x00000154, 0x000200f8, 0x0000012c, 0x00050041, 0x00000007, 0x00000157, 0x00000023, 0x00000112, 0x0004003d, 0x00000006, 0x00000158, 0x00000157, 0x0003003e, 0x00000156, 0x00000158, 0x00050039, 0x00000006, 0x00000159, 0x0000000a, 0x00000156, 0x00050041, 0x00000007, 0x0000015b, 0x00000023, 0x00000119, 0x0004003d, 0x00000006, 0x0000015c, 0x0000015b, 0x0003003e, 0x0000015a, 0x0000015c, 0x00050039, 0x00000006, 0x0000015d, 0x0000000a, 0x0000015a, 0x00050041, 0x00000007, 0x0000015f, 0x00000023, 0x00000120, 0x0004003d, 0x00000006, 0x00000160, 0x0000015f, 0x0003003e, 0x0000015e, 0x00000160, 0x00050039, 0x00000006, 0x00000161, 0x0000000a, 0x0000015e, 0x00060050, 0x0000001e, 0x00000162, 0x00000159, 0x0000015d, 0x00000161, 0x000200fe, 0x00000162, 0x00010038, 0x00050036, 0x0000001e, 0x0000002b, 0x00000000, 0x00000022, 0x00030037, 0x0000001f, 0x00000028, 0x00030037, 0x00000021, 0x00000029, 0x00030037, 0x00000007, 0x0000002a, 0x000200f8, 0x0000002c, 0x0004003b, 0x00000007, 0x0000016f, 0x00000007, 0x0004003b, 0x00000007, 0x00000172, 0x00000007, 0x0004003b, 0x00000007, 0x00000175, 0x00000007, 0x0004003b, 0x00000007, 0x00000178, 0x00000007, 0x0004003b, 0x00000007, 0x0000017b, 0x00000007, 0x0004003b, 0x00000007, 0x0000017e, 0x00000007, 0x0004003b, 0x00000007, 0x00000187, 0x00000007, 0x0004003b, 0x0000001f, 0x0000018b, 0x00000007, 0x0004003b, 0x00000007, 0x00000191, 0x00000007, 0x0004003b, 0x00000007, 0x000001a3, 0x00000007, 0x0004003b, 0x00000007, 0x000001ab, 0x00000007, 0x0004003b, 0x00000007, 0x000001b1, 0x00000007, 0x0004003b, 0x00000007, 0x000001b7, 0x00000007, 0x0004003b, 0x00000007, 0x000001bb, 0x00000007, 0x0004003b, 0x00000007, 0x000001bf, 0x00000007, 0x0004003b, 0x00000007, 0x000001c3, 0x00000007, 0x0004003d, 0x00000020, 0x00000165, 0x00000029, 0x000500aa, 0x00000051, 0x00000166, 0x00000165, 0x00000105, 0x000300f7, 0x00000168, 0x00000000, 0x000400fa, 0x00000166, 0x00000167, 0x00000168, 0x000200f8, 0x00000167, 0x0004003d, 0x0000001e, 0x00000169, 0x00000028, 0x000200fe, 0x00000169, 0x000200f8, 0x00000168, 0x0004003d, 0x00000020, 0x0000016b, 0x00000029, 0x000500aa, 0x00000051, 0x0000016c, 0x0000016b, 0x0000010c, 0x000300f7, 0x0000016e, 0x00000000, 0x000400fa, 0x0000016c, 0x0000016d, 0x0000016e, 0x000200f8, 0x0000016d, 0x00050041, 0x00000007, 0x00000170, 0x00000028, 0x00000112, 0x0004003d, 0x00000006, 0x00000171, 0x00000170, 0x0003003e, 0x0000016f, 0x00000171, 0x0004003d, 0x00000006, 0x00000173, 0x0000002a, 0x0003003e, 0x00000172, 0x00000173, 0x00060039, 0x00000006, 0x00000174, 0x00000016, 0x0000016f, 0x00000172, 0x00050041, 0x00000007, 0x00000176, 0x00000028, 0x00000119, 0x0004003d, 0x00000006, 0x00000177, 0x00000176, 0x0003003e, 0x00000175, 0x00000177, 0x0004003d, 0x00000006, 0x00000179, 0x0000002a, 0x0003003e, 0x00000178, 0x00000179, 0x00060039, 0x00000006, 0x0000017a, 0x00000016, 0x00000175, 0x00000178, 0x00050041, 0x00000007, 0x0000017c, 0x00000028, 0x00000120, 0x0004003d, 0x00000006, 0x0000017d, 0x0000017c, 0x0003003e, 0x0000017b, 0x0000017d, 0x0004003d, 0x00000006, 0x0000017f, 0x0000002a, 0x0003003e, 0x0000017e, 0x0000017f, 0x00060039, 0x00000006, 0x00000180, 0x00000016, 0x0000017b, 0x0000017e, 0x00060050, 0x0000001e, 0x00000181, 0x00000174, 0x0000017a, 0x00000180, 0x000200fe, 0x00000181, 0x000200f8, 0x0000016e, 0x0004003d, 0x00000020, 0x00000183, 0x00000029, 0x000500aa, 0x00000051, 0x00000184, 0x00000183, 0x00000129, 0x000300f7, 0x00000186, 0x00000000, 0x000400fa, 0x00000184, 0x00000185, 0x00000186, 0x000200f8, 0x00000185, 0x0004003d, 0x00000006, 0x00000188, 0x0000002a, 0x0007000c, 0x00000006, 0x00000189, 0x00000001, 0x00000028, 0x00000188, 0x000000b2, 0x00050088, 0x00000006, 0x0000018a, 0x00000189, 0x0000014f, 0x0003003e, 0x00000187, 0x0000018a, 0x0004003d, 0x0000001e, 0x0000018c, 0x00000028, 0x0004003d, 0x00000006, 0x0000018d, 0x00000187, 0x0005008e, 0x0000001e, 0x0000018e, 0x0000018c, 0x0000018d, 0x0007000c, 0x0000001e, 0x00000190, 0x00000001, 0x00000028, 0x0000018e, 0x0000018f, 0x0003003e, 0x0000018b, 0x00000190, 0x00050041, 0x00000007, 0x00000192, 0x0000018b, 0x00000112, 0x0004003d, 0x00000006, 0x00000193, 0x00000192, 0x00050085, 0x00000006, 0x00000194, 0x0000013c, 0x00000193, 0x00050041, 0x00000007, 0x00000195, 0x0000018b, 0x00000119, 0x0004003d, 0x00000006, 0x00000196, 0x00000195, 0x00050085, 0x00000006, 0x00000197, 0x00000140, 0x00000196, 0x00050081, 0x00000006, 0x00000198, 0x00000194, 0x00000197, 0x00050041, 0x00000007, 0x00000199, 0x0000018b, 0x00000120, 0x0004003d, 0x00000006, 0x0000019a, 0x00000199, 0x00050085, 0x00000006, 0x0000019b, 0x00000145, 0x0000019a, 0x00050081, 0x00000006, 0x0000019c, 0x00000198, 0x0000019b, 0x0003003e, 0x00000191, 0x0000019c, 0x0004003d, 0x00000006, 0x0000019d, 0x00000191, 0x000500bc, 0x00000051, 0x0000019f, 0x0000019d, 0x0000019e, 0x000300f7, 0x000001a1, 0x00000000, 0x000400fa, 0x0000019f, 0x000001a0, 0x000001a1, 0x000200f8, 0x000001a0, 0x000200fe, 0x0000018f, 0x000200f8, 0x000001a1, 0x0004003d, 0x00000006, 0x000001a4, 0x00000191, 0x0007000c, 0x00000006, 0x000001a6, 0x00000001, 0x0000001a, 0x000001a4, 0x000001a5, 0x0003003e, 0x000001a3, 0x000001a6, 0x00050041, 0x00000007, 0x000001a7, 0x0000018b, 0x00000112, 0x0004003d, 0x00000006, 0x000001a8, 0x000001a7, 0x0004003d, 0x00000006, 0x000001a9, 0x000001a3, 0x00050085, 0x00000006, 0x000001aa, 0x000001a8, 0x000001a9, 0x0003003e, 0x000001ab, 0x000001aa, 0x00050039, 0x00000006, 0x000001ac, 0x0000001c, 0x000001ab, 0x00050041, 0x00000007, 0x000001ad, 0x0000018b, 0x00000119, 0x0004003d, 0x00000006, 0x000001ae, 0x000001ad, 0x0004003d, 0x00000006, 0x000001af, 0x000001a3, 0x00050085, 0x00000006, 0x000001b0, 0x000001ae, 0x000001af, 0x0003003e, 0x000001b1, 0x000001b0, 0x00050039, 0x00000006, 0x000001b2, 0x0000001c, 0x000001b1, 0x00050041, 0x00000007, 0x000001b3, 0x0000018b, 0x00000120, 0x0004003d, 0x00000006, 0x000001b4, 0x000001b3, 0x0004003d, 0x00000006, 0x000001b5, 0x000001a3, 0x00050085, 0x00000006, 0x000001b6, 0x000001b4, 0x000001b5, 0x0003003e, 0x000001b7, 0x000001b6, 0x00050039, 0x00000006, 0x000001b8, 0x0000001c, 0x000001b7, 0x00060050, 0x0000001e, 0x000001b9, 0x000001ac, 0x000001b2, 0x000001b8, 0x000200fe, 0x000001b9, 0x000200f8, 0x00000186, 0x00050041, 0x00000007, 0x000001bc, 0x00000028, 0x00000112, 0x0004003d, 0x00000006, 0x000001bd, 0x000001bc, 0x0003003e, 0x000001bb, 0x000001bd, 0x00050039, 0x00000006, 0x000001be, 0x0000000d, 0x000001bb, 0x00050041, 0x00000007, 0x000001c0, 0x00000028, 0x00000119, 0x0004003d, 0x00000006, 0x000001c1, 0x000001c0, 0x0003003e, 0x000001bf, 0x000001c1, 0x00050039, 0x00000006, 0x000001c2, 0x0000000d, 0x000001bf, 0x00050041, 0x00000007, 0x000001c4, 0x00000028, 0x00000120, 0x0004003d, 0x00000006, 0x000001c5, 0x000001c4, 0x0003003e, 0x000001c3, 0x000001c5, 0x00050039, 0x00000006, 0x000001c6, 0x0000000d, 0x000001c3, 0x00060050, 0x0000001e, 0x000001c7, 0x000001be, 0x000001c2, 0x000001c6, 0x000200fe, 0x000001c7, 0x00010038, 0x00050036, 0x0000001e, 0x0000002f, 0x00000000, 0x0000002d, 0x00030037, 0x0000001f, 0x0000002e, 0x000200f8, 0x00000030, 0x0004003b, 0x0000001f, 0x000001ca, 0x00000007, 0x0004003b, 0x00000007, 0x000001cd, 0x00000007, 0x0004003b, 0x00000007, 0x000001dd, 0x00000007, 0x0004003d, 0x0000001e, 0x000001cb, 0x0000002e, 0x0007000c, 0x0000001e, 0x000001cc, 0x00000001, 0x00000028, 0x000001cb, 0x0000018f, 0x0003003e, 0x000001ca, 0x000001cc, 0x00050041, 0x00000007, 0x000001ce, 0x000001ca, 0x00000112, 0x0004003d, 0x00000006, 0x000001cf, 0x000001ce, 0x00050041, 0x00000007, 0x000001d0, 0x000001ca, 0x00000119, 0x0004003d, 0x00000006, 0x000001d1, 0x000001d0, 0x00050041, 0x00000007, 0x000001d2, 0x000001ca, 0x00000120, 0x0004003d, 0x00000006, 0x000001d3, 0x000001d2, 0x0007000c, 0x00000006, 0x000001d4, 0x00000001, 0x00000028, 0x000001d1, 0x000001d3, 0x0007000c, 0x00000006, 0x000001d5, 0x00000001, 0x00000028, 0x000001cf, 0x000001d4, 0x0003003e, 0x000001cd, 0x000001d5, 0x0004003d, 0x00000006, 0x000001d6, 0x000001cd, 0x000500bc, 0x00000051, 0x000001d8, 0x000001d6, 0x000001d7, 0x000300f7, 0x000001da, 0x00000000, 0x000400fa, 0x000001d8, 0x000001d9, 0x000001da, 0x000200f8, 0x000001d9, 0x0004003d, 0x0000001e, 0x000001db, 0x000001ca, 0x000200fe, 0x000001db, 0x000200f8, 0x000001da, 0x0004003d, 0x00000006, 0x000001df, 0x000001cd, 0x00050083, 0x00000006, 0x000001e0, 0x000001df, 0x000001d7, 0x0004003d, 0x00000006, 0x000001e1, 0x000001cd, 0x00050083, 0x00000006, 0x000001e2, 0x000001e1, 0x000000d6, 0x00050088, 0x00000006, 0x000001e3, 0x000001e0, 0x000001e2, 0x00050085, 0x00000006, 0x000001e4, 0x000001de, 0x000001e3, 0x00050081, 0x00000006, 0x000001e5, 0x000001d7, 0x000001e4, 0x0003003e, 0x000001dd, 0x000001e5, 0x0004003d, 0x0000001e, 0x000001e6, 0x000001ca, 0x0004003d, 0x00000006, 0x000001e7, 0x000001dd, 0x0004003d, 0x00000006, 0x000001e8, 0x000001cd, 0x00050088, 0x00000006, 0x000001e9, 0x000001e7, 0x000001e8, 0x0005008e, 0x0000001e, 0x000001ea, 0x000001e6, 0x000001e9, 0x000200fe, 0x000001ea, 0x00010038, 0x00050036, 0x0000001e, 0x00000035, 0x00000000, 0x00000031, 0x00030037, 0x0000001f, 0x00000032, 0x00030037, 0x00000021, 0x00000033, 0x00030037, 0x00000021, 0x00000034, 0x000200f8, 0x00000036, 0x0004003b, 0x00000021, 0x000001ed, 0x00000007, 0x0004003b, 0x00000021, 0x000001f3, 0x00000007, 0x0004003b, 0x0000001f, 0x000001ff, 0x00000007, 0x0004003d, 0x00000020, 0x000001ee, 0x00000033, 0x000500aa, 0x00000051, 0x000001ef, 0x000001ee, 0x00000105, 0x0004003d, 0x00000020, 0x000001f1, 0x00000033, 0x000600a9, 0x00000020, 0x000001f2, 0x000001ef, 0x000001f0, 0x000001f1, 0x0003003e, 0x000001ed, 0x000001f2, 0x0004003d, 0x00000020, 0x000001f4, 0x00000034, 0x000500aa, 0x00000051, 0x000001f5, 0x000001f4, 0x00000105, 0x0004003d, 0x00000020, 0x000001f6, 0x00000034, 0x000600a9, 0x00000020, 0x000001f7, 0x000001f5, 0x000001f0, 0x000001f6, 0x0003003e, 0x000001f3, 0x000001f7, 0x0004003d, 0x00000020, 0x000001f8, 0x000001ed, 0x0004003d, 0x00000020, 0x000001f9, 0x000001f3, 0x000500aa, 0x00000051, 0x000001fa, 0x000001f8, 0x000001f9, 0x000300f7, 0x000001fc, 0x00000000, 0x000400fa, 0x000001fa, 0x000001fb, 0x000001fc, 0x000200f8, 0x000001fb, 0x0004003d, 0x0000001e, 0x000001fd, 0x00000032, 0x000200fe, 0x000001fd, 0x000200f8, 0x000001fc, 0x0004003d, 0x0000001e, 0x00000200, 0x00000032, 0x0003003e, 0x000001ff, 0x00000200, 0x0004003d, 0x00000020, 0x00000201, 0x000001ed, 0x000500aa, 0x00000051, 0x00000202, 0x00000201, 0x0000010c, 0x000300f7, 0x00000204, 0x00000000, 0x000400fa, 0x00000202, 0x00000203, 0x00000226, 0x000200f8, 0x00000203, 0x00050041, 0x00000007, 0x00000206, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000207, 0x00000206, 0x00050085, 0x00000006, 0x00000208, 0x00000205, 0x00000207, 0x00050041, 0x00000007, 0x0000020a, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000020b, 0x0000020a, 0x00050085, 0x00000006, 0x0000020c, 0x00000209, 0x0000020b, 0x00050083, 0x00000006, 0x0000020d, 0x00000208, 0x0000020c, 0x00050041, 0x00000007, 0x0000020f, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000210, 0x0000020f, 0x00050085, 0x00000006, 0x00000211, 0x0000020e, 0x00000210, 0x00050041, 0x00000007, 0x00000213, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x00000214, 0x00000213, 0x00050085, 0x00000006, 0x00000215, 0x00000212, 0x00000214, 0x00050081, 0x00000006, 0x00000216, 0x00000211, 0x00000215, 0x00050041, 0x00000007, 0x00000218, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000219, 0x00000218, 0x00050085, 0x00000006, 0x0000021a, 0x00000217, 0x00000219, 0x00050041, 0x00000007, 0x0000021c, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000021d, 0x0000021c, 0x00050085, 0x00000006, 0x0000021e, 0x0000021b, 0x0000021d, 0x00050083, 0x00000006, 0x0000021f, 0x0000021a, 0x0000021e, 0x00050041, 0x00000007, 0x00000221, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000222, 0x00000221, 0x00050085, 0x00000006, 0x00000223, 0x00000220, 0x00000222, 0x00050081, 0x00000006, 0x00000224, 0x0000021f, 0x00000223, 0x00060050, 0x0000001e, 0x00000225, 0x0000020d, 0x00000216, 0x00000224, 0x0003003e, 0x000001ff, 0x00000225, 0x000200f9, 0x00000204, 0x000200f8, 0x00000226, 0x0004003d, 0x00000020, 0x00000227, 0x000001ed, 0x000500aa, 0x00000051, 0x00000228, 0x00000227, 0x00000129, 0x000300f7, 0x0000022a, 0x00000000, 0x000400fa, 0x00000228, 0x00000229, 0x0000022a, 0x000200f8, 0x00000229, 0x00050041, 0x00000007, 0x0000022c, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x0000022d, 0x0000022c, 0x00050085, 0x00000006, 0x0000022e, 0x0000022b, 0x0000022d, 0x00050041, 0x00000007, 0x00000230, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x00000231, 0x00000230, 0x00050085, 0x00000006, 0x00000232, 0x0000022f, 0x00000231, 0x00050083, 0x00000006, 0x00000233, 0x0000022e, 0x00000232, 0x00050041, 0x00000007, 0x00000235, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000236, 0x00000235, 0x00050085, 0x00000006, 0x00000237, 0x00000234, 0x00000236, 0x00050083, 0x00000006, 0x00000238, 0x00000233, 0x00000237, 0x00050041, 0x00000007, 0x0000023a, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x0000023b, 0x0000023a, 0x00050085, 0x00000006, 0x0000023c, 0x00000239, 0x0000023b, 0x00050041, 0x00000007, 0x0000023e, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000023f, 0x0000023e, 0x00050085, 0x00000006, 0x00000240, 0x0000023d, 0x0000023f, 0x00050081, 0x00000006, 0x00000241, 0x0000023c, 0x00000240, 0x00050041, 0x00000007, 0x00000243, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000244, 0x00000243, 0x00050085, 0x00000006, 0x00000245, 0x00000242, 0x00000244, 0x00050083, 0x00000006, 0x00000246, 0x00000241, 0x00000245, 0x00050041, 0x00000007, 0x00000248, 0x00000032, 0x00000112, 0x0004003d, 0x00000006, 0x00000249, 0x00000248, 0x00050085, 0x00000006, 0x0000024a, 0x00000247, 0x00000249, 0x00050041, 0x00000007, 0x0000024c, 0x00000032, 0x00000119, 0x0004003d, 0x00000006, 0x0000024d, 0x0000024c, 0x00050085, 0x00000006, 0x0000024e, 0x0000024b, 0x0000024d, 0x00050083, 0x00000006, 0x0000024f, 0x0000024a, 0x0000024e, 0x00050041, 0x00000007, 0x00000251, 0x00000032, 0x00000120, 0x0004003d, 0x00000006, 0x00000252, 0x00000251, 0x00050085, 0x00000006, 0x00000253, 0x00000250, 0x00000252, 0x00050081, 0x00000006, 0x00000254, 0x0000024f, 0x00000253, 0x00060050, 0x0000001e, 0x00000255, 0x00000238, 0x00000246, 0x00000254, 0x0003003e, 0x000001ff, 0x00000255, 0x000200f9, 0x0000022a, 0x000200f8, 0x0000022a, 0x000200f9, 0x00000204, 0x000200f8, 0x00000204, 0x0004003d, 0x00000020, 0x00000256, 0x000001f3, 0x000500aa, 0x00000051, 0x00000257, 0x00000256, 0x0000010c, 0x000300f7, 0x00000259, 0x00000000, 0x000400fa, 0x00000257, 0x00000258, 0x00000259, 0x000200f8, 0x00000258, 0x00050041, 0x00000007, 0x0000025b, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000025c, 0x0000025b, 0x00050085, 0x00000006, 0x0000025d, 0x0000025a, 0x0000025c, 0x00050041, 0x00000007, 0x0000025f, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000260, 0x0000025f, 0x00050085, 0x00000006, 0x00000261, 0x0000025e, 0x00000260, 0x00050081, 0x00000006, 0x00000262, 0x0000025d, 0x00000261, 0x00050041, 0x00000007, 0x00000264, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000265, 0x00000264, 0x00050085, 0x00000006, 0x00000266, 0x00000263, 0x00000265, 0x00050041, 0x00000007, 0x00000268, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000269, 0x00000268, 0x00050085, 0x00000006, 0x0000026a, 0x00000267, 0x00000269, 0x00050081, 0x00000006, 0x0000026b, 0x00000266, 0x0000026a, 0x00050041, 0x00000007, 0x0000026d, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000026e, 0x0000026d, 0x00050085, 0x00000006, 0x0000026f, 0x0000026c, 0x0000026e, 0x00050041, 0x00000007, 0x00000271, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000272, 0x00000271, 0x00050085, 0x00000006, 0x00000273, 0x00000270, 0x00000272, 0x00050081, 0x00000006, 0x00000274, 0x0000026f, 0x00000273, 0x00050041, 0x00000007, 0x00000276, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x00000277, 0x00000276, 0x00050085, 0x00000006, 0x00000278, 0x00000275, 0x00000277, 0x00050081, 0x00000006, 0x00000279, 0x00000274, 0x00000278, 0x00060050, 0x0000001e, 0x0000027a, 0x00000262, 0x0000026b, 0x00000279, 0x000200fe, 0x0000027a, 0x000200f8, 0x00000259, 0x0004003d, 0x00000020, 0x0000027c, 0x000001f3, 0x000500aa, 0x00000051, 0x0000027d, 0x0000027c, 0x00000129, 0x000300f7, 0x0000027f, 0x00000000, 0x000400fa, 0x0000027d, 0x0000027e, 0x0000027f, 0x000200f8, 0x0000027e, 0x00050041, 0x00000007, 0x00000281, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000282, 0x00000281, 0x00050085, 0x00000006, 0x00000283, 0x00000280, 0x00000282, 0x00050041, 0x00000007, 0x00000285, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000286, 0x00000285, 0x00050085, 0x00000006, 0x00000287, 0x00000284, 0x00000286, 0x00050081, 0x00000006, 0x00000288, 0x00000283, 0x00000287, 0x00050041, 0x00000007, 0x0000028a, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x0000028b, 0x0000028a, 0x00050085, 0x00000006, 0x0000028c, 0x00000289, 0x0000028b, 0x00050081, 0x00000006, 0x0000028d, 0x00000288, 0x0000028c, 0x00050041, 0x00000007, 0x0000028f, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x00000290, 0x0000028f, 0x00050085, 0x00000006, 0x00000291, 0x0000028e, 0x00000290, 0x00050041, 0x00000007, 0x00000293, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x00000294, 0x00000293, 0x00050085, 0x00000006, 0x00000295, 0x00000292, 0x00000294, 0x00050081, 0x00000006, 0x00000296, 0x00000291, 0x00000295, 0x00050041, 0x00000007, 0x00000298, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x00000299, 0x00000298, 0x00050085, 0x00000006, 0x0000029a, 0x00000297, 0x00000299, 0x00050081, 0x00000006, 0x0000029b, 0x00000296, 0x0000029a, 0x00050041, 0x00000007, 0x0000029d, 0x000001ff, 0x00000112, 0x0004003d, 0x00000006, 0x0000029e, 0x0000029d, 0x00050085, 0x00000006, 0x0000029f, 0x0000029c, 0x0000029e, 0x00050041, 0x00000007, 0x000002a1, 0x000001ff, 0x00000119, 0x0004003d, 0x00000006, 0x000002a2, 0x000002a1, 0x00050085, 0x00000006, 0x000002a3, 0x000002a0, 0x000002a2, 0x00050081, 0x00000006, 0x000002a4, 0x0000029f, 0x000002a3, 0x00050041, 0x00000007, 0x000002a6, 0x000001ff, 0x00000120, 0x0004003d, 0x00000006, 0x000002a7, 0x000002a6, 0x00050085, 0x00000006, 0x000002a8, 0x000002a5, 0x000002a7, 0x00050081, 0x00000006, 0x000002a9, 0x000002a4, 0x000002a8, 0x00060050, 0x0000001e, 0x000002aa, 0x0000028d, 0x0000029b, 0x000002a9, 0x000200fe, 0x000002aa, 0x000200f8, 0x0000027f, 0x0004003d, 0x0000001e, 0x000002ac, 0x000001ff, 0x000200fe, 0x000002ac, 0x00010038, 0x00050036, 0x0000001e, 0x0000003f, 0x00000000, 0x00000037, 0x00030037, 0x0000001f, 0x00000038, 0x00030037, 0x00000021, 0x00000039, 0x00030037, 0x00000021, 0x0000003a, 0x00030037, 0x00000021, 0x0000003b, 0x00030037, 0x00000021, 0x0000003c, 0x00030037, 0x00000007, 0x0000003d, 0x00030037, 0x00000007, 0x0000003e, 0x000200f8, 0x00000040, 0x0004003b, 0x0000001f, 0x000002e6, 0x00000007, 0x0004003b, 0x0000001f, 0x000002ec, 0x00000007, 0x0004003b, 0x0000001f, 0x000002f5, 0x00000007, 0x0004003b, 0x0000001f, 0x000002f6, 0x00000007, 0x0004003b, 0x00000021, 0x000002f8, 0x00000007, 0x0004003b, 0x00000007, 0x000002fa, 0x00000007, 0x0004003b, 0x0000001f, 0x000002fd, 0x00000007, 0x0004003b, 0x0000001f, 0x000002fe, 0x00000007, 0x0004003b, 0x00000021, 0x00000300, 0x00000007, 0x0004003b, 0x00000021, 0x00000302, 0x00000007, 0x0004003b, 0x0000001f, 0x00000324, 0x00000007, 0x0004003b, 0x0000001f, 0x00000332, 0x00000007, 0x0004003b, 0x00000021, 0x00000334, 0x00000007, 0x0004003b, 0x00000007, 0x00000336, 0x00000007, 0x0004003d, 0x00000020, 0x000002af, 0x00000039, 0x000500b3, 0x00000051, 0x000002b0, 0x000002af, 0x00000105, 0x0004003d, 0x00000020, 0x000002b1, 0x0000003b, 0x000500b3, 0x00000051, 0x000002b2, 0x000002b1, 0x00000105, 0x000500a7, 0x00000051, 0x000002b3, 0x000002b0, 0x000002b2, 0x0004003d, 0x00000020, 0x000002b4, 0x0000003a, 0x000500aa, 0x00000051, 0x000002b5, 0x000002b4, 0x000001f0, 0x000500a7, 0x00000051, 0x000002b6, 0x000002b3, 0x000002b5, 0x0004003d, 0x00000020, 0x000002b7, 0x0000003c, 0x000500aa, 0x00000051, 0x000002b8, 0x000002b7, 0x000001f0, 0x000500a7, 0x00000051, 0x000002b9, 0x000002b6, 0x000002b8, 0x0004003d, 0x00000006, 0x000002ba, 0x0000003e, 0x000500bc, 0x00000051, 0x000002bc, 0x000002ba, 0x000002bb, 0x000500a7, 0x00000051, 0x000002bd, 0x000002b9, 0x000002bc, 0x000300f7, 0x000002bf, 0x00000000, 0x000400fa, 0x000002bd, 0x000002be, 0x000002bf, 0x000200f8, 0x000002be, 0x00050041, 0x00000007, 0x000002c0, 0x00000038, 0x00000112, 0x0004003d, 0x00000006, 0x000002c1, 0x000002c0, 0x000500be, 0x00000051, 0x000002c2, 0x000002c1, 0x00000063, 0x000200f9, 0x000002bf, 0x000200f8, 0x000002bf, 0x000700f5, 0x00000051, 0x000002c3, 0x000002bd, 0x00000040, 0x000002c2, 0x000002be, 0x000300f7, 0x000002c5, 0x00000000, 0x000400fa, 0x000002c3, 0x000002c4, 0x000002c5, 0x000200f8, 0x000002c4, 0x00050041, 0x00000007, 0x000002c6, 0x00000038, 0x00000112, 0x0004003d, 0x00000006, 0x000002c7, 0x000002c6, 0x000500bc, 0x00000051, 0x000002c8, 0x000002c7, 0x00000090, 0x000200f9, 0x000002c5, 0x000200f8, 0x000002c5, 0x000700f5, 0x00000051, 0x000002c9, 0x000002c3, 0x000002bf, 0x000002c8, 0x000002c4, 0x000300f7, 0x000002cb, 0x00000000, 0x000400fa, 0x000002c9, 0x000002ca, 0x000002cb, 0x000200f8, 0x000002ca, 0x00050041, 0x00000007, 0x000002cc, 0x00000038, 0x00000119, 0x0004003d, 0x00000006, 0x000002cd, 0x000002cc, 0x000500be, 0x00000051, 0x000002ce, 0x000002cd, 0x00000063, 0x000200f9, 0x000002cb, 0x000200f8, 0x000002cb, 0x000700f5, 0x00000051, 0x000002cf, 0x000002c9, 0x000002c5, 0x000002ce, 0x000002ca, 0x000300f7, 0x000002d1, 0x00000000, 0x000400fa, 0x000002cf, 0x000002d0, 0x000002d1, 0x000200f8, 0x000002d0, 0x00050041, 0x00000007, 0x000002d2, 0x00000038, 0x00000119, 0x0004003d, 0x00000006, 0x000002d3, 0x000002d2, 0x000500bc, 0x00000051, 0x000002d4, 0x000002d3, 0x00000090, 0x000200f9, 0x000002d1, 0x000200f8, 0x000002d1, 0x000700f5, 0x00000051, 0x000002d5, 0x000002cf, 0x000002cb, 0x000002d4, 0x000002d0, 0x000300f7, 0x000002d7, 0x00000000, 0x000400fa, 0x000002d5, 0x000002d6, 0x000002d7, 0x000200f8, 0x000002d6, 0x00050041, 0x00000007, 0x000002d8, 0x00000038, 0x00000120, 0x0004003d, 0x00000006, 0x000002d9, 0x000002d8, 0x000500be, 0x00000051, 0x000002da, 0x000002d9, 0x00000063, 0x000200f9, 0x000002d7, 0x000200f8, 0x000002d7, 0x000700f5, 0x00000051, 0x000002db, 0x000002d5, 0x000002d1, 0x000002da, 0x000002d6, 0x000300f7, 0x000002dd, 0x00000000, 0x000400fa, 0x000002db, 0x000002dc, 0x000002dd, 0x000200f8, 0x000002dc, 0x00050041, 0x00000007, 0x000002de, 0x00000038, 0x00000120, 0x0004003d, 0x00000006, 0x000002df, 0x000002de, 0x000500bc, 0x00000051, 0x000002e0, 0x000002df, 0x00000090, 0x000200f9, 0x000002dd, 0x000200f8, 0x000002dd, 0x000700f5, 0x00000051, 0x000002e1, 0x000002db, 0x000002d7, 0x000002e0, 0x000002dc, 0x000300f7, 0x000002e3, 0x00000000, 0x000400fa, 0x000002e1, 0x000002e2, 0x000002e3, 0x000200f8, 0x000002e2, 0x0004003d, 0x0000001e, 0x000002e4, 0x00000038, 0x000200fe, 0x000002e4, 0x000200f8, 0x000002e3, 0x0004003d, 0x00000020, 0x000002e7, 0x0000003a, 0x000500aa, 0x00000051, 0x000002e8, 0x000002e7, 0x0000010c, 0x0004003d, 0x00000020, 0x000002e9, 0x0000003a, 0x000500aa, 0x00000051, 0x000002ea, 0x000002e9, 0x00000129, 0x000500a6, 0x00000051, 0x000002eb, 0x000002e8, 0x000002ea, 0x000300f7, 0x000002ee, 0x00000000, 0x000400fa, 0x000002eb, 0x000002ed, 0x000002f2, 0x000200f8, 0x000002ed, 0x0004003d, 0x0000001e, 0x000002ef, 0x00000038, 0x0008000c, 0x0000001e, 0x000002f1, 0x00000001, 0x0000002b, 0x000002ef, 0x0000018f, 0x000002f0, 0x0003003e, 0x000002ec, 0x000002f1, 0x000200f9, 0x000002ee, 0x000200f8, 0x000002f2, 0x0004003d, 0x0000001e, 0x000002f3, 0x00000038, 0x0003003e, 0x000002ec, 0x000002f3, 0x000200f9, 0x000002ee, 0x000200f8, 0x000002ee, 0x0004003d, 0x0000001e, 0x000002f4, 0x000002ec, 0x0003003e, 0x000002e6, 0x000002f4, 0x0004003d, 0x0000001e, 0x000002f7, 0x000002e6, 0x0003003e, 0x000002f6, 0x000002f7, 0x0004003d, 0x00000020, 0x000002f9, 0x0000003a, 0x0003003e, 0x000002f8, 0x000002f9, 0x0004003d, 0x00000006, 0x000002fb, 0x0000003d, 0x0003003e, 0x000002fa, 0x000002fb, 0x00070039, 0x0000001e, 0x000002fc, 0x00000026, 0x000002f6, 0x000002f8, 0x000002fa, 0x0003003e, 0x000002f5, 0x000002fc, 0x0004003d, 0x0000001e, 0x000002ff, 0x000002f5, 0x0003003e, 0x000002fe, 0x000002ff, 0x0004003d, 0x00000020, 0x00000301, 0x00000039, 0x0003003e, 0x00000300, 0x00000301, 0x0004003d, 0x00000020, 0x00000303, 0x0000003b, 0x0003003e, 0x00000302, 0x00000303, 0x00070039, 0x0000001e, 0x00000304, 0x00000035, 0x000002fe, 0x00000300, 0x00000302, 0x0003003e, 0x000002fd, 0x00000304, 0x0004003d, 0x00000006, 0x00000305, 0x0000003e, 0x000500bc, 0x00000051, 0x00000306, 0x00000305, 0x000002bb, 0x000300f7, 0x00000308, 0x00000000, 0x000400fa, 0x00000306, 0x00000307, 0x00000308, 0x000200f8, 0x00000307, 0x0004003d, 0x00000020, 0x00000309, 0x0000003a, 0x000500aa, 0x00000051, 0x0000030a, 0x00000309, 0x0000010c, 0x0004003d, 0x00000020, 0x0000030b, 0x0000003a, 0x000500aa, 0x00000051, 0x0000030c, 0x0000030b, 0x00000129, 0x000500a6, 0x00000051, 0x0000030d, 0x0000030a, 0x0000030c, 0x000400a8, 0x00000051, 0x0000030e, 0x0000030d, 0x000300f7, 0x00000310, 0x00000000, 0x000400fa, 0x0000030e, 0x0000030f, 0x00000310, 0x000200f8, 0x0000030f, 0x0004003d, 0x00000020, 0x00000311, 0x0000003a, 0x000500aa, 0x00000051, 0x00000312, 0x00000311, 0x00000105, 0x000300f7, 0x00000314, 0x00000000, 0x000400fa, 0x00000312, 0x00000313, 0x00000314, 0x000200f8, 0x00000313, 0x00050041, 0x00000007, 0x00000315, 0x000002fd, 0x00000112, 0x0004003d, 0x00000006, 0x00000316, 0x00000315, 0x00050041, 0x00000007, 0x00000317, 0x000002fd, 0x00000119, 0x0004003d, 0x00000006, 0x00000318, 0x00000317, 0x00050041, 0x00000007, 0x00000319, 0x000002fd, 0x00000120, 0x0004003d, 0x00000006, 0x0000031a, 0x00000319, 0x0007000c, 0x00000006, 0x0000031b, 0x00000001, 0x00000028, 0x00000318, 0x0000031a, 0x0007000c, 0x00000006, 0x0000031c, 0x00000001, 0x00000028, 0x00000316, 0x0000031b, 0x000500ba, 0x00000051, 0x0000031e, 0x0000031c, 0x0000031d, 0x000200f9, 0x00000314, 0x000200f8, 0x00000314, 0x000700f5, 0x00000051, 0x0000031f, 0x00000312, 0x0000030f, 0x0000031e, 0x00000313, 0x000200f9, 0x00000310, 0x000200f8, 0x00000310, 0x000700f5, 0x00000051, 0x00000320, 0x0000030d, 0x00000307, 0x0000031f, 0x00000314, 0x000200f9, 0x00000308, 0x000200f8, 0x00000308, 0x000700f5, 0x00000051, 0x00000321, 0x00000306, 0x000002ee, 0x00000320, 0x00000310, 0x000300f7, 0x00000323, 0x00000000, 0x000400fa, 0x00000321, 0x00000322, 0x00000323, 0x000200f8, 0x00000322, 0x0004003d, 0x0000001e, 0x00000325, 0x000002fd, 0x0003003e, 0x00000324, 0x00000325, 0x00050039, 0x0000001e, 0x00000326, 0x0000002f, 0x00000324, 0x0003003e, 0x000002fd, 0x00000326, 0x000200f9, 0x00000323, 0x000200f8, 0x00000323, 0x0004003d, 0x0000001e, 0x00000327, 0x000002fd, 0x0004003d, 0x00000006, 0x00000328, 0x0000003e, 0x0007000c, 0x00000006, 0x00000329, 0x00000001, 0x00000028, 0x00000328, 0x00000090, 0x00060050, 0x0000001e, 0x0000032a, 0x00000329, 0x00000329, 0x00000329, 0x0008000c, 0x0000001e, 0x0000032b, 0x00000001, 0x0000002b, 0x00000327, 0x0000018f, 0x0000032a, 0x0003003e, 0x000002fd, 0x0000032b, 0x0004003d, 0x00000020, 0x0000032c, 0x0000003c, 0x000500aa, 0x00000051, 0x0000032d, 0x0000032c, 0x00000105, 0x000300f7, 0x0000032f, 0x00000000, 0x000400fa, 0x0000032d, 0x0000032e, 0x0000032f, 0x000200f8, 0x0000032e, 0x0004003d, 0x0000001e, 0x00000330, 0x000002fd, 0x000200fe, 0x00000330, 0x000200f8, 0x0000032f, 0x0004003d, 0x0000001e, 0x00000333, 0x000002fd, 0x0003003e, 0x00000332, 0x00000333, 0x0004003d, 0x00000020, 0x00000335, 0x0000003c, 0x0003003e, 0x00000334, 0x00000335, 0x0004003d, 0x00000006, 0x00000337, 0x0000003d, 0x0003003e, 0x00000336, 0x00000337, 0x00070039, 0x0000001e, 0x00000338, 0x0000002b, 0x00000332, 0x00000334, 0x00000336, 0x0008000c, 0x0000001e, 0x00000339, 0x00000001, 0x0000002b, 0x00000338, 0x0000018f, 0x000002f0, 0x000200fe, 0x00000339, 0x00010038, 0x00050036, 0x00000006, 0x00000049, 0x00000000, 0x00000045, 0x00030037, 0x00000042, 0x00000046, 0x00030037, 0x00000044, 0x00000047, 0x00030037, 0x00000044, 0x00000048, 0x000200f8, 0x0000004a, 0x0004003b, 0x00000042, 0x0000033c, 0x00000007, 0x0004003b, 0x00000042, 0x00000342, 0x00000007, 0x0004003b, 0x00000042, 0x00000347, 0x00000007, 0x0004003b, 0x00000007, 0x0000034b, 0x00000007, 0x0004003b, 0x00000007, 0x0000034f, 0x00000007, 0x0004003b, 0x00000007, 0x00000355, 0x00000007, 0x0004003b, 0x00000007, 0x00000362, 0x00000007, 0x0004003b, 0x00000042, 0x00000374, 0x00000007, 0x0004003d, 0x00000043, 0x0000033d, 0x00000047, 0x0007004f, 0x00000041, 0x0000033e, 0x0000033d, 0x0000033d, 0x00000002, 0x00000003, 0x0005008e, 0x00000041, 0x0000033f, 0x0000033e, 0x000000d6, 0x0007000c, 0x00000041, 0x00000341, 0x00000001, 0x00000028, 0x0000033f, 0x00000340, 0x0003003e, 0x0000033c, 0x00000341, 0x0004003d, 0x00000043, 0x00000343, 0x00000047, 0x0007004f, 0x00000041, 0x00000344, 0x00000343, 0x00000343, 0x00000000, 0x00000001, 0x0004003d, 0x00000041, 0x00000345, 0x0000033c, 0x00050081, 0x00000041, 0x00000346, 0x00000344, 0x00000345, 0x0003003e, 0x00000342, 0x00000346, 0x0004003d, 0x00000041, 0x00000348, 0x00000046, 0x0004003d, 0x00000041, 0x00000349, 0x00000342, 0x00050083, 0x00000041, 0x0000034a, 0x00000348, 0x00000349, 0x0003003e, 0x00000347, 0x0000034a, 0x00050041, 0x00000007, 0x0000034c, 0x00000347, 0x00000119, 0x0004003d, 0x00000006, 0x0000034d, 0x0000034c, 0x000500b8, 0x00000051, 0x0000034e, 0x0000034d, 0x00000063, 0x000300f7, 0x00000351, 0x00000000, 0x000400fa, 0x0000034e, 0x00000350, 0x0000035e, 0x000200f8, 0x00000350, 0x00050041, 0x00000007, 0x00000352, 0x00000347, 0x00000112, 0x0004003d, 0x00000006, 0x00000353, 0x00000352, 0x000500b8, 0x00000051, 0x00000354, 0x00000353, 0x00000063, 0x000300f7, 0x00000357, 0x00000000, 0x000400fa, 0x00000354, 0x00000356, 0x0000035a, 0x000200f8, 0x00000356, 0x00050041, 0x00000007, 0x00000358, 0x00000048, 0x00000112, 0x0004003d, 0x00000006, 0x00000359, 0x00000358, 0x0003003e, 0x00000355, 0x00000359, 0x000200f9, 0x00000357, 0x000200f8, 0x0000035a, 0x00050041, 0x00000007, 0x0000035b, 0x00000048, 0x00000119, 0x0004003d, 0x00000006, 0x0000035c, 0x0000035b, 0x0003003e, 0x00000355, 0x0000035c, 0x000200f9, 0x00000357, 0x000200f8, 0x00000357, 0x0004003d, 0x00000006, 0x0000035d, 0x00000355, 0x0003003e, 0x0000034f, 0x0000035d, 0x000200f9, 0x00000351, 0x000200f8, 0x0000035e, 0x00050041, 0x00000007, 0x0000035f, 0x00000347, 0x00000112, 0x0004003d, 0x00000006, 0x00000360, 0x0000035f, 0x000500be, 0x00000051, 0x00000361, 0x00000360, 0x00000063, 0x000300f7, 0x00000364, 0x00000000, 0x000400fa, 0x00000361, 0x00000363, 0x00000367, 0x000200f8, 0x00000363, 0x00050041, 0x00000007, 0x00000365, 0x00000048, 0x00000120, 0x0004003d, 0x00000006, 0x00000366, 0x00000365, 0x0003003e, 0x00000362, 0x00000366, 0x000200f9, 0x00000364, 0x000200f8, 0x00000367, 0x00050041, 0x00000007, 0x00000369, 0x00000048, 0x00000368, 0x0004003d, 0x00000006, 0x0000036a, 0x00000369, 0x0003003e, 0x00000362, 0x0000036a, 0x000200f9, 0x00000364, 0x000200f8, 0x00000364, 0x0004003d, 0x00000006, 0x0000036b, 0x00000362, 0x0003003e, 0x0000034f, 0x0000036b, 0x000200f9, 0x00000351, 0x000200f8, 0x00000351, 0x0004003d, 0x00000006, 0x0000036c, 0x0000034f, 0x0003003e, 0x0000034b, 0x0000036c, 0x0004003d, 0x00000006, 0x0000036d, 0x0000034b, 0x00050041, 0x00000007, 0x0000036e, 0x0000033c, 0x00000112, 0x0004003d, 0x00000006, 0x0000036f, 0x0000036e, 0x00050041, 0x00000007, 0x00000370, 0x0000033c, 0x00000119, 0x0004003d, 0x00000006, 0x00000371, 0x00000370, 0x0007000c, 0x00000006, 0x00000372, 0x00000001, 0x00000025, 0x0000036f, 0x00000371, 0x0008000c, 0x00000006, 0x00000373, 0x00000001, 0x0000002b, 0x0000036d, 0x00000063, 0x00000372, 0x0003003e, 0x0000034b, 0x00000373, 0x0004003d, 0x00000041, 0x00000375, 0x00000347, 0x0006000c, 0x00000041, 0x00000376, 0x00000001, 0x00000004, 0x00000375, 0x0004003d, 0x00000041, 0x00000377, 0x0000033c, 0x00050083, 0x00000041, 0x00000378, 0x00000376, 0x00000377, 0x0004003d, 0x00000006, 0x00000379, 0x0000034b, 0x00050050, 0x00000041, 0x0000037a, 0x00000379, 0x00000379, 0x00050081, 0x00000041, 0x0000037b, 0x00000378, 0x0000037a, 0x0003003e, 0x00000374, 0x0000037b, 0x00050041, 0x00000007, 0x0000037c, 0x00000374, 0x00000112, 0x0004003d, 0x00000006, 0x0000037d, 0x0000037c, 0x00050041, 0x00000007, 0x0000037e, 0x00000374, 0x00000119, 0x0004003d, 0x00000006, 0x0000037f, 0x0000037e, 0x0007000c, 0x00000006, 0x00000380, 0x00000001, 0x00000028, 0x0000037d, 0x0000037f, 0x0007000c, 0x00000006, 0x00000381, 0x00000001, 0x00000025, 0x00000380, 0x00000063, 0x0004003d, 0x00000041, 0x00000382, 0x00000374, 0x00050050, 0x00000041, 0x00000383, 0x00000063, 0x00000063, 0x0007000c, 0x00000041, 0x00000384, 0x00000001, 0x00000028, 0x00000382, 0x00000383, 0x0006000c, 0x00000006, 0x00000385, 0x00000001, 0x00000042, 0x00000384, 0x00050081, 0x00000006, 0x00000386, 0x00000381, 0x00000385, 0x0004003d, 0x00000006, 0x00000387, 0x0000034b, 0x00050083, 0x00000006, 0x00000388, 0x00000386, 0x00000387, 0x000200fe, 0x00000388, 0x00010038 }; // 5925 words

// ---- Vulkan Buffer, Image, Backing & Offscreen Readback Helpers -------------

pub const VkOwnedTex = struct {
    image: u64 = 0,
    memory: u64 = 0,
    view: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    format: u32 = VK_FORMAT_R8G8B8A8_UNORM,
    layout: u32 = VK_IMAGE_LAYOUT_UNDEFINED,

    pub fn destroy(self: *VkOwnedTex, dev: VkDevice, fns: *const DeviceFns) void {
        if (self.view != 0) fns.destroyImageView(dev, self.view, null);
        if (self.image != 0) fns.destroyImage(dev, self.image, null);
        if (self.memory != 0) fns.freeMemory(dev, self.memory, null);
        self.* = .{};
    }
};

const VK_WARM_RT_MAX_PIXELS: i64 = 512 * 512;
const VK_WARM_HOST_BYTES: usize = 128 * 1024;
const VK_WARM_STAGING_BYTES: usize = 256 * 1024;

fn roundVkBufCap(need: usize) usize {
    if (need <= 65536) {
        var cap: usize = 4096;
        while (cap < need) cap *= 2;
        return cap;
    }
    return std.mem.alignForward(usize, need, 65536);
}

const HostBuffer = struct {
    buf: u64 = 0,
    mem: u64 = 0,
    mapped: ?[*]u8 = null,
    cap_bytes: usize = 0,
    coherent: bool = true,

    fn destroy(self: *HostBuffer, dev: VkDevice, fns: *const DeviceFns) void {
        if (self.mapped != null and self.mem != 0) fns.unmapMemory(dev, self.mem);
        if (self.buf != 0) fns.destroyBuffer(dev, self.buf, null);
        if (self.mem != 0) fns.freeMemory(dev, self.mem, null);
        self.* = .{};
    }
};

pub const VkRenderTex = struct {
    image: u64 = 0,
    mem: u64 = 0,
    view: u64 = 0,
    fb: u64 = 0,
    w: i32 = 0,
    h: i32 = 0,
    format: u32 = VK_FORMAT_R8G8B8A8_UNORM,
    layout: u32 = VK_IMAGE_LAYOUT_UNDEFINED,

    pub fn destroy(self: *VkRenderTex, dev_opt: ?VkDevice, fns_opt: ?*const DeviceFns) void {
        if (dev_opt != null and fns_opt != null) {
            const dev = dev_opt.?;
            const fns = fns_opt.?;
            if (self.fb != 0) fns.destroyFramebuffer(dev, self.fb, null);
            if (self.view != 0) fns.destroyImageView(dev, self.view, null);
            if (self.image != 0) fns.destroyImage(dev, self.image, null);
            if (self.mem != 0) fns.freeMemory(dev, self.mem, null);
        }
        self.* = .{};
    }
};

pub const NativeVkBacking = struct {
    backing: VkRenderTex = .{},
    tile: VkRenderTex = .{},
    is_f16: bool = false,
    valid: bool = false,

    pub fn isValidFor(self: *const NativeVkBacking, w: i32, h: i32) bool {
        return self.isValidForFormat(w, h, false);
    }

    pub fn isValidForFormat(self: *const NativeVkBacking, w: i32, h: i32, want_f16: bool) bool {
        return self.valid and self.is_f16 == want_f16 and self.backing.view != 0 and self.backing.w == w and self.backing.h == h;
    }

    pub fn destroyAll(self: *NativeVkBacking, dev_opt: ?VkDevice, fns_opt: ?*const DeviceFns) void {
        self.backing.destroy(dev_opt, fns_opt);
        self.tile.destroy(dev_opt, fns_opt);
        self.is_f16 = false;
        self.valid = false;
    }
};

pub fn computeVkCopyRegion(
    tile: compositor.TileRects,
    tile_w: i32,
    tile_h: i32,
    back_w: i32,
    back_h: i32,
) ?VkImageCopy {
    var sx = tile.srcX();
    var sy = tile.srcY();
    var dx = tile.copy_x;
    var dy = tile.copy_y;
    var cw = tile.copy_w;
    var ch = tile.copy_h;

    if (sx < 0) {
        cw += sx;
        dx -= sx;
        sx = 0;
    }
    if (sy < 0) {
        ch += sy;
        dy -= sy;
        sy = 0;
    }
    if (dx < 0) {
        cw += dx;
        sx -= dx;
        dx = 0;
    }
    if (dy < 0) {
        ch += dy;
        sy -= dy;
        dy = 0;
    }
    if (sx + cw > tile_w) cw = tile_w - sx;
    if (sy + ch > tile_h) ch = tile_h - sy;
    if (dx + cw > back_w) cw = back_w - dx;
    if (dy + ch > back_h) ch = back_h - dy;
    if (cw <= 0 or ch <= 0) return null;

    return .{
        .srcOffset = .{ .x = sx, .y = sy, .z = 0 },
        .dstOffset = .{ .x = dx, .y = dy, .z = 0 },
        .extent = .{ .width = @intCast(cw), .height = @intCast(ch), .depth = 1 },
    };
}

fn layoutStageAndAccess(layout: u32) struct { stage: u32, access: u32 } {
    return switch (layout) {
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => .{
            .stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        },
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => .{
            .stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .access = VK_ACCESS_SHADER_READ_BIT,
        },
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => .{
            .stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .access = VK_ACCESS_TRANSFER_READ_BIT,
        },
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => .{
            .stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .access = VK_ACCESS_TRANSFER_WRITE_BIT,
        },
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR => .{
            .stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            .access = 0,
        },
        else => .{
            .stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            .access = 0,
        },
    };
}

fn cmdTransitionImage(
    fns: *const DeviceFns,
    cb: VkCommandBuffer,
    image: u64,
    aspect: u32,
    old_layout: u32,
    new_layout: u32,
) void {
    if (old_layout == new_layout and old_layout != VK_IMAGE_LAYOUT_UNDEFINED) return;
    const src = layoutStageAndAccess(old_layout);
    const dst = layoutStageAndAccess(new_layout);
    const barrier = VkImageMemoryBarrier{
        .srcAccessMask = src.access,
        .dstAccessMask = dst.access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .image = image,
        .subresourceRange = .{ .aspectMask = aspect },
    };
    fns.cmdPipelineBarrier(cb, src.stage, dst.stage, 0, 0, null, 0, null, 1, @ptrCast(&barrier));
}

pub const VkOffscreenTarget = struct {
    renderer: ?*NativeVulkan2D = null,
    image: u64 = 0,
    mem: u64 = 0,
    view: u64 = 0,
    readback: HostBuffer = .{},
    width: u32 = 0,
    height: u32 = 0,
    format: u32 = VK_FORMAT_R8G8B8A8_UNORM,
    layout: u32 = VK_IMAGE_LAYOUT_UNDEFINED,

    pub fn init(renderer: *NativeVulkan2D, width: u32, height: u32) !VkOffscreenTarget {
        return initWithFormat(renderer, width, height, VK_FORMAT_R8G8B8A8_UNORM);
    }

    pub fn initWithFormat(renderer: *NativeVulkan2D, width: u32, height: u32, format: u32) !VkOffscreenTarget {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const dev = renderer.dev orelse return error.VkDeviceUnavailable;
        const fns = &renderer.dfns;

        const img_ci = VkImageCreateInfo{
            .format = format,
            .extent = .{ .width = width, .height = height, .depth = 1 },
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        var img: u64 = 0;
        if (fns.createImage(dev, &img_ci, null, &img) != VK_SUCCESS or img == 0) return error.VkOffscreenImageFailed;
        errdefer fns.destroyImage(dev, img, null);

        var req: VkMemoryRequirements = undefined;
        fns.getImageMemoryRequirements(dev, img, &req);
        const mem_idx = renderer.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
            renderer.findMemoryType(req.memoryTypeBits, 0) orelse return error.VkNoMemoryType;

        const alloc_ci = VkMemoryAllocateInfo{
            .allocationSize = req.size,
            .memoryTypeIndex = mem_idx,
        };
        var mem: u64 = 0;
        if (fns.allocateMemory(dev, &alloc_ci, null, &mem) != VK_SUCCESS or mem == 0) return error.VkOffscreenAllocFailed;
        errdefer fns.freeMemory(dev, mem, null);

        if (fns.bindImageMemory(dev, img, mem, 0) != VK_SUCCESS) return error.VkOffscreenBindFailed;

        const view_ci = VkImageViewCreateInfo{
            .image = img,
            .format = format,
        };
        var view: u64 = 0;
        if (fns.createImageView(dev, &view_ci, null, &view) != VK_SUCCESS or view == 0) return error.VkOffscreenViewFailed;
        errdefer fns.destroyImageView(dev, view, null);

        const bpp: usize = if (format == VK_FORMAT_R16G16B16A16_SFLOAT) 8 else 4;
        const byte_len = @as(usize, width) * @as(usize, height) * bpp;
        var rb: HostBuffer = .{};
        if (!renderer.ensureHostBuffer(&rb, byte_len, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
            return error.VkOffscreenStagingFailed;
        }

        return .{
            .renderer = renderer,
            .image = img,
            .mem = mem,
            .view = view,
            .readback = rb,
            .width = width,
            .height = height,
            .format = format,
        };
    }

    pub fn deinit(self: *VkOffscreenTarget) void {
        if (self.renderer) |r| {
            if (r.dev) |dev| {
                _ = r.dfns.deviceWaitIdle(dev);
                self.readback.destroy(dev, &r.dfns);
                if (self.view != 0) r.dfns.destroyImageView(dev, self.view, null);
                if (self.image != 0) r.dfns.destroyImage(dev, self.image, null);
                if (self.mem != 0) r.dfns.freeMemory(dev, self.mem, null);
            }
        }
        self.* = .{};
    }

    pub fn presentTarget(self: *VkOffscreenTarget) scheduler.PresentTarget {
        return .{ .vk_offscreen = self };
    }

    pub fn readRgba(self: *VkOffscreenTarget, out_rgba: []u8) bool {
        return self.readBytes(out_rgba);
    }

    pub fn readBytes(self: *VkOffscreenTarget, out_bytes: []u8) bool {
        const r = self.renderer orelse return false;
        const dev = r.dev orelse return false;
        const queue = r.queue orelse return false;
        const cb = r.aux_cb orelse return false;
        const fns = &r.dfns;

        const bpp: usize = if (self.format == VK_FORMAT_R16G16B16A16_SFLOAT) 8 else 4;
        const need = @as(usize, self.width) * @as(usize, self.height) * bpp;
        if (out_bytes.len < need or self.image == 0 or self.readback.mapped == null) return false;

        _ = fns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (fns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return false;

        cmdTransitionImage(fns, cb, self.image, VK_IMAGE_ASPECT_COLOR_BIT, self.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        self.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        const region = VkBufferImageCopy{
            .imageExtent = .{ .width = self.width, .height = self.height, .depth = 1 },
        };
        fns.cmdCopyImageToBuffer(cb, self.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, self.readback.buf, 1, @ptrCast(&region));

        if (fns.endCommandBuffer(cb) != VK_SUCCESS) return false;
        _ = fns.resetFences(dev, 1, @ptrCast(&r.aux_fence));
        const submit = VkSubmitInfo{ .pCommandBuffers = &cb };
        if (fns.queueSubmit(queue, 1, @ptrCast(&submit), r.aux_fence) != VK_SUCCESS) return false;
        if (fns.waitForFences(dev, 1, @ptrCast(&r.aux_fence), VK_TRUE, ~@as(u64, 0)) != VK_SUCCESS) return false;

        if (!self.readback.coherent) {
            const rng = VkMappedMemoryRange{ .memory = self.readback.mem };
            _ = fns.invalidateMappedMemoryRanges(dev, 1, @ptrCast(&rng));
        }
        @memcpy(out_bytes[0..need], self.readback.mapped.?[0..need]);
        return true;
    }
};

pub const VkSwapchainOptions = struct {
    /// Preferred surface format (`VK_FORMAT_B8G8R8A8_UNORM` or `VK_FORMAT_R8G8B8A8_UNORM`).
    preferred_format: u32 = VK_FORMAT_B8G8R8A8_UNORM,
    /// Preferred present mode (`FIFO` = vsync, `MAILBOX` = low-latency triple-buffered, `IMMEDIATE`).
    preferred_present_mode: u32 = VK_PRESENT_MODE_FIFO_KHR,
    /// Desired minimum swapchain image count (clamped to surface capabilities).
    min_image_count: u32 = 2,
    /// Prefer `VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR` when supported (otherwise `OPAQUE` or first supported bit).
    premultiplied_alpha: bool = false,
};

pub fn selectSurfaceFormat(formats: []const VkSurfaceFormatKHR, preferred_format: u32) VkSurfaceFormatKHR {
    if (formats.len == 0) {
        return .{ .format = preferred_format, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    }
    if (formats.len == 1 and formats[0].format == VK_FORMAT_UNDEFINED) {
        return .{ .format = preferred_format, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    }
    for (formats) |f| {
        if (f.format == preferred_format and f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
    }
    for (formats) |f| {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM or f.format == VK_FORMAT_R8G8B8A8_UNORM) and
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
    }
    return formats[0];
}

pub fn selectPresentMode(modes: []const u32, preferred: u32) u32 {
    for (modes) |m| {
        if (m == preferred) return m;
    }
    for (modes) |m| {
        if (m == VK_PRESENT_MODE_FIFO_KHR) return m;
    }
    return if (modes.len > 0) modes[0] else VK_PRESENT_MODE_FIFO_KHR;
}

pub fn clampSwapchainExtent(caps: VkSurfaceCapabilitiesKHR, req_w: u32, req_h: u32) VkExtent2D {
    if (caps.currentExtent.width != 0xFFFF_FFFF and caps.currentExtent.height != 0xFFFF_FFFF) {
        return caps.currentExtent;
    }
    const min_w = caps.minImageExtent.width;
    const min_h = caps.minImageExtent.height;
    const max_w = if (caps.maxImageExtent.width >= min_w) caps.maxImageExtent.width else min_w;
    const max_h = if (caps.maxImageExtent.height >= min_h) caps.maxImageExtent.height else min_h;
    return .{
        .width = std.math.clamp(req_w, min_w, max_w),
        .height = std.math.clamp(req_h, min_h, max_h),
    };
}

/// Headerless Vulkan `VkSwapchainKHR` helper decoupled from GLFW/SDL3/Android window libraries.
/// Queries surface capabilities/formats/present modes, creates per-image `VkImageView`s, and
/// supports `resize` via `oldSwapchain` recreation.
pub const VkWindowSwapchain = struct {
    gpa: std.mem.Allocator = undefined,
    renderer: ?*NativeVulkan2D = null,
    surface: u64 = 0,
    swapchain: u64 = 0,
    images: []u64 = &.{},
    views: []u64 = &.{},
    format: u32 = VK_FORMAT_B8G8R8A8_UNORM,
    color_space: u32 = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
    present_mode: u32 = VK_PRESENT_MODE_FIFO_KHR,
    width: u32 = 0,
    height: u32 = 0,
    opts: VkSwapchainOptions = .{},
    generation: u64 = 1,

    fn createSwapchainInternal(
        gpa: std.mem.Allocator,
        r: *NativeVulkan2D,
        surface: u64,
        req_w: u32,
        req_h: u32,
        opts: VkSwapchainOptions,
        old_swapchain: u64,
    ) scheduler.PresentError!struct {
        swapchain: u64,
        images: []u64,
        views: []u64,
        format: u32,
        color_space: u32,
        present_mode: u32,
        extent: VkExtent2D,
    } {
        const phys = r.phys orelse return error.DeviceLost;
        const dev = r.dev orelse return error.DeviceLost;
        const get_caps = r.ifns.getPhysicalDeviceSurfaceCapabilitiesKHR orelse return error.UnsupportedBackend;
        const get_fmts = r.ifns.getPhysicalDeviceSurfaceFormatsKHR orelse return error.UnsupportedBackend;
        const get_modes = r.ifns.getPhysicalDeviceSurfacePresentModesKHR orelse return error.UnsupportedBackend;
        const create_sc = r.dfns.createSwapchainKHR orelse return error.UnsupportedBackend;
        const destroy_sc = r.dfns.destroySwapchainKHR orelse return error.UnsupportedBackend;
        const get_imgs = r.dfns.getSwapchainImagesKHR orelse return error.UnsupportedBackend;

        var caps: VkSurfaceCapabilitiesKHR = .{};
        if (get_caps(phys, surface, &caps) != VK_SUCCESS) return error.SwapchainOutOfDate;

        var fmt_count: u32 = 0;
        _ = get_fmts(phys, surface, &fmt_count, null);
        var fmt_buf: [64]VkSurfaceFormatKHR = undefined;
        var fmt_slice: []const VkSurfaceFormatKHR = &.{};
        if (fmt_count > 0) {
            const take: u32 = @min(fmt_count, fmt_buf.len);
            var n = take;
            if (get_fmts(phys, surface, &n, &fmt_buf) >= 0) {
                fmt_slice = fmt_buf[0..n];
            }
        }
        const chosen_fmt = selectSurfaceFormat(fmt_slice, opts.preferred_format);

        var mode_count: u32 = 0;
        _ = get_modes(phys, surface, &mode_count, null);
        var mode_buf: [16]u32 = undefined;
        var mode_slice: []const u32 = &.{};
        if (mode_count > 0) {
            const take: u32 = @min(mode_count, mode_buf.len);
            var n = take;
            if (get_modes(phys, surface, &n, &mode_buf) >= 0) {
                mode_slice = mode_buf[0..n];
            }
        }
        const chosen_mode = selectPresentMode(mode_slice, opts.preferred_present_mode);

        const extent = clampSwapchainExtent(caps, req_w, req_h);
        if (extent.width == 0 or extent.height == 0) return error.InvalidDimensions;

        var img_count = @max(caps.minImageCount, opts.min_image_count);
        if (caps.maxImageCount > 0 and img_count > caps.maxImageCount) img_count = caps.maxImageCount;

        const comp_alpha: u32 = if (opts.premultiplied_alpha and (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) != 0)
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR
        else if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0)
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
        else
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;

        const ci = VkSwapchainCreateInfoKHR{
            .surface = surface,
            .minImageCount = img_count,
            .imageFormat = chosen_fmt.format,
            .imageColorSpace = chosen_fmt.colorSpace,
            .imageExtent = extent,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT),
            .preTransform = caps.currentTransform,
            .compositeAlpha = comp_alpha,
            .presentMode = chosen_mode,
            .oldSwapchain = old_swapchain,
        };
        var sc: u64 = 0;
        const sc_res = create_sc(dev, &ci, null, &sc);
        if (sc_res != VK_SUCCESS or sc == 0) {
            return if (sc_res == VK_ERROR_OUT_OF_DATE_KHR) error.SwapchainOutOfDate else error.PresentFailed;
        }
        errdefer destroy_sc(dev, sc, null);

        var actual_count: u32 = 0;
        if (get_imgs(dev, sc, &actual_count, null) != VK_SUCCESS or actual_count == 0) {
            return error.SwapchainOutOfDate;
        }
        const images = gpa.alloc(u64, actual_count) catch return error.OutOfMemory;
        errdefer gpa.free(images);
        if (get_imgs(dev, sc, &actual_count, images.ptr) != VK_SUCCESS) {
            return error.SwapchainOutOfDate;
        }

        const views = gpa.alloc(u64, actual_count) catch return error.OutOfMemory;
        @memset(views, 0);
        errdefer {
            for (views) |v| if (v != 0) r.dfns.destroyImageView(dev, v, null);
            gpa.free(views);
        }
        for (images, 0..) |im, i| {
            const vci = VkImageViewCreateInfo{
                .image = im,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = chosen_fmt.format,
                .subresourceRange = .{ .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT },
            };
            if (r.dfns.createImageView(dev, &vci, null, &views[i]) != VK_SUCCESS or views[i] == 0) {
                return error.PresentFailed;
            }
        }

        return .{
            .swapchain = sc,
            .images = images,
            .views = views,
            .format = chosen_fmt.format,
            .color_space = chosen_fmt.colorSpace,
            .present_mode = chosen_mode,
            .extent = extent,
        };
    }

    pub fn init(
        gpa: std.mem.Allocator,
        renderer: *NativeVulkan2D,
        surface_khr: u64,
        width: u32,
        height: u32,
        opts: VkSwapchainOptions,
    ) scheduler.PresentError!VkWindowSwapchain {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        if (surface_khr == 0) return error.InvalidDimensions;
        const created = try createSwapchainInternal(gpa, renderer, surface_khr, width, height, opts, 0);
        return .{
            .gpa = gpa,
            .renderer = renderer,
            .surface = surface_khr,
            .swapchain = created.swapchain,
            .images = created.images,
            .views = created.views,
            .format = created.format,
            .color_space = created.color_space,
            .present_mode = created.present_mode,
            .width = created.extent.width,
            .height = created.extent.height,
            .opts = opts,
            .generation = 1,
        };
    }

    pub fn resize(self: *VkWindowSwapchain, width: u32, height: u32) scheduler.PresentError!void {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const r = self.renderer orelse return error.SwapchainOutOfDate;
        const dev = r.dev orelse return error.DeviceLost;
        const destroy_sc = r.dfns.destroySwapchainKHR orelse return error.UnsupportedBackend;
        _ = r.dfns.deviceWaitIdle(dev);

        const created = try createSwapchainInternal(self.gpa, r, self.surface, width, height, self.opts, self.swapchain);
        for (self.views) |v| if (v != 0) r.dfns.destroyImageView(dev, v, null);
        if (self.views.len > 0) self.gpa.free(self.views);
        if (self.images.len > 0) self.gpa.free(self.images);
        if (self.swapchain != 0) destroy_sc(dev, self.swapchain, null);

        self.swapchain = created.swapchain;
        self.images = created.images;
        self.views = created.views;
        self.format = created.format;
        self.color_space = created.color_space;
        self.present_mode = created.present_mode;
        self.width = created.extent.width;
        self.height = created.extent.height;
        self.generation +%= 1;
    }

    pub fn presentTarget(self: *const VkWindowSwapchain) scheduler.PresentTarget {
        return .{ .vk_swapchain = .{
            .swapchain = self.swapchain,
            .images = self.images,
            .views = self.views,
            .format = self.format,
        } };
    }

    pub fn deinit(self: *VkWindowSwapchain) void {
        if (self.renderer) |r| {
            if (r.dev) |dev| {
                _ = r.dfns.deviceWaitIdle(dev);
                for (self.views) |v| if (v != 0) r.dfns.destroyImageView(dev, v, null);
                if (self.swapchain != 0) {
                    if (r.dfns.destroySwapchainKHR) |d| d(dev, self.swapchain, null);
                }
            }
            if (self.views.len > 0) self.gpa.free(self.views);
            if (self.images.len > 0) self.gpa.free(self.images);
        }
        self.* = .{};
    }
};

// ---- Native Vulkan 1.1+ 2D & Zero-Copy Video Renderer -----------------------

const PresentFormatSlot = struct { format: u32 = 0, rp_clear: u64 = 0, rp_load: u64 = 0, pipe_opaque: u64 = 0, pipe_src_over: u64 = 0, pipe_plus: u64 = 0, pipe_screen: u64 = 0 };

const TransientImport = struct {
    images: [2]u64 = .{ 0, 0 },
    mems: [2]u64 = .{ 0, 0 },
    views: [2]u64 = .{ 0, 0 },
    ycbcr_conv: u64 = 0,
    ycbcr_sampler: u64 = 0,
    ycbcr_dsl: u64 = 0,
    ycbcr_pl: u64 = 0,
    ycbcr_pipe: u64 = 0,
    win32_keyed_mem: u64 = 0,

    fn destroy(self: *TransientImport, dev: VkDevice, fns: *const DeviceFns) void {
        if (self.ycbcr_pipe != 0) fns.destroyPipeline(dev, self.ycbcr_pipe, null);
        if (self.ycbcr_pl != 0) fns.destroyPipelineLayout(dev, self.ycbcr_pl, null);
        if (self.ycbcr_dsl != 0) fns.destroyDescriptorSetLayout(dev, self.ycbcr_dsl, null);
        if (self.ycbcr_sampler != 0) fns.destroySampler(dev, self.ycbcr_sampler, null);
        if (self.ycbcr_conv != 0) {
            if (fns.destroySamplerYcbcrConversion) |d| d(dev, self.ycbcr_conv, null);
        }
        for (self.views) |v| if (v != 0) fns.destroyImageView(dev, v, null);
        for (self.images) |im| if (im != 0) fns.destroyImage(dev, im, null);
        for (self.mems) |m| if (m != 0) fns.freeMemory(dev, m, null);
        self.* = .{};
    }
};

pub const NativeVulkan2D = struct {
    gipa: ?PfnGetInstanceProcAddr = null,
    ifns: InstanceFns = undefined,
    dfns: DeviceFns = undefined,

    inst: ?VkInstance = null,
    phys: ?VkPhysicalDevice = null,
    dev: ?VkDevice = null,
    queue: ?VkQueue = null,
    queue_family: u32 = 0,
    owns_instance: bool = false,
    owns_device: bool = false,

    mem_props: VkPhysicalDeviceMemoryProperties = undefined,
    caps: ext.ImportCaps = .{ .nv12 = true, .p010 = true, .rgba16f = true },
    has_ycbcr: bool = false,
    has_drm_modifier: bool = false,
    has_win32_keyed_mutex: bool = false,
    has_swapchain: bool = false,
    adapter_luid: ?[8]u8 = null,
    drm_render_node_dev: ?u64 = null,
    has_sync_fd: bool = false,
    has_foreign_qf: bool = false,
    ext_cache: ext.ImportCache(TransientImport) = .{},
    ext_acquired: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = @splat(0),
    ext_acquired_len: usize = 0,
    retired_imports: std.ArrayListUnmanaged(RetiredImport) = .empty,
    submit_serial: u64 = 0,
    main_submit_serial: u64 = 0,
    main_completed_serial: u64 = 0,
    main_ext_wait_sems: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = @splat(0),

    cmd_pool: u64 = 0,
    main_cb: ?VkCommandBuffer = null,
    aux_cb: ?VkCommandBuffer = null,
    main_fence: u64 = 0,
    main_in_flight: bool = false,
    aux_fence: u64 = 0,
    acq_sem: u64 = 0,
    done_sem: u64 = 0,
    frames: [FRAMES_IN_FLIGHT]FrameSlot = @splat(.{}),
    frame_cursor: usize = 0,
    last_vk_result: i32 = VK_SUCCESS,

    // Pipeline & descriptor infrastructure
    ready: bool = false,
    pipeline_failed: bool = false,
    f16_ready: bool = false,
    f16_failed: bool = false,
    sm_2d_vert: u64 = 0,
    sm_2d_frag: u64 = 0,
    sm_blur_vert: u64 = 0,
    sm_blur_frag: u64 = 0,
    sm_blend_vert: u64 = 0,
    sm_blend_frag: u64 = 0,
    sm_vid_vert: u64 = 0,
    sm_vid_frag: u64 = 0,
    sm_ycbcr_frag: u64 = 0,

    samp_linear: u64 = 0,
    samp_nearest: u64 = 0,
    dummy_tex: VkOwnedTex = .{},

    dsl_2d: u64 = 0,
    dsl_blur: u64 = 0,
    dsl_blend: u64 = 0,
    dsl_vid: u64 = 0,

    pl_2d: u64 = 0,
    pl_blur: u64 = 0,
    pl_blend: u64 = 0,
    pl_vid: u64 = 0,

    rp_rgba_clear: u64 = 0,
    rp_rgba_load: u64 = 0,
    rp_f16_clear: u64 = 0,
    rp_f16_load: u64 = 0,

    pipe_2d_src_over: u64 = 0,
    pipe_2d_dst_out: u64 = 0,
    pipe_2d_plus: u64 = 0,
    pipe_2d_mul_p1: u64 = 0,
    pipe_2d_mul_p2: u64 = 0,
    pipe_2d_screen: u64 = 0,
    pipe_2d_dst_over: u64 = 0,
    pipe_2d_src_atop: u64 = 0,
    pipe_2d_xor: u64 = 0,
    pipe_2d_src_in_p1: u64 = 0,
    pipe_2d_src_in_p2: u64 = 0,
    pipe_blur: u64 = 0,
    pipe_blend: u64 = 0,

    pipe_2d_f16_src_over: u64 = 0,
    pipe_2d_f16_dst_out: u64 = 0,
    pipe_2d_f16_plus: u64 = 0,
    pipe_2d_f16_mul_p1: u64 = 0,
    pipe_2d_f16_mul_p2: u64 = 0,
    pipe_2d_f16_screen: u64 = 0,
    pipe_2d_f16_dst_over: u64 = 0,
    pipe_2d_f16_src_atop: u64 = 0,
    pipe_2d_f16_xor: u64 = 0,
    pipe_2d_f16_src_in_p1: u64 = 0,
    pipe_2d_f16_src_in_p2: u64 = 0,
    pipe_blur_f16: u64 = 0,
    pipe_blend_f16: u64 = 0,

    present_slots: [6]PresentFormatSlot = @splat(.{}),

    desc_pools: std.ArrayListUnmanaged(u64) = .empty,
    active_pool_idx: usize = 0,
    next_pool_cap: u32 = 256,

    vb: HostBuffer = .{},
    prim_ssbo: HostBuffer = .{},
    clip_ssbo: HostBuffer = .{},
    upload_staging: HostBuffer = .{},
    pending_reclaim: bool = false,

    glyph_tex: VkOwnedTex = .{},
    glyph_color_tex: VkOwnedTex = .{},
    grad_tex: VkOwnedTex = .{},

    layer_pool: [MAX_LAYER_STACK]VkRenderTex = @splat(.{}),
    blur_ping: VkRenderTex = .{},
    blur_pong: VkRenderTex = .{},
    linear_comp: VkRenderTex = .{},
    sub_stage_rt: VkRenderTex = .{},

    pub const FRAMES_IN_FLIGHT: usize = 2;

    /// Cache eviction hands the import over here until every frame submitted before the
    /// eviction has completed its fence, so in-flight descriptor sets never dangle.
    const RetiredImport = struct { imp: TransientImport, serial: u64 };

    pub const FrameSlot = struct {
        cb: ?VkCommandBuffer = null,
        fence: u64 = 0,
        acq_sem: u64 = 0,
        done_sem: u64 = 0,
        present_desc_pool: u64 = 0,
        pending_fb: u64 = 0,
        in_flight: bool = false,
        submit_serial: u64 = 0,
        ext_wait_sems: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = @splat(0),
    };

    pub const SWAPCHAIN_ACQUIRE_TIMEOUT_NS: u64 = 1_000_000_000;

    pub fn initDevice(gpa: std.mem.Allocator, desc: @FieldType(scheduler.BackendDesc, "vulkan")) !NativeVulkan2D {
        if (desc.device != null) {
            if (desc.physical_device == null) return error.VulkanPhysicalDeviceRequiredWithHostDevice;
            if (desc.queue == null) return error.VulkanQueueRequiredWithHostDevice;
        }
        const gipa: PfnGetInstanceProcAddr = if (desc.get_instance_proc_addr) |p|
            @ptrCast(@alignCast(p))
        else
            (resolveSystemGetInstanceProcAddr() orelse return error.VulkanLoaderUnavailable);

        var self: NativeVulkan2D = .{ .gipa = gipa };
        errdefer self.destroy(gpa);

        if (desc.instance) |raw_inst| {
            self.inst = @ptrCast(raw_inst);
            self.owns_instance = false;
        } else {
            const gfns = GlobalFns.load(gipa) orelse return error.VulkanGlobalProcsMissing;
            var ext_count: u32 = 0;
            _ = gfns.enumerateInstanceExtensionProperties(null, &ext_count, null);
            const exts: []VkExtensionProperties = if (ext_count > 0) try gpa.alloc(VkExtensionProperties, ext_count) else &.{};
            defer if (ext_count > 0) gpa.free(exts);
            if (ext_count > 0) _ = gfns.enumerateInstanceExtensionProperties(null, &ext_count, exts.ptr);

            var want_exts: [6][*:0]const u8 = undefined;
            var want_n: u32 = 0;
            var inst_flags: u32 = 0;

            if (hasExt(exts[0..ext_count], "VK_KHR_portability_enumeration")) {
                want_exts[want_n] = "VK_KHR_portability_enumeration";
                want_n += 1;
                inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
            for ([_][*:0]const u8{
                "VK_KHR_get_physical_device_properties2",
                "VK_KHR_external_memory_capabilities",
                "VK_KHR_surface",
            }) |opt_ext| {
                if (hasExt(exts[0..ext_count], std.mem.span(opt_ext))) {
                    want_exts[want_n] = opt_ext;
                    want_n += 1;
                }
            }

            var app_info = VkApplicationInfo{};
            var inst_ci = VkInstanceCreateInfo{
                .flags = inst_flags,
                .pApplicationInfo = &app_info,
                .enabledExtensionCount = want_n,
                .ppEnabledExtensionNames = if (want_n > 0) &want_exts else null,
            };
            var inst: ?VkInstance = null;
            if (gfns.createInstance(&inst_ci, null, &inst) != VK_SUCCESS or inst == null) {
                app_info.apiVersion = (1 << 22); // Fallback to 1.0 header if 1.1 loader rejected
                if (gfns.createInstance(&inst_ci, null, &inst) != VK_SUCCESS or inst == null) {
                    return error.VulkanInstanceCreateFailed;
                }
            }
            self.inst = inst.?;
            self.owns_instance = true;
        }

        self.ifns = InstanceFns.load(gipa, self.inst.?) orelse return error.VulkanInstanceProcsMissing;

        if (desc.physical_device) |raw_phys| {
            self.phys = @ptrCast(raw_phys);
            self.queue_family = desc.queue_family_index;
        } else {
            var pd_count: u32 = 0;
            if (self.ifns.enumeratePhysicalDevices(self.inst.?, &pd_count, null) != VK_SUCCESS or pd_count == 0) {
                return error.VulkanNoPhysicalDevice;
            }
            const pds = try gpa.alloc(VkPhysicalDevice, pd_count);
            defer gpa.free(pds);
            _ = self.ifns.enumeratePhysicalDevices(self.inst.?, &pd_count, pds.ptr);

            var best_pd: ?VkPhysicalDevice = null;
            var best_qf: u32 = 0;
            var best_score: i32 = -1;

            for (pds[0..pd_count]) |pd| {
                var qf_count: u32 = 0;
                self.ifns.getPhysicalDeviceQueueFamilyProperties(pd, &qf_count, null);
                if (qf_count == 0) continue;
                const qfs = try gpa.alloc(VkQueueFamilyProperties, qf_count);
                defer gpa.free(qfs);
                self.ifns.getPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.ptr);

                var gfx_qf: ?u32 = null;
                for (qfs[0..qf_count], 0..) |qfp, qi| {
                    if ((qfp.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 and qfp.queueCount > 0) {
                        gfx_qf = @intCast(qi);
                        break;
                    }
                }
                const qf = gfx_qf orelse continue;

                var props: VkPhysicalDeviceProperties = undefined;
                self.ifns.getPhysicalDeviceProperties(pd, &props);
                const score: i32 = switch (props.deviceType) {
                    2 => 40, // DISCRETE_GPU
                    1 => 30, // INTEGRATED_GPU
                    3 => 20, // VIRTUAL_GPU
                    4 => 10, // CPU (lavapipe / SwiftShader)
                    else => 5,
                };
                if (score > best_score) {
                    best_score = score;
                    best_pd = pd;
                    best_qf = qf;
                }
            }
            self.phys = best_pd orelse return error.VulkanNoGraphicsQueue;
            self.queue_family = best_qf;
        }

        self.ifns.getPhysicalDeviceMemoryProperties(self.phys.?, &self.mem_props);

        // Probe device extensions & YCbCr features.
        var dext_count: u32 = 0;
        _ = self.ifns.enumerateDeviceExtensionProperties(self.phys.?, null, &dext_count, null);
        const dexts: []VkExtensionProperties = if (dext_count > 0) try gpa.alloc(VkExtensionProperties, dext_count) else &.{};
        defer if (dext_count > 0) gpa.free(dexts);
        if (dext_count > 0) _ = self.ifns.enumerateDeviceExtensionProperties(self.phys.?, null, &dext_count, dexts.ptr);
        const dext_slice = dexts[0..dext_count];

        var ycbcr_feat = VkPhysicalDeviceSamplerYcbcrConversionFeatures{};
        if (self.ifns.getPhysicalDeviceFeatures2) |getF2| {
            var f2 = VkPhysicalDeviceFeatures2{ .pNext = &ycbcr_feat };
            getF2(self.phys.?, &f2);
        }

        const has_ext_mem = hasExt(dext_slice, "VK_KHR_external_memory");
        const has_ded = hasExt(dext_slice, "VK_KHR_dedicated_allocation");
        const has_fd = hasExt(dext_slice, "VK_KHR_external_memory_fd");
        const has_dmabuf = hasExt(dext_slice, "VK_EXT_external_memory_dma_buf");
        const has_drm_mod = hasExt(dext_slice, "VK_EXT_image_drm_format_modifier") and
            hasExt(dext_slice, "VK_KHR_bind_memory2") and
            hasExt(dext_slice, "VK_KHR_image_format_list");
        const has_ahb = hasExt(dext_slice, "VK_ANDROID_external_memory_android_hardware_buffer") and
            hasExt(dext_slice, "VK_EXT_queue_family_foreign");
        const has_win32 = hasExt(dext_slice, "VK_KHR_external_memory_win32");
        const has_win32_km = hasExt(dext_slice, "VK_KHR_win32_keyed_mutex");
        const has_sc = hasExt(dext_slice, "VK_KHR_swapchain");

        self.has_ycbcr = ycbcr_feat.samplerYcbcrConversion == VK_TRUE;
        self.has_drm_modifier = has_dmabuf and has_fd and has_drm_mod;
        self.has_win32_keyed_mutex = has_win32 and has_win32_km;
        self.has_swapchain = has_sc;

        if (self.ifns.getPhysicalDeviceProperties2) |getP2| {
            var drm_props = VkPhysicalDeviceDrmPropertiesEXT{};
            var id_props = VkPhysicalDeviceIDProperties{ .pNext = &drm_props };
            var p2 = VkPhysicalDeviceProperties2{ .pNext = &id_props, .properties = undefined };
            getP2(self.phys.?, &p2);
            if (id_props.deviceLUIDValid == VK_TRUE) self.adapter_luid = id_props.deviceLUID;
            if (is_linux and drm_props.hasRender == VK_TRUE and drm_props.renderMajor >= 0 and drm_props.renderMinor >= 0) {
                self.drm_render_node_dev = ext.makedev(@intCast(drm_props.renderMajor), @intCast(drm_props.renderMinor));
            }
        }

        self.caps = .{
            .nv12 = true,
            .p010 = true,
            .rgba16f = true,
            .dmabuf = is_linux and has_fd and has_dmabuf,
            .ahardware_buffer = is_android and has_ahb,
            .dxgi_shared = is_windows and has_win32,
        };

        if (desc.device) |raw_dev| {
            const rq = desc.queue orelse return error.VulkanQueueRequiredWithHostDevice;
            self.dev = @ptrCast(raw_dev);
            self.queue = @ptrCast(rq);
            self.owns_device = false;
        } else {
            var dev_exts: [20][*:0]const u8 = undefined;
            var dev_ext_n: u32 = 0;
            const maybeAdd = struct {
                fn add(list: []const VkExtensionProperties, out: *[20][*:0]const u8, n: *u32, name: [*:0]const u8) void {
                    if (hasExt(list, std.mem.span(name))) {
                        out[n.*] = name;
                        n.* += 1;
                    }
                }
            }.add;

            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_portability_subset");
            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_swapchain");
            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_maintenance1");
            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_get_memory_requirements2");
            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_bind_memory2");
            maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_sampler_ycbcr_conversion");
            if (has_ext_mem) maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_external_memory");
            if (has_ded) maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_dedicated_allocation");
            if (is_linux and has_fd and has_dmabuf) {
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_external_memory_fd");
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_EXT_external_memory_dma_buf");
                if (has_drm_mod) {
                    maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_image_format_list");
                    maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_EXT_image_drm_format_modifier");
                }
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_EXT_queue_family_foreign");
                if (hasExt(dext_slice, "VK_KHR_external_semaphore_fd") and hasExt(dext_slice, "VK_KHR_external_semaphore")) {
                    maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_external_semaphore");
                    maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_external_semaphore_fd");
                }
            }
            if (is_android and has_ahb) {
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_EXT_queue_family_foreign");
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_ANDROID_external_memory_android_hardware_buffer");
            }
            if (is_windows and has_win32) {
                maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_external_memory_win32");
                if (has_win32_km) maybeAdd(dext_slice, &dev_exts, &dev_ext_n, "VK_KHR_win32_keyed_mutex");
            }

            const prio: f32 = 1.0;
            const q_ci = VkDeviceQueueCreateInfo{
                .queueFamilyIndex = self.queue_family,
                .pQueuePriorities = @ptrCast(&prio),
            };
            var enable_ycbcr = VkPhysicalDeviceSamplerYcbcrConversionFeatures{
                .samplerYcbcrConversion = VK_TRUE,
            };
            const dev_ci = VkDeviceCreateInfo{
                .pNext = if (self.has_ycbcr) &enable_ycbcr else null,
                .queueCreateInfoCount = 1,
                .pQueueCreateInfos = @ptrCast(&q_ci),
                .enabledExtensionCount = dev_ext_n,
                .ppEnabledExtensionNames = if (dev_ext_n > 0) &dev_exts else null,
            };
            var dev: ?VkDevice = null;
            if (self.ifns.createDevice(self.phys.?, &dev_ci, null, &dev) != VK_SUCCESS or dev == null) {
                return error.VulkanDeviceCreateFailed;
            }
            self.dev = dev.?;
            self.owns_device = true;
        }

        self.dfns = DeviceFns.load(self.ifns.getDeviceProcAddr, self.dev.?) orelse return error.VulkanDeviceProcsMissing;
        self.has_sync_fd = is_linux and self.dfns.importSemaphoreFdKHR != null;
        self.has_foreign_qf = is_linux and self.owns_device;
        if (self.queue == null) {
            self.dfns.getDeviceQueue(self.dev.?, self.queue_family, 0, &self.queue);
            if (self.queue == null) return error.VulkanQueueMissing;
        }

        const pool_ci = VkCommandPoolCreateInfo{ .queueFamilyIndex = self.queue_family };
        if (self.dfns.createCommandPool(self.dev.?, &pool_ci, null, &self.cmd_pool) != VK_SUCCESS) {
            return error.VulkanCommandPoolFailed;
        }

        const cb_ci = VkCommandBufferAllocateInfo{ .commandPool = self.cmd_pool };
        if (self.dfns.allocateCommandBuffers(self.dev.?, &cb_ci, &self.main_cb) != VK_SUCCESS or self.main_cb == null) {
            return error.VulkanCommandBufferFailed;
        }
        if (self.dfns.allocateCommandBuffers(self.dev.?, &cb_ci, &self.aux_cb) != VK_SUCCESS or self.aux_cb == null) {
            return error.VulkanCommandBufferFailed;
        }

        const fence_ci = VkFenceCreateInfo{};
        if (self.dfns.createFence(self.dev.?, &fence_ci, null, &self.main_fence) != VK_SUCCESS or
            self.dfns.createFence(self.dev.?, &fence_ci, null, &self.aux_fence) != VK_SUCCESS)
        {
            return error.VulkanFenceFailed;
        }
        const sem_ci = VkSemaphoreCreateInfo{};
        _ = self.dfns.createSemaphore(self.dev.?, &sem_ci, null, &self.acq_sem);
        _ = self.dfns.createSemaphore(self.dev.?, &sem_ci, null, &self.done_sem);

        for (&self.frames) |*slot| {
            if (self.dfns.allocateCommandBuffers(self.dev.?, &cb_ci, &slot.cb) != VK_SUCCESS or slot.cb == null) {
                return error.VulkanCommandBufferFailed;
            }
            if (self.dfns.createFence(self.dev.?, &fence_ci, null, &slot.fence) != VK_SUCCESS) {
                return error.VulkanFenceFailed;
            }
            _ = self.dfns.createSemaphore(self.dev.?, &sem_ci, null, &slot.acq_sem);
            _ = self.dfns.createSemaphore(self.dev.?, &sem_ci, null, &slot.done_sem);
        }

        return self;
    }

    fn hasExt(exts: []const VkExtensionProperties, target: []const u8) bool {
        for (exts) |*e| {
            const nul = std.mem.findScalar(u8, &e.extensionName, 0) orelse e.extensionName.len;
            if (std.mem.eql(u8, e.extensionName[0..nul], target)) return true;
        }
        return false;
    }

    pub fn rawInstance(self: *const NativeVulkan2D) ?*anyopaque {
        return if (self.inst) |p| @ptrCast(p) else null;
    }

    pub fn rawPhysicalDevice(self: *const NativeVulkan2D) ?*anyopaque {
        return if (self.phys) |p| @ptrCast(p) else null;
    }

    pub fn rawDevice(self: *const NativeVulkan2D) ?*anyopaque {
        return if (self.dev) |p| @ptrCast(p) else null;
    }

    pub fn rawQueue(self: *const NativeVulkan2D) ?*anyopaque {
        return if (self.queue) |p| @ptrCast(p) else null;
    }

    fn waitSlotIdle(self: *NativeVulkan2D, slot_idx: usize) void {
        const dev = self.dev orelse return;
        const slot = &self.frames[slot_idx % FRAMES_IN_FLIGHT];
        if (slot.in_flight and slot.fence != 0) {
            _ = self.dfns.waitForFences(dev, 1, @ptrCast(&slot.fence), VK_TRUE, ~@as(u64, 0));
            slot.in_flight = false;
        }
        if (slot.pending_fb != 0) {
            self.dfns.destroyFramebuffer(dev, slot.pending_fb, null);
            slot.pending_fb = 0;
        }
    }

    pub fn waitMainIdle(self: *NativeVulkan2D) void {
        const dev = self.dev orelse return;
        if (self.main_in_flight and self.main_fence != 0) {
            _ = self.dfns.waitForFences(dev, 1, @ptrCast(&self.main_fence), VK_TRUE, ~@as(u64, 0));
            self.main_in_flight = false;
        }
        self.main_completed_serial = self.main_submit_serial;
    }

    /// Non-blocking poll of `main_fence` returning the highest completed 2D render serial.
    pub fn pollMainFenceCompleted(self: *NativeVulkan2D) u64 {
        if (!self.main_in_flight) {
            self.main_completed_serial = self.main_submit_serial;
            return self.main_completed_serial;
        }
        const dev = self.dev orelse return self.main_completed_serial;
        if (self.main_fence != 0) {
            if (self.dfns.getFenceStatus) |getStatus| {
                if (getStatus(dev, self.main_fence) == VK_SUCCESS) {
                    self.main_in_flight = false;
                    self.main_completed_serial = self.main_submit_serial;
                }
            }
        }
        return self.main_completed_serial;
    }

    /// Wait only for in-flight frame fences (cheaper and finer-grained than `vkDeviceWaitIdle`).
    pub fn waitAllFramesIdle(self: *NativeVulkan2D) void {
        self.waitMainIdle();
        for (0..FRAMES_IN_FLIGHT) |i| {
            self.waitSlotIdle(i);
        }
        self.drainRetiredImports();
    }

    /// Maps the last recorded Vulkan failure code to a structured `PresentError`.
    pub fn lastPresentError(self: *const NativeVulkan2D) scheduler.PresentError {
        return switch (self.last_vk_result) {
            VK_ERROR_OUT_OF_DATE_KHR => error.SwapchainOutOfDate,
            VK_ERROR_DEVICE_LOST => error.DeviceLost,
            VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_OUT_OF_DEVICE_MEMORY => error.OutOfMemory,
            else => error.PresentFailed,
        };
    }

    fn allocSlotPresentDescSet(self: *NativeVulkan2D, slot: *FrameSlot, layout: u64) ?u64 {
        const dev = self.dev orelse return null;
        if (slot.present_desc_pool == 0) {
            const sizes = [1]VkDescriptorPoolSize{
                .{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 32 },
            };
            const dp_ci = VkDescriptorPoolCreateInfo{
                .maxSets = 16,
                .poolSizeCount = 1,
                .pPoolSizes = &sizes,
            };
            if (self.dfns.createDescriptorPool(dev, &dp_ci, null, &slot.present_desc_pool) != VK_SUCCESS or
                slot.present_desc_pool == 0)
            {
                return null;
            }
        } else {
            _ = self.dfns.resetDescriptorPool(dev, slot.present_desc_pool, 0);
        }
        const ai = VkDescriptorSetAllocateInfo{
            .descriptorPool = slot.present_desc_pool,
            .pSetLayouts = @ptrCast(&layout),
        };
        var ds: u64 = 0;
        if (self.dfns.allocateDescriptorSets(dev, &ai, @ptrCast(&ds)) != VK_SUCCESS or ds == 0) return null;
        return ds;
    }

    pub fn destroy(self: *NativeVulkan2D, gpa: std.mem.Allocator) void {
        if (self.dev) |dev| {
            self.waitAllFramesIdle();
            _ = self.dfns.deviceWaitIdle(dev);

            for (&self.layer_pool) |*l| l.destroy(dev, &self.dfns);
            self.blur_ping.destroy(dev, &self.dfns);
            self.blur_pong.destroy(dev, &self.dfns);
            self.linear_comp.destroy(dev, &self.dfns);
            self.sub_stage_rt.destroy(dev, &self.dfns);

            self.glyph_tex.destroy(dev, &self.dfns);
            self.glyph_color_tex.destroy(dev, &self.dfns);
            self.grad_tex.destroy(dev, &self.dfns);
            self.dummy_tex.destroy(dev, &self.dfns);

            self.upload_staging.destroy(dev, &self.dfns);
            self.clip_ssbo.destroy(dev, &self.dfns);
            self.prim_ssbo.destroy(dev, &self.dfns);
            self.vb.destroy(dev, &self.dfns);

            for (self.desc_pools.items) |dp| {
                if (dp != 0) self.dfns.destroyDescriptorPool(dev, dp, null);
            }
            self.desc_pools.deinit(gpa);
            self.desc_pools = .empty;

            for (&self.present_slots) |*ps| {
                if (ps.pipe_screen != 0) self.dfns.destroyPipeline(dev, ps.pipe_screen, null);
                if (ps.pipe_plus != 0) self.dfns.destroyPipeline(dev, ps.pipe_plus, null);
                if (ps.pipe_opaque != 0) self.dfns.destroyPipeline(dev, ps.pipe_opaque, null);
                if (ps.pipe_src_over != 0) self.dfns.destroyPipeline(dev, ps.pipe_src_over, null);
                if (ps.rp_clear != 0) self.dfns.destroyRenderPass(dev, ps.rp_clear, null);
                if (ps.rp_load != 0) self.dfns.destroyRenderPass(dev, ps.rp_load, null);
                ps.* = .{};
            }

            if (self.pipe_blend_f16 != 0) self.dfns.destroyPipeline(dev, self.pipe_blend_f16, null);
            if (self.pipe_blur_f16 != 0) self.dfns.destroyPipeline(dev, self.pipe_blur_f16, null);
            if (self.pipe_2d_f16_src_in_p2 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_src_in_p2, null);
            if (self.pipe_2d_f16_src_in_p1 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_src_in_p1, null);
            if (self.pipe_2d_f16_xor != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_xor, null);
            if (self.pipe_2d_f16_src_atop != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_src_atop, null);
            if (self.pipe_2d_f16_dst_over != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_dst_over, null);
            if (self.pipe_2d_f16_screen != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_screen, null);
            if (self.pipe_2d_f16_mul_p2 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_mul_p2, null);
            if (self.pipe_2d_f16_mul_p1 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_mul_p1, null);
            if (self.pipe_2d_f16_plus != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_plus, null);
            if (self.pipe_2d_f16_dst_out != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_dst_out, null);
            if (self.pipe_2d_f16_src_over != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_f16_src_over, null);
            if (self.rp_f16_load != 0) self.dfns.destroyRenderPass(dev, self.rp_f16_load, null);
            if (self.rp_f16_clear != 0) self.dfns.destroyRenderPass(dev, self.rp_f16_clear, null);

            if (self.pipe_blend != 0) self.dfns.destroyPipeline(dev, self.pipe_blend, null);
            if (self.pipe_blur != 0) self.dfns.destroyPipeline(dev, self.pipe_blur, null);
            if (self.pipe_2d_src_in_p2 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_src_in_p2, null);
            if (self.pipe_2d_src_in_p1 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_src_in_p1, null);
            if (self.pipe_2d_xor != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_xor, null);
            if (self.pipe_2d_src_atop != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_src_atop, null);
            if (self.pipe_2d_dst_over != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_dst_over, null);
            if (self.pipe_2d_screen != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_screen, null);
            if (self.pipe_2d_mul_p2 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_mul_p2, null);
            if (self.pipe_2d_mul_p1 != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_mul_p1, null);
            if (self.pipe_2d_plus != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_plus, null);
            if (self.pipe_2d_dst_out != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_dst_out, null);
            if (self.pipe_2d_src_over != 0) self.dfns.destroyPipeline(dev, self.pipe_2d_src_over, null);

            if (self.rp_rgba_load != 0) self.dfns.destroyRenderPass(dev, self.rp_rgba_load, null);
            if (self.rp_rgba_clear != 0) self.dfns.destroyRenderPass(dev, self.rp_rgba_clear, null);

            if (self.pl_vid != 0) self.dfns.destroyPipelineLayout(dev, self.pl_vid, null);
            if (self.pl_blend != 0) self.dfns.destroyPipelineLayout(dev, self.pl_blend, null);
            if (self.pl_blur != 0) self.dfns.destroyPipelineLayout(dev, self.pl_blur, null);
            if (self.pl_2d != 0) self.dfns.destroyPipelineLayout(dev, self.pl_2d, null);

            if (self.dsl_vid != 0) self.dfns.destroyDescriptorSetLayout(dev, self.dsl_vid, null);
            if (self.dsl_blend != 0) self.dfns.destroyDescriptorSetLayout(dev, self.dsl_blend, null);
            if (self.dsl_blur != 0) self.dfns.destroyDescriptorSetLayout(dev, self.dsl_blur, null);
            if (self.dsl_2d != 0) self.dfns.destroyDescriptorSetLayout(dev, self.dsl_2d, null);

            if (self.samp_nearest != 0) self.dfns.destroySampler(dev, self.samp_nearest, null);
            if (self.samp_linear != 0) self.dfns.destroySampler(dev, self.samp_linear, null);

            if (self.sm_ycbcr_frag != 0) self.dfns.destroyShaderModule(dev, self.sm_ycbcr_frag, null);
            if (self.sm_vid_frag != 0) self.dfns.destroyShaderModule(dev, self.sm_vid_frag, null);
            if (self.sm_vid_vert != 0) self.dfns.destroyShaderModule(dev, self.sm_vid_vert, null);
            if (self.sm_blend_frag != 0) self.dfns.destroyShaderModule(dev, self.sm_blend_frag, null);
            if (self.sm_blend_vert != 0) self.dfns.destroyShaderModule(dev, self.sm_blend_vert, null);
            if (self.sm_blur_frag != 0) self.dfns.destroyShaderModule(dev, self.sm_blur_frag, null);
            if (self.sm_blur_vert != 0) self.dfns.destroyShaderModule(dev, self.sm_blur_vert, null);
            if (self.sm_2d_frag != 0) self.dfns.destroyShaderModule(dev, self.sm_2d_frag, null);
            if (self.sm_2d_vert != 0) self.dfns.destroyShaderModule(dev, self.sm_2d_vert, null);

            for (&self.frames) |*slot| {
                if (slot.pending_fb != 0) self.dfns.destroyFramebuffer(dev, slot.pending_fb, null);
                if (slot.present_desc_pool != 0) self.dfns.destroyDescriptorPool(dev, slot.present_desc_pool, null);
                for (slot.ext_wait_sems) |s| {
                    if (s != 0) self.dfns.destroySemaphore(dev, s, null);
                }
                if (slot.done_sem != 0) self.dfns.destroySemaphore(dev, slot.done_sem, null);
                if (slot.acq_sem != 0) self.dfns.destroySemaphore(dev, slot.acq_sem, null);
                if (slot.fence != 0) self.dfns.destroyFence(dev, slot.fence, null);
                slot.* = .{};
            }
            if (self.done_sem != 0) self.dfns.destroySemaphore(dev, self.done_sem, null);
            if (self.acq_sem != 0) self.dfns.destroySemaphore(dev, self.acq_sem, null);
            for (self.main_ext_wait_sems) |s| {
                if (s != 0) self.dfns.destroySemaphore(dev, s, null);
            }
            var evicted: ext.ImportCache(TransientImport).Evicted = .{};
            self.ext_cache.dropAll(&evicted);
            for (evicted.slice()) |imp| {
                var mut = imp;
                mut.destroy(dev, &self.dfns);
            }
            for (self.retired_imports.items) |r| {
                var mut = r.imp;
                mut.destroy(dev, &self.dfns);
            }
            self.retired_imports.deinit(gpa);
            self.retired_imports = .empty;
            if (self.aux_fence != 0) self.dfns.destroyFence(dev, self.aux_fence, null);
            if (self.main_fence != 0) self.dfns.destroyFence(dev, self.main_fence, null);
            if (self.cmd_pool != 0) self.dfns.destroyCommandPool(dev, self.cmd_pool, null);

            if (self.owns_device) self.dfns.destroyDevice(dev, null);
        } else {
            self.desc_pools.deinit(gpa);
        }
        if (self.inst) |inst| {
            if (self.owns_instance) self.ifns.destroyInstance(inst, null);
        }
        self.* = .{};
    }

    pub fn findMemoryType(self: *const NativeVulkan2D, type_bits: u32, required_flags: u32) ?u32 {
        var i: u32 = 0;
        while (i < self.mem_props.memoryTypeCount) : (i += 1) {
            if ((type_bits & (@as(u32, 1) << @intCast(i))) != 0 and
                (self.mem_props.memoryTypes[i].propertyFlags & required_flags) == required_flags)
            {
                return i;
            }
        }
        return null;
    }

    fn ensureHostBuffer(self: *NativeVulkan2D, hb: *HostBuffer, min_bytes: usize, usage: u32) bool {
        const dev = self.dev orelse return false;
        const need = @max(min_bytes, 64);
        if (hb.buf != 0 and hb.mapped != null and hb.cap_bytes >= need) {
            if (hb.cap_bytes > VK_WARM_HOST_BYTES and hb.cap_bytes > need *| 4) {
                self.waitAllFramesIdle();
            } else {
                return true;
            }
        } else if (hb.buf != 0) {
            self.waitAllFramesIdle();
        }

        hb.destroy(dev, &self.dfns);
        const cap = roundVkBufCap(need);
        const bci = VkBufferCreateInfo{
            .size = cap,
            .usage = usage,
        };
        var buf: u64 = 0;
        if (self.dfns.createBuffer(dev, &bci, null, &buf) != VK_SUCCESS or buf == 0) return false;

        var req: VkMemoryRequirements = undefined;
        self.dfns.getBufferMemoryRequirements(dev, buf, &req);

        var coherent = true;
        const mem_idx = self.findMemoryType(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) orelse blk: {
            coherent = false;
            break :blk (self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) orelse {
                self.dfns.destroyBuffer(dev, buf, null);
                return false;
            });
        };

        const aci = VkMemoryAllocateInfo{
            .allocationSize = req.size,
            .memoryTypeIndex = mem_idx,
        };
        var mem: u64 = 0;
        if (self.dfns.allocateMemory(dev, &aci, null, &mem) != VK_SUCCESS or mem == 0) {
            self.dfns.destroyBuffer(dev, buf, null);
            return false;
        }
        if (self.dfns.bindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
            self.dfns.freeMemory(dev, mem, null);
            self.dfns.destroyBuffer(dev, buf, null);
            return false;
        }
        var ptr: ?*anyopaque = null;
        if (self.dfns.mapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS or ptr == null) {
            self.dfns.freeMemory(dev, mem, null);
            self.dfns.destroyBuffer(dev, buf, null);
            return false;
        }

        hb.* = .{
            .buf = buf,
            .mem = mem,
            .mapped = @ptrCast(ptr.?),
            .cap_bytes = cap,
            .coherent = coherent,
        };
        return true;
    }

    fn writeHostBuffer(self: *NativeVulkan2D, hb: *HostBuffer, data: []const u8, usage: u32) bool {
        if (!self.ensureHostBuffer(hb, data.len, usage)) return false;
        if (data.len == 0) return true;
        @memcpy(hb.mapped.?[0..data.len], data);
        if (!hb.coherent) {
            const rng = VkMappedMemoryRange{ .memory = hb.mem };
            _ = self.dfns.flushMappedMemoryRanges(self.dev.?, 1, @ptrCast(&rng));
        }
        return true;
    }

    fn createShader(self: *const NativeVulkan2D, code: []const u32) ?u64 {
        const dev = self.dev orelse return null;
        const ci = VkShaderModuleCreateInfo{
            .codeSize = code.len * 4,
            .pCode = code.ptr,
        };
        var sm: u64 = 0;
        if (self.dfns.createShaderModule(dev, &ci, null, &sm) != VK_SUCCESS or sm == 0) return null;
        return sm;
    }

    fn createColorRenderPass(self: *const NativeVulkan2D, format: u32, clear: bool) ?u64 {
        const dev = self.dev orelse return null;
        const att = VkAttachmentDescription{
            .format = format,
            .loadOp = if (clear) VK_ATTACHMENT_LOAD_OP_CLEAR else VK_ATTACHMENT_LOAD_OP_LOAD,
            .initialLayout = if (clear) VK_IMAGE_LAYOUT_UNDEFINED else VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        const ref = VkAttachmentReference{};
        const sub = VkSubpassDescription{ .pColorAttachments = &ref };
        const rp_ci = VkRenderPassCreateInfo{
            .pAttachments = &att,
            .pSubpasses = &sub,
        };
        var rp: u64 = 0;
        if (self.dfns.createRenderPass(dev, &rp_ci, null, &rp) != VK_SUCCESS or rp == 0) return null;
        return rp;
    }

    fn createGraphicsPipe(
        self: *const NativeVulkan2D,
        vs: u64,
        fs: u64,
        layout: u64,
        rp: u64,
        with_vertex_input: bool,
        blend_mode: enum { opaque_copy, src_over, dst_out, plus, mul_p1, mul_p2, screen, dst_over, src_atop, xor, src_in_p1, src_in_p2 },
    ) ?u64 {
        const dev = self.dev orelse return null;
        const stages = [2]VkPipelineShaderStageCreateInfo{
            .{ .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs },
            .{ .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs },
        };

        const bind_desc = [1]VkVertexInputBindingDescription{.{ .stride = @sizeOf(n2d.GpuVertex) }};
        const attr_descs = [4]VkVertexInputAttributeDescription{
            .{ .location = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = @offsetOf(n2d.GpuVertex, "pos") },
            .{ .location = 1, .format = VK_FORMAT_R32G32_SFLOAT, .offset = @offsetOf(n2d.GpuVertex, "uv") },
            .{ .location = 2, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = @offsetOf(n2d.GpuVertex, "color") },
            .{ .location = 3, .format = VK_FORMAT_R32_UINT, .offset = @offsetOf(n2d.GpuVertex, "prim_idx") },
        };
        const vi = if (with_vertex_input)
            VkPipelineVertexInputStateCreateInfo{
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &bind_desc,
                .vertexAttributeDescriptionCount = 4,
                .pVertexAttributeDescriptions = &attr_descs,
            }
        else
            VkPipelineVertexInputStateCreateInfo{};

        const ia = VkPipelineInputAssemblyStateCreateInfo{};
        const vp = VkPipelineViewportStateCreateInfo{};
        const rs = VkPipelineRasterizationStateCreateInfo{};
        const ms = VkPipelineMultisampleStateCreateInfo{};
        const blend_att: VkPipelineColorBlendAttachmentState = switch (blend_mode) {
            .opaque_copy => .{ .blendEnable = VK_FALSE },
            .src_over => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .dst_out => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .plus => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            },
            .mul_p1 => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            },
            .mul_p2 => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .screen => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .dst_over => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            },
            .src_atop => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_DST_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .xor => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
            .src_in_p1 => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            },
            .src_in_p2 => .{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_DST_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
        };
        const cb_state = VkPipelineColorBlendStateCreateInfo{ .pAttachments = &blend_att };
        const dyn_states = [2]u32{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        const dyn = VkPipelineDynamicStateCreateInfo{
            .dynamicStateCount = 2,
            .pDynamicStates = &dyn_states,
        };

        const gp_ci = VkGraphicsPipelineCreateInfo{
            .pStages = &stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vp,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pColorBlendState = &cb_state,
            .pDynamicState = &dyn,
            .layout = layout,
            .renderPass = rp,
        };
        var pipe: u64 = 0;
        if (self.dfns.createGraphicsPipelines(dev, 0, 1, @ptrCast(&gp_ci), null, @ptrCast(&pipe)) != VK_SUCCESS or pipe == 0) {
            return null;
        }
        return pipe;
    }

    pub fn uploadRgbaTexture(self: *NativeVulkan2D, rgba_ptr: [*]const u8, w: u32, h: u32) ?VkOwnedTex {
        return self.uploadTextureFormat(rgba_ptr, w, h, VK_FORMAT_R8G8B8A8_UNORM, 4);
    }

    pub fn uploadTextureFormat(self: *NativeVulkan2D, bytes_ptr: [*]const u8, w: u32, h: u32, format: u32, bpp: usize) ?VkOwnedTex {
        if (w == 0 or h == 0 or bpp == 0) return null;
        const dev = self.dev orelse return null;
        const queue = self.queue orelse return null;
        const cb = self.aux_cb orelse return null;

        const byte_len = @as(usize, w) * @as(usize, h) * bpp;
        if (!self.writeHostBuffer(&self.upload_staging, bytes_ptr[0..byte_len], VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
            return null;
        }

        var out: VkOwnedTex = .{ .w = w, .h = h, .format = format };
        const img_ci = VkImageCreateInfo{
            .format = format,
            .extent = .{ .width = w, .height = h, .depth = 1 },
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &out.image) != VK_SUCCESS or out.image == 0) return null;

        var req: VkMemoryRequirements = undefined;
        self.dfns.getImageMemoryRequirements(dev, out.image, &req);
        const mem_idx = self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
            self.findMemoryType(req.memoryTypeBits, 0) orelse {
            out.destroy(dev, &self.dfns);
            return null;
        };
        const alloc_ci = VkMemoryAllocateInfo{ .allocationSize = req.size, .memoryTypeIndex = mem_idx };
        if (self.dfns.allocateMemory(dev, &alloc_ci, null, &out.memory) != VK_SUCCESS or out.memory == 0) {
            out.destroy(dev, &self.dfns);
            return null;
        }
        if (self.dfns.bindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS) {
            out.destroy(dev, &self.dfns);
            return null;
        }
        const view_ci = VkImageViewCreateInfo{
            .image = out.image,
            .format = format,
            // Map R8_UNORM monochrome glyph atlas onto `.a` (1, 1, 1, R) so the
            // shared SPIR-V fragment shader reads coverage from `s.a` without recompilation.
            .components = if (format == VK_FORMAT_R8_UNORM)
                .{ .r = 2, .g = 2, .b = 2, .a = 3 }
            else
                .{},
        };
        if (self.dfns.createImageView(dev, &view_ci, null, &out.view) != VK_SUCCESS or out.view == 0) {
            out.destroy(dev, &self.dfns);
            return null;
        }

        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) {
            out.destroy(dev, &self.dfns);
            return null;
        }
        cmdTransitionImage(&self.dfns, cb, out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        const copy_reg = VkBufferImageCopy{
            .imageExtent = .{ .width = w, .height = h, .depth = 1 },
        };
        self.dfns.cmdCopyBufferToImage(cb, self.upload_staging.buf, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, @ptrCast(&copy_reg));
        cmdTransitionImage(&self.dfns, cb, out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) {
            out.destroy(dev, &self.dfns);
            return null;
        }

        _ = self.dfns.resetFences(dev, 1, @ptrCast(&self.aux_fence));
        const submit = VkSubmitInfo{ .pCommandBuffers = &cb };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), self.aux_fence) != VK_SUCCESS or
            self.dfns.waitForFences(dev, 1, @ptrCast(&self.aux_fence), VK_TRUE, ~@as(u64, 0)) != VK_SUCCESS)
        {
            out.destroy(dev, &self.dfns);
            return null;
        }
        out.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return out;
    }

    /// Overwrite an existing RGBA8 `VkOwnedTex` in-place via staging `vkCmdCopyBufferToImage`,
    /// avoiding per-frame `vkCreateImage` / `vkAllocateMemory` / `vkCreateImageView`.
    /// Caller must ensure no in-flight frame still references `tex` (confirmed via `main_fence`).
    pub fn updateRgbaTexture(self: *NativeVulkan2D, tex: *VkOwnedTex, rgba_ptr: [*]const u8) bool {
        if (tex.image == 0 or tex.view == 0 or tex.w == 0 or tex.h == 0 or tex.format != VK_FORMAT_R8G8B8A8_UNORM) return false;
        const dev = self.dev orelse return false;
        const queue = self.queue orelse return false;
        const cb = self.aux_cb orelse return false;

        const byte_len = @as(usize, tex.w) * @as(usize, tex.h) * 4;
        if (!self.writeHostBuffer(&self.upload_staging, rgba_ptr[0..byte_len], VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
            return false;
        }

        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return false;
        cmdTransitionImage(&self.dfns, cb, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        const copy_reg = VkBufferImageCopy{
            .imageExtent = .{ .width = tex.w, .height = tex.h, .depth = 1 },
        };
        self.dfns.cmdCopyBufferToImage(cb, self.upload_staging.buf, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, @ptrCast(&copy_reg));
        cmdTransitionImage(&self.dfns, cb, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) return false;

        _ = self.dfns.resetFences(dev, 1, @ptrCast(&self.aux_fence));
        const submit = VkSubmitInfo{ .pCommandBuffers = &cb };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), self.aux_fence) != VK_SUCCESS or
            self.dfns.waitForFences(dev, 1, @ptrCast(&self.aux_fence), VK_TRUE, ~@as(u64, 0)) != VK_SUCCESS)
        {
            return false;
        }
        tex.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return true;
    }

    fn ensurePipelineReady(self: *NativeVulkan2D, gpa: std.mem.Allocator) bool {
        if (self.ready) return true;
        if (self.pipeline_failed) return false;
        const dev = self.dev orelse return false;
        defer if (!self.ready) {
            self.pipeline_failed = true;
        };

        self.sm_2d_vert = self.createShader(&kSpv_2d_vert) orelse return false;
        self.sm_2d_frag = self.createShader(&kSpv_2d_frag) orelse return false;
        self.sm_blur_vert = self.createShader(&kSpv_blur_vert) orelse return false;
        self.sm_blur_frag = self.createShader(&kSpv_blur_frag) orelse return false;
        self.sm_blend_vert = self.createShader(&kSpv_blend_vert) orelse return false;
        self.sm_blend_frag = self.createShader(&kSpv_blend_frag) orelse return false;
        self.sm_vid_vert = self.createShader(&kSpv_vid_vert) orelse return false;
        self.sm_vid_frag = self.createShader(&kSpv_vid_frag) orelse return false;
        self.sm_ycbcr_frag = self.createShader(&kSpv_ycbcr_frag) orelse return false;

        const samp_lin = VkSamplerCreateInfo{ .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR };
        if (self.dfns.createSampler(dev, &samp_lin, null, &self.samp_linear) != VK_SUCCESS) return false;
        const samp_near = VkSamplerCreateInfo{ .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST };
        if (self.dfns.createSampler(dev, &samp_near, null, &self.samp_nearest) != VK_SUCCESS) return false;

        const white = [4]u8{ 255, 255, 255, 255 };
        self.dummy_tex = self.uploadRgbaTexture(&white, 1, 1) orelse return false;

        // 2D layout: binding 0 = u_tex0, binding 1 = PrimBuf SSBO, binding 2 = ClipBuf SSBO
        const b_2d = [3]VkDescriptorSetLayoutBinding{
            .{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            .{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            .{ .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        const dsl_2d_ci = VkDescriptorSetLayoutCreateInfo{ .bindingCount = 3, .pBindings = &b_2d };
        if (self.dfns.createDescriptorSetLayout(dev, &dsl_2d_ci, null, &self.dsl_2d) != VK_SUCCESS) return false;

        const b_blur = [1]VkDescriptorSetLayoutBinding{
            .{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        const dsl_blur_ci = VkDescriptorSetLayoutCreateInfo{ .bindingCount = 1, .pBindings = &b_blur };
        if (self.dfns.createDescriptorSetLayout(dev, &dsl_blur_ci, null, &self.dsl_blur) != VK_SUCCESS) return false;

        const b_vid = [2]VkDescriptorSetLayoutBinding{
            .{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            .{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        const dsl_vid_ci = VkDescriptorSetLayoutCreateInfo{ .bindingCount = 2, .pBindings = &b_vid };
        if (self.dfns.createDescriptorSetLayout(dev, &dsl_vid_ci, null, &self.dsl_vid) != VK_SUCCESS) return false;
        if (self.dfns.createDescriptorSetLayout(dev, &dsl_vid_ci, null, &self.dsl_blend) != VK_SUCCESS) return false;

        const pc_2d = VkPushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .size = @sizeOf(DrawPush) };
        const pl_2d_ci = VkPipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&self.dsl_2d),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc_2d),
        };
        if (self.dfns.createPipelineLayout(dev, &pl_2d_ci, null, &self.pl_2d) != VK_SUCCESS) return false;

        const pc_blur = VkPushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .size = @sizeOf(BlurPush) };
        const pl_blur_ci = VkPipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&self.dsl_blur),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc_blur),
        };
        if (self.dfns.createPipelineLayout(dev, &pl_blur_ci, null, &self.pl_blur) != VK_SUCCESS) return false;

        const pc_blend = VkPushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .size = @sizeOf(BlendPush) };
        const pl_blend_ci = VkPipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&self.dsl_blend),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc_blend),
        };
        if (self.dfns.createPipelineLayout(dev, &pl_blend_ci, null, &self.pl_blend) != VK_SUCCESS) return false;

        const pc_vid = VkPushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .size = @sizeOf(VideoPush) };
        const pl_vid_ci = VkPipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&self.dsl_vid),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc_vid),
        };
        if (self.dfns.createPipelineLayout(dev, &pl_vid_ci, null, &self.pl_vid) != VK_SUCCESS) return false;

        self.rp_rgba_clear = self.createColorRenderPass(VK_FORMAT_R8G8B8A8_UNORM, true) orelse return false;
        self.rp_rgba_load = self.createColorRenderPass(VK_FORMAT_R8G8B8A8_UNORM, false) orelse return false;

        self.pipe_2d_src_over = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .src_over) orelse return false;
        self.pipe_2d_dst_out = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .dst_out) orelse return false;
        self.pipe_2d_plus = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .plus) orelse return false;
        self.pipe_2d_mul_p1 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .mul_p1) orelse return false;
        self.pipe_2d_mul_p2 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .mul_p2) orelse return false;
        self.pipe_2d_screen = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .screen) orelse return false;
        self.pipe_2d_dst_over = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .dst_over) orelse return false;
        self.pipe_2d_src_atop = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .src_atop) orelse return false;
        self.pipe_2d_xor = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .xor) orelse return false;
        self.pipe_2d_src_in_p1 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .src_in_p1) orelse return false;
        self.pipe_2d_src_in_p2 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, self.rp_rgba_clear, true, .src_in_p2) orelse return false;
        self.pipe_blur = self.createGraphicsPipe(self.sm_blur_vert, self.sm_blur_frag, self.pl_blur, self.rp_rgba_clear, false, .opaque_copy) orelse return false;
        self.pipe_blend = self.createGraphicsPipe(self.sm_blend_vert, self.sm_blend_frag, self.pl_blend, self.rp_rgba_clear, false, .opaque_copy) orelse return false;

        if (!self.ensureHostBuffer(&self.vb, @sizeOf(n2d.GpuVertex) * 6, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return false;
        if (!self.ensureHostBuffer(&self.prim_ssbo, @sizeOf(n2d.GpuPrim), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
        if (!self.ensureHostBuffer(&self.clip_ssbo, @sizeOf(n2d.GpuClip), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
        if (self.allocNewDescriptorPool(gpa) == null) return false;

        self.ready = true;
        return true;
    }

    fn ensureF16Pipelines(self: *NativeVulkan2D) bool {
        if (self.f16_ready) return true;
        if (self.f16_failed or !self.ready) return false;
        const dev = self.dev orelse return false;

        var rpc: u64 = 0;
        var rpl: u64 = 0;
        var p_so: u64 = 0;
        var p_do: u64 = 0;
        var p_pl: u64 = 0;
        var p_m1: u64 = 0;
        var p_m2: u64 = 0;
        var p_sc: u64 = 0;
        var p_do2: u64 = 0;
        var p_sa: u64 = 0;
        var p_xr: u64 = 0;
        var p_si1: u64 = 0;
        var p_si2: u64 = 0;
        var p_bl: u64 = 0;
        var p_bm: u64 = 0;
        var ok = false;
        defer if (!ok) {
            if (p_bm != 0) self.dfns.destroyPipeline(dev, p_bm, null);
            if (p_bl != 0) self.dfns.destroyPipeline(dev, p_bl, null);
            if (p_si2 != 0) self.dfns.destroyPipeline(dev, p_si2, null);
            if (p_si1 != 0) self.dfns.destroyPipeline(dev, p_si1, null);
            if (p_xr != 0) self.dfns.destroyPipeline(dev, p_xr, null);
            if (p_sa != 0) self.dfns.destroyPipeline(dev, p_sa, null);
            if (p_do2 != 0) self.dfns.destroyPipeline(dev, p_do2, null);
            if (p_sc != 0) self.dfns.destroyPipeline(dev, p_sc, null);
            if (p_m2 != 0) self.dfns.destroyPipeline(dev, p_m2, null);
            if (p_m1 != 0) self.dfns.destroyPipeline(dev, p_m1, null);
            if (p_pl != 0) self.dfns.destroyPipeline(dev, p_pl, null);
            if (p_do != 0) self.dfns.destroyPipeline(dev, p_do, null);
            if (p_so != 0) self.dfns.destroyPipeline(dev, p_so, null);
            if (rpl != 0) self.dfns.destroyRenderPass(dev, rpl, null);
            if (rpc != 0) self.dfns.destroyRenderPass(dev, rpc, null);
            self.f16_failed = true;
        };

        rpc = self.createColorRenderPass(VK_FORMAT_R16G16B16A16_SFLOAT, true) orelse return false;
        rpl = self.createColorRenderPass(VK_FORMAT_R16G16B16A16_SFLOAT, false) orelse return false;
        p_so = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .src_over) orelse return false;
        p_do = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .dst_out) orelse return false;
        p_pl = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .plus) orelse return false;
        p_m1 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .mul_p1) orelse return false;
        p_m2 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .mul_p2) orelse return false;
        p_sc = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .screen) orelse return false;
        p_do2 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .dst_over) orelse return false;
        p_sa = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .src_atop) orelse return false;
        p_xr = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .xor) orelse return false;
        p_si1 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .src_in_p1) orelse return false;
        p_si2 = self.createGraphicsPipe(self.sm_2d_vert, self.sm_2d_frag, self.pl_2d, rpc, true, .src_in_p2) orelse return false;
        p_bl = self.createGraphicsPipe(self.sm_blur_vert, self.sm_blur_frag, self.pl_blur, rpc, false, .opaque_copy) orelse return false;
        p_bm = self.createGraphicsPipe(self.sm_blend_vert, self.sm_blend_frag, self.pl_blend, rpc, false, .opaque_copy) orelse return false;

        self.rp_f16_clear = rpc;
        self.rp_f16_load = rpl;
        self.pipe_2d_f16_src_over = p_so;
        self.pipe_2d_f16_dst_out = p_do;
        self.pipe_2d_f16_plus = p_pl;
        self.pipe_2d_f16_mul_p1 = p_m1;
        self.pipe_2d_f16_mul_p2 = p_m2;
        self.pipe_2d_f16_screen = p_sc;
        self.pipe_2d_f16_dst_over = p_do2;
        self.pipe_2d_f16_src_atop = p_sa;
        self.pipe_2d_f16_xor = p_xr;
        self.pipe_2d_f16_src_in_p1 = p_si1;
        self.pipe_2d_f16_src_in_p2 = p_si2;
        self.pipe_blur_f16 = p_bl;
        self.pipe_blend_f16 = p_bm;
        ok = true;
        self.f16_ready = true;
        return true;
    }

    fn getOrCreatePresentFormatSlot(self: *NativeVulkan2D, format: u32) ?*PresentFormatSlot {
        if (format == 0) return null;
        const dev = self.dev orelse return null;
        for (&self.present_slots) |*s| {
            if (s.format == format and s.pipe_src_over != 0) return s;
        }
        for (&self.present_slots) |*s| {
            if (s.format == 0) {
                var rpc: u64 = 0;
                var rpl: u64 = 0;
                var po: u64 = 0;
                var ps: u64 = 0;
                var ok = false;
                defer if (!ok) {
                    if (ps != 0) self.dfns.destroyPipeline(dev, ps, null);
                    if (po != 0) self.dfns.destroyPipeline(dev, po, null);
                    if (rpl != 0) self.dfns.destroyRenderPass(dev, rpl, null);
                    if (rpc != 0) self.dfns.destroyRenderPass(dev, rpc, null);
                };
                rpc = self.createColorRenderPass(format, true) orelse return null;
                rpl = self.createColorRenderPass(format, false) orelse return null;
                po = self.createGraphicsPipe(self.sm_vid_vert, self.sm_vid_frag, self.pl_vid, rpc, false, .opaque_copy) orelse return null;
                ps = self.createGraphicsPipe(self.sm_vid_vert, self.sm_vid_frag, self.pl_vid, rpc, false, .src_over) orelse return null;
                ok = true;
                s.* = .{
                    .format = format,
                    .rp_clear = rpc,
                    .rp_load = rpl,
                    .pipe_opaque = po,
                    .pipe_src_over = ps,
                };
                return s;
            }
        }
        return null;
    }

    fn allocNewDescriptorPool(self: *NativeVulkan2D, gpa: std.mem.Allocator) ?u64 {
        const dev = self.dev orelse return null;
        const max_sets = self.next_pool_cap;
        const sizes = [2]VkDescriptorPoolSize{
            .{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = max_sets * 2 },
            .{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = max_sets * 2 },
        };
        const dp_ci = VkDescriptorPoolCreateInfo{
            .maxSets = max_sets,
            .poolSizeCount = 2,
            .pPoolSizes = &sizes,
        };
        var pool: u64 = 0;
        if (self.dfns.createDescriptorPool(dev, &dp_ci, null, &pool) != VK_SUCCESS or pool == 0) return null;
        self.desc_pools.append(gpa, pool) catch {
            self.dfns.destroyDescriptorPool(dev, pool, null);
            return null;
        };
        self.next_pool_cap = @min(max_sets * 2, 4096);
        return pool;
    }

    fn resetDescriptorPoolsForPass(self: *NativeVulkan2D) void {
        const dev = self.dev orelse return;
        for (self.desc_pools.items) |dp| {
            _ = self.dfns.resetDescriptorPool(dev, dp, 0);
        }
        self.active_pool_idx = 0;
    }

    fn allocDescSet(self: *NativeVulkan2D, gpa: std.mem.Allocator, layout: u64) ?u64 {
        const dev = self.dev orelse return null;
        while (true) {
            if (self.active_pool_idx >= self.desc_pools.items.len) {
                if (self.allocNewDescriptorPool(gpa) == null) return null;
            }
            const pool = self.desc_pools.items[self.active_pool_idx];
            const ai = VkDescriptorSetAllocateInfo{
                .descriptorPool = pool,
                .pSetLayouts = @ptrCast(&layout),
            };
            var ds: u64 = 0;
            const rc = self.dfns.allocateDescriptorSets(dev, &ai, @ptrCast(&ds));
            if (rc == VK_SUCCESS and ds != 0) return ds;
            self.active_pool_idx += 1;
        }
    }

    fn ensureRenderTex(self: *NativeVulkan2D, rt: *VkRenderTex, w: i32, h: i32, grow_only: bool) bool {
        return self.ensureRenderTexFormat(rt, w, h, grow_only, VK_FORMAT_R8G8B8A8_UNORM, self.rp_rgba_clear);
    }

    fn ensureRenderTexFormat(self: *NativeVulkan2D, rt: *VkRenderTex, w: i32, h: i32, grow_only: bool, format: u32, rp_clear: u64) bool {
        if (w <= 0 or h <= 0 or rp_clear == 0) return false;
        const dev = self.dev orelse return false;

        const same_fmt = rt.format == format;
        const want_w: i32 = if (grow_only) @intCast(std.mem.alignForward(u32, @intCast(w), 64)) else w;
        const want_h: i32 = if (grow_only) @intCast(std.mem.alignForward(u32, @intCast(h), 64)) else h;
        var shrinking = false;
        if (rt.fb != 0 and same_fmt) {
            if (grow_only and rt.w >= want_w and rt.h >= want_h) {
                const cur_area = @as(i64, rt.w) * @as(i64, rt.h);
                const want_area = @as(i64, want_w) * @as(i64, want_h);
                if (cur_area > want_area * 4 and cur_area > 256 * 256) {
                    shrinking = true;
                } else {
                    return true;
                }
            }
            if (!grow_only and rt.w == w and rt.h == h) return true;
        }

        const alloc_w: u32 = @intCast(if (grow_only and same_fmt and !shrinking) @max(want_w, rt.w) else want_w);
        const alloc_h: u32 = @intCast(if (grow_only and same_fmt and !shrinking) @max(want_h, rt.h) else want_h);
        if (rt.fb != 0) self.waitAllFramesIdle();
        rt.destroy(dev, &self.dfns);

        const img_ci = VkImageCreateInfo{
            .format = format,
            .extent = .{ .width = alloc_w, .height = alloc_h, .depth = 1 },
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &rt.image) != VK_SUCCESS or rt.image == 0) return false;

        var req: VkMemoryRequirements = undefined;
        self.dfns.getImageMemoryRequirements(dev, rt.image, &req);
        const mem_idx = self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
            self.findMemoryType(req.memoryTypeBits, 0) orelse {
            rt.destroy(dev, &self.dfns);
            return false;
        };
        const aci = VkMemoryAllocateInfo{ .allocationSize = req.size, .memoryTypeIndex = mem_idx };
        if (self.dfns.allocateMemory(dev, &aci, null, &rt.mem) != VK_SUCCESS or rt.mem == 0) {
            rt.destroy(dev, &self.dfns);
            return false;
        }
        if (self.dfns.bindImageMemory(dev, rt.image, rt.mem, 0) != VK_SUCCESS) {
            rt.destroy(dev, &self.dfns);
            return false;
        }
        const view_ci = VkImageViewCreateInfo{
            .image = rt.image,
            .format = format,
        };
        if (self.dfns.createImageView(dev, &view_ci, null, &rt.view) != VK_SUCCESS or rt.view == 0) {
            rt.destroy(dev, &self.dfns);
            return false;
        }
        const fb_ci = VkFramebufferCreateInfo{
            .renderPass = rp_clear,
            .pAttachments = &rt.view,
            .width = alloc_w,
            .height = alloc_h,
        };
        if (self.dfns.createFramebuffer(dev, &fb_ci, null, &rt.fb) != VK_SUCCESS or rt.fb == 0) {
            rt.destroy(dev, &self.dfns);
            return false;
        }
        rt.w = @intCast(alloc_w);
        rt.h = @intCast(alloc_h);
        rt.format = format;
        rt.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        return true;
    }

    fn syncAtlasTexFormat(
        self: *NativeVulkan2D,
        tex: *VkOwnedTex,
        pixels: []const u8,
        w: u32,
        h: u32,
        y0: u32,
        y1: u32,
        fmt: u32,
        bpp: usize,
    ) void {
        if (pixels.len == 0 or w == 0 or h == 0 or bpp == 0) return;
        const dev = self.dev orelse return;
        const queue = self.queue orelse return;
        const cb = self.aux_cb orelse return;

        const resized = (tex.view == 0 or tex.w != w or tex.h != h or tex.format != fmt);
        if (resized) {
            tex.destroy(dev, &self.dfns);
            if (self.uploadTextureFormat(pixels.ptr, w, h, fmt, bpp)) |created| {
                tex.* = created;
            }
            return;
        }

        const row0 = @min(y0, h);
        const row1 = @min(y1, h);
        if (row1 <= row0) return;

        const off_bytes = @as(usize, row0) * @as(usize, w) * bpp;
        const sub_bytes = @as(usize, row1 - row0) * @as(usize, w) * bpp;
        if (off_bytes + sub_bytes > pixels.len) return;

        if (!self.writeHostBuffer(&self.upload_staging, pixels[off_bytes .. off_bytes + sub_bytes], VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return;

        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return;

        cmdTransitionImage(&self.dfns, cb, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, tex.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        const reg = VkBufferImageCopy{
            .imageOffset = .{ .x = 0, .y = @intCast(row0), .z = 0 },
            .imageExtent = .{ .width = w, .height = row1 - row0, .depth = 1 },
        };
        self.dfns.cmdCopyBufferToImage(cb, self.upload_staging.buf, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, @ptrCast(&reg));
        cmdTransitionImage(&self.dfns, cb, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) return;
        _ = self.dfns.resetFences(dev, 1, @ptrCast(&self.aux_fence));
        const submit = VkSubmitInfo{ .pCommandBuffers = &cb };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), self.aux_fence) == VK_SUCCESS) {
            _ = self.dfns.waitForFences(dev, 1, @ptrCast(&self.aux_fence), VK_TRUE, ~@as(u64, 0));
            tex.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }

    pub fn render(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        backing: *NativeVkBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_rgba: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_dirty_y0: u32,
        glyph_dirty_y1: u32,
        glyph_color_rgba: []const u8,
        glyph_color_w: u32,
        glyph_color_h: u32,
        glyph_color_dirty_y0: u32,
        glyph_color_dirty_y1: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        grad_used_rows: u32,
        transients: []const n2d.TransientTexDesc,
    ) bool {
        return self.renderWithPipeline(
            gpa,
            backing,
            is_tile,
            phys_w,
            phys_h,
            tile_w,
            tile_h,
            tiles,
            verts,
            prims,
            clips,
            cmds,
            glyph_rgba,
            glyph_w,
            glyph_h,
            glyph_dirty_y0,
            glyph_dirty_y1,
            glyph_color_rgba,
            glyph_color_w,
            glyph_color_h,
            glyph_color_dirty_y0,
            glyph_color_dirty_y1,
            grad_rgba,
            grad_w,
            grad_h,
            grad_used_rows,
            false,
            transients,
            .srgb,
        );
    }

    pub fn renderWithPipeline(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        backing: *NativeVkBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_rgba: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_dirty_y0: u32,
        glyph_dirty_y1: u32,
        glyph_color_rgba: []const u8,
        glyph_color_w: u32,
        glyph_color_h: u32,
        glyph_color_dirty_y0: u32,
        glyph_color_dirty_y1: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        grad_used_rows: u32,
        grad_is_f16: bool,
        transients: []const n2d.TransientTexDesc,
        pipeline: geom.ColorPipeline,
    ) bool {
        if (phys_w <= 0 or phys_h <= 0) return false;
        if (!self.ensurePipelineReady(gpa)) return false;
        self.waitMainIdle();
        const dev = self.dev.?;
        const queue = self.queue.?;
        const cb = self.main_cb.?;

        // Reclaim oversized transient resources from the previous frame now that
        // `waitMainIdle()` has confirmed GPU completion — preserving CPU/GPU
        // overlap without stalling at the end of every complex frame.
        if (self.pending_reclaim) {
            self.pending_reclaim = false;
            if (self.vb.cap_bytes > VK_WARM_HOST_BYTES and std.mem.sliceAsBytes(verts).len <= VK_WARM_HOST_BYTES) {
                self.vb.destroy(dev, &self.dfns);
            }
            if (self.prim_ssbo.cap_bytes > VK_WARM_HOST_BYTES and std.mem.sliceAsBytes(prims).len <= VK_WARM_HOST_BYTES) {
                self.prim_ssbo.destroy(dev, &self.dfns);
            }
            if (self.clip_ssbo.cap_bytes > VK_WARM_HOST_BYTES and std.mem.sliceAsBytes(clips).len <= VK_WARM_HOST_BYTES) {
                self.clip_ssbo.destroy(dev, &self.dfns);
            }
            if (backing.tile.fb != 0 and
                @as(i64, backing.tile.w) * @as(i64, backing.tile.h) > VK_WARM_RT_MAX_PIXELS and
                (!is_tile or @as(i64, tile_w) * @as(i64, tile_h) <= VK_WARM_RT_MAX_PIXELS))
            {
                backing.tile.destroy(dev, &self.dfns);
            }
        }

        const req_f16 = pipeline.useLinearBacking() and self.ensureF16Pipelines();
        const rt_fmt: u32 = if (req_f16) VK_FORMAT_R16G16B16A16_SFLOAT else VK_FORMAT_R8G8B8A8_UNORM;
        const rp_clear: u64 = if (req_f16) self.rp_f16_clear else self.rp_rgba_clear;
        const rp_load: u64 = if (req_f16) self.rp_f16_load else self.rp_rgba_load;
        const p_src_over: u64 = if (req_f16) self.pipe_2d_f16_src_over else self.pipe_2d_src_over;
        const p_dst_out: u64 = if (req_f16) self.pipe_2d_f16_dst_out else self.pipe_2d_dst_out;
        const p_plus: u64 = if (req_f16) self.pipe_2d_f16_plus else self.pipe_2d_plus;
        const p_mul_p1: u64 = if (req_f16) self.pipe_2d_f16_mul_p1 else self.pipe_2d_mul_p1;
        const p_mul_p2: u64 = if (req_f16) self.pipe_2d_f16_mul_p2 else self.pipe_2d_mul_p2;
        const p_screen: u64 = if (req_f16) self.pipe_2d_f16_screen else self.pipe_2d_screen;
        const p_dst_over: u64 = if (req_f16) self.pipe_2d_f16_dst_over else self.pipe_2d_dst_over;
        const p_src_atop: u64 = if (req_f16) self.pipe_2d_f16_src_atop else self.pipe_2d_src_atop;
        const p_xor: u64 = if (req_f16) self.pipe_2d_f16_xor else self.pipe_2d_xor;
        const p_src_in_p1: u64 = if (req_f16) self.pipe_2d_f16_src_in_p1 else self.pipe_2d_src_in_p1;
        const p_src_in_p2: u64 = if (req_f16) self.pipe_2d_f16_src_in_p2 else self.pipe_2d_src_in_p2;
        const p_blur: u64 = if (req_f16) self.pipe_blur_f16 else self.pipe_blur;
        const p_blend: u64 = if (req_f16) self.pipe_blend_f16 else self.pipe_blend;
        const linear_mode_i: i32 = if (req_f16) @intCast(n2d.linearBackingMode(pipeline)) else 0;
        const linear_mode_f: f32 = @floatFromInt(linear_mode_i);

        if (!self.ensureRenderTexFormat(&backing.backing, phys_w, phys_h, false, rt_fmt, rp_clear)) return false;
        if (is_tile) {
            if (!self.ensureRenderTexFormat(&backing.tile, tile_w, tile_h, true, rt_fmt, rp_clear)) return false;
        } else if (backing.tile.fb != 0) {
            self.waitAllFramesIdle();
            backing.tile.destroy(dev, &self.dfns);
        }
        backing.is_f16 = req_f16;

        self.syncAtlasTexFormat(&self.glyph_tex, glyph_rgba, glyph_w, glyph_h, glyph_dirty_y0, glyph_dirty_y1, VK_FORMAT_R8_UNORM, 1);
        if (glyph_color_rgba.len > 0 and glyph_color_w > 0 and glyph_color_h > 0) {
            self.syncAtlasTexFormat(&self.glyph_color_tex, glyph_color_rgba, glyph_color_w, glyph_color_h, glyph_color_dirty_y0, glyph_color_dirty_y1, VK_FORMAT_R8G8B8A8_UNORM, 4);
        }
        if (grad_used_rows > 0 and grad_rgba.len > 0) {
            const grad_fmt: u32 = if (grad_is_f16) VK_FORMAT_R16G16B16A16_SFLOAT else VK_FORMAT_R8G8B8A8_UNORM;
            const grad_bpp: usize = if (grad_is_f16) 8 else 4;
            self.syncAtlasTexFormat(&self.grad_tex, grad_rgba, grad_w, grad_h, 0, grad_used_rows, grad_fmt, grad_bpp);
        }

        if (verts.len > 0) {
            if (!self.writeHostBuffer(&self.vb, std.mem.sliceAsBytes(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return false;
        }
        if (prims.len > 0) {
            if (!self.writeHostBuffer(&self.prim_ssbo, std.mem.sliceAsBytes(prims), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
        }
        if (clips.len > 0) {
            if (!self.writeHostBuffer(&self.clip_ssbo, std.mem.sliceAsBytes(clips), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
        }

        var trans_texs = std.ArrayListUnmanaged(VkOwnedTex).empty;
        defer {
            for (trans_texs.items) |*tt| tt.destroy(dev, &self.dfns);
            trans_texs.deinit(gpa);
        }
        if (transients.len > 0) {
            trans_texs.ensureTotalCapacity(gpa, transients.len) catch return false;
            for (transients) |td| {
                const tt = if (td.rgba_ptr != null and td.width > 0 and td.height > 0) blk: {
                    const t_fmt: u32 = if (td.format == 1) VK_FORMAT_R16G16B16A16_SFLOAT else VK_FORMAT_R8G8B8A8_UNORM;
                    const t_bpp: usize = if (td.format == 1) 8 else 4;
                    break :blk (self.uploadTextureFormat(td.rgba_ptr.?, td.width, td.height, t_fmt, t_bpp) orelse VkOwnedTex{});
                } else VkOwnedTex{};
                trans_texs.appendAssumeCapacity(tt);
            }
        }

        // Pre-size pooled layer & blur render targets to this frame's peak dimensions before recording
        // so `ensureRenderTex` never destroys a `VkImageView` already bound to an earlier draw in `cb`.
        {
            var max_layer_w: [MAX_LAYER_STACK]i32 = @splat(0);
            var max_layer_h: [MAX_LAYER_STACK]i32 = @splat(0);
            var sim_layer_w: [MAX_LAYER_STACK]i32 = @splat(0);
            var sim_layer_h: [MAX_LAYER_STACK]i32 = @splat(0);
            var max_blur_w: i32 = 0;
            var max_blur_h: i32 = 0;
            var sim_depth: usize = 0;
            for (cmds) |cmd| {
                const kind: n2d.CmdKind = @fromBackingInt(cmd.kind);
                switch (kind) {
                    .push_layer => {
                        if (sim_depth < MAX_LAYER_STACK) {
                            const lw = @max(1, cmd.rect_px[2]);
                            const lh = @max(1, cmd.rect_px[3]);
                            sim_layer_w[sim_depth] = lw;
                            sim_layer_h[sim_depth] = lh;
                            max_layer_w[sim_depth] = @max(max_layer_w[sim_depth], lw);
                            max_layer_h[sim_depth] = @max(max_layer_h[sim_depth], lh);
                            sim_depth += 1;
                        }
                    },
                    .pop_layer => {
                        var pop_lw = @max(1, cmd.rect_px[2]);
                        var pop_lh = @max(1, cmd.rect_px[3]);
                        if (sim_depth > 0) {
                            sim_depth -= 1;
                            pop_lw = @max(pop_lw, sim_layer_w[sim_depth]);
                            pop_lh = @max(pop_lh, sim_layer_h[sim_depth]);
                        }
                        const pb: n2d.BlendKind = @fromBackingInt(cmd.blend);
                        const pb_prog = (pb == .overlay or pb == .darken or pb == .lighten or pb == .difference);
                        if (cmd.params[0] > 0.05 or cmd.params[1] > 0.05 or pb_prog) {
                            max_blur_w = @max(max_blur_w, pop_lw);
                            max_blur_h = @max(max_blur_h, pop_lh);
                        }
                    },
                    .backdrop_blur => {
                        if (cmd.rect_px[2] > 0 and cmd.rect_px[3] > 0) {
                            max_blur_w = @max(max_blur_w, cmd.rect_px[2]);
                            max_blur_h = @max(max_blur_h, cmd.rect_px[3]);
                        }
                    },
                    .draw_batch => {},
                }
            }
            for (0..MAX_LAYER_STACK) |li| {
                if (max_layer_w[li] > 0 and max_layer_h[li] > 0) {
                    if (!self.ensureRenderTexFormat(&self.layer_pool[li], max_layer_w[li], max_layer_h[li], true, rt_fmt, rp_clear)) return false;
                } else if (self.layer_pool[li].fb != 0) {
                    self.waitAllFramesIdle();
                    self.layer_pool[li].destroy(dev, &self.dfns);
                }
            }
            if (max_blur_w > 0 and max_blur_h > 0) {
                if (!self.ensureRenderTexFormat(&self.blur_ping, max_blur_w, max_blur_h, true, rt_fmt, rp_clear) or
                    !self.ensureRenderTexFormat(&self.blur_pong, max_blur_w, max_blur_h, true, rt_fmt, rp_clear))
                {
                    return false;
                }
            } else {
                if (self.blur_ping.fb != 0) {
                    self.waitAllFramesIdle();
                    self.blur_ping.destroy(dev, &self.dfns);
                }
                if (self.blur_pong.fb != 0) {
                    self.waitAllFramesIdle();
                    self.blur_pong.destroy(dev, &self.dfns);
                }
            }
        }

        self.resetDescriptorPoolsForPass();
        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return false;

        const TargetEntry = struct {
            rt: *VkRenderTex,
            logic_w: i32,
            logic_h: i32,
            origin_x: i32,
            origin_y: i32,
        };
        var stack: [MAX_LAYER_STACK + 1]TargetEntry = undefined;
        var depth: usize = 0;
        const root_rt: *VkRenderTex = if (is_tile) &backing.tile else &backing.backing;
        stack[0] = .{
            .rt = root_rt,
            .logic_w = if (is_tile) tile_w else phys_w,
            .logic_h = if (is_tile) tile_h else phys_h,
            .origin_x = 0,
            .origin_y = 0,
        };

        const beginTargetPass = struct {
            fn run(s: *NativeVulkan2D, cmd_buf: VkCommandBuffer, entry: TargetEntry, rp: u64, clear: bool) void {
                if (clear and entry.rt.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    cmdTransitionImage(&s.dfns, cmd_buf, entry.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, entry.rt.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                }
                const clear_val = VkClearValue{};
                const rp_bi = VkRenderPassBeginInfo{
                    .renderPass = rp,
                    .framebuffer = entry.rt.fb,
                    .renderArea = .{
                        .extent = .{ .width = @intCast(entry.rt.w), .height = @intCast(entry.rt.h) },
                    },
                    .pClearValues = &clear_val,
                };
                s.dfns.cmdBeginRenderPass(cmd_buf, &rp_bi, 0);
                entry.rt.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                const vp = VkViewport{
                    .width = @floatFromInt(entry.rt.w),
                    .height = @floatFromInt(entry.rt.h),
                };
                s.dfns.cmdSetViewport(cmd_buf, 0, 1, &vp);
                const vb_off: u64 = 0;
                s.dfns.cmdBindVertexBuffers(cmd_buf, 0, 1, &s.vb.buf, &vb_off);
            }
        }.run;

        const bind2dSet = struct {
            fn run(s: *NativeVulkan2D, alloc: std.mem.Allocator, cmd_buf: VkCommandBuffer, view: u64, nearest: bool) bool {
                const ds = s.allocDescSet(alloc, s.dsl_2d) orelse return false;
                const img_info = VkDescriptorImageInfo{
                    .sampler = if (nearest) s.samp_nearest else s.samp_linear,
                    .imageView = if (view != 0) view else s.dummy_tex.view,
                };
                const prim_info = VkDescriptorBufferInfo{
                    .buffer = s.prim_ssbo.buf,
                    .range = @max(s.prim_ssbo.cap_bytes, @sizeOf(n2d.GpuPrim)),
                };
                const clip_info = VkDescriptorBufferInfo{
                    .buffer = s.clip_ssbo.buf,
                    .range = @max(s.clip_ssbo.cap_bytes, @sizeOf(n2d.GpuClip)),
                };
                const writes = [3]VkWriteDescriptorSet{
                    .{
                        .dstSet = ds,
                        .dstBinding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = @ptrCast(&img_info),
                    },
                    .{
                        .dstSet = ds,
                        .dstBinding = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .pBufferInfo = @ptrCast(&prim_info),
                    },
                    .{
                        .dstSet = ds,
                        .dstBinding = 2,
                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .pBufferInfo = @ptrCast(&clip_info),
                    },
                };
                s.dfns.updateDescriptorSets(s.dev.?, 3, &writes, 0, null);
                s.dfns.cmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pl_2d, 0, 1, &ds, 0, null);
                return true;
            }
        }.run;

        const emit2dDraw = struct {
            fn run(
                s: *const NativeVulkan2D,
                cmd_buf: VkCommandBuffer,
                bkind: n2d.BlendKind,
                dp_in: DrawPush,
                first_v: u32,
                v_count: u32,
                pso_so: u64,
                pso_do: u64,
                pso_pl: u64,
                pso_m1: u64,
                pso_m2: u64,
                pso_sc: u64,
                pso_do2: u64,
                pso_sa: u64,
                pso_xr: u64,
                pso_si1: u64,
                pso_si2: u64,
            ) void {
                var dp = dp_in;
                switch (bkind) {
                    .source => {
                        dp._pad0[0] = 1.0;
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_do);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);

                        dp._pad0[0] = 0.0;
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_pl);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);
                    },
                    .multiply => {
                        dp._pad0[0] = 0.0;
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_m1);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);

                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_m2);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);
                    },
                    .src_in => {
                        dp._pad0[0] = 1.0;
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_si1);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);

                        dp._pad0[0] = 3.0;
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pso_si2);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);
                    },
                    else => {
                        dp._pad0[0] = switch (bkind) {
                            .clear, .mask_over => 1.0,
                            .dst_in, .dst_in_mask => 2.0,
                            .src_in_mask => 3.0,
                            else => 0.0,
                        };
                        const pipe = switch (bkind) {
                            .dst_out, .clear, .dst_in => pso_do,
                            .plus => pso_pl,
                            .screen => pso_sc,
                            .dst_over => pso_do2,
                            .src_atop => pso_sa,
                            .xor => pso_xr,
                            .src_in_p1 => pso_si1,
                            .src_in_p2 => pso_si2,
                            else => pso_so,
                        };
                        s.dfns.cmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        s.dfns.cmdPushConstants(cmd_buf, s.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                        s.dfns.cmdDraw(cmd_buf, v_count, 1, first_v, 0);
                    },
                }
            }
        }.run;

        beginTargetPass(self, cb, stack[0], rp_clear, true);

        for (cmds) |cmd| {
            const kind: n2d.CmdKind = @fromBackingInt(cmd.kind);
            switch (kind) {
                .draw_batch => {
                    if (cmd.vertex_count == 0) continue;
                    const cur = stack[depth];
                    const sx = cmd.scissor[0] - cur.origin_x;
                    const sy = cmd.scissor[1] - cur.origin_y;
                    const x0 = @max(0, sx);
                    const y0 = @max(0, sy);
                    const x1 = @min(cur.rt.w, sx + cmd.scissor[2]);
                    const y1 = @min(cur.rt.h, sy + cmd.scissor[3]);
                    if (x1 <= x0 or y1 <= y0) continue;

                    const sc = VkRect2D{
                        .offset = .{ .x = x0, .y = y0 },
                        .extent = .{ .width = @intCast(x1 - x0), .height = @intCast(y1 - y0) },
                    };
                    self.dfns.cmdSetScissor(cb, 0, 1, &sc);

                    const tk: n2d.TexKind = @fromBackingInt(cmd.tex_kind);
                    const tex_view: u64 = switch (tk) {
                        .none => self.dummy_tex.view,
                        .glyph_atlas => self.glyph_tex.view,
                        .glyph_color_atlas => self.glyph_color_tex.view,
                        .grad_atlas => self.grad_tex.view,
                        .external_gpu => if (cmd.gpu_tex) |p| @as(*const u64, @ptrCast(@alignCast(p))).* else 0,
                        .transient => if (cmd.transient_idx >= 0 and @as(usize, @intCast(cmd.transient_idx)) < trans_texs.items.len)
                            trans_texs.items[@intCast(cmd.transient_idx)].view
                        else
                            0,
                    };
                    if (tk != .none and tex_view == 0) continue;
                    if (!bind2dSet(self, gpa, cb, tex_view, cmd.sampling_nearest != 0)) {
                        _ = self.dfns.endCommandBuffer(cb);
                        return false;
                    }

                    const bkind: n2d.BlendKind = @fromBackingInt(cmd.blend);
                    const dp = DrawPush{
                        .target_origin = .{ @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y) },
                        .target_size = .{ @floatFromInt(cur.rt.w), @floatFromInt(cur.rt.h) },
                        .tex_uv_scale = .{ 1.0, 1.0 },
                        ._pad0 = .{ 0.0, linear_mode_f },
                    };
                    emit2dDraw(
                        self,
                        cb,
                        bkind,
                        dp,
                        cmd.first_vertex,
                        cmd.vertex_count,
                        p_src_over,
                        p_dst_out,
                        p_plus,
                        p_mul_p1,
                        p_mul_p2,
                        p_screen,
                        p_dst_over,
                        p_src_atop,
                        p_xor,
                        p_src_in_p1,
                        p_src_in_p2,
                    );
                },
                .push_layer => {
                    if (depth >= MAX_LAYER_STACK) continue;
                    const lw = @max(1, cmd.rect_px[2]);
                    const lh = @max(1, cmd.rect_px[3]);
                    const pool_rt = &self.layer_pool[depth];
                    if (!self.ensureRenderTexFormat(pool_rt, lw, lh, true, rt_fmt, rp_clear)) continue;

                    self.dfns.cmdEndRenderPass(cb);
                    depth += 1;
                    stack[depth] = .{
                        .rt = pool_rt,
                        .logic_w = lw,
                        .logic_h = lh,
                        .origin_x = cmd.rect_px[0],
                        .origin_y = cmd.rect_px[1],
                    };
                    beginTargetPass(self, cb, stack[depth], rp_clear, true);
                },
                .pop_layer => {
                    if (depth == 0) continue;
                    const child = stack[depth];
                    depth -= 1;
                    const parent = stack[depth];

                    self.dfns.cmdEndRenderPass(cb);
                    cmdTransitionImage(&self.dfns, cb, child.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, child.rt.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    child.rt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    var comp_rt: *const VkRenderTex = child.rt;
                    const sig_x = if (std.math.isNan(cmd.params[0])) @as(f32, 0.0) else std.math.clamp(cmd.params[0], 0.0, 16.0);
                    const sig_y = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0 and
                        self.ensureRenderTexFormat(&self.blur_ping, child.logic_w, child.logic_h, true, rt_fmt, rp_clear) and
                        self.ensureRenderTexFormat(&self.blur_pong, child.logic_w, child.logic_h, true, rt_fmt, rp_clear))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const rad_x: i32 = if (sig_x > 0.1) @intFromFloat(@ceil(sig_x * 3.0)) else 0;
                        const rad_y: i32 = if (sig_y > 0.1) @intFromFloat(@ceil(sig_y * 3.0)) else 0;

                        {
                            if (self.blur_ping.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                                cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                            }
                            const clear_val = VkClearValue{};
                            const rp_bi = VkRenderPassBeginInfo{
                                .renderPass = rp_clear,
                                .framebuffer = self.blur_ping.fb,
                                .renderArea = .{ .extent = .{ .width = @intCast(self.blur_ping.w), .height = @intCast(self.blur_ping.h) } },
                                .pClearValues = &clear_val,
                            };
                            self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
                            self.blur_ping.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            const vp = VkViewport{ .width = @floatFromInt(self.blur_ping.w), .height = @floatFromInt(self.blur_ping.h) };
                            const sc = VkRect2D{ .extent = .{ .width = @intCast(lw), .height = @intCast(lh) } };
                            self.dfns.cmdSetViewport(cb, 0, 1, &vp);
                            self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blur);

                            if (self.allocDescSet(gpa, self.dsl_blur)) |ds_h| {
                                const ii = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = child.rt.view };
                                const wr = VkWriteDescriptorSet{
                                    .dstSet = ds_h,
                                    .dstBinding = 0,
                                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    .pImageInfo = @ptrCast(&ii),
                                };
                                self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                                self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blur, 0, 1, &ds_h, 0, null);
                                const bp_h = BlurPush{
                                    .dst_size = .{ f_lw, f_lh },
                                    .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                                    .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(child.rt.w)), 1.0 / @as(f32, @floatFromInt(child.rt.h)) },
                                    .src_offset = .{ 0.0, 0.0 },
                                    .src_min = .{ 0.5, 0.5 },
                                    .src_max = .{ @max(0.5, f_lw - 0.5), @max(0.5, f_lh - 0.5) },
                                    .dir = .{ 1.0, 0.0 },
                                    .sigma = sig_x,
                                    .radius = rad_x,
                                };
                                self.dfns.cmdPushConstants(cb, self.pl_blur, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlurPush), &bp_h);
                                self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                            }
                            self.dfns.cmdEndRenderPass(cb);
                        }

                        cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        self.blur_ping.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                        {
                            if (self.blur_pong.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                                cmdTransitionImage(&self.dfns, cb, self.blur_pong.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_pong.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                            }
                            const clear_val = VkClearValue{};
                            const rp_bi = VkRenderPassBeginInfo{
                                .renderPass = rp_clear,
                                .framebuffer = self.blur_pong.fb,
                                .renderArea = .{ .extent = .{ .width = @intCast(self.blur_pong.w), .height = @intCast(self.blur_pong.h) } },
                                .pClearValues = &clear_val,
                            };
                            self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
                            self.blur_pong.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            const vp = VkViewport{ .width = @floatFromInt(self.blur_pong.w), .height = @floatFromInt(self.blur_pong.h) };
                            const sc = VkRect2D{ .extent = .{ .width = @intCast(lw), .height = @intCast(lh) } };
                            self.dfns.cmdSetViewport(cb, 0, 1, &vp);
                            self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blur);

                            if (self.allocDescSet(gpa, self.dsl_blur)) |ds_v| {
                                const ii = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.blur_ping.view };
                                const wr = VkWriteDescriptorSet{
                                    .dstSet = ds_v,
                                    .dstBinding = 0,
                                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    .pImageInfo = @ptrCast(&ii),
                                };
                                self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                                self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blur, 0, 1, &ds_v, 0, null);
                                const bp_v = BlurPush{
                                    .dst_size = .{ f_lw, f_lh },
                                    .target_tex_size = .{ @floatFromInt(self.blur_pong.w), @floatFromInt(self.blur_pong.h) },
                                    .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                                    .src_offset = .{ 0.0, 0.0 },
                                    .src_min = .{ 0.5, 0.5 },
                                    .src_max = .{ @max(0.5, f_lw - 0.5), @max(0.5, f_lh - 0.5) },
                                    .dir = .{ 0.0, 1.0 },
                                    .sigma = sig_y,
                                    .radius = rad_y,
                                };
                                self.dfns.cmdPushConstants(cb, self.pl_blur, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlurPush), &bp_v);
                                self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                            }
                            self.dfns.cmdEndRenderPass(cb);
                        }

                        cmdTransitionImage(&self.dfns, cb, self.blur_pong.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_pong.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        self.blur_pong.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        comp_rt = &self.blur_pong;
                    }

                    const pop_bkind: n2d.BlendKind = @fromBackingInt(cmd.blend);
                    const is_prog_blend = (pop_bkind == .overlay or pop_bkind == .darken or pop_bkind == .lighten or pop_bkind == .difference);
                    if (is_prog_blend and cmd.aux_prim_vert_count >= 6 and comp_rt.view != 0 and
                        child.logic_w > 0 and child.logic_h > 0 and
                        self.ensureRenderTexFormat(&self.blur_ping, child.logic_w, child.logic_h, true, rt_fmt, rp_clear) and
                        self.ensureRenderTexFormat(&self.blur_pong, child.logic_w, child.logic_h, true, rt_fmt, rp_clear))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const blur_used = (comp_rt.image == self.blur_pong.image);
                        const src_res_rt: *VkRenderTex = if (blur_used) child.rt else &self.blur_pong;
                        const src_res_entry = TargetEntry{
                            .rt = src_res_rt,
                            .logic_w = lw,
                            .logic_h = lh,
                            .origin_x = cmd.rect_px[0],
                            .origin_y = cmd.rect_px[1],
                        };

                        // Step A: resolve aux_prim (color filter + opacity + GPU clip) into src_res_rt
                        beginTargetPass(self, cb, src_res_entry, rp_clear, true);
                        const asc = VkRect2D{ .offset = .{ .x = 0, .y = 0 }, .extent = .{ .width = @intCast(lw), .height = @intCast(lh) } };
                        self.dfns.cmdSetScissor(cb, 0, 1, &asc);
                        if (bind2dSet(self, gpa, cb, comp_rt.view, false)) {
                            const adp = DrawPush{
                                .target_origin = .{ @floatFromInt(cmd.rect_px[0]), @floatFromInt(cmd.rect_px[1]) },
                                .target_size = .{ @floatFromInt(src_res_rt.w), @floatFromInt(src_res_rt.h) },
                                .tex_uv_scale = .{
                                    f_lw / @as(f32, @floatFromInt(comp_rt.w)),
                                    f_lh / @as(f32, @floatFromInt(comp_rt.h)),
                                },
                                ._pad0 = .{ 0.0, linear_mode_f },
                            };
                            emit2dDraw(
                                self,
                                cb,
                                .src_over,
                                adp,
                                cmd.aux_prim_first_vert,
                                cmd.aux_prim_vert_count,
                                p_src_over,
                                p_dst_out,
                                p_plus,
                                p_mul_p1,
                                p_mul_p2,
                                p_screen,
                                p_dst_over,
                                p_src_atop,
                                p_xor,
                                p_src_in_p1,
                                p_src_in_p2,
                            );
                        }
                        self.dfns.cmdEndRenderPass(cb);
                        cmdTransitionImage(&self.dfns, cb, src_res_rt.image, VK_IMAGE_ASPECT_COLOR_BIT, src_res_rt.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        src_res_rt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                        // Step B: snapshot parent region into blur_ping[0..lw, 0..lh]
                        const sx = cmd.rect_px[0] - parent.origin_x;
                        const sy = cmd.rect_px[1] - parent.origin_y;
                        if (parent.rt.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            cmdTransitionImage(&self.dfns, cb, parent.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, parent.rt.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                            parent.rt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        }
                        {
                            if (self.blur_ping.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                                cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                            }
                            const clear_val = VkClearValue{};
                            const rp_bi = VkRenderPassBeginInfo{
                                .renderPass = rp_clear,
                                .framebuffer = self.blur_ping.fb,
                                .renderArea = .{ .extent = .{ .width = @intCast(self.blur_ping.w), .height = @intCast(self.blur_ping.h) } },
                                .pClearValues = &clear_val,
                            };
                            self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
                            self.blur_ping.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            const vp = VkViewport{ .width = @floatFromInt(self.blur_ping.w), .height = @floatFromInt(self.blur_ping.h) };
                            const sc = VkRect2D{ .extent = .{ .width = @intCast(lw), .height = @intCast(lh) } };
                            self.dfns.cmdSetViewport(cb, 0, 1, &vp);
                            self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blur);

                            if (self.allocDescSet(gpa, self.dsl_blur)) |ds_b| {
                                const ii = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = parent.rt.view };
                                const wr = VkWriteDescriptorSet{
                                    .dstSet = ds_b,
                                    .dstBinding = 0,
                                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    .pImageInfo = @ptrCast(&ii),
                                };
                                self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                                self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blur, 0, 1, &ds_b, 0, null);
                                const bp = BlurPush{
                                    .dst_size = .{ f_lw, f_lh },
                                    .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                                    .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(parent.rt.w)), 1.0 / @as(f32, @floatFromInt(parent.rt.h)) },
                                    .src_offset = .{ @floatFromInt(sx), @floatFromInt(sy) },
                                    .src_min = .{ 0.5, 0.5 },
                                    .src_max = .{ @as(f32, @floatFromInt(parent.logic_w)) - 0.5, @as(f32, @floatFromInt(parent.logic_h)) - 0.5 },
                                    .dir = .{ 1.0, 0.0 },
                                    .sigma = 0.0,
                                    .radius = 0,
                                };
                                self.dfns.cmdPushConstants(cb, self.pl_blur, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlurPush), &bp);
                                self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                            }
                            self.dfns.cmdEndRenderPass(cb);
                        }
                        cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        self.blur_ping.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                        // Step C: composite src_res_rt over blur_ping into parent.rt
                        cmdTransitionImage(&self.dfns, cb, parent.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, parent.rt.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                        parent.rt.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        beginTargetPass(self, cb, parent, rp_load, false);

                        const x0 = @max(0, cmd.scissor[0] - parent.origin_x);
                        const y0 = @max(0, cmd.scissor[1] - parent.origin_y);
                        const x1 = @min(parent.rt.w, cmd.scissor[0] - parent.origin_x + cmd.scissor[2]);
                        const y1 = @min(parent.rt.h, cmd.scissor[1] - parent.origin_y + cmd.scissor[3]);
                        if (x1 > x0 and y1 > y0) {
                            const sc = VkRect2D{
                                .offset = .{ .x = x0, .y = y0 },
                                .extent = .{ .width = @intCast(x1 - x0), .height = @intCast(y1 - y0) },
                            };
                            self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blend);
                            if (self.allocDescSet(gpa, self.dsl_blend)) |ds_bl| {
                                const ii0 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = src_res_rt.view };
                                const ii1 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.blur_ping.view };
                                const wr = [2]VkWriteDescriptorSet{
                                    .{
                                        .dstSet = ds_bl,
                                        .dstBinding = 0,
                                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                        .pImageInfo = @ptrCast(&ii0),
                                    },
                                    .{
                                        .dstSet = ds_bl,
                                        .dstBinding = 1,
                                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                        .pImageInfo = @ptrCast(&ii1),
                                    },
                                };
                                self.dfns.updateDescriptorSets(dev, 2, &wr, 0, null);
                                self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blend, 0, 1, &ds_bl, 0, null);
                                const bmode: i32 = switch (pop_bkind) {
                                    .overlay => 0,
                                    .darken => 1,
                                    .lighten => 2,
                                    .difference => 3,
                                    else => 0,
                                };
                                const blp = BlendPush{
                                    .dst_rect = .{ @floatFromInt(sx), @floatFromInt(sy), f_lw, f_lh },
                                    .inv_parent_size = .{ 1.0 / @as(f32, @floatFromInt(parent.rt.w)), 1.0 / @as(f32, @floatFromInt(parent.rt.h)) },
                                    .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(src_res_rt.w)), 1.0 / @as(f32, @floatFromInt(src_res_rt.h)) },
                                    .inv_dst_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                                    .mode = bmode,
                                    .linear_mode = linear_mode_i,
                                };
                                self.dfns.cmdPushConstants(cb, self.pl_blend, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlendPush), &blp);
                                self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                            }
                        }
                    } else {
                        if (parent.rt.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                            cmdTransitionImage(&self.dfns, cb, parent.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, parent.rt.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                            parent.rt.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        }
                        beginTargetPass(self, cb, parent, rp_load, false);

                        if (cmd.aux_prim_vert_count >= 6 and comp_rt.view != 0) {
                            const sx = cmd.scissor[0] - parent.origin_x;
                            const sy = cmd.scissor[1] - parent.origin_y;
                            const x0 = @max(0, sx);
                            const y0 = @max(0, sy);
                            const x1 = @min(parent.rt.w, sx + cmd.scissor[2]);
                            const y1 = @min(parent.rt.h, sy + cmd.scissor[3]);
                            if (x1 > x0 and y1 > y0) {
                                const sc = VkRect2D{
                                    .offset = .{ .x = x0, .y = y0 },
                                    .extent = .{ .width = @intCast(x1 - x0), .height = @intCast(y1 - y0) },
                                };
                                self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                                if (bind2dSet(self, gpa, cb, comp_rt.view, false)) {
                                    const dp = DrawPush{
                                        .target_origin = .{ @floatFromInt(parent.origin_x), @floatFromInt(parent.origin_y) },
                                        .target_size = .{ @floatFromInt(parent.rt.w), @floatFromInt(parent.rt.h) },
                                        .tex_uv_scale = .{
                                            @as(f32, @floatFromInt(child.logic_w)) / @as(f32, @floatFromInt(comp_rt.w)),
                                            @as(f32, @floatFromInt(child.logic_h)) / @as(f32, @floatFromInt(comp_rt.h)),
                                        },
                                        ._pad0 = .{ 0.0, linear_mode_f },
                                    };
                                    emit2dDraw(
                                        self,
                                        cb,
                                        pop_bkind,
                                        dp,
                                        cmd.aux_prim_first_vert,
                                        cmd.aux_prim_vert_count,
                                        p_src_over,
                                        p_dst_out,
                                        p_plus,
                                        p_mul_p1,
                                        p_mul_p2,
                                        p_screen,
                                        p_dst_over,
                                        p_src_atop,
                                        p_xor,
                                        p_src_in_p1,
                                        p_src_in_p2,
                                    );
                                }
                            }
                        }
                    }
                },
                .backdrop_blur => {
                    const cur = stack[depth];
                    const sx = cmd.rect_px[0] - cur.origin_x;
                    const sy = cmd.rect_px[1] - cur.origin_y;
                    const sw = cmd.rect_px[2];
                    const sh = cmd.rect_px[3];
                    if (sw <= 0 or sh <= 0) continue;
                    if (!self.ensureRenderTexFormat(&self.blur_ping, sw, sh, true, rt_fmt, rp_clear) or
                        !self.ensureRenderTexFormat(&self.blur_pong, sw, sh, true, rt_fmt, rp_clear))
                    {
                        continue;
                    }

                    const sigma = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    const radius: i32 = if (sigma > 0.1) @intFromFloat(@ceil(sigma * 3.0)) else 0;
                    const f_sw: f32 = @floatFromInt(sw);
                    const f_sh: f32 = @floatFromInt(sh);
                    const f_sx: f32 = @floatFromInt(sx);
                    const f_sy: f32 = @floatFromInt(sy);

                    // Unbind active render pass and transition `cur` to SHADER_READ_ONLY_OPTIMAL before sampling.
                    self.dfns.cmdEndRenderPass(cb);
                    cmdTransitionImage(&self.dfns, cb, cur.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, cur.rt.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    cur.rt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    // Horizontal pass: cur -> blur_ping
                    {
                        if (self.blur_ping.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                            cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                        }
                        const clear_val = VkClearValue{};
                        const rp_bi = VkRenderPassBeginInfo{
                            .renderPass = rp_clear,
                            .framebuffer = self.blur_ping.fb,
                            .renderArea = .{ .extent = .{ .width = @intCast(self.blur_ping.w), .height = @intCast(self.blur_ping.h) } },
                            .pClearValues = &clear_val,
                        };
                        self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
                        self.blur_ping.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        const vp = VkViewport{ .width = @floatFromInt(self.blur_ping.w), .height = @floatFromInt(self.blur_ping.h) };
                        const sc = VkRect2D{ .extent = .{ .width = @intCast(sw), .height = @intCast(sh) } };
                        self.dfns.cmdSetViewport(cb, 0, 1, &vp);
                        self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                        self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blur);

                        if (self.allocDescSet(gpa, self.dsl_blur)) |ds_h| {
                            const ii = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = cur.rt.view };
                            const wr = VkWriteDescriptorSet{
                                .dstSet = ds_h,
                                .dstBinding = 0,
                                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                .pImageInfo = @ptrCast(&ii),
                            };
                            self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                            self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blur, 0, 1, &ds_h, 0, null);
                            const bp_h = BlurPush{
                                .dst_size = .{ f_sw, f_sh },
                                .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                                .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(cur.rt.w)), 1.0 / @as(f32, @floatFromInt(cur.rt.h)) },
                                .src_offset = .{ f_sx, f_sy },
                                .src_min = .{ @max(0.5, f_sx + 0.5), @max(0.5, f_sy + 0.5) },
                                .src_max = .{
                                    @max(0.5, @min(@as(f32, @floatFromInt(cur.logic_w)) - 0.5, f_sx + f_sw - 0.5)),
                                    @max(0.5, @min(@as(f32, @floatFromInt(cur.logic_h)) - 0.5, f_sy + f_sh - 0.5)),
                                },
                                .dir = .{ 1.0, 0.0 },
                                .sigma = sigma,
                                .radius = radius,
                            };
                            self.dfns.cmdPushConstants(cb, self.pl_blur, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlurPush), &bp_h);
                            self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                        }
                        self.dfns.cmdEndRenderPass(cb);
                    }

                    cmdTransitionImage(&self.dfns, cb, self.blur_ping.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_ping.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    self.blur_ping.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    // Vertical pass: blur_ping -> blur_pong
                    {
                        if (self.blur_pong.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                            cmdTransitionImage(&self.dfns, cb, self.blur_pong.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_pong.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                        }
                        const clear_val = VkClearValue{};
                        const rp_bi = VkRenderPassBeginInfo{
                            .renderPass = rp_clear,
                            .framebuffer = self.blur_pong.fb,
                            .renderArea = .{ .extent = .{ .width = @intCast(self.blur_pong.w), .height = @intCast(self.blur_pong.h) } },
                            .pClearValues = &clear_val,
                        };
                        self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
                        self.blur_pong.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        const vp = VkViewport{ .width = @floatFromInt(self.blur_pong.w), .height = @floatFromInt(self.blur_pong.h) };
                        const sc = VkRect2D{ .extent = .{ .width = @intCast(sw), .height = @intCast(sh) } };
                        self.dfns.cmdSetViewport(cb, 0, 1, &vp);
                        self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                        self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_blur);

                        if (self.allocDescSet(gpa, self.dsl_blur)) |ds_v| {
                            const ii = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.blur_ping.view };
                            const wr = VkWriteDescriptorSet{
                                .dstSet = ds_v,
                                .dstBinding = 0,
                                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                .pImageInfo = @ptrCast(&ii),
                            };
                            self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                            self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_blur, 0, 1, &ds_v, 0, null);
                            const bp_v = BlurPush{
                                .dst_size = .{ f_sw, f_sh },
                                .target_tex_size = .{ @floatFromInt(self.blur_pong.w), @floatFromInt(self.blur_pong.h) },
                                .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                                .src_offset = .{ 0.0, 0.0 },
                                .src_min = .{ 0.5, 0.5 },
                                .src_max = .{ @max(0.5, f_sw - 0.5), @max(0.5, f_sh - 0.5) },
                                .dir = .{ 0.0, 1.0 },
                                .sigma = sigma,
                                .radius = radius,
                            };
                            self.dfns.cmdPushConstants(cb, self.pl_blur, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(BlurPush), &bp_v);
                            self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                        }
                        self.dfns.cmdEndRenderPass(cb);
                    }

                    cmdTransitionImage(&self.dfns, cb, self.blur_pong.image, VK_IMAGE_ASPECT_COLOR_BIT, self.blur_pong.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    self.blur_pong.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                    // Transition `cur` back to COLOR_ATTACHMENT_OPTIMAL and composite rounded `blur_pong`
                    cmdTransitionImage(&self.dfns, cb, cur.rt.image, VK_IMAGE_ASPECT_COLOR_BIT, cur.rt.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                    cur.rt.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    beginTargetPass(self, cb, cur, rp_load, false);

                    const sc_x = cmd.scissor[0] - cur.origin_x;
                    const sc_y = cmd.scissor[1] - cur.origin_y;
                    const x0 = @max(0, sc_x);
                    const y0 = @max(0, sc_y);
                    const x1 = @min(cur.rt.w, sc_x + cmd.scissor[2]);
                    const y1 = @min(cur.rt.h, sc_y + cmd.scissor[3]);
                    if (x1 > x0 and y1 > y0 and cmd.aux_prim_vert_count >= 6) {
                        const sc = VkRect2D{
                            .offset = .{ .x = x0, .y = y0 },
                            .extent = .{ .width = @intCast(x1 - x0), .height = @intCast(y1 - y0) },
                        };
                        self.dfns.cmdSetScissor(cb, 0, 1, &sc);
                        self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_src_over);
                        if (bind2dSet(self, gpa, cb, self.blur_pong.view, false)) {
                            const dp = DrawPush{
                                .target_origin = .{ @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y) },
                                .target_size = .{ @floatFromInt(cur.rt.w), @floatFromInt(cur.rt.h) },
                                .tex_uv_scale = .{
                                    f_sw / @as(f32, @floatFromInt(self.blur_pong.w)),
                                    f_sh / @as(f32, @floatFromInt(self.blur_pong.h)),
                                },
                                ._pad0 = .{ 0.0, linear_mode_f },
                            };
                            self.dfns.cmdPushConstants(cb, self.pl_2d, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(DrawPush), &dp);
                            self.dfns.cmdDraw(cb, cmd.aux_prim_vert_count, 1, cmd.aux_prim_first_vert, 0);
                        }
                    }
                },
            }
        }

        self.dfns.cmdEndRenderPass(cb);

        if (is_tile) {
            cmdTransitionImage(&self.dfns, cb, backing.tile.image, VK_IMAGE_ASPECT_COLOR_BIT, backing.tile.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            backing.tile.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            cmdTransitionImage(&self.dfns, cb, backing.backing.image, VK_IMAGE_ASPECT_COLOR_BIT, backing.backing.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            backing.backing.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

            for (tiles) |tile| {
                const copy_reg = computeVkCopyRegion(tile, backing.tile.w, backing.tile.h, backing.backing.w, backing.backing.h) orelse continue;
                self.dfns.cmdCopyImage(
                    cb,
                    backing.tile.image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    backing.backing.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    @ptrCast(&copy_reg),
                );
            }
            cmdTransitionImage(&self.dfns, cb, backing.backing.image, VK_IMAGE_ASPECT_COLOR_BIT, backing.backing.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            backing.backing.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            cmdTransitionImage(&self.dfns, cb, backing.backing.image, VK_IMAGE_ASPECT_COLOR_BIT, backing.backing.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            backing.backing.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) return false;
        _ = self.dfns.resetFences(dev, 1, @ptrCast(&self.main_fence));
        const submit = VkSubmitInfo{ .pCommandBuffers = &cb };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), self.main_fence) != VK_SUCCESS) return false;
        self.main_submit_serial += 1;
        if (self.upload_staging.buf != 0 and self.upload_staging.cap_bytes > VK_WARM_STAGING_BYTES) {
            // `upload_staging` is only referenced by `aux_cb`, which already waited on `aux_fence`.
            self.upload_staging.destroy(dev, &self.dfns);
        }
        var has_oversized = (self.vb.cap_bytes > VK_WARM_HOST_BYTES) or
            (self.prim_ssbo.cap_bytes > VK_WARM_HOST_BYTES) or
            (self.clip_ssbo.cap_bytes > VK_WARM_HOST_BYTES) or
            (backing.tile.fb != 0 and @as(i64, backing.tile.w) * @as(i64, backing.tile.h) > VK_WARM_RT_MAX_PIXELS) or
            (self.blur_ping.fb != 0 and @as(i64, self.blur_ping.w) * @as(i64, self.blur_ping.h) > VK_WARM_RT_MAX_PIXELS) or
            (self.blur_pong.fb != 0 and @as(i64, self.blur_pong.w) * @as(i64, self.blur_pong.h) > VK_WARM_RT_MAX_PIXELS);
        if (!has_oversized) {
            for (&self.layer_pool) |*lp| {
                if (lp.fb != 0 and @as(i64, lp.w) * @as(i64, lp.h) > VK_WARM_RT_MAX_PIXELS) {
                    has_oversized = true;
                    break;
                }
            }
        }
        if (trans_texs.items.len > 0) {
            // Transient textures are destroyed by `defer` on return; wait only when present.
            if (self.dfns.waitForFences(dev, 1, @ptrCast(&self.main_fence), VK_TRUE, ~@as(u64, 0)) != VK_SUCCESS) return false;
            self.main_completed_serial = self.main_submit_serial;
            self.pending_reclaim = has_oversized;
        } else {
            // Defer oversized buffer/RT reclamation to the next frame's `waitMainIdle()`
            // so normal frames keep full CPU/GPU overlap.
            self.pending_reclaim = has_oversized;
            self.main_in_flight = true;
        }

        backing.valid = true;
        return true;
    }

    const ResolvedTarget = struct {
        image: u64,
        view: u64,
        format: u32,
        final_layout: u32,
        wait_sem: u64 = 0,
        sig_sem: u64 = 0,
        sig_fence: u64 = 0,
        swapchain: u64 = 0,
        sc_index: u32 = 0,
        offscreen_ptr: ?*VkOffscreenTarget = null,
    };

    fn peekTargetFormat(self: *const NativeVulkan2D, target: scheduler.PresentTarget) ?u32 {
        return switch (target) {
            .vk_offscreen => |raw| blk: {
                const off: *const VkOffscreenTarget = @ptrCast(@alignCast(raw));
                if (off.image == 0 or off.view == 0) break :blk null;
                break :blk off.format;
            },
            .vk_image => |vi| if (vi.image != 0 and vi.view != 0) vi.format else null,
            .vk_swapchain => |sc| if (self.dfns.acquireNextImageKHR != null and
                self.dfns.queuePresentKHR != null and
                sc.swapchain != 0 and
                sc.images.len > 0 and
                sc.views.len >= sc.images.len and
                self.acq_sem != 0 and
                self.done_sem != 0) sc.format else null,
            else => null,
        };
    }

    fn abortAcquiredSwapchain(self: *NativeVulkan2D, swapchain: u64, image: u64, sc_index: u32, acq_sem: u64, done_sem: u64) void {
        const dev = self.dev orelse return;
        const queue = self.queue orelse return;
        const presentFn = self.dfns.queuePresentKHR orelse return;
        var has_cb = false;
        if (self.aux_cb == null) self.waitMainIdle();
        const cb: VkCommandBuffer = self.aux_cb orelse self.main_cb orelse return;
        if (image != 0 and self.dfns.resetCommandBuffer(cb, 0) == VK_SUCCESS) {
            const bci = VkCommandBufferBeginInfo{};
            if (self.dfns.beginCommandBuffer(cb, &bci) == VK_SUCCESS) {
                cmdTransitionImage(&self.dfns, cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                has_cb = (self.dfns.endCommandBuffer(cb) == VK_SUCCESS);
            }
        }
        const fence = if (self.aux_cb != null and self.aux_fence != 0) self.aux_fence else self.main_fence;
        if (fence == 0) return;
        _ = self.dfns.resetFences(dev, 1, @ptrCast(&fence));
        const wait_stage: u32 = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        const submit = VkSubmitInfo{
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = @ptrCast(&acq_sem),
            .pWaitDstStageMask = @ptrCast(&wait_stage),
            .commandBufferCount = if (has_cb) 1 else 0,
            .pCommandBuffers = if (has_cb) &cb else null,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = @ptrCast(&done_sem),
        };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), fence) == VK_SUCCESS) {
            const pi = VkPresentInfoKHR{
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = @ptrCast(&done_sem),
                .pSwapchains = &swapchain,
                .pImageIndices = &sc_index,
            };
            _ = presentFn(queue, &pi);
            _ = self.dfns.waitForFences(dev, 1, @ptrCast(&fence), VK_TRUE, SWAPCHAIN_ACQUIRE_TIMEOUT_NS);
        }
    }

    fn resolveTarget(self: *NativeVulkan2D, target: scheduler.PresentTarget, acq_sem: u64, done_sem: u64) ?ResolvedTarget {
        const dev = self.dev orelse return null;
        return switch (target) {
            .vk_offscreen => |raw| blk: {
                const off: *VkOffscreenTarget = @ptrCast(@alignCast(raw));
                if (off.image == 0 or off.view == 0) break :blk null;
                break :blk .{
                    .image = off.image,
                    .view = off.view,
                    .format = off.format,
                    .final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .offscreen_ptr = off,
                };
            },
            .vk_image => |vi| blk: {
                if (vi.image == 0 or vi.view == 0) break :blk null;
                break :blk .{
                    .image = vi.image,
                    .view = vi.view,
                    .format = vi.format,
                    .final_layout = vi.final_layout,
                    .wait_sem = vi.wait_semaphore,
                    .sig_sem = vi.signal_semaphore,
                    .sig_fence = vi.signal_fence,
                };
            },
            .vk_swapchain => |sc| blk: {
                const acq = self.dfns.acquireNextImageKHR orelse break :blk null;
                if (self.dfns.queuePresentKHR == null or sc.swapchain == 0 or sc.images.len == 0 or sc.views.len < sc.images.len or acq_sem == 0 or done_sem == 0) break :blk null;
                var idx: u32 = 0;
                const rc = acq(dev, sc.swapchain, SWAPCHAIN_ACQUIRE_TIMEOUT_NS, acq_sem, 0, &idx);
                if (rc != VK_SUCCESS and rc != VK_SUBOPTIMAL_KHR) {
                    self.last_vk_result = rc;
                    break :blk null;
                }
                if (idx >= sc.images.len or idx >= sc.views.len or sc.images[idx] == 0 or sc.views[idx] == 0) {
                    self.abortAcquiredSwapchain(sc.swapchain, 0, idx, acq_sem, done_sem);
                    break :blk null;
                }
                break :blk .{
                    .image = sc.images[idx],
                    .view = sc.views[idx],
                    .format = sc.format,
                    .final_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    .wait_sem = acq_sem,
                    .sig_sem = done_sem,
                    .swapchain = sc.swapchain,
                    .sc_index = idx,
                };
            },
            else => null,
        };
    }

    pub fn presentBackingOnly(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        backing_view: u64,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.presentBackingOnlyWithPipeline(gpa, backing_view, false, .srgb, target, full_w, full_h);
    }

    pub fn presentBackingOnlyWithPipeline(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        backing_view: u64,
        backing_is_f16: bool,
        pipeline: geom.ColorPipeline,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.compositePresentInternal(gpa, null, 0, 0, &.{}, 1.0, backing_view, backing_is_f16, pipeline, target, full_w, full_h, true);
    }

    pub fn compositePresent(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_view: u64,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.compositePresentWithPipeline(gpa, reg, window_id, present_seq, slots, paint_scale, backing_view, false, .srgb, target, full_w, full_h);
    }

    pub fn compositePresentWithPipeline(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_view: u64,
        backing_is_f16: bool,
        pipeline: geom.ColorPipeline,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.compositePresentInternal(gpa, reg, window_id, present_seq, slots, paint_scale, backing_view, backing_is_f16, pipeline, target, full_w, full_h, false);
    }

    fn compositePresentInternal(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        reg_opt: ?*ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_view: u64,
        backing_is_f16: bool,
        pipeline: geom.ColorPipeline,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
        backing_only: bool,
    ) bool {
        self.last_vk_result = VK_SUCCESS;
        if (full_w <= 0 or full_h <= 0 or backing_view == 0) return false;
        if (!self.ensurePipelineReady(gpa)) return false;
        const dev = self.dev.?;
        const queue = self.queue.?;

        const slot_idx = self.frame_cursor % FRAMES_IN_FLIGHT;
        self.waitSlotIdle(slot_idx);
        const fslot = &self.frames[slot_idx];
        const use_slot = fslot.cb != null and fslot.fence != 0;
        if (!use_slot) self.waitMainIdle();
        self.drainRetiredImports();
        if (reg_opt) |reg| {
            var evicted: ext.ImportCache(TransientImport).Evicted = .{};
            self.ext_cache.sweep(reg, 0, ext.nowNs(reg), &evicted);
            self.retireEvicted(gpa, &evicted);
        }
        self.ext_acquired_len = 0;
        var ext_wait_count: usize = 0;
        const ectx = ExtCtx{
            .reg = reg_opt,
            .wait_sems = if (use_slot) &fslot.ext_wait_sems else &self.main_ext_wait_sems,
            .wait_count = &ext_wait_count,
        };
        if (!backing_only and reg_opt != null and self.has_sync_fd and ectx.wait_sems[0] == 0) {
            self.ensureExtWaitSems(ectx.wait_sems);
        }
        const cb = if (use_slot) fslot.cb.? else self.main_cb.?;
        const slot_acq_sem = if (use_slot and fslot.acq_sem != 0) fslot.acq_sem else self.acq_sem;
        const slot_done_sem = if (use_slot and fslot.done_sem != 0) fslot.done_sem else self.done_sem;

        const tgt_fmt = self.peekTargetFormat(target) orelse return false;
        const pslot = self.getOrCreatePresentFormatSlot(tgt_fmt) orelse return false;

        var has_underlay_slots = false;
        var has_overlay_slots = false;
        if (!backing_only and reg_opt != null) {
            for (slots) |s| {
                if (s.hasUnderlayQuads()) has_underlay_slots = true;
                if (s.isPresentOverlay()) has_overlay_slots = true;
            }
        }
        const has_present_quads = has_underlay_slots or has_overlay_slots;
        const need_linear_comp = has_present_quads and backing_is_f16 and pipeline.transfer != .linear and
            self.ensureF16Pipelines() and
            self.getOrCreatePresentFormatSlot(VK_FORMAT_R16G16B16A16_SFLOAT) != null and
            self.ensureRenderTexFormat(&self.linear_comp, full_w, full_h, false, VK_FORMAT_R16G16B16A16_SFLOAT, self.rp_f16_clear);
        const comp_pslot = if (need_linear_comp) self.getOrCreatePresentFormatSlot(VK_FORMAT_R16G16B16A16_SFLOAT).? else pslot;
        var comp_pipe = pipeline;
        if (need_linear_comp) comp_pipe.transfer = .linear;

        var imports = std.ArrayListUnmanaged(TransientImport).empty;
        defer {
            for (imports.items) |*imp| imp.destroy(dev, &self.dfns);
            imports.deinit(gpa);
        }
        var keyed_mems: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = undefined;
        var keyed_keys: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = @splat(0);
        var keyed_timeouts: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]u32 = @splat(16);
        var keyed_count: u32 = 0;

        var vid_staging_blobs = std.ArrayListUnmanaged(HostBuffer).empty;
        defer {
            for (vid_staging_blobs.items) |*hb| hb.destroy(dev, &self.dfns);
            vid_staging_blobs.deinit(gpa);
        }

        const has_external_slots = !backing_only and reg_opt != null and slots.len > 0;
        if (has_external_slots or need_linear_comp or !use_slot) {
            self.waitMainIdle();
            self.resetDescriptorPoolsForPass();
        }
        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return false;

        const fw: f32 = @floatFromInt(full_w);
        const fh: f32 = @floatFromInt(full_h);
        const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;

        const PreparedQuad = struct {
            push: VideoPush,
            clips: [compositor.MAX_UNDERLAY_CLIPS]geom.RRect,
            clip_len: u8,
            view0: u64,
            view1: u64,
            nearest: bool,
            ycbcr_pipe: u64 = 0,
            ycbcr_pl: u64 = 0,
            ycbcr_dsl: u64 = 0,
            is_overlay: bool = false,
            blend_mode: geom.BlendMode = .source_over,
        };
        var quads: [compositor.MAX_PRESENT_UNDERLAY_SLOTS + compositor.MAX_PRESENT_OVERLAY_SLOTS]PreparedQuad = undefined;
        var quad_n: usize = 0;

        if (!backing_only and reg_opt != null) {
            for (slots) |slot| {
                const is_overlay = slot.isPresentOverlay();
                if (!is_overlay and !slot.hasUnderlayQuads()) continue;
                if (quad_n >= quads.len) break;
                const single_ov = [_]geom.RRect{slot.clip_rrect};
                const uclips = if (is_overlay) single_ov[0..] else slot.underlayClips();
                if (uclips.len == 0) continue;
                const acq = reg_opt.?.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
                if (self.prepareExternalQuad(
                    gpa,
                    cb,
                    comp_pslot.rp_clear,
                    acq.frame,
                    slot,
                    comp_pipe,
                    scale,
                    fw,
                    fh,
                    &imports,
                    &vid_staging_blobs,
                    &ectx,
                )) |pq| {
                    if (pq.keyed_mem != 0 and keyed_count < keyed_mems.len) {
                        keyed_mems[keyed_count] = pq.keyed_mem;
                        keyed_count += 1;
                    }
                    var clip_arr: [compositor.MAX_UNDERLAY_CLIPS]geom.RRect = @splat(.{});
                    const clen: usize = @min(uclips.len, compositor.MAX_UNDERLAY_CLIPS);
                    @memcpy(clip_arr[0..clen], uclips[0..clen]);
                    quads[quad_n] = .{
                        .push = pq.push,
                        .clips = clip_arr,
                        .clip_len = @intCast(clen),
                        .view0 = pq.view0,
                        .view1 = pq.view1,
                        .nearest = slot.cmd.sampling == .nearest,
                        .ycbcr_pipe = pq.ycbcr_pipe,
                        .ycbcr_pl = pq.ycbcr_pl,
                        .ycbcr_dsl = pq.ycbcr_dsl,
                        .is_overlay = is_overlay,
                        .blend_mode = if (is_overlay) slot.cmd.blend_mode else .source_over,
                    };
                    quad_n += 1;
                }
            }
        }

        const rt = self.resolveTarget(target, slot_acq_sem, slot_done_sem) orelse {
            _ = self.dfns.endCommandBuffer(cb);
            return false;
        };
        var sc_submitted = false;
        defer if (rt.swapchain != 0 and !sc_submitted) {
            self.abortAcquiredSwapchain(rt.swapchain, rt.image, rt.sc_index, slot_acq_sem, slot_done_sem);
        };

        const fb_ci = VkFramebufferCreateInfo{
            .renderPass = pslot.rp_clear,
            .pAttachments = &rt.view,
            .width = @intCast(full_w),
            .height = @intCast(full_h),
        };
        var target_fb: u64 = 0;
        if (self.dfns.createFramebuffer(dev, &fb_ci, null, &target_fb) != VK_SUCCESS or target_fb == 0) {
            _ = self.dfns.endCommandBuffer(cb);
            return false;
        }
        defer if (target_fb != 0) self.dfns.destroyFramebuffer(dev, target_fb, null);

        if (need_linear_comp and self.linear_comp.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            cmdTransitionImage(&self.dfns, cb, self.linear_comp.image, VK_IMAGE_ASPECT_COLOR_BIT, self.linear_comp.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }

        const clear_val = VkClearValue{};
        const rp_bi = VkRenderPassBeginInfo{
            .renderPass = comp_pslot.rp_clear,
            .framebuffer = if (need_linear_comp) self.linear_comp.fb else target_fb,
            .renderArea = .{ .extent = .{ .width = @intCast(full_w), .height = @intCast(full_h) } },
            .pClearValues = &clear_val,
        };
        self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
        if (need_linear_comp) self.linear_comp.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const vp = VkViewport{ .width = fw, .height = fh };
        const sc = VkRect2D{ .extent = .{ .width = @intCast(full_w), .height = @intCast(full_h) } };
        self.dfns.cmdSetViewport(cb, 0, 1, &vp);
        self.dfns.cmdSetScissor(cb, 0, 1, &sc);

        const can_pipeline = use_slot and !need_linear_comp and quad_n == 0 and imports.items.len == 0 and
            vid_staging_blobs.items.len == 0 and rt.offscreen_ptr == null and rt.sig_fence == 0;
        inline for (0..2) |pass| {
            if (pass == 1) {
                const ui_ds_opt = if (can_pipeline)
                    self.allocSlotPresentDescSet(fslot, self.dsl_vid)
                else
                    self.allocDescSet(gpa, self.dsl_vid);
                if (ui_ds_opt) |ds_ui| {
                    const ii0 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = backing_view };
                    const ii1 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.dummy_tex.view };
                    const wrs = [2]VkWriteDescriptorSet{
                        .{
                            .dstSet = ds_ui,
                            .dstBinding = 0,
                            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            .pImageInfo = @ptrCast(&ii0),
                        },
                        .{
                            .dstSet = ds_ui,
                            .dstBinding = 1,
                            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            .pImageInfo = @ptrCast(&ii1),
                        },
                    };
                    self.dfns.updateDescriptorSets(dev, 2, &wrs, 0, null);
                    const ui_pipe = if ((backing_only and quad_n == 0) or !has_underlay_slots) comp_pslot.pipe_opaque else comp_pslot.pipe_src_over;
                    self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
                    self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_vid, 0, 1, &ds_ui, 0, null);
                    const ui_push = VideoPush{
                        .viewport = .{ fw, fh },
                        .flags0 = VideoPush.packFlags0(2, 0, true, 0, false, backing_is_f16 and !need_linear_comp, 0),
                        .flags1 = VideoPush.packFlags1(0, 0, @intCast(@backingInt(comp_pipe.primaries)), @intCast(@backingInt(comp_pipe.transfer))),
                        .dst_rect = .{ 0, 0, fw, fh },
                        .clip_rect = .{ 0, 0, fw, fh },
                        .radii = .{ 0, 0, 0, 0 },
                        .sdr_white_nits = comp_pipe.sdr_white_nits,
                        .max_headroom = comp_pipe.max_headroom,
                    };
                    self.dfns.cmdPushConstants(cb, self.pl_vid, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &ui_push);
                    self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                }
            }
            for (quads[0..quad_n]) |q| {
                if ((pass == 0 and q.is_overlay) or (pass == 1 and !q.is_overlay)) continue;
                if (q.ycbcr_pipe != 0) {
                    const ds = self.allocDescSet(gpa, q.ycbcr_dsl) orelse continue;
                    const ii = VkDescriptorImageInfo{ .sampler = 0, .imageView = q.view0 };
                    const wr = VkWriteDescriptorSet{
                        .dstSet = ds,
                        .dstBinding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = @ptrCast(&ii),
                    };
                    self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
                    self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, q.ycbcr_pipe);
                    self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, q.ycbcr_pl, 0, 1, &ds, 0, null);
                    for (q.clips[0..q.clip_len]) |uclip| {
                        var q_push = q.push;
                        q_push.clip_rect = .{
                            uclip.rect.x * scale,
                            uclip.rect.y * scale,
                            uclip.rect.w * scale,
                            uclip.rect.h * scale,
                        };
                        q_push.radii = .{
                            uclip.radii.top_left * scale,
                            uclip.radii.top_right * scale,
                            uclip.radii.bottom_right * scale,
                            uclip.radii.bottom_left * scale,
                        };
                        self.dfns.cmdPushConstants(cb, q.ycbcr_pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &q_push);
                        self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                    }
                } else {
                    const ds = self.allocDescSet(gpa, self.dsl_vid) orelse continue;
                    const samp = if (q.nearest) self.samp_nearest else self.samp_linear;
                    const ii0 = VkDescriptorImageInfo{ .sampler = samp, .imageView = q.view0 };
                    const ii1 = VkDescriptorImageInfo{
                        .sampler = samp,
                        .imageView = if (q.view1 != 0) q.view1 else self.dummy_tex.view,
                    };
                    const wrs = [2]VkWriteDescriptorSet{
                        .{
                            .dstSet = ds,
                            .dstBinding = 0,
                            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            .pImageInfo = @ptrCast(&ii0),
                        },
                        .{
                            .dstSet = ds,
                            .dstBinding = 1,
                            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            .pImageInfo = @ptrCast(&ii1),
                        },
                    };
                    self.dfns.updateDescriptorSets(dev, 2, &wrs, 0, null);
                    const q_pipe = if (pass == 1) switch (q.blend_mode) {
                        .plus => blk: {
                            if (comp_pslot.pipe_plus == 0) {
                                comp_pslot.pipe_plus = self.createGraphicsPipe(self.sm_vid_vert, self.sm_vid_frag, self.pl_vid, comp_pslot.rp_clear, false, .plus) orelse 0;
                            }
                            break :blk if (comp_pslot.pipe_plus != 0) comp_pslot.pipe_plus else comp_pslot.pipe_src_over;
                        },
                        .screen => blk: {
                            if (comp_pslot.pipe_screen == 0) {
                                comp_pslot.pipe_screen = self.createGraphicsPipe(self.sm_vid_vert, self.sm_vid_frag, self.pl_vid, comp_pslot.rp_clear, false, .screen) orelse 0;
                            }
                            break :blk if (comp_pslot.pipe_screen != 0) comp_pslot.pipe_screen else comp_pslot.pipe_src_over;
                        },
                        else => comp_pslot.pipe_src_over,
                    } else comp_pslot.pipe_src_over;
                    self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, q_pipe);
                    self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_vid, 0, 1, &ds, 0, null);
                    for (q.clips[0..q.clip_len]) |uclip| {
                        var q_push = q.push;
                        q_push.clip_rect = .{
                            uclip.rect.x * scale,
                            uclip.rect.y * scale,
                            uclip.rect.w * scale,
                            uclip.rect.h * scale,
                        };
                        q_push.radii = .{
                            uclip.radii.top_left * scale,
                            uclip.radii.top_right * scale,
                            uclip.radii.bottom_right * scale,
                            uclip.radii.bottom_left * scale,
                        };
                        self.dfns.cmdPushConstants(cb, self.pl_vid, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &q_push);
                        self.dfns.cmdDraw(cb, 6, 1, 0, 0);
                    }
                }
            }
        }

        self.dfns.cmdEndRenderPass(cb);
        self.recordDmabufReleases(cb);

        if (need_linear_comp) {
            cmdTransitionImage(&self.dfns, cb, self.linear_comp.image, VK_IMAGE_ASPECT_COLOR_BIT, self.linear_comp.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            self.linear_comp.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            const res_rp_bi = VkRenderPassBeginInfo{
                .renderPass = pslot.rp_clear,
                .framebuffer = target_fb,
                .renderArea = .{ .extent = .{ .width = @intCast(full_w), .height = @intCast(full_h) } },
                .pClearValues = &clear_val,
            };
            self.dfns.cmdBeginRenderPass(cb, &res_rp_bi, 0);
            self.dfns.cmdSetViewport(cb, 0, 1, &vp);
            self.dfns.cmdSetScissor(cb, 0, 1, &sc);
            if (self.allocDescSet(gpa, self.dsl_vid)) |ds_res| {
                const ii0 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.linear_comp.view };
                const ii1 = VkDescriptorImageInfo{ .sampler = self.samp_linear, .imageView = self.dummy_tex.view };
                const wrs = [2]VkWriteDescriptorSet{
                    .{
                        .dstSet = ds_res,
                        .dstBinding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = @ptrCast(&ii0),
                    },
                    .{
                        .dstSet = ds_res,
                        .dstBinding = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = @ptrCast(&ii1),
                    },
                };
                self.dfns.updateDescriptorSets(dev, 2, &wrs, 0, null);
                self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pslot.pipe_opaque);
                self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_vid, 0, 1, &ds_res, 0, null);
                const res_push = VideoPush{
                    .viewport = .{ fw, fh },
                    .flags0 = VideoPush.packFlags0(2, 0, true, 0, false, true, 0),
                    .flags1 = VideoPush.packFlags1(0, 0, @intCast(@backingInt(pipeline.primaries)), @intCast(@backingInt(pipeline.transfer))),
                    .dst_rect = .{ 0, 0, fw, fh },
                    .clip_rect = .{ 0, 0, fw, fh },
                    .radii = .{ 0, 0, 0, 0 },
                    .sdr_white_nits = pipeline.sdr_white_nits,
                    .max_headroom = pipeline.max_headroom,
                };
                self.dfns.cmdPushConstants(cb, self.pl_vid, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &res_push);
                self.dfns.cmdDraw(cb, 6, 1, 0, 0);
            }
            self.dfns.cmdEndRenderPass(cb);
        }
        if (rt.final_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            cmdTransitionImage(&self.dfns, cb, rt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt.final_layout);
        }
        if (rt.offscreen_ptr) |off| off.layout = rt.final_layout;

        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) return false;

        const wait_stage: u32 = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        var wait_sems: [1 + compositor.MAX_PRESENT_UNDERLAY_SLOTS]u64 = undefined;
        var wait_stages: [1 + compositor.MAX_PRESENT_UNDERLAY_SLOTS]u32 = undefined;
        var wait_n: u32 = 0;
        if (rt.wait_sem != 0) {
            wait_sems[wait_n] = rt.wait_sem;
            wait_stages[wait_n] = wait_stage;
            wait_n += 1;
        }
        for (ectx.wait_sems[0..ext_wait_count]) |s| {
            wait_sems[wait_n] = s;
            wait_stages[wait_n] = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            wait_n += 1;
        }
        const km_info = VkWin32KeyedMutexAcquireReleaseInfoKHR{
            .acquireCount = keyed_count,
            .pAcquireSyncs = &keyed_mems,
            .pAcquireKeys = &keyed_keys,
            .pAcquireTimeouts = &keyed_timeouts,
            .releaseCount = keyed_count,
            .pReleaseSyncs = &keyed_mems,
            .pReleaseKeys = &keyed_keys,
        };
        const fallback_fence = if (use_slot) fslot.fence else self.main_fence;
        const submit_fence = if (rt.sig_fence != 0) rt.sig_fence else fallback_fence;
        if (rt.sig_fence == 0) _ = self.dfns.resetFences(dev, 1, @ptrCast(&submit_fence));

        const submit = VkSubmitInfo{
            .pNext = if (keyed_count > 0) &km_info else null,
            .waitSemaphoreCount = wait_n,
            .pWaitSemaphores = if (wait_n > 0) &wait_sems else null,
            .pWaitDstStageMask = if (wait_n > 0) &wait_stages else null,
            .pCommandBuffers = &cb,
            .signalSemaphoreCount = if (rt.sig_sem != 0) 1 else 0,
            .pSignalSemaphores = if (rt.sig_sem != 0) @ptrCast(&rt.sig_sem) else null,
        };
        const sub_rc = self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), submit_fence);
        if (sub_rc != VK_SUCCESS) {
            self.last_vk_result = sub_rc;
            return false;
        }
        sc_submitted = true;
        self.submit_serial += 1;

        if (rt.swapchain != 0) {
            if (self.dfns.queuePresentKHR) |presentFn| {
                const pi = VkPresentInfoKHR{
                    .waitSemaphoreCount = if (rt.sig_sem != 0) 1 else 0,
                    .pWaitSemaphores = if (rt.sig_sem != 0) @ptrCast(&rt.sig_sem) else null,
                    .pSwapchains = &rt.swapchain,
                    .pImageIndices = &rt.sc_index,
                };
                const prc = presentFn(queue, &pi);
                if (can_pipeline and (prc == VK_SUCCESS or prc == VK_SUBOPTIMAL_KHR)) {
                    fslot.pending_fb = target_fb;
                    target_fb = 0;
                    fslot.in_flight = true;
                    fslot.submit_serial = self.submit_serial;
                    self.frame_cursor = (self.frame_cursor + 1) % FRAMES_IN_FLIGHT;
                    return true;
                }
                _ = self.dfns.waitForFences(dev, 1, @ptrCast(&submit_fence), VK_TRUE, ~@as(u64, 0));
                if (prc != VK_SUCCESS and prc != VK_SUBOPTIMAL_KHR) {
                    self.last_vk_result = prc;
                    return false;
                }
                return true;
            }
            return false;
        }

        if (can_pipeline) {
            fslot.pending_fb = target_fb;
            target_fb = 0;
            fslot.in_flight = true;
            fslot.submit_serial = self.submit_serial;
            self.frame_cursor = (self.frame_cursor + 1) % FRAMES_IN_FLIGHT;
            return true;
        }

        const wait_rc = self.dfns.waitForFences(dev, 1, @ptrCast(&submit_fence), VK_TRUE, ~@as(u64, 0));
        if (wait_rc != VK_SUCCESS) {
            self.last_vk_result = wait_rc;
            return false;
        }
        return true;
    }

    const QuadPrepResult = struct {
        push: VideoPush,
        view0: u64,
        view1: u64 = 0,
        ycbcr_pipe: u64 = 0,
        ycbcr_pl: u64 = 0,
        ycbcr_dsl: u64 = 0,
        keyed_mem: u64 = 0,
    };

    fn buildYcbcrImmutablePipeline(
        self: *NativeVulkan2D,
        target_rp: u64,
        imp: *TransientImport,
        conv_ci: *const VkSamplerYcbcrConversionCreateInfo,
        nearest: bool,
    ) bool {
        const dev = self.dev orelse return false;
        const createConv = self.dfns.createSamplerYcbcrConversion orelse return false;
        if (createConv(dev, conv_ci, null, &imp.ycbcr_conv) != VK_SUCCESS or imp.ycbcr_conv == 0) return false;

        const conv_info = VkSamplerYcbcrConversionInfo{ .conversion = imp.ycbcr_conv };
        const filt: u32 = if (nearest) VK_FILTER_NEAREST else VK_FILTER_LINEAR;
        const samp_ci = VkSamplerCreateInfo{
            .pNext = &conv_info,
            .magFilter = filt,
            .minFilter = filt,
        };
        if (self.dfns.createSampler(dev, &samp_ci, null, &imp.ycbcr_sampler) != VK_SUCCESS or imp.ycbcr_sampler == 0) return false;

        const b = [1]VkDescriptorSetLayoutBinding{.{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = @ptrCast(&imp.ycbcr_sampler),
        }};
        const dsl_ci = VkDescriptorSetLayoutCreateInfo{ .bindingCount = 1, .pBindings = &b };
        if (self.dfns.createDescriptorSetLayout(dev, &dsl_ci, null, &imp.ycbcr_dsl) != VK_SUCCESS) return false;

        const pc = VkPushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .size = @sizeOf(VideoPush) };
        const pl_ci = VkPipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&imp.ycbcr_dsl),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc),
        };
        if (self.dfns.createPipelineLayout(dev, &pl_ci, null, &imp.ycbcr_pl) != VK_SUCCESS) return false;

        imp.ycbcr_pipe = self.createGraphicsPipe(
            self.sm_vid_vert,
            self.sm_ycbcr_frag,
            imp.ycbcr_pl,
            target_rp,
            false,
            .src_over,
        ) orelse return false;
        return true;
    }

    fn prepareExternalQuad(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        target_rp: u64,
        frame: ext.ExternalFrame,
        slot: compositor.PlannedExternalSlot,
        pipeline: geom.ColorPipeline,
        scale: f32,
        fw: f32,
        fh: f32,
        imports: *std.ArrayListUnmanaged(TransientImport),
        staging_blobs: *std.ArrayListUnmanaged(HostBuffer),
        ectx: *const ExtCtx,
    ) ?QuadPrepResult {
        if (frame.width == 0 or frame.height == 0) return null;
        const dev = self.dev orelse return null;

        const is_overlay = slot.isPresentOverlay();
        const rects: geom.ExternalAlphaLayout.ResolvedRects = if (is_overlay)
            slot.cmd.alpha_layout.resolveRects(slot.cmd.rgb_rect_norm, slot.cmd.alpha_rect_norm)
        else
            .{ .rgb = .{ .x = 0, .y = 0, .w = 1, .h = 1 }, .alpha = .{ .x = 0, .y = 0, .w = 1, .h = 1 } };
        const rot_q: u32 = switch (slot.cmd.rotation) {
            .r0 => 0,
            .r90 => 1,
            .r180 => 2,
            .r270 => 3,
        };
        var vp = VideoPush{
            .viewport = .{ fw, fh },
            .flags0 = VideoPush.packFlags0(
                0,
                @intCast(@backingInt(frame.color_space.matrix)),
                frame.color_space.range == .full,
                rot_q,
                slot.cmd.mirror_x,
                false,
                if (is_overlay) @intCast(@backingInt(slot.cmd.alpha_layout)) else 0,
            ),
            .flags1 = VideoPush.packFlags1(
                @intCast(@backingInt(frame.color_space.primaries)),
                @intCast(@backingInt(frame.color_space.transfer)),
                @intCast(@backingInt(pipeline.primaries)),
                @intCast(@backingInt(pipeline.transfer)),
            ),
            .dst_rect = .{
                slot.world_rect.x * scale,
                slot.world_rect.y * scale,
                slot.world_rect.w * scale,
                slot.world_rect.h * scale,
            },
            .clip_rect = .{
                slot.clip_rrect.rect.x * scale,
                slot.clip_rrect.rect.y * scale,
                slot.clip_rrect.rect.w * scale,
                slot.clip_rrect.rect.h * scale,
            },
            .radii = .{
                slot.clip_rrect.radii.top_left * scale,
                slot.clip_rrect.radii.top_right * scale,
                slot.clip_rrect.radii.bottom_right * scale,
                slot.clip_rrect.radii.bottom_left * scale,
            },
            .rgb_rect = .{ rects.rgb.x, rects.rgb.y, rects.rgb.w, rects.rgb.h },
            .alpha_rect = .{ rects.alpha.x, rects.alpha.y, rects.alpha.w, rects.alpha.h },
            .sdr_white_nits = pipeline.sdr_white_nits,
            .max_headroom = pipeline.max_headroom,
            .p010_scale = 1.0,
        };

        switch (frame.buffer) {
            .cpu => |cpu| {
                if (cpu.planes[0].len == 0) return null;
                switch (cpu.format) {
                    .nv12 => {
                        if (cpu.planes[1].len == 0) return null;
                        const s0: u32 = if (cpu.strides[0] >= frame.width) cpu.strides[0] else frame.width;
                        const uv_w: u32 = (frame.width + 1) / 2;
                        const uv_h: u32 = (frame.height + 1) / 2;
                        const s1: u32 = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width) return null;
                        if (cpu.planes[1].len < @as(usize, s1) * (uv_h - 1) + uv_w * 2) return null;

                        var imp: TransientImport = .{};
                        errdefer imp.destroy(dev, &self.dfns);

                        const y_tex = self.recordStagedPlaneUpload(gpa, cb, VK_FORMAT_R8_UNORM, frame.width, frame.height, cpu.planes[0], s0, 1, staging_blobs) orelse return null;
                        imp.images[0] = y_tex.image;
                        imp.mems[0] = y_tex.memory;
                        imp.views[0] = y_tex.view;

                        const uv_tex = self.recordStagedPlaneUpload(gpa, cb, VK_FORMAT_R8G8_UNORM, uv_w, uv_h, cpu.planes[1], s1, 2, staging_blobs) orelse {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        imp.images[1] = uv_tex.image;
                        imp.mems[1] = uv_tex.memory;
                        imp.views[1] = uv_tex.view;

                        imports.append(gpa, imp) catch {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        vp.setMode(0);
                        return .{ .push = vp, .view0 = imp.views[0], .view1 = imp.views[1] };
                    },
                    .p010 => {
                        if (cpu.planes[1].len == 0) return null;
                        const min_s0: u32 = frame.width * 2;
                        const s0: u32 = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
                        const uv_w: u32 = (frame.width + 1) / 2;
                        const uv_h: u32 = (frame.height + 1) / 2;
                        const min_s1: u32 = uv_w * 4;
                        const s1: u32 = if (cpu.strides[1] >= min_s1) cpu.strides[1] else min_s1;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + @as(usize, min_s0)) return null;
                        if (cpu.planes[1].len < @as(usize, s1) * (uv_h - 1) + @as(usize, min_s1)) return null;

                        var imp: TransientImport = .{};
                        errdefer imp.destroy(dev, &self.dfns);

                        const y_tex = self.recordStagedPlaneUpload(gpa, cb, VK_FORMAT_R16_UNORM, frame.width, frame.height, cpu.planes[0], s0, 2, staging_blobs) orelse return null;
                        imp.images[0] = y_tex.image;
                        imp.mems[0] = y_tex.memory;
                        imp.views[0] = y_tex.view;

                        const uv_tex = self.recordStagedPlaneUpload(gpa, cb, VK_FORMAT_R16G16_UNORM, uv_w, uv_h, cpu.planes[1], s1, 4, staging_blobs) orelse {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        imp.images[1] = uv_tex.image;
                        imp.mems[1] = uv_tex.memory;
                        imp.views[1] = uv_tex.view;

                        imports.append(gpa, imp) catch {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        vp.setMode(3);
                        vp.p010_scale = 65535.0 / 64.0;
                        return .{ .push = vp, .view0 = imp.views[0], .view1 = imp.views[1] };
                    },
                    .rgba8, .bgra8 => {
                        const s0: u32 = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width * 4) return null;
                        const fmt: u32 = if (cpu.format == .bgra8) VK_FORMAT_B8G8R8A8_UNORM else VK_FORMAT_R8G8B8A8_UNORM;
                        const tex = self.recordStagedPlaneUpload(gpa, cb, fmt, frame.width, frame.height, cpu.planes[0], s0, 4, staging_blobs) orelse return null;
                        var imp = TransientImport{
                            .images = .{ tex.image, 0 },
                            .mems = .{ tex.memory, 0 },
                            .views = .{ tex.view, 0 },
                        };
                        imports.append(gpa, imp) catch {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        vp.setMode(1);
                        return .{ .push = vp, .view0 = imp.views[0] };
                    },
                    .rgba16f => {
                        const min_s0: u32 = frame.width * 8;
                        const s0: u32 = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + @as(usize, min_s0)) return null;
                        const tex = self.recordStagedPlaneUpload(gpa, cb, VK_FORMAT_R16G16B16A16_SFLOAT, frame.width, frame.height, cpu.planes[0], s0, 8, staging_blobs) orelse return null;
                        var imp = TransientImport{
                            .images = .{ tex.image, 0 },
                            .mems = .{ tex.memory, 0 },
                            .views = .{ tex.view, 0 },
                        };
                        imports.append(gpa, imp) catch {
                            imp.destroy(dev, &self.dfns);
                            return null;
                        };
                        vp.setMode(1);
                        return .{ .push = vp, .view0 = imp.views[0] };
                    },
                }
            },
            .dmabuf => |dm| {
                if (comptime !is_linux) return null;
                if (!self.caps.dmabuf or dm.plane_count == 0) return null;
                if (dm.fence_fd >= 0) self.recordExtFenceWait(ectx, dm.fence_fd);
                return self.cachedExternalQuad(gpa, cb, target_rp, ectx, frame, slot.cmd.stream, dm, dm.modifier, .dmabuf, slot.cmd.sampling == .nearest, vp, imports);
            },
            .ahardware_buffer => |ahb| {
                if (comptime !is_android) return null;
                if (!self.caps.ahardware_buffer) return null;
                return self.cachedExternalQuad(gpa, cb, target_rp, ectx, frame, slot.cmd.stream, ahb.buffer, 0, .ahb, slot.cmd.sampling == .nearest, vp, imports);
            },
            .dxgi_shared => |dx| {
                if (comptime !is_windows) return null;
                if (!self.caps.dxgi_shared) return null;
                return self.cachedExternalQuad(gpa, cb, target_rp, ectx, frame, slot.cmd.stream, dx, 0, .dxgi, slot.cmd.sampling == .nearest, vp, imports);
            },
            else => return null,
        }
    }

    const ExtKind = enum { dmabuf, ahb, dxgi };

    /// Per-frame external-import context: registry for cache bookkeeping and the frame-slot
    /// semaphores that wait on producer `sync_file` fences.
    const ExtCtx = struct {
        reg: ?*ext.ExternalTextureRegistry,
        wait_sems: []u64,
        wait_count: *usize,
    };

    pub fn importInfo(self: *const NativeVulkan2D) ext.ImportInfo {
        return .{ .caps = self.caps, .adapter_luid = self.adapter_luid, .drm_render_node_dev = self.drm_render_node_dev };
    }

    fn extCacheTag(target_rp: u64, frame: ext.ExternalFrame, nearest: bool, modifier: u64) u64 {
        var h = std.hash.Wyhash.init(target_rp);
        h.update(std.mem.asBytes(&frame.color_space.matrix));
        h.update(std.mem.asBytes(&frame.color_space.range));
        h.update(std.mem.asBytes(&nearest));
        h.update(std.mem.asBytes(&modifier));
        return h.final();
    }

    fn extFormat(frame: ext.ExternalFrame) ext.BufferFormat {
        return switch (frame.buffer) {
            .iosurface => |b| b.format,
            .dxgi_shared => |b| b.format,
            .dmabuf => |b| b.format,
            .ahardware_buffer => |b| b.format,
            .cpu => |b| b.format,
        };
    }

    fn quadResultFromImport(imp: *const TransientImport, base_push: VideoPush) QuadPrepResult {
        if (imp.ycbcr_pipe != 0) {
            return .{
                .push = base_push,
                .view0 = imp.views[0],
                .ycbcr_pipe = imp.ycbcr_pipe,
                .ycbcr_pl = imp.ycbcr_pl,
                .ycbcr_dsl = imp.ycbcr_dsl,
                .keyed_mem = imp.win32_keyed_mem,
            };
        }
        var p = base_push;
        p.setMode(1);
        return .{ .push = p, .view0 = imp.views[0], .keyed_mem = imp.win32_keyed_mem };
    }

    fn retireEvicted(self: *NativeVulkan2D, gpa: std.mem.Allocator, evicted: *ext.ImportCache(TransientImport).Evicted) void {
        for (evicted.slice()) |imp| {
            self.retired_imports.append(gpa, .{ .imp = imp, .serial = self.submit_serial + 1 }) catch {
                if (self.dev) |dev| {
                    var mut = imp;
                    mut.destroy(dev, &self.dfns);
                }
            };
        }
        evicted.len = 0;
    }

    /// Samples a hardware import through the 32-slot `(stream_id, buffer_key)` cache; on a miss
    /// the owning import function runs once and its `TransientImport` moves into the cache.
    fn cachedExternalQuad(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        target_rp: u64,
        ectx: *const ExtCtx,
        frame: ext.ExternalFrame,
        stream: ext.ExternalStreamId,
        payload: anytype,
        modifier: u64,
        comptime kind: ExtKind,
        nearest: bool,
        base_push: VideoPush,
        imports: *std.ArrayListUnmanaged(TransientImport),
    ) ?QuadPrepResult {
        const desc = ext.ImportDesc{
            .width = frame.width,
            .height = frame.height,
            .format = extFormat(frame),
            .tag = extCacheTag(target_rp, frame, nearest, modifier),
        };
        var evicted: ext.ImportCache(TransientImport).Evicted = .{};
        var key: ?ext.ImportKey = null;
        if (ectx.reg) |reg| {
            key = self.ext_cache.beginFrame(stream, frame, 0, &evicted);
            self.retireEvicted(gpa, &evicted);
            if (key) |k| {
                if (self.ext_cache.lookup(k, desc, ext.nowNs(reg))) |e| {
                    if (kind == .dmabuf) self.recordDmabufAcquire(cb, e.handle.images[0]);
                    return quadResultFromImport(&e.handle, base_push);
                }
            }
        }

        var scratch: std.ArrayListUnmanaged(TransientImport) = .empty;
        defer scratch.deinit(gpa);
        const res = switch (kind) {
            .dmabuf => self.importLinuxDmabufQuad(gpa, cb, target_rp, frame, payload, nearest, base_push, &scratch),
            .ahb => self.importAndroidAhbQuad(gpa, cb, target_rp, frame, payload, nearest, base_push, &scratch),
            .dxgi => self.importWindowsDxgiQuad(gpa, cb, target_rp, frame, payload, nearest, base_push, &scratch),
        } orelse {
            if (kind == .dmabuf) {
                if (ectx.reg) |reg| reg.markDmabufRejected(stream);
            }
            return null;
        };

        var keep: usize = scratch.items.len;
        if (ectx.reg) |reg| {
            if (key) |k| {
                if (scratch.items.len > 0) {
                    const imp = scratch.items[0];
                    scratch.items[0] = scratch.items[scratch.items.len - 1];
                    keep -= 1;
                    self.ext_cache.insert(.{ .key = k, .desc = desc, .last_hit_ns = ext.nowNs(reg), .handle = imp }, &evicted);
                    self.retireEvicted(gpa, &evicted);
                }
            }
        }
        imports.appendSlice(gpa, scratch.items[0..keep]) catch {
            for (scratch.items[0..keep]) |*imp| imp.destroy(self.dev.?, &self.dfns);
            return null;
        };
        return res;
    }

    fn recordExtFenceWait(self: *NativeVulkan2D, ectx: *const ExtCtx, fence_fd: i32) void {
        const import_fd = self.dfns.importSemaphoreFdKHR orelse return;
        if (ectx.wait_count.* >= ectx.wait_sems.len or ectx.wait_sems[0] == 0) return;
        const dup_fd = ext.dupBorrowedFd(fence_fd) orelse return;
        const info = VkImportSemaphoreFdInfoKHR{
            .semaphore = ectx.wait_sems[ectx.wait_count.*],
            .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd = dup_fd,
        };
        if (import_fd(self.dev.?, &info, null) != VK_SUCCESS) {
            ext.closeFd(dup_fd);
            return;
        }
        ectx.wait_count.* += 1;
    }

    fn ensureExtWaitSems(self: *NativeVulkan2D, sems: []u64) void {
        if (sems[0] != 0) return;
        const ci = VkSemaphoreCreateInfo{};
        for (sems) |*s| {
            if (self.dfns.createSemaphore(self.dev.?, &ci, null, s) != VK_SUCCESS or s.* == 0) return;
        }
    }

    /// Paired `VK_QUEUE_FAMILY_FOREIGN_EXT` acquire for a DMA-BUF image: the external EGL
    /// writer's pixels live in `GENERAL`, so `UNDEFINED` is never used here.
    fn recordDmabufAcquire(self: *NativeVulkan2D, cb: VkCommandBuffer, image: u64) void {
        for (self.ext_acquired[0..self.ext_acquired_len]) |img| {
            if (img == image) return;
        }
        if (self.ext_acquired_len >= self.ext_acquired.len) {
            std.log.warn("vulkan: ext_acquired full ({d}), skipping DMA-BUF acquire barrier", .{self.ext_acquired.len});
            return;
        }
        self.ext_acquired[self.ext_acquired_len] = image;
        self.ext_acquired_len += 1;
        const foreign: u32 = if (self.has_foreign_qf) VK_QUEUE_FAMILY_FOREIGN_EXT else VK_QUEUE_FAMILY_IGNORED;
        const barrier = VkImageMemoryBarrier{
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = foreign,
            .dstQueueFamilyIndex = self.queue_family,
            .image = image,
        };
        self.dfns.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, null, 0, null, 1, @ptrCast(&barrier));
    }

    fn recordDmabufReleases(self: *NativeVulkan2D, cb: VkCommandBuffer) void {
        const foreign: u32 = if (self.has_foreign_qf) VK_QUEUE_FAMILY_FOREIGN_EXT else VK_QUEUE_FAMILY_IGNORED;
        for (self.ext_acquired[0..self.ext_acquired_len]) |image| {
            const barrier = VkImageMemoryBarrier{
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = self.queue_family,
                .dstQueueFamilyIndex = foreign,
                .image = image,
            };
            self.dfns.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, null, 0, null, 1, @ptrCast(&barrier));
        }
        self.ext_acquired_len = 0;
    }

    fn drainRetiredImports(self: *NativeVulkan2D) void {
        if (self.retired_imports.items.len == 0) return;
        const dev = self.dev orelse return;
        var min_in_flight: u64 = std.math.maxInt(u64);
        for (&self.frames) |*s| {
            if (s.in_flight) min_in_flight = @min(min_in_flight, s.submit_serial);
        }
        var write_idx: usize = 0;
        for (self.retired_imports.items) |r| {
            if (r.serial < min_in_flight) {
                var mut = r.imp;
                mut.destroy(dev, &self.dfns);
            } else {
                self.retired_imports.items[write_idx] = r;
                write_idx += 1;
            }
        }
        self.retired_imports.shrinkRetainingCapacity(write_idx);
    }

    fn recordStagedPlaneUpload(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        format: u32,
        w: u32,
        h: u32,
        src: []const u8,
        stride_bytes: u32,
        bpp: u32,
        staging_blobs: *std.ArrayListUnmanaged(HostBuffer),
    ) ?VkOwnedTex {
        const dev = self.dev orelse return null;
        const row_bytes = @as(usize, w) * @as(usize, bpp);
        const packed_bytes = row_bytes * @as(usize, h);

        var st: HostBuffer = .{};
        if (!self.ensureHostBuffer(&st, packed_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return null;

        var row: usize = 0;
        while (row < h) : (row += 1) {
            const s_off = row * @as(usize, stride_bytes);
            const d_off = row * row_bytes;
            @memcpy(st.mapped.?[d_off .. d_off + row_bytes], src[s_off .. s_off + row_bytes]);
        }
        if (!st.coherent) {
            const rng = VkMappedMemoryRange{ .memory = st.mem };
            _ = self.dfns.flushMappedMemoryRanges(dev, 1, @ptrCast(&rng));
        }

        var out: VkOwnedTex = .{ .w = w, .h = h };
        const img_ci = VkImageCreateInfo{
            .format = format,
            .extent = .{ .width = w, .height = h, .depth = 1 },
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &out.image) != VK_SUCCESS or out.image == 0) {
            st.destroy(dev, &self.dfns);
            return null;
        }
        var req: VkMemoryRequirements = undefined;
        self.dfns.getImageMemoryRequirements(dev, out.image, &req);
        const mem_idx = self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
            self.findMemoryType(req.memoryTypeBits, 0) orelse {
            out.destroy(dev, &self.dfns);
            st.destroy(dev, &self.dfns);
            return null;
        };
        const aci = VkMemoryAllocateInfo{ .allocationSize = req.size, .memoryTypeIndex = mem_idx };
        if (self.dfns.allocateMemory(dev, &aci, null, &out.memory) != VK_SUCCESS or out.memory == 0 or
            self.dfns.bindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS)
        {
            out.destroy(dev, &self.dfns);
            st.destroy(dev, &self.dfns);
            return null;
        }
        const view_ci = VkImageViewCreateInfo{ .image = out.image, .format = format };
        if (self.dfns.createImageView(dev, &view_ci, null, &out.view) != VK_SUCCESS or out.view == 0) {
            out.destroy(dev, &self.dfns);
            st.destroy(dev, &self.dfns);
            return null;
        }

        staging_blobs.append(gpa, st) catch {
            out.destroy(dev, &self.dfns);
            st.destroy(dev, &self.dfns);
            return null;
        };

        cmdTransitionImage(&self.dfns, cb, out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        const reg = VkBufferImageCopy{ .imageExtent = .{ .width = w, .height = h, .depth = 1 } };
        self.dfns.cmdCopyBufferToImage(cb, st.buf, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, @ptrCast(&reg));
        cmdTransitionImage(&self.dfns, cb, out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        out.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return out;
    }

    fn linuxDupFd(fd: i32) ?c_int {
        if (comptime !is_linux) return null;
        if (fd < 0) return null;
        const rc = std.os.linux.dup(@intCast(fd));
        if (@as(isize, @bitCast(rc)) < 0) return null;
        return @intCast(rc);
    }

    fn linuxCloseFd(fd: c_int) void {
        if (comptime is_linux) {
            if (fd >= 0) _ = std.os.linux.close(@intCast(fd));
        }
    }

    fn importLinuxDmabufQuad(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        target_rp: u64,
        frame: ext.ExternalFrame,
        dm: @FieldType(ext.PlatformBuffer, "dmabuf"),
        nearest: bool,
        base_push: VideoPush,
        imports: *std.ArrayListUnmanaged(TransientImport),
    ) ?QuadPrepResult {
        if (comptime !is_linux) return null;
        const dev = self.dev orelse return null;
        var imp: TransientImport = .{};

        const is_biplanar_yuv = (dm.format == .nv12 or dm.format == .p010);
        if (is_biplanar_yuv and (!self.has_ycbcr or dm.plane_count < 2)) return null;

        const vk_fmt: u32 = switch (dm.format) {
            .rgba8 => VK_FORMAT_R8G8B8A8_UNORM,
            .bgra8 => VK_FORMAT_B8G8R8A8_UNORM,
            .rgba16f => VK_FORMAT_R16G16B16A16_SFLOAT,
            .nv12 => VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            .p010 => VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        };

        var layouts: [4]VkSubresourceLayout = @splat(.{});
        const pcount: u32 = @min(@as(u32, dm.plane_count), 4);
        var pi: u32 = 0;
        while (pi < pcount) : (pi += 1) {
            layouts[pi] = .{
                .offset = dm.planes[pi].offset,
                .rowPitch = dm.planes[pi].stride,
            };
        }

        const drm_mod_invalid: u64 = 0x00ff_ffff_ffff_ffff;
        const has_explicit_mod = dm.modifier != drm_mod_invalid;
        if (has_explicit_mod and dm.modifier != 0 and !self.has_drm_modifier) return null;
        const use_drm = has_explicit_mod and self.has_drm_modifier;
        var drm_ci = VkImageDrmFormatModifierExplicitCreateInfoEXT{
            .drmFormatModifier = dm.modifier,
            .drmFormatModifierPlaneCount = pcount,
            .pPlaneLayouts = &layouts,
        };
        const ext_ci = VkExternalMemoryImageCreateInfo{
            .pNext = if (use_drm) &drm_ci else null,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        const disjoint = is_biplanar_yuv and dm.planes[1].fd != dm.planes[0].fd;
        const img_ci = VkImageCreateInfo{
            .pNext = &ext_ci,
            .flags = if (disjoint) VK_IMAGE_CREATE_DISJOINT_BIT else 0,
            .format = vk_fmt,
            .extent = .{ .width = frame.width, .height = frame.height, .depth = 1 },
            .tiling = if (use_drm) VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT else VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &imp.images[0]) != VK_SUCCESS or imp.images[0] == 0) return null;

        const mem_planes: usize = if (disjoint) 2 else 1;
        for (0..mem_planes) |mi| {
            var req: VkMemoryRequirements = undefined;
            if (disjoint and self.dfns.getImageMemoryRequirements2 != null) {
                const plane_aspect: u32 = if (use_drm)
                    (if (mi == 0) VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT else VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT)
                else
                    (if (mi == 0) VK_IMAGE_ASPECT_PLANE_0_BIT else VK_IMAGE_ASPECT_PLANE_1_BIT);
                const p_req = VkImagePlaneMemoryRequirementsInfo{ .planeAspect = plane_aspect };
                const req2_in = VkImageMemoryRequirementsInfo2{ .pNext = &p_req, .image = imp.images[0] };
                var req2_out = VkMemoryRequirements2{};
                self.dfns.getImageMemoryRequirements2.?(dev, &req2_in, &req2_out);
                req = req2_out.memoryRequirements;
            } else {
                self.dfns.getImageMemoryRequirements(dev, imp.images[0], &req);
            }

            const mem_idx = self.findMemoryType(req.memoryTypeBits, 0) orelse {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            // Duplicate FD because `VkImportMemoryFdInfoKHR` transfers ownership to Vulkan on success.
            const dup_fd = linuxDupFd(dm.planes[mi].fd) orelse {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            const ded_ci = VkMemoryDedicatedAllocateInfo{ .image = if (!disjoint) imp.images[0] else 0 };
            const fd_ci = VkImportMemoryFdInfoKHR{
                .pNext = if (!disjoint) &ded_ci else null,
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                .fd = dup_fd,
            };
            const alloc_ci = VkMemoryAllocateInfo{
                .pNext = &fd_ci,
                .allocationSize = req.size,
                .memoryTypeIndex = mem_idx,
            };
            if (self.dfns.allocateMemory(dev, &alloc_ci, null, &imp.mems[mi]) != VK_SUCCESS or imp.mems[mi] == 0) {
                linuxCloseFd(dup_fd);
                imp.destroy(dev, &self.dfns);
                return null;
            }
        }

        if (disjoint) {
            const bind2 = self.dfns.bindImageMemory2 orelse {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            var plane_aspects: [4]VkBindImagePlaneMemoryInfo = undefined;
            var binds: [4]VkBindImageMemoryInfo = undefined;
            for (0..mem_planes) |mi| {
                plane_aspects[mi] = .{
                    .planeAspect = if (use_drm) VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT << @intCast(mi) else VK_IMAGE_ASPECT_PLANE_0_BIT << @intCast(mi),
                };
                binds[mi] = .{ .pNext = &plane_aspects[mi], .image = imp.images[0], .memory = imp.mems[mi] };
            }
            if (bind2(dev, @intCast(mem_planes), &binds) != VK_SUCCESS) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
        } else {
            if (self.dfns.bindImageMemory(dev, imp.images[0], imp.mems[0], 0) != VK_SUCCESS) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
        }

        self.recordDmabufAcquire(cb, imp.images[0]);

        if (is_biplanar_yuv) {
            const conv_ci = VkSamplerYcbcrConversionCreateInfo{
                .format = vk_fmt,
                .ycbcrModel = switch (frame.color_space.matrix) {
                    .bt601 => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                    .bt2020_ncl => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
                    .bt709 => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                },
                .ycbcrRange = if (frame.color_space.range == .full) VK_SAMPLER_YCBCR_RANGE_ITU_FULL else VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
                .chromaFilter = if (nearest) VK_FILTER_NEAREST else VK_FILTER_LINEAR,
            };
            if (!self.buildYcbcrImmutablePipeline(target_rp, &imp, &conv_ci, nearest)) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            const conv_info = VkSamplerYcbcrConversionInfo{ .conversion = imp.ycbcr_conv };
            const view_ci = VkImageViewCreateInfo{
                .pNext = &conv_info,
                .image = imp.images[0],
                .format = vk_fmt,
            };
            if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            imports.append(gpa, imp) catch {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            return .{
                .push = base_push,
                .view0 = imp.views[0],
                .ycbcr_pipe = imp.ycbcr_pipe,
                .ycbcr_pl = imp.ycbcr_pl,
                .ycbcr_dsl = imp.ycbcr_dsl,
            };
        }

        const view_ci = VkImageViewCreateInfo{ .image = imp.images[0], .format = vk_fmt };
        if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
            imp.destroy(dev, &self.dfns);
            return null;
        }
        imports.append(gpa, imp) catch {
            imp.destroy(dev, &self.dfns);
            return null;
        };
        var p = base_push;
        p.setMode(1);
        return .{ .push = p, .view0 = imp.views[0] };
    }

    fn importAndroidAhbQuad(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        target_rp: u64,
        frame: ext.ExternalFrame,
        ahb_ptr: *anyopaque,
        nearest: bool,
        base_push: VideoPush,
        imports: *std.ArrayListUnmanaged(TransientImport),
    ) ?QuadPrepResult {
        if (comptime !is_android) return null;
        const dev = self.dev orelse return null;
        const getProps = self.dfns.getAndroidHardwareBufferPropertiesANDROID orelse return null;

        var fmt_props = VkAndroidHardwareBufferFormatPropertiesANDROID{};
        var ahb_props = VkAndroidHardwareBufferPropertiesANDROID{ .pNext = &fmt_props };
        if (getProps(dev, ahb_ptr, &ahb_props) != VK_SUCCESS) return null;

        var imp: TransientImport = .{};
        const use_ext_fmt = (fmt_props.format == VK_FORMAT_UNDEFINED);
        if (use_ext_fmt and fmt_props.externalFormat == 0) return null;

        const ext_fmt_ci = VkExternalFormatANDROID{ .externalFormat = fmt_props.externalFormat };
        const ext_mem_ci = VkExternalMemoryImageCreateInfo{
            .pNext = if (use_ext_fmt) &ext_fmt_ci else null,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        const img_ci = VkImageCreateInfo{
            .pNext = &ext_mem_ci,
            .format = fmt_props.format,
            .extent = .{ .width = frame.width, .height = frame.height, .depth = 1 },
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &imp.images[0]) != VK_SUCCESS or imp.images[0] == 0) return null;

        const mem_idx = self.findMemoryType(ahb_props.memoryTypeBits, 0) orelse {
            imp.destroy(dev, &self.dfns);
            return null;
        };
        const ded_ci = VkMemoryDedicatedAllocateInfo{ .image = imp.images[0] };
        const ahb_import = VkImportAndroidHardwareBufferInfoANDROID{
            .pNext = &ded_ci,
            .buffer = ahb_ptr,
        };
        const alloc_ci = VkMemoryAllocateInfo{
            .pNext = &ahb_import,
            .allocationSize = ahb_props.allocationSize,
            .memoryTypeIndex = mem_idx,
        };
        if (self.dfns.allocateMemory(dev, &alloc_ci, null, &imp.mems[0]) != VK_SUCCESS or
            self.dfns.bindImageMemory(dev, imp.images[0], imp.mems[0], 0) != VK_SUCCESS)
        {
            imp.destroy(dev, &self.dfns);
            return null;
        }

        const foreign_barrier = VkImageMemoryBarrier{
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .dstQueueFamilyIndex = self.queue_family,
            .image = imp.images[0],
        };
        self.dfns.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, null, 0, null, 1, @ptrCast(&foreign_barrier));

        const needs_ycbcr = use_ext_fmt or (fmt_props.suggestedYcbcrModel != 0);
        if (needs_ycbcr) {
            if (!self.has_ycbcr) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            const conv_ci = VkSamplerYcbcrConversionCreateInfo{
                .pNext = if (use_ext_fmt) &ext_fmt_ci else null,
                .format = fmt_props.format,
                .ycbcrModel = fmt_props.suggestedYcbcrModel,
                .ycbcrRange = fmt_props.suggestedYcbcrRange,
                .components = fmt_props.samplerYcbcrConversionComponents,
                .xChromaOffset = fmt_props.suggestedXChromaOffset,
                .yChromaOffset = fmt_props.suggestedYChromaOffset,
                .chromaFilter = if (nearest) VK_FILTER_NEAREST else VK_FILTER_LINEAR,
            };
            if (!self.buildYcbcrImmutablePipeline(target_rp, &imp, &conv_ci, nearest)) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            const conv_info = VkSamplerYcbcrConversionInfo{ .conversion = imp.ycbcr_conv };
            const view_ci = VkImageViewCreateInfo{
                .pNext = &conv_info,
                .image = imp.images[0],
                .format = fmt_props.format,
            };
            if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            imports.append(gpa, imp) catch {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            return .{
                .push = base_push,
                .view0 = imp.views[0],
                .ycbcr_pipe = imp.ycbcr_pipe,
                .ycbcr_pl = imp.ycbcr_pl,
                .ycbcr_dsl = imp.ycbcr_dsl,
            };
        }

        const view_ci = VkImageViewCreateInfo{
            .image = imp.images[0],
            .format = fmt_props.format,
        };
        if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
            imp.destroy(dev, &self.dfns);
            return null;
        }
        imports.append(gpa, imp) catch {
            imp.destroy(dev, &self.dfns);
            return null;
        };
        var p = base_push;
        p.setMode(1);
        return .{ .push = p, .view0 = imp.views[0] };
    }

    fn importWindowsDxgiQuad(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        cb: VkCommandBuffer,
        target_rp: u64,
        frame: ext.ExternalFrame,
        dx: @FieldType(ext.PlatformBuffer, "dxgi_shared"),
        nearest: bool,
        base_push: VideoPush,
        imports: *std.ArrayListUnmanaged(TransientImport),
    ) ?QuadPrepResult {
        if (comptime !is_windows) return null;
        const dev = self.dev orelse return null;
        if (dx.keyed_mutex and !self.has_win32_keyed_mutex) return null;

        const is_biplanar_yuv = (dx.format == .nv12 or dx.format == .p010);
        if (is_biplanar_yuv and !self.has_ycbcr) return null;

        const vk_fmt: u32 = switch (dx.format) {
            .rgba8 => VK_FORMAT_R8G8B8A8_UNORM,
            .bgra8 => VK_FORMAT_B8G8R8A8_UNORM,
            .rgba16f => VK_FORMAT_R16G16B16A16_SFLOAT,
            .nv12 => VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            .p010 => VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        };

        var imp: TransientImport = .{};
        const ext_ci = VkExternalMemoryImageCreateInfo{
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
        };
        const img_ci = VkImageCreateInfo{
            .pNext = &ext_ci,
            .format = vk_fmt,
            .extent = .{ .width = frame.width, .height = frame.height, .depth = 1 },
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        if (self.dfns.createImage(dev, &img_ci, null, &imp.images[0]) != VK_SUCCESS or imp.images[0] == 0) return null;

        var req: VkMemoryRequirements = undefined;
        self.dfns.getImageMemoryRequirements(dev, imp.images[0], &req);
        const mem_idx = self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) orelse
            self.findMemoryType(req.memoryTypeBits, 0) orelse {
            imp.destroy(dev, &self.dfns);
            return null;
        };

        const ded_ci = VkMemoryDedicatedAllocateInfo{ .image = imp.images[0] };
        const win_ci = VkImportMemoryWin32HandleInfoKHR{
            .pNext = &ded_ci,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
            .handle = dx.handle,
        };
        const alloc_ci = VkMemoryAllocateInfo{
            .pNext = &win_ci,
            .allocationSize = req.size,
            .memoryTypeIndex = mem_idx,
        };
        if (self.dfns.allocateMemory(dev, &alloc_ci, null, &imp.mems[0]) != VK_SUCCESS or
            self.dfns.bindImageMemory(dev, imp.images[0], imp.mems[0], 0) != VK_SUCCESS)
        {
            imp.destroy(dev, &self.dfns);
            return null;
        }
        if (dx.keyed_mutex) imp.win32_keyed_mem = imp.mems[0];

        cmdTransitionImage(&self.dfns, cb, imp.images[0], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        if (is_biplanar_yuv) {
            const conv_ci = VkSamplerYcbcrConversionCreateInfo{
                .format = vk_fmt,
                .ycbcrModel = switch (frame.color_space.matrix) {
                    .bt601 => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                    .bt2020_ncl => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
                    .bt709 => VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                },
                .ycbcrRange = if (frame.color_space.range == .full) VK_SAMPLER_YCBCR_RANGE_ITU_FULL else VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
                .chromaFilter = if (nearest) VK_FILTER_NEAREST else VK_FILTER_LINEAR,
            };
            if (!self.buildYcbcrImmutablePipeline(target_rp, &imp, &conv_ci, nearest)) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            const conv_info = VkSamplerYcbcrConversionInfo{ .conversion = imp.ycbcr_conv };
            const view_ci = VkImageViewCreateInfo{
                .pNext = &conv_info,
                .image = imp.images[0],
                .format = vk_fmt,
            };
            if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
                imp.destroy(dev, &self.dfns);
                return null;
            }
            const km = imp.win32_keyed_mem;
            imports.append(gpa, imp) catch {
                imp.destroy(dev, &self.dfns);
                return null;
            };
            return .{
                .push = base_push,
                .view0 = imp.views[0],
                .ycbcr_pipe = imp.ycbcr_pipe,
                .ycbcr_pl = imp.ycbcr_pl,
                .ycbcr_dsl = imp.ycbcr_dsl,
                .keyed_mem = km,
            };
        }

        const view_ci = VkImageViewCreateInfo{ .image = imp.images[0], .format = vk_fmt };
        if (self.dfns.createImageView(dev, &view_ci, null, &imp.views[0]) != VK_SUCCESS) {
            imp.destroy(dev, &self.dfns);
            return null;
        }
        const km = imp.win32_keyed_mem;
        imports.append(gpa, imp) catch {
            imp.destroy(dev, &self.dfns);
            return null;
        };
        var p = base_push;
        p.setMode(1);
        return .{ .push = p, .view0 = imp.views[0], .keyed_mem = km };
    }

    pub fn stageExternalSubRect(
        self: *NativeVulkan2D,
        gpa: std.mem.Allocator,
        frame: ext.ExternalFrame,
        pipeline: geom.ColorPipeline,
        sub: color_mod.SubRect,
        want_f16: bool,
        dst_bytes: []u8,
    ) bool {
        if (frame.width == 0 or frame.height == 0 or sub.w == 0 or sub.h == 0) return false;
        const bpp: usize = if (want_f16) 8 else 4;
        const need = std.math.mul(usize, @as(usize, sub.w) * @as(usize, sub.h), bpp) catch return false;
        if (dst_bytes.len < need) return false;

        if (frame.buffer == .cpu) {
            return if (want_f16)
                color_mod.stageCpuSubRectToRgba16f(frame.buffer.cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst_bytes)
            else
                color_mod.stageCpuSubRectToRgba(frame.buffer.cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst_bytes);
        }

        if (!self.ensurePipelineReady(gpa)) return false;
        const dev = self.dev orelse return false;
        const queue = self.queue orelse return false;
        const cb = self.aux_cb orelse return false;

        const use_f16 = want_f16 and self.ensureF16Pipelines();
        if (want_f16 and !use_f16) return false;
        const rt_fmt: u32 = if (use_f16) VK_FORMAT_R16G16B16A16_SFLOAT else VK_FORMAT_R8G8B8A8_UNORM;
        const pslot = self.getOrCreatePresentFormatSlot(rt_fmt) orelse return false;
        if (!self.ensureRenderTexFormat(&self.sub_stage_rt, @intCast(sub.w), @intCast(sub.h), true, rt_fmt, pslot.rp_clear)) return false;
        if (!self.ensureHostBuffer(&self.upload_staging, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return false;

        var stage_pipe = pipeline;
        if (use_f16) stage_pipe.transfer = .linear;

        var imports = std.ArrayListUnmanaged(TransientImport).empty;
        defer {
            for (imports.items) |*imp| imp.destroy(dev, &self.dfns);
            imports.deinit(gpa);
        }
        var staging_blobs = std.ArrayListUnmanaged(HostBuffer).empty;
        defer {
            for (staging_blobs.items) |*hb| hb.destroy(dev, &self.dfns);
            staging_blobs.deinit(gpa);
        }

        self.resetDescriptorPoolsForPass();
        _ = self.dfns.resetCommandBuffer(cb, 0);
        const begin_ci = VkCommandBufferBeginInfo{};
        if (self.dfns.beginCommandBuffer(cb, &begin_ci) != VK_SUCCESS) return false;

        const f_sw: f32 = @floatFromInt(sub.w);
        const f_sh: f32 = @floatFromInt(sub.h);
        const world_rect = geom.Rect{
            .x = -@as(f32, @floatFromInt(sub.x)),
            .y = -@as(f32, @floatFromInt(sub.y)),
            .w = @floatFromInt(frame.width),
            .h = @floatFromInt(frame.height),
        };
        const clip_rect = geom.Rect{ .x = 0, .y = 0, .w = f_sw, .h = f_sh };
        const fake_slot = compositor.PlannedExternalSlot{
            .layer_id = 1,
            .cmd = .{ .stream = @fromBackingInt(1), .dst = world_rect },
            .world_rect = world_rect,
            .clip_rrect = .{ .rect = clip_rect },
            .opacity = 1.0,
            .mode = .present_underlay,
        };
        self.ext_acquired_len = 0;
        var stage_wait_count: usize = 0;
        const stage_ectx = ExtCtx{ .reg = null, .wait_sems = &.{}, .wait_count = &stage_wait_count };
        const pq = self.prepareExternalQuad(
            gpa,
            cb,
            pslot.rp_clear,
            frame,
            fake_slot,
            stage_pipe,
            1.0,
            f_sw,
            f_sh,
            &imports,
            &staging_blobs,
            &stage_ectx,
        ) orelse {
            _ = self.dfns.endCommandBuffer(cb);
            return false;
        };

        if (self.sub_stage_rt.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            cmdTransitionImage(&self.dfns, cb, self.sub_stage_rt.image, VK_IMAGE_ASPECT_COLOR_BIT, self.sub_stage_rt.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        const clear_val = VkClearValue{};
        const rp_bi = VkRenderPassBeginInfo{
            .renderPass = pslot.rp_clear,
            .framebuffer = self.sub_stage_rt.fb,
            .renderArea = .{ .extent = .{ .width = @intCast(self.sub_stage_rt.w), .height = @intCast(self.sub_stage_rt.h) } },
            .pClearValues = &clear_val,
        };
        self.dfns.cmdBeginRenderPass(cb, &rp_bi, 0);
        self.sub_stage_rt.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const vp = VkViewport{ .width = f_sw, .height = f_sh };
        const sc = VkRect2D{ .extent = .{ .width = sub.w, .height = sub.h } };
        self.dfns.cmdSetViewport(cb, 0, 1, &vp);
        self.dfns.cmdSetScissor(cb, 0, 1, &sc);

        if (pq.ycbcr_pipe != 0) {
            const ds = self.allocDescSet(gpa, pq.ycbcr_dsl) orelse {
                self.dfns.cmdEndRenderPass(cb);
                _ = self.dfns.endCommandBuffer(cb);
                return false;
            };
            const ii = VkDescriptorImageInfo{ .sampler = 0, .imageView = pq.view0 };
            const wr = VkWriteDescriptorSet{
                .dstSet = ds,
                .dstBinding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = @ptrCast(&ii),
            };
            self.dfns.updateDescriptorSets(dev, 1, @ptrCast(&wr), 0, null);
            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pq.ycbcr_pipe);
            self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pq.ycbcr_pl, 0, 1, &ds, 0, null);
            self.dfns.cmdPushConstants(cb, pq.ycbcr_pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &pq.push);
            self.dfns.cmdDraw(cb, 6, 1, 0, 0);
        } else {
            const ds = self.allocDescSet(gpa, self.dsl_vid) orelse {
                self.dfns.cmdEndRenderPass(cb);
                _ = self.dfns.endCommandBuffer(cb);
                return false;
            };
            const ii0 = VkDescriptorImageInfo{ .sampler = self.samp_nearest, .imageView = pq.view0 };
            const ii1 = VkDescriptorImageInfo{
                .sampler = self.samp_nearest,
                .imageView = if (pq.view1 != 0) pq.view1 else self.dummy_tex.view,
            };
            const wrs = [2]VkWriteDescriptorSet{
                .{ .dstSet = ds, .dstBinding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = @ptrCast(&ii0) },
                .{ .dstSet = ds, .dstBinding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = @ptrCast(&ii1) },
            };
            self.dfns.updateDescriptorSets(dev, 2, &wrs, 0, null);
            self.dfns.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pslot.pipe_opaque);
            self.dfns.cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pl_vid, 0, 1, &ds, 0, null);
            self.dfns.cmdPushConstants(cb, self.pl_vid, VK_SHADER_STAGE_ALL_GRAPHICS, 0, @sizeOf(VideoPush), &pq.push);
            self.dfns.cmdDraw(cb, 6, 1, 0, 0);
        }
        self.dfns.cmdEndRenderPass(cb);

        cmdTransitionImage(&self.dfns, cb, self.sub_stage_rt.image, VK_IMAGE_ASPECT_COLOR_BIT, self.sub_stage_rt.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        self.sub_stage_rt.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        const copy_reg = VkBufferImageCopy{
            .imageExtent = .{ .width = sub.w, .height = sub.h, .depth = 1 },
        };
        self.dfns.cmdCopyImageToBuffer(cb, self.sub_stage_rt.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, self.upload_staging.buf, 1, @ptrCast(&copy_reg));
        if (self.dfns.endCommandBuffer(cb) != VK_SUCCESS) return false;

        var keyed_mem = pq.keyed_mem;
        var keyed_key: u64 = 0;
        var keyed_timeout: u32 = 16;
        const km_info = VkWin32KeyedMutexAcquireReleaseInfoKHR{
            .acquireCount = 1,
            .pAcquireSyncs = @ptrCast(&keyed_mem),
            .pAcquireKeys = @ptrCast(&keyed_key),
            .pAcquireTimeouts = @ptrCast(&keyed_timeout),
            .releaseCount = 1,
            .pReleaseSyncs = @ptrCast(&keyed_mem),
            .pReleaseKeys = @ptrCast(&keyed_key),
        };
        _ = self.dfns.resetFences(dev, 1, @ptrCast(&self.aux_fence));
        const submit = VkSubmitInfo{
            .pNext = if (keyed_mem != 0) &km_info else null,
            .pCommandBuffers = &cb,
        };
        if (self.dfns.queueSubmit(queue, 1, @ptrCast(&submit), self.aux_fence) != VK_SUCCESS) return false;
        if (self.dfns.waitForFences(dev, 1, @ptrCast(&self.aux_fence), VK_TRUE, ~@as(u64, 0)) != VK_SUCCESS) return false;

        if (!self.upload_staging.coherent) {
            const rng = VkMappedMemoryRange{ .memory = self.upload_staging.mem };
            _ = self.dfns.invalidateMappedMemoryRanges(dev, 1, @ptrCast(&rng));
        }
        @memcpy(dst_bytes[0..need], self.upload_staging.mapped.?[0..need]);

        const px_n = @as(usize, sub.w) * @as(usize, sub.h);
        if (use_f16) {
            var i: usize = 0;
            while (i < px_n) : (i += 1) {
                const off = i * 8;
                const a16: f16 = @bitCast(std.mem.readInt(u16, dst_bytes[off + 6 ..][0..2], .little));
                const af: f32 = a16;
                if (af > 1e-5 and af < 0.9999) {
                    inline for (0..3) |ci| {
                        const c16: f16 = @bitCast(std.mem.readInt(u16, dst_bytes[off + ci * 2 ..][0..2], .little));
                        const u: f16 = @floatCast(@as(f32, c16) / af);
                        std.mem.writeInt(u16, dst_bytes[off + ci * 2 ..][0..2], @bitCast(u), .little);
                    }
                }
            }
        } else {
            var i: usize = 0;
            while (i < px_n) : (i += 1) {
                const off = i * 4;
                const a8 = dst_bytes[off + 3];
                if (a8 > 0 and a8 < 255) {
                    const af = @as(f32, @floatFromInt(a8)) / 255.0;
                    inline for (0..3) |ci| {
                        const uf = std.math.clamp((@as(f32, @floatFromInt(dst_bytes[off + ci])) / 255.0) / af, 0.0, 1.0);
                        dst_bytes[off + ci] = @intFromFloat(@round(uf * 255.0));
                    }
                }
            }
        }
        return true;
    }
};

// ---- Cross-Platform Unit Tests ----------------------------------------------

test "Vulkan 1.1+ ABI layout, SPIR-V magic/headers, and dirty-tile vkCmdCopyImage region clipping" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrawPush));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(BlurPush));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(BlendPush));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(VideoPush));

    inline for (.{
        &kSpv_2d_vert,
        &kSpv_2d_frag,
        &kSpv_blur_vert,
        &kSpv_blur_frag,
        &kSpv_blend_vert,
        &kSpv_blend_frag,
        &kSpv_vid_vert,
        &kSpv_vid_frag,
        &kSpv_ycbcr_frag,
    }) |spv| {
        try std.testing.expect(spv.len > 16);
        try std.testing.expectEqual(@as(u32, 0x07230203), spv[0]);
    }

    const tile = compositor.TileRects{
        .atlas_x = 64,
        .atlas_y = 0,
        .render_x = 200,
        .render_y = 100,
        .render_w = 128,
        .render_h = 64,
        .copy_x = 212,
        .copy_y = 108,
        .copy_w = 120,
        .copy_h = 48,
    };
    const reg = computeVkCopyRegion(tile, 256, 128, 320, 200).?;
    try std.testing.expectEqual(@as(i32, 76), reg.srcOffset.x);
    try std.testing.expectEqual(@as(i32, 8), reg.srcOffset.y);
    try std.testing.expectEqual(@as(i32, 212), reg.dstOffset.x);
    try std.testing.expectEqual(@as(i32, 108), reg.dstOffset.y);
    try std.testing.expectEqual(@as(u32, 108), reg.extent.width);
    try std.testing.expectEqual(@as(u32, 48), reg.extent.height);
}

test "Vulkan R1-M1: borrowing host VkDevice requires VkPhysicalDevice and VkQueue" {
    try std.testing.expectError(
        error.VulkanPhysicalDeviceRequiredWithHostDevice,
        NativeVulkan2D.initDevice(std.testing.allocator, .{
            .device = @ptrFromInt(0x1000),
            .queue = @ptrFromInt(0x2000),
            .queue_family_index = 1,
        }),
    );
    try std.testing.expectError(
        error.VulkanQueueRequiredWithHostDevice,
        NativeVulkan2D.initDevice(std.testing.allocator, .{
            .physical_device = @ptrFromInt(0x1000),
            .device = @ptrFromInt(0x2000),
            .queue = null,
        }),
    );
}

test "Vulkan R1-M2 & R1-H1: pipeline_failed latch, PresentFormatSlot rollback, finite swapchain timeout & OOM recovery" {
    const MockVk = struct {
        const Self = @This();
        next_handle: u64 = 100,
        scratch_map: [1024]u8 = @splat(0),

        live_shaders: i32 = 0,
        live_samplers: i32 = 0,
        live_images: i32 = 0,
        live_mems: i32 = 0,
        live_views: i32 = 0,
        live_buffers: i32 = 0,
        live_dsls: i32 = 0,
        live_pls: i32 = 0,
        live_rps: i32 = 0,
        live_fbs: i32 = 0,
        live_pipes: i32 = 0,
        live_dpools: i32 = 0,

        pipe_attempts: u32 = 0,
        fail_pipe_after: ?u32 = null,
        fail_fb: bool = false,
        force_acquire_rc: i32 = VK_SUCCESS,

        sc_in_flight: [2]bool = .{ false, false },
        sc_cursor: u32 = 0,
        acquire_calls: u32 = 0,
        present_calls: u32 = 0,
        last_acquire_timeout: u64 = 0,
        acq_sem_pending: bool = false,
        done_sem_signaled: bool = false,

        fn fromDev(d: VkDevice) *Self {
            return @ptrCast(@alignCast(d));
        }
        fn fromQueue(q: VkQueue) *Self {
            return @ptrCast(@alignCast(q));
        }
        fn allocId(s: *Self) u64 {
            s.next_handle += 1;
            return s.next_handle;
        }

        fn fns() DeviceFns {
            return .{
                .destroyDevice = struct {
                    fn f(_: VkDevice, _: ?*const anyopaque) callconv(vk_cc) void {}
                }.f,
                .getDeviceQueue = struct {
                    fn f(d: VkDevice, _: u32, _: u32, out: *?VkQueue) callconv(vk_cc) void {
                        out.* = @ptrCast(d);
                    }
                }.f,
                .deviceWaitIdle = struct {
                    fn f(_: VkDevice) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .queueSubmit = struct {
                    fn f(q: VkQueue, count: u32, submits: [*]const VkSubmitInfo, _: u64) callconv(vk_cc) i32 {
                        const s = fromQueue(q);
                        var i: u32 = 0;
                        while (i < count) : (i += 1) {
                            if (submits[i].waitSemaphoreCount > 0) s.acq_sem_pending = false;
                            if (submits[i].signalSemaphoreCount > 0) s.done_sem_signaled = true;
                        }
                        return VK_SUCCESS;
                    }
                }.f,
                .queueWaitIdle = struct {
                    fn f(_: VkQueue) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .allocateMemory = struct {
                    fn f(d: VkDevice, _: *const VkMemoryAllocateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_mems += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .freeMemory = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_mems -= 1;
                    }
                }.f,
                .mapMemory = struct {
                    fn f(d: VkDevice, _: u64, _: u64, _: u64, _: u32, out: *?*anyopaque) callconv(vk_cc) i32 {
                        out.* = &fromDev(d).scratch_map;
                        return VK_SUCCESS;
                    }
                }.f,
                .unmapMemory = struct {
                    fn f(_: VkDevice, _: u64) callconv(vk_cc) void {}
                }.f,
                .flushMappedMemoryRanges = struct {
                    fn f(_: VkDevice, _: u32, _: [*]const VkMappedMemoryRange) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .invalidateMappedMemoryRanges = struct {
                    fn f(_: VkDevice, _: u32, _: [*]const VkMappedMemoryRange) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .createBuffer = struct {
                    fn f(d: VkDevice, _: *const VkBufferCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_buffers += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyBuffer = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_buffers -= 1;
                    }
                }.f,
                .getBufferMemoryRequirements = struct {
                    fn f(_: VkDevice, _: u64, req: *VkMemoryRequirements) callconv(vk_cc) void {
                        req.* = .{ .size = 256, .alignment = 16, .memoryTypeBits = 1 };
                    }
                }.f,
                .bindBufferMemory = struct {
                    fn f(_: VkDevice, _: u64, _: u64, _: u64) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .createImage = struct {
                    fn f(d: VkDevice, _: *const VkImageCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_images += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyImage = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_images -= 1;
                    }
                }.f,
                .getImageMemoryRequirements = struct {
                    fn f(_: VkDevice, _: u64, req: *VkMemoryRequirements) callconv(vk_cc) void {
                        req.* = .{ .size = 256, .alignment = 16, .memoryTypeBits = 1 };
                    }
                }.f,
                .bindImageMemory = struct {
                    fn f(_: VkDevice, _: u64, _: u64, _: u64) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .createImageView = struct {
                    fn f(d: VkDevice, _: *const VkImageViewCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_views += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyImageView = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_views -= 1;
                    }
                }.f,
                .createSampler = struct {
                    fn f(d: VkDevice, _: *const VkSamplerCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_samplers += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroySampler = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_samplers -= 1;
                    }
                }.f,
                .createShaderModule = struct {
                    fn f(d: VkDevice, _: *const VkShaderModuleCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_shaders += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyShaderModule = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_shaders -= 1;
                    }
                }.f,
                .createDescriptorSetLayout = struct {
                    fn f(d: VkDevice, _: *const VkDescriptorSetLayoutCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_dsls += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyDescriptorSetLayout = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_dsls -= 1;
                    }
                }.f,
                .createDescriptorPool = struct {
                    fn f(d: VkDevice, _: *const VkDescriptorPoolCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_dpools += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyDescriptorPool = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_dpools -= 1;
                    }
                }.f,
                .resetDescriptorPool = struct {
                    fn f(_: VkDevice, _: u64, _: u32) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .allocateDescriptorSets = struct {
                    fn f(d: VkDevice, _: *const VkDescriptorSetAllocateInfo, out: [*]u64) callconv(vk_cc) i32 {
                        out[0] = fromDev(d).allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .updateDescriptorSets = struct {
                    fn f(_: VkDevice, _: u32, _: [*]const VkWriteDescriptorSet, _: u32, _: ?*const anyopaque) callconv(vk_cc) void {}
                }.f,
                .createPipelineLayout = struct {
                    fn f(d: VkDevice, _: *const VkPipelineLayoutCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_pls += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyPipelineLayout = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_pls -= 1;
                    }
                }.f,
                .createRenderPass = struct {
                    fn f(d: VkDevice, _: *const VkRenderPassCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.live_rps += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyRenderPass = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_rps -= 1;
                    }
                }.f,
                .createFramebuffer = struct {
                    fn f(d: VkDevice, _: *const VkFramebufferCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        if (s.fail_fb) return -1;
                        s.live_fbs += 1;
                        out.* = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyFramebuffer = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_fbs -= 1;
                    }
                }.f,
                .createGraphicsPipelines = struct {
                    fn f(d: VkDevice, _: u64, _: u32, _: [*]const VkGraphicsPipelineCreateInfo, _: ?*const anyopaque, out: [*]u64) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        if (s.fail_pipe_after) |lim| {
                            if (s.pipe_attempts >= lim) {
                                s.pipe_attempts += 1;
                                out[0] = 0;
                                return -2;
                            }
                        }
                        s.pipe_attempts += 1;
                        s.live_pipes += 1;
                        out[0] = s.allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyPipeline = struct {
                    fn f(d: VkDevice, h: u64, _: ?*const anyopaque) callconv(vk_cc) void {
                        if (h != 0) fromDev(d).live_pipes -= 1;
                    }
                }.f,
                .createCommandPool = struct {
                    fn f(d: VkDevice, _: *const VkCommandPoolCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        out.* = fromDev(d).allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyCommandPool = struct {
                    fn f(_: VkDevice, _: u64, _: ?*const anyopaque) callconv(vk_cc) void {}
                }.f,
                .allocateCommandBuffers = struct {
                    fn f(d: VkDevice, _: *const VkCommandBufferAllocateInfo, out: *?VkCommandBuffer) callconv(vk_cc) i32 {
                        out.* = @ptrCast(d);
                        return VK_SUCCESS;
                    }
                }.f,
                .resetCommandBuffer = struct {
                    fn f(_: VkCommandBuffer, _: u32) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .beginCommandBuffer = struct {
                    fn f(_: VkCommandBuffer, _: *const VkCommandBufferBeginInfo) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .endCommandBuffer = struct {
                    fn f(_: VkCommandBuffer) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .createFence = struct {
                    fn f(d: VkDevice, _: *const VkFenceCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        out.* = fromDev(d).allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroyFence = struct {
                    fn f(_: VkDevice, _: u64, _: ?*const anyopaque) callconv(vk_cc) void {}
                }.f,
                .waitForFences = struct {
                    fn f(_: VkDevice, _: u32, _: [*]const u64, _: u32, _: u64) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .resetFences = struct {
                    fn f(_: VkDevice, _: u32, _: [*]const u64) callconv(vk_cc) i32 {
                        return VK_SUCCESS;
                    }
                }.f,
                .createSemaphore = struct {
                    fn f(d: VkDevice, _: *const VkSemaphoreCreateInfo, _: ?*const anyopaque, out: *u64) callconv(vk_cc) i32 {
                        out.* = fromDev(d).allocId();
                        return VK_SUCCESS;
                    }
                }.f,
                .destroySemaphore = struct {
                    fn f(_: VkDevice, _: u64, _: ?*const anyopaque) callconv(vk_cc) void {}
                }.f,
                .cmdBeginRenderPass = struct {
                    fn f(_: VkCommandBuffer, _: *const VkRenderPassBeginInfo, _: u32) callconv(vk_cc) void {}
                }.f,
                .cmdEndRenderPass = struct {
                    fn f(_: VkCommandBuffer) callconv(vk_cc) void {}
                }.f,
                .cmdBindPipeline = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u64) callconv(vk_cc) void {}
                }.f,
                .cmdSetViewport = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u32, _: *const VkViewport) callconv(vk_cc) void {}
                }.f,
                .cmdSetScissor = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u32, _: *const VkRect2D) callconv(vk_cc) void {}
                }.f,
                .cmdBindVertexBuffers = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u32, _: *const u64, _: *const u64) callconv(vk_cc) void {}
                }.f,
                .cmdBindDescriptorSets = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u64, _: u32, _: u32, _: *const u64, _: u32, _: ?[*]const u32) callconv(vk_cc) void {}
                }.f,
                .cmdPushConstants = struct {
                    fn f(_: VkCommandBuffer, _: u64, _: u32, _: u32, _: u32, _: *const anyopaque) callconv(vk_cc) void {}
                }.f,
                .cmdDraw = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u32, _: u32, _: u32) callconv(vk_cc) void {}
                }.f,
                .cmdPipelineBarrier = struct {
                    fn f(_: VkCommandBuffer, _: u32, _: u32, _: u32, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque, _: u32, _: [*]const VkImageMemoryBarrier) callconv(vk_cc) void {}
                }.f,
                .cmdCopyBufferToImage = struct {
                    fn f(_: VkCommandBuffer, _: u64, _: u64, _: u32, _: u32, _: [*]const VkBufferImageCopy) callconv(vk_cc) void {}
                }.f,
                .cmdCopyImageToBuffer = struct {
                    fn f(_: VkCommandBuffer, _: u64, _: u32, _: u64, _: u32, _: [*]const VkBufferImageCopy) callconv(vk_cc) void {}
                }.f,
                .cmdCopyImage = struct {
                    fn f(_: VkCommandBuffer, _: u64, _: u32, _: u64, _: u32, _: u32, _: [*]const VkImageCopy) callconv(vk_cc) void {}
                }.f,
                .acquireNextImageKHR = struct {
                    fn f(d: VkDevice, _: u64, timeout: u64, _: u64, _: u64, out_idx: *u32) callconv(vk_cc) i32 {
                        const s = fromDev(d);
                        s.acquire_calls += 1;
                        s.last_acquire_timeout = timeout;
                        if (s.acq_sem_pending) return -99; // VUID-vkAcquireNextImageKHR-semaphore-01779 violation
                        if (s.force_acquire_rc != VK_SUCCESS) return s.force_acquire_rc;
                        // 2-image swapchain (`minImageCount = 2`): if both images are leaked, simulate timeout/exhaustion.
                        var step: u32 = 0;
                        while (step < 2) : (step += 1) {
                            const cand = (s.sc_cursor + step) % 2;
                            if (!s.sc_in_flight[cand]) {
                                s.sc_in_flight[cand] = true;
                                s.sc_cursor = (cand + 1) % 2;
                                s.acq_sem_pending = true;
                                out_idx.* = cand;
                                return VK_SUCCESS;
                            }
                        }
                        return 2; // VK_TIMEOUT (exhausted swapchain)
                    }
                }.f,
                .queuePresentKHR = struct {
                    fn f(q: VkQueue, pi: *const VkPresentInfoKHR) callconv(vk_cc) i32 {
                        const s = fromQueue(q);
                        if (pi.waitSemaphoreCount > 0) {
                            if (!s.done_sem_signaled) return -98;
                            s.done_sem_signaled = false;
                        }
                        const idx = pi.pImageIndices.*;
                        s.sc_in_flight[idx] = false;
                        s.present_calls += 1;
                        return VK_SUCCESS;
                    }
                }.f,
            };
        }

        fn makeRenderer(s: *Self) NativeVulkan2D {
            var r: NativeVulkan2D = .{
                .dfns = fns(),
                .dev = @ptrCast(s),
                .queue = @ptrCast(s),
                .owns_device = false,
                .owns_instance = false,
                .main_cb = @ptrCast(s),
                .aux_cb = @ptrCast(s),
                .main_fence = 11,
                .aux_fence = 12,
                .acq_sem = 13,
                .done_sem = 14,
            };
            r.mem_props = std.mem.zeroes(VkPhysicalDeviceMemoryProperties);
            r.mem_props.memoryTypeCount = 1;
            r.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            return r;
        }

        fn expectZeroLeaks(s: *const Self) !void {
            try std.testing.expectEqual(@as(i32, 0), s.live_shaders);
            try std.testing.expectEqual(@as(i32, 0), s.live_samplers);
            try std.testing.expectEqual(@as(i32, 0), s.live_images);
            try std.testing.expectEqual(@as(i32, 0), s.live_mems);
            try std.testing.expectEqual(@as(i32, 0), s.live_views);
            try std.testing.expectEqual(@as(i32, 0), s.live_buffers);
            try std.testing.expectEqual(@as(i32, 0), s.live_dsls);
            try std.testing.expectEqual(@as(i32, 0), s.live_pls);
            try std.testing.expectEqual(@as(i32, 0), s.live_rps);
            try std.testing.expectEqual(@as(i32, 0), s.live_fbs);
            try std.testing.expectEqual(@as(i32, 0), s.live_pipes);
            try std.testing.expectEqual(@as(i32, 0), s.live_dpools);
        }
    };

    const gpa = std.testing.allocator;

    // 1. [R1-M2] `ensurePipelineReady` failure latches `pipeline_failed` and leaks 0 objects across retries.
    {
        var mock: MockVk = .{ .fail_pipe_after = 1 };
        var vk = mock.makeRenderer();
        for (0..5) |_| {
            try std.testing.expect(!vk.ensurePipelineReady(gpa));
        }
        try std.testing.expect(vk.pipeline_failed);
        try std.testing.expectEqual(@as(u32, 2), mock.pipe_attempts);
        vk.destroy(gpa);
        try mock.expectZeroLeaks();
    }

    // 2. [R1-M2] `getOrCreatePresentFormatSlot` partial failure destroys intermediate RPs/pipelines,
    //    and [R1-H1] `.vk_swapchain` uses finite timeout and recovers acquired images on post-acquire OOM.
    {
        var mock: MockVk = .{};
        var vk = mock.makeRenderer();
        defer {
            vk.destroy(gpa);
            mock.expectZeroLeaks() catch unreachable;
        }
        try std.testing.expect(vk.ensurePipelineReady(gpa));

        const rps_base = mock.live_rps;
        const pipes_base = mock.live_pipes;
        mock.pipe_attempts = 0;
        mock.fail_pipe_after = 1; // `pipe_opaque` succeeds, `pipe_src_over` fails
        for (0..4) |_| {
            try std.testing.expect(vk.getOrCreatePresentFormatSlot(VK_FORMAT_B8G8R8A8_UNORM) == null);
        }
        try std.testing.expectEqual(rps_base, mock.live_rps);
        try std.testing.expectEqual(pipes_base, mock.live_pipes);
        mock.fail_pipe_after = null;

        const sc_imgs = [_]u64{ 501, 502 };
        const sc_views = [_]u64{ 601, 602 };
        const sc_target = scheduler.PresentTarget{
            .vk_swapchain = .{
                .swapchain = 777,
                .images = &sc_imgs,
                .views = &sc_views,
                .format = VK_FORMAT_B8G8R8A8_UNORM,
            },
        };

        // `VK_TIMEOUT` (2) returns false cleanly with finite `SWAPCHAIN_ACQUIRE_TIMEOUT_NS`.
        mock.force_acquire_rc = 2;
        try std.testing.expect(!vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expectEqual(NativeVulkan2D.SWAPCHAIN_ACQUIRE_TIMEOUT_NS, mock.last_acquire_timeout);
        try std.testing.expectEqual(@as(u32, 1), mock.acquire_calls);
        try std.testing.expect(!mock.sc_in_flight[0] and !mock.sc_in_flight[1]);

        // 10 consecutive post-acquire `vkCreateFramebuffer` OOMs on a 2-image swapchain never leak an image or semaphore.
        mock.force_acquire_rc = VK_SUCCESS;
        mock.fail_fb = true;
        for (0..10) |_| {
            try std.testing.expect(!vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
            try std.testing.expect(!mock.sc_in_flight[0] and !mock.sc_in_flight[1]);
            try std.testing.expect(!mock.acq_sem_pending);
            try std.testing.expect(!mock.done_sem_signaled);
        }
        try std.testing.expectEqual(@as(u32, 11), mock.acquire_calls);
        try std.testing.expectEqual(@as(u32, 10), mock.present_calls);

        // Next frame after OOM clears immediately succeeds.
        mock.fail_fb = false;
        try std.testing.expect(vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expectEqual(@as(u32, 12), mock.acquire_calls);
        try std.testing.expectEqual(@as(u32, 11), mock.present_calls);
        try std.testing.expect(!mock.sc_in_flight[0] and !mock.sc_in_flight[1]);

        // Pipelined multi-frame-in-flight path + structured PresentError mapping.
        for (&vk.frames, 0..) |*slot, i| {
            slot.* = .{
                .cb = @ptrCast(&mock),
                .fence = 200 + i,
                .acq_sem = 300 + i,
                .done_sem = 400 + i,
            };
        }
        try std.testing.expect(vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expect(vk.frames[0].in_flight);
        try std.testing.expect(!vk.frames[1].in_flight);
        try std.testing.expect(vk.frames[0].pending_fb != 0);

        try std.testing.expect(vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expect(vk.frames[0].in_flight);
        try std.testing.expect(vk.frames[1].in_flight);

        // Wrapping onto slot 0 waits for slot 0 and recycles its framebuffer cleanly.
        try std.testing.expect(vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        vk.waitAllFramesIdle();
        try std.testing.expect(!vk.frames[0].in_flight and !vk.frames[1].in_flight);
        try std.testing.expectEqual(@as(u64, 0), vk.frames[0].pending_fb);
        try std.testing.expectEqual(@as(u64, 0), vk.frames[1].pending_fb);

        // Swapchain out-of-date & device-lost map cleanly to typed PresentError.
        mock.force_acquire_rc = VK_ERROR_OUT_OF_DATE_KHR;
        try std.testing.expect(!vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expectEqual(scheduler.PresentError.SwapchainOutOfDate, vk.lastPresentError());

        mock.force_acquire_rc = VK_ERROR_DEVICE_LOST;
        try std.testing.expect(!vk.presentBackingOnly(gpa, 999, sc_target, 128, 128));
        try std.testing.expectEqual(scheduler.PresentError.DeviceLost, vk.lastPresentError());
    }
}

test "Issue #47: VkWindowSwapchain ABI, selection helpers, and lifecycle guards" {
    try std.testing.expectEqual(@as(usize, 52), @sizeOf(VkSurfaceCapabilitiesKHR));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(VkSurfaceFormatKHR));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(VkSwapchainCreateInfoKHR));

    // selectSurfaceFormat: exact preferred -> fallback BGRA/RGBA sRGB -> formats[0] -> undefined list
    const fmts = [_]VkSurfaceFormatKHR{
        .{ .format = VK_FORMAT_R8G8B8A8_UNORM, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
        .{ .format = VK_FORMAT_B8G8R8A8_UNORM, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
    };
    try std.testing.expectEqual(VK_FORMAT_B8G8R8A8_UNORM, selectSurfaceFormat(&fmts, VK_FORMAT_B8G8R8A8_UNORM).format);
    try std.testing.expectEqual(VK_FORMAT_R8G8B8A8_UNORM, selectSurfaceFormat(&fmts, VK_FORMAT_R8G8B8A8_UNORM).format);
    const undef = [_]VkSurfaceFormatKHR{.{ .format = VK_FORMAT_UNDEFINED, .colorSpace = 0 }};
    try std.testing.expectEqual(VK_FORMAT_R8G8B8A8_UNORM, selectSurfaceFormat(&undef, VK_FORMAT_R8G8B8A8_UNORM).format);

    // selectPresentMode: preferred -> FIFO fallback
    const modes = [_]u32{ VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR };
    try std.testing.expectEqual(VK_PRESENT_MODE_IMMEDIATE_KHR, selectPresentMode(&modes, VK_PRESENT_MODE_IMMEDIATE_KHR));
    try std.testing.expectEqual(VK_PRESENT_MODE_FIFO_KHR, selectPresentMode(&modes, VK_PRESENT_MODE_MAILBOX_KHR));

    // clampSwapchainExtent: fixed vs 0xFFFFFFFF dynamic surface
    const fixed_caps = VkSurfaceCapabilitiesKHR{ .currentExtent = .{ .width = 640, .height = 480 } };
    try std.testing.expectEqual(VkExtent2D{ .width = 640, .height = 480 }, clampSwapchainExtent(fixed_caps, 1280, 720));
    const dyn_caps = VkSurfaceCapabilitiesKHR{
        .currentExtent = .{ .width = 0xFFFF_FFFF, .height = 0xFFFF_FFFF },
        .minImageExtent = .{ .width = 64, .height = 64 },
        .maxImageExtent = .{ .width = 1920, .height = 1080 },
    };
    try std.testing.expectEqual(VkExtent2D{ .width = 1920, .height = 64 }, clampSwapchainExtent(dyn_caps, 4096, 16));

    // Invalid dims/surface and uninitialized resize guards
    var r: NativeVulkan2D = .{};
    try std.testing.expectError(error.InvalidDimensions, VkWindowSwapchain.init(std.testing.allocator, &r, 0, 128, 128, .{}));
    try std.testing.expectError(error.InvalidDimensions, VkWindowSwapchain.init(std.testing.allocator, &r, 1, 0, 128, .{}));
    try std.testing.expectError(error.DeviceLost, VkWindowSwapchain.init(std.testing.allocator, &r, 1, 128, 128, .{}));

    var sc: VkWindowSwapchain = .{};
    try std.testing.expectError(error.InvalidDimensions, sc.resize(0, 100));
    try std.testing.expectError(error.SwapchainOutOfDate, sc.resize(100, 100));
    sc.deinit();
}

comptime {
    if (is_linux) _ = &NativeVulkan2D.importLinuxDmabufQuad;
    if (is_android) _ = &NativeVulkan2D.importAndroidAhbQuad;
    if (is_windows) _ = &NativeVulkan2D.importWindowsDxgiQuad;
}

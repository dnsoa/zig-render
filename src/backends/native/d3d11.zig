//! Header-free Direct3D 11.1+ / DXGI / HLSL SM 5.0 native GPU backend for `-Dbackend=native`.
//!
//! Dynamically loads inbox Windows system DLLs (`d3d11.dll`, `d3dcompiler_47.dll`) via
//! `kernel32` with zero external C/C++ SDK headers and zero redistributed runtime DLLs.
//! Implements persistent 1x UI backing + 64px-aligned dirty-tile `CopySubresourceRegion`,
//! `StructuredBuffer` 2D vector/SDF/gradient/glyph rendering, separable two-pass Gaussian
//! `BackdropFilter`, and zero-copy `DXGI_FORMAT_NV12` / `BGRA8` / `RGBA8` shared-handle
//! video compositing with bounded `IDXGIKeyedMutex` synchronization.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../../core/geom.zig");
const ext = @import("../../core/external_texture.zig");
const color_mod = @import("../../core/color.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const n2d = @import("native_2d.zig");

pub const is_windows = builtin.target.os.tag == .windows;
const win_cc: std.builtin.CallingConvention = if (is_windows) .winapi else .c;

// ---- Minimal Header-Free Win32 / COM / DXGI / D3D11 ABI ---------------------

pub const GUID = extern struct {
    Data1: u32,
    Data2: u16,
    Data3: u16,
    Data4: [8]u8,
};

pub const IID_ID3D11Device1 = GUID{
    .Data1 = 0xa04bfb29,
    .Data2 = 0x08ef,
    .Data3 = 0x43d6,
    .Data4 = .{ 0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86 },
};

pub const IID_ID3D11Texture2D = GUID{
    .Data1 = 0x6f15aaf2,
    .Data2 = 0xd208,
    .Data3 = 0x4e89,
    .Data4 = .{ 0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c },
};

pub const IID_IDXGIKeyedMutex = GUID{
    .Data1 = 0x9d8e1289,
    .Data2 = 0xd7b3,
    .Data3 = 0x465f,
    .Data4 = .{ 0x81, 0x26, 0x25, 0x0e, 0x34, 0x9a, 0xf8, 0x5d },
};

pub const IID_IDXGIDevice = GUID{
    .Data1 = 0x54ec77fa,
    .Data2 = 0x1377,
    .Data3 = 0x44e6,
    .Data4 = .{ 0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c },
};

pub const IID_IDXGIAdapter = GUID{
    .Data1 = 0x2411e7e1,
    .Data2 = 0x12ac,
    .Data3 = 0x4ccf,
    .Data4 = .{ 0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0 },
};

pub const IID_IDXGIFactory2 = GUID{
    .Data1 = 0x50c83a1c,
    .Data2 = 0xe072,
    .Data3 = 0x4c48,
    .Data4 = .{ 0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0 },
};

pub const IID_IDCompositionDevice = GUID{
    .Data1 = 0xc37ea93a,
    .Data2 = 0xe7aa,
    .Data3 = 0x450d,
    .Data4 = .{ 0xb1, 0x6f, 0x97, 0x46, 0xcb, 0x04, 0x07, 0xf3 },
};

pub const IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_HWND: usize = 15;
pub const IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_COMPOSITION: usize = 24;
pub const IDCOMP_DEVICE_COMMIT: usize = 3;
pub const IDCOMP_DEVICE_CREATE_TARGET_FOR_HWND: usize = 6;
pub const IDCOMP_DEVICE_CREATE_VISUAL: usize = 7;
pub const IDCOMP_TARGET_SET_ROOT: usize = 3;
pub const IDCOMP_VISUAL_SET_CONTENT: usize = 15;

pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
pub const DXGI_SCALING_STRETCH: u32 = 0;
pub const DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL: u32 = 3;
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
pub const DXGI_ALPHA_MODE_UNSPECIFIED: u32 = 0;
pub const DXGI_ALPHA_MODE_PREMULTIPLIED: u32 = 1;
pub const DXGI_ALPHA_MODE_IGNORE: u32 = 3;
pub const DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING: u32 = 0x800;
pub const DXGI_MWA_NO_ALT_ENTER: u32 = 2;

pub const DXGI_SWAP_CHAIN_DESC1 = extern struct {
    Width: u32 = 0,
    Height: u32 = 0,
    Format: u32 = DXGI_FORMAT_B8G8R8A8_UNORM,
    Stereo: i32 = 0,
    SampleDesc: DXGI_SAMPLE_DESC = .{},
    BufferUsage: u32 = DXGI_USAGE_RENDER_TARGET_OUTPUT,
    BufferCount: u32 = 2,
    Scaling: u32 = DXGI_SCALING_STRETCH,
    SwapEffect: u32 = DXGI_SWAP_EFFECT_FLIP_DISCARD,
    AlphaMode: u32 = DXGI_ALPHA_MODE_IGNORE,
    Flags: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(DXGI_SWAP_CHAIN_DESC1) == 48);
}

pub const DXGI_FORMAT_UNKNOWN: u32 = 0x0;
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 0x2;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 0x0a;
pub const DXGI_FORMAT_R32G32_FLOAT: u32 = 0x10;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 0x18;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 0x1c;
pub const DXGI_FORMAT_R16G16_UNORM: u32 = 0x23;
pub const DXGI_FORMAT_R32_UINT: u32 = 0x2a;
pub const DXGI_FORMAT_R8G8_UNORM: u32 = 0x31;
pub const DXGI_FORMAT_R16_UNORM: u32 = 0x38;
pub const DXGI_FORMAT_R8_UNORM: u32 = 0x3d;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 0x57;
pub const DXGI_FORMAT_NV12: u32 = 0x67;
pub const DXGI_FORMAT_P010: u32 = 0x68;

pub const S_OK: i32 = 0;
pub const DXGI_ERROR_INVALID_CALL: i32 = @bitCast(@as(u32, 0x887A0001));
pub const DXGI_ERROR_DEVICE_REMOVED: i32 = @bitCast(@as(u32, 0x887A0005));
pub const DXGI_ERROR_DEVICE_HUNG: i32 = @bitCast(@as(u32, 0x887A0006));
pub const DXGI_ERROR_DEVICE_RESET: i32 = @bitCast(@as(u32, 0x887A0007));
pub const DXGI_ERROR_DRIVER_INTERNAL_ERROR: i32 = @bitCast(@as(u32, 0x887A0020));

const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
const D3D_DRIVER_TYPE_WARP: u32 = 5;
const D3D_FEATURE_LEVEL_11_1: u32 = 0xb100;
const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
const D3D11_SDK_VERSION: u32 = 7;
const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;

const D3D11_USAGE_DEFAULT: u32 = 0;
const D3D11_USAGE_IMMUTABLE: u32 = 1;
const D3D11_USAGE_DYNAMIC: u32 = 2;
const D3D11_USAGE_STAGING: u32 = 3;

const D3D11_BIND_VERTEX_BUFFER: u32 = 0x1;
const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
const D3D11_BIND_RENDER_TARGET: u32 = 0x20;

const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
const D3D11_RESOURCE_MISC_BUFFER_STRUCTURED: u32 = 0x40;

const D3D11_MAP_READ: u32 = 1;
const D3D11_MAP_WRITE_DISCARD: u32 = 4;

const D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D11_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D11_SRV_DIMENSION_BUFFER: u32 = 1;

const D3D11_FILL_SOLID: u32 = 3;
const D3D11_CULL_NONE: u32 = 1;

const D3D11_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D11_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D11_TEXTURE_ADDRESS_CLAMP: u32 = 3;
const D3D11_COMPARISON_NEVER: u32 = 1;

const D3D11_BLEND_ZERO: u32 = 1;
const D3D11_BLEND_ONE: u32 = 2;
const D3D11_BLEND_INV_SRC_COLOR: u32 = 4;
const D3D11_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D11_BLEND_DEST_ALPHA: u32 = 7;
const D3D11_BLEND_INV_DEST_ALPHA: u32 = 8;
const D3D11_BLEND_DEST_COLOR: u32 = 9;
const D3D11_BLEND_OP_ADD: u32 = 1;
const D3D11_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3DCOMPILE_OPTIMIZATION_LEVEL3: u32 = 0x00008000;

pub const ComObj = extern struct {
    vtbl: [*]const *const anyopaque,
};

pub fn comAddRef(raw: ?*anyopaque) void {
    const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
    const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[1]));
    _ = fn_ptr(obj);
}

pub fn comRelease(raw: ?*anyopaque) void {
    const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
    const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[2]));
    _ = fn_ptr(obj);
}

fn comQueryInterface(obj: *ComObj, iid: *const GUID, out: *?*anyopaque) i32 {
    const fn_ptr: *const fn (*ComObj, *const GUID, *?*anyopaque) callconv(win_cc) i32 = @ptrCast(@alignCast(obj.vtbl[0]));
    return fn_ptr(obj, iid, out);
}

pub const DXGI_ADAPTER_DESC = extern struct {
    Description: [128]u16,
    VendorId: u32,
    DeviceId: u32,
    SubSysId: u32,
    Revision: u32,
    DedicatedVideoMemory: usize,
    DedicatedSystemMemory: usize,
    SharedSystemMemory: usize,
    AdapterLuid: [8]u8,
};

pub fn queryAdapterLuid(dev: *ComObj) ?[8]u8 {
    if (comptime builtin.target.os.tag != .windows) return null;
    var dxgi_dev_raw: ?*anyopaque = null;
    if (comQueryInterface(dev, &IID_IDXGIDevice, &dxgi_dev_raw) < 0 or dxgi_dev_raw == null) return null;
    const dxgi_dev: *ComObj = @ptrCast(@alignCast(dxgi_dev_raw.?));
    defer comRelease(dxgi_dev);

    // IDXGIDevice::GetAdapter is vtable slot 7; IDXGIAdapter::GetDesc is slot 8.
    const get_adapter: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dxgi_dev.vtbl[7]));
    var adapter: ?*ComObj = null;
    if (get_adapter(dxgi_dev, &adapter) < 0 or adapter == null) return null;
    defer comRelease(adapter);

    const get_desc: *const fn (*ComObj, *DXGI_ADAPTER_DESC) callconv(win_cc) i32 = @ptrCast(@alignCast(adapter.?.vtbl[8]));
    var desc: DXGI_ADAPTER_DESC = undefined;
    if (get_desc(adapter.?, &desc) < 0) return null;
    return desc.AdapterLuid;
}

pub const DXGI_SAMPLE_DESC = extern struct {
    Count: u32 = 1,
    Quality: u32 = 0,
};

pub const D3D11_BOX = extern struct {
    left: u32,
    top: u32,
    front: u32 = 0,
    right: u32,
    bottom: u32,
    back: u32 = 1,
};

pub const D3D11_RECT = extern struct {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
};

pub const D3D11_VIEWPORT = extern struct {
    TopLeftX: f32,
    TopLeftY: f32,
    Width: f32,
    Height: f32,
    MinDepth: f32 = 0.0,
    MaxDepth: f32 = 1.0,
};

pub const D3D11_SUBRESOURCE_DATA = extern struct {
    pSysMem: *const anyopaque,
    SysMemPitch: u32 = 0,
    SysMemSlicePitch: u32 = 0,
};

pub const D3D11_MAPPED_SUBRESOURCE = extern struct {
    pData: ?*anyopaque = null,
    RowPitch: u32 = 0,
    DepthPitch: u32 = 0,
};

pub const D3D11_BUFFER_DESC = extern struct {
    ByteWidth: u32,
    Usage: u32,
    BindFlags: u32,
    CPUAccessFlags: u32 = 0,
    MiscFlags: u32 = 0,
    StructureByteStride: u32 = 0,
};

pub const D3D11_TEXTURE2D_DESC = extern struct {
    Width: u32,
    Height: u32,
    MipLevels: u32 = 1,
    ArraySize: u32 = 1,
    Format: u32,
    SampleDesc: DXGI_SAMPLE_DESC = .{},
    Usage: u32 = D3D11_USAGE_DEFAULT,
    BindFlags: u32,
    CPUAccessFlags: u32 = 0,
    MiscFlags: u32 = 0,
};

pub const D3D11_SHADER_RESOURCE_VIEW_DESC = extern struct {
    Format: u32,
    ViewDimension: u32,
    u0: u32 = 0,
    u1: u32 = 1,
    u2: u32 = 0,
    u3: u32 = 0,
};

pub const D3D11_INPUT_ELEMENT_DESC = extern struct {
    SemanticName: [*:0]const u8,
    SemanticIndex: u32,
    Format: u32,
    InputSlot: u32 = 0,
    AlignedByteOffset: u32,
    InputSlotClass: u32 = 0,
    InstanceDataStepRate: u32 = 0,
};

pub const D3D11_RENDER_TARGET_BLEND_DESC = extern struct {
    BlendEnable: i32 = 0,
    SrcBlend: u32 = D3D11_BLEND_ONE,
    DestBlend: u32 = D3D11_BLEND_ZERO,
    BlendOp: u32 = D3D11_BLEND_OP_ADD,
    SrcBlendAlpha: u32 = D3D11_BLEND_ONE,
    DestBlendAlpha: u32 = D3D11_BLEND_ZERO,
    BlendOpAlpha: u32 = D3D11_BLEND_OP_ADD,
    RenderTargetWriteMask: u8 = D3D11_COLOR_WRITE_ENABLE_ALL,
};

pub const D3D11_BLEND_DESC = extern struct {
    AlphaToCoverageEnable: i32 = 0,
    IndependentBlendEnable: i32 = 0,
    RenderTarget: [8]D3D11_RENDER_TARGET_BLEND_DESC = @splat(.{}),
};

pub const D3D11_RASTERIZER_DESC = extern struct {
    FillMode: u32 = D3D11_FILL_SOLID,
    CullMode: u32 = D3D11_CULL_NONE,
    FrontCounterClockwise: i32 = 0,
    DepthBias: i32 = 0,
    DepthBiasClamp: f32 = 0,
    SlopeScaledDepthBias: f32 = 0,
    DepthClipEnable: i32 = 1,
    ScissorEnable: i32 = 1,
    MultisampleEnable: i32 = 0,
    AntialiasedLineEnable: i32 = 0,
};

pub const D3D11_SAMPLER_DESC = extern struct {
    Filter: u32,
    AddressU: u32 = D3D11_TEXTURE_ADDRESS_CLAMP,
    AddressV: u32 = D3D11_TEXTURE_ADDRESS_CLAMP,
    AddressW: u32 = D3D11_TEXTURE_ADDRESS_CLAMP,
    MipLODBias: f32 = 0,
    MaxAnisotropy: u32 = 1,
    ComparisonFunc: u32 = D3D11_COMPARISON_NEVER,
    BorderColor: [4]f32 = .{ 0, 0, 0, 0 },
    MinLOD: f32 = 0,
    MaxLOD: f32 = 3.402823466e+38,
};

comptime {
    std.debug.assert(@offsetOf(n2d.GpuVertex, "pos") == 0);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "uv") == 8);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "color") == 16);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "prim_idx") == 32);
    std.debug.assert(@sizeOf(n2d.GpuVertex) == 48);
    std.debug.assert(@sizeOf(D3D11_BUFFER_DESC) == 24);
    std.debug.assert(@sizeOf(D3D11_TEXTURE2D_DESC) == 44);
    std.debug.assert(@sizeOf(D3D11_SHADER_RESOURCE_VIEW_DESC) == 24);
}

// ---- Dynamic `d3d11.dll` & `d3dcompiler_47.dll` Loader ----------------------

const D3D11CreateDeviceFn = *const fn (
    ?*anyopaque,
    u32,
    ?*anyopaque,
    u32,
    [*]const u32,
    u32,
    u32,
    *?*ComObj,
    *u32,
    *?*ComObj,
) callconv(win_cc) i32;

const D3DCompileFn = *const fn (
    [*]const u8,
    usize,
    ?[*:0]const u8,
    ?*const anyopaque,
    ?*anyopaque,
    [*:0]const u8,
    [*:0]const u8,
    u32,
    u32,
    *?*ComObj,
    *?*ComObj,
) callconv(win_cc) i32;

const Win32Loader = if (is_windows) struct {
    extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
} else struct {};

var g_d3d_loader_state: std.atomic.Value(u8) = .init(0);
var g_d3d11_create_device: ?D3D11CreateDeviceFn = null;
var g_d3d_compile: ?D3DCompileFn = null;

fn ensureD3dDllsLoaded() bool {
    if (comptime !is_windows) return false;
    while (true) {
        switch (g_d3d_loader_state.load(.acquire)) {
            2 => return true,
            3 => return false,
            0 => {
                if (g_d3d_loader_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    const d3d11_name = std.unicode.utf8ToUtf16LeStringLiteral("d3d11.dll");
                    const d3dc_name = std.unicode.utf8ToUtf16LeStringLiteral("d3dcompiler_47.dll");
                    const h11 = Win32Loader.LoadLibraryW(d3d11_name);
                    const hc = Win32Loader.LoadLibraryW(d3dc_name);
                    if (h11 != null and hc != null) {
                        if (Win32Loader.GetProcAddress(h11.?, "D3D11CreateDevice")) |p_create| {
                            if (Win32Loader.GetProcAddress(hc.?, "D3DCompile")) |p_comp| {
                                g_d3d11_create_device = @ptrCast(@alignCast(p_create));
                                g_d3d_compile = @ptrCast(@alignCast(p_comp));
                                g_d3d_loader_state.store(2, .release);
                                return true;
                            }
                        }
                    }
                    g_d3d_loader_state.store(3, .release);
                    return false;
                }
            },
            else => std.atomic.spinLoopHint(),
        }
    }
}

const DCompositionCreateDeviceFn = *const fn (
    ?*ComObj,
    *const GUID,
    *?*anyopaque,
) callconv(win_cc) i32;

var g_dcomp_loader_state: std.atomic.Value(u8) = .init(0);
var g_dcomp_create_device: ?DCompositionCreateDeviceFn = null;

fn ensureDcompDllLoaded() bool {
    if (comptime !is_windows) return false;
    while (true) {
        switch (g_dcomp_loader_state.load(.acquire)) {
            2 => return true,
            3 => return false,
            0 => {
                if (g_dcomp_loader_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    const dcomp_name = std.unicode.utf8ToUtf16LeStringLiteral("dcomp.dll");
                    if (Win32Loader.LoadLibraryW(dcomp_name)) |hd| {
                        if (Win32Loader.GetProcAddress(hd, "DCompositionCreateDevice")) |p_create| {
                            g_dcomp_create_device = @ptrCast(@alignCast(p_create));
                            g_dcomp_loader_state.store(2, .release);
                            return true;
                        }
                    }
                    g_dcomp_loader_state.store(3, .release);
                    return false;
                }
            },
            else => std.atomic.spinLoopHint(),
        }
    }
}

// ---- Typed COM Vtable Dispatch Wrappers -------------------------------------

fn blobData(blob: *ComObj) []const u8 {
    const get_ptr: *const fn (*ComObj) callconv(win_cc) [*]const u8 = @ptrCast(@alignCast(blob.vtbl[3]));
    const get_len: *const fn (*ComObj) callconv(win_cc) usize = @ptrCast(@alignCast(blob.vtbl[4]));
    return get_ptr(blob)[0..get_len(blob)];
}

fn devCreateBuffer(dev: *ComObj, desc: *const D3D11_BUFFER_DESC, init_data: ?*const D3D11_SUBRESOURCE_DATA) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *const D3D11_BUFFER_DESC, ?*const D3D11_SUBRESOURCE_DATA, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[3]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, desc, init_data, &out) < 0) return null;
    return out;
}

fn devCreateTexture2D(dev: *ComObj, desc: *const D3D11_TEXTURE2D_DESC, init_data: ?*const D3D11_SUBRESOURCE_DATA) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *const D3D11_TEXTURE2D_DESC, ?*const D3D11_SUBRESOURCE_DATA, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[5]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, desc, init_data, &out) < 0) return null;
    return out;
}

fn devCreateSrv(dev: *ComObj, res: *ComObj, desc: ?*const D3D11_SHADER_RESOURCE_VIEW_DESC) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *ComObj, ?*const D3D11_SHADER_RESOURCE_VIEW_DESC, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[7]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, res, desc, &out) < 0) return null;
    return out;
}

fn devCreateRtv(dev: *ComObj, res: *ComObj) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *ComObj, ?*const anyopaque, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[9]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, res, null, &out) < 0) return null;
    return out;
}

fn devCreateInputLayout(dev: *ComObj, elems: []const D3D11_INPUT_ELEMENT_DESC, bytecode: []const u8) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, [*]const D3D11_INPUT_ELEMENT_DESC, u32, [*]const u8, usize, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[11]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, elems.ptr, @intCast(elems.len), bytecode.ptr, bytecode.len, &out) < 0) return null;
    return out;
}

fn devCreateVertexShader(dev: *ComObj, bytecode: []const u8) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, [*]const u8, usize, ?*anyopaque, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[12]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, bytecode.ptr, bytecode.len, null, &out) < 0) return null;
    return out;
}

fn devCreatePixelShader(dev: *ComObj, bytecode: []const u8) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, [*]const u8, usize, ?*anyopaque, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[15]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, bytecode.ptr, bytecode.len, null, &out) < 0) return null;
    return out;
}

fn devCreateBlendState(dev: *ComObj, desc: *const D3D11_BLEND_DESC) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *const D3D11_BLEND_DESC, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[20]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, desc, &out) < 0) return null;
    return out;
}

fn devCreateRasterizerState(dev: *ComObj, desc: *const D3D11_RASTERIZER_DESC) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *const D3D11_RASTERIZER_DESC, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[22]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, desc, &out) < 0) return null;
    return out;
}

fn devCreateSamplerState(dev: *ComObj, desc: *const D3D11_SAMPLER_DESC) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *const D3D11_SAMPLER_DESC, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[23]));
    var out: ?*ComObj = null;
    if (fn_ptr(dev, desc, &out) < 0) return null;
    return out;
}

/// Calls `ID3D11Device::GetDeviceRemovedReason` at COM vtable slot 39 (before `GetImmediateContext` at slot 40).
pub fn devGetDeviceRemovedReason(dev: *ComObj) i32 {
    const fn_ptr: *const fn (*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev.vtbl[39]));
    return fn_ptr(dev);
}

pub fn mapHResultToPresentError(hr: i32) scheduler.PresentError {
    return switch (hr) {
        DXGI_ERROR_DEVICE_REMOVED,
        DXGI_ERROR_DEVICE_RESET,
        DXGI_ERROR_DEVICE_HUNG,
        DXGI_ERROR_DRIVER_INTERNAL_ERROR,
        => error.DeviceLost,
        DXGI_ERROR_INVALID_CALL => error.SwapchainOutOfDate,
        else => error.PresentFailed,
    };
}

fn devGetImmediateContext(dev: *ComObj) ?*ComObj {
    const fn_ptr: *const fn (*ComObj, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(dev.vtbl[40]));
    var out: ?*ComObj = null;
    fn_ptr(dev, &out);
    return out;
}

fn tex2dGetDesc(tex: *ComObj) D3D11_TEXTURE2D_DESC {
    const fn_ptr: *const fn (*ComObj, *D3D11_TEXTURE2D_DESC) callconv(win_cc) void = @ptrCast(@alignCast(tex.vtbl[10]));
    var d: D3D11_TEXTURE2D_DESC = .{ .Width = 0, .Height = 0, .Format = 0, .BindFlags = 0 };
    fn_ptr(tex, &d);
    return d;
}

fn ctxVsSetCbuf(ctx: *ComObj, slot: u32, buf: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, u32, u32, *const ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[7]));
    const arr = [1]?*ComObj{buf};
    fn_ptr(ctx, slot, 1, &arr[0]);
}

fn ctxPsSetSrvs(ctx: *ComObj, start_slot: u32, srvs: []const ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, u32, u32, [*]const ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[8]));
    fn_ptr(ctx, start_slot, @intCast(srvs.len), srvs.ptr);
}

fn ctxPsSetShader(ctx: *ComObj, ps: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj, ?*anyopaque, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[9]));
    fn_ptr(ctx, ps, null, 0);
}

fn ctxPsSetSampler(ctx: *ComObj, slot: u32, samp: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, u32, u32, *const ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[10]));
    const arr = [1]?*ComObj{samp};
    fn_ptr(ctx, slot, 1, &arr[0]);
}

fn ctxVsSetShader(ctx: *ComObj, vs: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj, ?*anyopaque, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[11]));
    fn_ptr(ctx, vs, null, 0);
}

fn ctxDraw(ctx: *ComObj, vert_count: u32, first_vert: u32) void {
    const fn_ptr: *const fn (*ComObj, u32, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[13]));
    fn_ptr(ctx, vert_count, first_vert);
}

fn ctxMap(ctx: *ComObj, res: *ComObj, map_type: u32) ?D3D11_MAPPED_SUBRESOURCE {
    const fn_ptr: *const fn (*ComObj, *ComObj, u32, u32, u32, *D3D11_MAPPED_SUBRESOURCE) callconv(win_cc) i32 = @ptrCast(@alignCast(ctx.vtbl[14]));
    var mapped: D3D11_MAPPED_SUBRESOURCE = .{};
    if (fn_ptr(ctx, res, 0, map_type, 0, &mapped) < 0 or mapped.pData == null) return null;
    return mapped;
}

fn ctxUnmap(ctx: *ComObj, res: *ComObj) void {
    const fn_ptr: *const fn (*ComObj, *ComObj, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[15]));
    fn_ptr(ctx, res, 0);
}

fn ctxPsSetCbuf(ctx: *ComObj, slot: u32, buf: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, u32, u32, *const ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[16]));
    const arr = [1]?*ComObj{buf};
    fn_ptr(ctx, slot, 1, &arr[0]);
}

fn ctxIaSetInputLayout(ctx: *ComObj, layout: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[17]));
    fn_ptr(ctx, layout);
}

fn ctxIaSetVertexBuffer0(ctx: *ComObj, vb: ?*ComObj, stride: u32, offset: u32) void {
    const fn_ptr: *const fn (*ComObj, u32, u32, *const ?*ComObj, *const u32, *const u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[18]));
    const arr = [1]?*ComObj{vb};
    const st = stride;
    const off = offset;
    fn_ptr(ctx, 0, 1, &arr[0], &st, &off);
}

fn ctxIaSetTopology(ctx: *ComObj, topo: u32) void {
    const fn_ptr: *const fn (*ComObj, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[24]));
    fn_ptr(ctx, topo);
}

fn ctxOmSetRenderTarget(ctx: *ComObj, rtv: ?*ComObj, dsv: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, u32, *const ?*ComObj, ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[33]));
    const arr = [1]?*ComObj{rtv};
    fn_ptr(ctx, 1, &arr[0], dsv);
}

fn ctxOmSetBlendState(ctx: *ComObj, bs: ?*ComObj, factor: *const [4]f32, mask: u32) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj, *const [4]f32, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[35]));
    fn_ptr(ctx, bs, factor, mask);
}

fn ctxOmSetDepthStencilState(ctx: *ComObj, dss: ?*ComObj, stencil_ref: u32) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[36]));
    fn_ptr(ctx, dss, stencil_ref);
}

fn ctxRsSetState(ctx: *ComObj, rs: ?*ComObj) void {
    const fn_ptr: *const fn (*ComObj, ?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[43]));
    fn_ptr(ctx, rs);
}

fn ctxRsSetViewport(ctx: *ComObj, vp: *const D3D11_VIEWPORT) void {
    const fn_ptr: *const fn (*ComObj, u32, *const D3D11_VIEWPORT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[44]));
    fn_ptr(ctx, 1, vp);
}

fn ctxRsSetScissor(ctx: *ComObj, rect: *const D3D11_RECT) void {
    const fn_ptr: *const fn (*ComObj, u32, *const D3D11_RECT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[45]));
    fn_ptr(ctx, 1, rect);
}

fn ctxCopySubresourceRegion(ctx: *ComObj, dst: *ComObj, dst_x: u32, dst_y: u32, src: *ComObj, box: *const D3D11_BOX) void {
    const fn_ptr: *const fn (*ComObj, *ComObj, u32, u32, u32, u32, *ComObj, u32, *const D3D11_BOX) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[46]));
    fn_ptr(ctx, dst, 0, dst_x, dst_y, 0, src, 0, box);
}

fn ctxCopyResource(ctx: *ComObj, dst: *ComObj, src: *ComObj) void {
    const fn_ptr: *const fn (*ComObj, *ComObj, *ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[47]));
    fn_ptr(ctx, dst, src);
}

fn ctxUpdateSubresource(ctx: *ComObj, dst: *ComObj, box: ?*const D3D11_BOX, data: *const anyopaque, row_pitch: u32) void {
    const fn_ptr: *const fn (*ComObj, *ComObj, u32, ?*const D3D11_BOX, *const anyopaque, u32, u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[48]));
    fn_ptr(ctx, dst, 0, box, data, row_pitch, 0);
}

fn ctxClearRtv(ctx: *ComObj, rtv: *ComObj, rgba: *const [4]f32) void {
    const fn_ptr: *const fn (*ComObj, *ComObj, *const [4]f32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[50]));
    fn_ptr(ctx, rtv, rgba);
}

fn ctxFlush(ctx: *ComObj) void {
    const fn_ptr: *const fn (*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[111]));
    fn_ptr(ctx);
}

// ---- Context State Guard (Zero-Leak COM Reference Restoration) --------------

pub const D3d11StateGuard = struct {
    prev_rtv: ?*ComObj = null,
    prev_dsv: ?*ComObj = null,
    prev_blend: ?*ComObj = null,
    prev_blend_factor: [4]f32 = .{ 1, 1, 1, 1 },
    prev_sample_mask: u32 = 0xFFFFFFFF,
    prev_dss: ?*ComObj = null,
    prev_stencil_ref: u32 = 0,
    prev_rs: ?*ComObj = null,
    prev_num_vp: u32 = 0,
    prev_vps: [8]D3D11_VIEWPORT = undefined,
    prev_num_sc: u32 = 0,
    prev_scs: [8]D3D11_RECT = undefined,
    prev_layout: ?*ComObj = null,
    prev_topo: u32 = 0,
    prev_vb0: ?*ComObj = null,
    prev_vb0_stride: u32 = 0,
    prev_vb0_offset: u32 = 0,
    prev_vs: ?*ComObj = null,
    prev_ps: ?*ComObj = null,
    prev_vs_cb0: ?*ComObj = null,
    prev_ps_cb0: ?*ComObj = null,
    prev_ps_srvs: [3]?*ComObj = .{ null, null, null },
    prev_ps_samp0: ?*ComObj = null,

    pub fn capture(ctx: *ComObj) D3d11StateGuard {
        var g: D3d11StateGuard = .{};
        const omGetRt: *const fn (*ComObj, u32, *?*ComObj, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[89]));
        omGetRt(ctx, 1, &g.prev_rtv, &g.prev_dsv);

        const omGetBs: *const fn (*ComObj, *?*ComObj, *[4]f32, *u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[91]));
        omGetBs(ctx, &g.prev_blend, &g.prev_blend_factor, &g.prev_sample_mask);

        const omGetDss: *const fn (*ComObj, *?*ComObj, *u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[92]));
        omGetDss(ctx, &g.prev_dss, &g.prev_stencil_ref);

        const rsGetState: *const fn (*ComObj, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[94]));
        rsGetState(ctx, &g.prev_rs);

        g.prev_num_vp = 8;
        const rsGetVp: *const fn (*ComObj, *u32, [*]D3D11_VIEWPORT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[95]));
        rsGetVp(ctx, &g.prev_num_vp, &g.prev_vps);

        g.prev_num_sc = 8;
        const rsGetSc: *const fn (*ComObj, *u32, [*]D3D11_RECT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[96]));
        rsGetSc(ctx, &g.prev_num_sc, &g.prev_scs);

        const iaGetLayout: *const fn (*ComObj, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[79]));
        iaGetLayout(ctx, &g.prev_layout);

        const iaGetTopo: *const fn (*ComObj, *u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[83]));
        iaGetTopo(ctx, &g.prev_topo);

        const iaGetVb: *const fn (*ComObj, u32, u32, *?*ComObj, *u32, *u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[80]));
        iaGetVb(ctx, 0, 1, &g.prev_vb0, &g.prev_vb0_stride, &g.prev_vb0_offset);

        const vsGet: *const fn (*ComObj, *?*ComObj, ?*anyopaque, ?*u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[77]));
        var vs_ci: u32 = 0;
        vsGet(ctx, &g.prev_vs, null, &vs_ci);

        const psGet: *const fn (*ComObj, *?*ComObj, ?*anyopaque, ?*u32) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[75]));
        var ps_ci: u32 = 0;
        psGet(ctx, &g.prev_ps, null, &ps_ci);

        const vsGetCb: *const fn (*ComObj, u32, u32, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[73]));
        vsGetCb(ctx, 0, 1, &g.prev_vs_cb0);

        const psGetCb: *const fn (*ComObj, u32, u32, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[78]));
        psGetCb(ctx, 0, 1, &g.prev_ps_cb0);

        const psGetSrv: *const fn (*ComObj, u32, u32, *[3]?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[74]));
        psGetSrv(ctx, 0, 3, &g.prev_ps_srvs);

        const psGetSamp: *const fn (*ComObj, u32, u32, *?*ComObj) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[76]));
        psGetSamp(ctx, 0, 1, &g.prev_ps_samp0);
        return g;
    }

    pub fn restore(self: D3d11StateGuard, ctx: *ComObj) void {
        const null_srvs = [3]?*ComObj{ null, null, null };
        ctxPsSetSrvs(ctx, 0, &null_srvs);
        ctxOmSetRenderTarget(ctx, self.prev_rtv, self.prev_dsv);
        ctxOmSetBlendState(ctx, self.prev_blend, &self.prev_blend_factor, self.prev_sample_mask);
        ctxOmSetDepthStencilState(ctx, self.prev_dss, self.prev_stencil_ref);
        ctxRsSetState(ctx, self.prev_rs);

        if (self.prev_num_vp > 0) {
            const rsSetVp: *const fn (*ComObj, u32, [*]const D3D11_VIEWPORT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[44]));
            rsSetVp(ctx, @min(self.prev_num_vp, 8), &self.prev_vps);
        }
        if (self.prev_num_sc > 0) {
            const rsSetSc: *const fn (*ComObj, u32, [*]const D3D11_RECT) callconv(win_cc) void = @ptrCast(@alignCast(ctx.vtbl[45]));
            rsSetSc(ctx, @min(self.prev_num_sc, 8), &self.prev_scs);
        }

        ctxIaSetInputLayout(ctx, self.prev_layout);
        if (self.prev_topo != 0) ctxIaSetTopology(ctx, self.prev_topo);
        ctxIaSetVertexBuffer0(ctx, self.prev_vb0, self.prev_vb0_stride, self.prev_vb0_offset);
        ctxVsSetShader(ctx, self.prev_vs);
        ctxPsSetShader(ctx, self.prev_ps);
        ctxVsSetCbuf(ctx, 0, self.prev_vs_cb0);
        ctxPsSetCbuf(ctx, 0, self.prev_ps_cb0);
        ctxPsSetSrvs(ctx, 0, &self.prev_ps_srvs);
        ctxPsSetSampler(ctx, 0, self.prev_ps_samp0);

        comRelease(self.prev_rtv);
        comRelease(self.prev_dsv);
        comRelease(self.prev_blend);
        comRelease(self.prev_dss);
        comRelease(self.prev_rs);
        comRelease(self.prev_layout);
        comRelease(self.prev_vb0);
        comRelease(self.prev_vs);
        comRelease(self.prev_ps);
        comRelease(self.prev_vs_cb0);
        comRelease(self.prev_ps_cb0);
        for (self.prev_ps_srvs) |s| comRelease(s);
        comRelease(self.prev_ps_samp0);
    }
};

// ---- HLSL Shader Model 5.0 Shaders ------------------------------------------

pub const kD3d112dHlsl: []const u8 =
    \\cbuffer DrawCbuf : register(b0) {
    \\  float2 u_target_origin;
    \\  float2 u_target_size;
    \\  float2 u_tex_uv_scale;
    \\  float2 _pad0;
    \\};
    \\
    \\struct ZrGpuPrim {
    \\  int kind;
    \\  int clip_idx;
    \\  float px_scale;
    \\  int flags;
    \\  float4 rect;
    \\  float4 radii;
    \\  float4 color0;
    \\  float4 p0;
    \\  float4 p1;
    \\  float4 aux_rect;
    \\  float4 aux_radii;
    \\};
    \\
    \\struct ZrGpuClip {
    \\  float4 rect;
    \\  float4 radii;
    \\  float4 inv_mat;
    \\  float2 inv_trans;
    \\  float px_scale;
    \\  int parent_idx;
    \\};
    \\
    \\Texture2D<float4> g_tex0 : register(t0);
    \\StructuredBuffer<ZrGpuPrim> g_prims : register(t1);
    \\StructuredBuffer<ZrGpuClip> g_clips : register(t2);
    \\SamplerState g_samp0 : register(s0);
    \\
    \\struct VsIn {
    \\  float2 pos : POSITION0;
    \\  float2 uv : TEXCOORD0;
    \\  float4 color : COLOR0;
    \\  uint prim_idx : BLENDINDICES0;
    \\};
    \\
    \\struct PsIn {
    \\  float4 sv_pos : SV_POSITION;
    \\  float2 uv : TEXCOORD0;
    \\  float4 color : COLOR0;
    \\  nointerpolation uint prim_idx : BLENDINDICES0;
    \\};
    \\
    \\PsIn vs_2d(VsIn v) {
    \\  PsIn o;
    \\  float2 local_px = v.pos - u_target_origin;
    \\  float2 ndc = float2(
    \\    (local_px.x / u_target_size.x) * 2.0 - 1.0,
    \\    1.0 - (local_px.y / u_target_size.y) * 2.0
    \\  );
    \\  o.sv_pos = float4(ndc, 0.0, 1.0);
    \\  o.uv = v.uv;
    \\  o.color = v.color;
    \\  o.prim_idx = v.prim_idx;
    \\  return o;
    \\}
    \\
    \\float zrRRectSdf(float2 p, float4 rect, float4 radii) {
    \\  float2 half_sz = max(rect.zw * 0.5, float2(0.0, 0.0));
    \\  float2 center = rect.xy + half_sz;
    \\  float2 q = p - center;
    \\  float r = (q.y < 0.0)
    \\              ? ((q.x < 0.0) ? radii.x : radii.y)
    \\              : ((q.x >= 0.0) ? radii.z : radii.w);
    \\  r = clamp(r, 0.0, min(half_sz.x, half_sz.y));
    \\  float2 d = abs(q) - half_sz + r;
    \\  return min(max(d.x, d.y), 0.0) + length(max(d, float2(0.0, 0.0))) - r;
    \\}
    \\
    \\float zrErf(float x) {
    \\  float s = (x < 0.0) ? -1.0 : 1.0;
    \\  float a = abs(x);
    \\  float t = 1.0 + (0.278393 + (0.230389 + (0.000972 + 0.078108 * a) * a) * a) * a;
    \\  float t2 = t * t;
    \\  return s * (1.0 - 1.0 / (t2 * t2));
    \\}
    \\
    \\float zrBoxShadowCov(
    \\    float2 lp,
    \\    float px_scale,
    \\    int flags,
    \\    float4 rect,
    \\    float4 radii,
    \\    float sigma,
    \\    float4 aux_rect,
    \\    float4 aux_radii) {
    \\  float sc = max(px_scale, 1e-4);
    \\  float raw = 0.0;
    \\  if (sigma <= 0.1) {
    \\    raw = saturate(0.5 - zrRRectSdf(lp, rect, radii) / sc);
    \\  } else {
    \\    float2 half_sz = max(rect.zw * 0.5, float2(0.0, 0.0));
    \\    float2 q = lp - (rect.xy + half_sz);
    \\    float y_lo = max(-half_sz.y, q.y - 3.0 * sigma);
    \\    float y_hi = min(half_sz.y, q.y + 3.0 * sigma);
    \\    if (y_hi > y_lo) {
    \\      float inv_s2 = 1.0 / (1.41421356 * sigma);
    \\      float min_h = min(half_sz.x, half_sz.y);
    \\      float step_y = (y_hi - y_lo) / 7.0;
    \\      float acc = 0.0;
    \\      [unroll]
    \\      for (int k = 0; k < 7; ++k) {
    \\        float yy = y_lo + ((float)k + 0.5) * step_y;
    \\        float ay = abs(yy);
    \\        float rL = clamp((yy < 0.0) ? radii.x : radii.w, 0.0, min_h);
    \\        float xL = -half_sz.x;
    \\        if (ay > half_sz.y - rL) {
    \\          float dy = ay - (half_sz.y - rL);
    \\          xL = -(half_sz.x - rL + sqrt(max(0.0, rL * rL - dy * dy)));
    \\        }
    \\        float rR = clamp((yy < 0.0) ? radii.y : radii.z, 0.0, min_h);
    \\        float xR = half_sz.x;
    \\        if (ay > half_sz.y - rR) {
    \\          float dy = ay - (half_sz.y - rR);
    \\          xR = (half_sz.x - rR + sqrt(max(0.0, rR * rR - dy * dy)));
    \\        }
    \\        float ix = 0.5 * (zrErf((xR - q.x) * inv_s2) - zrErf((xL - q.x) * inv_s2));
    \\        float zn = (yy - q.y) / sigma;
    \\        acc += ix * exp(-0.5 * zn * zn);
    \\      }
    \\      raw = saturate(acc * step_y / (2.50662827 * sigma));
    \\    }
    \\  }
    \\  if (flags == 0) {
    \\    float cut = saturate(0.5 + zrRRectSdf(lp, aux_rect, aux_radii) / sc);
    \\    return raw * cut;
    \\  } else if (flags == 2) {
    \\    float inner_cov = saturate(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc);
    \\    return max(0.0, raw - inner_cov);
    \\  } else {
    \\    float mask = saturate(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc);
    \\    return (1.0 - raw) * mask;
    \\  }
    \\}
    \\
    \\float zrEvalClips(float2 root_px, int clip_idx) {
    \\  float cov = 1.0;
    \\  int ci = clip_idx;
    \\  [loop]
    \\  for (int i = 0; i < 32 && ci >= 0; ++i) {
    \\    ZrGpuClip c = g_clips[ci];
    \\    float2 lp = float2(
    \\      c.inv_mat.x * root_px.x + c.inv_mat.z * root_px.y + c.inv_trans.x,
    \\      c.inv_mat.y * root_px.x + c.inv_mat.w * root_px.y + c.inv_trans.y
    \\    );
    \\    float d = zrRRectSdf(lp, c.rect, c.radii);
    \\    cov *= saturate(0.5 - d / max(c.px_scale, 1e-4));
    \\    if (cov <= 0.0) return 0.0;
    \\    ci = c.parent_idx;
    \\  }
    \\  return cov;
    \\}
    \\
    \\float zrSrgbToLinear1(float c) {
    \\  float a = abs(c);
    \\  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    \\  return (c < 0.0) ? -lin : lin;
    \\}
    \\
    \\float3 zrDecodeSrgbToBacking(float3 rgb, int mode) {
    \\  if (mode <= 0) return rgb;
    \\  float3 lin = float3(zrSrgbToLinear1(rgb.r), zrSrgbToLinear1(rgb.g), zrSrgbToLinear1(rgb.b));
    \\  if (mode == 2) {
    \\    return float3(
    \\      0.8224621 * lin.r + 0.1775380 * lin.g,
    \\      0.0331941 * lin.r + 0.9668058 * lin.g,
    \\      0.0170827 * lin.r + 0.0723974 * lin.g + 0.9105199 * lin.b
    \\    );
    \\  }
    \\  if (mode == 3) {
    \\    return float3(
    \\      0.6274040 * lin.r + 0.3292820 * lin.g + 0.0433136 * lin.b,
    \\      0.0690970 * lin.r + 0.9195400 * lin.g + 0.0113612 * lin.b,
    \\      0.0163916 * lin.r + 0.0880132 * lin.g + 0.8955950 * lin.b
    \\    );
    \\  }
    \\  return lin;
    \\}
    \\
    \\float4 zrEvalBlendMode(float4 fg, float4 bg, int bmode, float3 min_rgb, float3 max_rgb) {
    \\  float sa = fg.a;
    \\  float da = bg.a;
    \\  float inv_sa = 1.0 - sa;
    \\  float inv_da = 1.0 - da;
    \\  float ua = saturate(sa + da * inv_sa);
    \\  if (bmode == 0) return float4(0.0, 0.0, 0.0, 0.0);
    \\  if (bmode == 1) return fg;
    \\  if (bmode == 2) return float4(clamp(fg.rgb + bg.rgb * inv_sa, min_rgb, max_rgb), ua);
    \\  if (bmode == 3) return bg * inv_sa;
    \\  if (bmode == 4) return float4(clamp(fg.rgb + bg.rgb, min_rgb, max_rgb), min(1.0, sa + da));
    \\  if (bmode == 5) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 6) return float4(clamp(fg.rgb + bg.rgb - fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 7) {
    \\    float3 ov_lo = 2.0 * fg.rgb * bg.rgb;
    \\    float3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
    \\    float3 blend_rgb = float3(
    \\      (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
    \\      (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
    \\      (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
    \\    );
    \\    return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
    \\  }
    \\  if (bmode == 8) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + min(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  if (bmode == 9) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + max(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  if (bmode == 10) return float4(clamp(fg.rgb * da, min_rgb, max_rgb), saturate(sa * da));
    \\  if (bmode == 11) return float4(clamp(fg.rgb * da + bg.rgb * inv_sa, min_rgb, max_rgb), da);
    \\  if (bmode == 12) return float4(clamp(fg.rgb * inv_da + bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 13) return float4(clamp(bg.rgb * sa, min_rgb, max_rgb), saturate(da * sa));
    \\  if (bmode == 14) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa, min_rgb, max_rgb), saturate(sa * inv_da + da * inv_sa));
    \\  if (bmode == 15) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + abs(fg.rgb * da - bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  return bg;
    \\}
    \\
    \\float4 zrApplyColorFilter(
    \\    float4 pm, int flags, float4 r0, float4 r1, float4 r2, float4 r3, float4 aux, int linear_mode) {
    \\  int cf_kind = (flags >> 2) & 3;
    \\  if (cf_kind == 0) return pm;
    \\  float min_v = (linear_mode > 0) ? -65504.0 : 0.0;
    \\  float max_v = (linear_mode > 0) ? 65504.0 : 1.0;
    \\  float3 min_rgb = float3(min_v, min_v, min_v);
    \\  float3 max_rgb = float3(max_v, max_v, max_v);
    \\  if (cf_kind == 1) {
    \\    float a = saturate(pm.a);
    \\    float3 u = (a > 1e-5) ? clamp(pm.rgb / a, min_rgb, max_rgb) : float3(0.0, 0.0, 0.0);
    \\    float4 rgba = float4(u, a);
    \\    float3 out_rgb = clamp(float3(
    \\      dot(r0, rgba) + aux.x,
    \\      dot(r1, rgba) + aux.y,
    \\      dot(r2, rgba) + aux.z
    \\    ), min_rgb, max_rgb);
    \\    float out_a = saturate(dot(r3, rgba) + aux.w);
    \\    return float4(out_rgb * out_a, out_a);
    \\  }
    \\  float4 fg = float4(clamp(aux.rgb, min_rgb, max_rgb), saturate(aux.a));
    \\  float4 bg = float4(clamp(pm.rgb, min_rgb, max_rgb), saturate(pm.a));
    \\  int bmode = (flags >> 8) & 15;
    \\  return zrEvalBlendMode(fg, bg, bmode, min_rgb, max_rgb);
    \\}
    \\
    \\float4 ps_2d(PsIn inp) : SV_TARGET {
    \\  ZrGpuPrim prim = g_prims[inp.prim_idx];
    \\  int linear_mode = (int)(_pad0.y + 0.5);
    \\  float2 root_px = inp.sv_pos.xy + u_target_origin;
    \\  float clip_cov = zrEvalClips(root_px, prim.clip_idx);
    \\  if (clip_cov <= 0.0) return float4(0.0, 0.0, 0.0, 0.0);
    \\
    \\  float sc = max(prim.px_scale, 1e-4);
    \\  float4 out_col = float4(0.0, 0.0, 0.0, 0.0);
    \\  float geom_cov = 0.0;
    \\
    \\  if (prim.kind == 0) {
    \\    if (prim.flags == 1) {
    \\      geom_cov = saturate(inp.color.a);
    \\      out_col = prim.color0 * geom_cov;
    \\    } else {
    \\      geom_cov = 1.0;
    \\      out_col = inp.color;
    \\    }
    \\  } else if (prim.kind == 1) {
    \\    float cov = saturate(0.5 - zrRRectSdf(inp.uv, prim.rect, prim.radii) / sc);
    \\    geom_cov = cov;
    \\    out_col = prim.color0 * cov;
    \\  } else if (prim.kind == 2) {
    \\    float hw = max(prim.p0.x * 0.5, 0.0);
    \\    float d = zrRRectSdf(inp.uv, prim.rect, prim.radii);
    \\    float cov = saturate(0.5 - (abs(d) - hw) / sc);
    \\    geom_cov = cov;
    \\    out_col = prim.color0 * cov;
    \\  } else if (prim.kind == 3) {
    \\    float cov = saturate(0.5 - zrRRectSdf(inp.uv, prim.rect, prim.radii) / sc);
    \\    geom_cov = cov;
    \\    if (cov > 0.0) {
    \\      float2 ab = prim.p0.zw - prim.p0.xy;
    \\      float t = saturate(dot(inp.uv - prim.p0.xy, ab) / max(dot(ab, ab), 1e-6));
    \\      float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\      out_col = g_tex0.SampleLevel(g_samp0, float2(u_coord, prim.p1.y), 0.0) * (prim.p1.x * cov);
    \\    }
    \\  } else if (prim.kind == 4) {
    \\    float cov = saturate(0.5 - zrRRectSdf(inp.uv, prim.rect, prim.radii) / sc);
    \\    if (cov > 0.0) {
    \\      float t = 0.0;
    \\      bool valid = false;
    \\      if (prim.aux_rect.w < 0.5) {
    \\        float rx = max(prim.p0.z, 1e-6);
    \\        float ry = max((prim.p0.w > 0.0) ? prim.p0.w : prim.p0.z, 1e-6);
    \\        t = saturate(length((inp.uv - prim.p0.xy) / float2(rx, ry)));
    \\        valid = true;
    \\      } else {
    \\        float2 cd = prim.p0.xy - prim.aux_rect.xy;
    \\        float r0 = prim.aux_rect.z;
    \\        float dr = prim.p0.z - r0;
    \\        float2 pd = inp.uv - prim.aux_rect.xy;
    \\        float a = dot(cd, cd) - dr * dr;
    \\        float b = dot(pd, cd) + r0 * dr;
    \\        float c = dot(pd, pd) - r0 * r0;
    \\        if (abs(a) < 1e-6) {
    \\          if (abs(b) > 1e-6) {
    \\            float tc = c / (2.0 * b);
    \\            if (r0 + tc * dr >= 0.0) { t = saturate(tc); valid = true; }
    \\          }
    \\        } else {
    \\          float disc = b * b - a * c;
    \\          if (disc >= 0.0) {
    \\            float s = sqrt(disc);
    \\            float t1 = (b + s) / a;
    \\            float t2 = (b - s) / a;
    \\            float tmax = max(t1, t2);
    \\            float tmin = min(t1, t2);
    \\            if (r0 + tmax * dr >= 0.0) { t = saturate(tmax); valid = true; }
    \\            else if (r0 + tmin * dr >= 0.0) { t = saturate(tmin); valid = true; }
    \\          }
    \\        }
    \\      }
    \\      if (valid) {
    \\        geom_cov = cov;
    \\        float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\        out_col = g_tex0.SampleLevel(g_samp0, float2(u_coord, prim.p1.y), 0.0) * (prim.p1.x * cov);
    \\      }
    \\    }
    \\  } else if (prim.kind == 5) {
    \\    float cov = zrBoxShadowCov(inp.uv, prim.px_scale, prim.flags, prim.rect, prim.radii, prim.p0.x, prim.aux_rect, prim.aux_radii);
    \\    geom_cov = cov;
    \\    out_col = prim.color0 * cov;
    \\  } else if (prim.kind == 6) {
    \\    float2 pa = inp.uv - prim.p0.xy;
    \\    float2 ba = prim.p0.zw - prim.p0.xy;
    \\    float denom = dot(ba, ba);
    \\    float h = (denom > 1e-6) ? saturate(dot(pa, ba) / denom) : 0.0;
    \\    float dist = length(pa - ba * h) - prim.p1.x;
    \\    float cov = saturate(0.5 - dist / sc);
    \\    geom_cov = cov;
    \\    out_col = prim.color0 * cov;
    \\  } else if (prim.kind == 7) {
    \\    int base_mode = prim.flags & 3;
    \\    if (base_mode == 2) {
    \\      float cov = saturate(0.5 - zrRRectSdf(inp.uv, prim.rect, prim.radii) / sc);
    \\      geom_cov = cov;
    \\      if (cov > 0.0) {
    \\        float2 half_texel = prim.p0.zw * 0.5;
    \\        float2 norm_uv = clamp((root_px - prim.p0.xy) * prim.p0.zw, half_texel, 1.0 - half_texel);
    \\        out_col = g_tex0.SampleLevel(g_samp0, norm_uv * u_tex_uv_scale, 0.0) * (prim.color0.a * cov);
    \\      }
    \\    } else if (base_mode == 1) {
    \\      geom_cov = 1.0;
    \\      float4 c = g_tex0.SampleLevel(g_samp0, inp.uv * u_tex_uv_scale, 0.0);
    \\      if ((prim.flags & 128) != 0 && linear_mode > 0) {
    \\        float a = saturate(c.a);
    \\        float3 u = (a > 1e-5) ? zrDecodeSrgbToBacking(saturate(c.rgb / a), linear_mode) : float3(0.0, 0.0, 0.0);
    \\        c = float4(u * a, a);
    \\      }
    \\      c = zrApplyColorFilter(c, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);
    \\      out_col = c * prim.color0.a;
    \\    } else {
    \\      geom_cov = 1.0;
    \\      float4 raw = g_tex0.SampleLevel(g_samp0, inp.uv * u_tex_uv_scale, 0.0);
    \\      float4 c;
    \\      if ((prim.flags & 64) != 0) {
    \\        c = raw;
    \\        if ((prim.flags & 128) != 0 && linear_mode > 0) {
    \\          float a = saturate(c.a);
    \\          float3 u = (a > 1e-5) ? max(float3(0.0, 0.0, 0.0), zrDecodeSrgbToBacking(saturate(c.rgb / a), linear_mode)) : float3(0.0, 0.0, 0.0);
    \\          c = float4(u * a, a);
    \\        }
    \\      } else {
    \\        float3 rgb = ((prim.flags & 128) != 0) ? max(float3(0.0, 0.0, 0.0), zrDecodeSrgbToBacking(raw.rgb, linear_mode)) : raw.rgb;
    \\        c = float4(rgb * raw.a, raw.a);
    \\      }
    \\      if ((prim.flags & 16) != 0) {
    \\        if ((prim.flags & 32) != 0) {
    \\          c = float4(c.rgb * inp.color.rgb + max(c.a - c.rgb, float3(0.0, 0.0, 0.0)) * prim.color0.rgb * inp.color.a, c.a * inp.color.a);
    \\        } else {
    \\          c = c * inp.color;
    \\        }
    \\      }
    \\      c = zrApplyColorFilter(c, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);
    \\      out_col = c * prim.color0.a;
    \\    }
    \\  } else if (prim.kind == 8) {
    \\    float4 s = g_tex0.SampleLevel(g_samp0, inp.uv, 0.0);
    \\    if ((prim.flags & 1) != 0) {
    \\      geom_cov = s.a;
    \\      float4 s_col = s;
    \\      if ((prim.flags & 128) != 0 && linear_mode > 0) {
    \\        float a = saturate(s.a);
    \\        float3 u = (a > 1e-5) ? zrDecodeSrgbToBacking(saturate(s.rgb / a), linear_mode) : float3(0.0, 0.0, 0.0);
    \\        s_col = float4(u * a, a);
    \\      }
    \\      float4 c = zrApplyColorFilter(s_col, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);
    \\      out_col = c * inp.color.a;
    \\    } else {
    \\      float alpha = ((prim.flags & 2) != 0) ? s.a : s.r;
    \\      geom_cov = alpha;
    \\      out_col = inp.color * alpha;
    \\    }
    \\  } else if (prim.kind == 9) {
    \\    float cov = saturate(0.5 - zrRRectSdf(inp.uv, prim.rect, prim.radii) / sc);
    \\    geom_cov = cov;
    \\    if (cov > 0.0) {
    \\      float2 rel = inp.uv - prim.p0.xy;
    \\      float turn = (abs(rel.x) + abs(rel.y) > 1e-6) ? (atan2(rel.y, rel.x) * 0.159154943) : 0.0;
    \\      if (turn < 0.0) turn += 1.0;
    \\      float t = saturate((turn - prim.p0.z) * prim.p0.w);
    \\      float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\      out_col = g_tex0.SampleLevel(g_samp0, float2(u_coord, prim.p1.y), 0.0) * (prim.p1.x * cov);
    \\    }
    \\  }
    \\
    \\  int mask_mode = (int)(_pad0.x + 0.5);
    \\  if (mask_mode == 1) return float4(0.0, 0.0, 0.0, geom_cov * clip_cov);
    \\  if (mask_mode == 2) return float4(0.0, 0.0, 0.0, max(0.0, (geom_cov - out_col.a) * clip_cov));
    \\  if (mask_mode == 3) return float4(out_col.rgb * clip_cov, max(0.0, (geom_cov - out_col.a) * clip_cov));
    \\  return out_col * clip_cov;
    \\}
;

pub const kD3d11BlurHlsl: []const u8 =
    \\cbuffer BlurCbuf : register(b0) {
    \\  float2 u_dst_size;
    \\  float2 u_target_tex_size;
    \\  float2 u_inv_src_size;
    \\  float2 u_src_offset;
    \\  float2 u_src_min;
    \\  float2 u_src_max;
    \\  float2 u_dir;
    \\  int u_tap_count;
    \\  float u_pad0;
    \\  float4 u_taps[25];
    \\};
    \\
    \\Texture2D<float4> g_src : register(t0);
    \\SamplerState g_samp : register(s0);
    \\
    \\float4 vs_blur(uint vid : SV_VertexID) : SV_POSITION {
    \\  static const float2 corners[6] = {
    \\    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
    \\    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)
    \\  };
    \\  float2 dst_px = corners[vid] * u_dst_size;
    \\  float2 ndc = float2(
    \\    (dst_px.x / u_target_tex_size.x) * 2.0 - 1.0,
    \\    1.0 - (dst_px.y / u_target_tex_size.y) * 2.0
    \\  );
    \\  return float4(ndc, 0.0, 1.0);
    \\}
    \\
    \\float4 ps_blur(float4 sv_pos : SV_POSITION) : SV_TARGET {
    \\  float2 base_px = u_src_offset + sv_pos.xy;
    \\  if (u_tap_count <= 1) {
    \\    return g_src.SampleLevel(g_samp, clamp(base_px, u_src_min, u_src_max) * u_inv_src_size, 0.0);
    \\  }
    \\  float4 acc = g_src.SampleLevel(g_samp, clamp(base_px, u_src_min, u_src_max) * u_inv_src_size, 0.0) * u_taps[0].y;
    \\  int n = min(u_tap_count, 25);
    \\  [loop]
    \\  for (int i = 1; i < n; ++i) {
    \\    float2 off = u_dir * u_taps[i].x;
    \\    float w = u_taps[i].y;
    \\    acc += (g_src.SampleLevel(g_samp, clamp(base_px + off, u_src_min, u_src_max) * u_inv_src_size, 0.0) +
    \\            g_src.SampleLevel(g_samp, clamp(base_px - off, u_src_min, u_src_max) * u_inv_src_size, 0.0)) * w;
    \\  }
    \\  return acc;
    \\}
;

pub const kD3d11BlendHlsl: []const u8 =
    \\cbuffer BlendCbuf : register(b0) {
    \\  float4 dst_rect;
    \\  float2 inv_parent_size;
    \\  float2 inv_src_size;
    \\  float2 inv_dst_size;
    \\  int mode;
    \\  int linear_mode;
    \\};
    \\
    \\Texture2D<float4> g_src : register(t0);
    \\Texture2D<float4> g_dst : register(t1);
    \\SamplerState g_samp : register(s0);
    \\
    \\struct VsBlendOut {
    \\  float4 sv_pos : SV_POSITION;
    \\  float2 local_px : TEXCOORD0;
    \\};
    \\
    \\VsBlendOut vs_blend(uint vid : SV_VertexID) {
    \\  static const float2 corners[6] = {
    \\    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
    \\    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)
    \\  };
    \\  float2 local_px = corners[vid] * dst_rect.zw;
    \\  float2 parent_px = dst_rect.xy + local_px;
    \\  float2 ndc = float2(
    \\    (parent_px.x * inv_parent_size.x) * 2.0 - 1.0,
    \\    1.0 - (parent_px.y * inv_parent_size.y) * 2.0
    \\  );
    \\  VsBlendOut o;
    \\  o.sv_pos = float4(ndc, 0.0, 1.0);
    \\  o.local_px = local_px;
    \\  return o;
    \\}
    \\
    \\float4 ps_blend(VsBlendOut inp) : SV_TARGET {
    \\  float4 src = g_src.SampleLevel(g_samp, inp.local_px * inv_src_size, 0.0);
    \\  float4 dst = g_dst.SampleLevel(g_samp, inp.local_px * inv_dst_size, 0.0);
    \\  float min_v = (linear_mode > 0) ? -65504.0 : 0.0;
    \\  float max_v = (linear_mode > 0) ? 65504.0 : 1.0;
    \\  float3 min_rgb = float3(min_v, min_v, min_v);
    \\  float3 max_rgb = float3(max_v, max_v, max_v);
    \\  float4 fg = float4(clamp(src.rgb, min_rgb, max_rgb), saturate(src.a));
    \\  float4 bg = float4(clamp(dst.rgb, min_rgb, max_rgb), saturate(dst.a));
    \\  float sa = fg.a;
    \\  float da = bg.a;
    \\  float inv_sa = 1.0 - sa;
    \\  float inv_da = 1.0 - da;
    \\  float ua = saturate(sa + da * inv_sa);
    \\  float3 blend_rgb;
    \\  if (mode == 0) {
    \\    float3 ov_lo = 2.0 * fg.rgb * bg.rgb;
    \\    float3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
    \\    blend_rgb = float3(
    \\      (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
    \\      (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
    \\      (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
    \\    );
    \\  } else if (mode == 1) {
    \\    blend_rgb = min(fg.rgb * da, bg.rgb * sa);
    \\  } else if (mode == 2) {
    \\    blend_rgb = max(fg.rgb * da, bg.rgb * sa);
    \\  } else {
    \\    blend_rgb = abs(fg.rgb * da - bg.rgb * sa);
    \\  }
    \\  return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
    \\}
;

pub const kD3d11VideoHlsl: []const u8 =
    \\cbuffer VideoCbuf : register(b0) {
    \\  float2 u_viewport;
    \\  int u_mode;
    \\  int u_color_matrix;
    \\  float4 u_dst_rect;
    \\  float4 u_clip_rect;
    \\  float4 u_radii;
    \\  int u_full_range;
    \\  int u_rotation;
    \\  int u_mirror_x;
    \\  int u_backing_linear;
    \\  int u_src_primaries;
    \\  int u_src_transfer;
    \\  int u_dst_primaries;
    \\  int u_dst_transfer;
    \\  float u_sdr_white_nits;
    \\  float u_max_headroom;
    \\  float u_p010_scale;
    \\  int u_alpha_layout;
    \\  float4 u_rgb_rect;
    \\  float4 u_alpha_rect;
    \\};
    \\
    \\Texture2D<float4> g_tex0 : register(t0);
    \\Texture2D<float2> g_tex1 : register(t1);
    \\SamplerState g_samp : register(s0);
    \\
    \\struct VidPsIn {
    \\  float4 sv_pos : SV_POSITION;
    \\  float2 uv : TEXCOORD0;
    \\};
    \\
    \\VidPsIn vs_vid(uint vid : SV_VertexID) {
    \\  static const float2 corners[6] = {
    \\    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
    \\    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)
    \\  };
    \\  float2 c = corners[vid];
    \\  float2 px = u_dst_rect.xy + c * u_dst_rect.zw;
    \\  float2 ndc = float2(
    \\    (px.x / u_viewport.x) * 2.0 - 1.0,
    \\    1.0 - (px.y / u_viewport.y) * 2.0
    \\  );
    \\  VidPsIn o;
    \\  o.sv_pos = float4(ndc, 0.0, 1.0);
    \\  o.uv = c;
    \\  return o;
    \\}
    \\
    \\float zrVidSrgbToLinear1(float c) {
    \\  float a = abs(c);
    \\  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    \\  return (c < 0.0) ? -lin : lin;
    \\}
    \\float zrVidLinearToSrgb1(float l) {
    \\  float a = abs(l);
    \\  float enc = (a <= 0.0031308) ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055);
    \\  return (l < 0.0) ? -enc : enc;
    \\}
    \\float zrVidPqToLinear1(float e, float white_nits) {
    \\  float v = saturate(e);
    \\  if (v <= 0.0) return 0.0;
    \\  float vp = pow(v, 1.0 / 78.84375);
    \\  float num = max(vp - 0.8359375, 0.0);
    \\  float den = max(18.8515625 - 18.6875 * vp, 1e-6);
    \\  float l_norm = pow(num / den, 1.0 / 0.1593017578125);
    \\  return (l_norm * 10000.0) / max(white_nits, 80.0);
    \\}
    \\float zrVidLinearToPq1(float l, float white_nits) {
    \\  if (l <= 0.0) return 0.0;
    \\  float y = saturate((l * max(white_nits, 80.0)) / 10000.0);
    \\  float ym = pow(y, 0.1593017578125);
    \\  return pow((0.8359375 + 18.8515625 * ym) / (1.0 + 18.6875 * ym), 78.84375);
    \\}
    \\float zrVidHlgInvOetf1(float e) {
    \\  float v = saturate(e);
    \\  return (v <= 0.5) ? ((v * v) / 3.0) : ((exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0);
    \\}
    \\float zrVidHlgOetf1(float s) {
    \\  float v = saturate(s);
    \\  return (v <= (1.0 / 12.0)) ? sqrt(3.0 * v) : (0.17883277 * log(12.0 * v - 0.28466892) + 0.55991073);
    \\}
    \\float3 zrVidDecodeTransfer(float3 v, int xfer, float white_nits) {
    \\  if (xfer == 1) return v;
    \\  if (xfer == 2) return float3(zrVidPqToLinear1(v.r, white_nits), zrVidPqToLinear1(v.g, white_nits), zrVidPqToLinear1(v.b, white_nits));
    \\  if (xfer == 3) {
    \\    float3 s = float3(zrVidHlgInvOetf1(v.r), zrVidHlgInvOetf1(v.g), zrVidHlgInvOetf1(v.b));
    \\    float ys = max(0.2627 * s.r + 0.6780 * s.g + 0.0593 * s.b, 1e-6);
    \\    return s * (pow(ys, 0.2) * (1000.0 / max(white_nits, 80.0)));
    \\  }
    \\  return float3(zrVidSrgbToLinear1(v.r), zrVidSrgbToLinear1(v.g), zrVidSrgbToLinear1(v.b));
    \\}
    \\float3 zrVidEncodeTransfer(float3 lin, int xfer, float white_nits) {
    \\  if (xfer == 1) return lin;
    \\  if (xfer == 2) return float3(zrVidLinearToPq1(lin.r, white_nits), zrVidLinearToPq1(lin.g, white_nits), zrVidLinearToPq1(lin.b, white_nits));
    \\  if (xfer == 3) {
    \\    float scale = max(white_nits, 80.0) / 1000.0;
    \\    float3 d = max(lin * scale, float3(0.0, 0.0, 0.0));
    \\    float yd = 0.2627 * d.r + 0.6780 * d.g + 0.0593 * d.b;
    \\    if (yd <= 1e-7) return float3(0.0, 0.0, 0.0);
    \\    float inv_ootf = pow(yd, -0.2 / 1.2);
    \\    return float3(zrVidHlgOetf1(d.r * inv_ootf), zrVidHlgOetf1(d.g * inv_ootf), zrVidHlgOetf1(d.b * inv_ootf));
    \\  }
    \\  return float3(zrVidLinearToSrgb1(lin.r), zrVidLinearToSrgb1(lin.g), zrVidLinearToSrgb1(lin.b));
    \\}
    \\float3 zrVidToneMapHdrToSdr(float3 rgb) {
    \\  float3 c = max(rgb, float3(0.0, 0.0, 0.0));
    \\  float m = max(c.r, max(c.g, c.b));
    \\  if (m <= 0.75) return c;
    \\  float mapped = 0.75 + 0.25 * ((m - 0.75) / (m - 0.5));
    \\  return c * (mapped / m);
    \\}
    \\float3 zrVidConvertGamut(float3 c, int src_p, int dst_p) {
    \\  int s = (src_p == 1) ? 0 : src_p;
    \\  int d = (dst_p == 1) ? 0 : dst_p;
    \\  if (s == d) return c;
    \\  float3 b = c;
    \\  if (s == 2) {
    \\    b = float3(
    \\      1.2249401 * c.r - 0.2249402 * c.g,
    \\     -0.0420569 * c.r + 1.0420571 * c.g,
    \\     -0.0196376 * c.r - 0.0786361 * c.g + 1.0982735 * c.b
    \\    );
    \\  } else if (s == 3) {
    \\    b = float3(
    \\      1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b,
    \\     -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b,
    \\     -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b
    \\    );
    \\  }
    \\  if (d == 2) {
    \\    return float3(
    \\      0.8224621 * b.r + 0.1775380 * b.g,
    \\      0.0331941 * b.r + 0.9668058 * b.g,
    \\      0.0170827 * b.r + 0.0723974 * b.g + 0.9105199 * b.b
    \\    );
    \\  }
    \\  if (d == 3) {
    \\    return float3(
    \\      0.6274040 * b.r + 0.3292820 * b.g + 0.0433136 * b.b,
    \\      0.0690970 * b.r + 0.9195400 * b.g + 0.0113612 * b.b,
    \\      0.0163916 * b.r + 0.0880132 * b.g + 0.8955950 * b.b
    \\    );
    \\  }
    \\  return b;
    \\}
    \\float3 zrVidMapColor(float3 rgb_enc, int src_p, int src_t, int dst_p, int dst_t, float white_nits, float headroom) {
    \\  if (src_p <= 1 && dst_p <= 1 && src_t == 0 && dst_t == 0 && headroom <= 1.001 &&
    \\      rgb_enc.r >= 0.0 && rgb_enc.r <= 1.0 &&
    \\      rgb_enc.g >= 0.0 && rgb_enc.g <= 1.0 &&
    \\      rgb_enc.b >= 0.0 && rgb_enc.b <= 1.0) {
    \\    return rgb_enc;
    \\  }
    \\  float3 in_c = (src_t == 2 || src_t == 3) ? saturate(rgb_enc) : rgb_enc;
    \\  float3 lin = zrVidDecodeTransfer(in_c, src_t, white_nits);
    \\  float3 dst_lin = zrVidConvertGamut(lin, src_p, dst_p);
    \\  if (headroom <= 1.001 && (src_t == 2 || src_t == 3 || (src_t == 1 && max(dst_lin.r, max(dst_lin.g, dst_lin.b)) > 1.01))) {
    \\    dst_lin = zrVidToneMapHdrToSdr(dst_lin);
    \\  }
    \\  float hmax = max(headroom, 1.0);
    \\  dst_lin = clamp(dst_lin, float3(0.0, 0.0, 0.0), float3(hmax, hmax, hmax));
    \\  if (dst_t == 1) return dst_lin;
    \\  return saturate(zrVidEncodeTransfer(dst_lin, dst_t, white_nits));
    \\}
    \\
    \\float vidRRectCov(float2 p, float4 rect, float4 radii) {
    \\  float2 half_sz = max(rect.zw * 0.5, float2(0.0, 0.0));
    \\  float2 q = p - (rect.xy + half_sz);
    \\  float r = (q.y < 0.0)
    \\              ? ((q.x < 0.0) ? radii.x : radii.y)
    \\              : ((q.x >= 0.0) ? radii.z : radii.w);
    \\  r = clamp(r, 0.0, min(half_sz.x, half_sz.y));
    \\  float2 d = abs(q) - half_sz + r;
    \\  float sdf = min(max(d.x, d.y), 0.0) + length(max(d, float2(0.0, 0.0))) - r;
    \\  return saturate(0.5 - sdf);
    \\}
    \\
    \\float4 ps_vid(VidPsIn inp) : SV_TARGET {
    \\  if (u_mode == 2) {
    \\    float4 c = g_tex0.SampleLevel(g_samp, inp.uv, 0.0);
    \\    if (u_backing_linear != 0 && u_dst_transfer != 1) {
    \\      float a = saturate(c.a);
    \\      if (a <= 1e-5) return float4(0.0, 0.0, 0.0, 0.0);
    \\      float3 s_lin = max(float3(0.0, 0.0, 0.0), c.rgb / a);
    \\      float3 enc = saturate(zrVidEncodeTransfer(s_lin, u_dst_transfer, u_sdr_white_nits));
    \\      return float4(enc * a, a);
    \\    }
    \\    return c;
    \\  }
    \\  float cov = vidRRectCov(inp.sv_pos.xy, u_clip_rect, u_radii);
    \\  if (cov <= 0.0) return float4(0.0, 0.0, 0.0, 0.0);
    \\
    \\  float2 uv = inp.uv;
    \\  if (u_mirror_x != 0) uv.x = 1.0 - uv.x;
    \\  if (u_rotation == 1) uv = float2(uv.y, 1.0 - uv.x);
    \\  else if (u_rotation == 2) uv = float2(1.0 - uv.x, 1.0 - uv.y);
    \\  else if (u_rotation == 3) uv = float2(1.0 - uv.y, uv.x);
    \\
    \\  bool is_split = (u_alpha_layout >= 1 && u_alpha_layout <= 4);
    \\  uint tw = 1, th = 1;
    \\  g_tex0.GetDimensions(tw, th);
    \\  float2 tsz = float2(max((uint)1, tw), max((uint)1, th));
    \\  float2 uv_rgb = uv;
    \\  float2 uv_chroma = uv;
    \\  float2 uv_a = uv;
    \\  if (is_split) {
    \\    float2 h0 = min(float2(0.5, 0.5) / tsz, u_rgb_rect.zw * 0.5);
    \\    float2 hc = min(float2(1.0, 1.0) / tsz, u_rgb_rect.zw * 0.5);
    \\    float2 ha = min(float2(0.5, 0.5) / tsz, u_alpha_rect.zw * 0.5);
    \\    uv_rgb = clamp(u_rgb_rect.xy + uv * u_rgb_rect.zw, u_rgb_rect.xy + h0, u_rgb_rect.xy + u_rgb_rect.zw - h0);
    \\    uv_chroma = clamp(u_rgb_rect.xy + uv * u_rgb_rect.zw, u_rgb_rect.xy + hc, u_rgb_rect.xy + u_rgb_rect.zw - hc);
    \\    uv_a = clamp(u_alpha_rect.xy + uv * u_alpha_rect.zw, u_alpha_rect.xy + ha, u_alpha_rect.xy + u_alpha_rect.zw - ha);
    \\  }
    \\  if (u_mode == 1) {
    \\    float4 c = g_tex0.SampleLevel(g_samp, uv_rgb, 0.0);
    \\    if (u_alpha_layout == 5) {
    \\      float a_in = saturate(c.a);
    \\      if (u_src_primaries <= 1 && u_dst_primaries <= 1 && u_src_transfer == 0 && u_dst_transfer == 0 && u_max_headroom <= 1.001) {
    \\        return float4(c.rgb * cov, a_in * cov);
    \\      }
    \\      float3 straight = (a_in > 1e-5) ? (c.rgb / a_in) : float3(0.0, 0.0, 0.0);
    \\      float3 mapped_pm = zrVidMapColor(straight, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\      float a_pm = a_in * cov;
    \\      return float4(mapped_pm * a_pm, a_pm);
    \\    }
    \\    float3 mapped = zrVidMapColor(c.rgb, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\    float a_src = is_split ? g_tex0.SampleLevel(g_samp, uv_a, 0.0).r : c.a;
    \\    float a = saturate(a_src) * cov;
    \\    return float4(mapped * a, a);
    \\  }
    \\
    \\  float y_val = 0.0;
    \\  float cb = 0.0;
    \\  float cr = 0.0;
    \\  float alpha_sample = 1.0;
    \\  if (u_mode == 3) {
    \\    float y10 = g_tex0.SampleLevel(g_samp, uv_rgb, 0.0).r * u_p010_scale;
    \\    float2 uv10 = g_tex1.SampleLevel(g_samp, uv_chroma, 0.0) * u_p010_scale;
    \\    y_val = (u_full_range != 0) ? (y10 / 1023.0) : ((y10 - 64.0) / 876.0);
    \\    cb = (u_full_range != 0) ? ((uv10.x - 512.0) / 1023.0) : ((uv10.x - 512.0) / 896.0);
    \\    cr = (u_full_range != 0) ? ((uv10.y - 512.0) / 1023.0) : ((uv10.y - 512.0) / 896.0);
    \\    if (is_split) {
    \\      float a10 = g_tex0.SampleLevel(g_samp, uv_a, 0.0).r * u_p010_scale;
    \\      alpha_sample = saturate((u_full_range != 0) ? (a10 / 1023.0) : ((a10 - 64.0) / 876.0));
    \\    }
    \\  } else {
    \\    float y_raw = g_tex0.SampleLevel(g_samp, uv_rgb, 0.0).r;
    \\    float2 uv_raw = g_tex1.SampleLevel(g_samp, uv_chroma, 0.0);
    \\    y_val = (u_full_range != 0) ? y_raw : ((y_raw - (16.0 / 255.0)) * (255.0 / 219.0));
    \\    cb = (u_full_range != 0) ? (uv_raw.x - (128.0 / 255.0)) : ((uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0));
    \\    cr = (u_full_range != 0) ? (uv_raw.y - (128.0 / 255.0)) : ((uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0));
    \\    if (is_split) {
    \\      float a_raw = g_tex0.SampleLevel(g_samp, uv_a, 0.0).r;
    \\      alpha_sample = saturate((u_full_range != 0) ? a_raw : ((a_raw - (16.0 / 255.0)) * (255.0 / 219.0)));
    \\    }
    \\  }
    \\  float3 rgb;
    \\  if (u_color_matrix == 1) {
    \\    rgb = float3(
    \\      y_val + 1.402 * cr,
    \\      y_val - 0.344136 * cb - 0.714136 * cr,
    \\      y_val + 1.772 * cb
    \\    );
    \\  } else if (u_color_matrix == 2) {
    \\    rgb = float3(
    \\      y_val + 1.4746 * cr,
    \\      y_val - 0.164553 * cb - 0.571353 * cr,
    \\      y_val + 1.8814 * cb
    \\    );
    \\  } else {
    \\    rgb = float3(
    \\      y_val + 1.5748 * cr,
    \\      y_val - 0.187324 * cb - 0.468124 * cr,
    \\      y_val + 1.8556 * cb
    \\    );
    \\  }
    \\  rgb = saturate(rgb);
    \\  float3 mapped_yuv = zrVidMapColor(rgb, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\  float final_a = alpha_sample * cov;
    \\  return float4(mapped_yuv * final_a, final_a);
    \\}
;

const DrawCbuf = extern struct {
    target_origin: [2]f32,
    target_size: [2]f32,
    tex_uv_scale: [2]f32,
    _pad0: [2]f32 = .{ 0, 0 },
};

const BlurCbuf = extern struct {
    dst_size: [2]f32,
    target_tex_size: [2]f32,
    inv_src_size: [2]f32,
    src_offset: [2]f32,
    src_min: [2]f32,
    src_max: [2]f32,
    dir: [2]f32,
    tap_count: i32 = 1,
    _pad0: f32 = 0.0,
    taps: [25][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 }),

    fn fillKernel(self: *BlurCbuf, sigma: f32, radius: i32) void {
        if (radius <= 0 or sigma <= 0.1) {
            self.tap_count = 1;
            self.taps[0] = .{ 0.0, 1.0, 0.0, 0.0 };
            return;
        }
        const r: usize = @intCast(@min(radius, 48));
        var raw_w: [49]f32 = undefined;
        raw_w[0] = 1.0;
        const inv_2s2 = 0.5 / (sigma * sigma);
        var w_sum: f32 = 1.0;
        for (1..r + 1) |i| {
            const fi: f32 = @floatFromInt(i);
            const w = @exp(-(fi * fi) * inv_2s2);
            raw_w[i] = w;
            w_sum += 2.0 * w;
        }
        const inv_sum = 1.0 / w_sum;
        self.taps[0] = .{ 0.0, raw_w[0] * inv_sum, 0.0, 0.0 };
        var count: usize = 1;
        var i: usize = 1;
        while (i <= r and count < 25) : (i += 2) {
            const wa = raw_w[i];
            if (i + 1 <= r) {
                const wb = raw_w[i + 1];
                const wt = wa + wb;
                const off = if (wt > 0.0)
                    (@as(f32, @floatFromInt(i)) * wa + @as(f32, @floatFromInt(i + 1)) * wb) / wt
                else
                    @as(f32, @floatFromInt(i));
                self.taps[count] = .{ off, wt * inv_sum, 0.0, 0.0 };
            } else {
                self.taps[count] = .{ @floatFromInt(i), wa * inv_sum, 0.0, 0.0 };
            }
            count += 1;
        }
        self.tap_count = @intCast(count);
    }
};

const BlendCbuf = extern struct {
    dst_rect: [4]f32,
    inv_parent_size: [2]f32,
    inv_src_size: [2]f32,
    inv_dst_size: [2]f32,
    mode: i32,
    linear_mode: i32,
};

const VideoCbuf = extern struct {
    viewport: [2]f32,
    mode: i32,
    color_matrix: i32,
    dst_rect: [4]f32,
    clip_rect: [4]f32,
    radii: [4]f32,
    full_range: i32,
    rotation: i32,
    mirror_x: i32,
    backing_linear: i32 = 0,
    src_primaries: i32 = 0,
    src_transfer: i32 = 0,
    dst_primaries: i32 = 0,
    dst_transfer: i32 = 0,
    sdr_white_nits: f32 = 203.0,
    max_headroom: f32 = 1.0,
    p010_scale: f32 = 1.0,
    alpha_layout: i32 = 0,
    rgb_rect: [4]f32 = .{ 0, 0, 1, 1 },
    alpha_rect: [4]f32 = .{ 0, 0, 1, 1 },
};

comptime {
    std.debug.assert(@sizeOf(DrawCbuf) == 32);
    std.debug.assert(@sizeOf(BlurCbuf) == 464);
    std.debug.assert(@sizeOf(BlendCbuf) == 48);
    std.debug.assert(@sizeOf(VideoCbuf) == 144);
}

// ---- Render-Target Surface, Per-Window Backing & Offscreen Readback ---------

pub const RenderTex = struct {
    tex: ?*ComObj = null,
    rtv: ?*ComObj = null,
    srv: ?*ComObj = null,
    w: i32 = 0,
    h: i32 = 0,
    fmt: u32 = DXGI_FORMAT_R8G8B8A8_UNORM,

    pub fn destroy(self: *RenderTex) void {
        comRelease(self.srv);
        comRelease(self.rtv);
        comRelease(self.tex);
        self.* = .{};
    }

    pub fn ensureExact(self: *RenderTex, dev: *ComObj, w: i32, h: i32) bool {
        return self.ensureExactFormat(dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    pub fn ensureExactFormat(self: *RenderTex, dev: *ComObj, w: i32, h: i32, fmt: u32) bool {
        if (w <= 0 or h <= 0) return false;
        if (self.tex != null and self.rtv != null and self.srv != null and self.w == w and self.h == h and self.fmt == fmt) return true;
        self.destroy();
        return self.alloc(dev, w, h, fmt);
    }

    pub fn ensureGrowOnly(self: *RenderTex, dev: *ComObj, min_w: i32, min_h: i32) bool {
        return self.ensureGrowOnlyFormat(dev, min_w, min_h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    pub fn ensureGrowOnlyFormat(self: *RenderTex, dev: *ComObj, min_w: i32, min_h: i32, fmt: u32) bool {
        if (min_w <= 0 or min_h <= 0) return false;
        const want_w: i32 = @intCast(std.mem.alignForward(u32, @intCast(min_w), 64));
        const want_h: i32 = @intCast(std.mem.alignForward(u32, @intCast(min_h), 64));
        if (self.tex != null and self.rtv != null and self.srv != null and self.fmt == fmt and self.w >= want_w and self.h >= want_h) {
            return true;
        }
        const prev_w: i32 = if (self.fmt == fmt) self.w else 0;
        const prev_h: i32 = if (self.fmt == fmt) self.h else 0;
        const nw = @max(prev_w, want_w);
        const nh = @max(prev_h, want_h);
        self.destroy();
        return self.alloc(dev, nw, nh, fmt);
    }

    fn noteFrameUsage(self: *RenderTex, used_w: i32, used_h: i32) void {
        if (self.tex == null) return;
        if (used_w <= 0 or used_h <= 0 or @as(i64, self.w) * @as(i64, self.h) > WARM_RT_MAX_PIXELS) {
            self.destroy();
        }
    }

    fn alloc(self: *RenderTex, dev: *ComObj, w: i32, h: i32, fmt: u32) bool {
        const desc = D3D11_TEXTURE2D_DESC{
            .Width = @intCast(w),
            .Height = @intCast(h),
            .Format = fmt,
            .BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
        };
        const tex = devCreateTexture2D(dev, &desc, null) orelse return false;
        const rtv = devCreateRtv(dev, tex) orelse {
            comRelease(tex);
            return false;
        };
        const srv = devCreateSrv(dev, tex, null) orelse {
            comRelease(rtv);
            comRelease(tex);
            return false;
        };
        self.* = .{ .tex = tex, .rtv = rtv, .srv = srv, .w = w, .h = h, .fmt = fmt };
        return true;
    }
};

pub const NativeD3d11Backing = struct {
    backing: RenderTex = .{},
    tile: RenderTex = .{},
    valid: bool = false,
    window_swapchain: ?DxgiWindowSwapchain = null,

    pub fn isValidFor(self: *const NativeD3d11Backing, w: i32, h: i32) bool {
        return self.isValidForFormat(w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    pub fn isValidForFormat(self: *const NativeD3d11Backing, w: i32, h: i32, fmt: u32) bool {
        return self.valid and self.backing.tex != null and self.backing.w == w and self.backing.h == h and self.backing.fmt == fmt;
    }

    pub fn matchesWindowTarget(self: *const NativeD3d11Backing, target: scheduler.Win32HwndTarget) bool {
        const sc = self.window_swapchain orelse return false;
        return sc.swapchain != null and sc.hwnd == target.hwnd and sc.transparent == target.transparent;
    }

    pub fn destroyWindowSwapchain(self: *NativeD3d11Backing) void {
        if (self.window_swapchain) |*sc| {
            sc.deinit();
            self.window_swapchain = null;
        }
    }

    pub fn destroyAll(self: *NativeD3d11Backing) void {
        self.destroyWindowSwapchain();
        self.backing.destroy();
        self.tile.destroy();
        self.valid = false;
    }
};

/// Offscreen Direct3D 11 render target (`RGBA8` / `RGB10A2` / `RGBA16F`) paired with a
/// `D3D11_USAGE_STAGING` CPU-readback surface for headless Windows CI & WARP pixel verification.
pub const D3d11OffscreenTarget = struct {
    dev: *ComObj,
    ctx: *ComObj,
    rt: RenderTex = .{},
    staging: ?*ComObj = null,
    width: u32,
    height: u32,
    format: u32 = DXGI_FORMAT_R8G8B8A8_UNORM,

    pub fn init(raw_device: *anyopaque, width: u32, height: u32) !D3d11OffscreenTarget {
        return initWithFormat(raw_device, width, height, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    pub fn initWithFormat(raw_device: *anyopaque, width: u32, height: u32, dxgi_format: u32) !D3d11OffscreenTarget {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const dev: *ComObj = @ptrCast(@alignCast(raw_device));
        const ctx = devGetImmediateContext(dev) orelse return error.D3d11OffscreenAllocFailed;
        errdefer comRelease(ctx);

        var rt: RenderTex = .{};
        if (!rt.ensureExactFormat(dev, @intCast(width), @intCast(height), dxgi_format)) return error.D3d11OffscreenAllocFailed;
        errdefer rt.destroy();

        const st_desc = D3D11_TEXTURE2D_DESC{
            .Width = width,
            .Height = height,
            .Format = dxgi_format,
            .Usage = D3D11_USAGE_STAGING,
            .BindFlags = 0,
            .CPUAccessFlags = D3D11_CPU_ACCESS_READ,
        };
        const staging = devCreateTexture2D(dev, &st_desc, null) orelse return error.D3d11OffscreenAllocFailed;
        comAddRef(dev);

        return .{
            .dev = dev,
            .ctx = ctx,
            .rt = rt,
            .staging = staging,
            .width = width,
            .height = height,
            .format = dxgi_format,
        };
    }

    pub fn deinit(self: *D3d11OffscreenTarget) void {
        self.rt.destroy();
        comRelease(self.staging);
        self.staging = null;
        comRelease(self.ctx);
        comRelease(self.dev);
    }

    pub fn presentTarget(self: *D3d11OffscreenTarget) scheduler.PresentTarget {
        return .{ .d3d11_offscreen = @ptrCast(self) };
    }

    pub fn bytesPerPixel(self: *const D3d11OffscreenTarget) usize {
        return if (self.format == DXGI_FORMAT_R16G16B16A16_FLOAT) 8 else 4;
    }

    pub fn readBytes(self: *D3d11OffscreenTarget, out_bytes: []u8) bool {
        const bpp = self.bytesPerPixel();
        const row_bytes = @as(usize, self.width) * bpp;
        const needed = row_bytes * @as(usize, self.height);
        if (out_bytes.len < needed) return false;
        const src = self.rt.tex orelse return false;
        const st = self.staging orelse return false;

        ctxCopyResource(self.ctx, st, src);
        const mapped = ctxMap(self.ctx, st, D3D11_MAP_READ) orelse return false;
        defer ctxUnmap(self.ctx, st);

        const base: [*]const u8 = @ptrCast(mapped.pData.?);
        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            const s_off = y * @as(usize, mapped.RowPitch);
            const d_off = y * row_bytes;
            @memcpy(out_bytes[d_off .. d_off + row_bytes], base[s_off .. s_off + row_bytes]);
        }
        return true;
    }

    pub fn readRgba(self: *D3d11OffscreenTarget, out_rgba: []u8) bool {
        return self.readBytes(out_rgba);
    }
};

pub const DxgiSwapchainOptions = struct {
    /// Preferred backbuffer format (`DXGI_FORMAT_B8G8R8A8_UNORM` by default; supports
    /// `DXGI_FORMAT_R8G8B8A8_UNORM`, `DXGI_FORMAT_R10G10B10A2_UNORM`, `DXGI_FORMAT_R16G16B16A16_FLOAT`).
    format: u32 = DXGI_FORMAT_B8G8R8A8_UNORM,
    /// Swapchain buffer count (clamped to `[2, 4]`).
    buffer_count: u32 = 2,
    /// Use `DXGI_SWAP_EFFECT_FLIP_DISCARD` (true) or `FLIP_SEQUENTIAL` (false).
    flip_discard: bool = true,
    /// Request `DXGI_ALPHA_MODE_PREMULTIPLIED` when supported (otherwise `IGNORE`).
    premultiplied_alpha: bool = false,
    /// Enable `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` for variable-refresh / low-latency present.
    allow_tearing: bool = false,
    /// Disable DXGI automatic Alt+Enter fullscreen toggle via `MakeWindowAssociation`.
    disable_alt_enter: bool = true,
};

pub fn buildSwapchainDesc1(width: u32, height: u32, opts: DxgiSwapchainOptions) DXGI_SWAP_CHAIN_DESC1 {
    const buf_count = std.math.clamp(opts.buffer_count, 2, 4);
    // ALLOW_TEARING is invalid with CreateSwapChainForComposition (DirectComposition).
    const flags: u32 = if (opts.allow_tearing and !opts.premultiplied_alpha) DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING else 0;
    return .{
        .Width = width,
        .Height = height,
        .Format = opts.format,
        .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
        .BufferCount = buf_count,
        // Per MSDN, CreateSwapChainForComposition requires DXGI_SCALING_STRETCH (0).
        .Scaling = DXGI_SCALING_STRETCH,
        .SwapEffect = if (opts.flip_discard) DXGI_SWAP_EFFECT_FLIP_DISCARD else DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        .AlphaMode = if (opts.premultiplied_alpha) DXGI_ALPHA_MODE_PREMULTIPLIED else DXGI_ALPHA_MODE_IGNORE,
        .Flags = flags,
    };
}

/// Headerless Windows DXGI flip-model `HWND` swapchain helper decoupled from GLFW/SDL3.
/// Owns an `IDXGISwapChain1*` (and optional DirectComposition visual tree when `transparent == true`)
/// and supports `resize` with `DeviceLost` / `SwapchainOutOfDate` mapping.
pub const DxgiWindowSwapchain = struct {
    swapchain: ?*ComObj = null,
    hwnd: ?*anyopaque = null,
    transparent: bool = false,
    dcomp_dev: ?*ComObj = null,
    dcomp_target: ?*ComObj = null,
    dcomp_visual: ?*ComObj = null,
    width: u32 = 0,
    height: u32 = 0,
    format: u32 = DXGI_FORMAT_B8G8R8A8_UNORM,
    buffer_count: u32 = 2,
    flags: u32 = 0,
    generation: u64 = 1,

    pub fn init(
        raw_d3d11_device: *anyopaque,
        hwnd: *anyopaque,
        width: u32,
        height: u32,
        opts: DxgiSwapchainOptions,
    ) scheduler.PresentError!DxgiWindowSwapchain {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        if (comptime builtin.target.os.tag != .windows) return error.UnsupportedBackend;

        const dev: *ComObj = @ptrCast(@alignCast(raw_d3d11_device));
        var dxgi_dev_raw: ?*anyopaque = null;
        if (comQueryInterface(dev, &IID_IDXGIDevice, &dxgi_dev_raw) < 0 or dxgi_dev_raw == null) {
            return error.PresentFailed;
        }
        const dxgi_dev: *ComObj = @ptrCast(@alignCast(dxgi_dev_raw.?));
        defer comRelease(dxgi_dev);

        // IDXGIDevice::GetAdapter is vtable slot 7.
        const get_adapter: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dxgi_dev.vtbl[7]));
        var adapter: ?*ComObj = null;
        if (get_adapter(dxgi_dev, &adapter) < 0 or adapter == null) {
            return error.PresentFailed;
        }
        defer comRelease(adapter);

        // IDXGIAdapter::GetParent is vtable slot 6.
        const get_parent: *const fn (*ComObj, *const GUID, *?*anyopaque) callconv(win_cc) i32 = @ptrCast(@alignCast(adapter.?.vtbl[6]));
        var factory_raw: ?*anyopaque = null;
        if (get_parent(adapter.?, &IID_IDXGIFactory2, &factory_raw) < 0 or factory_raw == null) {
            return error.PresentFailed;
        }
        const factory: *ComObj = @ptrCast(@alignCast(factory_raw.?));
        defer comRelease(factory);

        const desc = buildSwapchainDesc1(width, height, opts);
        var sc: ?*ComObj = null;
        var dcomp_dev: ?*ComObj = null;
        var dcomp_target: ?*ComObj = null;
        var dcomp_visual: ?*ComObj = null;

        errdefer {
            comRelease(dcomp_visual);
            comRelease(dcomp_target);
            comRelease(dcomp_dev);
            comRelease(sc);
        }

        if (opts.premultiplied_alpha) {
            if (!ensureDcompDllLoaded()) return error.UnsupportedBackend;
            const dcomp_create = g_dcomp_create_device orelse return error.UnsupportedBackend;

            // IDXGIFactory2::CreateSwapChainForComposition is vtable slot 24.
            const create_comp_sc: *const fn (
                *ComObj,
                *ComObj,
                *const DXGI_SWAP_CHAIN_DESC1,
                ?*anyopaque,
                *?*ComObj,
            ) callconv(win_cc) i32 = @ptrCast(@alignCast(factory.vtbl[IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_COMPOSITION]));
            const hr_sc = create_comp_sc(factory, dev, &desc, null, &sc);
            if (hr_sc < 0 or sc == null) {
                return mapHResultToPresentError(hr_sc);
            }

            var dcomp_raw: ?*anyopaque = null;
            const hr_dev = dcomp_create(dxgi_dev, &IID_IDCompositionDevice, &dcomp_raw);
            if (hr_dev < 0 or dcomp_raw == null) {
                return mapHResultToPresentError(hr_dev);
            }
            dcomp_dev = @ptrCast(@alignCast(dcomp_raw.?));

            const create_target: *const fn (*ComObj, *anyopaque, i32, *?*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(dcomp_dev.?.vtbl[IDCOMP_DEVICE_CREATE_TARGET_FOR_HWND]));
            const hr_tgt = create_target(dcomp_dev.?, hwnd, 1, &dcomp_target);
            if (hr_tgt < 0 or dcomp_target == null) {
                return mapHResultToPresentError(hr_tgt);
            }

            const create_visual: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(dcomp_dev.?.vtbl[IDCOMP_DEVICE_CREATE_VISUAL]));
            const hr_vis = create_visual(dcomp_dev.?, &dcomp_visual);
            if (hr_vis < 0 or dcomp_visual == null) {
                return mapHResultToPresentError(hr_vis);
            }

            const set_content: *const fn (*ComObj, ?*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(dcomp_visual.?.vtbl[IDCOMP_VISUAL_SET_CONTENT]));
            const hr_content = set_content(dcomp_visual.?, sc);
            if (hr_content < 0) return mapHResultToPresentError(hr_content);

            const set_root: *const fn (*ComObj, ?*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(dcomp_target.?.vtbl[IDCOMP_TARGET_SET_ROOT]));
            const hr_root = set_root(dcomp_target.?, dcomp_visual);
            if (hr_root < 0) return mapHResultToPresentError(hr_root);

            const commit_fn: *const fn (*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(dcomp_dev.?.vtbl[IDCOMP_DEVICE_COMMIT]));
            const hr_commit = commit_fn(dcomp_dev.?);
            if (hr_commit < 0) return mapHResultToPresentError(hr_commit);
        } else {
            // IDXGIFactory2::CreateSwapChainForHwnd is vtable slot 15.
            const create_sc: *const fn (
                *ComObj,
                *ComObj,
                *anyopaque,
                *const DXGI_SWAP_CHAIN_DESC1,
                ?*const anyopaque,
                ?*anyopaque,
                *?*ComObj,
            ) callconv(win_cc) i32 = @ptrCast(@alignCast(factory.vtbl[IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_HWND]));
            const hr = create_sc(factory, dev, hwnd, &desc, null, null, &sc);
            if (hr < 0 or sc == null) {
                return mapHResultToPresentError(hr);
            }

            if (opts.disable_alt_enter) {
                // IDXGIFactory::MakeWindowAssociation is vtable slot 8.
                const make_assoc: *const fn (*ComObj, *anyopaque, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(factory.vtbl[8]));
                _ = make_assoc(factory, hwnd, DXGI_MWA_NO_ALT_ENTER);
            }
        }

        return .{
            .swapchain = sc,
            .hwnd = hwnd,
            .transparent = opts.premultiplied_alpha,
            .dcomp_dev = dcomp_dev,
            .dcomp_target = dcomp_target,
            .dcomp_visual = dcomp_visual,
            .width = width,
            .height = height,
            .format = opts.format,
            .buffer_count = desc.BufferCount,
            .flags = desc.Flags,
            .generation = 1,
        };
    }

    pub fn resize(self: *DxgiWindowSwapchain, width: u32, height: u32) scheduler.PresentError!void {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const sc = self.swapchain orelse return error.SwapchainOutOfDate;
        if (comptime builtin.target.os.tag != .windows) return error.UnsupportedBackend;
        // IDXGISwapChain::ResizeBuffers is vtable slot 13.
        const resize_fn: *const fn (*ComObj, u32, u32, u32, u32, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(sc.vtbl[13]));
        const hr = resize_fn(sc, self.buffer_count, width, height, self.format, self.flags);
        if (hr < 0) return mapHResultToPresentError(hr);
        if (self.dcomp_dev) |ddev| {
            const commit_fn: *const fn (*ComObj) callconv(win_cc) i32 =
                @ptrCast(@alignCast(ddev.vtbl[IDCOMP_DEVICE_COMMIT]));
            const hr_commit = commit_fn(ddev);
            if (hr_commit < 0) return mapHResultToPresentError(hr_commit);
        }
        self.width = width;
        self.height = height;
        self.generation +%= 1;
    }

    pub fn presentTarget(self: *const DxgiWindowSwapchain) scheduler.PresentTarget {
        return .{ .dxgi_swapchain = @ptrCast(self.swapchain.?) };
    }

    pub fn deinit(self: *DxgiWindowSwapchain) void {
        comRelease(self.dcomp_visual);
        comRelease(self.dcomp_target);
        comRelease(self.dcomp_dev);
        comRelease(self.swapchain);
        self.* = .{};
    }
};

pub fn computeD3d11CopyBox(tile: compositor.TileRects, tile_w: i32, tile_h: i32, back_w: i32, back_h: i32) ?struct {
    dst_x: u32,
    dst_y: u32,
    box: D3D11_BOX,
} {
    if (tile.copy_w <= 0 or tile.copy_h <= 0 or tile_w <= 0 or tile_h <= 0 or back_w <= 0 or back_h <= 0) return null;
    const sx0 = tile.srcX();
    const sy0 = tile.srcY();
    const dx0 = tile.copy_x;
    const dy0 = tile.copy_y;
    if (sx0 < 0 or sy0 < 0 or dx0 < 0 or dy0 < 0) return null;
    if (sx0 >= tile_w or sy0 >= tile_h or dx0 >= back_w or dy0 >= back_h) return null;

    const cw = @min(tile.copy_w, @min(tile_w - sx0, back_w - dx0));
    const ch = @min(tile.copy_h, @min(tile_h - sy0, back_h - dy0));
    if (cw <= 0 or ch <= 0) return null;

    return .{
        .dst_x = @intCast(dx0),
        .dst_y = @intCast(dy0),
        .box = .{
            .left = @intCast(sx0),
            .top = @intCast(sy0),
            .right = @intCast(sx0 + cw),
            .bottom = @intCast(sy0 + ch),
        },
    };
}

// ---- Native Direct3D 11 2D & Zero-Copy Video Renderer -----------------------

const MAX_LAYER_STACK: usize = 8;
const WARM_RT_MAX_PIXELS: i64 = 512 * 512;

fn roundBufCap(comptime T: type, need: usize, min_elems: usize) usize {
    const elem_sz = @sizeOf(T);
    const need_bytes = @max(need, min_elems) * elem_sz;
    if (need_bytes <= 65536) {
        var cap: usize = @max(min_elems, 1);
        while (cap < need) cap *= 2;
        return cap;
    }
    const aligned_bytes = std.mem.alignForward(usize, need_bytes, 65536);
    return std.math.divCeil(usize, aligned_bytes, elem_sz) catch need;
}

pub const NativeD3d112D = struct {
    dev: ?*ComObj = null,
    ctx: ?*ComObj = null,
    ready: bool = false,
    last_hr: i32 = S_OK,

    vs_2d: ?*ComObj = null,
    ps_2d: ?*ComObj = null,
    input_layout: ?*ComObj = null,

    vs_blur: ?*ComObj = null,
    ps_blur: ?*ComObj = null,

    vs_blend: ?*ComObj = null,
    ps_blend: ?*ComObj = null,

    vs_vid: ?*ComObj = null,
    ps_vid: ?*ComObj = null,

    cb_draw: ?*ComObj = null,
    cb_blur: ?*ComObj = null,
    cb_blend: ?*ComObj = null,
    cb_vid: ?*ComObj = null,

    blend_opaque: ?*ComObj = null,
    blend_src_over: ?*ComObj = null,
    blend_dst_out: ?*ComObj = null,
    blend_plus: ?*ComObj = null,
    blend_mul_p1: ?*ComObj = null,
    blend_mul_p2: ?*ComObj = null,
    blend_screen: ?*ComObj = null,
    blend_dst_over: ?*ComObj = null,
    blend_src_atop: ?*ComObj = null,
    blend_xor: ?*ComObj = null,
    blend_src_in_p1: ?*ComObj = null,
    blend_src_in_p2: ?*ComObj = null,
    rs_scissor_on: ?*ComObj = null,
    rs_scissor_off: ?*ComObj = null,
    samp_linear: ?*ComObj = null,
    samp_nearest: ?*ComObj = null,

    vb: ?*ComObj = null,
    vb_cap_verts: usize = 0,
    prim_buf: ?*ComObj = null,
    prim_srv: ?*ComObj = null,
    prim_cap: usize = 0,
    clip_buf: ?*ComObj = null,
    clip_srv: ?*ComObj = null,
    clip_cap: usize = 0,

    glyph_tex: ?*ComObj = null,
    glyph_srv: ?*ComObj = null,
    glyph_w: u32 = 0,
    glyph_h: u32 = 0,

    glyph_color_tex: ?*ComObj = null,
    glyph_color_srv: ?*ComObj = null,
    glyph_color_w: u32 = 0,
    glyph_color_h: u32 = 0,

    grad_tex: ?*ComObj = null,
    grad_srv: ?*ComObj = null,
    grad_w: u32 = 0,
    grad_h: u32 = 0,
    grad_is_f16: bool = false,

    layer_pool: [MAX_LAYER_STACK]RenderTex = @splat(.{}),
    blur_ping: RenderTex = .{},
    blur_pong: RenderTex = .{},
    linear_comp: RenderTex = .{},
    cpu_vid_p0: CpuVidTex = .{},
    cpu_vid_p1: CpuVidTex = .{},
    adapter_luid: ?[8]u8 = null,
    dxgi_cache: ext.ImportCache(CachedDxgi) = .{},

    const CachedDxgi = struct {
        opened: OpenedDxgi,
        kind: enum { nv12, p010, rgba },
        srvs: [2]?*ComObj = .{ null, null },

        fn close(self: CachedDxgi) void {
            comRelease(self.srvs[0]);
            comRelease(self.srvs[1]);
            self.opened.close();
        }
    };

    const CpuVidTex = struct {
        tex: ?*ComObj = null,
        srv: ?*ComObj = null,
        w: u32 = 0,
        h: u32 = 0,
        fmt: u32 = 0,

        fn ensure(self: *CpuVidTex, dev: *ComObj, w: u32, h: u32, fmt: u32) ?*ComObj {
            if (self.tex != null and self.srv != null and self.w == w and self.h == h and self.fmt == fmt) {
                return self.srv;
            }
            self.destroy();
            const td = D3D11_TEXTURE2D_DESC{
                .Width = w,
                .Height = h,
                .Format = fmt,
                .Usage = D3D11_USAGE_DEFAULT,
                .BindFlags = D3D11_BIND_SHADER_RESOURCE,
            };
            const tex = devCreateTexture2D(dev, &td, null) orelse return null;
            const srv = devCreateSrv(dev, tex, null) orelse {
                comRelease(tex);
                return null;
            };
            self.tex = tex;
            self.srv = srv;
            self.w = w;
            self.h = h;
            self.fmt = fmt;
            return srv;
        }

        fn destroy(self: *CpuVidTex) void {
            comRelease(self.srv);
            comRelease(self.tex);
            self.* = .{};
        }
    };

    pub fn initDevice(host_device: ?*anyopaque, prefer_warp: bool) !NativeD3d112D {
        if (comptime !is_windows) return error.UnsupportedBackend;
        if (!ensureD3dDllsLoaded()) return error.D3d11DllUnavailable;

        if (host_device) |hd| {
            const dev: *ComObj = @ptrCast(@alignCast(hd));
            const ctx = devGetImmediateContext(dev) orelse return error.D3d11ContextInitFailed;
            comAddRef(dev);
            return .{ .dev = dev, .ctx = ctx, .adapter_luid = queryAdapterLuid(dev) };
        }

        const create_fn = g_d3d11_create_device orelse return error.D3d11DllUnavailable;
        const levels = [_]u32{ D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
        var dev: ?*ComObj = null;
        var ctx: ?*ComObj = null;
        var obtained_fl: u32 = 0;

        const first_driver: u32 = if (prefer_warp) D3D_DRIVER_TYPE_WARP else D3D_DRIVER_TYPE_HARDWARE;
        var hr = create_fn(
            null,
            first_driver,
            null,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            &levels,
            levels.len,
            D3D11_SDK_VERSION,
            &dev,
            &obtained_fl,
            &ctx,
        );
        if ((hr < 0 or dev == null or ctx == null) and !prefer_warp) {
            hr = create_fn(
                null,
                D3D_DRIVER_TYPE_WARP,
                null,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                &levels,
                levels.len,
                D3D11_SDK_VERSION,
                &dev,
                &obtained_fl,
                &ctx,
            );
        }
        if (hr < 0 or dev == null or ctx == null) {
            comRelease(ctx);
            comRelease(dev);
            return error.D3d11DeviceCreateFailed;
        }
        return .{ .dev = dev, .ctx = ctx, .adapter_luid = queryAdapterLuid(dev.?) };
    }

    pub fn adapterLuid(self: *const NativeD3d112D) ?[8]u8 {
        return self.adapter_luid;
    }

    pub fn rawDevice(self: *const NativeD3d112D) ?*anyopaque {
        return @ptrCast(self.dev);
    }

    pub fn lastPresentError(self: *const NativeD3d112D) scheduler.PresentError {
        const dev = self.dev orelse return error.DeviceLost;
        if (self.last_hr < 0) return mapHResultToPresentError(self.last_hr);
        const reason = devGetDeviceRemovedReason(dev);
        if (reason < 0) return mapHResultToPresentError(reason);
        return error.PresentFailed;
    }

    fn recordDeviceRemovedIfHealthy(self: *NativeD3d112D) void {
        if (self.last_hr >= 0) {
            if (self.dev) |dev| {
                const reason = devGetDeviceRemovedReason(dev);
                if (reason < 0) self.last_hr = reason;
            }
        }
    }

    pub fn destroy(self: *NativeD3d112D) void {
        var evicted: ext.ImportCache(CachedDxgi).Evicted = .{};
        self.dxgi_cache.dropAll(&evicted);
        for (evicted.slice()) |h| h.close();
        for (&self.layer_pool) |*l| l.destroy();
        self.blur_ping.destroy();
        self.blur_pong.destroy();
        self.linear_comp.destroy();
        self.cpu_vid_p0.destroy();
        self.cpu_vid_p1.destroy();

        comRelease(self.grad_srv);
        comRelease(self.grad_tex);
        comRelease(self.glyph_color_srv);
        comRelease(self.glyph_color_tex);
        comRelease(self.glyph_srv);
        comRelease(self.glyph_tex);

        comRelease(self.clip_srv);
        comRelease(self.clip_buf);
        comRelease(self.prim_srv);
        comRelease(self.prim_buf);
        comRelease(self.vb);

        comRelease(self.samp_nearest);
        comRelease(self.samp_linear);
        comRelease(self.rs_scissor_off);
        comRelease(self.rs_scissor_on);
        comRelease(self.blend_src_in_p2);
        comRelease(self.blend_src_in_p1);
        comRelease(self.blend_xor);
        comRelease(self.blend_src_atop);
        comRelease(self.blend_dst_over);
        comRelease(self.blend_screen);
        comRelease(self.blend_mul_p2);
        comRelease(self.blend_mul_p1);
        comRelease(self.blend_plus);
        comRelease(self.blend_dst_out);
        comRelease(self.blend_src_over);
        comRelease(self.blend_opaque);

        comRelease(self.cb_vid);
        comRelease(self.cb_blend);
        comRelease(self.cb_blur);
        comRelease(self.cb_draw);

        comRelease(self.ps_vid);
        comRelease(self.vs_vid);
        comRelease(self.ps_blend);
        comRelease(self.vs_blend);
        comRelease(self.ps_blur);
        comRelease(self.vs_blur);
        comRelease(self.input_layout);
        comRelease(self.ps_2d);
        comRelease(self.vs_2d);

        comRelease(self.ctx);
        comRelease(self.dev);
        self.* = .{};
    }

    pub fn uploadRgbaSrv(self: *const NativeD3d112D, rgba_ptr: [*]const u8, w: u32, h: u32) ?*ComObj {
        if (w == 0 or h == 0) return null;
        const dev = self.dev orelse return null;
        const desc = D3D11_TEXTURE2D_DESC{
            .Width = w,
            .Height = h,
            .Format = DXGI_FORMAT_R8G8B8A8_UNORM,
            .Usage = D3D11_USAGE_IMMUTABLE,
            .BindFlags = D3D11_BIND_SHADER_RESOURCE,
        };
        const init_data = D3D11_SUBRESOURCE_DATA{
            .pSysMem = rgba_ptr,
            .SysMemPitch = w * 4,
        };
        const tex = devCreateTexture2D(dev, &desc, &init_data) orelse return null;
        defer comRelease(tex);
        return devCreateSrv(dev, tex, null);
    }

    fn compileHlsl(src: []const u8, entry: [*:0]const u8, profile: [*:0]const u8) ?*ComObj {
        const comp = g_d3d_compile orelse return null;
        var blob: ?*ComObj = null;
        var err_blob: ?*ComObj = null;
        const hr = comp(
            src.ptr,
            src.len,
            null,
            null,
            null,
            entry,
            profile,
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &blob,
            &err_blob,
        );
        comRelease(err_blob);
        if (hr < 0) {
            comRelease(blob);
            return null;
        }
        return blob;
    }

    fn createConstBuf(dev: *ComObj, byte_size: u32) ?*ComObj {
        const desc = D3D11_BUFFER_DESC{
            .ByteWidth = std.mem.alignForward(u32, byte_size, 16),
            .Usage = D3D11_USAGE_DYNAMIC,
            .BindFlags = D3D11_BIND_CONSTANT_BUFFER,
            .CPUAccessFlags = D3D11_CPU_ACCESS_WRITE,
        };
        return devCreateBuffer(dev, &desc, null);
    }

    fn writeConstBuf(ctx: *ComObj, buf: *ComObj, comptime T: type, val: *const T) bool {
        const mapped = ctxMap(ctx, buf, D3D11_MAP_WRITE_DISCARD) orelse return false;
        const dst: *T = @ptrCast(@alignCast(mapped.pData.?));
        dst.* = val.*;
        ctxUnmap(ctx, buf);
        return true;
    }

    fn ensurePipelineReady(self: *NativeD3d112D) bool {
        if (self.ready) return true;
        const dev = self.dev orelse return false;

        const vs2d_blob = compileHlsl(kD3d112dHlsl, "vs_2d", "vs_5_0") orelse return false;
        defer comRelease(vs2d_blob);
        const ps2d_blob = compileHlsl(kD3d112dHlsl, "ps_2d", "ps_5_0") orelse return false;
        defer comRelease(ps2d_blob);

        self.vs_2d = devCreateVertexShader(dev, blobData(vs2d_blob)) orelse return false;
        self.ps_2d = devCreatePixelShader(dev, blobData(ps2d_blob)) orelse return false;

        const elems = [_]D3D11_INPUT_ELEMENT_DESC{
            .{ .SemanticName = "POSITION", .SemanticIndex = 0, .Format = DXGI_FORMAT_R32G32_FLOAT, .AlignedByteOffset = 0 },
            .{ .SemanticName = "TEXCOORD", .SemanticIndex = 0, .Format = DXGI_FORMAT_R32G32_FLOAT, .AlignedByteOffset = 8 },
            .{ .SemanticName = "COLOR", .SemanticIndex = 0, .Format = DXGI_FORMAT_R32G32B32A32_FLOAT, .AlignedByteOffset = 16 },
            .{ .SemanticName = "BLENDINDICES", .SemanticIndex = 0, .Format = DXGI_FORMAT_R32_UINT, .AlignedByteOffset = 32 },
        };
        self.input_layout = devCreateInputLayout(dev, &elems, blobData(vs2d_blob)) orelse return false;

        const vsb_blob = compileHlsl(kD3d11BlurHlsl, "vs_blur", "vs_5_0") orelse return false;
        defer comRelease(vsb_blob);
        const psb_blob = compileHlsl(kD3d11BlurHlsl, "ps_blur", "ps_5_0") orelse return false;
        defer comRelease(psb_blob);
        self.vs_blur = devCreateVertexShader(dev, blobData(vsb_blob)) orelse return false;
        self.ps_blur = devCreatePixelShader(dev, blobData(psb_blob)) orelse return false;

        const vsv_blob = compileHlsl(kD3d11VideoHlsl, "vs_vid", "vs_5_0") orelse return false;
        defer comRelease(vsv_blob);
        const psv_blob = compileHlsl(kD3d11VideoHlsl, "ps_vid", "ps_5_0") orelse return false;
        defer comRelease(psv_blob);
        self.vs_vid = devCreateVertexShader(dev, blobData(vsv_blob)) orelse return false;
        self.ps_vid = devCreatePixelShader(dev, blobData(psv_blob)) orelse return false;

        const vsbl_blob = compileHlsl(kD3d11BlendHlsl, "vs_blend", "vs_5_0") orelse return false;
        defer comRelease(vsbl_blob);
        const psbl_blob = compileHlsl(kD3d11BlendHlsl, "ps_blend", "ps_5_0") orelse return false;
        defer comRelease(psbl_blob);
        self.vs_blend = devCreateVertexShader(dev, blobData(vsbl_blob)) orelse return false;
        self.ps_blend = devCreatePixelShader(dev, blobData(psbl_blob)) orelse return false;

        self.cb_draw = createConstBuf(dev, @sizeOf(DrawCbuf)) orelse return false;
        self.cb_blur = createConstBuf(dev, @sizeOf(BlurCbuf)) orelse return false;
        self.cb_blend = createConstBuf(dev, @sizeOf(BlendCbuf)) orelse return false;
        self.cb_vid = createConstBuf(dev, @sizeOf(VideoCbuf)) orelse return false;

        var bd_opaque = D3D11_BLEND_DESC{};
        self.blend_opaque = devCreateBlendState(dev, &bd_opaque) orelse return false;

        var bd_so = D3D11_BLEND_DESC{};
        bd_so.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_ONE,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_ONE,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_src_over = devCreateBlendState(dev, &bd_so) orelse return false;

        var bd_do = D3D11_BLEND_DESC{};
        bd_do.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_ZERO,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_ZERO,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_dst_out = devCreateBlendState(dev, &bd_do) orelse return false;

        var bd_pl = D3D11_BLEND_DESC{};
        bd_pl.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_ONE,
            .DestBlend = D3D11_BLEND_ONE,
            .SrcBlendAlpha = D3D11_BLEND_ONE,
            .DestBlendAlpha = D3D11_BLEND_ONE,
        };
        self.blend_plus = devCreateBlendState(dev, &bd_pl) orelse return false;

        var bd_m1 = D3D11_BLEND_DESC{};
        bd_m1.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_DEST_COLOR,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_ZERO,
            .DestBlendAlpha = D3D11_BLEND_ONE,
        };
        self.blend_mul_p1 = devCreateBlendState(dev, &bd_m1) orelse return false;

        var bd_m2 = D3D11_BLEND_DESC{};
        bd_m2.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_INV_DEST_ALPHA,
            .DestBlend = D3D11_BLEND_ONE,
            .SrcBlendAlpha = D3D11_BLEND_ONE,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_mul_p2 = devCreateBlendState(dev, &bd_m2) orelse return false;

        var bd_screen = D3D11_BLEND_DESC{};
        bd_screen.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_ONE,
            .DestBlend = D3D11_BLEND_INV_SRC_COLOR,
            .SrcBlendAlpha = D3D11_BLEND_ONE,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_screen = devCreateBlendState(dev, &bd_screen) orelse return false;

        var bd_dover = D3D11_BLEND_DESC{};
        bd_dover.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_INV_DEST_ALPHA,
            .DestBlend = D3D11_BLEND_ONE,
            .SrcBlendAlpha = D3D11_BLEND_INV_DEST_ALPHA,
            .DestBlendAlpha = D3D11_BLEND_ONE,
        };
        self.blend_dst_over = devCreateBlendState(dev, &bd_dover) orelse return false;

        var bd_satop = D3D11_BLEND_DESC{};
        bd_satop.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_DEST_ALPHA,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_DEST_ALPHA,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_src_atop = devCreateBlendState(dev, &bd_satop) orelse return false;

        var bd_xor = D3D11_BLEND_DESC{};
        bd_xor.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_INV_DEST_ALPHA,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_INV_DEST_ALPHA,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_xor = devCreateBlendState(dev, &bd_xor) orelse return false;

        var bd_si1 = D3D11_BLEND_DESC{};
        bd_si1.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_ZERO,
            .DestBlend = D3D11_BLEND_INV_SRC_ALPHA,
            .SrcBlendAlpha = D3D11_BLEND_ZERO,
            .DestBlendAlpha = D3D11_BLEND_ONE,
        };
        self.blend_src_in_p1 = devCreateBlendState(dev, &bd_si1) orelse return false;

        var bd_si2 = D3D11_BLEND_DESC{};
        bd_si2.RenderTarget[0] = .{
            .BlendEnable = 1,
            .SrcBlend = D3D11_BLEND_DEST_ALPHA,
            .DestBlend = D3D11_BLEND_ONE,
            .SrcBlendAlpha = D3D11_BLEND_ZERO,
            .DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA,
        };
        self.blend_src_in_p2 = devCreateBlendState(dev, &bd_si2) orelse return false;

        var rs_on = D3D11_RASTERIZER_DESC{ .ScissorEnable = 1 };
        self.rs_scissor_on = devCreateRasterizerState(dev, &rs_on) orelse return false;
        var rs_off = D3D11_RASTERIZER_DESC{ .ScissorEnable = 0 };
        self.rs_scissor_off = devCreateRasterizerState(dev, &rs_off) orelse return false;

        const sl = D3D11_SAMPLER_DESC{ .Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR };
        self.samp_linear = devCreateSamplerState(dev, &sl) orelse return false;
        const sn = D3D11_SAMPLER_DESC{ .Filter = D3D11_FILTER_MIN_MAG_MIP_POINT };
        self.samp_nearest = devCreateSamplerState(dev, &sn) orelse return false;

        self.ready = true;
        return true;
    }

    fn uploadVertexBuffer(self: *NativeD3d112D, verts: []const n2d.GpuVertex) bool {
        const dev = self.dev orelse return false;
        const ctx = self.ctx orelse return false;
        const need = @max(verts.len, 6);
        const should_realloc = (self.vb == null or self.vb_cap_verts < need or
            (self.vb_cap_verts * @sizeOf(n2d.GpuVertex) > 128 * 1024 and self.vb_cap_verts > @max(need *| 4, 256)));
        if (should_realloc) {
            const cap = roundBufCap(n2d.GpuVertex, need, 256);
            const desc = D3D11_BUFFER_DESC{
                .ByteWidth = @intCast(cap * @sizeOf(n2d.GpuVertex)),
                .Usage = D3D11_USAGE_DYNAMIC,
                .BindFlags = D3D11_BIND_VERTEX_BUFFER,
                .CPUAccessFlags = D3D11_CPU_ACCESS_WRITE,
            };
            const nb = devCreateBuffer(dev, &desc, null) orelse {
                if (self.vb == null or self.vb_cap_verts < need) return false;
                return true;
            };
            comRelease(self.vb);
            self.vb = nb;
            self.vb_cap_verts = cap;
        }
        if (verts.len > 0) {
            const mapped = ctxMap(ctx, self.vb.?, D3D11_MAP_WRITE_DISCARD) orelse return false;
            const dst: [*]n2d.GpuVertex = @ptrCast(@alignCast(mapped.pData.?));
            @memcpy(dst[0..verts.len], verts);
            ctxUnmap(ctx, self.vb.?);
        }
        return true;
    }

    fn uploadStructuredBuf(
        dev: *ComObj,
        ctx: *ComObj,
        comptime T: type,
        buf_slot: *?*ComObj,
        srv_slot: *?*ComObj,
        cap_slot: *usize,
        items: []const T,
    ) bool {
        const need = @max(items.len, 1);
        const should_realloc = (buf_slot.* == null or srv_slot.* == null or cap_slot.* < need or
            (cap_slot.* * @sizeOf(T) > 64 * 1024 and cap_slot.* > @max(need *| 4, 64)));
        if (should_realloc) {
            const cap = roundBufCap(T, need, 64);
            const bdesc = D3D11_BUFFER_DESC{
                .ByteWidth = @intCast(cap * @sizeOf(T)),
                .Usage = D3D11_USAGE_DYNAMIC,
                .BindFlags = D3D11_BIND_SHADER_RESOURCE,
                .CPUAccessFlags = D3D11_CPU_ACCESS_WRITE,
                .MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                .StructureByteStride = @sizeOf(T),
            };
            const b = devCreateBuffer(dev, &bdesc, null) orelse {
                if (buf_slot.* == null or srv_slot.* == null or cap_slot.* < need) return false;
                return true;
            };
            const sdesc = D3D11_SHADER_RESOURCE_VIEW_DESC{
                .Format = DXGI_FORMAT_UNKNOWN,
                .ViewDimension = D3D11_SRV_DIMENSION_BUFFER,
                .u0 = 0,
                .u1 = @intCast(cap),
            };
            const s = devCreateSrv(dev, b, &sdesc) orelse {
                comRelease(b);
                if (buf_slot.* == null or srv_slot.* == null or cap_slot.* < need) return false;
                return true;
            };
            comRelease(srv_slot.*);
            comRelease(buf_slot.*);
            buf_slot.* = b;
            srv_slot.* = s;
            cap_slot.* = cap;
        }
        const mapped = ctxMap(ctx, buf_slot.*.?, D3D11_MAP_WRITE_DISCARD) orelse return false;
        if (items.len > 0) {
            const dst: [*]T = @ptrCast(@alignCast(mapped.pData.?));
            @memcpy(dst[0..items.len], items);
        } else {
            const dst: [*]u8 = @ptrCast(mapped.pData.?);
            @memset(dst[0..@sizeOf(T)], 0);
        }
        ctxUnmap(ctx, buf_slot.*.?);
        return true;
    }

    fn syncAtlasTex2D(
        dev: *ComObj,
        ctx: *ComObj,
        tex_slot: *?*ComObj,
        srv_slot: *?*ComObj,
        w_slot: *u32,
        h_slot: *u32,
        pixels: []const u8,
        w: u32,
        h: u32,
        dirty_y0: u32,
        dirty_y1: u32,
        dxgi_fmt: u32,
        bpp: u32,
    ) void {
        if (pixels.len == 0 or w == 0 or h == 0) return;
        if (pixels.len < @as(usize, w) * @as(usize, h) * bpp) return;

        if (tex_slot.* == null or w_slot.* != w or h_slot.* != h) {
            comRelease(srv_slot.*);
            comRelease(tex_slot.*);
            srv_slot.* = null;
            tex_slot.* = null;

            const desc = D3D11_TEXTURE2D_DESC{
                .Width = w,
                .Height = h,
                .Format = dxgi_fmt,
                .BindFlags = D3D11_BIND_SHADER_RESOURCE,
            };
            const init_data = D3D11_SUBRESOURCE_DATA{
                .pSysMem = pixels.ptr,
                .SysMemPitch = w * bpp,
            };
            const tex = devCreateTexture2D(dev, &desc, &init_data) orelse return;
            const srv = devCreateSrv(dev, tex, null) orelse {
                comRelease(tex);
                return;
            };
            tex_slot.* = tex;
            srv_slot.* = srv;
            w_slot.* = w;
            h_slot.* = h;
            return;
        }

        if (dirty_y1 > dirty_y0 and dirty_y0 < h) {
            const y1 = @min(dirty_y1, h);
            const box = D3D11_BOX{
                .left = 0,
                .top = dirty_y0,
                .right = w,
                .bottom = y1,
            };
            const row_off = @as(usize, dirty_y0) * @as(usize, w) * bpp;
            ctxUpdateSubresource(ctx, tex_slot.*.?, &box, pixels[row_off..].ptr, w * bpp);
        }
    }

    fn syncGlyphAtlas(
        self: *NativeD3d112D,
        pixels: []const u8,
        w: u32,
        h: u32,
        dirty_y0: u32,
        dirty_y1: u32,
    ) void {
        const dev = self.dev orelse return;
        const ctx = self.ctx orelse return;
        syncAtlasTex2D(dev, ctx, &self.glyph_tex, &self.glyph_srv, &self.glyph_w, &self.glyph_h, pixels, w, h, dirty_y0, dirty_y1, DXGI_FORMAT_R8_UNORM, 1);
    }

    fn syncGlyphColorAtlas(
        self: *NativeD3d112D,
        pixels: []const u8,
        w: u32,
        h: u32,
        dirty_y0: u32,
        dirty_y1: u32,
    ) void {
        const dev = self.dev orelse return;
        const ctx = self.ctx orelse return;
        syncAtlasTex2D(dev, ctx, &self.glyph_color_tex, &self.glyph_color_srv, &self.glyph_color_w, &self.glyph_color_h, pixels, w, h, dirty_y0, dirty_y1, DXGI_FORMAT_R8G8B8A8_UNORM, 4);
    }

    fn syncGradAtlas(
        self: *NativeD3d112D,
        pixels: []const u8,
        w: u32,
        h: u32,
        used_rows: u32,
        is_f16: bool,
    ) void {
        if (pixels.len == 0 or w == 0 or h == 0 or used_rows == 0) return;
        const bpp: u32 = if (is_f16) 8 else 4;
        if (pixels.len < @as(usize, w) * @as(usize, h) * bpp) return;
        const dev = self.dev orelse return;
        const ctx = self.ctx orelse return;

        if (self.grad_tex == null or self.grad_w != w or self.grad_h != h or self.grad_is_f16 != is_f16) {
            comRelease(self.grad_srv);
            comRelease(self.grad_tex);
            self.grad_srv = null;
            self.grad_tex = null;

            const desc = D3D11_TEXTURE2D_DESC{
                .Width = w,
                .Height = h,
                .Format = if (is_f16) DXGI_FORMAT_R16G16B16A16_FLOAT else DXGI_FORMAT_R8G8B8A8_UNORM,
                .BindFlags = D3D11_BIND_SHADER_RESOURCE,
            };
            const init_data = D3D11_SUBRESOURCE_DATA{
                .pSysMem = pixels.ptr,
                .SysMemPitch = w * bpp,
            };
            const tex = devCreateTexture2D(dev, &desc, &init_data) orelse return;
            const srv = devCreateSrv(dev, tex, null) orelse {
                comRelease(tex);
                return;
            };
            self.grad_tex = tex;
            self.grad_srv = srv;
            self.grad_w = w;
            self.grad_h = h;
            self.grad_is_f16 = is_f16;
            return;
        }

        const rows = @min(used_rows, h);
        const box = D3D11_BOX{
            .left = 0,
            .top = 0,
            .right = w,
            .bottom = rows,
        };
        ctxUpdateSubresource(ctx, self.grad_tex.?, &box, pixels.ptr, w * bpp);
    }

    fn emit2dDraw(
        self: *const NativeD3d112D,
        ctx: *ComObj,
        bkind: n2d.BlendKind,
        dc_in: DrawCbuf,
        first_vertex: u32,
        vertex_count: u32,
    ) void {
        const blend_factor = [4]f32{ 1, 1, 1, 1 };
        var dc = dc_in;
        switch (bkind) {
            .source => {
                dc._pad0[0] = 1.0;
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                ctxOmSetBlendState(ctx, self.blend_dst_out, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);

                dc._pad0[0] = 0.0;
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                ctxOmSetBlendState(ctx, self.blend_plus, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);
            },
            .multiply => {
                dc._pad0[0] = 0.0;
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                ctxOmSetBlendState(ctx, self.blend_mul_p1, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);
                ctxOmSetBlendState(ctx, self.blend_mul_p2, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);
            },
            .src_in => {
                dc._pad0[0] = 1.0;
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                ctxOmSetBlendState(ctx, self.blend_src_in_p1, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);

                dc._pad0[0] = 3.0;
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                ctxOmSetBlendState(ctx, self.blend_src_in_p2, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);
            },
            else => {
                dc._pad0[0] = switch (bkind) {
                    .clear, .mask_over => 1.0,
                    .dst_in, .dst_in_mask => 2.0,
                    .src_in_mask => 3.0,
                    else => 0.0,
                };
                _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                const bs = switch (bkind) {
                    .dst_out, .clear, .dst_in => self.blend_dst_out,
                    .plus => self.blend_plus,
                    .screen => self.blend_screen,
                    .dst_over => self.blend_dst_over,
                    .src_atop => self.blend_src_atop,
                    .xor => self.blend_xor,
                    .src_in_p1 => self.blend_src_in_p1,
                    .src_in_p2 => self.blend_src_in_p2,
                    else => self.blend_src_over,
                };
                ctxOmSetBlendState(ctx, bs, &blend_factor, 0xFFFFFFFF);
                ctxDraw(ctx, vertex_count, first_vertex);
            },
        }
    }

    pub fn render(
        self: *NativeD3d112D,
        gpa: std.mem.Allocator,
        backing: *NativeD3d11Backing,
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
        glyph_alpha: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_dirty_y0: u32,
        glyph_dirty_y1: u32,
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
            glyph_alpha,
            glyph_w,
            glyph_h,
            glyph_dirty_y0,
            glyph_dirty_y1,
            &.{},
            0,
            0,
            0,
            0,
            grad_rgba,
            grad_w,
            grad_h,
            grad_used_rows,
            transients,
            .srgb,
        );
    }

    pub fn renderWithPipeline(
        self: *NativeD3d112D,
        gpa: std.mem.Allocator,
        backing: *NativeD3d11Backing,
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
        glyph_alpha: []const u8,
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
        pipeline: geom.ColorPipeline,
    ) bool {
        self.last_hr = S_OK;
        if (phys_w <= 0 or phys_h <= 0) return false;
        if (!self.ensurePipelineReady()) {
            self.recordDeviceRemovedIfHealthy();
            return false;
        }
        const dev = self.dev.?;
        const ctx = self.ctx.?;

        const want_f16 = pipeline.useLinearBacking();
        const rt_fmt: u32 = if (want_f16) DXGI_FORMAT_R16G16B16A16_FLOAT else DXGI_FORMAT_R8G8B8A8_UNORM;
        const lin_mode_f: f32 = if (want_f16) @floatFromInt(n2d.linearBackingMode(pipeline)) else 0.0;

        if (!backing.backing.ensureExactFormat(dev, phys_w, phys_h, rt_fmt)) {
            self.recordDeviceRemovedIfHealthy();
            return false;
        }
        if (is_tile) {
            if (!backing.tile.ensureGrowOnlyFormat(dev, tile_w, tile_h, rt_fmt)) {
                self.recordDeviceRemovedIfHealthy();
                return false;
            }
        }

        const guard = D3d11StateGuard.capture(ctx);
        defer guard.restore(ctx);

        self.syncGlyphAtlas(glyph_alpha, glyph_w, glyph_h, glyph_dirty_y0, glyph_dirty_y1);
        self.syncGlyphColorAtlas(glyph_color_rgba, glyph_color_w, glyph_color_h, glyph_color_dirty_y0, glyph_color_dirty_y1);
        const grad_is_f16 = want_f16 and grad_rgba.len >= @as(usize, grad_w) * @as(usize, grad_h) * 8;
        self.syncGradAtlas(grad_rgba, grad_w, grad_h, grad_used_rows, grad_is_f16);

        if (!self.uploadVertexBuffer(verts)) return false;
        if (!uploadStructuredBuf(dev, ctx, n2d.GpuPrim, &self.prim_buf, &self.prim_srv, &self.prim_cap, prims)) return false;
        if (!uploadStructuredBuf(dev, ctx, n2d.GpuClip, &self.clip_buf, &self.clip_srv, &self.clip_cap, clips)) return false;

        var transient_srvs: std.ArrayListUnmanaged(?*ComObj) = .empty;
        defer {
            for (transient_srvs.items) |s| comRelease(s);
            transient_srvs.deinit(gpa);
        }
        if (transients.len > 0) {
            transient_srvs.ensureTotalCapacity(gpa, transients.len) catch return false;
            for (transients) |td| {
                const srv: ?*ComObj = if (td.rgba_ptr) |ptr| blk: {
                    const td_f16 = (td.format == 1);
                    const bpp: u32 = if (td_f16) 8 else 4;
                    const desc = D3D11_TEXTURE2D_DESC{
                        .Width = td.width,
                        .Height = td.height,
                        .Format = if (td_f16) DXGI_FORMAT_R16G16B16A16_FLOAT else DXGI_FORMAT_R8G8B8A8_UNORM,
                        .Usage = D3D11_USAGE_IMMUTABLE,
                        .BindFlags = D3D11_BIND_SHADER_RESOURCE,
                    };
                    const init_d = D3D11_SUBRESOURCE_DATA{
                        .pSysMem = ptr,
                        .SysMemPitch = if (td.stride >= td.width * bpp) td.stride else td.width * bpp,
                    };
                    const t = devCreateTexture2D(dev, &desc, &init_d) orelse break :blk null;
                    defer comRelease(t);
                    break :blk devCreateSrv(dev, t, null);
                } else null;
                transient_srvs.appendAssumeCapacity(srv);
            }
        }

        const TargetStackEntry = struct {
            rtv: *ComObj,
            srv: *ComObj,
            tex_w: i32,
            tex_h: i32,
            logic_w: i32,
            logic_h: i32,
            origin_x: i32,
            origin_y: i32,
        };

        const root_rt = if (is_tile) &backing.tile else &backing.backing;
        const clear_zero = [4]f32{ 0, 0, 0, 0 };
        ctxClearRtv(ctx, root_rt.rtv.?, &clear_zero);

        var stack: [MAX_LAYER_STACK + 1]TargetStackEntry = undefined;
        var sp: usize = 0;
        var frame_max_layer_w: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_layer_h: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_blur_w: i32 = 0;
        var frame_max_blur_h: i32 = 0;
        stack[0] = .{
            .rtv = root_rt.rtv.?,
            .srv = root_rt.srv.?,
            .tex_w = root_rt.w,
            .tex_h = root_rt.h,
            .logic_w = if (is_tile) tile_w else phys_w,
            .logic_h = if (is_tile) tile_h else phys_h,
            .origin_x = 0,
            .origin_y = 0,
        };

        const blend_factor = [4]f32{ 1, 1, 1, 1 };
        const bind2dPass = struct {
            fn apply(s: *NativeD3d112D, c: *ComObj, cur: TargetStackEntry) void {
                ctxOmSetRenderTarget(c, cur.rtv, null);
                const vp = D3D11_VIEWPORT{
                    .TopLeftX = 0,
                    .TopLeftY = 0,
                    .Width = @floatFromInt(cur.tex_w),
                    .Height = @floatFromInt(cur.tex_h),
                };
                ctxRsSetViewport(c, &vp);
                ctxRsSetState(c, s.rs_scissor_on);
                ctxOmSetDepthStencilState(c, null, 0);
                ctxIaSetInputLayout(c, s.input_layout);
                ctxIaSetTopology(c, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctxIaSetVertexBuffer0(c, s.vb, @sizeOf(n2d.GpuVertex), 0);
                ctxVsSetShader(c, s.vs_2d);
                ctxPsSetShader(c, s.ps_2d);
                ctxVsSetCbuf(c, 0, s.cb_draw);
                ctxPsSetCbuf(c, 0, s.cb_draw);
                const struct_srvs = [2]?*ComObj{ s.prim_srv, s.clip_srv };
                ctxPsSetSrvs(c, 1, &struct_srvs);
            }
        }.apply;

        bind2dPass(self, ctx, stack[0]);

        for (cmds) |cmd| {
            const kind: n2d.CmdKind = @fromBackingInt(cmd.kind);
            switch (kind) {
                .draw_batch => {
                    if (cmd.vertex_count == 0) continue;
                    const cur = stack[sp];
                    const sx = cmd.scissor[0] - cur.origin_x;
                    const sy = cmd.scissor[1] - cur.origin_y;
                    const sw = cmd.scissor[2];
                    const sh = cmd.scissor[3];
                    if (sw <= 0 or sh <= 0) continue;

                    const sc = D3D11_RECT{
                        .left = @max(0, sx),
                        .top = @max(0, sy),
                        .right = @min(cur.tex_w, sx + sw),
                        .bottom = @min(cur.tex_h, sy + sh),
                    };
                    if (sc.right <= sc.left or sc.bottom <= sc.top) continue;
                    ctxRsSetScissor(ctx, &sc);

                    const tex_kind: n2d.TexKind = @fromBackingInt(cmd.tex_kind);
                    const srv0: ?*ComObj = switch (tex_kind) {
                        .none => null,
                        .glyph_atlas => self.glyph_srv,
                        .glyph_color_atlas => self.glyph_color_srv,
                        .grad_atlas => self.grad_srv,
                        .external_gpu => if (cmd.gpu_tex) |p| @ptrCast(@alignCast(p)) else null,
                        .transient => if (cmd.transient_idx >= 0 and @as(usize, @intCast(cmd.transient_idx)) < transient_srvs.items.len)
                            transient_srvs.items[@intCast(cmd.transient_idx)]
                        else
                            null,
                    };
                    const s0 = [1]?*ComObj{srv0};
                    ctxPsSetSrvs(ctx, 0, &s0);
                    ctxPsSetSampler(ctx, 0, if (cmd.sampling_nearest != 0) self.samp_nearest else self.samp_linear);

                    const bkind: n2d.BlendKind = @fromBackingInt(cmd.blend);
                    const dc = DrawCbuf{
                        .target_origin = .{ @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y) },
                        .target_size = .{ @floatFromInt(cur.tex_w), @floatFromInt(cur.tex_h) },
                        .tex_uv_scale = .{ 1.0, 1.0 },
                        ._pad0 = .{ 0.0, lin_mode_f },
                    };
                    self.emit2dDraw(ctx, bkind, dc, cmd.first_vertex, cmd.vertex_count);
                },
                .push_layer => {
                    if (sp >= MAX_LAYER_STACK) continue;
                    const lw = cmd.rect_px[2];
                    const lh = cmd.rect_px[3];
                    if (lw <= 0 or lh <= 0) continue;
                    frame_max_layer_w[sp] = @max(frame_max_layer_w[sp], lw);
                    frame_max_layer_h[sp] = @max(frame_max_layer_h[sp], lh);
                    const pool_entry = &self.layer_pool[sp];
                    if (!pool_entry.ensureGrowOnlyFormat(dev, lw, lh, rt_fmt)) continue;

                    sp += 1;
                    stack[sp] = .{
                        .rtv = pool_entry.rtv.?,
                        .srv = pool_entry.srv.?,
                        .tex_w = pool_entry.w,
                        .tex_h = pool_entry.h,
                        .logic_w = lw,
                        .logic_h = lh,
                        .origin_x = cmd.rect_px[0],
                        .origin_y = cmd.rect_px[1],
                    };
                    ctxClearRtv(ctx, pool_entry.rtv.?, &clear_zero);
                    bind2dPass(self, ctx, stack[sp]);
                },
                .pop_layer => {
                    if (sp == 0) continue;
                    const child = stack[sp];
                    sp -= 1;
                    const parent = stack[sp];

                    var comp_srv = child.srv;
                    var comp_tex_w = child.tex_w;
                    var comp_tex_h = child.tex_h;
                    const sig_x = if (std.math.isNan(cmd.params[0])) @as(f32, 0.0) else std.math.clamp(cmd.params[0], 0.0, 16.0);
                    const sig_y = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0) {
                        frame_max_blur_w = @max(frame_max_blur_w, child.logic_w);
                        frame_max_blur_h = @max(frame_max_blur_h, child.logic_h);
                    }
                    if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0 and
                        self.blur_ping.ensureGrowOnlyFormat(dev, child.logic_w, child.logic_h, rt_fmt) and
                        self.blur_pong.ensureGrowOnlyFormat(dev, child.logic_w, child.logic_h, rt_fmt))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const rad_x: i32 = if (sig_x > 0.1) @intFromFloat(@ceil(sig_x * 3.0)) else 0;
                        const rad_y: i32 = if (sig_y > 0.1) @intFromFloat(@ceil(sig_y * 3.0)) else 0;

                        ctxOmSetBlendState(ctx, self.blend_opaque, &blend_factor, 0xFFFFFFFF);
                        ctxRsSetState(ctx, self.rs_scissor_off);
                        ctxIaSetInputLayout(ctx, null);
                        ctxVsSetShader(ctx, self.vs_blur);
                        ctxPsSetShader(ctx, self.ps_blur);
                        ctxVsSetCbuf(ctx, 0, self.cb_blur);
                        ctxPsSetCbuf(ctx, 0, self.cb_blur);
                        ctxPsSetSampler(ctx, 0, self.samp_linear);

                        ctxOmSetRenderTarget(ctx, self.blur_ping.rtv, null);
                        const vp1 = D3D11_VIEWPORT{
                            .TopLeftX = 0,
                            .TopLeftY = 0,
                            .Width = @floatFromInt(self.blur_ping.w),
                            .Height = @floatFromInt(self.blur_ping.h),
                        };
                        ctxRsSetViewport(ctx, &vp1);
                        var bc1 = BlurCbuf{
                            .dst_size = .{ f_lw, f_lh },
                            .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                            .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(child.tex_w)), 1.0 / @as(f32, @floatFromInt(child.tex_h)) },
                            .src_offset = .{ 0.0, 0.0 },
                            .src_min = .{ 0.5, 0.5 },
                            .src_max = .{ f_lw - 0.5, f_lh - 0.5 },
                            .dir = .{ 1.0, 0.0 },
                        };
                        bc1.fillKernel(sig_x, rad_x);
                        _ = writeConstBuf(ctx, self.cb_blur.?, BlurCbuf, &bc1);
                        const s_child = [1]?*ComObj{child.srv};
                        ctxPsSetSrvs(ctx, 0, &s_child);
                        ctxDraw(ctx, 6, 0);

                        const unbind_blur = [1]?*ComObj{null};
                        ctxPsSetSrvs(ctx, 0, &unbind_blur);

                        ctxOmSetRenderTarget(ctx, self.blur_pong.rtv, null);
                        const vp2 = D3D11_VIEWPORT{
                            .TopLeftX = 0,
                            .TopLeftY = 0,
                            .Width = @floatFromInt(self.blur_pong.w),
                            .Height = @floatFromInt(self.blur_pong.h),
                        };
                        ctxRsSetViewport(ctx, &vp2);
                        var bc2 = BlurCbuf{
                            .dst_size = .{ f_lw, f_lh },
                            .target_tex_size = .{ @floatFromInt(self.blur_pong.w), @floatFromInt(self.blur_pong.h) },
                            .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                            .src_offset = .{ 0.0, 0.0 },
                            .src_min = .{ 0.5, 0.5 },
                            .src_max = .{ f_lw - 0.5, f_lh - 0.5 },
                            .dir = .{ 0.0, 1.0 },
                        };
                        bc2.fillKernel(sig_y, rad_y);
                        _ = writeConstBuf(ctx, self.cb_blur.?, BlurCbuf, &bc2);
                        const s_ping = [1]?*ComObj{self.blur_ping.srv};
                        ctxPsSetSrvs(ctx, 0, &s_ping);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind_blur);

                        comp_srv = self.blur_pong.srv.?;
                        comp_tex_w = self.blur_pong.w;
                        comp_tex_h = self.blur_pong.h;
                    }

                    const pop_bkind: n2d.BlendKind = @fromBackingInt(cmd.blend);
                    const is_prog_blend = (pop_bkind == .overlay or pop_bkind == .darken or pop_bkind == .lighten or pop_bkind == .difference);
                    if (is_prog_blend and cmd.aux_prim_vert_count >= 6 and child.logic_w > 0 and child.logic_h > 0) {
                        frame_max_blur_w = @max(frame_max_blur_w, child.logic_w);
                        frame_max_blur_h = @max(frame_max_blur_h, child.logic_h);
                    }
                    if (is_prog_blend and cmd.aux_prim_vert_count >= 6 and child.logic_w > 0 and child.logic_h > 0 and
                        self.blur_ping.ensureGrowOnlyFormat(dev, child.logic_w, child.logic_h, rt_fmt) and
                        self.blur_pong.ensureGrowOnlyFormat(dev, child.logic_w, child.logic_h, rt_fmt))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const blur_used = (comp_srv == self.blur_pong.srv.?);
                        const src_res: TargetStackEntry = if (blur_used) child else .{
                            .rtv = self.blur_pong.rtv.?,
                            .srv = self.blur_pong.srv.?,
                            .tex_w = self.blur_pong.w,
                            .tex_h = self.blur_pong.h,
                            .logic_w = lw,
                            .logic_h = lh,
                            .origin_x = cmd.rect_px[0],
                            .origin_y = cmd.rect_px[1],
                        };

                        // Step A: resolve aux_prim (color filter + opacity + GPU clip) into src_res.rtv
                        ctxClearRtv(ctx, src_res.rtv, &clear_zero);
                        bind2dPass(self, ctx, src_res);
                        const asc = D3D11_RECT{ .left = 0, .top = 0, .right = lw, .bottom = lh };
                        ctxRsSetScissor(ctx, &asc);
                        const sa0 = [1]?*ComObj{comp_srv};
                        ctxPsSetSrvs(ctx, 0, &sa0);
                        ctxPsSetSampler(ctx, 0, self.samp_linear);
                        const adc = DrawCbuf{
                            .target_origin = .{ @floatFromInt(cmd.rect_px[0]), @floatFromInt(cmd.rect_px[1]) },
                            .target_size = .{ @floatFromInt(src_res.tex_w), @floatFromInt(src_res.tex_h) },
                            .tex_uv_scale = .{
                                f_lw / @as(f32, @floatFromInt(comp_tex_w)),
                                f_lh / @as(f32, @floatFromInt(comp_tex_h)),
                            },
                            ._pad0 = .{ 0.0, lin_mode_f },
                        };
                        self.emit2dDraw(ctx, .src_over, adc, cmd.aux_prim_first_vert, 6);
                        const unbind0 = [1]?*ComObj{null};
                        ctxPsSetSrvs(ctx, 0, &unbind0);

                        // Step B: snapshot parent region into blur_ping[0..lw, 0..lh]
                        const sx = cmd.rect_px[0] - parent.origin_x;
                        const sy = cmd.rect_px[1] - parent.origin_y;
                        ctxOmSetBlendState(ctx, self.blend_opaque, &blend_factor, 0xFFFFFFFF);
                        ctxRsSetState(ctx, self.rs_scissor_off);
                        ctxIaSetInputLayout(ctx, null);
                        ctxVsSetShader(ctx, self.vs_blur);
                        ctxPsSetShader(ctx, self.ps_blur);
                        ctxVsSetCbuf(ctx, 0, self.cb_blur);
                        ctxPsSetCbuf(ctx, 0, self.cb_blur);
                        ctxPsSetSampler(ctx, 0, self.samp_linear);
                        ctxOmSetRenderTarget(ctx, self.blur_ping.rtv, null);
                        const bvp = D3D11_VIEWPORT{
                            .TopLeftX = 0,
                            .TopLeftY = 0,
                            .Width = @floatFromInt(self.blur_ping.w),
                            .Height = @floatFromInt(self.blur_ping.h),
                        };
                        ctxRsSetViewport(ctx, &bvp);
                        var bc = BlurCbuf{
                            .dst_size = .{ f_lw, f_lh },
                            .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                            .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(parent.tex_w)), 1.0 / @as(f32, @floatFromInt(parent.tex_h)) },
                            .src_offset = .{ @floatFromInt(sx), @floatFromInt(sy) },
                            .src_min = .{ 0.5, 0.5 },
                            .src_max = .{ @as(f32, @floatFromInt(parent.logic_w)) - 0.5, @as(f32, @floatFromInt(parent.logic_h)) - 0.5 },
                            .dir = .{ 1.0, 0.0 },
                        };
                        bc.fillKernel(0.0, 0);
                        _ = writeConstBuf(ctx, self.cb_blur.?, BlurCbuf, &bc);
                        const s_parent = [1]?*ComObj{parent.srv};
                        ctxPsSetSrvs(ctx, 0, &s_parent);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind0);

                        // Step C: composite src_res over blur_ping into parent.rtv
                        ctxOmSetRenderTarget(ctx, parent.rtv, null);
                        const pvp = D3D11_VIEWPORT{
                            .TopLeftX = 0,
                            .TopLeftY = 0,
                            .Width = @floatFromInt(parent.tex_w),
                            .Height = @floatFromInt(parent.tex_h),
                        };
                        ctxRsSetViewport(ctx, &pvp);
                        ctxRsSetState(ctx, self.rs_scissor_on);

                        const sc_c = D3D11_RECT{
                            .left = @max(0, cmd.scissor[0] - parent.origin_x),
                            .top = @max(0, cmd.scissor[1] - parent.origin_y),
                            .right = @min(parent.tex_w, cmd.scissor[0] - parent.origin_x + cmd.scissor[2]),
                            .bottom = @min(parent.tex_h, cmd.scissor[1] - parent.origin_y + cmd.scissor[3]),
                        };
                        if (sc_c.right > sc_c.left and sc_c.bottom > sc_c.top) {
                            ctxRsSetScissor(ctx, &sc_c);
                            ctxOmSetBlendState(ctx, self.blend_opaque, &blend_factor, 0xFFFFFFFF);
                            ctxVsSetShader(ctx, self.vs_blend);
                            ctxPsSetShader(ctx, self.ps_blend);
                            ctxVsSetCbuf(ctx, 0, self.cb_blend);
                            ctxPsSetCbuf(ctx, 0, self.cb_blend);
                            const bmode: i32 = switch (pop_bkind) {
                                .overlay => 0,
                                .darken => 1,
                                .lighten => 2,
                                .difference => 3,
                                else => 0,
                            };
                            const blc = BlendCbuf{
                                .dst_rect = .{ @floatFromInt(sx), @floatFromInt(sy), f_lw, f_lh },
                                .inv_parent_size = .{ 1.0 / @as(f32, @floatFromInt(parent.tex_w)), 1.0 / @as(f32, @floatFromInt(parent.tex_h)) },
                                .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(src_res.tex_w)), 1.0 / @as(f32, @floatFromInt(src_res.tex_h)) },
                                .inv_dst_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                                .mode = bmode,
                                .linear_mode = if (want_f16) @intCast(n2d.linearBackingMode(pipeline)) else 0,
                            };
                            _ = writeConstBuf(ctx, self.cb_blend.?, BlendCbuf, &blc);
                            const blend_srvs = [2]?*ComObj{ src_res.srv, self.blur_ping.srv };
                            ctxPsSetSrvs(ctx, 0, &blend_srvs);
                            ctxPsSetSampler(ctx, 0, self.samp_linear);
                            ctxDraw(ctx, 6, 0);
                            const unbind2 = [2]?*ComObj{ null, null };
                            ctxPsSetSrvs(ctx, 0, &unbind2);
                        }
                        bind2dPass(self, ctx, parent);
                    } else {
                        bind2dPass(self, ctx, parent);

                        if (cmd.aux_prim_vert_count >= 6) {
                            const sx = cmd.scissor[0] - parent.origin_x;
                            const sy = cmd.scissor[1] - parent.origin_y;
                            const sc = D3D11_RECT{
                                .left = @max(0, sx),
                                .top = @max(0, sy),
                                .right = @min(parent.tex_w, sx + cmd.scissor[2]),
                                .bottom = @min(parent.tex_h, sy + cmd.scissor[3]),
                            };
                            if (sc.right > sc.left and sc.bottom > sc.top) {
                                ctxRsSetScissor(ctx, &sc);
                                const s0 = [1]?*ComObj{comp_srv};
                                ctxPsSetSrvs(ctx, 0, &s0);
                                ctxPsSetSampler(ctx, 0, self.samp_linear);

                                const dc = DrawCbuf{
                                    .target_origin = .{ @floatFromInt(parent.origin_x), @floatFromInt(parent.origin_y) },
                                    .target_size = .{ @floatFromInt(parent.tex_w), @floatFromInt(parent.tex_h) },
                                    .tex_uv_scale = .{
                                        @as(f32, @floatFromInt(child.logic_w)) / @as(f32, @floatFromInt(comp_tex_w)),
                                        @as(f32, @floatFromInt(child.logic_h)) / @as(f32, @floatFromInt(comp_tex_h)),
                                    },
                                    ._pad0 = .{ 0.0, lin_mode_f },
                                };
                                self.emit2dDraw(ctx, pop_bkind, dc, cmd.aux_prim_first_vert, 6);
                                const unbind0 = [1]?*ComObj{null};
                                ctxPsSetSrvs(ctx, 0, &unbind0);
                            }
                        }
                    }
                },
                .backdrop_blur => {
                    const cur = stack[sp];
                    const sx = cmd.rect_px[0] - cur.origin_x;
                    const sy = cmd.rect_px[1] - cur.origin_y;
                    const sw = cmd.rect_px[2];
                    const sh = cmd.rect_px[3];
                    if (sw <= 0 or sh <= 0) continue;
                    frame_max_blur_w = @max(frame_max_blur_w, sw);
                    frame_max_blur_h = @max(frame_max_blur_h, sh);
                    if (!self.blur_ping.ensureGrowOnlyFormat(dev, sw, sh, rt_fmt) or !self.blur_pong.ensureGrowOnlyFormat(dev, sw, sh, rt_fmt)) continue;

                    const sigma = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    const radius: i32 = if (sigma > 0.1) @intFromFloat(@ceil(sigma * 3.0)) else 0;
                    const f_sw: f32 = @floatFromInt(sw);
                    const f_sh: f32 = @floatFromInt(sh);
                    const f_sx: f32 = @floatFromInt(sx);
                    const f_sy: f32 = @floatFromInt(sy);

                    ctxOmSetBlendState(ctx, self.blend_opaque, &blend_factor, 0xFFFFFFFF);
                    ctxRsSetState(ctx, self.rs_scissor_off);
                    ctxIaSetInputLayout(ctx, null);
                    ctxVsSetShader(ctx, self.vs_blur);
                    ctxPsSetShader(ctx, self.ps_blur);
                    ctxVsSetCbuf(ctx, 0, self.cb_blur);
                    ctxPsSetCbuf(ctx, 0, self.cb_blur);
                    ctxPsSetSampler(ctx, 0, self.samp_linear);

                    ctxOmSetRenderTarget(ctx, self.blur_ping.rtv, null);
                    const vp1 = D3D11_VIEWPORT{
                        .TopLeftX = 0,
                        .TopLeftY = 0,
                        .Width = @floatFromInt(self.blur_ping.w),
                        .Height = @floatFromInt(self.blur_ping.h),
                    };
                    ctxRsSetViewport(ctx, &vp1);
                    var bc1 = BlurCbuf{
                        .dst_size = .{ f_sw, f_sh },
                        .target_tex_size = .{ @floatFromInt(self.blur_ping.w), @floatFromInt(self.blur_ping.h) },
                        .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(cur.tex_w)), 1.0 / @as(f32, @floatFromInt(cur.tex_h)) },
                        .src_offset = .{ f_sx, f_sy },
                        .src_min = .{ f_sx + 0.5, f_sy + 0.5 },
                        .src_max = .{ f_sx + f_sw - 0.5, f_sy + f_sh - 0.5 },
                        .dir = .{ 1.0, 0.0 },
                    };
                    bc1.fillKernel(sigma, radius);
                    _ = writeConstBuf(ctx, self.cb_blur.?, BlurCbuf, &bc1);
                    const s_cur = [1]?*ComObj{cur.srv};
                    ctxPsSetSrvs(ctx, 0, &s_cur);
                    ctxDraw(ctx, 6, 0);

                    const unbind0 = [1]?*ComObj{null};
                    ctxPsSetSrvs(ctx, 0, &unbind0);

                    ctxOmSetRenderTarget(ctx, self.blur_pong.rtv, null);
                    const vp2 = D3D11_VIEWPORT{
                        .TopLeftX = 0,
                        .TopLeftY = 0,
                        .Width = @floatFromInt(self.blur_pong.w),
                        .Height = @floatFromInt(self.blur_pong.h),
                    };
                    ctxRsSetViewport(ctx, &vp2);
                    var bc2 = BlurCbuf{
                        .dst_size = .{ f_sw, f_sh },
                        .target_tex_size = .{ @floatFromInt(self.blur_pong.w), @floatFromInt(self.blur_pong.h) },
                        .inv_src_size = .{ 1.0 / @as(f32, @floatFromInt(self.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(self.blur_ping.h)) },
                        .src_offset = .{ 0, 0 },
                        .src_min = .{ 0.5, 0.5 },
                        .src_max = .{ f_sw - 0.5, f_sh - 0.5 },
                        .dir = .{ 0.0, 1.0 },
                    };
                    bc2.fillKernel(sigma, radius);
                    _ = writeConstBuf(ctx, self.cb_blur.?, BlurCbuf, &bc2);
                    const s_ping = [1]?*ComObj{self.blur_ping.srv};
                    ctxPsSetSrvs(ctx, 0, &s_ping);
                    ctxDraw(ctx, 6, 0);
                    ctxPsSetSrvs(ctx, 0, &unbind0);

                    bind2dPass(self, ctx, cur);
                    const sc_x = cmd.scissor[0] - cur.origin_x;
                    const sc_y = cmd.scissor[1] - cur.origin_y;
                    const sc = D3D11_RECT{
                        .left = @max(0, sc_x),
                        .top = @max(0, sc_y),
                        .right = @min(cur.tex_w, sc_x + cmd.scissor[2]),
                        .bottom = @min(cur.tex_h, sc_y + cmd.scissor[3]),
                    };
                    if (sc.right > sc.left and sc.bottom > sc.top and cmd.aux_prim_vert_count >= 6) {
                        ctxRsSetScissor(ctx, &sc);
                        ctxOmSetBlendState(ctx, self.blend_src_over, &blend_factor, 0xFFFFFFFF);
                        const dc = DrawCbuf{
                            .target_origin = .{ @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y) },
                            .target_size = .{ @floatFromInt(cur.tex_w), @floatFromInt(cur.tex_h) },
                            .tex_uv_scale = .{
                                f_sw / @as(f32, @floatFromInt(self.blur_pong.w)),
                                f_sh / @as(f32, @floatFromInt(self.blur_pong.h)),
                            },
                            ._pad0 = .{ 0.0, lin_mode_f },
                        };
                        _ = writeConstBuf(ctx, self.cb_draw.?, DrawCbuf, &dc);
                        const s_pong = [1]?*ComObj{self.blur_pong.srv};
                        ctxPsSetSrvs(ctx, 0, &s_pong);
                        ctxPsSetSampler(ctx, 0, self.samp_linear);
                        ctxDraw(ctx, cmd.aux_prim_vert_count, cmd.aux_prim_first_vert);
                        ctxPsSetSrvs(ctx, 0, &unbind0);
                    }
                },
            }
        }

        if (is_tile) {
            const tile_tex = backing.tile.tex.?;
            const back_tex = backing.backing.tex.?;
            for (tiles) |t| {
                if (computeD3d11CopyBox(t, backing.tile.w, backing.tile.h, phys_w, phys_h)) |cp| {
                    ctxCopySubresourceRegion(ctx, back_tex, cp.dst_x, cp.dst_y, tile_tex, &cp.box);
                }
            }
            backing.tile.noteFrameUsage(tile_w, tile_h);
        } else {
            backing.tile.noteFrameUsage(0, 0);
        }
        for (0..MAX_LAYER_STACK) |li| {
            self.layer_pool[li].noteFrameUsage(frame_max_layer_w[li], frame_max_layer_h[li]);
        }
        self.blur_ping.noteFrameUsage(frame_max_blur_w, frame_max_blur_h);
        self.blur_pong.noteFrameUsage(frame_max_blur_w, frame_max_blur_h);

        backing.valid = true;
        return true;
    }

    const OpenedDxgi = struct {
        tex: *ComObj,
        mutex: ?*ComObj = null,

        fn open(dev: *ComObj, nt_handle: *anyopaque, keyed: bool) ?OpenedDxgi {
            var dev1_raw: ?*anyopaque = null;
            if (comQueryInterface(dev, &IID_ID3D11Device1, &dev1_raw) < 0 or dev1_raw == null) return null;
            const dev1: *ComObj = @ptrCast(@alignCast(dev1_raw.?));
            defer comRelease(dev1);

            const open1: *const fn (*ComObj, *anyopaque, *const GUID, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(dev1.vtbl[48]));
            var tex: ?*ComObj = null;
            if (open1(dev1, nt_handle, &IID_ID3D11Texture2D, &tex) < 0 or tex == null) return null;

            var mtx: ?*ComObj = null;
            if (keyed) {
                var mtx_raw: ?*anyopaque = null;
                if (comQueryInterface(tex.?, &IID_IDXGIKeyedMutex, &mtx_raw) >= 0 and mtx_raw != null) {
                    mtx = @ptrCast(@alignCast(mtx_raw.?));
                } else {
                    comRelease(tex);
                    return null;
                }
            }
            return .{ .tex = tex.?, .mutex = mtx };
        }

        fn acquire(self: OpenedDxgi) bool {
            const m = self.mutex orelse return true;
            const fn_ptr: *const fn (*ComObj, u64, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(m.vtbl[8]));
            return fn_ptr(m, 0, 16) == 0;
        }

        fn releaseSync(self: OpenedDxgi) void {
            const m = self.mutex orelse return;
            const fn_ptr: *const fn (*ComObj, u64) callconv(win_cc) i32 = @ptrCast(@alignCast(m.vtbl[9]));
            _ = fn_ptr(m, 0);
        }

        fn close(self: OpenedDxgi) void {
            comRelease(self.mutex);
            comRelease(self.tex);
        }
    };

    fn resolveTargetRtv(
        target: scheduler.PresentTarget,
        dev: *ComObj,
        out_swapchain: *?*ComObj,
        out_owned_rtv: *bool,
        out_hr: *i32,
    ) ?*ComObj {
        out_swapchain.* = null;
        out_owned_rtv.* = false;
        switch (target) {
            .d3d11_rtv => |p| return @ptrCast(@alignCast(p)),
            .d3d11_offscreen => |p| {
                const off: *D3d11OffscreenTarget = @ptrCast(@alignCast(p));
                return off.rt.rtv;
            },
            .dxgi_swapchain => |p| {
                const sc: *ComObj = @ptrCast(@alignCast(p));
                const get_buf: *const fn (*ComObj, u32, *const GUID, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(sc.vtbl[9]));
                var back_tex: ?*ComObj = null;
                const hr = get_buf(sc, 0, &IID_ID3D11Texture2D, &back_tex);
                if (hr < 0 or back_tex == null) {
                    out_hr.* = if (hr < 0) hr else DXGI_ERROR_INVALID_CALL;
                    return null;
                }
                defer comRelease(back_tex);
                const rtv = devCreateRtv(dev, back_tex.?) orelse return null;
                out_swapchain.* = sc;
                out_owned_rtv.* = true;
                return rtv;
            },
            else => return null,
        }
    }

    fn presentSwapchainIfNeeded(sc_opt: ?*ComObj, swap_interval: i32, out_hr: *i32) bool {
        const sc = sc_opt orelse return true;
        const present_fn: *const fn (*ComObj, u32, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(sc.vtbl[8]));
        const sync: u32 = @intCast(std.math.clamp(swap_interval, 0, 4));
        const hr = present_fn(sc, sync, 0);
        if (hr < 0) {
            out_hr.* = hr;
            return false;
        }
        return true;
    }

    pub fn presentBackingOnly(
        self: *NativeD3d112D,
        backing_srv: *ComObj,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
        swap_interval: i32,
    ) bool {
        return self.presentBackingOnlyWithPipeline(backing_srv, false, .srgb, target, full_w, full_h, swap_interval);
    }

    pub fn presentBackingOnlyWithPipeline(
        self: *NativeD3d112D,
        backing_srv: *ComObj,
        backing_is_f16: bool,
        pipeline: geom.ColorPipeline,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
        swap_interval: i32,
    ) bool {
        self.last_hr = S_OK;
        if (full_w <= 0 or full_h <= 0) return false;
        if (!self.ensurePipelineReady()) {
            self.recordDeviceRemovedIfHealthy();
            return false;
        }
        const dev = self.dev.?;
        const ctx = self.ctx.?;

        var sc_obj: ?*ComObj = null;
        var owned_rtv = false;
        const target_rtv = resolveTargetRtv(target, dev, &sc_obj, &owned_rtv, &self.last_hr) orelse {
            self.recordDeviceRemovedIfHealthy();
            return false;
        };
        {
            defer if (owned_rtv) comRelease(target_rtv);
            const guard = D3d11StateGuard.capture(ctx);
            defer guard.restore(ctx);

            ctxOmSetRenderTarget(ctx, target_rtv, null);
            const vp = D3D11_VIEWPORT{
                .TopLeftX = 0,
                .TopLeftY = 0,
                .Width = @floatFromInt(full_w),
                .Height = @floatFromInt(full_h),
            };
            ctxRsSetViewport(ctx, &vp);
            ctxRsSetState(ctx, self.rs_scissor_off);
            const bf = [4]f32{ 1, 1, 1, 1 };
            ctxOmSetBlendState(ctx, self.blend_opaque, &bf, 0xFFFFFFFF);
            ctxOmSetDepthStencilState(ctx, null, 0);
            ctxIaSetInputLayout(ctx, null);
            ctxIaSetTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctxVsSetShader(ctx, self.vs_vid);
            ctxPsSetShader(ctx, self.ps_vid);
            ctxVsSetCbuf(ctx, 0, self.cb_vid);
            ctxPsSetCbuf(ctx, 0, self.cb_vid);
            ctxPsSetSampler(ctx, 0, self.samp_linear);

            const fw: f32 = @floatFromInt(full_w);
            const fh: f32 = @floatFromInt(full_h);
            const vc = VideoCbuf{
                .viewport = .{ fw, fh },
                .mode = 2,
                .color_matrix = 0,
                .dst_rect = .{ 0, 0, fw, fh },
                .clip_rect = .{ 0, 0, fw, fh },
                .radii = .{ 0, 0, 0, 0 },
                .full_range = 1,
                .rotation = 0,
                .mirror_x = 0,
                .backing_linear = if (backing_is_f16) 1 else 0,
                .dst_primaries = @intCast(@backingInt(pipeline.primaries)),
                .dst_transfer = @intCast(@backingInt(pipeline.transfer)),
                .sdr_white_nits = pipeline.sdr_white_nits,
                .max_headroom = pipeline.max_headroom,
            };
            _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
            const srvs = [2]?*ComObj{ backing_srv, null };
            ctxPsSetSrvs(ctx, 0, &srvs);
            ctxDraw(ctx, 6, 0);
            const unbind = [2]?*ComObj{ null, null };
            ctxPsSetSrvs(ctx, 0, &unbind);
            ctxOmSetRenderTarget(ctx, null, null);
        }
        const ok = presentSwapchainIfNeeded(sc_obj, swap_interval, &self.last_hr);
        if (!ok) self.recordDeviceRemovedIfHealthy();
        return ok;
    }

    pub fn compositePresent(
        self: *NativeD3d112D,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_srv: *ComObj,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
        swap_interval: i32,
    ) bool {
        return self.compositePresentWithPipeline(
            reg,
            window_id,
            present_seq,
            slots,
            paint_scale,
            backing_srv,
            false,
            .srgb,
            target,
            full_w,
            full_h,
            swap_interval,
        );
    }

    pub fn compositePresentWithPipeline(
        self: *NativeD3d112D,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_srv: *ComObj,
        backing_is_f16: bool,
        pipeline: geom.ColorPipeline,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
        swap_interval: i32,
    ) bool {
        self.last_hr = S_OK;
        if (full_w <= 0 or full_h <= 0) return false;
        if (!self.ensurePipelineReady()) {
            self.recordDeviceRemovedIfHealthy();
            return false;
        }
        const dev = self.dev.?;
        const ctx = self.ctx.?;

        var sc_obj: ?*ComObj = null;
        var owned_rtv = false;
        const target_rtv = resolveTargetRtv(target, dev, &sc_obj, &owned_rtv, &self.last_hr) orelse {
            self.recordDeviceRemovedIfHealthy();
            return false;
        };
        {
            defer if (owned_rtv) comRelease(target_rtv);
            const guard = D3d11StateGuard.capture(ctx);
            defer guard.restore(ctx);

            const need_linear_comp = backing_is_f16 and pipeline.transfer != .linear and
                self.linear_comp.ensureExactFormat(dev, full_w, full_h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            const comp_rtv = if (need_linear_comp) self.linear_comp.rtv.? else target_rtv;
            var comp_pipe = pipeline;
            if (need_linear_comp) comp_pipe.transfer = .linear;

            var has_underlay_slots = false;
            for (slots) |slot| {
                if (slot.hasUnderlayQuads()) {
                    has_underlay_slots = true;
                    break;
                }
            }

            ctxOmSetRenderTarget(ctx, comp_rtv, null);
            if (has_underlay_slots) {
                const clear_zero = [4]f32{ 0, 0, 0, 0 };
                ctxClearRtv(ctx, comp_rtv, &clear_zero);
            }

            const vp = D3D11_VIEWPORT{
                .TopLeftX = 0,
                .TopLeftY = 0,
                .Width = @floatFromInt(full_w),
                .Height = @floatFromInt(full_h),
            };
            ctxRsSetViewport(ctx, &vp);
            ctxRsSetState(ctx, self.rs_scissor_off);
            const bf = [4]f32{ 1, 1, 1, 1 };
            // Without underlay quads, opaque blit matches Clear(0) + SrcOver for all 0 <= A <= 1.
            ctxOmSetBlendState(ctx, if (has_underlay_slots) self.blend_src_over else self.blend_opaque, &bf, 0xFFFFFFFF);
            ctxOmSetDepthStencilState(ctx, null, 0);
            ctxIaSetInputLayout(ctx, null);
            ctxIaSetTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctxVsSetShader(ctx, self.vs_vid);
            ctxPsSetShader(ctx, self.ps_vid);
            ctxVsSetCbuf(ctx, 0, self.cb_vid);
            ctxPsSetCbuf(ctx, 0, self.cb_vid);

            const fw: f32 = @floatFromInt(full_w);
            const fh: f32 = @floatFromInt(full_h);
            const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;

            for (slots) |slot| {
                if (!slot.hasUnderlayQuads()) continue;
                const acq = reg.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
                for (slot.underlayClips()) |uclip| {
                    self.drawExternalQuad(dev, ctx, acq.frame, slot, uclip, comp_pipe, scale, fw, fh, reg);
                }
            }

            // Overlay persistent 1x UI backing (`mode = 2`) with premultiplied SrcOver.
            ctxOmSetBlendState(ctx, if (has_underlay_slots) self.blend_src_over else self.blend_opaque, &bf, 0xFFFFFFFF);
            const vc = VideoCbuf{
                .viewport = .{ fw, fh },
                .mode = 2,
                .color_matrix = 0,
                .dst_rect = .{ 0, 0, fw, fh },
                .clip_rect = .{ 0, 0, fw, fh },
                .radii = .{ 0, 0, 0, 0 },
                .full_range = 1,
                .rotation = 0,
                .mirror_x = 0,
                .backing_linear = if (backing_is_f16 and !need_linear_comp) 1 else 0,
                .dst_primaries = @intCast(@backingInt(comp_pipe.primaries)),
                .dst_transfer = @intCast(@backingInt(comp_pipe.transfer)),
                .sdr_white_nits = comp_pipe.sdr_white_nits,
                .max_headroom = comp_pipe.max_headroom,
            };
            _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
            ctxPsSetSampler(ctx, 0, self.samp_linear);
            const srvs = [2]?*ComObj{ backing_srv, null };
            ctxPsSetSrvs(ctx, 0, &srvs);
            ctxDraw(ctx, 6, 0);
            const unbind = [2]?*ComObj{ null, null };
            ctxPsSetSrvs(ctx, 0, &unbind);

            for (slots) |slot| {
                if (slot.mode != .present_overlay) continue;
                const acq = reg.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
                const overlay_bs = switch (slot.cmd.blend_mode) {
                    .plus => self.blend_plus,
                    .screen => self.blend_screen,
                    else => self.blend_src_over,
                };
                ctxOmSetBlendState(ctx, overlay_bs, &bf, 0xFFFFFFFF);
                self.drawExternalQuad(dev, ctx, acq.frame, slot, slot.clip_rrect, comp_pipe, scale, fw, fh, reg);
            }

            if (need_linear_comp) {
                ctxOmSetRenderTarget(ctx, target_rtv, null);
                ctxOmSetBlendState(ctx, self.blend_opaque, &bf, 0xFFFFFFFF);
                const resolve_vc = VideoCbuf{
                    .viewport = .{ fw, fh },
                    .mode = 2,
                    .color_matrix = 0,
                    .dst_rect = .{ 0, 0, fw, fh },
                    .clip_rect = .{ 0, 0, fw, fh },
                    .radii = .{ 0, 0, 0, 0 },
                    .full_range = 1,
                    .rotation = 0,
                    .mirror_x = 0,
                    .backing_linear = 1,
                    .dst_primaries = @intCast(@backingInt(pipeline.primaries)),
                    .dst_transfer = @intCast(@backingInt(pipeline.transfer)),
                    .sdr_white_nits = pipeline.sdr_white_nits,
                    .max_headroom = pipeline.max_headroom,
                };
                _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &resolve_vc);
                const lin_srvs = [2]?*ComObj{ self.linear_comp.srv, null };
                ctxPsSetSrvs(ctx, 0, &lin_srvs);
                ctxDraw(ctx, 6, 0);
                ctxPsSetSrvs(ctx, 0, &unbind);
            }

            ctxOmSetRenderTarget(ctx, null, null);
        }
        self.sweepDxgiCache(reg);
        const ok = presentSwapchainIfNeeded(sc_obj, swap_interval, &self.last_hr);
        if (!ok) self.recordDeviceRemovedIfHealthy();
        return ok;
    }

    fn drawExternalQuad(
        self: *NativeD3d112D,
        dev: *ComObj,
        ctx: *ComObj,
        frame: ext.ExternalFrame,
        slot: compositor.PlannedExternalSlot,
        clip_rrect: geom.RRect,
        pipeline: geom.ColorPipeline,
        scale: f32,
        fw: f32,
        fh: f32,
        reg: *ext.ExternalTextureRegistry,
    ) void {
        if (frame.width == 0 or frame.height == 0) return;
        var vc = VideoCbuf{
            .viewport = .{ fw, fh },
            .mode = 0,
            .color_matrix = @intCast(@backingInt(frame.color_space.matrix)),
            .dst_rect = .{
                slot.world_rect.x * scale,
                slot.world_rect.y * scale,
                slot.world_rect.w * scale,
                slot.world_rect.h * scale,
            },
            .clip_rect = .{
                clip_rrect.rect.x * scale,
                clip_rrect.rect.y * scale,
                clip_rrect.rect.w * scale,
                clip_rrect.rect.h * scale,
            },
            .radii = .{
                clip_rrect.radii.top_left * scale,
                clip_rrect.radii.top_right * scale,
                clip_rrect.radii.bottom_right * scale,
                clip_rrect.radii.bottom_left * scale,
            },
            .full_range = if (frame.color_space.range == .full) 1 else 0,
            .rotation = @intCast(@backingInt(slot.cmd.rotation)),
            .mirror_x = if (slot.cmd.mirror_x) 1 else 0,
            .src_primaries = @intCast(@backingInt(frame.color_space.primaries)),
            .src_transfer = @intCast(@backingInt(frame.color_space.transfer)),
            .dst_primaries = @intCast(@backingInt(pipeline.primaries)),
            .dst_transfer = @intCast(@backingInt(pipeline.transfer)),
            .sdr_white_nits = pipeline.sdr_white_nits,
            .max_headroom = pipeline.max_headroom,
            .p010_scale = 1.0,
            .alpha_layout = if (slot.mode == .present_overlay) @intCast(@backingInt(slot.cmd.alpha_layout)) else 0,
            .rgb_rect = blk: {
                if (slot.mode != .present_overlay) break :blk .{ 0, 0, 1, 1 };
                const r = slot.cmd.alpha_layout.resolveRects(slot.cmd.rgb_rect_norm, slot.cmd.alpha_rect_norm).rgb;
                break :blk .{ r.x, r.y, r.w, r.h };
            },
            .alpha_rect = blk: {
                if (slot.mode != .present_overlay) break :blk .{ 0, 0, 1, 1 };
                const r = slot.cmd.alpha_layout.resolveRects(slot.cmd.rgb_rect_norm, slot.cmd.alpha_rect_norm).alpha;
                break :blk .{ r.x, r.y, r.w, r.h };
            },
        };

        ctxPsSetSampler(ctx, 0, if (slot.cmd.sampling == .nearest) self.samp_nearest else self.samp_linear);
        const unbind = [2]?*ComObj{ null, null };

        switch (frame.buffer) {
            .dxgi_shared => |dx| {
                const res = self.resolveDxgiCached(dev, reg, slot.cmd.stream, frame, dx) orelse return;
                defer if (!res.cached) res.handle.close();
                if (!res.handle.opened.acquire()) return;
                defer {
                    ctxFlush(ctx);
                    res.handle.opened.releaseSync();
                }

                switch (res.handle.kind) {
                    .p010 => {
                        vc.mode = 3;
                        vc.p010_scale = 65535.0 / 64.0;
                    },
                    .nv12 => vc.mode = 0,
                    .rgba => vc.mode = 1,
                }
                _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
                const srvs = [2]?*ComObj{ res.handle.srvs[0], res.handle.srvs[1] };
                ctxPsSetSrvs(ctx, 0, &srvs);
                ctxDraw(ctx, 6, 0);
                ctxPsSetSrvs(ctx, 0, &unbind);
            },
            .cpu => |cpu| {
                switch (cpu.format) {
                    .nv12 => {
                        if (cpu.planes[0].len == 0 or cpu.planes[1].len == 0) return;
                        const s0: u32 = if (cpu.strides[0] >= frame.width) cpu.strides[0] else frame.width;
                        const uv_w: u32 = (frame.width + 1) / 2;
                        const uv_h: u32 = (frame.height + 1) / 2;
                        const s1: u32 = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width) return;
                        if (cpu.planes[1].len < @as(usize, s1) * (uv_h - 1) + uv_w * 2) return;

                        const y_srv = self.cpu_vid_p0.ensure(dev, frame.width, frame.height, DXGI_FORMAT_R8_UNORM) orelse return;
                        const uv_srv = self.cpu_vid_p1.ensure(dev, uv_w, uv_h, DXGI_FORMAT_R8G8_UNORM) orelse return;
                        ctxUpdateSubresource(ctx, self.cpu_vid_p0.tex.?, null, cpu.planes[0].ptr, s0);
                        ctxUpdateSubresource(ctx, self.cpu_vid_p1.tex.?, null, cpu.planes[1].ptr, s1);

                        vc.mode = 0;
                        _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
                        const srvs = [2]?*ComObj{ y_srv, uv_srv };
                        ctxPsSetSrvs(ctx, 0, &srvs);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind);
                    },
                    .p010 => {
                        if (cpu.planes[0].len == 0 or cpu.planes[1].len == 0) return;
                        const s0: u32 = if (cpu.strides[0] >= frame.width * 2) cpu.strides[0] else frame.width * 2;
                        const uv_w: u32 = (frame.width + 1) / 2;
                        const uv_h: u32 = (frame.height + 1) / 2;
                        const s1: u32 = if (cpu.strides[1] >= uv_w * 4) cpu.strides[1] else uv_w * 4;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width * 2) return;
                        if (cpu.planes[1].len < @as(usize, s1) * (uv_h - 1) + uv_w * 4) return;

                        const y_srv = self.cpu_vid_p0.ensure(dev, frame.width, frame.height, DXGI_FORMAT_R16_UNORM) orelse return;
                        const uv_srv = self.cpu_vid_p1.ensure(dev, uv_w, uv_h, DXGI_FORMAT_R16G16_UNORM) orelse return;
                        ctxUpdateSubresource(ctx, self.cpu_vid_p0.tex.?, null, cpu.planes[0].ptr, s0);
                        ctxUpdateSubresource(ctx, self.cpu_vid_p1.tex.?, null, cpu.planes[1].ptr, s1);

                        vc.mode = 3;
                        vc.p010_scale = 65535.0 / 64.0;
                        _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
                        const srvs = [2]?*ComObj{ y_srv, uv_srv };
                        ctxPsSetSrvs(ctx, 0, &srvs);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind);
                    },
                    .rgba8, .bgra8 => {
                        if (cpu.planes[0].len == 0) return;
                        const s0: u32 = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width * 4) return;
                        const fmt = if (cpu.format == .bgra8) DXGI_FORMAT_B8G8R8A8_UNORM else DXGI_FORMAT_R8G8B8A8_UNORM;
                        const srv = self.cpu_vid_p0.ensure(dev, frame.width, frame.height, fmt) orelse return;
                        ctxUpdateSubresource(ctx, self.cpu_vid_p0.tex.?, null, cpu.planes[0].ptr, s0);

                        vc.mode = 1;
                        _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
                        const srvs = [2]?*ComObj{ srv, null };
                        ctxPsSetSrvs(ctx, 0, &srvs);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind);
                    },
                    .rgba16f => {
                        if (cpu.planes[0].len == 0) return;
                        const s0: u32 = if (cpu.strides[0] >= frame.width * 8) cpu.strides[0] else frame.width * 8;
                        if (cpu.planes[0].len < @as(usize, s0) * (frame.height - 1) + frame.width * 8) return;
                        const srv = self.cpu_vid_p0.ensure(dev, frame.width, frame.height, DXGI_FORMAT_R16G16B16A16_FLOAT) orelse return;
                        ctxUpdateSubresource(ctx, self.cpu_vid_p0.tex.?, null, cpu.planes[0].ptr, s0);

                        vc.mode = 1;
                        _ = writeConstBuf(ctx, self.cb_vid.?, VideoCbuf, &vc);
                        const srvs = [2]?*ComObj{ srv, null };
                        ctxPsSetSrvs(ctx, 0, &srvs);
                        ctxDraw(ctx, 6, 0);
                        ctxPsSetSrvs(ctx, 0, &unbind);
                    },
                }
            },
            else => {},
        }
    }

    fn releaseDxgiEvicted(evicted: *ext.ImportCache(CachedDxgi).Evicted) void {
        for (evicted.slice()) |h| h.close();
        evicted.len = 0;
    }

    fn sweepDxgiCache(self: *NativeD3d112D, reg: *ext.ExternalTextureRegistry) void {
        var evicted: ext.ImportCache(CachedDxgi).Evicted = .{};
        self.dxgi_cache.sweep(reg, 0, ext.nowNs(reg), &evicted);
        releaseDxgiEvicted(&evicted);
    }

    /// Opens a shared DXGI texture with its shader resource views, reusing the per-`buffer_key`
    /// cache so steady-state playback performs `AcquireSync -> Draw -> ReleaseSync` only.
    fn resolveDxgiCached(
        self: *NativeD3d112D,
        dev: *ComObj,
        reg: ?*ext.ExternalTextureRegistry,
        stream: ext.ExternalStreamId,
        frame: ext.ExternalFrame,
        dx: @FieldType(ext.PlatformBuffer, "dxgi_shared"),
    ) ?struct { handle: CachedDxgi, cached: bool } {
        const desc = ext.ImportDesc{ .width = frame.width, .height = frame.height, .format = dx.format };
        const key: ?ext.ImportKey = if (reg != null) blk: {
            var evicted: ext.ImportCache(CachedDxgi).Evicted = .{};
            const k = self.dxgi_cache.beginFrame(stream, frame, 0, &evicted);
            releaseDxgiEvicted(&evicted);
            break :blk k;
        } else null;

        if (reg) |r| {
            if (key) |k| {
                if (self.dxgi_cache.lookup(k, desc, ext.nowNs(r))) |e| {
                    if (e.handle.srvs[0] == null and !ensureDxgiSrvs(dev, &e.handle)) return null;
                    return .{ .handle = e.handle, .cached = true };
                }
            }
        }

        const opened = OpenedDxgi.open(dev, dx.handle, dx.keyed_mutex) orelse return null;
        const tdesc = tex2dGetDesc(opened.tex);
        var handle = CachedDxgi{
            .opened = opened,
            .kind = if (dx.format == .p010 or tdesc.Format == DXGI_FORMAT_P010)
                .p010
            else if (dx.format == .nv12 or tdesc.Format == DXGI_FORMAT_NV12)
                .nv12
            else
                .rgba,
        };
        if (!ensureDxgiSrvs(dev, &handle)) {
            handle.close();
            return null;
        }
        if (reg) |r| {
            if (key) |k| {
                var evicted: ext.ImportCache(CachedDxgi).Evicted = .{};
                self.dxgi_cache.insert(.{ .key = k, .desc = desc, .last_hit_ns = ext.nowNs(r), .handle = handle }, &evicted);
                releaseDxgiEvicted(&evicted);
                return .{ .handle = handle, .cached = true };
            }
        }
        return .{ .handle = handle, .cached = false };
    }

    fn ensureDxgiSrvs(dev: *ComObj, handle: *CachedDxgi) bool {
        if (handle.srvs[0] != null) return true;
        const y_desc = D3D11_SHADER_RESOURCE_VIEW_DESC{
            .Format = if (handle.kind == .p010) DXGI_FORMAT_R16_UNORM else DXGI_FORMAT_R8_UNORM,
            .ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D,
            .u0 = 0,
            .u1 = 1,
        };
        const uv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC{
            .Format = if (handle.kind == .p010) DXGI_FORMAT_R16G16_UNORM else DXGI_FORMAT_R8G8_UNORM,
            .ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D,
            .u0 = 0,
            .u1 = 1,
        };
        if (handle.kind == .rgba) {
            handle.srvs[0] = devCreateSrv(dev, handle.opened.tex, null) orelse return false;
            return true;
        }
        handle.srvs[0] = devCreateSrv(dev, handle.opened.tex, &y_desc) orelse return false;
        handle.srvs[1] = devCreateSrv(dev, handle.opened.tex, &uv_desc) orelse {
            comRelease(handle.srvs[0]);
            handle.srvs[0] = null;
            return false;
        };
        return true;
    }

    pub fn stageDxgiSharedSubRect(
        self: *NativeD3d112D,
        dx: @FieldType(ext.PlatformBuffer, "dxgi_shared"),
        cs: geom.ColorSpace,
        pipeline: geom.ColorPipeline,
        w: u32,
        h: u32,
        sub: color_mod.SubRect,
        want_f16: bool,
        dst_bytes: []u8,
    ) bool {
        return self.stageDxgiSharedSubRectFor(null, .invalid, dx, cs, pipeline, w, h, sub, want_f16, dst_bytes);
    }

    pub fn stageDxgiSharedSubRectFor(
        self: *NativeD3d112D,
        reg: ?*ext.ExternalTextureRegistry,
        stream: ext.ExternalStreamId,
        dx: @FieldType(ext.PlatformBuffer, "dxgi_shared"),
        cs: geom.ColorSpace,
        pipeline: geom.ColorPipeline,
        w: u32,
        h: u32,
        sub: color_mod.SubRect,
        want_f16: bool,
        dst_bytes: []u8,
    ) bool {
        const bpp: usize = if (want_f16) 8 else 4;
        if (w == 0 or h == 0 or sub.w == 0 or sub.h == 0 or dst_bytes.len < @as(usize, sub.w) * @as(usize, sub.h) * bpp) return false;
        const dev = self.dev orelse return false;
        const ctx = self.ctx orelse return false;

        const frame: ext.ExternalFrame = .{ .width = w, .height = h, .buffer = .{ .dxgi_shared = dx } };
        const res = self.resolveDxgiCached(dev, reg, stream, frame, dx) orelse return false;
        defer if (!res.cached) res.handle.close();
        const opened = res.handle.opened;
        if (!opened.acquire()) return false;
        defer {
            ctxFlush(ctx);
            opened.releaseSync();
        }

        const tdesc = tex2dGetDesc(opened.tex);
        const st_desc = D3D11_TEXTURE2D_DESC{
            .Width = tdesc.Width,
            .Height = tdesc.Height,
            .Format = tdesc.Format,
            .Usage = D3D11_USAGE_STAGING,
            .BindFlags = 0,
            .CPUAccessFlags = D3D11_CPU_ACCESS_READ,
        };
        const st = devCreateTexture2D(dev, &st_desc, null) orelse return false;
        defer comRelease(st);

        ctxCopyResource(ctx, st, opened.tex);
        const mapped = ctxMap(ctx, st, D3D11_MAP_READ) orelse return false;
        defer ctxUnmap(ctx, st);

        const base: [*]const u8 = @ptrCast(mapped.pData.?);
        const pitch = mapped.RowPitch;

        const cpu: ext.CpuPlanes = if (tdesc.Format == DXGI_FORMAT_P010 or dx.format == .p010) blk: {
            const y_len = @as(usize, pitch) * @as(usize, tdesc.Height);
            const uv_h = (@as(usize, h) + 1) / 2;
            const uv_len = @as(usize, pitch) * uv_h;
            break :blk .{
                .planes = .{ base[0..y_len], (base + y_len)[0..uv_len] },
                .strides = .{ pitch, pitch },
                .format = .p010,
            };
        } else if (tdesc.Format == DXGI_FORMAT_NV12 or dx.format == .nv12) blk: {
            const y_len = @as(usize, pitch) * @as(usize, tdesc.Height);
            const uv_h = (@as(usize, h) + 1) / 2;
            const uv_len = @as(usize, pitch) * uv_h;
            break :blk .{
                .planes = .{ base[0..y_len], (base + y_len)[0..uv_len] },
                .strides = .{ pitch, pitch },
                .format = .nv12,
            };
        } else if (tdesc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT or dx.format == .rgba16f) blk: {
            const len = @as(usize, pitch) * @as(usize, tdesc.Height);
            break :blk .{
                .planes = .{ base[0..len], &.{} },
                .strides = .{ pitch, 0 },
                .format = .rgba16f,
            };
        } else blk: {
            const len = @as(usize, pitch) * @as(usize, tdesc.Height);
            const is_bgra = (tdesc.Format == DXGI_FORMAT_B8G8R8A8_UNORM or dx.format == .bgra8);
            break :blk .{
                .planes = .{ base[0..len], &.{} },
                .strides = .{ pitch, 0 },
                .format = if (is_bgra) .bgra8 else .rgba8,
            };
        };

        return if (want_f16)
            color_mod.stageCpuSubRectToRgba16f(cpu, cs, pipeline, w, h, sub, dst_bytes)
        else
            color_mod.stageCpuSubRectToRgba(cpu, cs, pipeline, w, h, sub, dst_bytes);
    }

    /// Optical `.inline_dl` fallback staging for shared DXGI `NV12` / `P010` / `BGRA8` / `RGBA8` / `RGBA16F` textures.
    pub fn stageDxgiSharedToRgba(
        self: *NativeD3d112D,
        dx: @FieldType(ext.PlatformBuffer, "dxgi_shared"),
        cs: geom.ColorSpace,
        w: u32,
        h: u32,
        dst_rgba: []u8,
        _: *const fn (ext.CpuPlanes, geom.ColorSpace, u32, u32, []u8) bool,
    ) bool {
        return self.stageDxgiSharedSubRect(dx, cs, .srgb, w, h, .{ .x = 0, .y = 0, .w = w, .h = h }, false, dst_rgba);
    }
};

// ---- Cross-Platform Unit Tests ----------------------------------------------

test "D3D11 ABI layout, HLSL SM 5.0 shader sources, and dirty-tile CopySubresourceRegion box clipping" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrawCbuf));
    try std.testing.expectEqual(@as(usize, 464), @sizeOf(BlurCbuf));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(VideoCbuf));

    try std.testing.expect(std.mem.find(u8, kD3d112dHlsl, "StructuredBuffer<ZrGpuPrim> g_prims : register(t1);") != null);
    try std.testing.expect(std.mem.find(u8, kD3d112dHlsl, "StructuredBuffer<ZrGpuClip> g_clips : register(t2);") != null);
    try std.testing.expect(std.mem.find(u8, kD3d11BlurHlsl, "float4 u_taps[25];") != null);
    try std.testing.expect(std.mem.find(u8, kD3d11VideoHlsl, "vidRRectCov") != null);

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
    const clipped = computeD3d11CopyBox(tile, 256, 128, 320, 200).?;
    try std.testing.expectEqual(@as(u32, 212), clipped.dst_x);
    try std.testing.expectEqual(@as(u32, 108), clipped.dst_y);
    try std.testing.expectEqual(@as(u32, 76), clipped.box.left);
    try std.testing.expectEqual(@as(u32, 8), clipped.box.top);
    try std.testing.expectEqual(@as(u32, 76 + 108), clipped.box.right);
    try std.testing.expectEqual(@as(u32, 8 + 48), clipped.box.bottom);
}

test "P3: D3D11 HRESULT mapping and mock ID3D11Device GetDeviceRemovedReason detection" {
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, mapHResultToPresentError(DXGI_ERROR_DEVICE_REMOVED));
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, mapHResultToPresentError(DXGI_ERROR_DEVICE_RESET));
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, mapHResultToPresentError(DXGI_ERROR_DEVICE_HUNG));
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, mapHResultToPresentError(DXGI_ERROR_DRIVER_INTERNAL_ERROR));
    try std.testing.expectEqual(scheduler.PresentError.SwapchainOutOfDate, mapHResultToPresentError(DXGI_ERROR_INVALID_CALL));
    try std.testing.expectEqual(scheduler.PresentError.PresentFailed, mapHResultToPresentError(@bitCast(@as(u32, 0x80070057))));

    const Mock = struct {
        var forced_reason: i32 = DXGI_ERROR_DEVICE_RESET;
        fn getDeviceRemovedReason(_: *ComObj) callconv(win_cc) i32 {
            return forced_reason;
        }
    };
    var vtbl: [42]*const anyopaque = @splat(@ptrCast(&Mock.getDeviceRemovedReason));
    vtbl[39] = @ptrCast(&Mock.getDeviceRemovedReason);
    var mock_dev = ComObj{ .vtbl = &vtbl };

    var d: NativeD3d112D = .{ .dev = &mock_dev };
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, d.lastPresentError());

    Mock.forced_reason = S_OK;
    d.last_hr = DXGI_ERROR_INVALID_CALL;
    try std.testing.expectEqual(scheduler.PresentError.SwapchainOutOfDate, d.lastPresentError());

    d.dev = null;
    d.last_hr = S_OK;
    try std.testing.expectEqual(scheduler.PresentError.DeviceLost, d.lastPresentError());
}

test "Issue #47: DxgiWindowSwapchain ABI, defaults, and lifecycle guards" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(DXGI_SWAP_CHAIN_DESC1));
    const opts: DxgiSwapchainOptions = .{};
    try std.testing.expectEqual(DXGI_FORMAT_B8G8R8A8_UNORM, opts.format);
    try std.testing.expectEqual(@as(u32, 2), opts.buffer_count);
    try std.testing.expect(opts.flip_discard);

    var dummy: u8 = 0;
    try std.testing.expectError(error.InvalidDimensions, DxgiWindowSwapchain.init(&dummy, &dummy, 0, 100, opts));
    if (comptime builtin.target.os.tag != .windows) {
        try std.testing.expectError(error.UnsupportedBackend, DxgiWindowSwapchain.init(&dummy, &dummy, 100, 100, opts));
    }

    var sc: DxgiWindowSwapchain = .{};
    try std.testing.expectError(error.InvalidDimensions, sc.resize(0, 100));
    try std.testing.expectError(error.SwapchainOutOfDate, sc.resize(100, 100));
    sc.deinit();
}

test "Task 1a: DirectComposition vtable slots, DXGI_SWAP_CHAIN_DESC1, and NativeD3d11Backing target matching" {
    try std.testing.expectEqual(@as(usize, 15), IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_HWND);
    try std.testing.expectEqual(@as(usize, 24), IDXGIFACTORY2_CREATE_SWAPCHAIN_FOR_COMPOSITION);
    try std.testing.expectEqual(@as(usize, 3), IDCOMP_DEVICE_COMMIT);
    try std.testing.expectEqual(@as(usize, 6), IDCOMP_DEVICE_CREATE_TARGET_FOR_HWND);
    try std.testing.expectEqual(@as(usize, 7), IDCOMP_DEVICE_CREATE_VISUAL);
    try std.testing.expectEqual(@as(usize, 3), IDCOMP_TARGET_SET_ROOT);
    try std.testing.expectEqual(@as(usize, 15), IDCOMP_VISUAL_SET_CONTENT);

    const opaque_desc = buildSwapchainDesc1(1280, 720, .{ .premultiplied_alpha = false, .allow_tearing = true });
    try std.testing.expectEqual(DXGI_SCALING_STRETCH, opaque_desc.Scaling);
    try std.testing.expectEqual(DXGI_SWAP_EFFECT_FLIP_DISCARD, opaque_desc.SwapEffect);
    try std.testing.expectEqual(DXGI_ALPHA_MODE_IGNORE, opaque_desc.AlphaMode);
    try std.testing.expectEqual(DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, opaque_desc.Flags);

    const comp_desc = buildSwapchainDesc1(640, 480, .{ .premultiplied_alpha = true, .allow_tearing = true });
    try std.testing.expectEqual(DXGI_SCALING_STRETCH, comp_desc.Scaling);
    try std.testing.expectEqual(DXGI_SWAP_EFFECT_FLIP_DISCARD, comp_desc.SwapEffect);
    try std.testing.expectEqual(DXGI_ALPHA_MODE_PREMULTIPLIED, comp_desc.AlphaMode);
    try std.testing.expectEqual(@as(u32, 0), comp_desc.Flags);

    // Reverse-order COM release verification (visual -> target -> device -> swapchain).
    const Tracker = struct {
        var order: [4]u8 = .{ 0, 0, 0, 0 };
        var count: usize = 0;
        fn rel1(_: *ComObj) callconv(win_cc) u32 {
            order[count] = 1;
            count += 1;
            return 0;
        }
        fn rel2(_: *ComObj) callconv(win_cc) u32 {
            order[count] = 2;
            count += 1;
            return 0;
        }
        fn rel3(_: *ComObj) callconv(win_cc) u32 {
            order[count] = 3;
            count += 1;
            return 0;
        }
        fn rel4(_: *ComObj) callconv(win_cc) u32 {
            order[count] = 4;
            count += 1;
            return 0;
        }
    };
    Tracker.count = 0;
    var v1: [3]*const anyopaque = .{ @ptrCast(&Tracker.rel1), @ptrCast(&Tracker.rel1), @ptrCast(&Tracker.rel1) };
    var v2: [3]*const anyopaque = .{ @ptrCast(&Tracker.rel2), @ptrCast(&Tracker.rel2), @ptrCast(&Tracker.rel2) };
    var v3: [3]*const anyopaque = .{ @ptrCast(&Tracker.rel3), @ptrCast(&Tracker.rel3), @ptrCast(&Tracker.rel3) };
    var v4: [3]*const anyopaque = .{ @ptrCast(&Tracker.rel4), @ptrCast(&Tracker.rel4), @ptrCast(&Tracker.rel4) };
    var obj_vis = ComObj{ .vtbl = &v1 };
    var obj_tgt = ComObj{ .vtbl = &v2 };
    var obj_dev = ComObj{ .vtbl = &v3 };
    var obj_sc = ComObj{ .vtbl = &v4 };
    var hwnd_a: u8 = 0;
    var hwnd_b: u8 = 0;

    var backing: NativeD3d11Backing = .{
        .window_swapchain = .{
            .swapchain = &obj_sc,
            .hwnd = &hwnd_a,
            .transparent = true,
            .dcomp_dev = &obj_dev,
            .dcomp_target = &obj_tgt,
            .dcomp_visual = &obj_vis,
            .width = 320,
            .height = 240,
        },
    };
    try std.testing.expect(backing.matchesWindowTarget(.{ .hwnd = &hwnd_a, .transparent = true }));
    try std.testing.expect(!backing.matchesWindowTarget(.{ .hwnd = &hwnd_a, .transparent = false }));
    try std.testing.expect(!backing.matchesWindowTarget(.{ .hwnd = &hwnd_b, .transparent = true }));

    backing.destroyAll();
    try std.testing.expect(backing.window_swapchain == null);
    try std.testing.expectEqual(@as(usize, 4), Tracker.count);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &Tracker.order);
}

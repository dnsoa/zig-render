//! Shared Apple Metal FFI bridge (`native/metal_present.m` & `native/metal_native.m`).
//!
//! Eliminates duplicated `ZrMetal*` extern structs, quad collection, offscreen
//! readback, and `TestIosurface` wrappers between Impeller and Native backends.

const std = @import("std");
const builtin = @import("builtin");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const scheduler = @import("../core/scheduler.zig");
const color = @import("../core/color.zig");

pub const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;

pub const ZrMetalCopyRegion = extern struct {
    src_x: c_int = 0,
    src_y: c_int = 0,
    dst_x: c_int = 0,
    dst_y: c_int = 0,
    copy_w: c_int = 0,
    copy_h: c_int = 0,
};

pub const ZrMetalVideoQuad = extern struct {
    iosurface: ?*anyopaque = null,
    cpu_plane0: ?[*]const u8 = null,
    cpu_plane1: ?[*]const u8 = null,
    stride0: u32 = 0,
    stride1: u32 = 0,
    tex_w: u32 = 0,
    tex_h: u32 = 0,
    format: c_int = 0,
    color_matrix: c_int = 0,
    full_range: c_int = 0,
    rotation: c_int = 0,
    mirror_x: c_int = 0,
    sampling_nearest: c_int = 0,
    dst_x: f32 = 0,
    dst_y: f32 = 0,
    dst_w: f32 = 0,
    dst_h: f32 = 0,
    clip_x: f32 = 0,
    clip_y: f32 = 0,
    clip_w: f32 = 0,
    clip_h: f32 = 0,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
};

pub extern fn zrMetalPoolPush() ?*anyopaque;
pub extern fn zrMetalPoolPop(pool: ?*anyopaque) void;
pub extern fn zrMetalOffscreenCreate(width: c_int, height: c_int) ?*anyopaque;
pub extern fn zrMetalOffscreenRelease(drawable: ?*anyopaque) void;
pub extern fn zrMetalOffscreenReadRgba(drawable: ?*anyopaque, out_rgba: [*]u8, width: c_int, height: c_int) c_int;
pub extern fn zrMetalBackingCreate() ?*anyopaque;
pub extern fn zrMetalBackingDestroy(backing: ?*anyopaque) void;
pub extern fn zrMetalBackingInvalidate(backing: ?*anyopaque, keep_w: c_int, keep_h: c_int) void;
pub extern fn zrMetalBackingIsValid(backing: ?*anyopaque, full_w: c_int, full_h: c_int) c_int;
pub extern fn zrMetalBackingLastStatus(backing: ?*anyopaque) c_int;
pub extern fn zrMetalSeedDrawableCreate(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
) ?*anyopaque;
pub extern fn zrMetalTileDrawableCreate(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    tile_w: c_int,
    tile_h: c_int,
    regions: [*]const ZrMetalCopyRegion,
    region_count: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
) ?*anyopaque;
pub extern fn zrMetalPresentVideoOnly(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: [*]const ZrMetalVideoQuad,
    quad_count: c_int,
) c_int;
pub extern fn zrMetalStageIosurfaceToRgba(
    iosurface: *anyopaque,
    format: c_int,
    color_matrix: c_int,
    full_range: c_int,
    dst_rgba: [*]u8,
    dst_w: u32,
    dst_h: u32,
) c_int;
pub extern fn zrIosurfaceCreateNv12(
    width: u32,
    height: u32,
    y_src: ?[*]const u8,
    y_stride: u32,
    uv_src: ?[*]const u8,
    uv_stride: u32,
) ?*anyopaque;
pub extern fn zrIosurfaceCreateBgra(
    width: u32,
    height: u32,
    bgra_src: ?[*]const u8,
    src_stride: u32,
) ?*anyopaque;
pub extern fn zrIosurfaceRelease(iosurface: ?*anyopaque) void;

pub fn formatToMetalCode(fmt: ext.BufferFormat) c_int {
    return switch (fmt) {
        .rgba8 => 0,
        .bgra8 => 1,
        .nv12 => 2,
    };
}

pub fn collectMetalQuads(
    slots: []const compositor.PlannedExternalSlot,
    paint_scale: f32,
    window_id: u32,
    frame_seq: u64,
    ext_reg: ?*ext.ExternalTextureRegistry,
    out_quads: *[compositor.MAX_PRESENT_UNDERLAY_SLOTS]ZrMetalVideoQuad,
) usize {
    const reg = ext_reg orelse return 0;
    const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;
    var count: usize = 0;

    for (slots) |es| {
        if (es.mode != .present_underlay) continue;
        if (count >= out_quads.len) break;
        const acq = reg.acquireForPresent(es.cmd.stream, window_id, frame_seq) orelse continue;
        const frame = acq.frame;

        var q = ZrMetalVideoQuad{
            .tex_w = frame.width,
            .tex_h = frame.height,
            .color_matrix = if (frame.color_space.matrix == .bt601) 1 else 0,
            .full_range = if (frame.color_space.range == .full) 1 else 0,
            .rotation = @intCast(@backingInt(es.cmd.rotation)),
            .mirror_x = if (es.cmd.mirror_x) 1 else 0,
            .sampling_nearest = if (es.cmd.sampling == .nearest) 1 else 0,
            .dst_x = es.world_rect.x * scale,
            .dst_y = es.world_rect.y * scale,
            .dst_w = es.world_rect.w * scale,
            .dst_h = es.world_rect.h * scale,
            .clip_x = es.clip_rrect.rect.x * scale,
            .clip_y = es.clip_rrect.rect.y * scale,
            .clip_w = es.clip_rrect.rect.w * scale,
            .clip_h = es.clip_rrect.rect.h * scale,
            .radii = .{
                es.clip_rrect.radii.top_left * scale,
                es.clip_rrect.radii.top_right * scale,
                es.clip_rrect.radii.bottom_right * scale,
                es.clip_rrect.radii.bottom_left * scale,
            },
        };

        switch (frame.buffer) {
            .iosurface => |ios| {
                q.iosurface = ios.surface;
                q.format = formatToMetalCode(ios.format);
            },
            .cpu => |cpu| {
                if (cpu.planes[0].len == 0) continue;
                q.cpu_plane0 = cpu.planes[0].ptr;
                q.cpu_plane1 = if (cpu.planes[1].len > 0) cpu.planes[1].ptr else null;
                q.stride0 = cpu.strides[0];
                q.stride1 = cpu.strides[1];
                q.format = formatToMetalCode(cpu.format);
            },
            else => continue,
        }
        out_quads[count] = q;
        count += 1;
    }
    return count;
}

pub const OffscreenTarget = struct {
    handle: ?*anyopaque = null,
    width: u32 = 0,
    height: u32 = 0,

    pub fn initMetal(width: u32, height: u32) !OffscreenTarget {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const h = zrMetalOffscreenCreate(@intCast(width), @intCast(height)) orelse return error.MetalOffscreenInitFailed;
        return .{ .handle = h, .width = width, .height = height };
    }

    pub fn deinit(self: *OffscreenTarget) void {
        if (comptime is_apple_metal) {
            if (self.handle) |h| zrMetalOffscreenRelease(h);
        }
        self.* = .{};
    }

    pub fn presentTarget(self: *const OffscreenTarget) scheduler.PresentTarget {
        return .{ .metal_offscreen = self.handle.? };
    }

    pub fn readRgba(self: *const OffscreenTarget, out_rgba: []u8) bool {
        if (comptime !is_apple_metal) return false;
        const h = self.handle orelse return false;
        const need = @as(usize, self.width) * @as(usize, self.height) * 4;
        if (out_rgba.len < need) return false;
        return zrMetalOffscreenReadRgba(h, out_rgba.ptr, @intCast(self.width), @intCast(self.height)) != 0;
    }
};

pub const TestIosurface = struct {
    handle: ?*anyopaque = null,

    pub fn initNv12(width: u32, height: u32, y_plane: []const u8, y_stride: u32, uv_plane: []const u8, uv_stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateNv12(width, height, y_plane.ptr, y_stride, uv_plane.ptr, uv_stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn initBgra(width: u32, height: u32, bgra: []const u8, stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateBgra(width, height, bgra.ptr, stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn deinit(self: *TestIosurface) void {
        if (comptime is_apple_metal) {
            if (self.handle) |h| zrIosurfaceRelease(h);
        }
        self.handle = null;
    }
};

pub const CopyRegion = ZrMetalCopyRegion;
pub const VideoQuad = ZrMetalVideoQuad;
pub const poolPush = zrMetalPoolPush;
pub const poolPop = zrMetalPoolPop;
pub const offscreenCreate = zrMetalOffscreenCreate;
pub const offscreenRelease = zrMetalOffscreenRelease;
pub const offscreenReadRgba = zrMetalOffscreenReadRgba;
pub const backingCreate = zrMetalBackingCreate;
pub const backingDestroy = zrMetalBackingDestroy;
pub const backingInvalidate = zrMetalBackingInvalidate;
pub const backingIsValid = zrMetalBackingIsValid;
pub const seedDrawableCreate = zrMetalSeedDrawableCreate;
pub const tileDrawableCreate = zrMetalTileDrawableCreate;
pub const presentVideoOnly = zrMetalPresentVideoOnly;
pub const stageIosurfaceToRgba = zrMetalStageIosurfaceToRgba;
pub const iosurfaceCreateNv12 = zrIosurfaceCreateNv12;
pub const iosurfaceCreateBgra = zrIosurfaceCreateBgra;
pub const iosurfaceRelease = zrIosurfaceRelease;
pub const formatCode = formatToMetalCode;
pub const convertNv12Cpu = color.convertNv12ToRgbaCpu;
pub const collectQuads = collectMetalQuads;

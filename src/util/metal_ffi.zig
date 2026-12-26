//! Shared Apple Metal FFI bridge (`native/metal_present.m` & `native/metal_native.m`).
//!
//! Eliminates duplicated `ZrMetal*` extern structs, quad collection, offscreen
//! readback, and `TestIosurface` wrappers between Impeller and Native backends.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const scheduler = @import("../core/scheduler.zig");
const color = @import("../core/color.zig");

pub const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
pub const MAX_VIDEO_QUADS: usize = compositor.MAX_PRESENT_UNDERLAY_SLOTS * compositor.MAX_UNDERLAY_CLIPS + compositor.MAX_PRESENT_OVERLAY_SLOTS;

pub const ZrMetalCopyRegion = extern struct {
    src_x: c_int = 0,
    src_y: c_int = 0,
    dst_x: c_int = 0,
    dst_y: c_int = 0,
    copy_w: c_int = 0,
    copy_h: c_int = 0,
};

pub const ZrLockedIosurface = extern struct {
    plane0: ?[*]const u8 = null,
    plane1: ?[*]const u8 = null,
    stride0: u32 = 0,
    stride1: u32 = 0,
    width: u32 = 0,
    height: u32 = 0,
    plane_count: u32 = 0,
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
    src_primaries: c_int = 0,
    src_transfer: c_int = 0,
    dst_primaries: c_int = 0,
    dst_transfer: c_int = 0,
    sdr_white_nits: f32 = 203.0,
    max_headroom: f32 = 1.0,
    dst_x: f32 = 0,
    dst_y: f32 = 0,
    dst_w: f32 = 0,
    dst_h: f32 = 0,
    clip_x: f32 = 0,
    clip_y: f32 = 0,
    clip_w: f32 = 0,
    clip_h: f32 = 0,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    stream_id: u64 = 0,
    buffer_key: u64 = 0,
    now_ns: u64 = 0,
    alpha_layout: c_int = 0,
    blend_mode: c_int = 0,
    is_overlay: c_int = 0,
    _pad_alpha: c_int = 0,
    rgb_rect: [4]f32 = .{ 0, 0, 1, 1 },
    alpha_rect: [4]f32 = .{ 0, 0, 1, 1 },
};

comptime {
    if (@sizeOf(*anyopaque) == 8) {
        std.debug.assert(@sizeOf(ZrMetalVideoQuad) == 208);
    }
}

pub extern fn zrMetalPoolPush() ?*anyopaque;
pub extern fn zrMetalPoolPop(pool: ?*anyopaque) void;
pub extern fn zrMetalOffscreenCreate(width: c_int, height: c_int) ?*anyopaque;
pub extern fn zrMetalOffscreenCreateWithFormat(width: c_int, height: c_int, out_fmt: c_int) ?*anyopaque;
pub extern fn zrMetalOffscreenRelease(drawable: ?*anyopaque) void;
pub extern fn zrMetalOffscreenReadRgba(drawable: ?*anyopaque, out_rgba: [*]u8, width: c_int, height: c_int) c_int;
pub extern fn zrMetalOffscreenReadRaw(drawable: ?*anyopaque, out_bytes: [*]u8, width: c_int, height: c_int) c_int;
pub extern fn zrMetalBackingCreate() ?*anyopaque;
pub extern fn zrMetalBackingDestroy(backing: ?*anyopaque) void;
pub extern fn zrMetalBackingInvalidate(backing: ?*anyopaque, keep_w: c_int, keep_h: c_int) void;
pub extern fn zrMetalBackingIsValid(backing: ?*anyopaque, full_w: c_int, full_h: c_int) c_int;
pub extern fn zrMetalBackingIsValidForMode(backing: ?*anyopaque, full_w: c_int, full_h: c_int, linear_mode: c_int) c_int;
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
pub extern fn zrMetalSeedDrawableCreateWithPipeline(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
    dst_primaries: c_int,
    dst_transfer: c_int,
    sdr_white_nits: f32,
    max_headroom: f32,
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
pub extern fn zrMetalTileDrawableCreateWithPipeline(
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
    dst_primaries: c_int,
    dst_transfer: c_int,
    sdr_white_nits: f32,
    max_headroom: f32,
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
pub extern fn zrIosurfaceLockPlanes(iosurface: *anyopaque, out_info: *ZrLockedIosurface) c_int;
pub extern fn zrIosurfaceUnlockPlanes(iosurface: *anyopaque) void;
pub extern fn zrIosurfaceCreateNv12(
    width: u32,
    height: u32,
    y_src: ?[*]const u8,
    y_stride: u32,
    uv_src: ?[*]const u8,
    uv_stride: u32,
) ?*anyopaque;
pub extern fn zrIosurfaceCreateP010(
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
pub extern fn zrIosurfaceCreateRgba16f(
    width: u32,
    height: u32,
    rgba16f_src: ?[*]const u8,
    src_stride: u32,
) ?*anyopaque;
pub extern fn zrIosurfaceRelease(iosurface: ?*anyopaque) void;
pub extern fn zrIosurfaceIsInUse(iosurface: ?*anyopaque) c_int;
pub extern fn zrIosurfaceGetId(iosurface: ?*anyopaque) u64;

pub const ZrMetalStreamAliveFn = *const fn (ctx: ?*anyopaque, stream_id: u64) callconv(.c) c_int;
pub extern fn zrMetalIosurfaceCacheSweep(now_ns: u64, is_alive_fn: ?ZrMetalStreamAliveFn, ctx: ?*anyopaque) void;
pub extern fn zrMetalIosurfaceCacheEvictStream(stream_id: u64) void;
pub extern fn zrMetalIosurfaceCacheReset() void;
pub extern fn zrMetalIosurfaceCacheCreatedCount() u64;
pub extern fn zrMetalIosurfaceCacheEntryCount() u32;

pub fn formatToMetalCode(fmt: ext.BufferFormat) c_int {
    return switch (fmt) {
        .rgba8 => 0,
        .bgra8 => 1,
        .nv12 => 2,
        .p010 => 3,
        .rgba16f => 4,
    };
}

pub fn stageIosurfaceSubRect(
    iosurface: *anyopaque,
    fmt: ext.BufferFormat,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    sub: color.SubRect,
    dst_rgba: []u8,
) bool {
    if (comptime !is_apple_metal) return false;
    var locked: ZrLockedIosurface = .{};
    if (zrIosurfaceLockPlanes(iosurface, &locked) == 0) return false;
    defer zrIosurfaceUnlockPlanes(iosurface);
    const p0 = locked.plane0 orelse return false;
    const len0 = @as(usize, locked.stride0) * @as(usize, locked.height);
    var planes: [2][]const u8 = .{ p0[0..len0], &.{} };
    if (locked.plane_count >= 2) {
        const p1 = locked.plane1 orelse return false;
        const uv_h = (locked.height + 1) / 2;
        planes[1] = p1[0 .. @as(usize, locked.stride1) * @as(usize, uv_h)];
    }
    const cpu = ext.CpuPlanes{
        .format = fmt,
        .planes = planes,
        .strides = .{ locked.stride0, locked.stride1 },
    };
    return color.stageCpuSubRectToRgba(cpu, cs, pipeline, locked.width, locked.height, sub, dst_rgba);
}

pub fn stageIosurfaceSubRect16f(
    iosurface: *anyopaque,
    fmt: ext.BufferFormat,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    sub: color.SubRect,
    dst_f16_bytes: []u8,
) bool {
    if (comptime !is_apple_metal) return false;
    var locked: ZrLockedIosurface = .{};
    if (zrIosurfaceLockPlanes(iosurface, &locked) == 0) return false;
    defer zrIosurfaceUnlockPlanes(iosurface);
    const p0 = locked.plane0 orelse return false;
    const len0 = @as(usize, locked.stride0) * @as(usize, locked.height);
    var planes: [2][]const u8 = .{ p0[0..len0], &.{} };
    if (locked.plane_count >= 2) {
        const p1 = locked.plane1 orelse return false;
        const uv_h = (locked.height + 1) / 2;
        planes[1] = p1[0 .. @as(usize, locked.stride1) * @as(usize, uv_h)];
    }
    const cpu = ext.CpuPlanes{
        .format = fmt,
        .planes = planes,
        .strides = .{ locked.stride0, locked.stride1 },
    };
    return color.stageCpuSubRectToRgba16f(cpu, cs, pipeline, locked.width, locked.height, sub, dst_f16_bytes);
}

fn awakeNowNs(io: std.Io) u64 {
    const ns = std.Io.Clock.awake.now(io).nanoseconds;
    return if (ns > 0) @intCast(ns) else 1;
}

fn metalStreamAliveCallback(ctx: ?*anyopaque, stream_id_raw: u64) callconv(.c) c_int {
    const reg: *ext.ExternalTextureRegistry = @ptrCast(@alignCast(ctx orelse return 0));
    return if (reg.isStreamAlive(@fromBackingInt(stream_id_raw))) 1 else 0;
}

pub fn sweepIosurfaceCache(ext_reg: ?*ext.ExternalTextureRegistry, now_ns: u64) void {
    if (comptime !is_apple_metal) return;
    if (ext_reg) |reg| {
        zrMetalIosurfaceCacheSweep(now_ns, &metalStreamAliveCallback, reg);
    } else {
        zrMetalIosurfaceCacheSweep(now_ns, null, null);
    }
}

pub fn resetIosurfaceCache() void {
    if (comptime !is_apple_metal) return;
    zrMetalIosurfaceCacheReset();
}

pub fn iosurfaceCacheCreatedCount() u64 {
    if (comptime !is_apple_metal) return 0;
    return zrMetalIosurfaceCacheCreatedCount();
}

pub fn iosurfaceCacheEntryCount() u32 {
    if (comptime !is_apple_metal) return 0;
    return zrMetalIosurfaceCacheEntryCount();
}

pub fn collectMetalQuadsWithPipelineAt(
    slots: []const compositor.PlannedExternalSlot,
    paint_scale: f32,
    pipeline: geom.ColorPipeline,
    window_id: u32,
    frame_seq: u64,
    ext_reg: ?*ext.ExternalTextureRegistry,
    now_ns: u64,
    out_quads: []ZrMetalVideoQuad,
) usize {
    sweepIosurfaceCache(ext_reg, now_ns);
    const reg = ext_reg orelse return 0;
    const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;
    var count: usize = 0;

    for (slots) |*es| {
        const is_overlay = es.mode == .present_overlay;
        const uclips = es.underlayClips();
        if (!is_overlay and uclips.len == 0) continue;
        if (count >= out_quads.len) break;
        const acq = reg.acquireForPresent(es.cmd.stream, window_id, frame_seq) orelse continue;
        const frame = acq.frame;
        const stream_id: u64 = @backingInt(es.cmd.stream);

        var base = ZrMetalVideoQuad{
            .tex_w = frame.width,
            .tex_h = frame.height,
            .color_matrix = @intCast(@backingInt(frame.color_space.matrix)),
            .full_range = if (frame.color_space.range == .full) 1 else 0,
            .rotation = @intCast(@backingInt(es.cmd.rotation)),
            .mirror_x = if (es.cmd.mirror_x) 1 else 0,
            .sampling_nearest = if (es.cmd.sampling == .nearest) 1 else 0,
            .src_primaries = @intCast(@backingInt(frame.color_space.primaries)),
            .src_transfer = @intCast(@backingInt(frame.color_space.transfer)),
            .dst_primaries = @intCast(@backingInt(pipeline.primaries)),
            .dst_transfer = @intCast(@backingInt(pipeline.transfer)),
            .sdr_white_nits = pipeline.sdr_white_nits,
            .max_headroom = pipeline.max_headroom,
            .dst_x = es.world_rect.x * scale,
            .dst_y = es.world_rect.y * scale,
            .dst_w = es.world_rect.w * scale,
            .dst_h = es.world_rect.h * scale,
            .stream_id = stream_id,
            .now_ns = now_ns,
        };

        switch (frame.buffer) {
            .iosurface => |ios| {
                base.iosurface = ios.surface;
                base.format = formatToMetalCode(ios.format);
                base.buffer_key = ios.buffer_key;
                if (comptime is_apple_metal) {
                    const surf_id = zrIosurfaceGetId(ios.surface);
                    if (ios.buffer_key == 0 or surf_id == 0 or ios.buffer_key != surf_id) {
                        base.buffer_key = 0;
                        zrMetalIosurfaceCacheEvictStream(stream_id);
                    }
                }
            },
            .cpu => |cpu| {
                if (comptime is_apple_metal) {
                    zrMetalIosurfaceCacheEvictStream(stream_id);
                }
                if (cpu.planes[0].len == 0) continue;
                base.cpu_plane0 = cpu.planes[0].ptr;
                base.cpu_plane1 = if (cpu.planes[1].len > 0) cpu.planes[1].ptr else null;
                base.stride0 = cpu.strides[0];
                base.stride1 = cpu.strides[1];
                base.format = formatToMetalCode(cpu.format);
                base.buffer_key = 0;
            },
            else => continue,
        }

        if (is_overlay) {
            const rects = es.cmd.alpha_layout.resolveRects(es.cmd.rgb_rect_norm, es.cmd.alpha_rect_norm);
            var q = base;
            q.alpha_layout = @intCast(@backingInt(es.cmd.alpha_layout));
            q.blend_mode = switch (es.cmd.blend_mode) {
                .plus => 1,
                .screen => 2,
                else => 0,
            };
            q.is_overlay = 1;
            q.rgb_rect = .{ rects.rgb.x, rects.rgb.y, rects.rgb.w, rects.rgb.h };
            q.alpha_rect = .{ rects.alpha.x, rects.alpha.y, rects.alpha.w, rects.alpha.h };
            const uclip = es.clip_rrect;
            q.clip_x = uclip.rect.x * scale;
            q.clip_y = uclip.rect.y * scale;
            q.clip_w = uclip.rect.w * scale;
            q.clip_h = uclip.rect.h * scale;
            q.radii = .{
                uclip.radii.top_left * scale,
                uclip.radii.top_right * scale,
                uclip.radii.bottom_right * scale,
                uclip.radii.bottom_left * scale,
            };
            out_quads[count] = q;
            count += 1;
        } else {
            for (uclips) |uclip| {
                if (count >= out_quads.len) break;
                var q = base;
                q.clip_x = uclip.rect.x * scale;
                q.clip_y = uclip.rect.y * scale;
                q.clip_w = uclip.rect.w * scale;
                q.clip_h = uclip.rect.h * scale;
                q.radii = .{
                    uclip.radii.top_left * scale,
                    uclip.radii.top_right * scale,
                    uclip.radii.bottom_right * scale,
                    uclip.radii.bottom_left * scale,
                };
                out_quads[count] = q;
                count += 1;
            }
        }
    }
    return count;
}

pub fn collectMetalQuadsWithPipeline(
    slots: []const compositor.PlannedExternalSlot,
    paint_scale: f32,
    pipeline: geom.ColorPipeline,
    window_id: u32,
    frame_seq: u64,
    ext_reg: ?*ext.ExternalTextureRegistry,
    out_quads: []ZrMetalVideoQuad,
) usize {
    const now_ns: u64 = if (ext_reg) |reg| awakeNowNs(reg.io) else 0;
    return collectMetalQuadsWithPipelineAt(slots, paint_scale, pipeline, window_id, frame_seq, ext_reg, now_ns, out_quads);
}

pub fn collectMetalQuads(
    slots: []const compositor.PlannedExternalSlot,
    paint_scale: f32,
    window_id: u32,
    frame_seq: u64,
    ext_reg: ?*ext.ExternalTextureRegistry,
    out_quads: []ZrMetalVideoQuad,
) usize {
    return collectMetalQuadsWithPipeline(slots, paint_scale, .{}, window_id, frame_seq, ext_reg, out_quads);
}

pub const OffscreenTarget = struct {
    handle: ?*anyopaque = null,
    width: u32 = 0,
    height: u32 = 0,
    format: scheduler.CpuRgbaFormat = .rgba8_premul,

    pub fn initMetal(width: u32, height: u32) !OffscreenTarget {
        return initMetalWithFormat(width, height, .rgba8_premul);
    }

    pub fn initMetalWithFormat(width: u32, height: u32, format: scheduler.CpuRgbaFormat) !OffscreenTarget {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const out_code: c_int = switch (format) {
            .rgba8_premul, .rgba8_straight => 0,
            .rgb10a2_unorm => 1,
            .rgba16f_premul => 2,
        };
        const h = zrMetalOffscreenCreateWithFormat(@intCast(width), @intCast(height), out_code) orelse
            return error.MetalOffscreenInitFailed;
        return .{ .handle = h, .width = width, .height = height, .format = format };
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

    pub fn readRaw(self: *const OffscreenTarget, out_bytes: []u8) bool {
        if (comptime !is_apple_metal) return false;
        const h = self.handle orelse return false;
        const bpp = self.format.bytesPerPixel();
        const need = @as(usize, self.width) * @as(usize, self.height) * bpp;
        if (out_bytes.len < need) return false;
        return zrMetalOffscreenReadRaw(h, out_bytes.ptr, @intCast(self.width), @intCast(self.height)) != 0;
    }

    pub fn pixelAt10a2(buf: []const u8, width: u32, x: u32, y: u32) [4]u16 {
        const off = (@as(usize, y) * @as(usize, width) + @as(usize, x)) * 4;
        const w = std.mem.readInt(u32, buf[off..][0..4], .little);
        return .{
            @intCast(w & 0x3FF),
            @intCast((w >> 10) & 0x3FF),
            @intCast((w >> 20) & 0x3FF),
            @intCast((w >> 30) & 0x3),
        };
    }

    pub fn pixelAt16f(buf: []const u8, width: u32, x: u32, y: u32) [4]f32 {
        const off = (@as(usize, y) * @as(usize, width) + @as(usize, x)) * 8;
        return .{
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, buf[off + 0 ..][0..2], .little)))),
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, buf[off + 2 ..][0..2], .little)))),
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, buf[off + 4 ..][0..2], .little)))),
            @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, buf[off + 6 ..][0..2], .little)))),
        };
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

    pub fn initP010(width: u32, height: u32, y_plane: []const u8, y_stride: u32, uv_plane: []const u8, uv_stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateP010(width, height, y_plane.ptr, y_stride, uv_plane.ptr, uv_stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn initBgra(width: u32, height: u32, bgra: []const u8, stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateBgra(width, height, bgra.ptr, stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn initRgba16f(width: u32, height: u32, rgba16f: []const u8, stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateRgba16f(width, height, rgba16f.ptr, stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn bufferKey(self: TestIosurface) u64 {
        if (comptime !is_apple_metal) return 0;
        const h = self.handle orelse return 0;
        return zrIosurfaceGetId(h);
    }

    pub fn isInUse(self: TestIosurface) bool {
        if (comptime !is_apple_metal) return false;
        const h = self.handle orelse return false;
        return zrIosurfaceIsInUse(h) != 0;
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
pub const offscreenCreateWithFormat = zrMetalOffscreenCreateWithFormat;
pub const offscreenRelease = zrMetalOffscreenRelease;
pub const offscreenReadRgba = zrMetalOffscreenReadRgba;
pub const offscreenReadRaw = zrMetalOffscreenReadRaw;
pub const backingCreate = zrMetalBackingCreate;
pub const backingDestroy = zrMetalBackingDestroy;
pub const backingInvalidate = zrMetalBackingInvalidate;
pub const backingIsValid = zrMetalBackingIsValid;
pub const backingIsValidForMode = zrMetalBackingIsValidForMode;
pub const seedDrawableCreate = zrMetalSeedDrawableCreate;
pub const tileDrawableCreate = zrMetalTileDrawableCreate;
pub const presentVideoOnly = zrMetalPresentVideoOnly;
pub const stageIosurfaceToRgba = zrMetalStageIosurfaceToRgba;
pub const iosurfaceCreateNv12 = zrIosurfaceCreateNv12;
pub const iosurfaceCreateP010 = zrIosurfaceCreateP010;
pub const iosurfaceCreateBgra = zrIosurfaceCreateBgra;
pub const iosurfaceCreateRgba16f = zrIosurfaceCreateRgba16f;
pub const iosurfaceRelease = zrIosurfaceRelease;
pub const formatCode = formatToMetalCode;
pub const convertNv12Cpu = color.convertNv12ToRgbaCpu;
pub const convertP010Cpu = color.convertP010ToRgbaCpu;
pub const collectQuads = collectMetalQuads;
pub const collectQuadsWithPipeline = collectMetalQuadsWithPipeline;

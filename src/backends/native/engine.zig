//! Unified Native Rendering Engine (`-Dbackend=native`).
//!
//! Architecture:
//! - Tagged-union `DriverState` & `WindowBacking` eliminate flat 5-backend struct bloat.
//! - Single unified `presentDriverLocked` frame orchestrator replaces 5 duplicated
//!   `present*Locked` pipelines (backing validation -> `video_only` fast path ->
//!   `PartialPlan.atlas` dirty-tile merge -> `.full` seed fallback).
//! - Generic `DeferredDestroyQueue` (`std.Io.Mutex`, no spinlock heap allocs) replaces
//!   duplicated `GlTexGraveyard` / `VkTexGraveyard`.
//! - Shared `util/metal_ffi.zig` and `core/color.zig` eliminate Impeller/Native/SW copies.
//! - Structured `presentPlanDetailed` (`PresentError!PresentOutcome`) alongside
//!   backward-compatible `presentPlan` / `presentPacket` (`bool`).
//! - Fine-grained compile-time driver gating via `build_options.native_*`.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const geom = @import("../../core/geom.zig");
const canvas = @import("../../core/ir.zig");
const ext = @import("../../core/external_texture.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const color_conv = @import("../../core/color.zig");
const deferred = @import("../../util/deferred_queue.zig");
const metal_ffi = @import("../../util/metal_ffi.zig");
const gles_comp = @import("../gles_compositor.zig");
const nfont = @import("../../text/font.zig");
const n2d = @import("native_2d.zig");
const ngles = @import("gles.zig");
const nd3d = @import("d3d11.zig");
const nvk = @import("vulkan.zig");
const nsw = @import("sw.zig");

const enable_metal = (@hasDecl(build_options, "native_metal") and build_options.native_metal or !@hasDecl(build_options, "native_metal")) and
    metal_ffi.is_apple_metal;
const enable_gles = !@hasDecl(build_options, "native_gles") or build_options.native_gles;
const enable_d3d11 = (!@hasDecl(build_options, "native_d3d11") or build_options.native_d3d11) and
    builtin.target.os.tag == .windows;
const enable_vulkan = !@hasDecl(build_options, "native_vulkan") or build_options.native_vulkan;
const enable_sw = !@hasDecl(build_options, "native_sw") or build_options.native_sw;

pub const ZrMetalCopyRegion = metal_ffi.ZrMetalCopyRegion;
pub const ZrMetalVideoQuad = metal_ffi.ZrMetalVideoQuad;
pub const formatToMetalCode = metal_ffi.formatToMetalCode;
pub const convertNv12ToRgbaCpu = color_conv.convertNv12ToRgbaCpu;
pub const OffscreenTarget = metal_ffi.OffscreenTarget;
pub const TestIosurface = metal_ffi.TestIosurface;
pub const metal = metal_ffi;

extern fn zrMetalNative2DCreate() ?*anyopaque;
extern fn zrMetalNative2DDestroy(renderer: ?*anyopaque) void;
extern fn zrMetalNative2DLastStatus(renderer: ?*anyopaque) c_int;
extern fn zrMetalNative2DReset(renderer: ?*anyopaque) void;
extern fn zrMetalNative2DMarkDeviceLost(renderer: ?*anyopaque) void;

fn mapMetalStatusToPresentError(code: c_int) scheduler.PresentError {
    return switch (code) {
        1 => error.SwapchainOutOfDate,
        2 => error.DeviceLost,
        3 => error.ShaderCompileFailed,
        else => error.PresentFailed,
    };
}
extern fn zrMetalNative2DPinTargetDevice(
    renderer: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
) void;
extern fn zrMetalNative2DUploadRgba(
    renderer: ?*anyopaque,
    rgba: [*]const u8,
    width: u32,
    height: u32,
) ?*anyopaque;
extern fn zrMetalTexMatchesRendererDevice(renderer: ?*anyopaque, tex: ?*anyopaque) c_int;
extern fn zrMetalTexRelease(tex: ?*anyopaque) void;
extern fn zrMetalTexUpdateRgba(
    tex: ?*anyopaque,
    rgba: [*]const u8,
    width: u32,
    height: u32,
) c_int;
extern fn zrMetalNative2DSubmitSerial(renderer: ?*anyopaque) u64;
extern fn zrMetalNative2DCompletedSerial(renderer: ?*anyopaque) u64;
extern fn zrMetalNative2DRender(
    renderer: ?*anyopaque,
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    is_tile: c_int,
    tile_w: c_int,
    tile_h: c_int,
    regions: ?[*]const ZrMetalCopyRegion,
    region_count: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
    verts: ?[*]const n2d.GpuVertex,
    vert_count: u32,
    prims: ?[*]const n2d.GpuPrim,
    prim_count: u32,
    clips: ?[*]const n2d.GpuClip,
    clip_count: u32,
    cmds: ?[*]const n2d.GpuCmdC,
    cmd_count: u32,
    glyph_rgba: ?[*]const u8,
    glyph_w: u32,
    glyph_h: u32,
    glyph_dirty_y0: u32,
    glyph_dirty_y1: u32,
    grad_rgba: ?[*]const u8,
    grad_w: u32,
    grad_h: u32,
    grad_dirty_rows: u32,
    transients: ?[*]const n2d.TransientTexDesc,
    transient_count: u32,
) c_int;
extern fn zrMetalNative2DRenderWithPipeline(
    renderer: ?*anyopaque,
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    is_tile: c_int,
    tile_w: c_int,
    tile_h: c_int,
    regions: ?[*]const ZrMetalCopyRegion,
    region_count: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
    verts: ?[*]const n2d.GpuVertex,
    vert_count: u32,
    prims: ?[*]const n2d.GpuPrim,
    prim_count: u32,
    clips: ?[*]const n2d.GpuClip,
    clip_count: u32,
    cmds: ?[*]const n2d.GpuCmdC,
    cmd_count: u32,
    glyph_alpha: ?[*]const u8,
    glyph_w: u32,
    glyph_h: u32,
    glyph_dirty_y0: u32,
    glyph_dirty_y1: u32,
    glyph_color_rgba: ?[*]const u8,
    glyph_color_w: u32,
    glyph_color_h: u32,
    glyph_color_dirty_y0: u32,
    glyph_color_dirty_y1: u32,
    grad_rgba: ?[*]const u8,
    grad_w: u32,
    grad_h: u32,
    grad_dirty_rows: u32,
    grad_is_f16: c_int,
    transients: ?[*]const n2d.TransientTexDesc,
    transient_count: u32,
    backing_linear_mode: c_int,
    dst_primaries: c_int,
    dst_transfer: c_int,
    sdr_white_nits: f32,
    max_headroom: f32,
) c_int;

// ---- Deferred Cross-Thread GPU Texture Destruction Queues -------------------

fn glTexKey(id: u32) u32 {
    return id;
}

fn vkTexKey(t: nvk.VkOwnedTex) u64 {
    return t.view;
}

pub const GlTexGraveyard = deferred.DeferredDestroyQueue(u32, u32, glTexKey);
pub const VkTexGraveyard = deferred.DeferredDestroyQueue(nvk.VkOwnedTex, u64, vkTexKey);

fn destroyGlTexItem(gl_opt: ?gles_comp.GlProcs, item: *u32) void {
    if (gl_opt) |gl| {
        if (item.* != 0) gl.deleteTextures(1, item);
    }
}

const VkDestroyCtx = struct {
    dev: ?nvk.VkDevice,
    fns: ?*const nvk.DeviceFns,
};

fn destroyVkTexItem(ctx: VkDestroyCtx, item: *nvk.VkOwnedTex) void {
    if (ctx.dev != null and ctx.fns != null) {
        item.destroy(ctx.dev.?, ctx.fns.?);
    }
}

pub const MAX_POOLED_TEXTURES: usize = 16;
pub const MAX_POOLED_BYTES: usize = 32 << 20;
pub const MAX_SINGLE_POOLED_BYTES: usize = 16 << 20;
pub const STREAMING_POOL_IDLE_FRAMES: u32 = 120;

pub const StreamingPoolStats = struct {
    pooled_textures: usize = 0,
    pooled_bytes: usize = 0,
    allocated_textures: u64 = 0,
    reused_textures: u64 = 0,
    evicted_textures: u64 = 0,
};

pub const MetalStreamTex = struct {
    tex: *anyopaque,
    w: u32,
    h: u32,
};

pub const GlStreamTex = struct {
    tex_id: u32,
    w: u32,
    h: u32,
};

fn metalStreamKey(t: MetalStreamTex) usize {
    return @intFromPtr(t.tex);
}

fn glStreamKey(t: GlStreamTex) u32 {
    return t.tex_id;
}

pub fn StreamingTexPool(
    comptime T: type,
    comptime Key: type,
    comptime keyOf: fn (T) Key,
) type {
    return struct {
        const Self = @This();

        pub const Tracked = struct {
            handle: T,
            w: u32,
            h: u32,
            byte_len: usize,
            device_epoch: u64,
            retire_serial: u64 = 0,
        };

        pub const Entry = struct {
            handle: T,
            w: u32,
            h: u32,
            byte_len: usize,
            device_epoch: u64,
            retire_serial: u64 = 0,
            gl_sync: ?*anyopaque = null,
            idle_frames: u32 = 0,
        };

        gpa: std.mem.Allocator,
        io: std.Io,
        refs: std.atomic.Value(u32) = .init(1),
        mu: std.Io.Mutex = .init,
        alive: bool = true,
        metal_renderer: ?*anyopaque = null,
        live: std.ArrayListUnmanaged(Tracked) = .empty,
        retired: std.ArrayListUnmanaged(Tracked) = .empty,
        pooled: [MAX_POOLED_TEXTURES]Entry = undefined,
        pooled_len: usize = 0,
        pooled_bytes: usize = 0,
        allocated_textures: u64 = 0,
        reused_textures: u64 = 0,
        evicted_textures: u64 = 0,

        pub fn create(gpa: std.mem.Allocator, io: std.Io) !*Self {
            const p = try gpa.create(Self);
            p.* = .{ .gpa = gpa, .io = io };
            return p;
        }

        pub fn retain(self: *Self) *Self {
            _ = self.refs.fetchAdd(1, .monotonic);
            return self;
        }

        pub fn dropRef(self: *Self) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                const gpa = self.gpa;
                self.live.deinit(gpa);
                self.retired.deinit(gpa);
                gpa.destroy(self);
            }
        }

        pub fn trackOwned(self: *Self, item: Tracked) bool {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (!self.alive) return false;
            self.retired.ensureTotalCapacity(self.gpa, self.live.items.len + self.retired.items.len + 1) catch return false;
            self.live.append(self.gpa, item) catch return false;
            return true;
        }

        /// Move a tracked streaming texture from `live` to `retired`.
        /// Returns `false` if the pool has already shut down.
        pub fn retireOwned(self: *Self, key: Key) bool {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (!self.alive) return false;
            for (self.live.items, 0..) |item, idx| {
                if (keyOf(item.handle) == key) {
                    var removed = self.live.swapRemove(idx);
                    if (comptime enable_metal) {
                        if (self.metal_renderer) |mr| {
                            removed.retire_serial = zrMetalNative2DSubmitSerial(mr);
                        }
                    }
                    self.retired.appendAssumeCapacity(removed);
                    return true;
                }
            }
            return true;
        }

        pub fn recordAlloc(self: *Self) void {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            self.allocated_textures += 1;
        }

        pub fn stats(self: *Self) StreamingPoolStats {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            var retired_bytes: usize = 0;
            for (self.retired.items) |it| retired_bytes += it.byte_len;
            return .{
                .pooled_textures = self.pooled_len + self.retired.items.len,
                .pooled_bytes = self.pooled_bytes + retired_bytes,
                .allocated_textures = self.allocated_textures,
                .reused_textures = self.reused_textures,
                .evicted_textures = self.evicted_textures,
            };
        }

        fn removePooledAtLocked(self: *Self, idx: usize) Entry {
            const removed = self.pooled[idx];
            var i = idx;
            while (i + 1 < self.pooled_len) : (i += 1) {
                self.pooled[i] = self.pooled[i + 1];
            }
            self.pooled_len -= 1;
            self.pooled_bytes -= removed.byte_len;
            return removed;
        }

        fn drainRetiredBatch(self: *Self, out: []Tracked) usize {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            var n: usize = 0;
            while (n < out.len and self.retired.items.len > 0) {
                out[n] = self.retired.pop().?;
                n += 1;
            }
            return n;
        }
    };
}

pub const MetalStreamingPool = StreamingTexPool(MetalStreamTex, usize, metalStreamKey);
pub const GlStreamingPool = StreamingTexPool(GlStreamTex, u32, glStreamKey);
pub const VkStreamingPool = StreamingTexPool(nvk.VkOwnedTex, u64, vkTexKey);

fn destroyMetalTexHandle(t: *MetalStreamTex) void {
    if (comptime enable_metal) zrMetalTexRelease(t.tex);
}

fn destroyGlStreamEntry(gl_opt: ?gles_comp.GlProcs, entry: *GlStreamingPool.Entry) void {
    if (gl_opt) |gl| {
        if (entry.gl_sync) |sync| {
            if (gl.deleteSync) |delSync| delSync(sync);
            entry.gl_sync = null;
        }
        if (entry.handle.tex_id != 0) gl.deleteTextures(1, &entry.handle.tex_id);
    }
    entry.handle.tex_id = 0;
}

pub const NativeTexHandle = struct {
    gpa: std.mem.Allocator,
    device_epoch: u64 = 0,
    vk_view_cache: u64 = 0,
    kind: union(enum) {
        metal: *anyopaque,
        metal_streaming: struct {
            tex: *anyopaque,
            pool: *MetalStreamingPool,
        },
        gl_borrowed: u32,
        gl_owned: struct {
            tex_id: u32,
            graveyard: *GlTexGraveyard,
        },
        gl_streaming: struct {
            tex_id: u32,
            pool: *GlStreamingPool,
        },
        d3d11_srv: *nd3d.ComObj,
        vk_borrowed: u64,
        vk_owned: struct {
            view: u64,
            graveyard: *VkTexGraveyard,
        },
        vk_streaming: struct {
            view: u64,
            pool: *VkStreamingPool,
        },
    },

    pub fn createMetal(gpa: std.mem.Allocator, mtl_tex: *anyopaque) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{ .gpa = gpa, .kind = .{ .metal = mtl_tex } };
        return h;
    }

    pub fn createMetalStreaming(
        gpa: std.mem.Allocator,
        tex: MetalStreamTex,
        byte_len: usize,
        epoch: u64,
        pool: *MetalStreamingPool,
    ) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (!pool.trackOwned(.{
            .handle = tex,
            .w = tex.w,
            .h = tex.h,
            .byte_len = byte_len,
            .device_epoch = epoch,
        })) {
            gpa.destroy(h);
            return null;
        }
        h.* = .{
            .gpa = gpa,
            .device_epoch = epoch,
            .kind = .{ .metal_streaming = .{ .tex = tex.tex, .pool = pool.retain() } },
        };
        return h;
    }

    pub fn createGlBorrowed(gpa: std.mem.Allocator, tex_id: u32) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{ .gpa = gpa, .kind = .{ .gl_borrowed = tex_id } };
        return h;
    }

    pub fn createGlOwned(gpa: std.mem.Allocator, tex_id: u32, graveyard: *GlTexGraveyard) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (!graveyard.trackOwned(tex_id)) {
            gpa.destroy(h);
            return null;
        }
        h.* = .{
            .gpa = gpa,
            .kind = .{ .gl_owned = .{ .tex_id = tex_id, .graveyard = graveyard.retain() } },
        };
        return h;
    }

    pub fn createGlStreaming(
        gpa: std.mem.Allocator,
        tex: GlStreamTex,
        byte_len: usize,
        epoch: u64,
        pool: *GlStreamingPool,
    ) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (!pool.trackOwned(.{
            .handle = tex,
            .w = tex.w,
            .h = tex.h,
            .byte_len = byte_len,
            .device_epoch = epoch,
        })) {
            gpa.destroy(h);
            return null;
        }
        h.* = .{
            .gpa = gpa,
            .device_epoch = epoch,
            .kind = .{ .gl_streaming = .{ .tex_id = tex.tex_id, .pool = pool.retain() } },
        };
        return h;
    }

    pub fn createD3d11Srv(gpa: std.mem.Allocator, srv: *nd3d.ComObj, add_ref: bool) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (add_ref) nd3d.comAddRef(srv);
        h.* = .{ .gpa = gpa, .kind = .{ .d3d11_srv = srv } };
        return h;
    }

    pub fn createVkBorrowed(gpa: std.mem.Allocator, view: u64) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{
            .gpa = gpa,
            .vk_view_cache = view,
            .kind = .{ .vk_borrowed = view },
        };
        return h;
    }

    pub fn createVkOwned(gpa: std.mem.Allocator, tex: nvk.VkOwnedTex, graveyard: *VkTexGraveyard) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (!graveyard.trackOwned(tex)) {
            gpa.destroy(h);
            return null;
        }
        h.* = .{
            .gpa = gpa,
            .vk_view_cache = tex.view,
            .kind = .{ .vk_owned = .{ .view = tex.view, .graveyard = graveyard.retain() } },
        };
        return h;
    }

    pub fn createVkStreaming(
        gpa: std.mem.Allocator,
        tex: nvk.VkOwnedTex,
        byte_len: usize,
        epoch: u64,
        pool: *VkStreamingPool,
    ) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (!pool.trackOwned(.{
            .handle = tex,
            .w = tex.w,
            .h = tex.h,
            .byte_len = byte_len,
            .device_epoch = epoch,
        })) {
            gpa.destroy(h);
            return null;
        }
        h.* = .{
            .gpa = gpa,
            .device_epoch = epoch,
            .vk_view_cache = tex.view,
            .kind = .{ .vk_streaming = .{ .view = tex.view, .pool = pool.retain() } },
        };
        return h;
    }

    pub fn destroy(self: *NativeTexHandle) void {
        const gpa = self.gpa;
        switch (self.kind) {
            .metal => |m| {
                if (comptime enable_metal) zrMetalTexRelease(m);
            },
            .metal_streaming => |ms| {
                if (!ms.pool.retireOwned(@intFromPtr(ms.tex))) {
                    if (comptime enable_metal) zrMetalTexRelease(ms.tex);
                }
                ms.pool.dropRef();
            },
            .gl_borrowed => {},
            .gl_owned => |g| {
                g.graveyard.retireOwned(g.tex_id);
                g.graveyard.dropRef();
            },
            .gl_streaming => |gs| {
                _ = gs.pool.retireOwned(gs.tex_id);
                gs.pool.dropRef();
            },
            .d3d11_srv => |srv| nd3d.comRelease(srv),
            .vk_borrowed => {},
            .vk_owned => |v| {
                v.graveyard.retireOwned(v.view);
                v.graveyard.dropRef();
            },
            .vk_streaming => |vs| {
                _ = vs.pool.retireOwned(vs.view);
                vs.pool.dropRef();
            },
        }
        gpa.destroy(self);
    }
};

pub fn textureRelease(raw: ?*anyopaque) void {
    if (raw) |p| {
        const h: *NativeTexHandle = @ptrCast(@alignCast(p));
        h.destroy();
    }
}

// ---- Tagged-Union Driver State & Per-Window Backing -------------------------

const DriverState = union(enum) {
    headless,
    metal: struct {
        renderer: *anyopaque,
        streaming_pool: *MetalStreamingPool,
    },
    gles: struct {
        gl_procs: gles_comp.GlProcs,
        egl_procs: gles_comp.EglProcs,
        egl_display: ?*anyopaque,
        renderer: ngles.NativeGles2D = .{},
        video: gles_comp.GlesVideoCompositor = .{},
        graveyard: *GlTexGraveyard,
        streaming_pool: *GlStreamingPool,
    },
    d3d11: nd3d.NativeD3d112D,
    vulkan: struct {
        renderer: nvk.NativeVulkan2D,
        graveyard: *VkTexGraveyard,
        streaming_pool: *VkStreamingPool,
    },
    software: nsw.NativeSoftware2D,
};

const WindowBacking = union(enum) {
    none,
    metal: *anyopaque,
    gles: ngles.NativeGlBacking,
    d3d11: nd3d.NativeD3d11Backing,
    vulkan: nvk.NativeVkBacking,
    software: nsw.SwWindowBacking,

    fn destroy(self: *WindowBacking, gpa: std.mem.Allocator, driver: *DriverState) void {
        switch (self.*) {
            .none => {},
            .metal => |mb| {
                if (comptime enable_metal) metal_ffi.zrMetalBackingDestroy(mb);
            },
            .gles => |*glb| {
                const gl_opt: ?gles_comp.GlProcs = if (driver.* == .gles) driver.gles.gl_procs else null;
                glb.destroyAll(gl_opt);
            },
            .d3d11 => |*d3b| d3b.destroyAll(),
            .vulkan => |*vkb| {
                if (driver.* == .vulkan) {
                    vkb.destroyAll(driver.vulkan.renderer.dev, if (driver.vulkan.renderer.dev != null) &driver.vulkan.renderer.dfns else null);
                } else {
                    vkb.destroyAll(null, null);
                }
            },
            .software => |*swb| swb.destroyAll(gpa),
        }
        self.* = .none;
    }
};

const WindowSlot = struct {
    window_id: u32,
    backing: WindowBacking = .none,
    last_paint_scale: f32 = 0,
    last_phys_w: i32 = 0,
    last_phys_h: i32 = 0,
    last_color_pipeline: geom.ColorPipeline = .{},
    has_last_pipeline: bool = false,
    swap_damage_ring: compositor.SwapchainDamageRing = .{},
    pending_swap_damage: bool = false,
    pending_swap_seq: u64 = 0,
    pending_swap_phys_h: i32 = 0,
    pending_swap_rects: [compositor.MAX_DAMAGE_RECTS][4]i32 = undefined,
    pending_swap_count: usize = 0,
};

const StagedSubCacheEntry = struct {
    buf_key: usize,
    width: u32,
    height: u32,
    sub: color_conv.SubRect,
    want_f16: bool,
    slice: n2d.StagedExternalSlice,
};

fn externalBufferKey(buf: ext.PlatformBuffer) usize {
    return switch (buf) {
        .iosurface => |ios| @intFromPtr(ios.surface),
        .dxgi_shared => |dx| @intFromPtr(dx.handle),
        .ahardware_buffer => |ahb| @intFromPtr(ahb.buffer),
        .cpu => |cpu| if (cpu.planes[0].len > 0) @intFromPtr(cpu.planes[0].ptr) else 0,
        .dmabuf => |dm| if (dm.plane_count > 0 and dm.planes[0].fd >= 0) @as(usize, @intCast(dm.planes[0].fd)) ^ (@as(usize, dm.fourcc) << 16) else 0,
    };
}

// ---- Unified Native Engine --------------------------------------------------

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    init_desc: scheduler.BackendDesc,
    driver: DriverState,
    caps: ext.ImportCaps = .headless,
    device_epoch: u64 = 1,
    recovery_count: u64 = 0,

    glyph_atlas: nfont.GlyphAtlas,
    grad_atlas: n2d.GradientAtlas,
    compiler: n2d.FrameCompiler,
    staged_blobs: std.ArrayListUnmanaged([]u8) = .empty,
    staged_sub_cache: std.ArrayListUnmanaged(StagedSubCacheEntry) = .empty,

    mu: std.Io.Mutex = .init,
    slots: std.ArrayListUnmanaged(WindowSlot) = .empty,

    seed_frames: u64 = 0,
    partial_tile_frames: u64 = 0,
    video_only_frames: u64 = 0,
    offscreen_seq: u64 = 0,

    pub const collectMetalQuads = metal_ffi.collectMetalQuads;

    fn initDriverFromDesc(
        gpa: std.mem.Allocator,
        io: std.Io,
        desc: scheduler.BackendDesc,
    ) !struct { driver: DriverState, caps: ext.ImportCaps } {
        var driver: DriverState = .headless;
        var caps: ext.ImportCaps = .headless;

        switch (desc) {
            .headless => {},
            .software => {
                if (comptime !enable_sw) return error.UnsupportedBackend;
                driver = .{ .software = .{} };
                caps = .{ .nv12 = true, .p010 = true, .rgba16f = true };
            },
            .metal => {
                if (comptime !enable_metal) return error.UnsupportedBackend;
                const mr = zrMetalNative2DCreate() orelse return error.MetalRendererInitFailed;
                errdefer zrMetalNative2DDestroy(mr);
                const spool = try MetalStreamingPool.create(gpa, io);
                spool.metal_renderer = mr;
                driver = .{ .metal = .{
                    .renderer = mr,
                    .streaming_pool = spool,
                } };
                caps = .{ .iosurface = true, .nv12 = true, .p010 = true, .rgba16f = true };
            },
            .gles => |g| {
                if (comptime !enable_gles) return error.UnsupportedBackend;
                const gl = gles_comp.GlProcs.load(g.get_proc_address, g.proc_ctx) orelse return error.GlProcLoadFailed;
                if (gl.genVertexArrays == null or gl.bindVertexArray == null or
                    gl.genBuffers == null or gl.bindBuffer == null or gl.bufferData == null or
                    gl.enableVertexAttribArray == null or gl.vertexAttribPointer == null or
                    gl.vertexAttribIPointer == null or gl.uniform1f == null)
                {
                    return error.Gles3Unavailable;
                }
                const egl_loader = g.egl_get_proc_address orelse g.get_proc_address;
                const egl_ctx = if (g.egl_get_proc_address != null) g.egl_proc_ctx else g.proc_ctx;
                const egl = gles_comp.EglProcs.load(egl_loader, egl_ctx);
                const graveyard = try GlTexGraveyard.create(gpa, io);
                errdefer graveyard.shutdownAndDestroyAll(@as(?gles_comp.GlProcs, null), destroyGlTexItem);
                const spool = try GlStreamingPool.create(gpa, io);
                caps = gles_comp.detectImportCaps(gl, egl, g.egl_display);
                driver = .{ .gles = .{
                    .gl_procs = gl,
                    .egl_procs = egl,
                    .egl_display = g.egl_display,
                    .graveyard = graveyard,
                    .streaming_pool = spool,
                } };
            },
            .d3d11 => |d| {
                if (comptime !enable_d3d11) return error.UnsupportedBackend;
                const dr = try nd3d.NativeD3d112D.initDevice(d.device, d.prefer_warp);
                driver = .{ .d3d11 = dr };
                caps = .{ .dxgi_shared = true, .nv12 = true, .p010 = true, .rgba16f = true };
            },
            .vulkan => |v| {
                if (comptime !enable_vulkan) return error.UnsupportedBackend;
                var vr = try nvk.NativeVulkan2D.initDevice(gpa, v);
                errdefer vr.destroy(gpa);
                const graveyard = try VkTexGraveyard.create(gpa, io);
                errdefer graveyard.shutdownAndDestroyAll(VkDestroyCtx{ .dev = null, .fns = null }, destroyVkTexItem);
                const spool = try VkStreamingPool.create(gpa, io);
                caps = vr.caps;
                driver = .{ .vulkan = .{
                    .renderer = vr,
                    .graveyard = graveyard,
                    .streaming_pool = spool,
                } };
            },
        }
        return .{ .driver = driver, .caps = caps };
    }

    fn shutdownMetalPool(pool: *MetalStreamingPool) void {
        var pooled_local: [MAX_POOLED_TEXTURES]MetalStreamingPool.Entry = undefined;
        var pooled_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        pool.alive = false;
        pool.metal_renderer = null;
        var live_local = pool.live;
        pool.live = .empty;
        var retired_local = pool.retired;
        pool.retired = .empty;
        pooled_n = pool.pooled_len;
        @memcpy(pooled_local[0..pooled_n], pool.pooled[0..pooled_n]);
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);

        // Live Metal handles remain owned by any outliving `canvas.Texture` (which releases
        // them via `zrMetalTexRelease` once `retireOwned` sees `alive == false`).
        live_local.deinit(pool.gpa);
        for (retired_local.items) |*item| destroyMetalTexHandle(&item.handle);
        retired_local.deinit(pool.gpa);
        for (pooled_local[0..pooled_n]) |*e| destroyMetalTexHandle(&e.handle);
        pool.dropRef();
    }

    fn shutdownGlPool(pool: *GlStreamingPool, gl_opt: ?gles_comp.GlProcs) void {
        var pooled_local: [MAX_POOLED_TEXTURES]GlStreamingPool.Entry = undefined;
        var pooled_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        pool.alive = false;
        var live_local = pool.live;
        pool.live = .empty;
        var retired_local = pool.retired;
        pool.retired = .empty;
        pooled_n = pool.pooled_len;
        @memcpy(pooled_local[0..pooled_n], pool.pooled[0..pooled_n]);
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);

        for (live_local.items) |*item| destroyGlTexItem(gl_opt, &item.handle.tex_id);
        for (retired_local.items) |*item| destroyGlTexItem(gl_opt, &item.handle.tex_id);
        for (pooled_local[0..pooled_n]) |*e| destroyGlStreamEntry(gl_opt, e);
        live_local.deinit(pool.gpa);
        retired_local.deinit(pool.gpa);
        pool.dropRef();
    }

    fn shutdownVkPool(pool: *VkStreamingPool, ctx: VkDestroyCtx) void {
        var pooled_local: [MAX_POOLED_TEXTURES]VkStreamingPool.Entry = undefined;
        var pooled_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        pool.alive = false;
        var live_local = pool.live;
        pool.live = .empty;
        var retired_local = pool.retired;
        pool.retired = .empty;
        pooled_n = pool.pooled_len;
        @memcpy(pooled_local[0..pooled_n], pool.pooled[0..pooled_n]);
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);

        for (live_local.items) |*item| destroyVkTexItem(ctx, &item.handle);
        for (retired_local.items) |*item| destroyVkTexItem(ctx, &item.handle);
        for (pooled_local[0..pooled_n]) |*e| destroyVkTexItem(ctx, &e.handle);
        live_local.deinit(pool.gpa);
        retired_local.deinit(pool.gpa);
        pool.dropRef();
    }

    fn teardownDriverLocked(self: *Engine, gl_context_lost: bool) void {
        if (self.driver == .vulkan) {
            if (self.driver.vulkan.renderer.dev) |vdev| {
                _ = self.driver.vulkan.renderer.dfns.deviceWaitIdle(vdev);
            }
        }
        for (self.slots.items) |*s| {
            if (self.driver == .gles and gl_context_lost) {
                switch (s.backing) {
                    .gles => |*glb| {
                        glb.destroyAll(null);
                        s.backing = .none;
                    },
                    else => s.backing.destroy(self.gpa, &self.driver),
                }
            } else {
                s.backing.destroy(self.gpa, &self.driver);
            }
            s.last_paint_scale = 0;
            s.last_phys_w = 0;
            s.last_phys_h = 0;
            s.has_last_pipeline = false;
        }

        switch (self.driver) {
            .headless => {},
            .metal => |*m| {
                shutdownMetalPool(m.streaming_pool);
                if (comptime enable_metal) zrMetalNative2DDestroy(m.renderer);
            },
            .gles => |*g| {
                const gl_opt: ?gles_comp.GlProcs = if (gl_context_lost) null else g.gl_procs;
                g.renderer.destroy(gl_opt);
                g.video.destroy(gl_opt);
                shutdownGlPool(g.streaming_pool, gl_opt);
                g.graveyard.shutdownAndDestroyAll(gl_opt, destroyGlTexItem);
            },
            .d3d11 => |*d| d.destroy(),
            .vulkan => |*v| {
                const ctx = VkDestroyCtx{
                    .dev = v.renderer.dev,
                    .fns = if (v.renderer.dev != null) &v.renderer.dfns else null,
                };
                shutdownVkPool(v.streaming_pool, ctx);
                v.graveyard.shutdownAndDestroyAll(ctx, destroyVkTexItem);
                v.renderer.destroy(self.gpa);
            },
            .software => |*s| s.destroy(self.gpa),
        }
        self.driver = .headless;
        self.caps = .headless;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, desc: scheduler.BackendDesc) !Engine {
        const init_res = try initDriverFromDesc(gpa, io, desc);
        return .{
            .gpa = gpa,
            .io = io,
            .init_desc = desc,
            .driver = init_res.driver,
            .caps = init_res.caps,
            .glyph_atlas = nfont.GlyphAtlas.init(gpa),
            .grad_atlas = n2d.GradientAtlas.init(gpa),
            .compiler = n2d.FrameCompiler.init(gpa),
        };
    }

    /// Release all per-window GPU resources and engine state.
    /// Under `.gles`, call on the thread where the EGL/GL context is current.
    pub fn deinit(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        const gl_lost = switch (self.driver) {
            .gles => |*g| if (g.renderer.last_err) |e| e == error.DeviceLost else false,
            else => false,
        };
        self.teardownDriverLocked(gl_lost);
        self.slots.deinit(self.gpa);
        self.slots = .empty;

        self.clearStagedBlobsLocked();
        self.staged_sub_cache.deinit(self.gpa);
        self.staged_blobs.deinit(self.gpa);
        self.compiler.deinit();
        self.grad_atlas.deinit();
        self.glyph_atlas.deinit();
        self.mu.unlock(self.io);
    }

    pub fn deviceEpoch(self: *const Engine) u64 {
        return self.device_epoch;
    }

    pub fn recoveryCount(self: *const Engine) u64 {
        return self.recovery_count;
    }

    pub fn simulateMetalDeviceLostForTest(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.driver == .metal) {
            if (comptime enable_metal) zrMetalNative2DMarkDeviceLost(self.driver.metal.renderer);
        }
    }

    pub fn streamingPoolStats(self: *Engine) StreamingPoolStats {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return switch (self.driver) {
            .metal => |*m| m.streaming_pool.stats(),
            .gles => |*g| g.streaming_pool.stats(),
            .vulkan => |*v| v.streaming_pool.stats(),
            .headless, .d3d11, .software => .{},
        };
    }

    /// Evict all pooled streaming GPU textures under memory pressure or explicit cleanup.
    /// Under `.gles`, call on the thread where the EGL/GL context is current.
    pub fn trimMemory(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.compiler.trimMemory();
        switch (self.driver) {
            .metal => |*m| self.evictAllMetalStreamingLocked(m.streaming_pool),
            .gles => |*g| self.evictAllGlStreamingLocked(g.gl_procs, g.streaming_pool),
            .vulkan => |*v| self.evictAllVkStreamingLocked(&v.renderer, v.streaming_pool),
            .headless, .d3d11, .software => {},
        }
    }

    // ---- Bounded Streaming-Only Texture Reuse Pool --------------------------

    fn ingestMetalRetiredLocked(self: *Engine, pool: *MetalStreamingPool) void {
        var batch: [32]MetalStreamingPool.Tracked = undefined;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| {
                if (item.device_epoch != self.device_epoch or item.byte_len > MAX_SINGLE_POOLED_BYTES) {
                    destroyMetalTexHandle(&item.handle);
                    continue;
                }
                var evicted: [MAX_POOLED_TEXTURES]MetalStreamTex = undefined;
                var ev_n: usize = 0;
                pool.mu.lockUncancelable(pool.io);
                while (pool.pooled_len >= MAX_POOLED_TEXTURES or
                    (pool.pooled_len > 0 and pool.pooled_bytes + item.byte_len > MAX_POOLED_BYTES))
                {
                    const old = pool.removePooledAtLocked(0);
                    pool.evicted_textures += 1;
                    evicted[ev_n] = old.handle;
                    ev_n += 1;
                }
                if (pool.pooled_len < MAX_POOLED_TEXTURES and pool.pooled_bytes + item.byte_len <= MAX_POOLED_BYTES) {
                    pool.pooled[pool.pooled_len] = .{
                        .handle = item.handle,
                        .w = item.w,
                        .h = item.h,
                        .byte_len = item.byte_len,
                        .device_epoch = item.device_epoch,
                        .retire_serial = item.retire_serial,
                        .idle_frames = 0,
                    };
                    pool.pooled_len += 1;
                    pool.pooled_bytes += item.byte_len;
                    pool.mu.unlock(pool.io);
                } else {
                    pool.mu.unlock(pool.io);
                    destroyMetalTexHandle(&item.handle);
                }
                for (evicted[0..ev_n]) |*ev| destroyMetalTexHandle(ev);
            }
        }
    }

    fn tickMetalStreamingLocked(self: *Engine, pool: *MetalStreamingPool) void {
        self.ingestMetalRetiredLocked(pool);
        var evicted: [MAX_POOLED_TEXTURES]MetalStreamTex = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        var i: usize = 0;
        while (i < pool.pooled_len) {
            pool.pooled[i].idle_frames +|= 1;
            if (pool.pooled[i].idle_frames >= STREAMING_POOL_IDLE_FRAMES or
                pool.pooled[i].device_epoch != self.device_epoch)
            {
                const old = pool.removePooledAtLocked(i);
                pool.evicted_textures += 1;
                evicted[ev_n] = old.handle;
                ev_n += 1;
            } else {
                i += 1;
            }
        }
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| destroyMetalTexHandle(ev);
    }

    fn acquireMetalStreamingLocked(self: *Engine, mr: *anyopaque, pool: *MetalStreamingPool, w: u32, h: u32) ?MetalStreamTex {
        if (comptime !enable_metal) return null;
        self.ingestMetalRetiredLocked(pool);
        const completed = zrMetalNative2DCompletedSerial(mr);
        pool.mu.lockUncancelable(pool.io);
        defer pool.mu.unlock(pool.io);
        for (0..pool.pooled_len) |i| {
            const e = pool.pooled[i];
            if (e.w == w and e.h == h and e.device_epoch == self.device_epoch and e.retire_serial <= completed) {
                const hit = pool.removePooledAtLocked(i);
                pool.reused_textures += 1;
                return hit.handle;
            }
        }
        return null;
    }

    fn evictAllMetalStreamingLocked(self: *Engine, pool: *MetalStreamingPool) void {
        _ = self;
        var batch: [32]MetalStreamingPool.Tracked = undefined;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| destroyMetalTexHandle(&item.handle);
        }
        var evicted: [MAX_POOLED_TEXTURES]MetalStreamTex = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        ev_n = pool.pooled_len;
        for (0..ev_n) |i| evicted[i] = pool.pooled[i].handle;
        pool.evicted_textures += ev_n;
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| destroyMetalTexHandle(ev);
    }

    fn ingestGlRetiredLocked(self: *Engine, gl: gles_comp.GlProcs, pool: *GlStreamingPool) void {
        const can_sync = gl.fenceSync != null and gl.clientWaitSync != null and gl.deleteSync != null;
        var batch: [32]GlStreamingPool.Tracked = undefined;
        var inserted_any_sync = false;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| {
                if (!can_sync or item.device_epoch != self.device_epoch or item.byte_len > MAX_SINGLE_POOLED_BYTES) {
                    destroyGlTexItem(gl, &item.handle.tex_id);
                    continue;
                }
                const sync = gl.fenceSync.?(gles_comp.GlProcs.GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                if (sync == null) {
                    destroyGlTexItem(gl, &item.handle.tex_id);
                    continue;
                }
                inserted_any_sync = true;
                var evicted: [MAX_POOLED_TEXTURES]GlStreamingPool.Entry = undefined;
                var ev_n: usize = 0;
                pool.mu.lockUncancelable(pool.io);
                while (pool.pooled_len >= MAX_POOLED_TEXTURES or
                    (pool.pooled_len > 0 and pool.pooled_bytes + item.byte_len > MAX_POOLED_BYTES))
                {
                    evicted[ev_n] = pool.removePooledAtLocked(0);
                    pool.evicted_textures += 1;
                    ev_n += 1;
                }
                if (pool.pooled_len < MAX_POOLED_TEXTURES and pool.pooled_bytes + item.byte_len <= MAX_POOLED_BYTES) {
                    pool.pooled[pool.pooled_len] = .{
                        .handle = item.handle,
                        .w = item.w,
                        .h = item.h,
                        .byte_len = item.byte_len,
                        .device_epoch = item.device_epoch,
                        .gl_sync = sync,
                        .idle_frames = 0,
                    };
                    pool.pooled_len += 1;
                    pool.pooled_bytes += item.byte_len;
                    pool.mu.unlock(pool.io);
                } else {
                    pool.mu.unlock(pool.io);
                    gl.deleteSync.?(sync);
                    destroyGlTexItem(gl, &item.handle.tex_id);
                }
                for (evicted[0..ev_n]) |*ev| destroyGlStreamEntry(gl, ev);
            }
        }
        // GLES 3.0 requires flushing the fence sync into the GPU stream so non-blocking polls can observe completion.
        if (inserted_any_sync) gl.flush();
    }

    fn tickGlStreamingLocked(self: *Engine, gl: gles_comp.GlProcs, pool: *GlStreamingPool) void {
        self.ingestGlRetiredLocked(gl, pool);
        var evicted: [MAX_POOLED_TEXTURES]GlStreamingPool.Entry = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        var i: usize = 0;
        while (i < pool.pooled_len) {
            pool.pooled[i].idle_frames +|= 1;
            if (pool.pooled[i].idle_frames >= STREAMING_POOL_IDLE_FRAMES or
                pool.pooled[i].device_epoch != self.device_epoch)
            {
                evicted[ev_n] = pool.removePooledAtLocked(i);
                pool.evicted_textures += 1;
                ev_n += 1;
            } else {
                i += 1;
            }
        }
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| destroyGlStreamEntry(gl, ev);
    }

    fn acquireGlStreamingLocked(self: *Engine, gl: gles_comp.GlProcs, pool: *GlStreamingPool, w: u32, h: u32) ?GlStreamTex {
        const wait_sync = gl.clientWaitSync orelse return null;
        const del_sync = gl.deleteSync orelse return null;
        self.ingestGlRetiredLocked(gl, pool);
        pool.mu.lockUncancelable(pool.io);
        var hit: ?GlStreamingPool.Entry = null;
        for (0..pool.pooled_len) |i| {
            const e = pool.pooled[i];
            if (e.w != w or e.h != h or e.device_epoch != self.device_epoch) continue;
            const sync = e.gl_sync orelse continue;
            const st = wait_sync(sync, 0, 0);
            if (st == gles_comp.GlProcs.GL_ALREADY_SIGNALED or st == gles_comp.GlProcs.GL_CONDITION_SATISFIED) {
                hit = pool.removePooledAtLocked(i);
                pool.reused_textures += 1;
                break;
            }
        }
        pool.mu.unlock(pool.io);
        if (hit) |h_entry| {
            if (h_entry.gl_sync) |sync| del_sync(sync);
            return h_entry.handle;
        }
        return null;
    }

    fn evictAllGlStreamingLocked(self: *Engine, gl: gles_comp.GlProcs, pool: *GlStreamingPool) void {
        _ = self;
        var batch: [32]GlStreamingPool.Tracked = undefined;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| destroyGlTexItem(gl, &item.handle.tex_id);
        }
        var evicted: [MAX_POOLED_TEXTURES]GlStreamingPool.Entry = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        ev_n = pool.pooled_len;
        @memcpy(evicted[0..ev_n], pool.pooled[0..ev_n]);
        pool.evicted_textures += ev_n;
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| destroyGlStreamEntry(gl, ev);
    }

    fn ingestVkRetiredLocked(self: *Engine, renderer: *nvk.NativeVulkan2D, pool: *VkStreamingPool) void {
        const vdev = renderer.dev orelse return;
        const ctx = VkDestroyCtx{ .dev = vdev, .fns = &renderer.dfns };
        const retire_serial = renderer.main_submit_serial;
        var completed = renderer.pollMainFenceCompleted();
        var batch: [32]VkStreamingPool.Tracked = undefined;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| {
                if (item.device_epoch != self.device_epoch or item.byte_len > MAX_SINGLE_POOLED_BYTES) {
                    if (retire_serial > completed) {
                        renderer.waitMainIdle();
                        completed = renderer.main_completed_serial;
                    }
                    destroyVkTexItem(ctx, &item.handle);
                    continue;
                }
                var evicted: [MAX_POOLED_TEXTURES]VkStreamingPool.Entry = undefined;
                var ev_n: usize = 0;
                pool.mu.lockUncancelable(pool.io);
                while (pool.pooled_len >= MAX_POOLED_TEXTURES or
                    (pool.pooled_len > 0 and pool.pooled_bytes + item.byte_len > MAX_POOLED_BYTES))
                {
                    var ev_idx: usize = 0;
                    for (0..pool.pooled_len) |idx| {
                        if (pool.pooled[idx].retire_serial <= completed) {
                            ev_idx = idx;
                            break;
                        }
                    }
                    evicted[ev_n] = pool.removePooledAtLocked(ev_idx);
                    pool.evicted_textures += 1;
                    ev_n += 1;
                }
                if (pool.pooled_len < MAX_POOLED_TEXTURES and pool.pooled_bytes + item.byte_len <= MAX_POOLED_BYTES) {
                    pool.pooled[pool.pooled_len] = .{
                        .handle = item.handle,
                        .w = item.w,
                        .h = item.h,
                        .byte_len = item.byte_len,
                        .device_epoch = item.device_epoch,
                        .retire_serial = retire_serial,
                        .idle_frames = 0,
                    };
                    pool.pooled_len += 1;
                    pool.pooled_bytes += item.byte_len;
                    pool.mu.unlock(pool.io);
                } else {
                    pool.mu.unlock(pool.io);
                    if (retire_serial > completed) {
                        renderer.waitMainIdle();
                        completed = renderer.main_completed_serial;
                    }
                    destroyVkTexItem(ctx, &item.handle);
                }
                for (evicted[0..ev_n]) |*ev| {
                    if (ev.retire_serial > completed) {
                        renderer.waitMainIdle();
                        completed = renderer.main_completed_serial;
                    }
                    destroyVkTexItem(ctx, &ev.handle);
                }
            }
        }
    }

    fn tickVkStreamingLocked(self: *Engine, renderer: *nvk.NativeVulkan2D, pool: *VkStreamingPool) void {
        const vdev = renderer.dev orelse return;
        const ctx = VkDestroyCtx{ .dev = vdev, .fns = &renderer.dfns };
        self.ingestVkRetiredLocked(renderer, pool);
        var completed = renderer.pollMainFenceCompleted();
        var evicted: [MAX_POOLED_TEXTURES]VkStreamingPool.Entry = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        var i: usize = 0;
        while (i < pool.pooled_len) {
            pool.pooled[i].idle_frames +|= 1;
            if (pool.pooled[i].idle_frames >= STREAMING_POOL_IDLE_FRAMES or
                pool.pooled[i].device_epoch != self.device_epoch)
            {
                evicted[ev_n] = pool.removePooledAtLocked(i);
                pool.evicted_textures += 1;
                ev_n += 1;
            } else {
                i += 1;
            }
        }
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| {
            if (ev.retire_serial > completed) {
                renderer.waitMainIdle();
                completed = renderer.main_completed_serial;
            }
            destroyVkTexItem(ctx, &ev.handle);
        }
    }

    fn acquireVkStreamingLocked(self: *Engine, renderer: *nvk.NativeVulkan2D, pool: *VkStreamingPool, w: u32, h: u32) ?nvk.VkOwnedTex {
        self.ingestVkRetiredLocked(renderer, pool);
        const completed = renderer.pollMainFenceCompleted();
        pool.mu.lockUncancelable(pool.io);
        defer pool.mu.unlock(pool.io);
        for (0..pool.pooled_len) |i| {
            const e = pool.pooled[i];
            if (e.w == w and e.h == h and e.device_epoch == self.device_epoch and e.retire_serial <= completed) {
                const hit = pool.removePooledAtLocked(i);
                pool.reused_textures += 1;
                return hit.handle;
            }
        }
        return null;
    }

    fn evictAllVkStreamingLocked(self: *Engine, renderer: *nvk.NativeVulkan2D, pool: *VkStreamingPool) void {
        _ = self;
        const vdev = renderer.dev orelse return;
        const ctx = VkDestroyCtx{ .dev = vdev, .fns = &renderer.dfns };
        renderer.waitMainIdle();
        var batch: [32]VkStreamingPool.Tracked = undefined;
        while (true) {
            const n = pool.drainRetiredBatch(&batch);
            if (n == 0) break;
            for (batch[0..n]) |*item| destroyVkTexItem(ctx, &item.handle);
        }
        var evicted: [MAX_POOLED_TEXTURES]VkStreamingPool.Entry = undefined;
        var ev_n: usize = 0;
        pool.mu.lockUncancelable(pool.io);
        ev_n = pool.pooled_len;
        @memcpy(evicted[0..ev_n], pool.pooled[0..ev_n]);
        pool.evicted_textures += ev_n;
        pool.pooled_len = 0;
        pool.pooled_bytes = 0;
        pool.mu.unlock(pool.io);
        for (evicted[0..ev_n]) |*ev| destroyVkTexItem(ctx, &ev.handle);
    }

    /// Invalidate and release cached backing/tile surfaces for `window_id` (e.g. on
    /// SwapchainOutOfDate / surface destruction / resize) and retire any window-bound
    /// external texture frames cleanly.
    pub fn invalidateSurface(self: *Engine, window_id: u32, ext_reg: ?*ext.ExternalTextureRegistry) void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.slots.items) |*s| {
                if (s.window_id == window_id) {
                    if (self.driver == .vulkan) {
                        self.driver.vulkan.renderer.waitAllFramesIdle();
                    }
                    s.backing.destroy(self.gpa, &self.driver);
                    s.last_paint_scale = 0;
                    s.last_phys_w = 0;
                    s.last_phys_h = 0;
                    s.has_last_pipeline = false;
                    break;
                }
            }
        }
        if (ext_reg) |reg| reg.releaseWindowInFlight(window_id);
    }

    /// Reentrant GPU device recovery (e.g. after D3D11 TDR, EGL context lost, Vulkan/Metal DeviceLost).
    /// Tears down all dead-device window backings, pipelines, and graveyards, recreates the driver,
    /// bumps `device_epoch` so retained `Texture` handles lazily re-upload, marks `GlyphAtlas` dirty,
    /// and releases in-flight / dead GPU external frames outside `self.mu`.
    pub fn recoverDevice(
        self: *Engine,
        new_desc: ?scheduler.BackendDesc,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) !void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            const effective_desc = new_desc orelse self.init_desc;
            const gl_lost = switch (self.driver) {
                .gles => |*g| if (g.renderer.last_err) |e| e == error.DeviceLost else false,
                else => false,
            };
            self.teardownDriverLocked(gl_lost);
            self.clearStagedBlobsLocked();

            const init_res = try initDriverFromDesc(self.gpa, self.io, effective_desc);
            self.driver = init_res.driver;
            self.caps = init_res.caps;
            self.init_desc = effective_desc;
            self.device_epoch += 1;
            self.recovery_count += 1;
            self.glyph_atlas.markAllDirty();
        }
        if (ext_reg) |reg| reg.resetAllInFlight(true);
    }

    fn clearStagedBlobsLocked(self: *Engine) void {
        for (self.staged_blobs.items) |b| self.gpa.free(b);
        self.staged_blobs.clearRetainingCapacity();
        self.staged_sub_cache.clearRetainingCapacity();
    }

    pub fn importCaps(self: *const Engine) ext.ImportCaps {
        return self.caps;
    }

    pub fn importInfo(self: *const Engine) ext.ImportInfo {
        var info = ext.ImportInfo{ .caps = self.caps };
        switch (self.driver) {
            .d3d11 => |*dr| info.adapter_luid = dr.adapterLuid(),
            .vulkan => |*v| info = v.renderer.importInfo(),
            .gles => |*g| info = gles_comp.queryImportInfo(g.egl_procs, g.egl_display, self.caps),
            else => {},
        }
        return info;
    }

    /// Destroy cached backing/tile surfaces for `window_id`.
    /// Under `.gles`, call on the thread where the EGL/GL context is current.
    pub fn destroyWindow(self: *Engine, window_id: u32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.slots.items, 0..) |*s, i| {
            if (s.window_id == window_id) {
                if (self.driver == .vulkan) {
                    self.driver.vulkan.renderer.waitAllFramesIdle();
                }
                s.backing.destroy(self.gpa, &self.driver);
                _ = self.slots.swapRemove(i);
                return;
            }
        }
    }

    pub fn createTextureRgba(self: *Engine, rgba: []const u8, w: u32, h: u32) ?canvas.Texture {
        if (self.driver == .headless) {
            return canvas.Texture.createFromRgba(self.gpa, rgba, w, h);
        }
        if (w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;
        if (rgba.len != expected) return null;

        switch (self.driver) {
            .metal => |*m| {
                if (comptime enable_metal) {
                    const cpu_copy = self.gpa.dupe(u8, rgba) catch return null;
                    self.mu.lockUncancelable(self.io);
                    const mtl_tex = zrMetalNative2DUploadRgba(m.renderer, rgba.ptr, w, h);
                    self.mu.unlock(self.io);
                    const valid_tex = mtl_tex orelse {
                        self.gpa.free(cpu_copy);
                        return null;
                    };
                    const handle = NativeTexHandle.createMetal(self.gpa, valid_tex) orelse {
                        zrMetalTexRelease(valid_tex);
                        self.gpa.free(cpu_copy);
                        return null;
                    };
                    handle.device_epoch = self.device_epoch;
                    const inner = self.gpa.create(canvas.Texture.Inner) catch {
                        handle.destroy();
                        self.gpa.free(cpu_copy);
                        return null;
                    };
                    inner.* = .{
                        .gpa = self.gpa,
                        .byte_len = expected,
                        .cpu_rgba = cpu_copy,
                        .native_tex_atomic = .init(@ptrCast(handle)),
                        .native_release_atomic = .init(textureRelease),
                    };
                    return .{ .inner = inner, .w = w, .h = h };
                }
            },
            .d3d11 => |*dr| {
                const cpu_copy = self.gpa.dupe(u8, rgba) catch return null;
                self.mu.lockUncancelable(self.io);
                const srv_opt = dr.uploadRgbaSrv(rgba.ptr, w, h);
                self.mu.unlock(self.io);
                const srv = srv_opt orelse {
                    self.gpa.free(cpu_copy);
                    return null;
                };
                const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, false) orelse {
                    nd3d.comRelease(srv);
                    self.gpa.free(cpu_copy);
                    return null;
                };
                handle.device_epoch = self.device_epoch;
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    handle.destroy();
                    self.gpa.free(cpu_copy);
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .cpu_rgba = cpu_copy,
                    .native_tex_atomic = .init(@ptrCast(handle)),
                    .native_release_atomic = .init(textureRelease),
                };
                return .{ .inner = inner, .w = w, .h = h };
            },
            else => {},
        }

        return canvas.Texture.createFromRgba(self.gpa, rgba, w, h);
    }

    pub fn createTextureRgbaOwned(
        self: *Engine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
    ) ?canvas.Texture {
        return self.createTextureRgbaOwnedWithUsage(rgba_ptr, len, w, h, on_release, release_ctx, .static);
    }

    pub fn createTextureRgbaOwnedWithUsage(
        self: *Engine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
        usage: canvas.TextureUsage,
    ) ?canvas.Texture {
        if (self.driver == .headless) {
            return canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx);
        }
        if (w == 0 or h == 0) {
            on_release(release_ctx);
            return null;
        }
        const px = std.math.mul(usize, w, h) catch {
            on_release(release_ctx);
            return null;
        };
        const expected = std.math.mul(usize, px, 4) catch {
            on_release(release_ctx);
            return null;
        };
        if (len != expected) {
            on_release(release_ctx);
            return null;
        }

        switch (self.driver) {
            .metal => |*m| {
                if (comptime enable_metal) {
                    const can_stream = usage == .streaming and expected <= MAX_SINGLE_POOLED_BYTES;
                    self.mu.lockUncancelable(self.io);
                    const epoch = self.device_epoch;
                    var mtl_tex: ?*anyopaque = null;
                    if (can_stream) {
                        if (self.acquireMetalStreamingLocked(m.renderer, m.streaming_pool, w, h)) |reused| {
                            if (zrMetalTexUpdateRgba(reused.tex, rgba_ptr, w, h) != 0) {
                                mtl_tex = reused.tex;
                            } else {
                                zrMetalTexRelease(reused.tex);
                            }
                        }
                    }
                    if (mtl_tex == null) {
                        mtl_tex = zrMetalNative2DUploadRgba(m.renderer, rgba_ptr, w, h);
                        if (can_stream and mtl_tex != null) {
                            m.streaming_pool.recordAlloc();
                        }
                    }
                    const spool = m.streaming_pool;
                    self.mu.unlock(self.io);
                    on_release(release_ctx);
                    const valid_tex = mtl_tex orelse return null;
                    const handle = if (can_stream)
                        NativeTexHandle.createMetalStreaming(
                            self.gpa,
                            .{ .tex = valid_tex, .w = w, .h = h },
                            expected,
                            epoch,
                            spool,
                        ) orelse {
                            zrMetalTexRelease(valid_tex);
                            return null;
                        }
                    else
                        NativeTexHandle.createMetal(self.gpa, valid_tex) orelse {
                            zrMetalTexRelease(valid_tex);
                            return null;
                        };
                    handle.device_epoch = epoch;
                    const inner = self.gpa.create(canvas.Texture.Inner) catch {
                        handle.destroy();
                        return null;
                    };
                    inner.* = .{
                        .gpa = self.gpa,
                        .byte_len = expected,
                        .usage = usage,
                        .native_tex_atomic = .init(@ptrCast(handle)),
                        .native_release_atomic = .init(textureRelease),
                    };
                    return .{ .inner = inner, .w = w, .h = h };
                }
            },
            .d3d11 => |*dr| {
                // D3D11 stays on `D3D11_USAGE_IMMUTABLE` until Windows T0 benchmark proves >=15% gain.
                self.mu.lockUncancelable(self.io);
                const srv_opt = dr.uploadRgbaSrv(rgba_ptr, w, h);
                self.mu.unlock(self.io);
                on_release(release_ctx);
                const srv = srv_opt orelse return null;
                const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, false) orelse {
                    nd3d.comRelease(srv);
                    return null;
                };
                handle.device_epoch = self.device_epoch;
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    handle.destroy();
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .usage = .static,
                    .native_tex_atomic = .init(@ptrCast(handle)),
                    .native_release_atomic = .init(textureRelease),
                };
                return .{ .inner = inner, .w = w, .h = h };
            },
            .gles, .vulkan => {
                var tex = canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx) orelse return null;
                tex.inner.?.usage = usage;
                tex.inner.?.owned_rgba = rgba_ptr;
                return tex;
            },
            .software => {
                var tex = canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx) orelse return null;
                tex.inner.?.owned_rgba = rgba_ptr;
                return tex;
            },
            .headless => {},
        }

        return canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx);
    }

    pub fn createTextureGl(self: *Engine, gl_tex_id: u32, w: u32, h: u32) ?canvas.Texture {
        if (self.driver != .gles or gl_tex_id == 0 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const handle = NativeTexHandle.createGlBorrowed(self.gpa, gl_tex_id) orelse return null;
        handle.device_epoch = self.device_epoch;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex_atomic = .init(@ptrCast(handle)),
            .native_release_atomic = .init(textureRelease),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn createTextureD3d11Srv(self: *Engine, raw_srv: *anyopaque, w: u32, h: u32) ?canvas.Texture {
        if (self.driver != .d3d11 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const srv: *nd3d.ComObj = @ptrCast(@alignCast(raw_srv));
        const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, true) orelse return null;
        handle.device_epoch = self.device_epoch;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex_atomic = .init(@ptrCast(handle)),
            .native_release_atomic = .init(textureRelease),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn rawD3d11Device(self: *const Engine) ?*anyopaque {
        return if (self.driver == .d3d11) self.driver.d3d11.rawDevice() else null;
    }

    pub fn createTextureVkImageView(self: *Engine, raw_view: u64, w: u32, h: u32) ?canvas.Texture {
        if (self.driver != .vulkan or raw_view == 0 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const handle = NativeTexHandle.createVkBorrowed(self.gpa, raw_view) orelse return null;
        handle.device_epoch = self.device_epoch;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex_atomic = .init(@ptrCast(handle)),
            .native_release_atomic = .init(textureRelease),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn rawVkInstance(self: *const Engine) ?*anyopaque {
        return if (self.driver == .vulkan) self.driver.vulkan.renderer.rawInstance() else null;
    }

    pub fn rawVkPhysicalDevice(self: *const Engine) ?*anyopaque {
        return if (self.driver == .vulkan) self.driver.vulkan.renderer.rawPhysicalDevice() else null;
    }

    pub fn rawVkDevice(self: *const Engine) ?*anyopaque {
        return if (self.driver == .vulkan) self.driver.vulkan.renderer.rawDevice() else null;
    }

    pub fn rawVkQueue(self: *const Engine) ?*anyopaque {
        return if (self.driver == .vulkan) self.driver.vulkan.renderer.rawQueue() else null;
    }

    pub fn vkQueueFamilyIndex(self: *const Engine) u32 {
        return if (self.driver == .vulkan) self.driver.vulkan.renderer.queue_family else 0;
    }

    pub fn vulkanRenderer(self: *Engine) ?*nvk.NativeVulkan2D {
        return if (self.driver == .vulkan) &self.driver.vulkan.renderer else null;
    }

    pub fn glProcs(self: *const Engine) ?gles_comp.GlProcs {
        return if (self.driver == .gles) self.driver.gles.gl_procs else null;
    }

    pub fn presentPacket(
        self: *Engine,
        pkt: *const scheduler.FramePacket,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        _ = self.presentPlanDetailed(
            pkt.window_id,
            pkt.target,
            pkt.phys_w,
            pkt.phys_h,
            pkt.frame_seq,
            &pkt.plan,
            ext_reg,
            pkt.swap_interval,
        ) catch return false;
        return true;
    }

    pub fn presentPlan(
        self: *Engine,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        _ = self.presentPlanDetailed(window_id, target, phys_w, phys_h, frame_seq, plan, ext_reg, 1) catch return false;
        return true;
    }

    /// Structured presentation entry point returning exact `PresentOutcome` or typed `PresentError`.
    pub fn presentPlanDetailed(
        self: *Engine,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
        swap_interval: i32,
    ) scheduler.PresentError!scheduler.PresentOutcome {
        if (phys_w <= 0 or phys_h <= 0) {
            if (target == .win32_hwnd and self.driver == .d3d11) return .noop;
            return error.InvalidDimensions;
        }
        if (self.driver == .headless or target == .headless) {
            if (ext_reg) |reg| {
                for (plan.external_slots) |slot| {
                    _ = reg.acquireForPresent(slot.cmd.stream, window_id, frame_seq);
                }
            }
            if (plan.canSkipUiRaster()) {
                self.video_only_frames +|= 1;
                return .video_only;
            } else if (!plan.full_repaint and plan.damage.hasAny() and
                compositor.computePartialPlanForComposite(phys_w, phys_h, plan) == .atlas)
            {
                self.partial_tile_frames +|= 1;
                return .partial_tile;
            } else {
                self.seed_frames +|= 1;
                return .seed;
            }
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const slot = self.getOrCreateSlotLocked(window_id) orelse return error.OutOfMemory;
        return self.presentDriverLocked(slot, target, phys_w, phys_h, frame_seq, swap_interval, plan, ext_reg);
    }

    /// Consume-once extraction of the physical top-left swap damage rects recorded for `frame_seq`.
    /// Always clears `pending_swap_damage` on read so stale damage is never replayed across frames.
    pub fn takePendingSwapDamage(
        self: *Engine,
        window_id: u32,
        frame_seq: u64,
        out: *[compositor.MAX_DAMAGE_RECTS][4]i32,
    ) ?compositor.PendingSwapDamage {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        for (self.slots.items) |*slot| {
            if (slot.window_id != window_id) continue;
            const active = slot.pending_swap_damage;
            const seq = slot.pending_swap_seq;
            const count = slot.pending_swap_count;
            const phys_h = slot.pending_swap_phys_h;
            slot.pending_swap_damage = false;
            slot.pending_swap_count = 0;
            if (!active or seq != frame_seq or count == 0 or phys_h <= 0) return null;
            @memcpy(out[0..count], slot.pending_swap_rects[0..count]);
            return .{ .count = count, .phys_h = phys_h };
        }
        return null;
    }

    pub fn partialPresentFrames(self: *const Engine) u64 {
        return self.partial_tile_frames;
    }

    const OFFSCREEN_WINDOW_ID: u32 = 0xFFFF_FFFE;

    /// Unified cross-backend offscreen render & CPU readback (top-left `Y-down` origin).
    /// Automatically routes through Metal, GLES FBO, D3D11 staging, Vulkan staging, or Software
    /// and unpremultiplies rows in-place when `format == .rgba8_straight`.
    pub fn renderOffscreenRgba(
        self: *Engine,
        plan: *const compositor.CompositePlan,
        phys_w: u32,
        phys_h: u32,
        format: scheduler.CpuRgbaFormat,
        out_rgba: []u8,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) scheduler.PresentError!void {
        if (phys_w == 0 or phys_h == 0 or phys_w > std.math.maxInt(i32) or phys_h > std.math.maxInt(i32)) {
            return error.InvalidDimensions;
        }
        const row_bytes = std.math.mul(usize, phys_w, format.bytesPerPixel()) catch return error.InvalidDimensions;
        const needed = std.math.mul(usize, row_bytes, phys_h) catch return error.InvalidDimensions;
        if (out_rgba.len < needed) return error.InvalidDimensions;

        const iw: i32 = @intCast(phys_w);
        const ih: i32 = @intCast(phys_h);
        self.offscreen_seq +%= 1;
        const seq = if (self.offscreen_seq == 0) 1 else self.offscreen_seq;
        defer self.destroyWindow(OFFSCREEN_WINDOW_ID);

        switch (self.driver) {
            .headless => return error.UnsupportedBackend,
            .software => {
                const target = scheduler.PresentTarget{ .cpu_rgba = .{
                    .pixels = out_rgba[0..needed],
                    .stride_bytes = @intCast(row_bytes),
                    .format = format,
                } };
                _ = try self.presentPlanDetailed(OFFSCREEN_WINDOW_ID, target, iw, ih, seq, plan, ext_reg, 0);
            },
            .metal => {
                if (comptime !enable_metal) return error.UnsupportedBackend;
                var off = metal_ffi.OffscreenTarget.initMetalWithFormat(phys_w, phys_h, format) catch |err| {
                    return if (err == error.InvalidDimensions) error.InvalidDimensions else error.PresentFailed;
                };
                defer off.deinit();
                _ = try self.presentPlanDetailed(OFFSCREEN_WINDOW_ID, off.presentTarget(), iw, ih, seq, plan, ext_reg, 0);
                const ok = if (format == .rgba8_premul or format == .rgba8_straight)
                    off.readRgba(out_rgba[0..needed])
                else
                    off.readRaw(out_rgba[0..needed]);
                if (!ok) return error.PresentFailed;
                if (format == .rgba8_straight) unpremulInPlace(out_rgba[0..needed], phys_w, phys_h, row_bytes);
            },
            .gles => |*g| {
                if (comptime !enable_gles) return error.UnsupportedBackend;
                var off = ngles.GlesOffscreenTarget.initWithFormat(g.gl_procs, phys_w, phys_h, format) catch |err| {
                    return switch (err) {
                        error.InvalidDimensions => error.InvalidDimensions,
                        error.UnsupportedBackend => error.UnsupportedBackend,
                        else => error.PresentFailed,
                    };
                };
                defer off.deinit();
                _ = try self.presentPlanDetailed(OFFSCREEN_WINDOW_ID, off.presentTarget(), iw, ih, seq, plan, ext_reg, 0);
                if (!off.readBytes(out_rgba[0..needed])) return error.PresentFailed;
                if (format == .rgba8_straight) unpremulInPlace(out_rgba[0..needed], phys_w, phys_h, row_bytes);
            },
            .d3d11 => |*d| {
                if (comptime !enable_d3d11) return error.UnsupportedBackend;
                const dev = d.dev orelse return error.DeviceLost;
                const dxgi_fmt: u32 = switch (format) {
                    .rgba8_premul, .rgba8_straight => nd3d.DXGI_FORMAT_R8G8B8A8_UNORM,
                    .rgb10a2_unorm => nd3d.DXGI_FORMAT_R10G10B10A2_UNORM,
                    .rgba16f_premul => nd3d.DXGI_FORMAT_R16G16B16A16_FLOAT,
                };
                var off = nd3d.D3d11OffscreenTarget.initWithFormat(@ptrCast(dev), phys_w, phys_h, dxgi_fmt) catch |err| {
                    return if (err == error.InvalidDimensions) error.InvalidDimensions else error.PresentFailed;
                };
                defer off.deinit();
                _ = try self.presentPlanDetailed(OFFSCREEN_WINDOW_ID, off.presentTarget(), iw, ih, seq, plan, ext_reg, 0);
                if (!off.readBytes(out_rgba[0..needed])) return error.PresentFailed;
                if (format == .rgba8_straight) unpremulInPlace(out_rgba[0..needed], phys_w, phys_h, row_bytes);
            },
            .vulkan => |*v| {
                if (comptime !enable_vulkan) return error.UnsupportedBackend;
                const vk_fmt: u32 = switch (format) {
                    .rgba8_premul, .rgba8_straight => nvk.VK_FORMAT_R8G8B8A8_UNORM,
                    .rgb10a2_unorm => nvk.VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                    .rgba16f_premul => nvk.VK_FORMAT_R16G16B16A16_SFLOAT,
                };
                var off = nvk.VkOffscreenTarget.initWithFormat(&v.renderer, phys_w, phys_h, vk_fmt) catch |err| {
                    return if (err == error.InvalidDimensions) error.InvalidDimensions else error.PresentFailed;
                };
                defer off.deinit();
                _ = try self.presentPlanDetailed(OFFSCREEN_WINDOW_ID, off.presentTarget(), iw, ih, seq, plan, ext_reg, 0);
                if (!off.readBytes(out_rgba[0..needed])) return error.PresentFailed;
                if (format == .rgba8_straight) unpremulInPlace(out_rgba[0..needed], phys_w, phys_h, row_bytes);
            },
        }
    }

    fn unpremulInPlace(buf: []u8, width: u32, height: u32, row_bytes: usize) void {
        var y: usize = 0;
        while (y < height) : (y += 1) {
            const row = buf[y * row_bytes ..][0..row_bytes];
            nsw.unpremulRowSimd(row, row, width);
        }
    }

    fn getOrCreateSlotLocked(self: *Engine, window_id: u32) ?*WindowSlot {
        for (self.slots.items) |*s| {
            if (s.window_id == window_id) return s;
        }
        self.slots.append(self.gpa, .{ .window_id = window_id }) catch return null;
        return &self.slots.items[self.slots.items.len - 1];
    }

    // ---- Race-Free Lazy Texture Upload & `.inline_dl` Staging Hooks ---------

    fn extractBackendTexPtr(self: *Engine, ti: *canvas.Texture.Inner, tex: canvas.Texture, handle: *NativeTexHandle) ?*anyopaque {
        const stale_epoch = handle.device_epoch != 0 and handle.device_epoch != self.device_epoch;
        switch (self.driver) {
            .metal => |*m| {
                if (comptime enable_metal) {
                    const mtl_tex: ?*anyopaque = switch (handle.kind) {
                        .metal => |t| t,
                        .metal_streaming => |ms| ms.tex,
                        else => null,
                    };
                    if (mtl_tex) |valid_mtl| {
                        if (stale_epoch or zrMetalTexMatchesRendererDevice(m.renderer, valid_mtl) == 0) {
                            if (handle.kind == .metal) {
                                if (ti.cpu_rgba) |rgba| {
                                    if (zrMetalNative2DUploadRgba(m.renderer, rgba.ptr, tex.w, tex.h)) |rebound| {
                                        zrMetalTexRelease(valid_mtl);
                                        handle.kind = .{ .metal = rebound };
                                        handle.device_epoch = self.device_epoch;
                                        return rebound;
                                    }
                                }
                            }
                            return null;
                        }
                        return valid_mtl;
                    }
                }
                return null;
            },
            .gles => |*gl_st| {
                if (stale_epoch) {
                    const rgba = ti.cpu_rgba orelse return null;
                    const gid = ngles.NativeGles2D.uploadRgbaTexture(gl_st.gl_procs, rgba.ptr, tex.w, tex.h) orelse return null;
                    if (!gl_st.graveyard.trackOwned(gid)) {
                        gl_st.gl_procs.deleteTextures(1, &gid);
                        return null;
                    }
                    switch (handle.kind) {
                        .gl_owned => |old_g| {
                            old_g.graveyard.retireOwned(old_g.tex_id);
                            old_g.graveyard.dropRef();
                        },
                        .gl_streaming => |old_s| {
                            _ = old_s.pool.retireOwned(old_s.tex_id);
                            old_s.pool.dropRef();
                        },
                        else => {},
                    }
                    handle.kind = .{ .gl_owned = .{ .tex_id = gid, .graveyard = gl_st.graveyard.retain() } };
                    handle.device_epoch = self.device_epoch;
                    return @ptrFromInt(@as(usize, gid));
                }
                return switch (handle.kind) {
                    .gl_borrowed => |gid| if (gid != 0) @ptrFromInt(@as(usize, gid)) else null,
                    .gl_owned => |g| if (g.tex_id != 0) @ptrFromInt(@as(usize, g.tex_id)) else null,
                    .gl_streaming => |gs| if (gs.tex_id != 0) @ptrFromInt(@as(usize, gs.tex_id)) else null,
                    else => null,
                };
            },
            .d3d11 => |*dr| {
                if (stale_epoch) {
                    const rgba = ti.cpu_rgba orelse return null;
                    const srv2 = dr.uploadRgbaSrv(rgba.ptr, tex.w, tex.h) orelse return null;
                    switch (handle.kind) {
                        .d3d11_srv => |old_srv| nd3d.comRelease(old_srv),
                        else => {},
                    }
                    handle.kind = .{ .d3d11_srv = srv2 };
                    handle.device_epoch = self.device_epoch;
                    return @ptrCast(srv2);
                }
                return switch (handle.kind) {
                    .d3d11_srv => |srv| @ptrCast(srv),
                    else => null,
                };
            },
            .vulkan => |*vk_st| {
                if (stale_epoch) {
                    const rgba = ti.cpu_rgba orelse return null;
                    const vdev = vk_st.renderer.dev orelse return null;
                    var vtex2 = vk_st.renderer.uploadRgbaTexture(rgba.ptr, tex.w, tex.h) orelse return null;
                    if (!vk_st.graveyard.trackOwned(vtex2)) {
                        vtex2.destroy(vdev, &vk_st.renderer.dfns);
                        return null;
                    }
                    switch (handle.kind) {
                        .vk_owned => |old_v| {
                            old_v.graveyard.retireOwned(old_v.view);
                            old_v.graveyard.dropRef();
                        },
                        .vk_streaming => |old_vs| {
                            _ = old_vs.pool.retireOwned(old_vs.view);
                            old_vs.pool.dropRef();
                        },
                        else => {},
                    }
                    handle.vk_view_cache = vtex2.view;
                    handle.kind = .{ .vk_owned = .{ .view = vtex2.view, .graveyard = vk_st.graveyard.retain() } };
                    handle.device_epoch = self.device_epoch;
                    return @ptrCast(&handle.vk_view_cache);
                }
                return switch (handle.kind) {
                    .vk_borrowed, .vk_owned, .vk_streaming => if (handle.vk_view_cache != 0) @ptrCast(&handle.vk_view_cache) else null,
                    else => null,
                };
            },
            .headless, .software => return null,
        }
    }

    fn ensureTextureHook(raw: *anyopaque, tex: canvas.Texture) ?*anyopaque {
        const self: *Engine = @ptrCast(@alignCast(raw));
        const ti = tex.inner orelse return null;
        if (ti.getNativeTex()) |nt| {
            const handle: *NativeTexHandle = @ptrCast(@alignCast(nt));
            return self.extractBackendTexPtr(ti, tex, handle);
        }

        const src_ptr: [*]const u8 = if (ti.cpu_rgba) |s| s.ptr else (ti.owned_rgba orelse return null);
        switch (self.driver) {
            .metal => |*m| {
                if (comptime enable_metal) {
                    const mtl_tex = zrMetalNative2DUploadRgba(m.renderer, src_ptr, tex.w, tex.h) orelse return null;
                    const h = NativeTexHandle.createMetal(ti.gpa, mtl_tex) orelse {
                        zrMetalTexRelease(mtl_tex);
                        return null;
                    };
                    h.device_epoch = self.device_epoch;
                    if (!ti.publishLazyNativeTex(@ptrCast(h), textureRelease)) {
                        h.destroy();
                        if (ti.getNativeTex()) |existing| {
                            return self.extractBackendTexPtr(ti, tex, @ptrCast(@alignCast(existing)));
                        }
                        return null;
                    }
                    ti.releaseOwnedCpuOnce();
                    return mtl_tex;
                }
            },
            .gles => |*g| {
                const can_stream = ti.usage == .streaming and
                    ti.byte_len <= MAX_SINGLE_POOLED_BYTES and
                    g.gl_procs.fenceSync != null and
                    g.gl_procs.clientWaitSync != null and
                    g.gl_procs.deleteSync != null;
                var gid: u32 = 0;
                if (can_stream) {
                    if (self.acquireGlStreamingLocked(g.gl_procs, g.streaming_pool, tex.w, tex.h)) |reused| {
                        if (ngles.NativeGles2D.updateRgbaTexture(g.gl_procs, reused.tex_id, src_ptr, tex.w, tex.h)) {
                            gid = reused.tex_id;
                        } else {
                            var bad = reused.tex_id;
                            g.gl_procs.deleteTextures(1, &bad);
                        }
                    }
                }
                if (gid == 0) {
                    gid = ngles.NativeGles2D.uploadRgbaTexture(g.gl_procs, src_ptr, tex.w, tex.h) orelse return null;
                    if (can_stream) g.streaming_pool.recordAlloc();
                }
                const h = if (can_stream)
                    NativeTexHandle.createGlStreaming(
                        ti.gpa,
                        .{ .tex_id = gid, .w = tex.w, .h = tex.h },
                        ti.byte_len,
                        self.device_epoch,
                        g.streaming_pool,
                    ) orelse {
                        g.gl_procs.deleteTextures(1, &gid);
                        return null;
                    }
                else
                    NativeTexHandle.createGlOwned(ti.gpa, gid, g.graveyard) orelse {
                        g.gl_procs.deleteTextures(1, &gid);
                        return null;
                    };
                h.device_epoch = self.device_epoch;
                if (!ti.publishLazyNativeTex(@ptrCast(h), textureRelease)) {
                    h.destroy();
                    if (ti.getNativeTex()) |existing| {
                        return self.extractBackendTexPtr(ti, tex, @ptrCast(@alignCast(existing)));
                    }
                    return null;
                }
                ti.releaseOwnedCpuOnce();
                return @ptrFromInt(@as(usize, gid));
            },
            .d3d11 => |*dr| {
                const srv = dr.uploadRgbaSrv(src_ptr, tex.w, tex.h) orelse return null;
                const h = NativeTexHandle.createD3d11Srv(ti.gpa, srv, false) orelse {
                    nd3d.comRelease(srv);
                    return null;
                };
                h.device_epoch = self.device_epoch;
                if (!ti.publishLazyNativeTex(@ptrCast(h), textureRelease)) {
                    h.destroy();
                    if (ti.getNativeTex()) |existing| {
                        return self.extractBackendTexPtr(ti, tex, @ptrCast(@alignCast(existing)));
                    }
                    return null;
                }
                ti.releaseOwnedCpuOnce();
                return @ptrCast(srv);
            },
            .vulkan => |*v| {
                const vdev = v.renderer.dev orelse return null;
                const can_stream = ti.usage == .streaming and ti.byte_len <= MAX_SINGLE_POOLED_BYTES;
                var vtex: ?nvk.VkOwnedTex = null;
                if (can_stream) {
                    if (self.acquireVkStreamingLocked(&v.renderer, v.streaming_pool, tex.w, tex.h)) |reused| {
                        var mutable = reused;
                        if (v.renderer.updateRgbaTexture(&mutable, src_ptr)) {
                            vtex = mutable;
                        } else {
                            mutable.destroy(vdev, &v.renderer.dfns);
                        }
                    }
                }
                if (vtex == null) {
                    vtex = v.renderer.uploadRgbaTexture(src_ptr, tex.w, tex.h) orelse return null;
                    if (can_stream) v.streaming_pool.recordAlloc();
                }
                var owned_vtex = vtex.?;
                const h = if (can_stream)
                    NativeTexHandle.createVkStreaming(
                        ti.gpa,
                        owned_vtex,
                        ti.byte_len,
                        self.device_epoch,
                        v.streaming_pool,
                    ) orelse {
                        owned_vtex.destroy(vdev, &v.renderer.dfns);
                        return null;
                    }
                else
                    NativeTexHandle.createVkOwned(ti.gpa, owned_vtex, v.graveyard) orelse {
                        owned_vtex.destroy(vdev, &v.renderer.dfns);
                        return null;
                    };
                h.device_epoch = self.device_epoch;
                if (!ti.publishLazyNativeTex(@ptrCast(h), textureRelease)) {
                    h.destroy();
                    if (ti.getNativeTex()) |existing| {
                        return self.extractBackendTexPtr(ti, tex, @ptrCast(@alignCast(existing)));
                    }
                    return null;
                }
                ti.releaseOwnedCpuOnce();
                return @ptrCast(&h.vk_view_cache);
            },
            .headless, .software => {},
        }
        return null;
    }

    fn stageExternalSubHook(
        raw: *anyopaque,
        frame: ext.ExternalFrame,
        raw_sub: color_conv.SubRect,
        pipeline: geom.ColorPipeline,
    ) ?n2d.StagedExternalSlice {
        const self: *Engine = @ptrCast(@alignCast(raw));
        if (frame.width == 0 or frame.height == 0) return null;
        const sub = raw_sub.clampTo(frame.width, frame.height);
        if (sub.w == 0 or sub.h == 0) return null;

        const want_f16 = pipeline.useLinearBacking();
        const bkey = externalBufferKey(frame.buffer);
        if (bkey != 0) {
            for (self.staged_sub_cache.items) |entry| {
                if (entry.buf_key == bkey and
                    entry.width == frame.width and
                    entry.height == frame.height and
                    entry.sub.x == sub.x and entry.sub.y == sub.y and
                    entry.sub.w == sub.w and entry.sub.h == sub.h and
                    entry.want_f16 == want_f16)
                {
                    return entry.slice;
                }
            }
        }

        const bpp: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, sub.w, sub.h) catch return null;
        const byte_len = std.math.mul(usize, px, bpp) catch return null;
        const dst = self.gpa.alloc(u8, byte_len) catch return null;

        var ok = false;
        switch (frame.buffer) {
            .iosurface => |ios| {
                if (comptime enable_metal) {
                    if (want_f16) {
                        ok = metal_ffi.stageIosurfaceSubRect16f(
                            ios.surface,
                            ios.format,
                            frame.color_space,
                            pipeline,
                            sub,
                            dst,
                        );
                    } else {
                        ok = metal_ffi.stageIosurfaceSubRect(
                            ios.surface,
                            ios.format,
                            frame.color_space,
                            pipeline,
                            sub,
                            dst,
                        );
                        if (!ok and sub.x == 0 and sub.y == 0 and sub.w == frame.width and sub.h == frame.height) {
                            ok = metal_ffi.zrMetalStageIosurfaceToRgba(
                                ios.surface,
                                formatToMetalCode(ios.format),
                                if (frame.color_space.matrix == .bt601) 1 else 0,
                                if (frame.color_space.range == .full) 1 else 0,
                                dst.ptr,
                                frame.width,
                                frame.height,
                            ) != 0;
                        }
                    }
                }
            },
            .dxgi_shared => |dx| {
                if (self.driver == .d3d11) {
                    if (comptime enable_d3d11) {
                        ok = self.driver.d3d11.stageDxgiSharedSubRect(
                            dx,
                            frame.color_space,
                            pipeline,
                            frame.width,
                            frame.height,
                            sub,
                            want_f16,
                            dst,
                        );
                    }
                } else if (self.driver == .gles) {
                    ok = self.driver.gles.video.stageExternalSubRect(
                        self.driver.gles.gl_procs,
                        self.driver.gles.egl_procs,
                        self.driver.gles.egl_display,
                        frame,
                        sub,
                        pipeline,
                        want_f16,
                        dst,
                    );
                } else if (self.driver == .vulkan) {
                    ok = self.driver.vulkan.renderer.stageExternalSubRect(
                        self.gpa,
                        frame,
                        pipeline,
                        sub,
                        want_f16,
                        dst,
                    );
                }
            },
            .dmabuf, .ahardware_buffer => {
                if (self.driver == .gles) {
                    ok = self.driver.gles.video.stageExternalSubRect(
                        self.driver.gles.gl_procs,
                        self.driver.gles.egl_procs,
                        self.driver.gles.egl_display,
                        frame,
                        sub,
                        pipeline,
                        want_f16,
                        dst,
                    );
                } else if (self.driver == .vulkan) {
                    ok = self.driver.vulkan.renderer.stageExternalSubRect(
                        self.gpa,
                        frame,
                        pipeline,
                        sub,
                        want_f16,
                        dst,
                    );
                }
            },
            .cpu => |cpu| {
                ok = if (want_f16)
                    color_conv.stageCpuSubRectToRgba16f(cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst)
                else
                    color_conv.stageCpuSubRectToRgba(cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst);
            },
        }

        if (!ok) {
            self.gpa.free(dst);
            return null;
        }
        self.staged_blobs.append(self.gpa, dst) catch {
            self.gpa.free(dst);
            return null;
        };
        const res = n2d.StagedExternalSlice{
            .bytes = dst,
            .width = sub.w,
            .height = sub.h,
            .format = if (want_f16) 1 else 0,
        };
        if (bkey != 0) {
            self.staged_sub_cache.append(self.gpa, .{
                .buf_key = bkey,
                .width = frame.width,
                .height = frame.height,
                .sub = sub,
                .want_f16 = want_f16,
                .slice = res,
            }) catch {};
        }
        return res;
    }

    pub fn presentCaps(_: *const Engine) compositor.PresentCaps {
        return compositor.PresentCaps.basic_overlay;
    }

    fn stageExternalAlphaHook(
        raw: *anyopaque,
        frame: ext.ExternalFrame,
        cmd: canvas.ExternalTextureCommand,
        pipeline: geom.ColorPipeline,
    ) ?n2d.StagedExternalSlice {
        const self: *Engine = @ptrCast(@alignCast(raw));
        if (frame.width == 0 or frame.height == 0 or cmd.alpha_layout == .none) return null;
        const rects = cmd.alpha_layout.resolveRects(cmd.rgb_rect_norm, cmd.alpha_rect_norm);
        const out_sz = color_conv.computeAlphaOutputSize(frame.width, frame.height, cmd.alpha_layout, rects.rgb);
        if (out_sz.w == 0 or out_sz.h == 0) return null;

        const want_f16 = pipeline.useLinearBacking();
        const bpp: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, out_sz.w, out_sz.h) catch return null;
        const byte_len = std.math.mul(usize, px, bpp) catch return null;
        const dst = self.gpa.alloc(u8, byte_len) catch return null;

        var ok = false;
        switch (frame.buffer) {
            .cpu => |cpu| {
                ok = if (want_f16)
                    color_conv.stageCpuPlanesWithAlphaToPremulRgba16f(cpu, frame.color_space, pipeline, frame.width, frame.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst)
                else
                    color_conv.stageCpuPlanesWithAlphaToPremulRgba(cpu, frame.color_space, pipeline, frame.width, frame.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst);
            },
            .iosurface => |ios| {
                if (comptime enable_metal) {
                    var locked: metal_ffi.ZrLockedIosurface = .{};
                    if (metal_ffi.zrIosurfaceLockPlanes(ios.surface, &locked) != 0) {
                        defer metal_ffi.zrIosurfaceUnlockPlanes(ios.surface);
                        if (locked.plane0) |p0| {
                            const len0 = @as(usize, locked.stride0) * @as(usize, locked.height);
                            var planes: [2][]const u8 = .{ p0[0..len0], &.{} };
                            var valid_planes = true;
                            if (locked.plane_count >= 2) {
                                if (locked.plane1) |p1| {
                                    const uv_h = (locked.height + 1) / 2;
                                    planes[1] = p1[0 .. @as(usize, locked.stride1) * @as(usize, uv_h)];
                                } else valid_planes = false;
                            }
                            if (valid_planes) {
                                const cpu = ext.CpuPlanes{
                                    .format = ios.format,
                                    .planes = planes,
                                    .strides = .{ locked.stride0, locked.stride1 },
                                };
                                ok = if (want_f16)
                                    color_conv.stageCpuPlanesWithAlphaToPremulRgba16f(cpu, frame.color_space, pipeline, locked.width, locked.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst)
                                else
                                    color_conv.stageCpuPlanesWithAlphaToPremulRgba(cpu, frame.color_space, pipeline, locked.width, locked.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst);
                            }
                        }
                    }
                }
            },
            .dxgi_shared, .dmabuf, .ahardware_buffer => {
                if (stageExternalSubHook(raw, frame, .{ .x = 0, .y = 0, .w = frame.width, .h = frame.height }, pipeline)) |full| {
                    ok = color_conv.combineStagedRgbaWithAlphaToPremul(
                        full.bytes,
                        full.width,
                        full.height,
                        full.format == 1,
                        cmd.alpha_layout,
                        rects.rgb,
                        rects.alpha,
                        out_sz.w,
                        out_sz.h,
                        dst,
                    );
                }
            },
        }

        if (!ok) {
            self.gpa.free(dst);
            return null;
        }
        self.staged_blobs.append(self.gpa, dst) catch {
            self.gpa.free(dst);
            return null;
        };
        return .{
            .bytes = dst,
            .width = out_sz.w,
            .height = out_sz.h,
            .format = if (want_f16) 1 else 0,
        };
    }

    fn stageExternalHook(raw: *anyopaque, frame: ext.ExternalFrame) ?[]const u8 {
        const self: *Engine = @ptrCast(@alignCast(raw));
        if (frame.width == 0 or frame.height == 0) return null;
        const px = std.math.mul(usize, frame.width, frame.height) catch return null;
        const byte_len = std.math.mul(usize, px, 4) catch return null;
        const dst = self.gpa.alloc(u8, byte_len) catch return null;

        var ok = false;
        switch (frame.buffer) {
            .iosurface => |ios| {
                if (comptime enable_metal) {
                    ok = metal_ffi.zrMetalStageIosurfaceToRgba(
                        ios.surface,
                        formatToMetalCode(ios.format),
                        if (frame.color_space.matrix == .bt601) 1 else 0,
                        if (frame.color_space.range == .full) 1 else 0,
                        dst.ptr,
                        frame.width,
                        frame.height,
                    ) != 0;
                }
            },
            .dxgi_shared => |dx| {
                if (self.driver == .d3d11) {
                    if (comptime enable_d3d11) {
                        ok = self.driver.d3d11.stageDxgiSharedToRgba(
                            dx,
                            frame.color_space,
                            frame.width,
                            frame.height,
                            dst,
                            color_conv.convertNv12ToRgbaCpu,
                        );
                    }
                } else if (self.driver == .gles) {
                    ok = self.driver.gles.video.stageExternalToRgba(
                        self.driver.gles.gl_procs,
                        self.driver.gles.egl_procs,
                        self.driver.gles.egl_display,
                        frame,
                        dst,
                    );
                }
            },
            .dmabuf, .ahardware_buffer => {
                if (self.driver == .gles) {
                    ok = self.driver.gles.video.stageExternalToRgba(
                        self.driver.gles.gl_procs,
                        self.driver.gles.egl_procs,
                        self.driver.gles.egl_display,
                        frame,
                        dst,
                    );
                }
            },
            .cpu => |cpu| {
                ok = color_conv.stageCpuPlanesToRgba(cpu, frame.color_space, frame.width, frame.height, dst);
            },
        }

        if (!ok) {
            self.gpa.free(dst);
            return null;
        }
        self.staged_blobs.append(self.gpa, dst) catch {
            self.gpa.free(dst);
            return null;
        };
        return dst;
    }

    // ---- Unified Multi-Driver Frame Presentation Pipeline -------------------

    fn validateTargetForDriver(self: *const Engine, target: scheduler.PresentTarget) scheduler.PresentError!void {
        switch (self.driver) {
            .metal => switch (target) {
                .metal_layer, .metal_offscreen => {},
                else => return error.TargetMismatch,
            },
            .gles => switch (target) {
                .gl_fbo => {},
                else => return error.TargetMismatch,
            },
            .d3d11 => switch (target) {
                .dxgi_swapchain, .win32_hwnd, .d3d11_rtv, .d3d11_offscreen => {},
                else => return error.TargetMismatch,
            },
            .vulkan => switch (target) {
                .vk_image, .vk_swapchain, .vk_offscreen => {},
                else => return error.TargetMismatch,
            },
            .software => switch (target) {
                .cpu_rgba => {},
                else => return error.TargetMismatch,
            },
            .headless => return error.UnsupportedBackend,
        }
    }

    fn prepareBackingLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        pipeline: geom.ColorPipeline,
    ) scheduler.PresentError!bool {
        const want_f16 = pipeline.useLinearBacking();
        const lin_mode: c_int = @intCast(n2d.linearBackingMode(pipeline));
        switch (self.driver) {
            .metal => |*m| {
                if (comptime !enable_metal) return error.UnsupportedBackend;
                self.tickMetalStreamingLocked(m.streaming_pool);
                const layer_ptr: ?*anyopaque = if (target == .metal_layer) target.metal_layer else null;
                const test_ptr: ?*anyopaque = if (target == .metal_offscreen) target.metal_offscreen else null;
                zrMetalNative2DPinTargetDevice(m.renderer, layer_ptr, test_ptr, phys_w, phys_h);
                if (slot.backing == .none) {
                    const mb = metal_ffi.zrMetalBackingCreate() orelse return error.OutOfMemory;
                    slot.backing = .{ .metal = mb };
                }
                return metal_ffi.zrMetalBackingIsValidForMode(slot.backing.metal, phys_w, phys_h, lin_mode) != 0;
            },
            .gles => |*g| {
                g.graveyard.drainDead(@as(?gles_comp.GlProcs, g.gl_procs), destroyGlTexItem);
                self.tickGlStreamingLocked(g.gl_procs, g.streaming_pool);
                if (slot.backing == .none) slot.backing = .{ .gles = .{} };
                return slot.backing.gles.isValidForFormat(phys_w, phys_h, want_f16);
            },
            .d3d11 => {
                if (slot.backing == .none) slot.backing = .{ .d3d11 = .{} };
                const fmt: u32 = if (want_f16) nd3d.DXGI_FORMAT_R16G16B16A16_FLOAT else nd3d.DXGI_FORMAT_R8G8B8A8_UNORM;
                return slot.backing.d3d11.isValidForFormat(phys_w, phys_h, fmt);
            },
            .vulkan => |*v| {
                const vdev = v.renderer.dev orelse return error.DeviceLost;
                v.graveyard.drainDead(VkDestroyCtx{ .dev = vdev, .fns = &v.renderer.dfns }, destroyVkTexItem);
                self.tickVkStreamingLocked(&v.renderer, v.streaming_pool);
                if (slot.backing == .none) slot.backing = .{ .vulkan = .{} };
                return slot.backing.vulkan.isValidForFormat(phys_w, phys_h, want_f16);
            },
            .software => {
                if (slot.backing == .none) slot.backing = .{ .software = .{} };
                return slot.backing.software.isValidForFormat(phys_w, phys_h, want_f16);
            },
            .headless => return error.UnsupportedBackend,
        }
    }

    fn invalidateBackingLocked(self: *Engine, slot: *WindowSlot, phys_w: i32, phys_h: i32) void {
        _ = self;
        switch (slot.backing) {
            .none => {},
            .metal => |mb| {
                if (comptime enable_metal) metal_ffi.zrMetalBackingInvalidate(mb, phys_w, phys_h);
            },
            .gles => |*glb| glb.valid = false,
            .d3d11 => |*d3b| d3b.valid = false,
            .vulkan => |*vkb| vkb.valid = false,
            .software => |*swb| swb.valid = false,
        }
        slot.swap_damage_ring.reset();
        slot.pending_swap_damage = false;
        slot.pending_swap_count = 0;
    }

    fn presentDriverLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) scheduler.PresentError!scheduler.PresentOutcome {
        slot.pending_swap_damage = false;
        slot.pending_swap_count = 0;
        try self.validateTargetForDriver(target);
        // Win32 minimized windows report 0x0 client pixels: skip before backing/swapchain work.
        if (target == .win32_hwnd and (phys_w <= 0 or phys_h <= 0)) return .noop;

        const pool: ?*anyopaque = if (comptime enable_metal)
            (if (self.driver == .metal) metal_ffi.zrMetalPoolPush() else null)
        else
            null;
        defer if (comptime enable_metal) {
            if (pool) |p| metal_ffi.zrMetalPoolPop(p);
        };
        defer self.clearStagedBlobsLocked();
        defer self.compiler.endFrame();

        var effective_target = target;
        if (target == .win32_hwnd) {
            const win_t = target.win32_hwnd;
            const raw_dev = self.driver.d3d11.rawDevice() orelse return error.DeviceLost;
            if (slot.backing == .none) slot.backing = .{ .d3d11 = .{} };
            const d3b = &slot.backing.d3d11;
            const req_w: u32 = @intCast(phys_w);
            const req_h: u32 = @intCast(phys_h);
            if (!d3b.matchesWindowTarget(win_t)) {
                d3b.destroyWindowSwapchain();
                d3b.window_swapchain = nd3d.DxgiWindowSwapchain.init(raw_dev, win_t.hwnd, req_w, req_h, .{
                    .premultiplied_alpha = win_t.transparent,
                }) catch |err| {
                    self.invalidateBackingLocked(slot, 0, 0);
                    return err;
                };
            } else if (d3b.window_swapchain.?.width != req_w or d3b.window_swapchain.?.height != req_h) {
                d3b.window_swapchain.?.resize(req_w, req_h) catch |err| {
                    d3b.destroyWindowSwapchain();
                    self.invalidateBackingLocked(slot, 0, 0);
                    return err;
                };
            }
            effective_target = d3b.window_swapchain.?.presentTarget();
        }

        var backing_valid = try self.prepareBackingLocked(slot, effective_target, phys_w, phys_h, plan.color_pipeline);
        const scale_changed = slot.last_paint_scale > 0 and @abs(slot.last_paint_scale - plan.paint_scale) > 1e-3;
        const size_changed = slot.last_phys_w > 0 and (slot.last_phys_w != phys_w or slot.last_phys_h != phys_h);
        const pipeline_changed = slot.has_last_pipeline and !slot.last_color_pipeline.eql(plan.color_pipeline);
        if (scale_changed or size_changed or pipeline_changed) {
            self.invalidateBackingLocked(slot, if (size_changed or pipeline_changed) 0 else phys_w, if (size_changed or pipeline_changed) 0 else phys_h);
            backing_valid = false;
        }

        if (self.driver == .metal) {
            if (comptime enable_metal) {
                if (zrMetalNative2DLastStatus(self.driver.metal.renderer) == 2) {
                    self.invalidateBackingLocked(slot, 0, 0);
                    return error.DeviceLost;
                }
            }
        }
        if (self.driver == .gles) {
            const g = &self.driver.gles;
            if (g.renderer.checkDeviceHealth(g.gl_procs, g.egl_procs)) |gerr| {
                self.invalidateBackingLocked(slot, 0, 0);
                return gerr;
            }
        }

        // Metal collects underlay quads once up front (shared between video_only and render+present).
        var metal_quads: [metal_ffi.MAX_VIDEO_QUADS]ZrMetalVideoQuad = undefined;
        var metal_quad_count: usize = 0;
        if (self.driver == .metal) {
            metal_quad_count = metal_ffi.collectMetalQuadsWithPipeline(
                plan.external_slots,
                plan.paint_scale,
                plan.color_pipeline,
                slot.window_id,
                frame_seq,
                ext_reg,
                &metal_quads,
            );
        }

        // 1. Zero-2D-raster fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid) {
            if (self.tryPresentVideoOnlyLocked(
                slot,
                effective_target,
                phys_w,
                phys_h,
                frame_seq,
                swap_interval,
                plan,
                ext_reg,
                &metal_quads,
                metal_quad_count,
            )) {
                slot.last_paint_scale = plan.paint_scale;
                slot.last_phys_w = phys_w;
                slot.last_phys_h = phys_h;
                slot.last_color_pipeline = plan.color_pipeline;
                slot.has_last_pipeline = true;
                self.video_only_frames +|= 1;
                return .video_only;
            }
            const err = self.lastDriverErrorLocked(slot);
            if ((self.driver == .vulkan and target == .vk_swapchain) or
                err == error.DeviceLost or err == error.SwapchainOutOfDate or err == error.ShaderCompileFailed)
            {
                self.invalidateBackingLocked(slot, 0, 0);
                return err;
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
            .stageExternalSubRect = Engine.stageExternalSubHook,
            .stageExternalAlpha = Engine.stageExternalAlphaHook,
        };

        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }
        self.glyph_atlas.beginFrame();

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlanForComposite(phys_w, phys_h, plan);

        // 2. Localized 64px dirty-tile atlas pass.
        switch (partial) {
            .atlas => |*atlas| {
                if (self.compileTilesWithEvictionRetryLocked(
                    plan,
                    atlas.slice(),
                    slot.window_id,
                    frame_seq,
                    ext_reg,
                    hooks,
                )) {
                    if (self.submitAndPresentCompiledLocked(
                        slot,
                        effective_target,
                        true,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        atlas.slice(),
                        frame_seq,
                        swap_interval,
                        plan,
                        ext_reg,
                        &metal_quads,
                        metal_quad_count,
                    )) {
                        slot.last_paint_scale = plan.paint_scale;
                        slot.last_phys_w = phys_w;
                        slot.last_phys_h = phys_h;
                        slot.last_color_pipeline = plan.color_pipeline;
                        slot.has_last_pipeline = true;
                        self.partial_tile_frames +|= 1;
                        return .partial_tile;
                    }
                    const err = self.lastDriverErrorLocked(slot);
                    if ((self.driver == .vulkan and target == .vk_swapchain) or
                        err == error.DeviceLost or err == error.SwapchainOutOfDate or err == error.ShaderCompileFailed)
                    {
                        self.invalidateBackingLocked(slot, 0, 0);
                        return err;
                    }
                }
                self.invalidateBackingLocked(slot, phys_w, phys_h);
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        // 3. Full-frame seed pass.
        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
            .atlas_x = 0,
            .atlas_y = 0,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            self.invalidateBackingLocked(slot, phys_w, phys_h);
            return error.CompilationFailed;
        }

        if (self.submitAndPresentCompiledLocked(
            slot,
            effective_target,
            false,
            phys_w,
            phys_h,
            phys_w,
            phys_h,
            &full_tile,
            frame_seq,
            swap_interval,
            plan,
            ext_reg,
            &metal_quads,
            metal_quad_count,
        )) {
            slot.last_paint_scale = plan.paint_scale;
            slot.last_phys_w = phys_w;
            slot.last_phys_h = phys_h;
            slot.last_color_pipeline = plan.color_pipeline;
            slot.has_last_pipeline = true;
            self.seed_frames +|= 1;
            return .seed;
        }

        self.invalidateBackingLocked(slot, 0, 0);
        return self.lastDriverErrorLocked(slot);
    }

    fn lastDriverErrorLocked(self: *Engine, slot: *const WindowSlot) scheduler.PresentError {
        switch (self.driver) {
            .vulkan => |*v| return v.renderer.lastPresentError(),
            .d3d11 => |*d| return d.lastPresentError(),
            .gles => |*g| {
                if (g.renderer.last_err) |e| return e;
                if (g.renderer.checkDeviceHealth(g.gl_procs, g.egl_procs)) |e| return e;
                return error.PresentFailed;
            },
            .metal => |*m| {
                if (comptime enable_metal) {
                    const r_st = zrMetalNative2DLastStatus(m.renderer);
                    if (r_st != 0) return mapMetalStatusToPresentError(r_st);
                    if (slot.backing == .metal) {
                        const b_st = metal_ffi.zrMetalBackingLastStatus(slot.backing.metal);
                        if (b_st != 0) return mapMetalStatusToPresentError(b_st);
                    }
                }
                return error.PresentFailed;
            },
            .software, .headless => return error.PresentFailed,
        }
    }

    fn tryPresentVideoOnlyLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
        metal_quads: *const [metal_ffi.MAX_VIDEO_QUADS]ZrMetalVideoQuad,
        metal_quad_count: usize,
    ) bool {
        switch (self.driver) {
            .metal => {
                if (comptime !enable_metal) return false;
                if (metal_quad_count == 0 and !plan.overlay_removed_present) return false;
                const layer_ptr: ?*anyopaque = if (target == .metal_layer) target.metal_layer else null;
                const test_ptr: ?*anyopaque = if (target == .metal_offscreen) target.metal_offscreen else null;
                return metal_ffi.zrMetalPresentVideoOnly(
                    slot.backing.metal,
                    layer_ptr,
                    test_ptr,
                    phys_w,
                    phys_h,
                    metal_quads,
                    @intCast(metal_quad_count),
                ) != 0;
            },
            .gles => |*g| {
                const reg = ext_reg orelse return false;
                if (!plan.hasAnyUnderlayQuads() and !plan.hasAnyOverlayQuads() and !plan.overlay_removed_present) return false;
                const ok = g.video.compositePresentWithPipelineVao(
                    g.gl_procs,
                    g.egl_procs,
                    g.egl_display,
                    reg,
                    slot.window_id,
                    frame_seq,
                    plan.external_slots,
                    plan.paint_scale,
                    plan.color_pipeline,
                    slot.backing.gles.backing_tex,
                    slot.backing.gles.backing_is_f16,
                    target.gl_fbo,
                    phys_w,
                    phys_h,
                    slot.backing.gles.empty_vao,
                );
                if (ok and target == .gl_fbo and target.gl_fbo == 0) {
                    slot.swap_damage_ring.recordFrame(phys_w, phys_h, &.{}, true);
                }
                return ok;
            },
            .d3d11 => |*dr| {
                const reg = ext_reg orelse return false;
                if (!plan.hasAnyUnderlayQuads() and !plan.hasAnyOverlayQuads() and !plan.overlay_removed_present) return false;
                const bsrv = slot.backing.d3d11.backing.srv orelse return false;
                const is_f16 = slot.backing.d3d11.backing.fmt == nd3d.DXGI_FORMAT_R16G16B16A16_FLOAT;
                return dr.compositePresentWithPipeline(
                    reg,
                    slot.window_id,
                    frame_seq,
                    plan.external_slots,
                    plan.paint_scale,
                    bsrv,
                    is_f16,
                    plan.color_pipeline,
                    target,
                    phys_w,
                    phys_h,
                    swap_interval,
                );
            },
            .vulkan => |*v| {
                const reg = ext_reg orelse return false;
                if (!plan.hasAnyUnderlayQuads() and !plan.hasAnyOverlayQuads() and !plan.overlay_removed_present) return false;
                return v.renderer.compositePresentWithPipeline(
                    self.gpa,
                    reg,
                    slot.window_id,
                    frame_seq,
                    plan.external_slots,
                    plan.paint_scale,
                    slot.backing.vulkan.backing.view,
                    slot.backing.vulkan.is_f16,
                    plan.color_pipeline,
                    target,
                    phys_w,
                    phys_h,
                );
            },
            .software => |*sw| {
                const reg = ext_reg orelse return false;
                if (!plan.hasAnyUnderlayQuads() and !plan.hasAnyOverlayQuads() and !plan.overlay_removed_present) return false;
                return sw.compositePresentWithPipeline(
                    reg,
                    slot.window_id,
                    frame_seq,
                    plan.external_slots,
                    plan.paint_scale,
                    plan.color_pipeline,
                    &slot.backing.software,
                    target,
                    phys_w,
                    phys_h,
                );
            },
            .headless => return false,
        }
    }

    fn submitAndPresentCompiledLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
        metal_quads: *const [metal_ffi.MAX_VIDEO_QUADS]ZrMetalVideoQuad,
        metal_quad_count: usize,
    ) bool {
        const g_dirty_y0 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y0 else 0;
        const g_dirty_y1 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y1 else 0;
        const gc_pixels = self.glyph_atlas.colorPixels();
        const gc_w = self.glyph_atlas.colorWidth();
        const gc_h = self.glyph_atlas.colorHeight();
        const gc_dirty_y0 = if (self.glyph_atlas.hasColorDirty()) self.glyph_atlas.colorDirtyY0() else 0;
        const gc_dirty_y1 = if (self.glyph_atlas.hasColorDirty()) self.glyph_atlas.colorDirtyY1() else 0;
        const grad_pixels: []const u8 = if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{};
        const pipe = plan.color_pipeline;

        switch (self.driver) {
            .metal => |*m| {
                if (comptime !enable_metal) return false;
                const layer_ptr: ?*anyopaque = if (target == .metal_layer) target.metal_layer else null;
                const test_ptr: ?*anyopaque = if (target == .metal_offscreen) target.metal_offscreen else null;
                var regions: [compositor.MAX_DAMAGE_RECTS]ZrMetalCopyRegion = undefined;
                if (is_tile) {
                    for (tiles, 0..) |tile, i| {
                        regions[i] = .{
                            .src_x = tile.srcX(),
                            .src_y = tile.srcY(),
                            .dst_x = tile.copy_x,
                            .dst_y = tile.copy_y,
                            .copy_w = tile.copy_w,
                            .copy_h = tile.copy_h,
                        };
                    }
                }
                const quads_ptr: ?[*]const ZrMetalVideoQuad = if (metal_quad_count > 0) metal_quads else null;
                const rc = zrMetalNative2DRenderWithPipeline(
                    m.renderer,
                    slot.backing.metal,
                    layer_ptr,
                    test_ptr,
                    phys_w,
                    phys_h,
                    if (is_tile) 1 else 0,
                    tile_w,
                    tile_h,
                    if (is_tile) &regions else null,
                    if (is_tile) @intCast(tiles.len) else 0,
                    quads_ptr,
                    @intCast(metal_quad_count),
                    if (self.compiler.verts.items.len > 0) self.compiler.verts.items.ptr else null,
                    @intCast(self.compiler.verts.items.len),
                    if (self.compiler.prims.items.len > 0) self.compiler.prims.items.ptr else null,
                    @intCast(self.compiler.prims.items.len),
                    if (self.compiler.clips.items.len > 0) self.compiler.clips.items.ptr else null,
                    @intCast(self.compiler.clips.items.len),
                    if (self.compiler.cmds.items.len > 0) self.compiler.cmds.items.ptr else null,
                    @intCast(self.compiler.cmds.items.len),
                    if (self.glyph_atlas.pixels.len > 0) self.glyph_atlas.pixels.ptr else null,
                    self.glyph_atlas.width,
                    self.glyph_atlas.height,
                    g_dirty_y0,
                    g_dirty_y1,
                    if (gc_pixels.len > 0) gc_pixels.ptr else null,
                    gc_w,
                    gc_h,
                    gc_dirty_y0,
                    gc_dirty_y1,
                    if (grad_pixels.len > 0) grad_pixels.ptr else null,
                    n2d.GRAD_RAMP_WIDTH,
                    self.grad_atlas.height,
                    self.grad_atlas.row_count,
                    if (self.grad_atlas.is_float16) 1 else 0,
                    if (self.compiler.transients.items.len > 0) self.compiler.transients.items.ptr else null,
                    @intCast(self.compiler.transients.items.len),
                    @intCast(n2d.linearBackingMode(pipe)),
                    @intCast(@backingInt(pipe.primaries)),
                    @intCast(@backingInt(pipe.transfer)),
                    pipe.sdr_white_nits,
                    pipe.max_headroom,
                );
                if (rc == 0) return false;
                self.glyph_atlas.clearDirty();
                return true;
            },
            .gles => |*g| {
                const glb = &slot.backing.gles;
                if (!g.renderer.renderWithPipeline(
                    self.gpa,
                    g.gl_procs,
                    glb,
                    is_tile,
                    phys_w,
                    phys_h,
                    tile_w,
                    tile_h,
                    tiles,
                    self.compiler.verts.items,
                    self.compiler.prims.items,
                    self.compiler.clips.items,
                    self.compiler.cmds.items,
                    self.glyph_atlas.pixels,
                    self.glyph_atlas.width,
                    self.glyph_atlas.height,
                    g_dirty_y0,
                    g_dirty_y1,
                    gc_pixels,
                    gc_w,
                    gc_h,
                    gc_dirty_y0,
                    gc_dirty_y1,
                    grad_pixels,
                    n2d.GRAD_RAMP_WIDTH,
                    self.grad_atlas.height,
                    self.grad_atlas.row_count,
                    self.compiler.transients.items,
                    pipe,
                )) return false;
                self.glyph_atlas.clearDirty();

                if (ext_reg != null and plan.hasAnyPresentQuads()) {
                    const ok = g.video.compositePresentWithPipelineVao(
                        g.gl_procs,
                        g.egl_procs,
                        g.egl_display,
                        ext_reg.?,
                        slot.window_id,
                        frame_seq,
                        plan.external_slots,
                        plan.paint_scale,
                        pipe,
                        glb.backing_tex,
                        glb.backing_is_f16,
                        target.gl_fbo,
                        phys_w,
                        phys_h,
                        glb.empty_vao,
                    );
                    if (ok and target == .gl_fbo and target.gl_fbo == 0) {
                        slot.swap_damage_ring.recordFrame(phys_w, phys_h, &.{}, true);
                    }
                    return ok;
                }
                if (target == .gl_fbo and target.gl_fbo == 0) {
                    if (is_tile and tiles.len > 0) {
                        var cur_rects: [compositor.MAX_DAMAGE_RECTS][4]i32 = undefined;
                        const cur_count = @min(tiles.len, compositor.MAX_DAMAGE_RECTS);
                        for (tiles[0..cur_count], 0..) |tile, i| {
                            cur_rects[i] = .{ tile.copy_x, tile.copy_y, tile.copy_w, tile.copy_h };
                        }
                        var pass3_rects: [compositor.MAX_DAMAGE_RECTS][4]i32 = undefined;
                        const dmg_slice: []const [4]i32 = if (g.egl_procs.queryCurrentBufferAge(g.egl_display)) |age|
                            if (slot.swap_damage_ring.unionForAge(age, cur_rects[0..cur_count], phys_w, phys_h, &pass3_rects)) |n|
                                pass3_rects[0..n]
                            else
                                &.{}
                        else
                            &.{};
                        const ok = g.video.presentBackingOnlyWithDamageVao(
                            g.gl_procs,
                            glb.backing_tex,
                            glb.backing_is_f16,
                            pipe,
                            target.gl_fbo,
                            phys_w,
                            phys_h,
                            glb.empty_vao,
                            dmg_slice,
                        );
                        if (ok) {
                            slot.swap_damage_ring.recordFrame(phys_w, phys_h, cur_rects[0..cur_count], false);
                            slot.pending_swap_damage = true;
                            slot.pending_swap_seq = frame_seq;
                            slot.pending_swap_phys_h = phys_h;
                            slot.pending_swap_count = cur_count;
                            @memcpy(slot.pending_swap_rects[0..cur_count], cur_rects[0..cur_count]);
                        }
                        return ok;
                    }
                    const ok = g.video.presentBackingOnlyWithDamageVao(
                        g.gl_procs,
                        glb.backing_tex,
                        glb.backing_is_f16,
                        pipe,
                        target.gl_fbo,
                        phys_w,
                        phys_h,
                        glb.empty_vao,
                        &.{},
                    );
                    if (ok) {
                        slot.swap_damage_ring.recordFrame(phys_w, phys_h, &.{}, true);
                    }
                    return ok;
                }
                return g.video.presentBackingOnlyWithDamageVao(
                    g.gl_procs,
                    glb.backing_tex,
                    glb.backing_is_f16,
                    pipe,
                    target.gl_fbo,
                    phys_w,
                    phys_h,
                    glb.empty_vao,
                    &.{},
                );
            },
            .d3d11 => |*dr| {
                const d3b = &slot.backing.d3d11;
                if (!dr.renderWithPipeline(
                    self.gpa,
                    d3b,
                    is_tile,
                    phys_w,
                    phys_h,
                    tile_w,
                    tile_h,
                    tiles,
                    self.compiler.verts.items,
                    self.compiler.prims.items,
                    self.compiler.clips.items,
                    self.compiler.cmds.items,
                    self.glyph_atlas.pixels,
                    self.glyph_atlas.width,
                    self.glyph_atlas.height,
                    g_dirty_y0,
                    g_dirty_y1,
                    gc_pixels,
                    gc_w,
                    gc_h,
                    gc_dirty_y0,
                    gc_dirty_y1,
                    grad_pixels,
                    n2d.GRAD_RAMP_WIDTH,
                    self.grad_atlas.height,
                    self.grad_atlas.row_count,
                    self.compiler.transients.items,
                    pipe,
                )) return false;
                self.glyph_atlas.clearDirty();

                const backing_srv = d3b.backing.srv orelse return false;
                const is_f16 = d3b.backing.fmt == nd3d.DXGI_FORMAT_R16G16B16A16_FLOAT;
                if (ext_reg != null and plan.hasAnyPresentQuads()) {
                    return dr.compositePresentWithPipeline(
                        ext_reg.?,
                        slot.window_id,
                        frame_seq,
                        plan.external_slots,
                        plan.paint_scale,
                        backing_srv,
                        is_f16,
                        pipe,
                        target,
                        phys_w,
                        phys_h,
                        swap_interval,
                    );
                }
                return dr.presentBackingOnlyWithPipeline(backing_srv, is_f16, pipe, target, phys_w, phys_h, swap_interval);
            },
            .vulkan => |*v| {
                const vkb = &slot.backing.vulkan;
                if (!v.renderer.renderWithPipeline(
                    self.gpa,
                    vkb,
                    is_tile,
                    phys_w,
                    phys_h,
                    tile_w,
                    tile_h,
                    tiles,
                    self.compiler.verts.items,
                    self.compiler.prims.items,
                    self.compiler.clips.items,
                    self.compiler.cmds.items,
                    self.glyph_atlas.pixels,
                    self.glyph_atlas.width,
                    self.glyph_atlas.height,
                    g_dirty_y0,
                    g_dirty_y1,
                    gc_pixels,
                    gc_w,
                    gc_h,
                    gc_dirty_y0,
                    gc_dirty_y1,
                    grad_pixels,
                    n2d.GRAD_RAMP_WIDTH,
                    self.grad_atlas.height,
                    self.grad_atlas.row_count,
                    self.grad_atlas.is_float16,
                    self.compiler.transients.items,
                    pipe,
                )) return false;
                self.glyph_atlas.clearDirty();

                const bview = vkb.backing.view;
                if (bview == 0) return false;
                if (ext_reg != null and plan.hasAnyPresentQuads()) {
                    return v.renderer.compositePresentWithPipeline(
                        self.gpa,
                        ext_reg.?,
                        slot.window_id,
                        frame_seq,
                        plan.external_slots,
                        plan.paint_scale,
                        bview,
                        vkb.is_f16,
                        pipe,
                        target,
                        phys_w,
                        phys_h,
                    );
                }
                return v.renderer.presentBackingOnlyWithPipeline(self.gpa, bview, vkb.is_f16, pipe, target, phys_w, phys_h);
            },
            .software => |*sw| {
                const swb = &slot.backing.software;
                if (!sw.renderWithPipeline(
                    self.gpa,
                    swb,
                    is_tile,
                    phys_w,
                    phys_h,
                    tile_w,
                    tile_h,
                    tiles,
                    pipe,
                    self.compiler.verts.items,
                    self.compiler.prims.items,
                    self.compiler.clips.items,
                    self.compiler.cmds.items,
                    self.glyph_atlas.pixels,
                    self.glyph_atlas.width,
                    self.glyph_atlas.height,
                    gc_pixels,
                    gc_w,
                    gc_h,
                    grad_pixels,
                    n2d.GRAD_RAMP_WIDTH,
                    self.grad_atlas.height,
                    self.grad_atlas.is_float16,
                    self.compiler.transients.items,
                )) return false;
                self.glyph_atlas.clearDirty();

                if (ext_reg != null and plan.hasAnyPresentQuads()) {
                    return sw.compositePresentWithPipeline(
                        ext_reg.?,
                        slot.window_id,
                        frame_seq,
                        plan.external_slots,
                        plan.paint_scale,
                        pipe,
                        swb,
                        target,
                        phys_w,
                        phys_h,
                    );
                }
                return sw.presentBackingOnlyWithPipeline(pipe, swb, target, phys_w, phys_h);
            },
            .headless => return false,
        }
    }

    fn compileTilesWithEvictionRetryLocked(
        self: *Engine,
        plan: *const compositor.CompositePlan,
        tiles: []const compositor.TileRects,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
        hooks: n2d.BackendHooks,
    ) bool {
        var attempt: u8 = 0;
        while (attempt < 2) : (attempt += 1) {
            self.compiler.reset();
            self.grad_atlas.resetForFrame();
            for (tiles) |tile| {
                self.compiler.compileTile(
                    plan,
                    tile,
                    window_id,
                    frame_seq,
                    ext_reg,
                    &self.glyph_atlas,
                    &self.grad_atlas,
                    hooks,
                ) catch return false;
            }
            if (!self.glyph_atlas.full_hit or attempt == 1) return true;
            self.glyph_atlas.reset();
            self.clearStagedBlobsLocked();
        }
        return true;
    }
};

test "Task 1a: Engine win32_hwnd target validation and 0x0 minimized noop guard" {
    const gpa = std.testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var eng = try Engine.init(gpa, io, .{ .headless = {} });
    defer eng.deinit();

    var dummy_hwnd: u8 = 0;
    const win_target: scheduler.PresentTarget = .{ .win32_hwnd = .{ .hwnd = &dummy_hwnd, .transparent = false } };

    // On headless driver, 0x0 still returns InvalidDimensions (not d3d11).
    var plan = compositor.CompositePlan{};
    try std.testing.expectError(
        error.InvalidDimensions,
        eng.presentPlanDetailed(1, win_target, 0, 100, 1, &plan, null, 1),
    );

    // Simulate an active d3d11 driver slot to verify validateTargetForDriver + minimized noop guard.
    eng.driver = .{ .d3d11 = .{} };
    try eng.validateTargetForDriver(win_target);
    const out_w0 = try eng.presentPlanDetailed(1, win_target, 0, 600, 1, &plan, null, 1);
    try std.testing.expectEqual(scheduler.PresentOutcome.noop, out_w0);
    const out_h0 = try eng.presentPlanDetailed(1, win_target, 800, 0, 2, &plan, null, 1);
    try std.testing.expectEqual(scheduler.PresentOutcome.noop, out_h0);
}

//! Zero-Impeller Native GPU Backend (`-Dbackend=native`).
//!
//! - Step 1 (N1): Shared `native_2d` + `native_font` vector/SDF/path/typography core
//!   paired with the pure Apple Metal GPU driver (`native/metal_present.m` +
//!   `native/metal_native.m`).
//! - Step 2 (N2): Cross-platform OpenGL ES 3.0 / OpenGL 3.3 Core + EGL GPU driver
//!   (`src/native_gles.zig` + `src/gles_compositor.zig`) across Linux (X11/Wayland
//!   `DMABUF`), Android (`AHardwareBuffer`), and Windows/macOS (ANGLE), plus lazy
//!   Linux/Android TrueType (`.ttf`/`.ttc`) system font discovery.
//! - Step 3 (N3): Header-free Windows Direct3D 11.1+ / DXGI / HLSL SM 5.0 GPU driver
//!   (`src/native_d3d11.zig`) + DirectWrite system/custom-memory typography & color Emoji
//!   (`src/native_font.zig`), zero ANGLE and zero external DLLs.
//! - Step 4 (N4): Header-free Vulkan 1.1+ GPU driver (`src/native_vulkan.zig`) with
//!   offline-validated SPIR-V 1.1+ SSBO pipeline, 64px dirty-tile `vkCmdCopyImage`, and
//!   cross-platform `DMABUF` / `AHardwareBuffer` / Windows NT Handle YCbCr zero-copy.
//! - Step 5 (N5): Deterministic pure-Zig `@Vector` SIMD CPU software rasterizer & video
//!   compositor (`src/native_sw.zig`) with zero GPU/window dependency and cross-backend
//!   hardware Golden Pixel Parity verification.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("geom.zig");
const canvas = @import("canvas.zig");
const ext = @import("external_texture.zig");
const compositor = @import("compositor.zig");
const scheduler = @import("scheduler.zig");
const gles_comp = @import("gles_compositor.zig");
const nfont = @import("native_font.zig");
const n2d = @import("native_2d.zig");
const ngles = @import("native_gles.zig");
const nd3d = @import("native_d3d11.zig");
const nvk = @import("native_vulkan.zig");
const nsw = @import("native_sw.zig");

const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
const is_windows_d3d11 = builtin.target.os.tag == .windows;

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

extern fn zrMetalPoolPush() ?*anyopaque;
extern fn zrMetalPoolPop(pool: ?*anyopaque) void;
extern fn zrMetalOffscreenCreate(width: c_int, height: c_int) ?*anyopaque;
extern fn zrMetalOffscreenRelease(drawable: ?*anyopaque) void;
extern fn zrMetalOffscreenReadRgba(drawable: ?*anyopaque, out_rgba: [*]u8, width: c_int, height: c_int) c_int;
extern fn zrMetalBackingCreate() ?*anyopaque;
extern fn zrMetalBackingDestroy(backing: ?*anyopaque) void;
extern fn zrMetalBackingInvalidate(backing: ?*anyopaque, keep_w: c_int, keep_h: c_int) void;
extern fn zrMetalBackingIsValid(backing: ?*anyopaque, full_w: c_int, full_h: c_int) c_int;
extern fn zrMetalPresentVideoOnly(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: [*]const ZrMetalVideoQuad,
    quad_count: c_int,
) c_int;
extern fn zrMetalStageIosurfaceToRgba(
    iosurface: *anyopaque,
    format: c_int,
    color_matrix: c_int,
    full_range: c_int,
    dst_rgba: [*]u8,
    dst_w: u32,
    dst_h: u32,
) c_int;
extern fn zrIosurfaceCreateNv12(
    width: u32,
    height: u32,
    y_src: ?[*]const u8,
    y_stride: u32,
    uv_src: ?[*]const u8,
    uv_stride: u32,
) ?*anyopaque;
extern fn zrIosurfaceCreateBgra(
    width: u32,
    height: u32,
    bgra_src: ?[*]const u8,
    src_stride: u32,
) ?*anyopaque;
extern fn zrIosurfaceRelease(iosurface: ?*anyopaque) void;

extern fn zrMetalNative2DCreate() ?*anyopaque;
extern fn zrMetalNative2DDestroy(renderer: ?*anyopaque) void;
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

pub fn formatToMetalCode(fmt: ext.BufferFormat) c_int {
    return switch (fmt) {
        .rgba8 => 0,
        .bgra8 => 1,
        .nv12 => 2,
    };
}

pub const metal = struct {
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
    pub const presentVideoOnly = zrMetalPresentVideoOnly;
    pub const stageIosurfaceToRgba = zrMetalStageIosurfaceToRgba;
    pub const iosurfaceCreateNv12 = zrIosurfaceCreateNv12;
    pub const iosurfaceCreateBgra = zrIosurfaceCreateBgra;
    pub const iosurfaceRelease = zrIosurfaceRelease;
    pub const formatCode = formatToMetalCode;
    pub const convertNv12Cpu = convertNv12ToRgbaCpu;
    pub const collectQuads = Engine.collectMetalQuads;
};

// ---- Context-Agnostic Canvas Bridge (`src/canvas.zig`) ----------------------

pub fn typoCreate(gpa: std.mem.Allocator) ?*anyopaque {
    return if (nfont.TypoContext.create(gpa)) |p| @ptrCast(p) else null;
}

pub fn typoRelease(raw: ?*anyopaque) void {
    if (raw) |p| {
        const ctx: *nfont.TypoContext = @ptrCast(@alignCast(p));
        ctx.destroy();
    }
}

pub fn typoRegisterFont(raw_typo: ?*anyopaque, font_bytes: []const u8, family_alias: []const u8) !void {
    const raw = raw_typo orelse return error.TypographyUnavailable;
    const ctx: *nfont.TypoContext = @ptrCast(@alignCast(raw));
    try ctx.registerFont(font_bytes, family_alias);
}

pub fn paragraphBuild(
    gpa: std.mem.Allocator,
    raw_typo: *anyopaque,
    span_ops: []const canvas.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !canvas.Paragraph {
    return nfont.paragraphBuild(gpa, raw_typo, span_ops, full_text, max_width);
}

pub fn paragraphRelease(raw: ?*anyopaque) void {
    if (raw) |p| {
        const np: *nfont.NativeParagraph = @ptrCast(@alignCast(p));
        np.destroy();
    }
}

pub fn paragraphHitTestByteOnLine(
    raw_para: *anyopaque,
    _: []const u8,
    lines: []const canvas.LineMetric,
    line_idx: usize,
    local_x: f32,
) usize {
    return nfont.paragraphHitTestByteOnLine(raw_para, lines, line_idx, local_x);
}

pub fn pathCreate(ops: []const canvas.PathOp, io_bounds: *geom.Rect) !?*anyopaque {
    // Refine cubic/quadratic Bézier tight bounds by evaluating extremal curve midpoints.
    if (ops.len > 0) {
        var min_x = std.math.inf(f32);
        var min_y = std.math.inf(f32);
        var max_x = -std.math.inf(f32);
        var max_y = -std.math.inf(f32);
        var cur = geom.Point{};
        const incl = struct {
            fn add(p: geom.Point, x0: *f32, y0: *f32, x1: *f32, y1: *f32) void {
                x0.* = @min(x0.*, p.x);
                y0.* = @min(y0.*, p.y);
                x1.* = @max(x1.*, p.x);
                y1.* = @max(y1.*, p.y);
            }
        }.add;
        for (ops) |op| {
            switch (op) {
                .move_to => |pt| {
                    incl(pt, &min_x, &min_y, &max_x, &max_y);
                    cur = pt;
                },
                .line_to => |pt| {
                    incl(pt, &min_x, &min_y, &max_x, &max_y);
                    cur = pt;
                },
                .quad_to => |q| {
                    var step: usize = 1;
                    while (step <= 8) : (step += 1) {
                        const t = @as(f32, @floatFromInt(step)) / 8.0;
                        const u = 1.0 - t;
                        const px = u * u * cur.x + 2.0 * u * t * q.ctrl.x + t * t * q.to.x;
                        const py = u * u * cur.y + 2.0 * u * t * q.ctrl.y + t * t * q.to.y;
                        incl(.{ .x = px, .y = py }, &min_x, &min_y, &max_x, &max_y);
                    }
                    cur = q.to;
                },
                .cubic_to => |c| {
                    var step: usize = 1;
                    while (step <= 12) : (step += 1) {
                        const t = @as(f32, @floatFromInt(step)) / 12.0;
                        const u = 1.0 - t;
                        const px = u * u * u * cur.x + 3.0 * u * u * t * c.c1.x + 3.0 * u * t * t * c.c2.x + t * t * t * c.to.x;
                        const py = u * u * u * cur.y + 3.0 * u * u * t * c.c1.y + 3.0 * u * t * t * c.c2.y + t * t * t * c.to.y;
                        incl(.{ .x = px, .y = py }, &min_x, &min_y, &max_x, &max_y);
                    }
                    cur = c.to;
                },
                .close => {},
            }
        }
        if (max_x > min_x and max_y > min_y) {
            io_bounds.* = .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };
        }
    }
    return null;
}

pub fn pathRelease(_: ?*anyopaque) void {}

const GlTexGraveyard = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    lock: std.atomic.Value(bool) = .init(false),
    alive: bool = true,
    live: std.ArrayListUnmanaged(u32) = .empty,
    dead: std.ArrayListUnmanaged(u32) = .empty,

    fn create(gpa: std.mem.Allocator) !*GlTexGraveyard {
        const g = try gpa.create(GlTexGraveyard);
        g.* = .{ .gpa = gpa };
        return g;
    }

    fn acquireLock(self: *GlTexGraveyard) void {
        while (self.lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn releaseLock(self: *GlTexGraveyard) void {
        self.lock.store(false, .release);
    }

    fn retain(self: *GlTexGraveyard) *GlTexGraveyard {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn dropRef(self: *GlTexGraveyard) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            self.live.deinit(gpa);
            self.dead.deinit(gpa);
            gpa.destroy(self);
        }
    }

    fn trackOwned(self: *GlTexGraveyard, tex_id: u32) bool {
        self.acquireLock();
        defer self.releaseLock();
        if (!self.alive) return false;
        self.dead.ensureTotalCapacity(self.gpa, self.live.items.len + self.dead.items.len + 1) catch return false;
        self.live.append(self.gpa, tex_id) catch return false;
        return true;
    }

    fn retireOwned(self: *GlTexGraveyard, tex_id: u32) void {
        self.acquireLock();
        defer self.releaseLock();
        if (!self.alive) return;
        for (self.live.items, 0..) |id, idx| {
            if (id == tex_id) {
                _ = self.live.swapRemove(idx);
                self.dead.appendAssumeCapacity(tex_id);
                return;
            }
        }
    }

    fn drainDead(self: *GlTexGraveyard, gl: gles_comp.GlProcs) void {
        var batch: [32]u32 = undefined;
        while (true) {
            var n: usize = 0;
            self.acquireLock();
            while (n < batch.len and self.dead.items.len > 0) {
                batch[n] = self.dead.pop().?;
                n += 1;
            }
            self.releaseLock();
            if (n == 0) break;
            for (batch[0..n]) |tid| {
                if (tid != 0) gl.deleteTextures(1, &tid);
            }
        }
    }

    fn shutdownAndDeleteAll(self: *GlTexGraveyard, gl_opt: ?gles_comp.GlProcs) void {
        self.acquireLock();
        self.alive = false;
        var live_local = self.live;
        self.live = .empty;
        var dead_local = self.dead;
        self.dead = .empty;
        self.releaseLock();

        if (gl_opt) |gl| {
            for (live_local.items) |tid| {
                if (tid != 0) gl.deleteTextures(1, &tid);
            }
            for (dead_local.items) |tid| {
                if (tid != 0) gl.deleteTextures(1, &tid);
            }
        }
        live_local.deinit(self.gpa);
        dead_local.deinit(self.gpa);
        self.dropRef();
    }
};

const VkTexGraveyard = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    lock: std.atomic.Value(bool) = .init(false),
    alive: bool = true,
    live: std.ArrayListUnmanaged(nvk.VkOwnedTex) = .empty,
    dead: std.ArrayListUnmanaged(nvk.VkOwnedTex) = .empty,

    fn create(gpa: std.mem.Allocator) !*VkTexGraveyard {
        const g = try gpa.create(VkTexGraveyard);
        g.* = .{ .gpa = gpa };
        return g;
    }

    fn acquireLock(self: *VkTexGraveyard) void {
        while (self.lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn releaseLock(self: *VkTexGraveyard) void {
        self.lock.store(false, .release);
    }

    fn retain(self: *VkTexGraveyard) *VkTexGraveyard {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    fn dropRef(self: *VkTexGraveyard) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            self.live.deinit(gpa);
            self.dead.deinit(gpa);
            gpa.destroy(self);
        }
    }

    fn trackOwned(self: *VkTexGraveyard, tex: nvk.VkOwnedTex) bool {
        self.acquireLock();
        defer self.releaseLock();
        if (!self.alive) return false;
        self.dead.ensureTotalCapacity(self.gpa, self.live.items.len + self.dead.items.len + 1) catch return false;
        self.live.append(self.gpa, tex) catch return false;
        return true;
    }

    fn retireOwned(self: *VkTexGraveyard, view: u64) void {
        self.acquireLock();
        defer self.releaseLock();
        if (!self.alive) return;
        for (self.live.items, 0..) |item, idx| {
            if (item.view == view) {
                const removed = self.live.swapRemove(idx);
                self.dead.appendAssumeCapacity(removed);
                return;
            }
        }
    }

    fn drainDead(self: *VkTexGraveyard, dev: nvk.VkDevice, fns: *const nvk.DeviceFns) void {
        var batch: [16]nvk.VkOwnedTex = undefined;
        while (true) {
            var n: usize = 0;
            self.acquireLock();
            while (n < batch.len and self.dead.items.len > 0) {
                batch[n] = self.dead.pop().?;
                n += 1;
            }
            self.releaseLock();
            if (n == 0) break;
            for (batch[0..n]) |*t| t.destroy(dev, fns);
        }
    }

    fn shutdownAndDeleteAll(self: *VkTexGraveyard, dev_opt: ?nvk.VkDevice, fns_opt: ?*const nvk.DeviceFns) void {
        self.acquireLock();
        self.alive = false;
        var live_local = self.live;
        self.live = .empty;
        var dead_local = self.dead;
        self.dead = .empty;
        self.releaseLock();

        if (dev_opt != null and fns_opt != null) {
            const dev = dev_opt.?;
            const fns = fns_opt.?;
            for (live_local.items) |*t| t.destroy(dev, fns);
            for (dead_local.items) |*t| t.destroy(dev, fns);
        }
        live_local.deinit(self.gpa);
        dead_local.deinit(self.gpa);
        self.dropRef();
    }
};

const NativeTexHandle = struct {
    gpa: std.mem.Allocator,
    vk_view_cache: u64 = 0,
    kind: union(enum) {
        metal: *anyopaque,
        gl_borrowed: u32,
        gl_owned: struct {
            tex_id: u32,
            graveyard: *GlTexGraveyard,
        },
        d3d11_srv: *nd3d.ComObj,
        vk_borrowed: u64,
        vk_owned: struct {
            view: u64,
            graveyard: *VkTexGraveyard,
        },
    },

    fn createMetal(gpa: std.mem.Allocator, mtl_tex: *anyopaque) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{ .gpa = gpa, .kind = .{ .metal = mtl_tex } };
        return h;
    }

    fn createGlBorrowed(gpa: std.mem.Allocator, tex_id: u32) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{ .gpa = gpa, .kind = .{ .gl_borrowed = tex_id } };
        return h;
    }

    fn createGlOwned(gpa: std.mem.Allocator, tex_id: u32, graveyard: *GlTexGraveyard) ?*NativeTexHandle {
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

    fn createD3d11Srv(gpa: std.mem.Allocator, srv: *nd3d.ComObj, add_ref: bool) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        if (add_ref) nd3d.comAddRef(srv);
        h.* = .{ .gpa = gpa, .kind = .{ .d3d11_srv = srv } };
        return h;
    }

    fn createVkBorrowed(gpa: std.mem.Allocator, view: u64) ?*NativeTexHandle {
        const h = gpa.create(NativeTexHandle) catch return null;
        h.* = .{
            .gpa = gpa,
            .vk_view_cache = view,
            .kind = .{ .vk_borrowed = view },
        };
        return h;
    }

    fn createVkOwned(gpa: std.mem.Allocator, tex: nvk.VkOwnedTex, graveyard: *VkTexGraveyard) ?*NativeTexHandle {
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

    fn destroy(self: *NativeTexHandle) void {
        const gpa = self.gpa;
        switch (self.kind) {
            .metal => |m| {
                if (comptime is_apple_metal) zrMetalTexRelease(m);
            },
            .gl_borrowed => {},
            .gl_owned => |g| {
                g.graveyard.retireOwned(g.tex_id);
                g.graveyard.dropRef();
            },
            .d3d11_srv => |srv| nd3d.comRelease(srv),
            .vk_borrowed => {},
            .vk_owned => |v| {
                v.graveyard.retireOwned(v.view);
                v.graveyard.dropRef();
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

pub fn displayListRelease(_: ?*anyopaque) void {}

pub fn displayListTryBuildStatic(
    _: geom.Rect,
    _: []const canvas.RecordedOp,
    _: []const geom.GradientStop,
) ?*anyopaque {
    return null;
}

pub fn convertNv12ToRgbaCpu(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    if (cpu.planes[0].len == 0 or cpu.planes[1].len == 0 or w == 0 or h == 0) return false;
    const s0: usize = if (cpu.strides[0] >= w) cpu.strides[0] else w;
    const uv_w: usize = (w + 1) / 2;
    const s1: usize = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
    if (cpu.planes[0].len < s0 * (h - 1) + w) return false;
    const uv_h: usize = (h + 1) / 2;
    if (cpu.planes[1].len < s1 * (uv_h - 1) + uv_w * 2) return false;

    const full_range = cs.range == .full;
    const bt601 = cs.matrix == .bt601;

    var y_idx: usize = 0;
    while (y_idx < h) : (y_idx += 1) {
        const y_row = cpu.planes[0][y_idx * s0 ..];
        const uv_row = cpu.planes[1][(y_idx / 2) * s1 ..];
        var x_idx: usize = 0;
        while (x_idx < w) : (x_idx += 1) {
            const y_raw: f32 = @as(f32, @floatFromInt(y_row[x_idx])) / 255.0;
            const u_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2])) / 255.0;
            const v_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2 + 1])) / 255.0;

            const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            const cb: f32 = if (!full_range) (u_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (u_raw - (128.0 / 255.0));
            const cr: f32 = if (!full_range) (v_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (v_raw - (128.0 / 255.0));

            const rf = if (bt601) y_val + 1.402 * cr else y_val + 1.5748 * cr;
            const gf = if (bt601) y_val - 0.344136 * cb - 0.714136 * cr else y_val - 0.187324 * cb - 0.468124 * cr;
            const bf = if (bt601) y_val + 1.772 * cb else y_val + 1.8556 * cb;

            const out_off = (y_idx * w + x_idx) * 4;
            dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(rf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(gf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(bf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 3] = 255;
        }
    }
    return true;
}

// ---- Unified Native Engine --------------------------------------------------

const WindowSlot = struct {
    window_id: u32,
    metal_backing: ?*anyopaque = null,
    gl_backing: ngles.NativeGlBacking = .{},
    d3d11_backing: nd3d.NativeD3d11Backing = .{},
    vk_backing: nvk.NativeVkBacking = .{},
    sw_backing: nsw.SwWindowBacking = .{},

    fn destroy(
        self: *WindowSlot,
        gpa: std.mem.Allocator,
        gl_opt: ?gles_comp.GlProcs,
        vk_dev_opt: ?nvk.VkDevice,
        vk_fns_opt: ?*const nvk.DeviceFns,
    ) void {
        if (comptime is_apple_metal) {
            if (self.metal_backing) |mb| {
                zrMetalBackingDestroy(mb);
                self.metal_backing = null;
            }
        }
        self.gl_backing.destroyAll(gl_opt);
        self.d3d11_backing.destroyAll();
        self.vk_backing.destroyAll(vk_dev_opt, vk_fns_opt);
        self.sw_backing.destroyAll(gpa);
    }
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mode: enum { headless, metal, gles, d3d11, vulkan, software },
    caps: ext.ImportCaps = .headless,

    metal_renderer: ?*anyopaque = null,
    gl_procs: ?gles_comp.GlProcs = null,
    egl_procs: gles_comp.EglProcs = .{},
    egl_display: ?*anyopaque = null,
    gles_renderer: ngles.NativeGles2D = .{},
    gles_video: gles_comp.GlesVideoCompositor = .{},
    gl_graveyard: ?*GlTexGraveyard = null,
    d3d11_renderer: nd3d.NativeD3d112D = .{},
    vk_renderer: nvk.NativeVulkan2D = .{},
    vk_graveyard: ?*VkTexGraveyard = null,
    sw_renderer: nsw.NativeSoftware2D = .{},

    glyph_atlas: nfont.GlyphAtlas,
    grad_atlas: n2d.GradientAtlas,
    compiler: n2d.FrameCompiler,
    staged_blobs: std.ArrayListUnmanaged([]u8) = .empty,

    mu: std.Io.Mutex = .init,
    slots: std.ArrayListUnmanaged(WindowSlot) = .empty,

    seed_frames: u64 = 0,
    partial_tile_frames: u64 = 0,
    video_only_frames: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, desc: scheduler.BackendDesc) !Engine {
        switch (desc) {
            .headless => return .{
                .gpa = gpa,
                .io = io,
                .mode = .headless,
                .caps = .headless,
                .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                .grad_atlas = n2d.GradientAtlas.init(gpa),
                .compiler = n2d.FrameCompiler.init(gpa),
            },
            .software => return .{
                .gpa = gpa,
                .io = io,
                .mode = .software,
                .caps = .{ .nv12 = true },
                .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                .grad_atlas = n2d.GradientAtlas.init(gpa),
                .compiler = n2d.FrameCompiler.init(gpa),
            },
            .metal => {
                if (comptime !is_apple_metal) return error.UnsupportedBackend;
                const mr = zrMetalNative2DCreate() orelse return error.MetalRendererInitFailed;
                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .metal,
                    .caps = .{ .iosurface = true, .nv12 = true },
                    .metal_renderer = mr,
                    .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                    .grad_atlas = n2d.GradientAtlas.init(gpa),
                    .compiler = n2d.FrameCompiler.init(gpa),
                };
            },
            .gles => |g| {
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
                const graveyard = try GlTexGraveyard.create(gpa);

                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .gles,
                    .gl_procs = gl,
                    .egl_procs = egl,
                    .egl_display = g.egl_display,
                    .gl_graveyard = graveyard,
                    .caps = gles_comp.detectImportCaps(gl, egl, g.egl_display),
                    .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                    .grad_atlas = n2d.GradientAtlas.init(gpa),
                    .compiler = n2d.FrameCompiler.init(gpa),
                };
            },
            .d3d11 => |d| {
                if (comptime !is_windows_d3d11) return error.UnsupportedBackend;
                const dr = try nd3d.NativeD3d112D.initDevice(d.device, d.prefer_warp);
                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .d3d11,
                    .caps = .{ .dxgi_shared = true, .nv12 = true },
                    .d3d11_renderer = dr,
                    .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                    .grad_atlas = n2d.GradientAtlas.init(gpa),
                    .compiler = n2d.FrameCompiler.init(gpa),
                };
            },
            .vulkan => |v| {
                var vr = try nvk.NativeVulkan2D.initDevice(gpa, v);
                errdefer vr.destroy(gpa);
                const graveyard = try VkTexGraveyard.create(gpa);
                const caps = vr.caps;
                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .vulkan,
                    .caps = caps,
                    .vk_renderer = vr,
                    .vk_graveyard = graveyard,
                    .glyph_atlas = nfont.GlyphAtlas.init(gpa),
                    .grad_atlas = n2d.GradientAtlas.init(gpa),
                    .compiler = n2d.FrameCompiler.init(gpa),
                };
            },
        }
    }

    /// Release all per-window GPU resources and engine state.
    /// Under `.gles`, call on the thread where the EGL/GL context is current.
    pub fn deinit(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        if (self.vk_renderer.dev) |vdev| {
            _ = self.vk_renderer.dfns.deviceWaitIdle(vdev);
        }
        const vk_fns_opt: ?*const nvk.DeviceFns = if (self.vk_renderer.dev != null) &self.vk_renderer.dfns else null;
        for (self.slots.items) |*s| s.destroy(self.gpa, self.gl_procs, self.vk_renderer.dev, vk_fns_opt);
        self.slots.deinit(self.gpa);
        self.slots = .empty;
        self.gles_renderer.destroy(self.gl_procs);
        self.gles_video.destroy(self.gl_procs);
        if (self.gl_graveyard) |gy| {
            gy.shutdownAndDeleteAll(self.gl_procs);
            self.gl_graveyard = null;
        }
        if (self.vk_graveyard) |vgy| {
            vgy.shutdownAndDeleteAll(self.vk_renderer.dev, vk_fns_opt);
            self.vk_graveyard = null;
        }
        self.d3d11_renderer.destroy();
        self.vk_renderer.destroy(self.gpa);
        self.sw_renderer.destroy(self.gpa);
        self.clearStagedBlobsLocked();
        self.staged_blobs.deinit(self.gpa);
        self.compiler.deinit();
        self.grad_atlas.deinit();
        self.glyph_atlas.deinit();
        if (comptime is_apple_metal) {
            if (self.metal_renderer) |mr| {
                zrMetalNative2DDestroy(mr);
                self.metal_renderer = null;
            }
        }
        self.mu.unlock(self.io);
    }

    fn clearStagedBlobsLocked(self: *Engine) void {
        for (self.staged_blobs.items) |b| self.gpa.free(b);
        self.staged_blobs.clearRetainingCapacity();
    }

    pub fn importCaps(self: *const Engine) ext.ImportCaps {
        return self.caps;
    }

    /// Destroy cached backing/tile surfaces for `window_id`.
    /// Under `.gles`, call on the thread where the EGL/GL context is current.
    pub fn destroyWindow(self: *Engine, window_id: u32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.slots.items, 0..) |*s, i| {
            if (s.window_id == window_id) {
                if (self.vk_renderer.dev) |vdev| {
                    _ = self.vk_renderer.dfns.deviceWaitIdle(vdev);
                }
                const vk_fns_opt: ?*const nvk.DeviceFns = if (self.vk_renderer.dev != null) &self.vk_renderer.dfns else null;
                s.destroy(self.gpa, self.gl_procs, self.vk_renderer.dev, vk_fns_opt);
                _ = self.slots.swapRemove(i);
                return;
            }
        }
    }

    pub fn createTextureRgba(self: *Engine, rgba: []const u8, w: u32, h: u32) ?canvas.Texture {
        if (self.mode == .headless) {
            return canvas.Texture.createFromRgba(self.gpa, rgba, w, h);
        }
        if (w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;
        if (rgba.len != expected) return null;

        if (comptime is_apple_metal) {
            if (self.mode == .metal) {
                const cpu_copy = self.gpa.dupe(u8, rgba) catch return null;
                const mtl_tex = zrMetalNative2DUploadRgba(self.metal_renderer, rgba.ptr, w, h) orelse {
                    self.gpa.free(cpu_copy);
                    return null;
                };
                const handle = NativeTexHandle.createMetal(self.gpa, mtl_tex) orelse {
                    zrMetalTexRelease(mtl_tex);
                    self.gpa.free(cpu_copy);
                    return null;
                };
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    handle.destroy();
                    self.gpa.free(cpu_copy);
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .cpu_rgba = cpu_copy,
                    .native_tex = @ptrCast(handle),
                };
                return .{ .inner = inner, .w = w, .h = h };
            }
        }

        if (self.mode == .d3d11) {
            const srv = self.d3d11_renderer.uploadRgbaSrv(rgba.ptr, w, h) orelse return null;
            const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, false) orelse {
                nd3d.comRelease(srv);
                return null;
            };
            const inner = self.gpa.create(canvas.Texture.Inner) catch {
                handle.destroy();
                return null;
            };
            inner.* = .{
                .gpa = self.gpa,
                .byte_len = expected,
                .native_tex = @ptrCast(handle),
            };
            return .{ .inner = inner, .w = w, .h = h };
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
        if (self.mode == .headless) {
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

        if (comptime is_apple_metal) {
            if (self.mode == .metal) {
                const mtl_tex = zrMetalNative2DUploadRgba(self.metal_renderer, rgba_ptr, w, h);
                on_release(release_ctx);
                const valid_tex = mtl_tex orelse return null;
                const handle = NativeTexHandle.createMetal(self.gpa, valid_tex) orelse {
                    zrMetalTexRelease(valid_tex);
                    return null;
                };
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    handle.destroy();
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .native_tex = @ptrCast(handle),
                };
                return .{ .inner = inner, .w = w, .h = h };
            }
        }

        if (self.mode == .d3d11) {
            const srv_opt = self.d3d11_renderer.uploadRgbaSrv(rgba_ptr, w, h);
            on_release(release_ctx);
            const srv = srv_opt orelse return null;
            const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, false) orelse {
                nd3d.comRelease(srv);
                return null;
            };
            const inner = self.gpa.create(canvas.Texture.Inner) catch {
                handle.destroy();
                return null;
            };
            inner.* = .{
                .gpa = self.gpa,
                .byte_len = expected,
                .native_tex = @ptrCast(handle),
            };
            return .{ .inner = inner, .w = w, .h = h };
        }

        if (self.mode == .gles or self.mode == .vulkan or self.mode == .software) {
            var tex = canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx) orelse return null;
            tex.inner.?.owned_rgba = rgba_ptr;
            return tex;
        }

        return canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx);
    }

    pub fn createTextureGl(self: *Engine, gl_tex_id: u32, w: u32, h: u32) ?canvas.Texture {
        if (self.mode != .gles or gl_tex_id == 0 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const handle = NativeTexHandle.createGlBorrowed(self.gpa, gl_tex_id) orelse return null;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(handle),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    /// Wrap a host-owned `ID3D11ShaderResourceView*` (`AddRef`'d on creation and
    /// `Release`'d when the returned `Texture` drops to zero references).
    pub fn createTextureD3d11Srv(self: *Engine, raw_srv: *anyopaque, w: u32, h: u32) ?canvas.Texture {
        if (self.mode != .d3d11 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const srv: *nd3d.ComObj = @ptrCast(@alignCast(raw_srv));
        const handle = NativeTexHandle.createD3d11Srv(self.gpa, srv, true) orelse return null;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(handle),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    /// Return the underlying `ID3D11Device*` when running under `.d3d11` (`null` otherwise).
    pub fn rawD3d11Device(self: *const Engine) ?*anyopaque {
        return if (self.mode == .d3d11) self.d3d11_renderer.rawDevice() else null;
    }

    /// Wrap a borrowed host `VkImageView` (`u64`, in `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`);
    /// releasing the returned `Texture` does NOT destroy the host `VkImageView`.
    pub fn createTextureVkImageView(self: *Engine, raw_view: u64, w: u32, h: u32) ?canvas.Texture {
        if (self.mode != .vulkan or raw_view == 0 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const handle = NativeTexHandle.createVkBorrowed(self.gpa, raw_view) orelse return null;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            handle.destroy();
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(handle),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn rawVkInstance(self: *const Engine) ?*anyopaque {
        return if (self.mode == .vulkan) self.vk_renderer.rawInstance() else null;
    }

    pub fn rawVkPhysicalDevice(self: *const Engine) ?*anyopaque {
        return if (self.mode == .vulkan) self.vk_renderer.rawPhysicalDevice() else null;
    }

    pub fn rawVkDevice(self: *const Engine) ?*anyopaque {
        return if (self.mode == .vulkan) self.vk_renderer.rawDevice() else null;
    }

    pub fn rawVkQueue(self: *const Engine) ?*anyopaque {
        return if (self.mode == .vulkan) self.vk_renderer.rawQueue() else null;
    }

    pub fn vkQueueFamilyIndex(self: *const Engine) u32 {
        return if (self.mode == .vulkan) self.vk_renderer.queue_family else 0;
    }

    pub fn presentPacket(
        self: *Engine,
        pkt: *const scheduler.FramePacket,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        return self.presentPlanInternal(
            pkt.window_id,
            pkt.target,
            pkt.phys_w,
            pkt.phys_h,
            pkt.frame_seq,
            pkt.swap_interval,
            &pkt.plan,
            ext_reg,
        );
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
        return self.presentPlanInternal(window_id, target, phys_w, phys_h, frame_seq, 1, plan, ext_reg);
    }

    fn presentPlanInternal(
        self: *Engine,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (phys_w <= 0 or phys_h <= 0) return false;
        if (self.mode == .headless or target == .headless) {
            if (ext_reg) |reg| {
                for (plan.external_slots) |slot| {
                    _ = reg.acquireForPresent(slot.cmd.stream, window_id, frame_seq);
                }
            }
            if (plan.canSkipUiRaster()) {
                self.video_only_frames +|= 1;
            } else if (!plan.full_repaint and plan.damage.hasAny() and
                compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px) == .atlas)
            {
                self.partial_tile_frames +|= 1;
            } else {
                self.seed_frames +|= 1;
            }
            return true;
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const slot = self.getOrCreateSlotLocked(window_id) orelse return false;
        return switch (self.mode) {
            .metal => self.presentMetalLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .gles => self.presentGlesLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .d3d11 => self.presentD3d11Locked(slot, target, phys_w, phys_h, frame_seq, swap_interval, plan, ext_reg),
            .vulkan => self.presentVulkanLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .software => self.presentSoftwareLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .headless => unreachable,
        };
    }

    fn getOrCreateSlotLocked(self: *Engine, window_id: u32) ?*WindowSlot {
        for (self.slots.items) |*s| {
            if (s.window_id == window_id) return s;
        }
        self.slots.append(self.gpa, .{ .window_id = window_id }) catch return null;
        return &self.slots.items[self.slots.items.len - 1];
    }

    fn ensureTextureHook(raw: *anyopaque, tex: canvas.Texture) ?*anyopaque {
        const self: *Engine = @ptrCast(@alignCast(raw));
        const ti = tex.inner orelse return null;
        if (ti.native_tex) |nt| {
            const handle: *NativeTexHandle = @ptrCast(@alignCast(nt));
            switch (self.mode) {
                .metal => {
                    if (comptime is_apple_metal) {
                        if (handle.kind == .metal) {
                            const mtl_tex = handle.kind.metal;
                            if (zrMetalTexMatchesRendererDevice(self.metal_renderer, mtl_tex) == 0) {
                                if (ti.cpu_rgba) |rgba| {
                                    if (zrMetalNative2DUploadRgba(self.metal_renderer, rgba.ptr, tex.w, tex.h)) |rebound| {
                                        zrMetalTexRelease(mtl_tex);
                                        handle.kind = .{ .metal = rebound };
                                        return rebound;
                                    }
                                }
                                return null;
                            }
                            return mtl_tex;
                        }
                    }
                    return null;
                },
                .gles => return switch (handle.kind) {
                    .gl_borrowed => |gid| if (gid != 0) @ptrFromInt(@as(usize, gid)) else null,
                    .gl_owned => |g| if (g.tex_id != 0) @ptrFromInt(@as(usize, g.tex_id)) else null,
                    else => null,
                },
                .d3d11 => return switch (handle.kind) {
                    .d3d11_srv => |srv| @ptrCast(srv),
                    else => null,
                },
                .vulkan => return switch (handle.kind) {
                    .vk_borrowed, .vk_owned => if (handle.vk_view_cache != 0) @ptrCast(&handle.vk_view_cache) else null,
                    else => null,
                },
                .headless, .software => return null,
            }
        }

        const src_ptr: [*]const u8 = if (ti.cpu_rgba) |s| s.ptr else (ti.owned_rgba orelse return null);
        switch (self.mode) {
            .metal => {
                if (comptime is_apple_metal) {
                    if (zrMetalNative2DUploadRgba(self.metal_renderer, src_ptr, tex.w, tex.h)) |mtl_tex| {
                        const h = NativeTexHandle.createMetal(ti.gpa, mtl_tex) orelse {
                            zrMetalTexRelease(mtl_tex);
                            return null;
                        };
                        ti.native_tex = @ptrCast(h);
                        return mtl_tex;
                    }
                }
            },
            .gles => {
                const gl = self.gl_procs orelse return null;
                const gy = self.gl_graveyard orelse return null;
                if (ngles.NativeGles2D.uploadRgbaTexture(gl, src_ptr, tex.w, tex.h)) |gid| {
                    const h = NativeTexHandle.createGlOwned(ti.gpa, gid, gy) orelse {
                        gl.deleteTextures(1, &gid);
                        return null;
                    };
                    ti.native_tex = @ptrCast(h);
                    if (ti.owned_rgba != null) {
                        ti.owned_rgba = null;
                        if (ti.on_release) |cb| {
                            const ctx = ti.release_ctx;
                            ti.on_release = null;
                            ti.release_ctx = null;
                            cb(ctx);
                        }
                    }
                    return @ptrFromInt(@as(usize, gid));
                }
            },
            .d3d11 => {
                if (self.d3d11_renderer.uploadRgbaSrv(src_ptr, tex.w, tex.h)) |srv| {
                    const h = NativeTexHandle.createD3d11Srv(ti.gpa, srv, false) orelse {
                        nd3d.comRelease(srv);
                        return null;
                    };
                    ti.native_tex = @ptrCast(h);
                    if (ti.owned_rgba != null) {
                        ti.owned_rgba = null;
                        if (ti.on_release) |cb| {
                            const ctx = ti.release_ctx;
                            ti.on_release = null;
                            ti.release_ctx = null;
                            cb(ctx);
                        }
                    }
                    return @ptrCast(srv);
                }
            },
            .vulkan => {
                const vdev = self.vk_renderer.dev orelse return null;
                const vgy = self.vk_graveyard orelse return null;
                if (self.vk_renderer.uploadRgbaTexture(src_ptr, tex.w, tex.h)) |vtex_val| {
                    var vtex = vtex_val;
                    const h = NativeTexHandle.createVkOwned(ti.gpa, vtex, vgy) orelse {
                        vtex.destroy(vdev, &self.vk_renderer.dfns);
                        return null;
                    };
                    ti.native_tex = @ptrCast(h);
                    if (ti.owned_rgba != null) {
                        ti.owned_rgba = null;
                        if (ti.on_release) |cb| {
                            const ctx = ti.release_ctx;
                            ti.on_release = null;
                            ti.release_ctx = null;
                            cb(ctx);
                        }
                    }
                    return @ptrCast(&h.vk_view_cache);
                }
            },
            .headless, .software => {},
        }
        return null;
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
                if (comptime is_apple_metal) {
                    ok = zrMetalStageIosurfaceToRgba(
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
                if (comptime is_windows_d3d11) {
                    if (self.mode == .d3d11) {
                        ok = self.d3d11_renderer.stageDxgiSharedToRgba(
                            dx,
                            frame.color_space,
                            frame.width,
                            frame.height,
                            dst,
                            convertNv12ToRgbaCpu,
                        );
                    }
                }
            },
            .cpu => |cpu| {
                switch (cpu.format) {
                    .rgba8 => {
                        const stride: usize = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                        if (cpu.planes[0].len >= stride * (frame.height - 1) + frame.width * 4) {
                            var row: usize = 0;
                            while (row < frame.height) : (row += 1) {
                                const s_off = row * stride;
                                const d_off = row * frame.width * 4;
                                @memcpy(dst[d_off .. d_off + frame.width * 4], cpu.planes[0][s_off .. s_off + frame.width * 4]);
                            }
                            ok = true;
                        }
                    },
                    .bgra8 => {
                        const stride: usize = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                        if (cpu.planes[0].len >= stride * (frame.height - 1) + frame.width * 4) {
                            var row: usize = 0;
                            while (row < frame.height) : (row += 1) {
                                const s_row = cpu.planes[0][row * stride ..];
                                const d_row = dst[row * frame.width * 4 ..];
                                var x: usize = 0;
                                while (x < frame.width) : (x += 1) {
                                    d_row[x * 4 + 0] = s_row[x * 4 + 2];
                                    d_row[x * 4 + 1] = s_row[x * 4 + 1];
                                    d_row[x * 4 + 2] = s_row[x * 4 + 0];
                                    d_row[x * 4 + 3] = s_row[x * 4 + 3];
                                }
                            }
                            ok = true;
                        }
                    },
                    .nv12 => {
                        ok = convertNv12ToRgbaCpu(cpu, frame.color_space, frame.width, frame.height, dst);
                    },
                }
            },
            else => {},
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

    fn submitMetalCompiledLocked(
        self: *Engine,
        mr: *anyopaque,
        mb: *anyopaque,
        layer_ptr: ?*anyopaque,
        test_dest_ptr: ?*anyopaque,
        phys_w: i32,
        phys_h: i32,
        is_tile: bool,
        tile_w: i32,
        tile_h: i32,
        regions: ?[*]const ZrMetalCopyRegion,
        region_count: usize,
        quads_ptr: ?[*]const ZrMetalVideoQuad,
        quad_count: usize,
    ) bool {
        if (comptime !is_apple_metal) return false;
        const g_dirty_y0 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y0 else 0;
        const g_dirty_y1 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y1 else 0;

        const rc = zrMetalNative2DRender(
            mr,
            mb,
            layer_ptr,
            test_dest_ptr,
            phys_w,
            phys_h,
            if (is_tile) 1 else 0,
            tile_w,
            tile_h,
            regions,
            @intCast(region_count),
            quads_ptr,
            @intCast(quad_count),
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
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels.ptr else null,
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.grad_atlas.row_count,
            if (self.compiler.transients.items.len > 0) self.compiler.transients.items.ptr else null,
            @intCast(self.compiler.transients.items.len),
        );
        if (rc != 0) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentMetalLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (comptime !is_apple_metal) return false;
        const mr = self.metal_renderer orelse return false;

        var layer_ptr: ?*anyopaque = null;
        var test_dest_ptr: ?*anyopaque = null;
        switch (target) {
            .metal_layer => |p| layer_ptr = p,
            .metal_offscreen => |p| test_dest_ptr = p,
            else => return false,
        }

        const pool = zrMetalPoolPush();
        defer zrMetalPoolPop(pool);
        defer self.clearStagedBlobsLocked();

        // Pin `ZrMetalNative2D.device` to target `CAMetalLayer.device` before lazy texture uploads.
        zrMetalNative2DPinTargetDevice(mr, layer_ptr, test_dest_ptr, phys_w, phys_h);

        if (slot.metal_backing == null) {
            slot.metal_backing = zrMetalBackingCreate() orelse return false;
        }
        const mb = slot.metal_backing.?;
        const backing_valid = zrMetalBackingIsValid(mb, phys_w, phys_h) != 0;

        var quads: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]ZrMetalVideoQuad = undefined;
        const quad_count = collectMetalQuads(plan.external_slots, plan.paint_scale, slot.window_id, frame_seq, ext_reg, &quads);
        const quads_ptr: ?[*]const ZrMetalVideoQuad = if (quad_count > 0) &quads else null;

        // Zero-2D-raster fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and quad_count > 0) {
            if (zrMetalPresentVideoOnly(mb, layer_ptr, test_dest_ptr, phys_w, phys_h, &quads, @intCast(quad_count)) != 0) {
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
        };

        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

        switch (partial) {
            .atlas => |*atlas| {
                var compile_ok = self.compileTilesWithEvictionRetryLocked(
                    plan,
                    atlas.slice(),
                    slot.window_id,
                    frame_seq,
                    ext_reg,
                    hooks,
                );
                if (compile_ok) {
                    var regions: [compositor.MAX_DAMAGE_RECTS]ZrMetalCopyRegion = undefined;
                    for (atlas.slice(), 0..) |tile, i| {
                        regions[i] = .{
                            .src_x = tile.srcX(),
                            .src_y = tile.srcY(),
                            .dst_x = tile.copy_x,
                            .dst_y = tile.copy_y,
                            .copy_w = tile.copy_w,
                            .copy_h = tile.copy_h,
                        };
                    }
                    if (self.submitMetalCompiledLocked(
                        mr,
                        mb,
                        layer_ptr,
                        test_dest_ptr,
                        phys_w,
                        phys_h,
                        true,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        &regions,
                        atlas.count,
                        quads_ptr,
                        quad_count,
                    )) {
                        self.partial_tile_frames +|= 1;
                        return true;
                    }
                }
                _ = &compile_ok;
                zrMetalBackingInvalidate(mb, phys_w, phys_h);
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            zrMetalBackingInvalidate(mb, 0, 0);
            return false;
        }

        if (self.submitMetalCompiledLocked(
            mr,
            mb,
            layer_ptr,
            test_dest_ptr,
            phys_w,
            phys_h,
            false,
            0,
            0,
            null,
            0,
            quads_ptr,
            quad_count,
        )) {
            self.seed_frames +|= 1;
            return true;
        }
        zrMetalBackingInvalidate(mb, 0, 0);
        return false;
    }

    fn hasUnderlaySlots(plan: *const compositor.CompositePlan) bool {
        for (plan.external_slots) |s| {
            if (s.mode == .present_underlay) return true;
        }
        return false;
    }

    fn presentGlesBackingToTargetLocked(
        self: *Engine,
        glb: *const ngles.NativeGlBacking,
        gl: gles_comp.GlProcs,
        target_fbo: u32,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (ext_reg != null and hasUnderlaySlots(plan)) {
            return self.gles_video.compositePresent(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                glb.backing_tex,
                target_fbo,
                phys_w,
                phys_h,
            );
        }
        return self.gles_video.presentBackingOnly(gl, glb.backing_tex, target_fbo, phys_w, phys_h);
    }

    fn submitGlesCompiledLocked(
        self: *Engine,
        gl: gles_comp.GlProcs,
        glb: *ngles.NativeGlBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
    ) bool {
        const g_dirty_y0 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y0 else 0;
        const g_dirty_y1 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y1 else 0;

        const ok = self.gles_renderer.render(
            self.gpa,
            gl,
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
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{},
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.grad_atlas.row_count,
            self.compiler.transients.items,
        );
        if (ok) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentGlesLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        const gl = self.gl_procs orelse return false;
        const target_fbo: u32 = switch (target) {
            .gl_fbo => |f| f,
            else => return false,
        };
        defer self.clearStagedBlobsLocked();

        if (self.gl_graveyard) |gy| gy.drainDead(gl);

        const backing_valid = slot.gl_backing.isValidFor(phys_w, phys_h);

        // Zero-2D-raster fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and hasUnderlaySlots(plan)) {
            if (self.gles_video.compositePresent(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                slot.window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                slot.gl_backing.backing_tex,
                target_fbo,
                phys_w,
                phys_h,
            )) {
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
        };

        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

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
                    if (self.submitGlesCompiledLocked(
                        gl,
                        &slot.gl_backing,
                        true,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        atlas.slice(),
                    )) {
                        if (self.presentGlesBackingToTargetLocked(
                            &slot.gl_backing,
                            gl,
                            target_fbo,
                            phys_w,
                            phys_h,
                            slot.window_id,
                            frame_seq,
                            plan,
                            ext_reg,
                        )) {
                            self.partial_tile_frames +|= 1;
                            return true;
                        }
                    }
                }
                slot.gl_backing.valid = false;
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            slot.gl_backing.valid = false;
            return false;
        }

        if (self.submitGlesCompiledLocked(
            gl,
            &slot.gl_backing,
            false,
            phys_w,
            phys_h,
            0,
            0,
            &.{},
        )) {
            if (self.presentGlesBackingToTargetLocked(
                &slot.gl_backing,
                gl,
                target_fbo,
                phys_w,
                phys_h,
                slot.window_id,
                frame_seq,
                plan,
                ext_reg,
            )) {
                self.seed_frames +|= 1;
                return true;
            }
        }
        slot.gl_backing.valid = false;
        return false;
    }

    fn presentD3d11BackingToTargetLocked(
        self: *Engine,
        d3b: *const nd3d.NativeD3d11Backing,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        const backing_srv = d3b.backing.srv orelse return false;
        if (ext_reg != null and hasUnderlaySlots(plan)) {
            return self.d3d11_renderer.compositePresent(
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                backing_srv,
                target,
                phys_w,
                phys_h,
                swap_interval,
            );
        }
        return self.d3d11_renderer.presentBackingOnly(
            backing_srv,
            target,
            phys_w,
            phys_h,
            swap_interval,
        );
    }

    fn submitD3d11CompiledLocked(
        self: *Engine,
        d3b: *nd3d.NativeD3d11Backing,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
    ) bool {
        const g_dirty_y0 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y0 else 0;
        const g_dirty_y1 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y1 else 0;

        const ok = self.d3d11_renderer.render(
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
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{},
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.grad_atlas.row_count,
            self.compiler.transients.items,
        );
        if (ok) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentD3d11Locked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        swap_interval: i32,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (comptime !is_windows_d3d11) return false;
        switch (target) {
            .dxgi_swapchain, .d3d11_rtv, .d3d11_offscreen => {},
            else => return false,
        }
        defer self.clearStagedBlobsLocked();

        const backing_valid = slot.d3d11_backing.isValidFor(phys_w, phys_h);

        // Zero-2D-raster fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and hasUnderlaySlots(plan)) {
            if (slot.d3d11_backing.backing.srv) |bsrv| {
                if (self.d3d11_renderer.compositePresent(
                    ext_reg.?,
                    slot.window_id,
                    frame_seq,
                    plan.external_slots,
                    plan.paint_scale,
                    bsrv,
                    target,
                    phys_w,
                    phys_h,
                    swap_interval,
                )) {
                    self.video_only_frames +|= 1;
                    return true;
                }
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
        };

        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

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
                    if (self.submitD3d11CompiledLocked(
                        &slot.d3d11_backing,
                        true,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        atlas.slice(),
                    )) {
                        if (self.presentD3d11BackingToTargetLocked(
                            &slot.d3d11_backing,
                            target,
                            phys_w,
                            phys_h,
                            slot.window_id,
                            frame_seq,
                            swap_interval,
                            plan,
                            ext_reg,
                        )) {
                            self.partial_tile_frames +|= 1;
                            return true;
                        }
                    }
                }
                slot.d3d11_backing.valid = false;
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            slot.d3d11_backing.valid = false;
            return false;
        }

        if (self.submitD3d11CompiledLocked(
            &slot.d3d11_backing,
            false,
            phys_w,
            phys_h,
            0,
            0,
            &.{},
        )) {
            if (self.presentD3d11BackingToTargetLocked(
                &slot.d3d11_backing,
                target,
                phys_w,
                phys_h,
                slot.window_id,
                frame_seq,
                swap_interval,
                plan,
                ext_reg,
            )) {
                self.seed_frames +|= 1;
                return true;
            }
        }
        slot.d3d11_backing.valid = false;
        return false;
    }

    fn presentVulkanBackingToTargetLocked(
        self: *Engine,
        vkb: *const nvk.NativeVkBacking,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        const bview = vkb.backing.view;
        if (bview == 0) return false;
        if (ext_reg != null and hasUnderlaySlots(plan)) {
            return self.vk_renderer.compositePresent(
                self.gpa,
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                bview,
                target,
                phys_w,
                phys_h,
            );
        }
        return self.vk_renderer.presentBackingOnly(
            self.gpa,
            bview,
            target,
            phys_w,
            phys_h,
        );
    }

    fn submitVulkanCompiledLocked(
        self: *Engine,
        vkb: *nvk.NativeVkBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
    ) bool {
        const g_dirty_y0 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y0 else 0;
        const g_dirty_y1 = if (self.glyph_atlas.hasDirty()) self.glyph_atlas.dirty_y1 else 0;

        const ok = self.vk_renderer.render(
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
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{},
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.grad_atlas.row_count,
            self.compiler.transients.items,
        );
        if (ok) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentVulkanLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        const vdev = self.vk_renderer.dev orelse return false;
        switch (target) {
            .vk_image, .vk_swapchain, .vk_offscreen => {},
            else => return false,
        }
        defer self.clearStagedBlobsLocked();

        if (self.vk_graveyard) |vgy| vgy.drainDead(vdev, &self.vk_renderer.dfns);

        const backing_valid = slot.vk_backing.isValidFor(phys_w, phys_h);

        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and hasUnderlaySlots(plan)) {
            if (self.vk_renderer.compositePresent(
                self.gpa,
                ext_reg.?,
                slot.window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                slot.vk_backing.backing.view,
                target,
                phys_w,
                phys_h,
            )) {
                self.video_only_frames +|= 1;
                return true;
            }
            if (target == .vk_swapchain) return false;
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
        };

        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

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
                    if (self.submitVulkanCompiledLocked(
                        &slot.vk_backing,
                        true,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        atlas.slice(),
                    )) {
                        if (self.presentVulkanBackingToTargetLocked(
                            &slot.vk_backing,
                            target,
                            phys_w,
                            phys_h,
                            slot.window_id,
                            frame_seq,
                            plan,
                            ext_reg,
                        )) {
                            self.partial_tile_frames +|= 1;
                            return true;
                        }
                        if (target == .vk_swapchain) {
                            slot.vk_backing.valid = false;
                            return false;
                        }
                    }
                }
                slot.vk_backing.valid = false;
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            slot.vk_backing.valid = false;
            return false;
        }

        if (self.submitVulkanCompiledLocked(
            &slot.vk_backing,
            false,
            phys_w,
            phys_h,
            0,
            0,
            &.{},
        )) {
            if (self.presentVulkanBackingToTargetLocked(
                &slot.vk_backing,
                target,
                phys_w,
                phys_h,
                slot.window_id,
                frame_seq,
                plan,
                ext_reg,
            )) {
                self.seed_frames +|= 1;
                return true;
            }
        }
        slot.vk_backing.valid = false;
        return false;
    }

    fn submitSoftwareCompiledLocked(
        self: *Engine,
        backing: *nsw.SwWindowBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
    ) bool {
        const ok = self.sw_renderer.render(
            self.gpa,
            backing,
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
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{},
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.compiler.transients.items,
        );
        if (ok) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentSoftwareBackingToTargetLocked(
        self: *Engine,
        backing: *const nsw.SwWindowBacking,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (ext_reg != null and hasUnderlaySlots(plan)) {
            return self.sw_renderer.compositePresent(
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                backing,
                target,
                phys_w,
                phys_h,
            );
        }
        return self.sw_renderer.presentBackingOnly(backing, target, phys_w, phys_h);
    }

    fn presentSoftwareLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (target != .cpu_rgba) return false;
        defer self.clearStagedBlobsLocked();

        const backing_valid = slot.sw_backing.isValidFor(phys_w, phys_h);

        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and hasUnderlaySlots(plan)) {
            if (self.sw_renderer.compositePresent(
                ext_reg.?,
                slot.window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                &slot.sw_backing,
                target,
                phys_w,
                phys_h,
            )) {
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = Engine.ensureTextureHook,
            .stageExternalRgba = Engine.stageExternalHook,
        };
        if (self.glyph_atlas.full_hit) {
            self.glyph_atlas.reset();
        }

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

        switch (partial) {
            .atlas => |*atlas| {
                if (self.compileTilesWithEvictionRetryLocked(
                    plan,
                    atlas.slice(),
                    slot.window_id,
                    frame_seq,
                    ext_reg,
                    hooks,
                ) and
                    self.submitSoftwareCompiledLocked(
                        &slot.sw_backing,
                        true,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        atlas.slice(),
                    ) and
                    self.presentSoftwareBackingToTargetLocked(
                        &slot.sw_backing,
                        target,
                        phys_w,
                        phys_h,
                        slot.window_id,
                        frame_seq,
                        plan,
                        ext_reg,
                    ))
                {
                    self.partial_tile_frames +|= 1;
                    return true;
                }
                slot.sw_backing.valid = false;
                self.clearStagedBlobsLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesWithEvictionRetryLocked(
            plan,
            &full_tile,
            slot.window_id,
            frame_seq,
            ext_reg,
            hooks,
        )) {
            slot.sw_backing.valid = false;
            return false;
        }
        if (self.submitSoftwareCompiledLocked(&slot.sw_backing, false, phys_w, phys_h, 0, 0, &.{}) and
            self.presentSoftwareBackingToTargetLocked(
                &slot.sw_backing,
                target,
                phys_w,
                phys_h,
                slot.window_id,
                frame_seq,
                plan,
                ext_reg,
            ))
        {
            self.seed_frames +|= 1;
            return true;
        }
        slot.sw_backing.valid = false;
        return false;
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
            // Cross-frame glyph cache filled `MAX_ATLAS_HEIGHT`; evict at whole-frame boundary
            // and recompile this frame once so all glyph UVs stay coherent and zero glyphs drop.
            self.glyph_atlas.reset();
            self.clearStagedBlobsLocked();
        }
        return true;
    }
};

// ---- Offscreen Metal GPU Readback & IOSurface Helpers -----------------------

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

// ---- Hardware Native Metal GPU Verification Tests (Zero Impeller) -----------

fn pixelAt(rgba: []const u8, stride_px: u32, x: u32, y: u32) [4]u8 {
    const off = (@as(usize, y) * @as(usize, stride_px) + @as(usize, x)) * 4;
    return .{ rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] };
}

fn expectColorNear(actual: [4]u8, expected: [4]u8, tol: u8) !void {
    inline for (0..4) |c| {
        const diff = if (actual[c] > expected[c]) actual[c] - expected[c] else expected[c] - actual[c];
        if (diff > tol) {
            std.debug.print("pixel mismatch ch={d}: actual={any} expected={any} tol={d}\n", .{ c, actual, expected, tol });
            return error.TestExpectedApproxEq;
        }
    }
}

test "Native Metal GPU: zero-copy NV12 IOSurface + rounded clip + HUD blend + 0-UI-raster Frame 2 + dirty-tile Frame 3" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().iosurface);
    try std.testing.expect(engine.importCaps().nv12);

    var offscreen = try OffscreenTarget.initMetal(320, 200);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const SurfReleaseCtx = struct {
        surf: ?*anyopaque,
        released: *std.atomic.Value(u32),

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (self.surf) |s| {
                zrIosurfaceRelease(s);
                self.surf = null;
            }
            _ = self.released.fetchAdd(1, .acq_rel);
        }
    };

    var released_count = std.atomic.Value(u32).init(0);

    const y_green: [64 * 64]u8 = @splat(173);
    var uv_green: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const surf1 = try TestIosurface.initNv12(64, 64, &y_green, 64, &uv_green, 64);
    var rel1 = SurfReleaseCtx{ .surf = surf1.handle, .released = &released_count };
    var rel1_published = false;
    errdefer if (!rel1_published) if (rel1.surf) |s| zrIosurfaceRelease(s);

    const y_red: [64 * 64]u8 = @splat(63);
    var uv_red: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const badge_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var badge_rec1 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec1.deinit();
    try badge_rec1.fillRect(badge_rect, geom.Color.hex(0x102030));
    var badge_dl1 = try badge_rec1.finish();
    defer badge_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    rel1_published = true;
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel1.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel1,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 3);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to pure red while UI is static -> 0 UI draws + Frame 1 retired!
    const surf2 = try TestIosurface.initNv12(64, 64, &y_red, 64, &uv_red, 64);
    var rel2 = SurfReleaseCtx{ .surf = surf2.handle, .released = &released_count };

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel2.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel2,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.partial_tile_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);

    // Frame 3: Localized 32x32 UI badge turns bright blue -> PartialPresenter `.atlas` dirty-tile update!
    var badge_rec2 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec2.deinit();
    try badge_rec2.fillRect(badge_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var badge_dl2 = try badge_rec2.finish();
    defer badge_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl2, .local_bounds = badge_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native Metal GPU: BackdropFilter over NV12 IOSurface triggers .inline_dl two-pass Gaussian blur" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var y_split: [64 * 64]u8 = undefined;
    var uv_split: [64 * 32]u8 = undefined;
    for (0..64) |row| {
        for (0..64) |col| {
            y_split[row * 64 + col] = if (col < 32) 63 else 32;
        }
    }
    for (0..32) |row| {
        for (0..32) |col| {
            const off = row * 64 + col * 2;
            if (col < 16) {
                uv_split[off] = 102;
                uv_split[off + 1] = 240;
            } else {
                uv_split[off] = 240;
                uv_split[off + 1] = 118;
            }
        }
    }

    var split_surf = try TestIosurface.initNv12(64, 64, &y_split, 64, &uv_split, 64);
    defer split_surf.deinit();

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = split_surf.handle.?, .format = .nv12 } },
    }));

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    const video_box = geom.Rect{ .x = 20, .y = 20, .w = 200, .h = 120 };
    const glass_box = geom.Rect{ .x = 80, .y = 40, .w = 80, .h = 80 };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 1, .{
        .cmd = .{ .stream = stream, .dst = video_box },
        .frame_gen = ext_reg.frameGen(stream),
    });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, &ext_reg));
    ext_reg.onFramePresented(1, 1);

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
}

test "Native Metal GPU: CoreText rich typography (Latin + CJK), concave cubic path, gradients, and box shadows" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 22, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("Zig Render 渲染");
    pb.popStyle();
    var para = try pb.build(220);
    defer para.release();
    try std.testing.expect(para.metrics().height > 10);
    try std.testing.expect(para.hitTestByteOnLine(0, 60) > 0);

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 20, .y = 95 });
    try path_b.cubicTo(.{ .x = 60, .y = 70 }, .{ .x = 120, .y = 135 }, .{ .x = 180, .y = 95 });
    try path_b.lineTo(.{ .x = 180, .y = 130 });
    try path_b.lineTo(.{ .x = 20, .y = 130 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(viewport, geom.Color.hex(0x0B1020));
    const stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 16, .y = 12, .w = 208, .h = 56 },
        .radii = geom.CornerRadii.all(10),
        .blur_radius = 10,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 16, .y = 12, .w = 208, .h = 56 }, geom.CornerRadii.all(10), .{
        .start = .{ .x = 16, .y = 12 },
        .end = .{ .x = 224, .y = 12 },
        .stops = &stops,
    });
    try rec.fillRadialGradient(.{ .x = 192, .y = 96, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 210, .y = 114 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 24, .y = 22 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Concave cubic path interior -> mint green.
    try expectColorNear(pixelAt(readback, 240, 100, 120), .{ 0, 255, 128, 255 }, 10);
    // Radial gradient center at (210, 114) -> bright yellow.
    try expectColorNear(pixelAt(readback, 240, 210, 114), .{ 255, 255, 0, 255 }, 14);

    // Rendered white glyph ink inside gradient banner.
    var bright_glyph_pixels: usize = 0;
    for (24..54) |yy| {
        for (24..200) |xx| {
            const px = pixelAt(readback, 240, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_pixels += 1;
        }
    }
    try std.testing.expect(bright_glyph_pixels > 25);
}

test "Native Metal GPU: memory TTF font, RGBA Texture + owned release, strokePath, and save_opacity layer isolation" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "SyntheticTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "SyntheticTri", .size = 28, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    // Owned 4x4 pure cyan RGBA texture verifying immediate callback release.
    var tex_released = false;
    const ReleaseFlag = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const flag: *bool = @ptrCast(@alignCast(raw.?));
            flag.* = true;
        }
    };
    var cyan_px: [4 * 4 * 4]u8 = undefined;
    var p: usize = 0;
    while (p < cyan_px.len) : (p += 4) {
        cyan_px[p + 0] = 0;
        cyan_px[p + 1] = 220;
        cyan_px[p + 2] = 255;
        cyan_px[p + 3] = 255;
    }
    var tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, ReleaseFlag.cb, &tex_released).?;
    defer tex.release();
    try std.testing.expect(tex_released);

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 135 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 135 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 145 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try bg_rec.drawParagraph(para, .{ .x = 12, .y = 10 });
    try bg_rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 190, .y = 16, .w = 32, .h = 32 }, tex, .nearest);
    try bg_rec.strokeRoundedRect(.{ .x = 190, .y = 60, .w = 32, .h = 32 }, geom.CornerRadii.all(6), geom.Color.rgba(1, 0.5, 0, 1), 4.0);
    try bg_rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    // Two overlapping opaque white rects inside a 50% LayerTree opacity group -> overlap must be ~128, not 191!
    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 100, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 100, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 120, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 100, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Cyan texture sample at (206, 32).
    try expectColorNear(pixelAt(readback, 240, 206, 32), .{ 0, 220, 255, 255 }, 6);
    // Overlap of two white rects inside 50% opacity group at (130, 100) -> ~128 (NOT 191!).
    try expectColorNear(pixelAt(readback, 240, 130, 100), .{ 128, 128, 128, 255 }, 8);
    // Semi-transparent strokePath joint at (80, 135) isolated in transient layer -> ~128 (NOT 191!).
    try expectColorNear(pixelAt(readback, 240, 80, 135), .{ 128, 128, 128, 255 }, 10);
}

test "Native Metal GPU: multi-rect PartialPlan.atlas updates two disjoint badges + rotated clip + inset shadow + drawLine" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(400, 300);
    defer offscreen.deinit();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 400, .h = 300 };
    const b1_rect = geom.Rect{ .x = 16, .y = 16, .w = 28, .h = 28 };
    const b2_rect = geom.Rect{ .x = 350, .y = 250, .w = 28, .h = 28 };

    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.hex(0x182028));
    // Rotated rounded-clipped quad + inset shadow + capsule line in center.
    try bg_rec.save();
    try bg_rec.translate(200, 150);
    try bg_rec.rotateDeg(45);
    try bg_rec.clipRoundedRect(.{ .x = -40, .y = -40, .w = 80, .h = 80 }, geom.CornerRadii.all(12));
    try bg_rec.fillRect(.{ .x = -50, .y = -50, .w = 100, .h = 100 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = -40, .y = -40, .w = 80, .h = 80 },
        .radii = geom.CornerRadii.all(12),
        .blur_radius = 8,
        .spread = 2,
        .color = geom.Color.rgba(0, 0, 0, 0.8),
        .inset = true,
    });
    try bg_rec.restore();
    try bg_rec.drawLine(.{ .x = 20, .y = 260 }, .{ .x = 120, .y = 260 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var b1_init = canvas.Recorder.init(gpa, b1_rect);
    defer b1_init.deinit();
    try b1_init.fillRect(b1_rect, geom.Color.hex(0x182028));
    var b1_dl1 = try b1_init.finish();
    defer b1_dl1.release();

    var b2_init = canvas.Recorder.init(gpa, b2_rect);
    defer b2_init.deinit();
    try b2_init.fillRect(b2_rect, geom.Color.hex(0x182028));
    var b2_dl1 = try b2_init.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    {
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 2, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 400, 300, 1, &plan, null));
    }
    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);

    // Frame 2: Mutate BOTH top-left and bottom-right badges -> multi-rect `.atlas` update!
    var b1_next = canvas.Recorder.init(gpa, b1_rect);
    defer b1_next.deinit();
    try b1_next.fillRect(b1_rect, geom.Color.rgba(1, 0, 1, 1));
    var b1_dl2 = try b1_next.finish();
    defer b1_dl2.release();

    var b2_next = canvas.Recorder.init(gpa, b2_rect);
    defer b2_next.deinit();
    try b2_next.fillRect(b2_rect, geom.Color.rgba(1, 1, 0, 1));
    var b2_dl2 = try b2_next.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 2, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 400, 300, 2, &plan, null));
    }
    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);

    const readback = try gpa.alloc(u8, 400 * 300 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Top-left badge -> magenta; bottom-right badge -> yellow; center rotated diamond -> red; capsule line -> green.
    try expectColorNear(pixelAt(readback, 400, 30, 30), .{ 255, 0, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 400, 364, 264), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 400, 200, 150), .{ 230, 51, 51, 255 }, 12);
    try expectColorNear(pixelAt(readback, 400, 70, 260), .{ 0, 255, 0, 255 }, 8);
}

test "R1-M2: GlyphAtlas 4096-row saturation evicts cleanly and renders post-overflow CJK glyphs on Metal GPU" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    // Simulate an atlas whose shelves have consumed 4088 of 4096 rows across a long CJK session.
    engine.glyph_atlas.shelf_y = 4088;
    engine.glyph_atlas.shelf_h = 8;

    var offscreen = try OffscreenTarget.initMetal(200, 100);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 36, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("永字八法");
    pb.popStyle();
    var para = try pb.build(190);
    defer para.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 200, .h = 100 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawParagraph(para, .{ .x = 12, .y = 16 });
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 200, 100, 1, &plan, null));
    try std.testing.expect(!engine.glyph_atlas.full_hit);
    try std.testing.expect(engine.glyph_atlas.shelf_y < 200);

    const readback = try gpa.alloc(u8, 200 * 100 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    var bright_glyph_px: usize = 0;
    for (16..80) |yy| {
        for (12..190) |xx| {
            const px = pixelAt(readback, 200, @intCast(xx), @intCast(yy));
            if (px[0] > 180 and px[1] > 180 and px[2] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 40);
}

// ---- Hardware Native OpenGL ES 3.0 + EGL (ANGLE) Verification Tests ---------

const AngleTestContext = struct {
    const is_posix_dl = builtin.target.os.tag == .macos or builtin.target.os.tag == .linux;
    const dl = if (is_posix_dl) struct {
        extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
        extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
        extern "c" fn dlclose(handle: *anyopaque) c_int;
    } else struct {};

    const EglGetDisplayFn = *const fn (?*anyopaque) callconv(.c) ?*anyopaque;
    const EglInitializeFn = *const fn (?*anyopaque, ?*i32, ?*i32) callconv(.c) u32;
    const EglBindApiFn = *const fn (u32) callconv(.c) u32;
    const EglChooseConfigFn = *const fn (?*anyopaque, [*]const i32, *?*anyopaque, i32, *i32) callconv(.c) u32;
    const EglCreatePbufferSurfaceFn = *const fn (?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglCreateContextFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglMakeCurrentFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroySurfaceFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroyContextFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglTerminateBoolFn = *const fn (?*anyopaque) callconv(.c) u32;
    const EglGetProcAddressFn = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const GlReadPixelsFn = *const fn (i32, i32, i32, i32, u32, u32, *anyopaque) callconv(.c) void;
    const GlIsTextureFn = *const fn (u32) callconv(.c) u8;

    gpa: std.mem.Allocator,
    width: u32,
    height: u32,
    gles_lib: *anyopaque,
    egl_lib: *anyopaque,
    dpy: *anyopaque,
    surf: *anyopaque,
    gl_ctx: *anyopaque,
    egl_get_proc: EglGetProcAddressFn,
    egl_make_current: EglMakeCurrentFn,
    egl_destroy_surface: EglDestroySurfaceFn,
    egl_destroy_context: EglDestroyContextFn,
    egl_terminate: EglTerminateBoolFn,
    gl_read_pixels: GlReadPixelsFn,
    gl_is_texture: GlIsTextureFn,

    fn resolveProc(name: [*:0]const u8, raw: ?*anyopaque) callconv(.c) ?*anyopaque {
        if (comptime !is_posix_dl) return null;
        const self: *const AngleTestContext = @ptrCast(@alignCast(raw.?));
        if (dl.dlsym(self.gles_lib, name)) |p| return p;
        if (dl.dlsym(self.egl_lib, name)) |p| return p;
        return self.egl_get_proc(name);
    }

    fn initPbuffer(gpa: std.mem.Allocator, width: u32, height: u32) !?*AngleTestContext {
        if (comptime !is_posix_dl) return null;
        const rtld_now_global: c_int = if (builtin.target.os.tag == .macos) (0x2 | 0x8) else (0x2 | 0x100);
        const gles_lib = (if (builtin.target.os.tag == .macos)
            (dl.dlopen("zig-out/lib/libGLESv2.dylib", rtld_now_global) orelse dl.dlopen("./libGLESv2.dylib", rtld_now_global))
        else
            (dl.dlopen("libGLESv2.so.2", rtld_now_global) orelse dl.dlopen("libGLESv2.so", rtld_now_global))) orelse return null;
        errdefer _ = dl.dlclose(gles_lib);

        const egl_lib = (if (builtin.target.os.tag == .macos)
            (dl.dlopen("zig-out/lib/libEGL.dylib", rtld_now_global) orelse dl.dlopen("./libEGL.dylib", rtld_now_global))
        else
            (dl.dlopen("libEGL.so.1", rtld_now_global) orelse dl.dlopen("libEGL.so", rtld_now_global))) orelse return null;
        errdefer _ = dl.dlclose(egl_lib);

        const eglGetDisplay: EglGetDisplayFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetDisplay") orelse return null));
        const eglInitialize: EglInitializeFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglInitialize") orelse return null));
        const eglBindAPI: EglBindApiFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglBindAPI") orelse return null));
        const eglChooseConfig: EglChooseConfigFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglChooseConfig") orelse return null));
        const eglCreatePbufferSurface: EglCreatePbufferSurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreatePbufferSurface") orelse return null));
        const eglCreateContext: EglCreateContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreateContext") orelse return null));
        const eglMakeCurrent: EglMakeCurrentFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglMakeCurrent") orelse return null));
        const eglDestroySurface: EglDestroySurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroySurface") orelse return null));
        const eglDestroyContext: EglDestroyContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroyContext") orelse return null));
        const eglTerminate: EglTerminateBoolFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglTerminate") orelse return null));
        const eglGetProcAddress: EglGetProcAddressFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetProcAddress") orelse return null));

        const dpy = eglGetDisplay(null) orelse return null;
        if (eglInitialize(dpy, null, null) == 0) return null;
        errdefer _ = eglTerminate(dpy);
        _ = eglBindAPI(0x30A0); // EGL_OPENGL_ES_API

        const cfg_attrs = [_]i32{
            0x3033, 0x0001, // EGL_SURFACE_TYPE, EGL_PBUFFER_BIT
            0x3040, 0x0040, // EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT
            0x3024, 8,
            0x3023, 8,
            0x3022, 8,
            0x3021, 8,
            0x3038,
        };
        var cfg: ?*anyopaque = null;
        var num_cfg: i32 = 0;
        if (eglChooseConfig(dpy, &cfg_attrs, &cfg, 1, &num_cfg) == 0 or num_cfg == 0 or cfg == null) return null;

        const pbuf_attrs = [_]i32{
            0x3057, @intCast(width),
            0x3056, @intCast(height),
            0x3038,
        };
        const surf = eglCreatePbufferSurface(dpy, cfg, &pbuf_attrs) orelse return null;
        errdefer _ = eglDestroySurface(dpy, surf);

        const ctx_attrs = [_]i32{ 0x3098, 3, 0x3038 };
        const gl_ctx = eglCreateContext(dpy, cfg, null, &ctx_attrs) orelse return null;
        errdefer _ = eglDestroyContext(dpy, gl_ctx);

        if (eglMakeCurrent(dpy, surf, surf, gl_ctx) == 0) return null;
        errdefer _ = eglMakeCurrent(dpy, null, null, null);

        const self = try gpa.create(AngleTestContext);
        self.* = .{
            .gpa = gpa,
            .width = width,
            .height = height,
            .gles_lib = gles_lib,
            .egl_lib = egl_lib,
            .dpy = dpy,
            .surf = surf,
            .gl_ctx = gl_ctx,
            .egl_get_proc = eglGetProcAddress,
            .egl_make_current = eglMakeCurrent,
            .egl_destroy_surface = eglDestroySurface,
            .egl_destroy_context = eglDestroyContext,
            .egl_terminate = eglTerminate,
            .gl_read_pixels = undefined,
            .gl_is_texture = undefined,
        };
        self.gl_read_pixels = @ptrCast(@alignCast(resolveProc("glReadPixels", self) orelse {
            gpa.destroy(self);
            return null;
        }));
        self.gl_is_texture = @ptrCast(@alignCast(resolveProc("glIsTexture", self) orelse {
            gpa.destroy(self);
            return null;
        }));
        return self;
    }

    fn deinit(self: *AngleTestContext) void {
        if (comptime is_posix_dl) {
            _ = self.egl_make_current(self.dpy, null, null, null);
            _ = self.egl_destroy_context(self.dpy, self.gl_ctx);
            _ = self.egl_destroy_surface(self.dpy, self.surf);
            _ = self.egl_terminate(self.dpy);
            _ = dl.dlclose(self.egl_lib);
            _ = dl.dlclose(self.gles_lib);
        }
        self.gpa.destroy(self);
    }

    fn backendDesc(self: *AngleTestContext) scheduler.BackendDesc {
        return .{
            .gles = .{
                .get_proc_address = AngleTestContext.resolveProc,
                .proc_ctx = self,
                .egl_display = self.dpy,
            },
        };
    }

    fn readTopDownRgba(self: *const AngleTestContext, out_top_down: []u8) !void {
        const row_bytes = @as(usize, self.width) * 4;
        const total = row_bytes * @as(usize, self.height);
        try std.testing.expect(out_top_down.len >= total);
        const raw = try self.gpa.alloc(u8, total);
        defer self.gpa.free(raw);
        self.gl_read_pixels(0, 0, @intCast(self.width), @intCast(self.height), gles_comp.GlProcs.GL_RGBA, gles_comp.GlProcs.GL_UNSIGNED_BYTE, raw.ptr);
        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            const src_row = (@as(usize, self.height) - 1 - y) * row_bytes;
            const dst_row = y * row_bytes;
            @memcpy(out_top_down[dst_row .. dst_row + row_bytes], raw[src_row .. src_row + row_bytes]);
        }
    }
};

test "Native GLES 3.0 + EGL (ANGLE): NV12 rounded video underlay + HUD blend + 0-UI-raster Frame 2 + multi-rect dirty-tile Frame 3" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 320, 200)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var released_count = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const badge1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const badge2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, badge1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(badge1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, badge2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(badge2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    // Frame 1: Full seed of 1x GL backing + DestinationOut rounded punch-hole + NV12 green video + 50% white HUD.
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = badge1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = badge2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to pure red while UI is static -> 0-UI-raster `video_only_frames` + Frame 1 retired!
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = badge1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = badge2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);

    // Frame 3: Mutate two disjoint 32x32 badges (blue + yellow) -> multi-rect `.atlas` `glBlitFramebuffer`!
    var b1_rec2 = canvas.Recorder.init(gpa, badge1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(badge1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, badge2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(badge2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = badge1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = badge2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try angle.readTopDownRgba(readback);
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native GLES 3.0 + EGL (ANGLE): BackdropFilter frosted glass over split NV12 triggers .inline_dl two-pass Gaussian blur" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 240, 160)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var y_split: [64 * 64]u8 = undefined;
    var uv_split: [64 * 32]u8 = undefined;
    for (0..64) |row| {
        for (0..64) |col| {
            y_split[row * 64 + col] = if (col < 32) 63 else 32;
        }
    }
    for (0..32) |row| {
        for (0..32) |col| {
            const off = row * 64 + col * 2;
            if (col < 16) {
                uv_split[off] = 102;
                uv_split[off + 1] = 240;
            } else {
                uv_split[off] = 240;
                uv_split[off + 1] = 118;
            }
        }
    }

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_split, &uv_split },
            .strides = .{ 64, 64 },
            .format = .nv12,
        } },
    }));

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    const video_box = geom.Rect{ .x = 20, .y = 20, .w = 200, .h = 120 };
    const glass_box = geom.Rect{ .x = 80, .y = 40, .w = 80, .h = 80 };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 1, .{
        .cmd = .{ .stream = stream, .dst = video_box },
        .frame_gen = ext_reg.frameGen(stream),
    });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);

    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 240, 160, 1, &plan, &ext_reg));
    ext_reg.onFramePresented(1, 1);

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
    try expectColorNear(pixelAt(readback, 240, 200, 80), .{ 0, 0, 255, 255 }, 10);
}

test "Native GLES 3.0 + EGL (ANGLE): typography, concave cubic path, gradients, shadows, rotated clip, save_opacity/strokePath isolation, and createTextureGl" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 320, 200)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();
    const gl = engine.gl_procs.?;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "GlesTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "GlesTri", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(180);
    defer para.release();

    // 1. Owned RGBA texture (cyan) verifying immediate producer release callback.
    var owned_released = false;
    const ReleaseFlag = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const flag: *bool = @ptrCast(@alignCast(raw.?));
            flag.* = true;
        }
    };
    var cyan_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < cyan_px.len) : (i += 4) {
            cyan_px[i + 0] = 0;
            cyan_px[i + 1] = 220;
            cyan_px[i + 2] = 255;
            cyan_px[i + 3] = 255;
        }
    }
    var owned_tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, ReleaseFlag.cb, &owned_released).?;
    defer owned_tex.release();
    try std.testing.expect(!owned_released);

    // 2. Borrowed host GL texture (`createTextureGl` magenta) — `release()` must NOT delete host GL ID.
    var mag_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < mag_px.len) : (i += 4) {
            mag_px[i + 0] = 255;
            mag_px[i + 1] = 0;
            mag_px[i + 2] = 200;
            mag_px[i + 3] = 255;
        }
    }
    const host_gl_id = ngles.NativeGles2D.uploadRgbaTexture(gl, &mag_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_gl_id);
    var borrowed_tex = engine.createTextureGl(host_gl_id, 4, 4).?;

    // 3. Concave cubic Bézier Non-Zero path + semi-transparent 2-segment strokePath.
    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 185 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 12, .y = 10, .w = 150, .h = 46 },
        .radii = geom.CornerRadii.all(8),
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 12, .y = 10, .w = 150, .h = 46 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 12, .y = 10 },
        .end = .{ .x = 162, .y = 10 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 18, .y = 18 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    try rec.fillRadialGradient(.{ .x = 175, .y = 12, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 193, .y = 30 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 225, .y = 14, .w = 28, .h = 28 }, owned_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 265, .y = 14, .w = 28, .h = 28 }, borrowed_tex, .nearest);
    try rec.save();
    try rec.translate(270, 100);
    try rec.rotateDeg(45);
    try rec.clipRoundedRect(.{ .x = -24, .y = -24, .w = 48, .h = 48 }, geom.CornerRadii.all(8));
    try rec.fillRect(.{ .x = -32, .y = -32, .w = 64, .h = 64 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try rec.drawLine(.{ .x = 120, .y = 175 }, .{ .x = 190, .y = 175 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try rec.finish();
    defer bg_dl.release();

    // Overlapping white rects inside 50% save_opacity group -> overlap must be ~128, not 191.
    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 155, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 155, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 175, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 155, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    // Verify `GlStateGuard` preserves caller scissor box and texture units 0..2 across `presentPlan`.
    const host_u0 = ngles.NativeGles2D.uploadRgbaTexture(gl, &cyan_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_u0);
    const host_u1 = ngles.NativeGles2D.uploadRgbaTexture(gl, &mag_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE0);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_u0);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE1);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE2);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_gl_id);
    gl.scissor(7, 11, 53, 61);

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, null));
    try std.testing.expect(owned_released);

    var sc_after: [4]i32 = .{ 0, 0, 0, 0 };
    gl.getIntegerv(gles_comp.GlProcs.GL_SCISSOR_BOX, &sc_after);
    try std.testing.expectEqual([4]i32{ 7, 11, 53, 61 }, sc_after);

    var active_after: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_ACTIVE_TEXTURE, @ptrCast(&active_after));
    try std.testing.expectEqual(@as(i32, @intCast(gles_comp.GlProcs.GL_TEXTURE2)), active_after);
    var bound_u2: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u2));
    try std.testing.expectEqual(@as(i32, @intCast(host_gl_id)), bound_u2);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE1);
    var bound_u1: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u1));
    try std.testing.expectEqual(@as(i32, @intCast(host_u1)), bound_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE0);
    var bound_u0: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u0));
    try std.testing.expectEqual(@as(i32, @intCast(host_u0)), bound_u0);

    borrowed_tex.release();
    try std.testing.expect(angle.gl_is_texture(host_gl_id) != 0);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    // Concave cubic path interior -> mint green.
    try expectColorNear(pixelAt(readback, 320, 80, 110), .{ 0, 255, 128, 255 }, 10);
    // Radial gradient center -> yellow.
    try expectColorNear(pixelAt(readback, 320, 193, 30), .{ 255, 255, 0, 255 }, 14);
    // Owned cyan texture & borrowed magenta GL texture.
    try expectColorNear(pixelAt(readback, 320, 239, 28), .{ 0, 220, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 279, 28), .{ 255, 0, 200, 255 }, 6);
    // Rotated rounded-clipped diamond center -> red; outside 45-deg clip corner -> black.
    try expectColorNear(pixelAt(readback, 320, 270, 100), .{ 230, 51, 51, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 240, 70), .{ 0, 0, 0, 255 }, 4);
    // 50% opacity group overlap at (185, 100) -> ~128 (NOT 191).
    try expectColorNear(pixelAt(readback, 320, 185, 100), .{ 128, 128, 128, 255 }, 8);
    // Semi-transparent strokePath joint at (80, 170) -> ~128 (NOT 191).
    try expectColorNear(pixelAt(readback, 320, 80, 170), .{ 128, 128, 128, 255 }, 10);
    // Capsule line -> green.
    try expectColorNear(pixelAt(readback, 320, 155, 175), .{ 0, 255, 0, 255 }, 8);

    // Rendered white TTF glyph ink inside gradient banner.
    var bright_glyph_px: usize = 0;
    for (18..48) |yy| {
        for (18..120) |xx| {
            const px = pixelAt(readback, 320, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 20);
}

test "NativeTexHandle.createGlOwned: OOM rollback never double-queues GL texture ID in graveyard" {
    const gpa = std.testing.allocator;
    const gy = try GlTexGraveyard.create(gpa);

    var succeeded = false;
    var fail_idx: usize = 0;
    while (fail_idx < 8) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (NativeTexHandle.createGlOwned(fa.allocator(), 777, gy)) |h| {
            try std.testing.expectEqual(@as(usize, 1), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
            h.destroy();
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 1), gy.dead.items.len);
            try std.testing.expectEqual(@as(u32, 777), gy.dead.items[0]);
            succeeded = true;
            break;
        } else {
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
        }
    }
    try std.testing.expect(succeeded);
    gy.shutdownAndDeleteAll(null);
}

test "Native GLES 3.0 + EGL (ANGLE): worker-thread createTextureRgba/Owned without EGL context + non-finite BackdropFilter sigma" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 160, 100)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var drawn_releases = std.atomic.Value(u32).init(0);
    var unused_releases = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    var green_px: [4 * 4 * 4]u8 = undefined;
    var amber_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < green_px.len) : (i += 4) {
            green_px[i + 0] = 0;
            green_px[i + 1] = 240;
            green_px[i + 2] = 60;
            green_px[i + 3] = 255;

            amber_px[i + 0] = 255;
            amber_px[i + 1] = 180;
            amber_px[i + 2] = 0;
            amber_px[i + 3] = 255;
        }
    }

    const WorkerState = struct {
        eng: *Engine,
        green: *const [4 * 4 * 4]u8,
        amber: *const [4 * 4 * 4]u8,
        drawn_rel: *std.atomic.Value(u32),
        unused_rel: *std.atomic.Value(u32),
        out_rgba_tex: ?canvas.Texture = null,
        out_owned_tex: ?canvas.Texture = null,
        ok: bool = false,

        fn run(st: *@This()) void {
            const t1 = st.eng.createTextureRgba(st.green, 4, 4) orelse return;
            const t2 = st.eng.createTextureRgbaOwned(
                st.amber,
                st.amber.len,
                4,
                4,
                ReleaseCounter.cb,
                st.drawn_rel,
            ) orelse return;
            var t3 = st.eng.createTextureRgbaOwned(
                st.amber,
                st.amber.len,
                4,
                4,
                ReleaseCounter.cb,
                st.unused_rel,
            ) orelse return;
            t3.release();
            st.out_rgba_tex = t1;
            st.out_owned_tex = t2;
            st.ok = true;
        }
    };

    var ws = WorkerState{
        .eng = &engine,
        .green = &green_px,
        .amber = &amber_px,
        .drawn_rel = &drawn_releases,
        .unused_rel = &unused_releases,
    };
    const worker = try std.Thread.spawn(.{}, WorkerState.run, .{&ws});
    worker.join();

    try std.testing.expect(ws.ok);
    try std.testing.expectEqual(@as(u32, 0), drawn_releases.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), unused_releases.load(.acquire));

    var rgba_tex = ws.out_rgba_tex.?;
    defer rgba_tex.release();
    var owned_tex = ws.out_owned_tex.?;
    defer owned_tex.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 160, .h = 100 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 10, .y = 10, .w = 30, .h = 30 }, rgba_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 50, .y = 10, .w = 30, .h = 30 }, owned_tex, .nearest);
    try rec.fillRect(.{ .x = 90, .y = 10, .w = 30, .h = 80 }, geom.Color.rgba(1, 0, 0, 1));
    try rec.fillRect(.{ .x = 120, .y = 10, .w = 30, .h = 80 }, geom.Color.rgba(0, 0, 1, 1));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{
            .rect = .{ .x = 100, .y = 20, .w = 40, .h = 60 },
            .radii = geom.CornerRadii.all(6),
            .blur_sigma = std.math.inf(f32),
        },
        .dl_gen = 1,
    });
    _ = try tree.addBackdropFilter(gpa, root, 3, .{
        .filter = .{
            .rect = .{ .x = 10, .y = 60, .w = 30, .h = 30 },
            .blur_sigma = std.math.nan(f32),
        },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 160, 100, 1, &plan, null));
    try std.testing.expectEqual(@as(u32, 1), drawn_releases.load(.acquire));

    const readback = try gpa.alloc(u8, 160 * 100 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 160, 25, 25), .{ 0, 240, 60, 255 }, 6);
    try expectColorNear(pixelAt(readback, 160, 65, 25), .{ 255, 180, 0, 255 }, 6);
    const blurred_seam = pixelAt(readback, 160, 120, 50);
    try std.testing.expect(blurred_seam[0] > 70 and blurred_seam[2] > 70);
}

// ---- Native Direct3D 11 + DirectWrite Verification Tests --------------------

test "NativeTexHandle.createD3d11Srv: COM AddRef/Release ref-count balance and OOM safety" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const win_cc: std.builtin.CallingConvention = if (is_windows_d3d11) .winapi else .c;

    if (comptime !is_windows_d3d11) {
        try std.testing.expectError(error.UnsupportedBackend, Engine.init(gpa, io, .{ .d3d11 = .{} }));
    }

    const MockSrv = extern struct {
        com: nd3d.ComObj,
        refs: u32,

        fn queryInterface(_: *nd3d.ComObj, _: *const nd3d.GUID, out: *?*anyopaque) callconv(win_cc) i32 {
            out.* = null;
            return -2147467262; // E_NOINTERFACE
        }

        fn addRef(raw: *nd3d.ComObj) callconv(win_cc) u32 {
            const self: *@This() = @fieldParentPtr("com", raw);
            self.refs += 1;
            return self.refs;
        }

        fn release(raw: *nd3d.ComObj) callconv(win_cc) u32 {
            const self: *@This() = @fieldParentPtr("com", raw);
            self.refs -= 1;
            return self.refs;
        }

        const vtbl = [3]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
        };
    };

    var mock = MockSrv{
        .com = .{ .vtbl = &MockSrv.vtbl },
        .refs = 1,
    };

    // OOM before `comAddRef`: ref-count must stay untouched at 1.
    var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try std.testing.expect(NativeTexHandle.createD3d11Srv(fa.allocator(), &mock.com, true) == null);
    try std.testing.expectEqual(@as(u32, 1), mock.refs);

    // Borrowed host SRV (`add_ref = true`): increments to 2, drops back to 1 on `destroy`.
    const borrowed = NativeTexHandle.createD3d11Srv(gpa, &mock.com, true).?;
    try std.testing.expectEqual(@as(u32, 2), mock.refs);
    borrowed.destroy();
    try std.testing.expectEqual(@as(u32, 1), mock.refs);

    // Engine-uploaded SRV (`add_ref = false`): adopts existing 1 ref and drops to 0 on `destroy`.
    const owned = NativeTexHandle.createD3d11Srv(gpa, &mock.com, false).?;
    try std.testing.expectEqual(@as(u32, 1), mock.refs);
    owned.destroy();
    try std.testing.expectEqual(@as(u32, 0), mock.refs);
}

test "Native Direct3D 11 + DirectWrite (WARP): NV12 rounded video + 0-UI-raster Frame 2 + multi-rect dirty-tile Frame 3 + BackdropFilter + typography" {
    if (comptime !is_windows_d3d11) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().dxgi_shared);
    try std.testing.expect(engine.importCaps().nv12);
    const raw_dev = engine.rawD3d11Device().?;

    var offscreen = try nd3d.D3d11OffscreenTarget.init(raw_dev, 320, 200);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 20, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("D3D11 DirectWrite 渲染");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const b1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const b2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    try bg_rec.drawParagraph(para, .{ .x = 8, .y = 4 });
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(b1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(b2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video-only fast path (0 UI raster).
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);

    // Frame 3: Two disjoint badges mutate -> PartialPlan.atlas CopySubresourceRegion.
    var b1_rec2 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(b1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(b2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
}

// ---- Hardware Native Vulkan 1.1+ GPU Verification Tests ---------------------

test "NativeTexHandle.createVkOwned: OOM rollback and graveyard retirement balance" {
    const gpa = std.testing.allocator;
    const gy = try VkTexGraveyard.create(gpa);

    const dummy = nvk.VkOwnedTex{ .image = 101, .memory = 202, .view = 303, .w = 4, .h = 4 };
    var succeeded = false;
    var fail_idx: usize = 0;
    while (fail_idx < 8) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (NativeTexHandle.createVkOwned(fa.allocator(), dummy, gy)) |h| {
            try std.testing.expectEqual(@as(u64, 303), h.vk_view_cache);
            try std.testing.expectEqual(@as(usize, 1), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
            h.destroy();
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 1), gy.dead.items.len);
            try std.testing.expectEqual(@as(u64, 303), gy.dead.items[0].view);
            succeeded = true;
            break;
        } else {
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
        }
    }
    try std.testing.expect(succeeded);
    gy.shutdownAndDeleteAll(null, null);
}

test "Native Vulkan 1.1+ GPU: NV12 rounded video underlay + HUD blend + 0-UI-raster Frame 2 + multi-rect dirty-tile vkCmdCopyImage Frame 3" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => return,
        else => return err,
    };
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().nv12);
    try std.testing.expect(engine.rawVkDevice() != null);

    var offscreen = try nvk.VkOffscreenTarget.init(&engine.vk_renderer, 320, 200);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var released_count = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const b1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const b2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(b1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(b2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    // Frame 1: Full seed + DestinationOut punch-hole + green NV12 underlay + 50% white HUD.
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to red while UI is static -> 0-UI-raster `video_only_frames` + Frame 1 retired!
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);

    // Frame 3: Two disjoint 32x32 badges mutate -> PartialPlan.atlas `vkCmdCopyImage`!
    var b1_rec2 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(b1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(b2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native Vulkan 1.1+ GPU: BackdropFilter over split NV12 + typography + cubic path + gradients + shadows + save_opacity + createTextureVkImageView + vk_image target" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => return,
        else => return err,
    };
    defer engine.deinit();

    var offscreen = try nvk.VkOffscreenTarget.init(&engine.vk_renderer, 320, 200);
    defer offscreen.deinit();

    // 1. Verify BackdropFilter two-pass Gaussian blur over split red/blue NV12 video.
    {
        var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer ext_reg.deinit();
        const stream = try ext_reg.register();
        defer ext_reg.unregister(stream);

        var y_split: [64 * 64]u8 = undefined;
        var uv_split: [64 * 32]u8 = undefined;
        for (0..64) |row| {
            for (0..64) |col| {
                y_split[row * 64 + col] = if (col < 32) 63 else 32;
            }
        }
        for (0..32) |row| {
            for (0..32) |col| {
                const off = row * 64 + col * 2;
                if (col < 16) {
                    uv_split[off] = 102;
                    uv_split[off + 1] = 240;
                } else {
                    uv_split[off] = 240;
                    uv_split[off + 1] = 118;
                }
            }
        }

        try std.testing.expect(ext_reg.publish(stream, .{
            .width = 64,
            .height = 64,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .cpu = .{
                .planes = .{ &y_split, &uv_split },
                .strides = .{ 64, 64 },
                .format = .nv12,
            } },
        }));

        const vp_blur = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);

        const root = try tree.addRoot(gpa);
        _ = try tree.addExternalTexture(gpa, root, 1, .{
            .cmd = .{ .stream = stream, .dst = .{ .x = 20, .y = 20, .w = 280, .h = 160 } },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addBackdropFilter(gpa, root, 2, .{
            .filter = .{ .rect = .{ .x = 120, .y = 50, .w = 80, .h = 100 }, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
            .dl_gen = 1,
        });

        const dmg = try tracker.compute(gpa, &tree, vp_blur);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp_blur, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);

        const rb = try gpa.alloc(u8, 320 * 200 * 4);
        defer gpa.free(rb);
        try std.testing.expect(offscreen.readRgba(rb));
        const seam = pixelAt(rb, 320, 160, 100);
        try std.testing.expect(seam[0] > 70 and seam[2] > 70);
        try expectColorNear(pixelAt(rb, 320, 50, 100), .{ 255, 0, 0, 255 }, 10);
        try expectColorNear(pixelAt(rb, 320, 270, 100), .{ 0, 0, 255, 255 }, 10);
    }

    // 2. Full 2D vector, typography, worker-thread textures, borrowed VkImageView, and `PresentTarget.vk_image`.
    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "VkTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "VkTri", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(180);
    defer para.release();

    var owned_released = std.atomic.Value(u32).init(0);
    const RelCb = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };
    var cyan_px: [4 * 4 * 4]u8 = undefined;
    var mag_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < cyan_px.len) : (i += 4) {
            cyan_px[i + 0] = 0;
            cyan_px[i + 1] = 220;
            cyan_px[i + 2] = 255;
            cyan_px[i + 3] = 255;

            mag_px[i + 0] = 255;
            mag_px[i + 1] = 0;
            mag_px[i + 2] = 200;
            mag_px[i + 3] = 255;
        }
    }

    var owned_tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, RelCb.cb, &owned_released).?;
    defer owned_tex.release();
    try std.testing.expectEqual(@as(u32, 0), owned_released.load(.acquire));

    var host_vk_tex = engine.vk_renderer.uploadRgbaTexture(&mag_px, 4, 4).?;
    defer host_vk_tex.destroy(engine.vk_renderer.dev.?, &engine.vk_renderer.dfns);
    var borrowed_tex = engine.createTextureVkImageView(host_vk_tex.view, 4, 4).?;
    defer borrowed_tex.release();

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 185 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 12, .y = 10, .w = 150, .h = 46 },
        .radii = geom.CornerRadii.all(8),
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 12, .y = 10, .w = 150, .h = 46 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 12, .y = 10 },
        .end = .{ .x = 162, .y = 10 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 18, .y = 18 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    try rec.fillRadialGradient(.{ .x = 175, .y = 12, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 193, .y = 30 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 225, .y = 14, .w = 28, .h = 28 }, owned_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 265, .y = 14, .w = 28, .h = 28 }, borrowed_tex, .nearest);
    try rec.save();
    try rec.translate(270, 100);
    try rec.rotateDeg(45);
    try rec.clipRoundedRect(.{ .x = -24, .y = -24, .w = 48, .h = 48 }, geom.CornerRadii.all(8));
    try rec.fillRect(.{ .x = -32, .y = -32, .w = 64, .h = 64 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try rec.drawLine(.{ .x = 120, .y = 175 }, .{ .x = 190, .y = 175 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try rec.finish();
    defer bg_dl.release();

    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 155, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 155, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 175, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 155, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    // Present via `PresentTarget.vk_image` directly into `offscreen.image`/`offscreen.view`!
    const vk_img_target = scheduler.PresentTarget{
        .vk_image = .{
            .image = offscreen.image,
            .view = offscreen.view,
            .format = nvk.VK_FORMAT_R8G8B8A8_UNORM,
            .final_layout = nvk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        },
    };
    offscreen.layout = nvk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    try std.testing.expect(engine.presentPlan(2, vk_img_target, 320, 200, 1, &plan, null));
    try std.testing.expectEqual(@as(u32, 1), owned_released.load(.acquire));

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 80, 110), .{ 0, 255, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 193, 30), .{ 255, 255, 0, 255 }, 14);
    try expectColorNear(pixelAt(readback, 320, 239, 28), .{ 0, 220, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 279, 28), .{ 255, 0, 200, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 270, 100), .{ 230, 51, 51, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 240, 70), .{ 0, 0, 0, 255 }, 4);
    try expectColorNear(pixelAt(readback, 320, 185, 100), .{ 128, 128, 128, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 80, 170), .{ 128, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 155, 175), .{ 0, 255, 0, 255 }, 8);

    var bright_glyph_px: usize = 0;
    for (18..48) |yy| {
        for (18..120) |xx| {
            const px = pixelAt(readback, 320, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 20);
}

// ---- Cross-Backend Golden Pixel Parity Suite (Software vs Metal/GLES/D3D11/Vulkan) ----

fn expectGoldenBackendParity(
    backend_name: []const u8,
    frame_label: []const u8,
    probe_label: []const u8,
    x: u32,
    y: u32,
    sw_rgba: [4]u8,
    gpu_rgba: [4]u8,
    tol: u8,
) !void {
    inline for (0..4) |c| {
        const diff: u8 = if (sw_rgba[c] >= gpu_rgba[c]) sw_rgba[c] - gpu_rgba[c] else gpu_rgba[c] - sw_rgba[c];
        if (diff > tol) {
            std.debug.print(
                "Golden parity mismatch [{s}][{s}] probe '{s}' at ({d},{d}) ch={d}: sw={any} gpu={any} diff={d} > tol={d}\n",
                .{ backend_name, frame_label, probe_label, x, y, c, sw_rgba, gpu_rgba, diff, tol },
            );
            return error.TestExpectedApproxEq;
        }
    }
}

test "Cross-Backend Hardware Golden Pixel Parity (<= +-4/255): Software SIMD vs Apple Metal vs GLES 3.0 vs D3D11 vs Vulkan 1.1+ across Full Seed, 64px PartialPlan.atlas & 0-UI-raster video_only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 240;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    try std.testing.expect(sw_engine.importCaps().nv12);
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
        else => return err,
    };
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(&ve.vk_renderer, W, H);
    }

    var hw_backends_count: usize = 0;
    if (metal_engine != null) hw_backends_count += 1;
    if (gles_engine != null) hw_backends_count += 1;
    if (d3d_engine != null) hw_backends_count += 1;
    if (vk_engine != null) hw_backends_count += 1;
    if (comptime (is_apple_metal or is_windows_d3d11)) {
        try std.testing.expect(hw_backends_count >= 1);
    }

    // Shared scene resources: custom in-memory TrueType font, concave cubic Bézier path,
    // translucent multi-segment stroke path, zero-copy owned RGBA texture, and two NV12 streams.
    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "ParityTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "ParityTtf", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(160);
    defer para.release();

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var concave_path = try path_b.build();
    defer concave_path.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 172 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 172 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 188 });
    var stroke_path = try stroke_pb.build();
    defer stroke_path.release();

    var cyan_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < cyan_px.len) : (i += 4) {
            cyan_px[i + 0] = 0;
            cyan_px[i + 1] = 220;
            cyan_px[i + 2] = 255;
            cyan_px[i + 3] = 255;
        }
    }
    var tex = canvas.Texture.createFromRgba(gpa, &cyan_px, 4, 4).?;
    defer tex.release();

    // Verify `Engine(.software).createTextureRgbaOwned` zero-copy borrow & deterministic release on drop.
    var sw_owned_released = std.atomic.Value(u32).init(0);
    const OwnedRel = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };
    {
        var sw_owned_tex = sw_engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, OwnedRel.cb, &sw_owned_released).?;
        try std.testing.expectEqual(@as(u32, 0), sw_owned_released.load(.acquire));
        sw_owned_tex.release();
        try std.testing.expectEqual(@as(u32, 1), sw_owned_released.load(.acquire));
    }

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream_709 = try ext_reg.register();
    defer ext_reg.unregister(stream_709);
    const stream_601 = try ext_reg.register();
    defer ext_reg.unregister(stream_601);

    const vw: u32 = 64;
    const vh: u32 = 48;
    const y_709 = try gpa.alloc(u8, vw * vh);
    defer gpa.free(y_709);
    const uv_709 = try gpa.alloc(u8, vw * (vh / 2));
    defer gpa.free(uv_709);
    for (0..vh) |yy| {
        for (0..vw) |xx| {
            y_709[yy * vw + xx] = if (xx < vw / 2) 63 else 32;
        }
    }
    for (0..(vh / 2)) |yy| {
        for (0..(vw / 2)) |xx| {
            const is_left = xx < (vw / 4);
            uv_709[yy * vw + xx * 2 + 0] = if (is_left) 102 else 240;
            uv_709[yy * vw + xx * 2 + 1] = if (is_left) 240 else 118;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_709, .{
        .width = vw,
        .height = vh,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{ .planes = .{ y_709, uv_709 }, .strides = .{ vw, vw }, .format = .nv12 } },
    }));

    var y_601: [16 * 16]u8 = @splat(150);
    var uv_601: [16 * 8]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_601.len) : (i += 2) {
            uv_601[i + 0] = 44;
            uv_601[i + 1] = 21;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_601, .{
        .width = 16,
        .height = 16,
        .color_space = .{ .matrix = .bt601, .range = .full },
        .buffer = .{ .cpu = .{ .planes = .{ &y_601, &uv_601 }, .strides = .{ 16, 16 }, .format = .nv12 } },
    }));

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.rgba(0.05, 0.06, 0.09, 1.0));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = 14, .y = 12, .w = 146, .h = 44 },
        .radii = geom.CornerRadii.all(8),
        .offset = .{ .x = 0, .y = 4 },
        .blur_radius = 8,
        .color = geom.Color.rgba(0.0, 0.8, 1.0, 0.75),
    });
    try bg_rec.fillLinearGradient(.{ .x = 14, .y = 12, .w = 146, .h = 44 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 14, .y = 12 },
        .end = .{ .x = 160, .y = 12 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 0.5, .color = geom.Color.rgba(0, 0.8, 0.2, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try bg_rec.drawParagraph(para, .{ .x = 20, .y = 18 });
    try bg_rec.fillPath(concave_path, geom.Color.rgba(0.0, 1.0, 0.5, 1.0));
    try bg_rec.fillRadialGradient(.{ .x = 172, .y = 12, .w = 40, .h = 40 }, geom.CornerRadii.all(20), .{
        .center = .{ .x = 192, .y = 32 },
        .radius = 20,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try bg_rec.fillRoundedRect(.{ .x = 224, .y = 12, .w = 80, .h = 44 }, geom.CornerRadii.all(8), geom.Color.rgba(0.95, 0.95, 0.98, 1.0));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = 224, .y = 12, .w = 80, .h = 44 },
        .radii = geom.CornerRadii.all(8),
        .offset = .{ .x = 0, .y = 0 },
        .blur_radius = 10,
        .spread = 2,
        .color = geom.Color.rgba(0.1, 0.2, 0.9, 0.85),
        .inset = true,
    });
    try bg_rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 100, .y = 162, .w = 24, .h = 24 }, tex, .nearest);
    try bg_rec.save();
    try bg_rec.translate(270, 92);
    try bg_rec.rotateDeg(45);
    try bg_rec.clipRoundedRect(.{ .x = -20, .y = -20, .w = 40, .h = 40 }, geom.CornerRadii.all(8));
    try bg_rec.fillRect(.{ .x = -28, .y = -28, .w = 56, .h = 56 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try bg_rec.restore();
    try bg_rec.strokePath(stroke_path, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try bg_rec.drawLine(.{ .x = 136, .y = 174 }, .{ .x = 198, .y = 174 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    try bg_rec.fillRect(.{ .x = 16, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(1, 0, 0, 1));
    try bg_rec.fillRect(.{ .x = 56, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(0, 0, 1, 1));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 132, .w = 88, .h = 52 }, geom.CornerRadii.all(10));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 192, .w = 88, .h = 36 }, geom.CornerRadii.all(8));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var op_rec = canvas.Recorder.init(gpa, .{ .x = 154, .y = 72, .w = 62, .h = 52 });
    defer op_rec.deinit();
    try op_rec.fillRect(.{ .x = 154, .y = 72, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    try op_rec.fillRect(.{ .x = 174, .y = 86, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    var op_dl = try op_rec.finish();
    defer op_dl.release();

    var b1_v1_rec = canvas.Recorder.init(gpa, .{ .x = 112, .y = 200, .w = 32, .h = 28 });
    defer b1_v1_rec.deinit();
    try b1_v1_rec.fillRoundedRect(.{ .x = 112, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.2, 0.4, 1.0, 1.0));
    var b1_v1 = try b1_v1_rec.finish();
    defer b1_v1.release();

    var b2_v1_rec = canvas.Recorder.init(gpa, .{ .x = 172, .y = 200, .w = 32, .h = 28 });
    defer b2_v1_rec.deinit();
    try b2_v1_rec.fillRoundedRect(.{ .x = 172, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.1, 0.8, 0.4, 1.0));
    var b2_v1 = try b2_v1_rec.finish();
    defer b2_v1.release();

    var b1_v2_rec = canvas.Recorder.init(gpa, .{ .x = 112, .y = 200, .w = 32, .h = 28 });
    defer b1_v2_rec.deinit();
    try b1_v2_rec.fillRoundedRect(.{ .x = 112, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(1.0, 0.55, 0.0, 1.0));
    var b1_v2 = try b1_v2_rec.finish();
    defer b1_v2.release();

    var b2_v2_rec = canvas.Recorder.init(gpa, .{ .x = 172, .y = 200, .w = 32, .h = 28 });
    defer b2_v2_rec.deinit();
    try b2_v2_rec.fillRoundedRect(.{ .x = 172, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.95, 0.2, 0.8, 1.0));
    var b2_v2 = try b2_v2_rec.finish();
    defer b2_v2.release();

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 6, .y = 6, .name = "solid_bg" },
        .{ .x = 87, .y = 46, .name = "linear_gradient_mid" },
        .{ .x = 87, .y = 59, .name = "outer_box_shadow_halo" },
        .{ .x = 226, .y = 34, .name = "inset_box_shadow_edge" },
        .{ .x = 264, .y = 34, .name = "inset_box_shadow_center" },
        .{ .x = 80, .y = 112, .name = "concave_bezier_nonzero_fill" },
        .{ .x = 192, .y = 32, .name = "radial_gradient_center" },
        .{ .x = 180, .y = 96, .name = "save_opacity_layer_overlap" },
        .{ .x = 112, .y = 174, .name = "nearest_rgba_texture" },
        .{ .x = 80, .y = 172, .name = "translucent_stroke_path_join" },
        .{ .x = 166, .y = 174, .name = "capsule_line_interior" },
        .{ .x = 270, .y = 92, .name = "rotated_45_rrect_clip_inside" },
        .{ .x = 246, .y = 68, .name = "rotated_45_rrect_clip_outside" },
        .{ .x = 56, .y = 215, .name = "backdrop_filter_gaussian_seam" },
        .{ .x = 128, .y = 214, .name = "dirty_tile_badge_1" },
        .{ .x = 188, .y = 214, .name = "dirty_tile_badge_2" },
        .{ .x = 240, .y = 158, .name = "nv12_bt709_limited_left" },
        .{ .x = 288, .y = 158, .name = "nv12_bt709_limited_right" },
        .{ .x = 220, .y = 132, .name = "nv12_rrect_masked_corner" },
        .{ .x = 264, .y = 210, .name = "nv12_bt601_full_green" },
    };

    const gpu_readback = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(gpu_readback);

    const Runner = struct {
        fn compareAllActiveGpus(
            frame_label: []const u8,
            frame_seq: u64,
            plan: *const compositor.CompositePlan,
            reg: *ext.ExternalTextureRegistry,
            sw_buf: []const u8,
            rb_buf: []u8,
            p_list: []const Probe,
            m_eng: ?*Engine,
            m_out: *const OffscreenTarget,
            a_ctx: ?*AngleTestContext,
            g_eng: ?*Engine,
            d_eng: ?*Engine,
            d_target: ?*nd3d.D3d11OffscreenTarget,
            v_eng: ?*Engine,
            v_target: ?*nvk.VkOffscreenTarget,
        ) !void {
            if (m_eng) |me| {
                try std.testing.expect(me.presentPlan(11, m_out.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(11, frame_seq);
                try std.testing.expect(m_out.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Apple Metal", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (g_eng) |ge| {
                try std.testing.expect(ge.presentPlan(12, .{ .gl_fbo = 0 }, W, H, frame_seq, plan, reg));
                reg.onFramePresented(12, frame_seq);
                try a_ctx.?.readTopDownRgba(rb_buf);
                for (p_list) |p| {
                    try expectGoldenBackendParity("GLES 3.0 (ANGLE)", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (d_eng) |de| {
                const dt = d_target.?;
                try std.testing.expect(de.presentPlan(13, dt.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(13, frame_seq);
                try std.testing.expect(dt.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Direct3D 11 (WARP)", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (v_eng) |ve| {
                const vt = v_target.?;
                try std.testing.expect(ve.presentPlan(14, vt.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(14, frame_seq);
                try std.testing.expect(vt.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Vulkan 1.1+", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
        }
    };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: Full seed across Software + all live hardware GPU backends.
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v1, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v1, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 1);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.seed_frames);

        // Locate one deterministic interior glyph ink texel from Software's rasterized `ParityTtf` run
        // and verify every hardware GPU backend matches it within `<= +-4/255` too!
        var glyph_probe: ?Probe = null;
        outer: for (20..44) |yy| {
            for (22..105) |xx| {
                const p = sw_out.pixelAt(@intCast(xx), @intCast(yy));
                if (p[0] >= 245 and p[1] >= 245 and p[2] >= 245) {
                    glyph_probe = .{ .x = @intCast(xx), .y = @intCast(yy), .name = "ttf_glyph_interior_ink" };
                    break :outer;
                }
            }
        }
        try std.testing.expect(glyph_probe != null);

        var all_probes: [probes.len + 1]Probe = undefined;
        @memcpy(all_probes[0..probes.len], &probes);
        all_probes[probes.len] = glyph_probe.?;

        try Runner.compareAllActiveGpus(
            "Frame 1 (Full Seed)",
            1,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &all_probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
    }

    // Frame 2: Multi-rect 64px dirty-tile `PartialPlan.atlas` across Software + all live GPU backends.
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v2, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v2, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(!plan.full_repaint);

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 2);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.partial_tile_frames);

        try Runner.compareAllActiveGpus(
            "Frame 2 (64px PartialPlan.atlas)",
            2,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
        if (metal_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (gles_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (d3d_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (vk_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
    }

    // Frame 3: `0`-UI-raster `video_only` fast path across Software + all live GPU backends.
    for (0..vh) |yy| {
        for (0..vw) |xx| {
            y_709[yy * vw + xx] = if (xx < vw / 2) 32 else 63;
        }
    }
    for (0..(vh / 2)) |yy| {
        for (0..(vw / 2)) |xx| {
            const is_left = xx < (vw / 4);
            uv_709[yy * vw + xx * 2 + 0] = if (is_left) 240 else 102;
            uv_709[yy * vw + xx * 2 + 1] = if (is_left) 118 else 240;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_709, .{
        .width = vw,
        .height = vh,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{ .planes = .{ y_709, uv_709 }, .strides = .{ vw, vw }, .format = .nv12 } },
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v2, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v2, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 3);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.video_only_frames);

        try Runner.compareAllActiveGpus(
            "Frame 3 (0-UI-raster video_only)",
            3,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
        if (metal_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (gles_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (d3d_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (vk_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
    }
}

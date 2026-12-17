//! Zero-Impeller Native GPU Backend (`-Dbackend=native`).
//!
//! Step 1 (N1): Shared `native_2d` + `native_font` vector/SDF/path/typography core
//! paired with the pure Apple Metal GPU driver (`native/metal_present.m` +
//! `native/metal_native.m`) — zero external C++ SDK downloads, full `PartialPresenter`
//! (1x persistent UI backing + 64px dirty-tile atlas + `0`-UI-raster `video_only` fast path),
//! separable two-pass Gaussian `BackdropFilter`, and zero-copy `IOSurface` (`NV12`/`BGRA8`/`RGBA8`).

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("geom.zig");
const canvas = @import("canvas.zig");
const ext = @import("external_texture.zig");
const compositor = @import("compositor.zig");
const scheduler = @import("scheduler.zig");
const nfont = @import("native_font.zig");
const n2d = @import("native_2d.zig");

const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;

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

pub fn textureRelease(raw: ?*anyopaque) void {
    if (comptime is_apple_metal) {
        if (raw) |p| zrMetalTexRelease(p);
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

    fn destroy(self: *WindowSlot) void {
        if (comptime is_apple_metal) {
            if (self.metal_backing) |mb| {
                zrMetalBackingDestroy(mb);
                self.metal_backing = null;
            }
        }
    }
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mode: enum { headless, metal },
    caps: ext.ImportCaps = .headless,

    metal_renderer: ?*anyopaque = null,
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
            .gles => {
                // Step 2 (N2) wires the GLES 3.0 + EGL driver onto `FrameCompiler`.
                return error.UnsupportedBackend;
            },
        }
    }

    pub fn deinit(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        for (self.slots.items) |*s| s.destroy();
        self.slots.deinit(self.gpa);
        self.slots = .empty;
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

    pub fn destroyWindow(self: *Engine, window_id: u32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.slots.items, 0..) |*s, i| {
            if (s.window_id == window_id) {
                s.destroy();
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
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    zrMetalTexRelease(mtl_tex);
                    self.gpa.free(cpu_copy);
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .cpu_rgba = cpu_copy,
                    .native_tex = mtl_tex,
                };
                return .{ .inner = inner, .w = w, .h = h };
            }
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
                // Upload into Metal texture memory is synchronous; release producer buffer immediately.
                on_release(release_ctx);
                const valid_tex = mtl_tex orelse return null;
                const inner = self.gpa.create(canvas.Texture.Inner) catch {
                    zrMetalTexRelease(valid_tex);
                    return null;
                };
                inner.* = .{
                    .gpa = self.gpa,
                    .byte_len = expected,
                    .native_tex = valid_tex,
                };
                return .{ .inner = inner, .w = w, .h = h };
            }
        }
        return canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx);
    }

    pub fn createTextureGl(_: *Engine, _: u32, _: u32, _: u32) ?canvas.Texture {
        return null;
    }

    pub fn presentPacket(
        self: *Engine,
        pkt: *const scheduler.FramePacket,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        return self.presentPlan(
            pkt.window_id,
            pkt.target,
            pkt.phys_w,
            pkt.phys_h,
            pkt.frame_seq,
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
            if (comptime is_apple_metal) {
                if (self.mode == .metal and zrMetalTexMatchesRendererDevice(self.metal_renderer, nt) == 0) {
                    if (ti.cpu_rgba) |rgba| {
                        if (zrMetalNative2DUploadRgba(self.metal_renderer, rgba.ptr, tex.w, tex.h)) |rebound| {
                            zrMetalTexRelease(nt);
                            ti.native_tex = rebound;
                            return rebound;
                        }
                    }
                    return null;
                }
            }
            return nt;
        }
        if (comptime is_apple_metal) {
            if (self.mode == .metal) {
                const rgba = ti.cpu_rgba orelse return null;
                if (zrMetalNative2DUploadRgba(self.metal_renderer, rgba.ptr, tex.w, tex.h)) |mtl_tex| {
                    ti.native_tex = mtl_tex;
                    return mtl_tex;
                }
            }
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

//! Backend-agnostic Native 2D vector, analytic SDF, multi-stop gradient atlas,
//! Non-Zero winding Bézier path tessellator, and `CompositePlan` command compiler.
//!
//! Shared across all `-Dbackend=native` GPU drivers (Metal, GLES 3.0, D3D11, Vulkan)
//! with zero platform SDK headers or C types.

const std = @import("std");
const build_options = @import("build_options");
const geom = @import("../../core/geom.zig");
const canvas = @import("../../core/ir.zig");
const ext = @import("../../core/external_texture.zig");
const compositor = @import("../../core/compositor.zig");
const color_mod = @import("../../core/color.zig");
const nfont = @import("../../text/font.zig");

// ---- ABI-Locked GPU Buffer & Command Structs --------------------------------

pub const PrimKind = enum(i32) {
    solid_tri = 0,
    rrect_fill = 1,
    rrect_stroke = 2,
    linear_grad = 3,
    radial_grad = 4,
    box_shadow = 5,
    line_capsule = 6,
    tex_rgba = 7,
    glyph_mask = 8,
    sweep_grad = 9,
};

pub const CmdKind = enum(i32) {
    draw_batch = 0,
    push_layer = 1,
    pop_layer = 2,
    backdrop_blur = 3,
};

pub const TexKind = enum(i32) {
    none = 0,
    glyph_atlas = 1,
    grad_atlas = 2,
    external_gpu = 3,
    transient = 4,
    glyph_color_atlas = 5,
};

pub const BlendKind = enum(i32) {
    src_over = 0,
    dst_out = 1,
    clear = 2,
    source = 3,
    plus = 4,
    multiply = 5,
    mask_over = 6,
    screen = 7,
    dst_over = 8,
    src_atop = 9,
    xor = 10,
    dst_in = 11,
    src_in = 12,
    overlay = 13,
    darken = 14,
    lighten = 15,
    difference = 16,
    dst_in_mask = 17,
    src_in_p1 = 18,
    src_in_p2 = 19,
    src_in_mask = 20,

    pub fn fromBlendMode(mode: geom.BlendMode) BlendKind {
        return switch (mode) {
            .clear => .clear,
            .source => .source,
            .source_over => .src_over,
            .destination_out => .dst_out,
            .plus => .plus,
            .multiply => .multiply,
            .screen => .screen,
            .overlay => .overlay,
            .darken => .darken,
            .lighten => .lighten,
            .source_in => .src_in,
            .source_atop => .src_atop,
            .destination_over => .dst_over,
            .destination_in => .dst_in,
            .xor => .xor,
            .difference => .difference,
        };
    }

    pub fn isProgrammable(self: BlendKind) bool {
        return switch (self) {
            .overlay, .darken, .lighten, .difference => true,
            else => false,
        };
    }

    pub fn isNoopOnZeroColor(self: BlendKind) bool {
        return switch (self) {
            .clear, .source, .mask_over, .dst_in, .src_in, .dst_in_mask, .src_in_p1, .src_in_p2, .src_in_mask => false,
            .src_over, .dst_out, .plus, .multiply, .screen, .dst_over, .src_atop, .xor, .overlay, .darken, .lighten, .difference => true,
        };
    }
};

pub const GpuVertex = extern struct {
    pos: [2]f32,
    uv: [2]f32,
    color: [4]f32,
    prim_idx: u32,
    _pad: [3]u32 = .{ 0, 0, 0 },
};

pub const GpuClip = extern struct {
    rect: [4]f32,
    radii: [4]f32,
    inv_mat: [4]f32,
    inv_trans: [2]f32,
    px_scale: f32,
    parent_idx: i32,
};

pub const GpuPrim = extern struct {
    kind: i32,
    clip_idx: i32,
    px_scale: f32,
    flags: i32 = 0,
    rect: [4]f32 = .{ 0, 0, 0, 0 },
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    color0: [4]f32 = .{ 0, 0, 0, 0 },
    p0: [4]f32 = .{ 0, 0, 0, 0 },
    p1: [4]f32 = .{ 0, 0, 0, 0 },
    aux_rect: [4]f32 = .{ 0, 0, 0, 0 },
    aux_radii: [4]f32 = .{ 0, 0, 0, 0 },
};

pub const GpuCmdC = extern struct {
    kind: i32 = 0,
    blend: i32 = 0,
    tex_kind: i32 = 0,
    sampling_nearest: i32 = 0,
    first_vertex: u32 = 0,
    vertex_count: u32 = 0,
    transient_idx: i32 = 0,
    clip_idx: i32 = -1,
    gpu_tex: ?*anyopaque = null,
    scissor: [4]i32 = .{ 0, 0, 0, 0 },
    rect_px: [4]i32 = .{ 0, 0, 0, 0 },
    params: [4]f32 = .{ 0, 0, 0, 0 },
    aux_prim_first_vert: u32 = 0,
    aux_prim_vert_count: u32 = 0,
};

pub const TransientTexDesc = extern struct {
    rgba_ptr: ?[*]const u8 = null,
    width: u32 = 0,
    height: u32 = 0,
    stride: u32 = 0,
    /// `0` = `RGBA8_UNORM` (4B/px), `1` = `RGBA16F` (8B/px, linear/extended in `pipeline.primaries`).
    format: u32 = 0,
};

pub fn linearBackingMode(pipeline: geom.ColorPipeline) u32 {
    if (!pipeline.useLinearBacking()) return 0;
    return switch (pipeline.primaries) {
        .bt709, .bt601 => 1,
        .display_p3 => 2,
        .bt2020 => 3,
    };
}

comptime {
    std.debug.assert(@sizeOf(GpuVertex) == 48);
    std.debug.assert(@sizeOf(GpuClip) == 64);
    std.debug.assert(@sizeOf(GpuPrim) == 128);
}

// ---- Per-Frame Multi-Stop Gradient Ramp Atlas -------------------------------

pub const GRAD_RAMP_WIDTH: u32 = 256;
const INITIAL_GRAD_ROWS: u32 = 64;
const MAX_GRAD_ROWS: u32 = 1024;

pub const GradientAtlas = struct {
    gpa: std.mem.Allocator,
    height: u32 = 0,
    row_count: u32 = 0,
    is_float16: bool = false,
    pixels: []u8 = &.{},
    dedup: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn init(gpa: std.mem.Allocator) GradientAtlas {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *GradientAtlas) void {
        if (self.pixels.len > 0) self.gpa.free(self.pixels);
        self.dedup.deinit(self.gpa);
        self.* = .{ .gpa = self.gpa };
    }

    pub inline fn bytesPerPixel(self: *const GradientAtlas) usize {
        return if (self.is_float16) 8 else 4;
    }

    pub fn resetForFrame(self: *GradientAtlas) void {
        self.row_count = 0;
        self.dedup.clearRetainingCapacity();
    }

    pub fn addRamp(
        self: *GradientAtlas,
        stops: []const geom.GradientStop,
        color_filter: ?geom.ColorFilter,
        out_grew_old_h: *?u32,
    ) !?f32 {
        return self.addRampForPipeline(stops, .{}, color_filter, out_grew_old_h);
    }

    pub fn addRampForPipeline(
        self: *GradientAtlas,
        stops: []const geom.GradientStop,
        pipeline: geom.ColorPipeline,
        color_filter: ?geom.ColorFilter,
        out_grew_old_h: *?u32,
    ) !?f32 {
        out_grew_old_h.* = null;
        if (stops.len < 2) return null;

        const want_f16 = pipeline.useLinearBacking();
        if (self.is_float16 != want_f16) {
            if (self.pixels.len > 0) self.gpa.free(self.pixels);
            self.pixels = &.{};
            self.height = 0;
            self.row_count = 0;
            self.dedup.clearRetainingCapacity();
            self.is_float16 = want_f16;
        }

        const key_hash: u64 = blk: {
            var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
            const n_hash = @min(stops.len, 32);
            h.update(std.mem.asBytes(&n_hash));
            h.update(std.mem.sliceAsBytes(stops[0..n_hash]));
            h.update(std.mem.asBytes(&pipeline));
            const has_cf: u8 = if (color_filter != null) 1 else 0;
            h.update(&.{has_cf});
            if (color_filter) |cf| h.update(std.mem.asBytes(&cf));
            break :blk h.final();
        };
        if (self.height > 0) {
            if (self.dedup.get(key_hash)) |cached_row| {
                return (@as(f32, @floatFromInt(cached_row)) + 0.5) / @as(f32, @floatFromInt(self.height));
            }
        }

        if (self.row_count >= MAX_GRAD_ROWS) return null;

        const bpp = self.bytesPerPixel();
        if (self.row_count >= self.height) {
            const old_h = self.height;
            const new_h: u32 = if (old_h == 0) INITIAL_GRAD_ROWS else @min(MAX_GRAD_ROWS, old_h * 2);
            const new_buf = try self.gpa.alloc(u8, @as(usize, GRAD_RAMP_WIDTH) * @as(usize, new_h) * bpp);
            @memset(new_buf, 0);
            if (self.pixels.len > 0) {
                @memcpy(new_buf[0..self.pixels.len], self.pixels);
                self.gpa.free(self.pixels);
                out_grew_old_h.* = old_h;
            }
            self.pixels = new_buf;
            self.height = new_h;
        }

        const MappedStop = struct {
            offset: f32,
            rgb: [3]f32,
            a: f32,
        };
        var local_stops: [32]MappedStop = undefined;
        const n = @min(stops.len, local_stops.len);
        for (stops[0..n], 0..) |s, idx| {
            const rgb: [3]f32 = if (want_f16)
                color_mod.mapColorToPipeline(.{ s.color.r, s.color.g, s.color.b }, geom.ColorSpace.srgb, pipeline, false)
            else
                .{ s.color.r, s.color.g, s.color.b };
            local_stops[idx] = .{
                .offset = std.math.clamp(s.offset, 0.0, 1.0),
                .rgb = rgb,
                .a = s.color.a,
            };
        }
        // Insertion sort keeps identical-offset stops in author order.
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const cur = local_stops[i];
            var j = i;
            while (j > 0 and local_stops[j - 1].offset > cur.offset) : (j -= 1) {
                local_stops[j] = local_stops[j - 1];
            }
            local_stops[j] = cur;
        }

        const row = self.row_count;
        self.row_count += 1;
        self.dedup.put(self.gpa, key_hash, row) catch {};
        const row_len = @as(usize, GRAD_RAMP_WIDTH) * bpp;
        const row_bytes = self.pixels[@as(usize, row) * row_len ..][0..row_len];
        const headroom = pipeline.effectiveHeadroom();

        var x: u32 = 0;
        while (x < GRAD_RAMP_WIDTH) : (x += 1) {
            const t = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(GRAD_RAMP_WIDTH - 1));
            var c_rgb = local_stops[n - 1].rgb;
            var c_a = local_stops[n - 1].a;
            if (t <= local_stops[0].offset) {
                c_rgb = local_stops[0].rgb;
                c_a = local_stops[0].a;
            } else {
                var k: usize = 0;
                while (k + 1 < n) : (k += 1) {
                    const s0 = local_stops[k];
                    const s1 = local_stops[k + 1];
                    if (t <= s1.offset) {
                        const span = s1.offset - s0.offset;
                        const u = if (span > 1e-6) std.math.clamp((t - s0.offset) / span, 0.0, 1.0) else 0.0;
                        c_rgb = .{
                            s0.rgb[0] + (s1.rgb[0] - s0.rgb[0]) * u,
                            s0.rgb[1] + (s1.rgb[1] - s0.rgb[1]) * u,
                            s0.rgb[2] + (s1.rgb[2] - s0.rgb[2]) * u,
                        };
                        c_a = s0.a + (s1.a - s0.a) * u;
                        break;
                    }
                }
            }
            const ca = std.math.clamp(c_a, 0.0, 1.0);
            const hi: f32 = if (want_f16) headroom else 1.0;
            var pm = [4]f32{
                std.math.clamp(c_rgb[0], 0.0, hi) * ca,
                std.math.clamp(c_rgb[1], 0.0, hi) * ca,
                std.math.clamp(c_rgb[2], 0.0, hi) * ca,
                ca,
            };
            if (color_filter) |cf| {
                pm = cf.evalPremulPipeline(pm, pipeline);
            }
            if (want_f16) {
                const off = @as(usize, x) * 8;
                inline for (0..4) |ch| {
                    const h16: u16 = @bitCast(@as(f16, @floatCast(pm[ch])));
                    std.mem.writeInt(u16, row_bytes[off + ch * 2 ..][0..2], h16, .little);
                }
            } else {
                const off = @as(usize, x) * 4;
                row_bytes[off + 0] = @intFromFloat(@round(std.math.clamp(pm[0], 0.0, 1.0) * 255.0));
                row_bytes[off + 1] = @intFromFloat(@round(std.math.clamp(pm[1], 0.0, 1.0) * 255.0));
                row_bytes[off + 2] = @intFromFloat(@round(std.math.clamp(pm[2], 0.0, 1.0) * 255.0));
                row_bytes[off + 3] = @intFromFloat(@round(std.math.clamp(pm[3], 0.0, 1.0) * 255.0));
            }
        }

        return (@as(f32, @floatFromInt(row)) + 0.5) / @as(f32, @floatFromInt(self.height));
    }
};

// ---- Helpers ----------------------------------------------------------------

pub fn premulColor(c: geom.Color, extra_opacity: f32) [4]f32 {
    const a = std.math.clamp(c.a * extra_opacity, 0.0, 1.0);
    return .{
        std.math.clamp(c.r, 0.0, 1.0) * a,
        std.math.clamp(c.g, 0.0, 1.0) * a,
        std.math.clamp(c.b, 0.0, 1.0) * a,
        a,
    };
}

pub fn premulColorForPipeline(c: geom.Color, extra_opacity: f32, pipeline: geom.ColorPipeline) [4]f32 {
    if (!pipeline.useLinearBacking()) return premulColor(c, extra_opacity);
    const a = std.math.clamp(c.a * extra_opacity, 0.0, 1.0);
    const lin = color_mod.mapColorToPipeline(.{ c.r, c.g, c.b }, geom.ColorSpace.srgb, pipeline, false);
    return .{ lin[0] * a, lin[1] * a, lin[2] * a, a };
}

fn resolvePaintPremul(c: geom.Color, extra_opacity: f32, cf_opt: ?geom.ColorFilter, pipeline: geom.ColorPipeline) [4]f32 {
    var pm = premulColorForPipeline(c, 1.0, pipeline);
    if (cf_opt) |cf| pm = cf.evalPremulPipeline(pm, pipeline);
    const op = std.math.clamp(extra_opacity, 0.0, 1.0);
    return .{ pm[0] * op, pm[1] * op, pm[2] * op, pm[3] * op };
}

fn isZeroPremul(pm: [4]f32) bool {
    return pm[0] <= 0.0005 and pm[1] <= 0.0005 and pm[2] <= 0.0005 and pm[3] <= 0.0005;
}

fn encodeColorFilterInPrim(prim: *GpuPrim, cf_opt: ?geom.ColorFilter, pipeline: geom.ColorPipeline) void {
    const cf = cf_opt orelse return;
    switch (cf) {
        .matrix => |m| {
            prim.flags |= (1 << 2);
            prim.rect = .{ m[0], m[1], m[2], m[3] };
            prim.radii = .{ m[5], m[6], m[7], m[8] };
            prim.p0 = .{ m[10], m[11], m[12], m[13] };
            prim.p1 = .{ m[15], m[16], m[17], m[18] };
            prim.aux_rect = .{ m[4], m[9], m[14], m[19] };
        },
        .blend => |bl| {
            prim.flags |= (2 << 2) | (@as(i32, @backingInt(bl.mode)) << 8);
            prim.aux_rect = premulColorForPipeline(bl.color, 1.0, pipeline);
        },
    }
}

fn resolveImageFilterSigmasPx(imf_opt: ?geom.ImageFilter, ctm: geom.Mat2D) [2]f32 {
    const imf = imf_opt orelse return .{ 0, 0 };
    return switch (imf) {
        .blur => |bl| blk: {
            const raw_scale = ctm.maxAxisScale();
            const scale = std.math.clamp(if (std.math.isFinite(raw_scale) and raw_scale > 0) raw_scale else 1.0, 0.25, 4.0);
            const sx = if (std.math.isFinite(bl.sigma_x) and bl.sigma_x > 0) std.math.clamp(bl.sigma_x * scale, 0.0, 16.0) else 0.0;
            const sy = if (std.math.isFinite(bl.sigma_y) and bl.sigma_y > 0) std.math.clamp(bl.sigma_y * scale, 0.0, 16.0) else 0.0;
            break :blk .{ sx, sy };
        },
    };
}

fn invertMat2D(m: geom.Mat2D) ?struct { inv_mat: [4]f32, inv_trans: [2]f32 } {
    const det = m.a * m.d - m.b * m.c;
    if (@abs(det) < 1e-8 or !std.math.isFinite(det)) return null;
    const inv_det = 1.0 / det;
    const ia = m.d * inv_det;
    const ib = -m.b * inv_det;
    const ic = -m.c * inv_det;
    const id = m.a * inv_det;
    return .{
        .inv_mat = .{ ia, ib, ic, id },
        .inv_trans = .{
            -(ia * m.tx + ic * m.ty),
            -(ib * m.tx + id * m.ty),
        },
    };
}

fn localPxScale(m: geom.Mat2D) f32 {
    const det = @abs(m.a * m.d - m.b * m.c);
    if (det < 1e-8 or !std.math.isFinite(det)) return 1.0;
    const avg_scale = @sqrt(det);
    return 1.0 / @max(avg_scale, 1e-4);
}

fn intersectScissor(a: [4]i32, b: [4]i32) [4]i32 {
    const x0 = @max(a[0], b[0]);
    const y0 = @max(a[1], b[1]);
    const x1 = @min(a[0] + a[2], b[0] + b[2]);
    const y1 = @min(a[1] + a[3], b[1] + b[3]);
    if (x1 <= x0 or y1 <= y0) return .{ x0, y0, 0, 0 };
    return .{ x0, y0, x1 - x0, y1 - y0 };
}

fn rectToScissor(r: geom.Rect, clamp_to: [4]i32) [4]i32 {
    if (!r.isValid()) return .{ clamp_to[0], clamp_to[1], 0, 0 };
    const lo_x: f32 = @floatFromInt(clamp_to[0]);
    const lo_y: f32 = @floatFromInt(clamp_to[1]);
    const hi_x: f32 = @floatFromInt(clamp_to[0] + clamp_to[2]);
    const hi_y: f32 = @floatFromInt(clamp_to[1] + clamp_to[3]);

    const x0: i32 = @intFromFloat(std.math.clamp(@floor(r.x), lo_x, hi_x));
    const y0: i32 = @intFromFloat(std.math.clamp(@floor(r.y), lo_y, hi_y));
    const x1: i32 = @intFromFloat(std.math.clamp(@ceil(r.x + r.w), lo_x, hi_x));
    const y1: i32 = @intFromFloat(std.math.clamp(@ceil(r.y + r.h), lo_y, hi_y));
    if (x1 <= x0 or y1 <= y0) return .{ x0, y0, 0, 0 };
    return .{ x0, y0, x1 - x0, y1 - y0 };
}

fn inflateRadii(rr: geom.CornerRadii, delta: f32) geom.CornerRadii {
    return .{
        .top_left = @max(@as(f32, 0), rr.top_left + delta),
        .top_right = @max(@as(f32, 0), rr.top_right + delta),
        .bottom_right = @max(@as(f32, 0), rr.bottom_right + delta),
        .bottom_left = @max(@as(f32, 0), rr.bottom_left + delta),
    };
}

// ---- External Callbacks into Concrete GPU Backend ---------------------------

pub const StagedExternalSlice = struct {
    bytes: []const u8,
    width: u32,
    height: u32,
    /// `0` = `RGBA8` (`4B/px`), `1` = `RGBA16F` (`8B/px` linear in `pipeline.primaries`).
    format: u32 = 0,
};

pub const BackendHooks = struct {
    ctx: *anyopaque,
    /// Ensure a static `canvas.Texture` has an uploaded GPU handle (`Texture.Inner.native_tex`).
    ensureTexture: *const fn (ctx: *anyopaque, tex: canvas.Texture) ?*anyopaque,
    /// Stage an `.inline_dl` `ExternalFrame` into an engine-owned RGBA8 slice valid until end of frame.
    stageExternalRgba: *const fn (ctx: *anyopaque, frame: ext.ExternalFrame) ?[]const u8,
    /// Optional sub-rectangle & wide-gamut/HDR pipeline-aware inline staging hook.
    stageExternalSubRect: ?*const fn (
        ctx: *anyopaque,
        frame: ext.ExternalFrame,
        sub: color_mod.SubRect,
        pipeline: geom.ColorPipeline,
    ) ?StagedExternalSlice = null,
    /// Optional alpha-aware inline staging hook returning **premultiplied** RGBA8/RGBA16F.
    stageExternalAlpha: ?*const fn (
        ctx: *anyopaque,
        frame: ext.ExternalFrame,
        cmd: canvas.ExternalTextureCommand,
        pipeline: geom.ColorPipeline,
    ) ?StagedExternalSlice = null,
};

// ---- Frame Command Compiler (`CompositePlan` + `DisplayList` -> GPU Buffers) -

const MAX_LAYER_DEPTH: u32 = 8;
const MAX_DL_RECURSION: u32 = 32;

const ClipPathEntry = struct {
    path: canvas.Path,
    ctm: geom.Mat2D,
};

const OpenClipLayer = struct {
    rect_px: [4]i32,
    parent_scissor: [4]i32,
    saved_target_bounds: [4]i32,
    clip_base: u32,
    clip_end: u32,
};

const State = struct {
    ctm: geom.Mat2D,
    scissor: [4]i32,
    clip_idx: i32,
    opacity: f32,
    blend_mode: geom.BlendMode = .source_over,
    color_filter: ?geom.ColorFilter = null,
    image_filter: ?geom.ImageFilter = null,
    clip_path_base: u32 = 0,
    clip_path_count: u32 = 0,

    has_layer: bool = false,
    layer_rect_px: [4]i32 = .{ 0, 0, 0, 0 },
    layer_clip_isolate_rect: ?[4]i32 = null,
    layer_alpha: f32 = 1.0,
    layer_blend: BlendKind = .src_over,
    layer_color_filter: ?geom.ColorFilter = null,
    layer_sigma_px: [2]f32 = .{ 0, 0 },
    layer_clip_base: u32 = 0,
    layer_clip_end: u32 = 0,
    parent_scissor: [4]i32 = .{ 0, 0, 0, 0 },
    parent_clip_idx: i32 = -1,
};

const DrawPassMode = enum {
    direct,
    blur_only,
    clipped_single,
    clipped_source_2pass,
    clipped_src_in_2pass,
};

const DrawPassIter = struct {
    mode: DrawPassMode,
    step: u8 = 0,
    eff_blend: BlendKind,
    has_blur: bool = false,
    sigmas: [2]f32 = .{ 0, 0 },
    clip_rect_px: [4]i32 = .{ 0, 0, 0, 0 },
    blur_rect_px: [4]i32 = .{ 0, 0, 0, 0 },
    saved_state: State = undefined,
    saved_target_bounds: [4]i32 = .{ 0, 0, 0, 0 },
    culled: bool = false,
};

const DirectedEdge = struct {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    slope: f32,
    winding: i32,
};

const ContourSpan = struct {
    start: u32,
    len: u32,
    closed: bool,
};

const ActiveSpanEdge = struct {
    xt: f32,
    xb: f32,
    xmid: f32,
    winding: i32,
};

pub const FrameCompiler = struct {
    gpa: std.mem.Allocator,
    verts: std.ArrayListUnmanaged(GpuVertex) = .empty,
    prims: std.ArrayListUnmanaged(GpuPrim) = .empty,
    clips: std.ArrayListUnmanaged(GpuClip) = .empty,
    cmds: std.ArrayListUnmanaged(GpuCmdC) = .empty,
    transients: std.ArrayListUnmanaged(TransientTexDesc) = .empty,
    owned_transient_bufs: std.ArrayListUnmanaged([]u8) = .empty,
    states: std.ArrayListUnmanaged(State) = .empty,
    clip_path_stack: std.ArrayListUnmanaged(ClipPathEntry) = .empty,

    // Reusable scratch buffers for path flattening, stroke expansion & scanband tessellation.
    contour_pts: std.ArrayListUnmanaged(geom.Point) = .empty,
    contours: std.ArrayListUnmanaged(ContourSpan) = .empty,
    path_edges: std.ArrayListUnmanaged(DirectedEdge) = .empty,
    aet_edges: std.ArrayListUnmanaged(DirectedEdge) = .empty,
    slab_ys: std.ArrayListUnmanaged(f32) = .empty,
    active_edges: std.ArrayListUnmanaged(ActiveSpanEdge) = .empty,
    stroke_dash_ops: std.ArrayListUnmanaged(canvas.PathOp) = .empty,
    stroke_local_pts: std.ArrayListUnmanaged(geom.Point) = .empty,
    stroke_local_subs: std.ArrayListUnmanaged(canvas.FlattenedSubpath) = .empty,
    stroke_clean_pts: std.ArrayListUnmanaged(geom.Point) = .empty,
    deco_ops: std.ArrayListUnmanaged(canvas.PathOp) = .empty,

    path_tess_cache: PathTessCache = .{},
    open_clip_layer: ?OpenClipLayer = null,
    layer_depth: u32 = 0,
    active_target_bounds: [4]i32 = .{ 0, 0, 0, 0 },
    color_pipeline: geom.ColorPipeline = .{},

    // Keep steady-state desktop frames warm below macOS XZone's 1 MiB huge-chunk threshold
    // (~768 KiB for verts) and allow active heavy scenes up to MAX_STEADY_* without per-frame
    // clearAndFree/realloc thrashing.
    pub const WARM_VERTS_CAP: usize = 16384;
    pub const MAX_STEADY_VERTS_CAP: usize = 65536;
    pub const WARM_PRIMS_CAP: usize = 2048;
    pub const MAX_STEADY_PRIMS_CAP: usize = 8192;
    pub const WARM_CLIPS_CAP: usize = 256;
    pub const WARM_CMDS_CAP: usize = 512;
    pub const WARM_SCRATCH_CAP: usize = 4096;

    fn trimListToWarmCap(
        comptime T: type,
        gpa: std.mem.Allocator,
        list: *std.ArrayListUnmanaged(T),
        warm_cap: usize,
        max_steady_cap: usize,
    ) void {
        if (list.capacity > warm_cap and (list.items.len <= warm_cap or list.capacity > max_steady_cap)) {
            list.clearAndFree(gpa);
        } else {
            list.clearRetainingCapacity();
        }
    }

    const PathMeshVert = struct {
        x: f32,
        y: f32,
        cov: f32,
    };

    const PathTessCache = struct {
        const MAX_ENTRIES: usize = 64;
        const MAX_TOTAL_VERTS: usize = 131_072;

        const Entry = struct {
            verts: []PathMeshVert,
            origin_tx: f32,
            origin_ty: f32,
            bb: geom.Rect,
            last_used_frame: u64,
        };

        entries: std.AutoHashMapUnmanaged(u64, Entry) = .empty,
        total_verts: usize = 0,
        frame_seq: u64 = 0,

        fn deinit(self: *PathTessCache, gpa: std.mem.Allocator) void {
            var it = self.entries.valueIterator();
            while (it.next()) |e| gpa.free(e.verts);
            self.entries.deinit(gpa);
            self.entries = .empty;
            self.total_verts = 0;
        }

        fn evictOneLru(self: *PathTessCache, gpa: std.mem.Allocator) bool {
            var oldest_key: ?u64 = null;
            var oldest_frame: u64 = std.math.maxInt(u64);
            var it = self.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.last_used_frame <= oldest_frame) {
                    oldest_frame = kv.value_ptr.last_used_frame;
                    oldest_key = kv.key_ptr.*;
                }
            }
            if (oldest_key) |k| {
                if (self.entries.fetchRemove(k)) |removed| {
                    self.total_verts -= removed.value.verts.len;
                    gpa.free(removed.value.verts);
                    return true;
                }
            }
            return false;
        }

        fn get(self: *PathTessCache, key: u64) ?*Entry {
            if (self.entries.getPtr(key)) |e| {
                e.last_used_frame = self.frame_seq;
                return e;
            }
            return null;
        }

        fn put(
            self: *PathTessCache,
            gpa: std.mem.Allocator,
            key: u64,
            gpu_verts: []const GpuVertex,
            origin_tx: f32,
            origin_ty: f32,
            bb: geom.Rect,
        ) void {
            if (gpu_verts.len == 0 or gpu_verts.len > MAX_TOTAL_VERTS) return;
            if (self.entries.fetchRemove(key)) |old| {
                self.total_verts -= old.value.verts.len;
                gpa.free(old.value.verts);
            }
            while (self.entries.count() >= MAX_ENTRIES or self.total_verts + gpu_verts.len > MAX_TOTAL_VERTS) {
                if (!self.evictOneLru(gpa)) break;
            }
            const mesh = gpa.alloc(PathMeshVert, gpu_verts.len) catch return;
            for (gpu_verts, 0..) |v, i| {
                mesh[i] = .{ .x = v.pos[0], .y = v.pos[1], .cov = v.color[3] };
            }
            self.entries.put(gpa, key, .{
                .verts = mesh,
                .origin_tx = origin_tx,
                .origin_ty = origin_ty,
                .bb = bb,
                .last_used_frame = self.frame_seq,
            }) catch {
                gpa.free(mesh);
                return;
            };
            self.total_verts += mesh.len;
        }
    };

    pub fn init(gpa: std.mem.Allocator) FrameCompiler {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *FrameCompiler) void {
        self.path_tess_cache.deinit(self.gpa);
        for (self.owned_transient_bufs.items) |buf| self.gpa.free(buf);
        self.owned_transient_bufs.deinit(self.gpa);
        self.verts.deinit(self.gpa);
        self.prims.deinit(self.gpa);
        self.clips.deinit(self.gpa);
        self.cmds.deinit(self.gpa);
        self.transients.deinit(self.gpa);
        self.states.deinit(self.gpa);
        self.clip_path_stack.deinit(self.gpa);
        self.contour_pts.deinit(self.gpa);
        self.contours.deinit(self.gpa);
        self.path_edges.deinit(self.gpa);
        self.aet_edges.deinit(self.gpa);
        self.slab_ys.deinit(self.gpa);
        self.active_edges.deinit(self.gpa);
        self.stroke_dash_ops.deinit(self.gpa);
        self.stroke_local_pts.deinit(self.gpa);
        self.stroke_local_subs.deinit(self.gpa);
        self.stroke_clean_pts.deinit(self.gpa);
        self.deco_ops.deinit(self.gpa);
    }

    pub fn reset(self: *FrameCompiler) void {
        self.path_tess_cache.frame_seq +%= 1;
        for (self.owned_transient_bufs.items) |buf| self.gpa.free(buf);
        self.owned_transient_bufs.clearRetainingCapacity();
        self.verts.clearRetainingCapacity();
        self.prims.clearRetainingCapacity();
        self.clips.clearRetainingCapacity();
        self.cmds.clearRetainingCapacity();
        self.transients.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.clip_path_stack.clearRetainingCapacity();
        self.open_clip_layer = null;
        self.layer_depth = 0;
    }

    /// Release oversized per-frame staging and tessellation scratch buffers after frame
    /// submission while retaining steady-state capacity for active frames to avoid per-frame
    /// huge-chunk realloc/free churn on macOS XZone.
    pub fn endFrame(self: *FrameCompiler) void {
        for (self.owned_transient_bufs.items) |buf| self.gpa.free(buf);
        self.owned_transient_bufs.clearRetainingCapacity();
        trimListToWarmCap(GpuVertex, self.gpa, &self.verts, WARM_VERTS_CAP, MAX_STEADY_VERTS_CAP);
        trimListToWarmCap(GpuPrim, self.gpa, &self.prims, WARM_PRIMS_CAP, MAX_STEADY_PRIMS_CAP);
        trimListToWarmCap(GpuClip, self.gpa, &self.clips, WARM_CLIPS_CAP, WARM_CLIPS_CAP);
        trimListToWarmCap(GpuCmdC, self.gpa, &self.cmds, WARM_CMDS_CAP, WARM_CMDS_CAP);
        trimListToWarmCap(TransientTexDesc, self.gpa, &self.transients, 64, 64);
        trimListToWarmCap(geom.Point, self.gpa, &self.contour_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(ContourSpan, self.gpa, &self.contours, 256, 256);
        trimListToWarmCap(DirectedEdge, self.gpa, &self.path_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(DirectedEdge, self.gpa, &self.aet_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(f32, self.gpa, &self.slab_ys, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(ActiveSpanEdge, self.gpa, &self.active_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.PathOp, self.gpa, &self.stroke_dash_ops, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(geom.Point, self.gpa, &self.stroke_local_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.FlattenedSubpath, self.gpa, &self.stroke_local_subs, 256, 256);
        trimListToWarmCap(geom.Point, self.gpa, &self.stroke_clean_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.PathOp, self.gpa, &self.deco_ops, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
    }

    /// Reclaim all steady-state oversized buffers and tessellation cache under memory pressure.
    pub fn trimMemory(self: *FrameCompiler) void {
        self.path_tess_cache.deinit(self.gpa);
        trimListToWarmCap(GpuVertex, self.gpa, &self.verts, WARM_VERTS_CAP, WARM_VERTS_CAP);
        trimListToWarmCap(GpuPrim, self.gpa, &self.prims, WARM_PRIMS_CAP, WARM_PRIMS_CAP);
        trimListToWarmCap(GpuClip, self.gpa, &self.clips, WARM_CLIPS_CAP, WARM_CLIPS_CAP);
        trimListToWarmCap(GpuCmdC, self.gpa, &self.cmds, WARM_CMDS_CAP, WARM_CMDS_CAP);
        trimListToWarmCap(TransientTexDesc, self.gpa, &self.transients, 64, 64);
        trimListToWarmCap(geom.Point, self.gpa, &self.contour_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(ContourSpan, self.gpa, &self.contours, 256, 256);
        trimListToWarmCap(DirectedEdge, self.gpa, &self.path_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(DirectedEdge, self.gpa, &self.aet_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(f32, self.gpa, &self.slab_ys, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(ActiveSpanEdge, self.gpa, &self.active_edges, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.PathOp, self.gpa, &self.stroke_dash_ops, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(geom.Point, self.gpa, &self.stroke_local_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.FlattenedSubpath, self.gpa, &self.stroke_local_subs, 256, 256);
        trimListToWarmCap(geom.Point, self.gpa, &self.stroke_clean_pts, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
        trimListToWarmCap(canvas.PathOp, self.gpa, &self.deco_ops, WARM_SCRATCH_CAP, WARM_SCRATCH_CAP);
    }

    fn curState(self: *FrameCompiler) *State {
        return &self.states.items[self.states.items.len - 1];
    }

    /// Compile `plan` for one target tile (`atlas_x, atlas_y, render_x, render_y, render_w, render_h`).
    /// For `.full` seed frames, pass a single tile `{0, 0, 0, 0, phys_w, phys_h}`.
    pub fn compileTile(
        self: *FrameCompiler,
        plan: *const compositor.CompositePlan,
        tile: compositor.TileRects,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
        glyph_atlas: *nfont.GlyphAtlas,
        grad_atlas: *GradientAtlas,
        hooks: BackendHooks,
    ) !void {
        if (tile.render_w <= 0 or tile.render_h <= 0) return;

        const scale = if (std.math.isFinite(plan.paint_scale) and plan.paint_scale > 0) plan.paint_scale else 1.0;
        const root_scissor = [4]i32{ tile.atlas_x, tile.atlas_y, tile.render_w, tile.render_h };
        const root_ctm = geom.Mat2D.identity()
            .translate(@floatFromInt(tile.atlas_x - tile.render_x), @floatFromInt(tile.atlas_y - tile.render_y))
            .scale(scale, scale);

        self.states.clearRetainingCapacity();
        self.clip_path_stack.clearRetainingCapacity();
        self.open_clip_layer = null;
        self.layer_depth = 0;
        self.active_target_bounds = root_scissor;
        self.color_pipeline = plan.color_pipeline;
        try self.states.append(self.gpa, .{
            .ctm = root_ctm,
            .scissor = root_scissor,
            .clip_idx = -1,
            .opacity = 1.0,
        });

        for (plan.paint_ops) |op| {
            switch (op) {
                .save_offset => |pt| {
                    var next = self.curState().*;
                    next.has_layer = false;
                    next.ctm = next.ctm.translate(pt.x, pt.y);
                    try self.states.append(self.gpa, next);
                },
                .save_transform => |tr| {
                    var next = self.curState().*;
                    next.has_layer = false;
                    next.ctm = next.ctm.applyTransform(tr.xf, tr.pivot_w, tr.pivot_h);
                    try self.states.append(self.gpa, next);
                },
                .save_opacity => |so| {
                    const alpha = std.math.clamp(so.alpha, 0.0, 1.0);
                    try self.pushOpacityState(so.bounds, alpha);
                },
                .save_clip_rect => |cr| {
                    var next = self.curState().*;
                    next.has_layer = false;
                    try self.states.append(self.gpa, next);
                    try self.applyClipRRect(.{ .rect = cr });
                },
                .save_clip_rrect => |rr| {
                    var next = self.curState().*;
                    next.has_layer = false;
                    try self.states.append(self.gpa, next);
                    try self.applyClipRRect(rr);
                },
                .restore => {
                    try self.popState();
                },
                .backdrop_filter => |bf| {
                    try self.emitBackdropFilter(bf);
                },
                .punch_hole => |rr| {
                    try self.emitRRectFill(rr, geom.Color.rgba(0, 0, 0, 1), .dst_out);
                },
                .display_list => |dl_idx| {
                    if (dl_idx >= plan.retained_dls.len) continue;
                    try self.replayDisplayList(
                        plan.retained_dls[dl_idx],
                        window_id,
                        frame_seq,
                        ext_reg,
                        glyph_atlas,
                        grad_atlas,
                        hooks,
                        0,
                    );
                },
                .external_slot => |slot_idx| {
                    if (slot_idx >= plan.external_slots.len) continue;
                    const es = plan.external_slots[slot_idx];
                    switch (es.mode) {
                        .present_underlay => {
                            try self.emitRRectFill(.{ .rect = es.cmd.dst }, geom.Color.rgba(0, 0, 0, 1), .dst_out);
                        },
                        .present_overlay => {},
                        .inline_dl => {
                            if (ext_reg) |reg| {
                                if (reg.acquireForPresent(es.cmd.stream, window_id, frame_seq)) |acq| {
                                    try self.emitInlineExternalFrame(acq.frame, es.cmd, es.local_backdrop_rect, hooks);
                                }
                            }
                            if (es.hasUnderlayQuads()) {
                                for (es.localPunchRects()) |pr| {
                                    try self.emitRRectFill(.{ .rect = pr }, geom.Color.rgba(0, 0, 0, 1), .dst_out);
                                }
                            }
                        },
                    }
                },
                .draw_paint => |col| {
                    try self.emitDrawPaint(col);
                },
                .texture_quad => |tq| {
                    if (tq.tex_idx >= plan.retained_textures.len) continue;
                    const tex = plan.retained_textures[tq.tex_idx];
                    if (tq.bg_color) |bg| {
                        try self.emitRRectFill(tq.clip_rrect, bg, null);
                    }
                    var next = self.curState().*;
                    next.has_layer = false;
                    try self.states.append(self.gpa, next);
                    try self.applyClipRRect(tq.clip_rrect);
                    const src = geom.Rect{
                        .x = 0,
                        .y = 0,
                        .w = @floatFromInt(tq.tex_width),
                        .h = @floatFromInt(tq.tex_height),
                    };
                    try self.emitDrawTexture(tex, src, tq.dst, tq.tex_width, tq.tex_height, tq.sampling, hooks);
                    try self.popState();
                },
            }
        }

        try self.flushOpenClipLayer();
        while (self.states.items.len > 1) {
            try self.popState();
        }
    }

    fn emitPopLayerCmd(
        self: *FrameCompiler,
        rect_px: [4]i32,
        parent_scissor: [4]i32,
        parent_clip_idx: i32,
        alpha: f32,
        blend: BlendKind,
        color_filter: ?geom.ColorFilter,
        sigmas_px: [2]f32,
    ) !void {
        const x0: f32 = @floatFromInt(rect_px[0]);
        const y0: f32 = @floatFromInt(rect_px[1]);
        const x1: f32 = @floatFromInt(rect_px[0] + rect_px[2]);
        const y1: f32 = @floatFromInt(rect_px[1] + rect_px[3]);

        var prim = GpuPrim{
            .kind = @backingInt(PrimKind.tex_rgba),
            .clip_idx = parent_clip_idx,
            .px_scale = 1.0,
            .flags = 1, // premultiplied offscreen layer
            .color0 = .{ 1, 1, 1, std.math.clamp(alpha, 0.0, 1.0) },
        };
        encodeColorFilterInPrim(&prim, color_filter, self.color_pipeline);

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, prim);

        const first_v: u32 = @intCast(self.verts.items.len);
        const col = [4]f32{ 1, 1, 1, 1 };
        try self.emitQuadScreenVerts(
            .{ .x = x0, .y = y0 },
            .{ .x = x1, .y = y0 },
            .{ .x = x1, .y = y1 },
            .{ .x = x0, .y = y1 },
            .{ 0, 0 },
            .{ 1, 0 },
            .{ 1, 1 },
            .{ 0, 1 },
            col,
            prim_idx,
        );

        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.pop_layer),
            .blend = @backingInt(blend),
            .scissor = parent_scissor,
            .rect_px = rect_px,
            .clip_idx = parent_clip_idx,
            .params = .{ sigmas_px[0], sigmas_px[1], 0, 0 },
            .aux_prim_first_vert = first_v,
            .aux_prim_vert_count = 6,
        });
    }

    fn ensureOpenClipLayer(self: *FrameCompiler) !void {
        if (self.open_clip_layer != null) return;
        const cur = self.curState().*;
        if (cur.clip_path_count <= cur.clip_path_base) return;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or self.layer_depth >= MAX_LAYER_DEPTH) return;

        const layer_px = cur.scissor;
        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.push_layer),
            .rect_px = layer_px,
        });
        self.open_clip_layer = .{
            .rect_px = layer_px,
            .parent_scissor = cur.scissor,
            .saved_target_bounds = self.active_target_bounds,
            .clip_base = cur.clip_path_base,
            .clip_end = cur.clip_path_count,
        };
        self.layer_depth += 1;
        self.active_target_bounds = layer_px;
    }

    fn flushOpenClipLayer(self: *FrameCompiler) !void {
        const ocl = self.open_clip_layer orelse return;
        self.open_clip_layer = null;

        const end = @min(@as(usize, ocl.clip_end), self.clip_path_stack.items.len);
        const base = @min(@as(usize, ocl.clip_base), end);
        for (self.clip_path_stack.items[base..end]) |entry| {
            try self.emitClipPathComplementDstOut(ocl.rect_px, entry.path, entry.ctm);
        }

        if (self.layer_depth > 0) self.layer_depth -= 1;
        self.active_target_bounds = ocl.saved_target_bounds;
        try self.emitPopLayerCmd(ocl.rect_px, ocl.parent_scissor, -1, 1.0, .src_over, null, .{ 0, 0 });
    }

    fn applyClipSliceComplementDstOut(self: *FrameCompiler, rect_px: [4]i32, base: u32, end: u32) !void {
        const clamped_end = @min(@as(usize, end), self.clip_path_stack.items.len);
        const clamped_base = @min(@as(usize, base), clamped_end);
        for (self.clip_path_stack.items[clamped_base..clamped_end]) |entry| {
            try self.emitClipPathComplementDstOut(rect_px, entry.path, entry.ctm);
        }
    }

    fn beginDrawPasses(
        self: *FrameCompiler,
        local_bounds_opt: ?geom.Rect,
        override_blend: ?BlendKind,
    ) !DrawPassIter {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) {
            return .{ .mode = .direct, .eff_blend = .src_over, .culled = true };
        }
        const eff_blend = override_blend orelse BlendKind.fromBlendMode(cur.blend_mode);
        const sigmas = if (override_blend == null) resolveImageFilterSigmasPx(cur.image_filter, cur.ctm) else [2]f32{ 0, 0 };
        const active_clips = cur.clip_path_count > cur.clip_path_base;
        const raw_blur = sigmas[0] > 0.05 or sigmas[1] > 0.05;
        const is_prog = eff_blend.isProgrammable();
        const will_flush_open_clip = self.open_clip_layer != null and (raw_blur or is_prog or !active_clips or eff_blend != .src_over);
        const base_depth: u32 = if (will_flush_open_clip and self.layer_depth > 0) self.layer_depth - 1 else self.layer_depth;
        const need_layers: u32 = (if (active_clips or is_prog) @as(u32, 1) else 0) + (if (raw_blur and (active_clips or !is_prog)) @as(u32, 1) else 0);
        const has_blur = raw_blur and (base_depth + need_layers <= MAX_LAYER_DEPTH);

        if (!has_blur and !is_prog and (!active_clips or eff_blend == .src_over)) {
            if (active_clips) {
                try self.ensureOpenClipLayer();
            } else {
                try self.flushOpenClipLayer();
            }
            return .{ .mode = .direct, .eff_blend = eff_blend };
        }

        try self.flushOpenClipLayer();

        var blur_px = cur.scissor;
        if (has_blur or (!active_clips and is_prog)) {
            const hx: f32 = if (has_blur) @ceil(sigmas[0] * 3.0) + 2.0 else 2.0;
            const hy: f32 = if (has_blur) @ceil(sigmas[1] * 3.0) + 2.0 else 2.0;
            const hx_i: i32 = @intFromFloat(hx);
            const hy_i: i32 = @intFromFloat(hy);
            const padded_clamp = if (has_blur) [4]i32{
                cur.scissor[0] - hx_i,
                cur.scissor[1] - hy_i,
                cur.scissor[2] + 2 * hx_i,
                cur.scissor[3] + 2 * hy_i,
            } else cur.scissor;
            if (local_bounds_opt) |lb| {
                if (!lb.isValid()) return .{ .mode = .direct, .eff_blend = eff_blend, .culled = true };
                const mapped = cur.ctm.mapRect(lb);
                const exp_r = geom.Rect{
                    .x = mapped.x - hx,
                    .y = mapped.y - hy,
                    .w = mapped.w + 2.0 * hx,
                    .h = mapped.h + 2.0 * hy,
                };
                blur_px = rectToScissor(exp_r, padded_clamp);
            } else {
                blur_px = padded_clamp;
            }
            if (blur_px[2] <= 0 or blur_px[3] <= 0) {
                return .{ .mode = .direct, .eff_blend = eff_blend, .culled = true };
            }
        }

        if (!active_clips) {
            if (self.layer_depth >= MAX_LAYER_DEPTH) {
                return .{ .mode = .direct, .eff_blend = if (is_prog) .src_over else eff_blend };
            }
            return .{
                .mode = .blur_only,
                .eff_blend = eff_blend,
                .has_blur = has_blur,
                .sigmas = if (has_blur) sigmas else .{ 0, 0 },
                .blur_rect_px = blur_px,
                .saved_state = cur,
                .saved_target_bounds = self.active_target_bounds,
            };
        }

        if (self.layer_depth >= MAX_LAYER_DEPTH) {
            return .{ .mode = .direct, .eff_blend = if (is_prog) .src_over else eff_blend };
        }

        const mode: DrawPassMode = switch (eff_blend) {
            .source => .clipped_source_2pass,
            .src_in => .clipped_src_in_2pass,
            else => .clipped_single,
        };
        return .{
            .mode = mode,
            .eff_blend = eff_blend,
            .has_blur = has_blur,
            .sigmas = if (has_blur) sigmas else .{ 0, 0 },
            .clip_rect_px = cur.scissor,
            .blur_rect_px = blur_px,
            .saved_state = cur,
            .saved_target_bounds = self.active_target_bounds,
        };
    }

    fn nextDrawPass(self: *FrameCompiler, it: *DrawPassIter) !?BlendKind {
        if (it.culled) return null;
        switch (it.mode) {
            .direct => {
                if (it.step > 0) return null;
                it.step = 1;
                return it.eff_blend;
            },
            .blur_only => {
                if (it.step == 0) {
                    it.step = 1;
                    try self.cmds.append(self.gpa, .{
                        .kind = @backingInt(CmdKind.push_layer),
                        .rect_px = it.blur_rect_px,
                    });
                    self.layer_depth += 1;
                    self.active_target_bounds = it.blur_rect_px;
                    const st = self.curState();
                    st.scissor = it.blur_rect_px;
                    st.clip_idx = -1;
                    return if (it.eff_blend == .clear) .mask_over else .src_over;
                }
                if (it.step == 1) {
                    it.step = 2;
                    self.curState().* = it.saved_state;
                    if (self.layer_depth > 0) self.layer_depth -= 1;
                    self.active_target_bounds = it.saved_target_bounds;
                    const pop_blend: BlendKind = if (it.eff_blend == .clear) .dst_out else it.eff_blend;
                    try self.emitPopLayerCmd(
                        it.blur_rect_px,
                        it.saved_state.scissor,
                        it.saved_state.clip_idx,
                        1.0,
                        pop_blend,
                        null,
                        it.sigmas,
                    );
                }
                return null;
            },
            .clipped_single => {
                if (it.step == 0) {
                    it.step = 1;
                    try self.cmds.append(self.gpa, .{
                        .kind = @backingInt(CmdKind.push_layer),
                        .rect_px = it.clip_rect_px,
                    });
                    self.layer_depth += 1;
                    self.active_target_bounds = it.clip_rect_px;
                    if (it.has_blur and it.eff_blend == .dst_in) {
                        try self.emitSolidScreenRect(it.clip_rect_px, .{ 0, 0, 0, 1 }, .src_over);
                    }
                    if (it.has_blur) {
                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.blur_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.blur_rect_px;
                        self.curState().scissor = it.blur_rect_px;
                    } else {
                        self.curState().scissor = it.clip_rect_px;
                    }
                    self.curState().clip_idx = -1;
                    if (it.eff_blend == .clear) return .mask_over;
                    if (it.eff_blend == .dst_in and !it.has_blur) return .dst_in_mask;
                    return .src_over;
                }
                if (it.step == 1) {
                    it.step = 2;
                    if (it.has_blur) {
                        if (self.layer_depth > 0) self.layer_depth -= 1;
                        self.active_target_bounds = it.clip_rect_px;
                        const blur_pop_blend: BlendKind = if (it.eff_blend == .dst_in) .dst_out else .src_over;
                        try self.emitPopLayerCmd(it.blur_rect_px, it.clip_rect_px, -1, 1.0, blur_pop_blend, null, it.sigmas);
                    }
                    try self.applyClipSliceComplementDstOut(
                        it.clip_rect_px,
                        it.saved_state.clip_path_base,
                        it.saved_state.clip_path_count,
                    );
                    self.curState().* = it.saved_state;
                    if (self.layer_depth > 0) self.layer_depth -= 1;
                    self.active_target_bounds = it.saved_target_bounds;
                    const pop_blend: BlendKind = if (it.eff_blend == .clear or it.eff_blend == .dst_in) .dst_out else it.eff_blend;
                    try self.emitPopLayerCmd(
                        it.clip_rect_px,
                        it.saved_state.scissor,
                        it.saved_state.clip_idx,
                        1.0,
                        pop_blend,
                        null,
                        .{ 0, 0 },
                    );
                }
                return null;
            },
            .clipped_source_2pass, .clipped_src_in_2pass => {
                const is_src_in = (it.mode == .clipped_src_in_2pass);
                if (it.step == 0) {
                    if (is_src_in and it.has_blur) {
                        it.step = 2;
                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.clip_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.clip_rect_px;
                        try self.emitSolidScreenRect(it.clip_rect_px, .{ 0, 0, 0, 1 }, .src_over);
                        try self.applyClipSliceComplementDstOut(
                            it.clip_rect_px,
                            it.saved_state.clip_path_base,
                            it.saved_state.clip_path_count,
                        );
                        if (self.layer_depth > 0) self.layer_depth -= 1;
                        self.active_target_bounds = it.saved_target_bounds;
                        try self.emitPopLayerCmd(
                            it.clip_rect_px,
                            it.saved_state.scissor,
                            it.saved_state.clip_idx,
                            1.0,
                            .src_in_p1,
                            null,
                            .{ 0, 0 },
                        );

                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.clip_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.clip_rect_px;
                        try self.emitSolidScreenRect(it.clip_rect_px, .{ 0, 0, 0, 1 }, .src_over);

                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.blur_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.blur_rect_px;
                        self.curState().scissor = it.blur_rect_px;
                        self.curState().clip_idx = -1;
                        return .src_over;
                    }
                    it.step = 1;
                    try self.cmds.append(self.gpa, .{
                        .kind = @backingInt(CmdKind.push_layer),
                        .rect_px = it.clip_rect_px,
                    });
                    self.layer_depth += 1;
                    self.active_target_bounds = it.clip_rect_px;
                    if (it.has_blur) {
                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.blur_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.blur_rect_px;
                        self.curState().scissor = it.blur_rect_px;
                    } else {
                        self.curState().scissor = it.clip_rect_px;
                    }
                    self.curState().clip_idx = -1;
                    return .mask_over;
                }
                if (it.step == 1) {
                    it.step = 2;
                    if (it.has_blur) {
                        if (self.layer_depth > 0) self.layer_depth -= 1;
                        self.active_target_bounds = it.clip_rect_px;
                        try self.emitPopLayerCmd(it.blur_rect_px, it.clip_rect_px, -1, 1.0, .src_over, null, it.sigmas);
                    }
                    try self.applyClipSliceComplementDstOut(
                        it.clip_rect_px,
                        it.saved_state.clip_path_base,
                        it.saved_state.clip_path_count,
                    );
                    if (self.layer_depth > 0) self.layer_depth -= 1;
                    self.active_target_bounds = it.saved_target_bounds;
                    try self.emitPopLayerCmd(
                        it.clip_rect_px,
                        it.saved_state.scissor,
                        it.saved_state.clip_idx,
                        1.0,
                        if (is_src_in) .src_in_p1 else .dst_out,
                        null,
                        .{ 0, 0 },
                    );

                    try self.cmds.append(self.gpa, .{
                        .kind = @backingInt(CmdKind.push_layer),
                        .rect_px = it.clip_rect_px,
                    });
                    self.layer_depth += 1;
                    self.active_target_bounds = it.clip_rect_px;
                    if (it.has_blur) {
                        try self.cmds.append(self.gpa, .{
                            .kind = @backingInt(CmdKind.push_layer),
                            .rect_px = it.blur_rect_px,
                        });
                        self.layer_depth += 1;
                        self.active_target_bounds = it.blur_rect_px;
                        self.curState().scissor = it.blur_rect_px;
                    } else {
                        self.curState().scissor = it.clip_rect_px;
                    }
                    self.curState().clip_idx = -1;
                    return if (is_src_in and !it.has_blur) .src_in_mask else .src_over;
                }
                if (it.step == 2) {
                    it.step = 3;
                    if (it.has_blur) {
                        if (self.layer_depth > 0) self.layer_depth -= 1;
                        self.active_target_bounds = it.clip_rect_px;
                        const blur_pop_blend: BlendKind = if (is_src_in) .src_in_p2 else .src_over;
                        try self.emitPopLayerCmd(it.blur_rect_px, it.clip_rect_px, -1, 1.0, blur_pop_blend, null, it.sigmas);
                    }
                    try self.applyClipSliceComplementDstOut(
                        it.clip_rect_px,
                        it.saved_state.clip_path_base,
                        it.saved_state.clip_path_count,
                    );
                    self.curState().* = it.saved_state;
                    if (self.layer_depth > 0) self.layer_depth -= 1;
                    self.active_target_bounds = it.saved_target_bounds;
                    try self.emitPopLayerCmd(
                        it.clip_rect_px,
                        it.saved_state.scissor,
                        it.saved_state.clip_idx,
                        1.0,
                        if (is_src_in) .src_in_p2 else .plus,
                        null,
                        .{ 0, 0 },
                    );
                }
                return null;
            },
        }
    }

    fn pushOpacityState(self: *FrameCompiler, local_bounds: geom.Rect, alpha: f32) !void {
        const cur = self.curState().*;
        if (alpha >= 0.999) {
            var next = cur;
            next.has_layer = false;
            try self.states.append(self.gpa, next);
            return;
        }
        if (self.layer_depth >= MAX_LAYER_DEPTH or !local_bounds.isValid()) {
            var next = cur;
            next.has_layer = false;
            next.opacity *= alpha;
            try self.states.append(self.gpa, next);
            return;
        }

        try self.flushOpenClipLayer();

        const mapped = cur.ctm.mapRect(local_bounds.expand(2.0));
        const layer_px = rectToScissor(mapped, cur.scissor);
        if (layer_px[2] <= 0 or layer_px[3] <= 0) {
            var culled = cur;
            culled.has_layer = false;
            culled.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            try self.states.append(self.gpa, culled);
            return;
        }

        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.push_layer),
            .rect_px = layer_px,
        });
        self.layer_depth += 1;
        self.active_target_bounds = layer_px;

        try self.states.append(self.gpa, .{
            .ctm = cur.ctm,
            .scissor = layer_px,
            .clip_idx = -1,
            .opacity = 1.0,
            .clip_path_base = cur.clip_path_count,
            .clip_path_count = cur.clip_path_count,
            .has_layer = true,
            .layer_rect_px = layer_px,
            .layer_alpha = alpha * cur.opacity,
            .layer_blend = .src_over,
            .layer_clip_base = cur.clip_path_base,
            .layer_clip_end = cur.clip_path_count,
            .parent_scissor = cur.scissor,
            .parent_clip_idx = cur.clip_idx,
        });
    }

    fn emitSolidScreenRect(self: *FrameCompiler, rect_px: [4]i32, pm: [4]f32, blend: BlendKind) !void {
        if (rect_px[2] <= 0 or rect_px[3] <= 0) return;
        const x0: f32 = @floatFromInt(rect_px[0]);
        const y0: f32 = @floatFromInt(rect_px[1]);
        const x1: f32 = @floatFromInt(rect_px[0] + rect_px[2]);
        const y1: f32 = @floatFromInt(rect_px[1] + rect_px[3]);

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = -1,
            .px_scale = 1.0,
            .flags = 0,
        });
        const first_v: u32 = @intCast(self.verts.items.len);
        try self.emitQuadScreenVerts(
            .{ .x = x0, .y = y0 },
            .{ .x = x1, .y = y0 },
            .{ .x = x1, .y = y1 },
            .{ .x = x0, .y = y1 },
            .{ 0, 0 },
            .{ 0, 0 },
            .{ 0, 0 },
            .{ 0, 0 },
            pm,
            prim_idx,
        );
        try self.appendBatchVerts(blend, .none, null, 0, .linear, rect_px, first_v, 6);
    }

    fn pushSaveLayerState(self: *FrameCompiler, local_bounds: geom.Rect, opts: geom.LayerOptions) !void {
        const cur = self.curState().*;
        const alpha = std.math.clamp(opts.opacity, 0.0, 1.0);
        const l_blend = BlendKind.fromBlendMode(opts.blend_mode);
        const raw_sigmas = resolveImageFilterSigmasPx(opts.image_filter, cur.ctm);
        const raw_blur = raw_sigmas[0] > 0.05 or raw_sigmas[1] > 0.05;
        const active_clips = cur.clip_path_count > cur.clip_path_base;

        const base_depth: u32 = if (self.open_clip_layer != null and self.layer_depth > 0)
            self.layer_depth - 1
        else
            self.layer_depth;

        if (base_depth >= MAX_LAYER_DEPTH) {
            var next = cur;
            next.has_layer = false;
            next.opacity *= alpha;
            next.blend_mode = opts.blend_mode;
            if (opts.color_filter) |cf| next.color_filter = cf;
            if (opts.image_filter) |imf| next.image_filter = imf;
            try self.states.append(self.gpa, next);
            return;
        }

        const can_two_layers = (base_depth + 2 <= MAX_LAYER_DEPTH);
        const has_blur = raw_blur and (!active_clips or can_two_layers);
        const sigmas: [2]f32 = if (has_blur) raw_sigmas else .{ 0, 0 };

        try self.flushOpenClipLayer();

        var layer_px = cur.scissor;
        var iso_px = cur.scissor;
        if (has_blur) {
            const hx = @ceil(sigmas[0] * 3.0) + 2.0;
            const hy = @ceil(sigmas[1] * 3.0) + 2.0;
            const hx_i: i32 = @intFromFloat(hx);
            const hy_i: i32 = @intFromFloat(hy);
            const padded_clamp = [4]i32{
                cur.scissor[0] - hx_i,
                cur.scissor[1] - hy_i,
                cur.scissor[2] + 2 * hx_i,
                cur.scissor[3] + 2 * hy_i,
            };
            if (local_bounds.isValid()) {
                const mapped = cur.ctm.mapRect(local_bounds.expand(2.0));
                const exp_r = geom.Rect{
                    .x = mapped.x - hx,
                    .y = mapped.y - hy,
                    .w = mapped.w + 2.0 * hx,
                    .h = mapped.h + 2.0 * hy,
                };
                layer_px = rectToScissor(exp_r, padded_clamp);
                iso_px = rectToScissor(exp_r, cur.scissor);
            } else {
                layer_px = padded_clamp;
            }
        } else if (local_bounds.isValid()) {
            const mapped = cur.ctm.mapRect(local_bounds.expand(2.0));
            layer_px = rectToScissor(mapped, cur.scissor);
            iso_px = layer_px;
        }

        if (layer_px[2] <= 0 or layer_px[3] <= 0 or (active_clips and (iso_px[2] <= 0 or iso_px[3] <= 0))) {
            var culled = cur;
            culled.has_layer = false;
            culled.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            try self.states.append(self.gpa, culled);
            return;
        }

        var eff_l_blend = l_blend;
        if (active_clips and (l_blend == .source or l_blend == .src_in)) {
            const prev_target = self.active_target_bounds;
            try self.cmds.append(self.gpa, .{
                .kind = @backingInt(CmdKind.push_layer),
                .rect_px = iso_px,
            });
            self.layer_depth += 1;
            self.active_target_bounds = iso_px;
            try self.emitSolidScreenRect(iso_px, .{ 0, 0, 0, 1 }, .src_over);
            try self.applyClipSliceComplementDstOut(iso_px, cur.clip_path_base, cur.clip_path_count);
            if (self.layer_depth > 0) self.layer_depth -= 1;
            self.active_target_bounds = prev_target;
            try self.emitPopLayerCmd(
                iso_px,
                cur.scissor,
                cur.clip_idx,
                1.0,
                if (l_blend == .src_in) .src_in_p1 else .dst_out,
                null,
                .{ 0, 0 },
            );
            if (l_blend == .source) eff_l_blend = .plus;
        }

        const use_clip_isolate = active_clips and l_blend != .clear and
            can_two_layers and (has_blur or opts.color_filter != null or l_blend == .dst_in or l_blend == .src_in);

        if (active_clips and l_blend == .clear) {
            layer_px = iso_px;
        }

        if (use_clip_isolate) {
            try self.cmds.append(self.gpa, .{
                .kind = @backingInt(CmdKind.push_layer),
                .rect_px = iso_px,
            });
            self.layer_depth += 1;
            if (l_blend == .dst_in or l_blend == .src_in) {
                self.active_target_bounds = iso_px;
                try self.emitSolidScreenRect(iso_px, .{ 0, 0, 0, 1 }, .src_over);
            }
        }

        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.push_layer),
            .rect_px = layer_px,
        });
        self.layer_depth += 1;
        self.active_target_bounds = layer_px;

        try self.states.append(self.gpa, .{
            .ctm = cur.ctm,
            .scissor = layer_px,
            .clip_idx = -1,
            .opacity = 1.0,
            .clip_path_base = cur.clip_path_count,
            .clip_path_count = cur.clip_path_count,
            .has_layer = true,
            .layer_rect_px = layer_px,
            .layer_clip_isolate_rect = if (use_clip_isolate) iso_px else null,
            .layer_alpha = alpha * cur.opacity,
            .layer_blend = eff_l_blend,
            .layer_color_filter = opts.color_filter,
            .layer_sigma_px = sigmas,
            .layer_clip_base = cur.clip_path_base,
            .layer_clip_end = cur.clip_path_count,
            .parent_scissor = cur.scissor,
            .parent_clip_idx = cur.clip_idx,
        });
    }

    fn popState(self: *FrameCompiler) !void {
        if (self.states.items.len <= 1) return;
        const top_clips = self.states.items[self.states.items.len - 1].clip_path_count;
        const parent_clips = self.states.items[self.states.items.len - 2].clip_path_count;
        if (top_clips != parent_clips or self.states.items[self.states.items.len - 1].has_layer) {
            try self.flushOpenClipLayer();
        }

        const popped = self.states.pop().?;
        defer if (self.clip_path_stack.items.len > parent_clips) {
            self.clip_path_stack.items.len = parent_clips;
        };
        if (!popped.has_layer) return;

        var restored_bounds = if (self.open_clip_layer) |ocl| ocl.rect_px else self.states.items[0].scissor;
        if (self.open_clip_layer == null) {
            var si = self.states.items.len;
            while (si > 0) {
                si -= 1;
                if (self.states.items[si].has_layer) {
                    restored_bounds = self.states.items[si].layer_rect_px;
                    break;
                }
            }
        }

        const has_layer_clips = popped.layer_clip_end > popped.layer_clip_base;

        if (popped.layer_clip_isolate_rect) |iso_px| {
            if (self.layer_depth > 0) self.layer_depth -= 1;
            self.active_target_bounds = iso_px;
            const inner_pop_blend: BlendKind = switch (popped.layer_blend) {
                .dst_in => .dst_out,
                .src_in => .src_in_p2,
                else => .src_over,
            };
            const outer_pop_blend: BlendKind = switch (popped.layer_blend) {
                .dst_in => .dst_out,
                .src_in => .src_in_p2,
                else => popped.layer_blend,
            };
            try self.emitPopLayerCmd(
                popped.layer_rect_px,
                iso_px,
                -1,
                popped.layer_alpha,
                inner_pop_blend,
                popped.layer_color_filter,
                popped.layer_sigma_px,
            );
            if (has_layer_clips) {
                try self.applyClipSliceComplementDstOut(iso_px, popped.layer_clip_base, popped.layer_clip_end);
            }
            if (self.layer_depth > 0) self.layer_depth -= 1;
            self.active_target_bounds = restored_bounds;
            try self.emitPopLayerCmd(
                iso_px,
                popped.parent_scissor,
                popped.parent_clip_idx,
                1.0,
                outer_pop_blend,
                null,
                .{ 0, 0 },
            );
            return;
        }

        if (has_layer_clips and popped.layer_blend == .clear) {
            try self.emitSolidScreenRect(popped.layer_rect_px, .{ 0, 0, 0, 1 }, .source);
            try self.applyClipSliceComplementDstOut(popped.layer_rect_px, popped.layer_clip_base, popped.layer_clip_end);
            if (self.layer_depth > 0) self.layer_depth -= 1;
            self.active_target_bounds = restored_bounds;
            try self.emitPopLayerCmd(
                popped.layer_rect_px,
                popped.parent_scissor,
                popped.parent_clip_idx,
                1.0,
                .dst_out,
                null,
                .{ 0, 0 },
            );
            return;
        }

        if (has_layer_clips and popped.layer_sigma_px[0] <= 0.05 and popped.layer_sigma_px[1] <= 0.05) {
            try self.applyClipSliceComplementDstOut(popped.layer_rect_px, popped.layer_clip_base, popped.layer_clip_end);
        }

        if (self.layer_depth > 0) self.layer_depth -= 1;
        self.active_target_bounds = restored_bounds;

        try self.emitPopLayerCmd(
            popped.layer_rect_px,
            popped.parent_scissor,
            popped.parent_clip_idx,
            popped.layer_alpha,
            popped.layer_blend,
            popped.layer_color_filter,
            popped.layer_sigma_px,
        );
    }

    fn applyClipRRect(self: *FrameCompiler, rr: geom.RRect) !void {
        const cur = self.curState();
        if (!rr.rect.isValid()) {
            cur.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            return;
        }
        const mapped = cur.ctm.mapRect(rr.rect).expand(1.0);
        cur.scissor = intersectScissor(cur.scissor, rectToScissor(mapped, cur.scissor));
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) return;

        const inv = invertMat2D(cur.ctm) orelse {
            cur.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            return;
        };
        const new_idx: i32 = @intCast(self.clips.items.len);
        try self.clips.append(self.gpa, .{
            .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
            .radii = .{
                @max(0.0, rr.radii.top_left),
                @max(0.0, rr.radii.top_right),
                @max(0.0, rr.radii.bottom_right),
                @max(0.0, rr.radii.bottom_left),
            },
            .inv_mat = inv.inv_mat,
            .inv_trans = inv.inv_trans,
            .px_scale = localPxScale(cur.ctm),
            .parent_idx = cur.clip_idx,
        });
        cur.clip_idx = new_idx;
    }

    fn applyClipPath(self: *FrameCompiler, path: canvas.Path) !void {
        try self.flushOpenClipLayer();
        const cur = self.curState();
        const pi = path.inner orelse {
            cur.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            return;
        };
        const b = pi.bounds;
        if (!b.isValid() or pi.ops.len < 2) {
            cur.scissor = .{ cur.scissor[0], cur.scissor[1], 0, 0 };
            return;
        }
        const mapped = cur.ctm.mapRect(b).expand(2.0);
        cur.scissor = intersectScissor(cur.scissor, rectToScissor(mapped, cur.scissor));
        if (self.clip_path_stack.items.len > cur.clip_path_count) {
            self.clip_path_stack.items.len = cur.clip_path_count;
        }
        try self.clip_path_stack.append(self.gpa, .{ .path = path, .ctm = cur.ctm });
        cur.clip_path_count = @intCast(self.clip_path_stack.items.len);
    }

    fn replayDisplayList(
        self: *FrameCompiler,
        dl: canvas.DisplayList,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
        glyph_atlas: *nfont.GlyphAtlas,
        grad_atlas: *GradientAtlas,
        hooks: BackendHooks,
        depth: u32,
    ) std.mem.Allocator.Error!void {
        if (depth >= MAX_DL_RECURSION) return;
        const inner = dl.inner orelse return;
        const cur_st = self.curState().*;
        if (cur_st.scissor[2] <= 0 or cur_st.scissor[3] <= 0) return;
        // Subtree scissor early-out: skip entire off-tile DisplayList subtrees in O(1).
        // Expands by a 64px logical safety margin so soft shadows/strokes straddling the edge stay intact.
        if (inner.cull_bounds.isValid()) {
            const screen_bb = cur_st.ctm.mapRect(inner.cull_bounds.expand(64.0));
            const hit = intersectScissor(cur_st.scissor, rectToScissor(screen_bb, cur_st.scissor));
            if (hit[2] <= 0 or hit[3] <= 0) return;
        }
        // Isolate top-level DL state mutations (clipPath, blendMode, filters, CTM) from sibling DLs.
        var dl_frame = cur_st;
        const dl_base_ctm = dl_frame.ctm;
        dl_frame.has_layer = false;
        try self.states.append(self.gpa, dl_frame);
        const save_floor = self.states.items.len;

        for (inner.ops) |op| {
            switch (op) {
                .save => {
                    var next = self.curState().*;
                    next.has_layer = false;
                    try self.states.append(self.gpa, next);
                },
                .save_layer => |sl| {
                    const cf: ?geom.ColorFilter = if (sl.color_filter_idx) |idx| inner.aux.color_filters[idx] else null;
                    try self.pushSaveLayerState(sl.bounds, .{
                        .opacity = sl.opacity,
                        .blend_mode = sl.blend_mode,
                        .color_filter = cf,
                        .image_filter = sl.image_filter,
                    });
                },
                .restore => {
                    if (self.states.items.len > save_floor) {
                        try self.popState();
                    }
                },
                .translate => |pt| {
                    self.curState().ctm = self.curState().ctm.translate(pt.x, pt.y);
                },
                .scale => |sc| {
                    self.curState().ctm = self.curState().ctm.scale(sc.x, sc.y);
                },
                .rotate_deg => |deg| {
                    self.curState().ctm = self.curState().ctm.rotateDeg(deg);
                },
                .concat => |m| {
                    self.curState().ctm = self.curState().ctm.concat(m);
                },
                .set_transform => |m| {
                    self.curState().ctm = dl_base_ctm.concat(m);
                },
                .clip_rect => |cr| {
                    try self.applyClipRRect(.{ .rect = cr });
                },
                .clip_rrect => |rr| {
                    try self.applyClipRRect(rr);
                },
                .clip_path => |cp| {
                    try self.applyClipPath(cp.path);
                },
                .set_blend_mode => |bm| {
                    self.curState().blend_mode = bm;
                },
                .set_color_filter => |cf_idx| {
                    self.curState().color_filter = if (cf_idx) |idx| inner.aux.color_filters[idx] else null;
                },
                .set_image_filter => |imf| {
                    self.curState().image_filter = imf;
                },
                .draw_paint => |col| {
                    try self.emitDrawPaint(col);
                },
                .fill_rect => |fr| {
                    try self.emitRRectFill(.{ .rect = fr.rect }, fr.color, null);
                },
                .fill_rrect => |frr| {
                    try self.emitRRectFill(frr.rrect, frr.color, null);
                },
                .fill_rrect_diff => |diff_idx| {
                    const frd = inner.aux.rrect_diffs[diff_idx];
                    try self.emitFillRoundedRectDifference(frd.outer, frd.inner, frd.color);
                },
                .clear_rrect => |rr| {
                    try self.emitRRectFill(rr, geom.Color.rgba(0, 0, 0, 1), .dst_out);
                },
                .stroke_rrect => |srr| {
                    try self.emitRRectStroke(srr.rrect, srr.color, srr.width);
                },
                .fill_linear_gradient => |lg| {
                    const end_idx = @min(@as(usize, lg.stops_off) + @as(usize, lg.stops_len), inner.grad_stops.len);
                    if (end_idx > lg.stops_off + 1) {
                        try self.emitLinearGradient(lg.rrect, lg.start, lg.end, inner.grad_stops[lg.stops_off..end_idx], grad_atlas);
                    }
                },
                .fill_radial_gradient => |rg_idx| {
                    const rg = inner.aux.radial_grads[rg_idx];
                    const end_idx = @min(@as(usize, rg.stops_off) + @as(usize, rg.stops_len), inner.grad_stops.len);
                    if (end_idx > rg.stops_off + 1) {
                        try self.emitRadialGradient(rg, inner.grad_stops[rg.stops_off..end_idx], grad_atlas);
                    }
                },
                .fill_sweep_gradient => |sg| {
                    const end_idx = @min(@as(usize, sg.stops_off) + @as(usize, sg.stops_len), inner.grad_stops.len);
                    if (end_idx > sg.stops_off + 1) {
                        try self.emitSweepGradient(sg.rrect, sg.center, sg.start_deg, sg.end_deg, inner.grad_stops[sg.stops_off..end_idx], grad_atlas);
                    }
                },
                .box_shadow => |bs_idx| {
                    try self.emitBoxShadow(inner.aux.box_shadows[bs_idx]);
                },
                .backdrop_filter => |bf_idx| {
                    try self.emitBackdropFilter(inner.aux.backdrop_filters[bf_idx]);
                },
                .draw_line => |ln| {
                    try self.emitLine(ln.p0, ln.p1, ln.color, ln.width);
                },
                .fill_path => |fp| {
                    try self.emitFillPath(fp.path, fp.color);
                },
                .fill_path_gradient => |fg_idx| {
                    const fg = inner.aux.fill_path_grads[fg_idx];
                    const end_idx = @min(@as(usize, fg.stops_off) + @as(usize, fg.stops_len), inner.grad_stops.len);
                    if (end_idx > fg.stops_off + 1) {
                        try self.emitFillPathGradient(fg.path, fg.grad, inner.grad_stops[fg.stops_off..end_idx], grad_atlas);
                    }
                },
                .stroke_path => |sp_idx| {
                    const sp = inner.aux.stroke_paths[sp_idx];
                    const dash_end = @min(@as(usize, sp.dash_off) + @as(usize, sp.dash_len), inner.dash_intervals.len);
                    const dash_slice: []const f32 = if (sp.dash_len >= 2 and dash_end >= @as(usize, sp.dash_off) + 2)
                        inner.dash_intervals[sp.dash_off..dash_end]
                    else
                        &.{};
                    try self.emitStrokePath(
                        sp.path,
                        sp.color,
                        sp.width,
                        sp.cap,
                        sp.join,
                        sp.miter_limit,
                        dash_slice,
                        sp.dash_offset,
                    );
                },
                .stroke_path_gradient => |sg_idx| {
                    const sg = inner.aux.stroke_path_grads[sg_idx];
                    const end_idx = @min(@as(usize, sg.stops_off) + @as(usize, sg.stops_len), inner.grad_stops.len);
                    if (end_idx > sg.stops_off + 1) {
                        const dash_end = @min(@as(usize, sg.dash_off) + @as(usize, sg.dash_len), inner.dash_intervals.len);
                        const dash_slice: []const f32 = if (sg.dash_len >= 2 and dash_end >= @as(usize, sg.dash_off) + 2)
                            inner.dash_intervals[sg.dash_off..dash_end]
                        else
                            &.{};
                        try self.emitStrokePathGradient(
                            sg.path,
                            sg.grad,
                            inner.grad_stops[sg.stops_off..end_idx],
                            sg.width,
                            sg.cap,
                            sg.join,
                            sg.miter_limit,
                            dash_slice,
                            sg.dash_offset,
                            grad_atlas,
                        );
                    }
                },
                .draw_texture => |dt| {
                    try self.emitDrawTexture(dt.tex, dt.src, dt.dst, dt.tex.w, dt.tex.h, dt.sampling, hooks);
                },
                .draw_paragraph => |dp| {
                    try self.emitDrawParagraph(
                        dp.para,
                        dp.origin,
                        dl.paintSpansSlice(dp.span_start, dp.span_len),
                        glyph_atlas,
                    );
                },
                .draw_external_texture => |ec_idx| {
                    const ec = inner.aux.external_textures[ec_idx];
                    if (ext_reg) |reg| {
                        if (reg.acquireForPresent(ec.stream, window_id, frame_seq)) |acq| {
                            try self.emitInlineExternalFrame(acq.frame, ec, null, hooks);
                        }
                    }
                },
                .draw_vertices => |dv_idx| {
                    const dv = inner.aux.draw_vertices[dv_idx];
                    const verts = inner.aux.mesh_vertices[dv.verts_off..][0..dv.verts_len];
                    const idxs: ?[]const u16 = if (dv.indices_len > 0)
                        inner.aux.mesh_indices[dv.indices_off..][0..dv.indices_len]
                    else
                        null;
                    try self.emitDrawVertices(dv, verts, idxs, hooks);
                },
                .draw_display_list => |dd| {
                    if (!dd.child.valid() or dd.opacity <= 0.001) continue;
                    const clamped_op = std.math.clamp(dd.opacity, 0.0, 1.0);
                    const pre = self.curState().*;
                    const has_effect = pre.blend_mode != .source_over or pre.color_filter != null or pre.image_filter != null;

                    var translated = pre;
                    translated.has_layer = false;
                    translated.ctm = translated.ctm.translate(dd.offset.x, dd.offset.y);
                    try self.states.append(self.gpa, translated);

                    if (has_effect) {
                        try self.pushSaveLayerState(dd.bounds, .{
                            .opacity = clamped_op,
                            .blend_mode = pre.blend_mode,
                            .color_filter = pre.color_filter,
                            .image_filter = pre.image_filter,
                        });
                        try self.replayDisplayList(dd.child, window_id, frame_seq, ext_reg, glyph_atlas, grad_atlas, hooks, depth + 1);
                        try self.popState();
                    } else if (clamped_op < 0.999 and dd.child.opCount() > 1 and dd.bounds.isValid()) {
                        try self.pushOpacityState(dd.bounds, clamped_op);
                        try self.replayDisplayList(dd.child, window_id, frame_seq, ext_reg, glyph_atlas, grad_atlas, hooks, depth + 1);
                        try self.popState();
                    } else {
                        self.curState().opacity *= clamped_op;
                        try self.replayDisplayList(dd.child, window_id, frame_seq, ext_reg, glyph_atlas, grad_atlas, hooks, depth + 1);
                    }
                    try self.popState();
                },
            }
        }

        while (self.states.items.len >= save_floor) {
            try self.popState();
        }
    }

    fn appendBatchVerts(
        self: *FrameCompiler,
        blend: BlendKind,
        tex_kind: TexKind,
        gpu_tex: ?*anyopaque,
        transient_idx: i32,
        sampling: geom.Sampling,
        scissor: [4]i32,
        first_v: u32,
        v_count: u32,
    ) !void {
        if (v_count == 0 or scissor[2] <= 0 or scissor[3] <= 0) return;
        const b_val = @backingInt(blend);
        const t_val = @backingInt(tex_kind);
        const s_val: i32 = if (sampling == .nearest) 1 else 0;
        const can_merge = blend != .source and blend != .multiply and blend != .src_in;

        if (can_merge and self.cmds.items.len > 0) {
            const last = &self.cmds.items[self.cmds.items.len - 1];
            if (last.kind == @backingInt(CmdKind.draw_batch) and
                last.blend == b_val and
                last.tex_kind == t_val and
                last.sampling_nearest == s_val and
                last.gpu_tex == gpu_tex and
                last.transient_idx == transient_idx and
                std.mem.eql(i32, &last.scissor, &scissor) and
                last.first_vertex + last.vertex_count == first_v)
            {
                last.vertex_count += v_count;
                return;
            }
        }

        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.draw_batch),
            .blend = b_val,
            .tex_kind = t_val,
            .sampling_nearest = s_val,
            .first_vertex = first_v,
            .vertex_count = v_count,
            .transient_idx = transient_idx,
            .gpu_tex = gpu_tex,
            .scissor = scissor,
        });
    }

    fn emitQuadScreenVerts(
        self: *FrameCompiler,
        p0: geom.Point,
        p1: geom.Point,
        p2: geom.Point,
        p3: geom.Point,
        uv0: [2]f32,
        uv1: [2]f32,
        uv2: [2]f32,
        uv3: [2]f32,
        col: [4]f32,
        prim_idx: u32,
    ) !void {
        try self.verts.appendSlice(self.gpa, &.{
            .{ .pos = .{ p0.x, p0.y }, .uv = uv0, .color = col, .prim_idx = prim_idx },
            .{ .pos = .{ p1.x, p1.y }, .uv = uv1, .color = col, .prim_idx = prim_idx },
            .{ .pos = .{ p2.x, p2.y }, .uv = uv2, .color = col, .prim_idx = prim_idx },
            .{ .pos = .{ p0.x, p0.y }, .uv = uv0, .color = col, .prim_idx = prim_idx },
            .{ .pos = .{ p2.x, p2.y }, .uv = uv2, .color = col, .prim_idx = prim_idx },
            .{ .pos = .{ p3.x, p3.y }, .uv = uv3, .color = col, .prim_idx = prim_idx },
        });
    }

    fn emitLocalQuadBatch(
        self: *FrameCompiler,
        quad_local: geom.Rect,
        prim: GpuPrim,
        blend: BlendKind,
        tex_kind: TexKind,
        gpu_tex: ?*anyopaque,
        transient_idx: i32,
        sampling: geom.Sampling,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !quad_local.isValid()) return;
        const screen_bb = cur.ctm.mapRect(quad_local);
        const hit = intersectScissor(cur.scissor, rectToScissor(screen_bb, cur.scissor));
        if (hit[2] <= 0 or hit[3] <= 0) return;

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, prim);

        const x0 = quad_local.x;
        const y0 = quad_local.y;
        const x1 = quad_local.x + quad_local.w;
        const y1 = quad_local.y + quad_local.h;

        const p0 = cur.ctm.mapPoint(x0, y0);
        const p1 = cur.ctm.mapPoint(x1, y0);
        const p2 = cur.ctm.mapPoint(x1, y1);
        const p3 = cur.ctm.mapPoint(x0, y1);

        const first_v: u32 = @intCast(self.verts.items.len);
        try self.emitQuadScreenVerts(
            p0,
            p1,
            p2,
            p3,
            .{ x0, y0 },
            .{ x1, y0 },
            .{ x1, y1 },
            .{ x0, y1 },
            prim.color0,
            prim_idx,
        );
        try self.appendBatchVerts(blend, tex_kind, gpu_tex, transient_idx, sampling, cur.scissor, first_v, 6);
    }

    fn emitDrawPaint(self: *FrameCompiler, color: geom.Color) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        var scope = try self.beginDrawPasses(null, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const prim_idx: u32 = @intCast(self.prims.items.len);
            try self.prims.append(self.gpa, .{
                .kind = @backingInt(PrimKind.solid_tri),
                .clip_idx = st.clip_idx,
                .px_scale = 1.0,
                .flags = 0,
                .color0 = pm,
            });

            const x0: f32 = @floatFromInt(st.scissor[0]);
            const y0: f32 = @floatFromInt(st.scissor[1]);
            const x1: f32 = @floatFromInt(st.scissor[0] + st.scissor[2]);
            const y1: f32 = @floatFromInt(st.scissor[1] + st.scissor[3]);

            const first_v: u32 = @intCast(self.verts.items.len);
            try self.emitQuadScreenVerts(
                .{ .x = x0, .y = y0 },
                .{ .x = x1, .y = y0 },
                .{ .x = x1, .y = y1 },
                .{ .x = x0, .y = y1 },
                .{ 0, 0 },
                .{ 0, 0 },
                .{ 0, 0 },
                .{ 0, 0 },
                pm,
                prim_idx,
            );
            try self.appendBatchVerts(pass_blend, .none, null, 0, .linear, st.scissor, first_v, 6);
        }
    }

    fn emitRRectFill(self: *FrameCompiler, rr: geom.RRect, color: geom.Color, override_blend: ?BlendKind) !void {
        const cur = self.curState().*;
        if (!rr.rect.isValid()) return;
        const eff_blend = override_blend orelse BlendKind.fromBlendMode(cur.blend_mode);
        const pm = if (override_blend == .dst_out)
            [4]f32{ 0, 0, 0, 1 }
        else
            resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const pxs = localPxScale(cur.ctm);
        const quad = rr.rect.expand(1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, override_blend);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.rrect_fill),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                    .radii = .{
                        @max(0.0, rr.radii.top_left),
                        @max(0.0, rr.radii.top_right),
                        @max(0.0, rr.radii.bottom_right),
                        @max(0.0, rr.radii.bottom_left),
                    },
                    .color0 = pm,
                },
                pass_blend,
                .none,
                null,
                0,
                .linear,
            );
        }
    }

    fn emitRRectStroke(self: *FrameCompiler, rr: geom.RRect, color: geom.Color, width: f32) !void {
        const cur = self.curState().*;
        if (!rr.rect.isValid() or width <= 0.01) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const pxs = localPxScale(cur.ctm);
        const quad = rr.rect.expand(width * 0.5 + 1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.rrect_stroke),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                    .radii = .{
                        @max(0.0, rr.radii.top_left),
                        @max(0.0, rr.radii.top_right),
                        @max(0.0, rr.radii.bottom_right),
                        @max(0.0, rr.radii.bottom_left),
                    },
                    .color0 = pm,
                    .p0 = .{ width, 0, 0, 0 },
                },
                pass_blend,
                .none,
                null,
                0,
                .linear,
            );
        }
    }

    fn rescaleGradPrimsOnGrow(self: *FrameCompiler, old_h: u32, new_h: u32) void {
        if (old_h == 0 or new_h == 0 or old_h == new_h) return;
        const ratio = @as(f32, @floatFromInt(old_h)) / @as(f32, @floatFromInt(new_h));
        for (self.prims.items) |*p| {
            if (p.kind == @backingInt(PrimKind.linear_grad) or
                p.kind == @backingInt(PrimKind.radial_grad) or
                p.kind == @backingInt(PrimKind.sweep_grad))
            {
                p.p1[1] *= ratio;
            }
        }
    }

    fn emitLinearGradient(
        self: *FrameCompiler,
        rr: geom.RRect,
        start: geom.Point,
        end: geom.Point,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
    ) !void {
        const cur = self.curState().*;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (!rr.rect.isValid()) return;
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;
        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRampForPipeline(stops, self.color_pipeline, cur.color_filter, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const pxs = localPxScale(cur.ctm);
        const quad = rr.rect.expand(1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.linear_grad),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                    .radii = .{
                        @max(0.0, rr.radii.top_left),
                        @max(0.0, rr.radii.top_right),
                        @max(0.0, rr.radii.bottom_right),
                        @max(0.0, rr.radii.bottom_left),
                    },
                    .p0 = .{ start.x, start.y, end.x, end.y },
                    .p1 = .{ cur.opacity, v_coord, 0, 0 },
                },
                pass_blend,
                .grad_atlas,
                null,
                0,
                .linear,
            );
        }
    }

    fn emitRadialGradient(
        self: *FrameCompiler,
        rg: canvas.RecordedRadialGrad,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
    ) !void {
        const cur = self.curState().*;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const rr = rg.rrect;
        if (!rr.rect.isValid() or (!rg.is_conical and rg.radius <= 0)) return;
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;
        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRampForPipeline(stops, self.color_pipeline, cur.color_filter, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const ry = if (rg.radius_y > 0.0) rg.radius_y else rg.radius;
        const pxs = localPxScale(cur.ctm);
        const quad = rr.rect.expand(1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.radial_grad),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                    .radii = .{
                        @max(0.0, rr.radii.top_left),
                        @max(0.0, rr.radii.top_right),
                        @max(0.0, rr.radii.bottom_right),
                        @max(0.0, rr.radii.bottom_left),
                    },
                    .p0 = .{ rg.center.x, rg.center.y, rg.radius, ry },
                    .p1 = .{ cur.opacity, v_coord, 0, 0 },
                    .aux_rect = .{
                        rg.start_center.x,
                        rg.start_center.y,
                        rg.start_radius,
                        if (rg.is_conical) @as(f32, 1.0) else @as(f32, 0.0),
                    },
                },
                pass_blend,
                .grad_atlas,
                null,
                0,
                .linear,
            );
        }
    }

    fn emitSweepGradient(
        self: *FrameCompiler,
        rr: geom.RRect,
        center: geom.Point,
        start_deg: f32,
        end_deg: f32,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
    ) !void {
        const cur = self.curState().*;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const span_deg = end_deg - start_deg;
        if (!rr.rect.isValid() or @abs(span_deg) <= 1e-4) return;
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;
        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRampForPipeline(stops, self.color_pipeline, cur.color_filter, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const t_bias = start_deg / 360.0;
        const t_scale = 360.0 / span_deg;
        const pxs = localPxScale(cur.ctm);
        const quad = rr.rect.expand(1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.sweep_grad),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                    .radii = .{
                        @max(0.0, rr.radii.top_left),
                        @max(0.0, rr.radii.top_right),
                        @max(0.0, rr.radii.bottom_right),
                        @max(0.0, rr.radii.bottom_left),
                    },
                    .p0 = .{ center.x, center.y, t_bias, t_scale },
                    .p1 = .{ cur.opacity, v_coord, 0, 0 },
                },
                pass_blend,
                .grad_atlas,
                null,
                0,
                .linear,
            );
        }
    }

    fn emitBoxShadow(self: *FrameCompiler, s: canvas.BoxShadow) !void {
        const cur = self.curState().*;
        if (!s.rect.isValid() or s.color.a <= 0.001) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(s.color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const pxs = localPxScale(cur.ctm);
        const sigma = @max(0.0, s.blur_radius) * 0.5;

        if (!s.inset) {
            const sw = s.rect.w + 2.0 * s.spread;
            const sh = s.rect.h + 2.0 * s.spread;
            if (sw <= 0 or sh <= 0) return;
            const shadow_rect = geom.Rect{
                .x = s.rect.x + s.offset.x - s.spread,
                .y = s.rect.y + s.offset.y - s.spread,
                .w = sw,
                .h = sh,
            };
            const sr_radii = inflateRadii(s.radii, s.spread);
            const quad = shadow_rect.expand(sigma * 3.0 + 2.0 * pxs);
            var scope = try self.beginDrawPasses(quad, null);
            while (try self.nextDrawPass(&scope)) |pass_blend| {
                const st = self.curState().*;
                try self.emitLocalQuadBatch(
                    quad,
                    .{
                        .kind = @backingInt(PrimKind.box_shadow),
                        .clip_idx = st.clip_idx,
                        .px_scale = pxs,
                        .flags = 0,
                        .rect = .{ shadow_rect.x, shadow_rect.y, shadow_rect.w, shadow_rect.h },
                        .radii = .{ sr_radii.top_left, sr_radii.top_right, sr_radii.bottom_right, sr_radii.bottom_left },
                        .color0 = pm,
                        .p0 = .{ sigma, 0, 0, 0 },
                        .aux_rect = .{ s.rect.x, s.rect.y, s.rect.w, s.rect.h },
                        .aux_radii = .{
                            @max(0.0, s.radii.top_left),
                            @max(0.0, s.radii.top_right),
                            @max(0.0, s.radii.bottom_right),
                            @max(0.0, s.radii.bottom_left),
                        },
                    },
                    pass_blend,
                    .none,
                    null,
                    0,
                    .linear,
                );
            }
        } else {
            const iw = s.rect.w - 2.0 * s.spread;
            const ih = s.rect.h - 2.0 * s.spread;
            if (iw <= 0 or ih <= 0) {
                return self.emitRRectFill(.{ .rect = s.rect, .radii = s.radii }, s.color, null);
            }
            const inner_rect = geom.Rect{
                .x = s.rect.x + s.offset.x + s.spread,
                .y = s.rect.y + s.offset.y + s.spread,
                .w = iw,
                .h = ih,
            };
            const ir_radii = inflateRadii(s.radii, -s.spread);
            const quad = s.rect.expand(1.5 * pxs);
            var scope = try self.beginDrawPasses(quad, null);
            while (try self.nextDrawPass(&scope)) |pass_blend| {
                const st = self.curState().*;
                try self.emitLocalQuadBatch(
                    quad,
                    .{
                        .kind = @backingInt(PrimKind.box_shadow),
                        .clip_idx = st.clip_idx,
                        .px_scale = pxs,
                        .flags = 1,
                        .rect = .{ inner_rect.x, inner_rect.y, inner_rect.w, inner_rect.h },
                        .radii = .{ ir_radii.top_left, ir_radii.top_right, ir_radii.bottom_right, ir_radii.bottom_left },
                        .color0 = pm,
                        .p0 = .{ sigma, 0, 0, 0 },
                        .aux_rect = .{ s.rect.x, s.rect.y, s.rect.w, s.rect.h },
                        .aux_radii = .{
                            @max(0.0, s.radii.top_left),
                            @max(0.0, s.radii.top_right),
                            @max(0.0, s.radii.bottom_right),
                            @max(0.0, s.radii.bottom_left),
                        },
                    },
                    pass_blend,
                    .none,
                    null,
                    0,
                    .linear,
                );
            }
        }
    }

    fn emitBackdropFilter(self: *FrameCompiler, bf: geom.BackdropFilter) !void {
        try self.flushOpenClipLayer();
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !bf.rect.isValid()) return;
        const op = std.math.clamp(bf.opacity * cur.opacity, 0.0, 1.0);
        if (op <= 0.001) return;
        const raw_sigma = if (std.math.isNan(bf.blur_sigma)) @as(f32, 0.0) else bf.blur_sigma;
        const has_cf = bf.color_filter != null;
        if (raw_sigma <= 0.01 and bf.tint.a <= 0.001 and !has_cf) return;

        if (raw_sigma <= 0.01 and !has_cf) {
            return self.emitRRectFill(
                .{ .rect = bf.rect, .radii = bf.radii },
                .{ .r = bf.tint.r, .g = bf.tint.g, .b = bf.tint.b, .a = bf.tint.a * bf.opacity },
                .src_over,
            );
        }

        const raw_scale = cur.ctm.maxAxisScale();
        const scale = if (std.math.isFinite(raw_scale) and raw_scale > 0) raw_scale else 1.0;
        const sigma_px = if (raw_sigma <= 0.01)
            @as(f32, 0.0)
        else
            std.math.clamp(std.math.clamp(raw_sigma, 0.0, 16.0) * @min(scale, 4.0), 0.0, 16.0);
        const halo_px = if (sigma_px > 0.01) @ceil(sigma_px * 3.0) + 2.0 else 0.0;

        const screen_dst = cur.ctm.mapRect(bf.rect);
        const vis = intersectScissor(cur.scissor, rectToScissor(screen_dst.expand(2.0), cur.scissor));
        if (vis[2] <= 0 or vis[3] <= 0) return;

        const expanded_sample = geom.Rect{
            .x = @as(f32, @floatFromInt(vis[0])) - halo_px,
            .y = @as(f32, @floatFromInt(vis[1])) - halo_px,
            .w = @as(f32, @floatFromInt(vis[2])) + 2.0 * halo_px,
            .h = @as(f32, @floatFromInt(vis[3])) + 2.0 * halo_px,
        };
        const sample_px = rectToScissor(expanded_sample, self.active_target_bounds);
        if (sample_px[2] <= 0 or sample_px[3] <= 0) return;

        const pxs = localPxScale(cur.ctm);
        const q = bf.rect.expand(1.5 * pxs);
        const x0 = q.x;
        const y0 = q.y;
        const x1 = q.x + q.w;
        const y1 = q.y + q.h;

        const p0 = cur.ctm.mapPoint(x0, y0);
        const p1 = cur.ctm.mapPoint(x1, y0);
        const p2 = cur.ctm.mapPoint(x1, y1);
        const p3 = cur.ctm.mapPoint(x0, y1);

        var draw_clip_idx = cur.clip_idx;
        var draw_flags: i32 = 2;
        var uv0 = [2]f32{ x0, y0 };
        var uv1 = [2]f32{ x1, y0 };
        var uv2 = [2]f32{ x1, y1 };
        var uv3 = [2]f32{ x0, y1 };
        var blur_prim = GpuPrim{
            .kind = @backingInt(PrimKind.tex_rgba),
            .clip_idx = cur.clip_idx,
            .px_scale = pxs,
            .flags = 2, // screen-space rounded-clipped blurred backdrop
            .rect = .{ bf.rect.x, bf.rect.y, bf.rect.w, bf.rect.h },
            .radii = .{
                @max(0.0, bf.radii.top_left),
                @max(0.0, bf.radii.top_right),
                @max(0.0, bf.radii.bottom_right),
                @max(0.0, bf.radii.bottom_left),
            },
            .color0 = .{ 1, 1, 1, op },
            .p0 = .{
                @floatFromInt(sample_px[0]),
                @floatFromInt(sample_px[1]),
                1.0 / @as(f32, @floatFromInt(sample_px[2])),
                1.0 / @as(f32, @floatFromInt(sample_px[3])),
            },
        };

        if (bf.color_filter) |cf| {
            const inv = invertMat2D(cur.ctm) orelse return;
            draw_clip_idx = @intCast(self.clips.items.len);
            try self.clips.append(self.gpa, .{
                .rect = .{ bf.rect.x, bf.rect.y, bf.rect.w, bf.rect.h },
                .radii = .{
                    @max(0.0, bf.radii.top_left),
                    @max(0.0, bf.radii.top_right),
                    @max(0.0, bf.radii.bottom_right),
                    @max(0.0, bf.radii.bottom_left),
                },
                .inv_mat = inv.inv_mat,
                .inv_trans = inv.inv_trans,
                .px_scale = pxs,
                .parent_idx = cur.clip_idx,
            });
            draw_flags = 1;
            blur_prim = .{
                .kind = @backingInt(PrimKind.tex_rgba),
                .clip_idx = draw_clip_idx,
                .px_scale = pxs,
                .flags = draw_flags,
                .color0 = .{ 1, 1, 1, op },
            };
            encodeColorFilterInPrim(&blur_prim, cf, self.color_pipeline);
            const sx_f: f32 = @floatFromInt(sample_px[0]);
            const sy_f: f32 = @floatFromInt(sample_px[1]);
            const inv_sw = 1.0 / @as(f32, @floatFromInt(sample_px[2]));
            const inv_sh = 1.0 / @as(f32, @floatFromInt(sample_px[3]));
            uv0 = .{ (p0.x - sx_f) * inv_sw, (p0.y - sy_f) * inv_sh };
            uv1 = .{ (p1.x - sx_f) * inv_sw, (p1.y - sy_f) * inv_sh };
            uv2 = .{ (p2.x - sx_f) * inv_sw, (p2.y - sy_f) * inv_sh };
            uv3 = .{ (p3.x - sx_f) * inv_sw, (p3.y - sy_f) * inv_sh };
        }

        const blur_prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, blur_prim);

        const first_v: u32 = @intCast(self.verts.items.len);
        const white = [4]f32{ 1, 1, 1, 1 };
        try self.emitQuadScreenVerts(p0, p1, p2, p3, uv0, uv1, uv2, uv3, white, blur_prim_idx);
        var aux_v_count: u32 = 6;

        if (bf.tint.a > 0.001) {
            const tint_pm = premulColorForPipeline(bf.tint, op, self.color_pipeline);
            const tint_prim_idx: u32 = @intCast(self.prims.items.len);
            try self.prims.append(self.gpa, .{
                .kind = @backingInt(PrimKind.rrect_fill),
                .clip_idx = cur.clip_idx,
                .px_scale = pxs,
                .rect = .{ bf.rect.x, bf.rect.y, bf.rect.w, bf.rect.h },
                .radii = .{
                    @max(0.0, bf.radii.top_left),
                    @max(0.0, bf.radii.top_right),
                    @max(0.0, bf.radii.bottom_right),
                    @max(0.0, bf.radii.bottom_left),
                },
                .color0 = tint_pm,
            });
            try self.emitQuadScreenVerts(
                p0,
                p1,
                p2,
                p3,
                .{ x0, y0 },
                .{ x1, y0 },
                .{ x1, y1 },
                .{ x0, y1 },
                tint_pm,
                tint_prim_idx,
            );
            aux_v_count = 12;
        }

        try self.cmds.append(self.gpa, .{
            .kind = @backingInt(CmdKind.backdrop_blur),
            .scissor = if (has_cf) vis else cur.scissor,
            .rect_px = sample_px,
            .clip_idx = draw_clip_idx,
            .params = .{ op, sigma_px, 0, 0 },
            .aux_prim_first_vert = first_v,
            .aux_prim_vert_count = aux_v_count,
        });
    }

    fn emitLine(self: *FrameCompiler, p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32) !void {
        const cur = self.curState().*;
        if (width <= 0.01) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const pxs = localPxScale(cur.ctm);
        const hw = width * 0.5;
        const pad = hw + 1.5 * pxs;
        const min_x = @min(p0.x, p1.x) - pad;
        const min_y = @min(p0.y, p1.y) - pad;
        const max_x = @max(p0.x, p1.x) + pad;
        const max_y = @max(p0.y, p1.y) + pad;
        const quad = geom.Rect{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };

        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.line_capsule),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .color0 = pm,
                    .p0 = .{ p0.x, p0.y, p1.x, p1.y },
                    .p1 = .{ hw, 0, 0, 0 },
                },
                pass_blend,
                .none,
                null,
                0,
                .linear,
            );
        }
    }

    // ---- Adaptive Bézier Flattening + Non-Zero Winding Scanband Tessellator --

    fn flattenQuadScreen(self: *FrameCompiler, p0: geom.Point, ctrl: geom.Point, p2: geom.Point, depth: u8) !void {
        const dx = p0.x - 2.0 * ctrl.x + p2.x;
        const dy = p0.y - 2.0 * ctrl.y + p2.y;
        if (depth >= 8 or (dx * dx + dy * dy) <= 0.25) {
            try self.contour_pts.append(self.gpa, p2);
            return;
        }
        const m01 = geom.Point{ .x = (p0.x + ctrl.x) * 0.5, .y = (p0.y + ctrl.y) * 0.5 };
        const m12 = geom.Point{ .x = (ctrl.x + p2.x) * 0.5, .y = (ctrl.y + p2.y) * 0.5 };
        const mid = geom.Point{ .x = (m01.x + m12.x) * 0.5, .y = (m01.y + m12.y) * 0.5 };
        try self.flattenQuadScreen(p0, m01, mid, depth + 1);
        try self.flattenQuadScreen(mid, m12, p2, depth + 1);
    }

    fn ptLineDistSq(pt: geom.Point, a: geom.Point, b: geom.Point) f32 {
        const vx = b.x - a.x;
        const vy = b.y - a.y;
        const len_sq = vx * vx + vy * vy;
        if (len_sq < 1e-6) {
            const dx = pt.x - a.x;
            const dy = pt.y - a.y;
            return dx * dx + dy * dy;
        }
        const cross = (pt.x - a.x) * vy - (pt.y - a.y) * vx;
        return (cross * cross) / len_sq;
    }

    fn flattenCubicScreen(
        self: *FrameCompiler,
        p0: geom.Point,
        c1: geom.Point,
        c2: geom.Point,
        p3: geom.Point,
        depth: u8,
    ) !void {
        const d1 = ptLineDistSq(c1, p0, p3);
        const d2 = ptLineDistSq(c2, p0, p3);
        if (depth >= 8 or @max(d1, d2) <= 0.12) {
            try self.contour_pts.append(self.gpa, p3);
            return;
        }
        const m01 = geom.Point{ .x = (p0.x + c1.x) * 0.5, .y = (p0.y + c1.y) * 0.5 };
        const m12 = geom.Point{ .x = (c1.x + c2.x) * 0.5, .y = (c1.y + c2.y) * 0.5 };
        const m23 = geom.Point{ .x = (c2.x + p3.x) * 0.5, .y = (c2.y + p3.y) * 0.5 };
        const q0 = geom.Point{ .x = (m01.x + m12.x) * 0.5, .y = (m01.y + m12.y) * 0.5 };
        const q1 = geom.Point{ .x = (m12.x + m23.x) * 0.5, .y = (m12.y + m23.y) * 0.5 };
        const mid = geom.Point{ .x = (q0.x + q1.x) * 0.5, .y = (q0.y + q1.y) * 0.5 };
        try self.flattenCubicScreen(p0, m01, q0, mid, depth + 1);
        try self.flattenCubicScreen(mid, q1, m23, p3, depth + 1);
    }

    fn computeContoursBounds(self: *const FrameCompiler) geom.Rect {
        if (self.contour_pts.items.len == 0) return .{};
        var min_x = std.math.inf(f32);
        var min_y = std.math.inf(f32);
        var max_x = -std.math.inf(f32);
        var max_y = -std.math.inf(f32);
        for (self.contour_pts.items) |p| {
            min_x = @min(min_x, p.x);
            min_y = @min(min_y, p.y);
            max_x = @max(max_x, p.x);
            max_y = @max(max_y, p.y);
        }
        if (max_x <= min_x or max_y <= min_y) return .{};
        return .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };
    }

    fn flattenPathToScreenContours(self: *FrameCompiler, ops: []const canvas.PathOp, ctm: geom.Mat2D) !geom.Rect {
        self.contour_pts.clearRetainingCapacity();
        self.contours.clearRetainingCapacity();

        var cur_start: u32 = 0;
        var has_sub = false;
        var last_pt = geom.Point{};

        for (ops) |op| {
            switch (op) {
                .move_to => |pt| {
                    if (has_sub) {
                        const len: u32 = @as(u32, @intCast(self.contour_pts.items.len)) - cur_start;
                        if (len >= 2) try self.contours.append(self.gpa, .{ .start = cur_start, .len = len, .closed = false });
                    }
                    cur_start = @intCast(self.contour_pts.items.len);
                    const sp = ctm.mapPoint(pt.x, pt.y);
                    try self.contour_pts.append(self.gpa, sp);
                    last_pt = sp;
                    has_sub = true;
                },
                .line_to => |pt| {
                    const sp = ctm.mapPoint(pt.x, pt.y);
                    if (!has_sub) {
                        cur_start = @intCast(self.contour_pts.items.len);
                        has_sub = true;
                    }
                    try self.contour_pts.append(self.gpa, sp);
                    last_pt = sp;
                },
                .quad_to => |q| {
                    const sc = ctm.mapPoint(q.ctrl.x, q.ctrl.y);
                    const se = ctm.mapPoint(q.to.x, q.to.y);
                    if (!has_sub) {
                        cur_start = @intCast(self.contour_pts.items.len);
                        try self.contour_pts.append(self.gpa, last_pt);
                        has_sub = true;
                    }
                    try self.flattenQuadScreen(last_pt, sc, se, 0);
                    last_pt = se;
                },
                .cubic_to => |c| {
                    const sc1 = ctm.mapPoint(c.c1.x, c.c1.y);
                    const sc2 = ctm.mapPoint(c.c2.x, c.c2.y);
                    const se = ctm.mapPoint(c.to.x, c.to.y);
                    if (!has_sub) {
                        cur_start = @intCast(self.contour_pts.items.len);
                        try self.contour_pts.append(self.gpa, last_pt);
                        has_sub = true;
                    }
                    try self.flattenCubicScreen(last_pt, sc1, sc2, se, 0);
                    last_pt = se;
                },
                .close => {
                    if (has_sub) {
                        const len: u32 = @as(u32, @intCast(self.contour_pts.items.len)) - cur_start;
                        if (len >= 2) try self.contours.append(self.gpa, .{ .start = cur_start, .len = len, .closed = true });
                        last_pt = self.contour_pts.items[cur_start];
                        has_sub = false;
                    }
                },
            }
        }
        if (has_sub) {
            const len: u32 = @as(u32, @intCast(self.contour_pts.items.len)) - cur_start;
            if (len >= 2) try self.contours.append(self.gpa, .{ .start = cur_start, .len = len, .closed = false });
        }
        return self.computeContoursBounds();
    }

    fn buildScanbandEdgesAndSlabs(self: *FrameCompiler, bb: geom.Rect, sc_y0: f32, sc_y1: f32) !bool {
        self.path_edges.clearRetainingCapacity();
        for (self.contours.items) |c| {
            if (c.len < 3 and !c.closed) continue;
            const pts = self.contour_pts.items[c.start .. c.start + c.len];
            var i: usize = 0;
            while (i < pts.len) : (i += 1) {
                const a = pts[i];
                const b = pts[(i + 1) % pts.len];
                const dy = b.y - a.y;
                if (@abs(dy) < 1e-4) continue;
                const y0 = @min(a.y, b.y);
                const y1 = @max(a.y, b.y);
                if (y1 < sc_y0 - 1.0 or y0 > sc_y1 + 1.0) continue;
                if (a.y < b.y) {
                    try self.path_edges.append(self.gpa, .{
                        .x0 = a.x,
                        .y0 = a.y,
                        .x1 = b.x,
                        .y1 = b.y,
                        .slope = (b.x - a.x) / dy,
                        .winding = 1,
                    });
                } else {
                    try self.path_edges.append(self.gpa, .{
                        .x0 = b.x,
                        .y0 = b.y,
                        .x1 = a.x,
                        .y1 = a.y,
                        .slope = (a.x - b.x) / (-dy),
                        .winding = -1,
                    });
                }
            }
        }
        if (self.path_edges.items.len < 2) return false;

        std.mem.sort(DirectedEdge, self.path_edges.items, {}, struct {
            fn less(_: void, lhs: DirectedEdge, rhs: DirectedEdge) bool {
                return lhs.y0 < rhs.y0;
            }
        }.less);

        self.slab_ys.clearRetainingCapacity();
        const y_start = @floor(@max(bb.y, sc_y0));
        const y_end = @ceil(@min(bb.y + bb.h, sc_y1));
        const scanline_count: usize = if (y_end >= y_start) @as(usize, @intFromFloat(y_end - y_start)) + 1 else 0;
        const max_exact_slabs: usize = @max(scanline_count * 2, 64);

        var use_scanlines = self.path_edges.items.len > 192;
        if (!use_scanlines) {
            for (self.path_edges.items) |e| {
                if (e.y0 >= sc_y0 - 1.0 and e.y0 <= sc_y1 + 1.0) try self.slab_ys.append(self.gpa, e.y0);
                if (e.y1 >= sc_y0 - 1.0 and e.y1 <= sc_y1 + 1.0) try self.slab_ys.append(self.gpa, e.y1);
                if (self.slab_ys.items.len > max_exact_slabs) {
                    use_scanlines = true;
                    break;
                }
            }
            if (!use_scanlines) {
                try self.slab_ys.append(self.gpa, @max(bb.y, sc_y0));
                try self.slab_ys.append(self.gpa, @min(bb.y + bb.h, sc_y1));

                outer: for (self.path_edges.items, 0..) |e1, i| {
                    for (self.path_edges.items[i + 1 ..]) |e2| {
                        if (e2.y0 >= e1.y1 - 1e-4) break;
                        const y_lo = @max(e1.y0, e2.y0);
                        const y_hi = @min(e1.y1, e2.y1);
                        if (y_hi <= y_lo + 1e-4) continue;
                        const ds = e1.slope - e2.slope;
                        if (@abs(ds) < 1e-6) continue;
                        const x1_lo = e1.x0 + (y_lo - e1.y0) * e1.slope;
                        const x2_lo = e2.x0 + (y_lo - e2.y0) * e2.slope;
                        const y_hit = y_lo + (x2_lo - x1_lo) / ds;
                        if (y_hit > y_lo + 1e-4 and y_hit < y_hi - 1e-4 and y_hit >= sc_y0 and y_hit <= sc_y1) {
                            try self.slab_ys.append(self.gpa, y_hit);
                            if (self.slab_ys.items.len > max_exact_slabs) {
                                use_scanlines = true;
                                break :outer;
                            }
                        }
                    }
                }
            }
            if (!use_scanlines) {
                std.mem.sort(f32, self.slab_ys.items, {}, std.sort.asc(f32));
            }
        }
        if (use_scanlines) {
            self.slab_ys.clearRetainingCapacity();
            var y = y_start;
            while (y <= y_end) : (y += 1.0) {
                try self.slab_ys.append(self.gpa, y);
            }
        }
        return self.slab_ys.items.len >= 2;
    }

    fn collectActiveEdgesForSlab(self: *FrameCompiler, aet_cursor: *usize, y0: f32, y1: f32) !void {
        const y_mid = (y0 + y1) * 0.5;
        const all_edges = self.path_edges.items;
        while (aet_cursor.* < all_edges.len and all_edges[aet_cursor.*].y0 <= y_mid) : (aet_cursor.* += 1) {
            const e = all_edges[aet_cursor.*];
            if (e.y1 > y_mid) {
                try self.aet_edges.append(self.gpa, e);
            }
        }

        self.active_edges.clearRetainingCapacity();
        var write_i: usize = 0;
        for (self.aet_edges.items) |e| {
            if (e.y1 <= y_mid) continue;
            self.aet_edges.items[write_i] = e;
            write_i += 1;
            const xt = e.x0 + (y0 - e.y0) * e.slope;
            const xb = e.x0 + (y1 - e.y0) * e.slope;
            try self.active_edges.append(self.gpa, .{
                .xt = xt,
                .xb = xb,
                .xmid = (xt + xb) * 0.5,
                .winding = e.winding,
            });
        }
        self.aet_edges.items.len = write_i;

        // Insertion sort: active edge count per scanband is small and nearly sorted from prior slab.
        const items = self.active_edges.items;
        if (items.len > 1) {
            for (1..items.len) |i| {
                const key = items[i];
                var j = i;
                while (j > 0 and items[j - 1].xmid > key.xmid) : (j -= 1) {
                    items[j] = items[j - 1];
                }
                items[j] = key;
            }
        }
    }

    inline fn isInsideWinding(w: i32, fill_rule: geom.FillRule) bool {
        return switch (fill_rule) {
            .non_zero => w != 0,
            .even_odd => (w & 1) != 0,
        };
    }

    fn emitCurrentContoursBatch(
        self: *FrameCompiler,
        bb: geom.Rect,
        pm: [4]f32,
        scissor: [4]i32,
        clip_idx: i32,
        blend: BlendKind,
        fill_rule: geom.FillRule,
    ) !void {
        if (self.contours.items.len == 0 or bb.w <= 0.01 or bb.h <= 0.01) return;
        const vis = intersectScissor(scissor, rectToScissor(bb.expand(2.0), scissor));
        if (vis[2] <= 0 or vis[3] <= 0) return;

        const sc_y0: f32 = @floatFromInt(vis[1]);
        const sc_y1: f32 = @floatFromInt(vis[1] + vis[3]);
        if (!try self.buildScanbandEdgesAndSlabs(bb, sc_y0, sc_y1)) return;

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = clip_idx,
            .px_scale = 1.0,
            .flags = 1, // coverage in v_color.a, paint color in prim.color0
            .color0 = pm,
        });
        const first_v: u32 = @intCast(self.verts.items.len);

        self.aet_edges.clearRetainingCapacity();
        var aet_cursor: usize = 0;

        var yi: usize = 0;
        while (yi + 1 < self.slab_ys.items.len) : (yi += 1) {
            const y0 = self.slab_ys.items[yi];
            const y1 = self.slab_ys.items[yi + 1];
            const h = y1 - y0;
            if (h < 1e-4) continue;
            if (y1 <= sc_y0 or y0 >= sc_y1) continue;

            try self.collectActiveEdgesForSlab(&aet_cursor, y0, y1);
            if (self.active_edges.items.len < 2) continue;

            var w_acc: i32 = 0;
            var left_e: ActiveSpanEdge = undefined;
            for (self.active_edges.items) |ae| {
                const was_in = isInsideWinding(w_acc, fill_rule);
                w_acc += ae.winding;
                const now_in = isInsideWinding(w_acc, fill_rule);
                if (!was_in and now_in) {
                    left_e = ae;
                } else if (was_in and !now_in) {
                    const right_e = ae;
                    const slope_l = (left_e.xb - left_e.xt) / h;
                    const slope_r = (right_e.xb - right_e.xt) / h;
                    const aa_l = @min(2.5, 0.5 * @sqrt(1.0 + slope_l * slope_l));
                    const aa_r = @min(2.5, 0.5 * @sqrt(1.0 + slope_r * slope_r));

                    const span_top = right_e.xt - left_e.xt;
                    const span_bot = right_e.xb - left_e.xb;

                    const aa_sum = @max(aa_l + aa_r, 1e-4);
                    if ((span_top < aa_sum and span_bot > aa_sum) or (span_top > aa_sum and span_bot < aa_sum)) {
                        const t = std.math.clamp((aa_sum - span_top) / (span_bot - span_top), 0.0, 1.0);
                        const ym = y0 + t * h;
                        const lm = left_e.xt + t * (left_e.xb - left_e.xt);
                        const rm = right_e.xt + t * (right_e.xb - right_e.xt);
                        try self.emitFillSpanSubSlab(y0, ym, left_e.xt, right_e.xt, lm, rm, aa_l, aa_r, prim_idx);
                        try self.emitFillSpanSubSlab(ym, y1, lm, rm, left_e.xb, right_e.xb, aa_l, aa_r, prim_idx);
                    } else {
                        try self.emitFillSpanSubSlab(y0, y1, left_e.xt, right_e.xt, left_e.xb, right_e.xb, aa_l, aa_r, prim_idx);
                    }
                }
            }
        }

        const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - first_v;
        if (emitted > 0) {
            try self.appendBatchVerts(blend, .none, null, 0, .linear, scissor, first_v, emitted);
        }
    }

    fn emitFillSpanSubSlab(
        self: *FrameCompiler,
        ya: f32,
        yb: f32,
        l_t: f32,
        r_t: f32,
        l_b: f32,
        r_b: f32,
        aa_l: f32,
        aa_r: f32,
        prim_idx: u32,
    ) !void {
        if (yb <= ya + 1e-5) return;
        const zero_cov = [4]f32{ 0, 0, 0, 0 };
        const full_cov = [4]f32{ 1, 1, 1, 1 };
        const aa_sum = @max(aa_l + aa_r, 1e-4);
        const st = r_t - l_t;
        const sb = r_b - l_b;
        if (st >= aa_sum - 1e-4 and sb >= aa_sum - 1e-4) {
            try self.emitTrapezoid(ya, yb, l_t - aa_l, l_t + aa_l, l_b - aa_l, l_b + aa_l, zero_cov, full_cov, prim_idx);
            try self.emitTrapezoid(ya, yb, l_t + aa_l, r_t - aa_r, l_b + aa_l, r_b - aa_r, full_cov, full_cov, prim_idx);
            try self.emitTrapezoid(ya, yb, r_t - aa_r, r_t + aa_r, r_b - aa_r, r_b + aa_r, full_cov, zero_cov, prim_idx);
        } else {
            const w_l = aa_l / aa_sum;
            const w_r = 1.0 - w_l;
            const mid_t = l_t * w_r + r_t * w_l;
            const mid_b = l_b * w_r + r_b * w_l;
            const peak_t = [4]f32{ 1, 1, 1, std.math.clamp(st / aa_sum, 0.0, 1.0) };
            const peak_b = [4]f32{ 1, 1, 1, std.math.clamp(sb / aa_sum, 0.0, 1.0) };
            try self.emitTrapezoidCorners(ya, yb, l_t - aa_l, mid_t, l_b - aa_l, mid_b, zero_cov, peak_t, zero_cov, peak_b, prim_idx);
            try self.emitTrapezoidCorners(ya, yb, mid_t, r_t + aa_r, mid_b, r_b + aa_r, peak_t, zero_cov, peak_b, zero_cov, prim_idx);
        }
    }

    fn emitComplementSpanSubSlab(
        self: *FrameCompiler,
        ya: f32,
        yb: f32,
        l_t: f32,
        r_t: f32,
        l_b: f32,
        r_b: f32,
        l_out_a: f32,
        r_out_a: f32,
        l_out_b: f32,
        r_out_b: f32,
        aa_l: f32,
        aa_r: f32,
        prim_idx: u32,
    ) !void {
        if (yb <= ya + 1e-5) return;
        const zero_cov = [4]f32{ 0, 0, 0, 0 };
        const full_cov = [4]f32{ 1, 1, 1, 1 };
        const aa_sum = @max(aa_l + aa_r, 1e-4);
        const st = r_t - l_t;
        const sb = r_b - l_b;
        if (st >= aa_sum - 1e-4 and sb >= aa_sum - 1e-4) {
            const l_in_a = std.math.clamp(l_t + aa_l, l_out_a, r_out_a);
            const l_in_b = std.math.clamp(l_b + aa_l, l_out_b, r_out_b);
            try self.emitTrapezoid(ya, yb, l_out_a, l_in_a, l_out_b, l_in_b, full_cov, zero_cov, prim_idx);

            const r_in_a = std.math.clamp(r_t - aa_r, l_in_a, r_out_a);
            const r_in_b = std.math.clamp(r_b - aa_r, l_in_b, r_out_b);
            try self.emitTrapezoid(ya, yb, r_in_a, r_out_a, r_in_b, r_out_b, zero_cov, full_cov, prim_idx);
        } else {
            const w_l = aa_l / aa_sum;
            const w_r = 1.0 - w_l;
            const mid_a = std.math.clamp(l_t * w_r + r_t * w_l, l_out_a, r_out_a);
            const mid_b = std.math.clamp(l_b * w_r + r_b * w_l, l_out_b, r_out_b);
            const val_a = [4]f32{ 1, 1, 1, 1.0 - std.math.clamp(st / aa_sum, 0.0, 1.0) };
            const val_b = [4]f32{ 1, 1, 1, 1.0 - std.math.clamp(sb / aa_sum, 0.0, 1.0) };
            try self.emitTrapezoidCorners(ya, yb, l_out_a, mid_a, l_out_b, mid_b, full_cov, val_a, full_cov, val_b, prim_idx);
            try self.emitTrapezoidCorners(ya, yb, mid_a, r_out_a, mid_b, r_out_b, val_a, full_cov, val_b, full_cov, prim_idx);
        }
    }

    fn emitCurrentContoursComplementDstOut(
        self: *FrameCompiler,
        layer_rect_px: [4]i32,
        bb: geom.Rect,
        fill_rule: geom.FillRule,
    ) !void {
        if (layer_rect_px[2] <= 0 or layer_rect_px[3] <= 0) return;
        const lx0: f32 = @floatFromInt(layer_rect_px[0]);
        const ly0: f32 = @floatFromInt(layer_rect_px[1]);
        const lx1: f32 = @floatFromInt(layer_rect_px[0] + layer_rect_px[2]);
        const ly1: f32 = @floatFromInt(layer_rect_px[1] + layer_rect_px[3]);

        const mask_pm = [4]f32{ 0, 0, 0, 1 };
        const full_cov = [4]f32{ 1, 1, 1, 1 };

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = -1,
            .px_scale = 1.0,
            .flags = 1,
            .color0 = mask_pm,
        });
        const first_v: u32 = @intCast(self.verts.items.len);

        if (self.contours.items.len == 0 or bb.w <= 0.01 or bb.h <= 0.01 or
            !try self.buildScanbandEdgesAndSlabs(bb, ly0, ly1))
        {
            try self.emitTrapezoid(ly0, ly1, lx0, lx1, lx0, lx1, full_cov, full_cov, prim_idx);
            try self.appendBatchVerts(.dst_out, .none, null, 0, .linear, layer_rect_px, first_v, 6);
            return;
        }

        self.aet_edges.clearRetainingCapacity();
        var aet_cursor: usize = 0;

        var prev_y = ly0;
        var yi: usize = 0;
        while (yi + 1 < self.slab_ys.items.len) : (yi += 1) {
            const raw_y0 = self.slab_ys.items[yi];
            const raw_y1 = self.slab_ys.items[yi + 1];
            const y0 = std.math.clamp(raw_y0, ly0, ly1);
            const y1 = std.math.clamp(raw_y1, ly0, ly1);
            if (y1 <= y0 + 1e-4) continue;

            if (y0 > prev_y + 1e-4) {
                try self.emitTrapezoid(prev_y, y0, lx0, lx1, lx0, lx1, full_cov, full_cov, prim_idx);
            }
            prev_y = y1;

            const h = y1 - y0;
            try self.collectActiveEdgesForSlab(&aet_cursor, y0, y1);
            if (self.active_edges.items.len < 2) {
                try self.emitTrapezoid(y0, y1, lx0, lx1, lx0, lx1, full_cov, full_cov, prim_idx);
                continue;
            }

            var cur_xt = lx0;
            var cur_xb = lx0;
            var w_acc: i32 = 0;
            var left_e: ActiveSpanEdge = undefined;
            for (self.active_edges.items) |ae| {
                const was_in = isInsideWinding(w_acc, fill_rule);
                w_acc += ae.winding;
                const now_in = isInsideWinding(w_acc, fill_rule);
                if (!was_in and now_in) {
                    left_e = ae;
                } else if (was_in and !now_in) {
                    const right_e = ae;
                    const slope_l = (left_e.xb - left_e.xt) / h;
                    const slope_r = (right_e.xb - right_e.xt) / h;
                    const aa_l = @min(2.5, 0.5 * @sqrt(1.0 + slope_l * slope_l));
                    const aa_r = @min(2.5, 0.5 * @sqrt(1.0 + slope_r * slope_r));
                    const span_top = right_e.xt - left_e.xt;
                    const span_bot = right_e.xb - left_e.xb;

                    const l_out_t = std.math.clamp(left_e.xt - aa_l, cur_xt, lx1);
                    const l_out_b = std.math.clamp(left_e.xb - aa_l, cur_xb, lx1);
                    const r_out_t = std.math.clamp(right_e.xt + aa_r, l_out_t, lx1);
                    const r_out_b = std.math.clamp(right_e.xb + aa_r, l_out_b, lx1);
                    try self.emitTrapezoid(y0, y1, cur_xt, l_out_t, cur_xb, l_out_b, full_cov, full_cov, prim_idx);

                    const aa_sum = @max(aa_l + aa_r, 1e-4);
                    if ((span_top < aa_sum and span_bot > aa_sum) or (span_top > aa_sum and span_bot < aa_sum)) {
                        const t = std.math.clamp((aa_sum - span_top) / (span_bot - span_top), 0.0, 1.0);
                        const ym = y0 + t * h;
                        const lm = left_e.xt + t * (left_e.xb - left_e.xt);
                        const rm = right_e.xt + t * (right_e.xb - right_e.xt);
                        const l_out_m = l_out_t + t * (l_out_b - l_out_t);
                        const r_out_m = r_out_t + t * (r_out_b - r_out_t);
                        try self.emitComplementSpanSubSlab(y0, ym, left_e.xt, right_e.xt, lm, rm, l_out_t, r_out_t, l_out_m, r_out_m, aa_l, aa_r, prim_idx);
                        try self.emitComplementSpanSubSlab(ym, y1, lm, rm, left_e.xb, right_e.xb, l_out_m, r_out_m, l_out_b, r_out_b, aa_l, aa_r, prim_idx);
                    } else {
                        try self.emitComplementSpanSubSlab(y0, y1, left_e.xt, right_e.xt, left_e.xb, right_e.xb, l_out_t, r_out_t, l_out_b, r_out_b, aa_l, aa_r, prim_idx);
                    }
                    cur_xt = r_out_t;
                    cur_xb = r_out_b;
                }
            }

            try self.emitTrapezoid(y0, y1, cur_xt, lx1, cur_xb, lx1, full_cov, full_cov, prim_idx);
        }

        if (ly1 > prev_y + 1e-4) {
            try self.emitTrapezoid(prev_y, ly1, lx0, lx1, lx0, lx1, full_cov, full_cov, prim_idx);
        }

        const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - first_v;
        if (emitted > 0) {
            try self.appendBatchVerts(.dst_out, .none, null, 0, .linear, layer_rect_px, first_v, emitted);
        }
    }

    fn emitClipPathComplementDstOut(
        self: *FrameCompiler,
        layer_rect_px: [4]i32,
        path: canvas.Path,
        path_ctm: geom.Mat2D,
    ) !void {
        if (layer_rect_px[2] <= 0 or layer_rect_px[3] <= 0) return;
        const pi = path.inner orelse {
            self.contours.clearRetainingCapacity();
            return self.emitCurrentContoursComplementDstOut(layer_rect_px, .{}, .non_zero);
        };
        const bb = try self.flattenPathToScreenContours(pi.ops, path_ctm);
        return self.emitCurrentContoursComplementDstOut(layer_rect_px, bb, pi.fill_rule);
    }

    fn computePathOpsLocalBounds(ops: []const canvas.PathOp) geom.Rect {
        var min_x = std.math.inf(f32);
        var min_y = std.math.inf(f32);
        var max_x = -std.math.inf(f32);
        var max_y = -std.math.inf(f32);
        var any = false;
        for (ops) |op| {
            const pts: []const geom.Point = switch (op) {
                .move_to => |p| &.{p},
                .line_to => |p| &.{p},
                .quad_to => |q| &.{ q.ctrl, q.to },
                .cubic_to => |c| &.{ c.c1, c.c2, c.to },
                .close => &.{},
            };
            for (pts) |pt| {
                min_x = @min(min_x, pt.x);
                min_y = @min(min_y, pt.y);
                max_x = @max(max_x, pt.x);
                max_y = @max(max_y, pt.y);
                any = true;
            }
        }
        if (!any or !std.math.isFinite(min_x) or !std.math.isFinite(min_y)) return .{};
        return .{
            .x = min_x,
            .y = min_y,
            .w = @max(max_x - min_x, 1e-3),
            .h = @max(max_y - min_y, 1e-3),
        };
    }

    fn emitFillRoundedRectDifference(
        self: *FrameCompiler,
        outer: geom.RRect,
        inner: geom.RRect,
        color: geom.Color,
    ) !void {
        if (!outer.rect.isValid()) return;
        if (!inner.rect.isValid()) {
            return self.emitRRectFill(outer, color, null);
        }
        const cur = self.curState().*;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const pxs = localPxScale(cur.ctm);
        const quad = outer.rect.expand(1.5 * pxs);
        var scope = try self.beginDrawPasses(quad, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            try self.emitLocalQuadBatch(
                quad,
                .{
                    .kind = @backingInt(PrimKind.box_shadow),
                    .clip_idx = st.clip_idx,
                    .px_scale = pxs,
                    .flags = 2,
                    .rect = .{ outer.rect.x, outer.rect.y, outer.rect.w, outer.rect.h },
                    .radii = .{
                        @max(0.0, outer.radii.top_left),
                        @max(0.0, outer.radii.top_right),
                        @max(0.0, outer.radii.bottom_right),
                        @max(0.0, outer.radii.bottom_left),
                    },
                    .color0 = pm,
                    .p0 = .{ 0, 0, 0, 0 },
                    .aux_rect = .{ inner.rect.x, inner.rect.y, inner.rect.w, inner.rect.h },
                    .aux_radii = .{
                        @max(0.0, inner.radii.top_left),
                        @max(0.0, inner.radii.top_right),
                        @max(0.0, inner.radii.bottom_right),
                        @max(0.0, inner.radii.bottom_left),
                    },
                },
                pass_blend,
                .none,
                null,
                0,
                .linear,
            );
        }
    }

    fn hashPathFillKey(content_hash: u64, fill_rule: geom.FillRule, ctm: geom.Mat2D) u64 {
        var h = std.hash.Wyhash.init(0x5A52_5046);
        const lin = [4]u32{ @bitCast(ctm.a), @bitCast(ctm.b), @bitCast(ctm.c), @bitCast(ctm.d) };
        h.update(std.mem.asBytes(&content_hash));
        h.update(&.{@backingInt(fill_rule)});
        h.update(std.mem.asBytes(&lin));
        return h.final();
    }

    fn hashPathStrokeKey(
        content_hash: u64,
        ctm: geom.Mat2D,
        width: f32,
        cap: geom.StrokeCap,
        join: geom.StrokeJoin,
        miter_limit: f32,
        dash_slice: []const f32,
        dash_offset: f32,
    ) u64 {
        var h = std.hash.Wyhash.init(0x5A52_5053);
        const lin = [4]u32{ @bitCast(ctm.a), @bitCast(ctm.b), @bitCast(ctm.c), @bitCast(ctm.d) };
        h.update(std.mem.asBytes(&content_hash));
        h.update(std.mem.asBytes(&lin));
        const params = [3]u32{ @bitCast(width), @bitCast(miter_limit), @bitCast(dash_offset) };
        h.update(std.mem.asBytes(&params));
        h.update(&.{ @backingInt(cap), @backingInt(join) });
        const dash_len: u32 = @intCast(dash_slice.len);
        h.update(std.mem.asBytes(&dash_len));
        for (dash_slice) |d| {
            const db: u32 = @bitCast(d);
            h.update(std.mem.asBytes(&db));
        }
        return h.final();
    }

    fn emitCachedPathMesh(
        self: *FrameCompiler,
        entry: *const PathTessCache.Entry,
        ctm: geom.Mat2D,
        pm: [4]f32,
        scissor: [4]i32,
        clip_idx: i32,
        blend: BlendKind,
    ) !void {
        const dx = ctm.tx - entry.origin_tx;
        const dy = ctm.ty - entry.origin_ty;
        const bb = geom.Rect{
            .x = entry.bb.x + dx,
            .y = entry.bb.y + dy,
            .w = entry.bb.w,
            .h = entry.bb.h,
        };
        const vis = intersectScissor(scissor, rectToScissor(bb.expand(2.0), scissor));
        if (vis[2] <= 0 or vis[3] <= 0) return;

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = clip_idx,
            .px_scale = 1.0,
            .flags = 1,
            .color0 = pm,
        });
        const first_v: u32 = @intCast(self.verts.items.len);
        try self.verts.ensureUnusedCapacity(self.gpa, entry.verts.len);
        for (entry.verts) |mv| {
            const rgb: f32 = if (mv.cov == 0.0) 0.0 else 1.0;
            self.verts.appendAssumeCapacity(.{
                .pos = .{ mv.x + dx, mv.y + dy },
                .uv = .{ 0, 0 },
                .color = .{ rgb, rgb, rgb, mv.cov },
                .prim_idx = prim_idx,
            });
        }
        const emitted: u32 = @intCast(entry.verts.len);
        if (emitted > 0) {
            try self.appendBatchVerts(blend, .none, null, 0, .linear, scissor, first_v, emitted);
        }
    }

    fn emitFillPath(self: *FrameCompiler, path: canvas.Path, color: geom.Color) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) return;
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const base_b = if (pi.bounds.isValid()) pi.bounds else computePathOpsLocalBounds(pi.ops);
        var scope = try self.beginDrawPasses(base_b.expand(2.0), null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const cache_key = if (pi.content_hash != 0) hashPathFillKey(pi.content_hash, pi.fill_rule, st.ctm) else 0;
            if (cache_key != 0) {
                if (self.path_tess_cache.get(cache_key)) |cached| {
                    try self.emitCachedPathMesh(cached, st.ctm, pm, st.scissor, st.clip_idx, pass_blend);
                    continue;
                }
            }
            const bb = try self.flattenPathToScreenContours(pi.ops, st.ctm);
            const v_before = self.verts.items.len;
            try self.emitCurrentContoursBatch(bb, pm, st.scissor, st.clip_idx, pass_blend, pi.fill_rule);
            const v_after = self.verts.items.len;
            if (cache_key != 0 and v_after > v_before) {
                const sc_y0: f32 = @floatFromInt(st.scissor[1]);
                const sc_y1: f32 = @floatFromInt(st.scissor[1] + st.scissor[3]);
                if (bb.y >= sc_y0 - 0.5 and bb.y + bb.h <= sc_y1 + 0.5) {
                    self.path_tess_cache.put(self.gpa, cache_key, self.verts.items[v_before..v_after], st.ctm.tx, st.ctm.ty, bb);
                }
            }
        }
    }

    fn emitPathGradientImpl(
        self: *FrameCompiler,
        ops: []const canvas.PathOp,
        local_bounds: geom.Rect,
        fill_rule: geom.FillRule,
        grad: canvas.RecordedGradient,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
        is_stroke: bool,
        width: f32,
        cap: geom.StrokeCap,
        join: geom.StrokeJoin,
        miter_limit: f32,
        dash_slice: []const f32,
        dash_offset: f32,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !local_bounds.isValid()) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;

        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRampForPipeline(stops, self.color_pipeline, cur.color_filter, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const grad_kind: PrimKind = switch (grad) {
            .linear => .linear_grad,
            .radial => .radial_grad,
            .sweep => .sweep_grad,
        };
        const grad_p0: [4]f32 = switch (grad) {
            .linear => |lg| .{ lg.start.x, lg.start.y, lg.end.x, lg.end.y },
            .radial => |rg| .{ rg.center.x, rg.center.y, rg.radius, if (rg.radius_y > 0.0) rg.radius_y else rg.radius },
            .sweep => |sg| .{ sg.center.x, sg.center.y, sg.start_deg / 360.0, 360.0 / (sg.end_deg - sg.start_deg) },
        };
        const grad_aux_rect: [4]f32 = switch (grad) {
            .radial => |rg| .{
                rg.start_center.x,
                rg.start_center.y,
                rg.start_radius,
                if (rg.is_conical) @as(f32, 1.0) else @as(f32, 0.0),
            },
            else => .{ 0, 0, 0, 0 },
        };

        var scope = try self.beginDrawPasses(local_bounds, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const bb = if (is_stroke)
                try self.buildStrokeOutlineScreenContours(ops, st.ctm, width, cap, join, miter_limit, dash_slice, dash_offset)
            else
                try self.flattenPathToScreenContours(ops, st.ctm);
            if (self.contours.items.len == 0 or bb.w <= 0.01 or bb.h <= 0.01) continue;

            const eff_rule: geom.FillRule = if (is_stroke) .non_zero else fill_rule;
            if (pass_blend == .clear or pass_blend == .mask_over or pass_blend == .src_in_p1) {
                try self.emitCurrentContoursBatch(bb, .{ 0, 0, 0, 1 }, st.scissor, st.clip_idx, pass_blend, eff_rule);
                continue;
            }
            if (self.layer_depth >= MAX_LAYER_DEPTH) {
                const fallback_pm = resolvePaintPremul(stops[0].color, st.opacity, st.color_filter, self.color_pipeline);
                try self.emitCurrentContoursBatch(bb, fallback_pm, st.scissor, st.clip_idx, pass_blend, eff_rule);
                continue;
            }

            const layer_px = intersectScissor(st.scissor, rectToScissor(bb.expand(2.0), st.scissor));
            if (layer_px[2] <= 0 or layer_px[3] <= 0) continue;

            if (pass_blend == .source) {
                try self.emitCurrentContoursBatch(bb, .{ 0, 0, 0, 1 }, st.scissor, st.clip_idx, .clear, eff_rule);
            } else if (pass_blend == .src_in) {
                try self.emitCurrentContoursBatch(bb, .{ 0, 0, 0, 1 }, st.scissor, st.clip_idx, .src_in_p1, eff_rule);
            }

            const saved_target = self.active_target_bounds;
            const saved_st = st;
            try self.cmds.append(self.gpa, .{
                .kind = @backingInt(CmdKind.push_layer),
                .rect_px = layer_px,
            });
            self.layer_depth += 1;
            self.active_target_bounds = layer_px;
            self.curState().scissor = layer_px;
            self.curState().clip_idx = -1;

            const pxs = localPxScale(st.ctm);
            const quad = local_bounds.expand(2.0 * pxs);
            const grad_prim = GpuPrim{
                .kind = @backingInt(grad_kind),
                .clip_idx = -1,
                .px_scale = pxs,
                .rect = .{ quad.x, quad.y, quad.w, quad.h },
                .p0 = grad_p0,
                .p1 = .{ st.opacity, v_coord, 0, 0 },
                .aux_rect = grad_aux_rect,
            };
            const grad_blend: BlendKind = switch (pass_blend) {
                .dst_in, .dst_in_mask => blk: {
                    try self.emitSolidScreenRect(layer_px, .{ 0, 0, 0, 1 }, .src_over);
                    break :blk .dst_out;
                },
                .src_in, .src_in_mask => blk: {
                    try self.emitSolidScreenRect(layer_px, .{ 0, 0, 0, 1 }, .src_over);
                    break :blk .src_in_p2;
                },
                else => .src_over,
            };
            try self.emitLocalQuadBatch(quad, grad_prim, grad_blend, .grad_atlas, null, 0, .linear);
            try self.emitCurrentContoursComplementDstOut(layer_px, bb, eff_rule);

            self.curState().* = saved_st;
            if (self.layer_depth > 0) self.layer_depth -= 1;
            self.active_target_bounds = saved_target;

            const pop_blend: BlendKind = switch (pass_blend) {
                .source => .plus,
                .dst_in => .dst_out,
                .src_in => .src_in_p2,
                .dst_in_mask, .src_in_mask => .src_over,
                else => pass_blend,
            };
            try self.emitPopLayerCmd(layer_px, st.scissor, st.clip_idx, 1.0, pop_blend, null, .{ 0, 0 });
        }
    }

    fn emitFillPathGradient(
        self: *FrameCompiler,
        path: canvas.Path,
        grad: canvas.RecordedGradient,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
    ) !void {
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;
        const base_b = if (pi.bounds.isValid()) pi.bounds else computePathOpsLocalBounds(pi.ops);
        return self.emitPathGradientImpl(pi.ops, base_b.expand(2.0), pi.fill_rule, grad, stops, grad_atlas, false, 0, .round, .round, 4.0, &.{}, 0);
    }

    fn emitStrokePathGradient(
        self: *FrameCompiler,
        path: canvas.Path,
        grad: canvas.RecordedGradient,
        stops: []const geom.GradientStop,
        width: f32,
        cap: geom.StrokeCap,
        join: geom.StrokeJoin,
        miter_limit: f32,
        dash_slice: []const f32,
        dash_offset: f32,
        grad_atlas: *GradientAtlas,
    ) !void {
        const cur = self.curState().*;
        if (width <= 0.01) return;
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;
        const scale = cur.ctm.maxAxisScale();
        if (width * 0.5 * scale <= 0.01) return;
        const miter_pad = if (join == .miter) @max(1.0, miter_limit) else 1.5;
        const local_pad = width * 0.5 * miter_pad + 2.0;
        const base_b = if (pi.bounds.isValid()) pi.bounds else computePathOpsLocalBounds(pi.ops);
        return self.emitPathGradientImpl(
            pi.ops,
            base_b.expand(local_pad),
            .non_zero,
            grad,
            stops,
            grad_atlas,
            true,
            width,
            cap,
            join,
            miter_limit,
            dash_slice,
            dash_offset,
        );
    }

    fn emitTrapezoid(
        self: *FrameCompiler,
        y0: f32,
        y1: f32,
        xt_l: f32,
        xt_r: f32,
        xb_l: f32,
        xb_r: f32,
        col_l: [4]f32,
        col_r: [4]f32,
        prim_idx: u32,
    ) !void {
        return self.emitTrapezoidCorners(y0, y1, xt_l, xt_r, xb_l, xb_r, col_l, col_r, col_l, col_r, prim_idx);
    }

    fn emitTrapezoidCorners(
        self: *FrameCompiler,
        y0: f32,
        y1: f32,
        xt_l: f32,
        xt_r: f32,
        xb_l: f32,
        xb_r: f32,
        col_tl: [4]f32,
        col_tr: [4]f32,
        col_bl: [4]f32,
        col_br: [4]f32,
        prim_idx: u32,
    ) !void {
        if (xt_r <= xt_l + 1e-4 and xb_r <= xb_l + 1e-4) return;
        const uv = [2]f32{ 0, 0 };
        try self.verts.appendSlice(self.gpa, &.{
            .{ .pos = .{ xt_l, y0 }, .uv = uv, .color = col_tl, .prim_idx = prim_idx },
            .{ .pos = .{ xt_r, y0 }, .uv = uv, .color = col_tr, .prim_idx = prim_idx },
            .{ .pos = .{ xb_r, y1 }, .uv = uv, .color = col_br, .prim_idx = prim_idx },
            .{ .pos = .{ xt_l, y0 }, .uv = uv, .color = col_tl, .prim_idx = prim_idx },
            .{ .pos = .{ xb_r, y1 }, .uv = uv, .color = col_br, .prim_idx = prim_idx },
            .{ .pos = .{ xb_l, y1 }, .uv = uv, .color = col_bl, .prim_idx = prim_idx },
        });
    }

    fn appendPositiveScreenContour(self: *FrameCompiler, local_poly: []const geom.Point, ctm: geom.Mat2D) !void {
        if (local_poly.len < 3) return;
        const start_idx: u32 = @intCast(self.contour_pts.items.len);
        for (local_poly) |pt| {
            try self.contour_pts.append(self.gpa, ctm.mapPoint(pt.x, pt.y));
        }
        const sp = self.contour_pts.items[start_idx..];
        var area2: f32 = 0.0;
        for (sp, 0..) |a, i| {
            const b = sp[(i + 1) % sp.len];
            area2 += a.x * b.y - b.x * a.y;
        }
        if (@abs(area2) <= 1e-5) {
            self.contour_pts.items.len = start_idx;
            return;
        }
        if (area2 < 0.0) {
            std.mem.reverse(geom.Point, sp);
        }
        try self.contours.append(self.gpa, .{
            .start = start_idx,
            .len = @intCast(sp.len),
            .closed = true,
        });
    }

    fn appendStrokeArcFan(
        self: *FrameCompiler,
        center: geom.Point,
        e1: geom.Point,
        e2: geom.Point,
        hw: f32,
        sweep_rad: f32,
        steps: usize,
        ctm: geom.Mat2D,
    ) !void {
        var fan_buf: [36]geom.Point = undefined;
        const clamped_steps = std.math.clamp(steps, 2, fan_buf.len - 2);
        fan_buf[0] = center;
        var i: usize = 0;
        while (i <= clamped_steps) : (i += 1) {
            const ang = sweep_rad * (@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(clamped_steps)));
            const cs = @cos(ang);
            const sn = @sin(ang);
            fan_buf[1 + i] = .{
                .x = center.x + (e1.x * cs + e2.x * sn) * hw,
                .y = center.y + (e1.y * cs + e2.y * sn) * hw,
            };
        }
        try self.appendPositiveScreenContour(fan_buf[0 .. clamped_steps + 2], ctm);
    }

    fn buildStrokeOutlineScreenContours(
        self: *FrameCompiler,
        ops: []const canvas.PathOp,
        ctm: geom.Mat2D,
        width: f32,
        cap: geom.StrokeCap,
        join: geom.StrokeJoin,
        miter_limit: f32,
        dash_slice: []const f32,
        dash_offset: f32,
    ) !geom.Rect {
        const scale = @max(ctm.maxAxisScale(), 0.25);
        const tol = 0.25 / scale;
        const hw = width * 0.5;
        const hw_px = hw * scale;

        if (dash_slice.len >= 2) {
            try canvas.buildDashedPathOps(self.gpa, ops, dash_slice, dash_offset, tol, &self.stroke_dash_ops);
            if (self.stroke_dash_ops.items.len == 0) {
                self.contour_pts.clearRetainingCapacity();
                self.contours.clearRetainingCapacity();
                return .{};
            }
            try canvas.flattenPathOps(self.gpa, self.stroke_dash_ops.items, tol, &self.stroke_local_pts, &self.stroke_local_subs);
        } else {
            try canvas.flattenPathOps(self.gpa, ops, tol, &self.stroke_local_pts, &self.stroke_local_subs);
        }

        self.contour_pts.clearRetainingCapacity();
        self.contours.clearRetainingCapacity();
        if (self.stroke_local_subs.items.len == 0) return .{};

        const cap_steps = std.math.clamp(@as(usize, @intFromFloat(@ceil(hw_px * 1.25))), 6, 28);
        const eff_miter = @max(1.0, miter_limit);
        const miter_lim_sq = eff_miter * eff_miter;

        for (self.stroke_local_subs.items) |sub| {
            if (sub.len < 2) continue;
            const raw_pts = self.stroke_local_pts.items[sub.start .. sub.start + sub.len];

            self.stroke_clean_pts.clearRetainingCapacity();
            try self.stroke_clean_pts.append(self.gpa, raw_pts[0]);
            for (raw_pts[1..]) |pt| {
                const prev = self.stroke_clean_pts.items[self.stroke_clean_pts.items.len - 1];
                const dx = pt.x - prev.x;
                const dy = pt.y - prev.y;
                if (dx * dx + dy * dy > 1e-8) {
                    try self.stroke_clean_pts.append(self.gpa, pt);
                }
            }
            if (sub.closed and self.stroke_clean_pts.items.len >= 2) {
                const first = self.stroke_clean_pts.items[0];
                const last = self.stroke_clean_pts.items[self.stroke_clean_pts.items.len - 1];
                const dx = last.x - first.x;
                const dy = last.y - first.y;
                if (dx * dx + dy * dy <= 1e-8) {
                    _ = self.stroke_clean_pts.pop();
                }
            }

            const v = self.stroke_clean_pts.items;
            if (v.len < 2) {
                const p = raw_pts[0];
                switch (cap) {
                    .butt => {},
                    .square => {
                        const sq = [4]geom.Point{
                            .{ .x = p.x - hw, .y = p.y - hw },
                            .{ .x = p.x + hw, .y = p.y - hw },
                            .{ .x = p.x + hw, .y = p.y + hw },
                            .{ .x = p.x - hw, .y = p.y + hw },
                        };
                        try self.appendPositiveScreenContour(&sq, ctm);
                    },
                    .round => {
                        try self.appendStrokeArcFan(p, .{ .x = 1, .y = 0 }, .{ .x = 0, .y = 1 }, hw, std.math.pi, cap_steps, ctm);
                        try self.appendStrokeArcFan(p, .{ .x = -1, .y = 0 }, .{ .x = 0, .y = -1 }, hw, std.math.pi, cap_steps, ctm);
                    },
                }
                continue;
            }

            const is_closed = sub.closed and v.len >= 2;
            const seg_count: usize = if (is_closed) v.len else v.len - 1;

            var k: usize = 0;
            while (k < seg_count) : (k += 1) {
                const a = v[k];
                const b = v[(k + 1) % v.len];
                const dx = b.x - a.x;
                const dy = b.y - a.y;
                const len = @sqrt(dx * dx + dy * dy);
                if (len <= 1e-5) continue;
                const ux = dx / len;
                const uy = dy / len;
                const nx = -uy * hw;
                const ny = ux * hw;

                const quad = [4]geom.Point{
                    .{ .x = a.x - nx, .y = a.y - ny },
                    .{ .x = b.x - nx, .y = b.y - ny },
                    .{ .x = b.x + nx, .y = b.y + ny },
                    .{ .x = a.x + nx, .y = a.y + ny },
                };
                try self.appendPositiveScreenContour(&quad, ctm);
            }

            if (!is_closed) {
                // Start cap at v[0]
                {
                    const a = v[0];
                    const b = v[1];
                    const len = @max(@sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)), 1e-5);
                    const ux = (b.x - a.x) / len;
                    const uy = (b.y - a.y) / len;
                    const un = geom.Point{ .x = -uy, .y = ux };
                    switch (cap) {
                        .butt => {},
                        .square => {
                            const nx = un.x * hw;
                            const ny = un.y * hw;
                            const ex = -ux * hw;
                            const ey = -uy * hw;
                            const sq = [4]geom.Point{
                                .{ .x = a.x + ex - nx, .y = a.y + ey - ny },
                                .{ .x = a.x - nx, .y = a.y - ny },
                                .{ .x = a.x + nx, .y = a.y + ny },
                                .{ .x = a.x + ex + nx, .y = a.y + ey + ny },
                            };
                            try self.appendPositiveScreenContour(&sq, ctm);
                        },
                        .round => {
                            try self.appendStrokeArcFan(
                                a,
                                .{ .x = -un.x, .y = -un.y },
                                .{ .x = -ux, .y = -uy },
                                hw,
                                std.math.pi,
                                cap_steps,
                                ctm,
                            );
                        },
                    }
                }
                // End cap at v[v.len - 1]
                {
                    const a = v[v.len - 2];
                    const b = v[v.len - 1];
                    const len = @max(@sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)), 1e-5);
                    const ux = (b.x - a.x) / len;
                    const uy = (b.y - a.y) / len;
                    const un = geom.Point{ .x = -uy, .y = ux };
                    switch (cap) {
                        .butt => {},
                        .square => {
                            const nx = un.x * hw;
                            const ny = un.y * hw;
                            const ex = ux * hw;
                            const ey = uy * hw;
                            const sq = [4]geom.Point{
                                .{ .x = b.x - nx, .y = b.y - ny },
                                .{ .x = b.x + ex - nx, .y = b.y + ey - ny },
                                .{ .x = b.x + ex + nx, .y = b.y + ey + ny },
                                .{ .x = b.x + nx, .y = b.y + ny },
                            };
                            try self.appendPositiveScreenContour(&sq, ctm);
                        },
                        .round => {
                            try self.appendStrokeArcFan(
                                b,
                                .{ .x = -un.x, .y = -un.y },
                                .{ .x = ux, .y = uy },
                                hw,
                                std.math.pi,
                                cap_steps,
                                ctm,
                            );
                        },
                    }
                }
            }

            const join_count: usize = if (is_closed) v.len else (if (v.len >= 3) v.len - 2 else 0);
            var ji: usize = 0;
            while (ji < join_count) : (ji += 1) {
                const prev_i = if (is_closed) (ji + v.len - 1) % v.len else ji;
                const cur_i = if (is_closed) ji else ji + 1;
                const next_i = if (is_closed) (ji + 1) % v.len else ji + 2;

                const p_prev = v[prev_i];
                const p = v[cur_i];
                const p_next = v[next_i];

                const d0x = p.x - p_prev.x;
                const d0y = p.y - p_prev.y;
                const l0 = @sqrt(d0x * d0x + d0y * d0y);
                const d1x = p_next.x - p.x;
                const d1y = p_next.y - p.y;
                const l1 = @sqrt(d1x * d1x + d1y * d1y);
                if (l0 <= 1e-5 or l1 <= 1e-5) continue;

                const dir0 = geom.Point{ .x = d0x / l0, .y = d0y / l0 };
                const dir1 = geom.Point{ .x = d1x / l1, .y = d1y / l1 };
                const cross = dir0.x * dir1.y - dir0.y * dir1.x;
                const dot = dir0.x * dir1.x + dir0.y * dir1.y;

                if (@abs(cross) <= 1e-5) {
                    if (dot < 0.0 and join == .round) {
                        const un0 = geom.Point{ .x = -dir0.y, .y = dir0.x };
                        try self.appendStrokeArcFan(p, .{ .x = -un0.x, .y = -un0.y }, dir0, hw, std.math.pi, cap_steps, ctm);
                    }
                    continue;
                }

                const on0: geom.Point = if (cross > 0.0)
                    .{ .x = dir0.y, .y = -dir0.x }
                else
                    .{ .x = -dir0.y, .y = dir0.x };
                const on1: geom.Point = if (cross > 0.0)
                    .{ .x = dir1.y, .y = -dir1.x }
                else
                    .{ .x = -dir1.y, .y = dir1.x };

                const out_p0 = geom.Point{ .x = p.x + on0.x * hw, .y = p.y + on0.y * hw };
                const out_p1 = geom.Point{ .x = p.x + on1.x * hw, .y = p.y + on1.y * hw };

                switch (join) {
                    .bevel => {
                        const tri = [3]geom.Point{ p, out_p0, out_p1 };
                        try self.appendPositiveScreenContour(&tri, ctm);
                    },
                    .miter => {
                        const bx = on0.x + on1.x;
                        const by = on0.y + on1.y;
                        const b_len_sq = bx * bx + by * by;
                        if (b_len_sq > 1e-6 and b_len_sq * miter_lim_sq >= 4.0) {
                            const scale_m = (2.0 * hw) / b_len_sq;
                            const tip = geom.Point{ .x = p.x + bx * scale_m, .y = p.y + by * scale_m };
                            const quad = [4]geom.Point{ p, out_p0, tip, out_p1 };
                            try self.appendPositiveScreenContour(&quad, ctm);
                        } else {
                            const tri = [3]geom.Point{ p, out_p0, out_p1 };
                            try self.appendPositiveScreenContour(&tri, ctm);
                        }
                    },
                    .round => {
                        const cos_th = std.math.clamp(on0.x * on1.x + on0.y * on1.y, -1.0, 1.0);
                        const theta = std.math.acos(cos_th);
                        if (theta < 0.25) {
                            const tri = [3]geom.Point{ p, out_p0, out_p1 };
                            try self.appendPositiveScreenContour(&tri, ctm);
                        } else {
                            const j_steps = std.math.clamp(@as(usize, @intFromFloat(@ceil(hw_px * theta * 0.45))), 3, 24);
                            try self.appendStrokeArcFan(p, on0, dir0, hw, theta, j_steps, ctm);
                        }
                    },
                }
            }
        }

        return self.computeContoursBounds();
    }

    fn emitStrokePath(
        self: *FrameCompiler,
        path: canvas.Path,
        color: geom.Color,
        width: f32,
        cap: geom.StrokeCap,
        join: geom.StrokeJoin,
        miter_limit: f32,
        dash_slice: []const f32,
        dash_offset: f32,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or width <= 0.01) return;
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;

        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        const pm = resolvePaintPremul(color, cur.opacity, cur.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and eff_blend.isNoopOnZeroColor()) return;

        const scale = cur.ctm.maxAxisScale();
        if (width * 0.5 * scale <= 0.01) return;

        const miter_pad = if (join == .miter) @max(1.0, miter_limit) else 1.5;
        const local_pad = width * 0.5 * miter_pad + 2.0;
        const base_b = if (pi.bounds.isValid()) pi.bounds else computePathOpsLocalBounds(pi.ops);
        const raw_b = base_b.expand(local_pad);

        var scope = try self.beginDrawPasses(raw_b, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const cache_key = if (pi.content_hash != 0)
                hashPathStrokeKey(pi.content_hash, st.ctm, width, cap, join, miter_limit, dash_slice, dash_offset)
            else
                0;
            if (cache_key != 0) {
                if (self.path_tess_cache.get(cache_key)) |cached| {
                    try self.emitCachedPathMesh(cached, st.ctm, pm, st.scissor, st.clip_idx, pass_blend);
                    continue;
                }
            }
            const bb = try self.buildStrokeOutlineScreenContours(
                pi.ops,
                st.ctm,
                width,
                cap,
                join,
                miter_limit,
                dash_slice,
                dash_offset,
            );
            const v_before = self.verts.items.len;
            try self.emitCurrentContoursBatch(bb, pm, st.scissor, st.clip_idx, pass_blend, .non_zero);
            const v_after = self.verts.items.len;
            if (cache_key != 0 and v_after > v_before) {
                const sc_y0: f32 = @floatFromInt(st.scissor[1]);
                const sc_y1: f32 = @floatFromInt(st.scissor[1] + st.scissor[3]);
                if (bb.y >= sc_y0 - 0.5 and bb.y + bb.h <= sc_y1 + 0.5) {
                    self.path_tess_cache.put(self.gpa, cache_key, self.verts.items[v_before..v_after], st.ctm.tx, st.ctm.ty, bb);
                }
            }
        }
    }

    // ---- Textures, Typography & `.inline_dl` External Frames ----------------

    fn emitDrawTexture(
        self: *FrameCompiler,
        tex: canvas.Texture,
        src: geom.Rect,
        dst: geom.Rect,
        tex_w: u32,
        tex_h: u32,
        sampling: geom.Sampling,
        hooks: BackendHooks,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !dst.isValid() or tex_w == 0 or tex_h == 0) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;

        const ti = tex.inner orelse return;
        var tex_kind: TexKind = .external_gpu;
        var gpu_ptr: ?*anyopaque = hooks.ensureTexture(hooks.ctx, tex);
        var trans_idx: i32 = 0;

        if (gpu_ptr == null) {
            const rgba_ptr: [*]const u8 = if (ti.cpu_rgba) |s| s.ptr else (ti.owned_rgba orelse return);
            trans_idx = @intCast(self.transients.items.len);
            try self.transients.append(self.gpa, .{
                .rgba_ptr = rgba_ptr,
                .width = tex_w,
                .height = tex_h,
                .stride = tex_w * 4,
            });
            tex_kind = .transient;
            gpu_ptr = null;
        }

        const inv_w = 1.0 / @as(f32, @floatFromInt(tex_w));
        const inv_h = 1.0 / @as(f32, @floatFromInt(tex_h));
        const u_min = src.x * inv_w;
        const v_min = src.y * inv_h;
        const u_max = (src.x + src.w) * inv_w;
        const v_max = (src.y + src.h) * inv_h;

        var scope = try self.beginDrawPasses(dst, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const p0 = st.ctm.mapPoint(dst.x, dst.y);
            const p1 = st.ctm.mapPoint(dst.x + dst.w, dst.y);
            const p2 = st.ctm.mapPoint(dst.x + dst.w, dst.y + dst.h);
            const p3 = st.ctm.mapPoint(dst.x, dst.y + dst.h);

            var prim = GpuPrim{
                .kind = @backingInt(PrimKind.tex_rgba),
                .clip_idx = st.clip_idx,
                .px_scale = 1.0,
                .flags = if (self.color_pipeline.useLinearBacking()) 128 else 0,
                .color0 = .{ 1, 1, 1, std.math.clamp(cur.opacity, 0.0, 1.0) },
            };
            encodeColorFilterInPrim(&prim, cur.color_filter, self.color_pipeline);

            const prim_idx: u32 = @intCast(self.prims.items.len);
            try self.prims.append(self.gpa, prim);

            const first_v: u32 = @intCast(self.verts.items.len);
            const white = [4]f32{ 1, 1, 1, 1 };
            try self.emitQuadScreenVerts(p0, p1, p2, p3, .{ u_min, v_min }, .{ u_max, v_min }, .{ u_max, v_max }, .{ u_min, v_max }, white, prim_idx);
            try self.appendBatchVerts(pass_blend, tex_kind, gpu_ptr, trans_idx, sampling, st.scissor, first_v, 6);
        }
    }

    fn emitDrawVertices(
        self: *FrameCompiler,
        dv: canvas.RecordedDrawVertices,
        verts: []const canvas.MeshVertex,
        idxs: ?[]const u16,
        hooks: BackendHooks,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !dv.bounds.isValid()) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;

        var tex_kind: TexKind = .none;
        var gpu_ptr: ?*anyopaque = null;
        var trans_idx: i32 = 0;

        if (dv.texture) |tex| {
            const ti = tex.inner orelse return;
            if (tex.w == 0 or tex.h == 0) return;
            tex_kind = .external_gpu;
            gpu_ptr = hooks.ensureTexture(hooks.ctx, tex);
            if (gpu_ptr == null) {
                const rgba_ptr: [*]const u8 = if (ti.cpu_rgba) |s| s.ptr else (ti.owned_rgba orelse return);
                trans_idx = @intCast(self.transients.items.len);
                try self.transients.append(self.gpa, .{
                    .rgba_ptr = rgba_ptr,
                    .width = tex.w,
                    .height = tex.h,
                    .stride = tex.w * 4,
                });
                tex_kind = .transient;
            }
        }

        const tri_count: usize = if (idxs) |ix| ix.len / 3 else verts.len / 3;
        if (tri_count == 0) return;
        const is_textured = dv.texture != null;

        var scope = try self.beginDrawPasses(dv.bounds, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;

            var prim: GpuPrim = undefined;
            if (is_textured) {
                var flags: i32 = 16; // FLAG_VERTEX_COLOR
                if (dv.premultiplied_alpha) flags |= 64; // FLAG_PMA_TEXTURE (stays on base_mode == 0 top-down path)
                if (self.color_pipeline.useLinearBacking()) flags |= 128;
                var dark_rgb: [3]f32 = .{ 0, 0, 0 };
                if (dv.dark_color) |dc| {
                    flags |= 32; // FLAG_DARK_TINT
                    dark_rgb = if (self.color_pipeline.useLinearBacking())
                        color_mod.mapColorToPipeline(.{ dc.r, dc.g, dc.b }, geom.ColorSpace.srgb, self.color_pipeline, false)
                    else
                        .{
                            std.math.clamp(dc.r, 0.0, 1.0),
                            std.math.clamp(dc.g, 0.0, 1.0),
                            std.math.clamp(dc.b, 0.0, 1.0),
                        };
                }
                prim = .{
                    .kind = @backingInt(PrimKind.tex_rgba),
                    .clip_idx = st.clip_idx,
                    .px_scale = 1.0,
                    .flags = flags,
                    .color0 = .{ dark_rgb[0], dark_rgb[1], dark_rgb[2], std.math.clamp(cur.opacity, 0.0, 1.0) },
                };
                encodeColorFilterInPrim(&prim, cur.color_filter, self.color_pipeline);
            } else {
                prim = .{
                    .kind = @backingInt(PrimKind.solid_tri),
                    .clip_idx = st.clip_idx,
                    .px_scale = 1.0,
                    .flags = 0,
                };
            }

            const prim_idx: u32 = @intCast(self.prims.items.len);
            try self.prims.append(self.gpa, prim);

            const first_v: u32 = @intCast(self.verts.items.len);
            try self.verts.ensureUnusedCapacity(self.gpa, tri_count * 3);
            var emitted: u32 = 0;

            for (0..tri_count) |t| {
                const v0 = if (idxs) |ix| verts[ix[t * 3 + 0]] else verts[t * 3 + 0];
                const v1 = if (idxs) |ix| verts[ix[t * 3 + 1]] else verts[t * 3 + 1];
                const v2 = if (idxs) |ix| verts[ix[t * 3 + 2]] else verts[t * 3 + 2];

                const p0 = st.ctm.mapPoint(v0.pos.x, v0.pos.y);
                const p1 = st.ctm.mapPoint(v1.pos.x, v1.pos.y);
                const p2 = st.ctm.mapPoint(v2.pos.x, v2.pos.y);
                if (!std.math.isFinite(p0.x) or !std.math.isFinite(p0.y) or
                    !std.math.isFinite(p1.x) or !std.math.isFinite(p1.y) or
                    !std.math.isFinite(p2.x) or !std.math.isFinite(p2.y)) continue;

                const tri_v = [3]canvas.MeshVertex{ v0, v1, v2 };
                const tri_p = [3]geom.Point{ p0, p1, p2 };
                inline for (0..3) |k| {
                    const vc = if (is_textured)
                        premulColorForPipeline(tri_v[k].color, 1.0, self.color_pipeline)
                    else
                        resolvePaintPremul(tri_v[k].color, cur.opacity, cur.color_filter, self.color_pipeline);
                    self.verts.appendAssumeCapacity(.{
                        .pos = .{ tri_p[k].x, tri_p[k].y },
                        .uv = .{ tri_v[k].uv.x, tri_v[k].uv.y },
                        .color = vc,
                        .prim_idx = prim_idx,
                    });
                }
                emitted += 3;
            }

            if (emitted > 0) {
                const samp = if (is_textured) dv.sampling else .linear;
                try self.appendBatchVerts(pass_blend, tex_kind, gpu_ptr, trans_idx, samp, st.scissor, first_v, emitted);
            }
        }
    }

    fn emitInlineExternalFrame(
        self: *FrameCompiler,
        frame: ext.ExternalFrame,
        cmd: canvas.ExternalTextureCommand,
        sub_dst_opt: ?geom.Rect,
        hooks: BackendHooks,
    ) !void {
        const is_alpha = cmd.alpha_layout != .none;
        const saved_blend = self.curState().blend_mode;
        if (is_alpha) {
            self.curState().blend_mode = cmd.blend_mode;
        }
        defer if (is_alpha) {
            self.curState().blend_mode = saved_blend;
        };

        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !cmd.dst.isValid()) return;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (frame.width == 0 or frame.height == 0) return;
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;

        const rot_q: u2 = switch (cmd.rotation) {
            .r0 => 0,
            .r90 => 1,
            .r180 => 2,
            .r270 => 3,
        };
        const crop = color_mod.computeCroppedExternalSubRect(
            frame.width,
            frame.height,
            cmd.dst,
            if (is_alpha) null else sub_dst_opt,
            rot_q,
            cmd.mirror_x,
        ) orelse return;

        const dst = crop.draw_dst;
        if (cur.image_filter == null) {
            const screen_bb = cur.ctm.mapRect(dst).expand(2.0);
            const hit = intersectScissor(cur.scissor, rectToScissor(screen_bb, cur.scissor));
            if (hit[2] <= 0 or hit[3] <= 0) return;
        }

        var trans_desc: TransientTexDesc = undefined;
        var uvs = crop.full_uvs;
        if (is_alpha) {
            const stage_alpha = hooks.stageExternalAlpha orelse return;
            const staged = stage_alpha(hooks.ctx, frame, cmd, self.color_pipeline) orelse return;
            const bpp: u32 = if (staged.format == 1) 8 else 4;
            trans_desc = .{
                .rgba_ptr = staged.bytes.ptr,
                .width = staged.width,
                .height = staged.height,
                .stride = staged.width * bpp,
                .format = staged.format,
            };
        } else if (hooks.stageExternalSubRect) |stage_sub| {
            const staged = stage_sub(hooks.ctx, frame, crop.sub, self.color_pipeline) orelse return;
            const bpp: u32 = if (staged.format == 1) 8 else 4;
            trans_desc = .{
                .rgba_ptr = staged.bytes.ptr,
                .width = staged.width,
                .height = staged.height,
                .stride = staged.width * bpp,
                .format = staged.format,
            };
            uvs = crop.sub_uvs;
        } else {
            const rgba = hooks.stageExternalRgba(hooks.ctx, frame) orelse return;
            trans_desc = .{
                .rgba_ptr = rgba.ptr,
                .width = frame.width,
                .height = frame.height,
                .stride = frame.width * 4,
                .format = 0,
            };
        }

        const trans_idx: i32 = @intCast(self.transients.items.len);
        try self.transients.append(self.gpa, trans_desc);

        var scope = try self.beginDrawPasses(dst, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const p0 = st.ctm.mapPoint(dst.x, dst.y);
            const p1 = st.ctm.mapPoint(dst.x + dst.w, dst.y);
            const p2 = st.ctm.mapPoint(dst.x + dst.w, dst.y + dst.h);
            const p3 = st.ctm.mapPoint(dst.x, dst.y + dst.h);

            var prim = GpuPrim{
                .kind = @backingInt(PrimKind.tex_rgba),
                .clip_idx = st.clip_idx,
                .px_scale = 1.0,
                .flags = (if (is_alpha) @as(i32, 1) else 0) |
                    (if (trans_desc.format == 0 and self.color_pipeline.useLinearBacking()) @as(i32, 128) else 0),
                .color0 = .{ 1, 1, 1, std.math.clamp(cur.opacity, 0.0, 1.0) },
            };
            encodeColorFilterInPrim(&prim, cur.color_filter, self.color_pipeline);

            const prim_idx: u32 = @intCast(self.prims.items.len);
            try self.prims.append(self.gpa, prim);

            const first_v: u32 = @intCast(self.verts.items.len);
            const white = [4]f32{ 1, 1, 1, 1 };
            try self.emitQuadScreenVerts(p0, p1, p2, p3, uvs[0], uvs[1], uvs[2], uvs[3], white, prim_idx);
            try self.appendBatchVerts(pass_blend, .transient, null, trans_idx, cmd.sampling, st.scissor, first_v, 6);
        }
    }

    fn rescaleGlyphVertsOnGrow(self: *FrameCompiler, old_h: u32, new_h: u32, is_color: bool) void {
        if (old_h == 0 or new_h == 0 or old_h == new_h) return;
        const ratio = @as(f32, @floatFromInt(old_h)) / @as(f32, @floatFromInt(new_h));
        for (self.verts.items) |*v| {
            if (v.prim_idx < self.prims.items.len) {
                const prim = self.prims.items[v.prim_idx];
                if (prim.kind == @backingInt(PrimKind.glyph_mask) and
                    (prim.flags & 2) == 0 and
                    ((prim.flags & 1) != 0) == is_color)
                {
                    v.uv[1] *= ratio;
                }
            }
        }
    }

    fn ensureGlyphPrim(
        self: *FrameCompiler,
        slot: *?u32,
        clip_idx: i32,
        is_color: bool,
        is_transient: bool,
        color_filter: ?geom.ColorFilter,
    ) !u32 {
        if (slot.*) |existing| return existing;
        const idx: u32 = @intCast(self.prims.items.len);
        var prim = GpuPrim{
            .kind = @backingInt(PrimKind.glyph_mask),
            .clip_idx = clip_idx,
            .px_scale = 1.0,
            .flags = (if (is_color) @as(i32, 1) else 0) |
                (if (is_transient) @as(i32, 2) else 0) |
                (if (is_color and self.color_pipeline.useLinearBacking()) @as(i32, 128) else 0),
        };
        if (is_color) {
            encodeColorFilterInPrim(&prim, color_filter, self.color_pipeline);
        }
        try self.prims.append(self.gpa, prim);
        slot.* = idx;
        return idx;
    }

    fn emitDecorationRect(
        self: *FrameCompiler,
        rect: geom.Rect,
        pm: [4]f32,
        pass_blend: BlendKind,
    ) !void {
        if (!rect.isValid()) return;
        const st = self.curState().*;
        const pxs = localPxScale(st.ctm);
        const quad = rect.expand(1.5 * pxs);
        try self.emitLocalQuadBatch(
            quad,
            .{
                .kind = @backingInt(PrimKind.rrect_fill),
                .clip_idx = st.clip_idx,
                .px_scale = pxs,
                .rect = .{ rect.x, rect.y, rect.w, rect.h },
                .radii = .{ 0, 0, 0, 0 },
                .color0 = pm,
            },
            pass_blend,
            .none,
            null,
            0,
            .linear,
        );
    }

    fn emitDecorationRun(
        self: *FrameCompiler,
        d: nfont.DecorationRun,
        origin: geom.Point,
        pass_blend: BlendKind,
    ) !void {
        const span_w = d.x1 - d.x0;
        if (span_w <= 0.01) return;
        const st = self.curState().*;
        const pm = resolvePaintPremul(d.color, st.opacity, st.color_filter, self.color_pipeline);
        if (isZeroPremul(pm) and pass_blend.isNoopOnZeroColor()) return;

        const t = @max(0.5, d.thickness);
        const x0 = origin.x + d.x0;
        const x1 = origin.x + d.x1;
        const cy = origin.y + d.y;

        switch (d.style) {
            .solid => {
                try self.emitDecorationRect(.{ .x = x0, .y = cy - t * 0.5, .w = span_w, .h = t }, pm, pass_blend);
            },
            .double => {
                const gap = @max(1.5, t * 1.2);
                const off1: f32 = switch (d.kind) {
                    .underline => 0.0,
                    .overline => -gap - t,
                    .line_through => -(gap + t) * 0.5,
                };
                const off2: f32 = off1 + gap + t;
                try self.emitDecorationRect(.{ .x = x0, .y = cy + off1 - t * 0.5, .w = span_w, .h = t }, pm, pass_blend);
                try self.emitDecorationRect(.{ .x = x0, .y = cy + off2 - t * 0.5, .w = span_w, .h = t }, pm, pass_blend);
            },
            .dashed => {
                self.deco_ops.clearRetainingCapacity();
                try self.deco_ops.append(self.gpa, .{ .move_to = .{ .x = x0, .y = cy } });
                try self.deco_ops.append(self.gpa, .{ .line_to = .{ .x = x1, .y = cy } });
                const dash = [_]f32{ @max(3.0, t * 3.0), @max(2.0, t * 2.0) };
                const bb = try self.buildStrokeOutlineScreenContours(self.deco_ops.items, st.ctm, t, .butt, .miter, 4.0, &dash, 0.0);
                try self.emitCurrentContoursBatch(bb, pm, st.scissor, st.clip_idx, pass_blend, .non_zero);
            },
            .dotted => {
                self.deco_ops.clearRetainingCapacity();
                const half = t * 0.5;
                const sx = x0 + half;
                const ex = if (span_w > t) x1 - half else sx + 1e-3;
                try self.deco_ops.append(self.gpa, .{ .move_to = .{ .x = sx, .y = cy } });
                try self.deco_ops.append(self.gpa, .{ .line_to = .{ .x = ex, .y = cy } });
                const dot_dash = [_]f32{ 0.0, @max(3.0, t * 2.5) };
                const bb = try self.buildStrokeOutlineScreenContours(self.deco_ops.items, st.ctm, t, .round, .round, 4.0, &dot_dash, 0.0);
                try self.emitCurrentContoursBatch(bb, pm, st.scissor, st.clip_idx, pass_blend, .non_zero);
            },
            .wavy => {
                const wl = 6.0 * @max(1.0, t);
                const half = wl * 0.5;
                const amp = 1.2 * @max(1.0, t);
                self.deco_ops.clearRetainingCapacity();
                try self.deco_ops.append(self.gpa, .{ .move_to = .{ .x = x0, .y = cy } });

                var cur_x = x0;
                var sign: f32 = -1.0;
                var wave_idx: usize = 0;
                while (cur_x + 1e-3 < x1 and wave_idx < 4096) : (wave_idx += 1) {
                    const next_x = @min(cur_x + half, x1);
                    const seg_w = next_x - cur_x;
                    if (seg_w >= half - 1e-4) {
                        try self.deco_ops.append(self.gpa, .{ .quad_to = .{
                            .ctrl = .{ .x = cur_x + half * 0.5, .y = cy + sign * 2.0 * amp },
                            .to = .{ .x = next_x, .y = cy },
                        } });
                    } else {
                        const frac = seg_w / half;
                        try self.deco_ops.append(self.gpa, .{ .quad_to = .{
                            .ctrl = .{ .x = cur_x + seg_w * 0.5, .y = cy + frac * sign * 2.0 * amp },
                            .to = .{ .x = next_x, .y = cy + 4.0 * frac * (1.0 - frac) * sign * amp },
                        } });
                    }
                    cur_x = next_x;
                    sign = -sign;
                }
                const bb = try self.buildStrokeOutlineScreenContours(self.deco_ops.items, st.ctm, t, .round, .round, 4.0, &.{}, 0.0);
                try self.emitCurrentContoursBatch(bb, pm, st.scissor, st.clip_idx, pass_blend, .non_zero);
            },
        }
    }

    fn matchPaintSpan(spans: []const canvas.PaintSpan, cursor: *usize, utf8_byte: u32) ?canvas.PaintSpan {
        if (spans.len == 0) return null;
        var c = @min(cursor.*, spans.len - 1);
        if (utf8_byte < spans[c].lo) {
            if (c > 0 and utf8_byte >= spans[c - 1].lo) {
                c -= 1;
            } else {
                var lo: usize = 0;
                var hi: usize = c;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (spans[mid].hi <= utf8_byte) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                c = lo;
            }
        } else {
            while (c < spans.len and spans[c].hi <= utf8_byte) : (c += 1) {}
        }
        cursor.* = @min(c, spans.len - 1);
        if (c < spans.len and utf8_byte >= spans[c].lo and utf8_byte < spans[c].hi) {
            return spans[c];
        }
        return null;
    }

    fn lowerBoundClusterEndAfter(clusters: []const canvas.ClusterRecord, byte_lo: u32) usize {
        var lo: usize = 0;
        var hi: usize = clusters.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (clusters[mid].utf8_end <= byte_lo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn lowerBoundSpanEndAfter(spans: []const canvas.PaintSpan, byte_lo: u32) usize {
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (spans[mid].hi <= byte_lo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn resolveSpanFallbackColor(glyphs: []const nfont.PositionedGlyph, lo: u32, hi: u32) geom.Color {
        for (glyphs) |g| {
            if (g.utf8_end > lo and g.utf8_start < hi) return g.color;
        }
        return if (glyphs.len > 0) glyphs[0].color else geom.Color.rgba(0, 0, 0, 1);
    }

    fn emitClusterByteRangeDecoration(
        self: *FrameCompiler,
        pi: *const canvas.Paragraph.Inner,
        np: *const nfont.NativeParagraph,
        byte_lo: u32,
        byte_hi: u32,
        only_line: ?u32,
        kind: nfont.DecorationKind,
        style: canvas.TextDecorationStyle,
        color: geom.Color,
        override_y: ?f32,
        override_thick: ?f32,
        origin: geom.Point,
        pass_blend: BlendKind,
    ) !void {
        if (byte_lo >= byte_hi) return;
        var idx = lowerBoundClusterEndAfter(pi.clusters, byte_lo);
        var cur_opt: ?nfont.DecorationRun = null;

        while (idx < pi.clusters.len) : (idx += 1) {
            const c = pi.clusters[idx];
            if (c.utf8_start >= byte_hi) break;
            if (c.utf8_end <= byte_lo) continue;
            if (only_line) |li| {
                if (c.line_idx < li) continue;
                if (c.line_idx > li) break;
            }
            if (c.flags.is_placeholder or c.flags.is_hard_break or c.flags.is_trailing_ws) {
                if (cur_opt) |run| {
                    try self.emitDecorationRun(run, origin, pass_blend);
                    cur_opt = null;
                }
                continue;
            }
            if (c.advance <= 0) continue;

            var thick: f32 = 1.0;
            var y: f32 = 0.0;
            if (override_y != null and override_thick != null) {
                y = override_y.?;
                thick = override_thick.?;
            } else if (c.line_idx < np.line_deco_metrics.len) {
                const lm = np.line_deco_metrics[c.line_idx];
                thick = switch (kind) {
                    .underline, .overline => lm.underline_thickness,
                    .line_through => lm.strikeout_thickness,
                };
                y = switch (kind) {
                    .underline => lm.baseline_y + lm.underline_offset,
                    .overline => lm.baseline_y - lm.ascent + thick * 0.5,
                    .line_through => lm.baseline_y - lm.strikeout_offset,
                };
            } else {
                const dm = nfont.types.defaultDecorationMetrics(@max(1.0, c.ascent), c.ascent);
                thick = switch (kind) {
                    .underline, .overline => dm.underline_thickness,
                    .line_through => dm.strikeout_thickness,
                };
                y = switch (kind) {
                    .underline => c.ascent + dm.underline_offset,
                    .overline => thick * 0.5,
                    .line_through => c.ascent - dm.strikeout_offset,
                };
            }

            const cx0 = c.visual_x;
            const cx1 = c.visual_x + c.advance;
            if (cur_opt) |*cur| {
                if (cur.line_idx == c.line_idx and cx0 <= cur.x1 + 0.5 and cx1 >= cur.x0 - 0.5) {
                    cur.x0 = @min(cur.x0, cx0);
                    cur.x1 = @max(cur.x1, cx1);
                    continue;
                }
                try self.emitDecorationRun(cur.*, origin, pass_blend);
                cur_opt = null;
            }

            cur_opt = .{
                .kind = kind,
                .style = style,
                .color = color,
                .x0 = cx0,
                .x1 = cx1,
                .y = y,
                .thickness = thick,
                .line_idx = c.line_idx,
                .utf8_start = c.utf8_start,
                .utf8_end = c.utf8_end,
            };
        }

        if (cur_opt) |run| {
            try self.emitDecorationRun(run, origin, pass_blend);
        }
    }

    fn emitStyledDecorationsForPass(
        self: *FrameCompiler,
        pi: *const canvas.Paragraph.Inner,
        np: *const nfont.NativeParagraph,
        spans: []const canvas.PaintSpan,
        origin: geom.Point,
        pass_blend: BlendKind,
        is_post_glyph_pass: bool,
    ) !void {
        for (np.decorations) |d| {
            const want = if (is_post_glyph_pass)
                (d.kind == .line_through)
            else
                (d.kind == .underline or d.kind == .overline);
            if (!want) continue;

            if (d.utf8_start >= d.utf8_end) {
                const probe = if (d.utf8_start > 0) d.utf8_start - 1 else 0;
                var cursor: usize = 0;
                if (matchPaintSpan(spans, &cursor, probe)) |sp| {
                    if (sp.decoration != null) continue;
                    var mod_d = d;
                    if (sp.decoration_style) |ds| mod_d.style = ds;
                    mod_d.color = sp.decoration_color orelse sp.color orelse d.color;
                    try self.emitDecorationRun(mod_d, origin, pass_blend);
                } else {
                    try self.emitDecorationRun(d, origin, pass_blend);
                }
                continue;
            }

            var s_idx = lowerBoundSpanEndAfter(spans, d.utf8_start);
            if (s_idx >= spans.len or spans[s_idx].lo >= d.utf8_end) {
                try self.emitDecorationRun(d, origin, pass_blend);
                continue;
            }

            const first_sp = spans[s_idx];
            if (first_sp.lo <= d.utf8_start and first_sp.hi >= d.utf8_end) {
                if (first_sp.decoration == null) {
                    var mod_d = d;
                    if (first_sp.decoration_style) |ds| mod_d.style = ds;
                    mod_d.color = first_sp.decoration_color orelse first_sp.color orelse d.color;
                    try self.emitDecorationRun(mod_d, origin, pass_blend);
                }
                continue;
            }

            var cur_b = d.utf8_start;
            while (s_idx < spans.len and cur_b < d.utf8_end) : (s_idx += 1) {
                const sp = spans[s_idx];
                if (sp.lo >= d.utf8_end) break;
                if (sp.lo > cur_b) {
                    const gap_hi = @min(d.utf8_end, sp.lo);
                    try self.emitClusterByteRangeDecoration(
                        pi,
                        np,
                        cur_b,
                        gap_hi,
                        d.line_idx,
                        d.kind,
                        d.style,
                        d.color,
                        d.y,
                        d.thickness,
                        origin,
                        pass_blend,
                    );
                    cur_b = gap_hi;
                }
                const ov_lo = @max(cur_b, sp.lo);
                const ov_hi = @min(d.utf8_end, sp.hi);
                if (ov_hi > ov_lo and sp.decoration == null) {
                    try self.emitClusterByteRangeDecoration(
                        pi,
                        np,
                        ov_lo,
                        ov_hi,
                        d.line_idx,
                        d.kind,
                        sp.decoration_style orelse d.style,
                        sp.decoration_color orelse sp.color orelse d.color,
                        d.y,
                        d.thickness,
                        origin,
                        pass_blend,
                    );
                }
                cur_b = @max(cur_b, ov_hi);
            }
            if (cur_b < d.utf8_end) {
                try self.emitClusterByteRangeDecoration(
                    pi,
                    np,
                    cur_b,
                    d.utf8_end,
                    d.line_idx,
                    d.kind,
                    d.style,
                    d.color,
                    d.y,
                    d.thickness,
                    origin,
                    pass_blend,
                );
            }
        }

        for (spans) |sp| {
            const dec = sp.decoration orelse continue;
            if (!dec.hasAny() or sp.lo >= sp.hi) continue;
            const style = sp.decoration_style orelse .solid;
            const col = sp.decoration_color orelse sp.color orelse resolveSpanFallbackColor(np.glyphs, sp.lo, sp.hi);
            if (!is_post_glyph_pass) {
                if (dec.underline) {
                    try self.emitClusterByteRangeDecoration(pi, np, sp.lo, sp.hi, null, .underline, style, col, null, null, origin, pass_blend);
                }
                if (dec.overline) {
                    try self.emitClusterByteRangeDecoration(pi, np, sp.lo, sp.hi, null, .overline, style, col, null, null, origin, pass_blend);
                }
            } else if (dec.line_through) {
                try self.emitClusterByteRangeDecoration(pi, np, sp.lo, sp.hi, null, .line_through, style, col, null, null, origin, pass_blend);
            }
        }
    }

    fn emitDrawParagraph(
        self: *FrameCompiler,
        para: canvas.Paragraph,
        origin: geom.Point,
        spans: []const canvas.PaintSpan,
        glyph_atlas: *nfont.GlyphAtlas,
    ) !void {
        if (comptime build_options.backend == .impeller) return;
        const cur = self.curState().*;
        const eff_blend = BlendKind.fromBlendMode(cur.blend_mode);
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) return;
        if (cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()) return;
        const pi = para.inner orelse return;
        const raw_np = pi.native_para orelse return;
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(raw_np));
        if (np.glyphs.len == 0 and np.decorations.len == 0 and spans.len == 0) return;

        const m = para.metrics();
        var bx0 = origin.x - 4.0;
        var by0 = origin.y - 4.0;
        var bx1 = origin.x + @max(@max(m.longest_line_width, m.width), 1.0) + 4.0;
        var by1 = origin.y + @max(m.height, 1.0) + 4.0;
        for (np.decorations) |d| {
            const pad = @max(4.0, d.thickness * 3.0);
            bx0 = @min(bx0, origin.x + d.x0 - pad);
            bx1 = @max(bx1, origin.x + d.x1 + pad);
            by0 = @min(by0, origin.y + d.y - pad);
            by1 = @max(by1, origin.y + d.y + pad);
        }
        if (spans.len > 0) {
            for (spans) |sp| {
                if (sp.decoration) |dec| {
                    if (dec.hasAny()) {
                        for (np.line_deco_metrics) |lm| {
                            const max_t = @max(lm.underline_thickness, lm.strikeout_thickness);
                            const pad = @max(6.0, max_t * 4.0);
                            by0 = @min(by0, origin.y + lm.baseline_y - lm.ascent - pad);
                            by1 = @max(by1, origin.y + lm.baseline_y + lm.underline_offset + pad);
                        }
                        bx0 = @min(bx0, origin.x - 8.0);
                        bx1 = @max(bx1, origin.x + @max(@max(m.longest_line_width, m.width), 1.0) + 8.0);
                        break;
                    }
                }
            }
        }
        const para_bounds = geom.Rect{
            .x = bx0,
            .y = by0,
            .w = @max(1.0, bx1 - bx0),
            .h = @max(1.0, by1 - by0),
        };

        var group_wrapped = false;
        if (eff_blend != .src_over and
            cur.clip_path_count == cur.clip_path_base and
            cur.image_filter == null and
            self.layer_depth < MAX_LAYER_DEPTH)
        {
            try self.pushSaveLayerState(para_bounds, .{
                .opacity = 1.0,
                .blend_mode = cur.blend_mode,
            });
            self.curState().opacity = cur.opacity;
            self.curState().color_filter = cur.color_filter;
            group_wrapped = true;
        }
        defer if (group_wrapped) {
            self.popState() catch {};
        };

        var scope = try self.beginDrawPasses(para_bounds, null);
        while (try self.nextDrawPass(&scope)) |pass_blend| {
            const st = self.curState().*;
            const raster_sc = std.math.clamp(st.ctm.maxAxisScale(), 0.5, 4.0);
            const inv_sc = 1.0 / raster_sc;
            const snap_1to1 = @abs(st.ctm.b) < 1e-4 and @abs(st.ctm.c) < 1e-4 and
                @abs(st.ctm.a - raster_sc) < 1e-3 and @abs(st.ctm.d - raster_sc) < 1e-3;
            const glyph_sampling: geom.Sampling = if (snap_1to1) .nearest else .linear;

            if (spans.len == 0) {
                for (np.decorations) |d| {
                    if (d.kind == .underline or d.kind == .overline) {
                        try self.emitDecorationRun(d, origin, pass_blend);
                    }
                }
            } else {
                try self.emitStyledDecorationsForPass(pi, np, spans, origin, pass_blend, false);
            }

            var mono_prim_opt: ?u32 = null;
            var color_prim_opt: ?u32 = null;
            var trans_mono_prim_opt: ?u32 = null;
            var trans_color_prim_opt: ?u32 = null;
            var batch_first_v: u32 = @intCast(self.verts.items.len);
            var batch_tex_kind: TexKind = .glyph_atlas;

            const sc_x0: f32 = @floatFromInt(st.scissor[0]);
            const sc_y0: f32 = @floatFromInt(st.scissor[1]);
            const sc_x1: f32 = @floatFromInt(st.scissor[0] + st.scissor[2]);
            const sc_y1: f32 = @floatFromInt(st.scissor[1] + st.scissor[3]);

            var span_cursor: usize = 0;
            for (np.glyphs) |g| {
                var eff_color = g.color;
                if (spans.len > 0) {
                    const probe_byte: u32 = if (g.utf8_start == g.utf8_end and g.utf8_start > 0) g.utf8_start - 1 else g.utf8_start;
                    if (matchPaintSpan(spans, &span_cursor, probe_byte)) |sp| {
                        if (sp.color) |sc| eff_color = sc;
                    }
                    if (eff_color.a <= 0.0001 and pass_blend.isNoopOnZeroColor()) continue;
                }

                var grew_old_h: ?u32 = null;
                const resolved = glyph_atlas.resolveGlyphOrTransient(g, raster_sc, &grew_old_h) catch continue;
                if (grew_old_h) |oh| {
                    const grown_is_color = switch (resolved) {
                        .atlas => |e| e.is_color,
                        else => g.is_color,
                    };
                    const new_h = if (grown_is_color) glyph_atlas.color.height else glyph_atlas.height;
                    self.rescaleGlyphVertsOnGrow(oh, new_h, grown_is_color);
                }

                switch (resolved) {
                    .empty => continue,
                    .atlas => |entry| {
                        const plane_w = if (entry.is_color) nfont.COLOR_ATLAS_WIDTH else nfont.ATLAS_WIDTH;
                        const plane_h = if (entry.is_color) glyph_atlas.color.height else glyph_atlas.height;
                        if (!entry.has_ink or entry.px_w == 0 or entry.px_h == 0 or plane_h == 0) continue;

                        const gx = origin.x + g.x + @as(f32, @floatFromInt(entry.bearing_x)) * inv_sc;
                        const gy = origin.y + g.baseline_y + @as(f32, @floatFromInt(entry.bearing_y)) * inv_sc;
                        const gw = @as(f32, @floatFromInt(entry.px_w)) * inv_sc;
                        const gh = @as(f32, @floatFromInt(entry.px_h)) * inv_sc;

                        var p0: geom.Point = undefined;
                        var p1: geom.Point = undefined;
                        var p2: geom.Point = undefined;
                        var p3: geom.Point = undefined;
                        if (snap_1to1) {
                            const raw_p0 = st.ctm.mapPoint(gx, gy);
                            const sx = @round(raw_p0.x);
                            const sy = @round(raw_p0.y);
                            const pw: f32 = @floatFromInt(entry.px_w);
                            const ph: f32 = @floatFromInt(entry.px_h);
                            p0 = .{ .x = sx, .y = sy };
                            p1 = .{ .x = sx + pw, .y = sy };
                            p2 = .{ .x = sx + pw, .y = sy + ph };
                            p3 = .{ .x = sx, .y = sy + ph };
                        } else {
                            p0 = st.ctm.mapPoint(gx, gy);
                            p1 = st.ctm.mapPoint(gx + gw, gy);
                            p2 = st.ctm.mapPoint(gx + gw, gy + gh);
                            p3 = st.ctm.mapPoint(gx, gy + gh);
                        }

                        const g_min_x = @min(@min(p0.x, p1.x), @min(p2.x, p3.x));
                        const g_max_x = @max(@max(p0.x, p1.x), @max(p2.x, p3.x));
                        const g_min_y = @min(@min(p0.y, p1.y), @min(p2.y, p3.y));
                        const g_max_y = @max(@max(p0.y, p1.y), @max(p2.y, p3.y));
                        if (g_max_x <= sc_x0 or g_min_x >= sc_x1 or g_max_y <= sc_y0 or g_min_y >= sc_y1) continue;

                        const want_tex: TexKind = if (entry.is_color) .glyph_color_atlas else .glyph_atlas;
                        if (want_tex != batch_tex_kind) {
                            const cur_v: u32 = @intCast(self.verts.items.len);
                            if (cur_v > batch_first_v) {
                                try self.appendBatchVerts(pass_blend, batch_tex_kind, null, 0, glyph_sampling, st.scissor, batch_first_v, cur_v - batch_first_v);
                                batch_first_v = cur_v;
                            }
                            batch_tex_kind = want_tex;
                        }

                        const prim_idx = try self.ensureGlyphPrim(
                            if (entry.is_color) &color_prim_opt else &mono_prim_opt,
                            st.clip_idx,
                            entry.is_color,
                            false,
                            st.color_filter,
                        );

                        const inv_aw = 1.0 / @as(f32, @floatFromInt(plane_w));
                        const inv_ah = 1.0 / @as(f32, @floatFromInt(plane_h));
                        const u_min = @as(f32, @floatFromInt(entry.px_x)) * inv_aw;
                        const v_min = @as(f32, @floatFromInt(entry.px_y)) * inv_ah;
                        const u_max = @as(f32, @floatFromInt(@as(u32, entry.px_x) + @as(u32, entry.px_w))) * inv_aw;
                        const v_max = @as(f32, @floatFromInt(@as(u32, entry.px_y) + @as(u32, entry.px_h))) * inv_ah;

                        const vcol = if (entry.is_color)
                            [4]f32{ 1, 1, 1, std.math.clamp(eff_color.a * st.opacity, 0.0, 1.0) }
                        else
                            resolvePaintPremul(eff_color, st.opacity, st.color_filter, self.color_pipeline);

                        try self.emitQuadScreenVerts(p0, p1, p2, p3, .{ u_min, v_min }, .{ u_max, v_min }, .{ u_max, v_max }, .{ u_min, v_max }, vcol, prim_idx);
                    },
                    .transient => |tg| {
                        var tg_owned = true;
                        errdefer if (tg_owned) self.gpa.free(tg.rgba);
                        if (tg.width == 0 or tg.height == 0) {
                            self.gpa.free(tg.rgba);
                            tg_owned = false;
                            continue;
                        }

                        const cur_v: u32 = @intCast(self.verts.items.len);
                        if (cur_v > batch_first_v) {
                            try self.appendBatchVerts(pass_blend, batch_tex_kind, null, 0, glyph_sampling, st.scissor, batch_first_v, cur_v - batch_first_v);
                        }

                        try self.owned_transient_bufs.append(self.gpa, tg.rgba);
                        tg_owned = false;

                        const trans_idx: i32 = @intCast(self.transients.items.len);
                        try self.transients.append(self.gpa, .{
                            .rgba_ptr = tg.rgba.ptr,
                            .width = tg.width,
                            .height = tg.height,
                            .stride = tg.width * 4,
                        });

                        const prim_idx = try self.ensureGlyphPrim(
                            if (tg.is_color) &trans_color_prim_opt else &trans_mono_prim_opt,
                            st.clip_idx,
                            tg.is_color,
                            true,
                            st.color_filter,
                        );

                        const gx = origin.x + g.x + @as(f32, @floatFromInt(tg.bearing_x)) * inv_sc;
                        const gy = origin.y + g.baseline_y + @as(f32, @floatFromInt(tg.bearing_y)) * inv_sc;
                        const gw = @as(f32, @floatFromInt(tg.width)) * inv_sc;
                        const gh = @as(f32, @floatFromInt(tg.height)) * inv_sc;

                        var p0: geom.Point = undefined;
                        var p1: geom.Point = undefined;
                        var p2: geom.Point = undefined;
                        var p3: geom.Point = undefined;
                        if (snap_1to1) {
                            const raw_p0 = st.ctm.mapPoint(gx, gy);
                            const sx = @round(raw_p0.x);
                            const sy = @round(raw_p0.y);
                            const pw: f32 = @floatFromInt(tg.width);
                            const ph: f32 = @floatFromInt(tg.height);
                            p0 = .{ .x = sx, .y = sy };
                            p1 = .{ .x = sx + pw, .y = sy };
                            p2 = .{ .x = sx + pw, .y = sy + ph };
                            p3 = .{ .x = sx, .y = sy + ph };
                        } else {
                            p0 = st.ctm.mapPoint(gx, gy);
                            p1 = st.ctm.mapPoint(gx + gw, gy);
                            p2 = st.ctm.mapPoint(gx + gw, gy + gh);
                            p3 = st.ctm.mapPoint(gx, gy + gh);
                        }

                        const vcol = if (tg.is_color)
                            [4]f32{ 1, 1, 1, std.math.clamp(eff_color.a * st.opacity, 0.0, 1.0) }
                        else
                            resolvePaintPremul(eff_color, st.opacity, st.color_filter, self.color_pipeline);

                        const ov_first_v: u32 = @intCast(self.verts.items.len);
                        try self.emitQuadScreenVerts(p0, p1, p2, p3, .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 1 }, vcol, prim_idx);
                        try self.appendBatchVerts(pass_blend, .transient, null, trans_idx, glyph_sampling, st.scissor, ov_first_v, 6);
                        batch_first_v = @intCast(self.verts.items.len);
                    },
                }
            }

            const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - batch_first_v;
            if (emitted > 0) {
                try self.appendBatchVerts(pass_blend, batch_tex_kind, null, 0, glyph_sampling, st.scissor, batch_first_v, emitted);
            }

            if (spans.len == 0) {
                for (np.decorations) |d| {
                    if (d.kind == .line_through) {
                        try self.emitDecorationRun(d, origin, pass_blend);
                    }
                }
            } else {
                try self.emitStyledDecorationsForPass(pi, np, spans, origin, pass_blend, true);
            }
        }
    }
};

test "FrameCompiler batches primitives, merges same-state draws, and tessellates concave paths" {
    const gpa = std.testing.allocator;

    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();
    var glyph_atlas = nfont.GlyphAtlas.init(gpa);
    defer glyph_atlas.deinit();
    var grad_atlas = GradientAtlas.init(gpa);
    defer grad_atlas.deinit();

    const DummyHooks = struct {
        fn ensureTex(_: *anyopaque, _: canvas.Texture) ?*anyopaque {
            return null;
        }
        fn stageExt(_: *anyopaque, _: ext.ExternalFrame) ?[]const u8 {
            return null;
        }
    };
    var dummy_ctx: u8 = 0;
    const hooks = BackendHooks{
        .ctx = &dummy_ctx,
        .ensureTexture = DummyHooks.ensureTex,
        .stageExternalRgba = DummyHooks.stageExt,
    };

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 300, .h = 200 };
    var pb = canvas.PathBuilder.init(gpa);
    defer pb.deinit();
    try pb.moveTo(.{ .x = 20, .y = 20 });
    try pb.cubicTo(.{ .x = 60, .y = 0 }, .{ .x = 100, .y = 80 }, .{ .x = 140, .y = 20 });
    try pb.lineTo(.{ .x = 140, .y = 90 });
    try pb.lineTo(.{ .x = 20, .y = 90 });
    try pb.close();
    var path = try pb.build();
    defer path.release();

    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.hex(0x112233));
    try rec.fillRoundedRect(.{ .x = 10, .y = 10, .w = 80, .h = 40 }, geom.CornerRadii.all(8), geom.Color.hex(0x336699));
    try rec.fillPath(path, geom.Color.hex(0x00FF88));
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

    fc.reset();
    try fc.compileTile(&plan, .{
        .render_x = 0,
        .render_y = 0,
        .render_w = 300,
        .render_h = 200,
        .copy_x = 0,
        .copy_y = 0,
        .copy_w = 300,
        .copy_h = 200,
    }, 1, 1, null, &glyph_atlas, &grad_atlas, hooks);

    // All three untextured SrcOver draws merge into a single GPU draw batch!
    try std.testing.expectEqual(@as(usize, 1), fc.cmds.items.len);
    try std.testing.expect(fc.verts.items.len > 18);

    // Subtree early-out culling: a tile completely outside DisplayList cull_bounds emits 0 draws.
    fc.reset();
    try fc.compileTile(&plan, .{
        .render_x = 800,
        .render_y = 800,
        .render_w = 64,
        .render_h = 64,
        .copy_x = 800,
        .copy_y = 800,
        .copy_w = 64,
        .copy_h = 64,
    }, 1, 2, null, &glyph_atlas, &grad_atlas, hooks);
    try std.testing.expectEqual(@as(usize, 0), fc.cmds.items.len);
    try std.testing.expectEqual(@as(usize, 0), fc.verts.items.len);
}

test "R1-M1: emitFillPath handles >256 active crossing edges in a single scanband without dropping spans" {
    const gpa = std.testing.allocator;

    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();
    var glyph_atlas = nfont.GlyphAtlas.init(gpa);
    defer glyph_atlas.deinit();
    var grad_atlas = GradientAtlas.init(gpa);
    defer grad_atlas.deinit();

    const DummyHooks = struct {
        fn ensureTex(_: *anyopaque, _: canvas.Texture) ?*anyopaque {
            return null;
        }
        fn stageExt(_: *anyopaque, _: ext.ExternalFrame) ?[]const u8 {
            return null;
        }
    };
    var dummy_ctx: u8 = 0;
    const hooks = BackendHooks{
        .ctx = &dummy_ctx,
        .ensureTexture = DummyHooks.ensureTex,
        .stageExternalRgba = DummyHooks.stageExt,
    };

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 900, .h = 40 };
    var pb = canvas.PathBuilder.init(gpa);
    defer pb.deinit();

    // 140 disjoint vertical bars -> 280 vertical edges crossing every horizontal scanband (exceeding 256).
    var bar: usize = 0;
    while (bar < 140) : (bar += 1) {
        const x0: f32 = 4.0 + @as(f32, @floatFromInt(bar)) * 6.0;
        const x1 = x0 + 3.0;
        try pb.moveTo(.{ .x = x0, .y = 5 });
        try pb.lineTo(.{ .x = x1, .y = 5 });
        try pb.lineTo(.{ .x = x1, .y = 35 });
        try pb.lineTo(.{ .x = x0, .y = 35 });
        try pb.close();
    }
    var path = try pb.build();
    defer path.release();

    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillPath(path, geom.Color.rgba(1, 1, 1, 1));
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

    fc.reset();
    try fc.compileTile(&plan, .{
        .render_x = 0,
        .render_y = 0,
        .render_w = 900,
        .render_h = 40,
        .copy_x = 0,
        .copy_y = 0,
        .copy_w = 900,
        .copy_h = 40,
    }, 1, 1, null, &glyph_atlas, &grad_atlas, hooks);

    // Bar #139 sits at x=[838..841]; verify opaque interior vertices were emitted past x=838.
    var max_opaque_x: f32 = 0;
    for (fc.verts.items) |v| {
        if (v.color[3] > 0.99) max_opaque_x = @max(max_opaque_x, v.pos[0]);
    }
    try std.testing.expect(max_opaque_x > 839.0);
}

test "PathTessCache: reuses fill/stroke tessellation across frames with translation shift and OOM safety" {
    const gpa = std.testing.allocator;

    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();
    var glyph_atlas = nfont.GlyphAtlas.init(gpa);
    defer glyph_atlas.deinit();
    var grad_atlas = GradientAtlas.init(gpa);
    defer grad_atlas.deinit();

    const DummyHooks = struct {
        fn ensureTex(_: *anyopaque, _: canvas.Texture) ?*anyopaque {
            return null;
        }
        fn stageExt(_: *anyopaque, _: ext.ExternalFrame) ?[]const u8 {
            return null;
        }
    };
    var dummy_ctx: u8 = 0;
    const hooks = BackendHooks{
        .ctx = &dummy_ctx,
        .ensureTexture = DummyHooks.ensureTex,
        .stageExternalRgba = DummyHooks.stageExt,
    };

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 400, .h = 300 };
    var pb = canvas.PathBuilder.init(gpa);
    defer pb.deinit();
    try pb.moveTo(.{ .x = 20, .y = 20 });
    try pb.lineTo(.{ .x = 90, .y = 30 });
    try pb.lineTo(.{ .x = 70, .y = 80 });
    try pb.close();
    var path = try pb.build();
    defer path.release();

    var rec1 = canvas.Recorder.init(gpa, vp);
    defer rec1.deinit();
    try rec1.fillPath(path, geom.Color.hex(0x3B82F6));
    try rec1.strokePathStyled(path, geom.Color.hex(0xF8FAFC), .{ .width = 3.0, .dash = &.{ 8, 4 } });
    var dl1 = try rec1.finish();
    defer dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var plan: compositor.CompositePlan = .{};
    defer plan.deinit(gpa);

    const tile = compositor.TileRects{
        .render_x = 0,
        .render_y = 0,
        .render_w = 400,
        .render_h = 300,
        .copy_x = 0,
        .copy_y = 0,
        .copy_w = 400,
        .copy_h = 300,
    };

    // Frame 1: populate PathTessCache (1 fill + 1 dashed stroke = 2 entries)
    const root1 = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root1, 1, .{ .dl = dl1, .local_bounds = vp, .dl_gen = 1 });
    const d1 = try tracker.compute(gpa, &tree, vp);
    try plan.buildInto(gpa, &tree, d1, vp, 1.0);
    fc.reset();
    try fc.compileTile(&plan, tile, 1, 1, null, &glyph_atlas, &grad_atlas, hooks);
    try std.testing.expectEqual(@as(usize, 2), fc.path_tess_cache.entries.count());
    const verts_f1 = fc.verts.items.len;
    try std.testing.expect(verts_f1 > 0);
    const first_pos_f1 = fc.verts.items[0].pos;

    // Frame 2: translate by (+25, +15) -> must hit the same 2 cache entries & shift vertices exactly!
    var rec2 = canvas.Recorder.init(gpa, vp);
    defer rec2.deinit();
    try rec2.save();
    try rec2.translate(25, 15);
    try rec2.fillPath(path, geom.Color.hex(0x10B981));
    try rec2.strokePathStyled(path, geom.Color.hex(0xF59E0B), .{ .width = 3.0, .dash = &.{ 8, 4 } });
    try rec2.restore();
    var dl2 = try rec2.finish();
    defer dl2.release();

    tree.clear();
    const root2 = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root2, 1, .{ .dl = dl2, .local_bounds = vp, .dl_gen = 2 });
    const d2 = try tracker.compute(gpa, &tree, vp);
    try plan.buildInto(gpa, &tree, d2, vp, 1.0);
    fc.reset();
    try fc.compileTile(&plan, tile, 1, 2, null, &glyph_atlas, &grad_atlas, hooks);
    try std.testing.expectEqual(@as(usize, 2), fc.path_tess_cache.entries.count());
    try std.testing.expectEqual(verts_f1, fc.verts.items.len);
    try std.testing.expectApproxEqAbs(first_pos_f1[0] + 25.0, fc.verts.items[0].pos[0], 1e-4);
    try std.testing.expectApproxEqAbs(first_pos_f1[1] + 15.0, fc.verts.items[0].pos[1], 1e-4);

    // OOM safety on PathTessCache.put (zero leak when alloc or map put fails)
    var oom_cache: FrameCompiler.PathTessCache = .{};
    defer oom_cache.deinit(gpa);
    var fail_idx: usize = 0;
    while (fail_idx < 4) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        oom_cache.put(failing.allocator(), 0xABCD + fail_idx, fc.verts.items[0..@min(fc.verts.items.len, 12)], 0, 0, vp);
    }
}

test "Issue #45: PathTessCache distinguishes non_zero vs even_odd fill rules for identical path ops" {
    const k_nz = FrameCompiler.hashPathFillKey(0x12345678, .non_zero, geom.Mat2D.identity());
    const k_eo = FrameCompiler.hashPathFillKey(0x12345678, .even_odd, geom.Mat2D.identity());
    try std.testing.expect(k_nz != k_eo);
}

test "FrameCompiler snaps 1:1 axis-aligned glyphs to integer pixels with nearest sampling" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try nfont.ttf.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    const font = try nfont.ttf.TtfFont.parse(ttf_bytes);

    var glyphs = [_]nfont.PositionedGlyph{.{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0.0,
        .baseline_y = 14.0,
        .advance = 10.0,
        .font_size = 16.0,
        .color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
    }};
    var np = nfont.NativeParagraph{
        .gpa = gpa,
        .glyphs = &glyphs,
        .line_lefts = &.{},
        .retained_ct_fonts = &.{},
        .retained_dw_faces = &.{},
        .retained_dw_blobs = &.{},
        .retained_shared_ttfs = &.{},
    };
    var para_inner = canvas.Paragraph.Inner{
        .gpa = gpa,
        .refs = .init(100),
        .text = @constCast("A"),
        .metrics = .{
            .width = 16,
            .max_intrinsic_width = 16,
            .height = 20,
            .alphabetic_baseline = 14,
            .longest_line_width = 16,
            .line_count = 1,
        },
        .lines = &.{},
        .avg_advance = 10,
        .native_para = @ptrCast(&np),
    };
    const para = canvas.Paragraph{ .inner = &para_inner };

    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();
    var glyph_atlas = nfont.GlyphAtlas.init(gpa);
    defer glyph_atlas.deinit();
    var grad_atlas = GradientAtlas.init(gpa);
    defer grad_atlas.deinit();

    const DummyHooks = struct {
        fn ensureTex(_: *anyopaque, _: canvas.Texture) ?*anyopaque {
            return null;
        }
        fn stageExt(_: *anyopaque, _: ext.ExternalFrame) ?[]const u8 {
            return null;
        }
    };
    var dummy: u8 = 0;
    const hooks = BackendHooks{
        .ctx = @ptrCast(&dummy),
        .ensureTexture = DummyHooks.ensureTex,
        .stageExternalRgba = DummyHooks.stageExt,
    };
    const vp = geom.Rect{ .x = 0, .y = 0, .w = 200, .h = 100 };
    const tile = compositor.TileRects{
        .render_x = 0,
        .render_y = 0,
        .render_w = 200,
        .render_h = 100,
        .copy_x = 0,
        .copy_y = 0,
        .copy_w = 200,
        .copy_h = 100,
    };

    // Case 1: Axis-aligned 1:1 CTM with fractional translation -> snapped integer coords + nearest sampling.
    var rec1 = canvas.Recorder.init(gpa, vp);
    defer rec1.deinit();
    try rec1.drawParagraph(para, .{ .x = 10.3, .y = 20.7 });
    var dl1 = try rec1.finish();
    defer dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root1 = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root1, 1, .{ .dl = dl1, .local_bounds = vp, .dl_gen = 1 });
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const d1 = try tracker.compute(gpa, &tree, vp);
    var plan: compositor.CompositePlan = .{};
    defer plan.deinit(gpa);
    try plan.buildInto(gpa, &tree, d1, vp, 1.0);

    fc.reset();
    try fc.compileTile(&plan, tile, 1, 1, null, &glyph_atlas, &grad_atlas, hooks);
    try std.testing.expect(fc.verts.items.len >= 6);
    for (fc.verts.items) |v| {
        try std.testing.expectEqual(@round(v.pos[0]), v.pos[0]);
        try std.testing.expectEqual(@round(v.pos[1]), v.pos[1]);
    }
    var saw_glyph_batch = false;
    for (fc.cmds.items) |cmd| {
        if (cmd.tex_kind == @backingInt(TexKind.glyph_atlas)) {
            saw_glyph_batch = true;
            try std.testing.expectEqual(@as(i32, 1), cmd.sampling_nearest);
        }
    }
    try std.testing.expect(saw_glyph_batch);

    // Case 2: Rotated CTM -> linear sampling.
    var rec2 = canvas.Recorder.init(gpa, vp);
    defer rec2.deinit();
    try rec2.save();
    try rec2.rotateDeg(15.0);
    try rec2.drawParagraph(para, .{ .x = 20.3, .y = 10.7 });
    try rec2.restore();
    var dl2 = try rec2.finish();
    defer dl2.release();

    tree.clear();
    const root2 = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root2, 1, .{ .dl = dl2, .local_bounds = vp, .dl_gen = 2 });
    const d2 = try tracker.compute(gpa, &tree, vp);
    try plan.buildInto(gpa, &tree, d2, vp, 1.0);

    fc.reset();
    try fc.compileTile(&plan, tile, 1, 2, null, &glyph_atlas, &grad_atlas, hooks);
    var saw_rot_batch = false;
    for (fc.cmds.items) |cmd| {
        if (cmd.tex_kind == @backingInt(TexKind.glyph_atlas)) {
            saw_rot_batch = true;
            try std.testing.expectEqual(@as(i32, 0), cmd.sampling_nearest);
        }
    }
    try std.testing.expect(saw_rot_batch);
}

test "FrameCompiler retains steady-state heavy buffers and reclaims spikes/idle on endFrame" {
    const gpa = std.testing.allocator;
    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();

    // Steady-state capacity below warm cap is retained across endFrame.
    try fc.verts.ensureTotalCapacity(gpa, 512);
    const warm_cap = fc.verts.capacity;
    fc.endFrame();
    try std.testing.expectEqual(warm_cap, fc.verts.capacity);

    // Unused oversized spike capacities are reclaimed immediately on endFrame (0-FPS idle safe).
    try fc.verts.ensureTotalCapacity(gpa, 32768);
    try fc.prims.ensureTotalCapacity(gpa, 4096);
    try fc.contour_pts.ensureTotalCapacity(gpa, 8192);
    fc.endFrame();
    try std.testing.expectEqual(@as(usize, 0), fc.verts.capacity);
    try std.testing.expectEqual(@as(usize, 0), fc.prims.capacity);
    try std.testing.expectEqual(@as(usize, 0), fc.contour_pts.capacity);

    // Active heavy frame within MAX_STEADY_VERTS_CAP retains capacity to avoid XZone realloc churn.
    try fc.verts.resize(gpa, FrameCompiler.WARM_VERTS_CAP + 4096);
    const steady_cap = fc.verts.capacity;
    try std.testing.expect(steady_cap <= FrameCompiler.MAX_STEADY_VERTS_CAP);
    fc.endFrame();
    try std.testing.expectEqual(steady_cap, fc.verts.capacity);
    try std.testing.expectEqual(@as(usize, 0), fc.verts.items.len);

    // Once the next frame is light (len <= WARM_VERTS_CAP), endFrame reclaims the oversized buffer.
    fc.endFrame();
    try std.testing.expectEqual(@as(usize, 0), fc.verts.capacity);

    // Explicit trimMemory reclaims retained steady-state buffers immediately.
    try fc.verts.resize(gpa, FrameCompiler.WARM_VERTS_CAP + 4096);
    fc.endFrame();
    try std.testing.expect(fc.verts.capacity > FrameCompiler.WARM_VERTS_CAP);
    fc.trimMemory();
    try std.testing.expectEqual(@as(usize, 0), fc.verts.capacity);
}

test "buildScanbandEdgesAndSlabs caps micro-slab explosion on stroked curved icons" {
    const gpa = std.testing.allocator;
    var fc = FrameCompiler.init(gpa);
    defer fc.deinit();

    // 16x16 logical px circle (32x32 physical px at 2x DPR) stroked with round cap/join.
    const k: f32 = 8.0 * 0.55228475;
    const ops = [_]canvas.PathOp{
        .{ .move_to = .{ .x = 10.0, .y = 2.0 } },
        .{ .cubic_to = .{ .c1 = .{ .x = 10.0 + k, .y = 2.0 }, .c2 = .{ .x = 18.0, .y = 10.0 - k }, .to = .{ .x = 18.0, .y = 10.0 } } },
        .{ .cubic_to = .{ .c1 = .{ .x = 18.0, .y = 10.0 + k }, .c2 = .{ .x = 10.0 + k, .y = 18.0 }, .to = .{ .x = 10.0, .y = 18.0 } } },
        .{ .cubic_to = .{ .c1 = .{ .x = 10.0 - k, .y = 18.0 }, .c2 = .{ .x = 2.0, .y = 10.0 + k }, .to = .{ .x = 2.0, .y = 10.0 } } },
        .{ .cubic_to = .{ .c1 = .{ .x = 2.0, .y = 10.0 - k }, .c2 = .{ .x = 10.0 - k, .y = 2.0 }, .to = .{ .x = 10.0, .y = 2.0 } } },
        .close,
    };
    const ctm = geom.Mat2D{ .a = 2.0, .b = 0.0, .c = 0.0, .d = 2.0, .tx = 0.0, .ty = 0.0 };
    const bb = try fc.buildStrokeOutlineScreenContours(&ops, ctm, 1.75, .round, .round, 4.0, &.{}, 0.0);
    try fc.emitCurrentContoursBatch(bb, .{ 1, 1, 1, 1 }, .{ 0, 0, 64, 64 }, -1, .src_over, .non_zero);

    // Bounded to ~1px scanlines (~36 slabs * <=2 spans * 18 verts ~= 1300 verts), never multi-thousand micro-slabs.
    try std.testing.expect(fc.verts.items.len > 0);
    try std.testing.expect(fc.verts.items.len <= 2400);
}

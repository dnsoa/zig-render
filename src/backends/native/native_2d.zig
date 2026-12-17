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
};

pub const BlendKind = enum(i32) {
    src_over = 0,
    dst_out = 1,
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
    _pad: u32 = 0,
};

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
    pixels: []u8 = &.{},

    pub fn init(gpa: std.mem.Allocator) GradientAtlas {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *GradientAtlas) void {
        if (self.pixels.len > 0) self.gpa.free(self.pixels);
        self.* = .{ .gpa = self.gpa };
    }

    pub fn resetForFrame(self: *GradientAtlas) void {
        self.row_count = 0;
    }

    pub fn addRamp(
        self: *GradientAtlas,
        stops: []const geom.GradientStop,
        out_grew_old_h: *?u32,
    ) !?f32 {
        out_grew_old_h.* = null;
        if (stops.len < 2) return null;
        if (self.row_count >= MAX_GRAD_ROWS) return null;

        if (self.row_count >= self.height) {
            const old_h = self.height;
            const new_h: u32 = if (old_h == 0) INITIAL_GRAD_ROWS else @min(MAX_GRAD_ROWS, old_h * 2);
            const new_buf = try self.gpa.alloc(u8, @as(usize, GRAD_RAMP_WIDTH) * @as(usize, new_h) * 4);
            @memset(new_buf, 0);
            if (self.pixels.len > 0) {
                @memcpy(new_buf[0..self.pixels.len], self.pixels);
                self.gpa.free(self.pixels);
                out_grew_old_h.* = old_h;
            }
            self.pixels = new_buf;
            self.height = new_h;
        }

        var local_stops: [32]geom.GradientStop = undefined;
        const n = @min(stops.len, local_stops.len);
        for (stops[0..n], 0..) |s, i| {
            local_stops[i] = .{
                .offset = std.math.clamp(s.offset, 0.0, 1.0),
                .color = s.color,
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
        const row_bytes = self.pixels[@as(usize, row) * @as(usize, GRAD_RAMP_WIDTH) * 4 ..][0 .. GRAD_RAMP_WIDTH * 4];

        var x: u32 = 0;
        while (x < GRAD_RAMP_WIDTH) : (x += 1) {
            const t = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(GRAD_RAMP_WIDTH - 1));
            var c = local_stops[n - 1].color;
            if (t <= local_stops[0].offset) {
                c = local_stops[0].color;
            } else {
                var k: usize = 0;
                while (k + 1 < n) : (k += 1) {
                    const s0 = local_stops[k];
                    const s1 = local_stops[k + 1];
                    if (t <= s1.offset) {
                        const span = s1.offset - s0.offset;
                        const u = if (span > 1e-6) std.math.clamp((t - s0.offset) / span, 0.0, 1.0) else 0.0;
                        c = .{
                            .r = s0.color.r + (s1.color.r - s0.color.r) * u,
                            .g = s0.color.g + (s1.color.g - s0.color.g) * u,
                            .b = s0.color.b + (s1.color.b - s0.color.b) * u,
                            .a = s0.color.a + (s1.color.a - s0.color.a) * u,
                        };
                        break;
                    }
                }
            }
            const a = std.math.clamp(c.a, 0.0, 1.0);
            const r = std.math.clamp(c.r, 0.0, 1.0) * a;
            const g = std.math.clamp(c.g, 0.0, 1.0) * a;
            const b = std.math.clamp(c.b, 0.0, 1.0) * a;
            const off = @as(usize, x) * 4;
            row_bytes[off + 0] = @intFromFloat(@round(r * 255.0));
            row_bytes[off + 1] = @intFromFloat(@round(g * 255.0));
            row_bytes[off + 2] = @intFromFloat(@round(b * 255.0));
            row_bytes[off + 3] = @intFromFloat(@round(a * 255.0));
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

pub const BackendHooks = struct {
    ctx: *anyopaque,
    /// Ensure a static `canvas.Texture` has an uploaded GPU handle (`Texture.Inner.native_tex`).
    ensureTexture: *const fn (ctx: *anyopaque, tex: canvas.Texture) ?*anyopaque,
    /// Stage an `.inline_dl` `ExternalFrame` into an engine-owned RGBA8 slice valid until end of frame.
    stageExternalRgba: *const fn (ctx: *anyopaque, frame: ext.ExternalFrame) ?[]const u8,
};

// ---- Frame Command Compiler (`CompositePlan` + `DisplayList` -> GPU Buffers) -

const MAX_LAYER_DEPTH: u32 = 8;
const MAX_DL_RECURSION: u32 = 32;

const State = struct {
    ctm: geom.Mat2D,
    scissor: [4]i32,
    clip_idx: i32,
    opacity: f32,
    has_layer: bool = false,
    layer_rect_px: [4]i32 = .{ 0, 0, 0, 0 },
    layer_alpha: f32 = 1.0,
    parent_scissor: [4]i32 = .{ 0, 0, 0, 0 },
    parent_clip_idx: i32 = -1,
};

const DirectedEdge = struct {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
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

    // Reusable scratch buffers for path flattening & scanband tessellation (0 steady-state allocs).
    contour_pts: std.ArrayListUnmanaged(geom.Point) = .empty,
    contours: std.ArrayListUnmanaged(ContourSpan) = .empty,
    path_edges: std.ArrayListUnmanaged(DirectedEdge) = .empty,
    slab_ys: std.ArrayListUnmanaged(f32) = .empty,
    active_edges: std.ArrayListUnmanaged(ActiveSpanEdge) = .empty,

    layer_depth: u32 = 0,
    active_target_bounds: [4]i32 = .{ 0, 0, 0, 0 },

    pub fn init(gpa: std.mem.Allocator) FrameCompiler {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *FrameCompiler) void {
        for (self.owned_transient_bufs.items) |buf| self.gpa.free(buf);
        self.owned_transient_bufs.deinit(self.gpa);
        self.verts.deinit(self.gpa);
        self.prims.deinit(self.gpa);
        self.clips.deinit(self.gpa);
        self.cmds.deinit(self.gpa);
        self.transients.deinit(self.gpa);
        self.states.deinit(self.gpa);
        self.contour_pts.deinit(self.gpa);
        self.contours.deinit(self.gpa);
        self.path_edges.deinit(self.gpa);
        self.slab_ys.deinit(self.gpa);
        self.active_edges.deinit(self.gpa);
    }

    pub fn reset(self: *FrameCompiler) void {
        for (self.owned_transient_bufs.items) |buf| self.gpa.free(buf);
        self.owned_transient_bufs.clearRetainingCapacity();
        self.verts.clearRetainingCapacity();
        self.prims.clearRetainingCapacity();
        self.clips.clearRetainingCapacity();
        self.cmds.clearRetainingCapacity();
        self.transients.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.layer_depth = 0;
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
        self.layer_depth = 0;
        self.active_target_bounds = root_scissor;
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
                        .inline_dl => {
                            if (ext_reg) |reg| {
                                if (reg.acquireForPresent(es.cmd.stream, window_id, frame_seq)) |acq| {
                                    try self.emitInlineExternalFrame(acq.frame, es.cmd, hooks);
                                }
                            }
                        },
                    }
                },
            }
        }

        while (self.states.items.len > 1) {
            try self.popState();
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
            .has_layer = true,
            .layer_rect_px = layer_px,
            .layer_alpha = alpha * cur.opacity,
            .parent_scissor = cur.scissor,
            .parent_clip_idx = cur.clip_idx,
        });
    }

    fn popState(self: *FrameCompiler) !void {
        if (self.states.items.len <= 1) return;
        const popped = self.states.pop().?;
        if (!popped.has_layer) return;

        if (self.layer_depth > 0) self.layer_depth -= 1;
        // Restore active_target_bounds to the enclosing layer (or root tile).
        var restored_bounds = self.states.items[0].scissor;
        var si = self.states.items.len;
        while (si > 0) {
            si -= 1;
            if (self.states.items[si].has_layer) {
                restored_bounds = self.states.items[si].layer_rect_px;
                break;
            }
        }
        self.active_target_bounds = restored_bounds;

        const r = popped.layer_rect_px;
        const x0: f32 = @floatFromInt(r[0]);
        const y0: f32 = @floatFromInt(r[1]);
        const x1: f32 = @floatFromInt(r[0] + r[2]);
        const y1: f32 = @floatFromInt(r[1] + r[3]);

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.tex_rgba),
            .clip_idx = popped.parent_clip_idx,
            .px_scale = 1.0,
            .flags = 1, // premultiplied offscreen layer
            .color0 = .{ 1, 1, 1, std.math.clamp(popped.layer_alpha, 0.0, 1.0) },
        });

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
            .scissor = popped.parent_scissor,
            .rect_px = r,
            .clip_idx = popped.parent_clip_idx,
            .aux_prim_first_vert = first_v,
            .aux_prim_vert_count = 6,
        });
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
        const save_floor = self.states.items.len;

        for (inner.ops) |op| {
            switch (op) {
                .save => {
                    var next = self.curState().*;
                    next.has_layer = false;
                    try self.states.append(self.gpa, next);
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
                .clip_rect => |cr| {
                    try self.applyClipRRect(.{ .rect = cr });
                },
                .clip_rrect => |rr| {
                    try self.applyClipRRect(rr);
                },
                .draw_paint => |col| {
                    try self.emitDrawPaint(col);
                },
                .fill_rect => |fr| {
                    try self.emitRRectFill(.{ .rect = fr.rect }, fr.color, .src_over);
                },
                .fill_rrect => |frr| {
                    try self.emitRRectFill(frr.rrect, frr.color, .src_over);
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
                .fill_radial_gradient => |rg| {
                    const end_idx = @min(@as(usize, rg.stops_off) + @as(usize, rg.stops_len), inner.grad_stops.len);
                    if (end_idx > rg.stops_off + 1) {
                        try self.emitRadialGradient(rg.rrect, rg.center, rg.radius, inner.grad_stops[rg.stops_off..end_idx], grad_atlas);
                    }
                },
                .box_shadow => |bs| {
                    try self.emitBoxShadow(bs);
                },
                .backdrop_filter => |bf| {
                    try self.emitBackdropFilter(bf);
                },
                .draw_line => |ln| {
                    try self.emitLine(ln.p0, ln.p1, ln.color, ln.width);
                },
                .fill_path => |fp| {
                    try self.emitFillPath(fp.path, fp.color);
                },
                .stroke_path => |sp| {
                    try self.emitStrokePath(sp.path, sp.color, sp.width);
                },
                .draw_texture => |dt| {
                    try self.emitDrawTexture(dt.tex, dt.src, dt.dst, dt.tex_w, dt.tex_h, dt.sampling, hooks);
                },
                .draw_paragraph => |dp| {
                    try self.emitDrawParagraph(dp.para, dp.origin, glyph_atlas);
                },
                .draw_external_texture => |ec| {
                    if (ext_reg) |reg| {
                        if (reg.acquireForPresent(ec.stream, window_id, frame_seq)) |acq| {
                            try self.emitInlineExternalFrame(acq.frame, ec, hooks);
                        }
                    }
                },
                .draw_display_list => |dd| {
                    if (!dd.child.valid() or dd.opacity <= 0.001) continue;
                    const clamped_op = std.math.clamp(dd.opacity, 0.0, 1.0);
                    var translated = self.curState().*;
                    translated.has_layer = false;
                    translated.ctm = translated.ctm.translate(dd.offset.x, dd.offset.y);
                    try self.states.append(self.gpa, translated);

                    if (clamped_op < 0.999 and dd.child.opCount() > 1 and dd.bounds.isValid()) {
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

        while (self.states.items.len > save_floor) {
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

        if (self.cmds.items.len > 0) {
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
        const pm = premulColor(color, cur.opacity);
        if (pm[3] <= 0.0005) return;

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = cur.clip_idx,
            .px_scale = 1.0,
            .color0 = pm,
        });

        const x0: f32 = @floatFromInt(cur.scissor[0]);
        const y0: f32 = @floatFromInt(cur.scissor[1]);
        const x1: f32 = @floatFromInt(cur.scissor[0] + cur.scissor[2]);
        const y1: f32 = @floatFromInt(cur.scissor[1] + cur.scissor[3]);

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
        try self.appendBatchVerts(.src_over, .none, null, 0, .linear, cur.scissor, first_v, 6);
    }

    fn emitRRectFill(self: *FrameCompiler, rr: geom.RRect, color: geom.Color, blend: BlendKind) !void {
        const cur = self.curState().*;
        if (!rr.rect.isValid()) return;
        const pm = if (blend == .dst_out) [4]f32{ 0, 0, 0, 1 } else premulColor(color, cur.opacity);
        if (pm[3] <= 0.0005) return;

        const pxs = localPxScale(cur.ctm);
        const pad = 1.5 * pxs;
        try self.emitLocalQuadBatch(
            rr.rect.expand(pad),
            .{
                .kind = @backingInt(PrimKind.rrect_fill),
                .clip_idx = cur.clip_idx,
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
            blend,
            .none,
            null,
            0,
            .linear,
        );
    }

    fn emitRRectStroke(self: *FrameCompiler, rr: geom.RRect, color: geom.Color, width: f32) !void {
        const cur = self.curState().*;
        if (!rr.rect.isValid() or width <= 0.01) return;
        const pm = premulColor(color, cur.opacity);
        if (pm[3] <= 0.0005) return;

        const pxs = localPxScale(cur.ctm);
        const pad = width * 0.5 + 1.5 * pxs;
        try self.emitLocalQuadBatch(
            rr.rect.expand(pad),
            .{
                .kind = @backingInt(PrimKind.rrect_stroke),
                .clip_idx = cur.clip_idx,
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
            .src_over,
            .none,
            null,
            0,
            .linear,
        );
    }

    fn rescaleGradPrimsOnGrow(self: *FrameCompiler, old_h: u32, new_h: u32) void {
        if (old_h == 0 or new_h == 0 or old_h == new_h) return;
        const ratio = @as(f32, @floatFromInt(old_h)) / @as(f32, @floatFromInt(new_h));
        for (self.prims.items) |*p| {
            if (p.kind == @backingInt(PrimKind.linear_grad) or p.kind == @backingInt(PrimKind.radial_grad)) {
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
        if (!rr.rect.isValid() or cur.opacity <= 0.001) return;
        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRamp(stops, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const pxs = localPxScale(cur.ctm);
        try self.emitLocalQuadBatch(
            rr.rect.expand(1.5 * pxs),
            .{
                .kind = @backingInt(PrimKind.linear_grad),
                .clip_idx = cur.clip_idx,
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
            .src_over,
            .grad_atlas,
            null,
            0,
            .linear,
        );
    }

    fn emitRadialGradient(
        self: *FrameCompiler,
        rr: geom.RRect,
        center: geom.Point,
        radius: f32,
        stops: []const geom.GradientStop,
        grad_atlas: *GradientAtlas,
    ) !void {
        const cur = self.curState().*;
        if (!rr.rect.isValid() or radius <= 0 or cur.opacity <= 0.001) return;
        var grew: ?u32 = null;
        const v_coord = (try grad_atlas.addRamp(stops, &grew)) orelse return;
        if (grew) |oh| self.rescaleGradPrimsOnGrow(oh, grad_atlas.height);

        const pxs = localPxScale(cur.ctm);
        try self.emitLocalQuadBatch(
            rr.rect.expand(1.5 * pxs),
            .{
                .kind = @backingInt(PrimKind.radial_grad),
                .clip_idx = cur.clip_idx,
                .px_scale = pxs,
                .rect = .{ rr.rect.x, rr.rect.y, rr.rect.w, rr.rect.h },
                .radii = .{
                    @max(0.0, rr.radii.top_left),
                    @max(0.0, rr.radii.top_right),
                    @max(0.0, rr.radii.bottom_right),
                    @max(0.0, rr.radii.bottom_left),
                },
                .p0 = .{ center.x, center.y, radius, 0 },
                .p1 = .{ cur.opacity, v_coord, 0, 0 },
            },
            .src_over,
            .grad_atlas,
            null,
            0,
            .linear,
        );
    }

    fn emitBoxShadow(self: *FrameCompiler, s: canvas.BoxShadow) !void {
        const cur = self.curState().*;
        if (!s.rect.isValid() or s.color.a <= 0.001) return;
        const pm = premulColor(s.color, cur.opacity);
        if (pm[3] <= 0.0005) return;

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
            const pad = sigma * 3.0 + 2.0 * pxs;
            try self.emitLocalQuadBatch(
                shadow_rect.expand(pad),
                .{
                    .kind = @backingInt(PrimKind.box_shadow),
                    .clip_idx = cur.clip_idx,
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
                .src_over,
                .none,
                null,
                0,
                .linear,
            );
        } else {
            const iw = s.rect.w - 2.0 * s.spread;
            const ih = s.rect.h - 2.0 * s.spread;
            if (iw <= 0 or ih <= 0) {
                return self.emitRRectFill(.{ .rect = s.rect, .radii = s.radii }, s.color, .src_over);
            }
            const inner_rect = geom.Rect{
                .x = s.rect.x + s.offset.x + s.spread,
                .y = s.rect.y + s.offset.y + s.spread,
                .w = iw,
                .h = ih,
            };
            const ir_radii = inflateRadii(s.radii, -s.spread);
            try self.emitLocalQuadBatch(
                s.rect.expand(1.5 * pxs),
                .{
                    .kind = @backingInt(PrimKind.box_shadow),
                    .clip_idx = cur.clip_idx,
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
                .src_over,
                .none,
                null,
                0,
                .linear,
            );
        }
    }

    fn emitBackdropFilter(self: *FrameCompiler, bf: geom.BackdropFilter) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !bf.rect.isValid()) return;
        const op = std.math.clamp(bf.opacity * cur.opacity, 0.0, 1.0);
        if (op <= 0.001) return;
        const raw_sigma = if (std.math.isNan(bf.blur_sigma)) @as(f32, 0.0) else bf.blur_sigma;
        if (raw_sigma <= 0.01 and bf.tint.a <= 0.001) return;

        if (raw_sigma <= 0.01) {
            return self.emitRRectFill(
                .{ .rect = bf.rect, .radii = bf.radii },
                .{ .r = bf.tint.r, .g = bf.tint.g, .b = bf.tint.b, .a = bf.tint.a * bf.opacity },
                .src_over,
            );
        }

        const raw_scale = cur.ctm.maxAxisScale();
        const scale = if (std.math.isFinite(raw_scale) and raw_scale > 0) raw_scale else 1.0;
        const sigma_px = std.math.clamp(std.math.clamp(raw_sigma, 0.0, 16.0) * @min(scale, 4.0), 0.0, 16.0);
        const halo_px = @ceil(sigma_px * 3.0) + 2.0;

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

        const blur_prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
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
        });

        const first_v: u32 = @intCast(self.verts.items.len);
        const white = [4]f32{ 1, 1, 1, 1 };
        try self.emitQuadScreenVerts(
            p0,
            p1,
            p2,
            p3,
            .{ x0, y0 },
            .{ x1, y0 },
            .{ x1, y1 },
            .{ x0, y1 },
            white,
            blur_prim_idx,
        );
        var aux_v_count: u32 = 6;

        if (bf.tint.a > 0.001) {
            const tint_pm = premulColor(bf.tint, op);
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
            .scissor = cur.scissor,
            .rect_px = sample_px,
            .clip_idx = cur.clip_idx,
            .params = .{ op, sigma_px, 0, 0 },
            .aux_prim_first_vert = first_v,
            .aux_prim_vert_count = aux_v_count,
        });
    }

    fn emitLine(self: *FrameCompiler, p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32) !void {
        const cur = self.curState().*;
        if (width <= 0.01) return;
        const pm = premulColor(color, cur.opacity);
        if (pm[3] <= 0.0005) return;

        const pxs = localPxScale(cur.ctm);
        const hw = width * 0.5;
        const pad = hw + 1.5 * pxs;
        const min_x = @min(p0.x, p1.x) - pad;
        const min_y = @min(p0.y, p1.y) - pad;
        const max_x = @max(p0.x, p1.x) + pad;
        const max_y = @max(p0.y, p1.y) + pad;

        try self.emitLocalQuadBatch(
            .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y },
            .{
                .kind = @backingInt(PrimKind.line_capsule),
                .clip_idx = cur.clip_idx,
                .px_scale = pxs,
                .color0 = pm,
                .p0 = .{ p0.x, p0.y, p1.x, p1.y },
                .p1 = .{ hw, 0, 0, 0 },
            },
            .src_over,
            .none,
            null,
            0,
            .linear,
        );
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
        return .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };
    }

    fn emitFillPath(self: *FrameCompiler, path: canvas.Path, color: geom.Color) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0) return;
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;
        const pm = premulColor(color, cur.opacity);
        if (pm[3] <= 0.0005) return;

        const bb = try self.flattenPathToScreenContours(pi.ops, cur.ctm);
        if (self.contours.items.len == 0 or bb.w <= 0.01 or bb.h <= 0.01) return;
        const vis = intersectScissor(cur.scissor, rectToScissor(bb.expand(2.0), cur.scissor));
        if (vis[2] <= 0 or vis[3] <= 0) return;

        self.path_edges.clearRetainingCapacity();
        for (self.contours.items) |c| {
            if (c.len < 3 and !c.closed) continue;
            const pts = self.contour_pts.items[c.start .. c.start + c.len];
            var i: usize = 0;
            while (i < pts.len) : (i += 1) {
                const a = pts[i];
                const b = pts[(i + 1) % pts.len];
                if (@abs(b.y - a.y) < 1e-4) continue;
                if (a.y < b.y) {
                    try self.path_edges.append(self.gpa, .{ .x0 = a.x, .y0 = a.y, .x1 = b.x, .y1 = b.y, .winding = 1 });
                } else {
                    try self.path_edges.append(self.gpa, .{ .x0 = b.x, .y0 = b.y, .x1 = a.x, .y1 = a.y, .winding = -1 });
                }
            }
        }
        if (self.path_edges.items.len < 2) return;

        self.slab_ys.clearRetainingCapacity();
        const sc_y0: f32 = @floatFromInt(vis[1]);
        const sc_y1: f32 = @floatFromInt(vis[1] + vis[3]);

        if (self.path_edges.items.len <= 192) {
            for (self.path_edges.items) |e| {
                if (e.y0 >= sc_y0 - 1.0 and e.y0 <= sc_y1 + 1.0) try self.slab_ys.append(self.gpa, e.y0);
                if (e.y1 >= sc_y0 - 1.0 and e.y1 <= sc_y1 + 1.0) try self.slab_ys.append(self.gpa, e.y1);
            }
            try self.slab_ys.append(self.gpa, @max(bb.y, sc_y0));
            try self.slab_ys.append(self.gpa, @min(bb.y + bb.h, sc_y1));

            // Add pairwise edge-edge intersection Ys so self-intersecting / concave crossings split cleanly.
            for (self.path_edges.items, 0..) |e1, i| {
                for (self.path_edges.items[i + 1 ..]) |e2| {
                    const y_lo = @max(e1.y0, e2.y0);
                    const y_hi = @min(e1.y1, e2.y1);
                    if (y_hi <= y_lo + 1e-4) continue;
                    const s1 = (e1.x1 - e1.x0) / (e1.y1 - e1.y0);
                    const s2 = (e2.x1 - e2.x0) / (e2.y1 - e2.y0);
                    if (@abs(s1 - s2) < 1e-6) continue;
                    const x1_lo = e1.x0 + (y_lo - e1.y0) * s1;
                    const x2_lo = e2.x0 + (y_lo - e2.y0) * s2;
                    const dy = (x2_lo - x1_lo) / (s1 - s2);
                    const y_hit = y_lo + dy;
                    if (y_hit > y_lo + 1e-4 and y_hit < y_hi - 1e-4 and y_hit >= sc_y0 and y_hit <= sc_y1) {
                        try self.slab_ys.append(self.gpa, y_hit);
                    }
                }
            }
            std.mem.sort(f32, self.slab_ys.items, {}, std.sort.asc(f32));
        } else {
            // Dense SVG fallback: 1px horizontal scanbands bounded strictly to visible height.
            var y = @floor(@max(bb.y, sc_y0));
            const y_end = @ceil(@min(bb.y + bb.h, sc_y1));
            while (y <= y_end) : (y += 1.0) {
                try self.slab_ys.append(self.gpa, y);
            }
        }

        if (self.slab_ys.items.len < 2) return;

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.solid_tri),
            .clip_idx = cur.clip_idx,
            .px_scale = 1.0,
            .color0 = pm,
        });
        const first_v: u32 = @intCast(self.verts.items.len);
        const zero_col = [4]f32{ 0, 0, 0, 0 };

        var yi: usize = 0;
        while (yi + 1 < self.slab_ys.items.len) : (yi += 1) {
            const y0 = self.slab_ys.items[yi];
            const y1 = self.slab_ys.items[yi + 1];
            const h = y1 - y0;
            if (h < 1e-4) continue;
            if (y1 <= sc_y0 or y0 >= sc_y1) continue;
            const y_mid = (y0 + y1) * 0.5;

            self.active_edges.clearRetainingCapacity();
            for (self.path_edges.items) |e| {
                if (y_mid >= e.y0 and y_mid < e.y1) {
                    const inv_eh = 1.0 / (e.y1 - e.y0);
                    const xt = e.x0 + (y0 - e.y0) * (e.x1 - e.x0) * inv_eh;
                    const xb = e.x0 + (y1 - e.y0) * (e.x1 - e.x0) * inv_eh;
                    try self.active_edges.append(self.gpa, .{
                        .xt = xt,
                        .xb = xb,
                        .xmid = (xt + xb) * 0.5,
                        .winding = e.winding,
                    });
                }
            }
            if (self.active_edges.items.len < 2) continue;

            std.mem.sort(ActiveSpanEdge, self.active_edges.items, {}, struct {
                fn less(_: void, lhs: ActiveSpanEdge, rhs: ActiveSpanEdge) bool {
                    return lhs.xmid < rhs.xmid;
                }
            }.less);

            var w_acc: i32 = 0;
            var left_e: ActiveSpanEdge = undefined;
            for (self.active_edges.items) |ae| {
                const prev = w_acc;
                w_acc += ae.winding;
                if (prev == 0 and w_acc != 0) {
                    left_e = ae;
                } else if (prev != 0 and w_acc == 0) {
                    const right_e = ae;
                    const slope_l = (left_e.xb - left_e.xt) / h;
                    const slope_r = (right_e.xb - right_e.xt) / h;
                    const aa_l = @min(2.5, 0.5 * @sqrt(1.0 + slope_l * slope_l));
                    const aa_r = @min(2.5, 0.5 * @sqrt(1.0 + slope_r * slope_r));

                    const span_top = right_e.xt - left_e.xt;
                    const span_bot = right_e.xb - left_e.xb;

                    if (span_top > aa_l + aa_r and span_bot > aa_l + aa_r) {
                        // Left AA skirt (0 -> pm)
                        try self.emitTrapezoid(y0, y1, left_e.xt - aa_l, left_e.xt + aa_l, left_e.xb - aa_l, left_e.xb + aa_l, zero_col, pm, prim_idx);
                        // Solid non-overlapping interior (pm -> pm)
                        try self.emitTrapezoid(y0, y1, left_e.xt + aa_l, right_e.xt - aa_r, left_e.xb + aa_l, right_e.xb - aa_r, pm, pm, prim_idx);
                        // Right AA skirt (pm -> 0)
                        try self.emitTrapezoid(y0, y1, right_e.xt - aa_r, right_e.xt + aa_r, right_e.xb - aa_r, right_e.xb + aa_r, pm, zero_col, prim_idx);
                    } else {
                        // Sub-pixel / narrow tip: emit center-peaked soft trapezoid without overdraw.
                        const mid_t = (left_e.xt + right_e.xt) * 0.5;
                        const mid_b = (left_e.xb + right_e.xb) * 0.5;
                        const cov = std.math.clamp(@max(span_top, span_bot) / @max(aa_l + aa_r, 1.0), 0.0, 1.0);
                        const peak = [4]f32{ pm[0] * cov, pm[1] * cov, pm[2] * cov, pm[3] * cov };
                        try self.emitTrapezoid(y0, y1, left_e.xt - aa_l, mid_t, left_e.xb - aa_l, mid_b, zero_col, peak, prim_idx);
                        try self.emitTrapezoid(y0, y1, mid_t, right_e.xt + aa_r, mid_b, right_e.xb + aa_r, peak, zero_col, prim_idx);
                    }
                }
            }
        }

        const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - first_v;
        if (emitted > 0) {
            try self.appendBatchVerts(.src_over, .none, null, 0, .linear, cur.scissor, first_v, emitted);
        }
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
        if (xt_r <= xt_l + 1e-4 and xb_r <= xb_l + 1e-4) return;
        const uv = [2]f32{ 0, 0 };
        try self.verts.appendSlice(self.gpa, &.{
            .{ .pos = .{ xt_l, y0 }, .uv = uv, .color = col_l, .prim_idx = prim_idx },
            .{ .pos = .{ xt_r, y0 }, .uv = uv, .color = col_r, .prim_idx = prim_idx },
            .{ .pos = .{ xb_r, y1 }, .uv = uv, .color = col_r, .prim_idx = prim_idx },
            .{ .pos = .{ xt_l, y0 }, .uv = uv, .color = col_l, .prim_idx = prim_idx },
            .{ .pos = .{ xb_r, y1 }, .uv = uv, .color = col_r, .prim_idx = prim_idx },
            .{ .pos = .{ xb_l, y1 }, .uv = uv, .color = col_l, .prim_idx = prim_idx },
        });
    }

    fn emitStrokePath(self: *FrameCompiler, path: canvas.Path, color: geom.Color, width: f32) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or width <= 0.01) return;
        const pi = path.inner orelse return;
        if (pi.ops.len < 2) return;

        const eff_alpha = std.math.clamp(color.a * cur.opacity, 0.0, 1.0);
        if (eff_alpha <= 0.0005) return;

        const scale = cur.ctm.maxAxisScale();
        const hw_px = width * 0.5 * scale;
        if (hw_px <= 0.01) return;

        const bb_screen = try self.flattenPathToScreenContours(pi.ops, cur.ctm);
        if (self.contours.items.len == 0) return;

        var total_segs: usize = 0;
        for (self.contours.items) |c| {
            if (c.len >= 2) total_segs += if (c.closed) c.len else c.len - 1;
        }
        if (total_segs == 0) return;

        // Snapshot flattened screen points before any recursive state / prim calls.
        const pts_copy = try self.gpa.dupe(geom.Point, self.contour_pts.items);
        defer self.gpa.free(pts_copy);
        const contours_copy = try self.gpa.dupe(ContourSpan, self.contours.items);
        defer self.gpa.free(contours_copy);

        // When semi-transparent and multi-segment, isolate in a transient group layer so round
        // caps/joins at shared vertices blend uniformly at `eff_alpha` without double-alpha.
        var isolated_layer = false;
        if (eff_alpha < 0.999 and total_segs > 1 and self.layer_depth < MAX_LAYER_DEPTH) {
            const layer_px = rectToScissor(bb_screen.expand(hw_px + 2.5), cur.scissor);
            if (layer_px[2] > 0 and layer_px[3] > 0) {
                try self.cmds.append(self.gpa, .{
                    .kind = @backingInt(CmdKind.push_layer),
                    .rect_px = layer_px,
                });
                self.layer_depth += 1;
                self.active_target_bounds = layer_px;
                try self.states.append(self.gpa, .{
                    .ctm = geom.Mat2D.identity(),
                    .scissor = layer_px,
                    .clip_idx = -1,
                    .opacity = 1.0,
                    .has_layer = true,
                    .layer_rect_px = layer_px,
                    .layer_alpha = eff_alpha,
                    .parent_scissor = cur.scissor,
                    .parent_clip_idx = cur.clip_idx,
                });
                isolated_layer = true;
            }
        }

        const seg_color: geom.Color = if (isolated_layer)
            .{ .r = color.r, .g = color.g, .b = color.b, .a = 1.0 }
        else
            color;

        const active_st = self.curState().*;
        const pm = premulColor(seg_color, active_st.opacity);
        const pad = hw_px + 1.5;
        const first_v: u32 = @intCast(self.verts.items.len);

        for (contours_copy) |c| {
            if (c.len < 2) continue;
            const seg_n: usize = if (c.closed) c.len else c.len - 1;
            const pts = pts_copy[c.start .. c.start + c.len];
            var si: usize = 0;
            while (si < seg_n) : (si += 1) {
                const a = pts[si];
                const b = pts[(si + 1) % pts.len];
                const min_x = @min(a.x, b.x) - pad;
                const min_y = @min(a.y, b.y) - pad;
                const max_x = @max(a.x, b.x) + pad;
                const max_y = @max(a.y, b.y) + pad;

                const prim_idx: u32 = @intCast(self.prims.items.len);
                try self.prims.append(self.gpa, .{
                    .kind = @backingInt(PrimKind.line_capsule),
                    .clip_idx = active_st.clip_idx,
                    .px_scale = 1.0,
                    .color0 = pm,
                    .p0 = .{ a.x, a.y, b.x, b.y },
                    .p1 = .{ hw_px, 0, 0, 0 },
                });

                try self.emitQuadScreenVerts(
                    .{ .x = min_x, .y = min_y },
                    .{ .x = max_x, .y = min_y },
                    .{ .x = max_x, .y = max_y },
                    .{ .x = min_x, .y = max_y },
                    .{ min_x, min_y },
                    .{ max_x, min_y },
                    .{ max_x, max_y },
                    .{ min_x, max_y },
                    pm,
                    prim_idx,
                );
            }
        }

        const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - first_v;
        if (emitted > 0) {
            try self.appendBatchVerts(.src_over, .none, null, 0, .linear, active_st.scissor, first_v, emitted);
        }

        if (isolated_layer) {
            try self.popState();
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
        if (cur.opacity <= 0.001) return;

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

        const p0 = cur.ctm.mapPoint(dst.x, dst.y);
        const p1 = cur.ctm.mapPoint(dst.x + dst.w, dst.y);
        const p2 = cur.ctm.mapPoint(dst.x + dst.w, dst.y + dst.h);
        const p3 = cur.ctm.mapPoint(dst.x, dst.y + dst.h);

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.tex_rgba),
            .clip_idx = cur.clip_idx,
            .px_scale = 1.0,
            .flags = 0,
            .color0 = .{ 1, 1, 1, std.math.clamp(cur.opacity, 0.0, 1.0) },
        });

        const first_v: u32 = @intCast(self.verts.items.len);
        const white = [4]f32{ 1, 1, 1, 1 };
        try self.emitQuadScreenVerts(p0, p1, p2, p3, .{ u_min, v_min }, .{ u_max, v_min }, .{ u_max, v_max }, .{ u_min, v_max }, white, prim_idx);
        try self.appendBatchVerts(.src_over, tex_kind, gpu_ptr, trans_idx, sampling, cur.scissor, first_v, 6);
    }

    fn emitInlineExternalFrame(
        self: *FrameCompiler,
        frame: ext.ExternalFrame,
        cmd: canvas.ExternalTextureCommand,
        hooks: BackendHooks,
    ) !void {
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or !cmd.dst.isValid()) return;
        if (frame.width == 0 or frame.height == 0 or cur.opacity <= 0.001) return;

        const rgba = hooks.stageExternalRgba(hooks.ctx, frame) orelse return;
        const trans_idx: i32 = @intCast(self.transients.items.len);
        try self.transients.append(self.gpa, .{
            .rgba_ptr = rgba.ptr,
            .width = frame.width,
            .height = frame.height,
            .stride = frame.width * 4,
        });

        // Compute rotated + mirrored corner UVs matching Metal/GLES video shaders.
        const corners = [4][2]f32{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 1 } };
        var uvs: [4][2]f32 = undefined;
        for (corners, 0..) |c, i| {
            const ux = if (cmd.mirror_x) 1.0 - c[0] else c[0];
            const uy = c[1];
            uvs[i] = switch (cmd.rotation) {
                .r0 => .{ ux, uy },
                .r90 => .{ uy, 1.0 - ux },
                .r180 => .{ 1.0 - ux, 1.0 - uy },
                .r270 => .{ 1.0 - uy, ux },
            };
        }

        const dst = cmd.dst;
        const p0 = cur.ctm.mapPoint(dst.x, dst.y);
        const p1 = cur.ctm.mapPoint(dst.x + dst.w, dst.y);
        const p2 = cur.ctm.mapPoint(dst.x + dst.w, dst.y + dst.h);
        const p3 = cur.ctm.mapPoint(dst.x, dst.y + dst.h);

        const prim_idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.tex_rgba),
            .clip_idx = cur.clip_idx,
            .px_scale = 1.0,
            .flags = 0,
            .color0 = .{ 1, 1, 1, std.math.clamp(cur.opacity, 0.0, 1.0) },
        });

        const first_v: u32 = @intCast(self.verts.items.len);
        const white = [4]f32{ 1, 1, 1, 1 };
        try self.emitQuadScreenVerts(p0, p1, p2, p3, uvs[0], uvs[1], uvs[2], uvs[3], white, prim_idx);
        try self.appendBatchVerts(.src_over, .transient, null, trans_idx, cmd.sampling, cur.scissor, first_v, 6);
    }

    fn rescaleGlyphVertsOnGrow(self: *FrameCompiler, old_h: u32, new_h: u32) void {
        if (old_h == 0 or new_h == 0 or old_h == new_h) return;
        const ratio = @as(f32, @floatFromInt(old_h)) / @as(f32, @floatFromInt(new_h));
        for (self.verts.items) |*v| {
            if (v.prim_idx < self.prims.items.len) {
                const prim = self.prims.items[v.prim_idx];
                if (prim.kind == @backingInt(PrimKind.glyph_mask) and prim.p0[0] == 0.0) {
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
    ) !u32 {
        if (slot.*) |existing| return existing;
        const idx: u32 = @intCast(self.prims.items.len);
        try self.prims.append(self.gpa, .{
            .kind = @backingInt(PrimKind.glyph_mask),
            .clip_idx = clip_idx,
            .px_scale = 1.0,
            .flags = if (is_color) 1 else 0,
            .p0 = .{ if (is_transient) 1.0 else 0.0, 0, 0, 0 },
        });
        slot.* = idx;
        return idx;
    }

    fn emitDrawParagraph(
        self: *FrameCompiler,
        para: canvas.Paragraph,
        origin: geom.Point,
        glyph_atlas: *nfont.GlyphAtlas,
    ) !void {
        if (comptime build_options.backend == .impeller) return;
        const cur = self.curState().*;
        if (cur.scissor[2] <= 0 or cur.scissor[3] <= 0 or cur.opacity <= 0.001) return;
        const pi = para.inner orelse return;
        const raw_np = pi.native_para orelse return;
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(raw_np));
        if (np.glyphs.len == 0) return;

        const raster_sc = std.math.clamp(cur.ctm.maxAxisScale(), 0.5, 4.0);
        const inv_sc = 1.0 / raster_sc;

        var mono_prim_opt: ?u32 = null;
        var color_prim_opt: ?u32 = null;
        var trans_mono_prim_opt: ?u32 = null;
        var trans_color_prim_opt: ?u32 = null;
        var batch_first_v: u32 = @intCast(self.verts.items.len);

        for (np.glyphs) |g| {
            var grew_old_h: ?u32 = null;
            const resolved = glyph_atlas.resolveGlyphOrTransient(g, raster_sc, &grew_old_h) catch continue;
            if (grew_old_h) |oh| self.rescaleGlyphVertsOnGrow(oh, glyph_atlas.height);

            switch (resolved) {
                .empty => continue,
                .atlas => |entry| {
                    if (!entry.has_ink or entry.px_w == 0 or entry.px_h == 0 or glyph_atlas.height == 0) continue;

                    const prim_idx = try self.ensureGlyphPrim(
                        if (entry.is_color) &color_prim_opt else &mono_prim_opt,
                        cur.clip_idx,
                        entry.is_color,
                        false,
                    );

                    const gx = origin.x + g.x + @as(f32, @floatFromInt(entry.bearing_x)) * inv_sc;
                    const gy = origin.y + g.baseline_y + @as(f32, @floatFromInt(entry.bearing_y)) * inv_sc;
                    const gw = @as(f32, @floatFromInt(entry.px_w)) * inv_sc;
                    const gh = @as(f32, @floatFromInt(entry.px_h)) * inv_sc;

                    const p0 = cur.ctm.mapPoint(gx, gy);
                    const p1 = cur.ctm.mapPoint(gx + gw, gy);
                    const p2 = cur.ctm.mapPoint(gx + gw, gy + gh);
                    const p3 = cur.ctm.mapPoint(gx, gy + gh);

                    const inv_aw = 1.0 / @as(f32, @floatFromInt(nfont.ATLAS_WIDTH));
                    const inv_ah = 1.0 / @as(f32, @floatFromInt(glyph_atlas.height));
                    const u_min = @as(f32, @floatFromInt(entry.px_x)) * inv_aw;
                    const v_min = @as(f32, @floatFromInt(entry.px_y)) * inv_ah;
                    const u_max = @as(f32, @floatFromInt(@as(u32, entry.px_x) + @as(u32, entry.px_w))) * inv_aw;
                    const v_max = @as(f32, @floatFromInt(@as(u32, entry.px_y) + @as(u32, entry.px_h))) * inv_ah;

                    const vcol = if (entry.is_color)
                        [4]f32{ 1, 1, 1, std.math.clamp(g.color.a * cur.opacity, 0.0, 1.0) }
                    else
                        premulColor(g.color, cur.opacity);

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
                        try self.appendBatchVerts(.src_over, .glyph_atlas, null, 0, .linear, cur.scissor, batch_first_v, cur_v - batch_first_v);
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
                        cur.clip_idx,
                        tg.is_color,
                        true,
                    );

                    const gx = origin.x + g.x + @as(f32, @floatFromInt(tg.bearing_x)) * inv_sc;
                    const gy = origin.y + g.baseline_y + @as(f32, @floatFromInt(tg.bearing_y)) * inv_sc;
                    const gw = @as(f32, @floatFromInt(tg.width)) * inv_sc;
                    const gh = @as(f32, @floatFromInt(tg.height)) * inv_sc;

                    const p0 = cur.ctm.mapPoint(gx, gy);
                    const p1 = cur.ctm.mapPoint(gx + gw, gy);
                    const p2 = cur.ctm.mapPoint(gx + gw, gy + gh);
                    const p3 = cur.ctm.mapPoint(gx, gy + gh);

                    const vcol = if (tg.is_color)
                        [4]f32{ 1, 1, 1, std.math.clamp(g.color.a * cur.opacity, 0.0, 1.0) }
                    else
                        premulColor(g.color, cur.opacity);

                    const ov_first_v: u32 = @intCast(self.verts.items.len);
                    try self.emitQuadScreenVerts(p0, p1, p2, p3, .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 1 }, vcol, prim_idx);
                    try self.appendBatchVerts(.src_over, .transient, null, trans_idx, .linear, cur.scissor, ov_first_v, 6);
                    batch_first_v = @intCast(self.verts.items.len);
                },
            }
        }

        const emitted: u32 = @as(u32, @intCast(self.verts.items.len)) - batch_first_v;
        if (emitted > 0) {
            try self.appendBatchVerts(.src_over, .glyph_atlas, null, 0, .linear, cur.scissor, batch_first_v, emitted);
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

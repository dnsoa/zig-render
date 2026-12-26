//! Retained flat `LayerTree`, adaptive multi-rect + 64px `TileGridMask` `DamageTracker`,
//! `CompositePlan` fast-path vs. localized `BackdropFilter` hybrid classifier, and
//! 2D shelf-packed dirty-atlas `PartialPlan`.
//!
//! Contains zero widget pointers and zero graphics-SDK types. Callers rebuild
//! `LayerTree` from their coarse repaint boundaries in microseconds each frame;
//! `DamageTracker` tracks up to `MAX_DAMAGE_RECTS` (`16`) exact dirty rectangles
//! with automatic 64px `TileGridMask` 2D bitmask coalescing for high-density
//! scattered vector animations and per-backdrop localized blur-halo expansion;
//! `CompositePlan` routes opaque unoccluded video streams through the 5-platform
//! zero-copy `.present_underlay` path, and when a localized `BackdropFilter`
//! overlaps part of an underlay-eligible video, preserves zero-copy underlay
//! strips outside `backdrop_region` while restricting inline staging & partial-tile
//! re-rasterization strictly to the frosted-glass region.

const std = @import("std");
const geom = @import("geom.zig");
const canvas = @import("ir.zig");
const ext = @import("external_texture.zig");

pub const LayerId = u64;
pub const NO_NODE: u32 = std.math.maxInt(u32);
pub const MAX_TREE_DEPTH: u32 = 128;
pub const MAX_DAMAGE_RECTS: usize = 16;
pub const MAX_TRACKED_BACKDROPS: usize = 8;

pub const TransformNode = struct {
    xf: geom.LayerTransform,
    pivot_w: f32 = 0,
    pivot_h: f32 = 0,
};

pub const DisplayListNode = struct {
    dl: canvas.DisplayList = .{},
    local_bounds: geom.Rect,
    dl_gen: u32 = 0,
    overflow: f32 = 0,
};

pub const BackdropFilterNode = struct {
    filter: geom.BackdropFilter,
    dl_gen: u32 = 0,
};

pub const ExternalTextureNode = struct {
    cmd: canvas.ExternalTextureCommand,
    /// Monotonic generation from `ExternalTextureRegistry.frameGen(cmd.stream)`.
    frame_gen: u64 = 0,
};

pub const TextureQuadCmd = struct {
    texture: canvas.Texture,
    tex_width: u32,
    tex_height: u32,
    /// Texture destination rect in local coordinates (`.fill` = outer box, `.contain` / `.cover` = fitted rect).
    dst: geom.Rect,
    /// Outer widget clip rounded-rect; `bg_color` (when non-null) fills `clip_rrect` before drawing `texture` clipped to `clip_rrect`.
    clip_rrect: geom.RRect,
    bg_color: ?geom.Color = null,
    sampling: geom.Sampling = .linear,
};

pub const TextureQuadNode = struct {
    cmd: TextureQuadCmd,
    tex_gen: u64 = 0,
};

pub const LayerKind = union(enum) {
    container,
    offset: geom.Point,
    transform: TransformNode,
    opacity: f32,
    clip_rect: geom.Rect,
    clip_rrect: geom.RRect,
    backdrop_filter: BackdropFilterNode,
    punch_hole: geom.RRect,
    display_list: DisplayListNode,
    external_texture: ExternalTextureNode,
    texture_quad: TextureQuadNode,
};

pub const LayerNode = struct {
    id: LayerId = 0,
    kind: LayerKind = .container,
    first_child: u32 = NO_NODE,
    last_child: u32 = NO_NODE,
    next_sibling: u32 = NO_NODE,
};

pub const LayerTreeStats = struct {
    layer_count: u32 = 0,
    display_list_count: u32 = 0,
    external_texture_count: u32 = 0,
    texture_quad_count: u32 = 0,
};

pub const LayerTree = struct {
    nodes: std.ArrayListUnmanaged(LayerNode) = .empty,
    root: u32 = NO_NODE,
    color_pipeline: geom.ColorPipeline = .{},
    background: ?geom.Color = null,
    stats: LayerTreeStats = .{},

    pub fn clear(self: *LayerTree) void {
        self.nodes.clearRetainingCapacity();
        self.root = NO_NODE;
        self.background = null;
        self.stats = .{};
    }

    pub fn deinit(self: *LayerTree, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        self.root = NO_NODE;
        self.color_pipeline = .{};
        self.background = null;
        self.stats = .{};
    }

    pub fn addNode(
        self: *LayerTree,
        gpa: std.mem.Allocator,
        parent: u32,
        id: LayerId,
        kind: LayerKind,
    ) !u32 {
        const idx: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(gpa, .{
            .id = id,
            .kind = kind,
        });
        if (parent != NO_NODE) {
            const p = &self.nodes.items[parent];
            if (p.first_child == NO_NODE) {
                p.first_child = idx;
                p.last_child = idx;
            } else {
                self.nodes.items[p.last_child].next_sibling = idx;
                p.last_child = idx;
            }
        } else if (self.root == NO_NODE) {
            self.root = idx;
        }
        self.stats.layer_count += 1;
        switch (kind) {
            .display_list => self.stats.display_list_count += 1,
            .external_texture => self.stats.external_texture_count += 1,
            .texture_quad => self.stats.texture_quad_count += 1,
            else => {},
        }
        return idx;
    }

    pub fn addRoot(self: *LayerTree, gpa: std.mem.Allocator) !u32 {
        return self.addNode(gpa, NO_NODE, 0, .container);
    }

    pub fn addOffset(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, pt: geom.Point) !u32 {
        return self.addNode(gpa, parent, id, .{ .offset = pt });
    }

    pub fn addTransform(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, xf: TransformNode) !u32 {
        return self.addNode(gpa, parent, id, .{ .transform = xf });
    }

    pub fn addOpacity(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, alpha: f32) !u32 {
        return self.addNode(gpa, parent, id, .{ .opacity = alpha });
    }

    pub fn addClipRect(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, rect: geom.Rect) !u32 {
        return self.addNode(gpa, parent, id, .{ .clip_rect = rect });
    }

    pub fn addClipRRect(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, rrect: geom.RRect) !u32 {
        return self.addNode(gpa, parent, id, .{ .clip_rrect = rrect });
    }

    pub fn addBackdropFilter(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, bf: BackdropFilterNode) !u32 {
        return self.addNode(gpa, parent, id, .{ .backdrop_filter = bf });
    }

    pub fn addPunchHole(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, hole: geom.RRect) !u32 {
        return self.addNode(gpa, parent, id, .{ .punch_hole = hole });
    }

    pub fn addDisplayList(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, node: DisplayListNode) !u32 {
        return self.addNode(gpa, parent, id, .{ .display_list = node });
    }

    pub fn addExternalTexture(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, node: ExternalTextureNode) !u32 {
        return self.addNode(gpa, parent, id, .{ .external_texture = node });
    }

    pub fn addTextureQuad(self: *LayerTree, gpa: std.mem.Allocator, parent: u32, id: LayerId, node: TextureQuadNode) !u32 {
        return self.addNode(gpa, parent, id, .{ .texture_quad = node });
    }
};

/// Stack-allocated `32 x 32` 64px-aligned 2D tile bitmask (`128` bytes, zero heap allocations)
/// used to coalesce high-density scattered vector damage (`> MAX_DAMAGE_RECTS` items) without
/// diagonal bounding-box explosion across clean interior screen regions.
pub const TileGridMask = struct {
    pub const GRID_DIM: usize = 32;
    pub const MIN_CELL_SIZE: f32 = 64.0;

    origin_x: f32 = 0,
    origin_y: f32 = 0,
    cell_w: f32 = MIN_CELL_SIZE,
    cell_h: f32 = MIN_CELL_SIZE,
    cols: u8 = 0,
    row_count: u8 = 0,
    rows: [GRID_DIM]u32 = @splat(0),

    pub fn init(viewport: geom.Rect) TileGridMask {
        if (!viewport.isValid()) return .{};
        const raw_cw = @max(MIN_CELL_SIZE, @ceil(viewport.w / @as(f32, @floatFromInt(GRID_DIM))));
        const raw_ch = @max(MIN_CELL_SIZE, @ceil(viewport.h / @as(f32, @floatFromInt(GRID_DIM))));
        const cw = @ceil(raw_cw / MIN_CELL_SIZE) * MIN_CELL_SIZE;
        const ch = @ceil(raw_ch / MIN_CELL_SIZE) * MIN_CELL_SIZE;
        const cols_u32: u32 = @intFromFloat(@min(@as(f32, @floatFromInt(GRID_DIM)), @max(1.0, @ceil(viewport.w / cw))));
        const rows_u32: u32 = @intFromFloat(@min(@as(f32, @floatFromInt(GRID_DIM)), @max(1.0, @ceil(viewport.h / ch))));
        return .{
            .origin_x = viewport.x,
            .origin_y = viewport.y,
            .cell_w = cw,
            .cell_h = ch,
            .cols = @intCast(cols_u32),
            .row_count = @intCast(rows_u32),
        };
    }

    pub fn mark(self: *TileGridMask, r: geom.Rect) void {
        if (self.cols == 0 or self.row_count == 0 or !r.isValid()) return;
        const rx0 = r.x - self.origin_x;
        const ry0 = r.y - self.origin_y;
        const rx1 = rx0 + r.w;
        const ry1 = ry0 + r.h;
        if (rx1 <= 0 or ry1 <= 0) return;

        const max_c: i32 = @intCast(self.cols);
        const max_r: i32 = @intCast(self.row_count);
        const cx0 = clampFloatToI32(@floor(rx0 / self.cell_w), 0, max_c);
        const cy0 = clampFloatToI32(@floor(ry0 / self.cell_h), 0, max_r);
        const cx1 = clampFloatToI32(@ceil(rx1 / self.cell_w), 0, max_c);
        const cy1 = clampFloatToI32(@ceil(ry1 / self.cell_h), 0, max_r);
        if (cx1 <= cx0 or cy1 <= cy0) return;

        const span: u6 = @intCast(cx1 - cx0);
        const shift: u5 = @intCast(cx0);
        const low_mask: u32 = if (span >= 32) std.math.maxInt(u32) else ((@as(u32, 1) << @intCast(span)) - 1);
        const row_mask: u32 = low_mask << shift;

        var y: usize = @intCast(cy0);
        const y_end: usize = @intCast(cy1);
        while (y < y_end) : (y += 1) {
            self.rows[y] |= row_mask;
        }
    }

    pub fn activeCellCount(self: *const TileGridMask) u32 {
        var total: u32 = 0;
        for (self.rows[0..self.row_count]) |bits| {
            total += @popCount(bits);
        }
        return total;
    }

    /// Extract maximal 2D merged cell rectangles from the dirty bitmask, clamped to `viewport`.
    pub fn extractDamageList(self: *const TileGridMask, viewport: geom.Rect) DamageList {
        var out: DamageList = .{};
        if (self.cols == 0 or self.row_count == 0 or !viewport.isValid()) return out;

        var work = self.rows;
        var y: usize = 0;
        const r_end: usize = self.row_count;
        while (y < r_end) : (y += 1) {
            while (work[y] != 0) {
                const x0: u5 = @intCast(@ctz(work[y]));
                const shifted = work[y] >> x0;
                const inv = ~shifted;
                const run_w: u6 = if (inv == 0) (@as(u6, 32) - @as(u6, x0)) else @intCast(@ctz(inv));
                const low_mask: u32 = if (run_w >= 32) std.math.maxInt(u32) else ((@as(u32, 1) << @intCast(run_w)) - 1);
                const run_mask: u32 = low_mask << x0;

                work[y] &= ~run_mask;
                var y1: usize = y + 1;
                while (y1 < r_end and (work[y1] & run_mask) == run_mask) : (y1 += 1) {
                    work[y1] &= ~run_mask;
                }

                const cell_rect = geom.Rect{
                    .x = self.origin_x + @as(f32, @floatFromInt(x0)) * self.cell_w,
                    .y = self.origin_y + @as(f32, @floatFromInt(y)) * self.cell_h,
                    .w = @as(f32, @floatFromInt(run_w)) * self.cell_w,
                    .h = @as(f32, @floatFromInt(y1 - y)) * self.cell_h,
                };
                const clipped = geom.Rect.intersect(cell_rect, viewport);
                if (clipped.isValid()) out.add(clipped);
            }
        }
        return out;
    }
};

/// Fixed-capacity multi-rect dirty region (zero heap allocations).
pub const DamageList = struct {
    rects: [MAX_DAMAGE_RECTS]geom.Rect = @splat(geom.Rect.zero()),
    len: u8 = 0,

    const near_merge_waste: f32 = 2048.0;

    pub inline fn slice(self: *const DamageList) []const geom.Rect {
        return self.rects[0..self.len];
    }

    pub inline fn hasAny(self: *const DamageList) bool {
        return self.len > 0;
    }

    pub fn fromSingle(r: geom.Rect) DamageList {
        var out: DamageList = .{};
        out.add(r);
        return out;
    }

    pub fn add(self: *DamageList, r: geom.Rect) void {
        if (!r.isValid()) return;

        var i: usize = 0;
        while (i < self.len) : (i += 1) {
            const u = geom.Rect.unionRect(self.rects[i], r);
            if (u.area() <= self.rects[i].area() + r.area() + near_merge_waste) {
                self.rects[i] = u;
                self.collapseOverlaps();
                return;
            }
        }

        if (self.len < MAX_DAMAGE_RECTS) {
            self.rects[self.len] = r;
            self.len += 1;
            return;
        }

        // Capacity full: find the minimal dead-space merge among BOTH `(existing[i], r)`
        // AND `(existing[i], existing[j])` so `r` can occupy a freed slot when two existing
        // neighbors are much closer to each other than `r` is to any existing rect!
        var best_with_new_idx: usize = 0;
        var best_with_new_waste: f32 = std.math.inf(f32);
        for (self.rects[0..self.len], 0..) |existing, idx| {
            const u = geom.Rect.unionRect(existing, r);
            const waste = u.area() - (existing.area() + r.area());
            if (waste < best_with_new_waste) {
                best_with_new_waste = waste;
                best_with_new_idx = idx;
            }
        }

        var best_pair_i: usize = 0;
        var best_pair_j: usize = 1;
        var best_pair_waste: f32 = std.math.inf(f32);
        var a: usize = 0;
        while (a < self.len) : (a += 1) {
            var b: usize = a + 1;
            while (b < self.len) : (b += 1) {
                const u = geom.Rect.unionRect(self.rects[a], self.rects[b]);
                const waste = u.area() - (self.rects[a].area() + self.rects[b].area());
                if (waste < best_pair_waste) {
                    best_pair_waste = waste;
                    best_pair_i = a;
                    best_pair_j = b;
                }
            }
        }

        if (best_pair_waste < best_with_new_waste) {
            self.rects[best_pair_i] = geom.Rect.unionRect(self.rects[best_pair_i], self.rects[best_pair_j]);
            self.rects[best_pair_j] = r;
        } else {
            self.rects[best_with_new_idx] = geom.Rect.unionRect(self.rects[best_with_new_idx], r);
        }
        self.collapseOverlaps();
    }

    pub fn unionWith(self: *DamageList, other: DamageList) void {
        for (other.slice()) |r| self.add(r);
    }

    pub fn clampToViewport(self: *DamageList, viewport: geom.Rect) void {
        var out_idx: u8 = 0;
        for (self.rects[0..self.len]) |r| {
            const clipped = geom.Rect.intersect(r, viewport);
            if (clipped.isValid()) {
                self.rects[out_idx] = clipped;
                out_idx += 1;
            }
        }
        self.len = out_idx;
        if (self.len > 1) self.collapseOverlaps();
    }

    pub fn bounds(self: *const DamageList) ?geom.Rect {
        if (self.len == 0) return null;
        var acc = self.rects[0];
        for (self.rects[1..self.len]) |r| {
            acc = geom.Rect.unionRect(acc, r);
        }
        return if (acc.isValid()) acc else null;
    }

    fn collapseOverlaps(self: *DamageList) void {
        var merged = true;
        while (merged and self.len > 1) {
            merged = false;
            var i: usize = 0;
            outer: while (i < self.len) : (i += 1) {
                var j: usize = i + 1;
                while (j < self.len) : (j += 1) {
                    const u = geom.Rect.unionRect(self.rects[i], self.rects[j]);
                    if (u.area() <= self.rects[i].area() + self.rects[j].area() + near_merge_waste) {
                        self.rects[i] = u;
                        self.len -= 1;
                        self.rects[j] = self.rects[self.len];
                        merged = true;
                        break :outer;
                    }
                }
            }
        }
    }
};

fn clampBackdropHalo(blur_sigma: f32, scale: f32) f32 {
    if (std.math.isNan(blur_sigma) or blur_sigma <= 0.01 or !std.math.isFinite(scale) or scale <= 0) return 0;
    return @min(@min(blur_sigma, 128.0) * 3.0 * scale, 512.0);
}

pub const LeafKindTag = enum(u8) {
    ui_leaf,
    external_texture,
    backdrop_filter,
};

pub const MAX_PRESENT_UNDERLAY_SLOTS: usize = 16;
pub const MAX_PRESENT_OVERLAY_SLOTS: usize = 4;

/// Backend capability bitmask for hardware `present_overlay` blending modes.
pub const PresentCaps = struct {
    overlay_blend_mask: u16 = 0,

    pub const none: PresentCaps = .{ .overlay_blend_mask = 0 };
    pub const basic_overlay: PresentCaps = fromModes(&.{ .source_over, .plus, .screen });

    pub fn fromModes(modes: []const geom.BlendMode) PresentCaps {
        var mask: u16 = 0;
        for (modes) |m| {
            const bit: u4 = @intCast(@backingInt(m));
            mask |= @as(u16, 1) << bit;
        }
        return .{ .overlay_blend_mask = mask };
    }

    pub inline fn supportsPresentBlend(self: PresentCaps, mode: geom.BlendMode) bool {
        const idx = @backingInt(mode);
        if (idx >= 16) return false;
        return (self.overlay_blend_mask & (@as(u16, 1) << @as(u4, @intCast(idx)))) != 0;
    }
};

pub const LayerSnapshot = struct {
    id: LayerId,
    kind_tag: LeafKindTag,
    world_rect: geom.Rect,
    halo: f32 = 0,
    content_gen: u64,
    effective_opacity: f32,
    transform_hash: u64,
    clip_hash: u64,
    cmd_hash: u64 = 0,
    is_alpha_external: bool = false,
};

pub const BackdropHalo = struct {
    world_rect: geom.Rect = .{},
    halo: f32 = 0,
};

pub const DamageResult = struct {
    damage: DamageList = .{},
    /// True when any UI layer (or non-alpha external texture geometry/clip/opacity/topology) changed;
    /// false when ONLY external texture `frame_gen` values or pure alpha-overlay geometry/lifecycle changed.
    ui_dirty: bool = false,
    /// True when an `alpha_layout != .none` external texture was added, removed, or changed geometry/cmd.
    /// `CompositePlan` resolves whether this requires UI backing repaint (mode transitions / `.inline_dl`).
    alpha_external_changed: bool = false,
    /// Maximum logical-space blur margin required among intersecting `BackdropFilter` layers.
    backdrop_halo: f32 = 0,
    /// Active per-backdrop regions for localized per-tile halo expansion in `PartialPlan`.
    active_backdrops: [MAX_TRACKED_BACKDROPS]BackdropHalo = @splat(.{}),
    active_backdrop_len: u8 = 0,
    /// Layer IDs of `ExternalTexture` nodes whose `frame_gen` advanced this frame (used by
    /// `CompositePlan` to distinguish idle vs. advancing `.inline_dl` streams and narrow
    /// localized `BackdropFilter`-over-video damage).
    dirty_external_ids: [MAX_PRESENT_UNDERLAY_SLOTS]LayerId = @splat(0),
    dirty_external_len: u8 = 0,
    dirty_external_overflow: bool = false,
    /// True when high-density scattered damage (`> MAX_DAMAGE_RECTS`) was coalesced via `TileGridMask`.
    used_tile_grid: bool = false,
    /// True on first frame, viewport resize, DPI/color-pipeline change, or explicit `invalidate()`.
    full_repaint: bool = false,

    pub fn isExternalDirty(self: *const DamageResult, id: LayerId) bool {
        if (self.full_repaint or self.dirty_external_overflow) return true;
        for (self.dirty_external_ids[0..self.dirty_external_len]) |did| {
            if (did == id) return true;
        }
        return false;
    }
};

pub const DamageTracker = struct {
    prev_layers: std.ArrayListUnmanaged(LayerSnapshot) = .empty,
    curr_layers: std.ArrayListUnmanaged(LayerSnapshot) = .empty,
    prev_index_map: std.AutoHashMapUnmanaged(LayerId, usize) = .empty,
    curr_index_map: std.AutoHashMapUnmanaged(LayerId, usize) = .empty,
    backdrop_halos: std.ArrayListUnmanaged(BackdropHalo) = .empty,
    prev_viewport: geom.Rect = .{},
    prev_paint_scale: f32 = 0,
    prev_color_pipeline: geom.ColorPipeline = .{},
    prev_background: ?geom.Color = null,
    has_baseline: bool = false,

    pub fn deinit(self: *DamageTracker, gpa: std.mem.Allocator) void {
        self.prev_layers.deinit(gpa);
        self.curr_layers.deinit(gpa);
        self.prev_index_map.deinit(gpa);
        self.curr_index_map.deinit(gpa);
        self.backdrop_halos.deinit(gpa);
        self.* = .{};
    }

    pub fn invalidate(self: *DamageTracker) void {
        self.has_baseline = false;
    }

    pub fn compute(
        self: *DamageTracker,
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        viewport: geom.Rect,
    ) !DamageResult {
        return self.computeWithScale(gpa, tree, viewport, 1.0);
    }

    pub fn computeWithScale(
        self: *DamageTracker,
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        viewport: geom.Rect,
        paint_scale: f32,
    ) !DamageResult {
        self.curr_layers.clearRetainingCapacity();
        self.backdrop_halos.clearRetainingCapacity();

        if (!viewport.isValid()) return .{};

        const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;

        if (tree.root != NO_NODE and tree.root < tree.nodes.items.len) {
            try self.collectNode(gpa, tree, tree.root, geom.Mat2D.identity(), viewport, 0, 1.0, 0);
        }

        const resized = !self.has_baseline or
            @abs(self.prev_viewport.w - viewport.w) > 0.5 or
            @abs(self.prev_viewport.h - viewport.h) > 0.5;
        const dpi_changed = self.prev_paint_scale <= 0 or @abs(self.prev_paint_scale - scale) > 1e-3;
        const pipeline_changed = !self.prev_color_pipeline.approxEq(tree.color_pipeline);
        const bg_changed = !approxEqOptColor(self.prev_background, tree.background);

        var result: DamageResult = .{};
        if (resized or dpi_changed or pipeline_changed or bg_changed) {
            result.damage = DamageList.fromSingle(viewport);
            result.ui_dirty = true;
            result.full_repaint = true;
        } else {
            var grid = TileGridMask.init(viewport);
            var raw_dirty_events: u32 = 0;
            try self.diffSnapshots(gpa, &result, &grid, &raw_dirty_events);

            if (raw_dirty_events > MAX_DAMAGE_RECTS) {
                const grid_dmg = grid.extractDamageList(viewport);
                const exact_area: f32 = blk: {
                    var s: f32 = 0;
                    for (result.damage.slice()) |r| s += r.area();
                    break :blk s;
                };
                const grid_area: f32 = blk: {
                    var s: f32 = 0;
                    for (grid_dmg.slice()) |r| s += r.area();
                    break :blk s;
                };
                if (grid_dmg.hasAny() and grid_area < exact_area) {
                    result.damage = grid_dmg;
                    result.used_tile_grid = true;
                }
            }

            if (result.damage.hasAny()) {
                // Localized per-backdrop halo expansion: only expand dirty regions into the
                // intersecting portion of each touched `BackdropFilter` instead of inflating
                // unrelated dirty rects across the entire window.
                var max_halo: f32 = 0;
                var extra_bf_damage: DamageList = .{};
                for (self.backdrop_halos.items) |bh| {
                    var touched = false;
                    for (result.damage.slice()) |dr| {
                        const reach = dr.expand(bh.halo);
                        const affected_bf = geom.Rect.intersect(reach, bh.world_rect);
                        if (affected_bf.isValid()) {
                            extra_bf_damage.add(affected_bf);
                            max_halo = @max(max_halo, bh.halo);
                            touched = true;
                        }
                    }
                    if (touched and result.active_backdrop_len < MAX_TRACKED_BACKDROPS) {
                        result.active_backdrops[result.active_backdrop_len] = bh;
                        result.active_backdrop_len += 1;
                    }
                }
                if (extra_bf_damage.hasAny()) {
                    result.damage.unionWith(extra_bf_damage);
                    result.backdrop_halo = max_halo;
                }
                result.damage.clampToViewport(viewport);
            }
        }

        std.mem.swap(std.ArrayListUnmanaged(LayerSnapshot), &self.prev_layers, &self.curr_layers);
        self.prev_viewport = viewport;
        self.prev_paint_scale = scale;
        self.prev_color_pipeline = tree.color_pipeline;
        self.prev_background = tree.background;
        self.has_baseline = true;
        return result;
    }

    fn recordDirtyRect(out: *DamageResult, grid: *TileGridMask, counter: *u32, r: geom.Rect) void {
        if (!r.isValid()) return;
        out.damage.add(r);
        grid.mark(r);
        counter.* +|= 1;
    }

    fn recordDirtyExternalId(out: *DamageResult, id: LayerId) void {
        for (out.dirty_external_ids[0..out.dirty_external_len]) |existing| {
            if (existing == id) return;
        }
        if (out.dirty_external_len < MAX_PRESENT_UNDERLAY_SLOTS) {
            out.dirty_external_ids[out.dirty_external_len] = id;
            out.dirty_external_len += 1;
        } else {
            out.dirty_external_overflow = true;
        }
    }

    fn diffSnapshots(
        self: *DamageTracker,
        gpa: std.mem.Allocator,
        out: *DamageResult,
        grid: *TileGridMask,
        counter: *u32,
    ) !void {
        const markOverlappingExternal = struct {
            fn run(layers: []const LayerSnapshot, rect: geom.Rect, out_dmg: *DamageResult, g: *TileGridMask, cnt: *u32) void {
                for (layers) |l| {
                    if (l.kind_tag == .external_texture and geom.Rect.overlaps(rect, l.world_rect)) {
                        recordDirtyRect(out_dmg, g, cnt, l.world_rect);
                        recordDirtyExternalId(out_dmg, l.id);
                    }
                }
            }
        }.run;

        // Build O(N) LayerId -> index maps (reusing capacity across frames).
        self.prev_index_map.clearRetainingCapacity();
        try self.prev_index_map.ensureTotalCapacity(gpa, @intCast(self.prev_layers.items.len));
        for (self.prev_layers.items, 0..) |prev, p_i| {
            const gop = self.prev_index_map.getOrPutAssumeCapacity(prev.id);
            if (!gop.found_existing) gop.value_ptr.* = p_i;
        }

        self.curr_index_map.clearRetainingCapacity();
        try self.curr_index_map.ensureTotalCapacity(gpa, @intCast(self.curr_layers.items.len));
        for (self.curr_layers.items, 0..) |curr, c_i| {
            const gop = self.curr_index_map.getOrPutAssumeCapacity(curr.id);
            if (!gop.found_existing) gop.value_ptr.* = c_i;
        }

        // Order change among surviving layers alters Z-compositing -> mark union dirty.
        var prev_idx: usize = 0;
        for (self.curr_layers.items) |curr| {
            if (self.prev_index_map.get(curr.id)) |p_i| {
                const prev = self.prev_layers.items[p_i];
                const reordered = p_i < prev_idx;
                if (reordered) {
                    recordDirtyRect(out, grid, counter, prev.world_rect);
                    recordDirtyRect(out, grid, counter, curr.world_rect);
                    out.ui_dirty = true;
                } else {
                    prev_idx = p_i;
                }

                const geom_changed = !approxEqRect(prev.world_rect, curr.world_rect) or
                    @abs(prev.halo - curr.halo) > 0.05 or
                    @abs(prev.effective_opacity - curr.effective_opacity) > 1e-4 or
                    prev.transform_hash != curr.transform_hash or
                    prev.clip_hash != curr.clip_hash or
                    prev.cmd_hash != curr.cmd_hash or
                    prev.kind_tag != curr.kind_tag;

                if (geom_changed) {
                    recordDirtyRect(out, grid, counter, prev.world_rect);
                    recordDirtyRect(out, grid, counter, curr.world_rect);
                    if (prev.kind_tag == .external_texture and curr.kind_tag == .external_texture and
                        prev.is_alpha_external and curr.is_alpha_external)
                    {
                        out.alpha_external_changed = true;
                        recordDirtyExternalId(out, curr.id);
                    } else {
                        out.ui_dirty = true;
                        if (curr.kind_tag == .external_texture) {
                            recordDirtyExternalId(out, curr.id);
                        }
                    }
                } else if (prev.content_gen != curr.content_gen) {
                    recordDirtyRect(out, grid, counter, curr.world_rect);
                    if (curr.kind_tag != .external_texture) {
                        out.ui_dirty = true;
                    } else {
                        recordDirtyExternalId(out, curr.id);
                    }
                }

                if ((geom_changed or reordered) and (prev.kind_tag == .backdrop_filter or curr.kind_tag == .backdrop_filter)) {
                    markOverlappingExternal(self.prev_layers.items, prev.world_rect.expand(prev.halo), out, grid, counter);
                    markOverlappingExternal(self.curr_layers.items, curr.world_rect.expand(curr.halo), out, grid, counter);
                }
            } else {
                // Added layer.
                recordDirtyRect(out, grid, counter, curr.world_rect);
                if (curr.kind_tag == .external_texture and curr.is_alpha_external) {
                    out.alpha_external_changed = true;
                    recordDirtyExternalId(out, curr.id);
                } else {
                    out.ui_dirty = true;
                    if (curr.kind_tag == .external_texture) {
                        recordDirtyExternalId(out, curr.id);
                    } else if (curr.kind_tag == .backdrop_filter) {
                        const halo_rect = curr.world_rect.expand(curr.halo);
                        markOverlappingExternal(self.prev_layers.items, halo_rect, out, grid, counter);
                        markOverlappingExternal(self.curr_layers.items, halo_rect, out, grid, counter);
                    }
                }
            }
        }

        // Removed layers (O(N) lookup).
        for (self.prev_layers.items) |prev| {
            if (!self.curr_index_map.contains(prev.id)) {
                recordDirtyRect(out, grid, counter, prev.world_rect);
                if (prev.kind_tag == .external_texture and prev.is_alpha_external) {
                    out.alpha_external_changed = true;
                } else {
                    out.ui_dirty = true;
                    if (prev.kind_tag == .backdrop_filter) {
                        const halo_rect = prev.world_rect.expand(prev.halo);
                        markOverlappingExternal(self.prev_layers.items, halo_rect, out, grid, counter);
                        markOverlappingExternal(self.curr_layers.items, halo_rect, out, grid, counter);
                    }
                }
            }
        }
    }

    fn collectNode(
        self: *DamageTracker,
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        idx: u32,
        mat: geom.Mat2D,
        clip_world: geom.Rect,
        clip_hash: u64,
        accum_opacity: f32,
        depth: u32,
    ) !void {
        if (depth >= MAX_TREE_DEPTH or accum_opacity <= 0.001) return;
        const node = tree.nodes.items[idx];
        switch (node.kind) {
            .container => {
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, mat, clip_world, clip_hash, accum_opacity, depth + 1);
                }
            },
            .offset => |pt| {
                const next_mat = mat.translate(pt.x, pt.y);
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, next_mat, clip_world, clip_hash, accum_opacity, depth + 1);
                }
            },
            .transform => |tr| {
                const next_mat = mat.applyTransform(tr.xf, tr.pivot_w, tr.pivot_h);
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, next_mat, clip_world, clip_hash, accum_opacity, depth + 1);
                }
            },
            .opacity => |alpha| {
                const next_op = accum_opacity * std.math.clamp(alpha, 0.0, 1.0);
                if (next_op <= 0.001) return;
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, mat, clip_world, clip_hash, next_op, depth + 1);
                }
            },
            .clip_rect => |cr| {
                const world_clip = geom.Rect.intersect(clip_world, mat.mapRect(cr));
                if (!world_clip.isValid()) return;
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, mat, world_clip, clip_hash, accum_opacity, depth + 1);
                }
            },
            .clip_rrect => |rr| {
                const world_clip = geom.Rect.intersect(clip_world, mat.mapRect(rr.rect));
                if (!world_clip.isValid()) return;
                const next_clip_hash = (clip_hash ^ rr.radii.hash()) *% 0x100000001b3;
                var child = node.first_child;
                while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
                    try self.collectNode(gpa, tree, child, mat, world_clip, next_clip_hash, accum_opacity, depth + 1);
                }
            },
            .backdrop_filter => |bf| {
                const world = geom.Rect.intersect(mat.mapRect(bf.filter.rect), clip_world);
                if (!world.isValid()) return;
                const halo = clampBackdropHalo(bf.filter.blur_sigma, mat.maxAxisScale());
                try self.curr_layers.append(gpa, .{
                    .id = node.id,
                    .kind_tag = .backdrop_filter,
                    .world_rect = world,
                    .halo = halo,
                    .content_gen = bf.dl_gen,
                    .effective_opacity = accum_opacity * bf.filter.opacity,
                    .transform_hash = mat.hash(),
                    .clip_hash = clip_hash,
                });
                if (halo > 0) {
                    try self.backdrop_halos.append(gpa, .{ .world_rect = world, .halo = halo });
                }
            },
            .punch_hole => |rr| {
                const world = geom.Rect.intersect(mat.mapRect(rr.rect), clip_world);
                if (!world.isValid()) return;
                try self.curr_layers.append(gpa, .{
                    .id = node.id,
                    .kind_tag = .ui_leaf,
                    .world_rect = world,
                    .content_gen = 0,
                    .effective_opacity = accum_opacity,
                    .transform_hash = mat.hash(),
                    .clip_hash = (clip_hash ^ rr.radii.hash()) *% 0x100000001b3,
                });
            },
            .display_list => |d| {
                const padded = if (d.overflow > 0) d.local_bounds.expand(d.overflow) else d.local_bounds;
                const world = geom.Rect.intersect(mat.mapRect(padded), clip_world);
                if (!world.isValid()) return;
                try self.curr_layers.append(gpa, .{
                    .id = node.id,
                    .kind_tag = .ui_leaf,
                    .world_rect = world,
                    .content_gen = d.dl_gen,
                    .effective_opacity = accum_opacity,
                    .transform_hash = mat.hash(),
                    .clip_hash = clip_hash,
                });
            },
            .external_texture => |et| {
                const world = geom.Rect.intersect(mat.mapRect(et.cmd.dst), clip_world);
                if (!world.isValid()) return;
                try self.curr_layers.append(gpa, .{
                    .id = node.id,
                    .kind_tag = .external_texture,
                    .world_rect = world,
                    .content_gen = et.frame_gen,
                    .effective_opacity = accum_opacity,
                    .transform_hash = mat.hash(),
                    .clip_hash = clip_hash,
                    .cmd_hash = hashExternalCmd(et.cmd),
                    .is_alpha_external = et.cmd.alpha_layout != .none,
                });
            },
            .texture_quad => |tq| {
                const world = geom.Rect.intersect(mat.mapRect(tq.cmd.clip_rrect.rect), clip_world);
                if (!world.isValid()) return;
                var h = (clip_hash ^ tq.cmd.clip_rrect.radii.hash()) *% 0x100000001b3;
                h = (h ^ hashTextureQuadGeom(tq.cmd)) *% 0x100000001b3;
                try self.curr_layers.append(gpa, .{
                    .id = node.id,
                    .kind_tag = .ui_leaf,
                    .world_rect = world,
                    .content_gen = tq.tex_gen,
                    .effective_opacity = accum_opacity,
                    .transform_hash = mat.hash(),
                    .clip_hash = h,
                });
            },
        }
    }
};

fn approxEqOptColor(a: ?geom.Color, b: ?geom.Color) bool {
    const ca = a orelse return b == null;
    const cb = b orelse return false;
    return @abs(ca.r - cb.r) <= 1e-4 and
        @abs(ca.g - cb.g) <= 1e-4 and
        @abs(ca.b - cb.b) <= 1e-4 and
        @abs(ca.a - cb.a) <= 1e-4;
}

fn hashF32(h: u64, v: f32) u64 {
    return (h ^ @as(u32, @bitCast(v))) *% 0x100000001b3;
}

fn hashOptRect(h_in: u64, r_opt: ?geom.Rect) u64 {
    if (r_opt) |r| {
        var h = (h_in ^ 1) *% 0x100000001b3;
        h = hashF32(h, r.x);
        h = hashF32(h, r.y);
        h = hashF32(h, r.w);
        h = hashF32(h, r.h);
        return h;
    }
    return (h_in ^ 0) *% 0x100000001b3;
}

fn hashExternalCmd(cmd: canvas.ExternalTextureCommand) u64 {
    var h: u64 = 0xcbf29ce484222325;
    const sid: u64 = @backingInt(cmd.stream);
    h = (h ^ (sid & 0xffffffff)) *% 0x100000001b3;
    h = (h ^ (sid >> 32)) *% 0x100000001b3;
    h = (h ^ @backingInt(cmd.rotation)) *% 0x100000001b3;
    h = (h ^ @intFromBool(cmd.mirror_x)) *% 0x100000001b3;
    h = (h ^ @backingInt(cmd.sampling)) *% 0x100000001b3;
    h = (h ^ @backingInt(cmd.alpha_layout)) *% 0x100000001b3;
    h = (h ^ @backingInt(cmd.blend_mode)) *% 0x100000001b3;
    h = hashOptRect(h, cmd.rgb_rect_norm);
    h = hashOptRect(h, cmd.alpha_rect_norm);
    return h;
}

fn hashTextureQuadGeom(cmd: TextureQuadCmd) u64 {
    var h: u64 = 0xcbf29ce484222325;
    const dst_bits = [4]u32{
        @bitCast(cmd.dst.x),
        @bitCast(cmd.dst.y),
        @bitCast(cmd.dst.w),
        @bitCast(cmd.dst.h),
    };
    for (dst_bits) |w| h = (h ^ w) *% 0x100000001b3;
    h = (h ^ @backingInt(cmd.sampling)) *% 0x100000001b3;
    if (cmd.bg_color) |bg| {
        const bg_bits = [4]u32{
            @bitCast(bg.r),
            @bitCast(bg.g),
            @bitCast(bg.b),
            @bitCast(bg.a),
        };
        h = (h ^ 1) *% 0x100000001b3;
        for (bg_bits) |w| h = (h ^ w) *% 0x100000001b3;
    } else {
        h = (h ^ 0) *% 0x100000001b3;
    }
    return h;
}

fn approxEqRect(a: geom.Rect, b: geom.Rect) bool {
    return @abs(a.x - b.x) <= 0.05 and
        @abs(a.y - b.y) <= 0.05 and
        @abs(a.w - b.w) <= 0.05 and
        @abs(a.h - b.h) <= 0.05;
}

pub const ExternalCompositeMode = enum(u8) {
    /// 5-platform zero-copy fast path: UI punches an anti-aliased `DstOut` rounded hole
    /// in the persistent 1x backing texture; `VideoPresentCompositor` composites `NV12`/`P010`/`BGRA`
    /// directly during final presentation.
    present_underlay,
    /// Zero-copy transparent overlay fast path (`alpha_layout != .none`): persistent UI backing
    /// is blitted untouched (no `DstOut` punch hole), then the alpha external texture is blended
    /// on top during final presentation using `cmd.blend_mode`.
    present_overlay,
    /// Optical / fallback path when an upper `BackdropFilter` (or upper UI for alpha streams)
    /// overlaps the video, `opacity < 1.0`, non-axis-aligned transform, unsupported present blend,
    /// or slot cap is exceeded.
    inline_dl,
};

pub const MAX_UNDERLAY_CLIPS: usize = 4;

pub const PlannedExternalSlot = struct {
    layer_id: LayerId,
    cmd: canvas.ExternalTextureCommand,
    world_rect: geom.Rect,
    clip_rrect: geom.RRect,
    opacity: f32,
    mode: ExternalCompositeMode,
    /// World-space region requiring inline UI-backing video pixels when a localized upper
    /// `BackdropFilter` overlaps part of an otherwise underlay-eligible video (`null` for
    /// pure `.present_underlay` or full-rect `.inline_dl`).
    backdrop_region: ?geom.Rect = null,
    /// Local-space (`cmd.dst` coordinate frame) sub-rectangle matching `backdrop_region`.
    local_backdrop_rect: ?geom.Rect = null,
    /// World-space rounded clip sub-regions presented zero-copy by `VideoPresentCompositor`
    /// (`1` entry for `.present_underlay`, `1..4` complement strips when `backdrop_region != null`,
    /// `0` entries for full `.inline_dl`).
    underlay_clips: [MAX_UNDERLAY_CLIPS]geom.RRect = @splat(.{}),
    /// Local-space (`cmd.dst` coordinate frame) `DstOut` punch-hole rectangles matching `underlay_clips`.
    local_punch_rects: [4]geom.Rect = @splat(.{}),
    underlay_clip_count: u8 = 0,

    pub inline fn underlayClips(self: *const PlannedExternalSlot) []const geom.RRect {
        return self.underlay_clips[0..self.underlay_clip_count];
    }

    pub inline fn localPunchRects(self: *const PlannedExternalSlot) []const geom.Rect {
        return self.local_punch_rects[0..self.underlay_clip_count];
    }

    pub inline fn hasUnderlayQuads(self: *const PlannedExternalSlot) bool {
        return self.underlay_clip_count > 0;
    }

    pub inline fn isPresentOverlay(self: *const PlannedExternalSlot) bool {
        return self.mode == .present_overlay;
    }
};

fn splitRRectComplement(
    base_rr: geom.RRect,
    hole_world: geom.Rect,
    paint_scale: f32,
    out_strips: *[4]geom.RRect,
) struct { region: geom.Rect, count: u8 } {
    const c = base_rr.rect;
    if (!c.isValid() or !hole_world.isValid()) return .{ .region = .{}, .count = 0 };

    const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;
    const inv_s = 1.0 / scale;
    const cx0 = c.x;
    const cy0 = c.y;
    const cx1 = c.x + c.w;
    const cy1 = c.y + c.h;

    var bx0 = @max(cx0, @floor(hole_world.x * scale) * inv_s);
    var by0 = @max(cy0, @floor(hole_world.y * scale) * inv_s);
    var bx1 = @min(cx1, @ceil((hole_world.x + hole_world.w) * scale) * inv_s);
    var by1 = @min(cy1, @ceil((hole_world.y + hole_world.h) * scale) * inv_s);
    if (bx1 <= bx0 or by1 <= by0) return .{ .region = .{}, .count = 0 };

    // Snap split seams outside rounded corner arcs and avoid < 4px degenerate slivers.
    const min_strip = 4.0 * inv_s;
    const corner_pad = 2.0 * inv_s;
    const tl = @max(0.0, base_rr.radii.top_left);
    const tr = @max(0.0, base_rr.radii.top_right);
    const br = @max(0.0, base_rr.radii.bottom_right);
    const bl = @max(0.0, base_rr.radii.bottom_left);

    const left_guard = @max(min_strip, @max(tl, bl) + corner_pad);
    const right_guard = @max(min_strip, @max(tr, br) + corner_pad);
    const top_guard = @max(min_strip, @max(tl, tr) + corner_pad);
    const bot_guard = @max(min_strip, @max(bl, br) + corner_pad);

    if (bx0 - cx0 < left_guard) bx0 = cx0;
    if (cx1 - bx1 < right_guard) bx1 = cx1;
    if (by0 - cy0 < top_guard) by0 = cy0;
    if (cy1 - by1 < bot_guard) by1 = cy1;

    const region = geom.Rect{ .x = bx0, .y = by0, .w = bx1 - bx0, .h = by1 - by0 };
    if (region.area() >= c.area() * 0.75) {
        return .{ .region = region, .count = 0 };
    }

    var n: u8 = 0;
    if (by0 > cy0) {
        out_strips[n] = .{
            .rect = .{ .x = cx0, .y = cy0, .w = cx1 - cx0, .h = by0 - cy0 },
            .radii = .{ .top_left = tl, .top_right = tr, .bottom_right = 0, .bottom_left = 0 },
        };
        n += 1;
    }
    if (by1 < cy1) {
        out_strips[n] = .{
            .rect = .{ .x = cx0, .y = by1, .w = cx1 - cx0, .h = cy1 - by1 },
            .radii = .{ .top_left = 0, .top_right = 0, .bottom_right = br, .bottom_left = bl },
        };
        n += 1;
    }
    if (bx0 > cx0 and by1 > by0) {
        out_strips[n] = .{
            .rect = .{ .x = cx0, .y = by0, .w = bx0 - cx0, .h = by1 - by0 },
            .radii = .{
                .top_left = if (by0 == cy0) tl else 0,
                .top_right = 0,
                .bottom_right = 0,
                .bottom_left = if (by1 == cy1) bl else 0,
            },
        };
        n += 1;
    }
    if (bx1 < cx1 and by1 > by0) {
        out_strips[n] = .{
            .rect = .{ .x = bx1, .y = by0, .w = cx1 - bx1, .h = by1 - by0 },
            .radii = .{
                .top_left = 0,
                .top_right = if (by0 == cy0) tr else 0,
                .bottom_right = if (by1 == cy1) br else 0,
                .bottom_left = 0,
            },
        };
        n += 1;
    }
    return .{ .region = region, .count = n };
}

fn mapWorldRectToAxisAlignedLocal(world_sub: geom.Rect, mat: geom.Mat2D) geom.Rect {
    const inv_a = if (@abs(mat.a) > 1e-6) 1.0 / mat.a else 1.0;
    const inv_d = if (@abs(mat.d) > 1e-6) 1.0 / mat.d else 1.0;
    return .{
        .x = (world_sub.x - mat.tx) * inv_a,
        .y = (world_sub.y - mat.ty) * inv_d,
        .w = world_sub.w * inv_a,
        .h = world_sub.h * inv_d,
    };
}

pub const PlanPaintOp = union(enum) {
    save_offset: geom.Point,
    save_transform: TransformNode,
    save_opacity: struct { bounds: geom.Rect, alpha: f32 },
    save_clip_rect: geom.Rect,
    save_clip_rrect: geom.RRect,
    restore,
    backdrop_filter: geom.BackdropFilter,
    punch_hole: geom.RRect,
    display_list: u32,
    external_slot: u32,
    draw_paint: geom.Color,
    texture_quad: struct {
        tex_idx: u32,
        tex_width: u32,
        tex_height: u32,
        dst: geom.Rect,
        clip_rrect: geom.RRect,
        bg_color: ?geom.Color = null,
        sampling: geom.Sampling = .linear,
    },
};

/// Raster-thread execution plan compiled from `LayerTree` + `DamageResult`.
pub const CompositePlan = struct {
    viewport: geom.Rect = .{},
    paint_scale: f32 = 1.0,
    color_pipeline: geom.ColorPipeline = .{},
    background: ?geom.Color = null,
    damage: DamageList = .{},
    ui_dirty: bool = true,
    full_repaint: bool = true,
    overlay_removed_present: bool = false,
    backdrop_halo_px: i32 = 0,
    active_backdrops: [MAX_TRACKED_BACKDROPS]BackdropHalo = @splat(.{}),
    active_backdrop_len: u8 = 0,
    external_slots: []PlannedExternalSlot = &.{},
    retained_dls: []canvas.DisplayList = &.{},
    retained_textures: []canvas.Texture = &.{},
    paint_ops: []PlanPaintOp = &.{},

    // Reusable backing buffers for zero-allocation steady-state `buildInto` calls.
    _slots_buf: std.ArrayListUnmanaged(PlannedExternalSlot) = .empty,
    _dls_buf: std.ArrayListUnmanaged(canvas.DisplayList) = .empty,
    _textures_buf: std.ArrayListUnmanaged(canvas.Texture) = .empty,
    _ops_buf: std.ArrayListUnmanaged(PlanPaintOp) = .empty,
    _raw_slots: std.ArrayListUnmanaged(RawSlot) = .empty,
    _backdrops: std.ArrayListUnmanaged(UpperBackdrop) = .empty,
    _upper_draws: std.ArrayListUnmanaged(UpperDraw) = .empty,
    // Preserved across `releaseRetained()` to detect `present_overlay <-> inline_dl` transitions.
    _prev_slot_states: std.ArrayListUnmanaged(PrevSlotState) = .empty,
    _has_prev_plan: bool = false,

    const UpperBackdrop = struct {
        world_rect: geom.Rect,
        sample_rect: geom.Rect,
        paint_order: u32,
    };

    const UpperDraw = struct {
        world_rect: geom.Rect,
        paint_order: u32,
    };

    const PrevSlotState = struct {
        layer_id: LayerId,
        mode: ExternalCompositeMode,
        world_rect: geom.Rect,
    };

    const RawSlot = struct {
        slot: PlannedExternalSlot,
        mat: geom.Mat2D,
        paint_order: u32,
        axis_aligned: bool,
        multi_rrect_clip: bool,
    };

    pub fn build(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        dmg: DamageResult,
        viewport: geom.Rect,
        paint_scale: f32,
    ) !CompositePlan {
        return buildWithCaps(gpa, tree, dmg, viewport, paint_scale, PresentCaps.basic_overlay);
    }

    pub fn buildWithCaps(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        dmg: DamageResult,
        viewport: geom.Rect,
        paint_scale: f32,
        caps: PresentCaps,
    ) !CompositePlan {
        var plan: CompositePlan = .{ .viewport = viewport };
        errdefer plan.deinit(gpa);
        try plan.buildIntoWithCaps(gpa, tree, dmg, viewport, paint_scale, caps);
        return plan;
    }

    /// Releases retained DisplayLists and Textures while keeping internal backing capacities.
    pub fn releaseRetained(self: *CompositePlan) void {
        for (self._dls_buf.items) |*d| d.release();
        for (self._textures_buf.items) |*t| t.release();
        self._dls_buf.clearRetainingCapacity();
        self._textures_buf.clearRetainingCapacity();
        self._ops_buf.clearRetainingCapacity();
        self._slots_buf.clearRetainingCapacity();
        self._raw_slots.clearRetainingCapacity();
        self._backdrops.clearRetainingCapacity();
        self._upper_draws.clearRetainingCapacity();
        self.background = null;
        self.overlay_removed_present = false;
        self.external_slots = &.{};
        self.retained_dls = &.{};
        self.retained_textures = &.{};
        self.paint_ops = &.{};
    }

    pub fn buildInto(
        self: *CompositePlan,
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        dmg: DamageResult,
        viewport: geom.Rect,
        paint_scale: f32,
    ) !void {
        return self.buildIntoWithCaps(gpa, tree, dmg, viewport, paint_scale, PresentCaps.basic_overlay);
    }

    pub fn buildIntoWithCaps(
        self: *CompositePlan,
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        dmg: DamageResult,
        viewport: geom.Rect,
        paint_scale: f32,
        caps: PresentCaps,
    ) !void {
        self.releaseRetained();
        errdefer self.releaseRetained();

        if (dmg.full_repaint) {
            self._prev_slot_states.clearRetainingCapacity();
            self._has_prev_plan = false;
        }

        if (tree.background) |bg| {
            try self._ops_buf.append(gpa, .{ .draw_paint = bg });
        }

        var paint_order: u32 = 0;
        if (tree.root != NO_NODE and tree.root < tree.nodes.items.len) {
            _ = try walkPlan(
                gpa,
                tree,
                tree.root,
                geom.Mat2D.identity(),
                .{ .rect = viewport },
                false,
                false,
                1.0,
                &paint_order,
                &self._raw_slots,
                &self._backdrops,
                &self._upper_draws,
                &self._dls_buf,
                &self._textures_buf,
                &self._ops_buf,
                0,
            );
        }

        try self._slots_buf.resize(gpa, self._raw_slots.items.len);
        const final_slots = self._slots_buf.items;

        var any_dirty_inline = false;
        var has_localized_split = false;
        var underlay_quad_count: usize = 0;
        var overlay_slot_count: usize = 0;

        for (self._raw_slots.items, 0..) |item, i| {
            var s = item.slot;
            if (s.cmd.alpha_layout != .none) {
                var mode: ExternalCompositeMode = .inline_dl;
                const eligible_overlay = s.opacity >= 0.999 and
                    item.axis_aligned and
                    !item.multi_rrect_clip and
                    caps.supportsPresentBlend(s.cmd.blend_mode) and
                    overlay_slot_count < MAX_PRESENT_OVERLAY_SLOTS;
                if (eligible_overlay) {
                    var occluded = false;
                    for (self._upper_draws.items) |ud| {
                        if (ud.paint_order > item.paint_order and geom.Rect.overlaps(ud.world_rect, s.world_rect)) {
                            occluded = true;
                            break;
                        }
                    }
                    if (!occluded) {
                        for (self._backdrops.items) |bf| {
                            if (bf.paint_order > item.paint_order and geom.Rect.overlaps(bf.world_rect, s.world_rect)) {
                                occluded = true;
                                break;
                            }
                        }
                    }
                    if (!occluded) {
                        mode = .present_overlay;
                        overlay_slot_count += 1;
                    }
                }
                s.underlay_clip_count = 0;
                s.mode = mode;
                final_slots[i] = s;
                continue;
            }

            const eligible_underlay = s.opacity >= 0.999 and item.axis_aligned;
            var mode: ExternalCompositeMode = if (eligible_underlay) .present_underlay else .inline_dl;
            var overlap_sample_union: geom.Rect = .{};

            if (eligible_underlay) {
                for (self._backdrops.items) |bf| {
                    if (bf.paint_order > item.paint_order and geom.Rect.overlaps(bf.world_rect, s.world_rect)) {
                        mode = .inline_dl;
                        overlap_sample_union = geom.Rect.unionRect(overlap_sample_union, bf.sample_rect);
                    }
                }
            }

            if (mode == .present_underlay) {
                if (underlay_quad_count >= MAX_PRESENT_UNDERLAY_SLOTS) {
                    mode = .inline_dl;
                } else {
                    s.underlay_clips[0] = s.clip_rrect;
                    s.local_punch_rects[0] = s.cmd.dst;
                    s.underlay_clip_count = 1;
                    underlay_quad_count += 1;
                }
            } else if (eligible_underlay and overlap_sample_union.isValid()) {
                const visible_world = geom.Rect.intersect(s.world_rect, s.clip_rrect.rect);
                const can_split_rrect = visible_world.isValid() and
                    (s.clip_rrect.radii.isZero() or approxEqRect(s.clip_rrect.rect, s.world_rect));
                if (can_split_rrect) {
                    const base_rr = geom.RRect{
                        .rect = visible_world,
                        .radii = if (s.clip_rrect.radii.isZero()) .{} else s.clip_rrect.radii,
                    };
                    var strips: [4]geom.RRect = @splat(.{});
                    const split = splitRRectComplement(base_rr, overlap_sample_union, paint_scale, &strips);
                    if (split.count > 0 and underlay_quad_count + split.count <= MAX_PRESENT_UNDERLAY_SLOTS) {
                        s.backdrop_region = split.region;
                        s.local_backdrop_rect = geom.Rect.intersect(
                            mapWorldRectToAxisAlignedLocal(split.region, item.mat),
                            s.cmd.dst,
                        );
                        s.underlay_clip_count = split.count;
                        var si: usize = 0;
                        while (si < split.count) : (si += 1) {
                            s.underlay_clips[si] = strips[si];
                            s.local_punch_rects[si] = mapWorldRectToAxisAlignedLocal(strips[si].rect, item.mat);
                        }
                        underlay_quad_count += split.count;
                        has_localized_split = true;
                    }
                }
            }

            if (mode == .inline_dl and dmg.isExternalDirty(s.layer_id)) {
                any_dirty_inline = true;
            }

            s.mode = mode;
            final_slots[i] = s;
        }

        // Preserve z-order: if an upper external slot (`j > i`) overlaps a `.present_overlay`
        // slot and is NOT itself `.present_overlay`, demote the lower overlay to `.inline_dl`.
        var rev_i: usize = final_slots.len;
        while (rev_i > 0) {
            rev_i -= 1;
            if (final_slots[rev_i].mode != .present_overlay) continue;
            var j: usize = rev_i + 1;
            while (j < final_slots.len) : (j += 1) {
                if (final_slots[j].mode != .present_overlay and
                    geom.Rect.overlaps(final_slots[rev_i].world_rect, final_slots[j].world_rect))
                {
                    final_slots[rev_i].mode = .inline_dl;
                    break;
                }
            }
        }

        var plan_damage = dmg.damage;
        var mode_transition_ui_dirty = false;
        var overlay_removed = false;

        for (final_slots) |es| {
            if (es.cmd.alpha_layout != .none and es.mode == .inline_dl and dmg.isExternalDirty(es.layer_id)) {
                any_dirty_inline = true;
            }
        }

        if (!self._has_prev_plan) {
            if (dmg.alpha_external_changed) {
                mode_transition_ui_dirty = true;
            }
        } else {
            for (final_slots) |es| {
                var found_prev: ?PrevSlotState = null;
                for (self._prev_slot_states.items) |ps| {
                    if (ps.layer_id == es.layer_id) {
                        found_prev = ps;
                        break;
                    }
                }
                if (found_prev) |ps| {
                    if (ps.mode != es.mode) {
                        mode_transition_ui_dirty = true;
                        plan_damage.add(ps.world_rect);
                        plan_damage.add(es.world_rect);
                    }
                } else if (es.mode == .inline_dl) {
                    mode_transition_ui_dirty = true;
                    plan_damage.add(es.world_rect);
                }
            }
            for (self._prev_slot_states.items) |ps| {
                var still_present = false;
                for (final_slots) |es| {
                    if (es.layer_id == ps.layer_id) {
                        still_present = true;
                        break;
                    }
                }
                if (!still_present) {
                    if (ps.mode == .present_overlay) {
                        overlay_removed = true;
                    } else {
                        mode_transition_ui_dirty = true;
                        plan_damage.add(ps.world_rect);
                    }
                }
            }
        }

        try self._prev_slot_states.resize(gpa, final_slots.len);
        for (final_slots, 0..) |es, i| {
            self._prev_slot_states.items[i] = .{
                .layer_id = es.layer_id,
                .mode = es.mode,
                .world_rect = es.world_rect,
            };
        }
        self._has_prev_plan = true;

        // When ONLY external `frame_gen` values advanced (`!dmg.ui_dirty and !dmg.full_repaint`)
        // and every dirty `.inline_dl` stream uses a localized `backdrop_region` split, narrow
        // UI-backing damage strictly to the affected `backdrop_region`(s).
        if (!dmg.ui_dirty and !dmg.full_repaint and !mode_transition_ui_dirty and any_dirty_inline and has_localized_split) {
            var all_dirty_inline_localized = true;
            var narrowed: DamageList = .{};
            for (final_slots) |es| {
                if (!dmg.isExternalDirty(es.layer_id)) continue;
                if (es.mode == .inline_dl) {
                    if (es.backdrop_region) |br| {
                        narrowed.add(br);
                    } else {
                        all_dirty_inline_localized = false;
                        break;
                    }
                }
            }
            if (all_dirty_inline_localized and narrowed.hasAny()) {
                narrowed.clampToViewport(viewport);
                plan_damage = narrowed;
            }
        }
        plan_damage.clampToViewport(viewport);

        const scaled_halo = if (std.math.isFinite(dmg.backdrop_halo) and dmg.backdrop_halo > 0 and std.math.isFinite(paint_scale) and paint_scale > 0)
            @min(@ceil(dmg.backdrop_halo * paint_scale), 512.0)
        else
            0.0;
        const halo_px: i32 = @intFromFloat(scaled_halo);

        self.viewport = viewport;
        self.paint_scale = paint_scale;
        self.color_pipeline = tree.color_pipeline;
        self.background = tree.background;
        self.damage = plan_damage;
        self.ui_dirty = dmg.ui_dirty or any_dirty_inline or mode_transition_ui_dirty;
        self.full_repaint = dmg.full_repaint;
        self.overlay_removed_present = overlay_removed;
        self.backdrop_halo_px = halo_px;
        self.active_backdrops = dmg.active_backdrops;
        self.active_backdrop_len = dmg.active_backdrop_len;
        self.external_slots = self._slots_buf.items;
        self.retained_dls = self._dls_buf.items;
        self.retained_textures = self._textures_buf.items;
        self.paint_ops = self._ops_buf.items;
    }

    pub fn deinit(self: *CompositePlan, gpa: std.mem.Allocator) void {
        self.releaseRetained();
        self._dls_buf.deinit(gpa);
        self._textures_buf.deinit(gpa);
        self._slots_buf.deinit(gpa);
        self._ops_buf.deinit(gpa);
        self._raw_slots.deinit(gpa);
        self._backdrops.deinit(gpa);
        self._upper_draws.deinit(gpa);
        self._prev_slot_states.deinit(gpa);
        self.* = .{ .viewport = .{} };
    }

    /// True when the persistent 1x UI backing texture requires zero 2D re-rasterization this frame.
    pub fn canSkipUiRaster(self: *const CompositePlan) bool {
        return !self.ui_dirty and !self.full_repaint and (self.external_slots.len > 0 or self.overlay_removed_present);
    }

    pub fn hasAnyUnderlayQuads(self: *const CompositePlan) bool {
        for (self.external_slots) |es| {
            if (es.hasUnderlayQuads()) return true;
        }
        return false;
    }

    pub fn hasAnyOverlayQuads(self: *const CompositePlan) bool {
        for (self.external_slots) |es| {
            if (es.isPresentOverlay()) return true;
        }
        return false;
    }

    pub fn hasAnyPresentQuads(self: *const CompositePlan) bool {
        return self.hasAnyUnderlayQuads() or self.hasAnyOverlayQuads();
    }

    fn walkChildren(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        first_child: u32,
        mat: geom.Mat2D,
        clip_rr: geom.RRect,
        has_rrect_clip: bool,
        multi_rrect_clip: bool,
        accum_opacity: f32,
        paint_order: *u32,
        raw_slots: *std.ArrayListUnmanaged(RawSlot),
        backdrops: *std.ArrayListUnmanaged(UpperBackdrop),
        upper_draws: *std.ArrayListUnmanaged(UpperDraw),
        dls: *std.ArrayListUnmanaged(canvas.DisplayList),
        textures: *std.ArrayListUnmanaged(canvas.Texture),
        ops: *std.ArrayListUnmanaged(PlanPaintOp),
        depth: u32,
    ) std.mem.Allocator.Error!geom.Rect {
        var bounds: geom.Rect = .{};
        var child = first_child;
        while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
            const cb = try walkPlan(gpa, tree, child, mat, clip_rr, has_rrect_clip, multi_rrect_clip, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth + 1);
            bounds = geom.Rect.unionRect(bounds, cb);
        }
        return bounds;
    }

    fn walkPlan(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        idx: u32,
        mat: geom.Mat2D,
        clip_rr: geom.RRect,
        has_rrect_clip: bool,
        multi_rrect_clip: bool,
        accum_opacity: f32,
        paint_order: *u32,
        raw_slots: *std.ArrayListUnmanaged(RawSlot),
        backdrops: *std.ArrayListUnmanaged(UpperBackdrop),
        upper_draws: *std.ArrayListUnmanaged(UpperDraw),
        dls: *std.ArrayListUnmanaged(canvas.DisplayList),
        textures: *std.ArrayListUnmanaged(canvas.Texture),
        ops: *std.ArrayListUnmanaged(PlanPaintOp),
        depth: u32,
    ) std.mem.Allocator.Error!geom.Rect {
        if (depth >= MAX_TREE_DEPTH or accum_opacity <= 0.001) return .{};
        const node = tree.nodes.items[idx];
        switch (node.kind) {
            .container => {
                return walkChildren(gpa, tree, node.first_child, mat, clip_rr, has_rrect_clip, multi_rrect_clip, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
            },
            .offset => |pt| {
                const next_mat = mat.translate(pt.x, pt.y);
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_offset = pt });
                const sub = try walkChildren(gpa, tree, node.first_child, next_mat, clip_rr, has_rrect_clip, multi_rrect_clip, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                if (ops.items.len == mark + 1) {
                    ops.shrinkRetainingCapacity(mark);
                    return .{};
                }
                try ops.append(gpa, .restore);
                return if (sub.isValid()) .{ .x = sub.x + pt.x, .y = sub.y + pt.y, .w = sub.w, .h = sub.h } else .{};
            },
            .transform => |tr| {
                const next_mat = mat.applyTransform(tr.xf, tr.pivot_w, tr.pivot_h);
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_transform = tr });
                const sub = try walkChildren(gpa, tree, node.first_child, next_mat, clip_rr, has_rrect_clip, multi_rrect_clip, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                if (ops.items.len == mark + 1) {
                    ops.shrinkRetainingCapacity(mark);
                    return .{};
                }
                try ops.append(gpa, .restore);
                const local_m = geom.Mat2D.identity().applyTransform(tr.xf, tr.pivot_w, tr.pivot_h);
                return local_m.mapRect(sub);
            },
            .opacity => |alpha| {
                const clamped = std.math.clamp(alpha, 0.0, 1.0);
                const next_op = accum_opacity * clamped;
                if (next_op <= 0.001) return .{};
                if (clamped >= 0.999) {
                    return walkChildren(gpa, tree, node.first_child, mat, clip_rr, has_rrect_clip, multi_rrect_clip, next_op, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                }
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_opacity = .{ .bounds = .{}, .alpha = clamped } });
                const sub = try walkChildren(gpa, tree, node.first_child, mat, clip_rr, has_rrect_clip, multi_rrect_clip, next_op, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                if (ops.items.len == mark + 1 or !sub.isValid()) {
                    ops.shrinkRetainingCapacity(mark);
                    return .{};
                }
                ops.items[mark].save_opacity.bounds = sub;
                try ops.append(gpa, .restore);
                return sub;
            },
            .clip_rect => |cr| {
                const next_rect = geom.Rect.intersect(clip_rr.rect, mat.mapRect(cr));
                if (!next_rect.isValid()) return .{};
                const next_clip = geom.RRect{ .rect = next_rect, .radii = clip_rr.radii };
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_clip_rect = cr });
                const sub = try walkChildren(gpa, tree, node.first_child, mat, next_clip, has_rrect_clip, multi_rrect_clip, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                if (ops.items.len == mark + 1) {
                    ops.shrinkRetainingCapacity(mark);
                    return .{};
                }
                try ops.append(gpa, .restore);
                return geom.Rect.intersect(cr, sub);
            },
            .clip_rrect => |rr| {
                const mapped = mat.mapRect(rr.rect);
                const next_rect = geom.Rect.intersect(clip_rr.rect, mapped);
                if (!next_rect.isValid()) return .{};
                const scale = mat.maxAxisScale();
                const scaled_radii = geom.CornerRadii{
                    .top_left = rr.radii.top_left * scale,
                    .top_right = rr.radii.top_right * scale,
                    .bottom_right = rr.radii.bottom_right * scale,
                    .bottom_left = rr.radii.bottom_left * scale,
                };
                const adds_rrect = !scaled_radii.isZero();
                const next_multi = multi_rrect_clip or (has_rrect_clip and adds_rrect);
                const next_has = has_rrect_clip or adds_rrect;
                const next_clip = geom.RRect{
                    .rect = next_rect,
                    .radii = if (adds_rrect) scaled_radii else clip_rr.radii,
                };
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_clip_rrect = rr });
                const sub = try walkChildren(gpa, tree, node.first_child, mat, next_clip, next_has, next_multi, accum_opacity, paint_order, raw_slots, backdrops, upper_draws, dls, textures, ops, depth);
                if (ops.items.len == mark + 1) {
                    ops.shrinkRetainingCapacity(mark);
                    return .{};
                }
                try ops.append(gpa, .restore);
                return geom.Rect.intersect(rr.rect, sub);
            },
            .backdrop_filter => |bf| {
                paint_order.* += 1;
                if (!bf.filter.rect.isValid()) return .{};
                const halo = clampBackdropHalo(bf.filter.blur_sigma, mat.maxAxisScale());
                const clipped_bf = geom.Rect.intersect(mat.mapRect(bf.filter.rect), clip_rr.rect);
                if (clipped_bf.isValid()) {
                    try upper_draws.append(gpa, .{
                        .world_rect = if (halo > 0) clipped_bf.expand(halo) else clipped_bf,
                        .paint_order = paint_order.*,
                    });
                    if (halo > 0) {
                        try backdrops.append(gpa, .{
                            .world_rect = clipped_bf.expand(halo),
                            .sample_rect = clipped_bf.expand(halo + 6.0),
                            .paint_order = paint_order.*,
                        });
                    }
                }
                try ops.append(gpa, .{ .backdrop_filter = bf.filter });
                return bf.filter.rect;
            },
            .punch_hole => |rr| {
                paint_order.* += 1;
                if (!rr.rect.isValid()) return .{};
                const visible = geom.Rect.intersect(mat.mapRect(rr.rect), clip_rr.rect);
                if (visible.isValid()) {
                    try upper_draws.append(gpa, .{ .world_rect = visible, .paint_order = paint_order.* });
                }
                try ops.append(gpa, .{ .punch_hole = rr });
                return rr.rect;
            },
            .display_list => |dn| {
                paint_order.* += 1;
                if (dn.dl.valid()) {
                    const local_b = if (dn.overflow > 0) dn.local_bounds.expand(dn.overflow) else dn.local_bounds;
                    const visible = geom.Rect.intersect(mat.mapRect(local_b), clip_rr.rect);
                    if (visible.isValid()) {
                        try upper_draws.append(gpa, .{ .world_rect = visible, .paint_order = paint_order.* });
                    }
                    try dls.ensureUnusedCapacity(gpa, 1);
                    const dl_idx: u32 = @intCast(dls.items.len);
                    dls.appendAssumeCapacity(dn.dl.retain());
                    try ops.append(gpa, .{ .display_list = dl_idx });
                    return local_b;
                }
                return .{};
            },
            .external_texture => |et| {
                paint_order.* += 1;
                const world = mat.mapRect(et.cmd.dst);
                const visible = geom.Rect.intersect(world, clip_rr.rect);
                if (!visible.isValid()) return .{};
                const axis_aligned = @abs(mat.b) <= 1e-4 and @abs(mat.c) <= 1e-4 and mat.a > 0 and mat.d > 0;
                const slot_idx: u32 = @intCast(raw_slots.items.len);
                try raw_slots.append(gpa, .{
                    .mat = mat,
                    .paint_order = paint_order.*,
                    .axis_aligned = axis_aligned,
                    .multi_rrect_clip = multi_rrect_clip,
                    .slot = .{
                        .layer_id = node.id,
                        .cmd = et.cmd,
                        .world_rect = world,
                        .clip_rrect = clip_rr,
                        .opacity = accum_opacity,
                        .mode = if (et.cmd.alpha_layout != .none) .present_overlay else .present_underlay,
                    },
                });
                try ops.append(gpa, .{ .external_slot = slot_idx });
                return et.cmd.dst;
            },
            .texture_quad => |tq| {
                paint_order.* += 1;
                if (!tq.cmd.clip_rrect.rect.isValid()) return .{};
                const visible = geom.Rect.intersect(mat.mapRect(tq.cmd.clip_rrect.rect), clip_rr.rect);
                if (!visible.isValid() or tq.cmd.texture.inner == null) return .{};
                try upper_draws.append(gpa, .{ .world_rect = visible, .paint_order = paint_order.* });
                try textures.ensureUnusedCapacity(gpa, 1);
                const tex_idx: u32 = @intCast(textures.items.len);
                textures.appendAssumeCapacity(tq.cmd.texture.retain());
                try ops.append(gpa, .{ .texture_quad = .{
                    .tex_idx = tex_idx,
                    .tex_width = tq.cmd.tex_width,
                    .tex_height = tq.cmd.tex_height,
                    .dst = tq.cmd.dst,
                    .clip_rrect = tq.cmd.clip_rrect,
                    .bg_color = tq.cmd.bg_color,
                    .sampling = tq.cmd.sampling,
                } });
                return tq.cmd.clip_rrect.rect;
            },
        }
    }
};

// ---- 2D Shelf-Packed Dirty-Rect Tile Atlas Planner (`PartialPresenter` Core) -

pub const TileRects = struct {
    render_x: i32,
    render_y: i32,
    render_w: i32,
    render_h: i32,
    copy_x: i32,
    copy_y: i32,
    copy_w: i32,
    copy_h: i32,
    atlas_x: i32 = 0,
    atlas_y: i32 = 0,

    pub inline fn srcX(self: TileRects) i32 {
        return self.atlas_x + (self.copy_x - self.render_x);
    }

    pub inline fn srcY(self: TileRects) i32 {
        return self.atlas_y + (self.copy_y - self.render_y);
    }
};

pub const AtlasPlan = struct {
    atlas_w: i32,
    atlas_h: i32,
    tiles: [MAX_DAMAGE_RECTS]TileRects = undefined,
    count: u8 = 0,

    pub inline fn slice(self: *const AtlasPlan) []const TileRects {
        return self.tiles[0..self.count];
    }
};

pub const PartialPlan = union(enum) {
    full,
    atlas: AtlasPlan,
};

fn clampFloatToI32(v: f32, lo: i32, hi: i32) i32 {
    if (!std.math.isFinite(v)) return lo;
    const lo_f: f32 = @floatFromInt(lo);
    const hi_f: f32 = @floatFromInt(hi);
    if (v <= lo_f) return lo;
    if (v >= hi_f) return hi;
    return @intFromFloat(v);
}

fn computePartialPlanImpl(
    phys_w: i32,
    phys_h: i32,
    paint_scale: f32,
    damage_rects: []const geom.Rect,
    fallback_halo_px: i32,
    backdrops: []const BackdropHalo,
) PartialPlan {
    if (phys_w < 64 or phys_h < 64) return .full;
    if (!std.math.isFinite(paint_scale) or paint_scale <= 0) return .full;
    if (damage_rects.len == 0 or damage_rects.len > MAX_DAMAGE_RECTS) return .full;

    const aa_pad: f32 = 2.0;
    const gutter: i32 = 4;
    const default_halo: i32 = @min(@max(0, fallback_halo_px), 512);

    var tiles: [MAX_DAMAGE_RECTS]TileRects = undefined;
    var tile_halos: [MAX_DAMAGE_RECTS]i32 = undefined;
    var count: usize = 0;
    var total_copy_area: i64 = 0;
    var total_render_area: i64 = 0;
    var max_tile_w: i32 = 0;

    for (damage_rects) |d| {
        if (!d.isValid()) return .full;
        const cx0 = clampFloatToI32(@floor(d.x * paint_scale) - aa_pad, 0, phys_w);
        const cy0 = clampFloatToI32(@floor(d.y * paint_scale) - aa_pad, 0, phys_h);
        const cx1 = clampFloatToI32(@ceil((d.x + d.w) * paint_scale) + aa_pad, 0, phys_w);
        const cy1 = clampFloatToI32(@ceil((d.y + d.h) * paint_scale) + aa_pad, 0, phys_h);
        if (cx1 <= cx0 or cy1 <= cy0) continue;

        var tile_halo: i32 = default_halo;
        if (backdrops.len > 0) {
            var local_max: f32 = 0;
            for (backdrops) |bh| {
                if (geom.Rect.overlaps(d.expand(2.0), bh.world_rect)) {
                    local_max = @max(local_max, bh.halo);
                }
            }
            tile_halo = if (local_max > 0)
                @intFromFloat(@min(@ceil(local_max * paint_scale), 512.0))
            else
                0;
        }

        const rx0 = @max(0, cx0 - tile_halo);
        const ry0 = @max(0, cy0 - tile_halo);
        const rx1 = @min(phys_w, cx1 + tile_halo);
        const ry1 = @min(phys_h, cy1 + tile_halo);
        const rw = rx1 - rx0;
        const rh = ry1 - ry0;

        tiles[count] = .{
            .render_x = rx0,
            .render_y = ry0,
            .render_w = rw,
            .render_h = rh,
            .copy_x = cx0,
            .copy_y = cy0,
            .copy_w = cx1 - cx0,
            .copy_h = cy1 - cy0,
        };
        tile_halos[count] = tile_halo;
        total_copy_area += @as(i64, cx1 - cx0) * @as(i64, cy1 - cy0);
        total_render_area += @as(i64, rw + gutter) * @as(i64, rh + gutter);
        max_tile_w = @max(max_tile_w, rw);
        count += 1;
    }

    if (count == 0) return .full;
    const win_area: i64 = @as(i64, phys_w) * @as(i64, phys_h);
    if (total_copy_area * 100 >= win_area * 35) return .full;

    // 2D Best-Fit Decreasing-Height (BFDH) shelf packing into a 64px-aligned atlas.
    var order: [MAX_DAMAGE_RECTS]u8 = undefined;
    for (0..count) |idx| order[idx] = @intCast(idx);
    var i: usize = 1;
    while (i < count) : (i += 1) {
        const key = order[i];
        const kh = tiles[key].render_h;
        const kw = tiles[key].render_w;
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = order[j - 1];
            const ph = tiles[prev].render_h;
            const pw = tiles[prev].render_w;
            if (ph > kh or (ph == kh and pw >= kw)) break;
            order[j] = prev;
        }
        order[j] = key;
    }

    const ideal_w_f = @ceil(@sqrt(@as(f64, @floatFromInt(total_render_area)) * 1.25));
    const ideal_w: i32 = @intFromFloat(@min(@as(f64, @floatFromInt(phys_w)), @max(64.0, ideal_w_f)));
    const shelf_cap_w = @min(phys_w, @max(max_tile_w, (ideal_w + 63) & ~@as(i32, 63)));

    const Shelf = struct {
        y: i32,
        h: i32,
        cur_x: i32,
    };
    var shelves: [MAX_DAMAGE_RECTS]Shelf = undefined;
    var shelf_count: usize = 0;
    var used_w: i32 = 0;
    var next_shelf_y: i32 = 0;

    for (order[0..count]) |orig_idx| {
        const t = &tiles[orig_idx];
        var best_s: ?usize = null;
        var best_rem: i32 = std.math.maxInt(i32);
        for (shelves[0..shelf_count], 0..) |sh, si| {
            const start_x = if (sh.cur_x == 0) 0 else sh.cur_x + gutter;
            if (start_x + t.render_w <= shelf_cap_w and t.render_h <= sh.h) {
                const rem = shelf_cap_w - (start_x + t.render_w);
                if (rem < best_rem) {
                    best_rem = rem;
                    best_s = si;
                }
            }
        }

        if (best_s) |si| {
            const start_x = if (shelves[si].cur_x == 0) 0 else shelves[si].cur_x + gutter;
            t.atlas_x = start_x;
            t.atlas_y = shelves[si].y;
            shelves[si].cur_x = start_x + t.render_w;
            used_w = @max(used_w, shelves[si].cur_x);
        } else {
            const sy = next_shelf_y;
            t.atlas_x = 0;
            t.atlas_y = sy;
            shelves[shelf_count] = .{
                .y = sy,
                .h = t.render_h,
                .cur_x = t.render_w,
            };
            shelf_count += 1;
            used_w = @max(used_w, t.render_w);
            next_shelf_y = sy + t.render_h + gutter;
        }
    }

    const raw_h = next_shelf_y - gutter;
    const aligned_w = (used_w + 63) & ~@as(i32, 63);
    const aligned_h = (raw_h + 63) & ~@as(i32, 63);
    const atlas_area: i64 = @as(i64, aligned_w) * @as(i64, aligned_h);
    if (atlas_area * 100 >= win_area * 50) return .full;

    // Issue #47 / millken/zi#909: when a backdrop-blur tile is clamped against the viewport
    // edge (so margin < halo) and sits next to unpainted atlas gutter/64px padding, Gaussian blur
    // sampling would bleed transparent padding pixels into the copied edge. Fall back to `.full`.
    for (0..count) |idx| {
        const halo = tile_halos[idx];
        if (halo > 0) {
            const t = tiles[idx];
            const left_margin = t.copy_x - t.render_x;
            const top_margin = t.copy_y - t.render_y;
            const right_margin = (t.render_x + t.render_w) - (t.copy_x + t.copy_w);
            const bottom_margin = (t.render_y + t.render_h) - (t.copy_y + t.copy_h);
            if ((t.atlas_x > 0 and left_margin < halo) or
                (t.atlas_y > 0 and top_margin < halo) or
                (t.atlas_x + t.render_w < aligned_w and right_margin < halo) or
                (t.atlas_y + t.render_h < aligned_h and bottom_margin < halo))
            {
                return .full;
            }
        }
    }

    var plan = AtlasPlan{
        .atlas_w = aligned_w,
        .atlas_h = aligned_h,
        .count = @intCast(count),
    };
    @memcpy(plan.tiles[0..count], tiles[0..count]);
    return .{ .atlas = plan };
}

/// Pack `1..MAX_DAMAGE_RECTS` logical dirty rects into a single 64px-aligned 2D shelf-packed
/// physical tile-atlas render pass. Falls back to `.full` when copy area >= 35% of window area
/// or packed atlas area >= 50% of window area.
pub fn computePartialPlan(
    phys_w: i32,
    phys_h: i32,
    paint_scale: f32,
    damage_rects: []const geom.Rect,
    backdrop_halo_px: i32,
) PartialPlan {
    return computePartialPlanImpl(phys_w, phys_h, paint_scale, damage_rects, backdrop_halo_px, &.{});
}

/// Pack `plan.damage` with localized per-tile backdrop halo margins (only tiles overlapping an
/// active `BackdropFilter` pay the `3*sigma` render context expansion).
pub fn computePartialPlanForComposite(
    phys_w: i32,
    phys_h: i32,
    plan: *const CompositePlan,
) PartialPlan {
    return computePartialPlanImpl(
        phys_w,
        phys_h,
        plan.paint_scale,
        plan.damage.slice(),
        plan.backdrop_halo_px,
        plan.active_backdrops[0..plan.active_backdrop_len],
    );
}

/// Extracted consume-once EGL swap damage metadata for the last presented frame.
pub const PendingSwapDamage = struct {
    count: usize,
    phys_h: i32,
};

/// Zero-heap-allocation 4-frame physical damage history ring for `EGL_EXT_buffer_age`
/// Pass 3 scissor updates and `EGL_KHR_swap_buffers_with_damage` submission.
pub const SwapchainDamageRing = struct {
    pub const HISTORY_LEN: usize = 4;

    const FrameDamage = struct {
        rects: [MAX_DAMAGE_RECTS][4]i32 = undefined,
        len: usize = 0,
        full: bool = true,
    };

    history: [HISTORY_LEN]FrameDamage = @splat(.{}),
    head: usize = 0,
    valid_len: usize = 0,
    phys_w: i32 = 0,
    phys_h: i32 = 0,

    pub fn reset(self: *SwapchainDamageRing) void {
        self.head = 0;
        self.valid_len = 0;
        self.phys_w = 0;
        self.phys_h = 0;
    }

    /// Convert top-left physical rect `(x, y, w, h)` to EGL bottom-left origin `(x, phys_h - (y + h), w, h)`.
    pub fn toEglBottomLeftRect(rect: [4]i32, phys_h: i32) [4]i32 {
        return .{ rect[0], phys_h - (rect[1] + rect[3]), rect[2], rect[3] };
    }

    fn clampRect(rect: [4]i32, phys_w: i32, phys_h: i32) ?[4]i32 {
        const x0 = @max(@as(i32, 0), rect[0]);
        const y0 = @max(@as(i32, 0), rect[1]);
        const x1 = @min(phys_w, rect[0] +| rect[2]);
        const y1 = @min(phys_h, rect[1] +| rect[3]);
        if (x1 <= x0 or y1 <= y0) return null;
        return .{ x0, y0, x1 - x0, y1 - y0 };
    }

    fn rectArea(r: [4]i32) u64 {
        if (r[2] <= 0 or r[3] <= 0) return 0;
        return @as(u64, @intCast(r[2])) * @as(u64, @intCast(r[3]));
    }

    fn mergeInto(out: *[MAX_DAMAGE_RECTS][4]i32, count: *usize, rect: [4]i32) void {
        var cur = rect;
        // Repeatedly coalesce any intersecting or edge-adjacent rect so union stays compact.
        while (true) {
            var merged = false;
            var i: usize = 0;
            while (i < count.*) {
                const b = out[i];
                const ax1 = cur[0] +| cur[2];
                const ay1 = cur[1] +| cur[3];
                const bx1 = b[0] +| b[2];
                const by1 = b[1] +| b[3];
                if (cur[0] <= bx1 and b[0] <= ax1 and cur[1] <= by1 and b[1] <= ay1) {
                    const nx0 = @min(cur[0], b[0]);
                    const ny0 = @min(cur[1], b[1]);
                    const nx1 = @max(ax1, bx1);
                    const ny1 = @max(ay1, by1);
                    cur = .{ nx0, ny0, nx1 - nx0, ny1 - ny0 };
                    count.* -= 1;
                    out[i] = out[count.*];
                    merged = true;
                    break;
                }
                i += 1;
            }
            if (!merged) break;
        }
        if (count.* < MAX_DAMAGE_RECTS) {
            out[count.*] = cur;
            count.* += 1;
            return;
        }
        // Full capacity: fold into the slot producing the smallest bounding-box area increase.
        var best_idx: usize = 0;
        var best_waste: u64 = std.math.maxInt(u64);
        var best_rect: [4]i32 = cur;
        for (0..count.*) |i| {
            const b = out[i];
            const nx0 = @min(cur[0], b[0]);
            const ny0 = @min(cur[1], b[1]);
            const nx1 = @max(cur[0] +| cur[2], b[0] +| b[2]);
            const ny1 = @max(cur[1] +| cur[3], b[1] +| b[3]);
            const u = [4]i32{ nx0, ny0, nx1 - nx0, ny1 - ny0 };
            const waste = rectArea(u) -| (rectArea(b) +| rectArea(cur));
            if (waste < best_waste) {
                best_waste = waste;
                best_idx = i;
                best_rect = u;
            }
        }
        out[best_idx] = best_rect;
    }

    pub fn recordFrame(self: *SwapchainDamageRing, phys_w: i32, phys_h: i32, rects: []const [4]i32, is_full: bool) void {
        if (phys_w <= 0 or phys_h <= 0) {
            self.reset();
            return;
        }
        if (self.phys_w != phys_w or self.phys_h != phys_h) {
            self.reset();
            self.phys_w = phys_w;
            self.phys_h = phys_h;
        }
        self.head = (self.head + 1) % HISTORY_LEN;
        if (self.valid_len < HISTORY_LEN) self.valid_len += 1;
        if (is_full or rects.len > MAX_DAMAGE_RECTS) {
            self.history[self.head] = .{ .len = 0, .full = true };
            return;
        }
        var entry: FrameDamage = .{ .len = 0, .full = false };
        for (rects) |r| {
            if (clampRect(r, phys_w, phys_h)) |c| {
                entry.rects[entry.len] = c;
                entry.len += 1;
            }
        }
        self.history[self.head] = entry;
    }

    /// Compute the merged top-left physical damage rects required to update a backbuffer of `age`.
    /// Returns `null` when the caller must fall back to a full-screen present (unknown/stale age,
    /// resize, full-frame history entry, empty result, or merged area >= 50% of the window).
    pub fn unionForAge(
        self: *const SwapchainDamageRing,
        age: i32,
        current_rects: []const [4]i32,
        phys_w: i32,
        phys_h: i32,
        out: *[MAX_DAMAGE_RECTS][4]i32,
    ) ?usize {
        if (phys_w <= 0 or phys_h <= 0) return null;
        if (age < 1 or age > @as(i32, @intCast(HISTORY_LEN))) return null;
        if (self.valid_len == 0 or self.phys_w != phys_w or self.phys_h != phys_h) return null;
        const prior_frames: usize = @intCast(age - 1);
        if (@as(usize, @intCast(age)) > self.valid_len) return null;

        var count: usize = 0;
        var step: usize = 0;
        while (step < prior_frames) : (step += 1) {
            const idx = (self.head + HISTORY_LEN - step) % HISTORY_LEN;
            const fd = self.history[idx];
            if (fd.full) return null;
            for (fd.rects[0..fd.len]) |r| {
                mergeInto(out, &count, r);
            }
        }
        for (current_rects) |r| {
            if (clampRect(r, phys_w, phys_h)) |c| {
                mergeInto(out, &count, c);
            }
        }
        if (count == 0) return null;

        const window_area: u64 = @as(u64, @intCast(phys_w)) * @as(u64, @intCast(phys_h));
        var sum_area: u64 = 0;
        for (out[0..count]) |r| {
            sum_area +|= rectArea(r);
        }
        if (sum_area *| 2 >= window_area) return null;
        return count;
    }
};

test "DamageTracker & CompositePlan: pure ExternalTexture swap skips UI raster, BackdropFilter triggers inline fallback" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 1280, .h = 800 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x0F172A));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, .{ .x = 0, .y = 720, .w = 1280, .h = 80 });
    defer hud_rec.deinit();
    try hud_rec.fillRoundedRect(.{ .x = 440, .y = 732, .w = 400, .h = 48 }, geom.CornerRadii.all(24), geom.Color.hexAlpha(0x000000, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    const stream = ext.ExternalStreamId.pack(0, 1);
    const video_box = geom.Rect{ .x = 100, .y = 80, .w = 640, .h = 360 };

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: initial seed -> full repaint, ui_dirty = true, video uses .present_underlay.
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(16) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = .{ .x = 0, .y = 720, .w = 1280, .h = 80 }, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expect(dmg.full_repaint);
        try std.testing.expect(dmg.ui_dirty);

        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), plan.external_slots.len);
        try std.testing.expectEqual(ExternalCompositeMode.present_underlay, plan.external_slots[0].mode);
        try std.testing.expect(!plan.canSkipUiRaster());
    }

    // Frame 2: ONLY video `frame_gen` advances (1 -> 2), UI DLs unchanged -> ui_dirty = false, canSkipUiRaster() = true!
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(16) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = 2,
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = .{ .x = 0, .y = 720, .w = 1280, .h = 80 }, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expect(!dmg.full_repaint);
        try std.testing.expect(!dmg.ui_dirty);
        try std.testing.expectEqual(@as(u8, 1), dmg.damage.len);
        try std.testing.expect(approxEqRect(video_box, dmg.damage.rects[0]));

        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.present_underlay, plan.external_slots[0].mode);
        try std.testing.expect(plan.canSkipUiRaster());
    }

    // Frame 3: frosted-glass BackdropFilter placed on top of video -> switches to .inline_dl with localized hybrid underlay strips!
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(16) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = 3,
        });
        _ = try tree.addBackdropFilter(gpa, root, 5, .{
            .filter = .{ .rect = .{ .x = 200, .y = 360, .w = 300, .h = 60 }, .blur_sigma = 12.0 },
            .dl_gen = 1,
        });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
        try std.testing.expect(plan.external_slots[0].backdrop_region != null);
        try std.testing.expect(plan.external_slots[0].underlay_clip_count >= 1);
        try std.testing.expect(!plan.canSkipUiRaster());
    }

    // Frame 4: steady frosted-glass bar + video `frame_gen` advances (3 -> 4) -> narrows UI damage to `backdrop_region` (< 35% -> PartialPlan.atlas)!
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(16) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = 4,
        });
        _ = try tree.addBackdropFilter(gpa, root, 5, .{
            .filter = .{ .rect = .{ .x = 200, .y = 360, .w = 300, .h = 60 }, .blur_sigma = 12.0 },
            .dl_gen = 1,
        });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.ui_dirty);
        try std.testing.expect(plan.damage.bounds().?.area() < video_box.area() * 0.5);
        try std.testing.expect(computePartialPlanForComposite(2560, 1600, &plan) == .atlas);
    }

    // Frame 5: paused video + static frosted-glass bar (`frame_gen` & `dl_gen` unchanged) -> `ui_dirty = false`!
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(16) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = 4,
        });
        _ = try tree.addBackdropFilter(gpa, root, 5, .{
            .filter = .{ .rect = .{ .x = 200, .y = 360, .w = 300, .h = 60 }, .blur_sigma = 12.0 },
            .dl_gen = 1,
        });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        defer plan.deinit(gpa);
        try std.testing.expect(!plan.ui_dirty);
        try std.testing.expect(!plan.damage.hasAny());
    }
}

test "computePartialPlan packs up to 16 scattered dirty rects in 2D shelves and TileGridMask coalesces high-density bursts" {
    const rects = [_]geom.Rect{
        .{ .x = 20, .y = 20, .w = 60, .h = 40 },
        .{ .x = 900, .y = 600, .w = 80, .h = 50 },
    };
    const p = computePartialPlan(2560, 1600, 2.0, &rects, 0);
    switch (p) {
        .full => return error.ExpectedAtlasPlan,
        .atlas => |a| {
            try std.testing.expectEqual(@as(u8, 2), a.count);
            try std.testing.expectEqual(@as(i32, 0), a.atlas_w & 63);
            try std.testing.expectEqual(@as(i32, 0), a.atlas_h & 63);
        },
    }

    // 12 scattered 32x32 indicators + 1 wide 800x28 header bar pack into compact 2D shelves instead of degrading to .full.
    var multi: [13]geom.Rect = undefined;
    multi[0] = .{ .x = 40, .y = 12, .w = 800, .h = 28 };
    for (0..12) |k| {
        const col: f32 = @floatFromInt(k % 4);
        const row: f32 = @floatFromInt(k / 4);
        multi[k + 1] = .{ .x = 80.0 + col * 300.0, .y = 120.0 + row * 220.0, .w = 32, .h = 32 };
    }
    const p_multi = computePartialPlan(1920, 1080, 1.0, &multi, 0);
    switch (p_multi) {
        .full => return error.ExpectedShelfPackedAtlas,
        .atlas => |a| {
            try std.testing.expectEqual(@as(u8, 13), a.count);
            var saw_nonzero_x = false;
            for (a.slice()) |t| {
                if (t.atlas_x > 0) saw_nonzero_x = true;
            }
            try std.testing.expect(saw_nonzero_x);
            try std.testing.expect(a.atlas_h <= 192);
        },
    }

    // 40 scattered micro-animations along top & bottom rows coalesce via 64px TileGridMask without spanning the clean middle.
    const vp = geom.Rect{ .x = 0, .y = 0, .w = 1920, .h = 1080 };
    var grid = TileGridMask.init(vp);
    for (0..20) |k| {
        const fx: f32 = @as(f32, @floatFromInt(k)) * 90.0 + 10.0;
        grid.mark(.{ .x = fx, .y = 10, .w = 12, .h = 12 });
        grid.mark(.{ .x = fx, .y = 1040, .w = 12, .h = 12 });
    }
    const coalesced = grid.extractDamageList(vp);
    try std.testing.expect(coalesced.hasAny());
    try std.testing.expect(coalesced.len <= MAX_DAMAGE_RECTS);
    try std.testing.expect(computePartialPlan(1920, 1080, 1.0, coalesced.slice(), 0) == .atlas);

    const huge = [_]geom.Rect{.{ .x = 0, .y = 0, .w = 1000, .h = 600 }};
    try std.testing.expect(computePartialPlan(1280, 800, 1.0, &huge, 0) == .full);
}

test "backdrop filter toggle damages full overlapping external texture rect" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 1280, .h = 800 };
    const video_box = geom.Rect{ .x = 100, .y = 100, .w = 640, .h = 360 };
    const bf_box = geom.Rect{ .x = 200, .y = 200, .w = 120, .h = 60 };
    const stream = ext.ExternalStreamId.pack(0, 1);

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: video + backdrop filter -> inline_dl
    tree.clear();
    const r1 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r1, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, r1, 2, .{ .filter = .{ .rect = bf_box, .blur_sigma = 8.0 }, .dl_gen = 1 });
    const d1 = try tracker.compute(gpa, &tree, viewport);
    var p1 = try CompositePlan.build(gpa, &tree, d1, viewport, 1.0);
    defer p1.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.inline_dl, p1.external_slots[0].mode);

    // Frame 2: remove backdrop filter with frame_gen unchanged -> full video_box damaged
    tree.clear();
    const r2 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r2, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    const d2 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d2.ui_dirty);
    try std.testing.expect(d2.damage.hasAny());
    var covers_video = false;
    for (d2.damage.slice()) |dr| {
        if (dr.x <= video_box.x and dr.y <= video_box.y and
            dr.x + dr.w >= video_box.x + video_box.w and
            dr.y + dr.h >= video_box.y + video_box.h)
        {
            covers_video = true;
        }
    }
    try std.testing.expect(covers_video);
    var p2 = try CompositePlan.build(gpa, &tree, d2, viewport, 1.0);
    defer p2.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.present_underlay, p2.external_slots[0].mode);
    try std.testing.expect(!p2.canSkipUiRaster());
}

test "adjacent backdrop filter halo toggle damages external texture rect" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 1280, .h = 800 };
    const video_box = geom.Rect{ .x = 100, .y = 100, .w = 640, .h = 360 };
    // Shares bottom edge y=460 with video_box: unexpanded rects do not overlap, but 3*sigma halo does.
    const bar_box = geom.Rect{ .x = 100, .y = 460, .w = 640, .h = 48 };
    const stream = ext.ExternalStreamId.pack(0, 1);

    const coversRect = struct {
        fn check(dmg: DamageResult, target: geom.Rect) bool {
            for (dmg.damage.slice()) |dr| {
                if (dr.x <= target.x and dr.y <= target.y and
                    dr.x + dr.w >= target.x + target.w and
                    dr.y + dr.h >= target.y + target.h)
                {
                    return true;
                }
            }
            return false;
        }
    }.check;

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: video + adjacent frosted control bar -> halo overlaps video -> inline_dl
    tree.clear();
    const r1 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r1, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, r1, 2, .{ .filter = .{ .rect = bar_box, .blur_sigma = 8.0 }, .dl_gen = 1 });
    const d1 = try tracker.compute(gpa, &tree, viewport);
    var p1 = try CompositePlan.build(gpa, &tree, d1, viewport, 1.0);
    defer p1.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.inline_dl, p1.external_slots[0].mode);

    // Frame 2: remove bar (frame_gen unchanged) -> must damage full video_box and re-rasterize punch-hole
    tree.clear();
    const r2 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r2, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    const d2 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d2.ui_dirty);
    try std.testing.expect(coversRect(d2, video_box));
    var p2 = try CompositePlan.build(gpa, &tree, d2, viewport, 1.0);
    defer p2.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.present_underlay, p2.external_slots[0].mode);
    try std.testing.expect(!p2.canSkipUiRaster());

    // Frame 3: re-add touching bar -> must damage full video_box for inline_dl switch
    tree.clear();
    const r3 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r3, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, r3, 2, .{ .filter = .{ .rect = bar_box, .blur_sigma = 8.0 }, .dl_gen = 1 });
    const d3 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d3.ui_dirty);
    try std.testing.expect(coversRect(d3, video_box));
    var p3 = try CompositePlan.build(gpa, &tree, d3, viewport, 1.0);
    defer p3.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.inline_dl, p3.external_slots[0].mode);
    try std.testing.expect(!p3.canSkipUiRaster());

    // Frame 4: keep bar in place but collapse blur_sigma to 0 -> halo shrinks off video -> damage video_box
    tree.clear();
    const r4 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r4, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, r4, 2, .{ .filter = .{ .rect = bar_box, .blur_sigma = 0.0 }, .dl_gen = 1 });
    const d4 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d4.ui_dirty);
    try std.testing.expect(coversRect(d4, video_box));
    var p4 = try CompositePlan.build(gpa, &tree, d4, viewport, 1.0);
    defer p4.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.present_underlay, p4.external_slots[0].mode);
    try std.testing.expect(!p4.canSkipUiRaster());

    // Frame 5: only video frame_gen advances -> safe to resume zero-raster fast path
    tree.clear();
    const r5 = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, r5, 1, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = 2 });
    _ = try tree.addBackdropFilter(gpa, r5, 2, .{ .filter = .{ .rect = bar_box, .blur_sigma = 0.0 }, .dl_gen = 1 });
    const d5 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(!d5.ui_dirty);
    var p5 = try CompositePlan.build(gpa, &tree, d5, viewport, 1.0);
    defer p5.deinit(gpa);
    try std.testing.expectEqual(ExternalCompositeMode.present_underlay, p5.external_slots[0].mode);
    try std.testing.expect(p5.canSkipUiRaster());
}

test "CompositePlan degrades external slots beyond MAX_PRESENT_UNDERLAY_SLOTS to inline_dl" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 1920, .h = 1080 };
    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    const total = MAX_PRESENT_UNDERLAY_SLOTS + 1;
    var i: usize = 0;
    while (i < total) : (i += 1) {
        const x: f32 = @floatFromInt((i % 5) * 100);
        const y: f32 = @floatFromInt((i / 5) * 100);
        _ = try tree.addExternalTexture(gpa, root, @intCast(i + 1), .{
            .cmd = .{ .stream = ext.ExternalStreamId.pack(@intCast(i), 1), .dst = .{ .x = x, .y = y, .w = 80, .h = 60 } },
            .frame_gen = 1,
        });
    }
    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expectEqual(total, plan.external_slots.len);
    i = 0;
    while (i < MAX_PRESENT_UNDERLAY_SLOTS) : (i += 1) {
        try std.testing.expectEqual(ExternalCompositeMode.present_underlay, plan.external_slots[i].mode);
    }
    try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[MAX_PRESENT_UNDERLAY_SLOTS].mode);
    try std.testing.expect(plan.ui_dirty);
}

test "P3/P4: DamageTracker.computeWithScale forces full_repaint on DPI scale, resize, and ColorPipeline change" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 400, .h = 300 };
    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(viewport, geom.Color.rgba(0.1, 0.2, 0.3, 1.0));
    var dl = try rec.finish();
    defer dl.release();

    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });

    // Frame 1 at 1.0x -> full_repaint = true
    const d1 = try tracker.computeWithScale(gpa, &tree, viewport, 1.0);
    try std.testing.expect(d1.full_repaint);
    try std.testing.expect(d1.ui_dirty);

    // Frame 2 unchanged at 1.0x -> no damage, no full_repaint
    const d2 = try tracker.computeWithScale(gpa, &tree, viewport, 1.0);
    try std.testing.expect(!d2.full_repaint);
    try std.testing.expect(!d2.ui_dirty);

    // Frame 3 switches monitor DPI to 2.0x -> must force full_repaint
    const d3 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    try std.testing.expect(d3.full_repaint);
    try std.testing.expect(d3.ui_dirty);

    // Frame 4 switches monitor color space to Display P3 HDR linear -> must force full_repaint
    tree.color_pipeline = geom.ColorPipeline.display_p3_linear;
    const d4 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    try std.testing.expect(d4.full_repaint);
    try std.testing.expect(d4.ui_dirty);

    // Frame 5 unchanged on Display P3 -> clean
    const d5 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    try std.testing.expect(!d5.full_repaint);

    // Frame 6 viewport resize -> must force full_repaint
    const d6 = try tracker.computeWithScale(gpa, &tree, .{ .x = 0, .y = 0, .w = 480, .h = 300 }, 2.0);
    try std.testing.expect(d6.full_repaint);
    try std.testing.expect(d6.ui_dirty);
}

test "CompositePlan.buildInto reuses buffers with zero steady-state allocations" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 800, .h = 600 };

    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(.{ .x = 0, .y = 0, .w = 100, .h = 50 }, geom.Color.hex(0x3B82F6));
    var dl = try rec.finish();
    defer dl.release();

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);
    var plan: CompositePlan = .{};
    defer plan.deinit(gpa);

    const buildTree = struct {
        fn run(a: std.mem.Allocator, t: *LayerTree, card: canvas.DisplayList, gen: u32) !void {
            t.clear();
            const root = try t.addRoot(a);
            var j: u32 = 0;
            while (j < 16) : (j += 1) {
                _ = try t.addDisplayList(a, root, 10 + j, .{
                    .dl = card,
                    .local_bounds = .{ .x = @floatFromInt(j * 40), .y = 10, .w = 32, .h = 32 },
                    .dl_gen = if (j == 3) gen else 1,
                });
            }
            _ = try t.addExternalTexture(a, root, 99, .{
                .cmd = .{ .stream = ext.ExternalStreamId.pack(1, 1), .dst = .{ .x = 10, .y = 100, .w = 160, .h = 90 } },
                .frame_gen = gen,
            });
        }
    }.run;

    // Warm frame 1 with real allocator
    try buildTree(gpa, &tree, dl, 1);
    const d1 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    try plan.buildInto(gpa, &tree, d1, viewport, 2.0);
    try std.testing.expectEqual(@as(usize, 16), plan.retained_dls.len);
    try std.testing.expectEqual(@as(usize, 1), plan.external_slots.len);

    // Steady-state frame 2 must perform ZERO allocations in `buildInto`
    try buildTree(gpa, &tree, dl, 2);
    const d2 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try plan.buildInto(failing.allocator(), &tree, d2, viewport, 2.0);
    try std.testing.expect(!failing.has_induced_failure);
    try std.testing.expectEqual(@as(usize, 16), plan.retained_dls.len);
    try std.testing.expectEqual(@as(usize, 1), plan.external_slots.len);
}

test "Issue #47: partial-present backdrop-blur padded-tile edge bleed guard (zi#909)" {
    const bd = [_]BackdropHalo{
        .{ .world_rect = .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .halo = 12.0 },
    };

    // 1. Right-edge dirty rect overlapping BackdropFilter -> clamped right_margin < halo with 64px atlas padding -> .full
    const right_dmg = [_]geom.Rect{.{ .x = 770, .y = 200, .w = 30, .h = 40 }};
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &right_dmg, 0, &bd) == .full);

    // 2. Bottom-edge dirty rect overlapping BackdropFilter -> clamped bottom_margin < halo with 64px atlas padding -> .full
    const bottom_dmg = [_]geom.Rect{.{ .x = 300, .y = 570, .w = 40, .h = 30 }};
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &bottom_dmg, 0, &bd) == .full);

    // 3. Multi-tile shelf packing where a left/top-edge clamped tile lands at atlas_x > 0 or atlas_y > 0 -> .full
    const multi_dmg = [_]geom.Rect{
        .{ .x = 200, .y = 200, .w = 60, .h = 60 },
        .{ .x = 0, .y = 0, .w = 30, .h = 40 },
    };
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &multi_dmg, 0, &bd) == .full);

    // 4. Interior dirty rect overlapping BackdropFilter (all 4 margins >= halo) -> .atlas
    const interior_dmg = [_]geom.Rect{.{ .x = 200, .y = 200, .w = 40, .h = 40 }};
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &interior_dmg, 0, &bd) == .atlas);

    // 5. Right/bottom-edge dirty rect NOT overlapping any BackdropFilter (tile_halo == 0) -> .atlas
    const far_bd = [_]BackdropHalo{
        .{ .world_rect = .{ .x = 0, .y = 0, .w = 100, .h = 100 }, .halo = 12.0 },
    };
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &right_dmg, 0, &far_bd) == .atlas);
    try std.testing.expect(computePartialPlanImpl(800, 600, 1.0, &bottom_dmg, 0, &far_bd) == .atlas);
}

test "T8b: CompositePlan.buildInto retains/releases texture_quad with zero steady-state allocations and OOM safety" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 800, .h = 600 };

    const ReleaseTracker = struct {
        released: u32 = 0,
        fn cb(ctx: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.released += 1;
        }
    };

    var rel1 = ReleaseTracker{};
    var rel2 = ReleaseTracker{};
    var tex1 = canvas.Texture.createFromRgbaOwned(gpa, 4 * 4 * 4, 4, 4, ReleaseTracker.cb, &rel1).?;
    var tex2 = canvas.Texture.createFromRgbaOwned(gpa, 4 * 4 * 4, 4, 4, ReleaseTracker.cb, &rel2).?;

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);
    var plan: CompositePlan = .{};
    defer plan.deinit(gpa);

    const buildTree = struct {
        fn run(a: std.mem.Allocator, t: *LayerTree, tex: canvas.Texture, gen: u64, bg: ?geom.Color) !void {
            t.clear();
            t.background = bg;
            const root = try t.addRoot(a);
            _ = try t.addTextureQuad(a, root, 10, .{
                .cmd = .{
                    .texture = tex,
                    .tex_width = 4,
                    .tex_height = 4,
                    .dst = .{ .x = 0, .y = 0, .w = 120, .h = 120 },
                    .clip_rrect = .{ .rect = .{ .x = 0, .y = 0, .w = 120, .h = 120 }, .radii = geom.CornerRadii.all(12) },
                    .bg_color = geom.Color.hex(0x1E293B),
                },
                .tex_gen = gen,
            });
        }
    }.run;

    // Frame 1: warm build retains tex1 and emits draw_paint + texture_quad.
    try buildTree(gpa, &tree, tex1, 1, geom.Color.hex(0x0F172A));
    const d1 = try tracker.compute(gpa, &tree, viewport);
    try plan.buildInto(gpa, &tree, d1, viewport, 1.0);
    try std.testing.expectEqual(@as(usize, 1), plan.retained_textures.len);
    try std.testing.expect(plan.background != null);
    try std.testing.expect(plan.paint_ops.len >= 2);
    try std.testing.expect(plan.paint_ops[0] == .draw_paint);

    // Caller drops its own reference while plan still holds tex1 -> must stay alive.
    tex1.release();
    try std.testing.expectEqual(@as(u32, 0), rel1.released);

    // Frame 2: steady-state rebuild with tex2 must perform ZERO allocations and release tex1.
    try buildTree(gpa, &tree, tex2, 2, geom.Color.hex(0x0F172A));
    const d2 = try tracker.compute(gpa, &tree, viewport);
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try plan.buildInto(failing.allocator(), &tree, d2, viewport, 1.0);
    try std.testing.expect(!failing.has_induced_failure);
    try std.testing.expectEqual(@as(u32, 1), rel1.released);
    try std.testing.expectEqual(@as(usize, 1), plan.retained_textures.len);

    // releaseRetained releases tex2 without freeing capacities; caller drop destroys tex2.
    tex2.release();
    try std.testing.expectEqual(@as(u32, 0), rel2.released);
    plan.releaseRetained();
    try std.testing.expectEqual(@as(u32, 1), rel2.released);

    // OOM injection during fresh buildInto must never leak texture refcounts.
    var rel3 = ReleaseTracker{};
    var tex3 = canvas.Texture.createFromRgbaOwned(gpa, 4 * 4 * 4, 4, 4, ReleaseTracker.cb, &rel3).?;
    defer tex3.release();
    try buildTree(gpa, &tree, tex3, 3, geom.Color.hex(0x0F172A));
    const d3 = try tracker.compute(gpa, &tree, viewport);
    var fail_idx: usize = 0;
    while (fail_idx < 12) : (fail_idx += 1) {
        var oom_plan: CompositePlan = .{};
        defer oom_plan.deinit(gpa);
        var oom_alloc = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        oom_plan.buildInto(oom_alloc.allocator(), &tree, d3, viewport, 1.0) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        break;
    }
    try std.testing.expectEqual(@as(u32, 0), rel3.released);
}

test "T8b: DamageTracker detects LayerTree.background changes and isolates 8 scattered texture_quad partial tiles" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 1280, .h = 960 };

    const px = [_]u8{ 255, 0, 0, 255 };
    var tex = canvas.Texture.createFromRgba(gpa, &px, 1, 1).?;
    defer tex.release();

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    const coords = [_][2]f32{
        .{ 20, 20 },  .{ 340, 20 },  .{ 660, 20 },  .{ 980, 20 },
        .{ 20, 420 }, .{ 340, 420 }, .{ 660, 420 }, .{ 980, 420 },
    };

    const populate = struct {
        fn run(a: std.mem.Allocator, t: *LayerTree, texture: canvas.Texture, gen: u64, bg: ?geom.Color) !void {
            t.clear();
            t.background = bg;
            const root = try t.addRoot(a);
            for (coords, 0..) |pt, idx| {
                const off = try t.addOffset(a, root, 100 + idx, .{ .x = pt[0], .y = pt[1] });
                _ = try t.addTextureQuad(a, off, 200 + idx, .{
                    .cmd = .{
                        .texture = texture,
                        .tex_width = 1,
                        .tex_height = 1,
                        .dst = .{ .x = 0, .y = 0, .w = 120, .h = 120 },
                        .clip_rrect = .{ .rect = .{ .x = 0, .y = 0, .w = 120, .h = 120 }, .radii = geom.CornerRadii.all(10) },
                    },
                    .tex_gen = gen,
                });
            }
        }
    }.run;

    // Frame 1: seed with light background.
    try populate(gpa, &tree, tex, 1, geom.Color.hex(0xFFFFFF));
    const d1 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d1.full_repaint);
    try std.testing.expect(d1.ui_dirty);

    // Frame 2: unchanged background & tex_gen -> clean.
    try populate(gpa, &tree, tex, 1, geom.Color.hex(0xFFFFFF));
    const d2 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(!d2.full_repaint);
    try std.testing.expect(!d2.ui_dirty);

    // Frame 3: background switches to dark theme -> full_repaint + ui_dirty.
    try populate(gpa, &tree, tex, 1, geom.Color.hex(0x0F172A));
    const d3 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(d3.full_repaint);
    try std.testing.expect(d3.ui_dirty);

    // Frame 4: all 8 scattered 120x120 texture_quads advance tex_gen -> 8 exact partial tiles, NOT .full!
    try populate(gpa, &tree, tex, 2, geom.Color.hex(0x0F172A));
    const d4 = try tracker.compute(gpa, &tree, viewport);
    try std.testing.expect(!d4.full_repaint);
    try std.testing.expect(d4.ui_dirty);
    try std.testing.expectEqual(@as(usize, 8), d4.damage.slice().len);

    var plan: CompositePlan = .{};
    defer plan.deinit(gpa);
    try plan.buildInto(gpa, &tree, d4, viewport, 1.0);
    const partial = computePartialPlanForComposite(1280, 960, &plan);
    switch (partial) {
        .atlas => |at| try std.testing.expectEqual(@as(usize, 8), at.slice().len),
        else => return error.TestUnexpectedResult,
    }
}

test "T8c: SwapchainDamageRing age 0..5, full invalidation, resize reset, 50% cutoff, and EGL y-flip" {
    var ring: SwapchainDamageRing = .{};
    var out: [MAX_DAMAGE_RECTS][4]i32 = undefined;

    // EGL bottom-left coordinate flip: y' = phys_h - (y + h).
    try std.testing.expectEqual([4]i32{ 40, 660, 60, 40 }, SwapchainDamageRing.toEglBottomLeftRect(.{ 40, 20, 60, 40 }, 720));

    // Empty ring rejects any age.
    const r0 = [_][4]i32{.{ 10, 20, 40, 40 }};
    try std.testing.expect(ring.unionForAge(1, &r0, 400, 300, &out) == null);

    // Seed frame 1 (full), then frames 2, 3, 4 (partial).
    ring.recordFrame(400, 300, &.{}, true);
    const f2 = [_][4]i32{.{ 10, 10, 40, 40 }};
    ring.recordFrame(400, 300, &f2, false);
    const f3 = [_][4]i32{.{ 100, 10, 40, 40 }};
    ring.recordFrame(400, 300, &f3, false);
    const f4 = [_][4]i32{.{ 200, 10, 40, 40 }};
    ring.recordFrame(400, 300, &f4, false);

    // Invalid ages 0 and 5 always return null.
    const cur = [_][4]i32{.{ 300, 10, 40, 40 }};
    try std.testing.expect(ring.unionForAge(0, &cur, 400, 300, &out) == null);
    try std.testing.expect(ring.unionForAge(5, &cur, 400, 300, &out) == null);

    // age = 1 uses only current frame rect.
    const n1 = ring.unionForAge(1, &cur, 400, 300, &out).?;
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual([4]i32{ 300, 10, 40, 40 }, out[0]);

    // age = 3 unions f4 + f3 + cur.
    const n3 = ring.unionForAge(3, &cur, 400, 300, &out).?;
    try std.testing.expectEqual(@as(usize, 3), n3);

    // age = 4 includes f2 + f3 + f4 + cur (does NOT inspect f1 which was full).
    const n4 = ring.unionForAge(4, &cur, 400, 300, &out).?;
    try std.testing.expectEqual(@as(usize, 4), n4);

    // Resize mismatch forces full fallback.
    try std.testing.expect(ring.unionForAge(1, &cur, 800, 600, &out) == null);

    // >= 50% area threshold forces full fallback.
    const half = [_][4]i32{.{ 0, 0, 200, 300 }};
    try std.testing.expect(ring.unionForAge(1, &half, 400, 300, &out) == null);

    // Full frame invalidates older history ages (age >= 2).
    ring.recordFrame(400, 300, &.{}, true);
    try std.testing.expect(ring.unionForAge(2, &cur, 400, 300, &out) == null);
    // age = 1 still trusts the freshly full-drawn front buffer.
    try std.testing.expectEqual(@as(?usize, 1), ring.unionForAge(1, &cur, 400, 300, &out));

    // resize recordFrame resets prior history.
    ring.recordFrame(640, 480, &cur, false);
    try std.testing.expect(ring.unionForAge(2, &cur, 640, 480, &out) == null);
}

test "present_overlay eligibility, 6 degradation triggers, invalidation, and OOM safety" {
    const gpa = std.testing.allocator;
    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 800, .h = 600 };
    const sid = ext.ExternalStreamId.pack(1, 1);
    const fx_rect = geom.Rect{ .x = 100, .y = 80, .w = 200, .h = 150 };

    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(.{ .x = 150, .y = 100, .w = 40, .h = 40 }, geom.Color.hex(0xFF0000));
    var dl = try rec.finish();
    defer dl.release();

    // 1. Clean alpha overlay over UI -> .present_overlay (never .present_underlay).
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        var plan: CompositePlan = .{};
        defer plan.deinit(gpa);

        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .rgb_left_alpha_right, .blend_mode = .plus },
            .frame_gen = 1,
        });
        const d1 = try tracker.compute(gpa, &tree, viewport);
        try plan.buildIntoWithCaps(gpa, &tree, d1, viewport, 1.0, PresentCaps.basic_overlay);
        try std.testing.expectEqual(ExternalCompositeMode.present_overlay, plan.external_slots[0].mode);
        try std.testing.expectEqual(@as(u8, 0), plan.external_slots[0].underlay_clip_count);

        // Move overlay: UI backing stays clean (canSkipUiRaster == true) and damage covers prev U curr.
        const fx_moved = geom.Rect{ .x = 240, .y = 120, .w = 200, .h = 150 };
        tree.clear();
        const r2 = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, r2, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, r2, 2, .{
            .cmd = .{ .stream = sid, .dst = fx_moved, .alpha_layout = .rgb_left_alpha_right, .blend_mode = .plus },
            .frame_gen = 2,
        });
        const d2 = try tracker.compute(gpa, &tree, viewport);
        try plan.buildIntoWithCaps(gpa, &tree, d2, viewport, 1.0, PresentCaps.basic_overlay);
        try std.testing.expectEqual(ExternalCompositeMode.present_overlay, plan.external_slots[0].mode);
        try std.testing.expect(!plan.ui_dirty);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(plan.damage.hasAny());

        // Remove overlay: still no ui_dirty, overlay_removed_present == true, canSkipUiRaster == true.
        tree.clear();
        const r3 = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, r3, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });
        const d3 = try tracker.compute(gpa, &tree, viewport);
        try plan.buildIntoWithCaps(gpa, &tree, d3, viewport, 1.0, PresentCaps.basic_overlay);
        try std.testing.expect(!plan.ui_dirty);
        try std.testing.expect(plan.overlay_removed_present);
        try std.testing.expect(plan.canSkipUiRaster());
    }

    // 2. All 6 degradation triggers -> .inline_dl.
    // (a) opacity < 1.0
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        const op = try tree.addOpacity(gpa, root, 1, 0.5);
        _ = try tree.addExternalTexture(gpa, op, 2, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .alpha_left_rgb_right }, .frame_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
    }
    // (b) non-axis-aligned rotation
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        const tr = try tree.addTransform(gpa, root, 1, .{ .xf = .{ .rotation_deg = 15 }, .pivot_w = 100, .pivot_h = 75 });
        _ = try tree.addExternalTexture(gpa, tr, 2, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .rgb_top_alpha_bottom }, .frame_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
    }
    // (c) nested rounded-rect clip
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        const c1 = try tree.addClipRRect(gpa, root, 1, .{ .rect = viewport, .radii = geom.CornerRadii.all(12) });
        const c2 = try tree.addClipRRect(gpa, c1, 2, .{ .rect = fx_rect, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, c2, 3, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .premul_rgba }, .frame_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
    }
    // (d) overlapping upper UI + transition present_overlay <-> inline_dl sets ui_dirty
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        var plan: CompositePlan = .{};
        defer plan.deinit(gpa);

        const r1 = try tree.addRoot(gpa);
        _ = try tree.addExternalTexture(gpa, r1, 1, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .straight_rgba }, .frame_gen = 1 });
        const d1 = try tracker.compute(gpa, &tree, viewport);
        try plan.buildInto(gpa, &tree, d1, viewport, 1.0);
        try std.testing.expectEqual(ExternalCompositeMode.present_overlay, plan.external_slots[0].mode);

        tree.clear();
        const r2 = try tree.addRoot(gpa);
        _ = try tree.addExternalTexture(gpa, r2, 1, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .straight_rgba }, .frame_gen = 2 });
        _ = try tree.addDisplayList(gpa, r2, 2, .{ .dl = dl, .local_bounds = .{ .x = 150, .y = 100, .w = 40, .h = 40 }, .dl_gen = 1 });
        const d2 = try tracker.compute(gpa, &tree, viewport);
        try plan.buildInto(gpa, &tree, d2, viewport, 1.0);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
        try std.testing.expect(plan.ui_dirty);
    }
    // (e) unsupported blend mode in PresentCaps
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addExternalTexture(gpa, root, 1, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .rgb_left_alpha_right, .blend_mode = .multiply }, .frame_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.buildWithCaps(gpa, &tree, dmg, viewport, 1.0, PresentCaps.basic_overlay);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
    }
    // (f) > MAX_PRESENT_OVERLAY_SLOTS (4)
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        for (0..MAX_PRESENT_OVERLAY_SLOTS + 1) |i| {
            const x: f32 = @floatFromInt(i * 100);
            _ = try tree.addExternalTexture(gpa, root, @intCast(i + 1), .{
                .cmd = .{ .stream = ext.ExternalStreamId.pack(@intCast(i + 1), 1), .dst = .{ .x = x, .y = 10, .w = 80, .h = 60 }, .alpha_layout = .rgb_left_alpha_right },
                .frame_gen = 1,
            });
        }
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        for (0..MAX_PRESENT_OVERLAY_SLOTS) |i| {
            try std.testing.expectEqual(ExternalCompositeMode.present_overlay, plan.external_slots[i].mode);
        }
        try std.testing.expectEqual(ExternalCompositeMode.inline_dl, plan.external_slots[MAX_PRESENT_OVERLAY_SLOTS].mode);
    }

    // 3. FailingAllocator OOM safety on buildIntoWithCaps.
    {
        var tree: LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{ .cmd = .{ .stream = sid, .dst = fx_rect, .alpha_layout = .rgb_left_alpha_right }, .frame_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var fail_idx: usize = 0;
        while (fail_idx < 16) : (fail_idx += 1) {
            var oom_plan: CompositePlan = .{};
            defer oom_plan.deinit(gpa);
            var oom_alloc = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            oom_plan.buildIntoWithCaps(oom_alloc.allocator(), &tree, dmg, viewport, 1.0, PresentCaps.basic_overlay) catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            break;
        }
    }
}

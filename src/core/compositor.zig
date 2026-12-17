//! Retained flat `LayerTree`, multi-rect `DamageTracker`, `CompositePlan`
//! fast-path vs. optical-fallback classifier, and dirty-atlas `PartialPlan`.
//!
//! Contains zero widget pointers and zero graphics-SDK types. Callers rebuild
//! `LayerTree` from their coarse repaint boundaries in microseconds each frame;
//! `DamageTracker` computes up to 4 localized dirty rectangles (including
//! `ExternalTexture` `frame_gen` advances and `BackdropFilter` blur halos);
//! `CompositePlan` automatically routes opaque unoccluded video streams through
//! the 5-platform zero-copy `.present_underlay` path while falling back to
//! `.inline_dl` only when an upper `BackdropFilter` or fractional opacity applies.

const std = @import("std");
const geom = @import("geom.zig");
const canvas = @import("ir.zig");
const ext = @import("external_texture.zig");

pub const LayerId = u64;
pub const NO_NODE: u32 = std.math.maxInt(u32);
pub const MAX_TREE_DEPTH: u32 = 128;
pub const MAX_DAMAGE_RECTS: usize = 4;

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
};

pub const LayerTree = struct {
    nodes: std.ArrayListUnmanaged(LayerNode) = .empty,
    root: u32 = NO_NODE,
    stats: LayerTreeStats = .{},

    pub fn clear(self: *LayerTree) void {
        self.nodes.clearRetainingCapacity();
        self.root = NO_NODE;
        self.stats = .{};
    }

    pub fn deinit(self: *LayerTree, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        self.root = NO_NODE;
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

        // Capacity full: merge the pair with minimal dead-space expansion.
        var best_idx: usize = 0;
        var best_waste: f32 = std.math.inf(f32);
        for (self.rects[0..self.len], 0..) |existing, idx| {
            const u = geom.Rect.unionRect(existing, r);
            const waste = u.area() - (existing.area() + r.area());
            if (waste < best_waste) {
                best_waste = waste;
                best_idx = idx;
            }
        }
        self.rects[best_idx] = geom.Rect.unionRect(self.rects[best_idx], r);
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

pub const LayerSnapshot = struct {
    id: LayerId,
    kind_tag: LeafKindTag,
    world_rect: geom.Rect,
    halo: f32 = 0,
    content_gen: u64,
    effective_opacity: f32,
    transform_hash: u64,
    clip_hash: u64,
};

const BackdropHalo = struct {
    world_rect: geom.Rect,
    halo: f32,
};

pub const DamageResult = struct {
    damage: DamageList = .{},
    /// True when any UI layer (or external texture geometry/clip/opacity/topology) changed;
    /// false when ONLY existing external texture `frame_gen` values advanced.
    ui_dirty: bool = false,
    /// Extra logical-space blur margin required for intersecting `BackdropFilter` layers.
    backdrop_halo: f32 = 0,
    /// True on first frame, viewport resize, or explicit `invalidate()`.
    full_repaint: bool = false,
};

pub const DamageTracker = struct {
    prev_layers: std.ArrayListUnmanaged(LayerSnapshot) = .empty,
    curr_layers: std.ArrayListUnmanaged(LayerSnapshot) = .empty,
    prev_index_map: std.AutoHashMapUnmanaged(LayerId, usize) = .empty,
    curr_index_map: std.AutoHashMapUnmanaged(LayerId, usize) = .empty,
    backdrop_halos: std.ArrayListUnmanaged(BackdropHalo) = .empty,
    prev_viewport: geom.Rect = .{},
    prev_paint_scale: f32 = 0,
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

        var result: DamageResult = .{};
        if (resized or dpi_changed) {
            result.damage = DamageList.fromSingle(viewport);
            result.ui_dirty = true;
            result.full_repaint = true;
        } else {
            try self.diffSnapshots(gpa, &result);
            if (result.damage.hasAny()) {
                var max_halo: f32 = 0;
                for (self.backdrop_halos.items) |bh| {
                    for (result.damage.slice()) |dr| {
                        if (geom.Rect.overlaps(dr.expand(bh.halo), bh.world_rect)) {
                            max_halo = @max(max_halo, bh.halo);
                        }
                    }
                }
                if (max_halo > 0) {
                    var expanded: DamageList = .{};
                    for (result.damage.slice()) |dr| expanded.add(dr.expand(max_halo));
                    result.damage = expanded;
                    result.backdrop_halo = max_halo;
                }
                result.damage.clampToViewport(viewport);
            }
        }

        std.mem.swap(std.ArrayListUnmanaged(LayerSnapshot), &self.prev_layers, &self.curr_layers);
        self.prev_viewport = viewport;
        self.prev_paint_scale = scale;
        self.has_baseline = true;
        return result;
    }

    fn diffSnapshots(self: *DamageTracker, gpa: std.mem.Allocator, out: *DamageResult) !void {
        const markOverlappingExternal = struct {
            fn run(layers: []const LayerSnapshot, rect: geom.Rect, out_dmg: *DamageResult) void {
                for (layers) |l| {
                    if (l.kind_tag == .external_texture and geom.Rect.overlaps(rect, l.world_rect)) {
                        out_dmg.damage.add(l.world_rect);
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
                    out.damage.add(prev.world_rect);
                    out.damage.add(curr.world_rect);
                    out.ui_dirty = true;
                } else {
                    prev_idx = p_i;
                }

                const geom_changed = !approxEqRect(prev.world_rect, curr.world_rect) or
                    @abs(prev.halo - curr.halo) > 0.05 or
                    @abs(prev.effective_opacity - curr.effective_opacity) > 1e-4 or
                    prev.transform_hash != curr.transform_hash or
                    prev.clip_hash != curr.clip_hash or
                    prev.kind_tag != curr.kind_tag;

                if (geom_changed) {
                    out.damage.add(prev.world_rect);
                    out.damage.add(curr.world_rect);
                    out.ui_dirty = true;
                } else if (prev.content_gen != curr.content_gen) {
                    out.damage.add(curr.world_rect);
                    if (curr.kind_tag != .external_texture) {
                        out.ui_dirty = true;
                    }
                }

                if ((geom_changed or reordered) and (prev.kind_tag == .backdrop_filter or curr.kind_tag == .backdrop_filter)) {
                    markOverlappingExternal(self.prev_layers.items, prev.world_rect.expand(prev.halo), out);
                    markOverlappingExternal(self.curr_layers.items, curr.world_rect.expand(curr.halo), out);
                }
            } else {
                // Added layer.
                out.damage.add(curr.world_rect);
                out.ui_dirty = true;
                if (curr.kind_tag == .backdrop_filter) {
                    const halo_rect = curr.world_rect.expand(curr.halo);
                    markOverlappingExternal(self.prev_layers.items, halo_rect, out);
                    markOverlappingExternal(self.curr_layers.items, halo_rect, out);
                }
            }
        }

        // Removed layers (O(N) lookup).
        for (self.prev_layers.items) |prev| {
            if (!self.curr_index_map.contains(prev.id)) {
                out.damage.add(prev.world_rect);
                out.ui_dirty = true;
                if (prev.kind_tag == .backdrop_filter) {
                    const halo_rect = prev.world_rect.expand(prev.halo);
                    markOverlappingExternal(self.prev_layers.items, halo_rect, out);
                    markOverlappingExternal(self.curr_layers.items, halo_rect, out);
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
                });
            },
        }
    }
};

fn approxEqRect(a: geom.Rect, b: geom.Rect) bool {
    return @abs(a.x - b.x) <= 0.05 and
        @abs(a.y - b.y) <= 0.05 and
        @abs(a.w - b.w) <= 0.05 and
        @abs(a.h - b.h) <= 0.05;
}

pub const ExternalCompositeMode = enum(u8) {
    /// 5-platform zero-copy fast path: UI punches an anti-aliased `DstOut` rounded hole
    /// in the persistent 1x backing texture; `VideoPresentCompositor` composites `NV12`/`BGRA`
    /// directly during final presentation.
    present_underlay,
    /// Optical fallback when an upper `BackdropFilter` overlaps the video or `opacity < 1.0`:
    /// `RasterThread` imports/blits the frame into an inline `Texture` for unified blurring/blending.
    inline_dl,
};

pub const PlannedExternalSlot = struct {
    layer_id: LayerId,
    cmd: canvas.ExternalTextureCommand,
    world_rect: geom.Rect,
    clip_rrect: geom.RRect,
    opacity: f32,
    mode: ExternalCompositeMode,
};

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
};

/// Raster-thread execution plan compiled from `LayerTree` + `DamageResult`.
pub const CompositePlan = struct {
    viewport: geom.Rect,
    paint_scale: f32 = 1.0,
    damage: DamageList = .{},
    ui_dirty: bool = true,
    full_repaint: bool = true,
    backdrop_halo_px: i32 = 0,
    external_slots: []PlannedExternalSlot = &.{},
    retained_dls: []canvas.DisplayList = &.{},
    paint_ops: []PlanPaintOp = &.{},

    const UpperBackdrop = struct {
        world_rect: geom.Rect,
        paint_order: u32,
    };

    const RawSlot = struct {
        slot: PlannedExternalSlot,
        paint_order: u32,
        axis_aligned: bool,
    };

    pub fn build(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        dmg: DamageResult,
        viewport: geom.Rect,
        paint_scale: f32,
    ) !CompositePlan {
        var raw_slots: std.ArrayListUnmanaged(RawSlot) = .empty;
        defer raw_slots.deinit(gpa);

        var backdrops: std.ArrayListUnmanaged(UpperBackdrop) = .empty;
        defer backdrops.deinit(gpa);

        var dls: std.ArrayListUnmanaged(canvas.DisplayList) = .empty;
        errdefer {
            for (dls.items) |*d| d.release();
            dls.deinit(gpa);
        }

        var ops: std.ArrayListUnmanaged(PlanPaintOp) = .empty;
        errdefer ops.deinit(gpa);

        var paint_order: u32 = 0;
        if (tree.root != NO_NODE and tree.root < tree.nodes.items.len) {
            _ = try walkPlan(
                gpa,
                tree,
                tree.root,
                geom.Mat2D.identity(),
                .{ .rect = viewport },
                1.0,
                &paint_order,
                &raw_slots,
                &backdrops,
                &dls,
                &ops,
                0,
            );
        }

        var final_slots = try gpa.alloc(PlannedExternalSlot, raw_slots.items.len);
        errdefer gpa.free(final_slots);

        var any_inline = false;
        var underlay_count: usize = 0;
        for (raw_slots.items, 0..) |item, i| {
            var mode: ExternalCompositeMode = if (item.slot.opacity >= 0.999 and item.axis_aligned)
                .present_underlay
            else
                .inline_dl;

            if (mode == .present_underlay) {
                for (backdrops.items) |bf| {
                    if (bf.paint_order > item.paint_order and geom.Rect.overlaps(bf.world_rect, item.slot.world_rect)) {
                        mode = .inline_dl;

                        break;
                    }
                }
            }
            if (mode == .present_underlay) {
                if (underlay_count >= MAX_PRESENT_UNDERLAY_SLOTS) {
                    mode = .inline_dl;
                } else {
                    underlay_count += 1;
                }
            }
            if (mode == .inline_dl) any_inline = true;

            var s = item.slot;
            s.mode = mode;
            final_slots[i] = s;
        }

        const owned_dls = try dls.toOwnedSlice(gpa);
        errdefer gpa.free(owned_dls);
        const owned_ops = try ops.toOwnedSlice(gpa);

        const scaled_halo = if (std.math.isFinite(dmg.backdrop_halo) and dmg.backdrop_halo > 0 and std.math.isFinite(paint_scale) and paint_scale > 0)
            @min(@ceil(dmg.backdrop_halo * paint_scale), 512.0)
        else
            0.0;
        const halo_px: i32 = @intFromFloat(scaled_halo);

        return .{
            .viewport = viewport,
            .paint_scale = paint_scale,
            .damage = dmg.damage,
            // If an external stream fell back to inline DL, the UI layer itself must re-rasterize that tile.
            .ui_dirty = dmg.ui_dirty or any_inline,
            .full_repaint = dmg.full_repaint,
            .backdrop_halo_px = halo_px,
            .external_slots = final_slots,
            .retained_dls = owned_dls,
            .paint_ops = owned_ops,
        };
    }

    pub fn deinit(self: *CompositePlan, gpa: std.mem.Allocator) void {
        for (self.retained_dls) |*d| d.release();
        if (self.retained_dls.len > 0) gpa.free(self.retained_dls);
        if (self.external_slots.len > 0) gpa.free(self.external_slots);
        if (self.paint_ops.len > 0) gpa.free(self.paint_ops);
        self.* = .{ .viewport = .{} };
    }

    /// True when the persistent 1x UI backing texture requires zero 2D re-rasterization this frame.
    pub fn canSkipUiRaster(self: *const CompositePlan) bool {
        return !self.ui_dirty and !self.full_repaint and self.external_slots.len > 0;
    }

    fn walkChildren(
        gpa: std.mem.Allocator,
        tree: *const LayerTree,
        first_child: u32,
        mat: geom.Mat2D,
        clip_rr: geom.RRect,
        accum_opacity: f32,
        paint_order: *u32,
        raw_slots: *std.ArrayListUnmanaged(RawSlot),
        backdrops: *std.ArrayListUnmanaged(UpperBackdrop),
        dls: *std.ArrayListUnmanaged(canvas.DisplayList),
        ops: *std.ArrayListUnmanaged(PlanPaintOp),
        depth: u32,
    ) std.mem.Allocator.Error!geom.Rect {
        var bounds: geom.Rect = .{};
        var child = first_child;
        while (child != NO_NODE) : (child = tree.nodes.items[child].next_sibling) {
            const cb = try walkPlan(gpa, tree, child, mat, clip_rr, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth + 1);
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
        accum_opacity: f32,
        paint_order: *u32,
        raw_slots: *std.ArrayListUnmanaged(RawSlot),
        backdrops: *std.ArrayListUnmanaged(UpperBackdrop),
        dls: *std.ArrayListUnmanaged(canvas.DisplayList),
        ops: *std.ArrayListUnmanaged(PlanPaintOp),
        depth: u32,
    ) std.mem.Allocator.Error!geom.Rect {
        if (depth >= MAX_TREE_DEPTH or accum_opacity <= 0.001) return .{};
        const node = tree.nodes.items[idx];
        switch (node.kind) {
            .container => {
                return walkChildren(gpa, tree, node.first_child, mat, clip_rr, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth);
            },
            .offset => |pt| {
                const next_mat = mat.translate(pt.x, pt.y);
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_offset = pt });
                const sub = try walkChildren(gpa, tree, node.first_child, next_mat, clip_rr, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth);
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
                const sub = try walkChildren(gpa, tree, node.first_child, next_mat, clip_rr, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth);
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
                    return walkChildren(gpa, tree, node.first_child, mat, clip_rr, next_op, paint_order, raw_slots, backdrops, dls, ops, depth);
                }
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_opacity = .{ .bounds = .{}, .alpha = clamped } });
                const sub = try walkChildren(gpa, tree, node.first_child, mat, clip_rr, next_op, paint_order, raw_slots, backdrops, dls, ops, depth);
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
                const sub = try walkChildren(gpa, tree, node.first_child, mat, next_clip, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth);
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
                const next_clip = geom.RRect{
                    .rect = next_rect,
                    .radii = if (!scaled_radii.isZero()) scaled_radii else clip_rr.radii,
                };
                const mark = ops.items.len;
                try ops.append(gpa, .{ .save_clip_rrect = rr });
                const sub = try walkChildren(gpa, tree, node.first_child, mat, next_clip, accum_opacity, paint_order, raw_slots, backdrops, dls, ops, depth);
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
                if (halo > 0) {
                    const world = geom.Rect.intersect(mat.mapRect(bf.filter.rect), clip_rr.rect).expand(halo);
                    if (world.isValid()) {
                        try backdrops.append(gpa, .{ .world_rect = world, .paint_order = paint_order.* });
                    }
                }
                try ops.append(gpa, .{ .backdrop_filter = bf.filter });
                return bf.filter.rect;
            },
            .punch_hole => |rr| {
                paint_order.* += 1;
                if (!rr.rect.isValid()) return .{};
                try ops.append(gpa, .{ .punch_hole = rr });
                return rr.rect;
            },
            .display_list => |dn| {
                paint_order.* += 1;
                if (dn.dl.valid()) {
                    const dl_idx: u32 = @intCast(dls.items.len);
                    try dls.append(gpa, dn.dl.retain());
                    try ops.append(gpa, .{ .display_list = dl_idx });
                    return if (dn.overflow > 0) dn.local_bounds.expand(dn.overflow) else dn.local_bounds;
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
                    .paint_order = paint_order.*,
                    .axis_aligned = axis_aligned,
                    .slot = .{
                        .layer_id = node.id,
                        .cmd = et.cmd,
                        .world_rect = world,
                        .clip_rrect = clip_rr,
                        .opacity = accum_opacity,
                        .mode = .present_underlay,
                    },
                });
                try ops.append(gpa, .{ .external_slot = slot_idx });
                return et.cmd.dst;
            },
        }
    }
};

// ---- Dirty-Rect Tile Atlas Planner (`PartialPresenter` Core) ----------------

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

/// Pack `1..4` logical dirty rects into a single 64px-aligned physical tile-atlas
/// render pass. Falls back to `.full` when copy area >= 35% of window area or
/// packed atlas area >= 50% of window area.
pub fn computePartialPlan(
    phys_w: i32,
    phys_h: i32,
    paint_scale: f32,
    damage_rects: []const geom.Rect,
    backdrop_halo_px: i32,
) PartialPlan {
    if (phys_w < 64 or phys_h < 64) return .full;
    if (!std.math.isFinite(paint_scale) or paint_scale <= 0) return .full;
    if (damage_rects.len == 0 or damage_rects.len > MAX_DAMAGE_RECTS) return .full;

    const aa_pad: f32 = 2.0;
    const gutter: i32 = 4;
    const halo: i32 = @min(@max(0, backdrop_halo_px), 512);

    var tiles: [MAX_DAMAGE_RECTS]TileRects = undefined;
    var count: usize = 0;
    var total_copy_area: i64 = 0;
    var atlas_w: i32 = 0;
    var cur_y: i32 = 0;

    for (damage_rects) |d| {
        if (!d.isValid()) return .full;
        const cx0 = clampFloatToI32(@floor(d.x * paint_scale) - aa_pad, 0, phys_w);
        const cy0 = clampFloatToI32(@floor(d.y * paint_scale) - aa_pad, 0, phys_h);
        const cx1 = clampFloatToI32(@ceil((d.x + d.w) * paint_scale) + aa_pad, 0, phys_w);
        const cy1 = clampFloatToI32(@ceil((d.y + d.h) * paint_scale) + aa_pad, 0, phys_h);
        if (cx1 <= cx0 or cy1 <= cy0) continue;

        const rx0 = @max(0, cx0 - halo);
        const ry0 = @max(0, cy0 - halo);
        const rx1 = @min(phys_w, cx1 + halo);
        const ry1 = @min(phys_h, cy1 + halo);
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
            .atlas_x = 0,
            .atlas_y = cur_y,
        };
        total_copy_area += @as(i64, cx1 - cx0) * @as(i64, cy1 - cy0);
        atlas_w = @max(atlas_w, rw);
        cur_y += rh + gutter;
        count += 1;
    }

    if (count == 0) return .full;
    const raw_h = cur_y - gutter;
    const aligned_w = (atlas_w + 63) & ~@as(i32, 63);
    const aligned_h = (raw_h + 63) & ~@as(i32, 63);

    const win_area: i64 = @as(i64, phys_w) * @as(i64, phys_h);
    const atlas_area: i64 = @as(i64, aligned_w) * @as(i64, aligned_h);
    if (total_copy_area * 100 >= win_area * 35) return .full;
    if (atlas_area * 100 >= win_area * 50) return .full;

    var plan = AtlasPlan{
        .atlas_w = aligned_w,
        .atlas_h = aligned_h,
        .count = @intCast(count),
    };
    @memcpy(plan.tiles[0..count], tiles[0..count]);
    return .{ .atlas = plan };
}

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

    // Frame 3: frosted-glass BackdropFilter placed on top of video -> automatically switches to .inline_dl!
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
        try std.testing.expect(!plan.canSkipUiRaster());
    }
}

test "computePartialPlan packs localized dirty rects and falls back to full when >= 35%" {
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

test "P3: DamageTracker.computeWithScale forces full_repaint on DPI scale change and resize" {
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

    // Frame 4 unchanged at 2.0x -> clean
    const d4 = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
    try std.testing.expect(!d4.full_repaint);

    // Frame 5 viewport resize at 2.0x -> must force full_repaint
    const d5 = try tracker.computeWithScale(gpa, &tree, .{ .x = 0, .y = 0, .w = 480, .h = 300 }, 2.0);
    try std.testing.expect(d5.full_repaint);
    try std.testing.expect(d5.ui_dirty);
}

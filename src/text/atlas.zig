//! Generational LRU Region + Best-Height-Fit Shelf RGBA8 glyph atlas shared across
//! all Native GPU & Software drivers, with oversized/overflow transient texture fallback.

const std = @import("std");
const types = @import("types.zig");
const ttf = @import("ttf.zig");
const ft = @import("freetype.zig");
const win_dwrite = @import("dwrite.zig").win_dwrite;

const is_apple_ct = types.is_apple_ct;
const is_win_dwrite = types.is_win_dwrite;

// ---- Generational LRU Region + Best-Height-Fit Shelf RGBA8 Glyph Atlas ------

pub const ATLAS_WIDTH: u32 = 1024;
pub const INITIAL_ATLAS_HEIGHT: u32 = 256;
pub const MAX_ATLAS_HEIGHT: u32 = 4096;
pub const COLOR_ATLAS_WIDTH: u32 = 512;
pub const INITIAL_COLOR_HEIGHT: u32 = 256;
pub const MAX_COLOR_HEIGHT: u32 = 2048;
pub const REGION_HEIGHT: u32 = 256;
pub const MAX_REGIONS: usize = MAX_ATLAS_HEIGHT / REGION_HEIGHT;
pub const MAX_COLOR_REGIONS: usize = MAX_COLOR_HEIGHT / REGION_HEIGHT;
pub const MAX_ATLAS_GLYPH_W: u32 = ATLAS_WIDTH - 2;
pub const MAX_COLOR_GLYPH_W: u32 = COLOR_ATLAS_WIDTH - 2;
pub const MAX_ATLAS_GLYPH_H: u32 = REGION_HEIGHT - 2;
const MAX_SHELVES_PER_REGION: usize = REGION_HEIGHT / 8;

pub const GlyphKey = struct {
    font_hash: u64,
    code_or_gid: u32,
    size_q4: u16,
    scale_q6: u16,
};

pub const AtlasEntry = struct {
    px_x: u16 = 0,
    px_y: u16 = 0,
    px_w: u16 = 0,
    px_h: u16 = 0,
    bearing_x: i16 = 0,
    bearing_y: i16 = 0,
    is_color: bool = false,
    has_ink: bool = false,
    region_idx: u8 = 0,
    last_used_frame: u64 = 0,
};

pub const TransientGlyph = struct {
    rgba: []u8,
    width: u32,
    height: u32,
    bearing_x: i16,
    bearing_y: i16,
    is_color: bool,
};

pub const ResolvedGlyph = union(enum) {
    empty,
    atlas: AtlasEntry,
    transient: TransientGlyph,
};

const Shelf = struct {
    y: u16 = 0,
    h: u16 = 0,
    x: u16 = 1,
};

const Region = struct {
    y_start: u16 = 0,
    next_y: u16 = 1,
    shelf_count: u8 = 0,
    shelves: [MAX_SHELVES_PER_REGION]Shelf = @splat(.{}),
    last_used_frame: u64 = 0,
    keys: std.ArrayListUnmanaged(GlyphKey) = .empty,
};

const AllocSlot = struct {
    x: u32,
    y: u32,
    region_idx: u8,
    grew_from_h: ?u32,
};

const RasterizedBitmap = struct {
    rgba: []const u8,
    owned_buf: ?[]u8 = null,
    width: u32,
    height: u32,
    bearing_x: i32,
    bearing_y: i32,
    is_color: bool,
};

fn clampI16(v: i32) i16 {
    return @intCast(std.math.clamp(v, std.math.minInt(i16), std.math.maxInt(i16)));
}

pub const ColorPlane = struct {
    width: u32 = COLOR_ATLAS_WIDTH,
    height: u32 = 0,
    pixels: []u8 = &.{},
    regions: [MAX_COLOR_REGIONS]Region,
    dirty_y0: u32 = std.math.maxInt(u32),
    dirty_y1: u32 = 0,

    pub fn init() ColorPlane {
        var regs: [MAX_COLOR_REGIONS]Region = @splat(.{});
        for (&regs, 0..) |*r, i| {
            r.y_start = @intCast(i * REGION_HEIGHT);
        }
        return .{ .regions = regs };
    }

    pub fn hasDirty(self: *const ColorPlane) bool {
        return self.dirty_y1 > self.dirty_y0 and self.pixels.len > 0;
    }

    pub fn clearDirty(self: *ColorPlane) void {
        self.dirty_y0 = std.math.maxInt(u32);
        self.dirty_y1 = 0;
    }

    pub fn markAllDirty(self: *ColorPlane) void {
        if (self.height > 0 and self.pixels.len > 0) {
            self.dirty_y0 = 0;
            self.dirty_y1 = self.height;
        }
    }
};

pub const GlyphAtlas = struct {
    gpa: std.mem.Allocator,
    width: u32 = ATLAS_WIDTH,
    height: u32 = 0,
    /// R8Unorm (1 byte/pixel) monochrome alpha mask storage.
    pixels: []u8 = &.{},
    entries: std.AutoHashMapUnmanaged(GlyphKey, AtlasEntry) = .empty,
    scratch: std.ArrayListUnmanaged(u8) = .empty,

    regions: [MAX_REGIONS]Region,
    color: ColorPlane,
    current_frame: u64 = 1,
    dirty_y0: u32 = std.math.maxInt(u32),
    dirty_y1: u32 = 0,
    full_hit: bool = false,

    eviction_count: u64 = 0,
    evicted_glyph_count: u64 = 0,
    full_reset_count: u64 = 0,
    transient_fallback_count: u64 = 0,

    pub fn init(gpa: std.mem.Allocator) GlyphAtlas {
        var regs: [MAX_REGIONS]Region = @splat(.{});
        for (&regs, 0..) |*r, i| {
            r.y_start = @intCast(i * REGION_HEIGHT);
        }
        return .{
            .gpa = gpa,
            .regions = regs,
            .color = ColorPlane.init(),
        };
    }

    pub fn deinit(self: *GlyphAtlas) void {
        if (self.pixels.len > 0) self.gpa.free(self.pixels);
        if (self.color.pixels.len > 0) self.gpa.free(self.color.pixels);
        self.entries.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
        for (&self.regions) |*r| {
            r.keys.deinit(self.gpa);
        }
        for (&self.color.regions) |*r| {
            r.keys.deinit(self.gpa);
        }
        self.* = init(self.gpa);
    }

    pub fn beginFrame(self: *GlyphAtlas) void {
        self.current_frame +|= 1;
    }

    pub fn reset(self: *GlyphAtlas) void {
        self.entries.clearRetainingCapacity();
        if (self.pixels.len > 0) @memset(self.pixels, 0);
        for (&self.regions) |*r| {
            r.keys.clearRetainingCapacity();
            r.next_y = 1;
            r.shelf_count = 0;
            r.last_used_frame = 0;
        }
        self.dirty_y0 = 0;
        self.dirty_y1 = self.height;
        if (self.color.pixels.len > 0) @memset(self.color.pixels, 0);
        for (&self.color.regions) |*r| {
            r.keys.clearRetainingCapacity();
            r.next_y = 1;
            r.shelf_count = 0;
            r.last_used_frame = 0;
        }
        self.color.dirty_y0 = 0;
        self.color.dirty_y1 = self.color.height;
        self.full_hit = false;
        self.full_reset_count += 1;
    }

    pub fn clearDirty(self: *GlyphAtlas) void {
        self.dirty_y0 = std.math.maxInt(u32);
        self.dirty_y1 = 0;
        self.color.clearDirty();
    }

    pub fn hasDirty(self: *const GlyphAtlas) bool {
        return self.dirty_y1 > self.dirty_y0 and self.pixels.len > 0;
    }

    pub fn markAllDirty(self: *GlyphAtlas) void {
        if (self.height > 0 and self.pixels.len > 0) {
            self.dirty_y0 = 0;
            self.dirty_y1 = self.height;
        }
        self.color.markAllDirty();
    }

    pub fn colorPixels(self: *const GlyphAtlas) []const u8 {
        return self.color.pixels;
    }

    pub fn colorWidth(self: *const GlyphAtlas) u32 {
        return self.color.width;
    }

    pub fn colorHeight(self: *const GlyphAtlas) u32 {
        return self.color.height;
    }

    pub fn hasColorDirty(self: *const GlyphAtlas) bool {
        return self.color.hasDirty();
    }

    pub fn colorDirtyY0(self: *const GlyphAtlas) u32 {
        return self.color.dirty_y0;
    }

    pub fn colorDirtyY1(self: *const GlyphAtlas) u32 {
        return self.color.dirty_y1;
    }

    fn ensurePlaneHeight(
        gpa: std.mem.Allocator,
        pixels: *[]u8,
        height: *u32,
        dirty_y0: *u32,
        dirty_y1: *u32,
        width: u32,
        init_h: u32,
        max_h: u32,
        bpp: usize,
        min_h: u32,
        full_hit: *bool,
    ) !bool {
        if (min_h <= height.*) return false;
        if (min_h > max_h) {
            full_hit.* = true;
            return error.GlyphAtlasFull;
        }

        var new_h: u32 = if (height.* == 0) init_h else height.* * 2;
        while (new_h < min_h) new_h *= 2;
        if (new_h > max_h) new_h = max_h;

        const new_len = @as(usize, width) * @as(usize, new_h) * bpp;
        const new_buf = try gpa.alloc(u8, new_len);
        @memset(new_buf, 0);
        if (pixels.*.len > 0) {
            @memcpy(new_buf[0..pixels.*.len], pixels.*);
            gpa.free(pixels.*);
        }
        pixels.* = new_buf;
        height.* = new_h;
        dirty_y0.* = 0;
        dirty_y1.* = new_h;
        return true;
    }

    fn evictPlaneRegion(
        self: *GlyphAtlas,
        regions: []Region,
        pixels: []u8,
        height: u32,
        dirty_y0: *u32,
        dirty_y1: *u32,
        width: u32,
        bpp: usize,
        victim_idx: usize,
    ) void {
        const r = &regions[victim_idx];
        for (r.keys.items) |k| {
            _ = self.entries.remove(k);
        }
        self.evicted_glyph_count += r.keys.items.len;
        r.keys.clearRetainingCapacity();

        const y0: u32 = r.y_start;
        const y1: u32 = @min(y0 + REGION_HEIGHT, height);
        if (y1 > y0 and pixels.len > 0) {
            const row_bytes = @as(usize, width) * bpp;
            const off0 = @as(usize, y0) * row_bytes;
            const off1 = @min(@as(usize, y1) * row_bytes, pixels.len);
            if (off1 > off0) {
                @memset(pixels[off0..off1], 0);
            }
        }

        r.next_y = 1;
        r.shelf_count = 0;
        r.last_used_frame = self.current_frame;
        if (y1 > y0) {
            dirty_y0.* = @min(dirty_y0.*, y0);
            dirty_y1.* = @max(dirty_y1.*, y1);
        }
        self.eviction_count += 1;
    }

    fn evictRegion(self: *GlyphAtlas, victim_idx: usize) void {
        self.evictPlaneRegion(&self.regions, self.pixels, self.height, &self.dirty_y0, &self.dirty_y1, ATLAS_WIDTH, 1, victim_idx);
    }

    fn openShelfAndAlloc(
        regions: []Region,
        region_idx: usize,
        pad_w: u32,
        pad_h: u32,
        grew_from_h: ?u32,
    ) AllocSlot {
        const r = &regions[region_idx];
        const sy: u32 = r.next_y;
        const rem: u32 = REGION_HEIGHT - sy;
        const sh_quant: u32 = (pad_h + 7) & ~@as(u32, 7);
        const sh: u32 = @min(rem, sh_quant);
        r.shelves[r.shelf_count] = .{
            .y = @intCast(sy),
            .h = @intCast(sh),
            .x = @intCast(1 + pad_w),
        };
        r.shelf_count += 1;
        r.next_y = @intCast(sy + sh);
        return .{
            .x = 1,
            .y = @as(u32, r.y_start) + sy,
            .region_idx = @intCast(region_idx),
            .grew_from_h = grew_from_h,
        };
    }

    fn tryAllocInTier(
        regions: []Region,
        width: u32,
        height: u32,
        max_h: u32,
        current_frame: u64,
        active_regions: usize,
        pad_w: u32,
        pad_h: u32,
        tier1: bool,
    ) ?AllocSlot {
        var best_shelf_reg: ?usize = null;
        var best_shelf_idx: usize = 0;
        var best_waste: u32 = std.math.maxInt(u32);
        var best_shelf_lru: u64 = 0;

        var best_new_reg: ?usize = null;
        var best_new_prio: u8 = 0;
        var best_new_lru: u64 = 0;

        const max_acceptable_h = @max(pad_h * 2, pad_h + 8);

        for (0..active_regions) |ri| {
            const r = &regions[ri];
            const is_warm_or_empty = (r.keys.items.len == 0) or (current_frame <= r.last_used_frame + 2);
            if (tier1) {
                if (!is_warm_or_empty) continue;
            } else {
                if (is_warm_or_empty) continue;
                if (height >= max_h and r.next_y > REGION_HEIGHT / 2) continue;
            }

            const sc: usize = r.shelf_count;
            for (0..sc) |si| {
                const s = r.shelves[si];
                if (@as(u32, s.x) + pad_w <= width and pad_h <= s.h and s.h <= max_acceptable_h) {
                    const waste = @as(u32, s.h) - pad_h;
                    if (best_shelf_reg == null or
                        waste < best_waste or
                        (waste == best_waste and r.last_used_frame > best_shelf_lru))
                    {
                        best_shelf_reg = ri;
                        best_shelf_idx = si;
                        best_waste = waste;
                        best_shelf_lru = r.last_used_frame;
                    }
                }
            }

            if (@as(u32, r.next_y) + pad_h <= REGION_HEIGHT and sc < MAX_SHELVES_PER_REGION) {
                const prio: u8 = if (r.last_used_frame == current_frame)
                    2
                else if (r.keys.items.len > 0)
                    1
                else
                    0;
                if (best_new_reg == null or
                    prio > best_new_prio or
                    (prio == best_new_prio and r.last_used_frame > best_new_lru))
                {
                    best_new_reg = ri;
                    best_new_prio = prio;
                    best_new_lru = r.last_used_frame;
                }
            }
        }

        if (best_shelf_reg) |ri| {
            const r = &regions[ri];
            const s = &r.shelves[best_shelf_idx];
            const rx: u32 = s.x;
            const ry: u32 = @as(u32, r.y_start) + @as(u32, s.y);
            s.x += @intCast(pad_w);
            return .{
                .x = rx,
                .y = ry,
                .region_idx = @intCast(ri),
                .grew_from_h = null,
            };
        }

        if (best_new_reg) |ri| {
            return openShelfAndAlloc(regions, ri, pad_w, pad_h, null);
        }

        return null;
    }

    fn allocRect(self: *GlyphAtlas, w: u32, h: u32, is_color: bool) !AllocSlot {
        const plane_w: u32 = if (is_color) COLOR_ATLAS_WIDTH else ATLAS_WIDTH;
        const init_h: u32 = if (is_color) INITIAL_COLOR_HEIGHT else INITIAL_ATLAS_HEIGHT;
        const max_h: u32 = if (is_color) MAX_COLOR_HEIGHT else MAX_ATLAS_HEIGHT;
        const bpp: usize = if (is_color) 4 else 1;
        const regions: []Region = if (is_color) &self.color.regions else &self.regions;
        const pixels: *[]u8 = if (is_color) &self.color.pixels else &self.pixels;
        const height: *u32 = if (is_color) &self.color.height else &self.height;
        const dirty_y0: *u32 = if (is_color) &self.color.dirty_y0 else &self.dirty_y0;
        const dirty_y1: *u32 = if (is_color) &self.color.dirty_y1 else &self.dirty_y1;

        if (w == 0 or h == 0) return error.EmptyGlyph;
        if (w > plane_w - 2) return error.GlyphTooWide;
        if (h > MAX_ATLAS_GLYPH_H) return error.GlyphOversized;

        const pad_w = w + 1;
        const pad_h = h + 1;

        const prev_h = height.*;
        if (height.* == 0) {
            _ = try ensurePlaneHeight(self.gpa, pixels, height, dirty_y0, dirty_y1, plane_w, init_h, max_h, bpp, init_h, &self.full_hit);
        }

        const active_regions: usize = height.* / REGION_HEIGHT;

        if (tryAllocInTier(regions, plane_w, height.*, max_h, self.current_frame, active_regions, pad_w, pad_h, true)) |slot| return slot;
        if (tryAllocInTier(regions, plane_w, height.*, max_h, self.current_frame, active_regions, pad_w, pad_h, false)) |slot| return slot;

        if (height.* < max_h) {
            const old_region_count: usize = height.* / REGION_HEIGHT;
            const did_grow = try ensurePlaneHeight(self.gpa, pixels, height, dirty_y0, dirty_y1, plane_w, init_h, max_h, bpp, height.* * 2, &self.full_hit);
            const grew: ?u32 = if (did_grow and prev_h > 0) prev_h else null;
            return openShelfAndAlloc(regions, old_region_count, pad_w, pad_h, grew);
        }

        var victim_idx: ?usize = null;
        var victim_lru: u64 = std.math.maxInt(u64);
        for (0..regions.len) |ri| {
            const r = &regions[ri];
            if (r.last_used_frame < self.current_frame and r.last_used_frame < victim_lru) {
                victim_lru = r.last_used_frame;
                victim_idx = ri;
            }
        }

        if (victim_idx) |vi| {
            self.evictPlaneRegion(regions, pixels.*, height.*, dirty_y0, dirty_y1, plane_w, bpp, vi);
            return openShelfAndAlloc(regions, vi, pad_w, pad_h, null);
        }

        self.full_hit = true;
        return error.GlyphAtlasFull;
    }

    fn makeKey(g: types.PositionedGlyph, sc: f32) GlyphKey {
        const size_q4: u16 = @intFromFloat(@round(std.math.clamp(g.font_size, 1.0, 2048.0) * 16.0));
        const scale_q6: u16 = @intFromFloat(@round(sc * 64.0));

        return switch (g.source) {
            .ct_font => |cf| .{
                .font_hash = cf.font_hash,
                .code_or_gid = g.glyph_id,
                .size_q4 = size_q4,
                .scale_q6 = scale_q6,
            },
            .dw_face => |df| .{
                .font_hash = df.font_hash,
                .code_or_gid = g.glyph_id,
                .size_q4 = size_q4,
                .scale_q6 = scale_q6,
            },
            .ft_face => |ff| .{
                .font_hash = ff.font_hash,
                .code_or_gid = g.glyph_id,
                .size_q4 = size_q4,
                .scale_q6 = scale_q6,
            },
            .ttf => |tf| .{
                .font_hash = tf.font.font_hash ^ @as(u64, @intFromFloat(@abs(tf.oblique) * 1000.0)),
                .code_or_gid = g.glyph_id,
                .size_q4 = size_q4,
                .scale_q6 = scale_q6,
            },
            .fallback_cp => |cp| .{
                .font_hash = 0xFB_FA11_BAC0,
                .code_or_gid = cp,
                .size_q4 = size_q4,
                .scale_q6 = scale_q6,
            },
        };
    }

    fn rasterizeGlyphRaw(self: *GlyphAtlas, g: types.PositionedGlyph, sc: f32) !?RasterizedBitmap {
        switch (g.source) {
            .ct_font => |cf| {
                if (comptime is_apple_ct) {
                    var info: types.ZrCtGlyphBitmapInfo = .{};
                    if (self.scratch.items.len < 64 * 64 * 4) {
                        try self.scratch.resize(self.gpa, 64 * 64 * 4);
                    }
                    var rc = types.zrCtRasterizeGlyphFn(
                        cf.ptr,
                        g.glyph_id,
                        sc,
                        if (g.is_color) 1 else 0,
                        &info,
                        self.scratch.items.ptr,
                        self.scratch.items.len,
                    );
                    if (rc == 2) {
                        const need = @as(usize, info.width) * @as(usize, info.height) * 4;
                        try self.scratch.resize(self.gpa, need);
                        rc = types.zrCtRasterizeGlyphFn(
                            cf.ptr,
                            g.glyph_id,
                            sc,
                            if (g.is_color) 1 else 0,
                            &info,
                            self.scratch.items.ptr,
                            self.scratch.items.len,
                        );
                    }
                    if (rc != 1 or info.width == 0 or info.height == 0) return null;
                    const byte_len = @as(usize, info.width) * @as(usize, info.height) * 4;
                    return .{
                        .rgba = self.scratch.items[0..byte_len],
                        .width = info.width,
                        .height = info.height,
                        .bearing_x = info.bearing_x,
                        .bearing_y = info.bearing_y,
                        .is_color = info.is_color != 0,
                    };
                }
            },
            .dw_face => |df| {
                if (comptime is_win_dwrite) {
                    if (try win_dwrite.rasterizeGlyph(self.gpa, df.ptr, g.glyph_id, g.font_size, sc)) |bmp| {
                        return .{
                            .rgba = bmp.rgba,
                            .owned_buf = bmp.rgba,
                            .width = bmp.width,
                            .height = bmp.height,
                            .bearing_x = bmp.bearing_x,
                            .bearing_y = bmp.bearing_y,
                            .is_color = bmp.is_color,
                        };
                    }
                }
            },
            .ft_face => |ff| {
                if (comptime types.use_freetype) {
                    if (try ft.rasterizeFaceInstance(self.gpa, ff.ptr, g.glyph_id, g.font_size, sc, g.is_color)) |bmp| {
                        return .{
                            .rgba = bmp.rgba,
                            .owned_buf = bmp.rgba,
                            .width = bmp.width,
                            .height = bmp.height,
                            .bearing_x = bmp.bearing_x,
                            .bearing_y = bmp.bearing_y,
                            .is_color = bmp.is_color,
                        };
                    }
                }
            },
            .ttf => |tf| {
                if (try tf.font.rasterizeGlyph(self.gpa, g.glyph_id, g.font_size * sc, tf.oblique)) |bmp| {
                    return .{
                        .rgba = bmp.rgba,
                        .owned_buf = bmp.rgba,
                        .width = bmp.width,
                        .height = bmp.height,
                        .bearing_x = bmp.bearing_x,
                        .bearing_y = bmp.bearing_y,
                        .is_color = false,
                    };
                }
            },
            .fallback_cp => |cp| {
                if (try ttf.rasterizeFallbackCodepoint(self.gpa, cp, g.font_size * sc)) |bmp| {
                    return .{
                        .rgba = bmp.rgba,
                        .owned_buf = bmp.rgba,
                        .width = bmp.width,
                        .height = bmp.height,
                        .bearing_x = bmp.bearing_x,
                        .bearing_y = bmp.bearing_y,
                        .is_color = false,
                    };
                }
            },
        }
        return null;
    }

    pub fn resolveGlyph(
        self: *GlyphAtlas,
        g: types.PositionedGlyph,
        raster_scale: f32,
        out_grew_old_h: *?u32,
    ) !AtlasEntry {
        out_grew_old_h.* = null;
        const sc = std.math.clamp(raster_scale, 0.5, 4.0);
        const key = makeKey(g, sc);

        if (self.entries.getPtr(key)) |cached| {
            cached.last_used_frame = self.current_frame;
            if (cached.has_ink) {
                if (cached.is_color) {
                    self.color.regions[cached.region_idx].last_used_frame = self.current_frame;
                } else {
                    self.regions[cached.region_idx].last_used_frame = self.current_frame;
                }
            }
            return cached.*;
        }

        const bmp_opt = try self.rasterizeGlyphRaw(g, sc);
        if (bmp_opt) |bmp| {
            defer if (bmp.owned_buf) |b| self.gpa.free(b);
            return self.insertBitmap(
                key,
                bmp.rgba,
                bmp.width,
                bmp.height,
                bmp.bearing_x,
                bmp.bearing_y,
                bmp.is_color,
                out_grew_old_h,
            );
        }

        const empty = AtlasEntry{ .last_used_frame = self.current_frame };
        try self.entries.put(self.gpa, key, empty);
        return empty;
    }

    pub fn resolveGlyphOrTransient(
        self: *GlyphAtlas,
        g: types.PositionedGlyph,
        raster_scale: f32,
        out_grew_old_h: *?u32,
    ) !ResolvedGlyph {
        out_grew_old_h.* = null;
        const sc = std.math.clamp(raster_scale, 0.5, 4.0);
        const key = makeKey(g, sc);

        if (self.entries.getPtr(key)) |cached| {
            cached.last_used_frame = self.current_frame;
            if (cached.has_ink) {
                if (cached.is_color) {
                    self.color.regions[cached.region_idx].last_used_frame = self.current_frame;
                } else {
                    self.regions[cached.region_idx].last_used_frame = self.current_frame;
                }
                return .{ .atlas = cached.* };
            }
            return .empty;
        }

        const bmp_opt = try self.rasterizeGlyphRaw(g, sc);
        if (bmp_opt == null) {
            const empty = AtlasEntry{ .last_used_frame = self.current_frame };
            try self.entries.put(self.gpa, key, empty);
            return .empty;
        }

        const bmp = bmp_opt.?;
        var owned = bmp.owned_buf;
        errdefer if (owned) |b| self.gpa.free(b);

        const max_w = if (bmp.is_color) MAX_COLOR_GLYPH_W else MAX_ATLAS_GLYPH_W;
        if (bmp.width > max_w or bmp.height > MAX_ATLAS_GLYPH_H) {
            const tg_rgba = owned orelse try self.gpa.dupe(u8, bmp.rgba);
            owned = null;
            self.transient_fallback_count += 1;
            return .{ .transient = .{
                .rgba = tg_rgba,
                .width = bmp.width,
                .height = bmp.height,
                .bearing_x = clampI16(bmp.bearing_x),
                .bearing_y = clampI16(bmp.bearing_y),
                .is_color = bmp.is_color,
            } };
        }

        if (self.insertBitmap(
            key,
            bmp.rgba,
            bmp.width,
            bmp.height,
            bmp.bearing_x,
            bmp.bearing_y,
            bmp.is_color,
            out_grew_old_h,
        )) |entry| {
            if (owned) |b| self.gpa.free(b);
            owned = null;
            return .{ .atlas = entry };
        } else |err| switch (err) {
            error.GlyphAtlasFull => {
                self.full_hit = false;
                const tg_rgba = owned orelse try self.gpa.dupe(u8, bmp.rgba);
                owned = null;
                self.transient_fallback_count += 1;
                return .{ .transient = .{
                    .rgba = tg_rgba,
                    .width = bmp.width,
                    .height = bmp.height,
                    .bearing_x = clampI16(bmp.bearing_x),
                    .bearing_y = clampI16(bmp.bearing_y),
                    .is_color = bmp.is_color,
                } };
            },
            else => return err,
        }
    }

    pub fn insertBitmap(
        self: *GlyphAtlas,
        key: GlyphKey,
        src_rgba: []const u8,
        w: u32,
        h: u32,
        bx: i32,
        by: i32,
        is_color: bool,
        out_grew_old_h: *?u32,
    ) !AtlasEntry {
        const slot = try self.allocRect(w, h, is_color);
        out_grew_old_h.* = slot.grew_from_h;

        const regions: []Region = if (is_color) &self.color.regions else &self.regions;
        const prev_entry = self.entries.get(key);
        const prev_same_plane_reg: ?u8 = if (prev_entry) |pe|
            (if (pe.has_ink and pe.is_color == is_color) pe.region_idx else null)
        else
            null;
        const need_append_key = (prev_same_plane_reg == null) or (prev_same_plane_reg.? != slot.region_idx);

        if (prev_entry == null) {
            try self.entries.ensureUnusedCapacity(self.gpa, 1);
        }
        if (need_append_key) {
            try regions[slot.region_idx].keys.ensureUnusedCapacity(self.gpa, 1);
        }

        if (is_color) {
            var row: u32 = 0;
            while (row < h) : (row += 1) {
                const dst_off = (@as(usize, slot.y + row) * @as(usize, COLOR_ATLAS_WIDTH) + @as(usize, slot.x)) * 4;
                const src_off = @as(usize, row) * @as(usize, w) * 4;
                @memcpy(self.color.pixels[dst_off .. dst_off + @as(usize, w) * 4], src_rgba[src_off .. src_off + @as(usize, w) * 4]);
            }
            self.color.dirty_y0 = @min(self.color.dirty_y0, slot.y);
            self.color.dirty_y1 = @max(self.color.dirty_y1, slot.y + h);
        } else {
            var row: u32 = 0;
            while (row < h) : (row += 1) {
                const dst_off = @as(usize, slot.y + row) * @as(usize, ATLAS_WIDTH) + @as(usize, slot.x);
                const src_off = @as(usize, row) * @as(usize, w) * 4;
                var col: u32 = 0;
                while (col < w) : (col += 1) {
                    self.pixels[dst_off + col] = src_rgba[src_off + @as(usize, col) * 4 + 3];
                }
            }
            self.dirty_y0 = @min(self.dirty_y0, slot.y);
            self.dirty_y1 = @max(self.dirty_y1, slot.y + h);
        }

        if (prev_entry) |pe| {
            if (pe.has_ink and (pe.is_color != is_color or pe.region_idx != slot.region_idx)) {
                const old_regions: []Region = if (pe.is_color) &self.color.regions else &self.regions;
                const old_keys = &old_regions[pe.region_idx].keys;
                for (old_keys.items, 0..) |ok, idx| {
                    if (std.meta.eql(ok, key)) {
                        _ = old_keys.swapRemove(idx);
                        break;
                    }
                }
            }
        }

        regions[slot.region_idx].last_used_frame = self.current_frame;
        if (need_append_key) {
            regions[slot.region_idx].keys.appendAssumeCapacity(key);
        }

        const entry = AtlasEntry{
            .px_x = @intCast(slot.x),
            .px_y = @intCast(slot.y),
            .px_w = @intCast(w),
            .px_h = @intCast(h),
            .bearing_x = clampI16(bx),
            .bearing_y = clampI16(by),
            .is_color = is_color,
            .has_ink = true,
            .region_idx = slot.region_idx,
            .last_used_frame = self.current_frame,
        };
        self.entries.putAssumeCapacity(key, entry);
        return entry;
    }
};

// ---- Unit Tests -------------------------------------------------------------

test "P1: GlyphAtlas 5000+ mixed CJK/Latin/Emoji streaming uses LRU region eviction with zero full reset and bounded dirty band" {
    const gpa = std.testing.allocator;
    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();

    var scratch_rgba: [72 * 72 * 4]u8 = @splat(0xFF);
    var grew: ?u32 = null;

    // Insert 4 pinned "hot" glyphs in frame 1.
    var hot_keys: [4]GlyphKey = undefined;
    var hot_entries: [4]AtlasEntry = undefined;
    for (0..4) |i| {
        hot_keys[i] = .{
            .font_hash = 0xCAFE_0001,
            .code_or_gid = @intCast(100 + i),
            .size_q4 = 32 * 16,
            .scale_q6 = 64,
        };
        hot_entries[i] = try atlas.insertBitmap(
            hot_keys[i],
            scratch_rgba[0 .. 28 * 32 * 4],
            28,
            32,
            2,
            -24,
            false,
            &grew,
        );
    }

    // Stream 5,200 unique mixed-size glyphs across 100 frames (52 glyphs/frame)
    // while touching the 4 hot glyphs every frame.
    const sizes = [_][2]u32{
        .{ 18, 22 },
        .{ 28, 32 },
        .{ 42, 46 },
        .{ 64, 64 },
    };
    var total_streamed: u32 = 0;
    for (0..100) |frame_idx| {
        atlas.beginFrame();
        // Touch hot glyphs via cache hit so their region stays active.
        for (hot_keys, 0..) |hk, hi| {
            const ptr = atlas.entries.getPtr(hk).?;
            ptr.last_used_frame = atlas.current_frame;
            atlas.regions[ptr.region_idx].last_used_frame = atlas.current_frame;
            try std.testing.expectEqual(hot_entries[hi].px_x, ptr.px_x);
            try std.testing.expectEqual(hot_entries[hi].px_y, ptr.px_y);
        }
        atlas.clearDirty();

        var frame_grew = false;
        var min_r: u32 = MAX_REGIONS;
        var max_r: u32 = 0;

        for (0..52) |_| {
            const sz = sizes[total_streamed % sizes.len];
            const k = GlyphKey{
                .font_hash = 0xBEEF_0000 + (total_streamed % 3),
                .code_or_gid = 0x4E00 + total_streamed,
                .size_q4 = @intCast(sz[1] * 16),
                .scale_q6 = @intCast(64 + (frame_idx % 2) * 64),
            };
            const bytes_len = @as(usize, sz[0]) * @as(usize, sz[1]) * 4;
            const e = try atlas.insertBitmap(k, scratch_rgba[0..bytes_len], sz[0], sz[1], 1, -@as(i32, @intCast(sz[1])), sz[0] == 64, &grew);
            if (grew != null) frame_grew = true;
            min_r = @min(min_r, e.region_idx);
            max_r = @max(max_r, e.region_idx);
            total_streamed += 1;
        }

        if (atlas.height == MAX_ATLAS_HEIGHT and !frame_grew) {
            try std.testing.expect(atlas.dirty_y0 >= min_r * REGION_HEIGHT);
            try std.testing.expect(atlas.dirty_y1 <= (max_r + 1) * REGION_HEIGHT);
        }
    }

    try std.testing.expectEqual(@as(u64, 0), atlas.full_reset_count);
    try std.testing.expect(atlas.eviction_count > 0);
    try std.testing.expect(atlas.evicted_glyph_count > 0);
    try std.testing.expectEqual(@as(u32, MAX_ATLAS_HEIGHT), atlas.height);
    for (hot_keys, 0..) |hk, hi| {
        const cur = atlas.entries.get(hk).?;
        try std.testing.expectEqual(hot_entries[hi].px_x, cur.px_x);
        try std.testing.expectEqual(hot_entries[hi].px_y, cur.px_y);
    }

    // Verify a single region eviction only dirties <= REGION_HEIGHT rows.
    atlas.beginFrame();
    atlas.clearDirty();
    const cold_idx = blk: {
        var best_i: usize = 0;
        var best_f: u64 = std.math.maxInt(u64);
        for (atlas.regions, 0..) |r, ri| {
            if (r.last_used_frame < atlas.current_frame and r.last_used_frame < best_f) {
                best_f = r.last_used_frame;
                best_i = ri;
            }
        }
        break :blk best_i;
    };
    atlas.evictRegion(cold_idx);
    try std.testing.expect(atlas.hasDirty());
    try std.testing.expectEqual(@as(u32, REGION_HEIGHT), atlas.dirty_y1 - atlas.dirty_y0);
}

test "GlyphAtlas uses 1 B/px R8Unorm mono plane and lazy ColorPlane" {
    const gpa = std.testing.allocator;
    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();

    // Before any glyph is inserted, both planes occupy 0 bytes.
    try std.testing.expectEqual(@as(usize, 0), atlas.pixels.len);
    try std.testing.expectEqual(@as(usize, 0), atlas.colorPixels().len);

    // Insert a monochrome glyph: allocates 1 B/px R8Unorm plane, color plane stays 0 bytes.
    var mono_rgba: [16 * 16 * 4]u8 = @splat(0);
    for (0..16 * 16) |i| mono_rgba[i * 4 + 3] = 0xAB;
    var grew: ?u32 = null;
    const mono_key = GlyphKey{ .font_hash = 0x1111, .code_or_gid = 65, .size_q4 = 256, .scale_q6 = 64 };
    const me = try atlas.insertBitmap(mono_key, &mono_rgba, 16, 16, 0, -14, false, &grew);
    try std.testing.expect(!me.is_color);
    try std.testing.expectEqual(@as(usize, ATLAS_WIDTH * INITIAL_ATLAS_HEIGHT), atlas.pixels.len);
    try std.testing.expectEqual(@as(usize, 0), atlas.colorPixels().len);
    try std.testing.expectEqual(@as(u8, 0xAB), atlas.pixels[@as(usize, me.px_y) * ATLAS_WIDTH + me.px_x]);

    // Insert a color emoji glyph: lazily allocates RGBA8 color plane without growing mono plane.
    var emoji_rgba: [24 * 24 * 4]u8 = @splat(0x7F);
    const color_key = GlyphKey{ .font_hash = 0x2222, .code_or_gid = 0x1F600, .size_q4 = 384, .scale_q6 = 64 };
    const ce = try atlas.insertBitmap(color_key, &emoji_rgba, 24, 24, 0, -20, true, &grew);
    try std.testing.expect(ce.is_color);
    try std.testing.expectEqual(@as(usize, COLOR_ATLAS_WIDTH * INITIAL_COLOR_HEIGHT * 4), atlas.colorPixels().len);
    try std.testing.expectEqual(@as(u32, COLOR_ATLAS_WIDTH), atlas.colorWidth());
    try std.testing.expectEqual(@as(u32, INITIAL_COLOR_HEIGHT), atlas.colorHeight());
}

test "P1: GlyphAtlas oversized glyph (>254px) falls back to transient texture and >1022px rejects resolveGlyph" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try ttf.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    const font = try ttf.TtfFont.parse(ttf_bytes);

    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();

    var grew: ?u32 = null;
    const tall_glyph = types.PositionedGlyph{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0,
        .baseline_y = 304,
        .advance = 243.2,
        .font_size = 380.0,
        .color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
    };

    // resolveGlyph must reject >254px tall glyph cleanly with error.GlyphOversized.
    try std.testing.expectError(error.GlyphOversized, atlas.resolveGlyph(tall_glyph, 1.0, &grew));

    // resolveGlyphOrTransient must return .transient with owned RGBA buffer.
    const res = try atlas.resolveGlyphOrTransient(tall_glyph, 1.0, &grew);
    switch (res) {
        .transient => |tg| {
            defer gpa.free(tg.rgba);
            try std.testing.expect(tg.height > MAX_ATLAS_GLYPH_H);
            try std.testing.expectEqual(@as(usize, tg.width) * @as(usize, tg.height) * 4, tg.rgba.len);
        },
        else => return error.TestExpectedEqual,
    }
    try std.testing.expectEqual(@as(u64, 1), atlas.transient_fallback_count);

    // Direct >1022px wide insert must return error.GlyphTooWide.
    var wide_buf: [1]u8 = .{0};
    try std.testing.expectError(
        error.GlyphTooWide,
        atlas.insertBitmap(.{ .font_hash = 1, .code_or_gid = 1, .size_q4 = 16, .scale_q6 = 64 }, &wide_buf, MAX_ATLAS_GLYPH_W + 1, 10, 0, 0, false, &grew),
    );
}

test "P1: Single-frame >16-region saturation preserves current-frame regions and falls back to transient until beginFrame" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try ttf.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    const font = try ttf.TtfFont.parse(ttf_bytes);

    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();

    var grew: ?u32 = null;
    // Fill every region 0..15 within the SAME current_frame using 980x240 blocks
    // so each region has neither shelf width nor vertical room left for another glyph.
    const big_rgba = try gpa.alloc(u8, 980 * 240 * 4);
    defer gpa.free(big_rgba);
    @memset(big_rgba, 0xAA);

    for (0..MAX_REGIONS) |ri| {
        const k = GlyphKey{ .font_hash = 0x1111, .code_or_gid = @intCast(ri + 1), .size_q4 = 1600, .scale_q6 = 64 };
        const e = try atlas.insertBitmap(k, big_rgba, 980, 240, 0, -220, false, &grew);
        try std.testing.expectEqual(@as(u8, @intCast(ri)), e.region_idx);
        try std.testing.expectEqual(atlas.current_frame, atlas.regions[ri].last_used_frame);
    }

    // One more glyph in the SAME frame via resolveGlyphOrTransient must NOT evict any current-frame
    // region; instead it falls back to .transient and leaves full_hit = false and eviction_count = 0.
    const same_frame_g = types.PositionedGlyph{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0,
        .baseline_y = 180,
        .advance = 140,
        .font_size = 200.0,
        .color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
    };
    const overflow_res = try atlas.resolveGlyphOrTransient(same_frame_g, 1.0, &grew);
    switch (overflow_res) {
        .transient => |tg| {
            defer gpa.free(tg.rgba);
            try std.testing.expect(tg.height <= MAX_ATLAS_GLYPH_H);
        },
        else => return error.TestExpectedEqual,
    }
    try std.testing.expect(!atlas.full_hit);
    try std.testing.expectEqual(@as(u64, 0), atlas.eviction_count);
    try std.testing.expectEqual(@as(u64, 1), atlas.transient_fallback_count);

    // Advance frame: now LRU eviction kicks in cleanly and inserts into region 0!
    atlas.beginFrame();
    const next_g = types.PositionedGlyph{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0,
        .baseline_y = 180,
        .advance = 140,
        .font_size = 196.0,
        .color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
    };
    const next_res = try atlas.resolveGlyphOrTransient(next_g, 1.0, &grew);
    switch (next_res) {
        .atlas => |e| try std.testing.expectEqual(@as(u8, 0), e.region_idx),
        else => return error.TestExpectedEqual,
    }
    try std.testing.expectEqual(@as(u64, 1), atlas.eviction_count);
}

test "P1: GlyphAtlas FailingAllocator OOM sweep across growth, eviction, and transient fallback has zero leaks" {
    const ttf_bytes = try ttf.buildMinimalTestTtf(std.testing.allocator);
    defer std.testing.allocator.free(ttf_bytes);
    const font = try ttf.TtfFont.parse(ttf_bytes);

    var fail_index: usize = 0;
    while (fail_index < 200) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        const alloc = fa.allocator();

        var atlas = GlyphAtlas.init(alloc);
        defer atlas.deinit();

        var grew: ?u32 = null;
        var ok_all = true;
        for (0..6) |i| {
            atlas.beginFrame();
            const sz: f32 = if (i == 5) 380.0 else 48.0 + @as(f32, @floatFromInt(i)) * 8.0;
            const g = types.PositionedGlyph{
                .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
                .glyph_id = 1,
                .is_color = false,
                .line_idx = 0,
                .utf8_start = 0,
                .utf8_end = 1,
                .x = 0,
                .baseline_y = sz,
                .advance = sz * 0.6,
                .font_size = sz,
                .color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
            };
            const res = atlas.resolveGlyphOrTransient(g, 1.0, &grew) catch |err| switch (err) {
                error.OutOfMemory => {
                    ok_all = false;
                    break;
                },
                else => return err,
            };
            switch (res) {
                .transient => |tg| alloc.free(tg.rgba),
                else => {},
            }
        }
        if (ok_all) break;
    }
    try std.testing.expect(fail_index > 0 and fail_index < 200);
}

test "R1-M1: insertBitmap re-insertion moves key between regions so eviction bookkeeping stays consistent" {
    const gpa = std.testing.allocator;
    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();

    const big_rgba = try gpa.alloc(u8, 980 * 240 * 4);
    defer gpa.free(big_rgba);
    @memset(big_rgba, 0xCC);

    const k = GlyphKey{
        .font_hash = 0xDEAD_BEEF,
        .code_or_gid = 42,
        .size_q4 = 1600,
        .scale_q6 = 64,
    };
    var grew: ?u32 = null;

    const e1 = try atlas.insertBitmap(k, big_rgba, 980, 240, 0, -220, false, &grew);
    try std.testing.expectEqual(@as(u8, 0), e1.region_idx);

    const e2 = try atlas.insertBitmap(k, big_rgba, 980, 240, 0, -220, false, &grew);
    try std.testing.expectEqual(@as(u8, 1), e2.region_idx);

    // Evicting the old region must NOT remove the moved key from entries.
    atlas.evictRegion(e1.region_idx);
    const after_old_evict = atlas.entries.get(k);
    try std.testing.expect(after_old_evict != null);
    try std.testing.expectEqual(e2.region_idx, after_old_evict.?.region_idx);

    // Evicting the new region MUST remove the key from entries.
    atlas.evictRegion(e2.region_idx);
    try std.testing.expect(!atlas.entries.contains(k));
}

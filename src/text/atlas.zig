//! Dynamic Shelf RGBA8 glyph atlas shared across all Native GPU & Software drivers.

const std = @import("std");
const types = @import("types.zig");
const ttf = @import("ttf.zig");
const win_dwrite = @import("dwrite.zig").win_dwrite;

const is_apple_ct = types.is_apple_ct;
const is_win_dwrite = types.is_win_dwrite;

// ---- Dynamic Shelf RGBA8 Glyph Atlas ----------------------------------------

pub const ATLAS_WIDTH: u32 = 1024;
const INITIAL_ATLAS_HEIGHT: u32 = 512;
const MAX_ATLAS_HEIGHT: u32 = 4096;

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
};

pub const GlyphAtlas = struct {
    gpa: std.mem.Allocator,
    width: u32 = ATLAS_WIDTH,
    height: u32 = 0,
    pixels: []u8 = &.{},
    entries: std.AutoHashMapUnmanaged(GlyphKey, AtlasEntry) = .empty,
    scratch: std.ArrayListUnmanaged(u8) = .empty,

    shelf_x: u32 = 1,
    shelf_y: u32 = 1,
    shelf_h: u32 = 0,
    dirty_y0: u32 = std.math.maxInt(u32),
    dirty_y1: u32 = 0,
    full_hit: bool = false,

    pub fn init(gpa: std.mem.Allocator) GlyphAtlas {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *GlyphAtlas) void {
        if (self.pixels.len > 0) self.gpa.free(self.pixels);
        self.entries.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
        self.* = .{ .gpa = self.gpa };
    }

    pub fn reset(self: *GlyphAtlas) void {
        self.entries.clearRetainingCapacity();
        if (self.pixels.len > 0) @memset(self.pixels, 0);
        self.shelf_x = 1;
        self.shelf_y = 1;
        self.shelf_h = 0;
        self.dirty_y0 = 0;
        self.dirty_y1 = self.height;
        self.full_hit = false;
    }

    pub fn clearDirty(self: *GlyphAtlas) void {
        self.dirty_y0 = std.math.maxInt(u32);
        self.dirty_y1 = 0;
    }

    pub fn hasDirty(self: *const GlyphAtlas) bool {
        return self.dirty_y1 > self.dirty_y0 and self.pixels.len > 0;
    }

    fn ensureHeight(self: *GlyphAtlas, min_h: u32) !bool {
        if (min_h <= self.height) return false;
        if (min_h > MAX_ATLAS_HEIGHT) {
            self.full_hit = true;
            return error.GlyphAtlasFull;
        }

        var new_h: u32 = if (self.height == 0) INITIAL_ATLAS_HEIGHT else self.height * 2;
        while (new_h < min_h) new_h *= 2;
        if (new_h > MAX_ATLAS_HEIGHT) new_h = MAX_ATLAS_HEIGHT;

        const new_len = @as(usize, ATLAS_WIDTH) * @as(usize, new_h) * 4;
        const new_buf = try self.gpa.alloc(u8, new_len);
        @memset(new_buf, 0);
        if (self.pixels.len > 0) {
            @memcpy(new_buf[0..self.pixels.len], self.pixels);
            self.gpa.free(self.pixels);
        }
        self.pixels = new_buf;
        self.height = new_h;
        self.dirty_y0 = 0;
        self.dirty_y1 = new_h;
        return true;
    }

    fn allocRect(self: *GlyphAtlas, w: u32, h: u32) !struct { x: u32, y: u32, grew_from_h: ?u32 } {
        const pad_w = w + 1;
        const pad_h = h + 1;
        if (pad_w + 1 > ATLAS_WIDTH) return error.GlyphTooWide;

        const prev_h = self.height;
        if (self.height == 0) {
            _ = try self.ensureHeight(INITIAL_ATLAS_HEIGHT);
        }

        if (self.shelf_x + pad_w > ATLAS_WIDTH) {
            self.shelf_y += self.shelf_h;
            self.shelf_x = 1;
            self.shelf_h = 0;
        }
        var grew: ?u32 = null;
        if (self.shelf_y + pad_h > self.height) {
            const did_grow = try self.ensureHeight(self.shelf_y + pad_h);
            if (did_grow and prev_h > 0) grew = prev_h;
        }

        const rx = self.shelf_x;
        const ry = self.shelf_y;
        self.shelf_x += pad_w;
        self.shelf_h = @max(self.shelf_h, pad_h);
        return .{ .x = rx, .y = ry, .grew_from_h = grew };
    }

    pub fn resolveGlyph(
        self: *GlyphAtlas,
        g: types.PositionedGlyph,
        raster_scale: f32,
        out_grew_old_h: *?u32,
    ) !AtlasEntry {
        out_grew_old_h.* = null;
        const sc = std.math.clamp(raster_scale, 0.5, 4.0);
        const size_q4: u16 = @intFromFloat(@round(std.math.clamp(g.font_size, 1.0, 1024.0) * 16.0));
        const scale_q6: u16 = @intFromFloat(@round(sc * 64.0));

        const key: GlyphKey = switch (g.source) {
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

        if (self.entries.get(key)) |cached| return cached;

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
                    if (rc != 1 or info.width == 0 or info.height == 0) {
                        const empty = AtlasEntry{};
                        try self.entries.put(self.gpa, key, empty);
                        return empty;
                    }
                    return self.insertBitmap(
                        key,
                        self.scratch.items[0 .. @as(usize, info.width) * @as(usize, info.height) * 4],
                        info.width,
                        info.height,
                        info.bearing_x,
                        info.bearing_y,
                        info.is_color != 0,
                        out_grew_old_h,
                    );
                }
            },
            .dw_face => |df| {
                if (comptime is_win_dwrite) {
                    if (try win_dwrite.rasterizeGlyph(self.gpa, df.ptr, g.glyph_id, g.font_size, sc)) |bmp| {
                        defer self.gpa.free(bmp.rgba);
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
                }
            },
            .ttf => |tf| {
                const bmp_opt = try tf.font.rasterizeGlyph(self.gpa, g.glyph_id, g.font_size * sc, tf.oblique);
                if (bmp_opt) |bmp| {
                    defer self.gpa.free(bmp.rgba);
                    return self.insertBitmap(
                        key,
                        bmp.rgba,
                        bmp.width,
                        bmp.height,
                        bmp.bearing_x,
                        bmp.bearing_y,
                        false,
                        out_grew_old_h,
                    );
                }
            },
            .fallback_cp => |cp| {
                const bmp_opt = try ttf.rasterizeFallbackCodepoint(self.gpa, cp, g.font_size * sc);
                if (bmp_opt) |bmp| {
                    defer self.gpa.free(bmp.rgba);
                    return self.insertBitmap(
                        key,
                        bmp.rgba,
                        bmp.width,
                        bmp.height,
                        bmp.bearing_x,
                        bmp.bearing_y,
                        false,
                        out_grew_old_h,
                    );
                }
            },
        }

        const empty = AtlasEntry{};
        try self.entries.put(self.gpa, key, empty);
        return empty;
    }

    fn insertBitmap(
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
        const slot = try self.allocRect(w, h);
        out_grew_old_h.* = slot.grew_from_h;

        var row: u32 = 0;
        while (row < h) : (row += 1) {
            const dst_off = (@as(usize, slot.y + row) * @as(usize, ATLAS_WIDTH) + @as(usize, slot.x)) * 4;
            const src_off = @as(usize, row) * @as(usize, w) * 4;
            @memcpy(self.pixels[dst_off .. dst_off + @as(usize, w) * 4], src_rgba[src_off .. src_off + @as(usize, w) * 4]);
        }
        self.dirty_y0 = @min(self.dirty_y0, slot.y);
        self.dirty_y1 = @max(self.dirty_y1, slot.y + h);

        const entry = AtlasEntry{
            .px_x = @intCast(slot.x),
            .px_y = @intCast(slot.y),
            .px_w = @intCast(w),
            .px_h = @intCast(h),
            .bearing_x = @intCast(std.math.clamp(bx, std.math.minInt(i16), std.math.maxInt(i16))),
            .bearing_y = @intCast(std.math.clamp(by, std.math.minInt(i16), std.math.maxInt(i16))),
            .is_color = is_color,
            .has_ink = true,
        };
        try self.entries.put(self.gpa, key, entry);
        return entry;
    }
};

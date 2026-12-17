//! Native cross-platform typography, pure-Zig TrueType (`TTF`) outline rasterizer,
//! Apple CoreText/CoreGraphics shaper bridge, and dynamic Shelf RGBA8 `GlyphAtlas`
//! for `-Dbackend=native` (zero Impeller / Skia C++ dependency).

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const geom = @import("geom.zig");
const canvas = @import("canvas.zig");

pub const is_apple_ct = (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios) and
    build_options.backend == .native;
pub const is_win_dwrite = builtin.target.os.tag == .windows and build_options.backend == .native;
const is_posix_fs = builtin.target.os.tag != .windows and builtin.target.os.tag != .wasi;
const use_linux_android_sys_fonts = !is_apple_ct and builtin.target.os.tag == .linux;
const use_win_sys_ttf_fallback = builtin.target.os.tag == .windows;
const win_cc: std.builtin.CallingConvention = if (builtin.target.os.tag == .windows) .winapi else .c;

pub const ZrCtShapedGlyph = extern struct {
    run_ct_font: ?*anyopaque = null,
    font_hash: u64 = 0,
    utf8_start: u32 = 0,
    utf8_end: u32 = 0,
    x: f32 = 0,
    y: f32 = 0,
    advance: f32 = 0,
    glyph_id: u16 = 0,
    is_color: u16 = 0,
};

pub const ZrCtGlyphBitmapInfo = extern struct {
    bearing_x: i32 = 0,
    bearing_y: i32 = 0,
    width: u32 = 0,
    height: u32 = 0,
    is_color: i32 = 0,
    _pad: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(ZrCtShapedGlyph) == 40);
    std.debug.assert(@sizeOf(ZrCtGlyphBitmapInfo) == 24);
}

extern fn zrCtRegisterFontBytes(bytes: [*]const u8, len: usize) ?*anyopaque;
extern fn zrCtReleaseRef(cf_ref: ?*anyopaque) void;
extern fn zrCtCreateFont(
    family_utf8: [*:0]const u8,
    size: f32,
    weight_num: c_int,
    is_italic: c_int,
    custom_cgfont: ?*anyopaque,
) ?*anyopaque;
extern fn zrCtFontGetMetrics(
    ct_font: ?*anyopaque,
    out_ascent: *f32,
    out_descent: *f32,
    out_leading: *f32,
) void;
extern fn zrCtShapeLine(
    base_ct_font: ?*anyopaque,
    utf8_ptr: [*]const u8,
    utf8_len: usize,
    out_glyphs: ?[*]ZrCtShapedGlyph,
    max_glyphs: c_int,
    out_width: *f32,
) c_int;
extern fn zrCtRasterizeGlyph(
    ct_font: ?*anyopaque,
    glyph_id: u16,
    raster_scale: f32,
    want_color: c_int,
    out_info: *ZrCtGlyphBitmapInfo,
    out_rgba: ?[*]u8,
    rgba_cap: usize,
) c_int;

// ---- Pure-Zig TrueType (`TTF`) Outline Parser & Anti-Aliased Rasterizer -----

pub const TtfFont = struct {
    data: []const u8,
    units_per_em: u16,
    index_to_loc_fmt: i16,
    ascent: i16,
    descent: i16,
    line_gap: i16,
    num_hmetrics: u16,
    num_glyphs: u16,
    cmap_off: u32,
    cmap_len: u32,
    hmtx_off: u32,
    hmtx_len: u32,
    loca_off: u32,
    loca_len: u32,
    glyf_off: u32,
    glyf_len: u32,
    font_hash: u64,

    const Edge = struct {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        dir: f32,
    };

    fn readU16(buf: []const u8, off: usize) ?u16 {
        if (off + 2 > buf.len) return null;
        return std.mem.readInt(u16, buf[off..][0..2], .big);
    }

    fn readI16(buf: []const u8, off: usize) ?i16 {
        if (off + 2 > buf.len) return null;
        return std.mem.readInt(i16, buf[off..][0..2], .big);
    }

    fn readU32(buf: []const u8, off: usize) ?u32 {
        if (off + 4 > buf.len) return null;
        return std.mem.readInt(u32, buf[off..][0..4], .big);
    }

    pub fn looksLikeTrueTypeHeader(hdr: []const u8) bool {
        if (hdr.len < 12) return false;
        const top = readU32(hdr, 0) orelse return false;
        if (top == 0x00010000 or top == 0x74727565) return true;
        if (top == 0x74746366) { // 'ttcf' TrueType Collection
            if (hdr.len < 16) return false;
            const num_fonts = readU32(hdr, 8) orelse return false;
            if (num_fonts == 0) return false;
            const dir_off = readU32(hdr, 12) orelse return false;
            if (@as(u64, dir_off) + 4 <= hdr.len) {
                const sub_ver = readU32(hdr, dir_off) orelse return false;
                return sub_ver == 0x00010000 or sub_ver == 0x74727565;
            }
            return true;
        }
        return false;
    }

    pub fn parse(data: []const u8) !TtfFont {
        return parseFace(data, 0);
    }

    pub fn parseFace(data: []const u8, face_idx: u32) !TtfFont {
        if (data.len < 12) return error.InvalidFontData;
        var dir_off: usize = 0;
        const top_tag = readU32(data, 0) orelse return error.InvalidFontData;
        if (top_tag == 0x74746366) { // 'ttcf' TrueType Collection
            if (data.len < 16) return error.InvalidFontData;
            const num_fonts = readU32(data, 8) orelse return error.InvalidFontData;
            if (face_idx >= num_fonts) return error.InvalidFontData;
            const off_pos = 12 + @as(usize, face_idx) * 4;
            dir_off = readU32(data, off_pos) orelse return error.InvalidFontData;
            if (dir_off > data.len - 12) return error.InvalidFontData;
        } else if (face_idx != 0) {
            return error.InvalidFontData;
        }

        const sfnt_ver = readU32(data, dir_off) orelse return error.InvalidFontData;
        // TrueType (`0x00010000` / `'true'`); CFF `'OTTO'` is handled by CoreText on Apple or skipped on TTF scan.
        if (sfnt_ver != 0x00010000 and sfnt_ver != 0x74727565) return error.InvalidFontData;
        const num_tables = readU16(data, dir_off + 4) orelse return error.InvalidFontData;
        if (@as(u64, dir_off) + 12 + @as(u64, num_tables) * 16 > data.len) return error.InvalidFontData;

        var head_off: ?u32 = null;
        var head_len: u32 = 0;
        var hhea_off: ?u32 = null;
        var hhea_len: u32 = 0;
        var maxp_off: ?u32 = null;
        var maxp_len: u32 = 0;
        var cmap_off: ?u32 = null;
        var cmap_len: u32 = 0;
        var hmtx_off: ?u32 = null;
        var hmtx_len: u32 = 0;
        var loca_off: ?u32 = null;
        var loca_len: u32 = 0;
        var glyf_off: ?u32 = null;
        var glyf_len: u32 = 0;

        var ti: usize = 0;
        while (ti < num_tables) : (ti += 1) {
            const rec = dir_off + 12 + ti * 16;
            const tag = data[rec .. rec + 4];
            const off = readU32(data, rec + 8) orelse return error.InvalidFontData;
            const len = readU32(data, rec + 12) orelse return error.InvalidFontData;
            if (@as(u64, off) + @as(u64, len) > data.len) return error.InvalidFontData;

            if (std.mem.eql(u8, tag, "head")) {
                head_off = off;
                head_len = len;
            } else if (std.mem.eql(u8, tag, "hhea")) {
                hhea_off = off;
                hhea_len = len;
            } else if (std.mem.eql(u8, tag, "maxp")) {
                maxp_off = off;
                maxp_len = len;
            } else if (std.mem.eql(u8, tag, "cmap")) {
                cmap_off = off;
                cmap_len = len;
            } else if (std.mem.eql(u8, tag, "hmtx")) {
                hmtx_off = off;
                hmtx_len = len;
            } else if (std.mem.eql(u8, tag, "loca")) {
                loca_off = off;
                loca_len = len;
            } else if (std.mem.eql(u8, tag, "glyf")) {
                glyf_off = off;
                glyf_len = len;
            }
        }

        const ho = head_off orelse return error.InvalidFontData;
        const hho = hhea_off orelse return error.InvalidFontData;
        const mo = maxp_off orelse return error.InvalidFontData;
        if (head_len < 54 or hhea_len < 36 or maxp_len < 6) return error.InvalidFontData;

        const upem = readU16(data, ho + 18) orelse return error.InvalidFontData;
        if (upem == 0) return error.InvalidFontData;
        const loc_fmt = readI16(data, ho + 50) orelse return error.InvalidFontData;
        const asc = readI16(data, hho + 4) orelse return error.InvalidFontData;
        const desc = readI16(data, hho + 6) orelse return error.InvalidFontData;
        const lgap = readI16(data, hho + 8) orelse return error.InvalidFontData;
        const nhm = readU16(data, hho + 34) orelse return error.InvalidFontData;
        const ng = readU16(data, mo + 4) orelse return error.InvalidFontData;
        if (nhm == 0 or ng == 0) return error.InvalidFontData;

        const dir_end = dir_off + 12 + @as(usize, num_tables) * 16;
        var hasher = std.hash.Wyhash.init(0x5A52_5454_46 ^ @as(u64, face_idx));
        hasher.update(data[0..@min(data.len, 65536)]);
        hasher.update(data[dir_off..dir_end]);
        if (data.len > 65536) {
            hasher.update(data[data.len - 4096 ..]);
        }
        const len_le = std.mem.toBytes(@as(u64, data.len));
        hasher.update(&len_le);

        return .{
            .data = data,
            .units_per_em = upem,
            .index_to_loc_fmt = loc_fmt,
            .ascent = asc,
            .descent = desc,
            .line_gap = lgap,
            .num_hmetrics = nhm,
            .num_glyphs = ng,
            .cmap_off = cmap_off orelse return error.InvalidFontData,
            .cmap_len = cmap_len,
            .hmtx_off = hmtx_off orelse return error.InvalidFontData,
            .hmtx_len = hmtx_len,
            .loca_off = loca_off orelse return error.InvalidFontData,
            .loca_len = loca_len,
            .glyf_off = glyf_off orelse return error.InvalidFontData,
            .glyf_len = glyf_len,
            .font_hash = hasher.final(),
        };
    }

    pub fn glyphIndex(self: *const TtfFont, cp: u21) u16 {
        const base: usize = self.cmap_off;
        if (self.cmap_len < 4) return 0;
        const num_sub = readU16(self.data, base + 2) orelse return 0;

        var fmt12_sub: ?usize = null;
        var fmt4_sub: ?usize = null;
        var i: usize = 0;
        while (i < num_sub) : (i += 1) {
            const rec = base + 4 + i * 8;
            if (rec + 8 > base + self.cmap_len) break;
            const pid = readU16(self.data, rec) orelse continue;
            const eid = readU16(self.data, rec + 2) orelse continue;
            const sub_rel = readU32(self.data, rec + 4) orelse continue;
            if (sub_rel >= self.cmap_len) continue;
            const sub = base + sub_rel;
            const fmt = readU16(self.data, sub) orelse continue;
            const unicode_plat = (pid == 0) or (pid == 3 and (eid == 1 or eid == 10));
            if (!unicode_plat) continue;
            if (fmt == 12) fmt12_sub = sub;
            if (fmt == 4 and fmt4_sub == null) fmt4_sub = sub;
        }

        if (fmt12_sub) |sub| {
            const n_groups = readU32(self.data, sub + 12) orelse return 0;
            var lo: usize = 0;
            var hi: usize = n_groups;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const g_off = sub + 16 + mid * 12;
                const start_cp = readU32(self.data, g_off) orelse return 0;
                const end_cp = readU32(self.data, g_off + 4) orelse return 0;
                const start_gid = readU32(self.data, g_off + 8) orelse return 0;
                if (cp < start_cp) {
                    hi = mid;
                } else if (cp > end_cp) {
                    lo = mid + 1;
                } else {
                    const gid = start_gid + (@as(u32, cp) - start_cp);
                    return if (gid < self.num_glyphs) @intCast(gid) else 0;
                }
            }
        }

        if (cp <= 0xFFFF) {
            if (fmt4_sub) |sub| {
                const seg_count_x2 = readU16(self.data, sub + 6) orelse return 0;
                const seg_count: usize = seg_count_x2 / 2;
                const end_off = sub + 14;
                const start_off = end_off + seg_count * 2 + 2;
                const delta_off = start_off + seg_count * 2;
                const range_off = delta_off + seg_count * 2;
                if (range_off + seg_count * 2 > self.data.len) return 0;

                const code16: u16 = @intCast(cp);
                var s: usize = 0;
                while (s < seg_count) : (s += 1) {
                    const end_c = readU16(self.data, end_off + s * 2) orelse return 0;
                    if (code16 <= end_c) {
                        const start_c = readU16(self.data, start_off + s * 2) orelse return 0;
                        if (code16 < start_c) return 0;
                        const id_delta = readI16(self.data, delta_off + s * 2) orelse return 0;
                        const id_range_off = readU16(self.data, range_off + s * 2) orelse return 0;
                        if (id_range_off == 0) {
                            const raw: i32 = @as(i32, code16) + @as(i32, id_delta);
                            const gid: u16 = @intCast(@as(u32, @bitCast(raw)) & 0xFFFF);
                            return if (gid < self.num_glyphs) gid else 0;
                        }
                        const glyph_addr = range_off + s * 2 + id_range_off + (@as(usize, code16 - start_c) * 2);
                        const g0 = readU16(self.data, glyph_addr) orelse return 0;
                        if (g0 == 0) return 0;
                        const raw: i32 = @as(i32, g0) + @as(i32, id_delta);
                        const gid: u16 = @intCast(@as(u32, @bitCast(raw)) & 0xFFFF);
                        return if (gid < self.num_glyphs) gid else 0;
                    }
                }
            }
        }
        return 0;
    }

    pub fn hMetrics(self: *const TtfFont, gid: u16) struct { advance: u16, lsb: i16 } {
        const clamped = if (gid < self.num_glyphs) gid else 0;
        const base: usize = self.hmtx_off;
        if (clamped < self.num_hmetrics) {
            const off = base + @as(usize, clamped) * 4;
            return .{
                .advance = readU16(self.data, off) orelse self.units_per_em / 2,
                .lsb = readI16(self.data, off + 2) orelse 0,
            };
        }
        const last_adv_off = base + (@as(usize, self.num_hmetrics) - 1) * 4;
        const lsb_off = base + @as(usize, self.num_hmetrics) * 4 + (@as(usize, clamped - self.num_hmetrics) * 2);
        return .{
            .advance = readU16(self.data, last_adv_off) orelse self.units_per_em / 2,
            .lsb = readI16(self.data, lsb_off) orelse 0,
        };
    }

    fn glyphSlice(self: *const TtfFont, gid: u16) ?[]const u8 {
        if (gid >= self.num_glyphs) return null;
        var g0: usize = 0;
        var g1: usize = 0;
        if (self.index_to_loc_fmt == 0) {
            const o0 = @as(usize, self.loca_off) + @as(usize, gid) * 2;
            g0 = @as(usize, readU16(self.data, o0) orelse return null) * 2;
            g1 = @as(usize, readU16(self.data, o0 + 2) orelse return null) * 2;
        } else {
            const o0 = @as(usize, self.loca_off) + @as(usize, gid) * 4;
            g0 = readU32(self.data, o0) orelse return null;
            g1 = readU32(self.data, o0 + 4) orelse return null;
        }
        if (g1 <= g0 or g1 > self.glyf_len) return null;
        return self.data[@as(usize, self.glyf_off) + g0 .. @as(usize, self.glyf_off) + g1];
    }

    fn emitLineEdge(edges: *std.ArrayListUnmanaged(Edge), gpa: std.mem.Allocator, p0: geom.Point, p1: geom.Point) !void {
        if (@abs(p1.y - p0.y) < 1e-5) return;
        if (p0.y < p1.y) {
            try edges.append(gpa, .{ .x0 = p0.x, .y0 = p0.y, .x1 = p1.x, .y1 = p1.y, .dir = 1.0 });
        } else {
            try edges.append(gpa, .{ .x0 = p1.x, .y0 = p1.y, .x1 = p0.x, .y1 = p0.y, .dir = -1.0 });
        }
    }

    fn emitQuadEdges(
        edges: *std.ArrayListUnmanaged(Edge),
        gpa: std.mem.Allocator,
        p0: geom.Point,
        ctrl: geom.Point,
        p2: geom.Point,
        depth: u8,
    ) !void {
        const dx = p0.x - 2.0 * ctrl.x + p2.x;
        const dy = p0.y - 2.0 * ctrl.y + p2.y;
        if (depth >= 6 or (dx * dx + dy * dy) <= 0.16) {
            return emitLineEdge(edges, gpa, p0, p2);
        }
        const m01 = geom.Point{ .x = (p0.x + ctrl.x) * 0.5, .y = (p0.y + ctrl.y) * 0.5 };
        const m12 = geom.Point{ .x = (ctrl.x + p2.x) * 0.5, .y = (ctrl.y + p2.y) * 0.5 };
        const mid = geom.Point{ .x = (m01.x + m12.x) * 0.5, .y = (m01.y + m12.y) * 0.5 };
        try emitQuadEdges(edges, gpa, p0, m01, mid, depth + 1);
        try emitQuadEdges(edges, gpa, mid, m12, p2, depth + 1);
    }

    fn collectGlyphEdges(
        self: *const TtfFont,
        gpa: std.mem.Allocator,
        gid: u16,
        xf: geom.Mat2D,
        edges: *std.ArrayListUnmanaged(Edge),
        depth: u8,
    ) !void {
        if (depth > 6) return;
        const gdata = self.glyphSlice(gid) orelse return;
        if (gdata.len < 10) return;
        const n_contours = readI16(gdata, 0) orelse return;
        if (n_contours == 0) return;

        if (n_contours > 0) {
            const nc: usize = @intCast(n_contours);
            if (10 + nc * 2 + 2 > gdata.len) return;
            const last_pt = readU16(gdata, 10 + (nc - 1) * 2) orelse return;
            const n_pts: usize = @as(usize, last_pt) + 1;
            const insn_len = readU16(gdata, 10 + nc * 2) orelse return;
            var cursor: usize = 10 + nc * 2 + 2 + insn_len;
            if (cursor > gdata.len) return;

            var flags = try gpa.alloc(u8, n_pts);
            defer gpa.free(flags);
            var xs = try gpa.alloc(i16, n_pts);
            defer gpa.free(xs);
            var ys = try gpa.alloc(i16, n_pts);
            defer gpa.free(ys);

            var pi: usize = 0;
            while (pi < n_pts) {
                if (cursor >= gdata.len) return;
                const f = gdata[cursor];
                cursor += 1;
                flags[pi] = f;
                pi += 1;
                if ((f & 0x08) != 0) {
                    if (cursor >= gdata.len) return;
                    var rep: usize = gdata[cursor];
                    cursor += 1;
                    while (rep > 0 and pi < n_pts) : (rep -= 1) {
                        flags[pi] = f;
                        pi += 1;
                    }
                }
            }

            var acc_x: i16 = 0;
            for (0..n_pts) |idx| {
                const f = flags[idx];
                if ((f & 0x02) != 0) {
                    if (cursor >= gdata.len) return;
                    const d: i16 = gdata[cursor];
                    cursor += 1;
                    acc_x +%= if ((f & 0x10) != 0) d else -d;
                } else if ((f & 0x10) == 0) {
                    const d = readI16(gdata, cursor) orelse return;
                    cursor += 2;
                    acc_x +%= d;
                }
                xs[idx] = acc_x;
            }

            var acc_y: i16 = 0;
            for (0..n_pts) |idx| {
                const f = flags[idx];
                if ((f & 0x04) != 0) {
                    if (cursor >= gdata.len) return;
                    const d: i16 = gdata[cursor];
                    cursor += 1;
                    acc_y +%= if ((f & 0x20) != 0) d else -d;
                } else if ((f & 0x20) == 0) {
                    const d = readI16(gdata, cursor) orelse return;
                    cursor += 2;
                    acc_y +%= d;
                }
                ys[idx] = acc_y;
            }

            var c_start: usize = 0;
            for (0..nc) |ci| {
                const c_end: usize = @as(usize, readU16(gdata, 10 + ci * 2) orelse return) + 1;
                if (c_end <= c_start or c_end > n_pts) {
                    c_start = c_end;
                    continue;
                }
                const cnt = c_end - c_start;
                if (cnt >= 2) {
                    const mapPt = struct {
                        fn run(m: geom.Mat2D, rx: f32, ry: f32) geom.Point {
                            return m.mapPoint(rx, -ry);
                        }
                    }.run;

                    const f0_on = (flags[c_start] & 1) != 0;
                    const fl_on = (flags[c_end - 1] & 1) != 0;
                    const p_first = mapPt(xf, @floatFromInt(xs[c_start]), @floatFromInt(ys[c_start]));
                    const p_last = mapPt(xf, @floatFromInt(xs[c_end - 1]), @floatFromInt(ys[c_end - 1]));

                    var start_on: geom.Point = undefined;
                    var k: usize = 0;
                    if (f0_on) {
                        start_on = p_first;
                        k = 1;
                    } else if (fl_on) {
                        start_on = p_last;
                        k = 0;
                    } else {
                        start_on = .{ .x = (p_first.x + p_last.x) * 0.5, .y = (p_first.y + p_last.y) * 0.5 };
                        k = 0;
                    }

                    var cur_on = start_on;
                    var pending_ctrl: ?geom.Point = null;
                    while (k < cnt) : (k += 1) {
                        const idx = c_start + k;
                        const pt = mapPt(xf, @floatFromInt(xs[idx]), @floatFromInt(ys[idx]));
                        const is_on = (flags[idx] & 1) != 0;
                        if (is_on) {
                            if (pending_ctrl) |ctrl| {
                                try emitQuadEdges(edges, gpa, cur_on, ctrl, pt, 0);
                                pending_ctrl = null;
                            } else {
                                try emitLineEdge(edges, gpa, cur_on, pt);
                            }
                            cur_on = pt;
                        } else {
                            if (pending_ctrl) |ctrl| {
                                const mid = geom.Point{ .x = (ctrl.x + pt.x) * 0.5, .y = (ctrl.y + pt.y) * 0.5 };
                                try emitQuadEdges(edges, gpa, cur_on, ctrl, mid, 0);
                                cur_on = mid;
                            }
                            pending_ctrl = pt;
                        }
                    }
                    if (pending_ctrl) |ctrl| {
                        try emitQuadEdges(edges, gpa, cur_on, ctrl, start_on, 0);
                    } else {
                        try emitLineEdge(edges, gpa, cur_on, start_on);
                    }
                }
                c_start = c_end;
            }
            return;
        }

        // Compound glyph (`n_contours < 0`).
        var cursor: usize = 10;
        while (cursor + 4 <= gdata.len) {
            const c_flags = readU16(gdata, cursor) orelse break;
            const sub_gid = readU16(gdata, cursor + 2) orelse break;
            cursor += 4;

            var dx: f32 = 0;
            var dy: f32 = 0;
            if ((c_flags & 0x0001) != 0) {
                if ((c_flags & 0x0002) != 0) {
                    dx = @floatFromInt(readI16(gdata, cursor) orelse break);
                    dy = @floatFromInt(readI16(gdata, cursor + 2) orelse break);
                }
                cursor += 4;
            } else {
                if (cursor + 2 > gdata.len) break;
                if ((c_flags & 0x0002) != 0) {
                    dx = @floatFromInt(@as(i8, @bitCast(gdata[cursor])));
                    dy = @floatFromInt(@as(i8, @bitCast(gdata[cursor + 1])));
                }
                cursor += 2;
            }

            var a: f32 = 1;
            var b: f32 = 0;
            var c: f32 = 0;
            var d: f32 = 1;
            if ((c_flags & 0x0008) != 0) {
                const s = @as(f32, @floatFromInt(readI16(gdata, cursor) orelse break)) / 16384.0;
                cursor += 2;
                a = s;
                d = s;
            } else if ((c_flags & 0x0040) != 0) {
                a = @as(f32, @floatFromInt(readI16(gdata, cursor) orelse break)) / 16384.0;
                d = @as(f32, @floatFromInt(readI16(gdata, cursor + 2) orelse break)) / 16384.0;
                cursor += 4;
            } else if ((c_flags & 0x0080) != 0) {
                a = @as(f32, @floatFromInt(readI16(gdata, cursor) orelse break)) / 16384.0;
                b = @as(f32, @floatFromInt(readI16(gdata, cursor + 2) orelse break)) / 16384.0;
                c = @as(f32, @floatFromInt(readI16(gdata, cursor + 4) orelse break)) / 16384.0;
                d = @as(f32, @floatFromInt(readI16(gdata, cursor + 6) orelse break)) / 16384.0;
                cursor += 8;
            }

            // Remember font Y is up while our collectGlyphEdges negates ry -> `mapPt(rx, -ry)`:
            // local transform in Y-down coordinates is `[a -c dx; -b d -dy]`.
            const sub_local = geom.Mat2D{
                .a = a,
                .b = -b,
                .c = -c,
                .d = d,
                .tx = dx,
                .ty = -dy,
            };
            const combined = geom.Mat2D{
                .a = xf.a * sub_local.a + xf.c * sub_local.b,
                .b = xf.b * sub_local.a + xf.d * sub_local.b,
                .c = xf.a * sub_local.c + xf.c * sub_local.d,
                .d = xf.b * sub_local.c + xf.d * sub_local.d,
                .tx = xf.tx + xf.a * sub_local.tx + xf.c * sub_local.ty,
                .ty = xf.ty + xf.b * sub_local.tx + xf.d * sub_local.ty,
            };
            try self.collectGlyphEdges(gpa, sub_gid, combined, edges, depth + 1);
            if ((c_flags & 0x0020) == 0) break;
        }
    }

    pub const RasterizedBitmap = struct {
        rgba: []u8,
        bearing_x: i32,
        bearing_y: i32,
        width: u32,
        height: u32,
    };

    pub fn rasterizeGlyph(
        self: *const TtfFont,
        gpa: std.mem.Allocator,
        gid: u16,
        px_size: f32,
        oblique: f32,
    ) !?RasterizedBitmap {
        if (!std.math.isFinite(px_size) or px_size <= 0 or !std.math.isFinite(oblique)) return null;
        const scale = @max(1.0, px_size) / @as(f32, @floatFromInt(self.units_per_em));
        const xf = geom.Mat2D{
            .a = scale,
            .b = 0,
            .c = -oblique * scale,
            .d = scale,
            .tx = 0,
            .ty = 0,
        };

        var edges: std.ArrayListUnmanaged(Edge) = .empty;
        defer edges.deinit(gpa);
        try self.collectGlyphEdges(gpa, gid, xf, &edges, 0);
        if (edges.items.len == 0) return null;

        var min_x: f32 = std.math.inf(f32);
        var min_y: f32 = std.math.inf(f32);
        var max_x: f32 = -std.math.inf(f32);
        var max_y: f32 = -std.math.inf(f32);
        for (edges.items) |e| {
            if (!std.math.isFinite(e.x0) or !std.math.isFinite(e.y0) or
                !std.math.isFinite(e.x1) or !std.math.isFinite(e.y1))
            {
                return null;
            }
            min_x = @min(min_x, @min(e.x0, e.x1));
            min_y = @min(min_y, @min(e.y0, e.y1));
            max_x = @max(max_x, @max(e.x0, e.x1));
            max_y = @max(max_y, @max(e.y0, e.y1));
        }

        const fw = max_x - min_x;
        const fh = max_y - min_y;
        if (!std.math.isFinite(min_x) or !std.math.isFinite(min_y) or
            !std.math.isFinite(max_x) or !std.math.isFinite(max_y) or
            !std.math.isFinite(fw) or !std.math.isFinite(fh) or
            @abs(min_x) > 1.0e7 or @abs(min_y) > 1.0e7 or
            @abs(max_x) > 1.0e7 or @abs(max_y) > 1.0e7 or
            fw <= 0 or fh <= 0 or fw > 1020.0 or fh > 1020.0)
        {
            return null;
        }

        const ix0: i32 = @as(i32, @intFromFloat(@floor(min_x))) - 1;
        const iy0: i32 = @as(i32, @intFromFloat(@floor(min_y))) - 1;
        const ix1: i32 = @as(i32, @intFromFloat(@ceil(max_x))) + 1;
        const iy1: i32 = @as(i32, @intFromFloat(@ceil(max_y))) + 1;
        const w_i = ix1 - ix0;
        const h_i = iy1 - iy0;
        if (w_i <= 0 or h_i <= 0 or w_i > 1024 or h_i > 1024) return null;

        const w: u32 = @intCast(w_i);
        const h: u32 = @intCast(h_i);
        const rgba = try gpa.alloc(u8, @as(usize, w) * @as(usize, h) * 4);
        errdefer gpa.free(rgba);
        @memset(rgba, 0);

        const XHit = struct { x: f32, dir: f32 };
        const cov_row = try gpa.alloc(f32, w);
        defer gpa.free(cov_row);
        var x_hits: std.ArrayListUnmanaged(XHit) = .empty;
        defer x_hits.deinit(gpa);

        var py: u32 = 0;
        while (py < h) : (py += 1) {
            @memset(cov_row, 0);
            // 4x vertical supersampling + analytic horizontal fractional coverage.
            inline for (0..4) |sub| {
                const y_sample = @as(f32, @floatFromInt(iy0 + @as(i32, @intCast(py)))) + (@as(f32, @floatFromInt(sub)) + 0.5) * 0.25;
                x_hits.clearRetainingCapacity();
                for (edges.items) |e| {
                    if (y_sample >= e.y0 and y_sample < e.y1) {
                        const t = (y_sample - e.y0) / (e.y1 - e.y0);
                        const x_hit = e.x0 + t * (e.x1 - e.x0) - @as(f32, @floatFromInt(ix0));
                        try x_hits.append(gpa, .{ .x = x_hit, .dir = e.dir });
                    }
                }
                std.mem.sort(XHit, x_hits.items, {}, struct {
                    fn lessThan(_: void, lhs: XHit, rhs: XHit) bool {
                        return lhs.x < rhs.x;
                    }
                }.lessThan);

                var winding: i32 = 0;
                var span_start: f32 = 0;
                for (x_hits.items) |hit| {
                    const prev = winding;
                    winding += if (hit.dir > 0) 1 else -1;
                    if (prev == 0 and winding != 0) {
                        span_start = hit.x;
                    } else if (prev != 0 and winding == 0) {
                        const x_a = @max(0.0, span_start);
                        const x_b = @min(@as(f32, @floatFromInt(w)), hit.x);
                        if (x_b > x_a) {
                            const col_start: u32 = @intFromFloat(@floor(x_a));
                            const col_end: u32 = @min(w, @as(u32, @intFromFloat(@ceil(x_b))));
                            var cx = col_start;
                            while (cx < col_end) : (cx += 1) {
                                const c0: f32 = @floatFromInt(cx);
                                const c1 = c0 + 1.0;
                                const overlap = @min(x_b, c1) - @max(x_a, c0);
                                if (overlap > 0) cov_row[cx] += overlap * 0.25;
                            }
                        }
                    }
                }
            }

            const row_off = @as(usize, py) * @as(usize, w) * 4;
            for (0..w) |cx| {
                const a_byte: u8 = @intFromFloat(@round(std.math.clamp(cov_row[cx], 0.0, 1.0) * 255.0));
                if (a_byte > 0) {
                    const p = row_off + cx * 4;
                    rgba[p + 0] = a_byte;
                    rgba[p + 1] = a_byte;
                    rgba[p + 2] = a_byte;
                    rgba[p + 3] = a_byte;
                }
            }
        }

        return .{
            .rgba = rgba,
            .bearing_x = ix0,
            .bearing_y = iy0,
            .width = w,
            .height = h,
        };
    }
};

// ---- Procedural Fallback Micro-Glyph Rasterizer (Zero-Font Non-Apple Fallback) -

fn rasterizeFallbackCodepoint(
    gpa: std.mem.Allocator,
    cp: u21,
    px_size: f32,
) !?TtfFont.RasterizedBitmap {
    if (cp <= 0x20 or !std.math.isFinite(px_size) or px_size <= 0 or px_size > 1024.0) return null;
    const wide = (cp >= 0x1100 and cp <= 0x115F) or
        (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF);

    const h: u32 = @max(@as(u32, 6), @as(u32, @intFromFloat(@round(px_size * 0.76))));
    const w: u32 = @max(@as(u32, 4), @as(u32, @intFromFloat(@round(px_size * (if (wide) @as(f32, 0.86) else @as(f32, 0.48))))));
    const stroke: u32 = @max(@as(u32, 1), h / 7);

    const rgba = try gpa.alloc(u8, @as(usize, w) * @as(usize, h) * 4);
    @memset(rgba, 0);

    // Deterministic readable glyph silhouette derived from codepoint bits so every distinct character
    // renders crisp, distinct ink in zero-system-font environments.
    const pattern: u32 = @as(u32, cp) *% 0x9E3779B1;
    for (0..h) |yy| {
        for (0..w) |xx| {
            const on_top = yy < stroke and ((pattern & 1) != 0 or wide);
            const on_bot = yy + stroke >= h and ((pattern & 2) != 0 or wide);
            const on_mid = (yy >= h / 2 - (stroke + 1) / 2 and yy <= h / 2 + stroke / 2) and ((pattern & 4) != 0 or cp >= 'A');
            const on_left = xx < stroke and ((pattern & 8) != 0 or cp >= '0');
            const on_right = xx + stroke >= w and ((pattern & 16) != 0 or wide);
            const on_diag = wide and (xx * h / @max(@as(usize, 1), w) >= yy -| stroke and xx * h / @max(@as(usize, 1), w) <= yy + stroke);
            if (on_top or on_bot or on_mid or on_left or on_right or on_diag) {
                const off = (yy * w + xx) * 4;
                rgba[off + 0] = 255;
                rgba[off + 1] = 255;
                rgba[off + 2] = 255;
                rgba[off + 3] = 255;
            }
        }
    }

    return .{
        .rgba = rgba,
        .bearing_x = @max(@as(i32, 1), @as(i32, @intFromFloat(px_size * 0.04))),
        .bearing_y = -@as(i32, @intCast(h)),
        .width = w,
        .height = h,
    };
}

// ---- Typography Context & Paragraph Layout ----------------------------------

pub const SharedFontBlob = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    bytes: []u8,
    ttf: TtfFont,

    pub fn createOwned(gpa: std.mem.Allocator, owned_bytes: []u8) !*SharedFontBlob {
        const parsed = try TtfFont.parse(owned_bytes);
        const node = try gpa.create(SharedFontBlob);
        var tf = parsed;
        tf.data = owned_bytes;
        node.* = .{
            .gpa = gpa,
            .bytes = owned_bytes,
            .ttf = tf,
        };
        return node;
    }

    pub fn retain(self: *SharedFontBlob) *SharedFontBlob {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *SharedFontBlob) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            gpa.free(self.bytes);
            gpa.destroy(self);
        }
    }
};

const MAX_SYS_FONT_BYTES: usize = 32 * 1024 * 1024;

pub fn loadPosixTtfBlob(gpa: std.mem.Allocator, path: []const u8) ?*SharedFontBlob {
    if (comptime !is_posix_fs) return null;
    const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return null;
    defer std.Io.Threaded.closeFd(fd);

    // Peek 64-byte header first so pure CFF ('OTTO') files close immediately with zero heap allocation.
    var hdr: [64]u8 = undefined;
    var hdr_len: usize = 0;
    while (hdr_len < hdr.len) {
        const n = std.posix.read(fd, hdr[hdr_len..]) catch return null;
        if (n == 0) break;
        hdr_len += n;
    }
    if (!TtfFont.looksLikeTrueTypeHeader(hdr[0..hdr_len])) return null;

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    buf.appendSlice(gpa, hdr[0..hdr_len]) catch {
        buf.deinit(gpa);
        return null;
    };

    var chunk: [32768]u8 = undefined;
    while (true) {
        const n = std.posix.read(fd, &chunk) catch {
            buf.deinit(gpa);
            return null;
        };
        if (n == 0) break;
        if (buf.items.len + n > MAX_SYS_FONT_BYTES) {
            buf.deinit(gpa);
            return null;
        }
        buf.appendSlice(gpa, chunk[0..n]) catch {
            buf.deinit(gpa);
            return null;
        };
    }

    const owned = buf.toOwnedSlice(gpa) catch {
        buf.deinit(gpa);
        return null;
    };
    return SharedFontBlob.createOwned(gpa, owned) catch {
        gpa.free(owned);
        return null;
    };
}

const Win32Fs = if (builtin.target.os.tag == .windows) struct {
    const INVALID_HANDLE_VALUE: *anyopaque = @ptrFromInt(std.math.maxInt(usize));
    const GENERIC_READ: u32 = 0x80000000;
    const FILE_SHARE_READ: u32 = 0x00000001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x00000080;

    extern "kernel32" fn CreateFileW(
        lpFileName: [*:0]const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: ?*anyopaque,
    ) callconv(.winapi) *anyopaque;
    extern "kernel32" fn ReadFile(
        hFile: *anyopaque,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: u32,
        lpNumberOfBytesRead: *u32,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) i32;
    extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;
    extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
} else struct {};

fn loadWindowsTtfBlob(gpa: std.mem.Allocator, utf8_path: []const u8) ?*SharedFontBlob {
    if (comptime builtin.target.os.tag != .windows) return null;
    var wbuf: [320]u16 = undefined;
    const wlen = std.unicode.utf8ToUtf16Le(&wbuf, utf8_path) catch return null;
    if (wlen >= wbuf.len) return null;
    wbuf[wlen] = 0;

    const h = Win32Fs.CreateFileW(
        wbuf[0..wlen :0].ptr,
        Win32Fs.GENERIC_READ,
        Win32Fs.FILE_SHARE_READ,
        null,
        Win32Fs.OPEN_EXISTING,
        Win32Fs.FILE_ATTRIBUTE_NORMAL,
        null,
    );
    if (h == Win32Fs.INVALID_HANDLE_VALUE) return null;
    defer _ = Win32Fs.CloseHandle(h);

    var hdr: [64]u8 = undefined;
    var hdr_read: u32 = 0;
    if (Win32Fs.ReadFile(h, &hdr, hdr.len, &hdr_read, null) == 0 or hdr_read == 0) return null;
    if (!TtfFont.looksLikeTrueTypeHeader(hdr[0..hdr_read])) return null;

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    buf.appendSlice(gpa, hdr[0..hdr_read]) catch {
        buf.deinit(gpa);
        return null;
    };

    var chunk: [32768]u8 = undefined;
    while (true) {
        var n: u32 = 0;
        if (Win32Fs.ReadFile(h, &chunk, chunk.len, &n, null) == 0) {
            buf.deinit(gpa);
            return null;
        }
        if (n == 0) break;
        if (buf.items.len + n > MAX_SYS_FONT_BYTES) {
            buf.deinit(gpa);
            return null;
        }
        buf.appendSlice(gpa, chunk[0..n]) catch {
            buf.deinit(gpa);
            return null;
        };
    }

    const owned = buf.toOwnedSlice(gpa) catch {
        buf.deinit(gpa);
        return null;
    };
    return SharedFontBlob.createOwned(gpa, owned) catch {
        gpa.free(owned);
        return null;
    };
}

const kWinSansPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "C:\\Windows\\Fonts\\tahoma.ttf",
};
const kWinMonoPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\consola.ttf",
    "C:\\Windows\\Fonts\\cour.ttf",
};
const kWinSerifPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\times.ttf",
    "C:\\Windows\\Fonts\\georgia.ttf",
};
const kWinCjkPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\simhei.ttf",
    "C:\\Windows\\Fonts\\simsun.ttc",
    "C:\\Windows\\Fonts\\YuGothR.ttc",
    "C:\\Windows\\Fonts\\malgun.ttf",
};

fn loadFirstSystemFont(
    gpa: std.mem.Allocator,
    candidates: []const []const u8,
    home_rel_names: []const []const u8,
    win_candidates: []const []const u8,
) ?*SharedFontBlob {
    if (comptime use_win_sys_ttf_fallback) {
        for (win_candidates) |wp| {
            if (loadWindowsTtfBlob(gpa, wp)) |blob| return blob;
        }
        return null;
    }
    if (comptime !is_posix_fs) return null;
    for (candidates) |p| {
        if (loadPosixTtfBlob(gpa, p)) |blob| return blob;
    }
    if (comptime builtin.link_libc) {
        if (std.c.getenv("HOME")) |home_z| {
            const home = std.mem.span(home_z);
            if (home.len > 0 and home.len < 384) {
                var path_buf: [512]u8 = undefined;
                for (home_rel_names) |rel| {
                    const full = std.mem.print(&path_buf, "{s}/.local/share/fonts/{s}", .{ home, rel }) catch continue;
                    if (loadPosixTtfBlob(gpa, full)) |blob| return blob;
                }
            }
        }
    }
    return null;
}

// ---- Header-Free Windows DirectWrite (`dwrite.dll`) Bridge ------------------

pub const win_dwrite = struct {
    pub const GUID = extern struct {
        Data1: u32,
        Data2: u16,
        Data3: u16,
        Data4: [8]u8,

        pub fn eql(a: GUID, b: GUID) bool {
            return a.Data1 == b.Data1 and a.Data2 == b.Data2 and a.Data3 == b.Data3 and std.mem.eql(u8, &a.Data4, &b.Data4);
        }
    };

    pub const IID_IUnknown = GUID{ .Data1 = 0x00000000, .Data2 = 0x0000, .Data3 = 0x0000, .Data4 = .{ 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46 } };
    pub const IID_IDWriteFactory = GUID{ .Data1 = 0xb859ee5a, .Data2 = 0xd838, .Data3 = 0x4b5b, .Data4 = .{ 0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48 } };
    pub const IID_IDWriteFactory2 = GUID{ .Data1 = 0x0439fc60, .Data2 = 0xca44, .Data3 = 0x4994, .Data4 = .{ 0x8d, 0xee, 0x3a, 0x9a, 0xf7, 0xb7, 0x32, 0xec } };
    pub const IID_IDWriteFontFileLoader = GUID{ .Data1 = 0x727cad4e, .Data2 = 0xd6af, .Data3 = 0x4c9e, .Data4 = .{ 0x8a, 0x08, 0xd6, 0x95, 0xb1, 0x1c, 0xaa, 0x49 } };
    pub const IID_IDWriteFontFileStream = GUID{ .Data1 = 0x6d4865fe, .Data2 = 0x0ab8, .Data3 = 0x4d91, .Data4 = .{ 0x8f, 0x62, 0x5d, 0xd6, 0xbe, 0x34, 0xa3, 0xe0 } };

    const S_OK: i32 = 0;
    const E_NOINTERFACE: i32 = @bitCast(@as(u32, 0x80004002));
    const E_INVALIDARG: i32 = @bitCast(@as(u32, 0x80070057));
    const E_OUTOFMEMORY: i32 = @bitCast(@as(u32, 0x8007000E));
    const E_FAIL: i32 = @bitCast(@as(u32, 0x80004005));

    const DWRITE_TEXTURE_ALIASED_1x1: u32 = 0;
    const DWRITE_TEXTURE_CLEARTYPE_3x1: u32 = 1;
    const DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC: u32 = 5;
    const DWRITE_MEASURING_MODE_NATURAL: u32 = 0;
    const DWRITE_GRID_FIT_MODE_DEFAULT: u32 = 0;
    const DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE: u32 = 1;
    const DWRITE_FONT_STRETCH_NORMAL: u32 = 5;
    const DWRITE_FONT_STYLE_NORMAL: u32 = 0;
    const DWRITE_FONT_STYLE_ITALIC: u32 = 2;
    const DWRITE_FONT_SIMULATIONS_NONE: u32 = 0;

    pub const ComObj = extern struct {
        vtbl: [*]const *const anyopaque,
    };

    pub const RECT = extern struct {
        left: i32 = 0,
        top: i32 = 0,
        right: i32 = 0,
        bottom: i32 = 0,
    };

    pub const DWRITE_FONT_METRICS = extern struct {
        designUnitsPerEm: u16 = 1000,
        ascent: u16 = 800,
        descent: u16 = 200,
        lineGap: i16 = 0,
        capHeight: u16 = 0,
        xHeight: u16 = 0,
        underlinePosition: i16 = 0,
        underlineThickness: u16 = 0,
        strikethroughPosition: i16 = 0,
        strikethroughThickness: u16 = 0,
    };

    pub const DWRITE_GLYPH_METRICS = extern struct {
        leftSideBearing: i32 = 0,
        advanceWidth: u32 = 0,
        rightSideBearing: i32 = 0,
        topSideBearing: i32 = 0,
        advanceHeight: u32 = 0,
        bottomSideBearing: i32 = 0,
        verticalOriginY: i32 = 0,
    };

    pub const DWRITE_GLYPH_OFFSET = extern struct {
        advanceOffset: f32 = 0,
        ascenderOffset: f32 = 0,
    };

    pub const DWRITE_GLYPH_RUN = extern struct {
        fontFace: *ComObj,
        fontEmSize: f32,
        glyphCount: u32,
        glyphIndices: [*]const u16,
        glyphAdvances: ?[*]const f32 = null,
        glyphOffsets: ?[*]const DWRITE_GLYPH_OFFSET = null,
        isSideways: i32 = 0,
        bidiLevel: u32 = 0,
    };

    pub const DWRITE_COLOR_F = extern struct {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    };

    pub const DWRITE_COLOR_GLYPH_RUN = extern struct {
        glyphRun: DWRITE_GLYPH_RUN,
        glyphRunDescription: ?*anyopaque,
        baselineOriginX: f32,
        baselineOriginY: f32,
        runColor: DWRITE_COLOR_F,
        paletteIndex: u16,
    };

    pub fn comAddRef(raw: ?*anyopaque) void {
        const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
        const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[1]));
        _ = fn_ptr(obj);
    }

    pub fn comRelease(raw: ?*anyopaque) void {
        const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
        const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[2]));
        _ = fn_ptr(obj);
    }

    pub const DwMemBlob = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        bytes: []u8,

        pub fn create(gpa: std.mem.Allocator, font_bytes: []const u8) !*DwMemBlob {
            const copy = try gpa.dupe(u8, font_bytes);
            errdefer gpa.free(copy);
            const node = try gpa.create(DwMemBlob);
            node.* = .{ .gpa = gpa, .bytes = copy };
            return node;
        }

        pub fn retain(self: *DwMemBlob) *DwMemBlob {
            _ = self.refs.fetchAdd(1, .monotonic);
            return self;
        }

        pub fn release(self: *DwMemBlob) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                const gpa = self.gpa;
                gpa.free(self.bytes);
                gpa.destroy(self);
            }
        }
    };

    pub const DwMemStream = extern struct {
        vtbl: [*]const *const anyopaque = &stream_vtbl,
        refs: u32 = 1,
        blob: *DwMemBlob,

        const stream_vtbl = [_]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
            @ptrCast(&readFileFragment),
            @ptrCast(&releaseFileFragment),
            @ptrCast(&getFileSize),
            @ptrCast(&getLastWriteTime),
        };

        fn queryInterface(self: *DwMemStream, riid: *const GUID, ppv: *?*anyopaque) callconv(win_cc) i32 {
            if (riid.eql(IID_IUnknown) or riid.eql(IID_IDWriteFontFileStream)) {
                _ = addRef(self);
                ppv.* = self;
                return S_OK;
            }
            ppv.* = null;
            return E_NOINTERFACE;
        }

        fn addRef(self: *DwMemStream) callconv(win_cc) u32 {
            return @atomicRmw(u32, &self.refs, .Add, 1, .monotonic) + 1;
        }

        fn release(self: *DwMemStream) callconv(win_cc) u32 {
            const prev = @atomicRmw(u32, &self.refs, .Sub, 1, .acq_rel);
            if (prev == 1) {
                const b = self.blob;
                const gpa = b.gpa;
                gpa.destroy(self);
                b.release();
                return 0;
            }
            return prev - 1;
        }

        fn readFileFragment(
            self: *DwMemStream,
            fragment_start: *?*const anyopaque,
            offset: u64,
            fragment_size: u64,
            fragment_ctx: *?*anyopaque,
        ) callconv(win_cc) i32 {
            fragment_ctx.* = null;
            const total: u64 = self.blob.bytes.len;
            if (offset > total or fragment_size > total - offset) {
                fragment_start.* = null;
                return E_FAIL;
            }
            const off_usize: usize = @intCast(offset);
            fragment_start.* = if (fragment_size == 0) self.blob.bytes.ptr else self.blob.bytes[off_usize..].ptr;
            return S_OK;
        }

        fn releaseFileFragment(_: *DwMemStream, _: ?*anyopaque) callconv(win_cc) void {}

        fn getFileSize(self: *DwMemStream, out_size: *u64) callconv(win_cc) i32 {
            out_size.* = self.blob.bytes.len;
            return S_OK;
        }

        fn getLastWriteTime(_: *DwMemStream, out_time: *u64) callconv(win_cc) i32 {
            out_time.* = 0;
            return S_OK;
        }
    };

    // Key contract: `key` encodes a live `*DwMemBlob` address; `createMemoryFontFace` holds a ref
    // during `CreateFontFace`, and each spawned `DwMemStream` retains its own ref until `Release`.
    pub const DwMemLoader = extern struct {
        vtbl: [*]const *const anyopaque = &loader_vtbl,

        const loader_vtbl = [_]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
            @ptrCast(&createStreamFromKey),
        };

        fn queryInterface(self: *DwMemLoader, riid: *const GUID, ppv: *?*anyopaque) callconv(win_cc) i32 {
            if (riid.eql(IID_IUnknown) or riid.eql(IID_IDWriteFontFileLoader)) {
                ppv.* = self;
                return S_OK;
            }
            ppv.* = null;
            return E_NOINTERFACE;
        }

        fn addRef(_: *DwMemLoader) callconv(win_cc) u32 {
            return 2;
        }

        fn release(_: *DwMemLoader) callconv(win_cc) u32 {
            return 1;
        }

        pub fn createStreamFromKey(
            _: *DwMemLoader,
            key: ?*const anyopaque,
            key_size: u32,
            out_stream: *?*anyopaque,
        ) callconv(win_cc) i32 {
            out_stream.* = null;
            if (key == null or key_size != @sizeOf(usize)) return E_INVALIDARG;
            const addr = @as(*align(1) const usize, @ptrCast(key.?)).*;
            if (addr == 0) return E_INVALIDARG;
            const blob: *DwMemBlob = @ptrFromInt(addr);
            const st = blob.gpa.create(DwMemStream) catch return E_OUTOFMEMORY;
            st.* = .{ .blob = blob.retain() };
            out_stream.* = st;
            return S_OK;
        }
    };

    var g_mem_loader: DwMemLoader = .{};
    var g_state: std.atomic.Value(u8) = .init(0);
    var g_factory: ?*ComObj = null;
    var g_factory2: ?*ComObj = null;
    var g_sys_coll: ?*ComObj = null;
    var g_loader_registered: bool = false;

    const DWriteCreateFactoryFn = *const fn (u32, *const GUID, *?*ComObj) callconv(win_cc) i32;

    fn ensureReady() bool {
        if (comptime !is_win_dwrite) return false;
        while (true) {
            switch (g_state.load(.acquire)) {
                2 => return true,
                3 => return false,
                0 => {
                    if (g_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                        const dll_name = std.unicode.utf8ToUtf16LeStringLiteral("dwrite.dll");
                        if (Win32Fs.LoadLibraryW(dll_name)) |hmod| {
                            if (Win32Fs.GetProcAddress(hmod, "DWriteCreateFactory")) |proc| {
                                const create_fn: DWriteCreateFactoryFn = @ptrCast(@alignCast(proc));
                                var fac: ?*ComObj = null;
                                if (create_fn(0, &IID_IDWriteFactory, &fac) >= 0 and fac != null) {
                                    g_factory = fac;
                                    const qi: *const fn (*ComObj, *const GUID, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[0]));
                                    var fac2: ?*ComObj = null;
                                    if (qi(fac.?, &IID_IDWriteFactory2, &fac2) >= 0) g_factory2 = fac2;

                                    const get_sys: *const fn (*ComObj, *?*ComObj, i32) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[3]));
                                    var coll: ?*ComObj = null;
                                    if (get_sys(fac.?, &coll, 0) >= 0) g_sys_coll = coll;

                                    const reg_loader: *const fn (*ComObj, *DwMemLoader) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[13]));
                                    g_loader_registered = reg_loader(fac.?, &g_mem_loader) >= 0;

                                    g_state.store(2, .release);
                                    return true;
                                }
                            }
                        }
                        g_state.store(3, .release);
                        return false;
                    }
                },
                else => std.atomic.spinLoopHint(),
            }
        }
    }

    pub fn createMemoryFontFace(blob: *DwMemBlob) ?*anyopaque {
        if (!ensureReady() or !g_loader_registered) return null;
        const fac = g_factory orelse return null;

        const key_addr: usize = @intFromPtr(blob);
        const create_ref: *const fn (*ComObj, *const anyopaque, u32, *DwMemLoader, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[8]));
        var font_file: ?*ComObj = null;
        if (create_ref(fac, &key_addr, @sizeOf(usize), &g_mem_loader, &font_file) < 0 or font_file == null) return null;
        defer comRelease(font_file);

        const analyze: *const fn (*ComObj, *i32, *u32, *u32, *u32) callconv(win_cc) i32 = @ptrCast(@alignCast(font_file.?.vtbl[5]));
        var supported: i32 = 0;
        var file_type: u32 = 0;
        var face_type: u32 = 0;
        var num_faces: u32 = 0;
        if (analyze(font_file.?, &supported, &file_type, &face_type, &num_faces) < 0 or supported == 0 or num_faces == 0) return null;

        const create_face: *const fn (*ComObj, u32, u32, *const *ComObj, u32, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[9]));
        const ff_ptr = font_file.?;
        var face: ?*ComObj = null;
        if (create_face(fac, face_type, 1, &ff_ptr, 0, DWRITE_FONT_SIMULATIONS_NONE, &face) < 0 or face == null) return null;
        return @ptrCast(face.?);
    }

    fn mapCssFamily(family: []const u8) []const u8 {
        if (family.len == 0 or std.ascii.eqlIgnoreCase(family, "sans-serif") or std.ascii.eqlIgnoreCase(family, "system-ui") or std.ascii.eqlIgnoreCase(family, "ui-sans-serif")) {
            return "Segoe UI";
        }
        if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace")) {
            return "Consolas";
        }
        if (std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif")) {
            return "Times New Roman";
        }
        return family;
    }

    fn findSystemFont(family_utf8: []const u8, weight: u32, italic: bool) ?*ComObj {
        const coll = g_sys_coll orelse return null;
        var wname: [128]u16 = undefined;
        const wlen = std.unicode.utf8ToUtf16Le(&wname, family_utf8) catch return null;
        if (wlen >= wname.len) return null;
        wname[wlen] = 0;

        const find_fn: *const fn (*ComObj, [*:0]const u16, *u32, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(coll.vtbl[5]));
        var idx: u32 = 0;
        var exists: i32 = 0;
        if (find_fn(coll, wname[0..wlen :0].ptr, &idx, &exists) < 0 or exists == 0) return null;

        const get_fam: *const fn (*ComObj, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(coll.vtbl[4]));
        var fam: ?*ComObj = null;
        if (get_fam(coll, idx, &fam) < 0 or fam == null) return null;
        defer comRelease(fam);

        const get_match: *const fn (*ComObj, u32, u32, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fam.?.vtbl[7]));
        var font: ?*ComObj = null;
        const dw_style: u32 = if (italic) DWRITE_FONT_STYLE_ITALIC else DWRITE_FONT_STYLE_NORMAL;
        if (get_match(fam.?, weight, DWRITE_FONT_STRETCH_NORMAL, dw_style, &font) < 0 or font == null) return null;
        return font;
    }

    fn fontCreateFace(font: *ComObj) ?*ComObj {
        const fn_ptr: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(font.vtbl[13]));
        var face: ?*ComObj = null;
        if (fn_ptr(font, &face) < 0) return null;
        return face;
    }

    fn fontHasChar(font: *ComObj, cp: u32) bool {
        const fn_ptr: *const fn (*ComObj, u32, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(font.vtbl[12]));
        var exists: i32 = 0;
        return fn_ptr(font, cp, &exists) >= 0 and exists != 0;
    }

    fn faceGetMetrics(face: *ComObj) DWRITE_FONT_METRICS {
        const fn_ptr: *const fn (*ComObj, *DWRITE_FONT_METRICS) callconv(win_cc) void = @ptrCast(@alignCast(face.vtbl[8]));
        var fm: DWRITE_FONT_METRICS = .{};
        fn_ptr(face, &fm);
        return fm;
    }

    fn faceGlyphIndex(face: *ComObj, cp: u32) u16 {
        const fn_ptr: *const fn (*ComObj, *const u32, u32, *u16) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[11]));
        var gid: u16 = 0;
        if (fn_ptr(face, &cp, 1, &gid) < 0) return 0;
        return gid;
    }

    fn faceGlyphAdvance(face: *ComObj, gid: u16, em_size: f32, upm: u16) f32 {
        const fn_ptr: *const fn (*ComObj, *const u16, u32, *DWRITE_GLYPH_METRICS, i32) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[10]));
        var gm: DWRITE_GLYPH_METRICS = .{};
        if (fn_ptr(face, &gid, 1, &gm, 0) < 0) return em_size * 0.55;
        return @as(f32, @floatFromInt(gm.advanceWidth)) * em_size / @max(@as(f32, @floatFromInt(upm)), 1.0);
    }

    fn hashFacePtr(ptr: *anyopaque) u64 {
        var x: u64 = @intFromPtr(ptr);
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return (x ^ (x >> 31)) | 1;
    }

    pub fn shapeSegment(
        gpa: std.mem.Allocator,
        mem_entry: ?*const MemoryFontEntry,
        st: canvas.TextStyle,
        safe_size: f32,
        line_mult: f32,
        full_text: []const u8,
        seg_start: u32,
        seg_end: u32,
        dw_faces: *std.ArrayListUnmanaged(*anyopaque),
        dw_blobs: *std.ArrayListUnmanaged(*DwMemBlob),
        atoms: *std.ArrayListUnmanaged(ShapedAtom),
    ) !bool {
        if (!ensureReady()) return false;
        const weight: u32 = @backingInt(st.weight);
        const italic = st.style == .italic;

        var primary_face: ?*ComObj = null;
        var primary_from_mem = false;
        if (mem_entry) |me| {
            if (me.dw_face) |df| {
                comAddRef(df);
                primary_face = @ptrCast(@alignCast(df));
                primary_from_mem = true;
            }
        }
        if (primary_face == null) {
            const mapped = mapCssFamily(st.family);
            const sys_font = findSystemFont(mapped, weight, italic) orelse
                findSystemFont("Segoe UI", weight, italic) orelse
                findSystemFont("Arial", weight, italic) orelse return false;
            defer comRelease(sys_font);
            primary_face = fontCreateFace(sys_font) orelse return false;
        }
        defer comRelease(primary_face);

        const p_fm = faceGetMetrics(primary_face.?);
        const p_upm = @max(@as(f32, @floatFromInt(p_fm.designUnitsPerEm)), 1.0);
        const asc = @max(1.0, @as(f32, @floatFromInt(p_fm.ascent)) * safe_size / p_upm);
        const desc = @max(0.0, @as(f32, @floatFromInt(p_fm.descent)) * safe_size / p_upm);
        const lead = @max(0.0, @as(f32, @floatFromInt(p_fm.lineGap)) * safe_size / p_upm);
        const lh = @ceil(@max(@max(safe_size, asc + desc + lead), safe_size * line_mult));

        const fallback_families = [_][]const u8{
            "Segoe UI Emoji",
            "Microsoft YaHei",
            "Yu Gothic UI",
            "Malgun Gothic",
            "Segoe UI Symbol",
            "SimSun",
            "Segoe UI",
        };

        const slice = full_text[seg_start..seg_end];
        var i: usize = 0;
        var prev_was_space = false;
        var first_cp = true;

        while (i < slice.len) {
            const seq = std.unicode.utf8ByteSequenceLength(slice[i]) catch 1;
            const next_i = @min(i + seq, slice.len);
            const cp = std.unicode.utf8Decode(slice[i..next_i]) catch 0xFFFD;
            const is_sp = (cp == ' ' or cp == '\t');
            const can_brk = (!first_cp) and (prev_was_space or isCjkBreakable(cp));
            prev_was_space = is_sp;
            first_cp = false;

            var chosen_face: *ComObj = primary_face.?;
            var chosen_owned = false;
            var used_mem = primary_from_mem;
            var chosen_upm = p_fm.designUnitsPerEm;
            var gid = faceGlyphIndex(chosen_face, cp);

            if (gid == 0 and !is_sp) {
                for (fallback_families) |fb_name| {
                    if (findSystemFont(fb_name, weight, italic)) |fb_font| {
                        defer comRelease(fb_font);
                        if (fontHasChar(fb_font, cp)) {
                            if (fontCreateFace(fb_font)) |fb_face| {
                                const fb_gid = faceGlyphIndex(fb_face, cp);
                                if (fb_gid != 0) {
                                    chosen_face = fb_face;
                                    chosen_owned = true;
                                    used_mem = false;
                                    chosen_upm = faceGetMetrics(fb_face).designUnitsPerEm;
                                    gid = fb_gid;
                                    break;
                                }
                                comRelease(fb_face);
                            }
                        }
                    }
                }
            }
            errdefer if (chosen_owned) comRelease(chosen_face);

            if (!chosen_owned) comAddRef(chosen_face);
            try retainUniqueDwFace(dw_faces, gpa, @ptrCast(chosen_face));
            if (used_mem) {
                if (mem_entry) |me| {
                    if (me.dw_blob) |db| try retainUniqueDwBlob(dw_blobs, gpa, db);
                }
            }

            const base_adv = if (gid != 0 or is_sp)
                faceGlyphAdvance(chosen_face, gid, safe_size, chosen_upm)
            else
                safe_size * (if (isCjkBreakable(cp)) @as(f32, 1.0) else @as(f32, 0.55));
            const adv = if (cp == '\t') base_adv * 4.0 else base_adv;

            try atoms.append(gpa, .{
                .source = if (gid != 0)
                    .{ .dw_face = .{ .ptr = @ptrCast(chosen_face), .font_hash = hashFacePtr(@ptrCast(chosen_face)) } }
                else if (is_sp)
                    .{ .fallback_cp = ' ' }
                else
                    .{ .fallback_cp = cp },
                .glyph_id = gid,
                .is_color = cp >= 0x1F000,
                .utf8_start = seg_start + @as(u32, @intCast(i)),
                .utf8_end = seg_start + @as(u32, @intCast(next_i)),
                .advance = @max(0.0, adv),
                .y_offset = 0,
                .ascent = asc,
                .descent = desc,
                .line_height = lh,
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = false,
                .is_space = is_sp,
                .can_break_before = can_brk,
            });
            i = next_i;
        }
        return true;
    }

    pub const DwRasterBitmap = struct {
        rgba: []u8,
        bearing_x: i32,
        bearing_y: i32,
        width: u32,
        height: u32,
        is_color: bool,
    };

    const AlphaLayer = struct {
        alpha: []u8,
        bounds: RECT,
        color: DWRITE_COLOR_F,
        use_fg: bool,
    };

    fn analyzeRunAlpha(gpa: std.mem.Allocator, run: *const DWRITE_GLYPH_RUN, ox: f32, oy: f32) !?struct {
        alpha: []u8,
        bounds: RECT,
    } {
        if (g_factory2) |fac2| {
            const create_a2: *const fn (*ComObj, *const DWRITE_GLYPH_RUN, ?*const anyopaque, u32, u32, u32, u32, f32, f32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac2.vtbl[30]));
            var analysis: ?*ComObj = null;
            if (create_a2(
                fac2,
                run,
                null,
                DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
                DWRITE_MEASURING_MODE_NATURAL,
                DWRITE_GRID_FIT_MODE_DEFAULT,
                DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                ox,
                oy,
                &analysis,
            ) >= 0 and analysis != null) {
                defer comRelease(analysis);
                const get_b: *const fn (*ComObj, u32, *RECT) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[3]));
                var b: RECT = .{};
                if (get_b(analysis.?, DWRITE_TEXTURE_ALIASED_1x1, &b) >= 0 and b.right > b.left and b.bottom > b.top) {
                    const w: usize = @intCast(b.right - b.left);
                    const h: usize = @intCast(b.bottom - b.top);
                    if (w <= 1020 and h <= 1020) {
                        const buf = try gpa.alloc(u8, w * h);
                        errdefer gpa.free(buf);
                        const create_tex: *const fn (*ComObj, u32, *const RECT, [*]u8, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[4]));
                        if (create_tex(analysis.?, DWRITE_TEXTURE_ALIASED_1x1, &b, buf.ptr, @intCast(buf.len)) >= 0) {
                            return .{ .alpha = buf, .bounds = b };
                        }
                        gpa.free(buf);
                    }
                }
                return null;
            }
        }

        const fac = g_factory orelse return null;
        const create_a1: *const fn (*ComObj, *const DWRITE_GLYPH_RUN, f32, ?*const anyopaque, u32, u32, f32, f32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[23]));
        var analysis: ?*ComObj = null;
        if (create_a1(
            fac,
            run,
            1.0,
            null,
            DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
            DWRITE_MEASURING_MODE_NATURAL,
            ox,
            oy,
            &analysis,
        ) < 0 or analysis == null) return null;
        defer comRelease(analysis);

        const get_b: *const fn (*ComObj, u32, *RECT) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[3]));
        var b: RECT = .{};
        if (get_b(analysis.?, DWRITE_TEXTURE_CLEARTYPE_3x1, &b) < 0 or b.right <= b.left or b.bottom <= b.top) return null;
        const w: usize = @intCast(b.right - b.left);
        const h: usize = @intCast(b.bottom - b.top);
        if (w > 1020 or h > 1020) return null;

        const rgb = try gpa.alloc(u8, w * h * 3);
        defer gpa.free(rgb);
        const create_tex: *const fn (*ComObj, u32, *const RECT, [*]u8, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[4]));
        if (create_tex(analysis.?, DWRITE_TEXTURE_CLEARTYPE_3x1, &b, rgb.ptr, @intCast(rgb.len)) < 0) return null;

        const alpha = try gpa.alloc(u8, w * h);
        for (0..w * h) |px| {
            const sum = @as(u32, rgb[px * 3 + 0]) + @as(u32, rgb[px * 3 + 1]) + @as(u32, rgb[px * 3 + 2]);
            alpha[px] = @intCast((sum + 1) / 3);
        }
        return .{ .alpha = alpha, .bounds = b };
    }

    pub fn rasterizeGlyph(
        gpa: std.mem.Allocator,
        raw_face: *anyopaque,
        glyph_id: u16,
        em_size: f32,
        raster_scale: f32,
    ) !?DwRasterBitmap {
        if (!ensureReady()) return null;
        if (glyph_id == 0 or !std.math.isFinite(em_size) or !std.math.isFinite(raster_scale)) return null;
        const px_em = em_size * raster_scale;
        if (px_em <= 0.5 or px_em > 1020.0) return null;

        const face: *ComObj = @ptrCast(@alignCast(raw_face));
        const gid_arr = [1]u16{glyph_id};
        const adv_arr = [1]f32{0.0};
        const off_arr = [1]DWRITE_GLYPH_OFFSET{.{}};
        const base_run = DWRITE_GLYPH_RUN{
            .fontFace = face,
            .fontEmSize = px_em,
            .glyphCount = 1,
            .glyphIndices = &gid_arr,
            .glyphAdvances = &adv_arr,
            .glyphOffsets = &off_arr,
        };

        // Try COLR/CPAL multi-layer color glyph translation first (Windows 8.1 / 10 / 11 Emoji).
        if (g_factory2) |fac2| {
            const translate_fn: *const fn (
                *ComObj,
                f32,
                f32,
                *const DWRITE_GLYPH_RUN,
                ?*const anyopaque,
                u32,
                ?*const anyopaque,
                u32,
                *?*ComObj,
            ) callconv(win_cc) i32 = @ptrCast(@alignCast(fac2.vtbl[28]));
            var enumerator: ?*ComObj = null;
            if (translate_fn(fac2, 0.0, 0.0, &base_run, null, DWRITE_MEASURING_MODE_NATURAL, null, 0, &enumerator) >= 0 and enumerator != null) {
                defer comRelease(enumerator);
                const move_next: *const fn (*ComObj, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(enumerator.?.vtbl[3]));
                const get_cur: *const fn (*ComObj, *?*const DWRITE_COLOR_GLYPH_RUN) callconv(win_cc) i32 = @ptrCast(@alignCast(enumerator.?.vtbl[4]));

                var layers: std.ArrayListUnmanaged(AlphaLayer) = .empty;
                defer {
                    for (layers.items) |ly| gpa.free(ly.alpha);
                    layers.deinit(gpa);
                }

                var min_l: i32 = std.math.maxInt(i32);
                var min_t: i32 = std.math.maxInt(i32);
                var max_r: i32 = std.math.minInt(i32);
                var max_b: i32 = std.math.minInt(i32);

                while (true) {
                    var has_run: i32 = 0;
                    if (move_next(enumerator.?, &has_run) < 0 or has_run == 0) break;
                    var crun: ?*const DWRITE_COLOR_GLYPH_RUN = null;
                    if (get_cur(enumerator.?, &crun) < 0 or crun == null) break;
                    var sub_run = crun.?.glyphRun;
                    sub_run.fontEmSize = crun.?.glyphRun.fontEmSize;
                    if (try analyzeRunAlpha(gpa, &sub_run, crun.?.baselineOriginX, crun.?.baselineOriginY)) |res| {
                        min_l = @min(min_l, res.bounds.left);
                        min_t = @min(min_t, res.bounds.top);
                        max_r = @max(max_r, res.bounds.right);
                        max_b = @max(max_b, res.bounds.bottom);
                        layers.append(gpa, .{
                            .alpha = res.alpha,
                            .bounds = res.bounds,
                            .color = crun.?.runColor,
                            .use_fg = crun.?.paletteIndex == 0xFFFF,
                        }) catch {
                            gpa.free(res.alpha);
                            return error.OutOfMemory;
                        };
                    }
                }

                if (layers.items.len > 0 and max_r > min_l and max_b > min_t) {
                    const uw: u32 = @intCast(max_r - min_l);
                    const uh: u32 = @intCast(max_b - min_t);
                    if (uw <= 1020 and uh <= 1020) {
                        const out = try gpa.alloc(u8, @as(usize, uw) * @as(usize, uh) * 4);
                        @memset(out, 0);
                        for (layers.items) |ly| {
                            const lw: usize = @intCast(ly.bounds.right - ly.bounds.left);
                            const lh: usize = @intCast(ly.bounds.bottom - ly.bounds.top);
                            const cr: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.r, 0.0, 1.0);
                            const cg: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.g, 0.0, 1.0);
                            const cb: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.b, 0.0, 1.0);
                            const ca: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.a, 0.0, 1.0);

                            for (0..lh) |ry| {
                                const dy: usize = @intCast(ly.bounds.top - min_t + @as(i32, @intCast(ry)));
                                for (0..lw) |rx| {
                                    const cov = @as(f32, @floatFromInt(ly.alpha[ry * lw + rx])) / 255.0;
                                    const sa = ca * cov;
                                    if (sa <= 0.001) continue;
                                    const dx: usize = @intCast(ly.bounds.left - min_l + @as(i32, @intCast(rx)));
                                    const off = (dy * @as(usize, uw) + dx) * 4;
                                    const dr = @as(f32, @floatFromInt(out[off + 0])) / 255.0;
                                    const dg = @as(f32, @floatFromInt(out[off + 1])) / 255.0;
                                    const db = @as(f32, @floatFromInt(out[off + 2])) / 255.0;
                                    const da = @as(f32, @floatFromInt(out[off + 3])) / 255.0;
                                    const inv = 1.0 - sa;
                                    out[off + 0] = @intFromFloat(@round(std.math.clamp(cr * sa + dr * inv, 0.0, 1.0) * 255.0));
                                    out[off + 1] = @intFromFloat(@round(std.math.clamp(cg * sa + dg * inv, 0.0, 1.0) * 255.0));
                                    out[off + 2] = @intFromFloat(@round(std.math.clamp(cb * sa + db * inv, 0.0, 1.0) * 255.0));
                                    out[off + 3] = @intFromFloat(@round(std.math.clamp(sa + da * inv, 0.0, 1.0) * 255.0));
                                }
                            }
                        }
                        return .{
                            .rgba = out,
                            .bearing_x = min_l,
                            .bearing_y = min_t,
                            .width = uw,
                            .height = uh,
                            .is_color = true,
                        };
                    }
                }
            }
        }

        const single = (try analyzeRunAlpha(gpa, &base_run, 0.0, 0.0)) orelse return null;
        defer gpa.free(single.alpha);
        const w: u32 = @intCast(single.bounds.right - single.bounds.left);
        const h: u32 = @intCast(single.bounds.bottom - single.bounds.top);
        const out = try gpa.alloc(u8, @as(usize, w) * @as(usize, h) * 4);
        for (single.alpha, 0..) |a, idx| {
            out[idx * 4 + 0] = a;
            out[idx * 4 + 1] = a;
            out[idx * 4 + 2] = a;
            out[idx * 4 + 3] = a;
        }
        return .{
            .rgba = out,
            .bearing_x = single.bounds.left,
            .bearing_y = single.bounds.top,
            .width = w,
            .height = h,
            .is_color = false,
        };
    }
};

const kLinuxAndroidSansPaths = [_][]const u8{
    "/system/fonts/Roboto-Regular.ttf",
    "/system/fonts/NotoSans-Regular.ttf",
    "/system/fonts/DroidSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/gnu-free/FreeSans.ttf",
};

const kLinuxHomeSansNames = [_][]const u8{
    "Inter-Regular.ttf",
    "NotoSans-Regular.ttf",
    "Roboto-Regular.ttf",
    "DejaVuSans.ttf",
};

const kLinuxAndroidMonoPaths = [_][]const u8{
    "/system/fonts/DroidSansMono.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
};

const kLinuxHomeMonoNames = [_][]const u8{
    "JetBrainsMono-Regular.ttf",
    "NotoSansMono-Regular.ttf",
    "DejaVuSansMono.ttf",
};

const kLinuxAndroidSerifPaths = [_][]const u8{
    "/system/fonts/NotoSerif-Regular.ttf",
    "/system/fonts/DroidSerif-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
};

const kLinuxAndroidCjkPaths = [_][]const u8{
    "/system/fonts/DroidSansFallback.ttf",
    "/system/fonts/NotoSansSC-Regular.ttf",
    "/system/fonts/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
};

const kLinuxHomeCjkNames = [_][]const u8{
    "NotoSansSC-Regular.ttf",
    "DroidSansFallbackFull.ttf",
    "wqy-microhei.ttc",
    "wqy-zenhei.ttc",
};

pub const MemoryFontEntry = struct {
    alias: []u8,
    shared_ttf: ?*SharedFontBlob = null,
    cg_owned_bytes: ?[]u8 = null,
    apple_cgfont: ?*anyopaque = null,
    dw_blob: ?*win_dwrite.DwMemBlob = null,
    dw_face: ?*anyopaque = null,
};

pub const TypoContext = struct {
    const SysFontSlot = struct {
        state: std.atomic.Value(usize) = .init(0),

        fn resolve(
            self: *SysFontSlot,
            gpa: std.mem.Allocator,
            paths: []const []const u8,
            home_names: []const []const u8,
            win_paths: []const []const u8,
        ) ?*SharedFontBlob {
            const cur = self.state.load(.acquire);
            if (cur == 1) return null;
            if (cur != 0) return @ptrFromInt(cur);

            const loaded: ?*SharedFontBlob = if (comptime (use_linux_android_sys_fonts or use_win_sys_ttf_fallback))
                loadFirstSystemFont(gpa, paths, home_names, win_paths)
            else
                null;
            const next: usize = if (loaded) |b| @intFromPtr(b) else 1;
            if (self.state.cmpxchgStrong(0, next, .acq_rel, .acquire)) |winner| {
                if (loaded) |b| b.release();
                return if (winner == 1) null else @ptrFromInt(winner);
            }
            return loaded;
        }

        fn deinit(self: *SysFontSlot) void {
            const v = self.state.load(.acquire);
            if (v > 1) @as(*SharedFontBlob, @ptrFromInt(v)).release();
        }
    };

    gpa: std.mem.Allocator,
    fonts: std.ArrayListUnmanaged(MemoryFontEntry) = .empty,
    sys_sans: SysFontSlot = .{},
    sys_mono: SysFontSlot = .{},
    sys_serif: SysFontSlot = .{},
    sys_cjk: SysFontSlot = .{},

    pub fn create(gpa: std.mem.Allocator) ?*TypoContext {
        const ctx = gpa.create(TypoContext) catch return null;
        ctx.* = .{ .gpa = gpa };
        return ctx;
    }

    pub fn destroy(self: *TypoContext) void {
        const gpa = self.gpa;
        for (self.fonts.items) |entry| {
            if (comptime is_apple_ct) {
                if (entry.apple_cgfont) |cg| zrCtReleaseRef(cg);
            }
            if (comptime is_win_dwrite) {
                if (entry.dw_face) |df| win_dwrite.comRelease(df);
                if (entry.dw_blob) |db| db.release();
            }
            if (entry.shared_ttf) |st| st.release();
            if (entry.cg_owned_bytes) |cb| gpa.free(cb);
            gpa.free(entry.alias);
        }
        self.fonts.deinit(gpa);
        self.sys_sans.deinit();
        self.sys_mono.deinit();
        self.sys_serif.deinit();
        self.sys_cjk.deinit();
        gpa.destroy(self);
    }

    pub fn registerFont(self: *TypoContext, font_bytes: []const u8, family_alias: []const u8) !void {
        const owned_bytes = try self.gpa.dupe(u8, font_bytes);
        var bytes_moved_to_shared = false;
        errdefer if (!bytes_moved_to_shared) self.gpa.free(owned_bytes);

        var shared_ttf: ?*SharedFontBlob = null;
        if (SharedFontBlob.createOwned(self.gpa, owned_bytes)) |sb| {
            shared_ttf = sb;
            bytes_moved_to_shared = true;
        } else |_| {}
        errdefer if (shared_ttf) |sb| sb.release();

        var cg_font: ?*anyopaque = null;
        if (comptime is_apple_ct) {
            const src_slice = if (shared_ttf) |sb| sb.bytes else owned_bytes;
            cg_font = zrCtRegisterFontBytes(src_slice.ptr, src_slice.len);
        }
        errdefer if (comptime is_apple_ct) if (cg_font) |cg| zrCtReleaseRef(cg);

        var dw_blob: ?*win_dwrite.DwMemBlob = null;
        var dw_face: ?*anyopaque = null;
        if (comptime is_win_dwrite) {
            if (win_dwrite.DwMemBlob.create(self.gpa, font_bytes)) |db| {
                if (win_dwrite.createMemoryFontFace(db)) |df| {
                    dw_blob = db;
                    dw_face = df;
                } else {
                    db.release();
                }
            } else |_| {}
        }
        errdefer if (comptime is_win_dwrite) {
            if (dw_face) |df| win_dwrite.comRelease(df);
            if (dw_blob) |db| db.release();
        };

        if (shared_ttf == null and cg_font == null and dw_face == null) {
            return error.InvalidFontData;
        }

        const owned_alias = try self.gpa.dupe(u8, family_alias);
        errdefer self.gpa.free(owned_alias);

        if (!bytes_moved_to_shared and cg_font == null) {
            self.gpa.free(owned_bytes);
            bytes_moved_to_shared = true;
        }

        try self.fonts.append(self.gpa, .{
            .alias = owned_alias,
            .shared_ttf = shared_ttf,
            .cg_owned_bytes = if (bytes_moved_to_shared) null else owned_bytes,
            .apple_cgfont = cg_font,
            .dw_blob = dw_blob,
            .dw_face = dw_face,
        });
    }

    pub fn findAlias(self: *const TypoContext, family: []const u8) ?*const MemoryFontEntry {
        var i = self.fonts.items.len;
        while (i > 0) {
            i -= 1;
            if (std.ascii.eqlIgnoreCase(self.fonts.items[i].alias, family)) {
                return &self.fonts.items[i];
            }
        }
        return null;
    }

    fn resolvePrimarySystemFont(self: *TypoContext, family: []const u8) ?*SharedFontBlob {
        if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace")) {
            if (self.sys_mono.resolve(self.gpa, &kLinuxAndroidMonoPaths, &kLinuxHomeMonoNames, &kWinMonoPaths)) |m| return m;
        } else if (std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif")) {
            if (self.sys_serif.resolve(self.gpa, &kLinuxAndroidSerifPaths, &.{}, &kWinSerifPaths)) |s| return s;
        }
        return self.sys_sans.resolve(self.gpa, &kLinuxAndroidSansPaths, &kLinuxHomeSansNames, &kWinSansPaths);
    }

    fn resolveCjkSystemFont(self: *TypoContext) ?*SharedFontBlob {
        return self.sys_cjk.resolve(self.gpa, &kLinuxAndroidCjkPaths, &kLinuxHomeCjkNames, &kWinCjkPaths);
    }
};

pub const GlyphSource = union(enum) {
    ct_font: struct {
        ptr: *anyopaque,
        font_hash: u64,
    },
    dw_face: struct {
        ptr: *anyopaque,
        font_hash: u64,
    },
    ttf: struct {
        bytes: []const u8,
        font: TtfFont,
        oblique: f32,
    },
    fallback_cp: u21,
};

pub const PositionedGlyph = struct {
    source: GlyphSource,
    glyph_id: u16,
    is_color: bool,
    line_idx: u32,
    utf8_start: u32,
    utf8_end: u32,
    x: f32,
    baseline_y: f32,
    advance: f32,
    font_size: f32,
    color: geom.Color,
};

pub const NativeParagraph = struct {
    gpa: std.mem.Allocator,
    glyphs: []PositionedGlyph,
    line_lefts: []f32,
    retained_ct_fonts: []*anyopaque,
    retained_dw_faces: []*anyopaque,
    retained_dw_blobs: []*win_dwrite.DwMemBlob,
    retained_shared_ttfs: []*SharedFontBlob,

    pub fn destroy(self: *NativeParagraph) void {
        const gpa = self.gpa;
        if (comptime is_apple_ct) {
            for (self.retained_ct_fonts) |f| zrCtReleaseRef(f);
        }
        if (comptime is_win_dwrite) {
            for (self.retained_dw_faces) |f| win_dwrite.comRelease(f);
        }
        for (self.retained_dw_blobs) |db| db.release();
        for (self.retained_shared_ttfs) |sb| sb.release();
        if (self.retained_shared_ttfs.len > 0) gpa.free(self.retained_shared_ttfs);
        if (self.retained_dw_blobs.len > 0) gpa.free(self.retained_dw_blobs);
        if (self.retained_dw_faces.len > 0) gpa.free(self.retained_dw_faces);
        if (self.retained_ct_fonts.len > 0) gpa.free(self.retained_ct_fonts);
        if (self.line_lefts.len > 0) gpa.free(self.line_lefts);
        if (self.glyphs.len > 0) gpa.free(self.glyphs);
        gpa.destroy(self);
    }
};

const StyledToken = struct {
    utf8_start: u32,
    utf8_end: u32,
    is_newline: bool,
    is_whitespace: bool,
    style: canvas.TextStyle,
};

fn isCjkBreakable(cp: u21) bool {
    return (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF);
}

fn retainUniqueCtFont(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) {
            if (comptime is_apple_ct) zrCtReleaseRef(ptr);
            return;
        }
    }
    errdefer if (comptime is_apple_ct) zrCtReleaseRef(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwFace(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) {
            if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
            return;
        }
    }
    errdefer if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwBlob(list: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob), gpa: std.mem.Allocator, blob: *win_dwrite.DwMemBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

fn retainUniqueSharedTtf(list: *std.ArrayListUnmanaged(*SharedFontBlob), gpa: std.mem.Allocator, blob: *SharedFontBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

const ShapedAtom = struct {
    source: GlyphSource,
    glyph_id: u16,
    is_color: bool,
    utf8_start: u32,
    utf8_end: u32,
    advance: f32,
    y_offset: f32,
    ascent: f32,
    descent: f32,
    line_height: f32,
    font_size: f32,
    color: geom.Color,
    text_align: canvas.TextAlign,
    is_newline: bool,
    is_space: bool,
    can_break_before: bool,
};

pub fn paragraphBuild(
    gpa: std.mem.Allocator,
    raw_typo: *anyopaque,
    span_ops: []const canvas.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !canvas.Paragraph {
    const typo: *TypoContext = @ptrCast(@alignCast(raw_typo));
    const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);

    var ct_fonts: std.ArrayListUnmanaged(*anyopaque) = .empty;
    errdefer {
        if (comptime is_apple_ct) {
            for (ct_fonts.items) |f| zrCtReleaseRef(f);
        }
        ct_fonts.deinit(gpa);
    }

    var dw_faces: std.ArrayListUnmanaged(*anyopaque) = .empty;
    errdefer {
        if (comptime is_win_dwrite) {
            for (dw_faces.items) |f| win_dwrite.comRelease(f);
        }
        dw_faces.deinit(gpa);
    }

    var dw_blobs: std.ArrayListUnmanaged(*win_dwrite.DwMemBlob) = .empty;
    errdefer {
        for (dw_blobs.items) |db| db.release();
        dw_blobs.deinit(gpa);
    }

    var shared_ttfs: std.ArrayListUnmanaged(*SharedFontBlob) = .empty;
    errdefer {
        for (shared_ttfs.items) |sb| sb.release();
        shared_ttfs.deinit(gpa);
    }

    var style_stack: std.ArrayListUnmanaged(canvas.TextStyle) = .empty;
    defer style_stack.deinit(gpa);

    var atoms: std.ArrayListUnmanaged(ShapedAtom) = .empty;
    defer atoms.deinit(gpa);

    var max_font_size: f32 = 14.0;
    var default_align: canvas.TextAlign = .left;
    var default_style: canvas.TextStyle = .{};

    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                max_font_size = @max(max_font_size, @max(1.0, st.size));
                if (style_stack.items.len == 0 and atoms.items.len == 0) {
                    default_align = st.text_align;
                    default_style = st;
                }
                try style_stack.append(gpa, st);
            },
            .pop => {
                if (style_stack.items.len > 0) _ = style_stack.pop();
            },
            .text => |sl| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else canvas.TextStyle{};
                const end_b = @min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len);
                if (end_b <= sl.start) continue;
                try shapeSpanIntoAtoms(
                    gpa,
                    typo,
                    st,
                    full_text,
                    sl.start,
                    @intCast(end_b),
                    &ct_fonts,
                    &dw_faces,
                    &dw_blobs,
                    &shared_ttfs,
                    &atoms,
                );
            },
        }
    }

    const owned_text = try gpa.dupe(u8, full_text);
    errdefer gpa.free(owned_text);

    const def_font_sz = @max(1.0, default_style.size);
    const def_line_h = @ceil(def_font_sz * @max(1.0, default_style.line_height_multiplier));
    const def_base = @ceil(def_font_sz * 0.82);

    var lines_list: std.ArrayListUnmanaged(canvas.LineMetric) = .empty;
    defer lines_list.deinit(gpa);
    var line_lefts_list: std.ArrayListUnmanaged(f32) = .empty;
    defer line_lefts_list.deinit(gpa);
    var glyphs_list: std.ArrayListUnmanaged(PositionedGlyph) = .empty;
    defer glyphs_list.deinit(gpa);

    var max_intrinsic: f32 = 0;
    var para_intr_acc: f32 = 0;
    for (atoms.items) |at| {
        if (at.is_newline) {
            max_intrinsic = @max(max_intrinsic, para_intr_acc);
            para_intr_acc = 0;
        } else {
            para_intr_acc += at.advance;
        }
    }
    max_intrinsic = @max(max_intrinsic, para_intr_acc);

    // Line-break atoms into wrapped visual lines.
    var y_cursor: f32 = 0;
    var longest_line: f32 = 0;
    var first_baseline: f32 = def_base;

    var idx: usize = 0;
    while (idx < atoms.items.len) {
        if (atoms.items[idx].is_newline) {
            const b_pos = atoms.items[idx].utf8_start;
            const lh = atoms.items[idx].line_height;
            const bl = atoms.items[idx].ascent;
            if (lines_list.items.len == 0) first_baseline = bl;
            try lines_list.append(gpa, .{
                .start_byte = b_pos,
                .end_byte = b_pos,
                .width = 0,
                .height = lh,
                .baseline = bl,
            });
            try line_lefts_list.append(gpa, 0);
            y_cursor += lh;
            idx += 1;
            if (idx == atoms.items.len) {
                try lines_list.append(gpa, .{
                    .start_byte = owned_text.len,
                    .end_byte = owned_text.len,
                    .width = 0,
                    .height = lh,
                    .baseline = bl,
                });
                try line_lefts_list.append(gpa, 0);
                y_cursor += lh;
            }
            continue;
        }

        const line_atom_start = idx;
        var line_atom_end = idx;
        var accum_w: f32 = 0;
        var last_break_idx: ?usize = null;
        var last_break_w: f32 = 0;

        while (line_atom_end < atoms.items.len and !atoms.items[line_atom_end].is_newline) {
            const at = atoms.items[line_atom_end];
            if (line_atom_end > line_atom_start and at.can_break_before) {
                last_break_idx = line_atom_end;
                last_break_w = accum_w;
            }
            if (line_atom_end > line_atom_start and accum_w + at.advance > wrap_limit and !at.is_space) {
                if (last_break_idx) |brk| {
                    line_atom_end = brk;
                    accum_w = last_break_w;
                }
                break;
            }
            accum_w += at.advance;
            line_atom_end += 1;
        }

        // Trim trailing whitespace from visual width while consuming it before the next wrapped line.
        var visible_end = line_atom_end;
        if (line_atom_end < atoms.items.len and !atoms.items[line_atom_end].is_newline) {
            while (visible_end > line_atom_start and atoms.items[visible_end - 1].is_space) {
                accum_w = @max(0.0, accum_w - atoms.items[visible_end - 1].advance);
                visible_end -= 1;
            }
        }

        var max_asc: f32 = 0;
        var max_desc: f32 = 0;
        var max_lh: f32 = 0;
        var line_align = default_align;
        for (atoms.items[line_atom_start..line_atom_end]) |at| {
            max_asc = @max(max_asc, at.ascent);
            max_desc = @max(max_desc, at.descent);
            max_lh = @max(max_lh, at.line_height);
            line_align = at.text_align;
        }
        if (max_lh <= 0) max_lh = def_line_h;
        if (max_asc <= 0) max_asc = def_base;
        const extra_lead = @max(0.0, max_lh - (max_asc + max_desc));
        const baseline_in_line = max_asc + extra_lead * 0.5;
        const line_idx: u32 = @intCast(lines_list.items.len);
        if (line_idx == 0) first_baseline = baseline_in_line;

        const container_w = if (std.math.isFinite(max_width) and max_width > 0) max_width else accum_w;
        const line_left: f32 = switch (line_align) {
            .left => 0,
            .center => @max(0.0, (container_w - accum_w) * 0.5),
            .right => @max(0.0, container_w - accum_w),
        };

        var pen_x = line_left;
        for (atoms.items[line_atom_start..visible_end]) |at| {
            try glyphs_list.append(gpa, .{
                .source = at.source,
                .glyph_id = at.glyph_id,
                .is_color = at.is_color,
                .line_idx = line_idx,
                .utf8_start = at.utf8_start,
                .utf8_end = at.utf8_end,
                .x = pen_x,
                .baseline_y = y_cursor + baseline_in_line + at.y_offset,
                .advance = at.advance,
                .font_size = at.font_size,
                .color = at.color,
            });
            pen_x += at.advance;
        }

        const byte_start: usize = atoms.items[line_atom_start].utf8_start;
        const byte_end: usize = if (visible_end > line_atom_start)
            atoms.items[visible_end - 1].utf8_end
        else
            atoms.items[line_atom_end - 1].utf8_end;

        longest_line = @max(longest_line, accum_w);
        try lines_list.append(gpa, .{
            .start_byte = byte_start,
            .end_byte = byte_end,
            .width = accum_w,
            .height = max_lh,
            .baseline = baseline_in_line,
        });
        try line_lefts_list.append(gpa, line_left);
        y_cursor += max_lh;

        idx = line_atom_end;
        if (idx < atoms.items.len and atoms.items[idx].is_newline) {
            idx += 1;
            if (idx == atoms.items.len) {
                try lines_list.append(gpa, .{
                    .start_byte = owned_text.len,
                    .end_byte = owned_text.len,
                    .width = 0,
                    .height = max_lh,
                    .baseline = baseline_in_line,
                });
                try line_lefts_list.append(gpa, 0);
                y_cursor += max_lh;
            }
        }
    }

    if (lines_list.items.len == 0) {
        try lines_list.append(gpa, .{
            .start_byte = 0,
            .end_byte = 0,
            .width = 0,
            .height = def_line_h,
            .baseline = def_base,
        });
        try line_lefts_list.append(gpa, 0);
        y_cursor = def_line_h;
    }

    // Allocate wrapper structs before `toOwnedSlice` so list-level `errdefer`s on `ct_fonts`
    // and `shared_ttfs` still release retained `CTFontRef`s and ref-counted font blobs on OOM.
    const np = try gpa.create(NativeParagraph);
    errdefer gpa.destroy(np);
    const inner = try gpa.create(canvas.Paragraph.Inner);
    errdefer gpa.destroy(inner);

    const owned_lines = try lines_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lines);
    const owned_lefts = try line_lefts_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lefts);
    const owned_glyphs = try glyphs_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_glyphs);
    const owned_ct_fonts = try ct_fonts.toOwnedSlice(gpa);
    errdefer {
        if (comptime is_apple_ct) {
            for (owned_ct_fonts) |f| zrCtReleaseRef(f);
        }
        gpa.free(owned_ct_fonts);
    }
    const owned_dw_faces = try dw_faces.toOwnedSlice(gpa);
    errdefer {
        if (comptime is_win_dwrite) {
            for (owned_dw_faces) |f| win_dwrite.comRelease(f);
        }
        gpa.free(owned_dw_faces);
    }
    const owned_dw_blobs = try dw_blobs.toOwnedSlice(gpa);
    errdefer {
        for (owned_dw_blobs) |db| db.release();
        gpa.free(owned_dw_blobs);
    }
    const owned_shared_ttfs = try shared_ttfs.toOwnedSlice(gpa);

    np.* = .{
        .gpa = gpa,
        .glyphs = owned_glyphs,
        .line_lefts = owned_lefts,
        .retained_ct_fonts = owned_ct_fonts,
        .retained_dw_faces = owned_dw_faces,
        .retained_dw_blobs = owned_dw_blobs,
        .retained_shared_ttfs = owned_shared_ttfs,
    };

    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = owned_lines,
        .avg_advance = max_font_size * 0.55,
        .native_para = @ptrCast(np),
        .metrics = .{
            .width = if (std.math.isFinite(max_width) and max_width > 0) max_width else max_intrinsic,
            .max_intrinsic_width = max_intrinsic,
            .height = y_cursor,
            .alphabetic_baseline = first_baseline,
            .longest_line_width = longest_line,
            .line_count = @intCast(owned_lines.len),
        },
    };
    return .{ .inner = inner };
}

fn shapeSpanIntoAtoms(
    gpa: std.mem.Allocator,
    typo: *TypoContext,
    st: canvas.TextStyle,
    full_text: []const u8,
    span_start: u32,
    span_end: u32,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    shared_ttfs: *std.ArrayListUnmanaged(*SharedFontBlob),
    atoms: *std.ArrayListUnmanaged(ShapedAtom),
) !void {
    const safe_size = @max(1.0, st.size);
    const line_mult = @max(1.0, st.line_height_multiplier);
    const mem_entry = typo.findAlias(st.family);

    // Split by '\n' first so shaping never crosses explicit hard line breaks.
    var seg_start: usize = span_start;
    var cursor: usize = span_start;
    while (cursor <= span_end) : (cursor += 1) {
        const at_end = (cursor == span_end);
        const is_nl = !at_end and full_text[cursor] == '\n';
        if (!at_end and !is_nl) continue;

        if (cursor > seg_start) {
            try shapeLineSegment(
                gpa,
                typo,
                mem_entry,
                st,
                safe_size,
                line_mult,
                full_text,
                @intCast(seg_start),
                @intCast(cursor),
                ct_fonts,
                dw_faces,
                dw_blobs,
                shared_ttfs,
                atoms,
            );
        }
        if (is_nl) {
            try atoms.append(gpa, .{
                .source = .{ .fallback_cp = '\n' },
                .glyph_id = 0,
                .is_color = false,
                .utf8_start = @intCast(cursor),
                .utf8_end = @intCast(cursor + 1),
                .advance = 0,
                .y_offset = 0,
                .ascent = @ceil(safe_size * 0.82),
                .descent = @ceil(safe_size * 0.22),
                .line_height = @ceil(safe_size * line_mult),
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = true,
                .is_space = false,
                .can_break_before = false,
            });
        }
        seg_start = cursor + 1;
    }
}

fn shapeLineSegment(
    gpa: std.mem.Allocator,
    typo: *TypoContext,
    mem_entry: ?*const MemoryFontEntry,
    st: canvas.TextStyle,
    safe_size: f32,
    line_mult: f32,
    full_text: []const u8,
    seg_start: u32,
    seg_end: u32,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    shared_ttfs: *std.ArrayListUnmanaged(*SharedFontBlob),
    atoms: *std.ArrayListUnmanaged(ShapedAtom),
) !void {
    const slice = full_text[seg_start..seg_end];

    if (comptime is_apple_ct) {
        var fam_buf: [256]u8 = undefined;
        const fam_len = @min(st.family.len, fam_buf.len - 1);
        @memcpy(fam_buf[0..fam_len], st.family[0..fam_len]);
        fam_buf[fam_len] = 0;

        const custom_cg = if (mem_entry) |me| me.apple_cgfont else null;
        const base_ct = zrCtCreateFont(
            fam_buf[0..fam_len :0].ptr,
            safe_size,
            @intCast(@backingInt(st.weight)),
            if (st.style == .italic) 1 else 0,
            custom_cg,
        );
        if (base_ct) |bct| {
            defer zrCtReleaseRef(bct);
            var asc: f32 = 0;
            var desc: f32 = 0;
            var lead: f32 = 0;
            zrCtFontGetMetrics(bct, &asc, &desc, &lead);
            const natural_h = @max(safe_size, asc + desc + @max(0.0, lead));
            const lh = @ceil(@max(natural_h, safe_size * line_mult));

            var stack_glyphs: [256]ZrCtShapedGlyph = undefined;
            var line_w: f32 = 0;
            var count = zrCtShapeLine(bct, slice.ptr, slice.len, &stack_glyphs, stack_glyphs.len, &line_w);
            var heap_glyphs: ?[]ZrCtShapedGlyph = null;
            defer if (heap_glyphs) |hg| gpa.free(hg);

            var shaped: []ZrCtShapedGlyph = &.{};
            if (count > 0 and count <= @as(c_int, @intCast(stack_glyphs.len))) {
                shaped = stack_glyphs[0..@intCast(count)];
            } else if (count > @as(c_int, @intCast(stack_glyphs.len))) {
                const cap: usize = @intCast(count);
                const buf = try gpa.alloc(ZrCtShapedGlyph, cap);
                heap_glyphs = buf;
                count = zrCtShapeLine(bct, slice.ptr, slice.len, buf.ptr, @intCast(cap), &line_w);
                if (count > 0 and count <= @as(c_int, @intCast(cap))) {
                    shaped = buf[0..@intCast(count)];
                }
            }

            var prev_was_space = false;
            for (shaped, 0..) |sg, gi| {
                errdefer for (shaped[gi + 1 ..]) |rem| {
                    if (rem.run_ct_font) |rp| zrCtReleaseRef(rp);
                };
                const run_ptr = sg.run_ct_font orelse continue;
                try retainUniqueCtFont(ct_fonts, gpa, run_ptr);

                const u8_s = seg_start + @min(sg.utf8_start, @as(u32, @intCast(slice.len)));
                const u8_e = seg_start + @min(@max(sg.utf8_end, sg.utf8_start), @as(u32, @intCast(slice.len)));
                const cluster = full_text[u8_s..u8_e];
                const cp: u21 = if (cluster.len > 0) (std.unicode.utf8Decode(cluster[0..@min(cluster.len, std.unicode.utf8ByteSequenceLength(cluster[0]) catch 1)]) catch ' ') else ' ';
                const is_sp = (cp == ' ' or cp == '\t');
                const can_brk = (gi > 0) and (prev_was_space or isCjkBreakable(cp));
                prev_was_space = is_sp;

                try atoms.append(gpa, .{
                    .source = .{ .ct_font = .{ .ptr = run_ptr, .font_hash = sg.font_hash } },
                    .glyph_id = sg.glyph_id,
                    .is_color = sg.is_color != 0,
                    .utf8_start = u8_s,
                    .utf8_end = u8_e,
                    .advance = @max(0.0, sg.advance),
                    .y_offset = sg.y,
                    .ascent = asc,
                    .descent = desc,
                    .line_height = lh,
                    .font_size = safe_size,
                    .color = st.color,
                    .text_align = st.text_align,
                    .is_newline = false,
                    .is_space = is_sp,
                    .can_break_before = can_brk,
                });
            }
            return;
        }
    }

    if (comptime is_win_dwrite) {
        if (try win_dwrite.shapeSegment(
            gpa,
            mem_entry,
            st,
            safe_size,
            line_mult,
            full_text,
            seg_start,
            seg_end,
            dw_faces,
            dw_blobs,
            atoms,
        )) {
            return;
        }
    }

    // Pure-Zig TTF cascade (memory font -> Linux/Android system sans/mono/serif -> CJK -> procedural fallback).
    const mem_blob: ?*SharedFontBlob = if (mem_entry) |me| me.shared_ttf else null;
    const sys_primary_blob: ?*SharedFontBlob = if (mem_blob == null) typo.resolvePrimarySystemFont(st.family) else null;
    const metric_blob: ?*SharedFontBlob = mem_blob orelse sys_primary_blob;

    const oblique: f32 = if (st.style == .italic) 0.21 else 0.0;
    const asc: f32 = if (metric_blob) |mb|
        @max(1.0, @as(f32, @floatFromInt(mb.ttf.ascent)) * safe_size / @as(f32, @floatFromInt(mb.ttf.units_per_em)))
    else
        @ceil(safe_size * 0.82);
    const desc: f32 = if (metric_blob) |mb|
        @max(0.0, @as(f32, @floatFromInt(-mb.ttf.descent)) * safe_size / @as(f32, @floatFromInt(mb.ttf.units_per_em)))
    else
        @ceil(safe_size * 0.20);
    const lh = @ceil(@max(asc + desc, safe_size * line_mult));

    var i: usize = 0;
    var prev_was_space = false;
    var first_cp = true;
    while (i < slice.len) {
        const seq = std.unicode.utf8ByteSequenceLength(slice[i]) catch 1;
        const next_i = @min(i + seq, slice.len);
        const cp = std.unicode.utf8Decode(slice[i..next_i]) catch 0xFFFD;
        const is_sp = (cp == ' ' or cp == '\t');
        const can_brk = (!first_cp) and (prev_was_space or isCjkBreakable(cp));
        prev_was_space = is_sp;
        first_cp = false;

        var chosen_blob: ?*SharedFontBlob = null;
        var chosen_gid: u16 = 0;

        if (mem_blob) |mb| {
            const gid = mb.ttf.glyphIndex(cp);
            if (gid != 0 or is_sp) {
                chosen_blob = mb;
                chosen_gid = gid;
            }
        }
        if (chosen_blob == null) {
            const sys_b = sys_primary_blob orelse typo.resolvePrimarySystemFont(st.family);
            if (sys_b) |sb| {
                const gid = sb.ttf.glyphIndex(cp);
                if (gid != 0 or is_sp) {
                    chosen_blob = sb;
                    chosen_gid = gid;
                }
            }
        }
        if (chosen_blob == null and cp > 0x7F) {
            if (typo.resolveCjkSystemFont()) |cjk_b| {
                const gid = cjk_b.ttf.glyphIndex(cp);
                if (gid != 0) {
                    chosen_blob = cjk_b;
                    chosen_gid = gid;
                }
            }
        }

        if (chosen_blob) |cb| {
            try retainUniqueSharedTtf(shared_ttfs, gpa, cb);
            const hm = cb.ttf.hMetrics(chosen_gid);
            const base_adv = @as(f32, @floatFromInt(hm.advance)) * safe_size / @as(f32, @floatFromInt(cb.ttf.units_per_em));
            const adv = if (cp == '\t') base_adv * 4.0 else base_adv;
            try atoms.append(gpa, .{
                .source = .{ .ttf = .{ .bytes = cb.bytes, .font = cb.ttf, .oblique = oblique } },
                .glyph_id = chosen_gid,
                .is_color = false,
                .utf8_start = seg_start + @as(u32, @intCast(i)),
                .utf8_end = seg_start + @as(u32, @intCast(next_i)),
                .advance = adv,
                .y_offset = 0,
                .ascent = asc,
                .descent = desc,
                .line_height = lh,
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = false,
                .is_space = is_sp,
                .can_break_before = can_brk,
            });
            i = next_i;
            continue;
        }

        const narrow = safe_size * 0.55;
        const adv: f32 = if (cp == '\t')
            narrow * 4.0
        else if (isCjkBreakable(cp))
            narrow * 2.0
        else
            narrow;
        try atoms.append(gpa, .{
            .source = .{ .fallback_cp = cp },
            .glyph_id = 0,
            .is_color = false,
            .utf8_start = seg_start + @as(u32, @intCast(i)),
            .utf8_end = seg_start + @as(u32, @intCast(next_i)),
            .advance = adv,
            .y_offset = 0,
            .ascent = asc,
            .descent = desc,
            .line_height = lh,
            .font_size = safe_size,
            .color = st.color,
            .text_align = st.text_align,
            .is_newline = false,
            .is_space = is_sp,
            .can_break_before = can_brk,
        });
        i = next_i;
    }
}

pub fn paragraphHitTestByteOnLine(
    raw_para: *anyopaque,
    lines: []const canvas.LineMetric,
    line_idx: usize,
    local_x: f32,
) usize {
    if (lines.len == 0) return 0;
    const clamped = @min(line_idx, lines.len - 1);
    const lm = lines[clamped];
    const np: *const NativeParagraph = @ptrCast(@alignCast(raw_para));
    const line_left = if (clamped < np.line_lefts.len) np.line_lefts[clamped] else 0.0;
    if (local_x <= line_left) return lm.start_byte;
    if (local_x >= line_left + lm.width) return lm.end_byte;

    for (np.glyphs) |g| {
        if (g.line_idx != clamped) continue;
        if (local_x < g.x + g.advance * 0.5) {
            return std.math.clamp(@as(usize, g.utf8_start), lm.start_byte, lm.end_byte);
        }
    }
    return lm.end_byte;
}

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
        g: PositionedGlyph,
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
                    var info: ZrCtGlyphBitmapInfo = .{};
                    if (self.scratch.items.len < 64 * 64 * 4) {
                        try self.scratch.resize(self.gpa, 64 * 64 * 4);
                    }
                    var rc = zrCtRasterizeGlyph(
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
                        rc = zrCtRasterizeGlyph(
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
                const bmp_opt = try rasterizeFallbackCodepoint(self.gpa, cp, g.font_size * sc);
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

// ---- Minimal Synthetic TrueType Font Builder for Pure-Zig Unit Testing ------

pub fn buildMinimalTestTtf(gpa: std.mem.Allocator) ![]u8 {
    // Synthesizes a valid 2-glyph SFNT TrueType binary (.notdef + 'A' = U+0041)
    // with head, hhea, maxp, cmap (Format 4), hmtx, loca, and glyf tables.
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);

    const putU16 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u16) !void {
            var tmp: [2]u8 = undefined;
            std.mem.writeInt(u16, &tmp, v, .big);
            try b.appendSlice(a, &tmp);
        }
    }.run;
    const putI16 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: i16) !void {
            var tmp: [2]u8 = undefined;
            std.mem.writeInt(i16, &tmp, v, .big);
            try b.appendSlice(a, &tmp);
        }
    }.run;
    const putU32 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, v, .big);
            try b.appendSlice(a, &tmp);
        }
    }.run;

    var head: std.ArrayListUnmanaged(u8) = .empty;
    defer head.deinit(gpa);
    try head.resize(gpa, 54);
    @memset(head.items, 0);
    std.mem.writeInt(u32, head.items[0..4], 0x00010000, .big);
    std.mem.writeInt(u32, head.items[12..16], 0x5F0F3CF5, .big);
    std.mem.writeInt(u16, head.items[18..20], 1000, .big); // unitsPerEm = 1000
    std.mem.writeInt(i16, head.items[50..52], 0, .big); // short loca

    var hhea: std.ArrayListUnmanaged(u8) = .empty;
    defer hhea.deinit(gpa);
    try hhea.resize(gpa, 36);
    @memset(hhea.items, 0);
    std.mem.writeInt(u32, hhea.items[0..4], 0x00010000, .big);
    std.mem.writeInt(i16, hhea.items[4..6], 800, .big); // ascent
    std.mem.writeInt(i16, hhea.items[6..8], -200, .big); // descent
    std.mem.writeInt(u16, hhea.items[34..36], 2, .big); // numOfLongHorMetrics

    var maxp: std.ArrayListUnmanaged(u8) = .empty;
    defer maxp.deinit(gpa);
    try putU32(&maxp, gpa, 0x00010000);
    try putU16(&maxp, gpa, 2); // numGlyphs = 2

    var hmtx: std.ArrayListUnmanaged(u8) = .empty;
    defer hmtx.deinit(gpa);
    try putU16(&hmtx, gpa, 500);
    try putI16(&hmtx, gpa, 0);
    try putU16(&hmtx, gpa, 640);
    try putI16(&hmtx, gpa, 40);

    // Glyph 1 ('A'): solid triangle contour (40,0) -> (320,750) -> (600,0)
    var glyf: std.ArrayListUnmanaged(u8) = .empty;
    defer glyf.deinit(gpa);
    try putI16(&glyf, gpa, 1); // 1 contour
    try putI16(&glyf, gpa, 40);
    try putI16(&glyf, gpa, 0);
    try putI16(&glyf, gpa, 600);
    try putI16(&glyf, gpa, 750);
    try putU16(&glyf, gpa, 2); // endPtsOfContours[0] = 2 (3 points)
    try putU16(&glyf, gpa, 0); // instructionLength = 0
    try glyf.appendSlice(gpa, &.{ 0x01, 0x01, 0x01 }); // 3 on-curve points, 16-bit signed deltas
    try putI16(&glyf, gpa, 40);
    try putI16(&glyf, gpa, 280);
    try putI16(&glyf, gpa, 280);
    try putI16(&glyf, gpa, 0);
    try putI16(&glyf, gpa, 750);
    try putI16(&glyf, gpa, -750);
    if ((glyf.items.len & 1) != 0) try glyf.append(gpa, 0);

    var loca: std.ArrayListUnmanaged(u8) = .empty;
    defer loca.deinit(gpa);
    try putU16(&loca, gpa, 0); // gid 0 start
    try putU16(&loca, gpa, 0); // gid 0 empty -> gid 1 start = 0
    try putU16(&loca, gpa, @intCast(glyf.items.len / 2)); // gid 1 end

    // cmap Format 4 mapping U+0041 ('A') -> glyph 1 (delta = -64)
    var cmap: std.ArrayListUnmanaged(u8) = .empty;
    defer cmap.deinit(gpa);
    try putU16(&cmap, gpa, 0);
    try putU16(&cmap, gpa, 1);
    try putU16(&cmap, gpa, 3); // Windows
    try putU16(&cmap, gpa, 1); // Unicode BMP
    try putU32(&cmap, gpa, 12); // subtable offset
    try putU16(&cmap, gpa, 4); // format 4
    try putU16(&cmap, gpa, 32); // length
    try putU16(&cmap, gpa, 0); // language
    try putU16(&cmap, gpa, 4); // segCountX2 = 4 (2 segments)
    try putU16(&cmap, gpa, 4);
    try putU16(&cmap, gpa, 1);
    try putU16(&cmap, gpa, 0);
    try putU16(&cmap, gpa, 0x0041); // endCount[0]
    try putU16(&cmap, gpa, 0xFFFF); // endCount[1]
    try putU16(&cmap, gpa, 0); // reservedPad
    try putU16(&cmap, gpa, 0x0041); // startCount[0]
    try putU16(&cmap, gpa, 0xFFFF); // startCount[1]
    try putI16(&cmap, gpa, -64); // idDelta[0]: 65 - 64 = 1
    try putI16(&cmap, gpa, 1); // idDelta[1]
    try putU16(&cmap, gpa, 0); // idRangeOffset[0]
    try putU16(&cmap, gpa, 0); // idRangeOffset[1]

    const TableDef = struct { tag: *const [4]u8, bytes: []const u8 };
    const tables = [_]TableDef{
        .{ .tag = "cmap", .bytes = cmap.items },
        .{ .tag = "glyf", .bytes = glyf.items },
        .{ .tag = "head", .bytes = head.items },
        .{ .tag = "hhea", .bytes = hhea.items },
        .{ .tag = "hmtx", .bytes = hmtx.items },
        .{ .tag = "loca", .bytes = loca.items },
        .{ .tag = "maxp", .bytes = maxp.items },
    };

    try putU32(&out, gpa, 0x00010000);
    try putU16(&out, gpa, tables.len);
    try putU16(&out, gpa, 64);
    try putU16(&out, gpa, 2);
    try putU16(&out, gpa, 48);

    var running_off: u32 = 12 + @as(u32, tables.len) * 16;
    for (tables) |t| {
        try out.appendSlice(gpa, t.tag);
        try putU32(&out, gpa, 0);
        try putU32(&out, gpa, running_off);
        try putU32(&out, gpa, @intCast(t.bytes.len));
        running_off += @intCast((t.bytes.len + 3) & ~@as(usize, 3));
    }
    for (tables) |t| {
        try out.appendSlice(gpa, t.bytes);
        while ((out.items.len & 3) != 0) try out.append(gpa, 0);
    }
    return out.toOwnedSlice(gpa);
}

test "Pure-Zig TtfFont parser, scanline rasterizer, and GlyphAtlas shelf packing" {
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const font = try TtfFont.parse(ttf_bytes);
    try std.testing.expectEqual(@as(u16, 1), font.glyphIndex('A'));
    try std.testing.expectEqual(@as(u16, 0), font.glyphIndex('Z'));
    try std.testing.expectEqual(@as(u16, 640), font.hMetrics(1).advance);

    const bmp = (try font.rasterizeGlyph(gpa, 1, 32.0, 0.0)).?;
    defer gpa.free(bmp.rgba);
    try std.testing.expect(bmp.width >= 16);
    try std.testing.expect(bmp.height >= 20);

    var non_zero_px: usize = 0;
    var i: usize = 3;
    while (i < bmp.rgba.len) : (i += 4) {
        if (bmp.rgba[i] > 128) non_zero_px += 1;
    }
    try std.testing.expect(non_zero_px > 40);

    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();
    var grew: ?u32 = null;
    const entry = try atlas.resolveGlyph(.{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0,
        .baseline_y = 26,
        .advance = 20.48,
        .font_size = 32.0,
        .color = geom.Color.rgba(1, 1, 1, 1),
    }, 1.0, &grew);
    try std.testing.expect(entry.has_ink);
    try std.testing.expect(atlas.hasDirty());
}

test "R1-M3 & R1-M4: paragraphBuild OOM FailingAllocator sweep (0 leaks) and TtfFont extreme coord overflow guard" {
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    // R1-M4: extreme px_size (> 1e9 -> scaled coords > 2^31) must return null cleanly without i32 panic.
    const font = try TtfFont.parse(ttf_bytes);
    try std.testing.expect((try font.rasterizeGlyph(gpa, 1, 1.0e9, 0.0)) == null);
    try std.testing.expect((try font.rasterizeGlyph(gpa, 1, std.math.nan(f32), 0.0)) == null);
    try std.testing.expect((try rasterizeFallbackCodepoint(gpa, 'A', 1.0e9)) == null);

    // R1-M3: exhaustive FailingAllocator sweep across every allocation inside paragraphBuild.
    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "OomTri");

    const spans = [_]canvas.SpanOp{
        .{ .push = .{ .family = "OomTri", .size = 18 } },
        .{ .text = .{ .start = 0, .len = 7 } },
        .pop,
    };

    var fail_at: usize = 0;
    var saw_success = false;
    while (fail_at < 64) : (fail_at += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
        if (paragraphBuild(failing.allocator(), ctx, &spans, "AAA\nAAA", 120.0)) |p_val| {
            var p = p_val;
            if (p.inner) |pi| {
                if (pi.native_para) |raw_np| {
                    const np: *NativeParagraph = @ptrCast(@alignCast(raw_np));
                    np.destroy();
                    pi.native_para = null;
                }
            }
            p.release();
            saw_success = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try std.testing.expect(saw_success);
}

test "TrueType Collection (.ttc) parser, CFF OTTO fast skip, and SharedFontBlob outliving TypoContext" {
    const gpa = std.testing.allocator;

    // Pure CFF ('OTTO') header must be rejected in 12 bytes without full-file parsing.
    const otto_hdr = "OTTO\x00\x01\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00";
    try std.testing.expect(!TtfFont.looksLikeTrueTypeHeader(otto_hdr));

    // Wrap `buildMinimalTestTtf` inside a valid 1-face TrueType Collection ('ttcf') container
    // with 16-byte TTC header shifting all SFNT table offsets by +16.
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ttc_bytes = try gpa.alloc(u8, 16 + ttf_bytes.len);
    defer gpa.free(ttc_bytes);
    @memcpy(ttc_bytes[0..4], "ttcf");
    std.mem.writeInt(u16, ttc_bytes[4..6], 1, .big);
    std.mem.writeInt(u16, ttc_bytes[6..8], 0, .big);
    std.mem.writeInt(u32, ttc_bytes[8..12], 1, .big); // numFonts = 1
    std.mem.writeInt(u32, ttc_bytes[12..16], 16, .big); // face[0] OffsetTable @ 16
    @memcpy(ttc_bytes[16..], ttf_bytes);

    const num_tables = std.mem.readInt(u16, ttc_bytes[16 + 4 ..][0..2], .big);
    for (0..num_tables) |ti| {
        const off_pos = 16 + 12 + ti * 16 + 8;
        const orig_off = std.mem.readInt(u32, ttc_bytes[off_pos..][0..4], .big);
        std.mem.writeInt(u32, ttc_bytes[off_pos..][0..4], orig_off + 16, .big);
    }

    try std.testing.expect(TtfFont.looksLikeTrueTypeHeader(ttc_bytes[0..32]));
    const ttc_font = try TtfFont.parse(ttc_bytes);
    try std.testing.expectEqual(@as(u16, 1), ttc_font.glyphIndex('A'));
    try std.testing.expectEqual(@as(u16, 640), ttc_font.hMetrics(1).advance);

    // Verify `SharedFontBlob` ref-counting keeps `Paragraph` valid even when `TypoContext` is destroyed first.
    const ctx = TypoContext.create(gpa).?;
    var ctx_destroyed = false;
    errdefer if (!ctx_destroyed) ctx.destroy();
    try ctx.registerFont(ttc_bytes, "TtcTri");

    const spans = [_]canvas.SpanOp{
        .{ .push = .{ .family = "TtcTri", .size = 20 } },
        .{ .text = .{ .start = 0, .len = 2 } },
        .pop,
    };
    var para = try paragraphBuild(gpa, ctx, &spans, "AA", 100.0);
    ctx.destroy();
    ctx_destroyed = true;

    try std.testing.expect(para.metrics().width > 10.0);
    if (para.inner) |pi| {
        if (pi.native_para) |raw_np| {
            const np: *NativeParagraph = @ptrCast(@alignCast(raw_np));
            np.destroy();
            pi.native_para = null;
        }
    }
    para.release();
}

test "DirectWrite COM memory font loader & stream vtable (DwMemLoader / DwMemStream) lifecycle & bounds" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const blob = try win_dwrite.DwMemBlob.create(gpa, ttf_bytes);
    var loader: win_dwrite.DwMemLoader = .{};

    var bad_stream: ?*anyopaque = null;
    try std.testing.expect(win_dwrite.DwMemLoader.createStreamFromKey(&loader, null, 0, &bad_stream) < 0);

    const key_addr: usize = @intFromPtr(blob);
    var raw_stream: ?*anyopaque = null;
    try std.testing.expectEqual(@as(i32, 0), win_dwrite.DwMemLoader.createStreamFromKey(&loader, &key_addr, @sizeOf(usize), &raw_stream));
    try std.testing.expect(raw_stream != null);

    // Drop `TypoContext`-side ref FIRST while COM stream is still open -> proves zero UAF!
    blob.release();

    const st_com: *win_dwrite.ComObj = @ptrCast(@alignCast(raw_stream.?));
    const get_size: *const fn (*win_dwrite.ComObj, *u64) callconv(win_cc) i32 = @ptrCast(@alignCast(st_com.vtbl[5]));
    var fsize: u64 = 0;
    try std.testing.expectEqual(@as(i32, 0), get_size(st_com, &fsize));
    try std.testing.expectEqual(@as(u64, ttf_bytes.len), fsize);

    const read_frag: *const fn (*win_dwrite.ComObj, *?*const anyopaque, u64, u64, *?*anyopaque) callconv(win_cc) i32 = @ptrCast(@alignCast(st_com.vtbl[3]));
    var frag_ptr: ?*const anyopaque = null;
    var frag_ctx: ?*anyopaque = null;
    try std.testing.expectEqual(@as(i32, 0), read_frag(st_com, &frag_ptr, 0, 12, &frag_ctx));
    try std.testing.expect(frag_ptr != null);
    const slice12 = @as([*]const u8, @ptrCast(frag_ptr.?))[0..12];
    try std.testing.expectEqualSlices(u8, ttf_bytes[0..12], slice12);

    // Out-of-bounds fragment read must fail cleanly without overflow.
    try std.testing.expect(read_frag(st_com, &frag_ptr, fsize - 4, 8, &frag_ctx) < 0);

    win_dwrite.comRelease(raw_stream);
}

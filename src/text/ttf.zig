//! Pure-Zig TrueType (`.ttf`/`.ttc`) outline parser, anti-aliased scanline
//! rasterizer, procedural fallback glyph generator, and system font discovery.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const ir = @import("../core/ir.zig");

pub const is_posix_fs = builtin.target.os.tag != .windows and builtin.target.os.tag != .wasi;
pub const use_win_sys_ttf_fallback = builtin.target.os.tag == .windows;
const win_cc: std.builtin.CallingConvention = if (builtin.target.os.tag == .windows) .winapi else .c;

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
    underline_position: i16 = 0,
    underline_thickness: i16 = 0,
    has_post_metrics: bool = false,
    strikeout_size: i16 = 0,
    strikeout_position: i16 = 0,
    has_os2_strikeout: bool = false,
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

    pub fn looksLikeSfntHeader(hdr: []const u8) bool {
        if (looksLikeTrueTypeHeader(hdr)) return true;
        if (hdr.len < 12) return false;
        const top = readU32(hdr, 0) orelse return false;
        if (top == 0x4F54544F) return true; // 'OTTO' CFF OpenType
        if (top == 0x74746366) {
            if (hdr.len < 16) return false;
            const num_fonts = readU32(hdr, 8) orelse return false;
            if (num_fonts == 0) return false;
            const dir_off = readU32(hdr, 12) orelse return false;
            if (@as(u64, dir_off) + 4 <= hdr.len) {
                const sub_ver = readU32(hdr, dir_off) orelse return false;
                return sub_ver == 0x4F54544F or sub_ver == 0x00010000 or sub_ver == 0x74727565;
            }
            return true;
        }
        return false;
    }

    pub const FontFaceMeta = struct {
        weight: ir.FontWeight = .w400,
        style: ir.FontStyle = .normal,
        family_buf: [256]u8 = undefined,
        family_len: usize = 0,

        pub fn family(self: *const FontFaceMeta) []const u8 {
            return self.family_buf[0..self.family_len];
        }
    };

    pub fn faceCount(data: []const u8) u32 {
        if (data.len < 12) return 0;
        const top_tag = readU32(data, 0) orelse return 0;
        if (top_tag == 0x74746366) { // 'ttcf'
            if (data.len < 16) return 0;
            const n = readU32(data, 8) orelse return 0;
            if (n == 0 or @as(u64, 12) + @as(u64, n) * 4 > data.len) return 0;
            return n;
        }
        if (top_tag == 0x00010000 or top_tag == 0x74727565 or top_tag == 0x4F54544F) {
            return 1;
        }
        return 0;
    }

    fn nearestFontWeight(raw: u16) ir.FontWeight {
        if (raw <= 150) return .w100;
        if (raw <= 250) return .w200;
        if (raw <= 350) return .w300;
        if (raw <= 450) return .w400;
        if (raw <= 550) return .w500;
        if (raw <= 650) return .w600;
        if (raw <= 750) return .w700;
        if (raw <= 850) return .w800;
        return .w900;
    }

    fn decodeUtf16BeToUtf8(src: []const u8, dst: []u8) usize {
        var i: usize = 0;
        var out_len: usize = 0;
        while (i + 1 < src.len) {
            const cu1 = std.mem.readInt(u16, src[i..][0..2], .big);
            i += 2;
            var cp: u21 = cu1;
            if (cu1 >= 0xD800 and cu1 <= 0xDBFF and i + 1 < src.len) {
                const cu2 = std.mem.readInt(u16, src[i..][0..2], .big);
                if (cu2 >= 0xDC00 and cu2 <= 0xDFFF) {
                    i += 2;
                    cp = 0x10000 + ((@as(u21, cu1 - 0xD800) << 10) | @as(u21, cu2 - 0xDC00));
                } else {
                    cp = 0xFFFD;
                }
            } else if (cu1 >= 0xD800 and cu1 <= 0xDFFF) {
                cp = 0xFFFD;
            }
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &enc) catch continue;
            if (out_len + n > dst.len) break;
            @memcpy(dst[out_len .. out_len + n], enc[0..n]);
            out_len += n;
        }
        return out_len;
    }

    fn copyMacRomanToUtf8(src: []const u8, dst: []u8) usize {
        var out_len: usize = 0;
        for (src) |b| {
            const cp: u21 = if (b < 0x80) b else 0xFFFD;
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &enc) catch continue;
            if (out_len + n > dst.len) break;
            @memcpy(dst[out_len .. out_len + n], enc[0..n]);
            out_len += n;
        }
        return out_len;
    }

    /// Parses SFNT metadata (`OS/2` weight/italic with `head.macStyle` fallback, and
    /// `name` table family preferring Name ID 16 over Name ID 1) for TrueType, OpenType CFF,
    /// and TrueType Collection (`.ttc`) faces.
    pub fn parseFaceMeta(data: []const u8, face_idx: u32) !FontFaceMeta {
        if (data.len < 12) return error.InvalidFontData;
        var dir_off: usize = 0;
        const top_tag = readU32(data, 0) orelse return error.InvalidFontData;
        if (top_tag == 0x74746366) { // 'ttcf'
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
        if (sfnt_ver != 0x00010000 and sfnt_ver != 0x74727565 and sfnt_ver != 0x4F54544F) {
            return error.InvalidFontData;
        }
        const num_tables = readU16(data, dir_off + 4) orelse return error.InvalidFontData;
        if (@as(u64, dir_off) + 12 + @as(u64, num_tables) * 16 > data.len) return error.InvalidFontData;

        var meta: FontFaceMeta = .{};
        var has_os2_weight = false;
        var has_os2_style = false;
        var head_mac_style: u16 = 0;
        var name_off: ?u32 = null;
        var name_len: u32 = 0;

        var ti: usize = 0;
        while (ti < num_tables) : (ti += 1) {
            const rec = dir_off + 12 + ti * 16;
            const tag = data[rec .. rec + 4];
            const off = readU32(data, rec + 8) orelse return error.InvalidFontData;
            const len = readU32(data, rec + 12) orelse return error.InvalidFontData;
            if (@as(u64, off) + @as(u64, len) > data.len) return error.InvalidFontData;

            if (std.mem.eql(u8, tag, "OS/2")) {
                if (len >= 6) {
                    const us_weight = readU16(data, off + 4) orelse 0;
                    if (us_weight >= 1 and us_weight <= 1000) {
                        meta.weight = nearestFontWeight(us_weight);
                        has_os2_weight = true;
                    }
                }
                if (len >= 64) {
                    const fs_sel = readU16(data, off + 62) orelse 0;
                    const is_italic = (fs_sel & 0x0001) != 0 or (fs_sel & 0x0200) != 0; // ITALIC | OBLIQUE
                    meta.style = if (is_italic) .italic else .normal;
                    has_os2_style = true;
                }
            } else if (std.mem.eql(u8, tag, "head")) {
                if (len >= 46) {
                    head_mac_style = readU16(data, off + 44) orelse 0;
                }
            } else if (std.mem.eql(u8, tag, "name")) {
                name_off = off;
                name_len = len;
            }
        }

        if (!has_os2_weight and (head_mac_style & 0x0001) != 0) {
            meta.weight = .w700;
        }
        if (!has_os2_style and (head_mac_style & 0x0002) != 0) {
            meta.style = .italic;
        }

        if (name_off) |no| {
            if (name_len >= 6) {
                const count = readU16(data, no + 2) orelse 0;
                const str_storage = readU16(data, no + 4) orelse 0;
                if (@as(u64, str_storage) <= name_len and @as(u64, 6) + @as(u64, count) * 12 <= name_len) {
                    var best_rank: u32 = 0;
                    var best_off: usize = 0;
                    var best_len: usize = 0;
                    var best_utf16 = false;
                    var ni: usize = 0;
                    while (ni < count) : (ni += 1) {
                        const nr = no + 6 + ni * 12;
                        const pid = readU16(data, nr) orelse continue;
                        const eid = readU16(data, nr + 2) orelse continue;
                        const lid = readU16(data, nr + 4) orelse continue;
                        const nid = readU16(data, nr + 6) orelse continue;
                        const slen = readU16(data, nr + 8) orelse continue;
                        const soff = readU16(data, nr + 10) orelse continue;
                        if (nid != 16 and nid != 1) continue;
                        if (slen == 0) continue;
                        if (@as(u64, str_storage) + @as(u64, soff) + @as(u64, slen) > name_len) continue;

                        const is_win_uni = (pid == 3 and (eid == 1 or eid == 10));
                        const is_uni = (pid == 0);
                        const is_mac = (pid == 1 and eid == 0);
                        if (!is_win_uni and !is_uni and !is_mac) continue;

                        // Rank: Name ID 16 (Typographic Family) > Name ID 1 (Font Family);
                        // Platform: Win Unicode EN-US > Win Unicode any > Unicode > Mac Roman.
                        const nid_score: u32 = if (nid == 16) 100 else 50;
                        const plat_score: u32 = if (is_win_uni and lid == 0x0409)
                            40
                        else if (is_win_uni)
                            30
                        else if (is_uni)
                            20
                        else
                            10;
                        const rank = nid_score + plat_score;
                        if (rank > best_rank) {
                            best_rank = rank;
                            best_off = @as(usize, no) + str_storage + soff;
                            best_len = slen;
                            best_utf16 = is_win_uni or is_uni;
                        }
                    }
                    if (best_rank > 0) {
                        const raw_slice = data[best_off .. best_off + best_len];
                        meta.family_len = if (best_utf16)
                            decodeUtf16BeToUtf8(raw_slice, meta.family_buf[0..255])
                        else
                            copyMacRomanToUtf8(raw_slice, meta.family_buf[0..255]);
                    }
                }
            }
        }
        return meta;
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
        var ul_pos: i16 = 0;
        var ul_thick: i16 = 0;
        var has_post_metrics = false;
        var st_size: i16 = 0;
        var st_pos: i16 = 0;
        var has_os2_strikeout = false;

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
            } else if (std.mem.eql(u8, tag, "post")) {
                if (len >= 12) {
                    ul_pos = readI16(data, off + 8) orelse 0;
                    ul_thick = readI16(data, off + 10) orelse 0;
                    has_post_metrics = ul_thick > 0;
                }
            } else if (std.mem.eql(u8, tag, "OS/2")) {
                if (len >= 30) {
                    st_size = readI16(data, off + 26) orelse 0;
                    st_pos = readI16(data, off + 28) orelse 0;
                    has_os2_strikeout = st_size > 0;
                }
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
            .underline_position = ul_pos,
            .underline_thickness = ul_thick,
            .has_post_metrics = has_post_metrics,
            .strikeout_size = st_size,
            .strikeout_position = st_pos,
            .has_os2_strikeout = has_os2_strikeout,
            .font_hash = hasher.final(),
        };
    }

    pub fn decorationMetrics(
        self: *const TtfFont,
        safe_size: f32,
        ascent: f32,
    ) struct {
        underline_offset: f32,
        underline_thickness: f32,
        strikeout_offset: f32,
        strikeout_thickness: f32,
    } {
        const def_t = @max(1.0, safe_size / 14.0);
        const scale = safe_size / @as(f32, @floatFromInt(self.units_per_em));

        var ul_t = def_t;
        var ul_off = @max(1.5, safe_size * 0.14);
        if (self.has_post_metrics and self.underline_thickness > 0) {
            ul_t = @max(0.5, @as(f32, @floatFromInt(self.underline_thickness)) * scale);
            const pos_center = (-@as(f32, @floatFromInt(self.underline_position)) * scale) + ul_t * 0.5;
            if (pos_center > 0.5) ul_off = pos_center;
        }

        var st_t = def_t;
        var st_off = @max(1.0, ascent * 0.38);
        if (self.has_os2_strikeout and self.strikeout_size > 0) {
            st_t = @max(0.5, @as(f32, @floatFromInt(self.strikeout_size)) * scale);
            const st_center = (@as(f32, @floatFromInt(self.strikeout_position)) * scale) - st_t * 0.5;
            if (st_center > 0.5) st_off = st_center;
        }

        return .{
            .underline_offset = ul_off,
            .underline_thickness = ul_t,
            .strikeout_offset = st_off,
            .strikeout_thickness = st_t,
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
            fw <= 0 or fh <= 0 or fw > 2044.0 or fh > 2044.0)
        {
            return null;
        }

        const ix0: i32 = @as(i32, @intFromFloat(@floor(min_x))) - 1;
        const iy0: i32 = @as(i32, @intFromFloat(@floor(min_y))) - 1;
        const ix1: i32 = @as(i32, @intFromFloat(@ceil(max_x))) + 1;
        const iy1: i32 = @as(i32, @intFromFloat(@ceil(max_y))) + 1;
        const w_i = ix1 - ix0;
        const h_i = iy1 - iy0;
        if (w_i <= 0 or h_i <= 0 or w_i > 2048 or h_i > 2048) return null;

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

pub fn rasterizeFallbackCodepoint(
    gpa: std.mem.Allocator,
    cp: u21,
    px_size: f32,
) !?TtfFont.RasterizedBitmap {
    if (cp <= 0x20 or !std.math.isFinite(px_size) or px_size <= 0 or px_size > 2048.0) return null;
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

/// Thread-safe ref-counted backing buffer for memory fonts, supporting both
/// allocator-owned copies and zero-copy caller-owned buffers (e.g. `mmap` `.ttc`).
pub const SharedFontBytes = struct {
    pub const Ownership = union(enum) {
        gpa_owned: struct {
            gpa: std.mem.Allocator,
            slice: []u8,
        },
        external: struct {
            gpa: std.mem.Allocator,
            on_release: ?ir.FontBufferReleaseFn,
            ctx: ?*anyopaque,
        },
    };

    refs: std.atomic.Value(u32) = .init(1),
    bytes: []const u8,
    ownership: Ownership,

    pub fn createOwnedGpa(gpa: std.mem.Allocator, owned_bytes: []u8) !*SharedFontBytes {
        const node = try gpa.create(SharedFontBytes);
        node.* = .{
            .bytes = owned_bytes,
            .ownership = .{ .gpa_owned = .{ .gpa = gpa, .slice = owned_bytes } },
        };
        return node;
    }

    pub fn createCopy(gpa: std.mem.Allocator, src: []const u8) !*SharedFontBytes {
        const copy = try gpa.dupe(u8, src);
        errdefer gpa.free(copy);
        return createOwnedGpa(gpa, copy);
    }

    /// Takes ownership of `bytes`: if allocating the ref-count node fails with OOM,
    /// `on_release(ctx, bytes)` is invoked immediately before returning the error.
    pub fn createExternal(
        gpa: std.mem.Allocator,
        bytes: []const u8,
        on_release: ?ir.FontBufferReleaseFn,
        ctx: ?*anyopaque,
    ) !*SharedFontBytes {
        const node = gpa.create(SharedFontBytes) catch |err| {
            if (on_release) |cb| cb(ctx, bytes);
            return err;
        };
        node.* = .{
            .bytes = bytes,
            .ownership = .{ .external = .{ .gpa = gpa, .on_release = on_release, .ctx = ctx } },
        };
        return node;
    }

    pub fn retain(self: *SharedFontBytes) *SharedFontBytes {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *SharedFontBytes) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            switch (self.ownership) {
                .gpa_owned => |o| {
                    const gpa = o.gpa;
                    const slice = o.slice;
                    gpa.destroy(self);
                    gpa.free(slice);
                },
                .external => |e| {
                    const gpa = e.gpa;
                    const cb = e.on_release;
                    const ctx = e.ctx;
                    const bytes = self.bytes;
                    gpa.destroy(self);
                    if (cb) |f| f(ctx, bytes);
                },
            }
        }
    }
};

pub const SharedFontBlob = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    backing: *SharedFontBytes,
    bytes: []const u8,
    ttf: TtfFont,

    /// On error, does NOT take ownership of `owned_bytes` (caller must free it).
    pub fn createOwned(gpa: std.mem.Allocator, owned_bytes: []u8) !*SharedFontBlob {
        const parsed = try TtfFont.parse(owned_bytes);
        const node = try gpa.create(SharedFontBlob);
        errdefer gpa.destroy(node);
        const backing = try SharedFontBytes.createOwnedGpa(gpa, owned_bytes);
        var tf = parsed;
        tf.data = backing.bytes;
        node.* = .{
            .gpa = gpa,
            .backing = backing,
            .bytes = backing.bytes,
            .ttf = tf,
        };
        return node;
    }

    pub fn createFromSharedBytes(gpa: std.mem.Allocator, backing: *SharedFontBytes, face_index: u32) !*SharedFontBlob {
        const parsed = try TtfFont.parseFace(backing.bytes, face_index);
        const node = try gpa.create(SharedFontBlob);
        var tf = parsed;
        tf.data = backing.bytes;
        node.* = .{
            .gpa = gpa,
            .backing = backing.retain(),
            .bytes = backing.bytes,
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
            const backing = self.backing;
            gpa.destroy(self);
            backing.release();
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

pub const Win32Fs = if (builtin.target.os.tag == .windows) struct {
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
    pub extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    pub extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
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

pub const kWinSansPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "C:\\Windows\\Fonts\\tahoma.ttf",
};
pub const kWinMonoPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\consola.ttf",
    "C:\\Windows\\Fonts\\cour.ttf",
};
pub const kWinSerifPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\times.ttf",
    "C:\\Windows\\Fonts\\georgia.ttf",
};
pub const kWinCjkPaths = [_][]const u8{
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\simhei.ttf",
    "C:\\Windows\\Fonts\\simsun.ttc",
    "C:\\Windows\\Fonts\\YuGothR.ttc",
    "C:\\Windows\\Fonts\\malgun.ttf",
};

pub fn loadFirstSystemFont(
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

pub const kLinuxAndroidSansPaths = [_][]const u8{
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

pub const kLinuxHomeSansNames = [_][]const u8{
    "Inter-Regular.ttf",
    "NotoSans-Regular.ttf",
    "Roboto-Regular.ttf",
    "DejaVuSans.ttf",
};

pub const kLinuxAndroidMonoPaths = [_][]const u8{
    "/system/fonts/DroidSansMono.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
};

pub const kLinuxHomeMonoNames = [_][]const u8{
    "JetBrainsMono-Regular.ttf",
    "NotoSansMono-Regular.ttf",
    "DejaVuSansMono.ttf",
};

pub const kLinuxAndroidSerifPaths = [_][]const u8{
    "/system/fonts/NotoSerif-Regular.ttf",
    "/system/fonts/DroidSerif-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
};

pub const kLinuxAndroidCjkPaths = [_][]const u8{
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

pub const kLinuxHomeCjkNames = [_][]const u8{
    "NotoSansSC-Regular.ttf",
    "DroidSansFallbackFull.ttf",
    "wqy-microhei.ttc",
    "wqy-zenhei.ttc",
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

test "TtfFont parses post underline and OS/2 strikeout metrics with fallback" {
    const gpa = std.testing.allocator;
    const base_ttf = try buildMinimalTestTtf(gpa);
    defer gpa.free(base_ttf);

    const base_font = try TtfFont.parse(base_ttf);
    try std.testing.expect(!base_font.has_post_metrics);
    try std.testing.expect(!base_font.has_os2_strikeout);
    const fb_m = base_font.decorationMetrics(28.0, 22.0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), fb_m.underline_thickness, 1e-4);

    // Build a minimal SFNT wrapper adding 'post' (ul_pos=-100, ul_thick=60) and 'OS/2' (st_size=50, st_pos=325).
    const orig_n = std.mem.readInt(u16, base_ttf[4..6], .big);
    const new_n = orig_n + 2;
    const delta_hdr: u32 = 32;
    var post: [12]u8 = @splat(0);
    std.mem.writeInt(i16, post[8..10], -100, .big);
    std.mem.writeInt(i16, post[10..12], 60, .big);
    var os2: [32]u8 = @splat(0);
    std.mem.writeInt(i16, os2[26..28], 50, .big);
    std.mem.writeInt(i16, os2[28..30], 325, .big);

    var patched: std.ArrayListUnmanaged(u8) = .empty;
    defer patched.deinit(gpa);
    try patched.appendSlice(gpa, base_ttf[0..12]);
    std.mem.writeInt(u16, patched.items[4..6], new_n, .big);

    var ti: usize = 0;
    while (ti < orig_n) : (ti += 1) {
        const rec_off = 12 + ti * 16;
        try patched.appendSlice(gpa, base_ttf[rec_off .. rec_off + 16]);
        const new_rec = patched.items[patched.items.len - 16 ..];
        const old_off = std.mem.readInt(u32, new_rec[8..12], .big);
        std.mem.writeInt(u32, new_rec[8..12], old_off + delta_hdr, .big);
    }
    const post_off: u32 = @intCast(base_ttf.len + delta_hdr);
    const os2_off: u32 = post_off + 12;
    for ([_]struct { tag: *const [4]u8, off: u32, len: u32 }{
        .{ .tag = "OS/2", .off = os2_off, .len = 32 },
        .{ .tag = "post", .off = post_off, .len = 12 },
    }) |extra| {
        try patched.appendSlice(gpa, extra.tag);
        try patched.appendNTimes(gpa, 0, 4);
        var buf4: [4]u8 = undefined;
        std.mem.writeInt(u32, &buf4, extra.off, .big);
        try patched.appendSlice(gpa, &buf4);
        std.mem.writeInt(u32, &buf4, extra.len, .big);
        try patched.appendSlice(gpa, &buf4);
    }
    try patched.appendSlice(gpa, base_ttf[12 + @as(usize, orig_n) * 16 ..]);
    try patched.appendSlice(gpa, &post);
    try patched.appendSlice(gpa, &os2);

    const parsed = try TtfFont.parse(patched.items);
    try std.testing.expect(parsed.has_post_metrics);
    try std.testing.expect(parsed.has_os2_strikeout);
    const dm = parsed.decorationMetrics(20.0, 16.0);
    // 20 / 1000 = 0.02: ul_thick = 60*0.02 = 1.2; ul_offset = 100*0.02 + 0.6 = 2.6;
    // st_thick = 50*0.02 = 1.0; st_offset = 325*0.02 - 0.5 = 6.0.
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), dm.underline_thickness, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.6), dm.underline_offset, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dm.strikeout_thickness, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), dm.strikeout_offset, 1e-4);
}

pub const TestTtfMetaOpts = struct {
    family: []const u8 = "",
    typo_family: []const u8 = "",
    weight: u16 = 400,
    italic: bool = false,
    advance_w: u16 = 640,
    mac_roman_only: bool = false,
    use_head_mac_style_only: bool = false,
};

fn buildNameTable(gpa: std.mem.Allocator, opts: TestTtfMetaOpts) ![]u8 {
    var recs: std.ArrayListUnmanaged(u8) = .empty;
    defer recs.deinit(gpa);
    var strs: std.ArrayListUnmanaged(u8) = .empty;
    defer strs.deinit(gpa);

    const addRec = struct {
        fn run(
            r: *std.ArrayListUnmanaged(u8),
            s: *std.ArrayListUnmanaged(u8),
            a: std.mem.Allocator,
            pid: u16,
            eid: u16,
            lid: u16,
            nid: u16,
            text: []const u8,
            utf16: bool,
        ) !void {
            const soff: u16 = @intCast(s.items.len);
            if (utf16) {
                for (text) |b| {
                    var tmp: [2]u8 = undefined;
                    std.mem.writeInt(u16, &tmp, b, .big);
                    try s.appendSlice(a, &tmp);
                }
            } else {
                try s.appendSlice(a, text);
            }
            const slen: u16 = @intCast(s.items.len - soff);
            const vals = [_]u16{ pid, eid, lid, nid, slen, soff };
            for (vals) |v| {
                var tmp: [2]u8 = undefined;
                std.mem.writeInt(u16, &tmp, v, .big);
                try r.appendSlice(a, &tmp);
            }
        }
    }.run;

    var count: u16 = 0;
    if (opts.family.len > 0) {
        if (opts.mac_roman_only) {
            try addRec(&recs, &strs, gpa, 1, 0, 0, 1, opts.family, false);
        } else {
            try addRec(&recs, &strs, gpa, 3, 1, 0x0409, 1, opts.family, true);
        }
        count += 1;
    }
    if (opts.typo_family.len > 0) {
        try addRec(&recs, &strs, gpa, 3, 1, 0x0409, 16, opts.typo_family, true);
        count += 1;
    }

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);
    const hdr = [_]u16{ 0, count, @intCast(6 + recs.items.len) };
    for (hdr) |v| {
        var tmp: [2]u8 = undefined;
        std.mem.writeInt(u16, &tmp, v, .big);
        try out.appendSlice(gpa, &tmp);
    }
    try out.appendSlice(gpa, recs.items);
    try out.appendSlice(gpa, strs.items);
    return out.toOwnedSlice(gpa);
}

/// Builds a valid SFNT TrueType test font with controllable `advance_w`, `weight`,
/// `italic`, and `name` records (`OS/2` + `name` or `head.macStyle`-only fallback).
pub fn buildTestTtfWithMeta(gpa: std.mem.Allocator, opts: TestTtfMetaOpts) ![]u8 {
    const base_ttf = try buildMinimalTestTtf(gpa);
    defer gpa.free(base_ttf);

    const orig_n = std.mem.readInt(u16, base_ttf[4..6], .big);
    const TableSlice = struct { tag: [4]u8, bytes: []const u8 };
    var tables: std.ArrayListUnmanaged(TableSlice) = .empty;
    defer tables.deinit(gpa);

    var hmtx_copy: ?[]u8 = null;
    defer if (hmtx_copy) |h| gpa.free(h);
    var head_copy: ?[]u8 = null;
    defer if (head_copy) |h| gpa.free(h);

    var ti: usize = 0;
    while (ti < orig_n) : (ti += 1) {
        const rec = 12 + ti * 16;
        var tag: [4]u8 = undefined;
        @memcpy(&tag, base_ttf[rec .. rec + 4]);
        const off = std.mem.readInt(u32, base_ttf[rec + 8 ..][0..4], .big);
        const len = std.mem.readInt(u32, base_ttf[rec + 12 ..][0..4], .big);
        var bytes = base_ttf[off .. off + len];
        if (std.mem.eql(u8, &tag, "hmtx")) {
            const hc = try gpa.dupe(u8, bytes);
            hmtx_copy = hc;
            // Glyph 1 ('A') advance width at offset 4.
            if (hc.len >= 6) std.mem.writeInt(u16, hc[4..6], opts.advance_w, .big);
            bytes = hc;
        } else if (std.mem.eql(u8, &tag, "head") and opts.use_head_mac_style_only) {
            const hc = try gpa.dupe(u8, bytes);
            head_copy = hc;
            var mac: u16 = 0;
            if (opts.weight >= 600) mac |= 0x0001;
            if (opts.italic) mac |= 0x0002;
            if (hc.len >= 46) std.mem.writeInt(u16, hc[44..46], mac, .big);
            bytes = hc;
        }
        try tables.append(gpa, .{ .tag = tag, .bytes = bytes });
    }

    var os2_buf: [68]u8 = @splat(0);
    if (!opts.use_head_mac_style_only) {
        std.mem.writeInt(u16, os2_buf[0..2], 2, .big); // version 2
        std.mem.writeInt(u16, os2_buf[4..6], opts.weight, .big);
        std.mem.writeInt(u16, os2_buf[6..8], 5, .big); // medium width
        const fs_sel: u16 = if (opts.italic) 0x0001 else if (opts.weight >= 600) 0x0020 else 0x0040;
        std.mem.writeInt(u16, os2_buf[62..64], fs_sel, .big);
        try tables.append(gpa, .{ .tag = "OS/2".*, .bytes = &os2_buf });
    }

    var name_bytes: ?[]u8 = null;
    defer if (name_bytes) |nb| gpa.free(nb);
    if (opts.family.len > 0 or opts.typo_family.len > 0) {
        const nb = try buildNameTable(gpa, opts);
        name_bytes = nb;
        try tables.append(gpa, .{ .tag = "name".*, .bytes = nb });
    }

    std.sort.insertion(TableSlice, tables.items, {}, struct {
        fn less(_: void, a: TableSlice, b: TableSlice) bool {
            return std.mem.order(u8, &a.tag, &b.tag) == .lt;
        }
    }.less);

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);
    const putU16 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u16) !void {
            var tmp: [2]u8 = undefined;
            std.mem.writeInt(u16, &tmp, v, .big);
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

    try putU32(&out, gpa, 0x00010000);
    try putU16(&out, gpa, @intCast(tables.items.len));
    try putU16(&out, gpa, 64);
    try putU16(&out, gpa, 2);
    try putU16(&out, gpa, 48);

    var running_off: u32 = 12 + @as(u32, @intCast(tables.items.len)) * 16;
    for (tables.items) |t| {
        try out.appendSlice(gpa, &t.tag);
        try putU32(&out, gpa, 0);
        try putU32(&out, gpa, running_off);
        try putU32(&out, gpa, @intCast(t.bytes.len));
        running_off += @intCast((t.bytes.len + 3) & ~@as(usize, 3));
    }
    for (tables.items) |t| {
        try out.appendSlice(gpa, t.bytes);
        while ((out.items.len & 3) != 0) try out.append(gpa, 0);
    }
    return out.toOwnedSlice(gpa);
}

/// Packs two standalone TTF binaries into a valid 2-face TrueType Collection (`'ttcf'`).
pub fn buildTestTtc2Faces(gpa: std.mem.Allocator, face0: []const u8, face1: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);
    const putU32 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, v, .big);
            try b.appendSlice(a, &tmp);
        }
    }.run;

    const n0 = std.mem.readInt(u16, face0[4..6], .big);
    const n1 = std.mem.readInt(u16, face1[4..6], .big);
    const dir0_off: u32 = 20; // 12B ttcf header + 2 * 4B offsets
    const dir1_off: u32 = dir0_off + 12 + @as(u32, n0) * 16;
    const data0_off: u32 = dir1_off + 12 + @as(u32, n1) * 16;
    const f0_payload = face0[12 + @as(usize, n0) * 16 ..];
    const f1_payload = face1[12 + @as(usize, n1) * 16 ..];
    const data1_off: u32 = data0_off + @as(u32, @intCast(f0_payload.len));

    try out.appendSlice(gpa, "ttcf");
    try putU32(&out, gpa, 0x00010000);
    try putU32(&out, gpa, 2);
    try putU32(&out, gpa, dir0_off);
    try putU32(&out, gpa, dir1_off);

    // Directory 0 with rebased table offsets
    try out.appendSlice(gpa, face0[0..12]);
    const base0: u32 = 12 + @as(u32, n0) * 16;
    for (0..n0) |i| {
        const rec = 12 + i * 16;
        try out.appendSlice(gpa, face0[rec .. rec + 16]);
        const dst = out.items[out.items.len - 16 ..];
        const old_off = std.mem.readInt(u32, dst[8..12], .big);
        std.mem.writeInt(u32, dst[8..12], data0_off + (old_off - base0), .big);
    }
    // Directory 1 with rebased table offsets
    try out.appendSlice(gpa, face1[0..12]);
    const base1: u32 = 12 + @as(u32, n1) * 16;
    for (0..n1) |i| {
        const rec = 12 + i * 16;
        try out.appendSlice(gpa, face1[rec .. rec + 16]);
        const dst = out.items[out.items.len - 16 ..];
        const old_off = std.mem.readInt(u32, dst[8..12], .big);
        std.mem.writeInt(u32, dst[8..12], data1_off + (old_off - base1), .big);
    }
    try out.appendSlice(gpa, f0_payload);
    try out.appendSlice(gpa, f1_payload);
    return out.toOwnedSlice(gpa);
}

test "Issue #46: parseFaceMeta extracts OS/2 weight/italic, head.macStyle fallback, name ID 16 > ID 1, Mac Roman & TTC faces" {
    const gpa = std.testing.allocator;

    const f_typo = try buildTestTtfWithMeta(gpa, .{
        .family = "LegacyFam",
        .typo_family = "TypoFam",
        .weight = 700,
        .italic = true,
        .advance_w = 800,
    });
    defer gpa.free(f_typo);
    try std.testing.expectEqual(@as(u32, 1), TtfFont.faceCount(f_typo));
    const m1 = try TtfFont.parseFaceMeta(f_typo, 0);
    try std.testing.expectEqualStrings("TypoFam", m1.family());
    try std.testing.expectEqual(ir.FontWeight.w700, m1.weight);
    try std.testing.expectEqual(ir.FontStyle.italic, m1.style);

    const f_mac = try buildTestTtfWithMeta(gpa, .{
        .family = "MacFam",
        .weight = 700,
        .italic = true,
        .mac_roman_only = true,
        .use_head_mac_style_only = true,
    });
    defer gpa.free(f_mac);
    const m2 = try TtfFont.parseFaceMeta(f_mac, 0);
    try std.testing.expectEqualStrings("MacFam", m2.family());
    try std.testing.expectEqual(ir.FontWeight.w700, m2.weight);
    try std.testing.expectEqual(ir.FontStyle.italic, m2.style);

    const f0 = try buildTestTtfWithMeta(gpa, .{ .family = "TtcZero", .weight = 400, .advance_w = 500 });
    defer gpa.free(f0);
    const f1 = try buildTestTtfWithMeta(gpa, .{ .family = "TtcOne", .weight = 700, .advance_w = 800 });
    defer gpa.free(f1);
    const ttc = try buildTestTtc2Faces(gpa, f0, f1);
    defer gpa.free(ttc);
    try std.testing.expectEqual(@as(u32, 2), TtfFont.faceCount(ttc));
    const mt0 = try TtfFont.parseFaceMeta(ttc, 0);
    const mt1 = try TtfFont.parseFaceMeta(ttc, 1);
    try std.testing.expectEqualStrings("TtcZero", mt0.family());
    try std.testing.expectEqual(ir.FontWeight.w400, mt0.weight);
    try std.testing.expectEqualStrings("TtcOne", mt1.family());
    try std.testing.expectEqual(ir.FontWeight.w700, mt1.weight);
    try std.testing.expectError(error.InvalidFontData, TtfFont.parseFaceMeta(ttc, 2));
}

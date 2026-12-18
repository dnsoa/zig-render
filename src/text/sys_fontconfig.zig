//! Headerless runtime OS font discovery on Linux (`dlopen("libfontconfig.so.1")`)
//! and Android (`dlopen("libandroid.so")` NDK `ASystemFontIterator`), with static
//! filesystem path scanning as a fallback. Zero link-time C header or library deps.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../core/ir.zig");
const types = @import("types.zig");
const ttf = @import("ttf.zig");

pub const MatchedFontPath = struct {
    path: []u8,
    face_index: u32,
};

const is_linux_desktop = builtin.target.os.tag == .linux and builtin.target.abi != .android;
const is_android = builtin.target.abi == .android;
const can_dlopen = builtin.link_libc and (is_linux_desktop or is_android);

const dl_c = if (can_dlopen) struct {
    const RTLD_LAZY: c_int = 1;
    extern fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
    extern fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
    extern fn dlclose(handle: ?*anyopaque) c_int;
} else struct {};

const FcFns = struct {
    FcInitLoadConfigAndFonts: *const fn () callconv(.c) ?*anyopaque,
    FcConfigGetCurrent: *const fn () callconv(.c) ?*anyopaque,
    FcPatternCreate: *const fn () callconv(.c) ?*anyopaque,
    FcPatternDestroy: *const fn (*anyopaque) callconv(.c) void,
    FcPatternAddString: *const fn (*anyopaque, [*:0]const u8, [*:0]const u8) callconv(.c) c_int,
    FcPatternAddInteger: *const fn (*anyopaque, [*:0]const u8, c_int) callconv(.c) c_int,
    FcPatternAddCharSet: *const fn (*anyopaque, [*:0]const u8, *anyopaque) callconv(.c) c_int,
    FcCharSetCreate: *const fn () callconv(.c) ?*anyopaque,
    FcCharSetAddChar: *const fn (*anyopaque, u32) callconv(.c) c_int,
    FcCharSetDestroy: *const fn (*anyopaque) callconv(.c) void,
    FcConfigSubstitute: *const fn (?*anyopaque, *anyopaque, c_int) callconv(.c) c_int,
    FcDefaultSubstitute: *const fn (*anyopaque) callconv(.c) void,
    FcFontMatch: *const fn (?*anyopaque, *anyopaque, *c_int) callconv(.c) ?*anyopaque,
    FcPatternGetString: *const fn (*anyopaque, [*:0]const u8, c_int, *?[*:0]const u8) callconv(.c) c_int,
    FcPatternGetInteger: *const fn (*anyopaque, [*:0]const u8, c_int, *c_int) callconv(.c) c_int,
};

var g_sys_mu: types.AtomicSpinLock = .{};
var g_fc_state: u8 = 0; // 0 = uninit, 1 = ok, 2 = unavailable
var g_fc_fns: FcFns = undefined;
var g_fc_cfg: ?*anyopaque = null;

fn loadFontconfigLocked() ?*const FcFns {
    if (comptime !(can_dlopen and is_linux_desktop)) return null;
    if (g_fc_state == 1) return &g_fc_fns;
    if (g_fc_state == 2) return null;

    const handle = dl_c.dlopen("libfontconfig.so.1", dl_c.RTLD_LAZY) orelse {
        g_fc_state = 2;
        return null;
    };
    const loadSym = struct {
        fn get(h: *anyopaque, comptime T: type, sym: [*:0]const u8) ?T {
            const raw = dl_c.dlsym(h, sym) orelse return null;
            return @ptrCast(@alignCast(raw));
        }
    }.get;

    g_fc_fns = .{
        .FcInitLoadConfigAndFonts = loadSym(handle, @TypeOf(g_fc_fns.FcInitLoadConfigAndFonts), "FcInitLoadConfigAndFonts") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcConfigGetCurrent = loadSym(handle, @TypeOf(g_fc_fns.FcConfigGetCurrent), "FcConfigGetCurrent") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternCreate = loadSym(handle, @TypeOf(g_fc_fns.FcPatternCreate), "FcPatternCreate") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternDestroy = loadSym(handle, @TypeOf(g_fc_fns.FcPatternDestroy), "FcPatternDestroy") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternAddString = loadSym(handle, @TypeOf(g_fc_fns.FcPatternAddString), "FcPatternAddString") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternAddInteger = loadSym(handle, @TypeOf(g_fc_fns.FcPatternAddInteger), "FcPatternAddInteger") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternAddCharSet = loadSym(handle, @TypeOf(g_fc_fns.FcPatternAddCharSet), "FcPatternAddCharSet") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcCharSetCreate = loadSym(handle, @TypeOf(g_fc_fns.FcCharSetCreate), "FcCharSetCreate") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcCharSetAddChar = loadSym(handle, @TypeOf(g_fc_fns.FcCharSetAddChar), "FcCharSetAddChar") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcCharSetDestroy = loadSym(handle, @TypeOf(g_fc_fns.FcCharSetDestroy), "FcCharSetDestroy") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcConfigSubstitute = loadSym(handle, @TypeOf(g_fc_fns.FcConfigSubstitute), "FcConfigSubstitute") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcDefaultSubstitute = loadSym(handle, @TypeOf(g_fc_fns.FcDefaultSubstitute), "FcDefaultSubstitute") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcFontMatch = loadSym(handle, @TypeOf(g_fc_fns.FcFontMatch), "FcFontMatch") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternGetString = loadSym(handle, @TypeOf(g_fc_fns.FcPatternGetString), "FcPatternGetString") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
        .FcPatternGetInteger = loadSym(handle, @TypeOf(g_fc_fns.FcPatternGetInteger), "FcPatternGetInteger") orelse {
            _ = dl_c.dlclose(handle);
            g_fc_state = 2;
            return null;
        },
    };
    g_fc_cfg = g_fc_fns.FcConfigGetCurrent() orelse g_fc_fns.FcInitLoadConfigAndFonts();
    g_fc_state = 1;
    return &g_fc_fns;
}

fn mapFcWeight(weight: ir.FontWeight) c_int {
    return switch (weight) {
        .w100 => 0,
        .w200 => 40,
        .w300 => 50,
        .w400 => 80,
        .w500 => 100,
        .w600 => 180,
        .w700 => 200,
        .w800 => 205,
        .w900 => 210,
    };
}

fn matchViaFontconfig(
    gpa: std.mem.Allocator,
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    cluster_cp: ?u21,
    prefer_emoji: bool,
) ?MatchedFontPath {
    if (comptime !(can_dlopen and is_linux_desktop)) return null;
    g_sys_mu.lock();
    defer g_sys_mu.unlock();
    const fc = loadFontconfigLocked() orelse return null;
    const pat = fc.FcPatternCreate() orelse return null;
    defer fc.FcPatternDestroy(pat);

    var fam_buf: [256]u8 = undefined;
    const fam_src = if (prefer_emoji) "emoji" else if (family.len > 0) family else "sans-serif";
    const fam_len = @min(fam_src.len, fam_buf.len - 1);
    @memcpy(fam_buf[0..fam_len], fam_src[0..fam_len]);
    fam_buf[fam_len] = 0;
    _ = fc.FcPatternAddString(pat, "family", fam_buf[0..fam_len :0].ptr);
    _ = fc.FcPatternAddInteger(pat, "weight", mapFcWeight(weight));
    _ = fc.FcPatternAddInteger(pat, "slant", if (italic) 110 else 0);

    if (locale.len > 0) {
        var loc_buf: [64]u8 = undefined;
        const loc_len = @min(locale.len, loc_buf.len - 1);
        @memcpy(loc_buf[0..loc_len], locale[0..loc_len]);
        loc_buf[loc_len] = 0;
        _ = fc.FcPatternAddString(pat, "lang", loc_buf[0..loc_len :0].ptr);
    }

    var cs_opt: ?*anyopaque = null;
    defer if (cs_opt) |cs| fc.FcCharSetDestroy(cs);
    if (cluster_cp) |cp| {
        if (fc.FcCharSetCreate()) |cs| {
            _ = fc.FcCharSetAddChar(cs, @intCast(cp));
            _ = fc.FcPatternAddCharSet(pat, "charset", cs);
            cs_opt = cs;
        }
    }

    _ = fc.FcConfigSubstitute(g_fc_cfg, pat, 0);
    fc.FcDefaultSubstitute(pat);

    var res: c_int = 0;
    const matched = fc.FcFontMatch(g_fc_cfg, pat, &res) orelse return null;
    defer fc.FcPatternDestroy(matched);

    var file_c: ?[*:0]const u8 = null;
    if (fc.FcPatternGetString(matched, "file", 0, &file_c) != 0 or file_c == null) return null;
    var face_idx: c_int = 0;
    _ = fc.FcPatternGetInteger(matched, "index", 0, &face_idx);

    const file_slice = std.mem.span(file_c.?);
    if (!looksLikeSupportedSfntFile(file_slice)) return null;
    const owned = gpa.dupe(u8, file_slice) catch return null;
    return .{
        .path = owned,
        .face_index = if (face_idx >= 0) @intCast(face_idx) else 0,
    };
}

pub const SfntProbe = struct {
    valid: bool = false,
    has_color: bool = false,
    has_glyph: bool = false,
};

fn sfntReadU16(buf: []const u8, off: usize) ?u16 {
    if (off + 2 > buf.len) return null;
    return std.mem.readInt(u16, buf[off..][0..2], .big);
}

fn sfntReadU32(buf: []const u8, off: usize) ?u32 {
    if (off + 4 > buf.len) return null;
    return std.mem.readInt(u32, buf[off..][0..4], .big);
}

const SfntDirInfo = struct {
    valid: bool = false,
    has_color: bool = false,
    cmap_off: u32 = 0,
    cmap_len: u32 = 0,
};

fn sfntParseDir(hdr: []const u8, face_index: u32) SfntDirInfo {
    var out: SfntDirInfo = .{};
    const top = sfntReadU32(hdr, 0) orelse return out;
    var face_off: usize = 0;
    if (top == 0x74746366) { // 'ttcf'
        const num_fonts = sfntReadU32(hdr, 8) orelse return out;
        if (num_fonts == 0) return out;
        const idx = @min(face_index, num_fonts - 1);
        face_off = sfntReadU32(hdr, 12 + @as(usize, idx) * 4) orelse return out;
    } else if (top != 0x00010000 and top != 0x74727565 and top != 0x4F54544F) {
        return out;
    }

    const sfnt_tag = sfntReadU32(hdr, face_off) orelse return out;
    if (sfnt_tag != 0x00010000 and sfnt_tag != 0x74727565 and sfnt_tag != 0x4F54544F) return out;
    const num_tables = sfntReadU16(hdr, face_off + 4) orelse return out;
    if (num_tables == 0) return out;

    out.valid = true;
    const tbl_base = face_off + 12;
    for (0..num_tables) |ti| {
        const rec = tbl_base + ti * 16;
        if (rec + 16 > hdr.len) break;
        const tag = sfntReadU32(hdr, rec) orelse break;
        const off = sfntReadU32(hdr, rec + 8) orelse break;
        const len = sfntReadU32(hdr, rec + 12) orelse break;
        if (tag == 0x636D6170) { // 'cmap'
            out.cmap_off = off;
            out.cmap_len = len;
        } else if (tag == 0x43424454 or tag == 0x434F4C52 or tag == 0x73626978) { // 'CBDT'/'COLR'/'sbix'
            out.has_color = true;
        }
    }
    return out;
}

fn sfntLookupCmapFormat4(sub: []const u8, cp: u21) bool {
    if (cp > 0xFFFF or sub.len < 16) return false;
    const cp16: u16 = @intCast(cp);
    const seg_count_x2 = sfntReadU16(sub, 6) orelse return false;
    if (seg_count_x2 == 0 or (seg_count_x2 & 1) != 0) return false;
    const seg_count: usize = seg_count_x2 / 2;
    const end_off: usize = 14;
    const start_off: usize = end_off + seg_count_x2 + 2;
    const delta_off: usize = start_off + seg_count_x2;
    const range_off: usize = delta_off + seg_count_x2;
    if (range_off + seg_count_x2 > sub.len) return false;

    var lo: usize = 0;
    var hi: usize = seg_count;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const ec = sfntReadU16(sub, end_off + mid * 2) orelse return false;
        if (ec < cp16) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= seg_count) return false;
    const sc = sfntReadU16(sub, start_off + lo * 2) orelse return false;
    if (cp16 < sc) return false;
    const id_delta = sfntReadU16(sub, delta_off + lo * 2) orelse return false;
    const ro_pos = range_off + lo * 2;
    const id_range = sfntReadU16(sub, ro_pos) orelse return false;
    if (id_range == 0) {
        return ((cp16 +% id_delta) != 0);
    }
    const g_pos = ro_pos + id_range + @as(usize, cp16 - sc) * 2;
    const raw_g = sfntReadU16(sub, g_pos) orelse return false;
    if (raw_g == 0) return false;
    return ((raw_g +% id_delta) != 0);
}

fn sfntLookupCmapFormat12(sub: []const u8, cp: u21) bool {
    if (sub.len < 16) return false;
    const num_groups = sfntReadU32(sub, 12) orelse return false;
    const cp32: u32 = @intCast(cp);
    var lo: usize = 0;
    var hi: usize = @min(@as(usize, num_groups), (sub.len - 16) / 12);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const goff = 16 + mid * 12;
        const end_c = sfntReadU32(sub, goff + 4) orelse return false;
        if (end_c < cp32) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= @min(@as(usize, num_groups), (sub.len - 16) / 12)) return false;
    const goff = 16 + lo * 12;
    const start_c = sfntReadU32(sub, goff) orelse return false;
    if (cp32 < start_c) return false;
    const start_g = sfntReadU32(sub, goff + 8) orelse return false;
    return (start_g +% (cp32 - start_c)) != 0;
}

fn sfntLookupCmap(cmap: []const u8, cp: u21) bool {
    const n_sub = sfntReadU16(cmap, 2) orelse return false;
    var best_f12: ?usize = null;
    var best_f4: ?usize = null;
    for (0..n_sub) |i| {
        const rec = 4 + i * 8;
        if (rec + 8 > cmap.len) break;
        const plat = sfntReadU16(cmap, rec) orelse break;
        const enc = sfntReadU16(cmap, rec + 2) orelse break;
        const sub_off = sfntReadU32(cmap, rec + 4) orelse break;
        if (sub_off >= cmap.len) continue;
        const is_unicode = (plat == 0) or (plat == 3 and (enc == 1 or enc == 10));
        if (!is_unicode) continue;
        const fmt = sfntReadU16(cmap, sub_off) orelse continue;
        if (fmt == 12) best_f12 = sub_off;
        if (fmt == 4 and best_f4 == null) best_f4 = sub_off;
    }
    if (best_f12) |off| return sfntLookupCmapFormat12(cmap[off..], cp);
    if (best_f4) |off| return sfntLookupCmapFormat4(cmap[off..], cp);
    return false;
}

pub fn sfntProbeCoverageBytes(data: []const u8, face_index: u32, cp: ?u21) SfntProbe {
    const dir = sfntParseDir(data, face_index);
    if (!dir.valid) return .{};
    var has_g = (cp == null);
    if (cp) |target_cp| {
        if (dir.cmap_len > 0 and @as(usize, dir.cmap_off) + @as(usize, dir.cmap_len) <= data.len) {
            has_g = sfntLookupCmap(data[dir.cmap_off .. dir.cmap_off + dir.cmap_len], target_cp);
        }
    }
    return .{ .valid = true, .has_color = dir.has_color, .has_glyph = has_g };
}

fn preadAll(fd: std.posix.fd_t, buf: []u8, offset: usize) usize {
    if (comptime !can_dlopen) return 0;
    var got: usize = 0;
    while (got < buf.len) {
        const rc = std.c.pread(fd, buf.ptr + got, buf.len - got, @intCast(offset + got));
        if (rc <= 0) break;
        got += @intCast(rc);
    }
    return got;
}

fn probeSfntCoverage(gpa: std.mem.Allocator, path: []const u8, face_index: u32, cp: ?u21) SfntProbe {
    if (comptime !(ttf.is_posix_fs and can_dlopen)) return .{};
    const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return .{};
    defer std.Io.Threaded.closeFd(fd);

    var hdr: [4096]u8 = undefined;
    const hdr_len = preadAll(fd, &hdr, 0);
    const dir = sfntParseDir(hdr[0..hdr_len], face_index);
    if (!dir.valid) return .{};

    var has_g = (cp == null);
    if (cp) |target_cp| {
        if (dir.cmap_len > 0 and dir.cmap_len <= 4 * 1024 * 1024) {
            var stack_cmap: [16384]u8 = undefined;
            if (dir.cmap_len <= stack_cmap.len) {
                const got = preadAll(fd, stack_cmap[0..dir.cmap_len], dir.cmap_off);
                if (got == dir.cmap_len) has_g = sfntLookupCmap(stack_cmap[0..got], target_cp);
            } else if (gpa.alloc(u8, dir.cmap_len)) |heap_cmap| {
                defer gpa.free(heap_cmap);
                const got = preadAll(fd, heap_cmap, dir.cmap_off);
                if (got == dir.cmap_len) has_g = sfntLookupCmap(heap_cmap[0..got], target_cp);
            } else |_| {}
        }
    }
    return .{ .valid = true, .has_color = dir.has_color, .has_glyph = has_g };
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn matchViaAndroidNdk(
    gpa: std.mem.Allocator,
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    cluster_cp: ?u21,
    prefer_emoji: bool,
) ?MatchedFontPath {
    if (comptime !(can_dlopen and is_android)) return null;
    const handle = dl_c.dlopen("libandroid.so", dl_c.RTLD_LAZY) orelse return null;
    defer _ = dl_c.dlclose(handle);

    const OpenFn = *const fn () callconv(.c) ?*anyopaque;
    const NextFn = *const fn (*anyopaque) callconv(.c) ?*anyopaque;
    const CloseIterFn = *const fn (*anyopaque) callconv(.c) void;
    const GetPathFn = *const fn (*anyopaque) callconv(.c) ?[*:0]const u8;
    const GetIndexFn = *const fn (*anyopaque) callconv(.c) c_int;
    const GetWeightFn = *const fn (*anyopaque) callconv(.c) u16;
    const IsItalicFn = *const fn (*anyopaque) callconv(.c) bool;
    const GetLocaleFn = *const fn (*anyopaque) callconv(.c) ?[*:0]const u8;
    const CloseFontFn = *const fn (*anyopaque) callconv(.c) void;

    const open_fn: OpenFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "ASystemFontIterator_open") orelse return null));
    const next_fn: NextFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "ASystemFontIterator_next") orelse return null));
    const close_iter: CloseIterFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "ASystemFontIterator_close") orelse return null));
    const get_path: GetPathFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "AFont_getFontFilePath") orelse return null));
    const get_idx: GetIndexFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "AFont_getCollectionIndex") orelse return null));
    const get_wt: GetWeightFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "AFont_getWeight") orelse return null));
    const is_it: IsItalicFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "AFont_isItalic") orelse return null));
    const get_loc: ?GetLocaleFn = if (dl_c.dlsym(handle, "AFont_getLocale")) |p| @ptrCast(@alignCast(p)) else null;
    const close_font: CloseFontFn = @ptrCast(@alignCast(dl_c.dlsym(handle, "AFont_close") orelse return null));

    const iter = open_fn() orelse return null;
    defer close_iter(iter);

    const want_mono = std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace");
    const want_serif = std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif");
    const want_explicit = family.len > 0 and !want_mono and !want_serif and
        !std.ascii.eqlIgnoreCase(family, "sans-serif") and
        !std.ascii.eqlIgnoreCase(family, "system-ui");

    const target_wt: i32 = @intCast(@backingInt(weight));
    var best_score: i32 = std.math.maxInt(i32);
    var best_path: [512]u8 = undefined;
    var best_len: usize = 0;
    var best_idx: u32 = 0;

    while (next_fn(iter)) |font| {
        defer close_font(font);
        const path_z = get_path(font) orelse continue;
        const path = std.mem.span(path_z);
        if (path.len == 0 or path.len >= best_path.len) continue;
        const idx_i = get_idx(font);
        const face_idx: u32 = if (idx_i >= 0) @intCast(idx_i) else 0;

        const probe = probeSfntCoverage(gpa, path, face_idx, cluster_cp);
        if (!probe.valid) continue;
        if (cluster_cp != null and !probe.has_glyph) continue;

        const base_name = std.fs.path.basename(path);
        const is_emoji_font = probe.has_color or containsAsciiIgnoreCase(base_name, "emoji");
        var score: i32 = @as(i32, @intCast(@abs(@as(i32, get_wt(font)) - target_wt)));
        if (is_it(font) != italic) score += 200;

        if (prefer_emoji) {
            score += if (is_emoji_font) -1000 else 800;
        } else if (is_emoji_font) {
            score += 400;
        }

        if (want_mono) {
            if (containsAsciiIgnoreCase(base_name, "mono")) score -= 350;
        } else if (want_serif) {
            if (containsAsciiIgnoreCase(base_name, "serif")) score -= 350;
        } else if (want_explicit) {
            if (containsAsciiIgnoreCase(base_name, family)) score -= 450;
        }

        if (locale.len > 0 and get_loc != null) {
            if (get_loc.?(font)) |flz| {
                const fl = std.mem.span(flz);
                if (fl.len > 0 and !std.ascii.startsWithIgnoreCase(fl, locale[0..@min(locale.len, 2)])) {
                    score += 500;
                }
            }
        }
        if (score < best_score) {
            best_score = score;
            @memcpy(best_path[0..path.len], path);
            best_len = path.len;
            best_idx = face_idx;
        }
    }

    if (best_len == 0) return null;
    const owned = gpa.dupe(u8, best_path[0..best_len]) catch return null;
    return .{ .path = owned, .face_index = best_idx };
}

fn looksLikeSupportedSfntFile(path: []const u8) bool {
    if (comptime !ttf.is_posix_fs) return false;
    const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return false;
    defer std.Io.Threaded.closeFd(fd);
    var hdr: [64]u8 = undefined;
    var n_tot: usize = 0;
    while (n_tot < hdr.len) {
        const n = std.posix.read(fd, hdr[n_tot..]) catch return false;
        if (n == 0) break;
        n_tot += n;
    }
    return ttf.TtfFont.looksLikeSfntHeader(hdr[0..n_tot]);
}

pub const kLinuxEmojiPaths = [_][]const u8{
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto-emoji/NotoColorEmoji.ttf",
    "/usr/share/fonts/truetype/ancient-scripts/Symbola_hint.ttf",
    "/system/fonts/NotoColorEmoji.ttf",
};

pub fn computeStyleFallbackKey(
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    prefer_emoji: bool,
) u64 {
    var hasher = std.hash.Wyhash.init(0x5359_5346_425F_4B45);
    for (family) |ch| {
        const lc = std.ascii.toLower(ch);
        hasher.update(&.{lc});
    }
    hasher.update(&.{0xFF});
    const w_val: u16 = @backingInt(weight);
    hasher.update(std.mem.asBytes(&w_val));
    hasher.update(&.{if (italic) @as(u8, 1) else @as(u8, 0)});
    hasher.update(&.{0xFE});
    for (locale) |ch| {
        const lc = std.ascii.toLower(ch);
        hasher.update(&.{lc});
    }
    hasher.update(&.{if (prefer_emoji) @as(u8, 1) else @as(u8, 0)});
    return hasher.final() | 1;
}

pub fn computeMatchCacheKey(
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    cluster_cp: ?u21,
    prefer_emoji: bool,
) u64 {
    const base_k = computeStyleFallbackKey(family, weight, italic, locale, prefer_emoji);
    var hasher = std.hash.Wyhash.init(base_k);
    const has_cp: u8 = if (cluster_cp != null) 1 else 0;
    const cp_u32: u32 = if (cluster_cp) |cp| @intCast(cp) else 0;
    hasher.update(&.{has_cp});
    hasher.update(std.mem.asBytes(&cp_u32));
    return hasher.final() | 1;
}

pub fn matchSystemFontPath(
    gpa: std.mem.Allocator,
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    cluster_cp: ?u21,
    prefer_emoji: bool,
) ?MatchedFontPath {
    if (matchViaFontconfig(gpa, family, weight, italic, locale, cluster_cp, prefer_emoji)) |m| {
        return m;
    }
    if (matchViaAndroidNdk(gpa, family, weight, italic, locale, cluster_cp, prefer_emoji)) |m| {
        return m;
    }
    if (comptime ttf.is_posix_fs) {
        if (prefer_emoji) {
            for (kLinuxEmojiPaths) |p| {
                if (looksLikeSupportedSfntFile(p)) {
                    const owned = gpa.dupe(u8, p) catch return null;
                    return .{ .path = owned, .face_index = 0 };
                }
            }
        }
        const candidates: []const []const u8 = if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace"))
            &ttf.kLinuxAndroidMonoPaths
        else if (std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif"))
            &ttf.kLinuxAndroidSerifPaths
        else if (cluster_cp != null and types.isCjkBreakable(cluster_cp.?))
            &ttf.kLinuxAndroidCjkPaths
        else
            &ttf.kLinuxAndroidSansPaths;
        for (candidates) |p| {
            if (looksLikeSupportedSfntFile(p)) {
                const owned = gpa.dupe(u8, p) catch return null;
                return .{ .path = owned, .face_index = 0 };
            }
        }
        if (builtin.target.os.tag == .macos) {
            const mac_fallback = if (prefer_emoji)
                "/System/Library/Fonts/Apple Color Emoji.ttc"
            else if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace"))
                "/System/Library/Fonts/SFNSMono.ttf"
            else if (cluster_cp != null and types.isCjkBreakable(cluster_cp.?))
                "/System/Library/Fonts/Hiragino Sans GB.ttc"
            else
                "/System/Library/Fonts/SFNS.ttf";
            if (looksLikeSupportedSfntFile(mac_fallback)) {
                const owned = gpa.dupe(u8, mac_fallback) catch return null;
                return .{ .path = owned, .face_index = 0 };
            }
        }
    }
    return null;
}

test "sfntProbeCoverageBytes: verifies cmap glyph coverage and color table detection on minimal TTF" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try @import("font.zig").buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const p_a = sfntProbeCoverageBytes(ttf_bytes, 0, 'A');
    try std.testing.expect(p_a.valid);
    try std.testing.expect(!p_a.has_color);
    try std.testing.expect(p_a.has_glyph);

    const p_cjk = sfntProbeCoverageBytes(ttf_bytes, 0, 0x4E2D);
    try std.testing.expect(p_cjk.valid);
    try std.testing.expect(!p_cjk.has_glyph);

    const p_bad = sfntProbeCoverageBytes("not-a-font", 0, 'A');
    try std.testing.expect(!p_bad.valid);
}

test "computeStyleFallbackKey & computeMatchCacheKey: case-insensitive family/locale and distinct dimensions" {
    const k1 = computeStyleFallbackKey("Sans-Serif", .w400, false, "zh-Hans", false);
    const k2 = computeStyleFallbackKey("sans-serif", .w400, false, "ZH-HANS", false);
    try std.testing.expectEqual(k1, k2);
    try std.testing.expect(k1 != computeStyleFallbackKey("sans-serif", .w700, false, "zh-Hans", false));
    try std.testing.expect(k1 != computeStyleFallbackKey("sans-serif", .w400, true, "zh-Hans", false));
    try std.testing.expect(k1 != computeStyleFallbackKey("sans-serif", .w400, false, "ja", false));
    try std.testing.expect(k1 != computeStyleFallbackKey("sans-serif", .w400, false, "zh-Hans", true));

    const m_null = computeMatchCacheKey("sans-serif", .w400, false, "zh-Hans", null, false);
    const m_zero = computeMatchCacheKey("sans-serif", .w400, false, "zh-Hans", 0, false);
    const m_cjk = computeMatchCacheKey("sans-serif", .w400, false, "zh-Hans", 0x4E2D, false);
    try std.testing.expect(m_null != m_zero);
    try std.testing.expect(m_zero != m_cjk);
}

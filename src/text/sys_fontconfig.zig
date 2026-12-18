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

fn matchViaAndroidNdk(
    gpa: std.mem.Allocator,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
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
        if (!looksLikeSupportedSfntFile(path)) continue;

        const w_diff = @abs(@as(i32, get_wt(font)) - target_wt);
        const i_pen: i32 = if (is_it(font) != italic) 200 else 0;
        var loc_pen: i32 = 0;
        if (locale.len > 0 and get_loc != null) {
            if (get_loc.?(font)) |flz| {
                const fl = std.mem.span(flz);
                if (!std.ascii.startsWithIgnoreCase(fl, locale[0..@min(locale.len, 2)])) {
                    loc_pen = 500;
                }
            }
        }
        const score = w_diff + i_pen + loc_pen;
        if (score < best_score) {
            best_score = score;
            @memcpy(best_path[0..path.len], path);
            best_len = path.len;
            const idx_i = get_idx(font);
            best_idx = if (idx_i >= 0) @intCast(idx_i) else 0;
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
    if (matchViaAndroidNdk(gpa, weight, italic, locale)) |m| {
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

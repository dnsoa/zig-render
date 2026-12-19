//! HarfBuzz + SheenBidi paragraph shaping, UAX #29 cluster-atomic font fallback,
//! variable-font / `.otf` synchronization, and post-wrap UAX #9 L1/L2 BiDi reordering.

const std = @import("std");
const ir = @import("../core/ir.zig");
const geom = @import("../core/geom.zig");
const types = @import("types.zig");
const ttf = @import("ttf.zig");
const ft = @import("freetype.zig");
const dwrite = @import("dwrite.zig");
const sys_fc = @import("sys_fontconfig.zig");
const unicode = @import("unicode.zig");
const layout = @import("layout.zig");

const win_dwrite = dwrite.win_dwrite;

pub const HB_DIRECTION_INVALID: c_uint = 0;
pub const HB_DIRECTION_LTR: c_uint = 4;
pub const HB_DIRECTION_RTL: c_uint = 5;

pub const HB_MEMORY_MODE_READONLY: c_uint = 1;
pub const HB_BUFFER_CLUSTER_LEVEL_MONOTONE_GRAPHEMES: c_uint = 0;
pub const HB_BUFFER_FLAG_BOT: c_uint = 0x1;
pub const HB_BUFFER_FLAG_EOT: c_uint = 0x2;

pub const SBStringEncodingUTF8: u32 = 0;
pub const SBLevelInvalid: u8 = 0xFF;
pub const SBLevelDefaultLTR: u8 = 0xFE;
pub const SBLevelDefaultRTL: u8 = 0xFD;

pub const hb_glyph_info_t = extern struct {
    codepoint: u32,
    mask: u32,
    cluster: u32,
    var1: u32,
    var2: u32,
};

pub const hb_glyph_position_t = extern struct {
    x_advance: i32,
    y_advance: i32,
    x_offset: i32,
    y_offset: i32,
    var_: u32,
};

pub const hb_feature_t = extern struct {
    tag: u32,
    value: u32,
    start: c_uint,
    end: c_uint,
};

pub const hb_variation_t = extern struct {
    tag: u32,
    value: f32,
};

pub const SBCodepointSequence = extern struct {
    stringEncoding: u32,
    stringBuffer: ?*const anyopaque,
    stringLength: usize,
};

const hb_destroy_func_t = ?*const fn (?*anyopaque) callconv(.c) void;
const hb_reference_table_func_t = ?*const fn (?*anyopaque, u32, ?*anyopaque) callconv(.c) ?*anyopaque;

const hb_c = if (types.use_harfbuzz) struct {
    extern fn hb_blob_create(
        data: ?[*]const u8,
        length: c_uint,
        mode: c_uint,
        user_data: ?*anyopaque,
        destroy: hb_destroy_func_t,
    ) ?*anyopaque;
    extern fn hb_blob_destroy(blob: ?*anyopaque) void;
    extern fn hb_face_create(blob: ?*anyopaque, index: c_uint) ?*anyopaque;
    extern fn hb_face_create_for_tables(
        reference_table_func: hb_reference_table_func_t,
        user_data: ?*anyopaque,
        destroy: hb_destroy_func_t,
    ) ?*anyopaque;
    extern fn hb_face_reference(face: ?*anyopaque) ?*anyopaque;
    extern fn hb_face_destroy(face: ?*anyopaque) void;
    extern fn hb_font_create(face: ?*anyopaque) ?*anyopaque;
    extern fn hb_font_destroy(font: ?*anyopaque) void;
    extern fn hb_font_set_scale(font: ?*anyopaque, x_scale: c_int, y_scale: c_int) void;
    extern fn hb_font_set_ptem(font: ?*anyopaque, ptem: f32) void;
    extern fn hb_font_set_variations(font: ?*anyopaque, variations: ?[*]const hb_variation_t, variations_length: c_uint) void;
    extern fn hb_ot_font_set_funcs(font: ?*anyopaque) void;
    extern fn hb_buffer_create() ?*anyopaque;
    extern fn hb_buffer_destroy(buffer: ?*anyopaque) void;
    extern fn hb_buffer_reset(buffer: ?*anyopaque) void;
    extern fn hb_buffer_set_direction(buffer: ?*anyopaque, direction: c_uint) void;
    extern fn hb_buffer_set_script(buffer: ?*anyopaque, script: u32) void;
    extern fn hb_buffer_set_language(buffer: ?*anyopaque, language: ?*anyopaque) void;
    extern fn hb_buffer_set_flags(buffer: ?*anyopaque, flags: c_uint) void;
    extern fn hb_buffer_set_cluster_level(buffer: ?*anyopaque, cluster_level: c_uint) void;
    extern fn hb_buffer_guess_segment_properties(buffer: ?*anyopaque) void;
    extern fn hb_unicode_funcs_get_default() ?*anyopaque;
    extern fn hb_unicode_script(ufuncs: ?*anyopaque, unicode: u32) u32;
    extern fn hb_buffer_add_utf8(
        buffer: ?*anyopaque,
        text: [*]const u8,
        text_length: c_int,
        item_offset: c_uint,
        item_length: c_int,
    ) void;
    extern fn hb_buffer_get_length(buffer: ?*anyopaque) c_uint;
    extern fn hb_buffer_get_glyph_infos(buffer: ?*anyopaque, length: ?*c_uint) ?[*]const hb_glyph_info_t;
    extern fn hb_buffer_get_glyph_positions(buffer: ?*anyopaque, length: ?*c_uint) ?[*]const hb_glyph_position_t;
    extern fn hb_shape(font: ?*anyopaque, buffer: ?*anyopaque, features: ?[*]const hb_feature_t, num_features: c_uint) void;
    extern fn hb_language_from_string(str: [*]const u8, len: c_int) ?*anyopaque;

    extern fn SBAlgorithmCreate(codepointSequence: *const SBCodepointSequence) ?*anyopaque;
    extern fn SBAlgorithmRelease(algorithm: ?*anyopaque) void;
    extern fn SBAlgorithmCreateParagraph(
        algorithm: ?*anyopaque,
        paragraphOffset: usize,
        suggestedLength: usize,
        baseLevel: u8,
    ) ?*anyopaque;
    extern fn SBParagraphRelease(paragraph: ?*anyopaque) void;
    extern fn SBParagraphGetBaseLevel(paragraph: ?*anyopaque) u8;
    extern fn SBParagraphGetLevelsPtr(paragraph: ?*anyopaque) ?[*]const u8;
} else struct {};

pub const MemoryFontRef = struct {
    stable_id: u64,
    alias: []const u8,
    weight: ir.FontWeight = .w400,
    style: ir.FontStyle = .normal,
    face_index: u32 = 0,
    shared_ttf: ?*ttf.SharedFontBlob,
    apple_cgfont: ?*anyopaque,
    dw_blob: ?*win_dwrite.DwMemBlob,
    dw_face: ?*anyopaque,
    ft_face: ?*ft.FtFace,
    hb_face: ?*anyopaque,
};

/// CSS Fonts Level 4 §5.2 matching score (lower is better; 0 is an exact match).
/// Style mismatch incurs a large penalty so matching slope always wins over weight distance.
pub fn matchMemoryFontScore(
    entry_weight: ir.FontWeight,
    entry_style: ir.FontStyle,
    req_weight: ir.FontWeight,
    req_style: ir.FontStyle,
) u32 {
    const style_penalty: u32 = if (entry_style == req_style) 0 else 10_000;
    const ew: i32 = @intCast(@backingInt(entry_weight));
    const rw: i32 = @intCast(@backingInt(req_weight));
    if (ew == rw) return style_penalty;

    const w_score: u32 = if (rw == 400) blk: {
        // 400 prefers 500, then weights < 400 descending, then weights > 500 ascending.
        if (ew == 500) break :blk 50;
        if (ew < 400) break :blk @intCast(100 + (400 - ew));
        break :blk @intCast(1000 + (ew - 500));
    } else if (rw == 500) blk: {
        // 500 prefers 400, then weights < 400 descending, then weights > 500 ascending.
        if (ew == 400) break :blk 50;
        if (ew < 400) break :blk @intCast(100 + (400 - ew));
        break :blk @intCast(1000 + (ew - 500));
    } else if (rw < 400) blk: {
        // < 400 prefers <= req descending, then > req ascending.
        if (ew < rw) break :blk @intCast(100 + (rw - ew));
        break :blk @intCast(1000 + (ew - rw));
    } else blk: {
        // > 500 prefers >= req ascending, then < req descending.
        if (ew > rw) break :blk @intCast(100 + (ew - rw));
        break :blk @intCast(1000 + (rw - ew));
    };
    return style_penalty + w_score;
}

pub const SYS_FT_CACHE_MAX_ENTRIES: usize = 32;

pub const SysFtCacheEntry = struct {
    path: []u8,
    face_index: u32,
    face: ?*ft.FtFace,
    hb_face: ?*anyopaque,
    last_used: u64 = 0,
};

pub fn deinitSysFtCacheEntry(gpa: std.mem.Allocator, entry: SysFtCacheEntry) void {
    releaseHbFace(entry.hb_face);
    if (entry.face) |ff| ff.release();
    gpa.free(entry.path);
}

pub const HbFaceCacheEntry = struct {
    key: u64,
    hb_face: *anyopaque,
};

pub const StyleFallbackBucket = struct {
    indices: [16]usize = undefined,
    len: usize = 0,
};

pub const TypoBridge = struct {
    gpa: std.mem.Allocator,
    mu: *types.AtomicSpinLock,
    ft_lib: *ft.FtLibrary,
    mem_fonts: *std.ArrayListUnmanaged(MemoryFontRef),
    sys_ft_cache: *std.ArrayListUnmanaged(SysFtCacheEntry),
    hb_face_cache: *std.ArrayListUnmanaged(HbFaceCacheEntry),
    sys_match_cache: *std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath),
    sys_style_fb_cache: *std.AutoHashMapUnmanaged(u64, StyleFallbackBucket),
    style_font_cache: *std.AutoHashMapUnmanaged(u64, StyleFontEntry),
};

pub fn hbTag(name: *const [4]u8) u32 {
    return std.mem.readInt(u32, name, .big);
}

pub fn releaseHbFace(face: ?*anyopaque) void {
    if (comptime types.use_harfbuzz) {
        if (face) |f| hb_c.hb_face_destroy(f);
    }
}

fn sharedBytesHbDestroy(user_data: ?*anyopaque) callconv(.c) void {
    if (user_data) |p| {
        const backing: *ttf.SharedFontBytes = @ptrCast(@alignCast(p));
        backing.release();
    }
}

pub fn createHbFaceFromSharedBytes(backing: *ttf.SharedFontBytes, face_index: u32) ?*anyopaque {
    if (comptime !types.use_harfbuzz) return null;
    if (backing.bytes.len == 0) return null;
    const retained = backing.retain();
    const blob = hb_c.hb_blob_create(
        retained.bytes.ptr,
        @intCast(retained.bytes.len),
        HB_MEMORY_MODE_READONLY,
        retained,
        sharedBytesHbDestroy,
    ) orelse {
        retained.release();
        return null;
    };
    defer hb_c.hb_blob_destroy(blob);
    return hb_c.hb_face_create(blob, face_index);
}

pub fn createHbFaceFromBytes(bytes: []const u8, face_index: u32) ?*anyopaque {
    if (comptime !types.use_harfbuzz) return null;
    if (bytes.len == 0) return null;
    const blob = hb_c.hb_blob_create(bytes.ptr, @intCast(bytes.len), HB_MEMORY_MODE_READONLY, null, null) orelse return null;
    defer hb_c.hb_blob_destroy(blob);
    return hb_c.hb_face_create(blob, face_index);
}

const CtExtern = if (types.is_apple_ct) struct {
    extern fn CFRetain(cf: ?*const anyopaque) ?*anyopaque;
    extern fn CTFontCopyTable(font: ?*const anyopaque, table: u32, options: u32) ?*anyopaque;
    extern fn CFDataGetLength(theData: ?*const anyopaque) isize;
    extern fn CFDataGetBytePtr(theData: ?*const anyopaque) ?[*]const u8;
} else struct {};

fn ctBlobDestroy(user_data: ?*anyopaque) callconv(.c) void {
    if (comptime types.is_apple_ct) {
        if (user_data) |p| types.zrCtReleaseRefFn(p);
    }
}

fn ctFaceDestroy(user_data: ?*anyopaque) callconv(.c) void {
    if (comptime types.is_apple_ct) {
        if (user_data) |p| types.zrCtReleaseRefFn(p);
    }
}

fn ctRefTable(_: ?*anyopaque, tag: u32, user_data: ?*anyopaque) callconv(.c) ?*anyopaque {
    if (comptime !(types.is_apple_ct and types.use_harfbuzz)) return null;
    const ct_font = user_data orelse return null;
    const cf_data = CtExtern.CTFontCopyTable(ct_font, tag, 0) orelse return null;
    const len = CtExtern.CFDataGetLength(cf_data);
    const ptr = CtExtern.CFDataGetBytePtr(cf_data);
    if (len <= 0 or ptr == null) {
        types.zrCtReleaseRefFn(cf_data);
        return null;
    }
    return hb_c.hb_blob_create(ptr.?, @intCast(len), HB_MEMORY_MODE_READONLY, cf_data, ctBlobDestroy);
}

const DwTableBlobCtx = struct {
    gpa: std.mem.Allocator,
    dw_face: *anyopaque,
    table_ctx: ?*anyopaque,
};

fn dwBlobDestroy(user_data: ?*anyopaque) callconv(.c) void {
    if (comptime !types.is_win_dwrite) return;
    const raw = user_data orelse return;
    const ctx: *DwTableBlobCtx = @ptrCast(@alignCast(raw));
    win_dwrite.releaseFontTable(ctx.dw_face, ctx.table_ctx);
    win_dwrite.comRelease(ctx.dw_face);
    ctx.gpa.destroy(ctx);
}

const DwFaceUserData = struct {
    gpa: std.mem.Allocator,
    dw_face: *anyopaque,
};

fn dwFaceDestroy(user_data: ?*anyopaque) callconv(.c) void {
    if (comptime !types.is_win_dwrite) return;
    const raw = user_data orelse return;
    const ctx: *DwFaceUserData = @ptrCast(@alignCast(raw));
    win_dwrite.comRelease(ctx.dw_face);
    ctx.gpa.destroy(ctx);
}

fn dwRefTable(_: ?*anyopaque, tag: u32, user_data: ?*anyopaque) callconv(.c) ?*anyopaque {
    if (comptime !(types.is_win_dwrite and types.use_harfbuzz)) return null;
    const raw = user_data orelse return null;
    const fctx: *const DwFaceUserData = @ptrCast(@alignCast(raw));
    const tbl = win_dwrite.tryGetFontTable(fctx.dw_face, tag) orelse return null;
    const blob_ctx = fctx.gpa.create(DwTableBlobCtx) catch {
        win_dwrite.releaseFontTable(fctx.dw_face, tbl.ctx);
        return null;
    };
    win_dwrite.comAddRef(fctx.dw_face);
    blob_ctx.* = .{
        .gpa = fctx.gpa,
        .dw_face = fctx.dw_face,
        .table_ctx = tbl.ctx,
    };
    return hb_c.hb_blob_create(tbl.ptr, tbl.len, HB_MEMORY_MODE_READONLY, blob_ctx, dwBlobDestroy);
}

fn getOrCreateCtHbFace(bridge: *const TypoBridge, ct_font: *anyopaque, key_hash: u64) ?*anyopaque {
    if (comptime !(types.is_apple_ct and types.use_harfbuzz)) return null;
    bridge.mu.lock();
    for (bridge.hb_face_cache.items) |entry| {
        if (entry.key == key_hash) {
            const refd = hb_c.hb_face_reference(entry.hb_face);
            bridge.mu.unlock();
            return refd;
        }
    }
    bridge.mu.unlock();

    const retained_ct = CtExtern.CFRetain(ct_font) orelse return null;
    const hb_face = hb_c.hb_face_create_for_tables(ctRefTable, retained_ct, ctFaceDestroy) orelse {
        types.zrCtReleaseRefFn(retained_ct);
        return null;
    };

    bridge.mu.lock();
    defer bridge.mu.unlock();
    for (bridge.hb_face_cache.items) |entry| {
        if (entry.key == key_hash) {
            const refd = hb_c.hb_face_reference(entry.hb_face);
            hb_c.hb_face_destroy(hb_face);
            return refd;
        }
    }
    bridge.hb_face_cache.append(bridge.gpa, .{ .key = key_hash, .hb_face = hb_face }) catch {
        return hb_face;
    };
    return hb_c.hb_face_reference(hb_face);
}

fn getOrCreateDwHbFace(bridge: *const TypoBridge, dw_face: *anyopaque, key_hash: u64) ?*anyopaque {
    if (comptime !(types.is_win_dwrite and types.use_harfbuzz)) return null;
    bridge.mu.lock();
    for (bridge.hb_face_cache.items) |entry| {
        if (entry.key == key_hash) {
            const refd = hb_c.hb_face_reference(entry.hb_face);
            bridge.mu.unlock();
            return refd;
        }
    }
    bridge.mu.unlock();

    const ctx = bridge.gpa.create(DwFaceUserData) catch return null;
    win_dwrite.comAddRef(dw_face);
    ctx.* = .{ .gpa = bridge.gpa, .dw_face = dw_face };
    const hb_face = hb_c.hb_face_create_for_tables(dwRefTable, ctx, dwFaceDestroy) orelse {
        win_dwrite.comRelease(dw_face);
        bridge.gpa.destroy(ctx);
        return null;
    };

    bridge.mu.lock();
    defer bridge.mu.unlock();
    for (bridge.hb_face_cache.items) |entry| {
        if (entry.key == key_hash) {
            const refd = hb_c.hb_face_reference(entry.hb_face);
            hb_c.hb_face_destroy(hb_face);
            return refd;
        }
    }
    bridge.hb_face_cache.append(bridge.gpa, .{ .key = key_hash, .hb_face = hb_face }) catch {
        return hb_face;
    };
    return hb_c.hb_face_reference(hb_face);
}

fn nextSysFtLruStamp(entries: []const SysFtCacheEntry) u64 {
    var max_stamp: u64 = 0;
    for (entries) |entry| {
        if (entry.last_used > max_stamp) max_stamp = entry.last_used;
    }
    return max_stamp +| 1;
}

fn pruneStyleFallbackIdxLocked(bridge: *const TypoBridge, victim_idx: usize) void {
    var it = bridge.sys_style_fb_cache.valueIterator();
    while (it.next()) |bucket| {
        var write: usize = 0;
        for (bucket.indices[0..bucket.len]) |slot_idx| {
            if (slot_idx == victim_idx) continue;
            bucket.indices[write] = slot_idx;
            write += 1;
        }
        bucket.len = write;
    }
}

const CachedFtFaceHit = struct {
    idx: usize,
    face: *ft.FtFace,
    hb_face: ?*anyopaque,
};

fn resolveCachedFtFace(bridge: *const TypoBridge, path: []const u8, face_index: u32) ?CachedFtFaceHit {
    return resolveCachedFtFaceWithCap(bridge, path, face_index, SYS_FT_CACHE_MAX_ENTRIES);
}

fn resolveCachedFtFaceWithCap(
    bridge: *const TypoBridge,
    path: []const u8,
    face_index: u32,
    max_entries: usize,
) ?CachedFtFaceHit {
    if (comptime !types.use_freetype) return null;

    var shared_backing: ?*ttf.SharedFontBytes = null;
    defer if (shared_backing) |b| b.release();

    bridge.mu.lock();
    for (bridge.sys_ft_cache.items, 0..) |*entry, idx| {
        if (std.mem.eql(u8, entry.path, path)) {
            if (entry.face_index == face_index) {
                entry.last_used = nextSysFtLruStamp(bridge.sys_ft_cache.items);
                const out_f = if (entry.face) |ff| ff.retain() else null;
                const out_hb = if (entry.hb_face) |hf| hb_c.hb_face_reference(hf) else null;
                bridge.mu.unlock();
                return if (out_f) |ff| .{ .idx = idx, .face = ff, .hb_face = out_hb } else null;
            }
            if (shared_backing == null) {
                if (entry.face) |ff| shared_backing = ff.backing.retain();
            }
        }
    }
    bridge.mu.unlock();

    const loaded = if (shared_backing) |b|
        ft.FtFace.createFromSharedBytes(bridge.gpa, bridge.ft_lib, b, face_index) catch null
    else
        ft.FtFace.createFromPath(bridge.gpa, bridge.ft_lib, path, face_index);
    const hb = if (loaded) |ff| createHbFaceFromSharedBytes(ff.backing, ff.face_index) else null;

    var evicted: ?SysFtCacheEntry = null;
    defer if (evicted) |old| deinitSysFtCacheEntry(bridge.gpa, old);

    bridge.mu.lock();
    defer bridge.mu.unlock();
    for (bridge.sys_ft_cache.items, 0..) |*entry, idx| {
        if (entry.face_index == face_index and std.mem.eql(u8, entry.path, path)) {
            entry.last_used = nextSysFtLruStamp(bridge.sys_ft_cache.items);
            if (loaded) |ff| ff.release();
            if (hb) |hf| hb_c.hb_face_destroy(hf);
            const f = entry.face orelse return null;
            return .{
                .idx = idx,
                .face = f.retain(),
                .hb_face = if (entry.hb_face) |hf| hb_c.hb_face_reference(hf) else null,
            };
        }
    }

    const owned_path = bridge.gpa.dupe(u8, path) catch {
        if (loaded) |ff| ff.release();
        if (hb) |hf| hb_c.hb_face_destroy(hf);
        return null;
    };
    const stamp = nextSysFtLruStamp(bridge.sys_ft_cache.items);
    const new_entry: SysFtCacheEntry = .{
        .path = owned_path,
        .face_index = face_index,
        .face = loaded,
        .hb_face = hb,
        .last_used = stamp,
    };

    var slot_idx: usize = undefined;
    if (max_entries > 0 and bridge.sys_ft_cache.items.len >= max_entries) {
        var victim_idx: usize = 0;
        var min_used = bridge.sys_ft_cache.items[0].last_used;
        for (bridge.sys_ft_cache.items[1..], 1..) |entry, i| {
            if (entry.last_used < min_used) {
                min_used = entry.last_used;
                victim_idx = i;
            }
        }
        pruneStyleFallbackIdxLocked(bridge, victim_idx);
        evicted = bridge.sys_ft_cache.items[victim_idx];
        bridge.sys_ft_cache.items[victim_idx] = new_entry;
        slot_idx = victim_idx;
    } else {
        slot_idx = bridge.sys_ft_cache.items.len;
        bridge.sys_ft_cache.append(bridge.gpa, new_entry) catch {
            bridge.gpa.free(owned_path);
            if (loaded) |ff| ff.release();
            if (hb) |hf| hb_c.hb_face_destroy(hf);
            return null;
        };
    }

    const ff = loaded orelse return null;
    return .{
        .idx = slot_idx,
        .face = ff.retain(),
        .hb_face = if (hb) |hf| hb_c.hb_face_reference(hf) else null,
    };
}

const CachedFallbackHit = struct {
    face: *ft.FtFace,
    hb_face: ?*anyopaque,
};

fn lookupOrMatchSystemFont(
    bridge: *const TypoBridge,
    family: []const u8,
    weight: ir.FontWeight,
    italic: bool,
    locale: []const u8,
    cluster_cp: ?u21,
    prefer_emoji: bool,
) ?sys_fc.MatchedFontPath {
    const key = sys_fc.computeMatchCacheKey(family, weight, italic, locale, cluster_cp, prefer_emoji);

    bridge.mu.lock();
    if (bridge.sys_match_cache.get(key)) |cached| {
        if (cached) |m| {
            const duped = bridge.gpa.dupe(u8, m.path) catch {
                bridge.mu.unlock();
                return null;
            };
            const f_idx = m.face_index;
            bridge.mu.unlock();
            return .{ .path = duped, .face_index = f_idx };
        }
        bridge.mu.unlock();
        return null;
    }
    bridge.mu.unlock();

    const matched = sys_fc.matchSystemFontPath(bridge.gpa, family, weight, italic, locale, cluster_cp, prefer_emoji);

    bridge.mu.lock();
    defer bridge.mu.unlock();
    if (!bridge.sys_match_cache.contains(key) and bridge.sys_match_cache.count() < 4096) {
        if (matched) |m| {
            if (bridge.gpa.dupe(u8, m.path)) |cached_path| {
                bridge.sys_match_cache.put(bridge.gpa, key, .{ .path = cached_path, .face_index = m.face_index }) catch {
                    bridge.gpa.free(cached_path);
                };
            } else |_| {}
        } else {
            bridge.sys_match_cache.put(bridge.gpa, key, null) catch {};
        }
    }
    return matched;
}

fn tryStyleFallbackCache(
    bridge: *const TypoBridge,
    style_key: u64,
    base_cp: u21,
    prefer_emoji: bool,
) ?CachedFallbackHit {
    if (comptime !types.use_freetype) return null;
    var snap: [16]CachedFallbackHit = undefined;
    var snap_idx: [16]usize = undefined;
    var snap_len: usize = 0;

    bridge.mu.lock();
    if (bridge.sys_style_fb_cache.get(style_key)) |bucket| {
        for (bucket.indices[0..bucket.len]) |cache_idx| {
            if (cache_idx >= bridge.sys_ft_cache.items.len) continue;
            const entry = bridge.sys_ft_cache.items[cache_idx];
            if (entry.face) |ff| {
                if (prefer_emoji and !ff.has_color) continue;
                snap[snap_len] = .{
                    .face = ff.retain(),
                    .hb_face = if (entry.hb_face) |hf| hb_c.hb_face_reference(hf) else null,
                };
                snap_idx[snap_len] = cache_idx;
                snap_len += 1;
                if (snap_len == snap.len) break;
            }
        }
    }
    bridge.mu.unlock();

    // Release bridge.mu before acquiring FtFace.mu inside hasGlyph.
    var winner_idx: ?usize = null;
    for (snap[0..snap_len], 0..) |cand, i| {
        if (cand.face.hasGlyph(base_cp)) {
            winner_idx = i;
            break;
        }
    }
    if (winner_idx) |wi| {
        const win_cache_idx = snap_idx[wi];
        bridge.mu.lock();
        if (win_cache_idx < bridge.sys_ft_cache.items.len and
            bridge.sys_ft_cache.items[win_cache_idx].face == snap[wi].face)
        {
            bridge.sys_ft_cache.items[win_cache_idx].last_used = nextSysFtLruStamp(bridge.sys_ft_cache.items);
        }
        bridge.mu.unlock();
    }
    for (snap[0..snap_len], 0..) |cand, i| {
        if (winner_idx != null and winner_idx.? == i) continue;
        cand.face.release();
        if (cand.hb_face) |hf| hb_c.hb_face_destroy(hf);
    }
    return if (winner_idx) |wi| snap[wi] else null;
}

fn recordStyleFallbackIdx(bridge: *const TypoBridge, style_key: u64, ft_cache_idx: usize) void {
    bridge.mu.lock();
    defer bridge.mu.unlock();
    if (!bridge.sys_style_fb_cache.contains(style_key) and bridge.sys_style_fb_cache.count() >= 512) return;
    const gop = bridge.sys_style_fb_cache.getOrPut(bridge.gpa, style_key) catch return;
    if (!gop.found_existing) {
        gop.value_ptr.* = .{};
    }
    for (gop.value_ptr.indices[0..gop.value_ptr.len]) |existing| {
        if (existing == ft_cache_idx) return;
    }
    if (gop.value_ptr.len < gop.value_ptr.indices.len) {
        gop.value_ptr.indices[gop.value_ptr.len] = ft_cache_idx;
        gop.value_ptr.len += 1;
    }
}

fn retainUniqueFtInst(list: *std.ArrayListUnmanaged(*ft.FtFaceInstance), gpa: std.mem.Allocator, inst: *ft.FtFaceInstance) !void {
    for (list.items) |existing| {
        if (existing == inst) return;
    }
    _ = inst.retain();
    errdefer inst.release();
    try list.append(gpa, inst);
}

fn retainUniqueCt(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) return;
    }
    if (comptime types.is_apple_ct) _ = CtExtern.CFRetain(ptr);
    errdefer if (comptime types.is_apple_ct) types.zrCtReleaseRefFn(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwFace(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) return;
    }
    if (comptime types.is_win_dwrite) win_dwrite.comAddRef(ptr);
    errdefer if (comptime types.is_win_dwrite) win_dwrite.comRelease(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwBlob(list: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob), gpa: std.mem.Allocator, blob: *win_dwrite.DwMemBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

const ClusterFlags = struct {
    first_cp: u21,
    base_cp: u21,
    prefer_emoji: bool,
    force_text: bool,
    is_space: bool,
    has_cursive: bool,
};

fn isEmojiPresentationDefault(cp: u21) bool {
    return (cp >= 0x1F300 and cp <= 0x1FAFF) or
        (cp >= 0x2600 and cp <= 0x27BF) or
        (cp >= 0x1F1E6 and cp <= 0x1F1FF);
}

fn inspectCluster(cluster: []const u8) ClusterFlags {
    var out = ClusterFlags{
        .first_cp = ' ',
        .base_cp = ' ',
        .prefer_emoji = false,
        .force_text = false,
        .is_space = false,
        .has_cursive = false,
    };
    if (cluster.len == 0) return out;
    var off: usize = 0;
    var first = true;
    var any_emoji_def = false;
    while (off < cluster.len) {
        const d = unicode.decodeUtf8Next(cluster, off);
        off = d.next;
        const cp = d.cp;
        if (first) {
            out.first_cp = cp;
            out.base_cp = cp;
            out.is_space = (cp == ' ' or cp == '\t' or cp == 0x00A0);
            first = false;
        }
        if (cp == 0xFE0F) out.prefer_emoji = true;
        if (cp == 0xFE0E) out.force_text = true;
        if (isEmojiPresentationDefault(cp)) any_emoji_def = true;
        if (layout.isCursiveScript(cp)) out.has_cursive = true;
    }
    if (out.force_text) {
        out.prefer_emoji = false;
    } else if (any_emoji_def) {
        out.prefer_emoji = true;
    }
    return out;
}

const ResolvedClusterFont = struct {
    kind: enum { ct, dw, ft, fallback },
    ct_ptr: ?*anyopaque = null,
    dw_ptr: ?*anyopaque = null,
    dw_blob: ?*win_dwrite.DwMemBlob = null,
    ft_inst: ?*ft.FtFaceInstance = null,
    hb_face: ?*anyopaque = null,
    font_hash: u64 = 0,
    is_color: bool = false,
    ascent: f32 = 0,
    descent: f32 = 0,
    line_height: f32 = 0,
    dec: types.FontDecorationMetrics = undefined,
    var_count: usize = 0,
    variations: [32]ir.FontVariation = undefined,
    variations_applied: bool = false,

    fn retainCopy(self: *const ResolvedClusterFont) ResolvedClusterFont {
        var copy = self.*;
        if (comptime types.use_harfbuzz) {
            if (copy.hb_face) |hf| copy.hb_face = hb_c.hb_face_reference(hf);
        }
        if (comptime types.is_apple_ct) {
            if (copy.ct_ptr) |p| copy.ct_ptr = CtExtern.CFRetain(p);
        }
        if (comptime types.is_win_dwrite) {
            if (copy.dw_ptr) |p| win_dwrite.comAddRef(p);
            if (copy.dw_blob) |db| copy.dw_blob = db.retain();
        }
        if (copy.ft_inst) |fi| copy.ft_inst = fi.retain();
        return copy;
    }

    fn deinitOwned(self: *ResolvedClusterFont) void {
        if (comptime types.use_harfbuzz) {
            if (self.hb_face) |hf| hb_c.hb_face_destroy(hf);
        }
        if (comptime types.is_apple_ct) {
            if (self.ct_ptr) |p| types.zrCtReleaseRefFn(p);
        }
        if (comptime types.is_win_dwrite) {
            if (self.dw_ptr) |p| win_dwrite.comRelease(p);
            if (self.dw_blob) |db| db.release();
        }
        if (self.ft_inst) |fi| fi.release();
        self.* = .{ .kind = .fallback };
    }
};

const CachedFallbackFont = struct {
    prefer_emoji: bool,
    font: ResolvedClusterFont,
};

const FontRef = union(enum) {
    primary,
    fallback: u8,
    overflow: u16,
    none,
};

fn resolveFontRef(
    ref: FontRef,
    style_entry: *const StyleFontEntry,
    overflow_fonts: []const ResolvedClusterFont,
) ?*const ResolvedClusterFont {
    return switch (ref) {
        .primary => if (style_entry.primary) |*p| p else null,
        .fallback => |idx| if (idx < style_entry.fb_len) &style_entry.fallbacks[idx].font else null,
        .overflow => |idx| if (idx < overflow_fonts.len) &overflow_fonts[idx] else null,
        .none => null,
    };
}

pub const StyleFontEntry = struct {
    key: u64 = 0,
    primary: ?ResolvedClusterFont = null,
    fallbacks: [8]CachedFallbackFont = undefined,
    fb_len: usize = 0,
    ascii_checked: u128 = 0,
    ascii_covered: u128 = 0,

    pub fn deinit(self: *StyleFontEntry) void {
        if (self.primary) |*p| p.deinitOwned();
        self.primary = null;
        for (self.fallbacks[0..self.fb_len]) |*fb| fb.font.deinitOwned();
        self.fb_len = 0;
        self.ascii_checked = 0;
        self.ascii_covered = 0;
    }

    fn retainCopy(self: *const StyleFontEntry) StyleFontEntry {
        var out: StyleFontEntry = .{
            .key = self.key,
            .primary = if (self.primary) |*p| p.retainCopy() else null,
            .fb_len = self.fb_len,
            .ascii_checked = self.ascii_checked,
            .ascii_covered = self.ascii_covered,
        };
        for (0..self.fb_len) |i| {
            out.fallbacks[i] = .{
                .prefer_emoji = self.fallbacks[i].prefer_emoji,
                .font = self.fallbacks[i].font.retainCopy(),
            };
        }
        return out;
    }

    fn appendFallback(self: *StyleFontEntry, prefer_emoji: bool, rf: *const ResolvedClusterFont) ?u8 {
        for (self.fallbacks[0..self.fb_len], 0..) |existing, i| {
            if (existing.prefer_emoji == prefer_emoji and
                existing.font.kind == rf.kind and
                existing.font.font_hash == rf.font_hash)
            {
                return @intCast(i);
            }
        }
        if (self.fb_len >= self.fallbacks.len) return null;
        const idx: u8 = @intCast(self.fb_len);
        self.fallbacks[self.fb_len] = .{
            .prefer_emoji = prefer_emoji,
            .font = rf.retainCopy(),
        };
        self.fb_len += 1;
        return idx;
    }
};

fn syncStyleFontPrimaryToBridge(bridge: *const TypoBridge, key: u64, primary: *const ResolvedClusterFont) void {
    bridge.mu.lock();
    defer bridge.mu.unlock();
    if (bridge.style_font_cache.getPtr(key)) |entry| {
        if (entry.primary == null) {
            entry.primary = primary.retainCopy();
        }
        return;
    }
    if (bridge.style_font_cache.count() >= 64) return;
    var entry: StyleFontEntry = .{
        .key = key,
        .primary = primary.retainCopy(),
    };
    bridge.style_font_cache.put(bridge.gpa, key, entry) catch {
        entry.deinit();
    };
}

fn syncStyleFontFallbackToBridge(bridge: *const TypoBridge, key: u64, prefer_emoji: bool, fb: *const ResolvedClusterFont) void {
    bridge.mu.lock();
    defer bridge.mu.unlock();
    if (bridge.style_font_cache.getPtr(key)) |entry| {
        _ = entry.appendFallback(prefer_emoji, fb);
        return;
    }
    if (bridge.style_font_cache.count() >= 64) return;
    var entry: StyleFontEntry = .{ .key = key };
    _ = entry.appendFallback(prefer_emoji, fb);
    bridge.style_font_cache.put(bridge.gpa, key, entry) catch {
        entry.deinit();
    };
}

const ParagraphStyleFontCache = struct {
    entries: [8]StyleFontEntry = undefined,
    len: usize = 0,
    scratch: StyleFontEntry = .{},

    fn deinit(self: *ParagraphStyleFontCache) void {
        for (self.entries[0..self.len]) |*e| e.deinit();
        self.len = 0;
        self.scratch.deinit();
    }

    fn loadFromBridge(bridge: *const TypoBridge, key: u64) StyleFontEntry {
        bridge.mu.lock();
        defer bridge.mu.unlock();
        if (bridge.style_font_cache.getPtr(key)) |shared| {
            return shared.retainCopy();
        }
        return .{ .key = key };
    }

    fn getOrCreate(
        self: *ParagraphStyleFontCache,
        bridge: *const TypoBridge,
        st: ir.TextStyle,
        eff_locale: []const u8,
        mem_opt: ?MemoryFontRef,
        safe_size: f32,
        line_mult: f32,
    ) *StyleFontEntry {
        var h = std.hash.Wyhash.init(0x5A52_5354);
        h.update(st.family);
        h.update(&.{ 0, @backingInt(st.style) });
        const w_val: u16 = @intCast(@backingInt(st.weight));
        h.update(std.mem.asBytes(&w_val));
        const sz_bits: u32 = @bitCast(safe_size);
        const lm_bits: u32 = @bitCast(line_mult);
        h.update(std.mem.asBytes(&sz_bits));
        h.update(std.mem.asBytes(&lm_bits));
        h.update(eff_locale);
        h.update(&.{0});
        const mem_id: u64 = if (mem_opt) |m| m.stable_id else 0;
        h.update(std.mem.asBytes(&mem_id));
        for (st.variations) |v| {
            h.update(&v.tag);
            const vb: u32 = @bitCast(v.value);
            h.update(std.mem.asBytes(&vb));
        }
        const key = h.final();

        for (self.entries[0..self.len]) |*e| {
            if (e.key == key) return e;
        }
        if (self.len < self.entries.len) {
            self.entries[self.len] = loadFromBridge(bridge, key);
            const ptr = &self.entries[self.len];
            self.len += 1;
            return ptr;
        }
        if (self.scratch.key != key) {
            self.scratch.deinit();
            self.scratch = loadFromBridge(bridge, key);
        }
        return &self.scratch;
    }
};

const HbFontCache = struct {
    const Entry = struct {
        hb_face: *anyopaque,
        scale_26_6: c_int,
        var_hash: u64,
        hb_font: *anyopaque,
    };

    entries: [16]Entry = undefined,
    len: usize = 0,

    fn deinit(self: *HbFontCache) void {
        if (comptime !types.use_harfbuzz) return;
        for (self.entries[0..self.len]) |e| {
            hb_c.hb_font_destroy(e.hb_font);
        }
        self.len = 0;
    }

    fn getOrCreate(
        self: *HbFontCache,
        hb_face: *anyopaque,
        safe_size: f32,
        scale_26_6: c_int,
        variations_applied: bool,
        variations: []const ir.FontVariation,
    ) !struct { font: *anyopaque, owned: bool } {
        var var_hash: u64 = 0;
        if (variations_applied and variations.len > 0) {
            var h = std.hash.Wyhash.init(0x5A52_4842);
            for (variations) |v| {
                h.update(&v.tag);
                const vb: u32 = @bitCast(v.value);
                h.update(std.mem.asBytes(&vb));
            }
            var_hash = h.final();
        }
        for (self.entries[0..self.len]) |e| {
            if (e.hb_face == hb_face and e.scale_26_6 == scale_26_6 and e.var_hash == var_hash) {
                return .{ .font = e.hb_font, .owned = false };
            }
        }
        const hb_font = hb_c.hb_font_create(hb_face) orelse return error.OutOfMemory;
        hb_c.hb_ot_font_set_funcs(hb_font);
        hb_c.hb_font_set_scale(hb_font, scale_26_6, scale_26_6);
        hb_c.hb_font_set_ptem(hb_font, safe_size);
        if (variations_applied and variations.len > 0) {
            var hb_vars: [32]hb_variation_t = undefined;
            const n = @min(variations.len, hb_vars.len);
            for (0..n) |vi| {
                hb_vars[vi] = .{
                    .tag = hbTag(&variations[vi].tag),
                    .value = variations[vi].value,
                };
            }
            hb_c.hb_font_set_variations(hb_font, &hb_vars, @intCast(n));
        }
        if (self.len < self.entries.len) {
            self.entries[self.len] = .{
                .hb_face = hb_face,
                .scale_26_6 = scale_26_6,
                .var_hash = var_hash,
                .hb_font = hb_font,
            };
            self.len += 1;
            return .{ .font = hb_font, .owned = false };
        }
        return .{ .font = hb_font, .owned = true };
    }
};

fn ctFontCoversCluster(ct_ptr: *anyopaque, cluster_slice: []const u8) bool {
    if (comptime !types.is_apple_ct) return false;
    var i: usize = 0;
    var checked_any = false;
    while (i < cluster_slice.len) {
        const d = unicode.decodeUtf8Next(cluster_slice, i);
        i = d.next;
        const cp = d.cp;
        if (cp == 0xFE0E or cp == 0xFE0F or cp == 0x200D) continue;
        checked_any = true;
        if (types.zrCtFontGetGlyphForCodepointFn(ct_ptr, cp) == 0) return false;
    }
    return checked_any;
}

fn dwFontCoversCluster(dw_ptr: *anyopaque, cluster_slice: []const u8) bool {
    if (comptime !types.is_win_dwrite) return false;
    var i: usize = 0;
    var checked_any = false;
    while (i < cluster_slice.len) {
        const d = unicode.decodeUtf8Next(cluster_slice, i);
        i = d.next;
        const cp = d.cp;
        if (cp == 0xFE0E or cp == 0xFE0F or cp == 0x200D) continue;
        checked_any = true;
        if (win_dwrite.faceGlyphIndex(@ptrCast(@alignCast(dw_ptr)), cp) == 0) return false;
    }
    return checked_any;
}

fn buildCtPrimaryFont(st: ir.TextStyle, mem_cg: ?*anyopaque, safe_size: f32) ?*anyopaque {
    if (comptime !types.is_apple_ct) return null;
    var fam_buf: [256]u8 = undefined;
    const fam_len = @min(st.family.len, fam_buf.len - 1);
    @memcpy(fam_buf[0..fam_len], st.family[0..fam_len]);
    fam_buf[fam_len] = 0;

    var axes_buf: [32]types.ZrCtVariationAxis = undefined;
    const n_axes = @min(st.variations.len, axes_buf.len);
    for (0..n_axes) |i| {
        axes_buf[i] = .{
            .tag = std.mem.readInt(u32, &st.variations[i].tag, .big),
            .value = st.variations[i].value,
        };
    }
    return types.zrCtCreateFontWithVariationsFn(
        fam_buf[0..fam_len :0].ptr,
        safe_size,
        @intCast(@backingInt(st.weight)),
        if (st.style == .italic) 1 else 0,
        mem_cg,
        axes_buf[0..n_axes],
    );
}

fn fillCtResolved(
    bridge: *const TypoBridge,
    ct_font: *anyopaque,
    safe_size: f32,
    line_mult: f32,
    is_emoji: bool,
    mem_stable_id: ?u64,
    is_italic: bool,
) ?ResolvedClusterFont {
    if (comptime !types.is_apple_ct) return null;
    var asc: f32 = 0;
    var desc: f32 = 0;
    var lead: f32 = 0;
    types.zrCtFontGetMetricsFn(ct_font, &asc, &desc, &lead);
    const nat = @max(safe_size, asc + desc + @max(0.0, lead));
    const lh = @ceil(@max(nat, safe_size * line_mult));
    const dec = types.ctFontDecorationMetrics(ct_font, safe_size, asc);

    var ct_axes: [32]types.ZrCtVariationAxis = undefined;
    const n_axes = types.zrCtFontCopyVariationsFn(ct_font, &ct_axes);
    const face_key = mem_stable_id orelse types.zrCtFontGetFaceKeyFn(ct_font);
    const hb_face = getOrCreateCtHbFace(bridge, ct_font, face_key) orelse return null;

    var res = ResolvedClusterFont{
        .kind = .ct,
        .ct_ptr = ct_font,
        .hb_face = hb_face,
        .font_hash = 1,
        .is_color = is_emoji or types.zrCtFontHasColorTablesFn(ct_font),
        .ascent = asc,
        .descent = desc,
        .line_height = lh,
        .dec = dec,
        .var_count = n_axes,
        .variations_applied = n_axes > 0,
    };
    for (0..n_axes) |i| {
        var tag_bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &tag_bytes, ct_axes[i].tag, .big);
        res.variations[i] = .{ .tag = tag_bytes, .value = ct_axes[i].value };
    }
    if (mem_stable_id) |sid| {
        var fhash = types.computeFontHash(sid, 0, res.variations[0..n_axes]);
        if (is_italic) fhash = std.hash.Wyhash.hash(fhash, "ital") | 1;
        res.font_hash = fhash;
    } else {
        res.font_hash = types.zrCtFontGetHashFn(ct_font);
    }
    return res;
}

fn storeFallbackFont(
    gpa: std.mem.Allocator,
    style_cache: *StyleFontEntry,
    overflow_fonts: *std.ArrayListUnmanaged(ResolvedClusterFont),
    prefer_emoji: bool,
    rf: ResolvedClusterFont,
) !FontRef {
    var owned = rf;
    errdefer owned.deinitOwned();
    if (style_cache.appendFallback(prefer_emoji, &owned)) |fb_idx| {
        owned.deinitOwned();
        return .{ .fallback = fb_idx };
    }
    try overflow_fonts.append(gpa, owned);
    return .{ .overflow = @intCast(overflow_fonts.items.len - 1) };
}

fn resolveClusterFont(
    gpa: std.mem.Allocator,
    bridge: *const TypoBridge,
    st: ir.TextStyle,
    para_locale: []const u8,
    mem_opt: ?MemoryFontRef,
    style_cache: *StyleFontEntry,
    overflow_fonts: *std.ArrayListUnmanaged(ResolvedClusterFont),
    safe_size: f32,
    line_mult: f32,
    cluster_slice: []const u8,
    cf: ClusterFlags,
) !FontRef {
    const primary_ft_cache = &style_cache.primary;
    const oblique: f32 = if (st.style == .italic) 0.21 else 0.0;
    const eff_locale = if (st.locale.len > 0) st.locale else para_locale;

    if (comptime types.is_apple_ct) {
        if (primary_ft_cache.* == null) {
            const mem_cg = if (mem_opt) |m| m.apple_cgfont else null;
            const mem_sid = if (mem_opt) |m| (if (m.apple_cgfont != null) m.stable_id else null) else null;
            if (buildCtPrimaryFont(st, mem_cg, safe_size)) |pct| {
                if (fillCtResolved(bridge, pct, safe_size, line_mult, false, mem_sid, st.style == .italic)) |r| {
                    primary_ft_cache.* = r;
                    syncStyleFontPrimaryToBridge(bridge, style_cache.key, &r);
                } else {
                    types.zrCtReleaseRefFn(pct);
                }
            }
        }
        if (primary_ft_cache.*) |*p| {
            const has_g = if (cf.is_space)
                true
            else if (cf.base_cp < 128) blk: {
                const bit: u128 = @as(u128, 1) << @intCast(cf.base_cp);
                if ((style_cache.ascii_checked & bit) != 0) break :blk (style_cache.ascii_covered & bit) != 0;
                const ok = types.zrCtFontGetGlyphForCodepointFn(p.ct_ptr, cf.base_cp) != 0;
                style_cache.ascii_checked |= bit;
                if (ok) style_cache.ascii_covered |= bit;
                break :blk ok;
            } else types.zrCtFontGetGlyphForCodepointFn(p.ct_ptr, cf.base_cp) != 0;
            if (has_g and (!cf.prefer_emoji or p.is_color)) {
                return .primary;
            }
            for (style_cache.fallbacks[0..style_cache.fb_len], 0..) |*fb, fi| {
                if (fb.prefer_emoji == cf.prefer_emoji and fb.font.kind == .ct) {
                    if (fb.font.ct_ptr) |fb_ct| {
                        if (ctFontCoversCluster(fb_ct, cluster_slice)) {
                            return .{ .fallback = @intCast(fi) };
                        }
                    }
                }
            }
            if (types.zrCtFontCreateFallbackForStringFn(p.ct_ptr, cluster_slice, eff_locale, cf.prefer_emoji)) |fb_ct| {
                if (fillCtResolved(bridge, fb_ct, safe_size, line_mult, cf.prefer_emoji, null, st.style == .italic)) |r| {
                    syncStyleFontFallbackToBridge(bridge, style_cache.key, cf.prefer_emoji, &r);
                    return try storeFallbackFont(gpa, style_cache, overflow_fonts, cf.prefer_emoji, r);
                }
                types.zrCtReleaseRefFn(fb_ct);
            }
        }
    }

    if (comptime types.is_win_dwrite) {
        if (primary_ft_cache.* == null) {
            const mem_df = if (mem_opt) |m| m.dw_face else null;
            const mem_db = if (mem_opt) |m| m.dw_blob else null;
            if (win_dwrite.createPrimaryFontFace(mem_df, st.family, st.weight, st.style == .italic)) |pf| {
                defer win_dwrite.comRelease(pf.face);
                var eff_var_buf: [32]ir.FontVariation = undefined;
                const eff_vars = types.buildEffectiveVariations(st, safe_size, &eff_var_buf);
                const varied = win_dwrite.createVariedFontFace(pf.face, if (pf.from_mem) mem_db else null, eff_vars);
                const m = win_dwrite.faceMetricsAndDecorations(varied.face, safe_size, line_mult);
                const face_key = win_dwrite.computeFaceHash(@ptrCast(varied.face), if (pf.from_mem) mem_db else null, &.{});
                if (getOrCreateDwHbFace(bridge, @ptrCast(varied.face), face_key)) |hf| {
                    var res = ResolvedClusterFont{
                        .kind = .dw,
                        .dw_ptr = @ptrCast(varied.face),
                        .dw_blob = if (pf.from_mem and mem_db != null) mem_db.?.retain() else null,
                        .hb_face = hf,
                        .font_hash = varied.font_hash,
                        .is_color = win_dwrite.faceHasColorTables(@ptrCast(varied.face)),
                        .ascent = m.ascent,
                        .descent = m.descent,
                        .line_height = m.line_height,
                        .dec = m.dec,
                        .variations_applied = varied.variations_applied,
                    };
                    if (varied.variations_applied and varied.norm_count > 0) {
                        res.var_count = @min(varied.norm_count, 32);
                        @memcpy(res.variations[0..res.var_count], varied.norm_vars[0..res.var_count]);
                    }
                    primary_ft_cache.* = res;
                    syncStyleFontPrimaryToBridge(bridge, style_cache.key, &res);
                } else {
                    win_dwrite.comRelease(varied.face);
                }
            }
        }
        if (primary_ft_cache.*) |*p| {
            const has_g = if (cf.is_space)
                true
            else if (cf.base_cp < 128) blk: {
                const bit: u128 = @as(u128, 1) << @intCast(cf.base_cp);
                if ((style_cache.ascii_checked & bit) != 0) break :blk (style_cache.ascii_covered & bit) != 0;
                const ok = win_dwrite.faceGlyphIndex(@ptrCast(@alignCast(p.dw_ptr.?)), cf.base_cp) != 0;
                style_cache.ascii_checked |= bit;
                if (ok) style_cache.ascii_covered |= bit;
                break :blk ok;
            } else win_dwrite.faceGlyphIndex(@ptrCast(@alignCast(p.dw_ptr.?)), cf.base_cp) != 0;
            if (has_g and (!cf.prefer_emoji or p.is_color)) {
                return .primary;
            }
            for (style_cache.fallbacks[0..style_cache.fb_len], 0..) |*fb, fi| {
                if (fb.prefer_emoji == cf.prefer_emoji and fb.font.kind == .dw) {
                    if (fb.font.dw_ptr) |fb_dw| {
                        if (dwFontCoversCluster(fb_dw, cluster_slice)) {
                            return .{ .fallback = @intCast(fi) };
                        }
                    }
                }
            }
            if (win_dwrite.mapFallbackCluster(st.family, st.weight, st.style == .italic, eff_locale, cluster_slice, cf.prefer_emoji)) |fb_df| {
                const fhash = win_dwrite.computeFaceHash(@ptrCast(fb_df), null, &.{});
                const m = win_dwrite.faceMetricsAndDecorations(fb_df, safe_size, line_mult);
                if (getOrCreateDwHbFace(bridge, @ptrCast(fb_df), fhash)) |hf| {
                    const r = ResolvedClusterFont{
                        .kind = .dw,
                        .dw_ptr = @ptrCast(fb_df),
                        .hb_face = hf,
                        .font_hash = fhash,
                        .is_color = cf.prefer_emoji or win_dwrite.faceHasColorTables(@ptrCast(fb_df)),
                        .ascent = m.ascent,
                        .descent = m.descent,
                        .line_height = m.line_height,
                        .dec = m.dec,
                    };
                    syncStyleFontFallbackToBridge(bridge, style_cache.key, cf.prefer_emoji, &r);
                    return try storeFallbackFont(gpa, style_cache, overflow_fonts, cf.prefer_emoji, r);
                }
                win_dwrite.comRelease(fb_df);
            }
        }
    }

    if (comptime types.use_freetype) {
        if (primary_ft_cache.* == null) {
            var p_face: ?*ft.FtFace = null;
            var p_hb: ?*anyopaque = null;
            if (mem_opt) |m| {
                if (m.ft_face) |mf| {
                    p_face = mf.retain();
                    p_hb = if (m.hb_face) |hf| hb_c.hb_face_reference(hf) else null;
                }
            }
            if (p_face == null) {
                if (lookupOrMatchSystemFont(bridge, st.family, st.weight, st.style == .italic, eff_locale, null, false)) |matched| {
                    defer bridge.gpa.free(matched.path);
                    if (resolveCachedFtFace(bridge, matched.path, matched.face_index)) |cf_res| {
                        p_face = cf_res.face;
                        p_hb = cf_res.hb_face;
                    }
                }
            }
            if (p_face) |pf| {
                defer pf.release();
                var eff_var_buf: [32]ir.FontVariation = undefined;
                const eff_vars = types.buildEffectiveVariations(st, safe_size, &eff_var_buf);
                if (ft.FtFaceInstance.create(bridge.gpa, pf, eff_vars, oblique)) |inst| {
                    const m = pf.getMetrics(safe_size);
                    const lh = @ceil(@max(@max(safe_size, m.ascent + m.descent + m.leading), safe_size * line_mult));
                    const n_v = @min(inst.variations.len, 32);
                    var r = ResolvedClusterFont{
                        .kind = .ft,
                        .ft_inst = inst,
                        .hb_face = p_hb,
                        .font_hash = inst.font_hash,
                        .is_color = pf.has_color,
                        .ascent = m.ascent,
                        .descent = m.descent,
                        .line_height = lh,
                        .dec = m.dec,
                        .var_count = n_v,
                        .variations_applied = pf.has_var and n_v > 0,
                    };
                    if (n_v > 0) @memcpy(r.variations[0..n_v], inst.variations[0..n_v]);
                    primary_ft_cache.* = r;
                } else |_| {
                    if (p_hb) |hf| hb_c.hb_face_destroy(hf);
                }
            }
        }

        if (primary_ft_cache.*) |p| {
            const inst = p.ft_inst.?;
            const has_g = if (cf.is_space)
                true
            else if (cf.base_cp < 128) blk: {
                const bit: u128 = @as(u128, 1) << @intCast(cf.base_cp);
                if ((style_cache.ascii_checked & bit) != 0) break :blk (style_cache.ascii_covered & bit) != 0;
                const ok = inst.face.hasGlyph(cf.base_cp);
                style_cache.ascii_checked |= bit;
                if (ok) style_cache.ascii_covered |= bit;
                break :blk ok;
            } else inst.face.hasGlyph(cf.base_cp);
            if (has_g and (!cf.prefer_emoji or p.is_color)) {
                return .primary;
            }
            for (style_cache.fallbacks[0..style_cache.fb_len], 0..) |*fb, fi| {
                if (fb.prefer_emoji == cf.prefer_emoji and fb.font.kind == .ft) {
                    if (fb.font.ft_inst) |fb_inst| {
                        if (fb_inst.face.hasGlyph(cf.base_cp)) {
                            return .{ .fallback = @intCast(fi) };
                        }
                    }
                }
            }
            const fb_style_key = sys_fc.computeStyleFallbackKey(st.family, st.weight, st.style == .italic, eff_locale, cf.prefer_emoji);
            var fb_hit: ?CachedFallbackHit = tryStyleFallbackCache(bridge, fb_style_key, cf.base_cp, cf.prefer_emoji);
            if (fb_hit == null) {
                if (lookupOrMatchSystemFont(bridge, st.family, st.weight, st.style == .italic, eff_locale, cf.base_cp, cf.prefer_emoji)) |fb_m| {
                    defer bridge.gpa.free(fb_m.path);
                    if (resolveCachedFtFace(bridge, fb_m.path, fb_m.face_index)) |fb_cf| {
                        if (fb_cf.face.hasGlyph(cf.base_cp)) {
                            recordStyleFallbackIdx(bridge, fb_style_key, fb_cf.idx);
                            fb_hit = .{ .face = fb_cf.face, .hb_face = fb_cf.hb_face };
                        } else {
                            fb_cf.face.release();
                            if (fb_cf.hb_face) |hf| hb_c.hb_face_destroy(hf);
                        }
                    }
                }
            }
            if (fb_hit) |hit| {
                defer hit.face.release();
                var fb_var_buf: [32]ir.FontVariation = undefined;
                const fb_vars: []const ir.FontVariation = if (cf.prefer_emoji)
                    &.{}
                else
                    types.buildEffectiveVariations(st, safe_size, &fb_var_buf);
                if (ft.FtFaceInstance.create(bridge.gpa, hit.face, fb_vars, oblique)) |fb_inst| {
                    const m = hit.face.getMetrics(safe_size);
                    const lh = @ceil(@max(@max(safe_size, m.ascent + m.descent + m.leading), safe_size * line_mult));
                    const n_v = @min(fb_inst.variations.len, 32);
                    var res = ResolvedClusterFont{
                        .kind = .ft,
                        .ft_inst = fb_inst,
                        .hb_face = hit.hb_face,
                        .font_hash = fb_inst.font_hash,
                        .is_color = hit.face.has_color,
                        .ascent = m.ascent,
                        .descent = m.descent,
                        .line_height = lh,
                        .dec = m.dec,
                        .var_count = n_v,
                        .variations_applied = hit.face.has_var and n_v > 0,
                    };
                    if (n_v > 0) @memcpy(res.variations[0..n_v], fb_inst.variations[0..n_v]);
                    return try storeFallbackFont(gpa, style_cache, overflow_fonts, cf.prefer_emoji, res);
                } else |_| {
                    if (hit.hb_face) |hf| hb_c.hb_face_destroy(hf);
                }
            }
        }
    }

    return .none;
}

const HB_SCRIPT_COMMON: u32 = 0x5A797979; // 'Zyyy'
const HB_SCRIPT_INHERITED: u32 = 0x5A696E68; // 'Zinh'
const HB_SCRIPT_UNKNOWN: u32 = 0x5A7A7A7A; // 'Zzzz'
const HB_SCRIPT_LATIN: u32 = 0x4C61746E; // 'Latn'

fn isNeutralScript(s: u32) bool {
    return s == 0 or s == HB_SCRIPT_COMMON or s == HB_SCRIPT_INHERITED or s == HB_SCRIPT_UNKNOWN;
}

fn detectClusterScript(cluster: []const u8) u32 {
    if (cluster.len == 1 and cluster[0] < 0x80) {
        const b = cluster[0];
        return if ((b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z')) HB_SCRIPT_LATIN else HB_SCRIPT_COMMON;
    }
    if (comptime !types.use_harfbuzz) return HB_SCRIPT_LATIN;
    const ufuncs = hb_c.hb_unicode_funcs_get_default() orelse return HB_SCRIPT_COMMON;
    var off: usize = 0;
    while (off < cluster.len) {
        const d = unicode.decodeUtf8Next(cluster, off);
        off = d.next;
        const sc = hb_c.hb_unicode_script(ufuncs, @intCast(d.cp));
        if (!isNeutralScript(sc)) return sc;
    }
    return HB_SCRIPT_COMMON;
}

const ClusterSlot = struct {
    utf8_start: u32,
    utf8_end: u32,
    bidi_level: u8,
    script: u32 = HB_SCRIPT_COMMON,
    flags: ClusterFlags,
    font_ref: FontRef = .none,
};

fn resolveSlotScripts(slots: []ClusterSlot) void {
    var last_concrete: u32 = 0;
    var first_concrete: u32 = 0;
    for (slots) |*sl| {
        if (!isNeutralScript(sl.script)) {
            if (first_concrete == 0) first_concrete = sl.script;
            last_concrete = sl.script;
        } else if (last_concrete != 0) {
            sl.script = last_concrete;
        }
    }
    const lead_fill = if (first_concrete != 0) first_concrete else HB_SCRIPT_LATIN;
    for (slots) |*sl| {
        if (isNeutralScript(sl.script)) {
            sl.script = lead_fill;
        } else {
            break;
        }
    }
}

fn buildFallbackAtom(st: ir.TextStyle, slot: *const ClusterSlot, safe_size: f32, line_mult: f32) types.ShapedAtom {
    const asc = @ceil(safe_size * 0.82);
    const desc = @ceil(safe_size * 0.20);
    const lh = @ceil(@max(asc + desc, safe_size * line_mult));
    const dec = types.defaultDecorationMetrics(safe_size, asc);
    const adv: f32 = if (slot.flags.first_cp == '\t')
        safe_size * 0.55 * 4.0
    else if (types.isCjkBreakable(slot.flags.first_cp))
        safe_size * 1.1
    else
        safe_size * 0.55;
    return .{
        .source = .{ .fallback_cp = slot.flags.first_cp },
        .glyph_id = 0,
        .is_color = false,
        .utf8_start = slot.utf8_start,
        .utf8_end = slot.utf8_end,
        .advance = adv,
        .x_offset = 0,
        .y_offset = 0,
        .ascent = asc,
        .descent = desc,
        .line_height = lh,
        .font_size = safe_size,
        .color = st.color,
        .text_align = st.text_align,
        .bidi_level = slot.bidi_level,
        .is_newline = false,
        .is_space = slot.flags.is_space,
        .can_break_before = false,
        .style_letter_spacing = st.letter_spacing,
        .style_word_spacing = st.word_spacing,
        .decoration = st.decoration,
        .decoration_style = st.decoration_style,
        .decoration_color = st.decoration_color orelse st.color,
        .decoration_thickness_mult = st.decoration_thickness_multiplier,
        .underline_offset = dec.underline_offset,
        .underline_thickness = dec.underline_thickness,
        .strikeout_offset = dec.strikeout_offset,
        .strikeout_thickness = dec.strikeout_thickness,
    };
}

fn makeGlyphSource(
    gpa: std.mem.Allocator,
    font: *const ResolvedClusterFont,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
) !types.GlyphSource {
    return switch (font.kind) {
        .ct => blk: {
            const p = font.ct_ptr.?;
            try retainUniqueCt(ct_fonts, gpa, p);
            break :blk .{ .ct_font = .{ .ptr = p, .font_hash = font.font_hash } };
        },
        .dw => blk: {
            const p = font.dw_ptr.?;
            try retainUniqueDwFace(dw_faces, gpa, p);
            if (font.dw_blob) |db| try retainUniqueDwBlob(dw_blobs, gpa, db);
            break :blk .{ .dw_face = .{ .ptr = p, .font_hash = font.font_hash } };
        },
        .ft => blk: {
            const fi = font.ft_inst.?;
            try retainUniqueFtInst(ft_faces, gpa, fi);
            break :blk .{ .ft_face = .{ .ptr = @ptrCast(fi), .font_hash = font.font_hash } };
        },
        .fallback => .{ .fallback_cp = 0xFFFD },
    };
}

fn reuseGlyphSource(font_source: types.GlyphSource, cp: u21) types.GlyphSource {
    return switch (font_source) {
        .ct_font, .dw_face, .ft_face, .ttf => font_source,
        .fallback_cp => .{ .fallback_cp = cp },
    };
}

fn shapeHbRunIntoAtoms(
    gpa: std.mem.Allocator,
    hb_buf: *anyopaque,
    hb_font_cache: *HbFontCache,
    para_slice: []const u8,
    para_byte_base: u32,
    slots: []const ClusterSlot,
    resolved_font: ?*const ResolvedClusterFont,
    st: ir.TextStyle,
    para_locale: []const u8,
    safe_size: f32,
    line_mult: f32,
    force_eot: bool,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
    atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
) !void {
    if (comptime !types.use_harfbuzz) return;
    if (slots.len == 0) return;

    const first = &slots[0];
    const r_font = resolved_font orelse {
        for (slots) |*sl| {
            try atoms.append(gpa, buildFallbackAtom(st, sl, safe_size, line_mult));
        }
        return;
    };
    if (r_font.kind == .fallback or r_font.hb_face == null) {
        for (slots) |*sl| {
            try atoms.append(gpa, buildFallbackAtom(st, sl, safe_size, line_mult));
        }
        return;
    }

    const run_start_abs = slots[0].utf8_start;
    const run_end_abs = slots[slots.len - 1].utf8_end;
    const item_off: u32 = run_start_abs - para_byte_base;
    const item_len: usize = run_end_abs - run_start_abs;
    const is_rtl = (first.bidi_level & 1) != 0;

    var has_cursive = false;
    for (slots) |sl| {
        if (sl.flags.has_cursive) {
            has_cursive = true;
            break;
        }
    }

    hb_c.hb_buffer_reset(hb_buf);
    hb_c.hb_buffer_set_cluster_level(hb_buf, HB_BUFFER_CLUSTER_LEVEL_MONOTONE_GRAPHEMES);
    hb_c.hb_buffer_add_utf8(hb_buf, para_slice.ptr, @intCast(para_slice.len), item_off, @intCast(item_len));
    hb_c.hb_buffer_set_direction(hb_buf, if (is_rtl) HB_DIRECTION_RTL else HB_DIRECTION_LTR);
    if (!isNeutralScript(first.script)) {
        hb_c.hb_buffer_set_script(hb_buf, first.script);
    }
    const eff_locale = if (st.locale.len > 0) st.locale else para_locale;
    if (eff_locale.len > 0) {
        if (hb_c.hb_language_from_string(eff_locale.ptr, @intCast(eff_locale.len))) |lang| {
            hb_c.hb_buffer_set_language(hb_buf, lang);
        }
    }
    var flags: c_uint = 0;
    if (item_off == 0) flags |= HB_BUFFER_FLAG_BOT;
    if (force_eot or item_off + item_len >= para_slice.len) flags |= HB_BUFFER_FLAG_EOT;
    hb_c.hb_buffer_set_flags(hb_buf, flags);
    hb_c.hb_buffer_guess_segment_properties(hb_buf);

    const scale_26_6: c_int = @max(@as(c_int, 64), @as(c_int, @intFromFloat(@round(safe_size * 64.0))));
    const hbf = try hb_font_cache.getOrCreate(
        r_font.hb_face.?,
        safe_size,
        scale_26_6,
        r_font.variations_applied,
        r_font.variations[0..r_font.var_count],
    );
    defer if (hbf.owned) hb_c.hb_font_destroy(hbf.font);

    var feat_buf: [3]hb_feature_t = undefined;
    var feat_count: c_uint = 0;
    if (@abs(st.letter_spacing) > 1e-3 and !has_cursive) {
        feat_buf[0] = .{ .tag = hbTag("liga"), .value = 0, .start = 0, .end = std.math.maxInt(c_uint) };
        feat_buf[1] = .{ .tag = hbTag("clig"), .value = 0, .start = 0, .end = std.math.maxInt(c_uint) };
        feat_buf[2] = .{ .tag = hbTag("calt"), .value = 0, .start = 0, .end = std.math.maxInt(c_uint) };
        feat_count = 3;
    }

    hb_c.hb_shape(hbf.font, hb_buf, if (feat_count > 0) &feat_buf else null, feat_count);

    var info_len: c_uint = 0;
    var pos_len: c_uint = 0;
    const infos_ptr = hb_c.hb_buffer_get_glyph_infos(hb_buf, &info_len);
    const pos_ptr = hb_c.hb_buffer_get_glyph_positions(hb_buf, &pos_len);
    const n_glyphs = @min(info_len, pos_len);
    if (n_glyphs == 0 or infos_ptr == null or pos_ptr == null) return;

    const infos = infos_ptr.?[0..n_glyphs];
    const positions = pos_ptr.?[0..n_glyphs];
    const retained_source = try makeGlyphSource(gpa, r_font, ct_fonts, dw_faces, dw_blobs, ft_faces);

    // Emit cluster groups in logical (ascending UTF-8 byte) order so UAX #14 line wrapping
    // stays monotone, while preserving HarfBuzz's intra-cluster glyph order.
    const emitRange = struct {
        fn run(
            a_gpa: std.mem.Allocator,
            dst: *std.ArrayListUnmanaged(types.ShapedAtom),
            p_base: u32,
            slice_info: []const hb_glyph_info_t,
            slice_pos: []const hb_glyph_position_t,
            c_start_rel: u32,
            c_end_rel: u32,
            run_slots: []const ClusterSlot,
            slot_hint: *usize,
            style: ir.TextStyle,
            sz: f32,
            src_tmpl: types.GlyphSource,
            rf: *const ResolvedClusterFont,
            b_lvl: u8,
        ) !void {
            const c_start_abs = p_base + c_start_rel;
            const c_end_abs = p_base + c_end_rel;
            var si = @min(slot_hint.*, run_slots.len - 1);
            while (si > 0 and run_slots[si].utf8_start > c_start_abs) si -= 1;
            while (si + 1 < run_slots.len and run_slots[si].utf8_end <= c_start_abs) si += 1;
            slot_hint.* = si;
            const rep_slot = &run_slots[si];
            for (slice_info, slice_pos, 0..) |gi, gp, idx| {
                const gid: u16 = if (gi.codepoint <= std.math.maxInt(u16)) @intCast(gi.codepoint) else 0;
                const adv_raw = @max(0.0, @as(f32, @floatFromInt(gp.x_advance)) / 64.0);
                const adv = if (rep_slot.flags.first_cp == '\t') @max(adv_raw, sz * 0.55 * 4.0) else adv_raw;
                try dst.append(a_gpa, .{
                    .source = if (gid != 0 or rep_slot.flags.is_space) reuseGlyphSource(src_tmpl, rep_slot.flags.first_cp) else .{ .fallback_cp = rep_slot.flags.first_cp },
                    .glyph_id = gid,
                    .is_color = rf.is_color or rep_slot.flags.prefer_emoji,
                    .utf8_start = c_start_abs,
                    .utf8_end = c_end_abs,
                    .advance = adv,
                    .x_offset = @as(f32, @floatFromInt(gp.x_offset)) / 64.0,
                    .y_offset = -@as(f32, @floatFromInt(gp.y_offset)) / 64.0,
                    .ascent = rf.ascent,
                    .descent = rf.descent,
                    .line_height = rf.line_height,
                    .font_size = sz,
                    .color = style.color,
                    .text_align = style.text_align,
                    .bidi_level = b_lvl,
                    .is_newline = false,
                    .is_space = (idx == 0) and rep_slot.flags.is_space,
                    .can_break_before = false,
                    .style_letter_spacing = style.letter_spacing,
                    .style_word_spacing = style.word_spacing,
                    .decoration = style.decoration,
                    .decoration_style = style.decoration_style,
                    .decoration_color = style.decoration_color orelse style.color,
                    .decoration_thickness_mult = style.decoration_thickness_multiplier,
                    .underline_offset = rf.dec.underline_offset,
                    .underline_thickness = rf.dec.underline_thickness,
                    .strikeout_offset = rf.dec.strikeout_offset,
                    .strikeout_thickness = rf.dec.strikeout_thickness,
                });
            }
        }
    }.run;

    const item_end_rel: u32 = item_off + @as(u32, @intCast(item_len));
    var slot_hint: usize = 0;
    if (!is_rtl) {
        var gi: usize = 0;
        while (gi < infos.len) {
            const c_start = infos[gi].cluster;
            var ge = gi + 1;
            while (ge < infos.len and infos[ge].cluster == c_start) ge += 1;
            const c_end = if (ge < infos.len) infos[ge].cluster else item_end_rel;
            try emitRange(
                gpa,
                atoms,
                para_byte_base,
                infos[gi..ge],
                positions[gi..ge],
                c_start,
                @max(c_start, c_end),
                slots,
                &slot_hint,
                st,
                safe_size,
                retained_source,
                r_font,
                first.bidi_level,
            );
            gi = ge;
        }
    } else {
        var ge: usize = infos.len;
        while (ge > 0) {
            const c_start = infos[ge - 1].cluster;
            var gs = ge - 1;
            while (gs > 0 and infos[gs - 1].cluster == c_start) gs -= 1;
            // RTL `infos` descend in logical byte offset, so the logically next cluster precedes `gs`.
            const c_end = if (gs > 0) infos[gs - 1].cluster else item_end_rel;
            try emitRange(
                gpa,
                atoms,
                para_byte_base,
                infos[gs..ge],
                positions[gs..ge],
                c_start,
                @max(c_start, c_end),
                slots,
                &slot_hint,
                st,
                safe_size,
                retained_source,
                r_font,
                first.bidi_level,
            );
            ge = gs;
        }
    }
}

const ParaItem = union(enum) {
    text: struct {
        start: u32,
        end: u32,
        style: ir.TextStyle,
        mem_entry: ?MemoryFontRef,
    },
    placeholder: struct {
        start: u32,
        end: u32,
        style: ir.TextStyle,
        spec: ir.InlinePlaceholder,
    },
};

fn buildHardParagraph(
    gpa: std.mem.Allocator,
    bridge: *const TypoBridge,
    hb_buf: *anyopaque,
    style_font_cache: *ParagraphStyleFontCache,
    hb_font_cache: *HbFontCache,
    gclusters: []const unicode.GraphemeCluster,
    full_text: []const u8,
    p_start: u32,
    p_end: u32,
    base_dir: ir.TextDirection,
    para_locale: []const u8,
    items: []const ParaItem,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
    atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
) !void {
    if (comptime !types.use_harfbuzz) return;
    const p_slice = full_text[p_start..p_end];
    if (p_slice.len == 0 and items.len == 0) return;

    var sb_levels_ptr: ?[*]const u8 = null;
    var sb_para: ?*anyopaque = null;
    var sb_algo: ?*anyopaque = null;
    defer {
        if (sb_para) |sp| hb_c.SBParagraphRelease(sp);
        if (sb_algo) |sa| hb_c.SBAlgorithmRelease(sa);
    }

    if (p_slice.len > 0) {
        const seq = SBCodepointSequence{
            .stringEncoding = SBStringEncodingUTF8,
            .stringBuffer = p_slice.ptr,
            .stringLength = p_slice.len,
        };
        sb_algo = hb_c.SBAlgorithmCreate(&seq);
        if (sb_algo) |algo| {
            const req_lvl: u8 = switch (base_dir) {
                .ltr => 0,
                .rtl => 1,
                .auto => SBLevelDefaultLTR,
            };
            sb_para = hb_c.SBAlgorithmCreateParagraph(algo, 0, p_slice.len, req_lvl);
            if (sb_para) |sp| {
                sb_levels_ptr = hb_c.SBParagraphGetLevelsPtr(sp);
            }
        }
    }

    const default_lvl: u8 = if (base_dir == .rtl) 1 else 0;
    const p_levels: ?[]const u8 = if (sb_levels_ptr) |ptr| ptr[0..p_slice.len] else null;

    var run_slots: std.ArrayListUnmanaged(ClusterSlot) = .empty;
    defer run_slots.deinit(gpa);
    var overflow_fonts: std.ArrayListUnmanaged(ResolvedClusterFont) = .empty;
    defer {
        for (overflow_fonts.items) |*of| of.deinitOwned();
        overflow_fonts.deinit(gpa);
    }

    var gc_idx: usize = 0;
    for (items) |it| {
        switch (it) {
            .placeholder => |ph| {
                const pm = layout.placeholderLineMetrics(ph.spec);
                const rel = ph.start - p_start;
                const b_lvl = if (p_levels != null and rel < p_levels.?.len) p_levels.?[rel] else default_lvl;
                try atoms.append(gpa, .{
                    .source = .{ .fallback_cp = 0xFFFC },
                    .glyph_id = 0,
                    .is_color = false,
                    .utf8_start = ph.start,
                    .utf8_end = ph.end,
                    .advance = @max(0.0, ph.spec.width),
                    .x_offset = 0,
                    .y_offset = 0,
                    .ascent = pm.ascent,
                    .descent = pm.descent,
                    .line_height = pm.line_height,
                    .font_size = @max(1.0, ph.style.size),
                    .color = ph.style.color,
                    .text_align = ph.style.text_align,
                    .bidi_level = b_lvl,
                    .is_newline = false,
                    .is_space = false,
                    .can_break_before = atoms.items.len > 0 and !atoms.items[atoms.items.len - 1].is_newline,
                    .is_placeholder = true,
                    .placeholder_spec = ph.spec,
                });
            },
            .text => |tx| {
                if (tx.end <= tx.start) continue;
                const safe_size = @max(1.0, tx.style.size);
                const line_mult = @max(1.0, tx.style.line_height_multiplier);
                const eff_locale = if (tx.style.locale.len > 0) tx.style.locale else para_locale;
                const style_entry = style_font_cache.getOrCreate(bridge, tx.style, eff_locale, tx.mem_entry, safe_size, line_mult);

                for (overflow_fonts.items) |*of| of.deinitOwned();
                overflow_fonts.clearRetainingCapacity();
                run_slots.clearRetainingCapacity();
                try run_slots.ensureTotalCapacity(gpa, tx.end - tx.start);

                while (gc_idx > 0 and gclusters[gc_idx].start > tx.start) gc_idx -= 1;
                while (gc_idx < gclusters.len and gclusters[gc_idx].end <= tx.start) gc_idx += 1;

                var cursor: u32 = tx.start;
                while (cursor < tx.end) {
                    var c_end: u32 = tx.end;
                    if (gc_idx < gclusters.len and gclusters[gc_idx].start <= cursor and gclusters[gc_idx].end > cursor) {
                        c_end = @min(tx.end, gclusters[gc_idx].end);
                        if (gclusters[gc_idx].end <= tx.end) gc_idx += 1;
                    } else {
                        const d = unicode.decodeUtf8Next(full_text[cursor..tx.end], 0);
                        c_end = cursor + @as(u32, @intCast(d.next));
                    }
                    const c_slice = full_text[cursor..c_end];
                    const cf = inspectCluster(c_slice);
                    const rel = cursor - p_start;
                    const b_lvl = if (p_levels != null and rel < p_levels.?.len) p_levels.?[rel] else default_lvl;
                    const fref = try resolveClusterFont(gpa, bridge, tx.style, para_locale, tx.mem_entry, style_entry, &overflow_fonts, safe_size, line_mult, c_slice, cf);

                    try run_slots.append(gpa, .{
                        .utf8_start = cursor,
                        .utf8_end = c_end,
                        .bidi_level = b_lvl,
                        .script = detectClusterScript(c_slice),
                        .flags = cf,
                        .font_ref = fref,
                    });
                    cursor = c_end;
                }

                resolveSlotScripts(run_slots.items);

                var r_i: usize = 0;
                while (r_i < run_slots.items.len) {
                    const head = &run_slots.items[r_i];
                    const head_font = resolveFontRef(head.font_ref, style_entry, overflow_fonts.items);
                    var r_end = r_i + 1;
                    while (r_end < run_slots.items.len) : (r_end += 1) {
                        const nxt = &run_slots.items[r_end];
                        if (nxt.bidi_level != head.bidi_level) break;
                        if (nxt.script != head.script) break;
                        const nxt_font = resolveFontRef(nxt.font_ref, style_entry, overflow_fonts.items);
                        if (head_font == null and nxt_font == null) continue;
                        if (head_font == null or nxt_font == null) break;
                        if (nxt_font.?.kind != head_font.?.kind) break;
                        if (nxt_font.?.font_hash != head_font.?.font_hash) break;
                    }
                    try shapeHbRunIntoAtoms(
                        gpa,
                        hb_buf,
                        hb_font_cache,
                        p_slice,
                        p_start,
                        run_slots.items[r_i..r_end],
                        head_font,
                        tx.style,
                        para_locale,
                        safe_size,
                        line_mult,
                        false,
                        ct_fonts,
                        dw_faces,
                        dw_blobs,
                        ft_faces,
                        atoms,
                    );
                    r_i = r_end;
                }
            },
        }
    }
}

pub fn shapeParagraph(
    gpa: std.mem.Allocator,
    bridge: *const TypoBridge,
    para_style: ir.ParagraphStyle,
    span_ops: []const ir.SpanOp,
    full_text: []const u8,
    gclusters: []const unicode.GraphemeCluster,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
    atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
    out_default_style: *ir.TextStyle,
    out_default_align: *ir.TextAlign,
    out_max_font_size: *f32,
) !void {
    if (comptime !types.use_harfbuzz) return;
    const hb_buf = hb_c.hb_buffer_create() orelse return error.OutOfMemory;
    defer hb_c.hb_buffer_destroy(hb_buf);
    var style_font_cache: ParagraphStyleFontCache = .{};
    defer style_font_cache.deinit();
    var hb_font_cache: HbFontCache = .{};
    defer hb_font_cache.deinit();

    var style_stack: std.ArrayListUnmanaged(ir.TextStyle) = .empty;
    defer style_stack.deinit(gpa);
    var para_items: std.ArrayListUnmanaged(ParaItem) = .empty;
    defer para_items.deinit(gpa);

    var default_style: ir.TextStyle = .{};
    var has_default_style = false;
    var default_align: ir.TextAlign = para_style.text_align orelse .left;
    var max_font_size: f32 = 14.0;
    var text_pos: u32 = 0;

    var cur_para_start: u32 = 0;
    var have_para_start = false;

    const findMem = struct {
        fn get(b: *const TypoBridge, fam: []const u8, req_weight: ir.FontWeight, req_style: ir.FontStyle) ?MemoryFontRef {
            b.mu.lock();
            defer b.mu.unlock();
            var best: ?MemoryFontRef = null;
            var best_score: u32 = std.math.maxInt(u32);
            var i = b.mem_fonts.items.len;
            while (i > 0) {
                i -= 1;
                const item = b.mem_fonts.items[i];
                if (std.ascii.eqlIgnoreCase(item.alias, fam)) {
                    const score = matchMemoryFontScore(item.weight, item.style, req_weight, req_style);
                    if (score < best_score) {
                        best_score = score;
                        best = item;
                        if (score == 0) return best;
                    }
                }
            }
            return best;
        }
    }.get;

    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                max_font_size = @max(max_font_size, @max(1.0, st.size));
                if (!has_default_style and atoms.items.len == 0 and para_items.items.len == 0) {
                    default_align = para_style.text_align orelse st.text_align;
                    default_style = st;
                    has_default_style = true;
                }
                try style_stack.append(gpa, st);
            },
            .pop => {
                if (style_stack.items.len > 0) _ = style_stack.pop();
            },
            .placeholder => |spec| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else default_style;
                const ph_start: u32 = @intCast(@min(@as(usize, text_pos), full_text.len));
                const ph_end: u32 = @intCast(@min(@as(usize, ph_start) + 3, full_text.len));
                text_pos = ph_end;
                if (!have_para_start) {
                    cur_para_start = ph_start;
                    have_para_start = true;
                }
                try para_items.append(gpa, .{ .placeholder = .{
                    .start = ph_start,
                    .end = ph_end,
                    .style = st,
                    .spec = spec,
                } });
            },
            .text => |sl| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else default_style;
                const end_b: u32 = @intCast(@min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len));
                text_pos = @max(text_pos, end_b);
                if (end_b <= sl.start) continue;

                const safe_size = @max(1.0, st.size);
                const line_mult = @max(1.0, st.line_height_multiplier);
                const mem_ref = findMem(bridge, st.family, st.weight, st.style);
                var seg_s: u32 = sl.start;
                var c: u32 = sl.start;
                while (c <= end_b) {
                    const at_end = (c == end_b);
                    const is_crlf = !at_end and full_text[c] == '\r' and c + 1 < end_b and full_text[c + 1] == '\n';
                    const is_lf = !at_end and full_text[c] == '\n';
                    if (!at_end and !is_crlf and !is_lf) {
                        c += 1;
                        continue;
                    }
                    if (c > seg_s) {
                        if (!have_para_start) {
                            cur_para_start = seg_s;
                            have_para_start = true;
                        }
                        try para_items.append(gpa, .{ .text = .{
                            .start = seg_s,
                            .end = c,
                            .style = st,
                            .mem_entry = mem_ref,
                        } });
                    }
                    if (is_crlf or is_lf) {
                        const brk_len: u32 = if (is_crlf) 2 else 1;
                        const p_start = if (have_para_start) cur_para_start else c;
                        if (para_items.items.len > 0) {
                            try buildHardParagraph(
                                gpa,
                                bridge,
                                hb_buf,
                                &style_font_cache,
                                &hb_font_cache,
                                gclusters,
                                full_text,
                                p_start,
                                c,
                                para_style.base_direction,
                                para_style.locale,
                                para_items.items,
                                ct_fonts,
                                dw_faces,
                                dw_blobs,
                                ft_faces,
                                atoms,
                            );
                            para_items.clearRetainingCapacity();
                        }
                        have_para_start = false;
                        try atoms.append(gpa, .{
                            .source = .{ .fallback_cp = '\n' },
                            .glyph_id = 0,
                            .is_color = false,
                            .utf8_start = c,
                            .utf8_end = c + brk_len,
                            .advance = 0,
                            .x_offset = 0,
                            .y_offset = 0,
                            .ascent = @ceil(safe_size * 0.82),
                            .descent = @ceil(safe_size * 0.22),
                            .line_height = @ceil(safe_size * line_mult),
                            .font_size = safe_size,
                            .color = st.color,
                            .text_align = st.text_align,
                            .bidi_level = 0,
                            .is_newline = true,
                            .is_space = false,
                            .can_break_before = false,
                        });
                        c += brk_len;
                        seg_s = c;
                        cur_para_start = c;
                    } else {
                        c += 1;
                    }
                }
            },
        }
    }

    if (para_items.items.len > 0) {
        const last_it = para_items.items[para_items.items.len - 1];
        const p_end: u32 = switch (last_it) {
            .text => |tx| tx.end,
            .placeholder => |ph| ph.end,
        };
        const p_start = if (have_para_start) cur_para_start else p_end;
        try buildHardParagraph(
            gpa,
            bridge,
            hb_buf,
            &style_font_cache,
            &hb_font_cache,
            gclusters,
            full_text,
            p_start,
            p_end,
            para_style.base_direction,
            para_style.locale,
            para_items.items,
            ct_fonts,
            dw_faces,
            dw_blobs,
            ft_faces,
            atoms,
        );
    }

    out_default_style.* = default_style;
    out_default_align.* = default_align;
    out_max_font_size.* = max_font_size;
}

/// Shapes a standalone segment (e.g. ellipsis string `"…"`) using HarfBuzz.
pub fn shapeStandaloneText(
    gpa: std.mem.Allocator,
    bridge: *const TypoBridge,
    st: ir.TextStyle,
    base_dir: ir.TextDirection,
    text: []const u8,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
    out_atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
) !void {
    if (comptime !types.use_harfbuzz) return;
    if (text.len == 0) return;
    const gcl = try unicode.computeClusters(gpa, text);
    defer gpa.free(gcl);
    const ops = [_]ir.SpanOp{
        .{ .push = st },
        .{ .text = .{ .start = 0, .len = @intCast(text.len) } },
        .pop,
    };
    var def_st: ir.TextStyle = .{};
    var def_al: ir.TextAlign = .left;
    var max_sz: f32 = 14.0;
    try shapeParagraph(
        gpa,
        bridge,
        .{ .base_direction = base_dir, .locale = st.locale },
        &ops,
        text,
        gcl,
        ct_fonts,
        dw_faces,
        dw_blobs,
        ft_faces,
        out_atoms,
        &def_st,
        &def_al,
        &max_sz,
    );
}

/// Re-shapes the trailing cursive word before an ellipsis when `max_lines` truncates mid-word
/// so the final glyph receives its proper final/isolated cursive form instead of medial.
pub fn reshapeTruncatedCursiveTail(
    gpa: std.mem.Allocator,
    bridge: *const TypoBridge,
    atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
    line_start: usize,
    visible_end: *usize,
    accum_w: *f32,
    full_text: []const u8,
    span_ops: []const ir.SpanOp,
    base_dir: ir.TextDirection,
    para_locale: []const u8,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    ft_faces: *std.ArrayListUnmanaged(*ft.FtFaceInstance),
) !void {
    if (comptime !types.use_harfbuzz) return;
    if (visible_end.* <= line_start) return;
    const last = atoms.items[visible_end.* - 1];
    if (last.is_placeholder or last.is_space or last.utf8_end <= last.utf8_start or last.utf8_end > full_text.len) return;
    const last_cp = unicode.decodeUtf8Next(full_text[last.utf8_start..last.utf8_end], 0).cp;
    if (!layout.isCursiveScript(last_cp)) return;

    // Only re-shape if the cut actually interrupted a cursive word (next UTF-8 cp is also non-space/non-end).
    if (last.utf8_end >= full_text.len) return;
    const next_cp = unicode.decodeUtf8Next(full_text[last.utf8_end..], 0).cp;
    if (next_cp == ' ' or next_cp == '\t' or next_cp == '\n' or next_cp == '\r' or !layout.isCursiveScript(next_cp)) return;

    var word_start = visible_end.* - 1;
    var old_w: f32 = last.advance;
    while (word_start > line_start) {
        const prev = atoms.items[word_start - 1];
        if (prev.is_placeholder or prev.is_space or prev.bidi_level != last.bidi_level) break;
        if (prev.utf8_end <= prev.utf8_start or prev.utf8_end > full_text.len) break;
        const pcp = unicode.decodeUtf8Next(full_text[prev.utf8_start..prev.utf8_end], 0).cp;
        if (!layout.isCursiveScript(pcp)) break;
        word_start -= 1;
        old_w += prev.advance;
    }

    const tail_b_start = atoms.items[word_start].utf8_start;
    const tail_b_end = last.utf8_end;
    if (tail_b_end <= tail_b_start or tail_b_end > full_text.len) return;

    const tail_slice = full_text[tail_b_start..tail_b_end];
    const gcl = try unicode.computeClusters(gpa, tail_slice);
    defer gpa.free(gcl);

    // Replay active SpanOps clipped to `[tail_b_start..tail_b_end)` so span family/weight/style/variations/locale survive.
    var style_stack: std.ArrayListUnmanaged(ir.TextStyle) = .empty;
    defer style_stack.deinit(gpa);
    var tail_ops: std.ArrayListUnmanaged(ir.SpanOp) = .empty;
    defer tail_ops.deinit(gpa);
    var fallback_st: ir.TextStyle = .{
        .size = last.font_size,
        .color = last.color,
        .text_align = last.text_align,
        .decoration = last.decoration,
        .decoration_style = last.decoration_style,
        .decoration_color = last.decoration_color,
        .decoration_thickness_multiplier = last.decoration_thickness_mult,
    };
    var has_default_st = false;
    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                if (!has_default_st) {
                    fallback_st = st;
                    has_default_st = true;
                }
                try style_stack.append(gpa, st);
            },
            .pop => {
                if (style_stack.items.len > 0) _ = style_stack.pop();
            },
            .placeholder => {},
            .text => |sl| {
                const seg_s = sl.start;
                const seg_e: u32 = @intCast(@min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len));
                const ov_s = @max(seg_s, tail_b_start);
                const ov_e = @min(seg_e, tail_b_end);
                if (ov_e > ov_s) {
                    var active_st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else fallback_st;
                    active_st.letter_spacing = 0;
                    active_st.word_spacing = 0;
                    try tail_ops.append(gpa, .{ .push = active_st });
                    try tail_ops.append(gpa, .{ .text = .{ .start = ov_s - tail_b_start, .len = ov_e - ov_s } });
                    try tail_ops.append(gpa, .pop);
                }
            },
        }
    }
    if (tail_ops.items.len == 0) {
        fallback_st.letter_spacing = 0;
        fallback_st.word_spacing = 0;
        try tail_ops.append(gpa, .{ .push = fallback_st });
        try tail_ops.append(gpa, .{ .text = .{ .start = 0, .len = @intCast(tail_slice.len) } });
        try tail_ops.append(gpa, .pop);
    }

    var tail_atoms: std.ArrayListUnmanaged(types.ShapedAtom) = .empty;
    defer tail_atoms.deinit(gpa);
    var def_st: ir.TextStyle = .{};
    var def_al: ir.TextAlign = .left;
    var max_sz: f32 = 14.0;
    try shapeParagraph(
        gpa,
        bridge,
        .{ .base_direction = if (base_dir == .auto) .rtl else base_dir, .locale = para_locale },
        tail_ops.items,
        tail_slice,
        gcl,
        ct_fonts,
        dw_faces,
        dw_blobs,
        ft_faces,
        &tail_atoms,
        &def_st,
        &def_al,
        &max_sz,
    );
    if (tail_atoms.items.len == 0) return;

    var new_w: f32 = 0;
    for (tail_atoms.items) |*ta| {
        ta.utf8_start += tail_b_start;
        ta.utf8_end += tail_b_start;
        ta.bidi_level = last.bidi_level;
        new_w += ta.advance;
    }

    const old_len = visible_end.* - word_start;
    try atoms.replaceRange(gpa, word_start, old_len, tail_atoms.items);
    visible_end.* = word_start + tail_atoms.items.len;
    accum_w.* = @max(0.0, accum_w.* - old_w + new_w);
}

/// Post-wrap UAX #9 L1/L2 visual reordering of a line's `ShapedAtom` slice.
/// Preserves intra-cluster glyph order (HarfBuzz already orders multiple glyphs
/// inside one RTL cluster visually L->R) while reversing cluster order for L2.
/// Returns `true` when any atom on the line carries a non-zero BiDi level.
pub fn reorderLineVisual(gpa: std.mem.Allocator, line_atoms: []types.ShapedAtom, base_dir: ir.TextDirection) !bool {
    if (line_atoms.len == 0) return false;
    var has_rtl = false;
    var max_level: u8 = 0;
    var min_odd: u8 = 255;
    for (line_atoms) |a| {
        if ((a.bidi_level & 1) != 0) has_rtl = true;
        if (a.bidi_level > max_level) max_level = a.bidi_level;
        if ((a.bidi_level & 1) != 0 and a.bidi_level < min_odd) min_odd = a.bidi_level;
    }
    if (!has_rtl or min_odd == 255) return false;
    if (line_atoms.len == 1) return true;

    const base_lvl: u8 = if (base_dir == .rtl) 1 else 0;
    // L1: Reset trailing whitespace at the logical end of the wrapped line to base paragraph level.
    var ti: usize = line_atoms.len;
    while (ti > 0) {
        ti -= 1;
        if (!line_atoms[ti].is_space or line_atoms[ti].is_ellipsis) break;
        line_atoms[ti].bidi_level = base_lvl;
    }
    // Recompute max/min_odd after L1 reset.
    max_level = 0;
    min_odd = 255;
    for (line_atoms) |a| {
        if (a.bidi_level > max_level) max_level = a.bidi_level;
        if ((a.bidi_level & 1) != 0 and a.bidi_level < min_odd) min_odd = a.bidi_level;
    }
    if (min_odd == 255) return true;

    const ClusterSpan = struct { start: usize, end: usize };
    var c_spans: std.ArrayListUnmanaged(ClusterSpan) = .empty;
    defer c_spans.deinit(gpa);
    var scratch = try gpa.alloc(types.ShapedAtom, line_atoms.len);
    defer gpa.free(scratch);

    var lvl: u8 = max_level;
    while (lvl >= min_odd) : (lvl -= 1) {
        var i: usize = 0;
        while (i < line_atoms.len) {
            if (line_atoms[i].bidi_level < lvl) {
                i += 1;
                continue;
            }
            var j = i + 1;
            while (j < line_atoms.len and line_atoms[j].bidi_level >= lvl) : (j += 1) {}
            if (j - i > 1) {
                c_spans.clearRetainingCapacity();
                var ci = i;
                while (ci < j) {
                    var ce = ci + 1;
                    if (!line_atoms[ci].is_placeholder) {
                        while (ce < j and
                            !line_atoms[ce].is_placeholder and
                            line_atoms[ce].is_ellipsis == line_atoms[ci].is_ellipsis and
                            line_atoms[ce].utf8_start == line_atoms[ci].utf8_start) : (ce += 1)
                        {}
                    }
                    try c_spans.append(gpa, .{ .start = ci, .end = ce });
                    ci = ce;
                }
                if (c_spans.items.len > 1) {
                    var w: usize = 0;
                    var k = c_spans.items.len;
                    while (k > 0) {
                        k -= 1;
                        const cs = c_spans.items[k];
                        const len = cs.end - cs.start;
                        @memcpy(scratch[w .. w + len], line_atoms[cs.start..cs.end]);
                        w += len;
                    }
                    @memcpy(line_atoms[i..j], scratch[0..w]);
                }
            }
            i = j;
        }
        if (lvl == 0) break;
    }
    return true;
}

fn findClusterForByteBinary(gclusters: []const unicode.GraphemeCluster, byte_off: u32) ?usize {
    if (gclusters.len == 0) return null;
    var lo: usize = 0;
    var hi: usize = gclusters.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (gclusters[mid].end <= byte_off) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < gclusters.len and byte_off >= gclusters[lo].start and byte_off < gclusters[lo].end) {
        return lo;
    }
    return null;
}

/// Converts a visually reordered BiDi line into `ClusterRecord`s with each record's
/// `visual_x` computed from visual order, while sorting the emitted line slice by
/// `utf8_start` ascending so `ir.zig` binary search queries remain exact.
pub fn appendVisualLineClusters(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(ir.ClusterRecord),
    gclusters: []const unicode.GraphemeCluster,
    line_idx: u32,
    line_left: f32,
    visible_atoms: []const types.ShapedAtom,
    trailing_ws_atoms: []const types.ShapedAtom,
    hard_break_atom: ?types.ShapedAtom,
) !void {
    var line_clusters: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
    defer line_clusters.deinit(gpa);

    var pen_x = line_left;
    var ai: usize = 0;
    while (ai < visible_atoms.len) {
        const first = visible_atoms[ai];
        if (first.is_ellipsis) {
            pen_x += first.advance;
            ai += 1;
            continue;
        }
        const atom_x = pen_x;
        const first_gc = findClusterForByteBinary(gclusters, first.utf8_start);

        if (first_gc) |gc_start_idx| {
            var gc_end_idx = gc_start_idx + 1;
            while (gc_end_idx < gclusters.len and gclusters[gc_end_idx].start < first.utf8_end) {
                gc_end_idx += 1;
            }
            if (gc_end_idx - gc_start_idx > 1) {
                const span_start = gclusters[gc_start_idx].start;
                const span_end = gclusters[gc_end_idx - 1].end;
                var total_adv = first.advance;
                var max_asc = first.ascent;
                var max_desc = first.descent;
                pen_x += first.advance;
                ai += 1;
                while (ai < visible_atoms.len) {
                    const nxt = visible_atoms[ai];
                    if (nxt.is_placeholder or nxt.is_ellipsis or nxt.utf8_start < span_start or nxt.utf8_start >= span_end) break;
                    total_adv += nxt.advance;
                    max_asc = @max(max_asc, nxt.ascent);
                    max_desc = @max(max_desc, nxt.descent);
                    pen_x += nxt.advance;
                    ai += 1;
                }
                try layout.emitLigatureSubClusters(
                    gpa,
                    &line_clusters,
                    gclusters[gc_start_idx..gc_end_idx],
                    line_idx,
                    atom_x,
                    total_adv,
                    max_asc,
                    max_desc,
                    first.bidi_level,
                );
                continue;
            }

            const gc = gclusters[gc_start_idx];
            var total_adv = first.advance;
            var max_asc = first.ascent;
            var max_desc = first.descent;
            const bidi_level = first.bidi_level;
            pen_x += first.advance;
            ai += 1;

            // Both bounds are required because reversed RTL clusters satisfy `nxt.utf8_start < gc.start`.
            while (ai < visible_atoms.len) {
                const nxt = visible_atoms[ai];
                if (nxt.is_ellipsis or nxt.utf8_start < gc.start or nxt.utf8_start >= gc.end) break;
                total_adv += nxt.advance;
                max_asc = @max(max_asc, nxt.ascent);
                max_desc = @max(max_desc, nxt.descent);
                pen_x += nxt.advance;
                ai += 1;
            }

            try line_clusters.append(gpa, .{
                .utf8_start = gc.start,
                .utf8_end = gc.end,
                .line_idx = line_idx,
                .visual_x = atom_x,
                .advance = total_adv,
                .ascent = max_asc,
                .descent = max_desc,
                .bidi_level = bidi_level,
                .flags = .{ .is_placeholder = gc.is_placeholder },
                .placeholder_idx = if (gc.is_placeholder) first.placeholder_idx else 0,
            });
        } else {
            pen_x += first.advance;
            ai += 1;
            if (first.utf8_end > first.utf8_start) {
                try line_clusters.append(gpa, .{
                    .utf8_start = first.utf8_start,
                    .utf8_end = first.utf8_end,
                    .line_idx = line_idx,
                    .visual_x = atom_x,
                    .advance = first.advance,
                    .ascent = first.ascent,
                    .descent = first.descent,
                    .bidi_level = first.bidi_level,
                });
            }
        }
    }

    std.mem.sort(ir.ClusterRecord, line_clusters.items, {}, struct {
        fn lessThan(_: void, a: ir.ClusterRecord, b: ir.ClusterRecord) bool {
            if (a.utf8_start != b.utf8_start) return a.utf8_start < b.utf8_start;
            return a.utf8_end < b.utf8_end;
        }
    }.lessThan);
    try out.appendSlice(gpa, line_clusters.items);

    var tw_i: usize = 0;
    while (tw_i < trailing_ws_atoms.len) {
        const tw = trailing_ws_atoms[tw_i];
        const gc_idx = findClusterForByteBinary(gclusters, tw.utf8_start);
        if (gc_idx) |gi| {
            const gc = gclusters[gi];
            while (tw_i < trailing_ws_atoms.len and trailing_ws_atoms[tw_i].utf8_start >= gc.start and trailing_ws_atoms[tw_i].utf8_start < gc.end) {
                tw_i += 1;
            }
            try out.append(gpa, .{
                .utf8_start = gc.start,
                .utf8_end = gc.end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = 0,
                .ascent = tw.ascent,
                .descent = tw.descent,
                .bidi_level = tw.bidi_level,
                .flags = .{ .is_trailing_ws = true },
            });
        } else {
            tw_i += 1;
            try out.append(gpa, .{
                .utf8_start = tw.utf8_start,
                .utf8_end = tw.utf8_end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = 0,
                .ascent = tw.ascent,
                .descent = tw.descent,
                .bidi_level = tw.bidi_level,
                .flags = .{ .is_trailing_ws = true },
            });
        }
    }

    if (hard_break_atom) |hb| {
        try out.append(gpa, .{
            .utf8_start = hb.utf8_start,
            .utf8_end = hb.utf8_end,
            .line_idx = line_idx,
            .visual_x = pen_x,
            .advance = 0,
            .ascent = hb.ascent,
            .descent = hb.descent,
            .bidi_level = hb.bidi_level,
            .flags = .{ .is_hard_break = true },
        });
    }
}

test "PR-3: reorderLineVisual UAX #9 L1 trailing ws reset and L2 multi-glyph cluster preservation" {
    const gpa = std.testing.allocator;
    const base_atom = types.ShapedAtom{
        .source = .{ .fallback_cp = 'a' },
        .glyph_id = 1,
        .is_color = false,
        .utf8_start = 0,
        .utf8_end = 1,
        .advance = 10,
        .x_offset = 0,
        .y_offset = 0,
        .ascent = 10,
        .descent = 3,
        .line_height = 14,
        .font_size = 14,
        .color = geom.Color.rgba(0, 0, 0, 1),
        .text_align = .left,
        .bidi_level = 0,
        .is_newline = false,
        .is_space = false,
        .can_break_before = false,
    };

    // Logical: LTR "A "(0,0) + RTL cluster1(10..12, multi-glyph g1a,g1b) + RTL cluster2(12..14, g2) + trailing space(14..15, lvl=1)
    var line = [_]types.ShapedAtom{
        blk: {
            var a = base_atom;
            a.utf8_start = 0;
            a.utf8_end = 1;
            a.glyph_id = 10;
            a.bidi_level = 0;
            break :blk a;
        },
        blk: {
            var a = base_atom;
            a.utf8_start = 1;
            a.utf8_end = 2;
            a.glyph_id = 11;
            a.is_space = true;
            a.bidi_level = 0;
            break :blk a;
        },
        blk: {
            var a = base_atom;
            a.utf8_start = 10;
            a.utf8_end = 12;
            a.glyph_id = 101;
            a.bidi_level = 1;
            break :blk a;
        },
        blk: {
            var a = base_atom;
            a.utf8_start = 10;
            a.utf8_end = 12;
            a.glyph_id = 102;
            a.bidi_level = 1;
            break :blk a;
        },
        blk: {
            var a = base_atom;
            a.utf8_start = 12;
            a.utf8_end = 14;
            a.glyph_id = 201;
            a.bidi_level = 1;
            break :blk a;
        },
        blk: {
            var a = base_atom;
            a.utf8_start = 14;
            a.utf8_end = 15;
            a.glyph_id = 11;
            a.is_space = true;
            a.bidi_level = 1;
            break :blk a;
        },
    };

    _ = try reorderLineVisual(gpa, &line, .ltr);

    // L1 resets trailing space(14..15) to base level 0; L2 reverses RTL run [10..12, 12..14] -> [12..14, 10..12]
    // while keeping multi-glyph cluster (101, 102) in its intra-cluster visual order!
    try std.testing.expectEqual(@as(u16, 10), line[0].glyph_id);
    try std.testing.expectEqual(@as(u16, 11), line[1].glyph_id);
    try std.testing.expectEqual(@as(u16, 201), line[2].glyph_id);
    try std.testing.expectEqual(@as(u16, 101), line[3].glyph_id);
    try std.testing.expectEqual(@as(u16, 102), line[4].glyph_id);
    try std.testing.expectEqual(@as(u16, 11), line[5].glyph_id);
    try std.testing.expectEqual(@as(u8, 0), line[5].bidi_level);
}

test "resolveSlotScripts: UAX #24 Common/Inherited attachment and multi-script separation" {
    const dummy_flags = ClusterFlags{
        .first_cp = 'a',
        .base_cp = 'a',
        .prefer_emoji = false,
        .force_text = false,
        .is_space = false,
        .has_cursive = false,
    };
    const hb_deva = hbTag("Deva");
    const hb_arab = hbTag("Arab");
    var slots = [_]ClusterSlot{
        .{ .utf8_start = 0, .utf8_end = 1, .bidi_level = 0, .script = HB_SCRIPT_COMMON, .flags = dummy_flags, .font_ref = .none },
        .{ .utf8_start = 1, .utf8_end = 2, .bidi_level = 0, .script = HB_SCRIPT_LATIN, .flags = dummy_flags, .font_ref = .none },
        .{ .utf8_start = 2, .utf8_end = 3, .bidi_level = 0, .script = HB_SCRIPT_COMMON, .flags = dummy_flags, .font_ref = .none },
        .{ .utf8_start = 3, .utf8_end = 6, .bidi_level = 0, .script = hb_deva, .flags = dummy_flags, .font_ref = .none },
        .{ .utf8_start = 6, .utf8_end = 9, .bidi_level = 0, .script = HB_SCRIPT_INHERITED, .flags = dummy_flags, .font_ref = .none },
        .{ .utf8_start = 9, .utf8_end = 11, .bidi_level = 1, .script = hb_arab, .flags = dummy_flags, .font_ref = .none },
    };
    resolveSlotScripts(&slots);
    try std.testing.expectEqual(HB_SCRIPT_LATIN, slots[0].script);
    try std.testing.expectEqual(HB_SCRIPT_LATIN, slots[1].script);
    try std.testing.expectEqual(HB_SCRIPT_LATIN, slots[2].script);
    try std.testing.expectEqual(hb_deva, slots[3].script);
    try std.testing.expectEqual(hb_deva, slots[4].script);
    try std.testing.expectEqual(hb_arab, slots[5].script);
    _ = sys_fc;
}

test "R1-H1: sys_match_cache hits/negative-misses and StyleFallbackBucket deduplication without leaks" {
    const gpa = std.testing.allocator;
    var mu: types.AtomicSpinLock = .{};
    const ft_lib = try ft.FtLibrary.create(gpa);
    defer ft_lib.release();
    var mem_fonts: std.ArrayListUnmanaged(MemoryFontRef) = .empty;
    defer mem_fonts.deinit(gpa);
    var sys_ft_cache: std.ArrayListUnmanaged(SysFtCacheEntry) = .empty;
    defer {
        for (sys_ft_cache.items) |se| {
            deinitSysFtCacheEntry(gpa, se);
        }
        sys_ft_cache.deinit(gpa);
    }
    var hb_face_cache: std.ArrayListUnmanaged(HbFaceCacheEntry) = .empty;
    defer {
        for (hb_face_cache.items) |he| releaseHbFace(he.hb_face);
        hb_face_cache.deinit(gpa);
    }
    var sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty;
    defer {
        var it = sys_match_cache.valueIterator();
        while (it.next()) |vp| {
            if (vp.*) |m| gpa.free(m.path);
        }
        sys_match_cache.deinit(gpa);
    }
    var sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, StyleFallbackBucket) = .empty;
    defer sys_style_fb_cache.deinit(gpa);
    var style_font_cache: std.AutoHashMapUnmanaged(u64, StyleFontEntry) = .empty;
    defer {
        var sf_it = style_font_cache.valueIterator();
        while (sf_it.next()) |e| e.deinit();
        style_font_cache.deinit(gpa);
    }

    const bridge = TypoBridge{
        .gpa = gpa,
        .mu = &mu,
        .ft_lib = ft_lib,
        .mem_fonts = &mem_fonts,
        .sys_ft_cache = &sys_ft_cache,
        .hb_face_cache = &hb_face_cache,
        .sys_match_cache = &sys_match_cache,
        .sys_style_fb_cache = &sys_style_fb_cache,
        .style_font_cache = &style_font_cache,
    };

    // 1. Negative miss memoization: lookupOrMatchSystemFont returns null and caches null key.
    const neg_key = sys_fc.computeMatchCacheKey("MissingFamily", .w400, false, "", 0x10FFFF, false);
    try sys_match_cache.put(gpa, neg_key, null);
    try std.testing.expect(lookupOrMatchSystemFont(&bridge, "MissingFamily", .w400, false, "", 0x10FFFF, false) == null);

    // 2. Positive match memoization: lookupOrMatchSystemFont returns a freshly owned dupe of cached path.
    const pos_key = sys_fc.computeMatchCacheKey("SansTest", .w400, false, "en", 0x4E2D, false);
    try sys_match_cache.put(gpa, pos_key, .{
        .path = try gpa.dupe(u8, "/system/fonts/NotoSansCJK.ttc"),
        .face_index = 2,
    });
    const m1 = lookupOrMatchSystemFont(&bridge, "SansTest", .w400, false, "en", 0x4E2D, false).?;
    defer gpa.free(m1.path);
    try std.testing.expectEqualStrings("/system/fonts/NotoSansCJK.ttc", m1.path);
    try std.testing.expectEqual(@as(u32, 2), m1.face_index);

    // 3. StyleFallbackBucket deduplication across duplicate indices & cap at 16.
    const sk = sys_fc.computeStyleFallbackKey("SansTest", .w400, false, "zh-Hans", false);
    recordStyleFallbackIdx(&bridge, sk, 3);
    recordStyleFallbackIdx(&bridge, sk, 3);
    recordStyleFallbackIdx(&bridge, sk, 7);
    const bucket = sys_style_fb_cache.get(sk).?;
    try std.testing.expectEqual(@as(usize, 2), bucket.len);
    try std.testing.expectEqual(@as(usize, 3), bucket.indices[0]);
    try std.testing.expectEqual(@as(usize, 7), bucket.indices[1]);
}

test "shaper_hb: syncStyleFont*ToBridge OOM releases retained font without leak" {
    const base_gpa = std.testing.allocator;
    var failing = std.testing.FailingAllocator.init(base_gpa, .{ .fail_index = 0 });
    var mu: types.AtomicSpinLock = .{};
    const ft_lib = try ft.FtLibrary.create(base_gpa);
    defer ft_lib.release();
    var mem_fonts: std.ArrayListUnmanaged(MemoryFontRef) = .empty;
    defer mem_fonts.deinit(base_gpa);
    var sys_ft_cache: std.ArrayListUnmanaged(SysFtCacheEntry) = .empty;
    defer sys_ft_cache.deinit(base_gpa);
    var hb_face_cache: std.ArrayListUnmanaged(HbFaceCacheEntry) = .empty;
    defer {
        for (hb_face_cache.items) |he| releaseHbFace(he.hb_face);
        hb_face_cache.deinit(base_gpa);
    }
    var sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty;
    defer sys_match_cache.deinit(base_gpa);
    var sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, StyleFallbackBucket) = .empty;
    defer sys_style_fb_cache.deinit(base_gpa);
    var style_font_cache: std.AutoHashMapUnmanaged(u64, StyleFontEntry) = .empty;
    defer {
        var sf_it = style_font_cache.valueIterator();
        while (sf_it.next()) |e| e.deinit();
        style_font_cache.deinit(failing.allocator());
    }

    const bridge = TypoBridge{
        .gpa = failing.allocator(),
        .mu = &mu,
        .ft_lib = ft_lib,
        .mem_fonts = &mem_fonts,
        .sys_ft_cache = &sys_ft_cache,
        .hb_face_cache = &hb_face_cache,
        .sys_match_cache = &sys_match_cache,
        .sys_style_fb_cache = &sys_style_fb_cache,
        .style_font_cache = &style_font_cache,
    };

    var rf: ResolvedClusterFont = .{ .kind = .fallback, .font_hash = 0x1234 };
    defer rf.deinitOwned();
    if (comptime types.is_apple_ct and types.use_harfbuzz) {
        if (buildCtPrimaryFont(.{ .size = 14 }, null, 14)) |pct| {
            const init_bridge = TypoBridge{
                .gpa = base_gpa,
                .mu = &mu,
                .ft_lib = ft_lib,
                .mem_fonts = &mem_fonts,
                .sys_ft_cache = &sys_ft_cache,
                .hb_face_cache = &hb_face_cache,
                .sys_match_cache = &sys_match_cache,
                .sys_style_fb_cache = &sys_style_fb_cache,
                .style_font_cache = &style_font_cache,
            };
            if (fillCtResolved(&init_bridge, pct, 14, 1.2, false, null, false)) |resolved| {
                rf = resolved;
            } else {
                types.zrCtReleaseRefFn(pct);
            }
        }
    }

    const CtRetainCount = if (types.is_apple_ct) struct {
        extern fn CFGetRetainCount(cf: ?*const anyopaque) isize;
    } else struct {};
    const rc_before: isize = if (comptime types.is_apple_ct) (if (rf.ct_ptr) |p| CtRetainCount.CFGetRetainCount(p) else 0) else 0;

    syncStyleFontPrimaryToBridge(&bridge, 0xCAFE, &rf);
    syncStyleFontFallbackToBridge(&bridge, 0xBEEF, false, &rf);
    try std.testing.expectEqual(@as(usize, 0), style_font_cache.count());
    try std.testing.expect(failing.has_induced_failure);

    if (comptime types.is_apple_ct) {
        if (rf.ct_ptr) |p| {
            try std.testing.expectEqual(rc_before, CtRetainCount.CFGetRetainCount(p));
        }
    }
}

test "Issue #70: resolveCachedFtFace shares backing across multi-face .ttc and enforces LRU eviction" {
    if (comptime !types.use_freetype or !ttf.is_posix_fs) return;
    const gpa = std.testing.allocator;

    const f0 = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "TtcA", .weight = 400, .advance_w = 500 });
    defer gpa.free(f0);
    const f1 = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "TtcB", .weight = 700, .advance_w = 600 });
    defer gpa.free(f1);
    const ttc = try ttf.buildTestTtc2Faces(gpa, f0, f1);
    defer gpa.free(ttc);
    const ttf_a = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "SoloA", .weight = 400, .advance_w = 550 });
    defer gpa.free(ttf_a);
    const ttf_b = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "SoloB", .weight = 400, .advance_w = 580 });
    defer gpa.free(ttf_b);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "shared.ttc", .data = ttc });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "solo_a.ttf", .data = ttf_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "solo_b.ttf", .data = ttf_b });

    const ttc_path = try gpa.print(".zig-cache/tmp/{s}/shared.ttc", .{&tmp.sub_path});
    defer gpa.free(ttc_path);
    const ttf_a_path = try gpa.print(".zig-cache/tmp/{s}/solo_a.ttf", .{&tmp.sub_path});
    defer gpa.free(ttf_a_path);
    const ttf_b_path = try gpa.print(".zig-cache/tmp/{s}/solo_b.ttf", .{&tmp.sub_path});
    defer gpa.free(ttf_b_path);

    var mu: types.AtomicSpinLock = .{};
    const ft_lib = try ft.FtLibrary.create(gpa);
    defer ft_lib.release();
    var mem_fonts: std.ArrayListUnmanaged(MemoryFontRef) = .empty;
    defer mem_fonts.deinit(gpa);
    var sys_ft_cache: std.ArrayListUnmanaged(SysFtCacheEntry) = .empty;
    defer {
        for (sys_ft_cache.items) |se| deinitSysFtCacheEntry(gpa, se);
        sys_ft_cache.deinit(gpa);
    }
    var hb_face_cache: std.ArrayListUnmanaged(HbFaceCacheEntry) = .empty;
    defer {
        for (hb_face_cache.items) |he| releaseHbFace(he.hb_face);
        hb_face_cache.deinit(gpa);
    }
    var sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty;
    defer sys_match_cache.deinit(gpa);
    var sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, StyleFallbackBucket) = .empty;
    defer sys_style_fb_cache.deinit(gpa);
    var style_font_cache: std.AutoHashMapUnmanaged(u64, StyleFontEntry) = .empty;
    defer style_font_cache.deinit(gpa);

    const bridge: TypoBridge = .{
        .gpa = gpa,
        .mu = &mu,
        .ft_lib = ft_lib,
        .mem_fonts = &mem_fonts,
        .sys_ft_cache = &sys_ft_cache,
        .hb_face_cache = &hb_face_cache,
        .sys_match_cache = &sys_match_cache,
        .sys_style_fb_cache = &sys_style_fb_cache,
        .style_font_cache = &style_font_cache,
    };

    const r0 = resolveCachedFtFaceWithCap(&bridge, ttc_path, 0, 3) orelse return error.UnexpectedNull;
    defer {
        r0.face.release();
        releaseHbFace(r0.hb_face);
    }
    const r1 = resolveCachedFtFaceWithCap(&bridge, ttc_path, 1, 3) orelse return error.UnexpectedNull;
    defer {
        r1.face.release();
        releaseHbFace(r1.hb_face);
    }
    try std.testing.expectEqual(@as(usize, 2), sys_ft_cache.items.len);
    try std.testing.expectEqual(r0.face.backing, r1.face.backing);
    try std.testing.expect(r0.face.backing.refs.load(.acquire) >= 4);

    const ra = resolveCachedFtFaceWithCap(&bridge, ttf_a_path, 0, 3) orelse return error.UnexpectedNull;
    defer {
        ra.face.release();
        releaseHbFace(ra.hb_face);
    }
    try std.testing.expectEqual(@as(usize, 3), sys_ft_cache.items.len);

    const style_key: u64 = 0xDEAD_BEEF;
    recordStyleFallbackIdx(&bridge, style_key, r0.idx);
    recordStyleFallbackIdx(&bridge, style_key, r1.idx);

    const fb_hit = tryStyleFallbackCache(&bridge, style_key, 'A', false) orelse return error.UnexpectedNull;
    defer {
        fb_hit.face.release();
        releaseHbFace(fb_hit.hb_face);
    }
    try std.testing.expectEqual(r0.face, fb_hit.face);
    try std.testing.expect(sys_ft_cache.items[r0.idx].last_used > sys_ft_cache.items[r1.idx].last_used);

    const rb = resolveCachedFtFaceWithCap(&bridge, ttf_b_path, 0, 3) orelse return error.UnexpectedNull;
    defer {
        rb.face.release();
        releaseHbFace(rb.hb_face);
    }
    try std.testing.expectEqual(@as(usize, 3), sys_ft_cache.items.len);
    try std.testing.expectEqual(r1.idx, rb.idx);
    try std.testing.expectEqualStrings(ttf_b_path, sys_ft_cache.items[r1.idx].path);
    try std.testing.expectEqualStrings(ttc_path, sys_ft_cache.items[r0.idx].path);
    try std.testing.expectEqualStrings(ttf_a_path, sys_ft_cache.items[ra.idx].path);

    const bucket = sys_style_fb_cache.get(style_key).?;
    try std.testing.expectEqual(@as(usize, 1), bucket.len);
    try std.testing.expectEqual(r0.idx, bucket.indices[0]);
}

test "Issue #70: resolveCachedFtFace OOM releases loaded face and hb_face without leak" {
    if (comptime !types.use_freetype or !ttf.is_posix_fs) return;
    const base_gpa = std.testing.allocator;

    const f0 = try ttf.buildTestTtfWithMeta(base_gpa, .{ .family = "OomA", .weight = 400, .advance_w = 500 });
    defer base_gpa.free(f0);
    const f1 = try ttf.buildTestTtfWithMeta(base_gpa, .{ .family = "OomB", .weight = 700, .advance_w = 600 });
    defer base_gpa.free(f1);
    const ttc = try ttf.buildTestTtc2Faces(base_gpa, f0, f1);
    defer base_gpa.free(ttc);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "oom.ttc", .data = ttc });
    const ttc_path = try base_gpa.print(".zig-cache/tmp/{s}/oom.ttc", .{&tmp.sub_path});
    defer base_gpa.free(ttc_path);

    // Cold load path under OOM.
    for (0..8) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_idx });
        var mu: types.AtomicSpinLock = .{};
        const ft_lib = try ft.FtLibrary.create(base_gpa);
        defer ft_lib.release();
        var mem_fonts: std.ArrayListUnmanaged(MemoryFontRef) = .empty;
        defer mem_fonts.deinit(base_gpa);
        var sys_ft_cache: std.ArrayListUnmanaged(SysFtCacheEntry) = .empty;
        defer {
            for (sys_ft_cache.items) |se| deinitSysFtCacheEntry(failing.allocator(), se);
            sys_ft_cache.deinit(failing.allocator());
        }
        var hb_face_cache: std.ArrayListUnmanaged(HbFaceCacheEntry) = .empty;
        defer hb_face_cache.deinit(base_gpa);
        var sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty;
        defer sys_match_cache.deinit(base_gpa);
        var sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, StyleFallbackBucket) = .empty;
        defer sys_style_fb_cache.deinit(base_gpa);
        var style_font_cache: std.AutoHashMapUnmanaged(u64, StyleFontEntry) = .empty;
        defer style_font_cache.deinit(base_gpa);

        const bridge: TypoBridge = .{
            .gpa = failing.allocator(),
            .mu = &mu,
            .ft_lib = ft_lib,
            .mem_fonts = &mem_fonts,
            .sys_ft_cache = &sys_ft_cache,
            .hb_face_cache = &hb_face_cache,
            .sys_match_cache = &sys_match_cache,
            .sys_style_fb_cache = &sys_style_fb_cache,
            .style_font_cache = &style_font_cache,
        };
        if (resolveCachedFtFaceWithCap(&bridge, ttc_path, 0, SYS_FT_CACHE_MAX_ENTRIES)) |res| {
            res.face.release();
            releaseHbFace(res.hb_face);
        }
    }

    // Same-path .ttc share path under OOM.
    for (0..8) |fail_idx| {
        var mu: types.AtomicSpinLock = .{};
        const ft_lib = try ft.FtLibrary.create(base_gpa);
        defer ft_lib.release();
        var mem_fonts: std.ArrayListUnmanaged(MemoryFontRef) = .empty;
        defer mem_fonts.deinit(base_gpa);
        var sys_ft_cache: std.ArrayListUnmanaged(SysFtCacheEntry) = .empty;
        defer {
            for (sys_ft_cache.items) |se| deinitSysFtCacheEntry(base_gpa, se);
            sys_ft_cache.deinit(base_gpa);
        }
        var hb_face_cache: std.ArrayListUnmanaged(HbFaceCacheEntry) = .empty;
        defer hb_face_cache.deinit(base_gpa);
        var sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty;
        defer sys_match_cache.deinit(base_gpa);
        var sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, StyleFallbackBucket) = .empty;
        defer sys_style_fb_cache.deinit(base_gpa);
        var style_font_cache: std.AutoHashMapUnmanaged(u64, StyleFontEntry) = .empty;
        defer style_font_cache.deinit(base_gpa);

        const seed_bridge: TypoBridge = .{
            .gpa = base_gpa,
            .mu = &mu,
            .ft_lib = ft_lib,
            .mem_fonts = &mem_fonts,
            .sys_ft_cache = &sys_ft_cache,
            .hb_face_cache = &hb_face_cache,
            .sys_match_cache = &sys_match_cache,
            .sys_style_fb_cache = &sys_style_fb_cache,
            .style_font_cache = &style_font_cache,
        };
        const r0 = resolveCachedFtFaceWithCap(&seed_bridge, ttc_path, 0, SYS_FT_CACHE_MAX_ENTRIES) orelse return error.UnexpectedNull;
        r0.face.release();
        releaseHbFace(r0.hb_face);

        var failing = std.testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_idx });
        const oom_bridge: TypoBridge = .{
            .gpa = failing.allocator(),
            .mu = &mu,
            .ft_lib = ft_lib,
            .mem_fonts = &mem_fonts,
            .sys_ft_cache = &sys_ft_cache,
            .hb_face_cache = &hb_face_cache,
            .sys_match_cache = &sys_match_cache,
            .sys_style_fb_cache = &sys_style_fb_cache,
            .style_font_cache = &style_font_cache,
        };
        if (resolveCachedFtFaceWithCap(&oom_bridge, ttc_path, 1, SYS_FT_CACHE_MAX_ENTRIES)) |res| {
            res.face.release();
            releaseHbFace(res.hb_face);
        }
    }
}

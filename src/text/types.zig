//! Shared typography ABI structs and platform feature flags.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const geom = @import("../core/geom.zig");
const ir = @import("../core/ir.zig");
const ttf = @import("ttf.zig");

pub const is_apple_ct = (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios) and
    build_options.backend == .native;
pub const is_win_dwrite = builtin.target.os.tag == .windows and build_options.backend == .native;
pub const use_harfbuzz = build_options.use_harfbuzz;
pub const use_freetype = build_options.use_freetype;
pub const win_cc: std.builtin.CallingConvention = if (builtin.target.os.tag == .windows) .winapi else .c;

/// Lightweight target-independent spinlock (safe without `std.Io`).
pub const AtomicSpinLock = struct {
    locked: std.atomic.Value(bool) = .init(false),

    pub fn lock(self: *AtomicSpinLock) void {
        while (self.locked.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    pub fn unlock(self: *AtomicSpinLock) void {
        self.locked.store(false, .release);
    }
};

var g_next_font_id: std.atomic.Value(u64) = .init(1);

pub fn nextStableFontId() u64 {
    return g_next_font_id.fetchAdd(1, .monotonic);
}

pub fn computeFontHash(base_id: u64, face_index: u32, variations: []const ir.FontVariation) u64 {
    var hasher = std.hash.Wyhash.init(0x5A52_464F_4E54_4944);
    hasher.update(std.mem.asBytes(&base_id));
    hasher.update(std.mem.asBytes(&face_index));
    if (variations.len > 0) {
        var sorted: [32]ir.FontVariation = undefined;
        const n = @min(variations.len, sorted.len);
        @memcpy(sorted[0..n], variations[0..n]);
        std.mem.sortUnstable(ir.FontVariation, sorted[0..n], {}, struct {
            fn lessThan(_: void, a: ir.FontVariation, b: ir.FontVariation) bool {
                return std.mem.readInt(u32, &a.tag, .big) < std.mem.readInt(u32, &b.tag, .big);
            }
        }.lessThan);
        for (sorted[0..n]) |v| {
            hasher.update(&v.tag);
            const val_bits: u32 = @bitCast(v.value);
            hasher.update(std.mem.asBytes(&val_bits));
        }
    }
    return hasher.final() | 1;
}

/// Merge automatic style axes (`wght`, `opsz`, and `ital`/`slnt` when italic) with explicit
/// `TextStyle.variations`, ensuring explicit variation values override automatic axes.
pub fn buildEffectiveVariations(
    st: ir.TextStyle,
    safe_size: f32,
    out_buf: *[32]ir.FontVariation,
) []const ir.FontVariation {
    var count: usize = 0;
    const upsert = struct {
        fn put(buf: *[32]ir.FontVariation, len: *usize, tag: [4]u8, value: f32) void {
            for (buf[0..len.*]) |*item| {
                if (std.mem.eql(u8, &item.tag, &tag)) {
                    item.value = value;
                    return;
                }
            }
            if (len.* < buf.len) {
                buf[len.*] = .{ .tag = tag, .value = value };
                len.* += 1;
            }
        }
    }.put;

    const w_val: f32 = @floatFromInt(@backingInt(st.weight));
    upsert(out_buf, &count, "wght".*, w_val);
    upsert(out_buf, &count, "opsz".*, safe_size);
    if (st.style == .italic) {
        upsert(out_buf, &count, "ital".*, 1.0);
        upsert(out_buf, &count, "slnt".*, -12.0);
    }
    for (st.variations) |v| {
        upsert(out_buf, &count, v.tag, v.value);
    }
    return out_buf[0..count];
}

pub const ZrCtVariationAxis = extern struct {
    tag: u32 = 0,
    value: f32 = 0,
};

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
extern fn zrCtRegisterFontBytesFace(bytes: [*]const u8, len: usize, face_index: u32) ?*anyopaque;
extern fn zrCtRegisterFontBytesFaces(
    bytes: [*]const u8,
    len: usize,
    start_face: u32,
    face_count: u32,
    out_cgfonts: [*]?*anyopaque,
) void;
extern fn zrCtReleaseRef(cf_ref: ?*anyopaque) void;
extern fn zrCtCreateFont(
    family_utf8: [*:0]const u8,
    size: f32,
    weight_num: c_int,
    is_italic: c_int,
    custom_cgfont: ?*anyopaque,
) ?*anyopaque;
extern fn zrCtCreateFontWithVariations(
    family_utf8: [*:0]const u8,
    size: f32,
    weight_num: c_int,
    is_italic: c_int,
    custom_cgfont: ?*anyopaque,
    axes: ?[*]const ZrCtVariationAxis,
    axis_count: c_int,
) ?*anyopaque;
extern fn zrCtFontCreateFallbackForString(
    base_ct_font: ?*anyopaque,
    utf8_ptr: [*]const u8,
    utf8_len: usize,
    locale_ptr: ?[*]const u8,
    locale_len: usize,
    prefer_emoji: c_int,
) ?*anyopaque;
extern fn zrCtFontGetFaceKey(ct_font: ?*anyopaque) u64;
extern fn zrCtFontGetHash(ct_font: ?*anyopaque) u64;
extern fn zrCtFontCopyVariations(ct_font: ?*anyopaque, out_axes: ?[*]ZrCtVariationAxis, max_axes: c_int) c_int;
extern fn zrCtFontGetGlyphForCodepoint(ct_font: ?*anyopaque, codepoint: u32) u16;
extern fn zrCtFontHasColorTables(ct_font: ?*anyopaque) c_int;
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

pub fn zrCtRegisterFontBytesFn(bytes: [*]const u8, len: usize) ?*anyopaque {
    return zrCtRegisterFontBytes(bytes, len);
}
pub fn zrCtRegisterFontBytesFaceFn(bytes: [*]const u8, len: usize, face_index: u32) ?*anyopaque {
    return zrCtRegisterFontBytesFace(bytes, len, face_index);
}
pub fn zrCtRegisterFontBytesFacesFn(bytes: [*]const u8, len: usize, start_face: u32, out_cgfonts: []?*anyopaque) void {
    if (out_cgfonts.len == 0) return;
    zrCtRegisterFontBytesFaces(bytes, len, start_face, @intCast(out_cgfonts.len), out_cgfonts.ptr);
}
pub fn zrCtReleaseRefFn(cf_ref: ?*anyopaque) void {
    zrCtReleaseRef(cf_ref);
}
pub fn zrCtCreateFontFn(
    family_utf8: [*:0]const u8,
    size: f32,
    weight_num: c_int,
    is_italic: c_int,
    custom_cgfont: ?*anyopaque,
) ?*anyopaque {
    return zrCtCreateFont(family_utf8, size, weight_num, is_italic, custom_cgfont);
}
pub fn zrCtCreateFontWithVariationsFn(
    family_utf8: [*:0]const u8,
    size: f32,
    weight_num: c_int,
    is_italic: c_int,
    custom_cgfont: ?*anyopaque,
    axes: []const ZrCtVariationAxis,
) ?*anyopaque {
    return zrCtCreateFontWithVariations(
        family_utf8,
        size,
        weight_num,
        is_italic,
        custom_cgfont,
        if (axes.len > 0) axes.ptr else null,
        @intCast(axes.len),
    );
}
pub fn zrCtFontCreateFallbackForStringFn(
    base_ct_font: ?*anyopaque,
    cluster_utf8: []const u8,
    locale: []const u8,
    prefer_emoji: bool,
) ?*anyopaque {
    return zrCtFontCreateFallbackForString(
        base_ct_font,
        cluster_utf8.ptr,
        cluster_utf8.len,
        if (locale.len > 0) locale.ptr else null,
        locale.len,
        if (prefer_emoji) 1 else 0,
    );
}
pub fn zrCtFontGetFaceKeyFn(ct_font: ?*anyopaque) u64 {
    return zrCtFontGetFaceKey(ct_font);
}
pub fn zrCtFontGetHashFn(ct_font: ?*anyopaque) u64 {
    return zrCtFontGetHash(ct_font);
}
pub fn zrCtFontCopyVariationsFn(ct_font: ?*anyopaque, out_axes: []ZrCtVariationAxis) usize {
    const n = zrCtFontCopyVariations(ct_font, out_axes.ptr, @intCast(out_axes.len));
    return if (n > 0) @intCast(n) else 0;
}
pub fn zrCtFontGetGlyphForCodepointFn(ct_font: ?*anyopaque, cp: u21) u16 {
    return zrCtFontGetGlyphForCodepoint(ct_font, @intCast(cp));
}
pub fn zrCtFontHasColorTablesFn(ct_font: ?*anyopaque) bool {
    return zrCtFontHasColorTables(ct_font) != 0;
}
pub fn zrCtFontGetMetricsFn(
    ct_font: ?*anyopaque,
    out_ascent: *f32,
    out_descent: *f32,
    out_leading: *f32,
) void {
    zrCtFontGetMetrics(ct_font, out_ascent, out_descent, out_leading);
}
pub fn zrCtShapeLineFn(
    base_ct_font: ?*anyopaque,
    utf8_ptr: [*]const u8,
    utf8_len: usize,
    out_glyphs: ?[*]ZrCtShapedGlyph,
    max_glyphs: c_int,
    out_width: *f32,
) c_int {
    return zrCtShapeLine(base_ct_font, utf8_ptr, utf8_len, out_glyphs, max_glyphs, out_width);
}
pub fn zrCtRasterizeGlyphFn(
    ct_font: ?*anyopaque,
    glyph_id: u16,
    raster_scale: f32,
    want_color: c_int,
    out_info: *ZrCtGlyphBitmapInfo,
    out_rgba: ?[*]u8,
    rgba_cap: usize,
) c_int {
    return zrCtRasterizeGlyph(ct_font, glyph_id, raster_scale, want_color, out_info, out_rgba, rgba_cap);
}

extern fn CTFontGetUnderlinePosition(font: ?*const anyopaque) f64;
extern fn CTFontGetUnderlineThickness(font: ?*const anyopaque) f64;
extern fn CTFontGetUnitsPerEm(font: ?*const anyopaque) c_uint;
extern fn CTFontCopyTable(font: ?*const anyopaque, table: u32, options: u32) ?*anyopaque;
extern fn CFDataGetLength(theData: ?*const anyopaque) isize;
extern fn CFDataGetBytePtr(theData: ?*const anyopaque) ?[*]const u8;

pub const DecorationKind = enum(u8) {
    underline,
    overline,
    line_through,
};

pub const DecorationRun = struct {
    kind: DecorationKind,
    style: ir.TextDecorationStyle,
    color: geom.Color,
    x0: f32,
    x1: f32,
    y: f32,
    thickness: f32,
    line_idx: u32,
    utf8_start: u32 = 0,
    utf8_end: u32 = 0,
};

pub const LineDecorationMetrics = struct {
    baseline_y: f32,
    ascent: f32,
    underline_offset: f32,
    underline_thickness: f32,
    strikeout_offset: f32,
    strikeout_thickness: f32,
};

pub const FontDecorationMetrics = struct {
    underline_offset: f32,
    underline_thickness: f32,
    strikeout_offset: f32,
    strikeout_thickness: f32,
};

pub fn defaultDecorationMetrics(safe_size: f32, ascent: f32) FontDecorationMetrics {
    const t = @max(1.0, safe_size / 14.0);
    return .{
        .underline_offset = @max(1.5, safe_size * 0.14),
        .underline_thickness = t,
        .strikeout_offset = @max(1.0, ascent * 0.38),
        .strikeout_thickness = t,
    };
}

pub fn ctFontDecorationMetrics(ct_font: ?*const anyopaque, safe_size: f32, ascent: f32) FontDecorationMetrics {
    var out = defaultDecorationMetrics(safe_size, ascent);
    if (comptime !is_apple_ct) return out;
    const f = ct_font orelse return out;

    const ct_ul_thick = CTFontGetUnderlineThickness(f);
    if (ct_ul_thick > 0.0 and std.math.isFinite(ct_ul_thick)) {
        out.underline_thickness = @max(0.5, @as(f32, @floatCast(ct_ul_thick)));
    }
    const ct_ul_pos = CTFontGetUnderlinePosition(f);
    if (ct_ul_pos < 0.0 and std.math.isFinite(ct_ul_pos)) {
        out.underline_offset = @max(0.5, @as(f32, @floatCast(-ct_ul_pos)));
    }

    const upm_raw = CTFontGetUnitsPerEm(f);
    if (upm_raw > 0) {
        const os2_tag: u32 = 0x4F532F32; // 'OS/2'
        if (CTFontCopyTable(f, os2_tag, 0)) |cf_data| {
            defer zrCtReleaseRef(cf_data);
            const len = CFDataGetLength(cf_data);
            if (len >= 30) {
                if (CFDataGetBytePtr(cf_data)) |ptr| {
                    const bytes = ptr[0..@intCast(len)];
                    const st_size = std.mem.readInt(i16, bytes[26..28], .big);
                    const st_pos = std.mem.readInt(i16, bytes[28..30], .big);
                    if (st_size > 0) {
                        const scale = safe_size / @as(f32, @floatFromInt(upm_raw));
                        const st_t = @max(0.5, @as(f32, @floatFromInt(st_size)) * scale);
                        out.strikeout_thickness = st_t;
                        const center = @as(f32, @floatFromInt(st_pos)) * scale - st_t * 0.5;
                        if (center > 0.5) out.strikeout_offset = center;
                    }
                }
            }
        }
    }
    return out;
}

pub const GlyphSource = union(enum) {
    ct_font: struct {
        ptr: *anyopaque,
        font_hash: u64,
    },
    dw_face: struct {
        ptr: *anyopaque,
        font_hash: u64,
    },
    ft_face: struct {
        ptr: *anyopaque,
        font_hash: u64,
    },
    ttf: struct {
        bytes: []const u8,
        font: ttf.TtfFont,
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

pub const ShapedAtom = struct {
    source: GlyphSource,
    glyph_id: u16,
    is_color: bool,
    utf8_start: u32,
    utf8_end: u32,
    advance: f32,
    x_offset: f32 = 0,
    y_offset: f32,
    ascent: f32,
    descent: f32,
    line_height: f32,
    font_size: f32,
    color: geom.Color,
    text_align: ir.TextAlign,
    bidi_level: u8 = 0,
    is_newline: bool,
    is_space: bool,
    can_break_before: bool,
    style_letter_spacing: f32 = 0,
    style_word_spacing: f32 = 0,
    applied_letter_spacing: f32 = 0,
    decoration: ir.TextDecorationLines = .none,
    decoration_style: ir.TextDecorationStyle = .solid,
    decoration_color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
    decoration_thickness_mult: f32 = 1.0,
    underline_offset: f32 = 0,
    underline_thickness: f32 = 0,
    strikeout_offset: f32 = 0,
    strikeout_thickness: f32 = 0,
    is_ellipsis: bool = false,
    is_placeholder: bool = false,
    placeholder_spec: ir.InlinePlaceholder = .{ .width = 0, .height = 0 },
    placeholder_idx: u16 = 0,
};

pub fn isCjkBreakable(cp: u21) bool {
    return (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF);
}

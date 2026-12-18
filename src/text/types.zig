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
pub const win_cc: std.builtin.CallingConvention = if (builtin.target.os.tag == .windows) .winapi else .c;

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

pub fn zrCtRegisterFontBytesFn(bytes: [*]const u8, len: usize) ?*anyopaque {
    return zrCtRegisterFontBytes(bytes, len);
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
};

pub fn isCjkBreakable(cp: u21) bool {
    return (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF);
}

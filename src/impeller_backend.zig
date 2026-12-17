//! Native Impeller 1.4.0 GPU backend (`-Dbackend=impeller`) with dual-backend
//! `PartialPresenter` (persistent 1x UI backing + 64px-aligned dirty-tile atlas)
//! and zero-patch 5-platform `VideoPresentCompositor` (Metal `IOSurface` +
//! OpenGL ES 3.0 `EGLImage` / Windows ANGLE `IDXGIKeyedMutex`).
//!
//! Public types and signatures expose zero `c_imp.*` symbols.

const std = @import("std");
const builtin = @import("builtin");
const imp = @import("c_imp");
const geom = @import("geom.zig");
const canvas = @import("canvas.zig");
const ext = @import("external_texture.zig");
const compositor = @import("compositor.zig");
const scheduler = @import("scheduler.zig");
const gles_comp = @import("gles_compositor.zig");

const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;

extern "c" fn malloc(size: usize) ?*anyopaque;
extern "c" fn free(ptr: ?*anyopaque) void;

pub const ZrMetalCopyRegion = extern struct {
    src_x: c_int = 0,
    src_y: c_int = 0,
    dst_x: c_int = 0,
    dst_y: c_int = 0,
    copy_w: c_int = 0,
    copy_h: c_int = 0,
};

pub const ZrMetalVideoQuad = extern struct {
    iosurface: ?*anyopaque = null,
    cpu_plane0: ?[*]const u8 = null,
    cpu_plane1: ?[*]const u8 = null,
    stride0: u32 = 0,
    stride1: u32 = 0,
    tex_w: u32 = 0,
    tex_h: u32 = 0,
    format: c_int = 0,
    color_matrix: c_int = 0,
    full_range: c_int = 0,
    rotation: c_int = 0,
    mirror_x: c_int = 0,
    sampling_nearest: c_int = 0,
    dst_x: f32 = 0,
    dst_y: f32 = 0,
    dst_w: f32 = 0,
    dst_h: f32 = 0,
    clip_x: f32 = 0,
    clip_y: f32 = 0,
    clip_w: f32 = 0,
    clip_h: f32 = 0,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
};

extern fn zrMetalPoolPush() ?*anyopaque;
extern fn zrMetalPoolPop(pool: ?*anyopaque) void;
extern fn zrMetalOffscreenCreate(width: c_int, height: c_int) ?*anyopaque;
extern fn zrMetalOffscreenRelease(drawable: ?*anyopaque) void;
extern fn zrMetalOffscreenReadRgba(drawable: ?*anyopaque, out_rgba: [*]u8, width: c_int, height: c_int) c_int;
extern fn zrMetalBackingCreate() ?*anyopaque;
extern fn zrMetalBackingDestroy(backing: ?*anyopaque) void;
extern fn zrMetalBackingInvalidate(backing: ?*anyopaque, keep_w: c_int, keep_h: c_int) void;
extern fn zrMetalBackingIsValid(backing: ?*anyopaque, full_w: c_int, full_h: c_int) c_int;
extern fn zrMetalSeedDrawableCreate(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
) ?*anyopaque;
extern fn zrMetalTileDrawableCreate(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    tile_w: c_int,
    tile_h: c_int,
    regions: [*]const ZrMetalCopyRegion,
    region_count: c_int,
    quads: ?[*]const ZrMetalVideoQuad,
    quad_count: c_int,
) ?*anyopaque;
extern fn zrMetalPresentVideoOnly(
    backing: ?*anyopaque,
    layer: ?*anyopaque,
    test_dest: ?*anyopaque,
    full_w: c_int,
    full_h: c_int,
    quads: [*]const ZrMetalVideoQuad,
    quad_count: c_int,
) c_int;
extern fn zrMetalStageIosurfaceToRgba(
    iosurface: *anyopaque,
    format: c_int,
    color_matrix: c_int,
    full_range: c_int,
    dst_rgba: [*]u8,
    dst_w: u32,
    dst_h: u32,
) c_int;
extern fn zrIosurfaceCreateNv12(
    width: u32,
    height: u32,
    y_src: ?[*]const u8,
    y_stride: u32,
    uv_src: ?[*]const u8,
    uv_stride: u32,
) ?*anyopaque;
extern fn zrIosurfaceCreateBgra(
    width: u32,
    height: u32,
    bgra_src: ?[*]const u8,
    src_stride: u32,
) ?*anyopaque;
extern fn zrIosurfaceRelease(iosurface: ?*anyopaque) void;

pub const metal = struct {
    pub const CopyRegion = ZrMetalCopyRegion;
    pub const VideoQuad = ZrMetalVideoQuad;
    pub const poolPush = zrMetalPoolPush;
    pub const poolPop = zrMetalPoolPop;
    pub const offscreenCreate = zrMetalOffscreenCreate;
    pub const offscreenRelease = zrMetalOffscreenRelease;
    pub const offscreenReadRgba = zrMetalOffscreenReadRgba;
    pub const backingCreate = zrMetalBackingCreate;
    pub const backingDestroy = zrMetalBackingDestroy;
    pub const backingInvalidate = zrMetalBackingInvalidate;
    pub const backingIsValid = zrMetalBackingIsValid;
    pub const seedDrawableCreate = zrMetalSeedDrawableCreate;
    pub const tileDrawableCreate = zrMetalTileDrawableCreate;
    pub const presentVideoOnly = zrMetalPresentVideoOnly;
    pub const stageIosurfaceToRgba = zrMetalStageIosurfaceToRgba;
    pub const iosurfaceCreateNv12 = zrIosurfaceCreateNv12;
    pub const iosurfaceCreateBgra = zrIosurfaceCreateBgra;
    pub const iosurfaceRelease = zrIosurfaceRelease;
    pub const formatCode = formatToMetalCode;
    pub const convertNv12Cpu = convertNv12ToRgbaCpu;
    pub const collectQuads = Engine.collectMetalQuads;
    pub const stageExternalFrame = stageExternalFrameAsImpellerTexture;
};

fn freeMallocBlob(raw: ?*anyopaque) callconv(.c) void {
    free(raw);
}

pub fn formatToMetalCode(fmt: ext.BufferFormat) c_int {
    return switch (fmt) {
        .rgba8 => 0,
        .bgra8 => 1,
        .nv12 => 2,
    };
}

fn toImpColor(c: geom.Color) imp.ImpellerColor {
    return .{
        .red = c.r,
        .green = c.g,
        .blue = c.b,
        .alpha = c.a,
        .color_space = imp.kImpellerColorSpaceSRGB,
    };
}

fn toImpRect(r: geom.Rect) imp.ImpellerRect {
    return .{ .x = r.x, .y = r.y, .width = r.w, .height = r.h };
}

fn toImpRadii(rr: geom.CornerRadii) imp.ImpellerRoundingRadii {
    const tl = @max(@as(f32, 0), rr.top_left);
    const tr = @max(@as(f32, 0), rr.top_right);
    const br = @max(@as(f32, 0), rr.bottom_right);
    const bl = @max(@as(f32, 0), rr.bottom_left);
    return .{
        .top_left = .{ .x = tl, .y = tl },
        .bottom_left = .{ .x = bl, .y = bl },
        .top_right = .{ .x = tr, .y = tr },
        .bottom_right = .{ .x = br, .y = br },
    };
}

fn inflateRadii(rr: geom.CornerRadii, delta: f32) geom.CornerRadii {
    return .{
        .top_left = @max(@as(f32, 0), rr.top_left + delta),
        .top_right = @max(@as(f32, 0), rr.top_right + delta),
        .bottom_right = @max(@as(f32, 0), rr.bottom_right + delta),
        .bottom_left = @max(@as(f32, 0), rr.bottom_left + delta),
    };
}

// ---- Context-Agnostic Canvas Bridge (`src/canvas.zig`) ----------------------

pub fn typoCreate() ?*anyopaque {
    return @ptrCast(imp.ImpellerTypographyContextNew());
}

pub fn typoRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerTypographyContextRelease(@ptrCast(p));
}

pub fn typoRegisterFont(raw_typo: ?*anyopaque, font_bytes: []const u8, family_alias: []const u8) !void {
    const typo: imp.ImpellerTypographyContext = @ptrCast(raw_typo orelse return error.TypographyUnavailable);
    // Impeller's Skia font manager may hold font mappings past TypographyContext destruction;
    // back with C malloc + freeMallocBlob so deferred release never trips scoped Zig allocators.
    const blob_raw = malloc(font_bytes.len) orelse return error.OutOfMemory;
    const blob: [*]u8 = @ptrCast(blob_raw);
    @memcpy(blob[0..font_bytes.len], font_bytes);

    var alias_stack: [256]u8 = undefined;
    var alias_heap: ?[:0]u8 = null;
    defer if (alias_heap) |h| std.heap.page_allocator.free(h);

    const alias_z: [*:0]const u8 = if (family_alias.len + 1 <= alias_stack.len) blk: {
        @memcpy(alias_stack[0..family_alias.len], family_alias);
        alias_stack[family_alias.len] = 0;
        break :blk alias_stack[0..family_alias.len :0].ptr;
    } else blk: {
        const duped = try std.heap.page_allocator.dupeSentinel(u8, family_alias, 0);
        alias_heap = duped;
        break :blk duped.ptr;
    };

    const mapping = imp.ImpellerMapping{
        .data = blob,
        .length = font_bytes.len,
        .on_release = freeMallocBlob,
    };
    if (!imp.ImpellerTypographyContextRegisterFont(typo, &mapping, blob_raw, alias_z)) {
        free(blob_raw);
        return error.InvalidFontData;
    }
}

fn utf16ToUtf8Byte(utf8_text: []const u8, target_cu: usize) usize {
    if (target_cu == 0 or utf8_text.len == 0) return 0;
    var cu_acc: usize = 0;
    var i: usize = 0;
    while (i < utf8_text.len and cu_acc < target_cu) {
        const seq_len = std.unicode.utf8ByteSequenceLength(utf8_text[i]) catch 1;
        const next_i = @min(i + seq_len, utf8_text.len);
        const cp = std.unicode.utf8Decode(utf8_text[i..next_i]) catch 0xFFFD;
        const cu_step: usize = if (cp >= 0x10000) 2 else 1;
        if (cu_acc + cu_step > target_cu) return i;
        cu_acc += cu_step;
        i = next_i;
    }
    return i;
}

fn applyTextStyleToImpeller(ps: imp.ImpellerParagraphStyle, fg_paint: imp.ImpellerPaint, st: canvas.TextStyle) void {
    var col = toImpColor(st.color);
    imp.ImpellerPaintSetColor(fg_paint, &col);
    imp.ImpellerPaintSetDrawStyle(fg_paint, imp.kImpellerDrawStyleFill);
    // Mandatory in Impeller: omitting SetForeground leaves glyphs invisible.
    imp.ImpellerParagraphStyleSetForeground(ps, fg_paint);
    imp.ImpellerParagraphStyleSetFontSize(ps, @max(1.0, st.size));
    imp.ImpellerParagraphStyleSetHeight(ps, @max(0.0, st.line_height_multiplier));

    const weight: imp.ImpellerFontWeight = switch (st.weight) {
        .w100 => imp.kImpellerFontWeight100,
        .w200 => imp.kImpellerFontWeight200,
        .w300 => imp.kImpellerFontWeight300,
        .w400 => imp.kImpellerFontWeight400,
        .w500 => imp.kImpellerFontWeight500,
        .w600 => imp.kImpellerFontWeight600,
        .w700 => imp.kImpellerFontWeight700,
        .w800 => imp.kImpellerFontWeight800,
        .w900 => imp.kImpellerFontWeight900,
    };
    imp.ImpellerParagraphStyleSetFontWeight(ps, weight);
    imp.ImpellerParagraphStyleSetFontStyle(
        ps,
        if (st.style == .italic) imp.kImpellerFontStyleItalic else imp.kImpellerFontStyleNormal,
    );
    const align_imp: imp.ImpellerTextAlignment = switch (st.text_align) {
        .left => imp.kImpellerTextAlignmentLeft,
        .center => imp.kImpellerTextAlignmentCenter,
        .right => imp.kImpellerTextAlignmentRight,
    };
    imp.ImpellerParagraphStyleSetTextAlignment(ps, align_imp);

    if (st.family.len > 0 and st.family.len < 255) {
        var fam_buf: [256]u8 = undefined;
        @memcpy(fam_buf[0..st.family.len], st.family);
        fam_buf[st.family.len] = 0;
        imp.ImpellerParagraphStyleSetFontFamily(ps, fam_buf[0..st.family.len :0].ptr);
    }
}

pub fn paragraphBuild(
    gpa: std.mem.Allocator,
    raw_typo: *anyopaque,
    span_ops: []const canvas.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !canvas.Paragraph {
    const typo: imp.ImpellerTypographyContext = @ptrCast(raw_typo);
    const pb = imp.ImpellerParagraphBuilderNew(typo) orelse return error.OutOfMemory;
    defer imp.ImpellerParagraphBuilderRelease(pb);

    const ps = imp.ImpellerParagraphStyleNew() orelse return error.OutOfMemory;
    defer imp.ImpellerParagraphStyleRelease(ps);

    const fg_paint = imp.ImpellerPaintNew() orelse return error.OutOfMemory;
    defer imp.ImpellerPaintRelease(fg_paint);

    var pushed_depth: u32 = 0;
    var auto_default = false;
    var max_font_size: f32 = 14.0;

    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                max_font_size = @max(max_font_size, @max(1.0, st.size));
                applyTextStyleToImpeller(ps, fg_paint, st);
                imp.ImpellerParagraphBuilderPushStyle(pb, ps);
                pushed_depth += 1;
            },
            .pop => {
                if (pushed_depth > 0) {
                    imp.ImpellerParagraphBuilderPopStyle(pb);
                    pushed_depth -= 1;
                }
            },
            .text => |slice_info| {
                if (pushed_depth == 0 and !auto_default) {
                    applyTextStyleToImpeller(ps, fg_paint, .{});
                    imp.ImpellerParagraphBuilderPushStyle(pb, ps);
                    pushed_depth += 1;
                    auto_default = true;
                }
                const end_idx = @min(@as(usize, slice_info.start) + @as(usize, slice_info.len), full_text.len);
                if (end_idx > slice_info.start) {
                    const seg = full_text[slice_info.start..end_idx];
                    imp.ImpellerParagraphBuilderAddText(pb, seg.ptr, @intCast(seg.len));
                }
            },
        }
    }

    if (span_ops.len == 0) {
        applyTextStyleToImpeller(ps, fg_paint, .{});
        imp.ImpellerParagraphBuilderPushStyle(pb, ps);
    }

    const layout_w: f32 = if (std.math.isFinite(max_width) and max_width > 0) max_width else 1.0e7;
    const para = imp.ImpellerParagraphBuilderBuildParagraphNew(pb, layout_w) orelse return error.OutOfMemory;
    errdefer imp.ImpellerParagraphRelease(para);

    const owned_text = try gpa.dupe(u8, full_text);
    errdefer gpa.free(owned_text);

    const line_count = imp.ImpellerParagraphGetLineCount(para);
    const total_h = imp.ImpellerParagraphGetHeight(para);
    const max_intr = imp.ImpellerParagraphGetMaxIntrinsicWidth(para);
    const longest = imp.ImpellerParagraphGetLongestLineWidth(para);
    const alpha_base = imp.ImpellerParagraphGetAlphabeticBaseline(para);

    var lines_buf = try gpa.alloc(canvas.LineMetric, @max(@as(usize, 1), line_count));
    errdefer gpa.free(lines_buf);

    if (line_count > 0) {
        // Borrowed handle owned by `para` — never call ImpellerLineMetricsRelease.
        if (imp.ImpellerParagraphGetLineMetrics(para)) |lm| {
            var li: usize = 0;
            while (li < line_count) : (li += 1) {
                const cu_s = imp.ImpellerLineMetricsGetCodeUnitStartIndex(lm, li);
                const cu_e = imp.ImpellerLineMetricsGetCodeUnitEndIndex(lm, li);
                lines_buf[li] = .{
                    .start_byte = utf16ToUtf8Byte(owned_text, cu_s),
                    .end_byte = utf16ToUtf8Byte(owned_text, cu_e),
                    .width = @floatCast(imp.ImpellerLineMetricsGetWidth(lm, li)),
                    .height = @floatCast(imp.ImpellerLineMetricsGetHeight(lm, li)),
                    .baseline = @floatCast(imp.ImpellerLineMetricsGetBaseline(lm, li)),
                };
            }
        } else {
            for (lines_buf, 0..) |*slot, li| {
                slot.* = .{
                    .start_byte = if (li == 0) 0 else owned_text.len,
                    .end_byte = owned_text.len,
                    .width = longest,
                    .height = total_h / @as(f32, @floatFromInt(line_count)),
                    .baseline = alpha_base,
                };
            }
        }
    } else {
        lines_buf[0] = .{
            .start_byte = 0,
            .end_byte = owned_text.len,
            .width = 0,
            .height = total_h,
            .baseline = alpha_base,
        };
    }

    const inner = try gpa.create(canvas.Paragraph.Inner);
    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = lines_buf,
        .avg_advance = max_font_size * 0.55,
        .native_para = @ptrCast(para),
        .metrics = .{
            .width = if (std.math.isFinite(max_width) and max_width > 0) max_width else max_intr,
            .max_intrinsic_width = max_intr,
            .height = total_h,
            .alphabetic_baseline = alpha_base,
            .longest_line_width = longest,
            .line_count = @intCast(lines_buf.len),
        },
    };
    return .{ .inner = inner };
}

pub fn paragraphRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerParagraphRelease(@ptrCast(p));
}

pub fn paragraphHitTestByteOnLine(
    raw_para: *anyopaque,
    full_text: []const u8,
    lines: []const canvas.LineMetric,
    line_idx: usize,
    local_x: f32,
) usize {
    if (lines.len == 0) return 0;
    const idx = @min(line_idx, lines.len - 1);
    const lm = lines[idx];
    if (local_x <= 0) return lm.start_byte;

    const para: imp.ImpellerParagraph = @ptrCast(raw_para);
    var line_left: f32 = 0;
    var y_top: f32 = 0;
    for (lines[0..idx]) |prev| y_top += prev.height;

    if (imp.ImpellerParagraphGetLineMetrics(para)) |imp_lm| {
        const raw_left = imp.ImpellerLineMetricsGetLeft(imp_lm, idx);
        if (std.math.isFinite(raw_left)) line_left = @floatCast(raw_left);
    }
    if (local_x >= line_left + lm.width) return lm.end_byte;

    const mid_y = y_top + @max(@as(f32, 1.0), lm.height) * 0.5;
    const gi = imp.ImpellerParagraphCreateGlyphInfoAtParagraphCoordinatesNew(
        para,
        local_x,
        mid_y,
    ) orelse return lm.end_byte;
    defer imp.ImpellerGlyphInfoRelease(gi);

    var bounds: imp.ImpellerRect = undefined;
    imp.ImpellerGlyphInfoGetGraphemeClusterBounds(gi, &bounds);
    const cu_begin = imp.ImpellerGlyphInfoGetGraphemeClusterCodeUnitRangeBegin(gi);
    const cu_end = imp.ImpellerGlyphInfoGetGraphemeClusterCodeUnitRangeEnd(gi);
    const chosen_cu = if (local_x >= bounds.x + bounds.width * 0.5) cu_end else cu_begin;
    return std.math.clamp(utf16ToUtf8Byte(full_text, chosen_cu), lm.start_byte, lm.end_byte);
}

pub fn pathCreate(ops: []const canvas.PathOp, io_bounds: *geom.Rect) !?*anyopaque {
    const pb = imp.ImpellerPathBuilderNew() orelse return error.OutOfMemory;
    defer imp.ImpellerPathBuilderRelease(pb);

    for (ops) |op| {
        switch (op) {
            .move_to => |pt| {
                var p = imp.ImpellerPoint{ .x = pt.x, .y = pt.y };
                imp.ImpellerPathBuilderMoveTo(pb, &p);
            },
            .line_to => |pt| {
                var p = imp.ImpellerPoint{ .x = pt.x, .y = pt.y };
                imp.ImpellerPathBuilderLineTo(pb, &p);
            },
            .quad_to => |q| {
                var ctrl = imp.ImpellerPoint{ .x = q.ctrl.x, .y = q.ctrl.y };
                var end = imp.ImpellerPoint{ .x = q.to.x, .y = q.to.y };
                imp.ImpellerPathBuilderQuadraticCurveTo(pb, &ctrl, &end);
            },
            .cubic_to => |c| {
                var c1 = imp.ImpellerPoint{ .x = c.c1.x, .y = c.c1.y };
                var c2 = imp.ImpellerPoint{ .x = c.c2.x, .y = c.c2.y };
                var end = imp.ImpellerPoint{ .x = c.to.x, .y = c.to.y };
                imp.ImpellerPathBuilderCubicCurveTo(pb, &c1, &c2, &end);
            },
            .close => imp.ImpellerPathBuilderClose(pb),
        }
    }

    const path = imp.ImpellerPathBuilderTakePathNew(pb, imp.kImpellerFillTypeNonZero) orelse return error.OutOfMemory;
    var ib: imp.ImpellerRect = undefined;
    imp.ImpellerPathGetBounds(path, &ib);
    if (ib.width > 0 and ib.height > 0) {
        io_bounds.* = .{ .x = ib.x, .y = ib.y, .w = ib.width, .h = ib.height };
    }
    return @ptrCast(path);
}

pub fn pathRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerPathRelease(@ptrCast(p));
}

pub fn textureRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerTextureRelease(@ptrCast(p));
}

pub fn displayListRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerDisplayListRelease(@ptrCast(p));
}

pub fn displayListTryBuildStatic(
    cull_bounds: geom.Rect,
    ops: []const canvas.RecordedOp,
    grad_stops: []const geom.GradientStop,
) ?*anyopaque {
    for (ops) |op| {
        switch (op) {
            .draw_external_texture => return null,
            .draw_texture => |dt| {
                const ti = dt.tex.inner orelse return null;
                if (ti.native_tex == null) return null;
            },
            .draw_display_list => |dd| {
                const ci = dd.child.inner orelse return null;
                if (ci.native_dl == null) return null;
            },
            else => {},
        }
    }
    const dl = buildImpellerDisplayList(null, null, 0, 0, cull_bounds, ops, grad_stops) orelse return null;
    return @ptrCast(dl);
}

// ---- Impeller DisplayList Lowering ------------------------------------------

fn punchHoleOnBuilder(b: imp.ImpellerDisplayListBuilder, rr: geom.RRect) void {
    if (!rr.rect.isValid()) return;
    const p = imp.ImpellerPaintNew() orelse return;
    defer imp.ImpellerPaintRelease(p);
    var opaque_mask = toImpColor(geom.Color.rgba(0, 0, 0, 1));
    imp.ImpellerPaintSetColor(p, &opaque_mask);
    imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
    // DestinationOut (`dst * (1 - src.a)`) preserves smooth analytic edge coverage on 1x targets.
    imp.ImpellerPaintSetBlendMode(p, imp.kImpellerBlendModeDestinationOut);

    var r = toImpRect(rr.rect);
    if (rr.radii.isZero()) {
        imp.ImpellerDisplayListBuilderDrawRect(b, &r, p);
    } else {
        var ir = toImpRadii(rr.radii);
        imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, p);
    }
}

fn encodeBackdropFilter(b: imp.ImpellerDisplayListBuilder, bf: geom.BackdropFilter) void {
    if (!bf.rect.isValid() or bf.opacity <= 0.001) return;
    if (bf.blur_sigma <= 0.01 and bf.tint.a <= 0.001) return;

    const op = std.math.clamp(bf.opacity, 0.0, 1.0);
    var r = toImpRect(bf.rect);

    imp.ImpellerDisplayListBuilderSave(b);
    if (bf.radii.isZero()) {
        imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
    } else {
        var ir = toImpRadii(bf.radii);
        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &r, &ir, imp.kImpellerClipOperationIntersect);
    }

    if (bf.blur_sigma > 0.01) {
        if (imp.ImpellerImageFilterCreateBlurNew(bf.blur_sigma, bf.blur_sigma, imp.kImpellerTileModeClamp)) |img_f| {
            defer imp.ImpellerImageFilterRelease(img_f);
            var layer_paint: imp.ImpellerPaint = null;
            if (op < 0.999) {
                if (imp.ImpellerPaintNew()) |lp| {
                    var lc = toImpColor(geom.Color.rgba(1, 1, 1, op));
                    imp.ImpellerPaintSetColor(lp, &lc);
                    layer_paint = lp;
                }
            }
            defer if (layer_paint != null) imp.ImpellerPaintRelease(layer_paint);

            imp.ImpellerDisplayListBuilderSaveLayer(b, &r, layer_paint, img_f);
            imp.ImpellerDisplayListBuilderRestore(b);
        }
    }

    if (bf.tint.a > 0.001) {
        if (imp.ImpellerPaintNew()) |tp| {
            defer imp.ImpellerPaintRelease(tp);
            var tc = toImpColor(.{
                .r = bf.tint.r,
                .g = bf.tint.g,
                .b = bf.tint.b,
                .a = bf.tint.a * op,
            });
            imp.ImpellerPaintSetColor(tp, &tc);
            imp.ImpellerPaintSetDrawStyle(tp, imp.kImpellerDrawStyleFill);
            imp.ImpellerDisplayListBuilderDrawRect(b, &r, tp);
        }
    }

    imp.ImpellerDisplayListBuilderRestore(b);
}

fn encodeBoxShadow(b: imp.ImpellerDisplayListBuilder, s: canvas.BoxShadow) void {
    if (s.color.a <= 0 or !s.rect.isValid()) return;
    const p = imp.ImpellerPaintNew() orelse return;
    defer imp.ImpellerPaintRelease(p);

    var col = toImpColor(s.color);
    imp.ImpellerPaintSetColor(p, &col);
    imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);

    const sigma = s.blur_radius * 0.5;
    if (sigma > 0.01) {
        if (imp.ImpellerMaskFilterCreateBlurNew(imp.kImpellerBlurStyleNormal, sigma)) |mf| {
            defer imp.ImpellerMaskFilterRelease(mf);
            imp.ImpellerPaintSetMaskFilter(p, mf);
        }
    }

    if (!s.inset) {
        const w = s.rect.w + 2.0 * s.spread;
        const h = s.rect.h + 2.0 * s.spread;
        if (w <= 0 or h <= 0) return;
        var r = imp.ImpellerRect{
            .x = s.rect.x + s.offset.x - s.spread,
            .y = s.rect.y + s.offset.y - s.spread,
            .width = w,
            .height = h,
        };
        var rr = toImpRadii(inflateRadii(s.radii, s.spread));

        imp.ImpellerDisplayListBuilderSave(b);
        defer imp.ImpellerDisplayListBuilderRestore(b);
        var clip_r = toImpRect(s.rect);
        var clip_rr = toImpRadii(s.radii);
        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &clip_r, &clip_rr, imp.kImpellerClipOperationDifference);
        imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &rr, p);
    } else {
        const iw = s.rect.w - 2.0 * s.spread;
        const ih = s.rect.h - 2.0 * s.spread;
        if (iw <= 0 or ih <= 0) {
            var r = toImpRect(s.rect);
            var rr = toImpRadii(s.radii);
            imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &rr, p);
            return;
        }
        const tail = @max(@max(s.blur_radius, 0) * 3.0, 8.0) + @abs(s.spread) + @abs(s.offset.x) + @abs(s.offset.y);
        var outer = imp.ImpellerRect{
            .x = s.rect.x - tail,
            .y = s.rect.y - tail,
            .width = s.rect.w + 2.0 * tail,
            .height = s.rect.h + 2.0 * tail,
        };
        var outer_rr = toImpRadii(.{});
        var inner = imp.ImpellerRect{
            .x = s.rect.x + s.offset.x + s.spread,
            .y = s.rect.y + s.offset.y + s.spread,
            .width = iw,
            .height = ih,
        };
        var inner_rr = toImpRadii(inflateRadii(s.radii, -s.spread));
        var clip_r = toImpRect(s.rect);
        var clip_rr = toImpRadii(s.radii);
        imp.ImpellerDisplayListBuilderSave(b);
        defer imp.ImpellerDisplayListBuilderRestore(b);
        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &clip_r, &clip_rr, imp.kImpellerClipOperationIntersect);
        imp.ImpellerDisplayListBuilderDrawRoundedRectDifference(b, &outer, &outer_rr, &inner, &inner_rr, p);
    }
}

pub fn convertNv12ToRgbaCpu(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    if (cpu.planes[0].len == 0 or cpu.planes[1].len == 0 or w == 0 or h == 0) return false;
    const s0: usize = if (cpu.strides[0] >= w) cpu.strides[0] else w;
    const uv_w: usize = (w + 1) / 2;
    const s1: usize = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
    if (cpu.planes[0].len < s0 * (h - 1) + w) return false;
    const uv_h: usize = (h + 1) / 2;
    if (cpu.planes[1].len < s1 * (uv_h - 1) + uv_w * 2) return false;

    const full_range = cs.range == .full;
    const bt601 = cs.matrix == .bt601;

    var y_idx: usize = 0;
    while (y_idx < h) : (y_idx += 1) {
        const y_row = cpu.planes[0][y_idx * s0 ..];
        const uv_row = cpu.planes[1][(y_idx / 2) * s1 ..];
        var x_idx: usize = 0;
        while (x_idx < w) : (x_idx += 1) {
            const y_raw: f32 = @as(f32, @floatFromInt(y_row[x_idx])) / 255.0;
            const u_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2])) / 255.0;
            const v_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2 + 1])) / 255.0;

            const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            const cb: f32 = if (!full_range) (u_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (u_raw - (128.0 / 255.0));
            const cr: f32 = if (!full_range) (v_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (v_raw - (128.0 / 255.0));

            const rf = if (bt601) y_val + 1.402 * cr else y_val + 1.5748 * cr;
            const gf = if (bt601) y_val - 0.344136 * cb - 0.714136 * cr else y_val - 0.187324 * cb - 0.468124 * cr;
            const bf = if (bt601) y_val + 1.772 * cb else y_val + 1.8556 * cb;

            const out_off = (y_idx * w + x_idx) * 4;
            dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(rf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(gf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(bf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 3] = 255;
        }
    }
    return true;
}

fn stageExternalFrameAsImpellerTexture(
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
) imp.ImpellerTexture {
    if (frame.width == 0 or frame.height == 0) return null;
    const px_count = std.math.mul(usize, frame.width, frame.height) catch return null;
    const byte_len = std.math.mul(usize, px_count, 4) catch return null;

    const blob_raw = malloc(byte_len) orelse return null;
    const dst: []u8 = @as([*]u8, @ptrCast(blob_raw))[0..byte_len];

    var staged_ok = false;
    switch (frame.buffer) {
        .iosurface => |ios| {
            if (comptime is_apple_metal) {
                staged_ok = zrMetalStageIosurfaceToRgba(
                    ios.surface,
                    formatToMetalCode(ios.format),
                    if (frame.color_space.matrix == .bt601) 1 else 0,
                    if (frame.color_space.range == .full) 1 else 0,
                    dst.ptr,
                    frame.width,
                    frame.height,
                ) != 0;
            }
        },
        .cpu => |cpu| {
            switch (cpu.format) {
                .rgba8 => {
                    const stride: usize = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                    if (cpu.planes[0].len >= stride * (frame.height - 1) + frame.width * 4) {
                        var row: usize = 0;
                        while (row < frame.height) : (row += 1) {
                            const s_off = row * stride;
                            const d_off = row * frame.width * 4;
                            @memcpy(dst[d_off .. d_off + frame.width * 4], cpu.planes[0][s_off .. s_off + frame.width * 4]);
                        }
                        staged_ok = true;
                    }
                },
                .bgra8 => {
                    const stride: usize = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                    if (cpu.planes[0].len >= stride * (frame.height - 1) + frame.width * 4) {
                        var row: usize = 0;
                        while (row < frame.height) : (row += 1) {
                            const s_row = cpu.planes[0][row * stride ..];
                            const d_row = dst[row * frame.width * 4 ..];
                            var x: usize = 0;
                            while (x < frame.width) : (x += 1) {
                                d_row[x * 4 + 0] = s_row[x * 4 + 2];
                                d_row[x * 4 + 1] = s_row[x * 4 + 1];
                                d_row[x * 4 + 2] = s_row[x * 4 + 0];
                                d_row[x * 4 + 3] = s_row[x * 4 + 3];
                            }
                        }
                        staged_ok = true;
                    }
                },
                .nv12 => {
                    staged_ok = convertNv12ToRgbaCpu(cpu, frame.color_space, frame.width, frame.height, dst);
                },
            }
        },
        else => {},
    }

    if (!staged_ok) {
        free(blob_raw);
        return null;
    }

    const desc = imp.ImpellerTextureDescriptor{
        .pixel_format = imp.kImpellerPixelFormatRGBA8888,
        .size = .{ .width = frame.width, .height = frame.height },
        .mip_count = 1,
    };
    const mapping = imp.ImpellerMapping{
        .data = dst.ptr,
        .length = byte_len,
        .on_release = freeMallocBlob,
    };
    const tex = imp.ImpellerTextureCreateWithContentsNew(ctx, &desc, &mapping, blob_raw);
    if (tex == null) {
        free(blob_raw);
        return null;
    }
    return tex;
}

fn drawInlineExternalTexture(
    b: imp.ImpellerDisplayListBuilder,
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
    cmd: canvas.ExternalTextureCommand,
) void {
    if (!cmd.dst.isValid()) return;
    const tex = stageExternalFrameAsImpellerTexture(ctx, frame) orelse return;
    defer imp.ImpellerTextureRelease(tex);

    var src = imp.ImpellerRect{
        .x = 0,
        .y = 0,
        .width = @floatFromInt(frame.width),
        .height = @floatFromInt(frame.height),
    };
    const sampling: imp.ImpellerTextureSampling = if (cmd.sampling == .nearest)
        imp.kImpellerTextureSamplingNearestNeighbor
    else
        imp.kImpellerTextureSamplingLinear;

    if (cmd.rotation == .r0 and !cmd.mirror_x) {
        var dst = toImpRect(cmd.dst);
        imp.ImpellerDisplayListBuilderDrawTextureRect(b, tex, &src, &dst, sampling, null);
        return;
    }

    imp.ImpellerDisplayListBuilderSave(b);
    defer imp.ImpellerDisplayListBuilderRestore(b);

    const cx = cmd.dst.x + cmd.dst.w * 0.5;
    const cy = cmd.dst.y + cmd.dst.h * 0.5;
    imp.ImpellerDisplayListBuilderTranslate(b, cx, cy);
    if (cmd.mirror_x) imp.ImpellerDisplayListBuilderScale(b, -1.0, 1.0);
    if (cmd.rotation != .r0) {
        imp.ImpellerDisplayListBuilderRotate(b, @floatFromInt(@backingInt(cmd.rotation)));
    }
    const swapped = cmd.rotation == .r90 or cmd.rotation == .r270;
    const local_w = if (swapped) cmd.dst.h else cmd.dst.w;
    const local_h = if (swapped) cmd.dst.w else cmd.dst.h;
    var local_dst = imp.ImpellerRect{
        .x = -local_w * 0.5,
        .y = -local_h * 0.5,
        .width = local_w,
        .height = local_h,
    };
    imp.ImpellerDisplayListBuilderDrawTextureRect(b, tex, &src, &local_dst, sampling, null);
}

fn ensureTextureUploaded(ctx: imp.ImpellerContext, tex: canvas.Texture) imp.ImpellerTexture {
    const ti = tex.inner orelse return null;
    if (ti.native_tex) |nt| return @ptrCast(nt);
    const rgba = ti.cpu_rgba orelse return null;

    const blob_raw = malloc(rgba.len) orelse return null;
    @memcpy(@as([*]u8, @ptrCast(blob_raw))[0..rgba.len], rgba);

    const desc = imp.ImpellerTextureDescriptor{
        .pixel_format = imp.kImpellerPixelFormatRGBA8888,
        .size = .{ .width = tex.w, .height = tex.h },
        .mip_count = 1,
    };
    const mapping = imp.ImpellerMapping{
        .data = @ptrCast(blob_raw),
        .length = rgba.len,
        .on_release = freeMallocBlob,
    };
    const imp_tex = imp.ImpellerTextureCreateWithContentsNew(ctx, &desc, &mapping, blob_raw) orelse {
        free(blob_raw);
        return null;
    };
    ti.native_tex = @ptrCast(imp_tex);
    return imp_tex;
}

fn ensureDisplayListCompiled(
    ctx: imp.ImpellerContext,
    ext_reg: ?*ext.ExternalTextureRegistry,
    window_id: u32,
    frame_seq: u64,
    dl: canvas.DisplayList,
) imp.ImpellerDisplayList {
    const d = dl.inner orelse return null;
    if (d.native_dl) |nd| return @ptrCast(nd);

    var has_dynamic_external = false;
    for (d.ops) |op| {
        if (op == .draw_external_texture) {
            has_dynamic_external = true;
            break;
        }
    }
    const built = buildImpellerDisplayList(ctx, ext_reg, window_id, frame_seq, d.cull_bounds, d.ops, d.grad_stops) orelse return null;
    if (!has_dynamic_external) {
        d.native_dl = @ptrCast(built);
    }
    return built;
}

fn buildImpellerDisplayList(
    ctx: imp.ImpellerContext,
    ext_reg: ?*ext.ExternalTextureRegistry,
    window_id: u32,
    frame_seq: u64,
    cull_bounds: geom.Rect,
    ops: []const canvas.RecordedOp,
    grad_stops: []const geom.GradientStop,
) imp.ImpellerDisplayList {
    var cull = toImpRect(cull_bounds);
    const cull_ptr: ?*const imp.ImpellerRect = if (cull_bounds.isValid()) &cull else null;
    const b = imp.ImpellerDisplayListBuilderNew(cull_ptr) orelse return null;
    defer imp.ImpellerDisplayListBuilderRelease(b);

    const paint = imp.ImpellerPaintNew() orelse return null;
    defer imp.ImpellerPaintRelease(paint);

    for (ops) |op| {
        switch (op) {
            .save => imp.ImpellerDisplayListBuilderSave(b),
            .restore => imp.ImpellerDisplayListBuilderRestore(b),
            .translate => |pt| imp.ImpellerDisplayListBuilderTranslate(b, pt.x, pt.y),
            .scale => |sc| imp.ImpellerDisplayListBuilderScale(b, sc.x, sc.y),
            .rotate_deg => |deg| imp.ImpellerDisplayListBuilderRotate(b, deg),
            .clip_rect => |cr| {
                var r = toImpRect(cr);
                imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
            },
            .clip_rrect => |rr| {
                var r = toImpRect(rr.rect);
                if (rr.radii.isZero()) {
                    imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
                } else {
                    var ir = toImpRadii(rr.radii);
                    imp.ImpellerDisplayListBuilderClipRoundedRect(b, &r, &ir, imp.kImpellerClipOperationIntersect);
                }
            },
            .draw_paint => |col| {
                var ic = toImpColor(col);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleFill);
                imp.ImpellerDisplayListBuilderDrawPaint(b, paint);
            },
            .fill_rect => |fr| {
                var ic = toImpColor(fr.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleFill);
                var r = toImpRect(fr.rect);
                imp.ImpellerDisplayListBuilderDrawRect(b, &r, paint);
            },
            .fill_rrect => |frr| {
                var ic = toImpColor(frr.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleFill);
                var r = toImpRect(frr.rrect.rect);
                if (frr.rrect.radii.isZero()) {
                    imp.ImpellerDisplayListBuilderDrawRect(b, &r, paint);
                } else {
                    var ir = toImpRadii(frr.rrect.radii);
                    imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, paint);
                }
            },
            .clear_rrect => |rr| punchHoleOnBuilder(b, rr),
            .stroke_rrect => |srr| {
                var ic = toImpColor(srr.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(paint, srr.width);
                imp.ImpellerPaintSetStrokeJoin(paint, imp.kImpellerStrokeJoinRound);
                var r = toImpRect(srr.rrect.rect);
                var ir = toImpRadii(srr.rrect.radii);
                imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, paint);
            },
            .fill_linear_gradient => |lg| {
                const end_idx = @min(@as(usize, lg.stops_off) + @as(usize, lg.stops_len), grad_stops.len);
                if (end_idx <= lg.stops_off + 1) continue;
                const slice = grad_stops[lg.stops_off..end_idx];
                const count = @min(slice.len, 16);
                var colors: [16]imp.ImpellerColor = undefined;
                var stops: [16]f32 = undefined;
                for (slice[0..count], 0..) |st, i| {
                    colors[i] = toImpColor(st.color);
                    stops[i] = st.offset;
                }
                var p0 = imp.ImpellerPoint{ .x = lg.start.x, .y = lg.start.y };
                var p1 = imp.ImpellerPoint{ .x = lg.end.x, .y = lg.end.y };
                const cs = imp.ImpellerColorSourceCreateLinearGradientNew(
                    &p0,
                    &p1,
                    @intCast(count),
                    &colors,
                    &stops,
                    imp.kImpellerTileModeClamp,
                    null,
                ) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);

                const gp = imp.ImpellerPaintNew() orelse continue;
                defer imp.ImpellerPaintRelease(gp);
                imp.ImpellerPaintSetDrawStyle(gp, imp.kImpellerDrawStyleFill);
                imp.ImpellerPaintSetColorSource(gp, cs);

                var r = toImpRect(lg.rrect.rect);
                if (lg.rrect.radii.isZero()) {
                    imp.ImpellerDisplayListBuilderDrawRect(b, &r, gp);
                } else {
                    var ir = toImpRadii(lg.rrect.radii);
                    imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, gp);
                }
            },
            .fill_radial_gradient => |rg| {
                const end_idx = @min(@as(usize, rg.stops_off) + @as(usize, rg.stops_len), grad_stops.len);
                if (end_idx <= rg.stops_off + 1) continue;
                const slice = grad_stops[rg.stops_off..end_idx];
                const count = @min(slice.len, 16);
                var colors: [16]imp.ImpellerColor = undefined;
                var stops: [16]f32 = undefined;
                for (slice[0..count], 0..) |st, i| {
                    colors[i] = toImpColor(st.color);
                    stops[i] = st.offset;
                }
                var center = imp.ImpellerPoint{ .x = rg.center.x, .y = rg.center.y };
                const cs = imp.ImpellerColorSourceCreateRadialGradientNew(
                    &center,
                    rg.radius,
                    @intCast(count),
                    &colors,
                    &stops,
                    imp.kImpellerTileModeClamp,
                    null,
                ) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);

                const gp = imp.ImpellerPaintNew() orelse continue;
                defer imp.ImpellerPaintRelease(gp);
                imp.ImpellerPaintSetDrawStyle(gp, imp.kImpellerDrawStyleFill);
                imp.ImpellerPaintSetColorSource(gp, cs);

                var r = toImpRect(rg.rrect.rect);
                if (rg.rrect.radii.isZero()) {
                    imp.ImpellerDisplayListBuilderDrawRect(b, &r, gp);
                } else {
                    var ir = toImpRadii(rg.rrect.radii);
                    imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, gp);
                }
            },
            .box_shadow => |bs| encodeBoxShadow(b, bs),
            .backdrop_filter => |bf| encodeBackdropFilter(b, bf),
            .draw_line => |ln| {
                var ic = toImpColor(ln.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(paint, ln.width);
                imp.ImpellerPaintSetStrokeCap(paint, imp.kImpellerStrokeCapRound);
                var p0 = imp.ImpellerPoint{ .x = ln.p0.x, .y = ln.p0.y };
                var p1 = imp.ImpellerPoint{ .x = ln.p1.x, .y = ln.p1.y };
                imp.ImpellerDisplayListBuilderDrawLine(b, &p0, &p1, paint);
            },
            .fill_path => |fp| {
                const pi = fp.path.inner orelse continue;
                const np: imp.ImpellerPath = @ptrCast(pi.native_path orelse continue);
                var ic = toImpColor(fp.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleFill);
                imp.ImpellerDisplayListBuilderDrawPath(b, np, paint);
            },
            .stroke_path => |sp| {
                const pi = sp.path.inner orelse continue;
                const np: imp.ImpellerPath = @ptrCast(pi.native_path orelse continue);
                var ic = toImpColor(sp.color);
                imp.ImpellerPaintSetColor(paint, &ic);
                imp.ImpellerPaintSetDrawStyle(paint, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(paint, sp.width);
                imp.ImpellerPaintSetStrokeCap(paint, imp.kImpellerStrokeCapRound);
                imp.ImpellerPaintSetStrokeJoin(paint, imp.kImpellerStrokeJoinRound);
                imp.ImpellerDisplayListBuilderDrawPath(b, np, paint);
            },
            .draw_texture => |dt| {
                const ti = dt.tex.inner orelse continue;
                const imp_tex: imp.ImpellerTexture = if (ti.native_tex) |nt|
                    @ptrCast(nt)
                else if (ctx) |c|
                    (ensureTextureUploaded(c, dt.tex) orelse continue)
                else
                    continue;
                var src = toImpRect(dt.src);
                var dst = toImpRect(dt.dst);
                const samp: imp.ImpellerTextureSampling = if (dt.sampling == .nearest)
                    imp.kImpellerTextureSamplingNearestNeighbor
                else
                    imp.kImpellerTextureSamplingLinear;
                imp.ImpellerDisplayListBuilderDrawTextureRect(b, imp_tex, &src, &dst, samp, null);
            },
            .draw_paragraph => |dp| {
                const pi = dp.para.inner orelse continue;
                const np: imp.ImpellerParagraph = @ptrCast(pi.native_para orelse continue);
                var pt = imp.ImpellerPoint{ .x = dp.origin.x, .y = dp.origin.y };
                imp.ImpellerDisplayListBuilderDrawParagraph(b, np, &pt);
            },
            .draw_external_texture => |ec| {
                if (ctx != null and ext_reg != null) {
                    if (ext_reg.?.acquireForPresent(ec.stream, window_id, frame_seq)) |acq| {
                        drawInlineExternalTexture(b, ctx.?, acq.frame, ec);
                    }
                }
            },
            .draw_display_list => |dd| {
                const child_ci = dd.child.inner orelse continue;
                const was_cached = child_ci.native_dl != null;
                const child_imp = ensureDisplayListCompiled(ctx, ext_reg, window_id, frame_seq, dd.child) orelse continue;
                defer if (!was_cached and child_ci.native_dl == null) imp.ImpellerDisplayListRelease(child_imp);

                imp.ImpellerDisplayListBuilderSave(b);
                imp.ImpellerDisplayListBuilderTranslate(b, dd.offset.x, dd.offset.y);
                imp.ImpellerDisplayListBuilderDrawDisplayList(b, child_imp, std.math.clamp(dd.opacity, 0.0, 1.0));
                imp.ImpellerDisplayListBuilderRestore(b);
            },
        }
    }

    return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
}

fn buildAtlasWrapperDl(
    frame_dl: imp.ImpellerDisplayList,
    atlas: *const compositor.AtlasPlan,
) imp.ImpellerDisplayList {
    var atlas_rect = imp.ImpellerRect{
        .x = 0,
        .y = 0,
        .width = @floatFromInt(atlas.atlas_w),
        .height = @floatFromInt(atlas.atlas_h),
    };
    const b = imp.ImpellerDisplayListBuilderNew(&atlas_rect) orelse return null;
    defer imp.ImpellerDisplayListBuilderRelease(b);

    if (atlas.count == 1) {
        const tile = atlas.tiles[0];
        imp.ImpellerDisplayListBuilderClipRect(b, &atlas_rect, imp.kImpellerClipOperationIntersect);
        imp.ImpellerDisplayListBuilderTranslate(
            b,
            -@as(f32, @floatFromInt(tile.render_x)),
            -@as(f32, @floatFromInt(tile.render_y)),
        );
        imp.ImpellerDisplayListBuilderDrawDisplayList(b, frame_dl, 1.0);
        return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
    }

    for (atlas.slice()) |tile| {
        var slot_rect = imp.ImpellerRect{
            .x = @floatFromInt(tile.atlas_x),
            .y = @floatFromInt(tile.atlas_y),
            .width = @floatFromInt(tile.render_w),
            .height = @floatFromInt(tile.render_h),
        };
        imp.ImpellerDisplayListBuilderSave(b);
        imp.ImpellerDisplayListBuilderClipRect(b, &slot_rect, imp.kImpellerClipOperationIntersect);
        imp.ImpellerDisplayListBuilderTranslate(
            b,
            @floatFromInt(tile.atlas_x - tile.render_x),
            @floatFromInt(tile.atlas_y - tile.render_y),
        );
        imp.ImpellerDisplayListBuilderDrawDisplayList(b, frame_dl, 1.0);
        imp.ImpellerDisplayListBuilderRestore(b);
    }
    return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
}

// ---- OpenGL ES 3.0 Persistent 1x Backing + 64px Tile Atlas FBOs -------------

const GlProcs = gles_comp.GlProcs;
const EglProcs = gles_comp.EglProcs;

const GlBacking = struct {
    backing_fbo: u32 = 0,
    backing_rbo: u32 = 0,
    backing_gl_tex: u32 = 0,
    backing_imp_tex: imp.ImpellerTexture = null,
    present_dl: imp.ImpellerDisplayList = null,
    full_w: i32 = 0,
    full_h: i32 = 0,
    valid: bool = false,

    tile_resolve_fbo: u32 = 0,
    tile_resolve_tex: u32 = 0,
    tile_resolve_rbo: u32 = 0,
    tile_msaa_fbo: u32 = 0,
    tile_msaa_color_rbo: u32 = 0,
    tile_msaa_stencil_rbo: u32 = 0,
    tile_samples: i32 = 0,
    tile_w: i32 = 0,
    tile_h: i32 = 0,
    tile_shrink_streak: u8 = 0,

    fn destroyBacking(self: *GlBacking, gl: ?GlProcs) void {
        if (self.present_dl) |dl| {
            imp.ImpellerDisplayListRelease(dl);
            self.present_dl = null;
        }
        if (gl) |p| {
            if (self.backing_fbo != 0) {
                p.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, self.backing_fbo);
                p.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, 0, 0);
                p.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
                p.deleteFramebuffers(1, &self.backing_fbo);
            }
            if (self.backing_rbo != 0) p.deleteRenderbuffers(1, &self.backing_rbo);
        }
        self.backing_fbo = 0;
        self.backing_rbo = 0;
        self.backing_gl_tex = 0;
        if (self.backing_imp_tex) |t| {
            imp.ImpellerTextureRelease(t);
            self.backing_imp_tex = null;
        }
        self.full_w = 0;
        self.full_h = 0;
        self.valid = false;
    }

    fn destroyTile(self: *GlBacking, gl: ?GlProcs) void {
        if (gl) |p| {
            if (self.tile_msaa_fbo != 0) p.deleteFramebuffers(1, &self.tile_msaa_fbo);
            if (self.tile_msaa_color_rbo != 0) p.deleteRenderbuffers(1, &self.tile_msaa_color_rbo);
            if (self.tile_msaa_stencil_rbo != 0) p.deleteRenderbuffers(1, &self.tile_msaa_stencil_rbo);
            if (self.tile_resolve_fbo != 0) p.deleteFramebuffers(1, &self.tile_resolve_fbo);
            if (self.tile_resolve_tex != 0) p.deleteTextures(1, &self.tile_resolve_tex);
            if (self.tile_resolve_rbo != 0) p.deleteRenderbuffers(1, &self.tile_resolve_rbo);
        }
        self.tile_msaa_fbo = 0;
        self.tile_msaa_color_rbo = 0;
        self.tile_msaa_stencil_rbo = 0;
        self.tile_resolve_fbo = 0;
        self.tile_resolve_tex = 0;
        self.tile_resolve_rbo = 0;
        self.tile_samples = 0;
        self.tile_w = 0;
        self.tile_h = 0;
        self.tile_shrink_streak = 0;
    }

    fn destroyAll(self: *GlBacking, gl: ?GlProcs) void {
        self.destroyTile(gl);
        self.destroyBacking(gl);
    }

    fn attachStencil(gl: GlProcs, fbo: u32, rbo: u32, w: i32, h: i32) bool {
        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo);
        gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, rbo);
        gl.renderbufferStorage(GlProcs.GL_RENDERBUFFER, GlProcs.GL_STENCIL_INDEX8, w, h);
        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, rbo);
        if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE) return true;

        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, 0);
        gl.renderbufferStorage(GlProcs.GL_RENDERBUFFER, GlProcs.GL_DEPTH24_STENCIL8, w, h);
        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_DEPTH_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, rbo);
        return gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE;
    }

    fn buildFlippedPresentDl(tex: imp.ImpellerTexture, w: i32, h: i32) imp.ImpellerDisplayList {
        var rect = imp.ImpellerRect{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(w),
            .height = @floatFromInt(h),
        };
        const b = imp.ImpellerDisplayListBuilderNew(&rect) orelse return null;
        defer imp.ImpellerDisplayListBuilderRelease(b);
        const p = imp.ImpellerPaintNew() orelse return null;
        defer imp.ImpellerPaintRelease(p);
        imp.ImpellerPaintSetBlendMode(p, imp.kImpellerBlendModeSource);

        imp.ImpellerDisplayListBuilderSave(b);
        imp.ImpellerDisplayListBuilderTranslate(b, 0, @floatFromInt(h));
        imp.ImpellerDisplayListBuilderScale(b, 1.0, -1.0);
        imp.ImpellerDisplayListBuilderDrawTextureRect(
            b,
            tex,
            &rect,
            &rect,
            imp.kImpellerTextureSamplingNearestNeighbor,
            p,
        );
        imp.ImpellerDisplayListBuilderRestore(b);
        return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
    }

    fn ensureBacking(self: *GlBacking, gl: GlProcs, impeller_ctx: imp.ImpellerContext, w: i32, h: i32) bool {
        if (self.backing_fbo != 0 and self.backing_gl_tex != 0 and self.backing_imp_tex != null and
            self.present_dl != null and self.full_w == w and self.full_h == h)
        {
            return true;
        }
        self.destroyBacking(gl);

        var gl_tex: u32 = 0;
        gl.genTextures(1, &gl_tex);
        if (gl_tex == 0) return false;
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, gl_tex);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_NEAREST);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_NEAREST);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            @intCast(GlProcs.GL_RGBA),
            w,
            h,
            0,
            GlProcs.GL_RGBA,
            GlProcs.GL_UNSIGNED_BYTE,
            null,
        );
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, 0);

        const desc = imp.ImpellerTextureDescriptor{
            .pixel_format = imp.kImpellerPixelFormatRGBA8888,
            .size = .{ .width = w, .height = h },
            .mip_count = 1,
        };
        const imp_tex = imp.ImpellerTextureCreateWithOpenGLTextureHandleNew(impeller_ctx, &desc, gl_tex) orelse {
            gl.deleteTextures(1, &gl_tex);
            return false;
        };
        self.backing_imp_tex = imp_tex;
        self.backing_gl_tex = gl_tex;

        gl.genFramebuffers(1, &self.backing_fbo);
        gl.genRenderbuffers(1, &self.backing_rbo);
        if (self.backing_fbo == 0 or self.backing_rbo == 0) {
            self.destroyBacking(gl);
            return false;
        }
        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, self.backing_fbo);
        gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, gl_tex, 0);
        const ok_fbo = attachStencil(gl, self.backing_fbo, self.backing_rbo, w, h);
        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
        gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, 0);
        if (!ok_fbo) {
            self.destroyBacking(gl);
            return false;
        }

        self.present_dl = buildFlippedPresentDl(imp_tex, w, h) orelse {
            self.destroyBacking(gl);
            return false;
        };
        self.full_w = w;
        self.full_h = h;
        self.valid = false;
        return true;
    }

    fn ensureTile(self: *GlBacking, gl: GlProcs, w: i32, h: i32) bool {
        if (w <= 0 or h <= 0) return false;
        const want_w: i32 = (w + 63) & ~@as(i32, 63);
        const want_h: i32 = (h + 63) & ~@as(i32, 63);
        if (self.tile_resolve_fbo != 0 and self.tile_w >= want_w and self.tile_h >= want_h) {
            const cur_area: i64 = @as(i64, self.tile_w) * @as(i64, self.tile_h);
            const want_area: i64 = @as(i64, want_w) * @as(i64, want_h);
            if (cur_area > want_area * 4 and cur_area > 512 * 512) {
                self.tile_shrink_streak +|= 1;
                if (self.tile_shrink_streak < 64) return true;
            } else {
                self.tile_shrink_streak = 0;
                return true;
            }
        }
        var alloc_w = want_w;
        var alloc_h = want_h;
        if (self.tile_resolve_fbo != 0 and self.tile_shrink_streak < 64) {
            if (self.tile_w > alloc_w) alloc_w = self.tile_w;
            if (self.tile_h > alloc_h) alloc_h = self.tile_h;
        }
        self.destroyTile(gl);

        gl.genFramebuffers(1, &self.tile_resolve_fbo);
        gl.genTextures(1, &self.tile_resolve_tex);
        gl.genRenderbuffers(1, &self.tile_resolve_rbo);
        if (self.tile_resolve_fbo == 0 or self.tile_resolve_tex == 0 or self.tile_resolve_rbo == 0) {
            self.destroyTile(gl);
            return false;
        }

        gl.bindTexture(GlProcs.GL_TEXTURE_2D, self.tile_resolve_tex);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            @intCast(GlProcs.GL_RGBA),
            alloc_w,
            alloc_h,
            0,
            GlProcs.GL_RGBA,
            GlProcs.GL_UNSIGNED_BYTE,
            null,
        );
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, 0);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, self.tile_resolve_fbo);
        gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, self.tile_resolve_tex, 0);
        if (!attachStencil(gl, self.tile_resolve_fbo, self.tile_resolve_rbo, alloc_w, alloc_h)) {
            gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
            self.destroyTile(gl);
            return false;
        }

        if (gl.renderbufferStorageMultisample) |msaa_fn| {
            var max_samples: [1]i32 = .{0};
            gl.getIntegerv(GlProcs.GL_MAX_SAMPLES, &max_samples);
            const samples = @min(@as(i32, 4), max_samples[0]);
            if (samples >= 2) {
                gl.genFramebuffers(1, &self.tile_msaa_fbo);
                gl.genRenderbuffers(1, &self.tile_msaa_color_rbo);
                gl.genRenderbuffers(1, &self.tile_msaa_stencil_rbo);
                if (self.tile_msaa_fbo != 0 and self.tile_msaa_color_rbo != 0 and self.tile_msaa_stencil_rbo != 0) {
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, self.tile_msaa_fbo);
                    gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, self.tile_msaa_color_rbo);
                    msaa_fn(GlProcs.GL_RENDERBUFFER, samples, GlProcs.GL_RGBA8, alloc_w, alloc_h);
                    gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_RENDERBUFFER, self.tile_msaa_color_rbo);

                    gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, self.tile_msaa_stencil_rbo);
                    msaa_fn(GlProcs.GL_RENDERBUFFER, samples, GlProcs.GL_STENCIL_INDEX8, alloc_w, alloc_h);
                    gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, self.tile_msaa_stencil_rbo);
                    if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE) {
                        self.tile_samples = samples;
                    } else {
                        gl.deleteFramebuffers(1, &self.tile_msaa_fbo);
                        gl.deleteRenderbuffers(1, &self.tile_msaa_color_rbo);
                        gl.deleteRenderbuffers(1, &self.tile_msaa_stencil_rbo);
                        self.tile_msaa_fbo = 0;
                        self.tile_msaa_color_rbo = 0;
                        self.tile_msaa_stencil_rbo = 0;
                    }
                }
            }
        }

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
        gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, 0);
        self.tile_w = alloc_w;
        self.tile_h = alloc_h;
        self.tile_shrink_streak = 0;
        return true;
    }
};

// ---- Unified `Engine` (`ImpellerContext` + `PartialPresenter` + Video) ------

const ProcThunk = struct {
    fn_ptr: scheduler.ProcAddressFn,
    user_ctx: ?*anyopaque,

    fn callback(name: [*c]const u8, user_data: ?*anyopaque) callconv(.c) ?*anyopaque {
        const self: *const ProcThunk = @ptrCast(@alignCast(user_data.?));
        return self.fn_ptr(@ptrCast(name), self.user_ctx);
    }
};

const WindowSlot = struct {
    window_id: u32,
    metal_backing: ?*anyopaque = null,
    gl: GlBacking = .{},

    fn destroy(self: *WindowSlot, gl_procs: ?GlProcs) void {
        if (comptime is_apple_metal) {
            if (self.metal_backing) |mb| {
                zrMetalBackingDestroy(mb);
                self.metal_backing = null;
            }
        }
        self.gl.destroyAll(gl_procs);
    }
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mode: enum { headless, metal, gles },
    ctx: imp.ImpellerContext = null,
    proc_thunk: ?*ProcThunk = null,
    gl_procs: ?GlProcs = null,
    egl_procs: EglProcs = .{},
    egl_display: ?*anyopaque = null,
    caps: ext.ImportCaps = .headless,

    mu: std.Io.Mutex = .init,
    slots: std.ArrayListUnmanaged(WindowSlot) = .empty,
    gles_video: gles_comp.GlesVideoCompositor = .{},

    seed_frames: u64 = 0,
    partial_tile_frames: u64 = 0,
    video_only_frames: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, desc: scheduler.BackendDesc) !Engine {
        switch (desc) {
            .headless => return .{
                .gpa = gpa,
                .io = io,
                .mode = .headless,
                .caps = .headless,
            },
            .metal => {
                if (comptime !is_apple_metal) return error.UnsupportedBackend;
                const ctx = imp.ImpellerContextCreateMetalNew(imp.ImpellerGetVersion()) orelse
                    return error.ImpellerContextInitFailed;
                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .metal,
                    .ctx = ctx,
                    .caps = .{ .iosurface = true, .nv12 = true },
                };
            },
            .gles => |g| {
                const gl = GlProcs.load(g.get_proc_address, g.proc_ctx) orelse return error.GlProcLoadFailed;
                const egl_loader = g.egl_get_proc_address orelse g.get_proc_address;
                const egl_ctx = if (g.egl_get_proc_address != null) g.egl_proc_ctx else g.proc_ctx;
                const egl = EglProcs.load(egl_loader, egl_ctx);

                const thunk = try gpa.create(ProcThunk);
                errdefer gpa.destroy(thunk);
                thunk.* = .{
                    .fn_ptr = g.get_proc_address,
                    .user_ctx = g.proc_ctx,
                };

                const ctx = imp.ImpellerContextCreateOpenGLESNew(
                    imp.ImpellerGetVersion(),
                    ProcThunk.callback,
                    thunk,
                ) orelse return error.ImpellerContextInitFailed;

                return .{
                    .gpa = gpa,
                    .io = io,
                    .mode = .gles,
                    .ctx = ctx,
                    .proc_thunk = thunk,
                    .gl_procs = gl,
                    .egl_procs = egl,
                    .egl_display = g.egl_display,
                    .caps = gles_comp.detectImportCaps(gl, egl, g.egl_display),
                };
            },
            .d3d11, .vulkan, .software => return error.UnsupportedBackend,
        }
    }

    pub fn deinit(self: *Engine) void {
        self.mu.lockUncancelable(self.io);
        for (self.slots.items) |*s| s.destroy(self.gl_procs);
        self.slots.deinit(self.gpa);
        self.slots = .empty;
        self.gles_video.destroy(self.gl_procs);
        self.mu.unlock(self.io);

        if (self.ctx) |c| {
            imp.ImpellerContextRelease(c);
            self.ctx = null;
        }
        if (self.proc_thunk) |t| {
            self.gpa.destroy(t);
            self.proc_thunk = null;
        }
    }

    pub fn importCaps(self: *const Engine) ext.ImportCaps {
        return self.caps;
    }

    pub fn destroyWindow(self: *Engine, window_id: u32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.slots.items, 0..) |*s, i| {
            if (s.window_id == window_id) {
                s.destroy(self.gl_procs);
                _ = self.slots.swapRemove(i);
                return;
            }
        }
    }

    pub fn createTextureRgba(self: *Engine, rgba: []const u8, w: u32, h: u32) ?canvas.Texture {
        if (self.mode == .headless or self.ctx == null) {
            return canvas.Texture.createFromRgba(self.gpa, rgba, w, h);
        }
        if (w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;
        if (rgba.len != expected) return null;

        const blob_raw = malloc(expected) orelse return null;
        @memcpy(@as([*]u8, @ptrCast(blob_raw))[0..expected], rgba);

        const desc = imp.ImpellerTextureDescriptor{
            .pixel_format = imp.kImpellerPixelFormatRGBA8888,
            .size = .{ .width = w, .height = h },
            .mip_count = 1,
        };
        const mapping = imp.ImpellerMapping{
            .data = @ptrCast(blob_raw),
            .length = expected,
            .on_release = freeMallocBlob,
        };
        const imp_tex = imp.ImpellerTextureCreateWithContentsNew(self.ctx.?, &desc, &mapping, blob_raw) orelse {
            free(blob_raw);
            return null;
        };

        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            imp.ImpellerTextureRelease(imp_tex);
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(imp_tex),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn createTextureRgbaOwned(
        self: *Engine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
    ) ?canvas.Texture {
        if (self.mode == .headless or self.ctx == null) {
            return canvas.Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx);
        }
        if (w == 0 or h == 0) {
            on_release(release_ctx);
            return null;
        }
        const px = std.math.mul(usize, w, h) catch {
            on_release(release_ctx);
            return null;
        };
        const expected = std.math.mul(usize, px, 4) catch {
            on_release(release_ctx);
            return null;
        };
        if (len != expected) {
            on_release(release_ctx);
            return null;
        }

        const desc = imp.ImpellerTextureDescriptor{
            .pixel_format = imp.kImpellerPixelFormatRGBA8888,
            .size = .{ .width = w, .height = h },
            .mip_count = 1,
        };
        const mapping = imp.ImpellerMapping{
            .data = rgba_ptr,
            .length = expected,
            .on_release = on_release,
        };
        const imp_tex = imp.ImpellerTextureCreateWithContentsNew(self.ctx.?, &desc, &mapping, release_ctx) orelse {
            on_release(release_ctx);
            return null;
        };

        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            imp.ImpellerTextureRelease(imp_tex);
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(imp_tex),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn createTextureGl(self: *Engine, gl_tex_id: u32, w: u32, h: u32) ?canvas.Texture {
        if (self.mode != .gles or self.ctx == null or gl_tex_id == 0 or w == 0 or h == 0) return null;
        const px = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px, 4) catch return null;

        const desc = imp.ImpellerTextureDescriptor{
            .pixel_format = imp.kImpellerPixelFormatRGBA8888,
            .size = .{ .width = w, .height = h },
            .mip_count = 1,
        };
        const imp_tex = imp.ImpellerTextureCreateWithOpenGLTextureHandleNew(self.ctx.?, &desc, gl_tex_id) orelse return null;
        const inner = self.gpa.create(canvas.Texture.Inner) catch {
            imp.ImpellerTextureRelease(imp_tex);
            return null;
        };
        inner.* = .{
            .gpa = self.gpa,
            .byte_len = expected,
            .native_tex = @ptrCast(imp_tex),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn createTextureD3d11Srv(_: *Engine, _: *anyopaque, _: u32, _: u32) ?canvas.Texture {
        return null;
    }

    pub fn rawD3d11Device(_: *const Engine) ?*anyopaque {
        return null;
    }

    pub fn createTextureVkImageView(_: *Engine, _: u64, _: u32, _: u32) ?canvas.Texture {
        return null;
    }

    pub fn rawVkInstance(_: *const Engine) ?*anyopaque {
        return null;
    }

    pub fn rawVkPhysicalDevice(_: *const Engine) ?*anyopaque {
        return null;
    }

    pub fn rawVkDevice(_: *const Engine) ?*anyopaque {
        return null;
    }

    pub fn rawVkQueue(_: *const Engine) ?*anyopaque {
        return null;
    }

    pub fn vkQueueFamilyIndex(_: *const Engine) u32 {
        return 0;
    }

    pub fn presentPacket(
        self: *Engine,
        pkt: *const scheduler.FramePacket,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        return self.presentPlan(
            pkt.window_id,
            pkt.target,
            pkt.phys_w,
            pkt.phys_h,
            pkt.frame_seq,
            &pkt.plan,
            ext_reg,
        );
    }

    pub fn presentPlan(
        self: *Engine,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (phys_w <= 0 or phys_h <= 0) return false;
        if (self.mode == .headless or target == .headless) {
            if (ext_reg) |reg| {
                for (plan.external_slots) |slot| {
                    _ = reg.acquireForPresent(slot.cmd.stream, window_id, frame_seq);
                }
            }
            return true;
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const slot = self.getOrCreateSlotLocked(window_id) orelse return false;
        return switch (self.mode) {
            .metal => self.presentMetalLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .gles => self.presentGlesLocked(slot, target, phys_w, phys_h, frame_seq, plan, ext_reg),
            .headless => unreachable,
        };
    }

    fn getOrCreateSlotLocked(self: *Engine, window_id: u32) ?*WindowSlot {
        for (self.slots.items) |*s| {
            if (s.window_id == window_id) return s;
        }
        self.slots.append(self.gpa, .{ .window_id = window_id }) catch return null;
        return &self.slots.items[self.slots.items.len - 1];
    }

    fn buildFrameDisplayList(
        self: *Engine,
        plan: *const compositor.CompositePlan,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) imp.ImpellerDisplayList {
        const ctx = self.ctx orelse return null;
        var full_cull = imp.ImpellerRect{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(phys_w),
            .height = @floatFromInt(phys_h),
        };
        const b = imp.ImpellerDisplayListBuilderNew(&full_cull) orelse return null;
        defer imp.ImpellerDisplayListBuilderRelease(b);

        const scale = if (std.math.isFinite(plan.paint_scale) and plan.paint_scale > 0) plan.paint_scale else 1.0;
        if (@abs(scale - 1.0) > 1e-5) {
            imp.ImpellerDisplayListBuilderScale(b, scale, scale);
        }

        for (plan.paint_ops) |op| {
            switch (op) {
                .save_offset => |pt| {
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderTranslate(b, pt.x, pt.y);
                },
                .save_transform => |tr| {
                    const ox = tr.xf.origin_x * tr.pivot_w;
                    const oy = tr.xf.origin_y * tr.pivot_h;
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderTranslate(b, ox + tr.xf.tx, oy + tr.xf.ty);
                    if (tr.xf.rotation_deg != 0) imp.ImpellerDisplayListBuilderRotate(b, tr.xf.rotation_deg);
                    if (tr.xf.sx != 1 or tr.xf.sy != 1) imp.ImpellerDisplayListBuilderScale(b, tr.xf.sx, tr.xf.sy);
                    imp.ImpellerDisplayListBuilderTranslate(b, -ox, -oy);
                },
                .save_opacity => |so| {
                    var bounds = toImpRect(so.bounds);
                    const lp = imp.ImpellerPaintNew() orelse {
                        imp.ImpellerDisplayListBuilderSave(b);
                        continue;
                    };
                    defer imp.ImpellerPaintRelease(lp);
                    var col = toImpColor(geom.Color.rgba(1, 1, 1, so.alpha));
                    imp.ImpellerPaintSetColor(lp, &col);
                    imp.ImpellerDisplayListBuilderSaveLayer(b, &bounds, lp, null);
                },
                .save_clip_rect => |cr| {
                    var r = toImpRect(cr);
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
                },
                .save_clip_rrect => |rr| {
                    var r = toImpRect(rr.rect);
                    imp.ImpellerDisplayListBuilderSave(b);
                    if (rr.radii.isZero()) {
                        imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
                    } else {
                        var ir = toImpRadii(rr.radii);
                        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &r, &ir, imp.kImpellerClipOperationIntersect);
                    }
                },
                .restore => imp.ImpellerDisplayListBuilderRestore(b),
                .backdrop_filter => |bf| encodeBackdropFilter(b, bf),
                .punch_hole => |rr| punchHoleOnBuilder(b, rr),
                .display_list => |dl_idx| {
                    if (dl_idx >= plan.retained_dls.len) continue;
                    const dl = plan.retained_dls[dl_idx];
                    const di = dl.inner orelse continue;
                    const was_cached = di.native_dl != null;
                    const imp_dl = ensureDisplayListCompiled(ctx, ext_reg, window_id, frame_seq, dl) orelse continue;
                    defer if (!was_cached and di.native_dl == null) imp.ImpellerDisplayListRelease(imp_dl);
                    imp.ImpellerDisplayListBuilderDrawDisplayList(b, imp_dl, 1.0);
                },
                .external_slot => |slot_idx| {
                    if (slot_idx >= plan.external_slots.len) continue;
                    const es = plan.external_slots[slot_idx];
                    switch (es.mode) {
                        .present_underlay => {
                            punchHoleOnBuilder(b, .{ .rect = es.cmd.dst });
                        },
                        .inline_dl => {
                            if (ext_reg) |reg| {
                                if (reg.acquireForPresent(es.cmd.stream, window_id, frame_seq)) |acq| {
                                    drawInlineExternalTexture(b, ctx, acq.frame, es.cmd);
                                }
                            }
                        },
                    }
                },
            }
        }

        return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
    }

    pub fn collectMetalQuads(
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
        out_quads: *[compositor.MAX_PRESENT_UNDERLAY_SLOTS]ZrMetalVideoQuad,
    ) usize {
        const reg = ext_reg orelse return 0;
        const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;
        var count: usize = 0;

        for (slots) |es| {
            if (es.mode != .present_underlay) continue;
            if (count >= out_quads.len) break;
            const acq = reg.acquireForPresent(es.cmd.stream, window_id, frame_seq) orelse continue;
            const frame = acq.frame;

            var q = ZrMetalVideoQuad{
                .tex_w = frame.width,
                .tex_h = frame.height,
                .color_matrix = if (frame.color_space.matrix == .bt601) 1 else 0,
                .full_range = if (frame.color_space.range == .full) 1 else 0,
                .rotation = @intCast(@backingInt(es.cmd.rotation)),
                .mirror_x = if (es.cmd.mirror_x) 1 else 0,
                .sampling_nearest = if (es.cmd.sampling == .nearest) 1 else 0,
                .dst_x = es.world_rect.x * scale,
                .dst_y = es.world_rect.y * scale,
                .dst_w = es.world_rect.w * scale,
                .dst_h = es.world_rect.h * scale,
                .clip_x = es.clip_rrect.rect.x * scale,
                .clip_y = es.clip_rrect.rect.y * scale,
                .clip_w = es.clip_rrect.rect.w * scale,
                .clip_h = es.clip_rrect.rect.h * scale,
                .radii = .{
                    es.clip_rrect.radii.top_left * scale,
                    es.clip_rrect.radii.top_right * scale,
                    es.clip_rrect.radii.bottom_right * scale,
                    es.clip_rrect.radii.bottom_left * scale,
                },
            };

            switch (frame.buffer) {
                .iosurface => |ios| {
                    q.iosurface = ios.surface;
                    q.format = formatToMetalCode(ios.format);
                },
                .cpu => |cpu| {
                    if (cpu.planes[0].len == 0) continue;
                    q.cpu_plane0 = cpu.planes[0].ptr;
                    q.cpu_plane1 = if (cpu.planes[1].len > 0) cpu.planes[1].ptr else null;
                    q.stride0 = cpu.strides[0];
                    q.stride1 = cpu.strides[1];
                    q.format = formatToMetalCode(cpu.format);
                },
                else => continue,
            }
            out_quads[count] = q;
            count += 1;
        }
        return count;
    }

    fn presentMetalLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (comptime !is_apple_metal) return false;
        const ctx = self.ctx orelse return false;

        var layer_ptr: ?*anyopaque = null;
        var test_dest_ptr: ?*anyopaque = null;
        switch (target) {
            .metal_layer => |p| layer_ptr = p,
            .metal_offscreen => |p| test_dest_ptr = p,
            else => return false,
        }

        const pool = zrMetalPoolPush();
        defer zrMetalPoolPop(pool);

        if (slot.metal_backing == null) {
            slot.metal_backing = zrMetalBackingCreate() orelse return false;
        }
        const mb = slot.metal_backing.?;
        const backing_valid = zrMetalBackingIsValid(mb, phys_w, phys_h) != 0;

        var quads: [compositor.MAX_PRESENT_UNDERLAY_SLOTS]ZrMetalVideoQuad = undefined;
        const quad_count = collectMetalQuads(plan.external_slots, plan.paint_scale, slot.window_id, frame_seq, ext_reg, &quads);
        const quads_ptr: ?[*]const ZrMetalVideoQuad = if (quad_count > 0) &quads else null;

        // Zero-Impeller fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and quad_count > 0) {
            if (zrMetalPresentVideoOnly(mb, layer_ptr, test_dest_ptr, phys_w, phys_h, &quads, @intCast(quad_count)) != 0) {
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const frame_dl = self.buildFrameDisplayList(plan, phys_w, phys_h, slot.window_id, frame_seq, ext_reg) orelse return false;
        defer imp.ImpellerDisplayListRelease(frame_dl);

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

        switch (partial) {
            .atlas => |*atlas| {
                if (buildAtlasWrapperDl(frame_dl, atlas)) |wrapper| {
                    defer imp.ImpellerDisplayListRelease(wrapper);

                    var regions: [compositor.MAX_DAMAGE_RECTS]ZrMetalCopyRegion = undefined;
                    for (atlas.slice(), 0..) |tile, i| {
                        regions[i] = .{
                            .src_x = tile.srcX(),
                            .src_y = tile.srcY(),
                            .dst_x = tile.copy_x,
                            .dst_y = tile.copy_y,
                            .copy_w = tile.copy_w,
                            .copy_h = tile.copy_h,
                        };
                    }

                    if (zrMetalTileDrawableCreate(
                        mb,
                        layer_ptr,
                        test_dest_ptr,
                        phys_w,
                        phys_h,
                        atlas.atlas_w,
                        atlas.atlas_h,
                        &regions,
                        @intCast(atlas.count),
                        quads_ptr,
                        @intCast(quad_count),
                    )) |drawable| {
                        defer zrMetalOffscreenRelease(drawable);
                        if (imp.ImpellerSurfaceCreateWrappedMetalDrawableNew(ctx, drawable)) |surf| {
                            defer imp.ImpellerSurfaceRelease(surf);
                            if (imp.ImpellerSurfaceDrawDisplayList(surf, wrapper) and imp.ImpellerSurfacePresent(surf)) {
                                self.partial_tile_frames +|= 1;
                                return true;
                            }
                        }
                    }
                }
                zrMetalBackingInvalidate(mb, phys_w, phys_h);
            },
            .full => {},
        }

        const seed_drawable = zrMetalSeedDrawableCreate(
            mb,
            layer_ptr,
            test_dest_ptr,
            phys_w,
            phys_h,
            quads_ptr,
            @intCast(quad_count),
        ) orelse return false;
        defer zrMetalOffscreenRelease(seed_drawable);

        const seed_surf = imp.ImpellerSurfaceCreateWrappedMetalDrawableNew(ctx, seed_drawable) orelse return false;
        defer imp.ImpellerSurfaceRelease(seed_surf);

        if (imp.ImpellerSurfaceDrawDisplayList(seed_surf, frame_dl) and imp.ImpellerSurfacePresent(seed_surf)) {
            self.seed_frames +|= 1;
            return true;
        }
        zrMetalBackingInvalidate(mb, 0, 0);
        return false;
    }

    fn hasUnderlaySlots(plan: *const compositor.CompositePlan) bool {
        for (plan.external_slots) |s| {
            if (s.mode == .present_underlay) return true;
        }
        return false;
    }

    fn presentGlesBackingToTarget(
        self: *Engine,
        glb: *const GlBacking,
        gl: GlProcs,
        target_fbo: u32,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
        defer gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
        if (ext_reg != null and hasUnderlaySlots(plan)) {
            return self.gles_video.compositePresent(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                glb.backing_gl_tex,
                target_fbo,
                phys_w,
                phys_h,
            );
        }

        const ctx = self.ctx orelse return false;
        const present_dl = glb.present_dl orelse return false;
        const size = imp.ImpellerISize{ .width = phys_w, .height = phys_h };
        const dst_surf = imp.ImpellerSurfaceCreateWrappedFBONew(
            ctx,
            target_fbo,
            imp.kImpellerPixelFormatRGBA8888,
            &size,
        ) orelse return false;
        defer imp.ImpellerSurfaceRelease(dst_surf);
        return imp.ImpellerSurfaceDrawDisplayList(dst_surf, present_dl) and imp.ImpellerSurfacePresent(dst_surf);
    }

    fn presentGlesLocked(
        self: *Engine,
        slot: *WindowSlot,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        const ctx = self.ctx orelse return false;
        const gl = self.gl_procs orelse return false;
        const target_fbo: u32 = switch (target) {
            .gl_fbo => |f| f,
            else => return false,
        };

        const backing_valid = slot.gl.valid and slot.gl.full_w == phys_w and slot.gl.full_h == phys_h and slot.gl.backing_gl_tex != 0;

        // Zero-Impeller fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and hasUnderlaySlots(plan)) {
            gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
            if (self.gles_video.compositePresent(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                slot.window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                slot.gl.backing_gl_tex,
                target_fbo,
                phys_w,
                phys_h,
            )) {
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const frame_dl = self.buildFrameDisplayList(plan, phys_w, phys_h, slot.window_id, frame_seq, ext_reg) orelse return false;
        defer imp.ImpellerDisplayListRelease(frame_dl);

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlan(phys_w, phys_h, plan.paint_scale, plan.damage.slice(), plan.backdrop_halo_px);

        switch (partial) {
            .atlas => |*atlas| {
                if (slot.gl.ensureTile(gl, atlas.atlas_w, atlas.atlas_h)) {
                    if (buildAtlasWrapperDl(frame_dl, atlas)) |wrapper| {
                        defer imp.ImpellerDisplayListRelease(wrapper);

                        const draw_fbo = if (slot.gl.tile_msaa_fbo != 0) slot.gl.tile_msaa_fbo else slot.gl.tile_resolve_fbo;
                        const tile_sz = imp.ImpellerISize{ .width = slot.gl.tile_w, .height = slot.gl.tile_h };
                        if (imp.ImpellerSurfaceCreateWrappedFBONew(ctx, draw_fbo, imp.kImpellerPixelFormatRGBA8888, &tile_sz)) |tile_surf| {
                            const drew = imp.ImpellerSurfaceDrawDisplayList(tile_surf, wrapper) and imp.ImpellerSurfacePresent(tile_surf);
                            imp.ImpellerSurfaceRelease(tile_surf);

                            if (drew) {
                                const scissor_was_on = gl.isEnabled(GlProcs.GL_SCISSOR_TEST) != 0;
                                if (scissor_was_on) gl.disable(GlProcs.GL_SCISSOR_TEST);

                                if (slot.gl.tile_msaa_fbo != 0) {
                                    gl.bindFramebuffer(GlProcs.GL_READ_FRAMEBUFFER, slot.gl.tile_msaa_fbo);
                                    gl.bindFramebuffer(GlProcs.GL_DRAW_FRAMEBUFFER, slot.gl.tile_resolve_fbo);
                                    gl.blitFramebuffer(
                                        0,
                                        0,
                                        slot.gl.tile_w,
                                        slot.gl.tile_h,
                                        0,
                                        0,
                                        slot.gl.tile_w,
                                        slot.gl.tile_h,
                                        GlProcs.GL_COLOR_BUFFER_BIT,
                                        @intCast(GlProcs.GL_NEAREST),
                                    );
                                }

                                gl.bindFramebuffer(GlProcs.GL_READ_FRAMEBUFFER, slot.gl.tile_resolve_fbo);
                                gl.bindFramebuffer(GlProcs.GL_DRAW_FRAMEBUFFER, slot.gl.backing_fbo);
                                for (atlas.slice()) |tile| {
                                    const bc = gles_comp.computeGlBlitCoords(phys_h, slot.gl.tile_h, tile);
                                    gl.blitFramebuffer(
                                        bc.src_x0,
                                        bc.src_y0,
                                        bc.src_x1,
                                        bc.src_y1,
                                        bc.dst_x0,
                                        bc.dst_y0,
                                        bc.dst_x1,
                                        bc.dst_y1,
                                        GlProcs.GL_COLOR_BUFFER_BIT,
                                        @intCast(GlProcs.GL_NEAREST),
                                    );
                                }
                                gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
                                if (scissor_was_on) gl.enable(GlProcs.GL_SCISSOR_TEST);

                                if (self.presentGlesBackingToTarget(&slot.gl, gl, target_fbo, phys_w, phys_h, slot.window_id, frame_seq, plan, ext_reg)) {
                                    self.partial_tile_frames +|= 1;
                                    return true;
                                }
                            }
                        }
                    }
                }
                slot.gl.valid = false;
            },
            .full => {},
        }

        if (!slot.gl.ensureBacking(gl, ctx, phys_w, phys_h)) return false;
        const size = imp.ImpellerISize{ .width = phys_w, .height = phys_h };
        const backing_surf = imp.ImpellerSurfaceCreateWrappedFBONew(
            ctx,
            slot.gl.backing_fbo,
            imp.kImpellerPixelFormatRGBA8888,
            &size,
        ) orelse return false;
        const drew = imp.ImpellerSurfaceDrawDisplayList(backing_surf, frame_dl) and imp.ImpellerSurfacePresent(backing_surf);
        imp.ImpellerSurfaceRelease(backing_surf);
        if (!drew) {
            slot.gl.valid = false;
            return false;
        }
        slot.gl.valid = true;

        if (!self.presentGlesBackingToTarget(&slot.gl, gl, target_fbo, phys_w, phys_h, slot.window_id, frame_seq, plan, ext_reg)) {
            slot.gl.valid = false;
            return false;
        }
        self.seed_frames +|= 1;
        return true;
    }
};

// ---- Offscreen Metal GPU Readback & IOSurface Helpers -----------------------

pub const OffscreenTarget = struct {
    handle: ?*anyopaque = null,
    width: u32 = 0,
    height: u32 = 0,

    pub fn initMetal(width: u32, height: u32) !OffscreenTarget {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const h = zrMetalOffscreenCreate(@intCast(width), @intCast(height)) orelse return error.MetalOffscreenInitFailed;
        return .{ .handle = h, .width = width, .height = height };
    }

    pub fn deinit(self: *OffscreenTarget) void {
        if (comptime is_apple_metal) {
            if (self.handle) |h| zrMetalOffscreenRelease(h);
        }
        self.* = .{};
    }

    pub fn presentTarget(self: *const OffscreenTarget) scheduler.PresentTarget {
        return .{ .metal_offscreen = self.handle.? };
    }

    pub fn readRgba(self: *const OffscreenTarget, out_rgba: []u8) bool {
        if (comptime !is_apple_metal) return false;
        const h = self.handle orelse return false;
        const need = @as(usize, self.width) * @as(usize, self.height) * 4;
        if (out_rgba.len < need) return false;
        return zrMetalOffscreenReadRgba(h, out_rgba.ptr, @intCast(self.width), @intCast(self.height)) != 0;
    }
};

pub const TestIosurface = struct {
    handle: ?*anyopaque = null,

    pub fn initNv12(width: u32, height: u32, y_plane: []const u8, y_stride: u32, uv_plane: []const u8, uv_stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateNv12(width, height, y_plane.ptr, y_stride, uv_plane.ptr, uv_stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn initBgra(width: u32, height: u32, bgra: []const u8, stride: u32) !TestIosurface {
        if (comptime !is_apple_metal) return error.UnsupportedBackend;
        const h = zrIosurfaceCreateBgra(width, height, bgra.ptr, stride) orelse
            return error.IosurfaceCreateFailed;
        return .{ .handle = h };
    }

    pub fn deinit(self: *TestIosurface) void {
        if (comptime is_apple_metal) {
            if (self.handle) |h| zrIosurfaceRelease(h);
        }
        self.handle = null;
    }
};

// ---- Hardware GPU Verification Tests (Apple Metal + ANGLE GLES 3.0) ---------

fn pixelAt(rgba: []const u8, stride_px: u32, x: u32, y: u32) [4]u8 {
    const off = (@as(usize, y) * @as(usize, stride_px) + @as(usize, x)) * 4;
    return .{ rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] };
}

fn expectColorNear(actual: [4]u8, expected: [4]u8, tol: u8) !void {
    inline for (0..4) |c| {
        const diff = if (actual[c] > expected[c]) actual[c] - expected[c] else expected[c] - actual[c];
        if (diff > tol) {
            std.debug.print("pixel mismatch ch={d}: actual={any} expected={any} tol={d}\n", .{ c, actual, expected, tol });
            return error.TestExpectedApproxEq;
        }
    }
}

test "Impeller Metal GPU: zero-copy NV12 IOSurface + rounded clip + HUD blend + 0-Impeller Frame 2 swap + dirty-tile Frame 3" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().iosurface);
    try std.testing.expect(engine.importCaps().nv12);

    var offscreen = try OffscreenTarget.initMetal(320, 200);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const SurfReleaseCtx = struct {
        surf: ?*anyopaque,
        released: *std.atomic.Value(u32),

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (self.surf) |s| {
                zrIosurfaceRelease(s);
                self.surf = null;
            }
            _ = self.released.fetchAdd(1, .acq_rel);
        }
    };

    var released_count = std.atomic.Value(u32).init(0);

    // BT.709 limited-range pure green: Y=173, Cb=42, Cr=26 -> RGB ~(0, 255, 0)
    const y_green: [64 * 64]u8 = @splat(173);
    var uv_green: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const surf1 = try TestIosurface.initNv12(64, 64, &y_green, 64, &uv_green, 64);
    var rel1 = SurfReleaseCtx{ .surf = surf1.handle, .released = &released_count };
    var rel1_published = false;
    errdefer if (!rel1_published) if (rel1.surf) |s| zrIosurfaceRelease(s);

    // BT.709 limited-range pure red: Y=63, Cb=102, Cr=240 -> RGB ~(255, 0, 0)
    const y_red: [64 * 64]u8 = @splat(63);
    var uv_red: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const badge_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var badge_rec1 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec1.deinit();
    try badge_rec1.fillRect(badge_rect, geom.Color.hex(0x102030));
    var badge_dl1 = try badge_rec1.finish();
    defer badge_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    // Frame 1: Seed 1x UI backing + zero-copy NV12 green IOSurface + 24px rounded corners + 50% white HUD.
    rel1_published = true;
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel1.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel1,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.present_underlay, plan.external_slots[0].mode);
        try std.testing.expect(!plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    // Background pixel outside video.
    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 3);
    // Top-left corner of video_box (41, 31) lies outside the r=24 rounded arc -> clipped to background!
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    // Interior of video_box (100, 70) -> pure BT.709 green from NV12 IOSurface!
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    // Semi-transparent HUD over video (100, 125) -> 50% green + 50% white = ~(128, 255, 128, 255)!
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Publish pure-red NV12 IOSurface while UI is static -> 0 Impeller draws + Frame 1 retired!
    const surf2 = try TestIosurface.initNv12(64, 64, &y_red, 64, &uv_red, 64);
    var rel2 = SurfReleaseCtx{ .surf = surf2.handle, .released = &released_count };

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel2.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel2,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.partial_tile_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);

    // Frame 3: Localized 32x32 UI badge turns bright blue -> PartialPresenter `.atlas` dirty-tile update!
    var badge_rec2 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec2.deinit();
    try badge_rec2.fillRect(badge_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var badge_dl2 = try badge_rec2.finish();
    defer badge_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl2, .local_bounds = badge_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(!plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Impeller Metal GPU: BackdropFilter over NV12 IOSurface triggers .inline_dl optical blur fallback" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    // Left half pure red (Y=63, Cb=102, Cr=240), right half pure blue (Y=32, Cb=240, Cr=118).
    var y_split: [64 * 64]u8 = undefined;
    var uv_split: [64 * 32]u8 = undefined;
    for (0..64) |row| {
        for (0..64) |col| {
            y_split[row * 64 + col] = if (col < 32) 63 else 32;
        }
    }
    for (0..32) |row| {
        for (0..32) |col| {
            const off = row * 64 + col * 2;
            if (col < 16) {
                uv_split[off] = 102;
                uv_split[off + 1] = 240;
            } else {
                uv_split[off] = 240;
                uv_split[off + 1] = 118;
            }
        }
    }

    var split_surf = try TestIosurface.initNv12(64, 64, &y_split, 64, &uv_split, 64);
    defer split_surf.deinit();

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = split_surf.handle.?, .format = .nv12 } },
    }));

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    const video_box = geom.Rect{ .x = 20, .y = 20, .w = 200, .h = 120 };
    const glass_box = geom.Rect{ .x = 80, .y = 40, .w = 80, .h = 80 };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 1, .{
        .cmd = .{ .stream = stream, .dst = video_box },
        .frame_gen = ext_reg.frameGen(stream),
    });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, &ext_reg));
    ext_reg.onFramePresented(1, 1);

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // At the seam x=120 inside the frosted glass (y=80), Gaussian blur mixes left red and right blue!
    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);

    // Far left outside the frosted glass (x=40, y=80) remains unblurred pure red.
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
}

test "Impeller Metal GPU: rich typography, cubic path, linear gradient, and box shadow rasterization" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 140);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 24, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("Zig Render 渲染");
    pb.popStyle();
    var para = try pb.build(220);
    defer para.release();
    try std.testing.expect(para.metrics().height > 10);

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 20, .y = 90 });
    try path_b.cubicTo(.{ .x = 60, .y = 70 }, .{ .x = 120, .y = 130 }, .{ .x = 180, .y = 95 });
    try path_b.lineTo(.{ .x = 180, .y = 125 });
    try path_b.lineTo(.{ .x = 20, .y = 125 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 140 };
    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(viewport, geom.Color.hex(0x0B1020));
    const stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 16, .y = 12, .w = 208, .h = 56 },
        .radii = geom.CornerRadii.all(10),
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.6),
    });
    try rec.fillLinearGradient(.{ .x = 16, .y = 12, .w = 208, .h = 56 }, geom.CornerRadii.all(10), .{
        .start = .{ .x = 16, .y = 12 },
        .end = .{ .x = 224, .y = 12 },
        .stops = &stops,
    });
    try rec.drawParagraph(para, .{ .x = 24, .y = 22 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 140, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 140 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Path fill interior at (100, 115) -> bright mint green.
    try expectColorNear(pixelAt(readback, 240, 100, 115), .{ 0, 255, 128, 255 }, 10);

    // Verify rendered white text glyphs inside the gradient banner (y=24..54).
    var bright_glyph_pixels: usize = 0;
    for (24..54) |yy| {
        for (24..200) |xx| {
            const px = pixelAt(readback, 240, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_pixels += 1;
        }
    }
    try std.testing.expect(bright_glyph_pixels > 25);
}

test "Impeller OpenGL ES 3.0 + EGL (ANGLE): GlBacking + GlesVideoCompositor NV12 + 0-Impeller Frame 2 + dirty-tile Frame 3" {
    if (comptime builtin.target.os.tag != .macos) return;

    const dl = struct {
        extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
        extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
        extern "c" fn dlclose(handle: *anyopaque) c_int;
    };
    const rtld_now_global: c_int = 0x2 | 0x8;
    const gles_lib = dl.dlopen("zig-out/lib/libGLESv2.dylib", rtld_now_global) orelse
        dl.dlopen("./libGLESv2.dylib", rtld_now_global) orelse return;
    defer _ = dl.dlclose(gles_lib);
    const egl_lib = dl.dlopen("zig-out/lib/libEGL.dylib", rtld_now_global) orelse
        dl.dlopen("./libEGL.dylib", rtld_now_global) orelse return;
    defer _ = dl.dlclose(egl_lib);

    const EglGetDisplayFn = *const fn (?*anyopaque) callconv(.c) ?*anyopaque;
    const EglInitializeFn = *const fn (?*anyopaque, ?*i32, ?*i32) callconv(.c) u32;
    const EglBindApiFn = *const fn (u32) callconv(.c) u32;
    const EglChooseConfigFn = *const fn (?*anyopaque, [*]const i32, *?*anyopaque, i32, *i32) callconv(.c) u32;
    const EglCreatePbufferSurfaceFn = *const fn (?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglCreateContextFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglMakeCurrentFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroySurfaceFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroyContextFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglTerminateFn = *const fn (?*anyopaque) callconv(.c) u32;
    const EglGetProcAddressFn = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const GlReadPixelsFn = *const fn (i32, i32, i32, i32, u32, u32, *anyopaque) callconv(.c) void;

    const eglGetDisplay: EglGetDisplayFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetDisplay") orelse return));
    const eglInitialize: EglInitializeFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglInitialize") orelse return));
    const eglBindAPI: EglBindApiFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglBindAPI") orelse return));
    const eglChooseConfig: EglChooseConfigFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglChooseConfig") orelse return));
    const eglCreatePbufferSurface: EglCreatePbufferSurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreatePbufferSurface") orelse return));
    const eglCreateContext: EglCreateContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreateContext") orelse return));
    const eglMakeCurrent: EglMakeCurrentFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglMakeCurrent") orelse return));
    const eglDestroySurface: EglDestroySurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroySurface") orelse return));
    const eglDestroyContext: EglDestroyContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroyContext") orelse return));
    const eglTerminate: EglTerminateFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglTerminate") orelse return));
    const eglGetProcAddress: EglGetProcAddressFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetProcAddress") orelse return));

    const dpy = eglGetDisplay(null) orelse return;
    if (eglInitialize(dpy, null, null) == 0) return;
    defer _ = eglTerminate(dpy);
    _ = eglBindAPI(0x30A0); // EGL_OPENGL_ES_API

    const cfg_attrs = [_]i32{
        0x3033, 0x0001, // EGL_SURFACE_TYPE, EGL_PBUFFER_BIT
        0x3040, 0x0040, // EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT
        0x3024, 8, // EGL_RED_SIZE
        0x3023, 8, // EGL_GREEN_SIZE
        0x3022, 8, // EGL_BLUE_SIZE
        0x3021, 8, // EGL_ALPHA_SIZE
        0x3026, 8, // EGL_STENCIL_SIZE
        0x3038, // EGL_NONE
    };
    var cfg: ?*anyopaque = null;
    var num_cfg: i32 = 0;
    if (eglChooseConfig(dpy, &cfg_attrs, &cfg, 1, &num_cfg) == 0 or num_cfg == 0 or cfg == null) return;

    const pbuf_attrs = [_]i32{
        0x3057, 320, // EGL_WIDTH
        0x3056, 200, // EGL_HEIGHT
        0x3038,
    };
    const surf = eglCreatePbufferSurface(dpy, cfg, &pbuf_attrs) orelse return;
    defer _ = eglDestroySurface(dpy, surf);

    const ctx_attrs = [_]i32{
        0x3098, 3, // EGL_CONTEXT_CLIENT_VERSION, 3
        0x3038,
    };
    const gl_ctx = eglCreateContext(dpy, cfg, null, &ctx_attrs) orelse return;
    defer _ = eglDestroyContext(dpy, gl_ctx);
    if (eglMakeCurrent(dpy, surf, surf, gl_ctx) == 0) return;
    defer _ = eglMakeCurrent(dpy, null, null, null);

    const LoaderCtx = struct {
        egl_get_proc: EglGetProcAddressFn,
        gles_handle: *anyopaque,
        egl_handle: *anyopaque,

        fn resolve(name: [*:0]const u8, raw: ?*anyopaque) callconv(.c) ?*anyopaque {
            const self: *const @This() = @ptrCast(@alignCast(raw.?));
            if (dl.dlsym(self.gles_handle, name)) |p| return p;
            if (dl.dlsym(self.egl_handle, name)) |p| return p;
            return self.egl_get_proc(name);
        }
    };
    var loader_ctx = LoaderCtx{
        .egl_get_proc = eglGetProcAddress,
        .gles_handle = gles_lib,
        .egl_handle = egl_lib,
    };
    const glReadPixels: GlReadPixelsFn = @ptrCast(@alignCast(LoaderCtx.resolve("glReadPixels", &loader_ctx) orelse return));

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .{
        .gles = .{
            .get_proc_address = LoaderCtx.resolve,
            .proc_ctx = &loader_ctx,
            .egl_display = dpy,
        },
    });
    defer engine.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const badge_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var badge_rec1 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec1.deinit();
    try badge_rec1.fillRect(badge_rect, geom.Color.hex(0x102030));
    var badge_dl1 = try badge_rec1.finish();
    defer badge_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: Seed GLES FBO + ESSL 3.00 NV12 green video quad.
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    const gl_rgba = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(gl_rgba);
    // OpenGL glReadPixels y=0 is bottom of pbuffer -> top-down y maps to `200 - 1 - y`.
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 10, 200 - 1 - 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 0, 255, 0, 255 }, 8);

    // Frame 2: Video swaps to pure red, static UI -> 0-Impeller `video_only_frames` path!
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 255, 0, 0, 255 }, 8);

    // Frame 3: 32x32 UI badge turns bright blue -> GLES dirty-tile `glBlitFramebuffer`!
    var badge_rec2 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec2.deinit();
    try badge_rec2.fillRect(badge_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var badge_dl2 = try badge_rec2.finish();
    defer badge_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl2, .local_bounds = badge_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 266, 200 - 1 - 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 255, 0, 0, 255 }, 8);
}

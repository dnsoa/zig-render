//! Native Impeller 1.4.0 GPU backend (`-Dbackend=impeller`) with dual-backend
//! `PartialPresenter` (persistent 1x UI backing + 64px-aligned dirty-tile atlas)
//! and zero-patch 5-platform `VideoPresentCompositor` (Metal `IOSurface` +
//! OpenGL ES 3.0 `EGLImage` / Windows ANGLE `IDXGIKeyedMutex`).
//!
//! Public types and signatures expose zero `c_imp.*` symbols.

const std = @import("std");
const builtin = @import("builtin");
const imp = @import("c_imp");
const geom = @import("../../core/geom.zig");
const canvas = @import("../../core/ir.zig");
const ext = @import("../../core/external_texture.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const gles_comp = @import("../gles_compositor.zig");
const color_conv = @import("../../core/color.zig");
const metal_ffi = @import("../../util/metal_ffi.zig");
const ttf = @import("../../text/ttf.zig");

const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;

extern "c" fn malloc(size: usize) ?*anyopaque;
extern "c" fn free(ptr: ?*anyopaque) void;

pub const ZrMetalCopyRegion = metal_ffi.ZrMetalCopyRegion;
pub const ZrMetalVideoQuad = metal_ffi.ZrMetalVideoQuad;
pub const formatToMetalCode = metal_ffi.formatToMetalCode;
const zrMetalPoolPush = metal_ffi.zrMetalPoolPush;
const zrMetalPoolPop = metal_ffi.zrMetalPoolPop;
const zrMetalOffscreenRelease = metal_ffi.zrMetalOffscreenRelease;
const zrMetalBackingCreate = metal_ffi.zrMetalBackingCreate;
const zrMetalBackingDestroy = metal_ffi.zrMetalBackingDestroy;
const zrMetalBackingInvalidate = metal_ffi.zrMetalBackingInvalidate;
const zrMetalBackingIsValid = metal_ffi.zrMetalBackingIsValid;
const zrMetalSeedDrawableCreate = metal_ffi.zrMetalSeedDrawableCreate;
const zrMetalSeedDrawableCreateWithPipeline = metal_ffi.zrMetalSeedDrawableCreateWithPipeline;
const zrMetalTileDrawableCreate = metal_ffi.zrMetalTileDrawableCreate;
const zrMetalTileDrawableCreateWithPipeline = metal_ffi.zrMetalTileDrawableCreateWithPipeline;
const zrMetalPresentVideoOnly = metal_ffi.zrMetalPresentVideoOnly;
const zrMetalStageIosurfaceToRgba = metal_ffi.zrMetalStageIosurfaceToRgba;

pub const metal = struct {
    pub const CopyRegion = metal_ffi.ZrMetalCopyRegion;
    pub const VideoQuad = metal_ffi.ZrMetalVideoQuad;
    pub const poolPush = metal_ffi.zrMetalPoolPush;
    pub const poolPop = metal_ffi.zrMetalPoolPop;
    pub const offscreenCreate = metal_ffi.zrMetalOffscreenCreate;
    pub const offscreenRelease = metal_ffi.zrMetalOffscreenRelease;
    pub const offscreenReadRgba = metal_ffi.zrMetalOffscreenReadRgba;
    pub const backingCreate = metal_ffi.zrMetalBackingCreate;
    pub const backingDestroy = metal_ffi.zrMetalBackingDestroy;
    pub const backingInvalidate = metal_ffi.zrMetalBackingInvalidate;
    pub const backingIsValid = metal_ffi.zrMetalBackingIsValid;
    pub const seedDrawableCreate = metal_ffi.zrMetalSeedDrawableCreate;
    pub const tileDrawableCreate = metal_ffi.zrMetalTileDrawableCreate;
    pub const presentVideoOnly = metal_ffi.zrMetalPresentVideoOnly;
    pub const stageIosurfaceToRgba = metal_ffi.zrMetalStageIosurfaceToRgba;
    pub const iosurfaceCreateNv12 = metal_ffi.zrIosurfaceCreateNv12;
    pub const iosurfaceCreateBgra = metal_ffi.zrIosurfaceCreateBgra;
    pub const iosurfaceRelease = metal_ffi.zrIosurfaceRelease;
    pub const formatCode = metal_ffi.formatToMetalCode;
    pub const convertNv12Cpu = color_conv.convertNv12ToRgbaCpu;
    pub const collectQuads = metal_ffi.collectMetalQuads;
    pub const stageExternalFrame = stageExternalFrameAsImpellerTexture;
};

fn freeMallocBlob(raw: ?*anyopaque) callconv(.c) void {
    free(raw);
}

threadlocal var active_imp_pipeline: geom.ColorPipeline = .{};
threadlocal var active_imp_engine: ?*Engine = null;

fn isNonBt709Active() bool {
    return active_imp_pipeline.primaries != .bt709 and active_imp_pipeline.primaries != .bt601;
}

fn toImpColor(c: geom.Color) imp.ImpellerColor {
    if (isNonBt709Active()) {
        const ui_pipe = geom.ColorPipeline{
            .primaries = active_imp_pipeline.primaries,
            .transfer = .srgb,
            .sdr_white_nits = active_imp_pipeline.sdr_white_nits,
            .max_headroom = 1.0,
        };
        const mapped = color_conv.mapColorToPipeline(.{ c.r, c.g, c.b }, geom.ColorSpace.srgb, ui_pipe, true);
        return .{
            .red = mapped[0],
            .green = mapped[1],
            .blue = mapped[2],
            .alpha = c.a,
            .color_space = imp.kImpellerColorSpaceSRGB,
        };
    }
    return .{
        .red = c.r,
        .green = c.g,
        .blue = c.b,
        .alpha = c.a,
        .color_space = if (c.isExtended()) imp.kImpellerColorSpaceExtendedSRGB else imp.kImpellerColorSpaceSRGB,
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

fn hookTypoCreate(_: std.mem.Allocator) ?*anyopaque {
    return typoCreate();
}

pub const canvas_hooks: canvas.CanvasHooks = .{
    .typo_create = hookTypoCreate,
    .typo_release = typoRelease,
    .typo_register_font = typoRegisterFont,
    .typo_register_font_ex = typoRegisterFontEx,
    .paragraph_build = paragraphBuild,
    .path_create = pathCreate,
    .path_release = pathRelease,
    .dl_try_build_static = displayListTryBuildStatic,
    .dl_release = displayListRelease,
};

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
    var ownership_transferred = false;
    errdefer if (!ownership_transferred) free(blob_raw);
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
    // Impeller always invokes `mapping.on_release` exactly once, even when registration returns false.
    ownership_transferred = true;
    if (!imp.ImpellerTypographyContextRegisterFont(typo, &mapping, blob_raw, alias_z)) {
        return error.InvalidFontData;
    }
}

const ImpFontReleaseBox = struct {
    on_release: canvas.FontBufferReleaseFn,
    ctx: ?*anyopaque,
    bytes: []const u8,
};

fn impFontReleaseTrampoline(user_data: ?*anyopaque) callconv(.c) void {
    const raw = user_data orelse return;
    const box: *ImpFontReleaseBox = @ptrCast(@alignCast(raw));
    const cb = box.on_release;
    const ctx = box.ctx;
    const bytes = box.bytes;
    free(raw);
    cb(ctx, bytes);
}

pub fn typoRegisterFontEx(
    raw_typo: ?*anyopaque,
    font_bytes: []const u8,
    on_release: ?canvas.FontBufferReleaseFn,
    release_ctx: ?*anyopaque,
    opts: canvas.MemoryFontOptions,
    resolved_family_buf: *[256]u8,
) ![]const u8 {
    var released = false;
    errdefer if (!released) {
        if (on_release) |cb| cb(release_ctx, font_bytes);
    };

    const typo: imp.ImpellerTypographyContext = @ptrCast(raw_typo orelse return error.TypographyUnavailable);
    if (font_bytes.len == 0) return error.InvalidFontData;

    const alias_override: ?[]const u8 = if (opts.family_alias) |a| (if (a.len > 0) a else null) else null;
    const fam: []const u8 = if (alias_override) |a| a else blk: {
        const meta = try ttf.TtfFont.parseFaceMeta(font_bytes, opts.face_index orelse 0);
        if (meta.family().len == 0) return error.InvalidFontData;
        const n = @min(meta.family().len, resolved_family_buf.len);
        @memcpy(resolved_family_buf[0..n], meta.family()[0..n]);
        break :blk resolved_family_buf[0..n];
    };
    const out_len = @min(fam.len, resolved_family_buf.len);
    if (alias_override != null) {
        @memcpy(resolved_family_buf[0..out_len], fam[0..out_len]);
    }

    var alias_stack: [256]u8 = undefined;
    var alias_heap: ?[:0]u8 = null;
    defer if (alias_heap) |h| std.heap.page_allocator.free(h);
    const alias_z: [*:0]const u8 = if (fam.len + 1 <= alias_stack.len) blk: {
        @memcpy(alias_stack[0..fam.len], fam);
        alias_stack[fam.len] = 0;
        break :blk alias_stack[0..fam.len :0].ptr;
    } else blk: {
        const duped = try std.heap.page_allocator.dupeSentinel(u8, fam, 0);
        alias_heap = duped;
        break :blk duped.ptr;
    };

    if (on_release) |cb| {
        const box_raw = malloc(@sizeOf(ImpFontReleaseBox)) orelse return error.OutOfMemory;
        const box: *ImpFontReleaseBox = @ptrCast(@alignCast(box_raw));
        box.* = .{ .on_release = cb, .ctx = release_ctx, .bytes = font_bytes };
        const mapping = imp.ImpellerMapping{
            .data = font_bytes.ptr,
            .length = font_bytes.len,
            .on_release = impFontReleaseTrampoline,
        };
        // Impeller always invokes `mapping.on_release` exactly once, even when registration returns false.
        // `impFontReleaseTrampoline` frees `box_raw` and invokes `cb(release_ctx, font_bytes)`.
        released = true;
        if (!imp.ImpellerTypographyContextRegisterFont(typo, &mapping, box_raw, alias_z)) {
            return error.InvalidFontData;
        }
    } else {
        try typoRegisterFont(raw_typo, font_bytes, fam);
    }
    return resolved_family_buf[0..out_len];
}

const Utf16Cursor = struct {
    text: []const u8,
    byte_pos: usize = 0,
    cu_pos: usize = 0,

    fn byteAt(self: *Utf16Cursor, target_cu: usize) usize {
        if (target_cu == 0 or self.text.len == 0) {
            self.byte_pos = 0;
            self.cu_pos = 0;
            return 0;
        }
        if (target_cu < self.cu_pos) {
            self.byte_pos = 0;
            self.cu_pos = 0;
        }
        while (self.byte_pos < self.text.len and self.cu_pos < target_cu) {
            const seq_len = std.unicode.utf8ByteSequenceLength(self.text[self.byte_pos]) catch 1;
            const next_i = @min(self.byte_pos + seq_len, self.text.len);
            const cp = std.unicode.utf8Decode(self.text[self.byte_pos..next_i]) catch 0xFFFD;
            const cu_step: usize = if (cp >= 0x10000) 2 else 1;
            if (self.cu_pos + cu_step > target_cu) return self.byte_pos;
            self.cu_pos += cu_step;
            self.byte_pos = next_i;
        }
        return self.byte_pos;
    }
};

fn utf16ToUtf8Byte(utf8_text: []const u8, target_cu: usize) usize {
    var cur = Utf16Cursor{ .text = utf8_text };
    return cur.byteAt(target_cu);
}

fn applyTextStyleToImpeller(
    ps: imp.ImpellerParagraphStyle,
    fg_paint: imp.ImpellerPaint,
    st: canvas.TextStyle,
    para_style: canvas.ParagraphStyle,
    resolved_base_dir: canvas.TextDirection,
) void {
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
    const eff_align = para_style.text_align orelse st.text_align;
    const align_imp: imp.ImpellerTextAlignment = switch (eff_align) {
        .left => imp.kImpellerTextAlignmentLeft,
        .center => imp.kImpellerTextAlignmentCenter,
        .right => imp.kImpellerTextAlignmentRight,
        .justify => imp.kImpellerTextAlignmentJustify,
        .start => imp.kImpellerTextAlignmentStart,
        .end => imp.kImpellerTextAlignmentEnd,
    };
    imp.ImpellerParagraphStyleSetTextAlignment(ps, align_imp);
    imp.ImpellerParagraphStyleSetTextDirection(
        ps,
        if (resolved_base_dir == .rtl) imp.kImpellerTextDirectionRTL else imp.kImpellerTextDirectionLTR,
    );

    var dec_types: c_int = imp.kImpellerTextDecorationTypeNone;
    if (st.decoration.underline) dec_types |= imp.kImpellerTextDecorationTypeUnderline;
    if (st.decoration.overline) dec_types |= imp.kImpellerTextDecorationTypeOverline;
    if (st.decoration.line_through) dec_types |= imp.kImpellerTextDecorationTypeLineThrough;
    const dec_style: imp.ImpellerTextDecorationStyle = switch (st.decoration_style) {
        .solid => imp.kImpellerTextDecorationStyleSolid,
        .double => imp.kImpellerTextDecorationStyleDouble,
        .dotted => imp.kImpellerTextDecorationStyleDotted,
        .dashed => imp.kImpellerTextDecorationStyleDashed,
        .wavy => imp.kImpellerTextDecorationStyleWavy,
    };
    const dec = imp.ImpellerTextDecoration{
        .types = dec_types,
        .color = toImpColor(st.decoration_color orelse st.color),
        .style = dec_style,
        .thickness_multiplier = @max(0.0, st.decoration_thickness_multiplier),
    };
    imp.ImpellerParagraphStyleSetTextDecoration(ps, &dec);

    const eff_loc = if (st.locale.len > 0) st.locale else para_style.locale;
    if (eff_loc.len > 0 and eff_loc.len < 63) {
        var loc_buf: [64]u8 = undefined;
        @memcpy(loc_buf[0..eff_loc.len], eff_loc);
        loc_buf[eff_loc.len] = 0;
        imp.ImpellerParagraphStyleSetLocale(ps, loc_buf[0..eff_loc.len :0].ptr);
    } else {
        imp.ImpellerParagraphStyleSetLocale(ps, "");
    }

    if (para_style.max_lines) |ml| {
        if (ml > 0) {
            imp.ImpellerParagraphStyleSetMaxLines(ps, ml);
            if (para_style.ellipsis.len < 63) {
                var ell_buf: [64]u8 = undefined;
                @memcpy(ell_buf[0..para_style.ellipsis.len], para_style.ellipsis);
                ell_buf[para_style.ellipsis.len] = 0;
                imp.ImpellerParagraphStyleSetEllipsis(ps, ell_buf[0..para_style.ellipsis.len :0].ptr);
            }
        }
    }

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
    para_style: canvas.ParagraphStyle,
    span_ops: []const canvas.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !canvas.Paragraph {
    const typo: imp.ImpellerTypographyContext = @ptrCast(raw_typo);
    const resolved_base_dir = canvas.resolveBaseDirection(para_style.base_direction, full_text);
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
                applyTextStyleToImpeller(ps, fg_paint, st, para_style, resolved_base_dir);
                imp.ImpellerParagraphBuilderPushStyle(pb, ps);
                pushed_depth += 1;
            },
            .pop => {
                if (pushed_depth > 0) {
                    imp.ImpellerParagraphBuilderPopStyle(pb);
                    pushed_depth -= 1;
                }
            },
            .placeholder => {
                if (pushed_depth == 0 and !auto_default) {
                    applyTextStyleToImpeller(ps, fg_paint, .{}, para_style, resolved_base_dir);
                    imp.ImpellerParagraphBuilderPushStyle(pb, ps);
                    pushed_depth += 1;
                    auto_default = true;
                }
                // Impeller 1.4.0 C API lacks AddPlaceholder; emit 1 UTF-16 space matching U+FFFC.
                imp.ImpellerParagraphBuilderAddText(pb, " ", 1);
            },
            .text => |slice_info| {
                if (pushed_depth == 0 and !auto_default) {
                    applyTextStyleToImpeller(ps, fg_paint, .{}, para_style, resolved_base_dir);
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
        applyTextStyleToImpeller(ps, fg_paint, .{}, para_style, resolved_base_dir);
        imp.ImpellerParagraphBuilderPushStyle(pb, ps);
    }

    const layout_w: f32 = if (std.math.isFinite(max_width) and max_width > 0) max_width else 1.0e7;
    const para = imp.ImpellerParagraphBuilderBuildParagraphNew(pb, layout_w) orelse return error.OutOfMemory;
    errdefer imp.ImpellerParagraphRelease(para);

    const owned_text = try gpa.dupe(u8, full_text);
    errdefer gpa.free(owned_text);

    const line_count = imp.ImpellerParagraphGetLineCount(para);
    const total_h = imp.ImpellerParagraphGetHeight(para);
    const min_intr = imp.ImpellerParagraphGetMinIntrinsicWidth(para);
    const max_intr = imp.ImpellerParagraphGetMaxIntrinsicWidth(para);
    const longest = imp.ImpellerParagraphGetLongestLineWidth(para);
    const alpha_base = imp.ImpellerParagraphGetAlphabeticBaseline(para);

    var lines_buf = try gpa.alloc(canvas.LineMetric, @max(@as(usize, 1), line_count));
    errdefer gpa.free(lines_buf);

    const imp_lm_opt = if (line_count > 0) imp.ImpellerParagraphGetLineMetrics(para) else null;
    if (line_count > 0) {
        // Borrowed handle owned by `para` — never call ImpellerLineMetricsRelease.
        if (imp_lm_opt) |lm| {
            var line_cursor = Utf16Cursor{ .text = owned_text };
            var y_acc: f32 = 0;
            var li: usize = 0;
            while (li < line_count) : (li += 1) {
                const cu_s = imp.ImpellerLineMetricsGetCodeUnitStartIndex(lm, li);
                const cu_e = imp.ImpellerLineMetricsGetCodeUnitEndIndex(lm, li);
                const raw_left = imp.ImpellerLineMetricsGetLeft(lm, li);
                const lh: f32 = @floatCast(imp.ImpellerLineMetricsGetHeight(lm, li));
                const raw_base: f32 = @floatCast(imp.ImpellerLineMetricsGetBaseline(lm, li));
                const asc: f32 = @floatCast(imp.ImpellerLineMetricsGetAscent(lm, li));
                const rel_base = if (raw_base >= y_acc and raw_base <= y_acc + lh + 1.0) raw_base - y_acc else asc;
                y_acc += lh;
                lines_buf[li] = .{
                    .start_byte = line_cursor.byteAt(cu_s),
                    .end_byte = line_cursor.byteAt(cu_e),
                    .left = if (std.math.isFinite(raw_left)) @floatCast(raw_left) else 0,
                    .width = @floatCast(imp.ImpellerLineMetricsGetWidth(lm, li)),
                    .height = lh,
                    .baseline = rel_base,
                    .ascent = asc,
                    .descent = @floatCast(imp.ImpellerLineMetricsGetDescent(lm, li)),
                    .is_hard_break = imp.ImpellerLineMetricsIsHardbreak(lm, li),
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

    var clusters_list: std.ArrayListUnmanaged(canvas.ClusterRecord) = .empty;
    defer clusters_list.deinit(gpa);
    var did_exceed_max_lines = false;

    if (owned_text.len > 0) {
        try clusters_list.ensureTotalCapacity(gpa, @min(owned_text.len, 1024));
        var cl_cursor = Utf16Cursor{ .text = owned_text };
        var utf8_pos: usize = 0;
        var cu_pos: usize = 0;
        var cur_li: usize = 0;
        var prev_end: usize = 0;

        while (utf8_pos < owned_text.len) {
            while (cur_li + 1 < lines_buf.len and utf8_pos >= lines_buf[cur_li + 1].start_byte and
                !(utf8_pos == lines_buf[cur_li].end_byte and lines_buf[cur_li].is_hard_break and
                    (owned_text[utf8_pos] == '\n' or (owned_text[utf8_pos] == '\r' and utf8_pos + 1 < owned_text.len and owned_text[utf8_pos + 1] == '\n'))))
            {
                cur_li += 1;
            }

            const is_crlf = owned_text[utf8_pos] == '\r' and utf8_pos + 1 < owned_text.len and owned_text[utf8_pos + 1] == '\n';
            if (is_crlf or owned_text[utf8_pos] == '\n') {
                const brk_len: usize = if (is_crlf) 2 else 1;
                const lm = lines_buf[cur_li];
                if (utf8_pos >= prev_end) {
                    try clusters_list.append(gpa, .{
                        .utf8_start = @intCast(utf8_pos),
                        .utf8_end = @intCast(utf8_pos + brk_len),
                        .line_idx = @intCast(cur_li),
                        .visual_x = lm.left + lm.width,
                        .advance = 0,
                        .ascent = lm.ascent,
                        .descent = lm.descent,
                        .flags = .{ .is_hard_break = true },
                    });
                    prev_end = utf8_pos + brk_len;
                }
                utf8_pos += brk_len;
                cu_pos += brk_len;
                continue;
            }

            const seq = std.unicode.utf8ByteSequenceLength(owned_text[utf8_pos]) catch 1;
            const cp_end = @min(utf8_pos + seq, owned_text.len);
            const cp = std.unicode.utf8Decode(owned_text[utf8_pos..cp_end]) catch 0xFFFD;
            const cp_cu: usize = if (cp >= 0x10000) 2 else 1;

            if (imp.ImpellerParagraphCreateGlyphInfoAtCodeUnitIndexNew(para, cu_pos)) |gi| {
                defer imp.ImpellerGlyphInfoRelease(gi);
                if (imp.ImpellerGlyphInfoIsEllipsis(gi)) did_exceed_max_lines = true;
                var bounds: imp.ImpellerRect = undefined;
                imp.ImpellerGlyphInfoGetGraphemeClusterBounds(gi, &bounds);
                const cu_b = imp.ImpellerGlyphInfoGetGraphemeClusterCodeUnitRangeBegin(gi);
                const cu_e = imp.ImpellerGlyphInfoGetGraphemeClusterCodeUnitRangeEnd(gi);
                const dir = imp.ImpellerGlyphInfoGetTextDirection(gi);

                const raw_u8_b = if (cu_b == cu_pos) utf8_pos else cl_cursor.byteAt(cu_b);
                const u8_b = @max(prev_end, raw_u8_b);
                if (cu_e >= cu_pos and cl_cursor.cu_pos < cu_pos) {
                    cl_cursor.byte_pos = utf8_pos;
                    cl_cursor.cu_pos = cu_pos;
                }
                const u8_e = cl_cursor.byteAt(cu_e);
                const lm = lines_buf[cur_li];
                const is_tws = if (imp_lm_opt) |ilm|
                    cu_pos >= imp.ImpellerLineMetricsGetCodeUnitEndIndexExcludingWhitespace(ilm, cur_li) and
                        cu_pos < imp.ImpellerLineMetricsGetCodeUnitEndIndex(ilm, cur_li)
                else
                    false;

                if (u8_e > u8_b) {
                    const vis_x = if (std.math.isFinite(bounds.x)) bounds.x else lm.left;
                    const adv = if (is_tws) @as(f32, 0) else if (std.math.isFinite(bounds.width)) @max(@as(f32, 0), bounds.width) else 0;
                    try clusters_list.append(gpa, .{
                        .utf8_start = @intCast(u8_b),
                        .utf8_end = @intCast(u8_e),
                        .line_idx = @intCast(cur_li),
                        .visual_x = vis_x,
                        .advance = adv,
                        .ascent = lm.ascent,
                        .descent = lm.descent,
                        .bidi_level = if (dir == imp.kImpellerTextDirectionRTL) 1 else 0,
                        .flags = .{ .is_trailing_ws = is_tws },
                    });
                    prev_end = u8_e;
                }

                const next_cu = @max(cu_pos + cp_cu, cu_e);
                const next_u8 = @max(cp_end, cl_cursor.byteAt(next_cu));
                cu_pos = next_cu;
                utf8_pos = next_u8;
            } else {
                const lm = lines_buf[cur_li];
                if (cp_end > prev_end) {
                    try clusters_list.append(gpa, .{
                        .utf8_start = @intCast(utf8_pos),
                        .utf8_end = @intCast(cp_end),
                        .line_idx = @intCast(cur_li),
                        .visual_x = lm.left + lm.width,
                        .advance = 0,
                        .ascent = lm.ascent,
                        .descent = lm.descent,
                    });
                    prev_end = cp_end;
                }
                utf8_pos = cp_end;
                cu_pos += cp_cu;
            }
        }
    }

    const owned_clusters = try clusters_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_clusters);

    // Impeller `CreateGlyphInfoAtCodeUnitIndexNew` reports run-relative/stale `bounds.x`,
    // while `bounds.width` and `ImpellerLineMetricsGetLeft` are exact; reconstruct visual X per line.
    reconstructLineVisualX(owned_clusters, lines_buf, resolved_base_dir);

    if (!did_exceed_max_lines) {
        if (para_style.max_lines) |ml| {
            if (ml > 0 and line_count >= ml and lines_buf[lines_buf.len - 1].end_byte < owned_text.len) {
                did_exceed_max_lines = true;
            }
        }
    }

    const inner = try gpa.create(canvas.Paragraph.Inner);
    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = lines_buf,
        .clusters = owned_clusters,
        .base_direction = resolved_base_dir,
        .avg_advance = max_font_size * 0.55,
        .native_para = @ptrCast(para),
        .native_release = paragraphRelease,
        .native_hit_test = paragraphHitTestByteOnLine,
        .metrics = .{
            .width = if (std.math.isFinite(max_width) and max_width > 0) max_width else max_intr,
            .min_intrinsic_width = if (std.math.isFinite(min_intr)) min_intr else 0,
            .max_intrinsic_width = max_intr,
            .height = total_h,
            .alphabetic_baseline = alpha_base,
            .longest_line_width = longest,
            .line_count = @intCast(lines_buf.len),
            .did_exceed_max_lines = did_exceed_max_lines,
        },
    };
    return .{ .inner = inner };
}

pub fn paragraphRelease(raw: ?*anyopaque) void {
    if (raw) |p| imp.ImpellerParagraphRelease(@ptrCast(p));
}

pub fn reconstructLineVisualX(
    owned_clusters: []canvas.ClusterRecord,
    lines_buf: []const canvas.LineMetric,
    base_dir: canvas.TextDirection,
) void {
    var ci: usize = 0;
    while (ci < owned_clusters.len) {
        const li = owned_clusters[ci].line_idx;
        const line_start = ci;
        while (ci < owned_clusters.len and owned_clusters[ci].line_idx == li) : (ci += 1) {}
        const line_slice = owned_clusters[line_start..ci];
        const line_left = if (li < lines_buf.len) lines_buf[li].left else 0;

        if (base_dir != .rtl) {
            var pen_x = line_left;
            var ri: usize = 0;
            while (ri < line_slice.len) {
                if (line_slice[ri].flags.is_hard_break or line_slice[ri].flags.is_trailing_ws) {
                    line_slice[ri].visual_x = pen_x;
                    ri += 1;
                    continue;
                }
                const run_rtl = line_slice[ri].isRtl();
                const run_start = ri;
                var run_w: f32 = 0;
                while (ri < line_slice.len and
                    !line_slice[ri].flags.is_hard_break and
                    !line_slice[ri].flags.is_trailing_ws and
                    line_slice[ri].isRtl() == run_rtl) : (ri += 1)
                {
                    run_w += line_slice[ri].advance;
                }
                if (!run_rtl) {
                    for (line_slice[run_start..ri]) |*c| {
                        c.visual_x = pen_x;
                        pen_x += c.advance;
                    }
                } else {
                    var rtl_x = pen_x + run_w;
                    for (line_slice[run_start..ri]) |*c| {
                        rtl_x -= c.advance;
                        c.visual_x = rtl_x;
                    }
                    pen_x += run_w;
                }
            }
        } else {
            // RTL base direction (UAX #9 L2): logical runs progress right-to-left from line_left + total_vis_w.
            var total_vis_w: f32 = 0;
            for (line_slice) |c| {
                if (!c.flags.is_hard_break and !c.flags.is_trailing_ws) {
                    total_vis_w += c.advance;
                }
            }
            var pen_right = line_left + total_vis_w;
            var ri: usize = 0;
            while (ri < line_slice.len) {
                if (line_slice[ri].flags.is_hard_break or line_slice[ri].flags.is_trailing_ws) {
                    line_slice[ri].visual_x = line_left;
                    ri += 1;
                    continue;
                }
                const run_rtl = line_slice[ri].isRtl();
                const run_start = ri;
                var run_w: f32 = 0;
                while (ri < line_slice.len and
                    !line_slice[ri].flags.is_hard_break and
                    !line_slice[ri].flags.is_trailing_ws and
                    line_slice[ri].isRtl() == run_rtl) : (ri += 1)
                {
                    run_w += line_slice[ri].advance;
                }
                const run_left = pen_right - run_w;
                if (run_rtl) {
                    var rtl_x = pen_right;
                    for (line_slice[run_start..ri]) |*c| {
                        rtl_x -= c.advance;
                        c.visual_x = rtl_x;
                    }
                } else {
                    var ltr_x = run_left;
                    for (line_slice[run_start..ri]) |*c| {
                        c.visual_x = ltr_x;
                        ltr_x += c.advance;
                    }
                }
                pen_right = run_left;
            }
        }
    }
}

test "reconstructLineVisualX: RTL base direction lays out [second RTL] [123] [first RTL] per UAX #9 L2" {
    const lines = [_]canvas.LineMetric{.{
        .start_byte = 0,
        .end_byte = 9,
        .left = 10.0,
        .width = 50.0,
        .height = 20.0,
        .baseline = 16.0,
        .ascent = 16.0,
        .descent = 4.0,
    }};
    var clusters = [_]canvas.ClusterRecord{
        .{ .utf8_start = 0, .utf8_end = 2, .line_idx = 0, .visual_x = 0, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 1 }, // RTL 1
        .{ .utf8_start = 2, .utf8_end = 3, .line_idx = 0, .visual_x = 0, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 2 }, // '1'
        .{ .utf8_start = 3, .utf8_end = 4, .line_idx = 0, .visual_x = 0, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 2 }, // '2'
        .{ .utf8_start = 4, .utf8_end = 6, .line_idx = 0, .visual_x = 0, .advance = 20, .ascent = 16, .descent = 4, .bidi_level = 1 }, // RTL 2
    };
    reconstructLineVisualX(&clusters, &lines, .rtl);
    // Visual left->right: RTL2 [10..30), '1' [30..40), '2' [40..50), RTL1 [50..60)
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), clusters[0].visual_x, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), clusters[1].visual_x, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), clusters[2].visual_x, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), clusters[3].visual_x, 1e-4);
}

test "typoRegisterFontEx: invalid font invokes on_release exactly once (with alias and null alias)" {
    const raw_typo = typoCreate() orelse return error.SkipZigTest;
    defer typoRelease(raw_typo);

    const Counter = struct {
        calls: usize = 0,
        fn onRelease(ctx: ?*anyopaque, _: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
        }
    };

    var resolved_buf: [256]u8 = undefined;

    var c1 = Counter{};
    try std.testing.expectError(
        error.InvalidFontData,
        typoRegisterFontEx(raw_typo, "not-a-valid-font", Counter.onRelease, &c1, .{ .family_alias = "bad-alias" }, &resolved_buf),
    );
    try std.testing.expectEqual(@as(usize, 1), c1.calls);

    var c2 = Counter{};
    try std.testing.expectError(
        error.InvalidFontData,
        typoRegisterFontEx(raw_typo, "not-a-valid-font", Counter.onRelease, &c2, .{ .family_alias = null }, &resolved_buf),
    );
    try std.testing.expectEqual(@as(usize, 1), c2.calls);
}

test "Utf16Cursor: monotonic advance, surrogate pairs, CJK, and backward reset" {
    // "a" (1B, 1cu), "中" (3B, 1cu), "😀" (4B, 2cu), "z" (1B, 1cu) => total 9B, 5cu
    const s = "a中😀z";
    var cur = Utf16Cursor{ .text = s };
    try std.testing.expectEqual(@as(usize, 0), cur.byteAt(0));
    try std.testing.expectEqual(@as(usize, 1), cur.byteAt(1));
    try std.testing.expectEqual(@as(usize, 4), cur.byteAt(2));
    // Mid-surrogate-pair clamps to start of emoji codepoint.
    try std.testing.expectEqual(@as(usize, 4), cur.byteAt(3));
    try std.testing.expectEqual(@as(usize, 8), cur.byteAt(4));
    try std.testing.expectEqual(@as(usize, 9), cur.byteAt(5));
    // Past-end clamps to len.
    try std.testing.expectEqual(@as(usize, 9), cur.byteAt(99));
    // Backward reset.
    try std.testing.expectEqual(@as(usize, 1), cur.byteAt(1));
    try std.testing.expectEqual(@as(usize, 8), cur.byteAt(4));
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

pub fn pathCreate(ops: []const canvas.PathOp, fill_rule: geom.FillRule, io_bounds: *geom.Rect) !?*anyopaque {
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

    const imp_fill: imp.ImpellerFillType = if (fill_rule == .even_odd) imp.kImpellerFillTypeOdd else imp.kImpellerFillTypeNonZero;
    const path = imp.ImpellerPathBuilderTakePathNew(pb, imp_fill) orelse return error.OutOfMemory;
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
    dash_intervals: []const f32,
    aux: *const canvas.DisplayListAux,
) ?*anyopaque {
    for (ops) |op| {
        switch (op) {
            .draw_external_texture => return null,
            .draw_vertices => return null,
            .draw_texture => |dt| {
                const ti = dt.tex.inner orelse return null;
                if (ti.getNativeTex() == null) return null;
            },
            .draw_display_list => |dd| {
                const ci = dd.child.inner orelse return null;
                if (ci.native_dl == null) return null;
            },
            else => {},
        }
    }
    const dl = buildImpellerDisplayList(null, null, 0, 0, cull_bounds, ops, grad_stops, dash_intervals, aux) orelse return null;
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
    if (bf.blur_sigma <= 0.01 and bf.tint.a <= 0.001 and bf.color_filter == null) return;

    const op = std.math.clamp(bf.opacity, 0.0, 1.0);
    var r = toImpRect(bf.rect);

    imp.ImpellerDisplayListBuilderSave(b);
    if (bf.radii.isZero()) {
        imp.ImpellerDisplayListBuilderClipRect(b, &r, imp.kImpellerClipOperationIntersect);
    } else {
        var ir = toImpRadii(bf.radii);
        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &r, &ir, imp.kImpellerClipOperationIntersect);
    }

    if (bf.blur_sigma > 0.01 or bf.color_filter != null) {
        // Impeller-only workaround: elides identity Matrix/0-sigma filters; 0.05 captures backdrop but may slightly soften 1px hairlines at 1x.
        const eff_sigma = if (bf.blur_sigma > 0.01) bf.blur_sigma else 0.05;
        const img_f = imp.ImpellerImageFilterCreateBlurNew(eff_sigma, eff_sigma, imp.kImpellerTileModeClamp);
        if (img_f) |f_handle| {
            defer imp.ImpellerImageFilterRelease(f_handle);
            var layer_paint: imp.ImpellerPaint = null;
            var icf_owned: imp.ImpellerColorFilter = null;
            if (op < 0.999 or bf.color_filter != null) {
                if (imp.ImpellerPaintNew()) |lp| {
                    if (op < 0.999) {
                        var lc = toImpColor(geom.Color.rgba(1, 1, 1, op));
                        imp.ImpellerPaintSetColor(lp, &lc);
                    }
                    if (bf.color_filter) |cf| {
                        if (createImpColorFilter(cf)) |icf| {
                            icf_owned = icf;
                            imp.ImpellerPaintSetColorFilter(lp, icf);
                        }
                    }
                    layer_paint = lp;
                }
            }
            defer if (icf_owned != null) imp.ImpellerColorFilterRelease(icf_owned);
            defer if (layer_paint != null) imp.ImpellerPaintRelease(layer_paint);

            imp.ImpellerDisplayListBuilderSaveLayer(b, &r, layer_paint, f_handle);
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
            if (bf.radii.isZero()) {
                imp.ImpellerDisplayListBuilderDrawRect(b, &r, tp);
            } else {
                var ir = toImpRadii(bf.radii);
                imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, tp);
            }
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

pub const convertNv12ToRgbaCpu = color_conv.convertNv12ToRgbaCpu;

fn stageExternalSubRectAsImpellerTexture(
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
    raw_sub: color_conv.SubRect,
) imp.ImpellerTexture {
    if (frame.width == 0 or frame.height == 0) return null;
    const sub = raw_sub.clampTo(frame.width, frame.height);
    if (sub.w == 0 or sub.h == 0) return null;

    const px_count = std.math.mul(usize, sub.w, sub.h) catch return null;
    const byte_len = std.math.mul(usize, px_count, 4) catch return null;

    const blob_raw = malloc(byte_len) orelse return null;
    const dst: []u8 = @as([*]u8, @ptrCast(blob_raw))[0..byte_len];

    const sdr_pipe = geom.ColorPipeline{
        .primaries = active_imp_pipeline.primaries,
        .transfer = .srgb,
        .sdr_white_nits = active_imp_pipeline.sdr_white_nits,
        .max_headroom = 1.0,
    };

    var staged_ok = false;
    switch (frame.buffer) {
        .iosurface => |ios| {
            if (comptime is_apple_metal) {
                staged_ok = metal_ffi.stageIosurfaceSubRect(ios.surface, ios.format, frame.color_space, sdr_pipe, sub, dst);
                if (!staged_ok and sub.x == 0 and sub.y == 0 and sub.w == frame.width and sub.h == frame.height) {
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
            }
        },
        .cpu => |cpu| {
            staged_ok = color_conv.stageCpuSubRectToRgba(cpu, frame.color_space, sdr_pipe, frame.width, frame.height, sub, dst);
        },
        .dmabuf, .dxgi_shared, .ahardware_buffer => {
            if (active_imp_engine) |eng| {
                if (eng.mode == .gles and eng.gl_procs != null) {
                    staged_ok = eng.gles_video.stageExternalSubRect(
                        eng.gl_procs.?,
                        eng.egl_procs,
                        eng.egl_display,
                        frame,
                        sub,
                        sdr_pipe,
                        false,
                        dst,
                    );
                }
            }
        },
    }

    if (!staged_ok) {
        free(blob_raw);
        return null;
    }

    const desc = imp.ImpellerTextureDescriptor{
        .pixel_format = imp.kImpellerPixelFormatRGBA8888,
        .size = .{ .width = @intCast(sub.w), .height = @intCast(sub.h) },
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

fn stageExternalFrameAsImpellerTexture(
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
) imp.ImpellerTexture {
    return stageExternalSubRectAsImpellerTexture(
        ctx,
        frame,
        .{ .x = 0, .y = 0, .w = frame.width, .h = frame.height },
    );
}

fn rotationQuarters(rot: geom.Rotation) u2 {
    return switch (rot) {
        .r0 => 0,
        .r90 => 1,
        .r180 => 2,
        .r270 => 3,
    };
}

fn stageExternalAlphaAsImpellerTexture(
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
    cmd: canvas.ExternalTextureCommand,
    out_w: *u32,
    out_h: *u32,
) imp.ImpellerTexture {
    if (frame.width == 0 or frame.height == 0 or cmd.alpha_layout == .none) return null;
    const rects = cmd.alpha_layout.resolveRects(cmd.rgb_rect_norm, cmd.alpha_rect_norm);
    const out_sz = color_conv.computeAlphaOutputSize(frame.width, frame.height, cmd.alpha_layout, rects.rgb);
    if (out_sz.w == 0 or out_sz.h == 0) return null;
    const px = std.math.mul(usize, out_sz.w, out_sz.h) catch return null;
    const byte_len = std.math.mul(usize, px, 4) catch return null;
    const blob_raw = malloc(byte_len) orelse return null;
    const dst: []u8 = @as([*]u8, @ptrCast(blob_raw))[0..byte_len];
    const sdr_pipe: geom.ColorPipeline = .{};

    var ok = false;
    switch (frame.buffer) {
        .cpu => |cpu| {
            ok = color_conv.stageCpuPlanesWithAlphaToPremulRgba(cpu, frame.color_space, sdr_pipe, frame.width, frame.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst);
        },
        .iosurface => |ios| {
            if (comptime is_apple_metal) {
                var locked: metal_ffi.ZrLockedIosurface = .{};
                if (metal_ffi.zrIosurfaceLockPlanes(ios.surface, &locked) != 0) {
                    defer metal_ffi.zrIosurfaceUnlockPlanes(ios.surface);
                    if (locked.plane0) |p0| {
                        const len0 = @as(usize, locked.stride0) * @as(usize, locked.height);
                        var planes: [2][]const u8 = .{ p0[0..len0], &.{} };
                        var valid = true;
                        if (locked.plane_count >= 2) {
                            if (locked.plane1) |p1| {
                                const uv_h = (locked.height + 1) / 2;
                                planes[1] = p1[0 .. @as(usize, locked.stride1) * @as(usize, uv_h)];
                            } else valid = false;
                        }
                        if (valid) {
                            const cpu = ext.CpuPlanes{
                                .format = ios.format,
                                .planes = planes,
                                .strides = .{ locked.stride0, locked.stride1 },
                            };
                            ok = color_conv.stageCpuPlanesWithAlphaToPremulRgba(cpu, frame.color_space, sdr_pipe, locked.width, locked.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst);
                        }
                    }
                }
            }
        },
        .dxgi_shared, .dmabuf, .ahardware_buffer => {},
    }
    if (!ok) {
        free(blob_raw);
        return null;
    }
    const desc = imp.ImpellerTextureDescriptor{
        .pixel_format = imp.kImpellerPixelFormatRGBA8888,
        .size = .{ .width = @intCast(out_sz.w), .height = @intCast(out_sz.h) },
        .mip_count = 1,
    };
    const mapping = imp.ImpellerMapping{
        .data = dst.ptr,
        .length = byte_len,
        .on_release = freeMallocBlob,
    };
    const tex = imp.ImpellerTextureCreateWithContentsNew(ctx, &desc, &mapping, blob_raw) orelse {
        free(blob_raw);
        return null;
    };
    out_w.* = out_sz.w;
    out_h.* = out_sz.h;
    return tex;
}

fn drawInlineExternalTextureSub(
    b: imp.ImpellerDisplayListBuilder,
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
    cmd: canvas.ExternalTextureCommand,
    sub_dst_opt: ?geom.Rect,
    paint: imp.ImpellerPaint,
) void {
    if (!cmd.dst.isValid() or frame.width == 0 or frame.height == 0) return;
    const is_alpha = cmd.alpha_layout != .none;
    var tex_w = frame.width;
    var tex_h = frame.height;
    var tex: imp.ImpellerTexture = null;
    var src: imp.ImpellerRect = undefined;
    var sub_x: u32 = 0;
    var sub_y: u32 = 0;
    var crop_draw_dst = cmd.dst;

    if (is_alpha) {
        tex = stageExternalAlphaAsImpellerTexture(ctx, frame, cmd, &tex_w, &tex_h) orelse return;
        src = .{ .x = 0, .y = 0, .width = @floatFromInt(tex_w), .height = @floatFromInt(tex_h) };
    } else {
        const crop = color_conv.computeCroppedExternalSubRect(
            frame.width,
            frame.height,
            cmd.dst,
            sub_dst_opt,
            rotationQuarters(cmd.rotation),
            cmd.mirror_x,
        ) orelse return;
        tex = stageExternalSubRectAsImpellerTexture(ctx, frame, crop.sub) orelse return;
        src = .{ .x = 0, .y = 0, .width = @floatFromInt(crop.sub.w), .height = @floatFromInt(crop.sub.h) };
        sub_x = crop.sub.x;
        sub_y = crop.sub.y;
        crop_draw_dst = crop.draw_dst;
    }
    defer imp.ImpellerTextureRelease(tex);

    var alpha_paint: imp.ImpellerPaint = null;
    if (is_alpha and paint == null) {
        alpha_paint = imp.ImpellerPaintNew();
        if (alpha_paint) |ap| {
            imp.ImpellerPaintSetBlendMode(ap, toImpBlendMode(cmd.blend_mode));
        }
    }
    defer if (alpha_paint) |ap| imp.ImpellerPaintRelease(ap);
    const draw_paint: imp.ImpellerPaint = if (paint != null) paint else alpha_paint;

    const sampling: imp.ImpellerTextureSampling = if (cmd.sampling == .nearest)
        imp.kImpellerTextureSamplingNearestNeighbor
    else
        imp.kImpellerTextureSamplingLinear;

    imp.ImpellerDisplayListBuilderSave(b);
    defer imp.ImpellerDisplayListBuilderRestore(b);

    if (!is_alpha and sub_dst_opt != null) {
        var clip_r = toImpRect(crop_draw_dst);
        imp.ImpellerDisplayListBuilderClipRect(b, &clip_r, imp.kImpellerClipOperationIntersect);
    }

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
    const sx_scale = local_w / @as(f32, @floatFromInt(tex_w));
    const sy_scale = local_h / @as(f32, @floatFromInt(tex_h));
    var local_dst = imp.ImpellerRect{
        .x = -local_w * 0.5 + @as(f32, @floatFromInt(sub_x)) * sx_scale,
        .y = -local_h * 0.5 + @as(f32, @floatFromInt(sub_y)) * sy_scale,
        .width = src.width * sx_scale,
        .height = src.height * sy_scale,
    };
    imp.ImpellerDisplayListBuilderDrawTextureRect(b, tex, &src, &local_dst, sampling, draw_paint);
}

fn drawInlineExternalTexture(
    b: imp.ImpellerDisplayListBuilder,
    ctx: imp.ImpellerContext,
    frame: ext.ExternalFrame,
    cmd: canvas.ExternalTextureCommand,
    paint: imp.ImpellerPaint,
) void {
    drawInlineExternalTextureSub(b, ctx, frame, cmd, null, paint);
}

fn ensureTextureUploaded(ctx: imp.ImpellerContext, tex: canvas.Texture) imp.ImpellerTexture {
    const ti = tex.inner orelse return null;
    if (ti.getNativeTex()) |nt| return @ptrCast(nt);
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
    if (!ti.publishLazyNativeTex(@ptrCast(imp_tex), textureRelease)) {
        imp.ImpellerTextureRelease(imp_tex);
        return @ptrCast(ti.getNativeTex().?);
    }
    return imp_tex;
}

fn toImpBlendMode(mode: geom.BlendMode) imp.ImpellerBlendMode {
    return switch (mode) {
        .clear => imp.kImpellerBlendModeClear,
        .source => imp.kImpellerBlendModeSource,
        .source_over => imp.kImpellerBlendModeSourceOver,
        .destination_out => imp.kImpellerBlendModeDestinationOut,
        .plus => imp.kImpellerBlendModePlus,
        .multiply => imp.kImpellerBlendModeMultiply,
        .screen => imp.kImpellerBlendModeScreen,
        .overlay => imp.kImpellerBlendModeOverlay,
        .darken => imp.kImpellerBlendModeDarken,
        .lighten => imp.kImpellerBlendModeLighten,
        .source_in => imp.kImpellerBlendModeSourceIn,
        .source_atop => imp.kImpellerBlendModeSourceATop,
        .destination_over => imp.kImpellerBlendModeDestinationOver,
        .destination_in => imp.kImpellerBlendModeDestinationIn,
        .xor => imp.kImpellerBlendModeXor,
        .difference => imp.kImpellerBlendModeDifference,
    };
}

fn toImpStrokeCap(cap: geom.StrokeCap) imp.ImpellerStrokeCap {
    return switch (cap) {
        .butt => imp.kImpellerStrokeCapButt,
        .round => imp.kImpellerStrokeCapRound,
        .square => imp.kImpellerStrokeCapSquare,
    };
}

fn toImpStrokeJoin(join: geom.StrokeJoin) imp.ImpellerStrokeJoin {
    return switch (join) {
        .miter => imp.kImpellerStrokeJoinMiter,
        .round => imp.kImpellerStrokeJoinRound,
        .bevel => imp.kImpellerStrokeJoinBevel,
    };
}

fn createImpColorFilter(cf: geom.ColorFilter) imp.ImpellerColorFilter {
    return switch (cf) {
        .matrix => |m| blk: {
            // ColorMatrixFilterContents consumes normalized [0..1] bias offsets directly without /255 scaling.
            var cm = imp.ImpellerColorMatrix{ .m = m };
            break :blk imp.ImpellerColorFilterCreateColorMatrixNew(&cm);
        },
        .blend => |bl| blk: {
            var ic = toImpColor(bl.color);
            break :blk imp.ImpellerColorFilterCreateBlendNew(&ic, toImpBlendMode(bl.mode));
        },
    };
}

fn createImpImageFilter(imf: geom.ImageFilter) imp.ImpellerImageFilter {
    return switch (imf) {
        .blur => |bl| blk: {
            if (bl.sigma_x <= 0.01 and bl.sigma_y <= 0.01) break :blk null;
            break :blk imp.ImpellerImageFilterCreateBlurNew(
                @max(0.0, bl.sigma_x),
                @max(0.0, bl.sigma_y),
                imp.kImpellerTileModeDecal,
            );
        },
    };
}

const ImpPaintState = struct {
    blend_mode: geom.BlendMode = .source_over,
    color_filter: ?geom.ColorFilter = null,
    image_filter: ?geom.ImageFilter = null,
    extra_restores: u8 = 0,

    fn hasEffect(self: ImpPaintState) bool {
        return self.blend_mode != .source_over or self.color_filter != null or self.image_filter != null;
    }
};

fn expandForImpBlur(rect: geom.Rect, imf_opt: ?geom.ImageFilter) geom.Rect {
    if (imf_opt) |imf| switch (imf) {
        .blur => |bl| {
            const hx = if (bl.sigma_x > 0.01) @ceil(bl.sigma_x * 3.0) + 2.0 else 0.0;
            const hy = if (bl.sigma_y > 0.01) @ceil(bl.sigma_y * 3.0) + 2.0 else 0.0;
            return .{
                .x = rect.x - hx,
                .y = rect.y - hy,
                .w = rect.w + 2.0 * hx,
                .h = rect.h + 2.0 * hy,
            };
        },
    };
    return rect;
}

fn makeStyledPaint(state: ImpPaintState) imp.ImpellerPaint {
    const p = imp.ImpellerPaintNew() orelse return null;
    imp.ImpellerPaintSetBlendMode(p, toImpBlendMode(state.blend_mode));
    if (state.color_filter) |cf| {
        if (createImpColorFilter(cf)) |icf| {
            defer imp.ImpellerColorFilterRelease(icf);
            imp.ImpellerPaintSetColorFilter(p, icf);
        }
    }
    if (state.image_filter) |imf| {
        if (createImpImageFilter(imf)) |iimf| {
            defer imp.ImpellerImageFilterRelease(iimf);
            imp.ImpellerPaintSetImageFilter(p, iimf);
        }
    }
    return p;
}

fn ensureDisplayListCompiled(
    ctx: imp.ImpellerContext,
    ext_reg: ?*ext.ExternalTextureRegistry,
    window_id: u32,
    frame_seq: u64,
    dl: canvas.DisplayList,
) imp.ImpellerDisplayList {
    const d = dl.inner orelse return null;
    const non_bt709 = isNonBt709Active();
    if (!non_bt709) {
        if (d.native_dl) |nd| return @ptrCast(nd);
    }

    var has_dynamic_external = false;
    for (d.ops) |op| {
        if (op == .draw_external_texture) {
            has_dynamic_external = true;
            break;
        }
    }
    const built = buildImpellerDisplayList(
        ctx,
        ext_reg,
        window_id,
        frame_seq,
        d.cull_bounds,
        d.ops,
        d.grad_stops,
        d.dash_intervals,
        &d.aux,
    ) orelse return null;
    if (!has_dynamic_external and !non_bt709) {
        d.native_dl = @ptrCast(built);
    }
    return built;
}

fn builderMaxScale(b: imp.ImpellerDisplayListBuilder) f32 {
    var m: imp.ImpellerMatrix = undefined;
    imp.ImpellerDisplayListBuilderGetTransform(b, &m);
    const sx = @sqrt(m.m[0] * m.m[0] + m.m[1] * m.m[1]);
    const sy = @sqrt(m.m[4] * m.m[4] + m.m[5] * m.m[5]);
    return @max(@max(sx, sy), 0.25);
}

fn createImpGradientColorSource(
    grad: canvas.RecordedGradient,
    stops_off: u32,
    stops_len: u32,
    grad_stops: []const geom.GradientStop,
) imp.ImpellerColorSource {
    const end_idx = @min(@as(usize, stops_off) + @as(usize, stops_len), grad_stops.len);
    if (end_idx <= @as(usize, stops_off) + 1) return null;
    const slice = grad_stops[stops_off..end_idx];
    // Impeller C API gradient color source caps stop arrays at 16 (unlike native grad_atlas).
    const count = @min(slice.len, 16);
    var colors: [16]imp.ImpellerColor = undefined;
    var stops: [16]f32 = undefined;
    for (slice[0..count], 0..) |st, i| {
        colors[i] = toImpColor(st.color);
        stops[i] = st.offset;
    }
    return switch (grad) {
        .linear => |lg| blk: {
            var p0 = imp.ImpellerPoint{ .x = lg.start.x, .y = lg.start.y };
            var p1 = imp.ImpellerPoint{ .x = lg.end.x, .y = lg.end.y };
            break :blk imp.ImpellerColorSourceCreateLinearGradientNew(
                &p0,
                &p1,
                @intCast(count),
                &colors,
                &stops,
                imp.kImpellerTileModeClamp,
                null,
            );
        },
        .radial => |rg| blk: {
            if (rg.is_conical) {
                var c0 = imp.ImpellerPoint{ .x = rg.start_center.x, .y = rg.start_center.y };
                var c1 = imp.ImpellerPoint{ .x = rg.center.x, .y = rg.center.y };
                break :blk imp.ImpellerColorSourceCreateConicalGradientNew(
                    &c0,
                    rg.start_radius,
                    &c1,
                    rg.radius,
                    @intCast(count),
                    &colors,
                    &stops,
                    imp.kImpellerTileModeClamp,
                    null,
                );
            }
            const ry = if (rg.radius_y > 0.0) rg.radius_y else rg.radius;
            if (@abs(ry - rg.radius) > 1e-3) {
                var zero_center = imp.ImpellerPoint{ .x = 0, .y = 0 };
                var xform = imp.ImpellerMatrix{ .m = .{
                    rg.radius,   0,           0, 0,
                    0,           ry,          0, 0,
                    0,           0,           1, 0,
                    rg.center.x, rg.center.y, 0, 1,
                } };
                break :blk imp.ImpellerColorSourceCreateRadialGradientNew(
                    &zero_center,
                    1.0,
                    @intCast(count),
                    &colors,
                    &stops,
                    imp.kImpellerTileModeClamp,
                    &xform,
                );
            }
            var center = imp.ImpellerPoint{ .x = rg.center.x, .y = rg.center.y };
            break :blk imp.ImpellerColorSourceCreateRadialGradientNew(
                &center,
                rg.radius,
                @intCast(count),
                &colors,
                &stops,
                imp.kImpellerTileModeClamp,
                null,
            );
        },
        .sweep => |sg| blk: {
            var center = imp.ImpellerPoint{ .x = sg.center.x, .y = sg.center.y };
            break :blk imp.ImpellerColorSourceCreateSweepGradientNew(
                &center,
                sg.start_deg,
                sg.end_deg,
                @intCast(count),
                &colors,
                &stops,
                imp.kImpellerTileModeClamp,
                null,
            );
        },
    };
}

fn drawGradRRectOnImpeller(
    b: imp.ImpellerDisplayListBuilder,
    rrect: geom.RRect,
    cs: imp.ImpellerColorSource,
    state: ImpPaintState,
) void {
    const gp = makeStyledPaint(state) orelse return;
    defer imp.ImpellerPaintRelease(gp);
    imp.ImpellerPaintSetDrawStyle(gp, imp.kImpellerDrawStyleFill);
    imp.ImpellerPaintSetColorSource(gp, cs);

    var r = toImpRect(rrect.rect);
    if (rrect.radii.isZero()) {
        imp.ImpellerDisplayListBuilderDrawRect(b, &r, gp);
    } else {
        var ir = toImpRadii(rrect.radii);
        imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, gp);
    }
}

fn buildImpellerDisplayList(
    ctx: imp.ImpellerContext,
    ext_reg: ?*ext.ExternalTextureRegistry,
    window_id: u32,
    frame_seq: u64,
    cull_bounds: geom.Rect,
    ops: []const canvas.RecordedOp,
    grad_stops: []const geom.GradientStop,
    dash_intervals: []const f32,
    aux: *const canvas.DisplayListAux,
) imp.ImpellerDisplayList {
    var cull = toImpRect(cull_bounds);
    const cull_ptr: ?*const imp.ImpellerRect = if (cull_bounds.isValid()) &cull else null;
    const b = imp.ImpellerDisplayListBuilderNew(cull_ptr) orelse return null;
    defer imp.ImpellerDisplayListBuilderRelease(b);

    const scratch_gpa = std.heap.c_allocator;
    var state_stack: std.ArrayListUnmanaged(ImpPaintState) = .empty;
    defer state_stack.deinit(scratch_gpa);
    {
        var save_cap: usize = 0;
        for (ops) |op| {
            if (op == .save or op == .save_layer) save_cap += 1;
        }
        if (save_cap > 0) {
            state_stack.ensureTotalCapacity(scratch_gpa, save_cap) catch return null;
        }
    }
    var dashed_ops: std.ArrayListUnmanaged(canvas.PathOp) = .empty;
    defer dashed_ops.deinit(scratch_gpa);

    var base_m: imp.ImpellerMatrix = undefined;
    imp.ImpellerDisplayListBuilderGetTransform(b, &base_m);

    var cur_state = ImpPaintState{};

    for (ops) |op| {
        switch (op) {
            .save => {
                var saved = cur_state;
                saved.extra_restores = 0;
                state_stack.appendAssumeCapacity(saved);
                imp.ImpellerDisplayListBuilderSave(b);
            },
            .save_layer => |sl| {
                const sl_cf: ?geom.ColorFilter = if (sl.color_filter_idx) |idx| aux.color_filters[idx] else null;
                var saved = cur_state;
                saved.extra_restores = 0;
                const alpha = std.math.clamp(sl.opacity, 0.0, 1.0);
                const split_cf_opacity = (alpha < 0.9999 and sl_cf != null);
                const lp = makeStyledPaint(.{
                    .blend_mode = sl.blend_mode,
                    .color_filter = if (split_cf_opacity) null else sl_cf,
                    .image_filter = sl.image_filter,
                }) orelse {
                    state_stack.appendAssumeCapacity(saved);
                    cur_state = .{};
                    imp.ImpellerDisplayListBuilderSave(b);
                    continue;
                };
                defer imp.ImpellerPaintRelease(lp);
                var lc = toImpColor(geom.Color.rgba(1, 1, 1, alpha));
                imp.ImpellerPaintSetColor(lp, &lc);
                if (sl.bounds.isValid()) {
                    saved.extra_restores += 1;
                    var clip_r = toImpRect(expandForImpBlur(sl.bounds, sl.image_filter));
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderClipRect(b, &clip_r, imp.kImpellerClipOperationIntersect);
                }
                const eff_bounds = if (sl.bounds.isValid())
                    sl.bounds
                else if (cull_bounds.isValid())
                    cull_bounds
                else
                    geom.Rect{ .x = -1.0e4, .y = -1.0e4, .w = 2.0e4, .h = 2.0e4 };
                var r = toImpRect(eff_bounds);
                imp.ImpellerDisplayListBuilderSaveLayer(b, &r, lp, null);
                if (split_cf_opacity) {
                    if (makeStyledPaint(.{ .color_filter = sl_cf })) |cf_p| {
                        defer imp.ImpellerPaintRelease(cf_p);
                        imp.ImpellerDisplayListBuilderSaveLayer(b, &r, cf_p, null);
                        saved.extra_restores += 1;
                    }
                }
                state_stack.appendAssumeCapacity(saved);
                cur_state = .{};
            },
            .restore => {
                if (state_stack.items.len == 0) continue;
                const popped = state_stack.pop().?;
                var extra = popped.extra_restores;
                cur_state = popped;
                cur_state.extra_restores = 0;
                imp.ImpellerDisplayListBuilderRestore(b);
                while (extra > 0) : (extra -= 1) {
                    imp.ImpellerDisplayListBuilderRestore(b);
                }
            },
            .translate => |pt| imp.ImpellerDisplayListBuilderTranslate(b, pt.x, pt.y),
            .scale => |sc| imp.ImpellerDisplayListBuilderScale(b, sc.x, sc.y),
            .rotate_deg => |deg| imp.ImpellerDisplayListBuilderRotate(b, deg),
            .concat => |m| {
                var im = imp.ImpellerMatrix{ .m = .{
                    m.a,  m.b,  0, 0,
                    m.c,  m.d,  0, 0,
                    0,    0,    1, 0,
                    m.tx, m.ty, 0, 1,
                } };
                imp.ImpellerDisplayListBuilderTransform(b, &im);
            },
            .set_transform => |m| {
                imp.ImpellerDisplayListBuilderSetTransform(b, &base_m);
                var im = imp.ImpellerMatrix{ .m = .{
                    m.a,  m.b,  0, 0,
                    m.c,  m.d,  0, 0,
                    0,    0,    1, 0,
                    m.tx, m.ty, 0, 1,
                } };
                imp.ImpellerDisplayListBuilderTransform(b, &im);
            },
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
            .clip_path => |cp| {
                const pi = cp.path.inner orelse continue;
                var tmp_b = cp.bounds;
                const np: imp.ImpellerPath = if (pi.native_path) |raw|
                    @ptrCast(raw)
                else
                    @ptrCast((pathCreate(pi.ops, pi.fill_rule, &tmp_b) catch null) orelse continue);
                defer if (pi.native_path == null) imp.ImpellerPathRelease(np);
                imp.ImpellerDisplayListBuilderClipPath(b, np, imp.kImpellerClipOperationIntersect);
            },
            .set_blend_mode => |bm| cur_state.blend_mode = bm,
            .set_color_filter => |cf_idx| cur_state.color_filter = if (cf_idx) |idx| aux.color_filters[idx] else null,
            .set_image_filter => |imf| cur_state.image_filter = imf,
            .draw_paint => |col| {
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(col);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                imp.ImpellerDisplayListBuilderDrawPaint(b, p);
            },
            .fill_rect => |fr| {
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(fr.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                var r = toImpRect(fr.rect);
                imp.ImpellerDisplayListBuilderDrawRect(b, &r, p);
            },
            .fill_rrect => |frr| {
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(frr.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                var r = toImpRect(frr.rrect.rect);
                if (frr.rrect.radii.isZero()) {
                    imp.ImpellerDisplayListBuilderDrawRect(b, &r, p);
                } else {
                    var ir = toImpRadii(frr.rrect.radii);
                    imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, p);
                }
            },
            .fill_rrect_diff => |diff_idx| {
                const dr = aux.rrect_diffs[diff_idx];
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(dr.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                var outer_r = toImpRect(dr.outer.rect);
                var outer_rr = toImpRadii(dr.outer.radii);
                var inner_r = toImpRect(dr.inner.rect);
                var inner_rr = toImpRadii(dr.inner.radii);
                imp.ImpellerDisplayListBuilderDrawRoundedRectDifference(b, &outer_r, &outer_rr, &inner_r, &inner_rr, p);
            },
            .clear_rrect => |rr| punchHoleOnBuilder(b, rr),
            .stroke_rrect => |srr| {
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(srr.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(p, srr.width);
                imp.ImpellerPaintSetStrokeJoin(p, imp.kImpellerStrokeJoinRound);
                var r = toImpRect(srr.rrect.rect);
                var ir = toImpRadii(srr.rrect.radii);
                imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, p);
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
                drawGradRRectOnImpeller(b, lg.rrect, cs, cur_state);
            },
            .fill_radial_gradient => |rg_idx| {
                const rg = aux.radial_grads[rg_idx];
                const cs = createImpGradientColorSource(.{ .radial = .{
                    .center = rg.center,
                    .radius = rg.radius,
                    .radius_y = rg.radius_y,
                    .start_center = rg.start_center,
                    .start_radius = rg.start_radius,
                    .is_conical = rg.is_conical,
                } }, rg.stops_off, rg.stops_len, grad_stops) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);
                drawGradRRectOnImpeller(b, rg.rrect, cs, cur_state);
            },
            .fill_sweep_gradient => |sg| {
                const end_idx = @min(@as(usize, sg.stops_off) + @as(usize, sg.stops_len), grad_stops.len);
                if (end_idx <= sg.stops_off + 1) continue;
                const slice = grad_stops[sg.stops_off..end_idx];
                const count = @min(slice.len, 16);
                var colors: [16]imp.ImpellerColor = undefined;
                var stops: [16]f32 = undefined;
                for (slice[0..count], 0..) |st, i| {
                    colors[i] = toImpColor(st.color);
                    stops[i] = st.offset;
                }
                var center = imp.ImpellerPoint{ .x = sg.center.x, .y = sg.center.y };
                const cs = imp.ImpellerColorSourceCreateSweepGradientNew(
                    &center,
                    sg.start_deg,
                    sg.end_deg,
                    @intCast(count),
                    &colors,
                    &stops,
                    imp.kImpellerTileModeClamp,
                    null,
                ) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);
                drawGradRRectOnImpeller(b, sg.rrect, cs, cur_state);
            },
            .box_shadow => |bs_idx| encodeBoxShadow(b, aux.box_shadows[bs_idx]),
            .backdrop_filter => |bf_idx| encodeBackdropFilter(b, aux.backdrop_filters[bf_idx]),
            .draw_line => |ln| {
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(ln.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(p, ln.width);
                imp.ImpellerPaintSetStrokeCap(p, imp.kImpellerStrokeCapRound);
                var p0 = imp.ImpellerPoint{ .x = ln.p0.x, .y = ln.p0.y };
                var p1 = imp.ImpellerPoint{ .x = ln.p1.x, .y = ln.p1.y };
                imp.ImpellerDisplayListBuilderDrawLine(b, &p0, &p1, p);
            },
            .fill_path => |fp| {
                const pi = fp.path.inner orelse continue;
                var tmp_b = fp.bounds;
                const np: imp.ImpellerPath = if (pi.native_path) |raw|
                    @ptrCast(raw)
                else
                    @ptrCast((pathCreate(pi.ops, pi.fill_rule, &tmp_b) catch null) orelse continue);
                defer if (pi.native_path == null) imp.ImpellerPathRelease(np);

                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(fp.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                imp.ImpellerDisplayListBuilderDrawPath(b, np, p);
            },
            .fill_path_gradient => |fpg_idx| {
                const fpg = aux.fill_path_grads[fpg_idx];
                const pi = fpg.path.inner orelse continue;
                const cs = createImpGradientColorSource(fpg.grad, fpg.stops_off, fpg.stops_len, grad_stops) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);

                var tmp_b = fpg.bounds;
                const np: imp.ImpellerPath = if (pi.native_path) |raw|
                    @ptrCast(raw)
                else
                    @ptrCast((pathCreate(pi.ops, pi.fill_rule, &tmp_b) catch null) orelse continue);
                defer if (pi.native_path == null) imp.ImpellerPathRelease(np);

                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                imp.ImpellerPaintSetColorSource(p, cs);
                imp.ImpellerDisplayListBuilderDrawPath(b, np, p);
            },
            .stroke_path => |sp_idx| {
                const sp = aux.stroke_paths[sp_idx];
                if (sp.width <= 0) continue;
                const pi = sp.path.inner orelse continue;
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var ic = toImpColor(sp.color);
                imp.ImpellerPaintSetColor(p, &ic);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetStrokeWidth(p, sp.width);
                imp.ImpellerPaintSetStrokeCap(p, toImpStrokeCap(sp.cap));
                imp.ImpellerPaintSetStrokeJoin(p, toImpStrokeJoin(sp.join));
                imp.ImpellerPaintSetStrokeMiter(p, sp.miter_limit);

                const dash_end = @min(@as(usize, sp.dash_off) + @as(usize, sp.dash_len), dash_intervals.len);
                if (sp.dash_len >= 2 and dash_end >= @as(usize, sp.dash_off) + 2) {
                    const tol = 0.25 / builderMaxScale(b);
                    canvas.buildDashedPathOps(
                        scratch_gpa,
                        pi.ops,
                        dash_intervals[sp.dash_off..dash_end],
                        sp.dash_offset,
                        tol,
                        &dashed_ops,
                    ) catch continue;
                    if (dashed_ops.items.len == 0) continue;
                    var tmp_b = sp.bounds;
                    const dashed_raw = (pathCreate(dashed_ops.items, .non_zero, &tmp_b) catch null) orelse continue;
                    const dashed_np: imp.ImpellerPath = @ptrCast(dashed_raw);
                    defer imp.ImpellerPathRelease(dashed_np);
                    imp.ImpellerDisplayListBuilderDrawPath(b, dashed_np, p);
                } else {
                    var tmp_b = sp.bounds;
                    const np: imp.ImpellerPath = if (pi.native_path) |raw|
                        @ptrCast(raw)
                    else
                        @ptrCast((pathCreate(pi.ops, .non_zero, &tmp_b) catch null) orelse continue);
                    defer if (pi.native_path == null) imp.ImpellerPathRelease(np);
                    imp.ImpellerDisplayListBuilderDrawPath(b, np, p);
                }
            },
            .stroke_path_gradient => |spg_idx| {
                const spg = aux.stroke_path_grads[spg_idx];
                if (spg.width <= 0) continue;
                const pi = spg.path.inner orelse continue;
                const cs = createImpGradientColorSource(spg.grad, spg.stops_off, spg.stops_len, grad_stops) orelse continue;
                defer imp.ImpellerColorSourceRelease(cs);

                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleStroke);
                imp.ImpellerPaintSetColorSource(p, cs);
                imp.ImpellerPaintSetStrokeWidth(p, spg.width);
                imp.ImpellerPaintSetStrokeCap(p, toImpStrokeCap(spg.cap));
                imp.ImpellerPaintSetStrokeJoin(p, toImpStrokeJoin(spg.join));
                imp.ImpellerPaintSetStrokeMiter(p, spg.miter_limit);

                const dash_end = @min(@as(usize, spg.dash_off) + @as(usize, spg.dash_len), dash_intervals.len);
                if (spg.dash_len >= 2 and dash_end >= @as(usize, spg.dash_off) + 2) {
                    const tol = 0.25 / builderMaxScale(b);
                    canvas.buildDashedPathOps(
                        scratch_gpa,
                        pi.ops,
                        dash_intervals[spg.dash_off..dash_end],
                        spg.dash_offset,
                        tol,
                        &dashed_ops,
                    ) catch continue;
                    if (dashed_ops.items.len == 0) continue;
                    var tmp_b = spg.bounds;
                    const dashed_raw = (pathCreate(dashed_ops.items, .non_zero, &tmp_b) catch null) orelse continue;
                    const dashed_np: imp.ImpellerPath = @ptrCast(dashed_raw);
                    defer imp.ImpellerPathRelease(dashed_np);
                    imp.ImpellerDisplayListBuilderDrawPath(b, dashed_np, p);
                } else {
                    var tmp_b = spg.bounds;
                    const np: imp.ImpellerPath = if (pi.native_path) |raw|
                        @ptrCast(raw)
                    else
                        @ptrCast((pathCreate(pi.ops, .non_zero, &tmp_b) catch null) orelse continue);
                    defer if (pi.native_path == null) imp.ImpellerPathRelease(np);
                    imp.ImpellerDisplayListBuilderDrawPath(b, np, p);
                }
            },
            .draw_texture => |dt| {
                const ti = dt.tex.inner orelse continue;
                const imp_tex: imp.ImpellerTexture = if (ti.getNativeTex()) |nt|
                    @ptrCast(nt)
                else if (ctx) |c|
                    (ensureTextureUploaded(c, dt.tex) orelse continue)
                else
                    continue;
                const p = makeStyledPaint(cur_state) orelse continue;
                defer imp.ImpellerPaintRelease(p);
                var src = toImpRect(dt.src);
                var dst = toImpRect(dt.dst);
                const samp: imp.ImpellerTextureSampling = if (dt.sampling == .nearest)
                    imp.kImpellerTextureSamplingNearestNeighbor
                else
                    imp.kImpellerTextureSamplingLinear;
                imp.ImpellerDisplayListBuilderDrawTextureRect(b, imp_tex, &src, &dst, samp, p);
            },
            .draw_paragraph => |dp| {
                const pi = dp.para.inner orelse continue;
                const np: imp.ImpellerParagraph = @ptrCast(pi.native_para orelse continue);
                var pt = imp.ImpellerPoint{ .x = dp.origin.x, .y = dp.origin.y };
                if (cur_state.hasEffect()) {
                    const lp = makeStyledPaint(cur_state) orelse continue;
                    defer imp.ImpellerPaintRelease(lp);
                    const para_b = geom.Rect{
                        .x = dp.origin.x - 4.0,
                        .y = dp.origin.y - 4.0,
                        .w = @max(dp.size.w, 1.0) + 8.0,
                        .h = @max(dp.size.h, 1.0) + 8.0,
                    };
                    var clip_r = toImpRect(expandForImpBlur(para_b, cur_state.image_filter));
                    var r = toImpRect(para_b);
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderClipRect(b, &clip_r, imp.kImpellerClipOperationIntersect);
                    imp.ImpellerDisplayListBuilderSaveLayer(b, &r, lp, null);
                    imp.ImpellerDisplayListBuilderDrawParagraph(b, np, &pt);
                    imp.ImpellerDisplayListBuilderRestore(b);
                    imp.ImpellerDisplayListBuilderRestore(b);
                } else {
                    imp.ImpellerDisplayListBuilderDrawParagraph(b, np, &pt);
                }
            },
            .draw_external_texture => |ec_idx| {
                const ec = aux.external_textures[ec_idx];
                if (ctx != null and ext_reg != null) {
                    if (ext_reg.?.acquireForPresent(ec.stream, window_id, frame_seq)) |acq| {
                        const p = makeStyledPaint(cur_state);
                        defer if (p != null) imp.ImpellerPaintRelease(p);
                        drawInlineExternalTexture(b, ctx.?, acq.frame, ec, p);
                    }
                }
            },
            .draw_vertices => {},
            .draw_display_list => |dd| {
                const child_ci = dd.child.inner orelse continue;
                const non_bt709 = isNonBt709Active();
                const was_cached = !non_bt709 and child_ci.native_dl != null;
                const child_imp = ensureDisplayListCompiled(ctx, ext_reg, window_id, frame_seq, dd.child) orelse continue;
                defer if (non_bt709 or (!was_cached and child_ci.native_dl == null)) imp.ImpellerDisplayListRelease(child_imp);

                if (cur_state.hasEffect()) {
                    const alpha = std.math.clamp(dd.opacity, 0.0, 1.0);
                    const split_cf_opacity = (alpha < 0.9999 and cur_state.color_filter != null);
                    const lp = makeStyledPaint(.{
                        .blend_mode = cur_state.blend_mode,
                        .color_filter = if (split_cf_opacity) null else cur_state.color_filter,
                        .image_filter = cur_state.image_filter,
                    }) orelse continue;
                    defer imp.ImpellerPaintRelease(lp);
                    var lc = toImpColor(geom.Color.rgba(1, 1, 1, alpha));
                    imp.ImpellerPaintSetColor(lp, &lc);
                    const base_b = if (dd.bounds.isValid())
                        geom.Rect{ .x = dd.bounds.x + dd.offset.x, .y = dd.bounds.y + dd.offset.y, .w = dd.bounds.w, .h = dd.bounds.h }
                    else if (cull_bounds.isValid())
                        cull_bounds
                    else
                        geom.Rect{ .x = -1.0e4, .y = -1.0e4, .w = 2.0e4, .h = 2.0e4 };
                    var clip_r = toImpRect(expandForImpBlur(base_b, cur_state.image_filter));
                    var r = toImpRect(base_b);
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderClipRect(b, &clip_r, imp.kImpellerClipOperationIntersect);
                    imp.ImpellerDisplayListBuilderSaveLayer(b, &r, lp, null);
                    var inner_cf = false;
                    if (split_cf_opacity) {
                        if (makeStyledPaint(.{ .color_filter = cur_state.color_filter })) |cf_p| {
                            defer imp.ImpellerPaintRelease(cf_p);
                            imp.ImpellerDisplayListBuilderSaveLayer(b, &r, cf_p, null);
                            inner_cf = true;
                        }
                    }
                    imp.ImpellerDisplayListBuilderTranslate(b, dd.offset.x, dd.offset.y);
                    imp.ImpellerDisplayListBuilderDrawDisplayList(b, child_imp, 1.0);
                    if (inner_cf) imp.ImpellerDisplayListBuilderRestore(b);
                    imp.ImpellerDisplayListBuilderRestore(b);
                    imp.ImpellerDisplayListBuilderRestore(b);
                } else {
                    imp.ImpellerDisplayListBuilderSave(b);
                    imp.ImpellerDisplayListBuilderTranslate(b, dd.offset.x, dd.offset.y);
                    imp.ImpellerDisplayListBuilderDrawDisplayList(b, child_imp, std.math.clamp(dd.opacity, 0.0, 1.0));
                    imp.ImpellerDisplayListBuilderRestore(b);
                }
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

    // Impeller clips via depth buffer (`Entity::GetShaderClipDepth`), so FBOs must
    // prefer packed DEPTH24_STENCIL8 before falling back to STENCIL_INDEX8.
    fn attachDepthStencil(gl: GlProcs, fbo: u32, rbo: u32, w: i32, h: i32, samples: i32) bool {
        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo);
        gl.bindRenderbuffer(GlProcs.GL_RENDERBUFFER, rbo);
        if (samples > 1) {
            const msaa_fn = gl.renderbufferStorageMultisample orelse return false;
            msaa_fn(GlProcs.GL_RENDERBUFFER, samples, GlProcs.GL_DEPTH24_STENCIL8, w, h);
        } else {
            gl.renderbufferStorage(GlProcs.GL_RENDERBUFFER, GlProcs.GL_DEPTH24_STENCIL8, w, h);
        }
        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_DEPTH_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, rbo);
        if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE) return true;

        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_DEPTH_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, 0);
        if (samples > 1) {
            const msaa_fn = gl.renderbufferStorageMultisample orelse return false;
            msaa_fn(GlProcs.GL_RENDERBUFFER, samples, GlProcs.GL_STENCIL_INDEX8, w, h);
        } else {
            gl.renderbufferStorage(GlProcs.GL_RENDERBUFFER, GlProcs.GL_STENCIL_INDEX8, w, h);
        }
        gl.framebufferRenderbuffer(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_STENCIL_ATTACHMENT, GlProcs.GL_RENDERBUFFER, rbo);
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
            @intCast(GlProcs.GL_RGBA8),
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
        const ok_fbo = attachDepthStencil(gl, self.backing_fbo, self.backing_rbo, w, h, 0);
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
            @intCast(GlProcs.GL_RGBA8),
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
        if (!attachDepthStencil(gl, self.tile_resolve_fbo, self.tile_resolve_rbo, alloc_w, alloc_h, 0)) {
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

                    if (attachDepthStencil(gl, self.tile_msaa_fbo, self.tile_msaa_stencil_rbo, alloc_w, alloc_h, samples)) {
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
    last_color_pipeline: geom.ColorPipeline = .{},
    has_last_pipeline: bool = false,

    fn destroy(self: *WindowSlot, gl_procs: ?GlProcs) void {
        if (comptime is_apple_metal) {
            if (self.metal_backing) |mb| {
                zrMetalBackingDestroy(mb);
                self.metal_backing = null;
            }
        }
        self.gl.destroyAll(gl_procs);
        self.has_last_pipeline = false;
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

    device_epoch: u64 = 1,
    recovery_count: u64 = 0,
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
                    .caps = .{ .iosurface = true, .nv12 = true, .p010 = true, .rgba16f = true },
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

    pub fn importInfo(self: *const Engine) ext.ImportInfo {
        return gles_comp.queryImportInfo(self.egl_procs, self.egl_display, self.caps);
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

    pub fn invalidateSurface(self: *Engine, window_id: u32, ext_reg: ?*ext.ExternalTextureRegistry) void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.slots.items) |*s| {
                if (s.window_id == window_id) {
                    s.destroy(self.gl_procs);
                    break;
                }
            }
        }
        if (ext_reg) |reg| reg.releaseWindowInFlight(window_id);
    }

    pub fn recoverDevice(
        self: *Engine,
        _: ?scheduler.BackendDesc,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) !void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.slots.items) |*s| s.destroy(self.gl_procs);
            self.device_epoch += 1;
            self.recovery_count += 1;
        }
        if (ext_reg) |reg| reg.resetAllInFlight(true);
    }

    pub fn deviceEpoch(self: *const Engine) u64 {
        return self.device_epoch;
    }

    pub fn recoveryCount(self: *const Engine) u64 {
        return self.recovery_count;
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
            .native_tex_atomic = .init(@ptrCast(imp_tex)),
            .native_release_atomic = .init(textureRelease),
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn trimMemory(_: *Engine) void {}

    pub fn createTextureRgbaOwned(
        self: *Engine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
    ) ?canvas.Texture {
        return self.createTextureRgbaOwnedWithUsage(rgba_ptr, len, w, h, on_release, release_ctx, .static);
    }

    pub fn createTextureRgbaOwnedWithUsage(
        self: *Engine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
        _: canvas.TextureUsage,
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
            .native_tex_atomic = .init(@ptrCast(imp_tex)),
            .native_release_atomic = .init(textureRelease),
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
            .native_tex_atomic = .init(@ptrCast(imp_tex)),
            .native_release_atomic = .init(textureRelease),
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

    pub fn renderOffscreenRgba(
        self: *Engine,
        plan: *const compositor.CompositePlan,
        phys_w: u32,
        phys_h: u32,
        format: scheduler.CpuRgbaFormat,
        out_rgba: []u8,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) scheduler.PresentError!void {
        if (self.mode != .metal or !is_apple_metal) return error.UnsupportedBackend;
        if (phys_w == 0 or phys_h == 0 or phys_w > std.math.maxInt(i32) or phys_h > std.math.maxInt(i32)) {
            return error.InvalidDimensions;
        }
        const row_bytes = std.math.mul(usize, phys_w, format.bytesPerPixel()) catch return error.InvalidDimensions;
        const needed = std.math.mul(usize, row_bytes, phys_h) catch return error.InvalidDimensions;
        if (out_rgba.len < needed) return error.InvalidDimensions;
        if (format != .rgba8_premul and format != .rgba8_straight) return error.UnsupportedBackend;

        var off = metal_ffi.OffscreenTarget.initMetalWithFormat(phys_w, phys_h, format) catch |err| {
            return if (err == error.InvalidDimensions) error.InvalidDimensions else error.PresentFailed;
        };
        defer off.deinit();
        const off_wid: u32 = 0xFFFF_FFFE;
        defer self.destroyWindow(off_wid);
        _ = try self.presentPlanDetailed(off_wid, off.presentTarget(), @intCast(phys_w), @intCast(phys_h), 1, plan, ext_reg, 0);
        if (!off.readRgba(out_rgba[0..needed])) return error.PresentFailed;
        if (format == .rgba8_straight) {
            var y: usize = 0;
            while (y < phys_h) : (y += 1) {
                const row = out_rgba[y * row_bytes ..][0..row_bytes];
                var x: usize = 0;
                while (x < phys_w) : (x += 1) {
                    const o = x * 4;
                    const a = row[o + 3];
                    if (a == 0) {
                        @memset(row[o..][0..4], 0);
                    } else if (a < 255) {
                        const inv = 255.0 / @as(f32, @floatFromInt(a));
                        row[o + 0] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(row[o + 0])) * inv + 0.5));
                        row[o + 1] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(row[o + 1])) * inv + 0.5));
                        row[o + 2] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(row[o + 2])) * inv + 0.5));
                    }
                }
            }
        }
    }

    pub fn presentPlanDetailed(
        self: *Engine,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
        _: i32,
    ) scheduler.PresentError!scheduler.PresentOutcome {
        if (phys_w <= 0 or phys_h <= 0) return error.InvalidDimensions;
        const prev_seed = self.seed_frames;
        const prev_tile = self.partial_tile_frames;
        const prev_vid = self.video_only_frames;
        if (!self.presentPlan(window_id, target, phys_w, phys_h, frame_seq, plan, ext_reg)) {
            return error.PresentFailed;
        }
        if (self.video_only_frames > prev_vid) return .video_only;
        if (self.partial_tile_frames > prev_tile) return .partial_tile;
        if (self.seed_frames > prev_seed) return .seed;
        return .noop;
    }

    pub fn takePendingSwapDamage(_: *Engine, _: u32, _: u64, _: *[compositor.MAX_DAMAGE_RECTS][4]i32) ?compositor.PendingSwapDamage {
        return null;
    }

    pub fn partialPresentFrames(self: *const Engine) u64 {
        return self.partial_tile_frames;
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
        const prev_pipe = active_imp_pipeline;
        const prev_eng = active_imp_engine;
        active_imp_pipeline = plan.color_pipeline;
        active_imp_engine = self;
        defer {
            active_imp_pipeline = prev_pipe;
            active_imp_engine = prev_eng;
        }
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
                    const non_bt709 = isNonBt709Active();
                    const was_cached = !non_bt709 and di.native_dl != null;
                    const imp_dl = ensureDisplayListCompiled(ctx, ext_reg, window_id, frame_seq, dl) orelse continue;
                    defer if (non_bt709 or (!was_cached and di.native_dl == null)) imp.ImpellerDisplayListRelease(imp_dl);
                    imp.ImpellerDisplayListBuilderDrawDisplayList(b, imp_dl, 1.0);
                },
                .external_slot => |slot_idx| {
                    if (slot_idx >= plan.external_slots.len) continue;
                    const es = plan.external_slots[slot_idx];
                    switch (es.mode) {
                        .present_underlay => {
                            punchHoleOnBuilder(b, .{ .rect = es.cmd.dst });
                        },
                        .present_overlay => {},
                        .inline_dl => {
                            if (ext_reg) |reg| {
                                if (reg.acquireForPresent(es.cmd.stream, window_id, frame_seq)) |acq| {
                                    drawInlineExternalTextureSub(b, ctx, acq.frame, es.cmd, es.local_backdrop_rect, null);
                                }
                            }
                            if (es.hasUnderlayQuads()) {
                                for (es.localPunchRects()) |pr| {
                                    punchHoleOnBuilder(b, .{ .rect = pr });
                                }
                            }
                        },
                    }
                },
                .draw_paint => |col| {
                    const p = imp.ImpellerPaintNew() orelse continue;
                    defer imp.ImpellerPaintRelease(p);
                    var ic = toImpColor(col);
                    imp.ImpellerPaintSetColor(p, &ic);
                    imp.ImpellerPaintSetDrawStyle(p, imp.kImpellerDrawStyleFill);
                    imp.ImpellerDisplayListBuilderDrawPaint(b, p);
                },
                .texture_quad => |tq| {
                    if (tq.tex_idx >= plan.retained_textures.len) continue;
                    const tex = plan.retained_textures[tq.tex_idx];
                    if (tq.bg_color) |bg| {
                        if (imp.ImpellerPaintNew()) |bg_p| {
                            defer imp.ImpellerPaintRelease(bg_p);
                            var ic = toImpColor(bg);
                            imp.ImpellerPaintSetColor(bg_p, &ic);
                            imp.ImpellerPaintSetDrawStyle(bg_p, imp.kImpellerDrawStyleFill);
                            var r = toImpRect(tq.clip_rrect.rect);
                            if (tq.clip_rrect.radii.isZero()) {
                                imp.ImpellerDisplayListBuilderDrawRect(b, &r, bg_p);
                            } else {
                                var ir = toImpRadii(tq.clip_rrect.radii);
                                imp.ImpellerDisplayListBuilderDrawRoundedRect(b, &r, &ir, bg_p);
                            }
                        }
                    }
                    const ti = tex.inner orelse continue;
                    const imp_tex: imp.ImpellerTexture = if (ti.getNativeTex()) |nt|
                        @ptrCast(nt)
                    else
                        (ensureTextureUploaded(ctx, tex) orelse continue);
                    const p = imp.ImpellerPaintNew() orelse continue;
                    defer imp.ImpellerPaintRelease(p);
                    imp.ImpellerDisplayListBuilderSave(b);
                    var cr = toImpRect(tq.clip_rrect.rect);
                    if (tq.clip_rrect.radii.isZero()) {
                        imp.ImpellerDisplayListBuilderClipRect(b, &cr, imp.kImpellerClipOperationIntersect);
                    } else {
                        var ir = toImpRadii(tq.clip_rrect.radii);
                        imp.ImpellerDisplayListBuilderClipRoundedRect(b, &cr, &ir, imp.kImpellerClipOperationIntersect);
                    }
                    var src = imp.ImpellerRect{
                        .x = 0,
                        .y = 0,
                        .width = @floatFromInt(tq.tex_width),
                        .height = @floatFromInt(tq.tex_height),
                    };
                    var dst = toImpRect(tq.dst);
                    const samp: imp.ImpellerTextureSampling = if (tq.sampling == .nearest)
                        imp.kImpellerTextureSamplingNearestNeighbor
                    else
                        imp.kImpellerTextureSamplingLinear;
                    imp.ImpellerDisplayListBuilderDrawTextureRect(b, imp_tex, &src, &dst, samp, p);
                    imp.ImpellerDisplayListBuilderRestore(b);
                },
            }
        }

        return imp.ImpellerDisplayListBuilderCreateDisplayListNew(b);
    }

    pub fn presentCaps(_: *const Engine) compositor.PresentCaps {
        return compositor.PresentCaps.basic_overlay;
    }

    pub const collectMetalQuads = metal_ffi.collectMetalQuads;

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
        const pipe = plan.color_pipeline;
        var backing_valid = zrMetalBackingIsValid(mb, phys_w, phys_h) != 0;
        if (slot.has_last_pipeline and !slot.last_color_pipeline.eql(pipe)) {
            zrMetalBackingInvalidate(mb, 0, 0);
            backing_valid = false;
        }

        var quads: [metal_ffi.MAX_VIDEO_QUADS]ZrMetalVideoQuad = undefined;
        const quad_count = metal_ffi.collectMetalQuadsWithPipeline(
            plan.external_slots,
            plan.paint_scale,
            pipe,
            slot.window_id,
            frame_seq,
            ext_reg,
            &quads,
        );
        const quads_ptr: ?[*]const ZrMetalVideoQuad = if (quad_count > 0) &quads else null;

        // Zero-Impeller fast path: static UI + new external video frame (or removed overlay).
        if (plan.canSkipUiRaster() and backing_valid and (quad_count > 0 or plan.overlay_removed_present)) {
            if (zrMetalPresentVideoOnly(mb, layer_ptr, test_dest_ptr, phys_w, phys_h, &quads, @intCast(quad_count)) != 0) {
                slot.last_color_pipeline = pipe;
                slot.has_last_pipeline = true;
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const frame_dl = self.buildFrameDisplayList(plan, phys_w, phys_h, slot.window_id, frame_seq, ext_reg) orelse return false;
        defer imp.ImpellerDisplayListRelease(frame_dl);

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlanForComposite(phys_w, phys_h, plan);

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

                    if (zrMetalTileDrawableCreateWithPipeline(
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
                        @intCast(@backingInt(pipe.primaries)),
                        @intCast(@backingInt(pipe.transfer)),
                        pipe.sdr_white_nits,
                        pipe.max_headroom,
                    )) |drawable| {
                        defer zrMetalOffscreenRelease(drawable);
                        if (imp.ImpellerSurfaceCreateWrappedMetalDrawableNew(ctx, drawable)) |surf| {
                            defer imp.ImpellerSurfaceRelease(surf);
                            if (imp.ImpellerSurfaceDrawDisplayList(surf, wrapper) and imp.ImpellerSurfacePresent(surf)) {
                                slot.last_color_pipeline = pipe;
                                slot.has_last_pipeline = true;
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

        const seed_drawable = zrMetalSeedDrawableCreateWithPipeline(
            mb,
            layer_ptr,
            test_dest_ptr,
            phys_w,
            phys_h,
            quads_ptr,
            @intCast(quad_count),
            @intCast(@backingInt(pipe.primaries)),
            @intCast(@backingInt(pipe.transfer)),
            pipe.sdr_white_nits,
            pipe.max_headroom,
        ) orelse return false;
        defer zrMetalOffscreenRelease(seed_drawable);

        const seed_surf = imp.ImpellerSurfaceCreateWrappedMetalDrawableNew(ctx, seed_drawable) orelse return false;
        defer imp.ImpellerSurfaceRelease(seed_surf);

        if (imp.ImpellerSurfaceDrawDisplayList(seed_surf, frame_dl) and imp.ImpellerSurfacePresent(seed_surf)) {
            slot.last_color_pipeline = pipe;
            slot.has_last_pipeline = true;
            self.seed_frames +|= 1;
            return true;
        }
        zrMetalBackingInvalidate(mb, 0, 0);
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
        if (ext_reg != null and plan.hasAnyPresentQuads()) {
            return self.gles_video.compositePresentWithPipeline(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                plan.color_pipeline,
                glb.backing_gl_tex,
                false,
                target_fbo,
                phys_w,
                phys_h,
            );
        }
        if (plan.color_pipeline.transfer != .srgb) {
            return self.gles_video.presentBackingOnlyWithPipeline(
                gl,
                glb.backing_gl_tex,
                false,
                plan.color_pipeline,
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

        const pipe = plan.color_pipeline;
        if (slot.has_last_pipeline and !slot.last_color_pipeline.eql(pipe)) {
            slot.gl.valid = false;
        }
        const backing_valid = slot.gl.valid and slot.gl.full_w == phys_w and slot.gl.full_h == phys_h and slot.gl.backing_gl_tex != 0;

        // Zero-Impeller fast path: static UI + new external video frame.
        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and (plan.hasAnyPresentQuads() or plan.overlay_removed_present)) {
            gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
            if (self.gles_video.compositePresentWithPipeline(
                gl,
                self.egl_procs,
                self.egl_display,
                ext_reg.?,
                slot.window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                pipe,
                slot.gl.backing_gl_tex,
                false,
                target_fbo,
                phys_w,
                phys_h,
            )) {
                slot.last_color_pipeline = pipe;
                slot.has_last_pipeline = true;
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const frame_dl = self.buildFrameDisplayList(plan, phys_w, phys_h, slot.window_id, frame_seq, ext_reg) orelse return false;
        defer imp.ImpellerDisplayListRelease(frame_dl);

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlanForComposite(phys_w, phys_h, plan);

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
                                    slot.last_color_pipeline = pipe;
                                    slot.has_last_pipeline = true;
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
        slot.last_color_pipeline = pipe;
        slot.has_last_pipeline = true;
        self.seed_frames +|= 1;
        return true;
    }
};

// ---- Offscreen Metal GPU Readback & IOSurface Helpers (shared) --------------

pub const OffscreenTarget = metal_ffi.OffscreenTarget;
pub const TestIosurface = metal_ffi.TestIosurface;

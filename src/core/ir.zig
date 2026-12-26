//! Backend-agnostic 2D vector IR, path, texture, display-list, and typography handles.
//!
//! Strictly decoupled from all concrete GPU/typography backends (zero circular imports):
//! - Every ref-counted handle (`Paragraph`, `Path`, `Texture`, `DisplayList`) carries
//!   its own optional `native_release` callback so handles can be released safely on any
//!   thread without importing backend modules.
//! - `Texture.Inner.native_tex` uses atomic operations for race-free lazy GPU upload.
//! - Builders (`FontContext`, `ParagraphBuilder`, `PathBuilder`, `Recorder`) accept
//!   an optional `*const CanvasHooks` vtable wired at the top-level facade (`src/canvas.zig`).

const std = @import("std");
const geom = @import("geom.zig");
const ext = @import("external_texture.zig");

pub const NativeReleaseFn = *const fn (raw: ?*anyopaque) void;
pub const NativeHitTestFn = *const fn (
    raw_para: *anyopaque,
    text: []const u8,
    lines: []const LineMetric,
    line_idx: usize,
    local_x: f32,
) usize;

pub const FontBufferReleaseFn = *const fn (ctx: ?*anyopaque, bytes: []const u8) void;

pub const MemoryFontOptions = struct {
    /// Family name alias under which the face(s) are registered.
    /// When `null` or empty, the family name is extracted from the SFNT `name` table.
    family_alias: ?[]const u8 = null,
    /// Optional explicit font weight override (defaults to SFNT `OS/2`/`head` metadata).
    weight: ?FontWeight = null,
    /// Optional explicit font style override (defaults to SFNT `OS/2`/`head` metadata).
    style: ?FontStyle = null,
    /// Optional face index inside a TrueType Collection (`.ttc`). Ignored when `register_all_faces` is true.
    face_index: ?u32 = null,
    /// When true, registers every face `0..face_count` inside a `.ttc` collection sharing one buffer ref.
    register_all_faces: bool = false,
};

pub const CanvasHooks = struct {
    typo_create: ?*const fn (gpa: std.mem.Allocator) ?*anyopaque = null,
    typo_release: ?NativeReleaseFn = null,
    typo_register_font: ?*const fn (raw_typo: ?*anyopaque, font_bytes: []const u8, family_alias: []const u8) anyerror!void = null,
    /// Extended font registration supporting zero-copy external buffers, auto family-name extraction,
    /// explicit weight/style overrides, and `.ttc` face indexing.
    /// Ownership contract (matching `Engine.createTextureRgbaOwned`): if `on_release` is non-null,
    /// the hook takes ownership of `font_bytes` and MUST invoke `on_release(release_ctx, font_bytes)`
    /// exactly once — either immediately before returning an error, or when the last reference drops.
    typo_register_font_ex: ?*const fn (
        raw_typo: ?*anyopaque,
        font_bytes: []const u8,
        on_release: ?FontBufferReleaseFn,
        release_ctx: ?*anyopaque,
        opts: MemoryFontOptions,
        resolved_family_buf: *[256]u8,
    ) anyerror![]const u8 = null,
    paragraph_build: ?*const fn (
        gpa: std.mem.Allocator,
        raw_typo: *anyopaque,
        para_style: ParagraphStyle,
        span_ops: []const SpanOp,
        full_text: []const u8,
        max_width: f32,
    ) anyerror!Paragraph = null,
    paragraph_build_headless: ?*const fn (
        gpa: std.mem.Allocator,
        para_style: ParagraphStyle,
        span_ops: []const SpanOp,
        full_text: []const u8,
        max_width: f32,
    ) anyerror!Paragraph = null,
    path_create: ?*const fn (ops: []const PathOp, fill_rule: geom.FillRule, io_bounds: *geom.Rect) anyerror!?*anyopaque = null,
    path_release: ?NativeReleaseFn = null,
    dl_try_build_static: ?*const fn (
        cull_bounds: geom.Rect,
        ops: []const RecordedOp,
        grad_stops: []const geom.GradientStop,
        dash_intervals: []const f32,
        aux: *const DisplayListAux,
    ) ?*anyopaque = null,
    dl_release: ?NativeReleaseFn = null,
};

pub const noop_hooks: CanvasHooks = .{};

pub const ExternalTextureCommand = struct {
    stream: ext.ExternalStreamId,
    dst: geom.Rect,
    rotation: geom.Rotation = .r0,
    mirror_x: bool = false,
    sampling: geom.Sampling = .linear,
    /// Transparent channel layout; `.none` uses the existing opaque underlay path.
    alpha_layout: geom.ExternalAlphaLayout = .none,
    /// Optional normalized UV rects `[0..1]` for non-50/50 VAP `vapc` / macroblock-aligned PAG frames.
    rgb_rect_norm: ?geom.Rect = null,
    alpha_rect_norm: ?geom.Rect = null,
    /// Blend mode used when compositing transparent external textures (`.source_over`, `.plus`, `.screen`).
    blend_mode: geom.BlendMode = .source_over,
};

pub const MeshVertex = struct {
    /// Logical coordinates; transformed to screen space by the active CTM (`Mat2D`) at compile time.
    pos: geom.Point,
    /// Normalized top-down texture coordinates `[0..1]`; ignored when `texture == null`.
    uv: geom.Point = .{ .x = 0, .y = 0 },
    /// Straight-alpha extended-sRGB vertex color (converted to backing premultiplied color at compile time).
    color: geom.Color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
};

pub const DrawVerticesOptions = struct {
    /// Optional texture to sample; when `null`, draws untextured vertex-colored triangles.
    texture: ?Texture = null,
    /// Texture filter mode (`.linear` or `.nearest`).
    sampling: geom.Sampling = .linear,
    /// When `true`, uploaded texture pixels are already premultiplied-alpha (e.g. Spine PMA atlases).
    premultiplied_alpha: bool = false,
    /// Optional Spine Two-Color Tint (Tint Black) dark color (`rgb` used, `a` ignored).
    /// Applies only when `texture != null`.
    dark_color: ?geom.Color = null,
};

pub const BoxShadow = struct {
    rect: geom.Rect,
    radii: geom.CornerRadii = .{},
    offset: geom.Point = .{},
    blur_radius: f32 = 0,
    spread: f32 = 0,
    color: geom.Color,
    inset: bool = false,
};

pub const FontWeight = enum(u16) {
    w100 = 100,
    w200 = 200,
    w300 = 300,
    w400 = 400,
    w500 = 500,
    w600 = 600,
    w700 = 700,
    w800 = 800,
    w900 = 900,
};

pub const FontStyle = enum(u8) {
    normal,
    italic,
};

pub const TextDirection = enum(u8) {
    auto,
    ltr,
    rtl,
};

pub const TextAlign = enum(u8) {
    left,
    center,
    right,
    justify,
    start,
    end,
};

pub const TextDecorationLines = packed struct(u8) {
    underline: bool = false,
    line_through: bool = false,
    overline: bool = false,
    _pad: u5 = 0,

    pub const none: TextDecorationLines = .{};

    pub fn hasAny(self: TextDecorationLines) bool {
        return self.underline or self.line_through or self.overline;
    }
};

pub const TextDecorationStyle = enum(u8) {
    solid,
    double,
    dotted,
    dashed,
    wavy,
};

pub const PaintSpan = struct {
    /// Half-open UTF-8 byte interval `[lo, hi)` within the shaped paragraph text
    /// (must be monotonically non-decreasing by `lo` and non-overlapping).
    lo: u32,
    hi: u32,
    color: ?geom.Color = null,
    decoration: ?TextDecorationLines = null,
    decoration_style: ?TextDecorationStyle = null,
    decoration_color: ?geom.Color = null,
};

pub const FontVariation = struct {
    tag: [4]u8,
    value: f32,
};

pub const PlaceholderAlignment = enum(u8) {
    baseline,
    above_baseline,
    below_baseline,
    top,
    middle,
    bottom,
};

pub const InlinePlaceholder = struct {
    id: u32 = 0,
    width: f32,
    height: f32,
    alignment: PlaceholderAlignment = .baseline,
    baseline_offset: f32 = 0.0,
};

pub const ParagraphStyle = struct {
    text_align: ?TextAlign = null,
    base_direction: TextDirection = .auto,
    max_lines: ?u32 = null,
    ellipsis: []const u8 = "…",
    locale: []const u8 = "",
};

pub const TextStyle = struct {
    family: []const u8 = "sans-serif",
    size: f32 = 14.0,
    line_height_multiplier: f32 = 1.25,
    weight: FontWeight = .w400,
    style: FontStyle = .normal,
    color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
    text_align: TextAlign = .left,
    locale: []const u8 = "",
    letter_spacing: f32 = 0.0,
    word_spacing: f32 = 0.0,
    decoration: TextDecorationLines = .none,
    decoration_style: TextDecorationStyle = .solid,
    decoration_color: ?geom.Color = null,
    decoration_thickness_multiplier: f32 = 1.0,
    variations: []const FontVariation = &.{},
};

/// UAX #9 P2/P3 first-strong-character paragraph base direction detection.
pub fn resolveBaseDirection(dir: TextDirection, text: []const u8) TextDirection {
    if (dir == .ltr or dir == .rtl) return dir;
    var i: usize = 0;
    while (i < text.len) {
        const seq = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        const next_i = @min(i + seq, text.len);
        const cp = std.unicode.utf8Decode(text[i..next_i]) catch {
            i = next_i;
            continue;
        };
        i = next_i;
        if (cp == 0xFFFC or cp == 0x200C or cp == 0x200D) continue;
        // Strong RTL: Hebrew, Arabic, Syriac, Thaana, N'Ko, Samaritan, Mandaic, Arabic Ext, Presentation Forms, RLM/ALM.
        if ((cp >= 0x0590 and cp <= 0x05FF) or
            (cp >= 0x0600 and cp <= 0x08FF) or
            cp == 0x200F or
            (cp >= 0xFB1D and cp <= 0xFDFF) or
            (cp >= 0xFE70 and cp <= 0xFEFF) or
            (cp >= 0x10800 and cp <= 0x10FFF) or
            (cp >= 0x1E800 and cp <= 0x1EFFF))
        {
            return .rtl;
        }
        // Strong LTR: Latin, Greek, Cyrillic, Armenian, Georgian, Indic, SE Asian, Hangul, CJK, Kana, LRM.
        if ((cp >= 'A' and cp <= 'Z') or
            (cp >= 'a' and cp <= 'z') or
            (cp >= 0x00C0 and cp <= 0x02AF) or
            (cp >= 0x0370 and cp <= 0x058F) or
            (cp >= 0x0900 and cp <= 0x1FFF) or
            cp == 0x200E or
            (cp >= 0x2C00 and cp <= 0x2DFF) or
            (cp >= 0x3040 and cp <= 0xD7AF) or
            (cp >= 0xF900 and cp <= 0xFAFF) or
            (cp >= 0x11000 and cp <= 0x16FFF))
        {
            return .ltr;
        }
    }
    return .ltr;
}

pub const LineMetric = struct {
    start_byte: usize,
    end_byte: usize,
    left: f32 = 0,
    width: f32,
    height: f32,
    baseline: f32,
    ascent: f32 = 0,
    descent: f32 = 0,
    is_hard_break: bool = false,
};

pub const ParagraphMetrics = struct {
    width: f32,
    min_intrinsic_width: f32 = 0,
    max_intrinsic_width: f32,
    height: f32,
    alphabetic_baseline: f32,
    longest_line_width: f32,
    line_count: u32,
    did_exceed_max_lines: bool = false,
};

pub const ClusterRecord = struct {
    utf8_start: u32,
    utf8_end: u32,
    line_idx: u32,
    visual_x: f32,
    advance: f32,
    ascent: f32,
    descent: f32,
    bidi_level: u8 = 0,
    flags: packed struct(u8) {
        is_placeholder: bool = false,
        is_hard_break: bool = false,
        is_trailing_ws: bool = false,
        _pad: u5 = 0,
    } = .{},
    placeholder_idx: u16 = 0,

    pub fn isRtl(self: ClusterRecord) bool {
        return (self.bidi_level & 1) != 0;
    }
};

pub const CaretAffinity = enum(u8) {
    downstream,
    upstream,
};

pub const TextPosition = struct {
    byte_offset: usize,
    affinity: CaretAffinity = .downstream,
};

pub const CaretMetrics = struct {
    x: f32,
    y: f32,
    height: f32,
    baseline_y: f32,
    line_idx: u32,
    direction: TextDirection,
};

pub const BoxHeightStyle = enum(u8) {
    tight,
    strut,
};

pub const TextBox = struct {
    rect: geom.Rect,
    line_idx: u32,
    direction: TextDirection,
};

pub const PlaceholderBox = struct {
    id: u32,
    byte_offset: usize,
    line_idx: u32,
    rect: geom.Rect,
    baseline_y: f32,
};

pub const SpanOp = union(enum) {
    push: TextStyle,
    pop,
    text: struct {
        start: u32,
        len: u32,
    },
    placeholder: InlinePlaceholder,
};

pub const Paragraph = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        text: []u8,
        metrics: ParagraphMetrics,
        lines: []LineMetric,
        clusters: []ClusterRecord = &.{},
        placeholders: []PlaceholderBox = &.{},
        base_direction: TextDirection = .ltr,
        avg_advance: f32,
        native_para: ?*anyopaque = null,
        native_release: ?NativeReleaseFn = null,
        native_hit_test: ?NativeHitTestFn = null,
    };

    pub fn retain(self: Paragraph) Paragraph {
        if (self.inner) |p| {
            _ = p.refs.fetchAdd(1, .monotonic);
        }
        return self;
    }

    pub fn release(self: *Paragraph) void {
        if (self.inner) |p| {
            self.inner = null;
            if (p.refs.fetchSub(1, .acq_rel) == 1) {
                if (p.native_para != null) {
                    if (p.native_release) |relFn| relFn(p.native_para);
                }
                const gpa = p.gpa;
                gpa.free(p.text);
                gpa.free(p.lines);
                if (p.clusters.len > 0) gpa.free(p.clusters);
                if (p.placeholders.len > 0) gpa.free(p.placeholders);
                gpa.destroy(p);
            }
        }
    }

    pub fn valid(self: Paragraph) bool {
        return self.inner != null;
    }

    pub fn metrics(self: Paragraph) ParagraphMetrics {
        const p = self.inner orelse return .{
            .width = 0,
            .max_intrinsic_width = 0,
            .height = 0,
            .alphabetic_baseline = 0,
            .longest_line_width = 0,
            .line_count = 0,
        };
        return p.metrics;
    }

    pub fn lines(self: Paragraph) []const LineMetric {
        const p = self.inner orelse return &.{};
        return p.lines;
    }

    pub fn placeholderRects(self: Paragraph) []const PlaceholderBox {
        const p = self.inner orelse return &.{};
        return p.placeholders;
    }

    fn lowerBoundStart(clusters: []const ClusterRecord, off: usize) usize {
        var lo: usize = 0;
        var hi: usize = clusters.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (clusters[mid].utf8_start < off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn lineClusterSlice(clusters: []const ClusterRecord, li: u32) []const ClusterRecord {
        var lo: usize = 0;
        var hi: usize = clusters.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (clusters[mid].line_idx < li) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        var end = lo;
        while (end < clusters.len and clusters[end].line_idx == li) {
            end += 1;
        }
        return clusters[lo..end];
    }

    fn lineTopY(lines_slice: []const LineMetric, target_li: usize) f32 {
        var y: f32 = 0;
        for (lines_slice[0..target_li]) |lm| y += lm.height;
        return y;
    }

    fn fallbackSnapUtf8(text: []const u8, off: usize) usize {
        var pos = @min(off, text.len);
        if (pos == 0 or pos == text.len) return pos;
        while (pos > 0 and (text[pos] & 0xC0) == 0x80) pos -= 1;
        if (pos > 0 and text[pos] == '\n' and text[pos - 1] == '\r') pos -= 1;
        return pos;
    }

    pub fn snapToGraphemeBoundary(self: Paragraph, byte_offset: usize) usize {
        const p = self.inner orelse return 0;
        const off = @min(byte_offset, p.text.len);
        if (off == 0 or off == p.text.len) return off;
        if (p.clusters.len == 0) return fallbackSnapUtf8(p.text, off);

        const idx = lowerBoundStart(p.clusters, off);
        if (idx < p.clusters.len and p.clusters[idx].utf8_start == off) return off;
        if (idx > 0) {
            const prev = p.clusters[idx - 1];
            if (off < prev.utf8_end) return prev.utf8_start;
            if (off == prev.utf8_end) return off;
        }
        return fallbackSnapUtf8(p.text, off);
    }

    pub fn prevGraphemeBoundary(self: Paragraph, byte_offset: usize) usize {
        const p = self.inner orelse return 0;
        const off = @min(byte_offset, p.text.len);
        if (off == 0) return 0;
        if (p.clusters.len == 0) return fallbackSnapUtf8(p.text, off - 1);

        const idx = lowerBoundStart(p.clusters, off);
        if (idx > 0) return p.clusters[idx - 1].utf8_start;
        return 0;
    }

    pub fn nextGraphemeBoundary(self: Paragraph, byte_offset: usize) usize {
        const p = self.inner orelse return 0;
        if (byte_offset >= p.text.len) return p.text.len;
        if (p.clusters.len == 0) {
            var pos = byte_offset;
            if (p.text[pos] == '\r' and pos + 1 < p.text.len and p.text[pos + 1] == '\n') return pos + 2;
            const seq = std.unicode.utf8ByteSequenceLength(p.text[pos]) catch 1;
            pos = @min(pos + seq, p.text.len);
            return pos;
        }

        var lo: usize = 0;
        var hi: usize = p.clusters.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (p.clusters[mid].utf8_end <= byte_offset) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < p.clusters.len) return p.clusters[lo].utf8_end;
        return p.text.len;
    }

    pub fn caretMetricsForPosition(self: Paragraph, pos: TextPosition) CaretMetrics {
        const p = self.inner orelse return .{
            .x = 0,
            .y = 0,
            .height = 0,
            .baseline_y = 0,
            .line_idx = 0,
            .direction = .ltr,
        };
        const resolved_base: TextDirection = if (p.base_direction == .rtl) .rtl else .ltr;
        if (p.lines.len == 0) {
            return .{
                .x = 0,
                .y = 0,
                .height = 0,
                .baseline_y = 0,
                .line_idx = 0,
                .direction = resolved_base,
            };
        }

        const off = self.snapToGraphemeBoundary(pos.byte_offset);
        if (p.clusters.len == 0) {
            var li: usize = p.lines.len - 1;
            for (p.lines, 0..) |lm, idx| {
                if (off <= lm.end_byte or idx + 1 == p.lines.len) {
                    li = idx;
                    break;
                }
            }
            const lm = p.lines[li];
            const y_top = lineTopY(p.lines, li);
            return .{
                .x = if (resolved_base == .rtl) lm.left + lm.width else lm.left,
                .y = y_top,
                .height = lm.height,
                .baseline_y = y_top + lm.baseline,
                .line_idx = @intCast(li),
                .direction = resolved_base,
            };
        }

        const idx = lowerBoundStart(p.clusters, off);
        const curr_c: ?ClusterRecord = if (idx < p.clusters.len) p.clusters[idx] else null;
        const prev_c: ?ClusterRecord = if (idx > 0) p.clusters[idx - 1] else null;

        var chosen_x: f32 = 0;
        var chosen_li: usize = p.lines.len - 1;
        var chosen_dir: TextDirection = resolved_base;

        if (pos.affinity == .upstream and prev_c != null and !prev_c.?.flags.is_hard_break) {
            const c = prev_c.?;
            chosen_li = @min(@as(usize, c.line_idx), p.lines.len - 1);
            chosen_dir = if (c.isRtl()) .rtl else .ltr;
            chosen_x = if (c.isRtl()) c.visual_x else c.visual_x + c.advance;
        } else if (curr_c) |c| {
            chosen_li = @min(@as(usize, c.line_idx), p.lines.len - 1);
            chosen_dir = if (c.isRtl()) .rtl else .ltr;
            chosen_x = if (c.isRtl()) c.visual_x + c.advance else c.visual_x;
        } else if (prev_c != null and !prev_c.?.flags.is_hard_break) {
            const c = prev_c.?;
            chosen_li = @min(@as(usize, c.line_idx), p.lines.len - 1);
            chosen_dir = if (c.isRtl()) .rtl else .ltr;
            chosen_x = if (c.isRtl()) c.visual_x else c.visual_x + c.advance;
        } else {
            chosen_li = p.lines.len - 1;
            const lm = p.lines[chosen_li];
            chosen_dir = resolved_base;
            chosen_x = if (resolved_base == .rtl) lm.left + lm.width else lm.left;
        }

        const lm = p.lines[chosen_li];
        const y_top = lineTopY(p.lines, chosen_li);
        return .{
            .x = chosen_x,
            .y = y_top,
            .height = lm.height,
            .baseline_y = y_top + lm.baseline,
            .line_idx = @intCast(chosen_li),
            .direction = chosen_dir,
        };
    }

    fn hitTestClustersOnLine(p: *const Inner, li: usize, local_x: f32) TextPosition {
        const lm = p.lines[li];
        const line_clusters = lineClusterSlice(p.clusters, @intCast(li));

        var vis_left: ?ClusterRecord = null;
        var vis_right: ?ClusterRecord = null;
        var best_c: ?ClusterRecord = null;
        var best_dist: f32 = std.math.inf(f32);

        for (line_clusters) |c| {
            if (c.flags.is_hard_break or c.flags.is_trailing_ws) continue;
            if (vis_left == null or c.visual_x < vis_left.?.visual_x) vis_left = c;
            if (vis_right == null or (c.visual_x + c.advance) > (vis_right.?.visual_x + vis_right.?.advance)) {
                vis_right = c;
            }
            if (local_x >= c.visual_x and local_x < c.visual_x + c.advance) {
                best_c = c;
                best_dist = 0;
            } else if (best_dist > 0) {
                const mid = c.visual_x + c.advance * 0.5;
                const d = @abs(local_x - mid);
                if (d < best_dist) {
                    best_dist = d;
                    best_c = c;
                }
            }
        }

        const left_c = vis_left orelse return .{ .byte_offset = lm.start_byte, .affinity = .downstream };
        const right_c = vis_right orelse left_c;

        if (local_x < left_c.visual_x) {
            if (!left_c.isRtl()) {
                return .{ .byte_offset = left_c.utf8_start, .affinity = .downstream };
            }
            if (!lm.is_hard_break and li + 1 < p.lines.len and p.base_direction == .rtl) {
                return .{ .byte_offset = lm.end_byte, .affinity = .upstream };
            }
            return .{ .byte_offset = left_c.utf8_end, .affinity = .upstream };
        }

        if (local_x >= right_c.visual_x + right_c.advance) {
            if (!right_c.isRtl()) {
                if (!lm.is_hard_break and li + 1 < p.lines.len) {
                    return .{ .byte_offset = lm.end_byte, .affinity = .upstream };
                }
                return .{ .byte_offset = right_c.utf8_end, .affinity = .upstream };
            }
            return .{ .byte_offset = right_c.utf8_start, .affinity = .downstream };
        }

        const c = best_c orelse left_c;
        const mid = c.visual_x + c.advance * 0.5;
        if (!c.isRtl()) {
            return if (local_x < mid)
                .{ .byte_offset = c.utf8_start, .affinity = .downstream }
            else
                .{ .byte_offset = c.utf8_end, .affinity = .upstream };
        } else {
            return if (local_x >= mid)
                .{ .byte_offset = c.utf8_start, .affinity = .downstream }
            else
                .{ .byte_offset = c.utf8_end, .affinity = .upstream };
        }
    }

    pub fn hitTestPoint(self: Paragraph, local_pt: geom.Point) TextPosition {
        const p = self.inner orelse return .{ .byte_offset = 0, .affinity = .downstream };
        if (p.lines.len == 0) return .{ .byte_offset = 0, .affinity = .downstream };

        var li: usize = p.lines.len - 1;
        var y_acc: f32 = 0;
        for (p.lines, 0..) |lm, idx| {
            y_acc += lm.height;
            if (local_pt.y < y_acc or idx + 1 == p.lines.len) {
                li = idx;
                break;
            }
        }

        if (p.clusters.len > 0) {
            return hitTestClustersOnLine(p, li, local_pt.x);
        }

        const lm = p.lines[li];
        const byte_off = self.hitTestByteOnLine(li, local_pt.x);
        const aff: CaretAffinity = if (!lm.is_hard_break and li + 1 < p.lines.len and local_pt.x >= lm.left + lm.width)
            .upstream
        else
            .downstream;
        return .{ .byte_offset = byte_off, .affinity = aff };
    }

    pub fn moveCaretVertical(
        self: Paragraph,
        pos: TextPosition,
        preferred_x: ?f32,
        delta_lines: i32,
    ) struct { pos: TextPosition, preferred_x: f32 } {
        const cur = self.caretMetricsForPosition(pos);
        const target_x = preferred_x orelse cur.x;
        const p = self.inner orelse return .{ .pos = pos, .preferred_x = target_x };
        if (p.lines.len == 0 or delta_lines == 0) {
            return .{ .pos = pos, .preferred_x = target_x };
        }

        const next_i = @as(i64, cur.line_idx) + @as(i64, delta_lines);
        if (next_i < 0) {
            if (cur.line_idx == 0) {
                return .{
                    .pos = .{ .byte_offset = p.lines[0].start_byte, .affinity = .downstream },
                    .preferred_x = target_x,
                };
            }
            const next_pos: TextPosition = if (p.clusters.len > 0)
                hitTestClustersOnLine(p, 0, target_x)
            else
                .{ .byte_offset = self.hitTestByteOnLine(0, target_x), .affinity = .downstream };
            return .{ .pos = next_pos, .preferred_x = target_x };
        }

        const max_li: i64 = @intCast(p.lines.len - 1);
        if (next_i > max_li) {
            const last_li = p.lines.len - 1;
            if (cur.line_idx == last_li) {
                return .{
                    .pos = .{ .byte_offset = p.text.len, .affinity = .upstream },
                    .preferred_x = target_x,
                };
            }
            const next_pos: TextPosition = if (p.clusters.len > 0)
                hitTestClustersOnLine(p, last_li, target_x)
            else
                .{ .byte_offset = self.hitTestByteOnLine(last_li, target_x), .affinity = .downstream };
            return .{ .pos = next_pos, .preferred_x = target_x };
        }

        const target_li: usize = @intCast(next_i);
        const next_pos: TextPosition = if (p.clusters.len > 0)
            hitTestClustersOnLine(p, target_li, target_x)
        else
            .{ .byte_offset = self.hitTestByteOnLine(target_li, target_x), .affinity = .downstream };
        return .{ .pos = next_pos, .preferred_x = target_x };
    }

    fn emitSelectionBox(
        out: []TextBox,
        total_needed: *usize,
        line_y: f32,
        lm: LineMetric,
        line_idx: u32,
        x0: f32,
        x1: f32,
        asc: f32,
        desc: f32,
        dir: TextDirection,
        height_style: BoxHeightStyle,
    ) void {
        const w = x1 - x0;
        if (w <= 0) return;

        var rect_y = line_y;
        var rect_h = lm.height;
        if (height_style == .tight) {
            const use_asc = if (asc > 0) asc else lm.ascent;
            const use_desc = if (desc > 0) desc else lm.descent;
            if (use_asc + use_desc > 0) {
                const base_y = if (lm.baseline > 0) lm.baseline else use_asc;
                rect_y = line_y + base_y - use_asc;
                rect_h = use_asc + use_desc;
            }
        }

        const idx = total_needed.*;
        if (idx < out.len) {
            out[idx] = .{
                .rect = .{ .x = x0, .y = rect_y, .w = w, .h = rect_h },
                .line_idx = line_idx,
                .direction = dir,
            };
        }
        total_needed.* = idx + 1;
    }

    pub fn selectionRectsBuf(
        self: Paragraph,
        start_byte: usize,
        end_byte: usize,
        height_style: BoxHeightStyle,
        out: []TextBox,
    ) usize {
        const p = self.inner orelse return 0;
        if (p.lines.len == 0) return 0;

        const sel_start = @min(@min(start_byte, end_byte), p.text.len);
        const sel_end = @min(@max(start_byte, end_byte), p.text.len);
        if (sel_start >= sel_end) return 0;

        var total_needed: usize = 0;

        if (p.clusters.len == 0) {
            var y_acc: f32 = 0;
            const resolved_dir: TextDirection = if (p.base_direction == .rtl) .rtl else .ltr;
            for (p.lines, 0..) |lm, li| {
                const ov_s = @max(sel_start, lm.start_byte);
                const ov_e = @min(sel_end, lm.end_byte);
                if (ov_s < ov_e and lm.width > 0) {
                    emitSelectionBox(out, &total_needed, y_acc, lm, @intCast(li), lm.left, lm.left + lm.width, lm.ascent, lm.descent, resolved_dir, height_style);
                }
                if (lm.is_hard_break and lm.end_byte >= sel_start and lm.end_byte < sel_end) {
                    const font_sz = if (lm.ascent + lm.descent > 0) (lm.ascent + lm.descent) else @max(1.0, p.avg_advance / 0.55);
                    const nw = font_sz * 0.35;
                    const nx0 = if (resolved_dir == .rtl) lm.left - nw else lm.left + lm.width;
                    emitSelectionBox(out, &total_needed, y_acc, lm, @intCast(li), nx0, nx0 + nw, lm.ascent, lm.descent, resolved_dir, height_style);
                }
                y_acc += lm.height;
            }
            return total_needed;
        }

        // Jump to the first cluster overlapping `[sel_start, sel_end)`.
        var lo: usize = 0;
        var hi: usize = p.clusters.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (p.clusters[mid].utf8_end <= sel_start) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        var open = false;
        var run_li: u32 = 0;
        var run_y: f32 = 0;
        var run_x0: f32 = 0;
        var run_x1: f32 = 0;
        var run_asc: f32 = 0;
        var run_desc: f32 = 0;
        var run_dir: TextDirection = .ltr;

        var tracked_li: usize = 0;
        var tracked_y: f32 = 0;

        for (p.clusters[lo..]) |c| {
            if (c.utf8_start >= sel_end) break;

            const li = @min(@as(usize, c.line_idx), p.lines.len - 1);
            while (tracked_li < li) : (tracked_li += 1) {
                tracked_y += p.lines[tracked_li].height;
            }

            if (c.flags.is_trailing_ws and !c.flags.is_hard_break and c.advance <= 0) continue;

            var bx0: f32 = 0;
            var bx1: f32 = 0;
            var b_asc: f32 = c.ascent;
            var b_desc: f32 = c.descent;
            const b_dir: TextDirection = if (c.isRtl())
                .rtl
            else if (c.flags.is_hard_break and p.base_direction == .rtl)
                .rtl
            else
                .ltr;

            if (c.flags.is_hard_break) {
                const lm = p.lines[li];
                const font_sz = if (c.ascent + c.descent > 0)
                    (c.ascent + c.descent)
                else if (lm.ascent + lm.descent > 0)
                    (lm.ascent + lm.descent)
                else
                    @max(1.0, p.avg_advance / 0.55);
                const narrow_w = font_sz * 0.35;
                if (b_dir == .rtl) {
                    bx0 = lm.left - narrow_w;
                    bx1 = lm.left;
                } else {
                    bx0 = lm.left + lm.width;
                    bx1 = lm.left + lm.width + narrow_w;
                }
                if (b_asc <= 0) b_asc = lm.ascent;
                if (b_desc <= 0) b_desc = lm.descent;
            } else {
                if (c.advance <= 0) continue;
                bx0 = c.visual_x;
                bx1 = c.visual_x + c.advance;
            }

            const c_li_u32: u32 = @intCast(li);
            if (open and run_li == c_li_u32 and run_dir == b_dir and bx0 <= run_x1 + 0.5 and bx1 >= run_x0 - 0.5) {
                run_x0 = @min(run_x0, bx0);
                run_x1 = @max(run_x1, bx1);
                run_asc = @max(run_asc, b_asc);
                run_desc = @max(run_desc, b_desc);
            } else {
                if (open) {
                    emitSelectionBox(out, &total_needed, run_y, p.lines[run_li], run_li, run_x0, run_x1, run_asc, run_desc, run_dir, height_style);
                }
                open = true;
                run_li = c_li_u32;
                run_y = tracked_y;
                run_x0 = bx0;
                run_x1 = bx1;
                run_asc = b_asc;
                run_desc = b_desc;
                run_dir = b_dir;
            }
        }

        if (open) {
            emitSelectionBox(out, &total_needed, run_y, p.lines[run_li], run_li, run_x0, run_x1, run_asc, run_desc, run_dir, height_style);
        }

        return total_needed;
    }

    pub fn selectionRects(
        self: Paragraph,
        gpa: std.mem.Allocator,
        start_byte: usize,
        end_byte: usize,
        height_style: BoxHeightStyle,
    ) ![]TextBox {
        var stack: [16]TextBox = undefined;
        const total = self.selectionRectsBuf(start_byte, end_byte, height_style, &stack);
        if (total == 0) return &.{};
        const res = try gpa.alloc(TextBox, total);
        if (total <= stack.len) {
            @memcpy(res, stack[0..total]);
        } else {
            _ = self.selectionRectsBuf(start_byte, end_byte, height_style, res);
        }
        return res;
    }

    /// Map a local horizontal X coordinate on `line_idx` to the nearest UTF-8 byte boundary.
    pub fn hitTestByteOnLine(self: Paragraph, line_idx: usize, local_x: f32) usize {
        const p = self.inner orelse return 0;
        if (p.lines.len == 0) return 0;
        const clamped_idx = @min(line_idx, p.lines.len - 1);
        const lm = p.lines[clamped_idx];
        if (p.clusters.len > 0) {
            const pos = hitTestClustersOnLine(p, clamped_idx, local_x);
            return std.math.clamp(pos.byte_offset, lm.start_byte, lm.end_byte);
        }
        if (p.native_para) |np| {
            if (p.native_hit_test) |htFn| {
                return htFn(np, p.text, p.lines, line_idx, local_x);
            }
        }
        if (local_x <= 0 or p.avg_advance <= 0) return lm.start_byte;
        if (local_x >= lm.width) return lm.end_byte;

        var cur_x: f32 = 0;
        var i: usize = lm.start_byte;
        while (i < lm.end_byte) {
            const seq_len = std.unicode.utf8ByteSequenceLength(p.text[i]) catch 1;
            const next_i = @min(i + seq_len, lm.end_byte);
            const cp = std.unicode.utf8Decode(p.text[i..next_i]) catch ' ';
            const adv = glyphAdvance(cp, p.avg_advance);
            if (local_x < cur_x + adv * 0.5) return i;
            cur_x += adv;
            i = next_i;
        }
        return lm.end_byte;
    }
};

fn isWideCodepoint(cp: u21) bool {
    return (cp >= 0x1100 and cp <= 0x115F) or
        (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF);
}

fn glyphAdvance(cp: u21, narrow_advance: f32) f32 {
    if (cp == '\t') return narrow_advance * 4.0;
    return if (isWideCodepoint(cp)) narrow_advance * 2.0 else narrow_advance;
}

pub const PathOp = union(enum) {
    move_to: geom.Point,
    line_to: geom.Point,
    quad_to: struct { ctrl: geom.Point, to: geom.Point },
    cubic_to: struct { c1: geom.Point, c2: geom.Point, to: geom.Point },
    close,
};

pub fn computePathOpsHash(ops: []const PathOp) u64 {
    var h = std.hash.Wyhash.init(0x5A52_5054);
    const len_u64: u64 = ops.len;
    h.update(std.mem.asBytes(&len_u64));
    for (ops) |op| {
        const tag: u8 = @backingInt(op);
        h.update(&.{tag});
        switch (op) {
            .move_to => |p| {
                const bits = [2]u32{ @bitCast(p.x), @bitCast(p.y) };
                h.update(std.mem.asBytes(&bits));
            },
            .line_to => |p| {
                const bits = [2]u32{ @bitCast(p.x), @bitCast(p.y) };
                h.update(std.mem.asBytes(&bits));
            },
            .quad_to => |q| {
                const bits = [4]u32{ @bitCast(q.ctrl.x), @bitCast(q.ctrl.y), @bitCast(q.to.x), @bitCast(q.to.y) };
                h.update(std.mem.asBytes(&bits));
            },
            .cubic_to => |c| {
                const bits = [6]u32{
                    @bitCast(c.c1.x), @bitCast(c.c1.y),
                    @bitCast(c.c2.x), @bitCast(c.c2.y),
                    @bitCast(c.to.x), @bitCast(c.to.y),
                };
                h.update(std.mem.asBytes(&bits));
            },
            .close => {},
        }
    }
    return h.final();
}

pub fn refinePathBounds(ops: []const PathOp, io_bounds: *geom.Rect) void {
    if (ops.len == 0) return;
    var min_x = std.math.inf(f32);
    var min_y = std.math.inf(f32);
    var max_x = -std.math.inf(f32);
    var max_y = -std.math.inf(f32);
    var cur = geom.Point{};
    const incl = struct {
        fn add(p: geom.Point, x0: *f32, y0: *f32, x1: *f32, y1: *f32) void {
            x0.* = @min(x0.*, p.x);
            y0.* = @min(y0.*, p.y);
            x1.* = @max(x1.*, p.x);
            y1.* = @max(y1.*, p.y);
        }
    }.add;
    for (ops) |op| {
        switch (op) {
            .move_to => |pt| {
                incl(pt, &min_x, &min_y, &max_x, &max_y);
                cur = pt;
            },
            .line_to => |pt| {
                incl(pt, &min_x, &min_y, &max_x, &max_y);
                cur = pt;
            },
            .quad_to => |q| {
                var step: usize = 1;
                while (step <= 8) : (step += 1) {
                    const t = @as(f32, @floatFromInt(step)) / 8.0;
                    const u = 1.0 - t;
                    const px = u * u * cur.x + 2.0 * u * t * q.ctrl.x + t * t * q.to.x;
                    const py = u * u * cur.y + 2.0 * u * t * q.ctrl.y + t * t * q.to.y;
                    incl(.{ .x = px, .y = py }, &min_x, &min_y, &max_x, &max_y);
                }
                cur = q.to;
            },
            .cubic_to => |c| {
                var step: usize = 1;
                while (step <= 12) : (step += 1) {
                    const t = @as(f32, @floatFromInt(step)) / 12.0;
                    const u = 1.0 - t;
                    const px = u * u * u * cur.x + 3.0 * u * u * t * c.c1.x + 3.0 * u * t * t * c.c2.x + t * t * t * c.to.x;
                    const py = u * u * u * cur.y + 3.0 * u * u * t * c.c1.y + 3.0 * u * t * t * c.c2.y + t * t * t * c.to.y;
                    incl(.{ .x = px, .y = py }, &min_x, &min_y, &max_x, &max_y);
                }
                cur = c.to;
            },
            .close => {},
        }
    }
    if (max_x > min_x and max_y > min_y) {
        io_bounds.* = .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };
    }
}

fn ptSegDistSq(pt: geom.Point, a: geom.Point, b: geom.Point) f32 {
    const vx = b.x - a.x;
    const vy = b.y - a.y;
    const len_sq = vx * vx + vy * vy;
    if (len_sq < 1e-6) {
        const dx = pt.x - a.x;
        const dy = pt.y - a.y;
        return dx * dx + dy * dy;
    }
    const cross = (pt.x - a.x) * vy - (pt.y - a.y) * vx;
    return (cross * cross) / len_sq;
}

fn appendFlattenedQuad(
    gpa: std.mem.Allocator,
    pts: *std.ArrayListUnmanaged(geom.Point),
    p0: geom.Point,
    ctrl: geom.Point,
    p2: geom.Point,
    tol_sq: f32,
    depth: u8,
) !void {
    const dx = p0.x - 2.0 * ctrl.x + p2.x;
    const dy = p0.y - 2.0 * ctrl.y + p2.y;
    if (depth >= 8 or (dx * dx + dy * dy) <= tol_sq * 16.0) {
        try pts.append(gpa, p2);
        return;
    }
    const m01 = geom.Point{ .x = (p0.x + ctrl.x) * 0.5, .y = (p0.y + ctrl.y) * 0.5 };
    const m12 = geom.Point{ .x = (ctrl.x + p2.x) * 0.5, .y = (ctrl.y + p2.y) * 0.5 };
    const mid = geom.Point{ .x = (m01.x + m12.x) * 0.5, .y = (m01.y + m12.y) * 0.5 };
    try appendFlattenedQuad(gpa, pts, p0, m01, mid, tol_sq, depth + 1);
    try appendFlattenedQuad(gpa, pts, mid, m12, p2, tol_sq, depth + 1);
}

fn appendFlattenedCubic(
    gpa: std.mem.Allocator,
    pts: *std.ArrayListUnmanaged(geom.Point),
    p0: geom.Point,
    c1: geom.Point,
    c2: geom.Point,
    p3: geom.Point,
    tol_sq: f32,
    depth: u8,
) !void {
    const d1 = ptSegDistSq(c1, p0, p3);
    const d2 = ptSegDistSq(c2, p0, p3);
    if (depth >= 8 or @max(d1, d2) <= tol_sq) {
        try pts.append(gpa, p3);
        return;
    }
    const m01 = geom.Point{ .x = (p0.x + c1.x) * 0.5, .y = (p0.y + c1.y) * 0.5 };
    const m12 = geom.Point{ .x = (c1.x + c2.x) * 0.5, .y = (c1.y + c2.y) * 0.5 };
    const m23 = geom.Point{ .x = (c2.x + p3.x) * 0.5, .y = (c2.y + p3.y) * 0.5 };
    const q0 = geom.Point{ .x = (m01.x + m12.x) * 0.5, .y = (m01.y + m12.y) * 0.5 };
    const q1 = geom.Point{ .x = (m12.x + m23.x) * 0.5, .y = (m12.y + m23.y) * 0.5 };
    const mid = geom.Point{ .x = (q0.x + q1.x) * 0.5, .y = (q0.y + q1.y) * 0.5 };
    try appendFlattenedCubic(gpa, pts, p0, m01, q0, mid, tol_sq, depth + 1);
    try appendFlattenedCubic(gpa, pts, mid, q1, m23, p3, tol_sq, depth + 1);
}

pub const FlattenedSubpath = struct {
    start: u32,
    len: u32,
    closed: bool,
};

pub fn flattenPathOps(
    gpa: std.mem.Allocator,
    ops: []const PathOp,
    flatten_tol: f32,
    out_pts: *std.ArrayListUnmanaged(geom.Point),
    out_subpaths: *std.ArrayListUnmanaged(FlattenedSubpath),
) !void {
    out_pts.clearRetainingCapacity();
    out_subpaths.clearRetainingCapacity();
    const tol = @max(flatten_tol, 0.05);
    const tol_sq = tol * tol;

    var cur_start: u32 = 0;
    var has_sub = false;
    var last_pt = geom.Point{};

    for (ops) |op| {
        switch (op) {
            .move_to => |pt| {
                if (has_sub) {
                    const len: u32 = @as(u32, @intCast(out_pts.items.len)) - cur_start;
                    if (len >= 2) try out_subpaths.append(gpa, .{ .start = cur_start, .len = len, .closed = false });
                }
                cur_start = @intCast(out_pts.items.len);
                try out_pts.append(gpa, pt);
                last_pt = pt;
                has_sub = true;
            },
            .line_to => |pt| {
                if (!has_sub) {
                    cur_start = @intCast(out_pts.items.len);
                    has_sub = true;
                }
                try out_pts.append(gpa, pt);
                last_pt = pt;
            },
            .quad_to => |q| {
                if (!has_sub) {
                    cur_start = @intCast(out_pts.items.len);
                    try out_pts.append(gpa, last_pt);
                    has_sub = true;
                }
                try appendFlattenedQuad(gpa, out_pts, last_pt, q.ctrl, q.to, tol_sq, 0);
                last_pt = q.to;
            },
            .cubic_to => |c| {
                if (!has_sub) {
                    cur_start = @intCast(out_pts.items.len);
                    try out_pts.append(gpa, last_pt);
                    has_sub = true;
                }
                try appendFlattenedCubic(gpa, out_pts, last_pt, c.c1, c.c2, c.to, tol_sq, 0);
                last_pt = c.to;
            },
            .close => {
                if (has_sub) {
                    const len: u32 = @as(u32, @intCast(out_pts.items.len)) - cur_start;
                    if (len >= 2) try out_subpaths.append(gpa, .{ .start = cur_start, .len = len, .closed = true });
                    last_pt = out_pts.items[cur_start];
                    has_sub = false;
                }
            },
        }
    }
    if (has_sub) {
        const len: u32 = @as(u32, @intCast(out_pts.items.len)) - cur_start;
        if (len >= 2) try out_subpaths.append(gpa, .{ .start = cur_start, .len = len, .closed = false });
    }
}

/// Flatten `ops` in local coordinates and emit arc-length dashed `move_to`/`line_to` subpaths
/// using an even-length, positive-period `dash` pattern.
pub fn buildDashedPathOps(
    gpa: std.mem.Allocator,
    ops: []const PathOp,
    dash: []const f32,
    dash_offset: f32,
    flatten_tol: f32,
    out_ops: *std.ArrayListUnmanaged(PathOp),
) !void {
    out_ops.clearRetainingCapacity();
    if (ops.len == 0 or dash.len < 2 or (dash.len % 2) != 0) return;

    var period: f32 = 0;
    for (dash) |d| {
        if (!std.math.isFinite(d) or d < 0) return;
        period += d;
    }
    if (period <= 1e-4) return;

    var pts: std.ArrayListUnmanaged(geom.Point) = .empty;
    defer pts.deinit(gpa);
    var subs: std.ArrayListUnmanaged(FlattenedSubpath) = .empty;
    defer subs.deinit(gpa);
    try flattenPathOps(gpa, ops, flatten_tol, &pts, &subs);
    if (subs.items.len == 0) return;

    const clean_off = if (std.math.isFinite(dash_offset)) dash_offset else 0.0;
    var phase = @mod(clean_off, period);
    if (phase < 0) phase += period;

    var init_idx: usize = 0;
    var init_rem: f32 = dash[0];
    var rem_phase = phase;
    while (init_idx < dash.len) : (init_idx += 1) {
        const d = dash[init_idx];
        if (rem_phase < d or (rem_phase == 0 and d == 0)) {
            init_rem = d - rem_phase;
            break;
        }
        rem_phase -= d;
    }
    if (init_idx >= dash.len) {
        init_idx = 0;
        init_rem = dash[0];
    }

    for (subs.items) |sub| {
        if (sub.len < 2) continue;
        const sub_pts = pts.items[sub.start .. sub.start + sub.len];
        const seg_count: usize = if (sub.closed) sub_pts.len else sub_pts.len - 1;

        var pat_idx = init_idx;
        var pat_rem = init_rem;
        var pen_down = false;

        var si: usize = 0;
        while (si < seg_count) : (si += 1) {
            const a = sub_pts[si];
            const b = sub_pts[(si + 1) % sub_pts.len];
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const seg_len = @sqrt(dx * dx + dy * dy);
            if (seg_len <= 1e-6) continue;
            const inv_len = 1.0 / seg_len;

            var dist: f32 = 0.0;
            var zero_guard: usize = 0;
            while (true) {
                if (pat_rem <= 1e-6) {
                    const was_on = (pat_idx % 2) == 0;
                    if (was_on and dash[pat_idx] <= 1e-6) {
                        const t = dist * inv_len;
                        const p0 = geom.Point{ .x = a.x + dx * t, .y = a.y + dy * t };
                        // Emit a 1e-3 tangent micro-segment so square/round caps orient along the path.
                        const p1 = geom.Point{
                            .x = p0.x + dx * inv_len * 1e-3,
                            .y = p0.y + dy * inv_len * 1e-3,
                        };
                        try out_ops.append(gpa, .{ .move_to = p0 });
                        try out_ops.append(gpa, .{ .line_to = p1 });
                        pen_down = false;
                    }
                    pat_idx = (pat_idx + 1) % dash.len;
                    pat_rem = dash[pat_idx];
                    if (was_on) pen_down = false;
                    zero_guard += 1;
                    if (zero_guard > dash.len * 2) break;
                    continue;
                }
                zero_guard = 0;

                const rem_seg = seg_len - dist;
                if (rem_seg <= 1e-6) break;

                const step = @min(rem_seg, pat_rem);
                const t0 = dist * inv_len;
                const t1 = (dist + step) * inv_len;
                const p0 = geom.Point{ .x = a.x + dx * t0, .y = a.y + dy * t0 };
                const p1 = geom.Point{ .x = a.x + dx * t1, .y = a.y + dy * t1 };

                if ((pat_idx % 2) == 0) {
                    if (!pen_down) {
                        try out_ops.append(gpa, .{ .move_to = p0 });
                        pen_down = true;
                    }
                    try out_ops.append(gpa, .{ .line_to = p1 });
                } else {
                    pen_down = false;
                }
                dist += step;
                pat_rem -= step;
            }
        }
    }
}

pub const Path = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        ops: []PathOp,
        bounds: geom.Rect,
        content_hash: u64 = 0,
        fill_rule: geom.FillRule = .non_zero,
        native_path: ?*anyopaque = null,
        native_release: ?NativeReleaseFn = null,
    };

    pub fn retain(self: Path) Path {
        if (self.inner) |p| _ = p.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *Path) void {
        if (self.inner) |p| {
            self.inner = null;
            if (p.refs.fetchSub(1, .acq_rel) == 1) {
                if (p.native_path != null) {
                    if (p.native_release) |relFn| relFn(p.native_path);
                }
                const gpa = p.gpa;
                gpa.free(p.ops);
                gpa.destroy(p);
            }
        }
    }

    pub fn valid(self: Path) bool {
        return self.inner != null;
    }

    pub fn bounds(self: Path) geom.Rect {
        return if (self.inner) |p| p.bounds else .{};
    }

    pub fn fillRule(self: Path) geom.FillRule {
        return if (self.inner) |p| p.fill_rule else .non_zero;
    }
};

/// Hint controlling whether an owned RGBA8 texture is eligible for backend
/// streaming GPU texture-handle reuse (e.g. unsealed animated GIF/WebP frames).
pub const TextureUsage = enum(u8) {
    static,
    streaming,
};

/// Cross-backend static RGBA8 GPU texture handle (icons, decoded bitmaps, GIF ring slots).
pub const Texture = struct {
    inner: ?*Inner = null,
    w: u32 = 0,
    h: u32 = 0,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        byte_len: usize,
        usage: TextureUsage = .static,
        cpu_rgba: ?[]u8 = null,
        owned_rgba: ?[*]const u8 = null,
        native_tex_atomic: std.atomic.Value(?*anyopaque) = .init(null),
        native_release_atomic: std.atomic.Value(?NativeReleaseFn) = .init(null),
        owned_released: std.atomic.Value(bool) = .init(false),
        on_release: ?ext.ReleaseFn = null,
        release_ctx: ?*anyopaque = null,

        pub inline fn getNativeTex(self: *const Inner) ?*anyopaque {
            return self.native_tex_atomic.load(.acquire);
        }

        pub inline fn setNativeTex(self: *Inner, ptr: ?*anyopaque, rel: ?NativeReleaseFn) void {
            self.native_release_atomic.store(rel, .release);
            self.native_tex_atomic.store(ptr, .release);
        }

        /// Atomically publish a lazily uploaded native handle if none is present yet.
        /// Returns `true` if published, `false` if another thread beat us to it.
        pub fn publishLazyNativeTex(self: *Inner, ptr: *anyopaque, rel: NativeReleaseFn) bool {
            self.native_release_atomic.store(rel, .release);
            return self.native_tex_atomic.cmpxchgStrong(null, ptr, .acq_rel, .acquire) == null;
        }

        /// Release caller-owned CPU backing bytes at most once (thread-safe).
        pub fn releaseOwnedCpuOnce(self: *Inner) void {
            if (self.owned_released.swap(true, .acq_rel)) return;
            self.owned_rgba = null;
            if (self.on_release) |cb| {
                const ctx = self.release_ctx;
                self.on_release = null;
                self.release_ctx = null;
                cb(ctx);
            }
        }
    };

    pub fn createFromRgba(gpa: std.mem.Allocator, rgba: []const u8, w: u32, h: u32) ?Texture {
        if (w == 0 or h == 0) return null;
        const px_count = std.math.mul(usize, w, h) catch return null;
        const expected = std.math.mul(usize, px_count, 4) catch return null;
        if (rgba.len != expected) return null;

        const cpu_copy = gpa.dupe(u8, rgba) catch return null;

        const inner = gpa.create(Inner) catch {
            gpa.free(cpu_copy);
            return null;
        };
        inner.* = .{
            .gpa = gpa,
            .byte_len = expected,
            .cpu_rgba = cpu_copy,
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn createFromRgbaOwned(
        gpa: std.mem.Allocator,
        len: usize,
        w: u32,
        h: u32,
        on_release: ext.ReleaseFn,
        release_ctx: ?*anyopaque,
    ) ?Texture {
        if (w == 0 or h == 0) {
            on_release(release_ctx);
            return null;
        }
        const px_count = std.math.mul(usize, w, h) catch {
            on_release(release_ctx);
            return null;
        };
        const expected = std.math.mul(usize, px_count, 4) catch {
            on_release(release_ctx);
            return null;
        };
        if (len != expected) {
            on_release(release_ctx);
            return null;
        }
        const inner = gpa.create(Inner) catch {
            on_release(release_ctx);
            return null;
        };
        inner.* = .{
            .gpa = gpa,
            .byte_len = expected,
            .on_release = on_release,
            .release_ctx = release_ctx,
        };
        return .{ .inner = inner, .w = w, .h = h };
    }

    pub fn retain(self: Texture) Texture {
        if (self.inner) |t| _ = t.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *Texture) void {
        if (self.inner) |t| {
            self.inner = null;
            if (t.refs.fetchSub(1, .acq_rel) == 1) {
                if (t.native_tex_atomic.load(.acquire)) |nt| {
                    if (t.native_release_atomic.load(.acquire)) |relFn| relFn(nt);
                }
                if (t.cpu_rgba) |buf| t.gpa.free(buf);
                t.releaseOwnedCpuOnce();
                t.gpa.destroy(t);
            }
        }
    }

    pub fn valid(self: Texture) bool {
        return self.inner != null;
    }
};

pub const RecordedGradient = union(enum) {
    linear: struct { start: geom.Point, end: geom.Point },
    radial: struct {
        center: geom.Point,
        radius: f32,
        radius_y: f32 = 0.0,
        start_center: geom.Point = .{},
        start_radius: f32 = 0.0,
        is_conical: bool = false,
    },
    sweep: struct { center: geom.Point, start_deg: f32, end_deg: f32 },
};

pub const RecordedRadialGrad = struct {
    rrect: geom.RRect,
    center: geom.Point,
    radius: f32,
    radius_y: f32 = 0.0,
    start_center: geom.Point = .{},
    start_radius: f32 = 0.0,
    is_conical: bool = false,
    stops_off: u32,
    stops_len: u32,
};

pub const RecordedRRectDiff = struct {
    outer: geom.RRect,
    inner: geom.RRect,
    color: geom.Color,
};

pub const RecordedFillPathGrad = struct {
    path: Path,
    bounds: geom.Rect,
    grad: RecordedGradient,
    stops_off: u32,
    stops_len: u32,
};

pub const RecordedStrokePath = struct {
    path: Path,
    bounds: geom.Rect,
    color: geom.Color,
    width: f32,
    cap: geom.StrokeCap = .round,
    join: geom.StrokeJoin = .round,
    miter_limit: f32 = 4.0,
    dash_off: u32 = 0,
    dash_len: u32 = 0,
    dash_offset: f32 = 0.0,
};

pub const RecordedStrokePathGrad = struct {
    path: Path,
    bounds: geom.Rect,
    grad: RecordedGradient,
    stops_off: u32,
    stops_len: u32,
    width: f32,
    cap: geom.StrokeCap = .round,
    join: geom.StrokeJoin = .round,
    miter_limit: f32 = 4.0,
    dash_off: u32 = 0,
    dash_len: u32 = 0,
    dash_offset: f32 = 0.0,
};

pub const RecordedDrawVertices = struct {
    texture: ?Texture = null,
    verts_off: u32,
    verts_len: u32,
    indices_off: u32,
    /// `0` indicates a non-indexed triangle list; `> 0` slices `aux.mesh_indices[indices_off..]`.
    indices_len: u32,
    /// Precomputed local-space AABB used by `beginDrawPasses` for offscreen layer / blur sizing.
    bounds: geom.Rect,
    sampling: geom.Sampling = .linear,
    premultiplied_alpha: bool = false,
    dark_color: ?geom.Color = null,
};

pub const DisplayListAux = struct {
    color_filters: []geom.ColorFilter = &.{},
    rrect_diffs: []RecordedRRectDiff = &.{},
    radial_grads: []RecordedRadialGrad = &.{},
    box_shadows: []BoxShadow = &.{},
    backdrop_filters: []geom.BackdropFilter = &.{},
    fill_path_grads: []RecordedFillPathGrad = &.{},
    stroke_paths: []RecordedStrokePath = &.{},
    stroke_path_grads: []RecordedStrokePathGrad = &.{},
    paint_spans: []PaintSpan = &.{},
    external_textures: []ExternalTextureCommand = &.{},
    mesh_vertices: []MeshVertex = &.{},
    mesh_indices: []u16 = &.{},
    draw_vertices: []RecordedDrawVertices = &.{},

    pub fn deinit(self: *DisplayListAux, gpa: std.mem.Allocator) void {
        for (self.fill_path_grads) |*fg| fg.path.release();
        for (self.stroke_paths) |*sp| sp.path.release();
        for (self.stroke_path_grads) |*sg| sg.path.release();
        for (self.draw_vertices) |*dv| {
            if (dv.texture) |*t| t.release();
        }
        if (self.color_filters.len > 0) gpa.free(self.color_filters);
        if (self.rrect_diffs.len > 0) gpa.free(self.rrect_diffs);
        if (self.radial_grads.len > 0) gpa.free(self.radial_grads);
        if (self.box_shadows.len > 0) gpa.free(self.box_shadows);
        if (self.backdrop_filters.len > 0) gpa.free(self.backdrop_filters);
        if (self.fill_path_grads.len > 0) gpa.free(self.fill_path_grads);
        if (self.stroke_paths.len > 0) gpa.free(self.stroke_paths);
        if (self.stroke_path_grads.len > 0) gpa.free(self.stroke_path_grads);
        if (self.paint_spans.len > 0) gpa.free(self.paint_spans);
        if (self.external_textures.len > 0) gpa.free(self.external_textures);
        if (self.mesh_vertices.len > 0) gpa.free(self.mesh_vertices);
        if (self.mesh_indices.len > 0) gpa.free(self.mesh_indices);
        if (self.draw_vertices.len > 0) gpa.free(self.draw_vertices);
        self.* = .{};
    }
};

pub const RecordedOp = union(enum) {
    save,
    save_layer: struct {
        bounds: geom.Rect,
        opacity: f32,
        blend_mode: geom.BlendMode,
        color_filter_idx: ?u32,
        image_filter: ?geom.ImageFilter,
    },
    restore,
    translate: geom.Point,
    scale: geom.Point,
    rotate_deg: f32,
    concat: geom.Mat2D,
    set_transform: geom.Mat2D,
    clip_rect: geom.Rect,
    clip_rrect: geom.RRect,
    clip_path: struct { path: Path, bounds: geom.Rect },
    set_blend_mode: geom.BlendMode,
    set_color_filter: ?u32,
    set_image_filter: ?geom.ImageFilter,
    draw_paint: geom.Color,
    fill_rect: struct { rect: geom.Rect, color: geom.Color },
    fill_rrect: struct { rrect: geom.RRect, color: geom.Color },
    fill_rrect_diff: u32,
    clear_rrect: geom.RRect,
    stroke_rrect: struct { rrect: geom.RRect, color: geom.Color, width: f32 },
    fill_linear_gradient: struct {
        rrect: geom.RRect,
        start: geom.Point,
        end: geom.Point,
        stops_off: u32,
        stops_len: u32,
    },
    fill_radial_gradient: u32,
    fill_sweep_gradient: struct {
        rrect: geom.RRect,
        center: geom.Point,
        start_deg: f32,
        end_deg: f32,
        stops_off: u32,
        stops_len: u32,
    },
    box_shadow: u32,
    backdrop_filter: u32,
    draw_line: struct { p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32 },
    fill_path: struct { path: Path, bounds: geom.Rect, color: geom.Color },
    fill_path_gradient: u32,
    stroke_path: u32,
    stroke_path_gradient: u32,
    draw_texture: struct {
        tex: Texture,
        src: geom.Rect,
        dst: geom.Rect,
        sampling: geom.Sampling,
    },
    draw_paragraph: struct {
        para: Paragraph,
        origin: geom.Point,
        size: geom.Size,
        span_start: u32 = 0,
        span_len: u32 = 0,
    },
    draw_external_texture: u32,
    draw_vertices: u32,
    draw_display_list: struct { child: DisplayList, bounds: geom.Rect, offset: geom.Point, opacity: f32 },
};

fn releaseOpHandles(op: *RecordedOp) void {
    switch (op.*) {
        .clip_path => |*cp| cp.path.release(),
        .fill_path => |*fp| fp.path.release(),
        .draw_texture => |*dt| dt.tex.release(),
        .draw_paragraph => |*dp| dp.para.release(),
        .draw_display_list => |*dd| dd.child.release(),
        else => {},
    }
}

/// Immutable, thread-safe ref-counted display list recorded by `Recorder`.
pub const DisplayList = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        cull_bounds: geom.Rect,
        ops: []RecordedOp,
        grad_stops: []geom.GradientStop,
        dash_intervals: []f32 = &.{},
        aux: DisplayListAux = .{},
        native_dl: ?*anyopaque = null,
        native_release: ?NativeReleaseFn = null,
    };

    pub fn retain(self: DisplayList) DisplayList {
        if (self.inner) |d| _ = d.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *DisplayList) void {
        if (self.inner) |d| {
            self.inner = null;
            if (d.refs.fetchSub(1, .acq_rel) == 1) {
                if (d.native_dl != null) {
                    if (d.native_release) |relFn| relFn(d.native_dl);
                }
                const gpa = d.gpa;
                for (d.ops) |*op| releaseOpHandles(op);
                d.aux.deinit(gpa);
                if (d.dash_intervals.len > 0) gpa.free(d.dash_intervals);
                if (d.grad_stops.len > 0) gpa.free(d.grad_stops);
                gpa.free(d.ops);
                gpa.destroy(d);
            }
        }
    }

    pub fn valid(self: DisplayList) bool {
        return self.inner != null;
    }

    pub fn bounds(self: DisplayList) geom.Rect {
        return if (self.inner) |d| d.cull_bounds else .{};
    }

    pub fn ops(self: DisplayList) []const RecordedOp {
        return if (self.inner) |d| d.ops else &.{};
    }

    pub fn opCount(self: DisplayList) usize {
        return self.ops().len;
    }

    pub fn paintSpansSlice(self: DisplayList, span_start: u32, span_len: u32) []const PaintSpan {
        if (span_len == 0) return &.{};
        const d = self.inner orelse return &.{};
        const start: usize = span_start;
        const end: usize = @min(start + @as(usize, span_len), d.aux.paint_spans.len);
        if (start >= end) return &.{};
        return d.aux.paint_spans[start..end];
    }

    pub fn paintSpans(self: DisplayList, op: RecordedOp) []const PaintSpan {
        return switch (op) {
            .draw_paragraph => |dp| self.paintSpansSlice(dp.span_start, dp.span_len),
            else => &.{},
        };
    }
};

/// Parameterizes mutable canvas builders with default backend hooks at comptime
/// while producing the exact same concrete Paragraph, Path, and DisplayList types.
pub fn BoundBuilders(comptime default_hooks: *const CanvasHooks, comptime eager_typo: bool) type {
    return struct {
        const Outer = @This();

        pub const FontContext = struct {
            const Self = @This();
            const OwnedRelease = struct {
                on_release: FontBufferReleaseFn,
                ctx: ?*anyopaque,
                bytes: []const u8,
            };
            gpa: std.mem.Allocator,
            registered_families: std.ArrayListUnmanaged([]u8) = .empty,
            owned_releases: std.ArrayListUnmanaged(OwnedRelease) = .empty,
            native_typo: ?*anyopaque = null,
            hooks: *const CanvasHooks = default_hooks,
            lazy_typo_create: bool = false,

            pub fn initWithHooks(gpa: std.mem.Allocator, hooks: *const CanvasHooks, eager_create: bool) Self {
                return .{
                    .gpa = gpa,
                    .native_typo = if (eager_create)
                        (if (hooks.typo_create) |createFn| createFn(gpa) else null)
                    else
                        null,
                    .hooks = hooks,
                    .lazy_typo_create = !eager_create,
                };
            }

            pub fn init(gpa: std.mem.Allocator) Self {
                return initWithHooks(gpa, default_hooks, eager_typo);
            }

            pub fn deinit(self: *Self) void {
                if (self.native_typo) |raw| {
                    if (self.hooks.typo_release) |relFn| relFn(raw);
                    self.native_typo = null;
                }
                for (self.owned_releases.items) |r| {
                    r.on_release(r.ctx, r.bytes);
                }
                self.owned_releases.deinit(self.gpa);
                self.owned_releases = .empty;
                for (self.registered_families.items) |name| {
                    self.gpa.free(name);
                }
                self.registered_families.deinit(self.gpa);
                self.registered_families = .empty;
            }

            pub fn registerMemoryFont(self: *Self, font_bytes: []const u8, family_alias: []const u8) !void {
                if (font_bytes.len == 0 or family_alias.len == 0) return error.InvalidFontData;
                try self.registerMemoryFontEx(font_bytes, .{ .family_alias = family_alias });
            }

            pub fn registerMemoryFontEx(self: *Self, font_bytes: []const u8, opts: MemoryFontOptions) !void {
                try self.registerMemoryFontOwned(font_bytes, null, null, opts);
            }

            /// Registers a caller-owned font buffer without copying into backend storage when supported.
            /// Ownership contract (matching `Engine.createTextureRgbaOwned`): if `on_release` is non-null,
            /// it is ALWAYS invoked exactly once — either before returning an error, or once the engine
            /// and all derived `Paragraph` instances release their last reference to `font_bytes`.
            pub fn registerMemoryFontOwned(
                self: *Self,
                font_bytes: []const u8,
                on_release: ?FontBufferReleaseFn,
                release_ctx: ?*anyopaque,
                opts: MemoryFontOptions,
            ) !void {
                var release_transferred = false;
                errdefer if (!release_transferred) {
                    if (on_release) |cb| cb(release_ctx, font_bytes);
                };

                if (font_bytes.len == 0) return error.InvalidFontData;
                if (self.native_typo == null and self.lazy_typo_create) {
                    if (self.hooks.typo_create) |createFn| {
                        self.native_typo = createFn(self.gpa) orelse return error.OutOfMemory;
                    }
                }

                var resolved_buf: [256]u8 = undefined;
                var resolved_family: []const u8 = opts.family_alias orelse "";
                if (self.hooks.typo_register_font_ex) |regExFn| {
                    release_transferred = true; // hook guarantees calling on_release on error or final drop
                    resolved_family = try regExFn(self.native_typo, font_bytes, on_release, release_ctx, opts, &resolved_buf);
                } else {
                    if (self.hooks.typo_register_font) |regFn| {
                        if (resolved_family.len == 0) return error.InvalidFontData;
                        try regFn(self.native_typo, font_bytes, resolved_family);
                    }
                    if (on_release) |cb| {
                        try self.owned_releases.append(self.gpa, .{
                            .on_release = cb,
                            .ctx = release_ctx,
                            .bytes = font_bytes,
                        });
                        release_transferred = true;
                    }
                }

                const owned = try self.gpa.dupe(u8, resolved_family);
                errdefer self.gpa.free(owned);
                try self.registered_families.append(self.gpa, owned);
            }

            pub fn familyCount(self: *const Self) usize {
                return self.registered_families.items.len;
            }
        };

        pub const ParagraphBuilder = struct {
            const Self = @This();

            const PoolRange = struct {
                off: u32 = 0,
                len: u32 = 0,
            };

            const StoredTextStyle = struct {
                family: PoolRange = .{},
                size: f32 = 14.0,
                line_height_multiplier: f32 = 1.25,
                weight: FontWeight = .w400,
                style: FontStyle = .normal,
                color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
                text_align: TextAlign = .left,
                locale: PoolRange = .{},
                letter_spacing: f32 = 0.0,
                word_spacing: f32 = 0.0,
                decoration: TextDecorationLines = .none,
                decoration_style: TextDecorationStyle = .solid,
                decoration_color: ?geom.Color = null,
                decoration_thickness_multiplier: f32 = 1.0,
                variations: PoolRange = .{},
            };

            const StoredParagraphStyle = struct {
                text_align: ?TextAlign = null,
                base_direction: TextDirection = .auto,
                max_lines: ?u32 = null,
                ellipsis: PoolRange = .{},
                has_custom_ellipsis: bool = false,
                locale: PoolRange = .{},
            };

            const StoredSpanOp = union(enum) {
                push: StoredTextStyle,
                pop,
                text: struct {
                    start: u32,
                    len: u32,
                },
                placeholder: InlinePlaceholder,
            };

            gpa: std.mem.Allocator,
            fonts: *Outer.FontContext,
            stored_ops: std.ArrayListUnmanaged(StoredSpanOp) = .empty,
            text_buf: std.ArrayListUnmanaged(u8) = .empty,
            strings_pool: std.ArrayListUnmanaged(u8) = .empty,
            variations_pool: std.ArrayListUnmanaged(FontVariation) = .empty,
            para_style: StoredParagraphStyle = .{},
            style_depth: u32 = 0,
            max_font_size: f32 = 14.0,
            max_line_mult: f32 = 1.25,

            pub fn init(fonts: *Outer.FontContext) Self {
                return .{ .gpa = fonts.gpa, .fonts = fonts };
            }

            pub fn deinit(self: *Self) void {
                self.stored_ops.deinit(self.gpa);
                self.text_buf.deinit(self.gpa);
                self.strings_pool.deinit(self.gpa);
                self.variations_pool.deinit(self.gpa);
            }

            fn internBytes(self: *Self, bytes: []const u8) !PoolRange {
                if (bytes.len == 0) return .{};
                const off: u32 = @intCast(self.strings_pool.items.len);
                const len: u32 = @intCast(bytes.len);
                try self.strings_pool.appendSlice(self.gpa, bytes);
                return .{ .off = off, .len = len };
            }

            fn internVariations(self: *Self, vars: []const FontVariation) !PoolRange {
                if (vars.len == 0) return .{};
                const off: u32 = @intCast(self.variations_pool.items.len);
                const len: u32 = @intCast(vars.len);
                try self.variations_pool.appendSlice(self.gpa, vars);
                return .{ .off = off, .len = len };
            }

            fn sliceBytes(self: *const Self, r: PoolRange) []const u8 {
                if (r.len == 0) return "";
                return self.strings_pool.items[r.off .. r.off + r.len];
            }

            fn sliceVariations(self: *const Self, r: PoolRange) []const FontVariation {
                if (r.len == 0) return &.{};
                return self.variations_pool.items[r.off .. r.off + r.len];
            }

            pub fn setParagraphStyle(self: *Self, style: ParagraphStyle) !void {
                const old_str_len = self.strings_pool.items.len;
                errdefer self.strings_pool.items.len = old_str_len;

                const ell_range = try self.internBytes(style.ellipsis);
                const loc_range = try self.internBytes(style.locale);
                self.para_style = .{
                    .text_align = style.text_align,
                    .base_direction = style.base_direction,
                    .max_lines = style.max_lines,
                    .ellipsis = ell_range,
                    .has_custom_ellipsis = true,
                    .locale = loc_range,
                };
            }

            pub fn pushStyle(self: *Self, style: TextStyle) !void {
                const old_str_len = self.strings_pool.items.len;
                const old_var_len = self.variations_pool.items.len;
                errdefer {
                    self.strings_pool.items.len = old_str_len;
                    self.variations_pool.items.len = old_var_len;
                }

                const fam_range = try self.internBytes(style.family);
                const loc_range = try self.internBytes(style.locale);
                const var_range = try self.internVariations(style.variations);

                const stored = StoredTextStyle{
                    .family = fam_range,
                    .size = style.size,
                    .line_height_multiplier = style.line_height_multiplier,
                    .weight = style.weight,
                    .style = style.style,
                    .color = style.color,
                    .text_align = style.text_align,
                    .locale = loc_range,
                    .letter_spacing = style.letter_spacing,
                    .word_spacing = style.word_spacing,
                    .decoration = style.decoration,
                    .decoration_style = style.decoration_style,
                    .decoration_color = style.decoration_color,
                    .decoration_thickness_multiplier = style.decoration_thickness_multiplier,
                    .variations = var_range,
                };
                try self.stored_ops.append(self.gpa, .{ .push = stored });

                const safe_size = @max(1.0, style.size);
                if (self.text_buf.items.len == 0 and self.style_depth == 0) {
                    self.max_font_size = safe_size;
                    self.max_line_mult = @max(1.0, style.line_height_multiplier);
                } else {
                    self.max_font_size = @max(self.max_font_size, safe_size);
                    self.max_line_mult = @max(self.max_line_mult, style.line_height_multiplier);
                }
                self.style_depth += 1;
            }

            pub fn popStyle(self: *Self) void {
                if (self.style_depth == 0) return;
                self.style_depth -= 1;
                self.stored_ops.append(self.gpa, .pop) catch {};
            }

            pub fn addText(self: *Self, utf8_text: []const u8) !void {
                if (utf8_text.len == 0) return;
                const old_text_len = self.text_buf.items.len;
                errdefer self.text_buf.items.len = old_text_len;
                const start: u32 = @intCast(old_text_len);
                const len: u32 = @intCast(utf8_text.len);
                try self.text_buf.appendSlice(self.gpa, utf8_text);
                try self.stored_ops.append(self.gpa, .{ .text = .{ .start = start, .len = len } });
            }

            pub fn addPlaceholder(self: *Self, spec: InlinePlaceholder) !void {
                const old_text_len = self.text_buf.items.len;
                errdefer self.text_buf.items.len = old_text_len;
                try self.text_buf.appendSlice(self.gpa, "\xEF\xBF\xBC");
                try self.stored_ops.append(self.gpa, .{ .placeholder = spec });
            }

            fn materializeParagraphStyle(self: *const Self) ParagraphStyle {
                return .{
                    .text_align = self.para_style.text_align,
                    .base_direction = self.para_style.base_direction,
                    .max_lines = self.para_style.max_lines,
                    .ellipsis = if (self.para_style.has_custom_ellipsis)
                        self.sliceBytes(self.para_style.ellipsis)
                    else
                        "…",
                    .locale = self.sliceBytes(self.para_style.locale),
                };
            }

            fn materializeSpanOp(self: *const Self, sop: StoredSpanOp) SpanOp {
                return switch (sop) {
                    .push => |st| .{ .push = .{
                        .family = self.sliceBytes(st.family),
                        .size = st.size,
                        .line_height_multiplier = st.line_height_multiplier,
                        .weight = st.weight,
                        .style = st.style,
                        .color = st.color,
                        .text_align = st.text_align,
                        .locale = self.sliceBytes(st.locale),
                        .letter_spacing = st.letter_spacing,
                        .word_spacing = st.word_spacing,
                        .decoration = st.decoration,
                        .decoration_style = st.decoration_style,
                        .decoration_color = st.decoration_color,
                        .decoration_thickness_multiplier = st.decoration_thickness_multiplier,
                        .variations = self.sliceVariations(st.variations),
                    } },
                    .pop => .pop,
                    .text => |t| .{ .text = .{ .start = t.start, .len = t.len } },
                    .placeholder => |p| .{ .placeholder = p },
                };
            }

            pub fn build(self: *Self, max_width: f32) !Paragraph {
                var stack_ops: [64]SpanOp = undefined;
                var heap_ops: ?[]SpanOp = null;
                defer if (heap_ops) |ho| self.gpa.free(ho);

                const ops_slice: []SpanOp = if (self.stored_ops.items.len <= stack_ops.len)
                    stack_ops[0..self.stored_ops.items.len]
                else blk: {
                    const buf = try self.gpa.alloc(SpanOp, self.stored_ops.items.len);
                    heap_ops = buf;
                    break :blk buf;
                };
                for (self.stored_ops.items, 0..) |sop, idx| {
                    ops_slice[idx] = self.materializeSpanOp(sop);
                }
                const para_style = self.materializeParagraphStyle();

                if (self.fonts.native_typo) |nt| {
                    if (self.fonts.hooks.paragraph_build) |buildFn| {
                        return buildFn(
                            self.gpa,
                            nt,
                            para_style,
                            ops_slice,
                            self.text_buf.items,
                            max_width,
                        );
                    }
                }
                if (self.fonts.hooks.paragraph_build_headless) |headlessFn| {
                    return headlessFn(
                        self.gpa,
                        para_style,
                        ops_slice,
                        self.text_buf.items,
                        max_width,
                    );
                }
                return self.buildHeadless(para_style, ops_slice, max_width);
            }

            fn buildHeadless(self: *Self, para_style: ParagraphStyle, span_ops: []const SpanOp, max_width: f32) !Paragraph {
                const narrow_adv = self.max_font_size * 0.55;
                const line_h = @ceil(self.max_font_size * self.max_line_mult);
                const baseline = @ceil(self.max_font_size * 0.82);
                const descent = @ceil(self.max_font_size * 0.20);
                const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);

                const owned_text = try self.gpa.dupe(u8, self.text_buf.items);
                errdefer self.gpa.free(owned_text);

                const PendingPh = struct {
                    spec: InlinePlaceholder,
                    byte_offset: usize,
                    x: f32,
                    line_idx: u32,
                };
                var ph_specs: std.ArrayListUnmanaged(PendingPh) = .empty;
                defer ph_specs.deinit(self.gpa);

                // Collect placeholder specs in text byte order from `span_ops`.
                var ph_cursor: usize = 0;
                for (span_ops) |op| {
                    switch (op) {
                        .text => |t| ph_cursor = @min(@as(usize, t.start) + @as(usize, t.len), owned_text.len),
                        .placeholder => |spec| {
                            if (ph_cursor + 3 <= owned_text.len) {
                                try ph_specs.append(self.gpa, .{
                                    .spec = spec,
                                    .byte_offset = ph_cursor,
                                    .x = 0,
                                    .line_idx = 0,
                                });
                            }
                            ph_cursor = @min(ph_cursor + 3, owned_text.len);
                        },
                        else => {},
                    }
                }

                var line_list: std.ArrayListUnmanaged(LineMetric) = .empty;
                defer line_list.deinit(self.gpa);
                var cluster_list: std.ArrayListUnmanaged(ClusterRecord) = .empty;
                defer cluster_list.deinit(self.gpa);
                var ph_boxes: std.ArrayListUnmanaged(PlaceholderBox) = .empty;
                defer ph_boxes.deinit(self.gpa);

                var min_intrinsic: f32 = 0;
                var word_acc: f32 = 0;
                var max_intrinsic: f32 = 0;
                var longest_line: f32 = 0;
                var para_intrinsic_acc: f32 = 0;
                var did_exceed_max_lines = false;
                var next_ph_idx: usize = 0;

                var line_start: usize = 0;
                var line_w: f32 = 0;
                var i: usize = 0;
                while (i < owned_text.len) {
                    const is_crlf = owned_text[i] == '\r' and i + 1 < owned_text.len and owned_text[i + 1] == '\n';
                    if (is_crlf or owned_text[i] == '\n') {
                        const brk_len: usize = if (is_crlf) 2 else 1;
                        min_intrinsic = @max(min_intrinsic, word_acc);
                        word_acc = 0;
                        max_intrinsic = @max(max_intrinsic, para_intrinsic_acc);
                        para_intrinsic_acc = 0;
                        longest_line = @max(longest_line, line_w);
                        const cur_li: u32 = @intCast(line_list.items.len);
                        try cluster_list.append(self.gpa, .{
                            .utf8_start = @intCast(i),
                            .utf8_end = @intCast(i + brk_len),
                            .line_idx = cur_li,
                            .visual_x = line_w,
                            .advance = 0,
                            .ascent = baseline,
                            .descent = descent,
                            .flags = .{ .is_hard_break = true },
                        });
                        try line_list.append(self.gpa, .{
                            .start_byte = line_start,
                            .end_byte = i,
                            .left = 0,
                            .width = line_w,
                            .height = line_h,
                            .baseline = baseline,
                            .ascent = baseline,
                            .descent = descent,
                            .is_hard_break = true,
                        });
                        i += brk_len;
                        line_start = i;
                        line_w = 0;
                        if (para_style.max_lines) |ml| {
                            if (ml > 0 and line_list.items.len >= ml and i < owned_text.len) {
                                did_exceed_max_lines = true;
                                break;
                            }
                        }
                        continue;
                    }

                    const is_ph = (next_ph_idx < ph_specs.items.len and ph_specs.items[next_ph_idx].byte_offset == i);
                    const next_i: usize = if (is_ph)
                        @min(i + 3, owned_text.len)
                    else
                        @min(i + (std.unicode.utf8ByteSequenceLength(owned_text[i]) catch 1), owned_text.len);
                    const cp: u21 = if (is_ph) 0xFFFC else (std.unicode.utf8Decode(owned_text[i..next_i]) catch ' ');
                    const adv: f32 = if (is_ph) @max(0.0, ph_specs.items[next_ph_idx].spec.width) else glyphAdvance(cp, narrow_adv);
                    para_intrinsic_acc += adv;
                    if (is_ph) {
                        min_intrinsic = @max(min_intrinsic, @max(word_acc, adv));
                        word_acc = 0;
                    } else if (cp == ' ' or cp == '\t') {
                        min_intrinsic = @max(min_intrinsic, word_acc);
                        word_acc = 0;
                    } else if (isWideCodepoint(cp)) {
                        min_intrinsic = @max(min_intrinsic, @max(word_acc, adv));
                        word_acc = 0;
                    } else {
                        word_acc += adv;
                    }

                    if (line_w > 0 and line_w + adv > wrap_limit) {
                        if (para_style.max_lines) |ml| {
                            if (ml > 0 and line_list.items.len + 1 >= ml) {
                                did_exceed_max_lines = true;
                                break;
                            }
                        }
                        longest_line = @max(longest_line, line_w);
                        try line_list.append(self.gpa, .{
                            .start_byte = line_start,
                            .end_byte = i,
                            .left = 0,
                            .width = line_w,
                            .height = line_h,
                            .baseline = baseline,
                            .ascent = baseline,
                            .descent = descent,
                            .is_hard_break = false,
                        });
                        line_start = i;
                        line_w = 0;
                    }

                    const cur_li: u32 = @intCast(line_list.items.len);
                    const ph_idx_u16: u16 = if (is_ph) @intCast(ph_boxes.items.len) else 0;
                    try cluster_list.append(self.gpa, .{
                        .utf8_start = @intCast(i),
                        .utf8_end = @intCast(next_i),
                        .line_idx = cur_li,
                        .visual_x = line_w,
                        .advance = adv,
                        .ascent = baseline,
                        .descent = descent,
                        .flags = .{ .is_placeholder = is_ph },
                        .placeholder_idx = ph_idx_u16,
                    });
                    if (is_ph) {
                        const ph = ph_specs.items[next_ph_idx];
                        const h = @max(0.0, ph.spec.height);
                        const ph_y = Paragraph.lineTopY(line_list.items, cur_li) + switch (ph.spec.alignment) {
                            .above_baseline => baseline - h,
                            .below_baseline => baseline,
                            .top => 0,
                            .middle => (line_h - h) * 0.5,
                            .bottom => line_h - h,
                            .baseline => blk: {
                                const eb = if (ph.spec.baseline_offset > 0)
                                    ph.spec.baseline_offset
                                else if (ph.spec.baseline_offset < 0)
                                    @max(0.0, h + ph.spec.baseline_offset)
                                else
                                    h;
                                break :blk baseline - eb;
                            },
                        };
                        try ph_boxes.append(self.gpa, .{
                            .id = ph.spec.id,
                            .byte_offset = i,
                            .line_idx = cur_li,
                            .rect = .{ .x = line_w, .y = ph_y, .w = adv, .h = h },
                            .baseline_y = Paragraph.lineTopY(line_list.items, cur_li) + baseline,
                        });
                        next_ph_idx += 1;
                    }
                    line_w += adv;
                    i = next_i;
                }

                min_intrinsic = @max(min_intrinsic, word_acc);
                max_intrinsic = @max(max_intrinsic, para_intrinsic_acc);
                longest_line = @max(longest_line, line_w);
                if (para_style.max_lines == null or line_list.items.len < para_style.max_lines.?) {
                    try line_list.append(self.gpa, .{
                        .start_byte = line_start,
                        .end_byte = @min(i, owned_text.len),
                        .left = 0,
                        .width = line_w,
                        .height = line_h,
                        .baseline = baseline,
                        .ascent = baseline,
                        .descent = descent,
                        .is_hard_break = false,
                    });
                }

                const owned_lines = try self.gpa.dupe(LineMetric, line_list.items);
                errdefer self.gpa.free(owned_lines);
                const owned_clusters = try cluster_list.toOwnedSlice(self.gpa);
                errdefer self.gpa.free(owned_clusters);
                const owned_placeholders = try ph_boxes.toOwnedSlice(self.gpa);
                errdefer self.gpa.free(owned_placeholders);

                const inner = try self.gpa.create(Paragraph.Inner);
                const line_count: u32 = @intCast(owned_lines.len);
                inner.* = .{
                    .gpa = self.gpa,
                    .text = owned_text,
                    .lines = owned_lines,
                    .clusters = owned_clusters,
                    .placeholders = owned_placeholders,
                    .base_direction = resolveBaseDirection(para_style.base_direction, owned_text),
                    .avg_advance = narrow_adv,
                    .metrics = .{
                        .width = if (std.math.isFinite(wrap_limit)) wrap_limit else max_intrinsic,
                        .min_intrinsic_width = min_intrinsic,
                        .max_intrinsic_width = max_intrinsic,
                        .height = line_h * @as(f32, @floatFromInt(line_count)),
                        .alphabetic_baseline = baseline,
                        .longest_line_width = longest_line,
                        .line_count = line_count,
                        .did_exceed_max_lines = did_exceed_max_lines,
                    },
                };
                return .{ .inner = inner };
            }
        };

        pub const PathBuilder = struct {
            const Self = @This();
            gpa: std.mem.Allocator,
            ops: std.ArrayListUnmanaged(PathOp) = .empty,
            min_x: f32 = std.math.inf(f32),
            min_y: f32 = std.math.inf(f32),
            max_x: f32 = -std.math.inf(f32),
            max_y: f32 = -std.math.inf(f32),
            hooks: *const CanvasHooks = default_hooks,

            pub fn initWithHooks(gpa: std.mem.Allocator, hooks: *const CanvasHooks) Self {
                return .{ .gpa = gpa, .hooks = hooks };
            }

            pub fn init(gpa: std.mem.Allocator) Self {
                return initWithHooks(gpa, default_hooks);
            }

            pub fn deinit(self: *Self) void {
                self.ops.deinit(self.gpa);
            }

            fn includePt(self: *Self, pt: geom.Point) void {
                self.min_x = @min(self.min_x, pt.x);
                self.min_y = @min(self.min_y, pt.y);
                self.max_x = @max(self.max_x, pt.x);
                self.max_y = @max(self.max_y, pt.y);
            }

            pub fn moveTo(self: *Self, pt: geom.Point) !void {
                self.includePt(pt);
                try self.ops.append(self.gpa, .{ .move_to = pt });
            }

            pub fn lineTo(self: *Self, pt: geom.Point) !void {
                self.includePt(pt);
                try self.ops.append(self.gpa, .{ .line_to = pt });
            }

            pub fn quadraticTo(self: *Self, ctrl: geom.Point, to: geom.Point) !void {
                self.includePt(ctrl);
                self.includePt(to);
                try self.ops.append(self.gpa, .{ .quad_to = .{ .ctrl = ctrl, .to = to } });
            }

            pub fn cubicTo(self: *Self, c1: geom.Point, c2: geom.Point, to: geom.Point) !void {
                self.includePt(c1);
                self.includePt(c2);
                self.includePt(to);
                try self.ops.append(self.gpa, .{ .cubic_to = .{ .c1 = c1, .c2 = c2, .to = to } });
            }

            pub fn close(self: *Self) !void {
                try self.ops.append(self.gpa, .close);
            }

            pub fn build(self: *Self) !Path {
                return self.buildWithRule(.non_zero);
            }

            pub fn buildWithRule(self: *Self, fill_rule: geom.FillRule) !Path {
                const owned = try self.gpa.dupe(PathOp, self.ops.items);
                errdefer self.gpa.free(owned);

                var b: geom.Rect = if (self.max_x > self.min_x and self.max_y > self.min_y)
                    .{ .x = self.min_x, .y = self.min_y, .w = self.max_x - self.min_x, .h = self.max_y - self.min_y }
                else
                    .{};

                var native_path: ?*anyopaque = null;
                if (self.hooks.path_create) |createFn| {
                    native_path = try createFn(owned, fill_rule, &b);
                } else {
                    refinePathBounds(owned, &b);
                }
                errdefer if (native_path != null) {
                    if (self.hooks.path_release) |relFn| relFn(native_path);
                };

                const inner = try self.gpa.create(Path.Inner);
                inner.* = .{
                    .gpa = self.gpa,
                    .ops = owned,
                    .bounds = b,
                    .content_hash = computePathOpsHash(owned),
                    .fill_rule = fill_rule,
                    .native_path = native_path,
                    .native_release = if (native_path != null) self.hooks.path_release else null,
                };
                return .{ .inner = inner };
            }
        };

        pub const Recorder = struct {
            const Self = @This();
            gpa: std.mem.Allocator,
            cull_bounds: geom.Rect,
            save_depth: u32 = 0,
            ops: std.ArrayListUnmanaged(RecordedOp) = .empty,
            grad_stops: std.ArrayListUnmanaged(geom.GradientStop) = .empty,
            dash_intervals: std.ArrayListUnmanaged(f32) = .empty,
            color_filters: std.ArrayListUnmanaged(geom.ColorFilter) = .empty,
            rrect_diffs: std.ArrayListUnmanaged(RecordedRRectDiff) = .empty,
            radial_grads: std.ArrayListUnmanaged(RecordedRadialGrad) = .empty,
            box_shadows: std.ArrayListUnmanaged(BoxShadow) = .empty,
            backdrop_filters: std.ArrayListUnmanaged(geom.BackdropFilter) = .empty,
            fill_path_grads: std.ArrayListUnmanaged(RecordedFillPathGrad) = .empty,
            stroke_paths: std.ArrayListUnmanaged(RecordedStrokePath) = .empty,
            stroke_path_grads: std.ArrayListUnmanaged(RecordedStrokePathGrad) = .empty,
            paint_spans: std.ArrayListUnmanaged(PaintSpan) = .empty,
            external_textures: std.ArrayListUnmanaged(ExternalTextureCommand) = .empty,
            mesh_vertices: std.ArrayListUnmanaged(MeshVertex) = .empty,
            mesh_indices: std.ArrayListUnmanaged(u16) = .empty,
            draw_vertices: std.ArrayListUnmanaged(RecordedDrawVertices) = .empty,
            hooks: *const CanvasHooks = default_hooks,

            pub fn initWithHooks(gpa: std.mem.Allocator, cull_bounds: geom.Rect, hooks: *const CanvasHooks) Self {
                return .{ .gpa = gpa, .cull_bounds = cull_bounds, .hooks = hooks };
            }

            pub fn init(gpa: std.mem.Allocator, cull_bounds: geom.Rect) Self {
                return initWithHooks(gpa, cull_bounds, default_hooks);
            }

            pub fn deinit(self: *Self) void {
                for (self.ops.items) |*op| releaseOpHandles(op);
                for (self.fill_path_grads.items) |*fg| fg.path.release();
                for (self.stroke_paths.items) |*sp| sp.path.release();
                for (self.stroke_path_grads.items) |*sg| sg.path.release();
                for (self.draw_vertices.items) |*dv| {
                    if (dv.texture) |*t| t.release();
                }
                self.color_filters.deinit(self.gpa);
                self.rrect_diffs.deinit(self.gpa);
                self.radial_grads.deinit(self.gpa);
                self.box_shadows.deinit(self.gpa);
                self.backdrop_filters.deinit(self.gpa);
                self.fill_path_grads.deinit(self.gpa);
                self.stroke_paths.deinit(self.gpa);
                self.stroke_path_grads.deinit(self.gpa);
                self.paint_spans.deinit(self.gpa);
                self.external_textures.deinit(self.gpa);
                self.mesh_vertices.deinit(self.gpa);
                self.mesh_indices.deinit(self.gpa);
                self.draw_vertices.deinit(self.gpa);
                self.dash_intervals.deinit(self.gpa);
                self.grad_stops.deinit(self.gpa);
                self.ops.deinit(self.gpa);
            }

            pub fn save(self: *Self) !void {
                self.save_depth += 1;
                try self.ops.append(self.gpa, .save);
            }

            pub fn saveLayer(self: *Self, bounds: geom.Rect, opts: geom.LayerOptions) !void {
                const old_cf_len = self.color_filters.items.len;
                errdefer self.color_filters.items.len = old_cf_len;
                var cf_idx: ?u32 = null;
                if (opts.color_filter) |cf| {
                    cf_idx = @intCast(self.color_filters.items.len);
                    try self.color_filters.append(self.gpa, cf);
                }
                try self.ops.append(self.gpa, .{ .save_layer = .{
                    .bounds = bounds,
                    .opacity = opts.opacity,
                    .blend_mode = opts.blend_mode,
                    .color_filter_idx = cf_idx,
                    .image_filter = opts.image_filter,
                } });
                self.save_depth += 1;
            }

            pub fn restore(self: *Self) !void {
                if (self.save_depth == 0) return error.UnbalancedRestore;
                self.save_depth -= 1;
                try self.ops.append(self.gpa, .restore);
            }

            pub fn saveDepth(self: *const Self) u32 {
                return self.save_depth;
            }

            pub fn restoreToDepth(self: *Self, target_depth: u32) !void {
                while (self.save_depth > target_depth) {
                    try self.restore();
                }
            }

            pub fn translate(self: *Self, dx: f32, dy: f32) !void {
                try self.ops.append(self.gpa, .{ .translate = .{ .x = dx, .y = dy } });
            }

            pub fn scale(self: *Self, sx: f32, sy: f32) !void {
                try self.ops.append(self.gpa, .{ .scale = .{ .x = sx, .y = sy } });
            }

            pub fn rotateDeg(self: *Self, deg: f32) !void {
                try self.ops.append(self.gpa, .{ .rotate_deg = deg });
            }

            fn isFiniteMat(m: geom.Mat2D) bool {
                return std.math.isFinite(m.a) and std.math.isFinite(m.b) and
                    std.math.isFinite(m.c) and std.math.isFinite(m.d) and
                    std.math.isFinite(m.tx) and std.math.isFinite(m.ty);
            }

            pub fn concat(self: *Self, m: geom.Mat2D) !void {
                if (!isFiniteMat(m)) return;
                try self.ops.append(self.gpa, .{ .concat = m });
            }

            pub fn setTransform(self: *Self, m: geom.Mat2D) !void {
                if (!isFiniteMat(m)) return;
                try self.ops.append(self.gpa, .{ .set_transform = m });
            }

            pub fn resetTransform(self: *Self) !void {
                return self.setTransform(geom.Mat2D.identity());
            }

            pub fn clipRect(self: *Self, rect: geom.Rect) !void {
                try self.ops.append(self.gpa, .{ .clip_rect = rect });
            }

            pub fn clipRoundedRect(self: *Self, rect: geom.Rect, radii: geom.CornerRadii) !void {
                try self.ops.append(self.gpa, .{ .clip_rrect = .{ .rect = rect, .radii = radii } });
            }

            pub fn clipPath(self: *Self, path: Path) !void {
                if (path.inner == null) return;
                var retained = path.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .clip_path = .{ .path = retained, .bounds = path.bounds() } });
            }

            pub fn setBlendMode(self: *Self, mode: geom.BlendMode) !void {
                try self.ops.append(self.gpa, .{ .set_blend_mode = mode });
            }

            pub fn setColorFilter(self: *Self, filter: ?geom.ColorFilter) !void {
                const old_cf_len = self.color_filters.items.len;
                errdefer self.color_filters.items.len = old_cf_len;
                var cf_idx: ?u32 = null;
                if (filter) |cf| {
                    cf_idx = @intCast(self.color_filters.items.len);
                    try self.color_filters.append(self.gpa, cf);
                }
                try self.ops.append(self.gpa, .{ .set_color_filter = cf_idx });
            }

            pub fn setImageFilter(self: *Self, filter: ?geom.ImageFilter) !void {
                try self.ops.append(self.gpa, .{ .set_image_filter = filter });
            }

            pub fn drawPaint(self: *Self, color: geom.Color) !void {
                try self.ops.append(self.gpa, .{ .draw_paint = color });
            }

            pub fn fillRect(self: *Self, rect: geom.Rect, color: geom.Color) !void {
                try self.ops.append(self.gpa, .{ .fill_rect = .{ .rect = rect, .color = color } });
            }

            pub fn fillRoundedRect(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, color: geom.Color) !void {
                try self.ops.append(self.gpa, .{ .fill_rrect = .{
                    .rrect = .{ .rect = rect, .radii = radii },
                    .color = color,
                } });
            }

            pub fn fillRoundedRectDifference(
                self: *Self,
                outer_rect: geom.Rect,
                outer_radii: geom.CornerRadii,
                inner_rect: geom.Rect,
                inner_radii: geom.CornerRadii,
                color: geom.Color,
            ) !void {
                const old_len = self.rrect_diffs.items.len;
                errdefer self.rrect_diffs.items.len = old_len;
                const idx: u32 = @intCast(old_len);
                try self.rrect_diffs.append(self.gpa, .{
                    .outer = .{ .rect = outer_rect, .radii = outer_radii },
                    .inner = .{ .rect = inner_rect, .radii = inner_radii },
                    .color = color,
                });
                try self.ops.append(self.gpa, .{ .fill_rrect_diff = idx });
            }

            pub fn clearRoundedRect(self: *Self, rect: geom.Rect, radii: geom.CornerRadii) !void {
                try self.ops.append(self.gpa, .{ .clear_rrect = .{ .rect = rect, .radii = radii } });
            }

            pub fn strokeRoundedRect(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, color: geom.Color, width: f32) !void {
                try self.ops.append(self.gpa, .{ .stroke_rrect = .{
                    .rrect = .{ .rect = rect, .radii = radii },
                    .color = color,
                    .width = width,
                } });
            }

            pub fn fillLinearGradient(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.LinearGradient) !void {
                if (grad.stops.len < 2) return;
                const off: u32 = @intCast(self.grad_stops.items.len);
                const len: u32 = @intCast(grad.stops.len);
                try self.grad_stops.appendSlice(self.gpa, grad.stops);
                try self.ops.append(self.gpa, .{ .fill_linear_gradient = .{
                    .rrect = .{ .rect = rect, .radii = radii },
                    .start = grad.start,
                    .end = grad.end,
                    .stops_off = off,
                    .stops_len = len,
                } });
            }

            fn validateRadialGradient(grad: geom.RadialGradient) ?struct {
                center: geom.Point,
                radius: f32,
                radius_y: f32,
                start_center: geom.Point,
                start_radius: f32,
                is_conical: bool,
            } {
                if (grad.stops.len < 2 or !std.math.isFinite(grad.center.x) or !std.math.isFinite(grad.center.y) or
                    !std.math.isFinite(grad.radius))
                {
                    return null;
                }
                const is_conical = grad.isConical();
                if (is_conical) {
                    const sc = grad.start_center orelse grad.center;
                    if (!std.math.isFinite(sc.x) or !std.math.isFinite(sc.y) or
                        !std.math.isFinite(grad.start_radius) or grad.start_radius < 0.0 or grad.radius < 0.0)
                    {
                        return null;
                    }
                    if (grad.radius <= 0.0 and grad.start_radius <= 0.0 and
                        @abs(sc.x - grad.center.x) <= 1e-4 and @abs(sc.y - grad.center.y) <= 1e-4)
                    {
                        return null;
                    }
                    return .{
                        .center = grad.center,
                        .radius = grad.radius,
                        .radius_y = grad.radius,
                        .start_center = sc,
                        .start_radius = grad.start_radius,
                        .is_conical = true,
                    };
                }
                if (grad.radius <= 0.0) return null;
                const ry = if (std.math.isFinite(grad.radius_y) and grad.radius_y > 0.0) grad.radius_y else grad.radius;
                return .{
                    .center = grad.center,
                    .radius = grad.radius,
                    .radius_y = ry,
                    .start_center = grad.center,
                    .start_radius = 0.0,
                    .is_conical = false,
                };
            }

            pub fn fillRadialGradient(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.RadialGradient) !void {
                const v = validateRadialGradient(grad) orelse return;
                const old_stops_len = self.grad_stops.items.len;
                const old_rg_len = self.radial_grads.items.len;
                errdefer {
                    self.grad_stops.items.len = old_stops_len;
                    self.radial_grads.items.len = old_rg_len;
                }
                const off: u32 = @intCast(old_stops_len);
                const len: u32 = @intCast(grad.stops.len);
                try self.grad_stops.appendSlice(self.gpa, grad.stops);
                const idx: u32 = @intCast(old_rg_len);
                try self.radial_grads.append(self.gpa, .{
                    .rrect = .{ .rect = rect, .radii = radii },
                    .center = v.center,
                    .radius = v.radius,
                    .radius_y = v.radius_y,
                    .start_center = v.start_center,
                    .start_radius = v.start_radius,
                    .is_conical = v.is_conical,
                    .stops_off = off,
                    .stops_len = len,
                });
                try self.ops.append(self.gpa, .{ .fill_radial_gradient = idx });
            }

            pub fn fillSweepGradient(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.SweepGradient) !void {
                if (grad.stops.len < 2 or !std.math.isFinite(grad.start_deg) or !std.math.isFinite(grad.end_deg)) return;
                if (@abs(grad.end_deg - grad.start_deg) <= 1e-4) return;
                const off: u32 = @intCast(self.grad_stops.items.len);
                const len: u32 = @intCast(grad.stops.len);
                try self.grad_stops.appendSlice(self.gpa, grad.stops);
                try self.ops.append(self.gpa, .{ .fill_sweep_gradient = .{
                    .rrect = .{ .rect = rect, .radii = radii },
                    .center = grad.center,
                    .start_deg = grad.start_deg,
                    .end_deg = grad.end_deg,
                    .stops_off = off,
                    .stops_len = len,
                } });
            }

            pub fn fillBoxShadow(self: *Self, shadow: BoxShadow) !void {
                const old_len = self.box_shadows.items.len;
                errdefer self.box_shadows.items.len = old_len;
                const idx: u32 = @intCast(old_len);
                try self.box_shadows.append(self.gpa, shadow);
                try self.ops.append(self.gpa, .{ .box_shadow = idx });
            }

            pub fn applyBackdropFilter(self: *Self, filter: geom.BackdropFilter) !void {
                const old_len = self.backdrop_filters.items.len;
                errdefer self.backdrop_filters.items.len = old_len;
                const idx: u32 = @intCast(old_len);
                try self.backdrop_filters.append(self.gpa, filter);
                try self.ops.append(self.gpa, .{ .backdrop_filter = idx });
            }

            pub fn drawLine(self: *Self, p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32) !void {
                try self.ops.append(self.gpa, .{ .draw_line = .{ .p0 = p0, .p1 = p1, .color = color, .width = width } });
            }

            fn appendDashPattern(self: *Self, dash: []const f32) !struct { off: u32, len: u32 } {
                if (dash.len == 0) return .{ .off = 0, .len = 0 };
                var sum: f32 = 0.0;
                for (dash) |d| {
                    if (!std.math.isFinite(d) or d < 0) return .{ .off = 0, .len = 0 };
                    sum += d;
                }
                if (sum <= 1e-4) return .{ .off = 0, .len = 0 };
                const old_len = self.dash_intervals.items.len;
                errdefer self.dash_intervals.items.len = old_len;
                const off: u32 = @intCast(old_len);
                try self.dash_intervals.appendSlice(self.gpa, dash);
                if ((dash.len % 2) != 0) {
                    try self.dash_intervals.appendSlice(self.gpa, dash);
                }
                return .{
                    .off = off,
                    .len = @as(u32, @intCast(self.dash_intervals.items.len)) - off,
                };
            }

            fn appendBrushGradientStops(
                self: *Self,
                brush: geom.PaintBrush,
            ) !?struct { grad: RecordedGradient, off: u32, len: u32 } {
                var rec_grad: RecordedGradient = undefined;
                var stops: []const geom.GradientStop = &.{};
                switch (brush) {
                    .solid => return null,
                    .linear_gradient => |lg| {
                        if (lg.stops.len < 2 or !std.math.isFinite(lg.start.x) or !std.math.isFinite(lg.start.y) or
                            !std.math.isFinite(lg.end.x) or !std.math.isFinite(lg.end.y))
                        {
                            return null;
                        }
                        rec_grad = .{ .linear = .{ .start = lg.start, .end = lg.end } };
                        stops = lg.stops;
                    },
                    .radial_gradient => |rg| {
                        const v = validateRadialGradient(rg) orelse return null;
                        rec_grad = .{ .radial = .{
                            .center = v.center,
                            .radius = v.radius,
                            .radius_y = v.radius_y,
                            .start_center = v.start_center,
                            .start_radius = v.start_radius,
                            .is_conical = v.is_conical,
                        } };
                        stops = rg.stops;
                    },
                    .sweep_gradient => |sg| {
                        if (sg.stops.len < 2 or !std.math.isFinite(sg.center.x) or !std.math.isFinite(sg.center.y) or
                            !std.math.isFinite(sg.start_deg) or !std.math.isFinite(sg.end_deg) or
                            @abs(sg.end_deg - sg.start_deg) <= 1e-4)
                        {
                            return null;
                        }
                        rec_grad = .{ .sweep = .{ .center = sg.center, .start_deg = sg.start_deg, .end_deg = sg.end_deg } };
                        stops = sg.stops;
                    },
                }
                const old_len = self.grad_stops.items.len;
                errdefer self.grad_stops.items.len = old_len;
                const off: u32 = @intCast(old_len);
                const len: u32 = @intCast(stops.len);
                try self.grad_stops.appendSlice(self.gpa, stops);
                return .{ .grad = rec_grad, .off = off, .len = len };
            }

            pub fn fillPath(self: *Self, path: Path, color: geom.Color) !void {
                if (path.inner == null) return;
                var retained = path.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .fill_path = .{ .path = retained, .bounds = path.bounds(), .color = color } });
            }

            pub fn fillPathBrush(self: *Self, path: Path, brush: geom.PaintBrush) !void {
                switch (brush) {
                    .solid => |c| return self.fillPath(path, c),
                    else => {},
                }
                if (path.inner == null) return;
                const old_stops_len = self.grad_stops.items.len;
                const old_fpg_len = self.fill_path_grads.items.len;
                errdefer {
                    self.grad_stops.items.len = old_stops_len;
                    while (self.fill_path_grads.items.len > old_fpg_len) {
                        var dropped = self.fill_path_grads.pop().?;
                        dropped.path.release();
                    }
                }
                const g = (try self.appendBrushGradientStops(brush)) orelse return;
                var retained = path.retain();
                errdefer retained.release();
                const idx: u32 = @intCast(self.fill_path_grads.items.len);
                try self.fill_path_grads.append(self.gpa, .{
                    .path = retained,
                    .bounds = path.bounds(),
                    .grad = g.grad,
                    .stops_off = g.off,
                    .stops_len = g.len,
                });
                retained = .{};
                try self.ops.append(self.gpa, .{ .fill_path_gradient = idx });
            }

            pub fn strokePath(self: *Self, path: Path, color: geom.Color, width: f32) !void {
                return self.strokePathStyled(path, color, .{ .width = width });
            }

            pub fn strokePathStyled(self: *Self, path: Path, color: geom.Color, style: geom.StrokeStyle) !void {
                if (path.inner == null) return;
                const old_dash_len = self.dash_intervals.items.len;
                const old_sp_len = self.stroke_paths.items.len;
                errdefer {
                    self.dash_intervals.items.len = old_dash_len;
                    while (self.stroke_paths.items.len > old_sp_len) {
                        var dropped = self.stroke_paths.pop().?;
                        dropped.path.release();
                    }
                }
                const dp = try self.appendDashPattern(style.dash);
                var retained = path.retain();
                errdefer retained.release();
                const idx: u32 = @intCast(self.stroke_paths.items.len);
                try self.stroke_paths.append(self.gpa, .{
                    .path = retained,
                    .bounds = path.bounds(),
                    .color = color,
                    .width = style.width,
                    .cap = style.cap,
                    .join = style.join,
                    .miter_limit = if (std.math.isFinite(style.miter_limit) and style.miter_limit >= 1.0) style.miter_limit else 1.0,
                    .dash_off = dp.off,
                    .dash_len = dp.len,
                    .dash_offset = if (std.math.isFinite(style.dash_offset)) style.dash_offset else 0.0,
                });
                retained = .{};
                try self.ops.append(self.gpa, .{ .stroke_path = idx });
            }

            pub fn strokePathBrush(self: *Self, path: Path, brush: geom.PaintBrush, style: geom.StrokeStyle) !void {
                switch (brush) {
                    .solid => |c| return self.strokePathStyled(path, c, style),
                    else => {},
                }
                if (path.inner == null) return;
                const old_stops_len = self.grad_stops.items.len;
                const old_dash_len = self.dash_intervals.items.len;
                const old_spg_len = self.stroke_path_grads.items.len;
                errdefer {
                    self.grad_stops.items.len = old_stops_len;
                    self.dash_intervals.items.len = old_dash_len;
                    while (self.stroke_path_grads.items.len > old_spg_len) {
                        var dropped = self.stroke_path_grads.pop().?;
                        dropped.path.release();
                    }
                }
                const g = (try self.appendBrushGradientStops(brush)) orelse return;
                const dp = try self.appendDashPattern(style.dash);
                var retained = path.retain();
                errdefer retained.release();
                const idx: u32 = @intCast(self.stroke_path_grads.items.len);
                try self.stroke_path_grads.append(self.gpa, .{
                    .path = retained,
                    .bounds = path.bounds(),
                    .grad = g.grad,
                    .stops_off = g.off,
                    .stops_len = g.len,
                    .width = style.width,
                    .cap = style.cap,
                    .join = style.join,
                    .miter_limit = if (std.math.isFinite(style.miter_limit) and style.miter_limit >= 1.0) style.miter_limit else 1.0,
                    .dash_off = dp.off,
                    .dash_len = dp.len,
                    .dash_offset = if (std.math.isFinite(style.dash_offset)) style.dash_offset else 0.0,
                });
                retained = .{};
                try self.ops.append(self.gpa, .{ .stroke_path_gradient = idx });
            }

            pub fn drawTexture(self: *Self, dst: geom.Rect, tex: Texture) !void {
                return self.drawTextureRect(
                    .{ .x = 0, .y = 0, .w = @floatFromInt(tex.w), .h = @floatFromInt(tex.h) },
                    dst,
                    tex,
                    .linear,
                );
            }

            pub fn drawTextureRect(self: *Self, src: geom.Rect, dst: geom.Rect, tex: Texture, sampling: geom.Sampling) !void {
                if (!tex.valid()) return;
                var retained = tex.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .draw_texture = .{
                    .tex = retained,
                    .src = src,
                    .dst = dst,
                    .sampling = sampling,
                } });
            }

            pub fn drawParagraph(self: *Self, para: Paragraph, origin: geom.Point) !void {
                if (!para.valid()) return;
                const m = para.metrics();
                var retained = para.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .draw_paragraph = .{
                    .para = retained,
                    .origin = origin,
                    .size = .{ .w = m.longest_line_width, .h = m.height },
                } });
            }

            pub fn drawParagraphStyled(self: *Self, para: Paragraph, origin: geom.Point, spans: []const PaintSpan) !void {
                if (!para.valid()) return;
                if (spans.len == 0) return self.drawParagraph(para, origin);
                if (std.debug.runtime_safety) {
                    var prev_hi: u32 = 0;
                    for (spans, 0..) |sp, i| {
                        std.debug.assert(sp.lo <= sp.hi);
                        if (i > 0) std.debug.assert(sp.lo >= prev_hi);
                        prev_hi = sp.hi;
                    }
                }
                const span_start: u32 = @intCast(self.paint_spans.items.len);
                const span_len: u32 = @intCast(spans.len);
                try self.paint_spans.appendSlice(self.gpa, spans);
                errdefer self.paint_spans.shrinkRetainingCapacity(span_start);
                const m = para.metrics();
                var retained = para.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .draw_paragraph = .{
                    .para = retained,
                    .origin = origin,
                    .size = .{ .w = m.longest_line_width, .h = m.height },
                    .span_start = span_start,
                    .span_len = span_len,
                } });
            }

            pub fn drawExternalTexture(self: *Self, cmd: ExternalTextureCommand) !void {
                const old_len = self.external_textures.items.len;
                errdefer self.external_textures.items.len = old_len;
                const idx: u32 = @intCast(old_len);
                try self.external_textures.append(self.gpa, cmd);
                try self.ops.append(self.gpa, .{ .draw_external_texture = idx });
            }

            pub fn drawVertices(
                self: *Self,
                vertices: []const MeshVertex,
                indices: ?[]const u16,
                opts: DrawVerticesOptions,
            ) !void {
                if (vertices.len < 3) return;
                if (vertices.len > 65535) return error.InvalidVertices;
                if (indices) |idxs| {
                    if (idxs.len < 3) return;
                    if (idxs.len % 3 != 0) return error.InvalidVertices;
                    for (idxs) |idx| {
                        if (idx >= vertices.len) return error.InvalidVertices;
                    }
                } else {
                    if (vertices.len % 3 != 0) return error.InvalidVertices;
                }
                if (opts.texture) |t| {
                    if (!t.valid()) return;
                }

                var min_x: f32 = std.math.inf(f32);
                var min_y: f32 = std.math.inf(f32);
                var max_x: f32 = -std.math.inf(f32);
                var max_y: f32 = -std.math.inf(f32);
                if (indices) |idxs| {
                    var i: usize = 0;
                    while (i < idxs.len) : (i += 3) {
                        const v0 = vertices[idxs[i]].pos;
                        const v1 = vertices[idxs[i + 1]].pos;
                        const v2 = vertices[idxs[i + 2]].pos;
                        if (!std.math.isFinite(v0.x) or !std.math.isFinite(v0.y) or
                            !std.math.isFinite(v1.x) or !std.math.isFinite(v1.y) or
                            !std.math.isFinite(v2.x) or !std.math.isFinite(v2.y)) continue;
                        min_x = @min(min_x, @min(v0.x, @min(v1.x, v2.x)));
                        min_y = @min(min_y, @min(v0.y, @min(v1.y, v2.y)));
                        max_x = @max(max_x, @max(v0.x, @max(v1.x, v2.x)));
                        max_y = @max(max_y, @max(v0.y, @max(v1.y, v2.y)));
                    }
                } else {
                    var i: usize = 0;
                    while (i < vertices.len) : (i += 3) {
                        const v0 = vertices[i].pos;
                        const v1 = vertices[i + 1].pos;
                        const v2 = vertices[i + 2].pos;
                        if (!std.math.isFinite(v0.x) or !std.math.isFinite(v0.y) or
                            !std.math.isFinite(v1.x) or !std.math.isFinite(v1.y) or
                            !std.math.isFinite(v2.x) or !std.math.isFinite(v2.y)) continue;
                        min_x = @min(min_x, @min(v0.x, @min(v1.x, v2.x)));
                        min_y = @min(min_y, @min(v0.y, @min(v1.y, v2.y)));
                        max_x = @max(max_x, @max(v0.x, @max(v1.x, v2.x)));
                        max_y = @max(max_y, @max(v0.y, @max(v1.y, v2.y)));
                    }
                }
                if (!std.math.isFinite(min_x) or !std.math.isFinite(min_y) or
                    !std.math.isFinite(max_x) or !std.math.isFinite(max_y)) return;
                const local_bounds: geom.Rect = .{
                    .x = min_x,
                    .y = min_y,
                    .w = max_x - min_x,
                    .h = max_y - min_y,
                };
                if (!local_bounds.isValid()) return;

                const old_verts_len = self.mesh_vertices.items.len;
                errdefer self.mesh_vertices.items.len = old_verts_len;
                const old_indices_len = self.mesh_indices.items.len;
                errdefer self.mesh_indices.items.len = old_indices_len;
                const old_dv_len = self.draw_vertices.items.len;
                errdefer self.draw_vertices.items.len = old_dv_len;

                try self.mesh_vertices.appendSlice(self.gpa, vertices);
                if (indices) |idxs| {
                    try self.mesh_indices.appendSlice(self.gpa, idxs);
                }

                var retained_tex: ?Texture = if (opts.texture) |t| t.retain() else null;
                errdefer if (retained_tex) |*t| t.release();

                const dv_idx: u32 = @intCast(old_dv_len);
                try self.draw_vertices.append(self.gpa, .{
                    .texture = retained_tex,
                    .verts_off = @intCast(old_verts_len),
                    .verts_len = @intCast(vertices.len),
                    .indices_off = @intCast(old_indices_len),
                    .indices_len = if (indices) |idxs| @intCast(idxs.len) else 0,
                    .bounds = local_bounds,
                    .sampling = opts.sampling,
                    .premultiplied_alpha = opts.premultiplied_alpha,
                    .dark_color = opts.dark_color,
                });
                try self.ops.append(self.gpa, .{ .draw_vertices = dv_idx });
            }

            pub fn drawDisplayList(self: *Self, child: DisplayList, offset: geom.Point, opacity: f32) !void {
                if (!child.valid() or opacity <= 0.001) return;
                var retained = child.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .draw_display_list = .{
                    .child = retained,
                    .bounds = child.bounds(),
                    .offset = offset,
                    .opacity = opacity,
                } });
            }

            pub fn finish(self: *Self) !DisplayList {
                if (self.save_depth != 0) return error.UnbalancedSaveStack;

                const owned_ops = try self.gpa.dupe(RecordedOp, self.ops.items);
                errdefer self.gpa.free(owned_ops);

                const owned_stops: []geom.GradientStop = if (self.grad_stops.items.len > 0)
                    try self.gpa.dupe(geom.GradientStop, self.grad_stops.items)
                else
                    &.{};
                errdefer if (owned_stops.len > 0) self.gpa.free(owned_stops);

                const owned_dashes: []f32 = if (self.dash_intervals.items.len > 0)
                    try self.gpa.dupe(f32, self.dash_intervals.items)
                else
                    &.{};
                errdefer if (owned_dashes.len > 0) self.gpa.free(owned_dashes);

                const owned_cfs: []geom.ColorFilter = if (self.color_filters.items.len > 0)
                    try self.gpa.dupe(geom.ColorFilter, self.color_filters.items)
                else
                    &.{};
                errdefer if (owned_cfs.len > 0) self.gpa.free(owned_cfs);

                const owned_diffs: []RecordedRRectDiff = if (self.rrect_diffs.items.len > 0)
                    try self.gpa.dupe(RecordedRRectDiff, self.rrect_diffs.items)
                else
                    &.{};
                errdefer if (owned_diffs.len > 0) self.gpa.free(owned_diffs);

                const owned_rgs: []RecordedRadialGrad = if (self.radial_grads.items.len > 0)
                    try self.gpa.dupe(RecordedRadialGrad, self.radial_grads.items)
                else
                    &.{};
                errdefer if (owned_rgs.len > 0) self.gpa.free(owned_rgs);

                const owned_shadows: []BoxShadow = if (self.box_shadows.items.len > 0)
                    try self.gpa.dupe(BoxShadow, self.box_shadows.items)
                else
                    &.{};
                errdefer if (owned_shadows.len > 0) self.gpa.free(owned_shadows);

                const owned_bfs: []geom.BackdropFilter = if (self.backdrop_filters.items.len > 0)
                    try self.gpa.dupe(geom.BackdropFilter, self.backdrop_filters.items)
                else
                    &.{};
                errdefer if (owned_bfs.len > 0) self.gpa.free(owned_bfs);

                const owned_fpgs: []RecordedFillPathGrad = if (self.fill_path_grads.items.len > 0)
                    try self.gpa.dupe(RecordedFillPathGrad, self.fill_path_grads.items)
                else
                    &.{};
                errdefer if (owned_fpgs.len > 0) self.gpa.free(owned_fpgs);

                const owned_sps: []RecordedStrokePath = if (self.stroke_paths.items.len > 0)
                    try self.gpa.dupe(RecordedStrokePath, self.stroke_paths.items)
                else
                    &.{};
                errdefer if (owned_sps.len > 0) self.gpa.free(owned_sps);

                const owned_spgs: []RecordedStrokePathGrad = if (self.stroke_path_grads.items.len > 0)
                    try self.gpa.dupe(RecordedStrokePathGrad, self.stroke_path_grads.items)
                else
                    &.{};
                errdefer if (owned_spgs.len > 0) self.gpa.free(owned_spgs);

                const owned_pspans: []PaintSpan = if (self.paint_spans.items.len > 0)
                    try self.gpa.dupe(PaintSpan, self.paint_spans.items)
                else
                    &.{};
                errdefer if (owned_pspans.len > 0) self.gpa.free(owned_pspans);

                const owned_exts: []ExternalTextureCommand = if (self.external_textures.items.len > 0)
                    try self.gpa.dupe(ExternalTextureCommand, self.external_textures.items)
                else
                    &.{};
                errdefer if (owned_exts.len > 0) self.gpa.free(owned_exts);

                const owned_mesh_verts: []MeshVertex = if (self.mesh_vertices.items.len > 0)
                    try self.gpa.dupe(MeshVertex, self.mesh_vertices.items)
                else
                    &.{};
                errdefer if (owned_mesh_verts.len > 0) self.gpa.free(owned_mesh_verts);

                const owned_mesh_indices: []u16 = if (self.mesh_indices.items.len > 0)
                    try self.gpa.dupe(u16, self.mesh_indices.items)
                else
                    &.{};
                errdefer if (owned_mesh_indices.len > 0) self.gpa.free(owned_mesh_indices);

                const owned_draw_verts: []RecordedDrawVertices = if (self.draw_vertices.items.len > 0)
                    try self.gpa.dupe(RecordedDrawVertices, self.draw_vertices.items)
                else
                    &.{};
                errdefer if (owned_draw_verts.len > 0) self.gpa.free(owned_draw_verts);

                const owned_aux: DisplayListAux = .{
                    .color_filters = owned_cfs,
                    .rrect_diffs = owned_diffs,
                    .radial_grads = owned_rgs,
                    .box_shadows = owned_shadows,
                    .backdrop_filters = owned_bfs,
                    .fill_path_grads = owned_fpgs,
                    .stroke_paths = owned_sps,
                    .stroke_path_grads = owned_spgs,
                    .paint_spans = owned_pspans,
                    .external_textures = owned_exts,
                    .mesh_vertices = owned_mesh_verts,
                    .mesh_indices = owned_mesh_indices,
                    .draw_vertices = owned_draw_verts,
                };

                var native_dl: ?*anyopaque = null;
                if (self.hooks.dl_try_build_static) |buildFn| {
                    native_dl = buildFn(self.cull_bounds, owned_ops, owned_stops, owned_dashes, &owned_aux);
                }
                errdefer if (native_dl != null) {
                    if (self.hooks.dl_release) |relFn| relFn(native_dl);
                };

                const inner = try self.gpa.create(DisplayList.Inner);
                self.ops.clearRetainingCapacity();
                self.grad_stops.clearRetainingCapacity();
                self.dash_intervals.clearRetainingCapacity();
                self.color_filters.clearRetainingCapacity();
                self.rrect_diffs.clearRetainingCapacity();
                self.radial_grads.clearRetainingCapacity();
                self.box_shadows.clearRetainingCapacity();
                self.backdrop_filters.clearRetainingCapacity();
                self.fill_path_grads.clearRetainingCapacity();
                self.stroke_paths.clearRetainingCapacity();
                self.stroke_path_grads.clearRetainingCapacity();
                self.paint_spans.clearRetainingCapacity();
                self.external_textures.clearRetainingCapacity();
                self.mesh_vertices.clearRetainingCapacity();
                self.mesh_indices.clearRetainingCapacity();
                self.draw_vertices.clearRetainingCapacity();

                inner.* = .{
                    .gpa = self.gpa,
                    .cull_bounds = self.cull_bounds,
                    .ops = owned_ops,
                    .grad_stops = owned_stops,
                    .dash_intervals = owned_dashes,
                    .aux = owned_aux,
                    .native_dl = native_dl,
                    .native_release = if (native_dl != null) self.hooks.dl_release else null,
                };
                return .{ .inner = inner };
            }
        };
    };
}

const DefaultBuilders = BoundBuilders(&noop_hooks, false);
pub const FontContext = DefaultBuilders.FontContext;
pub const ParagraphBuilder = DefaultBuilders.ParagraphBuilder;
pub const PathBuilder = DefaultBuilders.PathBuilder;
pub const Recorder = DefaultBuilders.Recorder;

test "Recorder P4 ops (clipPath, saveLayer, blend/filters, SweepGradient, strokePathStyled) & buildDashedPathOps" {
    const gpa = std.testing.allocator;

    var pb = PathBuilder.init(gpa);
    defer pb.deinit();
    try pb.moveTo(.{ .x = 0, .y = 0 });
    try pb.lineTo(.{ .x = 30, .y = 0 });
    try pb.lineTo(.{ .x = 30, .y = 20 });
    try pb.close();
    var path = try pb.build();
    defer path.release();

    var dashed_ops: std.ArrayListUnmanaged(PathOp) = .empty;
    defer dashed_ops.deinit(gpa);
    try buildDashedPathOps(gpa, path.inner.?.ops, &.{ 10.0, 5.0 }, 2.0, 0.25, &dashed_ops);
    try std.testing.expect(dashed_ops.items.len >= 6);
    try std.testing.expectEqual(geom.Point{ .x = 0, .y = 0 }, dashed_ops.items[0].move_to);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), dashed_ops.items[1].line_to.x, 1e-4);

    // Zero-length ON interval emits a 1e-3 tangent micro-segment for round/square cap dots.
    const dot_src = [_]PathOp{
        .{ .move_to = .{ .x = 10, .y = 20 } },
        .{ .line_to = .{ .x = 30, .y = 20 } },
    };
    try buildDashedPathOps(gpa, &dot_src, &.{ 0.0, 10.0 }, 0.0, 0.25, &dashed_ops);
    try std.testing.expect(dashed_ops.items.len >= 4);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), dashed_ops.items[0].move_to.x, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.001), dashed_ops.items[1].line_to.x, 1e-5);

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 200, .h = 200 };
    var rec = Recorder.init(gpa, vp);
    defer rec.deinit();

    try rec.saveLayer(vp, .{
        .opacity = 0.75,
        .blend_mode = .multiply,
        .color_filter = geom.ColorFilter.grayscale(),
        .image_filter = geom.ImageFilter.blurXY(3.0, 1.5),
    });
    try rec.clipPath(path);
    try rec.setBlendMode(.plus);
    try rec.setColorFilter(geom.ColorFilter.invert());
    try rec.setImageFilter(geom.ImageFilter.blurUniform(2.0));
    try rec.fillSweepGradient(vp, geom.CornerRadii.all(8), .{
        .center = .{ .x = 100, .y = 100 },
        .start_deg = 0,
        .end_deg = 270,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    // Degenerate zero-span sweep is ignored cleanly.
    try rec.fillSweepGradient(vp, .{}, .{
        .center = .{ .x = 10, .y = 10 },
        .start_deg = 45,
        .end_deg = 45,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 1, 0, 1) },
        },
    });
    // Odd-length dash array duplicates per SVG/Canvas2D spec ([8, 4, 2] -> 6 intervals).
    try rec.strokePathStyled(path, geom.Color.rgba(1, 1, 1, 1), .{
        .width = 4.0,
        .cap = .round,
        .join = .bevel,
        .miter_limit = 0.2,
        .dash = &.{ 8.0, 4.0, 2.0 },
        .dash_offset = -3.0,
    });
    try std.testing.expectError(error.UnbalancedSaveStack, rec.finish());
    try rec.restore();

    var dl = try rec.finish();
    defer dl.release();

    try std.testing.expectEqual(@as(usize, 6), dl.inner.?.dash_intervals.len);
    try std.testing.expectEqual(@as(usize, 2), dl.inner.?.grad_stops.len);
    try std.testing.expectEqual(@as(u32, 3), path.inner.?.refs.load(.acquire));
}

test "Paragraph PR-1 editor contract: CaretAffinity, CRLF, RTL BiDi, moveCaretVertical, selectionRectsBuf, placeholders, OOM" {
    const gpa = std.testing.allocator;

    // 1. Soft-wrap CaretAffinity + moveCaretVertical across short/empty lines + CRLF
    {
        var fonts = FontContext.init(gpa);
        defer fonts.deinit();
        var pb = ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .size = 20.0, .line_height_multiplier = 1.25 });
        // 20 * 0.55 = 11px per ASCII char. Line width 48px fits 4 chars ("abcd") and wraps before "ef".
        try pb.addText("abcdef\r\n\r\nxy");
        pb.popStyle();

        var para = try pb.build(48.0);
        defer para.release();

        // Placeholder rects default to empty slice with 0 allocations.
        try std.testing.expectEqual(@as(usize, 0), para.placeholderRects().len);

        // Lines: 0="abcd" [0..4], 1="ef" [4..6] (hard break \r\n at 6..8), 2="" (hard break \r\n at 8..10), 3="xy" [10..12]
        try std.testing.expectEqual(@as(usize, 4), para.lines().len);

        // CRLF at [6..8) is a single grapheme cluster.
        try std.testing.expectEqual(@as(usize, 8), para.nextGraphemeBoundary(6));
        try std.testing.expectEqual(@as(usize, 6), para.prevGraphemeBoundary(8));
        try std.testing.expectEqual(@as(usize, 6), para.snapToGraphemeBoundary(7));

        // Soft-wrap boundary at byte 4: upstream stays on line 0 end; downstream starts line 1.
        const up = para.caretMetricsForPosition(.{ .byte_offset = 4, .affinity = .upstream });
        const dn = para.caretMetricsForPosition(.{ .byte_offset = 4, .affinity = .downstream });
        try std.testing.expectEqual(@as(u32, 0), up.line_idx);
        try std.testing.expectApproxEqAbs(@as(f32, 44.0), up.x, 1e-4);
        try std.testing.expectEqual(@as(u32, 1), dn.line_idx);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), dn.x, 1e-4);

        // Clicking past right edge of soft-wrapped line 0 returns byte 4 with .upstream.
        const hit_wrap_end = para.hitTestPoint(.{ .x = 200.0, .y = 5.0 });
        try std.testing.expectEqual(@as(usize, 4), hit_wrap_end.byte_offset);
        try std.testing.expectEqual(CaretAffinity.upstream, hit_wrap_end.affinity);

        // Vertical navigation down across shorter line 1 and empty line 2 preserves preferred_x.
        const start_pos = TextPosition{ .byte_offset = 3, .affinity = .downstream }; // x = 33.0 on line 0
        const step1 = para.moveCaretVertical(start_pos, null, 1);
        try std.testing.expectApproxEqAbs(@as(f32, 33.0), step1.preferred_x, 1e-4);
        try std.testing.expectEqual(@as(usize, 6), step1.pos.byte_offset); // end of "ef" (width 22)

        const step2 = para.moveCaretVertical(step1.pos, step1.preferred_x, 1);
        try std.testing.expectEqual(@as(usize, 8), step2.pos.byte_offset); // empty line 2

        const step3 = para.moveCaretVertical(step2.pos, step2.preferred_x, 1);
        try std.testing.expectApproxEqAbs(@as(f32, 33.0), step3.preferred_x, 1e-4);
        try std.testing.expectEqual(@as(usize, 12), step3.pos.byte_offset); // end of "xy"

        // `.tight` vs `.strut` height styles + hard-break narrow rect (font_size * 0.35).
        var box_buf: [1]TextBox = undefined;
        const needed = para.selectionRectsBuf(4, 11, .tight, &box_buf);
        try std.testing.expectEqual(@as(usize, 3), needed);

        const rects_tight = try para.selectionRects(gpa, 4, 11, .tight);
        defer gpa.free(rects_tight);
        const rects_strut = try para.selectionRects(gpa, 4, 11, .strut);
        defer gpa.free(rects_strut);
        try std.testing.expectEqual(@as(usize, 3), rects_tight.len);
        try std.testing.expectEqual(@as(usize, 3), rects_strut.len);
        try std.testing.expect(rects_tight[0].rect.h < rects_strut[0].rect.h);
        // Empty line 2 (`\r\n`) produces a narrow selection rect on line 2.
        try std.testing.expectEqual(@as(u32, 2), rects_tight[1].line_idx);
        try std.testing.expect(rects_tight[1].rect.w > 0);
    }

    // 2. Simulated mixed LTR + RTL line: BiDi boundary affinity, RTL half-hit flip, and non-overlapping selectionRects
    {
        const text = try gpa.dupe(u8, "ab\u{05D0}\u{05D1}cd");
        errdefer gpa.free(text);
        const lines_arr = try gpa.dupe(LineMetric, &.{.{
            .start_byte = 0,
            .end_byte = text.len,
            .left = 0,
            .width = 60,
            .height = 20,
            .baseline = 16,
            .ascent = 16,
            .descent = 4,
        }});
        errdefer gpa.free(lines_arr);
        // Logical bytes: "ab" [0..2) LTR at x=0..20; "אב" [2..6) RTL at x=20..40 (א at 30..40, ב at 20..30); "cd" [6..8) LTR at x=40..60.
        const clusters_arr = try gpa.dupe(ClusterRecord, &.{
            .{ .utf8_start = 0, .utf8_end = 1, .line_idx = 0, .visual_x = 0, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 0 },
            .{ .utf8_start = 1, .utf8_end = 2, .line_idx = 0, .visual_x = 10, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 0 },
            .{ .utf8_start = 2, .utf8_end = 4, .line_idx = 0, .visual_x = 30, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 1 },
            .{ .utf8_start = 4, .utf8_end = 6, .line_idx = 0, .visual_x = 20, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 1 },
            .{ .utf8_start = 6, .utf8_end = 7, .line_idx = 0, .visual_x = 40, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 0 },
            .{ .utf8_start = 7, .utf8_end = 8, .line_idx = 0, .visual_x = 50, .advance = 10, .ascent = 16, .descent = 4, .bidi_level = 0 },
        });
        errdefer gpa.free(clusters_arr);
        const ph_arr = try gpa.dupe(PlaceholderBox, &.{.{
            .id = 42,
            .byte_offset = 0,
            .line_idx = 0,
            .rect = .{ .x = 0, .y = 0, .w = 10, .h = 10 },
            .baseline_y = 16,
        }});
        errdefer gpa.free(ph_arr);

        const inner = try gpa.create(Paragraph.Inner);
        inner.* = .{
            .gpa = gpa,
            .text = text,
            .lines = lines_arr,
            .clusters = clusters_arr,
            .placeholders = ph_arr,
            .avg_advance = 10,
            .metrics = .{
                .width = 60,
                .max_intrinsic_width = 60,
                .height = 20,
                .alphabetic_baseline = 16,
                .longest_line_width = 60,
                .line_count = 1,
            },
        };
        var para = Paragraph{ .inner = inner };
        defer para.release();

        try std.testing.expectEqual(@as(usize, 1), para.placeholderRects().len);
        try std.testing.expectEqual(@as(u32, 42), para.placeholderRects()[0].id);

        // BiDi switch boundary at byte 2: upstream attaches to LTR 'b' tail (x=20), downstream to RTL 'א' start (x=40).
        const bidi_up = para.caretMetricsForPosition(.{ .byte_offset = 2, .affinity = .upstream });
        const bidi_dn = para.caretMetricsForPosition(.{ .byte_offset = 2, .affinity = .downstream });
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), bidi_up.x, 1e-4);
        try std.testing.expectEqual(TextDirection.ltr, bidi_up.direction);
        try std.testing.expectApproxEqAbs(@as(f32, 40.0), bidi_dn.x, 1e-4);
        try std.testing.expectEqual(TextDirection.rtl, bidi_dn.direction);

        // RTL half-hit flip on 'א' [30, 40): right half (x=37) -> byte 2/.downstream; left half (x=32) -> byte 4/.upstream.
        const hit_rtl_r = para.hitTestPoint(.{ .x = 37.0, .y = 10.0 });
        try std.testing.expectEqual(@as(usize, 2), hit_rtl_r.byte_offset);
        try std.testing.expectEqual(CaretAffinity.downstream, hit_rtl_r.affinity);

        const hit_rtl_l = para.hitTestPoint(.{ .x = 32.0, .y = 10.0 });
        try std.testing.expectEqual(@as(usize, 4), hit_rtl_l.byte_offset);
        try std.testing.expectEqual(CaretAffinity.upstream, hit_rtl_l.affinity);

        // Mixed LTR+RTL selection [1..7) emits 3 non-overlapping directional boxes: LTR [10,20], RTL [20,40], LTR [40,50].
        const boxes = try para.selectionRects(gpa, 1, 7, .strut);
        defer gpa.free(boxes);
        try std.testing.expectEqual(@as(usize, 3), boxes.len);
        try std.testing.expectEqual(TextDirection.ltr, boxes[0].direction);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), boxes[0].rect.x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), boxes[0].rect.w, 1e-4);
        try std.testing.expectEqual(TextDirection.rtl, boxes[1].direction);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), boxes[1].rect.x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), boxes[1].rect.w, 1e-4);
        try std.testing.expectEqual(TextDirection.ltr, boxes[2].direction);
        try std.testing.expectApproxEqAbs(@as(f32, 40.0), boxes[2].rect.x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), boxes[2].rect.w, 1e-4);
    }

    // 3. FailingAllocator OOM zero-leak sweep on buildHeadless & selectionRects
    {
        var fail_idx: usize = 0;
        while (fail_idx < 64) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            const fa = failing.allocator();
            var fonts = FontContext.init(fa);
            defer fonts.deinit();
            var pb = ParagraphBuilder.init(&fonts);
            defer pb.deinit();
            pb.pushStyle(.{ .size = 16.0 }) catch continue;
            pb.addText("Hello\r\nWorld") catch continue;
            pb.popStyle();
            var para = pb.build(50.0) catch continue;
            defer para.release();
            const rects = para.selectionRects(fa, 0, 12, .tight) catch continue;
            fa.free(rects);
            break;
        }
    }
}

test "ParagraphBuilder PR-2 deep-copy slice lifetime, pool growth, InlinePlaceholder, and OOM sweep" {
    const gpa = std.testing.allocator;

    const pushTempHelper = struct {
        fn run(pb: anytype, wght: f32) !void {
            var fam_buf = "TestFamily".*;
            var loc_buf = "zh-Hans".*;
            var ell_buf = "...".*;
            var vars_buf = [_]FontVariation{
                .{ .tag = "wght".*, .value = wght },
                .{ .tag = "opsz".*, .value = 18.0 },
            };
            try pb.setParagraphStyle(.{
                .text_align = .justify,
                .base_direction = .auto,
                .max_lines = 3,
                .ellipsis = &ell_buf,
                .locale = &loc_buf,
            });
            try pb.pushStyle(.{
                .family = &fam_buf,
                .locale = &loc_buf,
                .variations = &vars_buf,
                .size = 18.0,
                .letter_spacing = 1.5,
                .word_spacing = 2.0,
                .decoration = .{ .underline = true, .line_through = true },
                .decoration_style = .wavy,
                .decoration_color = geom.Color.rgba(1, 0, 0, 1),
            });
            @memset(&fam_buf, 0xAA);
            @memset(&loc_buf, 0xAA);
            @memset(&ell_buf, 0xAA);
            vars_buf[0] = .{ .tag = "XXXX".*, .value = 999.0 };
        }
    }.run;

    const Capture = struct {
        var saw_family_ok: bool = false;
        var saw_locale_ok: bool = false;
        var saw_ellipsis_ok: bool = false;
        var saw_var_ok: bool = false;
        var saw_ph: bool = false;

        fn buildHook(
            alloc: std.mem.Allocator,
            para_style: ParagraphStyle,
            span_ops: []const SpanOp,
            full_text: []const u8,
            max_width: f32,
        ) !Paragraph {
            _ = max_width;
            saw_ellipsis_ok = std.mem.eql(u8, para_style.ellipsis, "...");
            saw_locale_ok = std.mem.eql(u8, para_style.locale, "zh-Hans");
            for (span_ops) |op| {
                switch (op) {
                    .push => |st| {
                        saw_family_ok = std.mem.eql(u8, st.family, "TestFamily");
                        saw_var_ok = st.variations.len == 2 and
                            std.mem.eql(u8, &st.variations[0].tag, "wght") and
                            st.variations[1].value == 18.0;
                    },
                    .placeholder => |ph| {
                        saw_ph = (ph.id == 9 and ph.width == 24.0 and ph.height == 16.0);
                    },
                    else => {},
                }
            }
            const inner = try alloc.create(Paragraph.Inner);
            inner.* = .{
                .gpa = alloc,
                .text = try alloc.dupe(u8, full_text),
                .lines = try alloc.dupe(LineMetric, &.{.{ .start_byte = 0, .end_byte = full_text.len, .width = 40, .height = 22, .baseline = 16 }}),
                .avg_advance = 10,
                .metrics = .{
                    .width = 40,
                    .max_intrinsic_width = 40,
                    .height = 22,
                    .alphabetic_baseline = 16,
                    .longest_line_width = 40,
                    .line_count = 1,
                },
            };
            return .{ .inner = inner };
        }
    };

    const custom_hooks: CanvasHooks = .{ .paragraph_build_headless = Capture.buildHook };
    const CustomBuilders = BoundBuilders(&custom_hooks, false);
    var c_fonts = CustomBuilders.FontContext.init(gpa);
    defer c_fonts.deinit();
    var c_pb = CustomBuilders.ParagraphBuilder.init(&c_fonts);
    defer c_pb.deinit();

    // Push 24 times to force multiple reallocations of strings_pool and variations_pool.
    var k: usize = 0;
    while (k < 24) : (k += 1) {
        try pushTempHelper(&c_pb, 400.0 + @as(f32, @floatFromInt(k)));
        try c_pb.addText("Hi ");
        c_pb.popStyle();
    }
    try c_pb.addPlaceholder(.{ .id = 9, .width = 24.0, .height = 16.0 });
    var p_cap = try c_pb.build(200.0);
    defer p_cap.release();
    try std.testing.expect(Capture.saw_family_ok);
    try std.testing.expect(Capture.saw_locale_ok);
    try std.testing.expect(Capture.saw_ellipsis_ok);
    try std.testing.expect(Capture.saw_var_ok);
    try std.testing.expect(Capture.saw_ph);

    // Exhaustive FailingAllocator sweep over deep-copy pools + placeholder buildHeadless.
    var fail_idx: usize = 0;
    var saw_ok = false;
    while (fail_idx < 128) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const fa = failing.allocator();
        var fonts = FontContext.init(fa);
        defer fonts.deinit();
        var pb = ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        pb.setParagraphStyle(.{ .base_direction = .auto, .max_lines = 2, .ellipsis = "...", .locale = "en-US" }) catch continue;
        pb.pushStyle(.{
            .family = "Inter",
            .locale = "en-US",
            .variations = &.{.{ .tag = "wght".*, .value = 600.0 }},
            .size = 16.0,
        }) catch continue;
        pb.addText("Hello ") catch continue;
        pb.addPlaceholder(.{ .id = 7, .width = 20.0, .height = 14.0, .alignment = .middle }) catch continue;
        pb.addText("World") catch continue;
        pb.popStyle();
        var para = pb.build(120.0) catch continue;
        defer para.release();
        try std.testing.expectEqual(@as(usize, 1), para.placeholderRects().len);
        try std.testing.expectEqual(@as(u32, 7), para.placeholderRects()[0].id);
        saw_ok = true;
        break;
    }
    try std.testing.expect(saw_ok);
}

test "RecordedOp fits within a single 64-byte cache line" {
    try std.testing.expect(@sizeOf(RecordedOp) <= 64);
}

test "Issue #38 IR ops (concat, fillRoundedRectDifference, fillPathBrush, strokePathBrush) & OOM zero-leak" {
    const gpa = std.testing.allocator;
    var pb = PathBuilder.init(gpa);
    defer pb.deinit();
    try pb.moveTo(.{ .x = 0, .y = 0 });
    try pb.lineTo(.{ .x = 40, .y = 0 });
    try pb.lineTo(.{ .x = 40, .y = 20 });
    try pb.close();
    var path = try pb.build();
    defer path.release();

    const stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };

    var fail_idx: usize = 0;
    var saw_ok = false;
    while (fail_idx < 64) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const fa = failing.allocator();
        var rec = Recorder.init(fa, .{ .x = 0, .y = 0, .w = 100, .h = 100 });
        defer rec.deinit();

        rec.concat(.{ .a = 1, .b = 0.2, .c = 0.3, .d = 1, .tx = 5, .ty = 6 }) catch continue;
        // Non-finite concat is ignored cleanly.
        rec.concat(.{ .a = std.math.nan(f32) }) catch continue;
        rec.fillRoundedRectDifference(
            .{ .x = 0, .y = 0, .w = 50, .h = 50 },
            geom.CornerRadii.all(6),
            .{ .x = 8, .y = 4, .w = 34, .h = 40 },
            geom.CornerRadii.all(3),
            geom.Color.rgba(1, 1, 1, 1),
        ) catch continue;
        rec.fillPathBrush(path, .{ .linear_gradient = .{
            .start = .{ .x = 0, .y = 0 },
            .end = .{ .x = 40, .y = 20 },
            .stops = &stops,
        } }) catch continue;
        rec.strokePathBrush(path, .{ .radial_gradient = .{
            .center = .{ .x = 20, .y = 10 },
            .radius = 25,
            .stops = &stops,
        } }, .{
            .width = 4,
            .dash = &.{ 6, 3, 2 },
        }) catch continue;

        var dl = rec.finish() catch continue;
        defer dl.release();
        try std.testing.expectEqual(@as(usize, 4), dl.opCount());
        try std.testing.expectEqual(@as(usize, 4), dl.inner.?.grad_stops.len);
        try std.testing.expectEqual(@as(usize, 6), dl.inner.?.dash_intervals.len);
        saw_ok = true;
        break;
    }
    try std.testing.expect(saw_ok);
}

test "Issue #45 IR ops (FillRule, setTransform/resetTransform, saveDepth/restoreToDepth, conical/elliptical RadialGradient) & OOM zero-leak" {
    const gpa = std.testing.allocator;
    var pb = PathBuilder.init(gpa);
    defer pb.deinit();
    try pb.moveTo(.{ .x = 0, .y = 0 });
    try pb.lineTo(.{ .x = 40, .y = 0 });
    try pb.lineTo(.{ .x = 40, .y = 40 });
    try pb.lineTo(.{ .x = 0, .y = 40 });
    try pb.close();
    var p_nz = try pb.build();
    defer p_nz.release();
    var p_eo = try pb.buildWithRule(.even_odd);
    defer p_eo.release();
    try std.testing.expectEqual(geom.FillRule.non_zero, p_nz.fillRule());
    try std.testing.expectEqual(geom.FillRule.even_odd, p_eo.fillRule());

    const stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };

    var fail_idx: usize = 0;
    var saw_ok = false;
    while (fail_idx < 64) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const fa = failing.allocator();
        var rec = Recorder.init(fa, .{ .x = 0, .y = 0, .w = 200, .h = 200 });
        defer rec.deinit();

        const base_d = rec.saveDepth();
        rec.save() catch continue;
        rec.save() catch continue;
        rec.scale(0, 0) catch continue;
        rec.resetTransform() catch continue;
        rec.setTransform(.{ .a = 1, .b = 0, .c = 0.25, .d = 1, .tx = 10, .ty = 12 }) catch continue;
        rec.setTransform(.{ .a = std.math.nan(f32) }) catch continue;
        rec.fillRadialGradient(
            .{ .x = 0, .y = 0, .w = 80, .h = 40 },
            .{},
            .{ .center = .{ .x = 40, .y = 20 }, .radius = 40, .radius_y = 20, .stops = &stops },
        ) catch continue;
        rec.fillRadialGradient(
            .{ .x = 80, .y = 0, .w = 80, .h = 80 },
            .{},
            .{
                .start_center = .{ .x = 95, .y = 20 },
                .start_radius = 6,
                .center = .{ .x = 125, .y = 50 },
                .radius = 24,
                .stops = &stops,
            },
        ) catch continue;
        rec.fillPath(p_eo, geom.Color.rgba(0, 1, 0, 1)) catch continue;
        rec.fillPathBrush(p_eo, .{ .radial_gradient = .{
            .start_center = .{ .x = 10, .y = 10 },
            .start_radius = 4,
            .center = .{ .x = 30, .y = 30 },
            .radius = 18,
            .stops = &stops,
        } }) catch continue;
        rec.restoreToDepth(base_d) catch continue;

        var dl = rec.finish() catch continue;
        defer dl.release();
        try std.testing.expectEqual(@as(usize, 2), dl.inner.?.aux.radial_grads.len);
        try std.testing.expect(!dl.inner.?.aux.radial_grads[0].is_conical);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), dl.inner.?.aux.radial_grads[0].radius_y, 1e-4);
        try std.testing.expect(dl.inner.?.aux.radial_grads[1].is_conical);
        try std.testing.expectEqual(@as(usize, 1), dl.inner.?.aux.fill_path_grads.len);
        try std.testing.expect(dl.inner.?.aux.fill_path_grads[0].grad.radial.is_conical);
        saw_ok = true;
        break;
    }
    try std.testing.expect(saw_ok);
}

test "Recorder drawVertices: indexed/non-indexed, bounds, validation, NaN tolerance, and OOM zero-leak" {
    const gpa = std.testing.allocator;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = 200, .h = 200 };
    const px = [_]u8{ 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    var tex = Texture.createFromRgba(gpa, &px, 2, 2).?;
    defer tex.release();

    // 1. Validation & no-op guards
    {
        var rec = Recorder.init(gpa, vp);
        defer rec.deinit();

        const v2 = [_]MeshVertex{
            .{ .pos = .{ .x = 0, .y = 0 } },
            .{ .pos = .{ .x = 10, .y = 0 } },
        };
        const v3 = [_]MeshVertex{
            .{ .pos = .{ .x = 10, .y = 20 }, .uv = .{ .x = 0, .y = 0 }, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .pos = .{ .x = 50, .y = 20 }, .uv = .{ .x = 1, .y = 0 }, .color = geom.Color.rgba(0, 1, 0, 1) },
            .{ .pos = .{ .x = 30, .y = 70 }, .uv = .{ .x = 0.5, .y = 1 }, .color = geom.Color.rgba(0, 0, 1, 1) },
        };
        const v4 = [_]MeshVertex{
            .{ .pos = .{ .x = 0, .y = 0 } },
            .{ .pos = .{ .x = 10, .y = 0 } },
            .{ .pos = .{ .x = 10, .y = 10 } },
            .{ .pos = .{ .x = 0, .y = 10 } },
        };

        // < 3 vertices -> silent no-op
        try rec.drawVertices(&v2, null, .{});
        try std.testing.expectEqual(@as(usize, 0), rec.ops.items.len);

        // indexed < 3 indices -> silent no-op
        const idx2 = [_]u16{ 0, 1 };
        try rec.drawVertices(&v4, &idx2, .{});
        try std.testing.expectEqual(@as(usize, 0), rec.ops.items.len);

        // invalid texture -> silent no-op
        try rec.drawVertices(&v3, null, .{ .texture = Texture{} });
        try std.testing.expectEqual(@as(usize, 0), rec.ops.items.len);

        // non-indexed % 3 != 0 -> error.InvalidVertices
        try std.testing.expectError(error.InvalidVertices, rec.drawVertices(&v4, null, .{}));

        // indexed % 3 != 0 -> error.InvalidVertices
        const idx4 = [_]u16{ 0, 1, 2, 3 };
        try std.testing.expectError(error.InvalidVertices, rec.drawVertices(&v4, &idx4, .{}));

        // indexed OOB -> error.InvalidVertices
        const idx_oob = [_]u16{ 0, 1, 4 };
        try std.testing.expectError(error.InvalidVertices, rec.drawVertices(&v4, &idx_oob, .{}));

        // > 65535 vertices -> error.InvalidVertices
        const big_verts = try gpa.alloc(MeshVertex, 65538);
        defer gpa.free(big_verts);
        @memset(big_verts, .{ .pos = .{ .x = 0, .y = 0 } });
        try std.testing.expectError(error.InvalidVertices, rec.drawVertices(big_verts, null, .{}));
        try std.testing.expectEqual(@as(usize, 0), rec.ops.items.len);

        // Valid non-indexed + NaN/Inf tolerance (finite bounds preserved)
        const v_nan = [_]MeshVertex{
            .{ .pos = .{ .x = 10, .y = 20 } },
            .{ .pos = .{ .x = 50, .y = 20 } },
            .{ .pos = .{ .x = 30, .y = 70 } },
            .{ .pos = .{ .x = std.math.nan(f32), .y = 0 } },
            .{ .pos = .{ .x = std.math.inf(f32), .y = 0 } },
            .{ .pos = .{ .x = 0, .y = 0 } },
        };
        try rec.drawVertices(&v_nan, null, .{ .texture = tex, .premultiplied_alpha = true, .dark_color = geom.Color.rgba(0.2, 0.4, 0.6, 1) });

        // Valid indexed quad
        const idx_quad = [_]u16{ 0, 1, 2, 0, 2, 3 };
        try rec.drawVertices(&v4, &idx_quad, .{});

        var dl = try rec.finish();
        defer dl.release();
        const aux = &dl.inner.?.aux;
        try std.testing.expectEqual(@as(usize, 2), aux.draw_vertices.len);
        const dv0 = aux.draw_vertices[0];
        try std.testing.expectEqual(@as(u32, 0), dv0.verts_off);
        try std.testing.expectEqual(@as(u32, 6), dv0.verts_len);
        try std.testing.expectEqual(@as(u32, 0), dv0.indices_len);
        try std.testing.expect(dv0.texture != null);
        try std.testing.expect(dv0.premultiplied_alpha);
        try std.testing.expect(dv0.dark_color != null);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), dv0.bounds.x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), dv0.bounds.y, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 40.0), dv0.bounds.w, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 50.0), dv0.bounds.h, 1e-4);

        const dv1 = aux.draw_vertices[1];
        try std.testing.expectEqual(@as(u32, 6), dv1.verts_off);
        try std.testing.expectEqual(@as(u32, 4), dv1.verts_len);
        try std.testing.expectEqual(@as(u32, 0), dv1.indices_off);
        try std.testing.expectEqual(@as(u32, 6), dv1.indices_len);
        try std.testing.expect(dv1.texture == null);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), dv1.bounds.x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), dv1.bounds.y, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), dv1.bounds.w, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), dv1.bounds.h, 1e-4);
    }
    try std.testing.expectEqual(@as(u32, 1), tex.inner.?.refs.load(.acquire));

    // 2. FailingAllocator OOM zero-leak sweep (including Texture refcount rollback)
    const v_quad = [_]MeshVertex{
        .{ .pos = .{ .x = 0, .y = 0 }, .uv = .{ .x = 0, .y = 0 } },
        .{ .pos = .{ .x = 20, .y = 0 }, .uv = .{ .x = 1, .y = 0 } },
        .{ .pos = .{ .x = 20, .y = 20 }, .uv = .{ .x = 1, .y = 1 } },
        .{ .pos = .{ .x = 0, .y = 20 }, .uv = .{ .x = 0, .y = 1 } },
    };
    const idx_quad = [_]u16{ 0, 1, 2, 0, 2, 3 };
    var saw_ok = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const fa = failing.allocator();
        var rec = Recorder.init(fa, vp);
        defer rec.deinit();
        rec.drawVertices(&v_quad, &idx_quad, .{ .texture = tex, .dark_color = geom.Color.rgba(0.1, 0.2, 0.3, 1) }) catch continue;
        var dl = rec.finish() catch continue;
        defer dl.release();
        saw_ok = true;
        break;
    }
    try std.testing.expect(saw_ok);
    try std.testing.expectEqual(@as(u32, 1), tex.inner.?.refs.load(.acquire));
}

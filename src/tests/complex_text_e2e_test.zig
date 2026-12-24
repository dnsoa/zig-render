//! End-to-end multilingual & complex-script acceptance suite (Issue #21 PR-4):
//! Latin + CJK `locl` + RTL Arabic/Hebrew + Devanagari/Thai + Color Emoji,
//! BiDi visual ordering (UAX #9 L1/L2), editor queries, GPU parity & OOM safety.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const geom = @import("../core/geom.zig");
const canvas = @import("../canvas.zig");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const nfont = @import("../text/font.zig");
const text_types = @import("../text/types.zig");
const nsw = @import("../backends/native/sw.zig");
const nd3d = @import("../backends/native/d3d11.zig");
const nvk = @import("../backends/native/vulkan.zig");
const native_eng = @import("../backends/native/engine.zig");
const gpu_test = @import("native_gpu_test.zig");

const is_apple_metal = (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios) and build_options.native_metal;
const is_windows_d3d11 = builtin.target.os.tag == .windows and build_options.native_d3d11;

fn buildSingleSpanPara(
    fonts: *canvas.FontContext,
    st: canvas.TextStyle,
    para_st: canvas.ParagraphStyle,
    text: []const u8,
    max_width: f32,
) !canvas.Paragraph {
    var pb = canvas.ParagraphBuilder.init(fonts);
    defer pb.deinit();
    try pb.setParagraphStyle(para_st);
    try pb.pushStyle(st);
    try pb.addText(text);
    pb.popStyle();
    return try pb.build(max_width);
}

fn findGlyphByUtf8Start(glyphs: []const text_types.PositionedGlyph, byte_off: u32) ?text_types.PositionedGlyph {
    for (glyphs) |g| {
        if (g.utf8_start == byte_off) return g;
    }
    return null;
}

const ClusterGlyphSummary = struct {
    gids: [8]u16 = @splat(0),
    len: usize = 0,
    advance: f32 = 0,
    color: ?geom.Color = null,
    all_same_color: bool = true,

    fn slice(self: *const ClusterGlyphSummary) []const u16 {
        return self.gids[0..self.len];
    }
};

fn summarizeClusterGlyphs(glyphs: []const text_types.PositionedGlyph, byte_off: u32) !ClusterGlyphSummary {
    var out: ClusterGlyphSummary = .{};
    for (glyphs) |g| {
        if (g.utf8_start != byte_off) continue;
        try std.testing.expect(out.len < out.gids.len);
        out.gids[out.len] = g.glyph_id;
        out.len += 1;
        out.advance += g.advance;
        if (out.color) |prev_c| {
            if (!std.meta.eql(prev_c, g.color)) out.all_same_color = false;
        } else {
            out.color = g.color;
        }
    }
    return out;
}

fn scriptProbeYBand(
    rgba: []const u8,
    w: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    bg: [4]u8,
) ?struct { x: u32, y: u32 } {
    var y: u32 = y0;
    while (y < y1) : (y += 1) {
        var x: u32 = x0;
        while (x < x1) : (x += 1) {
            const px = gpu_test.pixelAt(rgba, w, x, y);
            const dr = if (px[0] > bg[0]) px[0] - bg[0] else bg[0] - px[0];
            const dg = if (px[1] > bg[1]) px[1] - bg[1] else bg[1] - px[1];
            const db = if (px[2] > bg[2]) px[2] - bg[2] else bg[2] - px[2];
            if (@max(dr, @max(dg, db)) > 24) {
                return .{ .x = x, .y = y };
            }
        }
    }
    return null;
}

test "PR-4 (Arabic Cursive): cross-color span joining, letter_spacing protection, and max_lines terminal fina/isol reshaping" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    const base_st = canvas.TextStyle{
        .family = "sans-serif",
        .size = 24.0,
        .color = geom.Color.rgba(0.95, 0.95, 0.98, 1.0),
    };

    // 1. Reference contextual glyph clusters for Beh (U+0628): isolated and 3-Beh init/medi/fina.
    // Note: AAT/OT Arabic fonts may decompose a dotted letter into base + dot mark glyphs per cluster.
    var isol_para = try buildSingleSpanPara(&fonts, base_st, .{}, "\u{0628}", 300.0);
    defer isol_para.release();
    const isol_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(isol_para.inner.?.native_para.?));
    const g_isol = try summarizeClusterGlyphs(isol_np.glyphs, 0);
    try std.testing.expect(g_isol.len >= 1 and g_isol.gids[0] != 0);

    var trio_para = try buildSingleSpanPara(&fonts, base_st, .{}, "\u{0628}\u{0628}\u{0628}", 300.0);
    defer trio_para.release();
    const trio_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(trio_para.inner.?.native_para.?));
    const g_init = try summarizeClusterGlyphs(trio_np.glyphs, 0);
    const g_medi = try summarizeClusterGlyphs(trio_np.glyphs, 2);
    const g_fina = try summarizeClusterGlyphs(trio_np.glyphs, 4);
    try std.testing.expect(g_init.len >= 1 and g_medi.len >= 1 and g_fina.len >= 1);
    try std.testing.expect(!std.mem.eql(u16, g_init.slice(), g_isol.slice()));
    try std.testing.expect(!std.mem.eql(u16, g_medi.slice(), g_isol.slice()));
    try std.testing.expect(!std.mem.eql(u16, g_fina.slice(), g_isol.slice()));
    try std.testing.expect(!std.mem.eql(u16, g_init.slice(), g_fina.slice()));

    // 2. Cross-color Span splitting must not break Arabic cursive joining.
    const c_red = geom.Color.rgba(1.0, 0.2, 0.2, 1.0);
    const c_green = geom.Color.rgba(0.2, 1.0, 0.2, 1.0);
    const c_blue = geom.Color.rgba(0.2, 0.5, 1.0, 1.0);
    var multi_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        var s1 = base_st;
        s1.color = c_red;
        var s2 = base_st;
        s2.color = c_green;
        var s3 = base_st;
        s3.color = c_blue;
        try pb.pushStyle(s1);
        try pb.addText("\u{0628}");
        pb.popStyle();
        try pb.pushStyle(s2);
        try pb.addText("\u{0628}");
        pb.popStyle();
        try pb.pushStyle(s3);
        try pb.addText("\u{0628}");
        pb.popStyle();
        break :blk try pb.build(300.0);
    };
    defer multi_para.release();
    const multi_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(multi_para.inner.?.native_para.?));
    const m0 = try summarizeClusterGlyphs(multi_np.glyphs, 0);
    const m2 = try summarizeClusterGlyphs(multi_np.glyphs, 2);
    const m4 = try summarizeClusterGlyphs(multi_np.glyphs, 4);
    try std.testing.expectEqualSlices(u16, g_init.slice(), m0.slice());
    try std.testing.expectEqualSlices(u16, g_medi.slice(), m2.slice());
    try std.testing.expectEqualSlices(u16, g_fina.slice(), m4.slice());
    try std.testing.expect(m0.all_same_color and std.meta.eql(c_red, m0.color.?));
    try std.testing.expect(m2.all_same_color and std.meta.eql(c_green, m2.color.?));
    try std.testing.expect(m4.all_same_color and std.meta.eql(c_blue, m4.color.?));

    // 3. `letter_spacing` must apply to Latin but never tear cursive Arabic joining or add advance.
    const mixed_text = "ab \u{0628}\u{0628}\u{0628} cd";
    var ls0_para = try buildSingleSpanPara(&fonts, base_st, .{}, mixed_text, 600.0);
    defer ls0_para.release();
    var ls_st = base_st;
    ls_st.letter_spacing = 8.0;
    var ls8_para = try buildSingleSpanPara(&fonts, ls_st, .{}, mixed_text, 600.0);
    defer ls8_para.release();

    const ls0_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ls0_para.inner.?.native_para.?));
    const ls8_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ls8_para.inner.?.native_para.?));
    try std.testing.expectApproxEqAbs(
        findGlyphByUtf8Start(ls0_np.glyphs, 0).?.advance + 8.0,
        findGlyphByUtf8Start(ls8_np.glyphs, 0).?.advance,
        1e-3,
    );
    try std.testing.expectApproxEqAbs(
        findGlyphByUtf8Start(ls0_np.glyphs, 1).?.advance + 8.0,
        findGlyphByUtf8Start(ls8_np.glyphs, 1).?.advance,
        1e-3,
    );
    for ([_]u32{ 3, 5, 7 }) |ar_off| {
        const g0 = try summarizeClusterGlyphs(ls0_np.glyphs, ar_off);
        const g8 = try summarizeClusterGlyphs(ls8_np.glyphs, ar_off);
        try std.testing.expectEqualSlices(u16, g0.slice(), g8.slice());
        try std.testing.expectApproxEqAbs(g0.advance, g8.advance, 1e-3);
    }
    const last_d_off: u32 = @intCast(mixed_text.len - 1);
    try std.testing.expectApproxEqAbs(
        findGlyphByUtf8Start(ls0_np.glyphs, last_d_off).?.advance,
        findGlyphByUtf8Start(ls8_np.glyphs, last_d_off).?.advance,
        1e-3,
    );

    // 4. `max_lines = 1` + ellipsis mid-word truncation must reshape trailing Beh to `fina` or `isol`.
    var ell_para = try buildSingleSpanPara(&fonts, base_st, .{}, "\u{2026}", 200.0);
    defer ell_para.release();
    const ell_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ell_para.inner.?.native_para.?));
    var ell_w: f32 = 0;
    for (ell_np.glyphs) |eg| ell_w += eg.advance;

    const long_arabic = "\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}";
    const three_limit = g_init.advance + g_medi.advance * 2.0 + ell_w + 1.0;
    var trunc_multi = try buildSingleSpanPara(&fonts, base_st, .{ .max_lines = 1, .ellipsis = "\u{2026}" }, long_arabic, three_limit);
    defer trunc_multi.release();
    try std.testing.expect(trunc_multi.metrics().did_exceed_max_lines);
    const tm_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(trunc_multi.inner.?.native_para.?));
    var max_ar_start: u32 = 0;
    var has_ar = false;
    for (tm_np.glyphs) |tg| {
        if (tg.utf8_end > tg.utf8_start) {
            if (!has_ar or tg.utf8_start > max_ar_start) max_ar_start = tg.utf8_start;
            has_ar = true;
        }
    }
    try std.testing.expect(has_ar and max_ar_start >= 2);
    const last_multi_cluster = try summarizeClusterGlyphs(tm_np.glyphs, max_ar_start);
    try std.testing.expectEqualSlices(u16, g_fina.slice(), last_multi_cluster.slice());
    try std.testing.expect(!std.mem.eql(u16, last_multi_cluster.slice(), g_medi.slice()));

    const one_limit = g_init.advance + g_medi.advance * 0.5 + ell_w;
    var trunc_single = try buildSingleSpanPara(&fonts, base_st, .{ .max_lines = 1, .ellipsis = "\u{2026}" }, long_arabic, one_limit);
    defer trunc_single.release();
    try std.testing.expect(trunc_single.metrics().did_exceed_max_lines);
    const ts_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(trunc_single.inner.?.native_para.?));
    var single_max_start: u32 = 0;
    for (ts_np.glyphs) |tg| {
        if (tg.utf8_end > tg.utf8_start) {
            single_max_start = @max(single_max_start, tg.utf8_start);
        }
    }
    try std.testing.expectEqual(@as(u32, 0), single_max_start);
    const single_ar_cluster = try summarizeClusterGlyphs(ts_np.glyphs, 0);
    try std.testing.expectEqualSlices(u16, g_isol.slice(), single_ar_cluster.slice());
}

test "PR-4 (BiDi & Editor): mixed LTR+RTL+digits wrapping (UAX #9 L1/L2), half-cluster hitTestPoint & disjoint selectionRects" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    const st = canvas.TextStyle{
        .family = "sans-serif",
        .size = 18.0,
    };

    // 1. Wrapped multi-line mixed LTR + Hebrew/Arabic RTL + European digits + trailing space (UAX #9 L1/L2).
    const wrap_text = "Start \u{05D0}\u{05D1}\u{05D2} 1234 \u{0645}\u{0631}\u{062D}\u{0628}\u{0627} 5678 End ";
    var wrapped = try buildSingleSpanPara(&fonts, st, .{ .base_direction = .ltr }, wrap_text, 155.0);
    defer wrapped.release();

    try std.testing.expect(wrapped.metrics().line_count >= 2);
    const w_clusters = wrapped.inner.?.clusters;
    try std.testing.expect(w_clusters.len > 0);

    // Clusters must remain strictly ordered by ascending `utf8_start`.
    for (1..w_clusters.len) |ci| {
        try std.testing.expect(w_clusters[ci - 1].utf8_start <= w_clusters[ci].utf8_start);
        if (w_clusters[ci - 1].utf8_start == w_clusters[ci].utf8_start) {
            try std.testing.expect(w_clusters[ci - 1].line_idx <= w_clusters[ci].line_idx);
        }
    }

    // Same-line RTL clusters descend in visual_x as utf8_start rises; embedded European digits stay L->R.
    for ([_][]const u8{ "\u{05D0}\u{05D1}\u{05D2}", "\u{0645}\u{0631}\u{062D}\u{0628}\u{0627}" }) |rtl_word| {
        const w_off = std.mem.indexOf(u8, wrap_text, rtl_word).?;
        const w_end = w_off + rtl_word.len;
        var prev_c: ?canvas.ClusterRecord = null;
        for (w_clusters) |c| {
            if (c.utf8_start < w_off or c.utf8_end > w_end) continue;
            if (prev_c) |pc| {
                if (pc.line_idx == c.line_idx) try std.testing.expect(pc.visual_x > c.visual_x);
            }
            prev_c = c;
        }
    }
    for ([_][]const u8{ "1234", "5678" }) |digits| {
        const d_off = std.mem.indexOf(u8, wrap_text, digits).?;
        var prev_d: ?canvas.ClusterRecord = null;
        for (w_clusters) |c| {
            if (c.utf8_start < d_off or c.utf8_end > d_off + digits.len) continue;
            if (prev_d) |pd| {
                if (pd.line_idx == c.line_idx) try std.testing.expect(pd.visual_x < c.visual_x);
            }
            prev_d = c;
        }
    }

    // RTL digits inside RTL paragraph base direction: `[second RTL] [123] [first RTL]`.
    const rtl_digits_text = "\u{0645}\u{0631}\u{062D} 123 \u{0639}\u{0627}\u{0644}";
    var rtl_para = try buildSingleSpanPara(&fonts, st, .{ .base_direction = .rtl }, rtl_digits_text, 400.0);
    defer rtl_para.release();
    const rc = rtl_para.inner.?.clusters;
    const first_rtl_start: usize = 0;
    const digits_start = std.mem.indexOf(u8, rtl_digits_text, "123").?;
    const second_rtl_start = std.mem.indexOf(u8, rtl_digits_text, "\u{0639}").?;
    var c_rtl1: ?canvas.ClusterRecord = null;
    var c_dig_1: ?canvas.ClusterRecord = null;
    var c_dig_3: ?canvas.ClusterRecord = null;
    var c_rtl2: ?canvas.ClusterRecord = null;
    for (rc) |c| {
        if (c.utf8_start == first_rtl_start) c_rtl1 = c;
        if (c.utf8_start == digits_start) c_dig_1 = c;
        if (c.utf8_start == digits_start + 2) c_dig_3 = c;
        if (c.utf8_start == second_rtl_start) c_rtl2 = c;
    }
    try std.testing.expect(c_rtl1 != null and c_dig_1 != null and c_dig_3 != null and c_rtl2 != null);
    try std.testing.expect(c_rtl2.?.visual_x < c_dig_1.?.visual_x);
    try std.testing.expect(c_dig_1.?.visual_x < c_dig_3.?.visual_x);
    try std.testing.expect(c_dig_3.?.visual_x < c_rtl1.?.visual_x);

    // 2. Single-line mixed LTR + Hebrew RTL + LTR for half-cluster hit-testing and disjoint selection boxes.
    const bidi_line_text = "abc \u{05D0}\u{05D1}\u{05D2}\u{05D3} xyz";
    var bidi_para = try buildSingleSpanPara(&fonts, st, .{ .base_direction = .ltr }, bidi_line_text, 400.0);
    defer bidi_para.release();

    const bc = bidi_para.inner.?.clusters;
    const mid_y = bidi_para.lines()[0].height * 0.5;
    const ltr_b = bc[1]; // 'b'
    try std.testing.expect(!ltr_b.isRtl());
    const hit_ltr_left = bidi_para.hitTestPoint(.{ .x = ltr_b.visual_x + ltr_b.advance * 0.2, .y = mid_y });
    try std.testing.expectEqual(@as(usize, ltr_b.utf8_start), hit_ltr_left.byte_offset);
    try std.testing.expectEqual(canvas.CaretAffinity.downstream, hit_ltr_left.affinity);
    const hit_ltr_right = bidi_para.hitTestPoint(.{ .x = ltr_b.visual_x + ltr_b.advance * 0.8, .y = mid_y });
    try std.testing.expectEqual(@as(usize, ltr_b.utf8_end), hit_ltr_right.byte_offset);
    try std.testing.expectEqual(canvas.CaretAffinity.upstream, hit_ltr_right.affinity);

    const he_offset = std.mem.indexOf(u8, bidi_line_text, "\u{05D0}").?;
    var rtl_c: ?canvas.ClusterRecord = null;
    for (bc) |c| {
        if (c.utf8_start == he_offset) {
            rtl_c = c;
            break;
        }
    }
    try std.testing.expect(rtl_c != null and rtl_c.?.isRtl());
    // In RTL, left half leads to utf8_end/upstream; right half leads to utf8_start/downstream.
    const hit_rtl_left = bidi_para.hitTestPoint(.{ .x = rtl_c.?.visual_x + rtl_c.?.advance * 0.2, .y = mid_y });
    try std.testing.expectEqual(@as(usize, rtl_c.?.utf8_end), hit_rtl_left.byte_offset);
    try std.testing.expectEqual(canvas.CaretAffinity.upstream, hit_rtl_left.affinity);
    const hit_rtl_right = bidi_para.hitTestPoint(.{ .x = rtl_c.?.visual_x + rtl_c.?.advance * 0.8, .y = mid_y });
    try std.testing.expectEqual(@as(usize, rtl_c.?.utf8_start), hit_rtl_right.byte_offset);
    try std.testing.expectEqual(canvas.CaretAffinity.downstream, hit_rtl_right.affinity);

    // Selecting across LTR into the logical start (visual right) of an RTL run leaves the visual left RTL clusters unselected -> 2 disjoint boxes.
    const sel_start: usize = 1; // 'b'
    const sel_end: usize = he_offset + 4; // first two Hebrew letters
    var small_buf: [1]canvas.TextBox = undefined;
    try std.testing.expectEqual(@as(usize, 2), bidi_para.selectionRectsBuf(sel_start, sel_end, .tight, &small_buf));

    var boxes_buf: [4]canvas.TextBox = undefined;
    const needed = bidi_para.selectionRectsBuf(sel_start, sel_end, .tight, &boxes_buf);
    try std.testing.expectEqual(@as(usize, 2), needed);
    try std.testing.expectEqual(@as(u32, 0), boxes_buf[0].line_idx);
    try std.testing.expectEqual(@as(u32, 0), boxes_buf[1].line_idx);
    try std.testing.expect(boxes_buf[0].rect.x + boxes_buf[0].rect.w < boxes_buf[1].rect.x - 0.5);
    try std.testing.expectEqual(canvas.TextDirection.ltr, boxes_buf[0].direction);
    try std.testing.expectEqual(canvas.TextDirection.rtl, boxes_buf[1].direction);
}

test "PR-4 (Devanagari, Thai & CJK locl): combining mark anchoring, atomic grapheme stepping, and zh-Hans vs ja locale differences" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    // 1. Devanagari conjunct + matra + atomic grapheme navigation
    const deva_text = "\u{0928}\u{092E}\u{0938}\u{094D}\u{0924}\u{0947} \u{0915}\u{093F}";
    var deva_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0 }, .{}, deva_text, 400.0);
    defer deva_para.release();
    const deva_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(deva_para.inner.?.native_para.?));
    try std.testing.expect(deva_np.glyphs.len > 0);
    for (deva_np.glyphs) |g| {
        try std.testing.expect(g.glyph_id != 0 or g.utf8_end - g.utf8_start == 1);
    }
    const dc = deva_para.inner.?.clusters;
    for (1..dc.len) |i| try std.testing.expect(dc[i - 1].utf8_start < dc[i].utf8_start);

    const ki_off = std.mem.indexOf(u8, deva_text, "\u{0915}\u{093F}").?;
    try std.testing.expectEqual(deva_text.len, deva_para.nextGraphemeBoundary(ki_off));
    try std.testing.expectEqual(ki_off, deva_para.prevGraphemeBoundary(deva_text.len));

    // Round-trip forward & backward stepping across every Devanagari grapheme cluster.
    var pos: usize = 0;
    var step_starts: std.ArrayListUnmanaged(usize) = .empty;
    defer step_starts.deinit(gpa);
    while (pos < deva_text.len) {
        try step_starts.append(gpa, pos);
        const nxt = deva_para.nextGraphemeBoundary(pos);
        try std.testing.expect(nxt > pos);
        pos = nxt;
    }
    var rev = deva_text.len;
    var si = step_starts.items.len;
    while (si > 0) {
        si -= 1;
        rev = deva_para.prevGraphemeBoundary(rev);
        try std.testing.expectEqual(step_starts.items[si], rev);
    }

    // 2. Thai stacked tone + vowel marks: zero-advance mark positioning & atomic grapheme boundaries
    const thai_text = "\u{0E19}\u{0E49}\u{0E33} \u{0E1E}\u{0E35}\u{0E48}";
    var thai_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0 }, .{}, thai_text, 400.0);
    defer thai_para.release();
    const thai_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(thai_para.inner.?.native_para.?));
    var saw_zero_adv_mark = false;
    var saw_real_thai_glyph = false;
    for ([_]u32{ 0, 10 }) |cl_off| {
        var base_glyph: ?text_types.PositionedGlyph = null;
        for (thai_np.glyphs) |g| {
            if (g.utf8_start != cl_off) continue;
            if (g.glyph_id != 0 and g.utf8_end - g.utf8_start > 1) saw_real_thai_glyph = true;
            if (g.advance > 0.1 and base_glyph == null) base_glyph = g;
            if (g.glyph_id != 0 and g.advance <= 0.1) {
                saw_zero_adv_mark = true;
                try std.testing.expect(std.math.isFinite(g.x) and std.math.isFinite(g.baseline_y));
                if (base_glyph) |bg| {
                    try std.testing.expect(g.x >= bg.x - bg.advance);
                    try std.testing.expect(g.x <= bg.x + bg.advance + 2.0);
                }
            }
        }
    }
    try std.testing.expect(saw_real_thai_glyph);
    try std.testing.expect(saw_zero_adv_mark);
    try std.testing.expectEqual(@as(usize, 9), thai_para.nextGraphemeBoundary(0)); // น้ำ = 9 UTF-8 bytes
    try std.testing.expectEqual(@as(usize, 0), thai_para.prevGraphemeBoundary(9));
    try std.testing.expectEqual(thai_text.len, thai_para.nextGraphemeBoundary(10)); // พี่ = 9 UTF-8 bytes
    try std.testing.expectEqual(@as(usize, 10), thai_para.prevGraphemeBoundary(thai_text.len));

    // 3. CJK locale (`zh-Hans` vs `ja`) OpenType `locl` / locale font differentiation
    const cjk_sample = "\u{76F4}\u{9AA8}\u{5203}\u{6D77}\u{9580}\u{5FA9}\u{6B21}";
    var zh_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0, .locale = "zh-Hans" }, .{}, cjk_sample, 400.0);
    defer zh_para.release();
    var ja_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0, .locale = "ja" }, .{}, cjk_sample, 400.0);
    defer ja_para.release();

    const zh_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(zh_para.inner.?.native_para.?));
    const ja_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ja_para.inner.?.native_para.?));
    try std.testing.expectEqual(zh_np.glyphs.len, ja_np.glyphs.len);
    var differs = false;
    for (zh_np.glyphs, ja_np.glyphs) |zg, jg| {
        const zhash: u64 = switch (zg.source) {
            .ct_font => |cf| cf.font_hash,
            .dw_face => |df| df.font_hash,
            .ft_face => |ff| ff.font_hash,
            else => 0,
        };
        const jhash: u64 = switch (jg.source) {
            .ct_font => |cf| cf.font_hash,
            .dw_face => |df| df.font_hash,
            .ft_face => |ff| ff.font_hash,
            else => 0,
        };
        if (zg.glyph_id != jg.glyph_id or zhash != jhash or @abs(zg.advance - jg.advance) > 0.25) {
            differs = true;
            break;
        }
    }
    try std.testing.expect(differs);
}

test "PR-4 (Color Emoji & Presentation): ZWJ family, skin tone, flag pair, and VS15 text vs VS16 color emoji" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    const emoji_text = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466} \u{1F469}\u{1F3FD}\u{200D}\u{1F4BB} \u{1F1E8}\u{1F1F3} \u{2764}\u{FE0E} \u{2764}\u{FE0F}";
    var para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0 }, .{}, emoji_text, 400.0);
    defer para.release();

    // Atomic grapheme stepping across 25B ZWJ family, 15B skin+ZWJ, 8B flag, 6B VS15 text heart, 6B VS16 color heart.
    const expected_bounds = [_]usize{ 0, 25, 26, 41, 42, 50, 51, 57, 58, 64 };
    var b_idx: usize = 0;
    while (b_idx + 1 < expected_bounds.len) : (b_idx += 1) {
        try std.testing.expectEqual(expected_bounds[b_idx + 1], para.nextGraphemeBoundary(expected_bounds[b_idx]));
        try std.testing.expectEqual(expected_bounds[b_idx], para.prevGraphemeBoundary(expected_bounds[b_idx + 1]));
    }

    const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(para.inner.?.native_para.?));
    const g_zwj = findGlyphByUtf8Start(np.glyphs, 0).?;
    const g_skin = findGlyphByUtf8Start(np.glyphs, 26).?;
    const g_flag = findGlyphByUtf8Start(np.glyphs, 42).?;
    const g_vs15 = findGlyphByUtf8Start(np.glyphs, 51).?;
    const g_vs16 = findGlyphByUtf8Start(np.glyphs, 58).?;

    try std.testing.expect(g_zwj.glyph_id != 0 and g_zwj.is_color);
    try std.testing.expect(g_skin.glyph_id != 0 and g_skin.is_color);
    try std.testing.expect(g_flag.glyph_id != 0 and g_flag.is_color);
    try std.testing.expect(g_vs16.glyph_id != 0 and g_vs16.is_color);
    try std.testing.expect(!g_vs15.is_color);
}

test "PR-4 (E2E GPU Parity & OOM): Multilingual complex scripts (Latin+CJK locl+Arabic+Hebrew+Devanagari+Thai+Color Emoji) <= +-4/255 across Software vs Metal/GLES/D3D11/Vulkan" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 480;
    const H: u32 = 340;

    var sw_engine = try native_eng.Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?native_eng.Engine = null;
    var metal_out: native_eng.OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try native_eng.Engine.init(gpa, io, .metal);
        metal_out = try native_eng.OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*gpu_test.AngleTestContext = try gpu_test.AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?native_eng.Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try native_eng.Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?native_eng.Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try native_eng.Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?native_eng.Engine = if (comptime build_options.native_vulkan)
        native_eng.Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    // Line 1: Latin + CJK zh-Hans vs ja
    var cjk_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .family = "sans-serif", .size = 20.0, .locale = "zh-Hans", .color = geom.Color.rgba(0.95, 0.95, 0.98, 1.0) });
        try pb.addText("zh: \u{76F4}\u{9AA8}\u{5203}\u{6D77}  ");
        pb.popStyle();
        try pb.pushStyle(.{ .family = "sans-serif", .size = 20.0, .locale = "ja", .color = geom.Color.rgba(0.55, 0.85, 1.0, 1.0) });
        try pb.addText("ja: \u{76F4}\u{9AA8}\u{5203}\u{6D77}");
        pb.popStyle();
        break :blk try pb.build(450.0);
    };
    defer cjk_para.release();

    // Line 2: Multi-color joined Arabic + truncated Arabic ellipsis
    var arabic_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .family = "sans-serif", .size = 24.0, .color = geom.Color.rgba(1.0, 0.35, 0.35, 1.0) });
        try pb.addText("\u{0645}\u{0631}");
        pb.popStyle();
        try pb.pushStyle(.{ .family = "sans-serif", .size = 24.0, .color = geom.Color.rgba(0.35, 1.0, 0.55, 1.0) });
        try pb.addText("\u{062D}\u{0628}\u{0627}");
        pb.popStyle();
        try pb.pushStyle(.{ .family = "sans-serif", .size = 24.0, .color = geom.Color.rgba(0.95, 0.92, 0.70, 1.0) });
        try pb.addText(" 123 \u{0639}\u{0627}\u{0644}\u{0645}");
        pb.popStyle();
        break :blk try pb.build(440.0);
    };
    defer arabic_para.release();

    // Line 3: Mixed LTR + Hebrew RTL + underline decoration
    var bidi_para = try buildSingleSpanPara(
        &fonts,
        .{
            .family = "sans-serif",
            .size = 20.0,
            .color = geom.Color.rgba(0.90, 0.94, 0.98, 1.0),
            .decoration = .{ .underline = true },
            .decoration_style = .solid,
            .decoration_color = geom.Color.rgba(0.35, 0.80, 1.0, 1.0),
        },
        .{ .base_direction = .ltr },
        "Hi \u{05E9}\u{05DC}\u{05D5}\u{05DD} 42 End",
        440.0,
    );
    defer bidi_para.release();

    // Line 4: Devanagari & Thai combining scripts
    var indic_thai_para = try buildSingleSpanPara(
        &fonts,
        .{ .family = "sans-serif", .size = 22.0, .color = geom.Color.rgba(1.0, 0.82, 0.45, 1.0) },
        .{},
        "\u{0928}\u{092E}\u{0938}\u{094D}\u{0924}\u{0947}  \u{0E19}\u{0E49}\u{0E33}\u{0E1E}\u{0E35}\u{0E48}",
        440.0,
    );
    defer indic_thai_para.release();

    // Line 5: Color Emoji + VS15 text heart
    var emoji_para = try buildSingleSpanPara(
        &fonts,
        .{ .family = "sans-serif", .size = 28.0, .color = geom.Color.rgba(0.95, 0.95, 0.98, 1.0) },
        .{},
        "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466} \u{1F1E8}\u{1F1F3} \u{2764}\u{FE0F} \u{2764}\u{FE0E}",
        440.0,
    );
    defer emoji_para.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.hex(0x0D131C));
    try rec.drawParagraph(cjk_para, .{ .x = 16, .y = 14 });
    try rec.drawParagraph(arabic_para, .{ .x = 16, .y = 64 });
    try rec.drawParagraph(bidi_para, .{ .x = 16, .y = 122 });
    try rec.drawParagraph(indic_thai_para, .{ .x = 16, .y = 178 });
    try rec.drawParagraph(emoji_para, .{ .x = 16, .y = 238 });
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(91, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();
    const bg: [4]u8 = .{ 0x0D, 0x13, 0x1C, 0xFF };

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    var probes: std.ArrayListUnmanaged(Probe) = .empty;
    defer probes.deinit(gpa);
    try probes.append(gpa, .{ .x = 4, .y = 4, .name = "bg_clear" });

    const bands = [_]struct { name: []const u8, y0: u32, y1: u32 }{
        .{ .name = "cjk_locl_band", .y0 = 14, .y1 = 54 },
        .{ .name = "arabic_band", .y0 = 64, .y1 = 112 },
        .{ .name = "bidi_hebrew_band", .y0 = 122, .y1 = 166 },
        .{ .name = "devanagari_thai_band", .y0 = 178, .y1 = 226 },
        .{ .name = "color_emoji_band", .y0 = 238, .y1 = 296 },
    };
    for (bands) |b| {
        const hit = scriptProbeYBand(sw_px, W, 16, W - 16, b.y0, b.y1, bg);
        try std.testing.expect(hit != null);
        try probes.append(gpa, .{ .x = hit.?.x, .y = hit.?.y, .name = b.name });
    }

    // Confirm Color Emoji band actually emits saturated polychrome pixels (R/G/B diverge > 25).
    var saw_color_emoji_chroma = false;
    for (238..296) |yy| {
        for (16..240) |xx| {
            const px = gpu_test.pixelAt(sw_px, W, @intCast(xx), @intCast(yy));
            const max_ch = @max(px[0], @max(px[1], px[2]));
            const min_ch = @min(px[0], @min(px[1], px[2]));
            if (max_ch - min_ch > 25) {
                saw_color_emoji_chroma = true;
                try probes.append(gpa, .{ .x = @intCast(xx), .y = @intCast(yy), .name = "emoji_chroma_px" });
                break;
            }
        }
        if (saw_color_emoji_chroma) break;
    }
    try std.testing.expect(saw_color_emoji_chroma);

    const rb = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(92, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb));
        for (probes.items) |p| {
            try gpu_test.expectGoldenBackendParity("Apple Metal", "PR4-Complex", p.name, p.x, p.y, gpu_test.pixelAt(sw_px, W, p.x, p.y), gpu_test.pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(93, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb);
        for (probes.items) |p| {
            try gpu_test.expectGoldenBackendParity("GLES 3.0 (ANGLE)", "PR4-Complex", p.name, p.x, p.y, gpu_test.pixelAt(sw_px, W, p.x, p.y), gpu_test.pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(94, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb));
        for (probes.items) |p| {
            try gpu_test.expectGoldenBackendParity("Direct3D 11", "PR4-Complex", p.name, p.x, p.y, gpu_test.pixelAt(sw_px, W, p.x, p.y), gpu_test.pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(95, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb));
        for (probes.items) |p| {
            try gpu_test.expectGoldenBackendParity("Vulkan 1.1+", "PR4-Complex", p.name, p.x, p.y, gpu_test.pixelAt(sw_px, W, p.x, p.y), gpu_test.pixelAt(rb, W, p.x, p.y), 4);
        }
    }

    // FailingAllocator OOM sweep across multilingual Paragraph build & metrics/hit-testing (0 leaks).
    const typo_ctx = nfont.TypoContext.create(gpa) orelse return error.OutOfMemory;
    defer nfont.TypoContext.destroy(typo_ctx);
    const oom_text = "Hi \u{0645}\u{0631}\u{062D}\u{0628}\u{0627} \u{05E9}\u{05DC}\u{05D5}\u{05DD} \u{0928}\u{092E}\u{0938}\u{094D}\u{0924}\u{0947} \u{0E19}\u{0E49}\u{0E33} \u{76F4}\u{9AA8} \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} \u{2764}\u{FE0E}";
    const oom_ops = [_]canvas.SpanOp{
        .{ .push = .{ .family = "sans-serif", .size = 18.0, .locale = "zh-Hans", .letter_spacing = 2.0 } },
        .{ .text = .{ .start = 0, .len = @intCast(oom_text.len) } },
        .pop,
    };
    var oom_succeeded = false;
    var fail_idx: usize = 0;
    while (fail_idx < 256) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (nfont.paragraphBuild(fa.allocator(), typo_ctx, .{ .max_lines = 1, .ellipsis = "\u{2026}" }, &oom_ops, oom_text, 140.0)) |p_val| {
            var p = p_val;
            defer p.release();
            try std.testing.expect(p.metrics().line_count >= 1);
            oom_succeeded = true;
            break;
        } else |_| {}
    }
    try std.testing.expect(oom_succeeded);
}

test "Audit hardening: ParagraphStyle.locale fallback, RTL visual-left ellipsis, span style retention on truncated cursive tail, bounded hb_face_cache, stable memory font IDs & custom variable font auto-wght" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    // 1. ParagraphStyle.locale fallback (empty TextStyle.locale) differentiates zh-Hans vs ja.
    const cjk_sample = "\u{76F4}\u{9AA8}\u{5203}\u{6D77}\u{9580}\u{5FA9}\u{6B21}";
    var zh_p = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0 }, .{ .locale = "zh-Hans" }, cjk_sample, 400.0);
    defer zh_p.release();
    var ja_p = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0 }, .{ .locale = "ja" }, cjk_sample, 400.0);
    defer ja_p.release();
    const zh_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(zh_p.inner.?.native_para.?));
    const ja_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ja_p.inner.?.native_para.?));
    var para_loc_diff = false;
    for (zh_np.glyphs, ja_np.glyphs) |zg, jg| {
        const zh_h: u64 = switch (zg.source) {
            .ct_font => |cf| cf.font_hash,
            .dw_face => |df| df.font_hash,
            .ft_face => |ff| ff.font_hash,
            else => 0,
        };
        const ja_h: u64 = switch (jg.source) {
            .ct_font => |cf| cf.font_hash,
            .dw_face => |df| df.font_hash,
            .ft_face => |ff| ff.font_hash,
            else => 0,
        };
        if (zg.glyph_id != jg.glyph_id or zh_h != ja_h) {
            para_loc_diff = true;
            break;
        }
    }
    try std.testing.expect(para_loc_diff);

    // 2. RTL max_lines + ellipsis places ellipsis at visual leftmost and shifts cluster visual_x rightward;
    //    styled bold/colored Arabic span keeps its exact span color/weight after cursive tail reshaping.
    const c_gold = geom.Color.rgba(1.0, 0.85, 0.2, 1.0);
    var rtl_trunc = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.setParagraphStyle(.{ .base_direction = .rtl, .max_lines = 1, .ellipsis = "\u{2026}" });
        try pb.pushStyle(.{ .family = "sans-serif", .size = 22.0, .weight = .w700, .color = c_gold });
        try pb.addText("\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}\u{0628}");
        pb.popStyle();
        break :blk try pb.build(60.0);
    };
    defer rtl_trunc.release();
    try std.testing.expect(rtl_trunc.metrics().did_exceed_max_lines);
    const rt_np: *const nfont.NativeParagraph = @ptrCast(@alignCast(rtl_trunc.inner.?.native_para.?));
    var ell_x: ?f32 = null;
    var ell_w: f32 = 0;
    var min_ar_x: f32 = std.math.inf(f32);
    for (rt_np.glyphs) |g| {
        if (g.utf8_start == g.utf8_end) {
            ell_x = if (ell_x) |prev| @min(prev, g.x) else g.x;
            ell_w += g.advance;
        } else {
            min_ar_x = @min(min_ar_x, g.x);
            try std.testing.expect(std.meta.eql(c_gold, g.color));
        }
    }
    try std.testing.expect(ell_x != null and ell_w > 0);
    try std.testing.expect(ell_x.? + ell_w <= min_ar_x + 1.0);
    const rt_clusters = rtl_trunc.inner.?.clusters;
    try std.testing.expect(rt_clusters.len > 0);
    var min_cl_x: f32 = std.math.inf(f32);
    for (rt_clusters) |c| min_cl_x = @min(min_cl_x, c.visual_x);
    try std.testing.expect(min_cl_x >= ell_x.? + ell_w - 1.0);

    // 3. Size-independent macOS hb_face_cache stays bounded across 20 font sizes,
    //    and two memory fonts with identical PostScript name get distinct font_hashes.
    const typo_ctx = nfont.TypoContext.create(gpa) orelse return error.OutOfMemory;
    defer nfont.TypoContext.destroy(typo_ctx);

    const sz_text = "Hello";
    for (0..20) |si| {
        const sz: f32 = 10.0 + @as(f32, @floatFromInt(si));
        const ops = [_]canvas.SpanOp{
            .{ .push = .{ .family = "sans-serif", .size = sz } },
            .{ .text = .{ .start = 0, .len = sz_text.len } },
            .pop,
        };
        var p = try nfont.paragraphBuild(gpa, typo_ctx, .{}, &ops, sz_text, 400.0);
        p.release();
    }
    try std.testing.expect(typo_ctx.hb_face_cache.items.len <= 2);

    const min_ttf = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(min_ttf);
    try typo_ctx.registerFont(min_ttf, "DupPsA");
    try typo_ctx.registerFont(min_ttf, "DupPsB");
    const ops_a = [_]canvas.SpanOp{
        .{ .push = .{ .family = "DupPsA", .size = 18.0 } },
        .{ .text = .{ .start = 0, .len = 1 } },
        .pop,
    };
    const ops_b = [_]canvas.SpanOp{
        .{ .push = .{ .family = "DupPsB", .size = 18.0 } },
        .{ .text = .{ .start = 0, .len = 1 } },
        .pop,
    };
    var pa = try nfont.paragraphBuild(gpa, typo_ctx, .{}, &ops_a, "A", 100.0);
    defer pa.release();
    var pb_mem = try nfont.paragraphBuild(gpa, typo_ctx, .{}, &ops_b, "A", 100.0);
    defer pb_mem.release();
    const np_a: *const nfont.NativeParagraph = @ptrCast(@alignCast(pa.inner.?.native_para.?));
    const np_b: *const nfont.NativeParagraph = @ptrCast(@alignCast(pb_mem.inner.?.native_para.?));
    const hash_a: u64 = switch (np_a.glyphs[0].source) {
        .ct_font => |cf| cf.font_hash,
        .dw_face => |df| df.font_hash,
        .ft_face => |ff| ff.font_hash,
        .ttf => |tf| tf.font.font_hash,
        else => 0,
    };
    const hash_b: u64 = switch (np_b.glyphs[0].source) {
        .ct_font => |cf| cf.font_hash,
        .dw_face => |df| df.font_hash,
        .ft_face => |ff| ff.font_hash,
        .ttf => |tf| tf.font.font_hash,
        else => 0,
    };
    try std.testing.expect(hash_a != 0 and hash_b != 0 and hash_a != hash_b);

    // 4. macOS custom memory variable font automatically merges `weight` -> `wght` without explicit `.variations`.
    if (comptime builtin.target.os.tag == .macos) {
        const sfns_path = "/System/Library/Fonts/SFNS.ttf";
        if (std.posix.openat(std.posix.AT.FDCWD, sfns_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0)) |fd| {
            defer std.Io.Threaded.closeFd(fd);
            var sfns_bytes: std.ArrayListUnmanaged(u8) = .empty;
            defer sfns_bytes.deinit(gpa);
            var chunk: [16384]u8 = undefined;
            while (true) {
                const n = std.posix.read(fd, &chunk) catch break;
                if (n == 0) break;
                try sfns_bytes.appendSlice(gpa, chunk[0..n]);
            }
            if (sfns_bytes.items.len > 1024) {
                try fonts.registerMemoryFont(sfns_bytes.items, "MemVarSFNS");
                var p_light = try buildSingleSpanPara(&fonts, .{ .family = "MemVarSFNS", .size = 24.0, .weight = .w200 }, .{}, "WWWW", 400.0);
                defer p_light.release();
                var p_heavy = try buildSingleSpanPara(&fonts, .{ .family = "MemVarSFNS", .size = 24.0, .weight = .w800 }, .{}, "WWWW", 400.0);
                defer p_heavy.release();
                try std.testing.expect(p_heavy.metrics().longest_line_width > p_light.metrics().longest_line_width + 1.0);
            }
        } else |_| {}
    }
}

test "#86: PaintSpan drawParagraphStyled zero-reshape color override, transparent spoiler hiding, emoji alpha modulation, and font-metric decoration pixel parity" {
    if (comptime !text_types.use_harfbuzz) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 360;
    const H: u32 = 80;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var sw_engine = try native_eng.Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var out_a = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer out_a.deinit();
    var out_b = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer out_b.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    const Helper = struct {
        fn renderDl(
            alloc: std.mem.Allocator,
            io_val: std.Io,
            eng: *native_eng.Engine,
            target: *nsw.SwOffscreenTarget,
            dl: canvas.DisplayList,
            bounds: geom.Rect,
            seq: u32,
        ) !void {
            var tree: compositor.LayerTree = .{};
            defer tree.deinit(alloc);
            var tracker: compositor.DamageTracker = .{};
            defer tracker.deinit(alloc);
            const root = try tree.addRoot(alloc);
            _ = try tree.addDisplayList(alloc, root, 1, .{ .dl = dl, .local_bounds = bounds, .dl_gen = seq });
            var ext_reg = ext.ExternalTextureRegistry.init(alloc, io_val);
            defer ext_reg.deinit();
            const dmg = try tracker.compute(alloc, &tree, bounds);
            var plan = try compositor.CompositePlan.build(alloc, &tree, dmg, bounds, 1.0);
            defer plan.deinit(alloc);
            try std.testing.expect(eng.presentPlan(186, target.presentTarget(), W, H, seq, &plan, &ext_reg));
        }
    };

    const bg_col = geom.Color.rgba(0, 0, 0, 1);
    const base_white = geom.Color.rgba(1, 1, 1, 1);
    const pure_red = geom.Color.rgba(1, 0, 0, 1);
    const pure_green = geom.Color.rgba(0, 1, 0, 1);
    const pure_blue = geom.Color.rgba(0, 0, 1, 1);

    // 1. Single shaped Paragraph handle ("Alpha Beta \u{2764}\u{FE0F}") reused across multiple DLs without reshaping.
    const msg = "Alpha Beta \u{2764}\u{FE0F}";
    var base_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 24.0, .color = base_white }, .{}, msg, 340.0);
    defer base_para.release();

    // 1a. Empty spans fast-path bitwise pixel equality with drawParagraph.
    {
        var rec1 = canvas.Recorder.init(gpa, vp);
        defer rec1.deinit();
        try rec1.fillRect(vp, bg_col);
        try rec1.drawParagraph(base_para, .{ .x = 12, .y = 16 });
        var dl1 = try rec1.finish();
        defer dl1.release();

        var rec2 = canvas.Recorder.init(gpa, vp);
        defer rec2.deinit();
        try rec2.fillRect(vp, bg_col);
        try rec2.drawParagraphStyled(base_para, .{ .x = 12, .y = 16 }, &.{});
        var dl2 = try rec2.finish();
        defer dl2.release();

        try Helper.renderDl(gpa, io, &sw_engine, &out_a, dl1, vp, 1);
        try Helper.renderDl(gpa, io, &sw_engine, &out_b, dl2, vp, 2);
        try std.testing.expectEqualSlices(u8, out_a.pixels(), out_b.pixels());
    }

    // 1b. Zero-reshape recolor ("Alpha" -> red), transparent spoiler ("Beta" -> hidden), and Emoji alpha modulation.
    var alpha_box: [4]canvas.TextBox = undefined;
    try std.testing.expect(base_para.selectionRectsBuf(0, 5, .tight, &alpha_box) >= 1);
    var beta_box: [4]canvas.TextBox = undefined;
    try std.testing.expect(base_para.selectionRectsBuf(6, 10, .tight, &beta_box) >= 1);
    var emoji_box: [4]canvas.TextBox = undefined;
    try std.testing.expect(base_para.selectionRectsBuf(11, msg.len, .tight, &emoji_box) >= 1);

    {
        const spans_hidden = [_]canvas.PaintSpan{
            .{ .lo = 0, .hi = 5, .color = pure_red },
            .{ .lo = 6, .hi = 10, .color = geom.Color.transparent },
            .{ .lo = 11, .hi = @intCast(msg.len), .color = geom.Color.rgba(0, 0, 1, 0.4) },
        };
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.fillRect(vp, bg_col);
        try rec.drawParagraphStyled(base_para, .{ .x = 12, .y = 16 }, &spans_hidden);
        var dl = try rec.finish();
        defer dl.release();

        try Helper.renderDl(gpa, io, &sw_engine, &out_a, dl, vp, 3);
        const px = out_a.pixels();

        // "Alpha" region must have red pixels with zero green/blue.
        const ax0: u32 = @intFromFloat(@max(0.0, @floor(12.0 + alpha_box[0].rect.x)));
        const ax1: u32 = @min(W, @as(u32, @intFromFloat(@ceil(12.0 + alpha_box[0].rect.x + alpha_box[0].rect.w))));
        var red_hits: usize = 0;
        for (16..56) |yy| {
            for (ax0..ax1) |xx| {
                const p = gpu_test.pixelAt(px, W, @intCast(xx), @intCast(yy));
                if (p[0] > 40) {
                    red_hits += 1;
                    try std.testing.expectEqual(@as(u8, 0), p[1]);
                    try std.testing.expectEqual(@as(u8, 0), p[2]);
                }
            }
        }
        try std.testing.expect(red_hits > 20);

        // "Beta" region must be 100% hidden (pure black background, 0 ink pixels).
        const bx0: u32 = @intFromFloat(@max(0.0, @ceil(12.0 + beta_box[0].rect.x + 2.0)));
        const bx1: u32 = @min(W, @as(u32, @intFromFloat(@floor(12.0 + beta_box[0].rect.x + beta_box[0].rect.w - 2.0))));
        for (16..56) |yy| {
            for (bx0..bx1) |xx| {
                const p = gpu_test.pixelAt(px, W, @intCast(xx), @intCast(yy));
                try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, p);
            }
        }

        // Color Emoji "\u{2764}\u{FE0F}" must preserve red polychrome (not tinted blue) with ~0.4 alpha attenuation.
        const ex0: u32 = @intFromFloat(@max(0.0, @floor(12.0 + emoji_box[0].rect.x)));
        const ex1: u32 = @min(W, @as(u32, @intFromFloat(@ceil(12.0 + emoji_box[0].rect.x + emoji_box[0].rect.w))));
        var emoji_red_dom: usize = 0;
        var emoji_max_r: u8 = 0;
        for (14..60) |yy| {
            for (ex0..ex1) |xx| {
                const p = gpu_test.pixelAt(px, W, @intCast(xx), @intCast(yy));
                if (p[0] > p[2] + 15) {
                    emoji_red_dom += 1;
                    emoji_max_r = @max(emoji_max_r, p[0]);
                }
            }
        }
        try std.testing.expect(emoji_red_dom > 10);
        try std.testing.expect(emoji_max_r <= 120); // attenuated by 0.4 alpha over black

        // Reveal "Beta" in pure green using the exact same `base_para` handle.
        const spans_revealed = [_]canvas.PaintSpan{
            .{ .lo = 6, .hi = 10, .color = pure_green },
        };
        var rec_rev = canvas.Recorder.init(gpa, vp);
        defer rec_rev.deinit();
        try rec_rev.fillRect(vp, bg_col);
        try rec_rev.drawParagraphStyled(base_para, .{ .x = 12, .y = 16 }, &spans_revealed);
        var dl_rev = try rec_rev.finish();
        defer dl_rev.release();
        try Helper.renderDl(gpa, io, &sw_engine, &out_b, dl_rev, vp, 4);
        var green_hits: usize = 0;
        for (16..56) |yy| {
            for (bx0..bx1) |xx| {
                const p = gpu_test.pixelAt(out_b.pixels(), W, @intCast(xx), @intCast(yy));
                if (p[1] > 40 and p[0] == 0 and p[2] == 0) green_hits += 1;
            }
        }
        try std.testing.expect(green_hits > 15);
    }

    // 2. Font-metric decoration bitwise pixel parity: static TextStyle.decoration vs dynamic PaintSpan.decoration
    //    for both `.solid` (underline + line_through) and `.wavy` (underline).
    const deco_text = "Hover Link Parity";
    var plain_deco_para = try buildSingleSpanPara(&fonts, .{ .family = "sans-serif", .size = 22.0, .color = pure_blue }, .{}, deco_text, 320.0);
    defer plain_deco_para.release();

    // 2a. Solid underline + line_through
    {
        var static_solid = try buildSingleSpanPara(
            &fonts,
            .{
                .family = "sans-serif",
                .size = 22.0,
                .color = pure_blue,
                .decoration = .{ .underline = true, .line_through = true },
                .decoration_style = .solid,
                .decoration_color = pure_blue,
            },
            .{},
            deco_text,
            320.0,
        );
        defer static_solid.release();

        var rec_st = canvas.Recorder.init(gpa, vp);
        defer rec_st.deinit();
        try rec_st.fillRect(vp, bg_col);
        try rec_st.drawParagraph(static_solid, .{ .x = 14, .y = 18 });
        var dl_st = try rec_st.finish();
        defer dl_st.release();

        const dyn_spans = [_]canvas.PaintSpan{
            .{
                .lo = 0,
                .hi = @intCast(deco_text.len),
                .decoration = .{ .underline = true, .line_through = true },
                .decoration_style = .solid,
                .decoration_color = pure_blue,
            },
        };
        var rec_dy = canvas.Recorder.init(gpa, vp);
        defer rec_dy.deinit();
        try rec_dy.fillRect(vp, bg_col);
        try rec_dy.drawParagraphStyled(plain_deco_para, .{ .x = 14, .y = 18 }, &dyn_spans);
        var dl_dy = try rec_dy.finish();
        defer dl_dy.release();

        try Helper.renderDl(gpa, io, &sw_engine, &out_a, dl_st, vp, 5);
        try Helper.renderDl(gpa, io, &sw_engine, &out_b, dl_dy, vp, 6);
        try std.testing.expectEqualSlices(u8, out_a.pixels(), out_b.pixels());

        // Suppress static decoration dynamically via `.decoration = .none` -> matches undecorated paragraph!
        var rec_plain = canvas.Recorder.init(gpa, vp);
        defer rec_plain.deinit();
        try rec_plain.fillRect(vp, bg_col);
        try rec_plain.drawParagraph(plain_deco_para, .{ .x = 14, .y = 18 });
        var dl_plain = try rec_plain.finish();
        defer dl_plain.release();

        const clear_spans = [_]canvas.PaintSpan{
            .{ .lo = 0, .hi = @intCast(deco_text.len), .decoration = .none },
        };
        var rec_clr = canvas.Recorder.init(gpa, vp);
        defer rec_clr.deinit();
        try rec_clr.fillRect(vp, bg_col);
        try rec_clr.drawParagraphStyled(static_solid, .{ .x = 14, .y = 18 }, &clear_spans);
        var dl_clr = try rec_clr.finish();
        defer dl_clr.release();

        try Helper.renderDl(gpa, io, &sw_engine, &out_a, dl_plain, vp, 7);
        try Helper.renderDl(gpa, io, &sw_engine, &out_b, dl_clr, vp, 8);
        try std.testing.expectEqualSlices(u8, out_a.pixels(), out_b.pixels());
    }

    // 2b. Wavy underline with custom decoration_color
    {
        var static_wavy = try buildSingleSpanPara(
            &fonts,
            .{
                .family = "sans-serif",
                .size = 22.0,
                .color = pure_blue,
                .decoration = .{ .underline = true },
                .decoration_style = .wavy,
                .decoration_color = pure_red,
            },
            .{},
            deco_text,
            320.0,
        );
        defer static_wavy.release();

        var rec_st = canvas.Recorder.init(gpa, vp);
        defer rec_st.deinit();
        try rec_st.fillRect(vp, bg_col);
        try rec_st.drawParagraph(static_wavy, .{ .x = 14, .y = 18 });
        var dl_st = try rec_st.finish();
        defer dl_st.release();

        const wavy_spans = [_]canvas.PaintSpan{
            .{
                .lo = 0,
                .hi = @intCast(deco_text.len),
                .decoration = .{ .underline = true },
                .decoration_style = .wavy,
                .decoration_color = pure_red,
            },
        };
        var rec_dy = canvas.Recorder.init(gpa, vp);
        defer rec_dy.deinit();
        try rec_dy.fillRect(vp, bg_col);
        try rec_dy.drawParagraphStyled(plain_deco_para, .{ .x = 14, .y = 18 }, &wavy_spans);
        var dl_dy = try rec_dy.finish();
        defer dl_dy.release();

        try Helper.renderDl(gpa, io, &sw_engine, &out_a, dl_st, vp, 9);
        try Helper.renderDl(gpa, io, &sw_engine, &out_b, dl_dy, vp, 10);
        try std.testing.expectEqualSlices(u8, out_a.pixels(), out_b.pixels());
    }
}

//! Unified paragraph layout helpers, ligature cluster splitting, and fontless headless builder.

const std = @import("std");
const ir = @import("../core/ir.zig");
const types = @import("types.zig");
const unicode = @import("unicode.zig");

/// Split a multi-cluster ligature glyph into `K` equal-width logical `ClusterRecord`s
/// ordered by `utf8_start` ascending, reversing visual slot assignment for RTL runs.
pub fn emitLigatureSubClusters(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(ir.ClusterRecord),
    grapheme_slices: []const unicode.GraphemeCluster,
    line_idx: u32,
    lig_x: f32,
    lig_adv: f32,
    ascent: f32,
    descent: f32,
    bidi_level: u8,
) !void {
    if (grapheme_slices.len == 0) return;
    const k_count = grapheme_slices.len;
    const sub_adv = lig_adv / @as(f32, @floatFromInt(k_count));
    const is_rtl = (bidi_level & 1) != 0;

    for (grapheme_slices, 0..) |gs, k| {
        const slot = if (is_rtl) k_count - 1 - k else k;
        const visual_x = lig_x + @as(f32, @floatFromInt(slot)) * sub_adv;
        try out.append(gpa, .{
            .utf8_start = gs.start,
            .utf8_end = gs.end,
            .line_idx = line_idx,
            .visual_x = visual_x,
            .advance = sub_adv,
            .ascent = ascent,
            .descent = descent,
            .bidi_level = bidi_level,
            .flags = .{
                .is_placeholder = gs.is_placeholder,
                .is_hard_break = gs.is_hard_break,
            },
        });
    }
}

fn findClusterForByte(gclusters: []const unicode.GraphemeCluster, hint: *usize, byte_off: u32) ?usize {
    if (gclusters.len == 0) return null;
    var idx = @min(hint.*, gclusters.len - 1);
    while (idx > 0 and gclusters[idx].start > byte_off) idx -= 1;
    while (idx + 1 < gclusters.len and gclusters[idx].end <= byte_off) idx += 1;
    hint.* = idx;
    if (byte_off >= gclusters[idx].start and byte_off < gclusters[idx].end) return idx;
    return null;
}

/// Convert one wrapped line's shaped atoms into strictly `utf8_start`-ordered `ClusterRecord`s.
pub fn appendLineClustersFromAtoms(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(ir.ClusterRecord),
    gclusters: []const unicode.GraphemeCluster,
    line_idx: u32,
    line_left: f32,
    visible_atoms: []const types.ShapedAtom,
    trailing_ws_atoms: []const types.ShapedAtom,
    hard_break_atom: ?types.ShapedAtom,
) !void {
    var pen_x = line_left;
    var gc_hint: usize = 0;

    var ai: usize = 0;
    while (ai < visible_atoms.len) {
        const first = visible_atoms[ai];
        const atom_x = pen_x;
        const first_gc = findClusterForByte(gclusters, &gc_hint, first.utf8_start);

        if (first_gc) |gc_start_idx| {
            // Check if a single shaped glyph covers multiple grapheme clusters (ligature).
            var gc_end_idx = gc_start_idx + 1;
            while (gc_end_idx < gclusters.len and gclusters[gc_end_idx].start < first.utf8_end) {
                gc_end_idx += 1;
            }
            if (gc_end_idx - gc_start_idx > 1) {
                pen_x += first.advance;
                ai += 1;
                try emitLigatureSubClusters(
                    gpa,
                    out,
                    gclusters[gc_start_idx..gc_end_idx],
                    line_idx,
                    atom_x,
                    first.advance,
                    first.ascent,
                    first.descent,
                    first.bidi_level,
                );
                continue;
            }

            // Group consecutive atoms belonging to the same grapheme cluster.
            const gc = gclusters[gc_start_idx];
            var total_adv = first.advance;
            var max_asc = first.ascent;
            var max_desc = first.descent;
            const bidi_level = first.bidi_level;
            pen_x += first.advance;
            ai += 1;

            while (ai < visible_atoms.len) {
                const nxt = visible_atoms[ai];
                if (nxt.utf8_start >= gc.end) break;
                total_adv += nxt.advance;
                max_asc = @max(max_asc, nxt.ascent);
                max_desc = @max(max_desc, nxt.descent);
                pen_x += nxt.advance;
                ai += 1;
            }

            try out.append(gpa, .{
                .utf8_start = gc.start,
                .utf8_end = gc.end,
                .line_idx = line_idx,
                .visual_x = atom_x,
                .advance = total_adv,
                .ascent = max_asc,
                .descent = max_desc,
                .bidi_level = bidi_level,
                .flags = .{ .is_placeholder = gc.is_placeholder },
            });
        } else {
            pen_x += first.advance;
            ai += 1;
            if (first.utf8_end > first.utf8_start) {
                try out.append(gpa, .{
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

    // Trailing soft-wrap whitespace belongs to the end of `line_idx` with 0 advance.
    var tw_i: usize = 0;
    while (tw_i < trailing_ws_atoms.len) {
        const tw = trailing_ws_atoms[tw_i];
        const gc_idx = findClusterForByte(gclusters, &gc_hint, tw.utf8_start);
        if (gc_idx) |gi| {
            const gc = gclusters[gi];
            while (tw_i < trailing_ws_atoms.len and trailing_ws_atoms[tw_i].utf8_start < gc.end) {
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

const HeadlessUnit = struct {
    start: u32,
    end: u32,
    advance: f32,
    ascent: f32,
    descent: f32,
    line_height: f32,
    text_align: ir.TextAlign,
    is_hard_break: bool,
    is_whitespace: bool,
    is_placeholder: bool,
    can_break_before: bool,
};

pub fn paragraphBuildHeadless(
    gpa: std.mem.Allocator,
    span_ops: []const ir.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !ir.Paragraph {
    const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);

    const gclusters = try unicode.computeClusters(gpa, full_text);
    defer gpa.free(gclusters);

    var style_stack: std.ArrayListUnmanaged(ir.TextStyle) = .empty;
    defer style_stack.deinit(gpa);

    var default_style: ir.TextStyle = .{};
    var has_first_style = false;
    var max_font_size: f32 = 14.0;

    var units: std.ArrayListUnmanaged(HeadlessUnit) = .empty;
    defer units.deinit(gpa);
    try units.ensureTotalCapacity(gpa, gclusters.len);

    var gc_cursor: usize = 0;
    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                max_font_size = @max(max_font_size, @max(1.0, st.size));
                if (!has_first_style and units.items.len == 0) {
                    default_style = st;
                    has_first_style = true;
                }
                try style_stack.append(gpa, st);
            },
            .pop => {
                if (style_stack.items.len > 0) _ = style_stack.pop();
            },
            .text => |sl| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else ir.TextStyle{};
                const end_b = @min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len);
                const safe_size = @max(1.0, st.size);
                const narrow = safe_size * 0.55;
                const asc = @ceil(safe_size * 0.82);
                const desc = @ceil(safe_size * 0.20);
                const lh = @ceil(@max(asc + desc, safe_size * @max(1.0, st.line_height_multiplier)));

                while (gc_cursor < gclusters.len and gclusters[gc_cursor].start < end_b) : (gc_cursor += 1) {
                    const gc = gclusters[gc_cursor];
                    const slice = full_text[gc.start..gc.end];
                    const first = unicode.decodeUtf8Next(slice, 0);
                    const adv: f32 = if (gc.is_hard_break)
                        0
                    else if (first.cp == '\t')
                        narrow * 4.0
                    else if (unicode.isWideCluster(slice))
                        narrow * 2.0
                    else
                        narrow;

                    try units.append(gpa, .{
                        .start = gc.start,
                        .end = gc.end,
                        .advance = adv,
                        .ascent = asc,
                        .descent = desc,
                        .line_height = lh,
                        .text_align = st.text_align,
                        .is_hard_break = gc.is_hard_break,
                        .is_whitespace = gc.is_whitespace,
                        .is_placeholder = gc.is_placeholder,
                        .can_break_before = gc.break_before == .allowed,
                    });
                }
            },
        }
    }

    // Include any trailing grapheme clusters not covered by `.text` ops (if `span_ops` was empty).
    if (gc_cursor < gclusters.len) {
        const safe_size = @max(1.0, default_style.size);
        const narrow = safe_size * 0.55;
        const asc = @ceil(safe_size * 0.82);
        const desc = @ceil(safe_size * 0.20);
        const lh = @ceil(@max(asc + desc, safe_size * @max(1.0, default_style.line_height_multiplier)));
        while (gc_cursor < gclusters.len) : (gc_cursor += 1) {
            const gc = gclusters[gc_cursor];
            const slice = full_text[gc.start..gc.end];
            const first = unicode.decodeUtf8Next(slice, 0);
            const adv: f32 = if (gc.is_hard_break)
                0
            else if (first.cp == '\t')
                narrow * 4.0
            else if (unicode.isWideCluster(slice))
                narrow * 2.0
            else
                narrow;
            try units.append(gpa, .{
                .start = gc.start,
                .end = gc.end,
                .advance = adv,
                .ascent = asc,
                .descent = desc,
                .line_height = lh,
                .text_align = default_style.text_align,
                .is_hard_break = gc.is_hard_break,
                .is_whitespace = gc.is_whitespace,
                .is_placeholder = gc.is_placeholder,
                .can_break_before = gc.break_before == .allowed,
            });
        }
    }

    const owned_text = try gpa.dupe(u8, full_text);
    errdefer gpa.free(owned_text);

    var lines_list: std.ArrayListUnmanaged(ir.LineMetric) = .empty;
    defer lines_list.deinit(gpa);
    var clusters_list: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
    defer clusters_list.deinit(gpa);

    const def_sz = @max(1.0, default_style.size);
    const def_asc = @ceil(def_sz * 0.82);
    const def_desc = @ceil(def_sz * 0.20);
    const def_lh = @ceil(@max(def_asc + def_desc, def_sz * @max(1.0, default_style.line_height_multiplier)));

    var max_intrinsic: f32 = 0;
    var min_intrinsic: f32 = 0;
    var para_intr_acc: f32 = 0;
    var word_acc: f32 = 0;
    for (units.items) |u| {
        if (u.is_hard_break) {
            max_intrinsic = @max(max_intrinsic, para_intr_acc);
            min_intrinsic = @max(min_intrinsic, word_acc);
            para_intr_acc = 0;
            word_acc = 0;
        } else {
            para_intr_acc += u.advance;
            if (u.can_break_before) {
                min_intrinsic = @max(min_intrinsic, word_acc);
                word_acc = 0;
            }
            if (!u.is_whitespace) word_acc += u.advance;
        }
    }
    max_intrinsic = @max(max_intrinsic, para_intr_acc);
    min_intrinsic = @max(min_intrinsic, word_acc);

    var y_cursor: f32 = 0;
    var longest_line: f32 = 0;
    var first_baseline: f32 = def_asc;

    var idx: usize = 0;
    while (idx < units.items.len) {
        if (units.items[idx].is_hard_break) {
            const u = units.items[idx];
            const cur_li: u32 = @intCast(lines_list.items.len);
            if (cur_li == 0) first_baseline = u.ascent;
            try clusters_list.append(gpa, .{
                .utf8_start = u.start,
                .utf8_end = u.end,
                .line_idx = cur_li,
                .visual_x = 0,
                .advance = 0,
                .ascent = u.ascent,
                .descent = u.descent,
                .flags = .{ .is_hard_break = true },
            });
            try lines_list.append(gpa, .{
                .start_byte = u.start,
                .end_byte = u.start,
                .left = 0,
                .width = 0,
                .height = u.line_height,
                .baseline = u.ascent,
                .ascent = u.ascent,
                .descent = u.descent,
                .is_hard_break = true,
            });
            y_cursor += u.line_height;
            idx += 1;
            if (idx == units.items.len) {
                try lines_list.append(gpa, .{
                    .start_byte = owned_text.len,
                    .end_byte = owned_text.len,
                    .left = 0,
                    .width = 0,
                    .height = u.line_height,
                    .baseline = u.ascent,
                    .ascent = u.ascent,
                    .descent = u.descent,
                    .is_hard_break = false,
                });
                y_cursor += u.line_height;
            }
            continue;
        }

        const line_u_start = idx;
        var line_u_end = idx;
        var accum_w: f32 = 0;
        var last_break_idx: ?usize = null;
        var last_break_w: f32 = 0;

        while (line_u_end < units.items.len and !units.items[line_u_end].is_hard_break) {
            const u = units.items[line_u_end];
            if (line_u_end > line_u_start and u.can_break_before) {
                last_break_idx = line_u_end;
                last_break_w = accum_w;
            }
            if (line_u_end > line_u_start and accum_w + u.advance > wrap_limit and !u.is_whitespace) {
                if (last_break_idx) |brk| {
                    line_u_end = brk;
                    accum_w = last_break_w;
                }
                break;
            }
            accum_w += u.advance;
            line_u_end += 1;
        }

        var visible_end = line_u_end;
        if (line_u_end < units.items.len and !units.items[line_u_end].is_hard_break) {
            while (visible_end > line_u_start and units.items[visible_end - 1].is_whitespace) {
                accum_w = @max(0.0, accum_w - units.items[visible_end - 1].advance);
                visible_end -= 1;
            }
        }

        var max_asc: f32 = 0;
        var max_desc: f32 = 0;
        var max_lh: f32 = 0;
        var line_align = default_style.text_align;
        for (units.items[line_u_start..line_u_end]) |u| {
            max_asc = @max(max_asc, u.ascent);
            max_desc = @max(max_desc, u.descent);
            max_lh = @max(max_lh, u.line_height);
            line_align = u.text_align;
        }
        if (max_lh <= 0) max_lh = def_lh;
        if (max_asc <= 0) max_asc = def_asc;
        const extra_lead = @max(0.0, max_lh - (max_asc + max_desc));
        const baseline_in_line = max_asc + extra_lead * 0.5;
        const line_idx: u32 = @intCast(lines_list.items.len);
        if (line_idx == 0) first_baseline = baseline_in_line;

        const container_w = if (std.math.isFinite(max_width) and max_width > 0) max_width else accum_w;
        const line_left: f32 = switch (line_align) {
            .left => 0,
            .center => @max(0.0, (container_w - accum_w) * 0.5),
            .right => @max(0.0, container_w - accum_w),
        };

        var pen_x = line_left;
        for (units.items[line_u_start..visible_end]) |u| {
            try clusters_list.append(gpa, .{
                .utf8_start = u.start,
                .utf8_end = u.end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = u.advance,
                .ascent = u.ascent,
                .descent = u.descent,
                .flags = .{ .is_placeholder = u.is_placeholder },
            });
            pen_x += u.advance;
        }
        for (units.items[visible_end..line_u_end]) |u| {
            try clusters_list.append(gpa, .{
                .utf8_start = u.start,
                .utf8_end = u.end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = 0,
                .ascent = u.ascent,
                .descent = u.descent,
                .flags = .{ .is_trailing_ws = true },
            });
        }

        const ended_by_hard_break = line_u_end < units.items.len and units.items[line_u_end].is_hard_break;
        if (ended_by_hard_break) {
            const hb = units.items[line_u_end];
            try clusters_list.append(gpa, .{
                .utf8_start = hb.start,
                .utf8_end = hb.end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = 0,
                .ascent = hb.ascent,
                .descent = hb.descent,
                .flags = .{ .is_hard_break = true },
            });
        }

        const byte_start: usize = units.items[line_u_start].start;
        const byte_end: usize = if (ended_by_hard_break)
            units.items[line_u_end].start
        else if (line_u_end > line_u_start)
            units.items[line_u_end - 1].end
        else
            byte_start;

        longest_line = @max(longest_line, accum_w);
        try lines_list.append(gpa, .{
            .start_byte = byte_start,
            .end_byte = byte_end,
            .left = line_left,
            .width = accum_w,
            .height = max_lh,
            .baseline = baseline_in_line,
            .ascent = max_asc,
            .descent = max_desc,
            .is_hard_break = ended_by_hard_break,
        });
        y_cursor += max_lh;

        idx = line_u_end;
        if (ended_by_hard_break) {
            idx += 1;
            if (idx == units.items.len) {
                try lines_list.append(gpa, .{
                    .start_byte = owned_text.len,
                    .end_byte = owned_text.len,
                    .left = 0,
                    .width = 0,
                    .height = max_lh,
                    .baseline = baseline_in_line,
                    .ascent = max_asc,
                    .descent = max_desc,
                    .is_hard_break = false,
                });
                y_cursor += max_lh;
            }
        }
    }

    if (lines_list.items.len == 0) {
        try lines_list.append(gpa, .{
            .start_byte = 0,
            .end_byte = 0,
            .left = 0,
            .width = 0,
            .height = def_lh,
            .baseline = def_asc,
            .ascent = def_asc,
            .descent = def_desc,
            .is_hard_break = false,
        });
        y_cursor = def_lh;
    }

    const owned_lines = try lines_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lines);
    const owned_clusters = try clusters_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_clusters);

    const inner = try gpa.create(ir.Paragraph.Inner);
    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = owned_lines,
        .clusters = owned_clusters,
        .avg_advance = max_font_size * 0.55,
        .metrics = .{
            .width = if (std.math.isFinite(max_width) and max_width > 0) max_width else max_intrinsic,
            .min_intrinsic_width = min_intrinsic,
            .max_intrinsic_width = max_intrinsic,
            .height = y_cursor,
            .alphabetic_baseline = first_baseline,
            .longest_line_width = longest_line,
            .line_count = @intCast(owned_lines.len),
        },
    };
    return .{ .inner = inner };
}

test "emitLigatureSubClusters LTR & RTL sub-cluster ordering and hitTestPoint / caretMetricsForPosition" {
    const gpa = std.testing.allocator;

    // 1. LTR ligature "ffi" (x=10, advance=30 -> 3 sub-clusters of width 10 at x=10, 20, 30)
    {
        const text = "ffi";
        const gcs = try unicode.computeClusters(gpa, text);
        defer gpa.free(gcs);
        try std.testing.expectEqual(@as(usize, 3), gcs.len);

        var clusters: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
        defer clusters.deinit(gpa);
        try emitLigatureSubClusters(gpa, &clusters, gcs, 0, 10.0, 30.0, 12.0, 3.0, 0);
        try std.testing.expectEqual(@as(usize, 3), clusters.items.len);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), clusters.items[0].visual_x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), clusters.items[1].visual_x, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 30.0), clusters.items[2].visual_x, 1e-4);
    }

    // 2. RTL ligature Lam-Alef "لا" (x=20, advance=20, bidi_level=1 -> k=0 at x=30, k=1 at x=20)
    {
        const text = "\u{0644}\u{0627}";
        const gcs = try unicode.computeClusters(gpa, text);
        defer gpa.free(gcs);
        try std.testing.expectEqual(@as(usize, 2), gcs.len);

        var clusters: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
        defer clusters.deinit(gpa);
        try emitLigatureSubClusters(gpa, &clusters, gcs, 0, 20.0, 20.0, 12.0, 3.0, 1);
        try std.testing.expectEqual(@as(usize, 2), clusters.items.len);
        // Logical k=0 ('ل', bytes 0..2) occupies the right slot [30, 40)
        try std.testing.expectApproxEqAbs(@as(f32, 30.0), clusters.items[0].visual_x, 1e-4);
        // Logical k=1 ('ا', bytes 2..4) occupies the left slot [20, 30)
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), clusters.items[1].visual_x, 1e-4);

        const owned_text = try gpa.dupe(u8, text);
        errdefer gpa.free(owned_text);
        const owned_lines = try gpa.dupe(ir.LineMetric, &.{.{
            .start_byte = 0,
            .end_byte = text.len,
            .left = 20.0,
            .width = 20.0,
            .height = 18.0,
            .baseline = 12.0,
            .ascent = 12.0,
            .descent = 3.0,
        }});
        errdefer gpa.free(owned_lines);
        const owned_clusters = try clusters.toOwnedSlice(gpa);
        errdefer gpa.free(owned_clusters);

        const inner = try gpa.create(ir.Paragraph.Inner);
        inner.* = .{
            .gpa = gpa,
            .text = owned_text,
            .lines = owned_lines,
            .clusters = owned_clusters,
            .base_direction = .rtl,
            .avg_advance = 10.0,
            .metrics = .{
                .width = 60.0,
                .max_intrinsic_width = 20.0,
                .height = 18.0,
                .alphabetic_baseline = 12.0,
                .longest_line_width = 20.0,
                .line_count = 1,
            },
        };
        var para = ir.Paragraph{ .inner = inner };
        defer para.release();

        // Hit-testing right half of right slot (x=37) -> logical start of 'ل' (byte 0, downstream)
        const hit_r = para.hitTestPoint(.{ .x = 37.0, .y = 9.0 });
        try std.testing.expectEqual(@as(usize, 0), hit_r.byte_offset);
        try std.testing.expectEqual(ir.CaretAffinity.downstream, hit_r.affinity);
        try std.testing.expectApproxEqAbs(@as(f32, 40.0), para.caretMetricsForPosition(hit_r).x, 1e-4);

        // Hit-testing left half of right slot (x=32) -> end of 'ل' / byte 2, upstream -> caret at x=30
        const hit_m = para.hitTestPoint(.{ .x = 32.0, .y = 9.0 });
        try std.testing.expectEqual(@as(usize, 2), hit_m.byte_offset);
        try std.testing.expectEqual(ir.CaretAffinity.upstream, hit_m.affinity);
        try std.testing.expectApproxEqAbs(@as(f32, 30.0), para.caretMetricsForPosition(hit_m).x, 1e-4);
    }
}

test "paragraphBuildHeadless: ZWJ emoji, Devanagari conjunct, CRLF, CJK Kinsoku, and FailingAllocator OOM sweep" {
    const gpa = std.testing.allocator;
    const text = "👍🏽 \u{0915}\u{094D}\u{0937}\r\n「你好。」";
    const ops = [_]ir.SpanOp{
        .{ .push = .{ .size = 16.0 } },
        .{ .text = .{ .start = 0, .len = @intCast(text.len) } },
        .pop,
    };

    var para = try paragraphBuildHeadless(gpa, &ops, text, 70.0);
    defer para.release();

    const inner = para.inner.?;
    try std.testing.expect(inner.lines.len >= 2);
    try std.testing.expect(inner.clusters.len >= 6);
    try std.testing.expectEqualStrings("👍🏽", text[inner.clusters[0].utf8_start..inner.clusters[0].utf8_end]);
    try std.testing.expectEqual(@as(usize, 0), para.prevGraphemeBoundary(inner.clusters[0].utf8_end));
    try std.testing.expectEqual(@as(usize, inner.clusters[0].utf8_end), para.nextGraphemeBoundary(0));

    var fail_idx: usize = 0;
    while (fail_idx < 128) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (paragraphBuildHeadless(failing.allocator(), &ops, text, 70.0)) |p_val| {
            var p = p_val;
            p.release();
            break;
        } else |_| {}
    }
}

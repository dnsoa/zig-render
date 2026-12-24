//! Unified paragraph layout helpers, ligature cluster splitting, decoration coalescing,
//! placeholder placement, and fontless headless builder.

const std = @import("std");
const geom = @import("../core/geom.zig");
const ir = @import("../core/ir.zig");
const types = @import("types.zig");
const unicode = @import("unicode.zig");

pub fn isCursiveScript(cp: u21) bool {
    return (cp >= 0x0600 and cp <= 0x06FF) or // Arabic
        (cp >= 0x0700 and cp <= 0x074F) or // Syriac
        (cp >= 0x0750 and cp <= 0x077F) or // Arabic Supplement
        (cp >= 0x07C0 and cp <= 0x07FF) or // N'Ko
        (cp >= 0x0840 and cp <= 0x085F) or // Mandaic
        (cp >= 0x0860 and cp <= 0x086F) or // Syriac Supplement
        (cp >= 0x0870 and cp <= 0x08FF) or // Arabic Extended-A/B
        (cp >= 0x1800 and cp <= 0x18AF) or // Mongolian
        (cp >= 0xA840 and cp <= 0xA87F) or // Phags-pa
        (cp >= 0xFB50 and cp <= 0xFDFF) or // Arabic Presentation Forms-A
        (cp >= 0xFE70 and cp <= 0xFEFF) or // Arabic Presentation Forms-B
        (cp >= 0x10AC0 and cp <= 0x10AFF) or // Manichaean
        (cp >= 0x10B80 and cp <= 0x10BAF) or // Psalter Pahlavi
        (cp >= 0x10D00 and cp <= 0x10D3F) or // Hanifi Rohingya
        (cp >= 0x10F00 and cp <= 0x10FAF) or // Sogdian / Old Uyghur / Chorasmian
        (cp >= 0x11660 and cp <= 0x1167F) or // Mongolian Supplement
        (cp >= 0x1E900 and cp <= 0x1E95F); // Adlam
}

pub fn placeholderLineMetrics(spec: ir.InlinePlaceholder) struct {
    ascent: f32,
    descent: f32,
    line_height: f32,
} {
    const h = @max(0.0, spec.height);
    return switch (spec.alignment) {
        .above_baseline => .{ .ascent = h, .descent = 0, .line_height = h },
        .below_baseline => .{ .ascent = 0, .descent = h, .line_height = h },
        .top, .middle, .bottom => .{ .ascent = 0, .descent = 0, .line_height = h },
        .baseline => blk: {
            const eff_base = if (spec.baseline_offset > 0)
                spec.baseline_offset
            else if (spec.baseline_offset < 0)
                @max(0.0, h + spec.baseline_offset)
            else
                h;
            const asc = @max(0.0, eff_base);
            const desc = @max(0.0, h - eff_base);
            break :blk .{ .ascent = asc, .descent = desc, .line_height = @max(h, asc + desc) };
        },
    };
}

pub fn computePlaceholderVertical(
    spec: ir.InlinePlaceholder,
    line_top: f32,
    line_height: f32,
    baseline_in_line: f32,
) f32 {
    const h = @max(0.0, spec.height);
    return switch (spec.alignment) {
        .above_baseline => line_top + baseline_in_line - h,
        .below_baseline => line_top + baseline_in_line,
        .top => line_top,
        .middle => line_top + (line_height - h) * 0.5,
        .bottom => line_top + line_height - h,
        .baseline => blk: {
            const eff_base = if (spec.baseline_offset > 0)
                spec.baseline_offset
            else if (spec.baseline_offset < 0)
                @max(0.0, h + spec.baseline_offset)
            else
                h;
            break :blk line_top + baseline_in_line - eff_base;
        },
    };
}

pub fn resolveLineLeft(
    eff_align: ir.TextAlign,
    base_dir: ir.TextDirection,
    container_w: f32,
    line_w: f32,
    justified: bool,
) f32 {
    if (justified) return 0;
    const rem = @max(0.0, container_w - line_w);
    return switch (eff_align) {
        .left, .justify => 0,
        .center => rem * 0.5,
        .right => rem,
        .start => if (base_dir == .rtl) rem else 0,
        .end => if (base_dir == .rtl) 0 else rem,
    };
}

fn colorApproxEql(a: geom.Color, b: geom.Color) bool {
    return @abs(a.r - b.r) < 1e-4 and
        @abs(a.g - b.g) < 1e-4 and
        @abs(a.b - b.b) < 1e-4 and
        @abs(a.a - b.a) < 1e-4;
}

/// Coalesce adjacent same-style decoration runs per visual line using font metrics first.
pub fn coalesceLineDecorations(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(types.DecorationRun),
    line_idx: u32,
    line_left: f32,
    line_baseline_y: f32,
    line_ascent: f32,
    visible_atoms: []const types.ShapedAtom,
    ellipsis_atoms: []const types.ShapedAtom,
) !void {
    const ActiveRun = struct {
        run: types.DecorationRun,
        max_font_size: f32,
    };
    const kinds = [_]types.DecorationKind{ .underline, .overline, .line_through };
    const slices = [_][]const types.ShapedAtom{ visible_atoms, ellipsis_atoms };

    for (kinds) |kind| {
        var cur_opt: ?ActiveRun = null;
        var pen_x = line_left;

        for (slices) |atom_slice| {
            for (atom_slice) |at| {
                const active = switch (kind) {
                    .underline => at.decoration.underline,
                    .overline => at.decoration.overline,
                    .line_through => at.decoration.line_through,
                };
                if (at.is_placeholder or !active or at.decoration_thickness_mult <= 0) {
                    if (cur_opt) |cur| {
                        try out.append(gpa, cur.run);
                        cur_opt = null;
                    }
                    pen_x += at.advance;
                    continue;
                }
                if (at.advance <= 0) {
                    pen_x += at.advance;
                    continue;
                }

                const atom_x0 = pen_x;
                const atom_x1 = pen_x + at.advance;
                pen_x = atom_x1;

                const base_thick: f32 = switch (kind) {
                    .underline, .overline => if (at.underline_thickness > 0) at.underline_thickness else @max(1.0, at.font_size / 14.0),
                    .line_through => if (at.strikeout_thickness > 0) at.strikeout_thickness else @max(1.0, at.font_size / 14.0),
                };
                const thick = @max(0.5, base_thick * at.decoration_thickness_mult);
                const y: f32 = switch (kind) {
                    .underline => line_baseline_y + (if (at.underline_offset > 0) at.underline_offset else @max(1.5, at.font_size * 0.14)),
                    .overline => line_baseline_y - line_ascent + thick * 0.5,
                    .line_through => line_baseline_y - (if (at.strikeout_offset > 0) at.strikeout_offset else @max(1.0, at.ascent * 0.38)),
                };

                if (cur_opt) |*cur| {
                    if (atom_x0 <= cur.run.x1 + 0.5 and
                        cur.run.style == at.decoration_style and
                        colorApproxEql(cur.run.color, at.decoration_color))
                    {
                        cur.run.x1 = @max(cur.run.x1, atom_x1);
                        cur.run.utf8_start = @min(cur.run.utf8_start, at.utf8_start);
                        cur.run.utf8_end = @max(cur.run.utf8_end, at.utf8_end);
                        if (at.font_size > cur.max_font_size) {
                            cur.max_font_size = at.font_size;
                            cur.run.y = y;
                            cur.run.thickness = thick;
                        } else if (at.font_size == cur.max_font_size) {
                            cur.run.thickness = @max(cur.run.thickness, thick);
                        }
                        continue;
                    }
                    try out.append(gpa, cur.run);
                    cur_opt = null;
                }

                cur_opt = .{
                    .run = .{
                        .kind = kind,
                        .style = at.decoration_style,
                        .color = at.decoration_color,
                        .x0 = atom_x0,
                        .x1 = atom_x1,
                        .y = y,
                        .thickness = thick,
                        .line_idx = line_idx,
                        .utf8_start = at.utf8_start,
                        .utf8_end = at.utf8_end,
                    },
                    .max_font_size = at.font_size,
                };
            }
        }
        if (cur_opt) |cur| {
            try out.append(gpa, cur.run);
        }
    }
}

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
    var gc_hint: usize = 0;
    return appendLineClustersFromAtomsWithHint(gpa, out, gclusters, line_idx, line_left, visible_atoms, trailing_ws_atoms, hard_break_atom, &gc_hint);
}

/// Convert one wrapped line's shaped atoms into strictly `utf8_start`-ordered `ClusterRecord`s,
/// reusing a caller-owned monotonic grapheme cursor across consecutive wrapped lines.
pub fn appendLineClustersFromAtomsWithHint(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(ir.ClusterRecord),
    gclusters: []const unicode.GraphemeCluster,
    line_idx: u32,
    line_left: f32,
    visible_atoms: []const types.ShapedAtom,
    trailing_ws_atoms: []const types.ShapedAtom,
    hard_break_atom: ?types.ShapedAtom,
    gc_hint: *usize,
) !void {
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
        const first_gc = findClusterForByte(gclusters, gc_hint, first.utf8_start);

        if (first_gc) |gc_start_idx| {
            // Check if a single shaped glyph covers multiple grapheme clusters (ligature).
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
                try emitLigatureSubClusters(
                    gpa,
                    out,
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
                if (nxt.is_ellipsis or nxt.utf8_start >= gc.end) break;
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
                .placeholder_idx = if (gc.is_placeholder) first.placeholder_idx else 0,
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
        const gc_idx = findClusterForByte(gclusters, gc_hint, tw.utf8_start);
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
    applied_letter_spacing: f32 = 0,
    ascent: f32,
    descent: f32,
    line_height: f32,
    text_align: ir.TextAlign,
    is_hard_break: bool,
    is_whitespace: bool,
    is_word_space: bool = false,
    is_cjk_wide: bool = false,
    is_placeholder: bool,
    placeholder_spec: ir.InlinePlaceholder = .{ .width = 0, .height = 0 },
    can_break_before: bool,
};

pub fn paragraphBuildHeadless(
    gpa: std.mem.Allocator,
    para_style: ir.ParagraphStyle,
    span_ops: []const ir.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !ir.Paragraph {
    const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);
    const resolved_base_dir = ir.resolveBaseDirection(para_style.base_direction, full_text);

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
    var text_cursor: usize = 0;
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
            .placeholder => |spec| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else default_style;
                const ph_end = @min(text_cursor + 3, full_text.len);
                while (gc_cursor < gclusters.len and gclusters[gc_cursor].start < ph_end) : (gc_cursor += 1) {
                    const gc = gclusters[gc_cursor];
                    const pm = placeholderLineMetrics(spec);
                    try units.append(gpa, .{
                        .start = gc.start,
                        .end = gc.end,
                        .advance = @max(0.0, spec.width),
                        .ascent = pm.ascent,
                        .descent = pm.descent,
                        .line_height = pm.line_height,
                        .text_align = st.text_align,
                        .is_hard_break = false,
                        .is_whitespace = false,
                        .is_placeholder = true,
                        .placeholder_spec = spec,
                        .can_break_before = units.items.len > 0 and !units.items[units.items.len - 1].is_hard_break,
                    });
                }
                text_cursor = ph_end;
            },
            .text => |sl| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else default_style;
                const end_b = @min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len);
                text_cursor = @max(text_cursor, end_b);
                const safe_size = @max(1.0, st.size);
                const narrow = safe_size * 0.55;
                const asc = @ceil(safe_size * 0.82);
                const desc = @ceil(safe_size * 0.20);
                const lh = @ceil(@max(asc + desc, safe_size * @max(1.0, st.line_height_multiplier)));

                while (gc_cursor < gclusters.len and gclusters[gc_cursor].start < end_b) : (gc_cursor += 1) {
                    const gc = gclusters[gc_cursor];
                    const slice = full_text[gc.start..gc.end];
                    const first = unicode.decodeUtf8Next(slice, 0);
                    const is_word_sp = (first.cp == ' ' or first.cp == 0x00A0);
                    const is_wide = unicode.isWideCluster(slice);
                    var adv: f32 = if (gc.is_hard_break)
                        0
                    else if (first.cp == '\t')
                        narrow * 4.0
                    else if (is_wide)
                        narrow * 2.0
                    else
                        narrow;

                    if (!gc.is_hard_break and is_word_sp) {
                        adv = @max(0.0, adv + st.word_spacing);
                    }
                    var applied_ls: f32 = 0;
                    if (!gc.is_hard_break and !gc.is_placeholder and !isCursiveScript(first.cp) and @abs(st.letter_spacing) > 1e-3) {
                        const next_adv = @max(0.0, adv + st.letter_spacing);
                        applied_ls = next_adv - adv;
                        adv = next_adv;
                    }

                    try units.append(gpa, .{
                        .start = gc.start,
                        .end = gc.end,
                        .advance = adv,
                        .applied_letter_spacing = applied_ls,
                        .ascent = asc,
                        .descent = desc,
                        .line_height = lh,
                        .text_align = st.text_align,
                        .is_hard_break = gc.is_hard_break,
                        .is_whitespace = gc.is_whitespace,
                        .is_word_space = is_word_sp,
                        .is_cjk_wide = is_wide or unicode.isCjkIdeographOrBreakable(first.cp),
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
            const is_wide = unicode.isWideCluster(slice);
            const adv: f32 = if (gc.is_hard_break)
                0
            else if (first.cp == '\t')
                narrow * 4.0
            else if (is_wide)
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
                .is_word_space = (first.cp == ' ' or first.cp == 0x00A0),
                .is_cjk_wide = is_wide or unicode.isCjkIdeographOrBreakable(first.cp),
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
    var ph_list: std.ArrayListUnmanaged(ir.PlaceholderBox) = .empty;
    defer ph_list.deinit(gpa);

    const def_sz = @max(1.0, default_style.size);
    const def_asc = @ceil(def_sz * 0.82);
    const def_desc = @ceil(def_sz * 0.20);
    const def_lh = @ceil(@max(def_asc + def_desc, def_sz * @max(1.0, default_style.line_height_multiplier)));

    var max_intrinsic: f32 = 0;
    var min_intrinsic: f32 = 0;
    var para_intr_acc: f32 = 0;
    var word_acc: f32 = 0;
    var last_vis_ls: f32 = 0;
    for (units.items) |u| {
        if (u.is_hard_break) {
            max_intrinsic = @max(max_intrinsic, @max(0.0, para_intr_acc - last_vis_ls));
            min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));
            para_intr_acc = 0;
            word_acc = 0;
            last_vis_ls = 0;
        } else {
            para_intr_acc += u.advance;
            if (u.can_break_before) {
                min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));
                word_acc = 0;
            }
            if (!u.is_whitespace) {
                word_acc += u.advance;
                last_vis_ls = u.applied_letter_spacing;
            } else {
                last_vis_ls = 0;
            }
        }
    }
    max_intrinsic = @max(max_intrinsic, @max(0.0, para_intr_acc - last_vis_ls));
    min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));

    var ellipsis_w: f32 = 0;
    if (para_style.max_lines != null and para_style.ellipsis.len > 0) {
        const ell_narrow = def_sz * 0.55;
        var ei: usize = 0;
        while (ei < para_style.ellipsis.len) {
            const d = unicode.decodeUtf8Next(para_style.ellipsis, ei);
            ellipsis_w += if (unicode.isCjkIdeographOrBreakable(d.cp)) ell_narrow * 2.0 else ell_narrow;
            ei = d.next;
        }
    }

    var y_cursor: f32 = 0;
    var longest_line: f32 = 0;
    var first_baseline: f32 = def_asc;
    var did_exceed_max_lines = false;

    var idx: usize = 0;
    while (idx < units.items.len) {
        const cur_li: u32 = @intCast(lines_list.items.len);
        const on_last_allowed_line = if (para_style.max_lines) |ml| (ml > 0 and cur_li + 1 == ml) else false;

        if (units.items[idx].is_hard_break) {
            const u = units.items[idx];
            if (cur_li == 0) first_baseline = u.ascent;
            const truncated_empty = on_last_allowed_line and (idx + 1 < units.items.len);
            if (truncated_empty) did_exceed_max_lines = true;
            const draw_ell_w: f32 = if (truncated_empty) @min(ellipsis_w, wrap_limit) else 0;
            try clusters_list.append(gpa, .{
                .utf8_start = u.start,
                .utf8_end = u.end,
                .line_idx = cur_li,
                .visual_x = draw_ell_w,
                .advance = 0,
                .ascent = u.ascent,
                .descent = u.descent,
                .flags = .{ .is_hard_break = true },
            });
            try lines_list.append(gpa, .{
                .start_byte = u.start,
                .end_byte = u.start,
                .left = 0,
                .width = draw_ell_w,
                .height = u.line_height,
                .baseline = u.ascent,
                .ascent = u.ascent,
                .descent = u.descent,
                .is_hard_break = true,
            });
            longest_line = @max(longest_line, draw_ell_w);
            y_cursor += u.line_height;
            idx += 1;
            if (truncated_empty) break;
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
            const fit_adv = u.advance - u.applied_letter_spacing;
            if (line_u_end > line_u_start and accum_w + fit_adv > wrap_limit and !u.is_whitespace) {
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

        const ended_by_hard_break = line_u_end < units.items.len and units.items[line_u_end].is_hard_break;
        const has_more_after = if (ended_by_hard_break)
            (line_u_end + 1 < units.items.len)
        else
            (line_u_end < units.items.len);

        var line_truncated = false;
        var line_ell_w: f32 = 0;
        if (on_last_allowed_line and has_more_after) {
            did_exceed_max_lines = true;
            line_truncated = true;
            line_ell_w = ellipsis_w;
            while (visible_end > line_u_start) {
                const tail_ls = units.items[visible_end - 1].applied_letter_spacing;
                if (@max(0.0, accum_w - tail_ls) + line_ell_w <= wrap_limit) break;
                visible_end -= 1;
                accum_w = @max(0.0, accum_w - units.items[visible_end].advance);
            }
            while (visible_end > line_u_start and units.items[visible_end - 1].is_whitespace) {
                visible_end -= 1;
                accum_w = @max(0.0, accum_w - units.items[visible_end].advance);
            }
        }

        if (visible_end > line_u_start) {
            const last_u = &units.items[visible_end - 1];
            if (last_u.applied_letter_spacing != 0) {
                const old_adv = last_u.advance;
                last_u.advance = @max(0.0, old_adv - last_u.applied_letter_spacing);
                accum_w = @max(0.0, accum_w - (old_adv - last_u.advance));
                last_u.applied_letter_spacing = 0;
            }
        }
        accum_w += line_ell_w;

        var max_asc: f32 = 0;
        var max_desc: f32 = 0;
        var max_lh: f32 = 0;
        var line_style_align = default_style.text_align;
        for (units.items[line_u_start..line_u_end]) |u| {
            max_asc = @max(max_asc, u.ascent);
            max_desc = @max(max_desc, u.descent);
            max_lh = @max(max_lh, u.line_height);
            line_style_align = u.text_align;
        }
        if (max_lh <= 0) max_lh = def_lh;
        if (max_asc <= 0) max_asc = def_asc;
        const extra_lead = @max(0.0, max_lh - (max_asc + max_desc));
        const baseline_in_line = max_asc + extra_lead * 0.5;
        const line_idx: u32 = @intCast(lines_list.items.len);
        if (line_idx == 0) first_baseline = baseline_in_line;

        const eff_align = para_style.text_align orelse line_style_align;
        const is_final_line = !has_more_after;
        const can_justify = eff_align == .justify and
            !ended_by_hard_break and
            !is_final_line and
            !line_truncated and
            std.math.isFinite(max_width) and
            max_width > 0 and
            accum_w < max_width;

        var justified = false;
        if (can_justify and visible_end > line_u_start + 1) {
            const slack = max_width - accum_w;
            var space_count: usize = 0;
            for (units.items[line_u_start + 1 .. visible_end]) |u| {
                if (u.is_word_space) space_count += 1;
            }
            if (space_count > 0) {
                const per = slack / @as(f32, @floatFromInt(space_count));
                for (units.items[line_u_start + 1 .. visible_end]) |*u| {
                    if (u.is_word_space) u.advance += per;
                }
                accum_w = max_width;
                justified = true;
            } else {
                var cjk_gaps: usize = 0;
                var ui_idx: usize = line_u_start + 1;
                while (ui_idx < visible_end) : (ui_idx += 1) {
                    const prev_u = units.items[ui_idx - 1];
                    const cur_u = units.items[ui_idx];
                    if (cur_u.can_break_before and (prev_u.is_cjk_wide or cur_u.is_cjk_wide)) {
                        cjk_gaps += 1;
                    }
                }
                if (cjk_gaps > 0) {
                    const per = slack / @as(f32, @floatFromInt(cjk_gaps));
                    ui_idx = line_u_start + 1;
                    while (ui_idx < visible_end) : (ui_idx += 1) {
                        const cur_u = units.items[ui_idx];
                        if (cur_u.can_break_before and (units.items[ui_idx - 1].is_cjk_wide or cur_u.is_cjk_wide)) {
                            units.items[ui_idx - 1].advance += per;
                        }
                    }
                    accum_w = max_width;
                    justified = true;
                }
            }
        }

        const container_w = if (std.math.isFinite(max_width) and max_width > 0) max_width else accum_w;
        const line_left = resolveLineLeft(eff_align, resolved_base_dir, container_w, accum_w, justified);

        var pen_x = line_left;
        for (units.items[line_u_start..visible_end]) |u| {
            var ph_idx_u16: u16 = 0;
            if (u.is_placeholder) {
                ph_idx_u16 = @intCast(ph_list.items.len);
                const ph_y = computePlaceholderVertical(u.placeholder_spec, y_cursor, max_lh, baseline_in_line);
                try ph_list.append(gpa, .{
                    .id = u.placeholder_spec.id,
                    .byte_offset = u.start,
                    .line_idx = line_idx,
                    .rect = .{
                        .x = pen_x,
                        .y = ph_y,
                        .w = @max(0.0, u.placeholder_spec.width),
                        .h = @max(0.0, u.placeholder_spec.height),
                    },
                    .baseline_y = y_cursor + baseline_in_line,
                });
            }
            try clusters_list.append(gpa, .{
                .utf8_start = u.start,
                .utf8_end = u.end,
                .line_idx = line_idx,
                .visual_x = pen_x,
                .advance = u.advance,
                .ascent = u.ascent,
                .descent = u.descent,
                .flags = .{ .is_placeholder = u.is_placeholder },
                .placeholder_idx = ph_idx_u16,
            });
            pen_x += u.advance;
        }
        if (!line_truncated) {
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
        }

        const byte_start: usize = units.items[line_u_start].start;
        const byte_end: usize = if (line_truncated)
            (if (visible_end > line_u_start) units.items[visible_end - 1].end else byte_start)
        else if (ended_by_hard_break)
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
            .is_hard_break = ended_by_hard_break and !line_truncated,
        });
        y_cursor += max_lh;

        if (line_truncated) break;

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
    const owned_phs = try ph_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_phs);

    const inner = try gpa.create(ir.Paragraph.Inner);
    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = owned_lines,
        .clusters = owned_clusters,
        .placeholders = owned_phs,
        .base_direction = resolved_base_dir,
        .avg_advance = max_font_size * 0.55,
        .metrics = .{
            .width = if (std.math.isFinite(max_width) and max_width > 0) max_width else max_intrinsic,
            .min_intrinsic_width = min_intrinsic,
            .max_intrinsic_width = max_intrinsic,
            .height = y_cursor,
            .alphabetic_baseline = first_baseline,
            .longest_line_width = longest_line,
            .line_count = @intCast(owned_lines.len),
            .did_exceed_max_lines = did_exceed_max_lines,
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

    var para = try paragraphBuildHeadless(gpa, .{}, &ops, text, 70.0);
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
        if (paragraphBuildHeadless(failing.allocator(), .{}, &ops, text, 70.0)) |p_val| {
            var p = p_val;
            p.release();
            break;
        } else |_| {}
    }
}

test "appendLineClustersFromAtoms: multi-glyph conjunct spanning multiple grapheme clusters" {
    const gpa = std.testing.allocator;
    const text = "नम";
    const gcs = try unicode.computeClusters(gpa, text);
    defer gpa.free(gcs);
    try std.testing.expectEqual(@as(usize, 2), gcs.len);

    const atoms = [_]types.ShapedAtom{
        .{
            .source = .{ .fallback_cp = 0x0938 },
            .glyph_id = 101,
            .is_color = false,
            .utf8_start = 0,
            .utf8_end = @intCast(text.len),
            .advance = 12.0,
            .y_offset = 0,
            .ascent = 11.0,
            .descent = 3.0,
            .line_height = 16.0,
            .font_size = 16.0,
            .color = geom.Color.rgba(1, 1, 1, 1),
            .text_align = .left,
            .is_newline = false,
            .is_space = false,
            .can_break_before = false,
        },
        .{
            .source = .{ .fallback_cp = 0x0947 },
            .glyph_id = 102,
            .is_color = false,
            .utf8_start = 0,
            .utf8_end = @intCast(text.len),
            .advance = 6.0,
            .y_offset = 0,
            .ascent = 12.0,
            .descent = 4.0,
            .line_height = 16.0,
            .font_size = 16.0,
            .color = geom.Color.rgba(1, 1, 1, 1),
            .text_align = .left,
            .is_newline = false,
            .is_space = false,
            .can_break_before = false,
        },
    };

    var out: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
    defer out.deinit(gpa);
    try appendLineClustersFromAtoms(gpa, &out, gcs, 0, 5.0, &atoms, &.{}, null);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(gcs[0].start, out.items[0].utf8_start);
    try std.testing.expectEqual(gcs[0].end, out.items[0].utf8_end);
    try std.testing.expectEqual(gcs[1].start, out.items[1].utf8_start);
    try std.testing.expectEqual(gcs[1].end, out.items[1].utf8_end);
    try std.testing.expectApproxEqAbs(@as(f32, 18.0), out.items[0].advance + out.items[1].advance, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out.items[0].visual_x, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), out.items[1].visual_x, 1e-4);
}

test "InlinePlaceholder: negative baseline_offset shifts upward from bottom edge (h + offset)" {
    const spec = ir.InlinePlaceholder{
        .id = 1,
        .width = 16.0,
        .height = 20.0,
        .alignment = .baseline,
        .baseline_offset = -4.0,
    };
    const m = placeholderLineMetrics(spec);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), m.ascent, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), m.descent, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), m.line_height, 1e-4);

    const ph_y = computePlaceholderVertical(spec, 10.0, 24.0, 18.0);
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), ph_y, 1e-4);
}

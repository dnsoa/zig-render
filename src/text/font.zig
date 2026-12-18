//! Native typography facade: `TypoContext`, `NativeParagraph`, multi-platform
//! shaping (CoreText / DirectWrite / pure-Zig TrueType), and `ir.CanvasHooks` bridge.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const ir = @import("../core/ir.zig");

pub const types = @import("types.zig");
pub const ttf = @import("ttf.zig");
pub const dwrite = @import("dwrite.zig");
pub const glyph_atlas = @import("atlas.zig");
pub const unicode = @import("unicode.zig");
pub const layout = @import("layout.zig");

pub const is_apple_ct = types.is_apple_ct;
pub const is_win_dwrite = types.is_win_dwrite;
const win_cc = types.win_cc;
const use_linux_android_sys_fonts = !is_apple_ct and builtin.target.os.tag == .linux;
const use_win_sys_ttf_fallback = ttf.use_win_sys_ttf_fallback;

pub const ZrCtShapedGlyph = types.ZrCtShapedGlyph;
pub const ZrCtGlyphBitmapInfo = types.ZrCtGlyphBitmapInfo;
pub const GlyphSource = types.GlyphSource;
pub const PositionedGlyph = types.PositionedGlyph;
pub const ShapedAtom = types.ShapedAtom;

pub const TtfFont = ttf.TtfFont;
pub const SharedFontBlob = ttf.SharedFontBlob;
pub const loadPosixTtfBlob = ttf.loadPosixTtfBlob;
pub const buildMinimalTestTtf = ttf.buildMinimalTestTtf;
pub const win_dwrite = dwrite.win_dwrite;

pub const ATLAS_WIDTH = glyph_atlas.ATLAS_WIDTH;
pub const INITIAL_ATLAS_HEIGHT = glyph_atlas.INITIAL_ATLAS_HEIGHT;
pub const MAX_ATLAS_HEIGHT = glyph_atlas.MAX_ATLAS_HEIGHT;
pub const REGION_HEIGHT = glyph_atlas.REGION_HEIGHT;
pub const MAX_REGIONS = glyph_atlas.MAX_REGIONS;
pub const MAX_ATLAS_GLYPH_W = glyph_atlas.MAX_ATLAS_GLYPH_W;
pub const MAX_ATLAS_GLYPH_H = glyph_atlas.MAX_ATLAS_GLYPH_H;
pub const GlyphKey = glyph_atlas.GlyphKey;
pub const AtlasEntry = glyph_atlas.AtlasEntry;
pub const TransientGlyph = glyph_atlas.TransientGlyph;
pub const ResolvedGlyph = glyph_atlas.ResolvedGlyph;
pub const GlyphAtlas = glyph_atlas.GlyphAtlas;

fn releaseNativeParagraph(raw: ?*anyopaque) void {
    if (raw) |p| {
        const np: *NativeParagraph = @ptrCast(@alignCast(p));
        np.destroy();
    }
}

fn hitTestNativeParagraph(
    raw_para: *anyopaque,
    _: []const u8,
    lines: []const ir.LineMetric,
    line_idx: usize,
    local_x: f32,
) usize {
    return paragraphHitTestByteOnLine(raw_para, lines, line_idx, local_x);
}

fn hookTypoCreate(gpa: std.mem.Allocator) ?*anyopaque {
    return @ptrCast(TypoContext.create(gpa) orelse return null);
}

fn hookTypoRelease(raw: ?*anyopaque) void {
    if (raw) |p| {
        const ctx: *TypoContext = @ptrCast(@alignCast(p));
        ctx.destroy();
    }
}

fn hookTypoRegisterFont(raw_typo: ?*anyopaque, font_bytes: []const u8, family_alias: []const u8) anyerror!void {
    const p = raw_typo orelse return error.TypoContextUnavailable;
    const ctx: *TypoContext = @ptrCast(@alignCast(p));
    try ctx.registerFont(font_bytes, family_alias);
}

pub const canvas_hooks: ir.CanvasHooks = .{
    .typo_create = hookTypoCreate,
    .typo_release = hookTypoRelease,
    .typo_register_font = hookTypoRegisterFont,
    .paragraph_build = paragraphBuild,
    .paragraph_build_headless = layout.paragraphBuildHeadless,
};

pub const MemoryFontEntry = struct {
    alias: []u8,
    shared_ttf: ?*SharedFontBlob = null,
    cg_owned_bytes: ?[]u8 = null,
    apple_cgfont: ?*anyopaque = null,
    dw_blob: ?*win_dwrite.DwMemBlob = null,
    dw_face: ?*anyopaque = null,
};

pub const TypoContext = struct {
    const SysFontSlot = struct {
        state: std.atomic.Value(usize) = .init(0),

        fn resolve(
            self: *SysFontSlot,
            gpa: std.mem.Allocator,
            paths: []const []const u8,
            home_names: []const []const u8,
            win_paths: []const []const u8,
        ) ?*SharedFontBlob {
            const cur = self.state.load(.acquire);
            if (cur == 1) return null;
            if (cur != 0) return @ptrFromInt(cur);

            const loaded: ?*SharedFontBlob = if (comptime (use_linux_android_sys_fonts or use_win_sys_ttf_fallback))
                ttf.loadFirstSystemFont(gpa, paths, home_names, win_paths)
            else
                null;
            const next: usize = if (loaded) |b| @intFromPtr(b) else 1;
            if (self.state.cmpxchgStrong(0, next, .acq_rel, .acquire)) |winner| {
                if (loaded) |b| b.release();
                return if (winner == 1) null else @ptrFromInt(winner);
            }
            return loaded;
        }

        fn deinit(self: *SysFontSlot) void {
            const v = self.state.load(.acquire);
            if (v > 1) @as(*SharedFontBlob, @ptrFromInt(v)).release();
        }
    };

    gpa: std.mem.Allocator,
    fonts: std.ArrayListUnmanaged(MemoryFontEntry) = .empty,
    sys_sans: SysFontSlot = .{},
    sys_mono: SysFontSlot = .{},
    sys_serif: SysFontSlot = .{},
    sys_cjk: SysFontSlot = .{},

    pub fn create(gpa: std.mem.Allocator) ?*TypoContext {
        const ctx = gpa.create(TypoContext) catch return null;
        ctx.* = .{ .gpa = gpa };
        return ctx;
    }

    pub fn destroy(self: *TypoContext) void {
        const gpa = self.gpa;
        for (self.fonts.items) |entry| {
            if (comptime is_apple_ct) {
                if (entry.apple_cgfont) |cg| types.zrCtReleaseRefFn(cg);
            }
            if (comptime is_win_dwrite) {
                if (entry.dw_face) |df| win_dwrite.comRelease(df);
                if (entry.dw_blob) |db| db.release();
            }
            if (entry.shared_ttf) |st| st.release();
            if (entry.cg_owned_bytes) |cb| gpa.free(cb);
            gpa.free(entry.alias);
        }
        self.fonts.deinit(gpa);
        self.sys_sans.deinit();
        self.sys_mono.deinit();
        self.sys_serif.deinit();
        self.sys_cjk.deinit();
        gpa.destroy(self);
    }

    pub fn registerFont(self: *TypoContext, font_bytes: []const u8, family_alias: []const u8) !void {
        const owned_bytes = try self.gpa.dupe(u8, font_bytes);
        var bytes_moved_to_shared = false;
        errdefer if (!bytes_moved_to_shared) self.gpa.free(owned_bytes);

        var shared_ttf: ?*SharedFontBlob = null;
        if (SharedFontBlob.createOwned(self.gpa, owned_bytes)) |sb| {
            shared_ttf = sb;
            bytes_moved_to_shared = true;
        } else |_| {}
        errdefer if (shared_ttf) |sb| sb.release();

        var cg_font: ?*anyopaque = null;
        if (comptime is_apple_ct) {
            const src_slice = if (shared_ttf) |sb| sb.bytes else owned_bytes;
            cg_font = types.zrCtRegisterFontBytesFn(src_slice.ptr, src_slice.len);
        }
        errdefer if (comptime is_apple_ct) if (cg_font) |cg| types.zrCtReleaseRefFn(cg);

        var dw_blob: ?*win_dwrite.DwMemBlob = null;
        var dw_face: ?*anyopaque = null;
        if (comptime is_win_dwrite) {
            if (win_dwrite.DwMemBlob.create(self.gpa, font_bytes)) |db| {
                if (win_dwrite.createMemoryFontFace(db)) |df| {
                    dw_blob = db;
                    dw_face = df;
                } else {
                    db.release();
                }
            } else |_| {}
        }
        errdefer if (comptime is_win_dwrite) {
            if (dw_face) |df| win_dwrite.comRelease(df);
            if (dw_blob) |db| db.release();
        };

        if (shared_ttf == null and cg_font == null and dw_face == null) {
            return error.InvalidFontData;
        }

        const owned_alias = try self.gpa.dupe(u8, family_alias);
        errdefer self.gpa.free(owned_alias);

        if (!bytes_moved_to_shared and cg_font == null) {
            self.gpa.free(owned_bytes);
            bytes_moved_to_shared = true;
        }

        try self.fonts.append(self.gpa, .{
            .alias = owned_alias,
            .shared_ttf = shared_ttf,
            .cg_owned_bytes = if (bytes_moved_to_shared) null else owned_bytes,
            .apple_cgfont = cg_font,
            .dw_blob = dw_blob,
            .dw_face = dw_face,
        });
    }

    pub fn findAlias(self: *const TypoContext, family: []const u8) ?*const MemoryFontEntry {
        var i = self.fonts.items.len;
        while (i > 0) {
            i -= 1;
            if (std.ascii.eqlIgnoreCase(self.fonts.items[i].alias, family)) {
                return &self.fonts.items[i];
            }
        }
        return null;
    }

    fn resolvePrimarySystemFont(self: *TypoContext, family: []const u8) ?*SharedFontBlob {
        if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace")) {
            if (self.sys_mono.resolve(self.gpa, &ttf.kLinuxAndroidMonoPaths, &ttf.kLinuxHomeMonoNames, &ttf.kWinMonoPaths)) |m| return m;
        } else if (std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif")) {
            if (self.sys_serif.resolve(self.gpa, &ttf.kLinuxAndroidSerifPaths, &.{}, &ttf.kWinSerifPaths)) |s| return s;
        }
        return self.sys_sans.resolve(self.gpa, &ttf.kLinuxAndroidSansPaths, &ttf.kLinuxHomeSansNames, &ttf.kWinSansPaths);
    }

    fn resolveCjkSystemFont(self: *TypoContext) ?*SharedFontBlob {
        return self.sys_cjk.resolve(self.gpa, &ttf.kLinuxAndroidCjkPaths, &ttf.kLinuxHomeCjkNames, &ttf.kWinCjkPaths);
    }
};

pub const NativeParagraph = struct {
    gpa: std.mem.Allocator,
    glyphs: []PositionedGlyph,
    line_lefts: []f32,
    retained_ct_fonts: []*anyopaque,
    retained_dw_faces: []*anyopaque,
    retained_dw_blobs: []*win_dwrite.DwMemBlob,
    retained_shared_ttfs: []*SharedFontBlob,

    pub fn destroy(self: *NativeParagraph) void {
        const gpa = self.gpa;
        if (comptime is_apple_ct) {
            for (self.retained_ct_fonts) |f| types.zrCtReleaseRefFn(f);
        }
        if (comptime is_win_dwrite) {
            for (self.retained_dw_faces) |f| win_dwrite.comRelease(f);
        }
        for (self.retained_dw_blobs) |db| db.release();
        for (self.retained_shared_ttfs) |sb| sb.release();
        if (self.retained_shared_ttfs.len > 0) gpa.free(self.retained_shared_ttfs);
        if (self.retained_dw_blobs.len > 0) gpa.free(self.retained_dw_blobs);
        if (self.retained_dw_faces.len > 0) gpa.free(self.retained_dw_faces);
        if (self.retained_ct_fonts.len > 0) gpa.free(self.retained_ct_fonts);
        if (self.line_lefts.len > 0) gpa.free(self.line_lefts);
        if (self.glyphs.len > 0) gpa.free(self.glyphs);
        gpa.destroy(self);
    }
};

const StyledToken = struct {
    utf8_start: u32,
    utf8_end: u32,
    is_newline: bool,
    is_whitespace: bool,
    style: ir.TextStyle,
};

fn retainUniqueCtFont(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) {
            if (comptime is_apple_ct) types.zrCtReleaseRefFn(ptr);
            return;
        }
    }
    errdefer if (comptime is_apple_ct) types.zrCtReleaseRefFn(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwFace(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) {
            if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
            return;
        }
    }
    errdefer if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwBlob(list: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob), gpa: std.mem.Allocator, blob: *win_dwrite.DwMemBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

fn retainUniqueSharedTtf(list: *std.ArrayListUnmanaged(*SharedFontBlob), gpa: std.mem.Allocator, blob: *SharedFontBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

pub fn paragraphBuild(
    gpa: std.mem.Allocator,
    raw_typo: *anyopaque,
    span_ops: []const ir.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !ir.Paragraph {
    const typo: *TypoContext = @ptrCast(@alignCast(raw_typo));
    const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);

    var ct_fonts: std.ArrayListUnmanaged(*anyopaque) = .empty;
    errdefer {
        if (comptime is_apple_ct) {
            for (ct_fonts.items) |f| types.zrCtReleaseRefFn(f);
        }
        ct_fonts.deinit(gpa);
    }

    var dw_faces: std.ArrayListUnmanaged(*anyopaque) = .empty;
    errdefer {
        if (comptime is_win_dwrite) {
            for (dw_faces.items) |f| win_dwrite.comRelease(f);
        }
        dw_faces.deinit(gpa);
    }

    var dw_blobs: std.ArrayListUnmanaged(*win_dwrite.DwMemBlob) = .empty;
    errdefer {
        for (dw_blobs.items) |db| db.release();
        dw_blobs.deinit(gpa);
    }

    var shared_ttfs: std.ArrayListUnmanaged(*SharedFontBlob) = .empty;
    errdefer {
        for (shared_ttfs.items) |sb| sb.release();
        shared_ttfs.deinit(gpa);
    }

    var style_stack: std.ArrayListUnmanaged(ir.TextStyle) = .empty;
    defer style_stack.deinit(gpa);

    var atoms: std.ArrayListUnmanaged(ShapedAtom) = .empty;
    defer atoms.deinit(gpa);

    const gclusters = try unicode.computeClusters(gpa, full_text);
    defer gpa.free(gclusters);

    var max_font_size: f32 = 14.0;
    var default_align: ir.TextAlign = .left;
    var default_style: ir.TextStyle = .{};

    for (span_ops) |op| {
        switch (op) {
            .push => |st| {
                max_font_size = @max(max_font_size, @max(1.0, st.size));
                if (style_stack.items.len == 0 and atoms.items.len == 0) {
                    default_align = st.text_align;
                    default_style = st;
                }
                try style_stack.append(gpa, st);
            },
            .pop => {
                if (style_stack.items.len > 0) _ = style_stack.pop();
            },
            .text => |sl| {
                const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else ir.TextStyle{};
                const end_b = @min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len);
                if (end_b <= sl.start) continue;
                try shapeSpanIntoAtoms(
                    gpa,
                    typo,
                    st,
                    full_text,
                    sl.start,
                    @intCast(end_b),
                    &ct_fonts,
                    &dw_faces,
                    &dw_blobs,
                    &shared_ttfs,
                    &atoms,
                );
            },
        }
    }

    // Align line-break opportunities to precomputed UAX #29 / #14 cluster boundaries.
    if (gclusters.len > 0) {
        var gc_idx: usize = 0;
        for (atoms.items) |*at| {
            if (at.is_newline) {
                at.can_break_before = false;
                continue;
            }
            while (gc_idx > 0 and gclusters[gc_idx].start > at.utf8_start) gc_idx -= 1;
            while (gc_idx + 1 < gclusters.len and gclusters[gc_idx].end <= at.utf8_start) gc_idx += 1;
            const gc = gclusters[gc_idx];
            if (at.utf8_start >= gc.start and at.utf8_start < gc.end) {
                at.can_break_before = (at.utf8_start == gc.start) and (gc.break_before == .allowed);
            } else {
                at.can_break_before = false;
            }
        }
    }

    const owned_text = try gpa.dupe(u8, full_text);
    errdefer gpa.free(owned_text);

    const def_font_sz = @max(1.0, default_style.size);
    const def_line_h = @ceil(def_font_sz * @max(1.0, default_style.line_height_multiplier));
    const def_base = @ceil(def_font_sz * 0.82);
    const def_desc = @ceil(def_font_sz * 0.20);

    var lines_list: std.ArrayListUnmanaged(ir.LineMetric) = .empty;
    defer lines_list.deinit(gpa);
    var clusters_list: std.ArrayListUnmanaged(ir.ClusterRecord) = .empty;
    defer clusters_list.deinit(gpa);
    var line_lefts_list: std.ArrayListUnmanaged(f32) = .empty;
    defer line_lefts_list.deinit(gpa);
    var glyphs_list: std.ArrayListUnmanaged(PositionedGlyph) = .empty;
    defer glyphs_list.deinit(gpa);

    var max_intrinsic: f32 = 0;
    var min_intrinsic: f32 = 0;
    var para_intr_acc: f32 = 0;
    var word_acc: f32 = 0;
    for (atoms.items) |at| {
        if (at.is_newline) {
            max_intrinsic = @max(max_intrinsic, para_intr_acc);
            min_intrinsic = @max(min_intrinsic, word_acc);
            para_intr_acc = 0;
            word_acc = 0;
        } else {
            para_intr_acc += at.advance;
            if (at.can_break_before) {
                min_intrinsic = @max(min_intrinsic, word_acc);
                word_acc = 0;
            }
            if (!at.is_space) word_acc += at.advance;
        }
    }
    max_intrinsic = @max(max_intrinsic, para_intr_acc);
    min_intrinsic = @max(min_intrinsic, word_acc);

    // Line-break atoms into wrapped visual lines.
    var y_cursor: f32 = 0;
    var longest_line: f32 = 0;
    var first_baseline: f32 = def_base;

    var idx: usize = 0;
    while (idx < atoms.items.len) {
        if (atoms.items[idx].is_newline) {
            const nl = atoms.items[idx];
            const b_pos = nl.utf8_start;
            const lh = nl.line_height;
            const bl = nl.ascent;
            const cur_li: u32 = @intCast(lines_list.items.len);
            if (cur_li == 0) first_baseline = bl;
            try layout.appendLineClustersFromAtoms(gpa, &clusters_list, gclusters, cur_li, 0, &.{}, &.{}, nl);
            try lines_list.append(gpa, .{
                .start_byte = b_pos,
                .end_byte = b_pos,
                .left = 0,
                .width = 0,
                .height = lh,
                .baseline = bl,
                .ascent = nl.ascent,
                .descent = nl.descent,
                .is_hard_break = true,
            });
            try line_lefts_list.append(gpa, 0);
            y_cursor += lh;
            idx += 1;
            if (idx == atoms.items.len) {
                try lines_list.append(gpa, .{
                    .start_byte = owned_text.len,
                    .end_byte = owned_text.len,
                    .left = 0,
                    .width = 0,
                    .height = lh,
                    .baseline = bl,
                    .ascent = nl.ascent,
                    .descent = nl.descent,
                    .is_hard_break = false,
                });
                try line_lefts_list.append(gpa, 0);
                y_cursor += lh;
            }
            continue;
        }

        const line_atom_start = idx;
        var line_atom_end = idx;
        var accum_w: f32 = 0;
        var last_break_idx: ?usize = null;
        var last_break_w: f32 = 0;

        while (line_atom_end < atoms.items.len and !atoms.items[line_atom_end].is_newline) {
            const at = atoms.items[line_atom_end];
            if (line_atom_end > line_atom_start and at.can_break_before) {
                last_break_idx = line_atom_end;
                last_break_w = accum_w;
            }
            if (line_atom_end > line_atom_start and accum_w + at.advance > wrap_limit and !at.is_space) {
                if (last_break_idx) |brk| {
                    line_atom_end = brk;
                    accum_w = last_break_w;
                }
                break;
            }
            accum_w += at.advance;
            line_atom_end += 1;
        }

        // Trim trailing whitespace from visual width while consuming it before the next wrapped line.
        var visible_end = line_atom_end;
        if (line_atom_end < atoms.items.len and !atoms.items[line_atom_end].is_newline) {
            while (visible_end > line_atom_start and atoms.items[visible_end - 1].is_space) {
                accum_w = @max(0.0, accum_w - atoms.items[visible_end - 1].advance);
                visible_end -= 1;
            }
        }

        var max_asc: f32 = 0;
        var max_desc: f32 = 0;
        var max_lh: f32 = 0;
        var line_align = default_align;
        for (atoms.items[line_atom_start..line_atom_end]) |at| {
            max_asc = @max(max_asc, at.ascent);
            max_desc = @max(max_desc, at.descent);
            max_lh = @max(max_lh, at.line_height);
            line_align = at.text_align;
        }
        if (max_lh <= 0) max_lh = def_line_h;
        if (max_asc <= 0) max_asc = def_base;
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
        for (atoms.items[line_atom_start..visible_end]) |at| {
            try glyphs_list.append(gpa, .{
                .source = at.source,
                .glyph_id = at.glyph_id,
                .is_color = at.is_color,
                .line_idx = line_idx,
                .utf8_start = at.utf8_start,
                .utf8_end = at.utf8_end,
                .x = pen_x + at.x_offset,
                .baseline_y = y_cursor + baseline_in_line + at.y_offset,
                .advance = at.advance,
                .font_size = at.font_size,
                .color = at.color,
            });
            pen_x += at.advance;
        }

        const ended_by_hard_break = (line_atom_end < atoms.items.len and atoms.items[line_atom_end].is_newline);
        const hb_atom: ?ShapedAtom = if (ended_by_hard_break) atoms.items[line_atom_end] else null;
        try layout.appendLineClustersFromAtoms(
            gpa,
            &clusters_list,
            gclusters,
            line_idx,
            line_left,
            atoms.items[line_atom_start..visible_end],
            atoms.items[visible_end..line_atom_end],
            hb_atom,
        );

        const byte_start: usize = atoms.items[line_atom_start].utf8_start;
        const byte_end: usize = if (ended_by_hard_break)
            atoms.items[line_atom_end].utf8_start
        else
            atoms.items[line_atom_end - 1].utf8_end;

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
        try line_lefts_list.append(gpa, line_left);
        y_cursor += max_lh;

        idx = line_atom_end;
        if (ended_by_hard_break) {
            idx += 1;
            if (idx == atoms.items.len) {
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
                try line_lefts_list.append(gpa, 0);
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
            .height = def_line_h,
            .baseline = def_base,
            .ascent = def_base,
            .descent = def_desc,
            .is_hard_break = false,
        });
        try line_lefts_list.append(gpa, 0);
        y_cursor = def_line_h;
    }

    // Allocate wrapper structs before `toOwnedSlice` so list-level `errdefer`s on `ct_fonts`
    // and `shared_ttfs` still release retained `CTFontRef`s and ref-counted font blobs on OOM.
    const np = try gpa.create(NativeParagraph);
    errdefer gpa.destroy(np);
    const inner = try gpa.create(ir.Paragraph.Inner);
    errdefer gpa.destroy(inner);

    const owned_lines = try lines_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lines);
    const owned_clusters = try clusters_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_clusters);
    const owned_lefts = try line_lefts_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lefts);
    const owned_glyphs = try glyphs_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_glyphs);
    const owned_ct_fonts = try ct_fonts.toOwnedSlice(gpa);
    errdefer {
        if (comptime is_apple_ct) {
            for (owned_ct_fonts) |f| types.zrCtReleaseRefFn(f);
        }
        gpa.free(owned_ct_fonts);
    }
    const owned_dw_faces = try dw_faces.toOwnedSlice(gpa);
    errdefer {
        if (comptime is_win_dwrite) {
            for (owned_dw_faces) |f| win_dwrite.comRelease(f);
        }
        gpa.free(owned_dw_faces);
    }
    const owned_dw_blobs = try dw_blobs.toOwnedSlice(gpa);
    errdefer {
        for (owned_dw_blobs) |db| db.release();
        gpa.free(owned_dw_blobs);
    }
    const owned_shared_ttfs = try shared_ttfs.toOwnedSlice(gpa);

    np.* = .{
        .gpa = gpa,
        .glyphs = owned_glyphs,
        .line_lefts = owned_lefts,
        .retained_ct_fonts = owned_ct_fonts,
        .retained_dw_faces = owned_dw_faces,
        .retained_dw_blobs = owned_dw_blobs,
        .retained_shared_ttfs = owned_shared_ttfs,
    };

    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = owned_lines,
        .clusters = owned_clusters,
        .avg_advance = max_font_size * 0.55,
        .native_para = @ptrCast(np),
        .native_release = releaseNativeParagraph,
        .native_hit_test = hitTestNativeParagraph,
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

fn shapeSpanIntoAtoms(
    gpa: std.mem.Allocator,
    typo: *TypoContext,
    st: ir.TextStyle,
    full_text: []const u8,
    span_start: u32,
    span_end: u32,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    shared_ttfs: *std.ArrayListUnmanaged(*SharedFontBlob),
    atoms: *std.ArrayListUnmanaged(ShapedAtom),
) !void {
    const safe_size = @max(1.0, st.size);
    const line_mult = @max(1.0, st.line_height_multiplier);
    const mem_entry = typo.findAlias(st.family);

    // Split by '\n' / '\r\n' first so shaping never crosses explicit hard line breaks.
    var seg_start: usize = span_start;
    var cursor: usize = span_start;
    while (cursor <= span_end) {
        const at_end = (cursor == span_end);
        const is_crlf = !at_end and full_text[cursor] == '\r' and cursor + 1 < span_end and full_text[cursor + 1] == '\n';
        const is_lf = !at_end and full_text[cursor] == '\n';
        if (!at_end and !is_crlf and !is_lf) {
            cursor += 1;
            continue;
        }

        if (cursor > seg_start) {
            try shapeLineSegment(
                gpa,
                typo,
                mem_entry,
                st,
                safe_size,
                line_mult,
                full_text,
                @intCast(seg_start),
                @intCast(cursor),
                ct_fonts,
                dw_faces,
                dw_blobs,
                shared_ttfs,
                atoms,
            );
        }
        if (is_crlf or is_lf) {
            const brk_len: usize = if (is_crlf) 2 else 1;
            try atoms.append(gpa, .{
                .source = .{ .fallback_cp = '\n' },
                .glyph_id = 0,
                .is_color = false,
                .utf8_start = @intCast(cursor),
                .utf8_end = @intCast(cursor + brk_len),
                .advance = 0,
                .y_offset = 0,
                .ascent = @ceil(safe_size * 0.82),
                .descent = @ceil(safe_size * 0.22),
                .line_height = @ceil(safe_size * line_mult),
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = true,
                .is_space = false,
                .can_break_before = false,
            });
            cursor += brk_len;
        } else {
            cursor += 1;
        }
        seg_start = cursor;
    }
}

fn shapeLineSegment(
    gpa: std.mem.Allocator,
    typo: *TypoContext,
    mem_entry: ?*const MemoryFontEntry,
    st: ir.TextStyle,
    safe_size: f32,
    line_mult: f32,
    full_text: []const u8,
    seg_start: u32,
    seg_end: u32,
    ct_fonts: *std.ArrayListUnmanaged(*anyopaque),
    dw_faces: *std.ArrayListUnmanaged(*anyopaque),
    dw_blobs: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob),
    shared_ttfs: *std.ArrayListUnmanaged(*SharedFontBlob),
    atoms: *std.ArrayListUnmanaged(ShapedAtom),
) !void {
    const slice = full_text[seg_start..seg_end];

    if (comptime is_apple_ct) {
        var fam_buf: [256]u8 = undefined;
        const fam_len = @min(st.family.len, fam_buf.len - 1);
        @memcpy(fam_buf[0..fam_len], st.family[0..fam_len]);
        fam_buf[fam_len] = 0;

        const custom_cg = if (mem_entry) |me| me.apple_cgfont else null;
        const base_ct = types.zrCtCreateFontFn(
            fam_buf[0..fam_len :0].ptr,
            safe_size,
            @intCast(@backingInt(st.weight)),
            if (st.style == .italic) 1 else 0,
            custom_cg,
        );
        if (base_ct) |bct| {
            defer types.zrCtReleaseRefFn(bct);
            var asc: f32 = 0;
            var desc: f32 = 0;
            var lead: f32 = 0;
            types.zrCtFontGetMetricsFn(bct, &asc, &desc, &lead);
            const natural_h = @max(safe_size, asc + desc + @max(0.0, lead));
            const lh = @ceil(@max(natural_h, safe_size * line_mult));

            var stack_glyphs: [256]types.ZrCtShapedGlyph = undefined;
            var line_w: f32 = 0;
            var count = types.zrCtShapeLineFn(bct, slice.ptr, slice.len, &stack_glyphs, stack_glyphs.len, &line_w);
            var heap_glyphs: ?[]types.ZrCtShapedGlyph = null;
            defer if (heap_glyphs) |hg| gpa.free(hg);

            var shaped: []types.ZrCtShapedGlyph = &.{};
            if (count > 0 and count <= @as(c_int, @intCast(stack_glyphs.len))) {
                shaped = stack_glyphs[0..@intCast(count)];
            } else if (count > @as(c_int, @intCast(stack_glyphs.len))) {
                const cap: usize = @intCast(count);
                const buf = try gpa.alloc(types.ZrCtShapedGlyph, cap);
                heap_glyphs = buf;
                count = types.zrCtShapeLineFn(bct, slice.ptr, slice.len, buf.ptr, @intCast(cap), &line_w);
                if (count > 0 and count <= @as(c_int, @intCast(cap))) {
                    shaped = buf[0..@intCast(count)];
                }
            }

            var prev_was_space = false;
            for (shaped, 0..) |sg, gi| {
                errdefer for (shaped[gi + 1 ..]) |rem| {
                    if (rem.run_ct_font) |rp| types.zrCtReleaseRefFn(rp);
                };
                const run_ptr = sg.run_ct_font orelse continue;
                try retainUniqueCtFont(ct_fonts, gpa, run_ptr);

                const u8_s = seg_start + @min(sg.utf8_start, @as(u32, @intCast(slice.len)));
                const u8_e = seg_start + @min(@max(sg.utf8_end, sg.utf8_start), @as(u32, @intCast(slice.len)));
                const cluster = full_text[u8_s..u8_e];
                const cp: u21 = if (cluster.len > 0) (std.unicode.utf8Decode(cluster[0..@min(cluster.len, std.unicode.utf8ByteSequenceLength(cluster[0]) catch 1)]) catch ' ') else ' ';
                const is_sp = (cp == ' ' or cp == '\t');
                const can_brk = (gi > 0) and (prev_was_space or types.isCjkBreakable(cp));
                prev_was_space = is_sp;

                try atoms.append(gpa, .{
                    .source = .{ .ct_font = .{ .ptr = run_ptr, .font_hash = sg.font_hash } },
                    .glyph_id = sg.glyph_id,
                    .is_color = sg.is_color != 0,
                    .utf8_start = u8_s,
                    .utf8_end = u8_e,
                    .advance = @max(0.0, sg.advance),
                    .y_offset = sg.y,
                    .ascent = asc,
                    .descent = desc,
                    .line_height = lh,
                    .font_size = safe_size,
                    .color = st.color,
                    .text_align = st.text_align,
                    .is_newline = false,
                    .is_space = is_sp,
                    .can_break_before = can_brk,
                });
            }
            return;
        }
    }

    if (comptime is_win_dwrite) {
        if (try win_dwrite.shapeSegment(
            gpa,
            if (mem_entry) |me| me.dw_face else null,
            if (mem_entry) |me| me.dw_blob else null,
            st,
            safe_size,
            line_mult,
            full_text,
            seg_start,
            seg_end,
            dw_faces,
            dw_blobs,
            atoms,
        )) {
            return;
        }
    }

    // Pure-Zig TTF cascade (memory font -> Linux/Android system sans/mono/serif -> CJK -> procedural fallback).
    const mem_blob: ?*SharedFontBlob = if (mem_entry) |me| me.shared_ttf else null;
    const sys_primary_blob: ?*SharedFontBlob = if (mem_blob == null) typo.resolvePrimarySystemFont(st.family) else null;
    const metric_blob: ?*SharedFontBlob = mem_blob orelse sys_primary_blob;

    const oblique: f32 = if (st.style == .italic) 0.21 else 0.0;
    const asc: f32 = if (metric_blob) |mb|
        @max(1.0, @as(f32, @floatFromInt(mb.ttf.ascent)) * safe_size / @as(f32, @floatFromInt(mb.ttf.units_per_em)))
    else
        @ceil(safe_size * 0.82);
    const desc: f32 = if (metric_blob) |mb|
        @max(0.0, @as(f32, @floatFromInt(-mb.ttf.descent)) * safe_size / @as(f32, @floatFromInt(mb.ttf.units_per_em)))
    else
        @ceil(safe_size * 0.20);
    const lh = @ceil(@max(asc + desc, safe_size * line_mult));

    var i: usize = 0;
    var prev_was_space = false;
    var first_cp = true;
    while (i < slice.len) {
        const seq = std.unicode.utf8ByteSequenceLength(slice[i]) catch 1;
        const next_i = @min(i + seq, slice.len);
        const cp = std.unicode.utf8Decode(slice[i..next_i]) catch 0xFFFD;
        const is_sp = (cp == ' ' or cp == '\t');
        const can_brk = (!first_cp) and (prev_was_space or types.isCjkBreakable(cp));
        prev_was_space = is_sp;
        first_cp = false;

        var chosen_blob: ?*SharedFontBlob = null;
        var chosen_gid: u16 = 0;

        if (mem_blob) |mb| {
            const gid = mb.ttf.glyphIndex(cp);
            if (gid != 0 or is_sp) {
                chosen_blob = mb;
                chosen_gid = gid;
            }
        }
        if (chosen_blob == null) {
            const sys_b = sys_primary_blob orelse typo.resolvePrimarySystemFont(st.family);
            if (sys_b) |sb| {
                const gid = sb.ttf.glyphIndex(cp);
                if (gid != 0 or is_sp) {
                    chosen_blob = sb;
                    chosen_gid = gid;
                }
            }
        }
        if (chosen_blob == null and cp > 0x7F) {
            if (typo.resolveCjkSystemFont()) |cjk_b| {
                const gid = cjk_b.ttf.glyphIndex(cp);
                if (gid != 0) {
                    chosen_blob = cjk_b;
                    chosen_gid = gid;
                }
            }
        }

        if (chosen_blob) |cb| {
            try retainUniqueSharedTtf(shared_ttfs, gpa, cb);
            const hm = cb.ttf.hMetrics(chosen_gid);
            const base_adv = @as(f32, @floatFromInt(hm.advance)) * safe_size / @as(f32, @floatFromInt(cb.ttf.units_per_em));
            const adv = if (cp == '\t') base_adv * 4.0 else base_adv;
            try atoms.append(gpa, .{
                .source = .{ .ttf = .{ .bytes = cb.bytes, .font = cb.ttf, .oblique = oblique } },
                .glyph_id = chosen_gid,
                .is_color = false,
                .utf8_start = seg_start + @as(u32, @intCast(i)),
                .utf8_end = seg_start + @as(u32, @intCast(next_i)),
                .advance = adv,
                .y_offset = 0,
                .ascent = asc,
                .descent = desc,
                .line_height = lh,
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = false,
                .is_space = is_sp,
                .can_break_before = can_brk,
            });
            i = next_i;
            continue;
        }

        const narrow = safe_size * 0.55;
        const adv: f32 = if (cp == '\t')
            narrow * 4.0
        else if (types.isCjkBreakable(cp))
            narrow * 2.0
        else
            narrow;
        try atoms.append(gpa, .{
            .source = .{ .fallback_cp = cp },
            .glyph_id = 0,
            .is_color = false,
            .utf8_start = seg_start + @as(u32, @intCast(i)),
            .utf8_end = seg_start + @as(u32, @intCast(next_i)),
            .advance = adv,
            .y_offset = 0,
            .ascent = asc,
            .descent = desc,
            .line_height = lh,
            .font_size = safe_size,
            .color = st.color,
            .text_align = st.text_align,
            .is_newline = false,
            .is_space = is_sp,
            .can_break_before = can_brk,
        });
        i = next_i;
    }
}

pub fn paragraphHitTestByteOnLine(
    raw_para: *anyopaque,
    lines: []const ir.LineMetric,
    line_idx: usize,
    local_x: f32,
) usize {
    if (lines.len == 0) return 0;
    const clamped = @min(line_idx, lines.len - 1);
    const lm = lines[clamped];
    const np: *const NativeParagraph = @ptrCast(@alignCast(raw_para));
    const line_left = if (clamped < np.line_lefts.len) np.line_lefts[clamped] else 0.0;
    if (local_x <= line_left) return lm.start_byte;
    if (local_x >= line_left + lm.width) return lm.end_byte;

    for (np.glyphs) |g| {
        if (g.line_idx != clamped) continue;
        if (local_x < g.x + g.advance * 0.5) {
            return std.math.clamp(@as(usize, g.utf8_start), lm.start_byte, lm.end_byte);
        }
    }
    return lm.end_byte;
}

test "Pure-Zig TtfFont parser, scanline rasterizer, and GlyphAtlas shelf packing" {
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const font = try TtfFont.parse(ttf_bytes);
    try std.testing.expectEqual(@as(u16, 1), font.glyphIndex('A'));
    try std.testing.expectEqual(@as(u16, 0), font.glyphIndex('Z'));
    try std.testing.expectEqual(@as(u16, 640), font.hMetrics(1).advance);

    const bmp = (try font.rasterizeGlyph(gpa, 1, 32.0, 0.0)).?;
    defer gpa.free(bmp.rgba);
    try std.testing.expect(bmp.width >= 16);
    try std.testing.expect(bmp.height >= 20);

    var non_zero_px: usize = 0;
    var i: usize = 3;
    while (i < bmp.rgba.len) : (i += 4) {
        if (bmp.rgba[i] > 128) non_zero_px += 1;
    }
    try std.testing.expect(non_zero_px > 40);

    var atlas = GlyphAtlas.init(gpa);
    defer atlas.deinit();
    var grew: ?u32 = null;
    const entry = try atlas.resolveGlyph(.{
        .source = .{ .ttf = .{ .bytes = ttf_bytes, .font = font, .oblique = 0.0 } },
        .glyph_id = 1,
        .is_color = false,
        .line_idx = 0,
        .utf8_start = 0,
        .utf8_end = 1,
        .x = 0,
        .baseline_y = 26,
        .advance = 20.48,
        .font_size = 32.0,
        .color = geom.Color.rgba(1, 1, 1, 1),
    }, 1.0, &grew);
    try std.testing.expect(entry.has_ink);
    try std.testing.expect(atlas.hasDirty());
}

test "R1-M3 & R1-M4: paragraphBuild OOM FailingAllocator sweep (0 leaks) and TtfFont extreme coord overflow guard" {
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    // R1-M4: extreme px_size (> 1e9 -> scaled coords > 2^31) must return null cleanly without i32 panic.
    const font = try TtfFont.parse(ttf_bytes);
    try std.testing.expect((try font.rasterizeGlyph(gpa, 1, 1.0e9, 0.0)) == null);
    try std.testing.expect((try font.rasterizeGlyph(gpa, 1, std.math.nan(f32), 0.0)) == null);
    try std.testing.expect((try ttf.rasterizeFallbackCodepoint(gpa, 'A', 1.0e9)) == null);

    // R1-M3: exhaustive FailingAllocator sweep across every allocation inside paragraphBuild.
    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "OomTri");

    const spans = [_]ir.SpanOp{
        .{ .push = .{ .family = "OomTri", .size = 18 } },
        .{ .text = .{ .start = 0, .len = 7 } },
        .pop,
    };

    var fail_at: usize = 0;
    var saw_success = false;
    while (fail_at < 64) : (fail_at += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
        if (paragraphBuild(failing.allocator(), ctx, &spans, "AAA\nAAA", 120.0)) |p_val| {
            var p = p_val;
            if (p.inner) |pi| {
                if (pi.native_para) |raw_np| {
                    const np: *NativeParagraph = @ptrCast(@alignCast(raw_np));
                    np.destroy();
                    pi.native_para = null;
                }
            }
            p.release();
            saw_success = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try std.testing.expect(saw_success);
}

test "TrueType Collection (.ttc) parser, CFF OTTO fast skip, and SharedFontBlob outliving TypoContext" {
    const gpa = std.testing.allocator;

    // Pure CFF ('OTTO') header must be rejected in 12 bytes without full-file parsing.
    const otto_hdr = "OTTO\x00\x01\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00";
    try std.testing.expect(!TtfFont.looksLikeTrueTypeHeader(otto_hdr));

    // Wrap `buildMinimalTestTtf` inside a valid 1-face TrueType Collection ('ttcf') container
    // with 16-byte TTC header shifting all SFNT table offsets by +16.
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ttc_bytes = try gpa.alloc(u8, 16 + ttf_bytes.len);
    defer gpa.free(ttc_bytes);
    @memcpy(ttc_bytes[0..4], "ttcf");
    std.mem.writeInt(u16, ttc_bytes[4..6], 1, .big);
    std.mem.writeInt(u16, ttc_bytes[6..8], 0, .big);
    std.mem.writeInt(u32, ttc_bytes[8..12], 1, .big); // numFonts = 1
    std.mem.writeInt(u32, ttc_bytes[12..16], 16, .big); // face[0] OffsetTable @ 16
    @memcpy(ttc_bytes[16..], ttf_bytes);

    const num_tables = std.mem.readInt(u16, ttc_bytes[16 + 4 ..][0..2], .big);
    for (0..num_tables) |ti| {
        const off_pos = 16 + 12 + ti * 16 + 8;
        const orig_off = std.mem.readInt(u32, ttc_bytes[off_pos..][0..4], .big);
        std.mem.writeInt(u32, ttc_bytes[off_pos..][0..4], orig_off + 16, .big);
    }

    try std.testing.expect(TtfFont.looksLikeTrueTypeHeader(ttc_bytes[0..32]));
    const ttc_font = try TtfFont.parse(ttc_bytes);
    try std.testing.expectEqual(@as(u16, 1), ttc_font.glyphIndex('A'));
    try std.testing.expectEqual(@as(u16, 640), ttc_font.hMetrics(1).advance);

    // Verify `SharedFontBlob` ref-counting keeps `Paragraph` valid even when `TypoContext` is destroyed first.
    const ctx = TypoContext.create(gpa).?;
    var ctx_destroyed = false;
    errdefer if (!ctx_destroyed) ctx.destroy();
    try ctx.registerFont(ttc_bytes, "TtcTri");

    const spans = [_]ir.SpanOp{
        .{ .push = .{ .family = "TtcTri", .size = 20 } },
        .{ .text = .{ .start = 0, .len = 2 } },
        .pop,
    };
    var para = try paragraphBuild(gpa, ctx, &spans, "AA", 100.0);
    ctx.destroy();
    ctx_destroyed = true;

    try std.testing.expect(para.metrics().width > 10.0);
    if (para.inner) |pi| {
        if (pi.native_para) |raw_np| {
            const np: *NativeParagraph = @ptrCast(@alignCast(raw_np));
            np.destroy();
            pi.native_para = null;
        }
    }
    para.release();
}

test "DirectWrite COM memory font loader & stream vtable (DwMemLoader / DwMemStream) lifecycle & bounds" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const blob = try win_dwrite.DwMemBlob.create(gpa, ttf_bytes);
    var loader: win_dwrite.DwMemLoader = .{};

    var bad_stream: ?*anyopaque = null;
    try std.testing.expect(win_dwrite.DwMemLoader.createStreamFromKey(&loader, null, 0, &bad_stream) < 0);

    const key_addr: usize = @intFromPtr(blob);
    var raw_stream: ?*anyopaque = null;
    try std.testing.expectEqual(@as(i32, 0), win_dwrite.DwMemLoader.createStreamFromKey(&loader, &key_addr, @sizeOf(usize), &raw_stream));
    try std.testing.expect(raw_stream != null);

    // Drop `TypoContext`-side ref FIRST while COM stream is still open -> proves zero UAF!
    blob.release();

    const st_com: *win_dwrite.ComObj = @ptrCast(@alignCast(raw_stream.?));
    const get_size: *const fn (*win_dwrite.ComObj, *u64) callconv(win_cc) i32 = @ptrCast(@alignCast(st_com.vtbl[5]));
    var fsize: u64 = 0;
    try std.testing.expectEqual(@as(i32, 0), get_size(st_com, &fsize));
    try std.testing.expectEqual(@as(u64, ttf_bytes.len), fsize);

    const read_frag: *const fn (*win_dwrite.ComObj, *?*const anyopaque, u64, u64, *?*anyopaque) callconv(win_cc) i32 = @ptrCast(@alignCast(st_com.vtbl[3]));
    var frag_ptr: ?*const anyopaque = null;
    var frag_ctx: ?*anyopaque = null;
    try std.testing.expectEqual(@as(i32, 0), read_frag(st_com, &frag_ptr, 0, 12, &frag_ctx));
    try std.testing.expect(frag_ptr != null);
    const slice12 = @as([*]const u8, @ptrCast(frag_ptr.?))[0..12];
    try std.testing.expectEqualSlices(u8, ttf_bytes[0..12], slice12);

    // Out-of-bounds fragment read must fail cleanly without overflow.
    try std.testing.expect(read_frag(st_com, &frag_ptr, fsize - 4, 8, &frag_ctx) < 0);

    win_dwrite.comRelease(raw_stream);
}

test {
    _ = glyph_atlas;
}

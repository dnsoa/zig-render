//! Native typography facade: `TypoContext`, `NativeParagraph`, multi-platform
//! shaping (CoreText / DirectWrite / pure-Zig TrueType), and `ir.CanvasHooks` bridge.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const ir = @import("../core/ir.zig");

pub const types = @import("types.zig");
pub const ttf = @import("ttf.zig");
pub const ft = @import("freetype.zig");
pub const dwrite = @import("dwrite.zig");
pub const glyph_atlas = @import("atlas.zig");
pub const unicode = @import("unicode.zig");
pub const layout = @import("layout.zig");
pub const sys_fc = @import("sys_fontconfig.zig");
pub const shaper_hb = @import("shaper_hb.zig");

pub const is_apple_ct = types.is_apple_ct;
pub const is_win_dwrite = types.is_win_dwrite;
const win_cc = types.win_cc;
const use_linux_android_sys_fonts = !is_apple_ct and builtin.target.os.tag == .linux;
const use_win_sys_ttf_fallback = ttf.use_win_sys_ttf_fallback;

pub const ZrCtShapedGlyph = types.ZrCtShapedGlyph;
pub const ZrCtGlyphBitmapInfo = types.ZrCtGlyphBitmapInfo;
pub const DecorationKind = types.DecorationKind;
pub const DecorationRun = types.DecorationRun;
pub const LineDecorationMetrics = types.LineDecorationMetrics;
pub const FontDecorationMetrics = types.FontDecorationMetrics;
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
pub const COLOR_ATLAS_WIDTH = glyph_atlas.COLOR_ATLAS_WIDTH;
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
    var resolved_buf: [256]u8 = undefined;
    _ = try ctx.registerFontEx(font_bytes, null, null, .{ .family_alias = family_alias }, &resolved_buf);
}

fn hookTypoRegisterFontEx(
    raw_typo: ?*anyopaque,
    font_bytes: []const u8,
    on_release: ?ir.FontBufferReleaseFn,
    release_ctx: ?*anyopaque,
    opts: ir.MemoryFontOptions,
    resolved_family_buf: *[256]u8,
) anyerror![]const u8 {
    const p = raw_typo orelse {
        if (on_release) |cb| cb(release_ctx, font_bytes);
        return error.TypoContextUnavailable;
    };
    const ctx: *TypoContext = @ptrCast(@alignCast(p));
    return ctx.registerFontEx(font_bytes, on_release, release_ctx, opts, resolved_family_buf);
}

pub const canvas_hooks: ir.CanvasHooks = .{
    .typo_create = hookTypoCreate,
    .typo_release = hookTypoRelease,
    .typo_register_font = hookTypoRegisterFont,
    .typo_register_font_ex = hookTypoRegisterFontEx,
    .paragraph_build = paragraphBuild,
    .paragraph_build_headless = layout.paragraphBuildHeadless,
};

pub const MemoryFontEntry = struct {
    stable_id: u64,
    alias: []u8,
    weight: ir.FontWeight = .w400,
    style: ir.FontStyle = .normal,
    face_index: u32 = 0,
    backing: ?*ttf.SharedFontBytes = null,
    shared_ttf: ?*SharedFontBlob = null,
    apple_cgfont: ?*anyopaque = null,
    dw_blob: ?*win_dwrite.DwMemBlob = null,
    dw_face: ?*anyopaque = null,
    ft_face: ?*ft.FtFace = null,
    hb_face: ?*anyopaque = null,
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
    mu: types.AtomicSpinLock = .{},
    ft_lib: *ft.FtLibrary,
    fonts: std.ArrayListUnmanaged(MemoryFontEntry) = .empty,
    hb_mem_fonts: std.ArrayListUnmanaged(shaper_hb.MemoryFontRef) = .empty,
    sys_ft_cache: std.ArrayListUnmanaged(shaper_hb.SysFtCacheEntry) = .empty,
    hb_face_cache: std.ArrayListUnmanaged(shaper_hb.HbFaceCacheEntry) = .empty,
    sys_match_cache: std.AutoHashMapUnmanaged(u64, ?sys_fc.MatchedFontPath) = .empty,
    sys_style_fb_cache: std.AutoHashMapUnmanaged(u64, shaper_hb.StyleFallbackBucket) = .empty,
    style_font_cache: std.AutoHashMapUnmanaged(u64, shaper_hb.StyleFontEntry) = .empty,
    sys_sans: SysFontSlot = .{},
    sys_mono: SysFontSlot = .{},
    sys_serif: SysFontSlot = .{},
    sys_cjk: SysFontSlot = .{},

    pub fn asBridge(self: *TypoContext) shaper_hb.TypoBridge {
        return .{
            .gpa = self.gpa,
            .mu = &self.mu,
            .ft_lib = self.ft_lib,
            .mem_fonts = &self.hb_mem_fonts,
            .sys_ft_cache = &self.sys_ft_cache,
            .hb_face_cache = &self.hb_face_cache,
            .sys_match_cache = &self.sys_match_cache,
            .sys_style_fb_cache = &self.sys_style_fb_cache,
            .style_font_cache = &self.style_font_cache,
        };
    }

    pub fn create(gpa: std.mem.Allocator) ?*TypoContext {
        const ft_lib = ft.FtLibrary.create(gpa) catch return null;
        const ctx = gpa.create(TypoContext) catch {
            ft_lib.release();
            return null;
        };
        ctx.* = .{ .gpa = gpa, .ft_lib = ft_lib };
        return ctx;
    }

    fn deinitEntry(gpa: std.mem.Allocator, entry: MemoryFontEntry) void {
        shaper_hb.releaseHbFace(entry.hb_face);
        if (entry.ft_face) |ff| ff.release();
        if (comptime is_apple_ct) {
            if (entry.apple_cgfont) |cg| types.zrCtReleaseRefFn(cg);
        }
        if (comptime is_win_dwrite) {
            if (entry.dw_face) |df| win_dwrite.comRelease(df);
            if (entry.dw_blob) |db| db.release();
        }
        if (entry.shared_ttf) |st| st.release();
        if (entry.backing) |b| b.release();
        gpa.free(entry.alias);
    }

    pub fn destroy(self: *TypoContext) void {
        const gpa = self.gpa;
        for (self.fonts.items) |entry| {
            deinitEntry(gpa, entry);
        }
        self.fonts.deinit(gpa);
        self.hb_mem_fonts.deinit(gpa);
        for (self.sys_ft_cache.items) |se| {
            shaper_hb.deinitSysFtCacheEntry(gpa, se);
        }
        self.sys_ft_cache.deinit(gpa);
        for (self.hb_face_cache.items) |he| {
            shaper_hb.releaseHbFace(he.hb_face);
        }
        self.hb_face_cache.deinit(gpa);
        var m_it = self.sys_match_cache.valueIterator();
        while (m_it.next()) |val_ptr| {
            if (val_ptr.*) |m| gpa.free(m.path);
        }
        self.sys_match_cache.deinit(gpa);
        self.sys_style_fb_cache.deinit(gpa);
        var sf_it = self.style_font_cache.valueIterator();
        while (sf_it.next()) |sf_entry| {
            sf_entry.deinit();
        }
        self.style_font_cache.deinit(gpa);
        self.ft_lib.release();
        self.sys_sans.deinit();
        self.sys_mono.deinit();
        self.sys_serif.deinit();
        self.sys_cjk.deinit();
        gpa.destroy(self);
    }

    pub fn registerFont(self: *TypoContext, font_bytes: []const u8, family_alias: []const u8) !void {
        var resolved_buf: [256]u8 = undefined;
        _ = try self.registerFontEx(font_bytes, null, null, .{ .family_alias = family_alias }, &resolved_buf);
    }

    /// Extended registration supporting zero-copy caller-owned buffers, automatic `name`-table
    /// family extraction, `OS/2`/`head` weight/style metadata (with optional overrides), and `.ttc`
    /// face indexing or full-collection registration sharing a single `SharedFontBytes` ref.
    /// Ownership contract: when `on_release` is non-null, it is ALWAYS invoked exactly once —
    /// either before returning an error or after all derived references drop.
    pub fn registerFontEx(
        self: *TypoContext,
        font_bytes: []const u8,
        on_release: ?ir.FontBufferReleaseFn,
        release_ctx: ?*anyopaque,
        opts: ir.MemoryFontOptions,
        resolved_family_buf: *[256]u8,
    ) ![]const u8 {
        if (font_bytes.len == 0) {
            if (on_release) |cb| cb(release_ctx, font_bytes);
            return error.InvalidFontData;
        }
        const backing: *ttf.SharedFontBytes = if (on_release != null)
            try ttf.SharedFontBytes.createExternal(self.gpa, font_bytes, on_release, release_ctx)
        else
            try ttf.SharedFontBytes.createCopy(self.gpa, font_bytes);
        defer backing.release();

        const total_faces = ttf.TtfFont.faceCount(backing.bytes);
        if (total_faces == 0) return error.InvalidFontData;
        const start_fi: u32 = if (opts.register_all_faces) 0 else (opts.face_index orelse 0);
        const end_fi: u32 = if (opts.register_all_faces) total_faces else (start_fi + 1);
        if (start_fi >= total_faces or end_fi > total_faces) return error.InvalidFontData;

        const alias_override: ?[]const u8 = if (opts.family_alias) |a| (if (a.len > 0) a else null) else null;

        self.mu.lock();
        const initial_len = self.fonts.items.len;
        self.mu.unlock();
        errdefer {
            self.mu.lock();
            while (self.fonts.items.len > initial_len) {
                const popped = self.fonts.pop().?;
                if (self.hb_mem_fonts.items.len > initial_len) {
                    _ = self.hb_mem_fonts.pop();
                }
                deinitEntry(self.gpa, popped);
            }
            self.mu.unlock();
        }

        const face_count: usize = end_fi - start_fi;
        var ct_stack: [64]?*anyopaque = undefined;
        var ct_heap: ?[]?*anyopaque = null;
        defer if (comptime is_apple_ct) {
            if (ct_heap) |h| self.gpa.free(h);
        };
        const ct_cgfonts: []?*anyopaque = if (comptime is_apple_ct) blk: {
            const slice = if (face_count <= ct_stack.len)
                ct_stack[0..face_count]
            else hblk: {
                const allocated = try self.gpa.alloc(?*anyopaque, face_count);
                ct_heap = allocated;
                break :hblk allocated;
            };
            types.zrCtRegisterFontBytesFacesFn(backing.bytes.ptr, backing.bytes.len, start_fi, slice);
            break :blk slice;
        } else &.{};
        defer if (comptime is_apple_ct) {
            for (ct_cgfonts) |slot| {
                if (slot) |cg| types.zrCtReleaseRefFn(cg);
            }
        };

        var first_resolved_len: usize = 0;
        var fi: u32 = start_fi;
        while (fi < end_fi) : (fi += 1) {
            const meta = try ttf.TtfFont.parseFaceMeta(backing.bytes, fi);
            const fam = alias_override orelse meta.family();
            if (fam.len == 0) return error.InvalidFontData;
            const weight = opts.weight orelse meta.weight;
            const style = opts.style orelse meta.style;

            var shared_ttf: ?*SharedFontBlob = null;
            if (SharedFontBlob.createFromSharedBytes(self.gpa, backing, fi)) |sb| {
                shared_ttf = sb;
            } else |_| {}
            errdefer if (shared_ttf) |sb| sb.release();

            var ft_face: ?*ft.FtFace = null;
            var hb_face: ?*anyopaque = null;
            if (comptime types.use_freetype) {
                if (ft.FtFace.createFromSharedBytes(self.gpa, self.ft_lib, backing, fi)) |ff| {
                    ft_face = ff;
                    if (comptime types.use_harfbuzz) {
                        hb_face = shaper_hb.createHbFaceFromSharedBytes(backing, fi);
                    }
                } else |_| {}
            }
            errdefer shaper_hb.releaseHbFace(hb_face);
            errdefer if (ft_face) |ff| ff.release();

            var cg_font: ?*anyopaque = null;
            if (comptime is_apple_ct) {
                const rel: usize = fi - start_fi;
                cg_font = ct_cgfonts[rel];
                ct_cgfonts[rel] = null;
            }
            errdefer if (comptime is_apple_ct) if (cg_font) |cg| types.zrCtReleaseRefFn(cg);

            var dw_blob: ?*win_dwrite.DwMemBlob = null;
            var dw_face: ?*anyopaque = null;
            if (comptime is_win_dwrite) {
                if (win_dwrite.DwMemBlob.createFromShared(self.gpa, backing)) |db| {
                    if (win_dwrite.createMemoryFontFace(db, fi)) |df| {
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

            if (shared_ttf == null and cg_font == null and dw_face == null and ft_face == null) {
                return error.InvalidFontData;
            }

            const owned_alias = try self.gpa.dupe(u8, fam);
            errdefer self.gpa.free(owned_alias);

            const stable_id = types.nextStableFontId();
            const entry_backing = backing.retain();
            var committed = false;
            errdefer if (!committed) entry_backing.release();

            self.mu.lock();
            self.fonts.append(self.gpa, .{
                .stable_id = stable_id,
                .alias = owned_alias,
                .weight = weight,
                .style = style,
                .face_index = fi,
                .backing = entry_backing,
                .shared_ttf = shared_ttf,
                .apple_cgfont = cg_font,
                .dw_blob = dw_blob,
                .dw_face = dw_face,
                .ft_face = ft_face,
                .hb_face = hb_face,
            }) catch |err| {
                self.mu.unlock();
                return err;
            };
            self.hb_mem_fonts.append(self.gpa, .{
                .stable_id = stable_id,
                .alias = owned_alias,
                .weight = weight,
                .style = style,
                .face_index = fi,
                .shared_ttf = shared_ttf,
                .apple_cgfont = cg_font,
                .dw_blob = dw_blob,
                .dw_face = dw_face,
                .ft_face = ft_face,
                .hb_face = hb_face,
            }) catch |err| {
                _ = self.fonts.pop();
                self.mu.unlock();
                return err;
            };
            committed = true;
            self.mu.unlock();

            if (fi == start_fi) {
                const n = @min(fam.len, resolved_family_buf.len);
                @memcpy(resolved_family_buf[0..n], fam[0..n]);
                first_resolved_len = n;
            }
        }
        return resolved_family_buf[0..first_resolved_len];
    }

    pub fn findAlias(
        self: *TypoContext,
        family: []const u8,
        req_weight: ir.FontWeight,
        req_style: ir.FontStyle,
    ) ?*const MemoryFontEntry {
        self.mu.lock();
        defer self.mu.unlock();
        var best: ?*const MemoryFontEntry = null;
        var best_score: u32 = std.math.maxInt(u32);
        var i = self.fonts.items.len;
        while (i > 0) {
            i -= 1;
            const entry = &self.fonts.items[i];
            if (std.ascii.eqlIgnoreCase(entry.alias, family)) {
                const score = shaper_hb.matchMemoryFontScore(entry.weight, entry.style, req_weight, req_style);
                if (score < best_score) {
                    best_score = score;
                    best = entry;
                    if (score == 0) return best;
                }
            }
        }
        return best;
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
    decorations: []DecorationRun = &.{},
    line_deco_metrics: []LineDecorationMetrics = &.{},
    line_lefts: []f32,
    retained_ct_fonts: []*anyopaque,
    retained_dw_faces: []*anyopaque,
    retained_dw_blobs: []*win_dwrite.DwMemBlob,
    retained_shared_ttfs: []*SharedFontBlob,
    retained_ft_faces: []*ft.FtFaceInstance = &.{},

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
        for (self.retained_ft_faces) |fi| fi.release();
        if (self.retained_ft_faces.len > 0) gpa.free(self.retained_ft_faces);
        if (self.retained_shared_ttfs.len > 0) gpa.free(self.retained_shared_ttfs);
        if (self.retained_dw_blobs.len > 0) gpa.free(self.retained_dw_blobs);
        if (self.retained_dw_faces.len > 0) gpa.free(self.retained_dw_faces);
        if (self.retained_ct_fonts.len > 0) gpa.free(self.retained_ct_fonts);
        if (self.line_lefts.len > 0) gpa.free(self.line_lefts);
        if (self.line_deco_metrics.len > 0) gpa.free(self.line_deco_metrics);
        if (self.decorations.len > 0) gpa.free(self.decorations);
        if (self.glyphs.len > 0) gpa.free(self.glyphs);
        gpa.destroy(self);
    }
};

fn lineDecoMetricsFromAtoms(
    baseline_y: f32,
    ascent: f32,
    fallback_font_size: f32,
    atoms_slice: []const ShapedAtom,
) LineDecorationMetrics {
    var best_sz: f32 = 0;
    var best_atom: ?ShapedAtom = null;
    for (atoms_slice) |at| {
        if (at.is_placeholder) continue;
        if (best_atom == null or at.font_size > best_sz) {
            best_sz = at.font_size;
            best_atom = at;
        }
    }
    if (best_atom) |dom| {
        const ul_off = if (dom.underline_offset > 0) dom.underline_offset else @max(1.5, dom.font_size * 0.14);
        const ul_th = @max(0.5, if (dom.underline_thickness > 0) dom.underline_thickness else @max(1.0, dom.font_size / 14.0));
        const st_off = if (dom.strikeout_offset > 0) dom.strikeout_offset else @max(1.0, dom.ascent * 0.38);
        const st_th = @max(0.5, if (dom.strikeout_thickness > 0) dom.strikeout_thickness else @max(1.0, dom.font_size / 14.0));
        return .{
            .baseline_y = baseline_y,
            .ascent = ascent,
            .underline_offset = ul_off,
            .underline_thickness = ul_th,
            .strikeout_offset = st_off,
            .strikeout_thickness = st_th,
        };
    }
    const dm = types.defaultDecorationMetrics(@max(1.0, fallback_font_size), ascent);
    return .{
        .baseline_y = baseline_y,
        .ascent = ascent,
        .underline_offset = dm.underline_offset,
        .underline_thickness = @max(0.5, dm.underline_thickness),
        .strikeout_offset = dm.strikeout_offset,
        .strikeout_thickness = @max(0.5, dm.strikeout_thickness),
    };
}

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
    para_style: ir.ParagraphStyle,
    span_ops: []const ir.SpanOp,
    full_text: []const u8,
    max_width: f32,
) !ir.Paragraph {
    const typo: *TypoContext = @ptrCast(@alignCast(raw_typo));
    const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);
    const resolved_base_dir = ir.resolveBaseDirection(para_style.base_direction, full_text);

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

    var ft_faces: std.ArrayListUnmanaged(*ft.FtFaceInstance) = .empty;
    errdefer {
        for (ft_faces.items) |fi| fi.release();
        ft_faces.deinit(gpa);
    }

    var atoms: std.ArrayListUnmanaged(ShapedAtom) = .empty;
    defer atoms.deinit(gpa);

    const gclusters = try unicode.computeClusters(gpa, full_text);
    defer gpa.free(gclusters);
    try atoms.ensureTotalCapacity(gpa, gclusters.len);

    var max_font_size: f32 = 14.0;
    var default_align: ir.TextAlign = para_style.text_align orelse .left;
    var default_style: ir.TextStyle = .{};
    var has_default_style = false;
    var text_pos: u32 = 0;

    if (comptime types.use_harfbuzz) {
        const bridge = typo.asBridge();
        try shaper_hb.shapeParagraph(
            gpa,
            &bridge,
            para_style,
            span_ops,
            full_text,
            gclusters,
            &ct_fonts,
            &dw_faces,
            &dw_blobs,
            &ft_faces,
            &atoms,
            &default_style,
            &default_align,
            &max_font_size,
        );
    } else {
        var style_stack: std.ArrayListUnmanaged(ir.TextStyle) = .empty;
        defer style_stack.deinit(gpa);

        for (span_ops) |op| {
            switch (op) {
                .push => |st| {
                    max_font_size = @max(max_font_size, @max(1.0, st.size));
                    if (!has_default_style and atoms.items.len == 0) {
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
                    const ph_start = @min(@as(usize, text_pos), full_text.len);
                    const ph_end = @min(ph_start + 3, full_text.len);
                    text_pos = @intCast(ph_end);
                    const pm = layout.placeholderLineMetrics(spec);
                    try atoms.append(gpa, .{
                        .source = .{ .fallback_cp = 0xFFFC },
                        .glyph_id = 0,
                        .is_color = false,
                        .utf8_start = @intCast(ph_start),
                        .utf8_end = @intCast(ph_end),
                        .advance = @max(0.0, spec.width),
                        .y_offset = 0,
                        .ascent = pm.ascent,
                        .descent = pm.descent,
                        .line_height = pm.line_height,
                        .font_size = @max(1.0, st.size),
                        .color = st.color,
                        .text_align = st.text_align,
                        .is_newline = false,
                        .is_space = false,
                        .can_break_before = atoms.items.len > 0 and !atoms.items[atoms.items.len - 1].is_newline,
                        .is_placeholder = true,
                        .placeholder_spec = spec,
                    });
                },
                .text => |sl| {
                    const st = if (style_stack.items.len > 0) style_stack.items[style_stack.items.len - 1] else default_style;
                    const end_b = @min(@as(usize, sl.start) + @as(usize, sl.len), full_text.len);
                    text_pos = @max(text_pos, @as(u32, @intCast(end_b)));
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
    }

    // Align UAX #14 break points, word_spacing, and cluster-atomic letter_spacing (skipping cursive scripts).
    if (gclusters.len > 0 and atoms.items.len > 0) {
        var gc_idx: usize = 0;
        var ai: usize = 0;
        while (ai < atoms.items.len) {
            if (atoms.items[ai].is_newline) {
                atoms.items[ai].can_break_before = false;
                ai += 1;
                continue;
            }
            if (atoms.items[ai].is_placeholder) {
                atoms.items[ai].can_break_before = (ai > 0 and !atoms.items[ai - 1].is_newline);
                ai += 1;
                continue;
            }
            while (gc_idx > 0 and gclusters[gc_idx].start > atoms.items[ai].utf8_start) gc_idx -= 1;
            while (gc_idx + 1 < gclusters.len and gclusters[gc_idx].end <= atoms.items[ai].utf8_start) gc_idx += 1;
            const gc = gclusters[gc_idx];
            const cluster_end_byte = @max(gc.end, atoms.items[ai].utf8_end);

            var c_end = ai + 1;
            while (c_end < atoms.items.len and
                !atoms.items[c_end].is_newline and
                !atoms.items[c_end].is_placeholder and
                atoms.items[c_end].utf8_start < cluster_end_byte)
            {
                c_end += 1;
            }

            for (atoms.items[ai..c_end], 0..) |*at, off_in_c| {
                at.can_break_before = (off_in_c == 0) and
                    (at.utf8_start == gc.start) and
                    (gc.break_before == .allowed);
            }

            const first_at = &atoms.items[ai];
            const s_start = @min(@as(usize, first_at.utf8_start), full_text.len);
            const s_end = @min(@as(usize, cluster_end_byte), full_text.len);
            const cp = if (s_end > s_start) unicode.decodeUtf8Next(full_text[s_start..s_end], 0).cp else ' ';

            if ((cp == ' ' or cp == 0x00A0) and first_at.style_word_spacing != 0) {
                first_at.advance = @max(0.0, first_at.advance + first_at.style_word_spacing);
            }

            if (@abs(first_at.style_letter_spacing) > 1e-3 and !layout.isCursiveScript(cp)) {
                const ls = first_at.style_letter_spacing;
                if (ls > 0) {
                    const last_at = &atoms.items[c_end - 1];
                    last_at.advance += ls;
                    last_at.applied_letter_spacing = ls;
                } else {
                    var target_idx: usize = c_end;
                    while (target_idx > ai) {
                        target_idx -= 1;
                        if (atoms.items[target_idx].advance > 0 or target_idx == ai) {
                            const target = &atoms.items[target_idx];
                            const old_adv = target.advance;
                            const new_adv = @max(0.0, old_adv + ls);
                            target.advance = new_adv;
                            target.applied_letter_spacing = new_adv - old_adv;
                            break;
                        }
                    }
                }
            }
            ai = c_end;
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
    var placeholders_list: std.ArrayListUnmanaged(ir.PlaceholderBox) = .empty;
    defer placeholders_list.deinit(gpa);
    var decorations_list: std.ArrayListUnmanaged(DecorationRun) = .empty;
    defer decorations_list.deinit(gpa);
    var line_deco_list: std.ArrayListUnmanaged(LineDecorationMetrics) = .empty;
    defer line_deco_list.deinit(gpa);
    var line_lefts_list: std.ArrayListUnmanaged(f32) = .empty;
    defer line_lefts_list.deinit(gpa);
    var glyphs_list: std.ArrayListUnmanaged(PositionedGlyph) = .empty;
    defer glyphs_list.deinit(gpa);
    try clusters_list.ensureTotalCapacity(gpa, gclusters.len);
    try glyphs_list.ensureTotalCapacity(gpa, atoms.items.len);

    var max_intrinsic: f32 = 0;
    var min_intrinsic: f32 = 0;
    var para_intr_acc: f32 = 0;
    var word_acc: f32 = 0;
    var last_vis_ls: f32 = 0;
    for (atoms.items) |at| {
        if (at.is_newline) {
            max_intrinsic = @max(max_intrinsic, @max(0.0, para_intr_acc - last_vis_ls));
            min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));
            para_intr_acc = 0;
            word_acc = 0;
            last_vis_ls = 0;
        } else {
            para_intr_acc += at.advance;
            if (at.can_break_before) {
                min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));
                word_acc = 0;
            }
            if (!at.is_space) {
                word_acc += at.advance;
                last_vis_ls = at.applied_letter_spacing;
            } else {
                last_vis_ls = 0;
            }
        }
    }
    max_intrinsic = @max(max_intrinsic, @max(0.0, para_intr_acc - last_vis_ls));
    min_intrinsic = @max(min_intrinsic, @max(0.0, word_acc - last_vis_ls));

    var y_cursor: f32 = 0;
    var longest_line: f32 = 0;
    var first_baseline: f32 = def_base;
    var did_exceed_max_lines = false;
    var ellipsis_atoms: std.ArrayListUnmanaged(ShapedAtom) = .empty;
    defer ellipsis_atoms.deinit(gpa);
    var line_vis_atoms: std.ArrayListUnmanaged(ShapedAtom) = .empty;
    defer line_vis_atoms.deinit(gpa);

    // Line-break atoms into wrapped visual lines.
    var gc_scan: usize = 0;
    var line_gc_hint: usize = 0;
    var idx: usize = 0;
    while (idx < atoms.items.len) {
        const cur_li: u32 = @intCast(lines_list.items.len);
        const on_last_allowed_line = if (para_style.max_lines) |ml| (ml > 0 and cur_li + 1 == ml) else false;

        if (atoms.items[idx].is_newline) {
            const nl = atoms.items[idx];
            const b_pos = nl.utf8_start;
            const lh = nl.line_height;
            const bl = nl.ascent;
            if (cur_li == 0) first_baseline = bl;

            const truncated_empty = on_last_allowed_line and (idx + 1 < atoms.items.len);
            var ell_w: f32 = 0;
            ellipsis_atoms.clearRetainingCapacity();
            if (truncated_empty) {
                did_exceed_max_lines = true;
                if (para_style.ellipsis.len > 0) {
                    var ell_st = default_style;
                    if (ell_st.locale.len == 0) ell_st.locale = para_style.locale;
                    ell_st.letter_spacing = 0;
                    ell_st.word_spacing = 0;
                    if (comptime types.use_harfbuzz) {
                        const bridge = typo.asBridge();
                        try shaper_hb.shapeStandaloneText(
                            gpa,
                            &bridge,
                            ell_st,
                            resolved_base_dir,
                            para_style.ellipsis,
                            &ct_fonts,
                            &dw_faces,
                            &dw_blobs,
                            &ft_faces,
                            &ellipsis_atoms,
                        );
                    } else {
                        try shapeLineSegment(
                            gpa,
                            typo,
                            typo.findAlias(ell_st.family, ell_st.weight, ell_st.style),
                            ell_st,
                            @max(1.0, ell_st.size),
                            @max(1.0, ell_st.line_height_multiplier),
                            para_style.ellipsis,
                            0,
                            @intCast(para_style.ellipsis.len),
                            &ct_fonts,
                            &dw_faces,
                            &dw_blobs,
                            &shared_ttfs,
                            &ellipsis_atoms,
                        );
                    }
                    for (ellipsis_atoms.items) |ea| ell_w += ea.advance;
                    var pen_x: f32 = 0;
                    for (ellipsis_atoms.items) |ea| {
                        try glyphs_list.append(gpa, .{
                            .source = ea.source,
                            .glyph_id = ea.glyph_id,
                            .is_color = ea.is_color,
                            .line_idx = cur_li,
                            .utf8_start = @intCast(b_pos),
                            .utf8_end = @intCast(b_pos),
                            .x = pen_x + ea.x_offset,
                            .baseline_y = y_cursor + bl + ea.y_offset,
                            .advance = ea.advance,
                            .font_size = ea.font_size,
                            .color = ea.color,
                        });
                        pen_x += ea.advance;
                    }
                    try layout.coalesceLineDecorations(gpa, &decorations_list, cur_li, 0, y_cursor + bl, nl.ascent, &.{}, ellipsis_atoms.items);
                }
            }

            try layout.appendLineClustersFromAtomsWithHint(gpa, &clusters_list, gclusters, cur_li, ell_w, &.{}, &.{}, nl, &line_gc_hint);
            try lines_list.append(gpa, .{
                .start_byte = b_pos,
                .end_byte = b_pos,
                .left = 0,
                .width = ell_w,
                .height = lh,
                .baseline = bl,
                .ascent = nl.ascent,
                .descent = nl.descent,
                .is_hard_break = !truncated_empty,
            });
            try line_lefts_list.append(gpa, 0);
            try line_deco_list.append(
                gpa,
                lineDecoMetricsFromAtoms(
                    y_cursor + bl,
                    nl.ascent,
                    nl.font_size,
                    if (ellipsis_atoms.items.len > 0) ellipsis_atoms.items else (&nl)[0..1],
                ),
            );
            longest_line = @max(longest_line, ell_w);
            y_cursor += lh;
            idx += 1;
            if (truncated_empty) break;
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
                try line_deco_list.append(
                    gpa,
                    lineDecoMetricsFromAtoms(y_cursor + bl, nl.ascent, nl.font_size, (&nl)[0..1]),
                );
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
            const at_cluster_start = blk: {
                if (at.is_placeholder or gclusters.len == 0) break :blk true;
                while (gc_scan > 0 and gclusters[gc_scan].start > at.utf8_start) gc_scan -= 1;
                while (gc_scan + 1 < gclusters.len and gclusters[gc_scan].end <= at.utf8_start) gc_scan += 1;
                break :blk (at.utf8_start == gclusters[gc_scan].start) and
                    (line_atom_end == line_atom_start or atoms.items[line_atom_end - 1].utf8_start < gclusters[gc_scan].start or atoms.items[line_atom_end - 1].is_placeholder);
            };
            const fit_adv = at.advance - at.applied_letter_spacing;
            if (line_atom_end > line_atom_start and at_cluster_start and accum_w + fit_adv > wrap_limit and !at.is_space) {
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

        const ended_by_hard_break = (line_atom_end < atoms.items.len and atoms.items[line_atom_end].is_newline);
        const has_more_after = if (ended_by_hard_break)
            (line_atom_end + 1 < atoms.items.len)
        else
            (line_atom_end < atoms.items.len);

        var line_truncated = false;
        var ell_w: f32 = 0;
        ellipsis_atoms.clearRetainingCapacity();
        if (on_last_allowed_line and has_more_after) {
            did_exceed_max_lines = true;
            line_truncated = true;
            if (para_style.ellipsis.len > 0) {
                var ell_st = default_style;
                if (visible_end > line_atom_start) {
                    const last_a = atoms.items[visible_end - 1];
                    ell_st.size = last_a.font_size;
                    ell_st.color = last_a.color;
                    ell_st.decoration = last_a.decoration;
                    ell_st.decoration_style = last_a.decoration_style;
                    ell_st.decoration_color = last_a.decoration_color;
                    ell_st.decoration_thickness_multiplier = last_a.decoration_thickness_mult;
                }
                if (ell_st.locale.len == 0) ell_st.locale = para_style.locale;
                ell_st.letter_spacing = 0;
                ell_st.word_spacing = 0;
                if (comptime types.use_harfbuzz) {
                    const bridge = typo.asBridge();
                    try shaper_hb.shapeStandaloneText(
                        gpa,
                        &bridge,
                        ell_st,
                        resolved_base_dir,
                        para_style.ellipsis,
                        &ct_fonts,
                        &dw_faces,
                        &dw_blobs,
                        &ft_faces,
                        &ellipsis_atoms,
                    );
                } else {
                    try shapeLineSegment(
                        gpa,
                        typo,
                        typo.findAlias(ell_st.family, ell_st.weight, ell_st.style),
                        ell_st,
                        @max(1.0, ell_st.size),
                        @max(1.0, ell_st.line_height_multiplier),
                        para_style.ellipsis,
                        0,
                        @intCast(para_style.ellipsis.len),
                        &ct_fonts,
                        &dw_faces,
                        &dw_blobs,
                        &shared_ttfs,
                        &ellipsis_atoms,
                    );
                }
                for (ellipsis_atoms.items) |ea| ell_w += ea.advance;
            }
            while (visible_end > line_atom_start) {
                const tail_ls = atoms.items[visible_end - 1].applied_letter_spacing;
                if (@max(0.0, accum_w - tail_ls) + ell_w <= wrap_limit) break;
                // Step back one full grapheme cluster so combining marks aren't split.
                var step_gc_end: u32 = atoms.items[visible_end - 1].utf8_start;
                if (gclusters.len > 0 and !atoms.items[visible_end - 1].is_placeholder) {
                    while (gc_scan > 0 and gclusters[gc_scan].start > atoms.items[visible_end - 1].utf8_start) gc_scan -= 1;
                    while (gc_scan + 1 < gclusters.len and gclusters[gc_scan].end <= atoms.items[visible_end - 1].utf8_start) gc_scan += 1;
                    step_gc_end = gclusters[gc_scan].start;
                }
                while (visible_end > line_atom_start and
                    atoms.items[visible_end - 1].utf8_start >= step_gc_end)
                {
                    visible_end -= 1;
                    accum_w = @max(0.0, accum_w - atoms.items[visible_end].advance);
                    if (atoms.items[visible_end].is_placeholder) break;
                }
            }
            while (visible_end > line_atom_start and atoms.items[visible_end - 1].is_space) {
                visible_end -= 1;
                accum_w = @max(0.0, accum_w - atoms.items[visible_end].advance);
            }
            if (comptime types.use_harfbuzz) {
                const bridge = typo.asBridge();
                try shaper_hb.reshapeTruncatedCursiveTail(
                    gpa,
                    &bridge,
                    &atoms,
                    line_atom_start,
                    &visible_end,
                    &accum_w,
                    full_text,
                    span_ops,
                    resolved_base_dir,
                    para_style.locale,
                    &ct_fonts,
                    &dw_faces,
                    &dw_blobs,
                    &ft_faces,
                );
            }
            line_atom_end = visible_end;
        }

        // Trim trailing letter_spacing from the last visible non-placeholder atom on the line.
        if (visible_end > line_atom_start) {
            const last_vis = &atoms.items[visible_end - 1];
            if (last_vis.applied_letter_spacing != 0) {
                const old_adv = last_vis.advance;
                last_vis.advance = @max(0.0, old_adv - last_vis.applied_letter_spacing);
                accum_w = @max(0.0, accum_w - (old_adv - last_vis.advance));
                last_vis.applied_letter_spacing = 0;
            }
        }
        accum_w += ell_w;

        var max_asc: f32 = 0;
        var max_desc: f32 = 0;
        var max_lh: f32 = 0;
        var line_style_align = default_style.text_align;
        for (atoms.items[line_atom_start..line_atom_end]) |at| {
            max_asc = @max(max_asc, at.ascent);
            max_desc = @max(max_desc, at.descent);
            max_lh = @max(max_lh, at.line_height);
            line_style_align = at.text_align;
        }
        if (max_lh <= 0) max_lh = def_line_h;
        if (max_asc <= 0) max_asc = def_base;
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
        if (can_justify and visible_end > line_atom_start + 1) {
            const slack = max_width - accum_w;
            var space_count: usize = 0;
            for (atoms.items[line_atom_start + 1 .. visible_end]) |at| {
                if (at.is_space) space_count += 1;
            }
            if (space_count > 0) {
                const per = slack / @as(f32, @floatFromInt(space_count));
                for (atoms.items[line_atom_start + 1 .. visible_end]) |*at| {
                    if (at.is_space) at.advance += per;
                }
                accum_w = max_width;
                justified = true;
            } else {
                var cjk_gaps: usize = 0;
                var ai_idx: usize = line_atom_start + 1;
                while (ai_idx < visible_end) : (ai_idx += 1) {
                    const prev_a = atoms.items[ai_idx - 1];
                    const cur_a = atoms.items[ai_idx];
                    if (cur_a.can_break_before) {
                        const p_cp = if (prev_a.utf8_end > prev_a.utf8_start and prev_a.utf8_end <= full_text.len)
                            unicode.decodeUtf8Next(full_text[prev_a.utf8_start..prev_a.utf8_end], 0).cp
                        else
                            0;
                        const c_cp = if (cur_a.utf8_end > cur_a.utf8_start and cur_a.utf8_end <= full_text.len)
                            unicode.decodeUtf8Next(full_text[cur_a.utf8_start..cur_a.utf8_end], 0).cp
                        else
                            0;
                        if (unicode.isCjkIdeographOrBreakable(p_cp) or unicode.isCjkIdeographOrBreakable(c_cp)) {
                            cjk_gaps += 1;
                        }
                    }
                }
                if (cjk_gaps > 0) {
                    const per = slack / @as(f32, @floatFromInt(cjk_gaps));
                    ai_idx = line_atom_start + 1;
                    while (ai_idx < visible_end) : (ai_idx += 1) {
                        const prev_a = atoms.items[ai_idx - 1];
                        const cur_a = atoms.items[ai_idx];
                        if (cur_a.can_break_before) {
                            const p_cp = if (prev_a.utf8_end > prev_a.utf8_start and prev_a.utf8_end <= full_text.len)
                                unicode.decodeUtf8Next(full_text[prev_a.utf8_start..prev_a.utf8_end], 0).cp
                            else
                                0;
                            const c_cp = if (cur_a.utf8_end > cur_a.utf8_start and cur_a.utf8_end <= full_text.len)
                                unicode.decodeUtf8Next(full_text[cur_a.utf8_start..cur_a.utf8_end], 0).cp
                            else
                                0;
                            if (unicode.isCjkIdeographOrBreakable(p_cp) or unicode.isCjkIdeographOrBreakable(c_cp)) {
                                atoms.items[ai_idx - 1].advance += per;
                            }
                        }
                    }
                    accum_w = max_width;
                    justified = true;
                }
            }
        }

        const container_w = if (std.math.isFinite(max_width) and max_width > 0) max_width else accum_w;
        const line_left = layout.resolveLineLeft(eff_align, resolved_base_dir, container_w, accum_w, justified);
        const ell_byte: u32 = if (visible_end > line_atom_start) atoms.items[visible_end - 1].utf8_end else atoms.items[line_atom_start].utf8_start;

        // Append ellipsis at the logical end before UAX #9 L2 reordering so RTL lines place it visually leftmost.
        const vis_slice: []ShapedAtom = blk: {
            if (line_truncated and ellipsis_atoms.items.len > 0) {
                line_vis_atoms.clearRetainingCapacity();
                try line_vis_atoms.appendSlice(gpa, atoms.items[line_atom_start..visible_end]);
                const ell_lvl: u8 = if (resolved_base_dir == .rtl) 1 else 0;
                for (ellipsis_atoms.items) |ea| {
                    var copy = ea;
                    copy.utf8_start = ell_byte;
                    copy.utf8_end = ell_byte;
                    copy.bidi_level = ell_lvl;
                    copy.is_ellipsis = true;
                    try line_vis_atoms.append(gpa, copy);
                }
                break :blk line_vis_atoms.items;
            }
            break :blk atoms.items[line_atom_start..visible_end];
        };

        const has_bidi_line = try shaper_hb.reorderLineVisual(gpa, vis_slice, resolved_base_dir);

        var pen_x = line_left;
        for (vis_slice) |*at| {
            if (at.is_placeholder) {
                const ph_idx: u16 = @intCast(placeholders_list.items.len);
                at.placeholder_idx = ph_idx;
                const ph_y = layout.computePlaceholderVertical(at.placeholder_spec, y_cursor, max_lh, baseline_in_line);
                try placeholders_list.append(gpa, .{
                    .id = at.placeholder_spec.id,
                    .byte_offset = at.utf8_start,
                    .line_idx = line_idx,
                    .rect = .{
                        .x = pen_x,
                        .y = ph_y,
                        .w = @max(0.0, at.placeholder_spec.width),
                        .h = @max(0.0, at.placeholder_spec.height),
                    },
                    .baseline_y = y_cursor + baseline_in_line,
                });
                pen_x += at.advance;
                continue;
            }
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

        try layout.coalesceLineDecorations(
            gpa,
            &decorations_list,
            line_idx,
            line_left,
            y_cursor + baseline_in_line,
            max_asc,
            vis_slice,
            &.{},
        );

        const hb_atom: ?ShapedAtom = if (ended_by_hard_break and !line_truncated) atoms.items[line_atom_end] else null;
        if (has_bidi_line) {
            try shaper_hb.appendVisualLineClusters(
                gpa,
                &clusters_list,
                gclusters,
                line_idx,
                line_left,
                vis_slice,
                if (line_truncated) &.{} else atoms.items[visible_end..line_atom_end],
                hb_atom,
            );
        } else {
            try layout.appendLineClustersFromAtomsWithHint(
                gpa,
                &clusters_list,
                gclusters,
                line_idx,
                line_left,
                vis_slice,
                if (line_truncated) &.{} else atoms.items[visible_end..line_atom_end],
                hb_atom,
                &line_gc_hint,
            );
        }

        var byte_start: usize = atoms.items[line_atom_start].utf8_start;
        var byte_end: usize = byte_start;
        if (visible_end > line_atom_start) {
            byte_start = std.math.maxInt(usize);
            byte_end = 0;
            for (atoms.items[line_atom_start..visible_end]) |a| {
                byte_start = @min(byte_start, a.utf8_start);
                byte_end = @max(byte_end, a.utf8_end);
            }
        }
        if (!line_truncated and ended_by_hard_break) {
            byte_end = @max(byte_end, atoms.items[line_atom_end].utf8_start);
        } else if (!line_truncated and line_atom_end > visible_end) {
            for (atoms.items[visible_end..line_atom_end]) |a| {
                byte_start = @min(byte_start, a.utf8_start);
                byte_end = @max(byte_end, a.utf8_end);
            }
        }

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
        try line_lefts_list.append(gpa, line_left);
        try line_deco_list.append(
            gpa,
            lineDecoMetricsFromAtoms(y_cursor + baseline_in_line, max_asc, def_font_sz, vis_slice),
        );
        y_cursor += max_lh;

        if (line_truncated) break;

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
                try line_deco_list.append(
                    gpa,
                    lineDecoMetricsFromAtoms(
                        y_cursor + baseline_in_line,
                        max_asc,
                        def_font_sz,
                        atoms.items[line_atom_end .. line_atom_end + 1],
                    ),
                );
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
        try line_deco_list.append(
            gpa,
            lineDecoMetricsFromAtoms(def_base, def_base, def_font_sz, &.{}),
        );
        y_cursor = def_line_h;
    }

    std.debug.assert(line_deco_list.items.len == lines_list.items.len);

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
    const owned_placeholders = try placeholders_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_placeholders);
    const owned_lefts = try line_lefts_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_lefts);
    const owned_line_decos = try line_deco_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_line_decos);
    const owned_decorations = try decorations_list.toOwnedSlice(gpa);
    errdefer gpa.free(owned_decorations);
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
    errdefer {
        for (owned_shared_ttfs) |sb| sb.release();
        gpa.free(owned_shared_ttfs);
    }
    const owned_ft_faces = try ft_faces.toOwnedSlice(gpa);

    np.* = .{
        .gpa = gpa,
        .glyphs = owned_glyphs,
        .decorations = owned_decorations,
        .line_deco_metrics = owned_line_decos,
        .line_lefts = owned_lefts,
        .retained_ct_fonts = owned_ct_fonts,
        .retained_dw_faces = owned_dw_faces,
        .retained_dw_blobs = owned_dw_blobs,
        .retained_shared_ttfs = owned_shared_ttfs,
        .retained_ft_faces = owned_ft_faces,
    };

    inner.* = .{
        .gpa = gpa,
        .text = owned_text,
        .lines = owned_lines,
        .clusters = owned_clusters,
        .placeholders = owned_placeholders,
        .base_direction = resolved_base_dir,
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
            .did_exceed_max_lines = did_exceed_max_lines,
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
    const mem_entry = typo.findAlias(st.family, st.weight, st.style);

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
            const ct_dec = types.ctFontDecorationMetrics(bct, safe_size, asc);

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
                    .style_letter_spacing = st.letter_spacing,
                    .style_word_spacing = st.word_spacing,
                    .decoration = st.decoration,
                    .decoration_style = st.decoration_style,
                    .decoration_color = st.decoration_color orelse st.color,
                    .decoration_thickness_mult = st.decoration_thickness_multiplier,
                    .underline_offset = ct_dec.underline_offset,
                    .underline_thickness = ct_dec.underline_thickness,
                    .strikeout_offset = ct_dec.strikeout_offset,
                    .strikeout_thickness = ct_dec.strikeout_thickness,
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
            const ttf_dec = cb.ttf.decorationMetrics(safe_size, asc);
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
                .style_letter_spacing = st.letter_spacing,
                .style_word_spacing = st.word_spacing,
                .decoration = st.decoration,
                .decoration_style = st.decoration_style,
                .decoration_color = st.decoration_color orelse st.color,
                .decoration_thickness_mult = st.decoration_thickness_multiplier,
                .underline_offset = ttf_dec.underline_offset,
                .underline_thickness = ttf_dec.underline_thickness,
                .strikeout_offset = ttf_dec.strikeout_offset,
                .strikeout_thickness = ttf_dec.strikeout_thickness,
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
        const fb_dec = types.defaultDecorationMetrics(safe_size, asc);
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
            .style_letter_spacing = st.letter_spacing,
            .style_word_spacing = st.word_spacing,
            .decoration = st.decoration,
            .decoration_style = st.decoration_style,
            .decoration_color = st.decoration_color orelse st.color,
            .decoration_thickness_mult = st.decoration_thickness_multiplier,
            .underline_offset = fb_dec.underline_offset,
            .underline_thickness = fb_dec.underline_thickness,
            .strikeout_offset = fb_dec.strikeout_offset,
            .strikeout_thickness = fb_dec.strikeout_thickness,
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
        if (local_x >= g.x and local_x < g.x + g.advance) {
            const hit = if (local_x < g.x + g.advance * 0.5) g.utf8_start else g.utf8_end;
            return std.math.clamp(@as(usize, hit), lm.start_byte, lm.end_byte);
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
        if (paragraphBuild(failing.allocator(), ctx, .{}, &spans, "AAA\nAAA", 120.0)) |p_val| {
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
    var para = try paragraphBuild(gpa, ctx, .{}, &spans, "AA", 100.0);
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

test "PR-2 rich-text: decoration coalescing, letter/word spacing, cursive protection, two-tier justify, max_lines+ellipsis, placeholders, OOM" {
    const gpa = std.testing.allocator;
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "RichTri");

    // 1. Coalescing across font fallback switch + pure whitespace decoration + letter_spacing right-align trim
    {
        const text = "AA 世界";
        const spans = [_]ir.SpanOp{
            .{ .push = .{
                .family = "RichTri",
                .size = 20,
                .text_align = .right,
                .letter_spacing = 4.0,
                .decoration = .{ .underline = true },
                .decoration_style = .wavy,
                .decoration_color = geom.Color.rgba(0.9, 0.1, 0.1, 1.0),
            } },
            .{ .text = .{ .start = 0, .len = @intCast(text.len) } },
            .pop,
        };
        var para = try paragraphBuild(gpa, ctx, .{}, &spans, text, 200.0);
        defer para.release();
        const pi = para.inner.?;
        const np: *const NativeParagraph = @ptrCast(@alignCast(pi.native_para.?));
        try std.testing.expectEqual(@as(usize, 1), np.decorations.len);
        try std.testing.expectEqual(DecorationKind.underline, np.decorations[0].kind);
        try std.testing.expectEqual(ir.TextDecorationStyle.wavy, np.decorations[0].style);
        // Right-aligned line must flush against max_width (200.0) without trailing letter_spacing offset.
        const lm = para.lines()[0];
        try std.testing.expectApproxEqAbs(@as(f32, 200.0), lm.left + lm.width, 1e-3);
    }

    // 2. Cursive Arabic script skips letter_spacing
    {
        const ar_text = "\u{0639}\u{0631}\u{0628}";
        const spans_0 = [_]ir.SpanOp{
            .{ .push = .{ .family = "RichTri", .size = 16, .letter_spacing = 0.0 } },
            .{ .text = .{ .start = 0, .len = @intCast(ar_text.len) } },
            .pop,
        };
        const spans_ls = [_]ir.SpanOp{
            .{ .push = .{ .family = "RichTri", .size = 16, .letter_spacing = 8.0 } },
            .{ .text = .{ .start = 0, .len = @intCast(ar_text.len) } },
            .pop,
        };
        var p0 = try paragraphBuild(gpa, ctx, .{}, &spans_0, ar_text, 400.0);
        defer p0.release();
        var p_ls = try paragraphBuild(gpa, ctx, .{}, &spans_ls, ar_text, 400.0);
        defer p_ls.release();
        try std.testing.expectApproxEqAbs(p0.lines()[0].width, p_ls.lines()[0].width, 1e-3);
    }

    // 3. Two-tier justify (Latin spaces + pure CJK zero-space)
    {
        const latin = "AA AA AA AA";
        const spans_lat = [_]ir.SpanOp{
            .{ .push = .{ .family = "RichTri", .size = 16, .text_align = .justify } },
            .{ .text = .{ .start = 0, .len = @intCast(latin.len) } },
            .pop,
        };
        var p_lat = try paragraphBuild(gpa, ctx, .{ .text_align = .justify }, &spans_lat, latin, 85.0);
        defer p_lat.release();
        try std.testing.expect(p_lat.lines().len >= 2);
        try std.testing.expectApproxEqAbs(@as(f32, 85.0), p_lat.lines()[0].width, 1e-3);
        try std.testing.expect(p_lat.lines()[p_lat.lines().len - 1].width < 85.0);

        const cjk = "你好世界测试文本";
        const spans_cjk = [_]ir.SpanOp{
            .{ .push = .{ .family = "RichTri", .size = 16, .text_align = .justify } },
            .{ .text = .{ .start = 0, .len = @intCast(cjk.len) } },
            .pop,
        };
        var p_cjk = try paragraphBuild(gpa, ctx, .{ .text_align = .justify }, &spans_cjk, cjk, 90.0);
        defer p_cjk.release();
        try std.testing.expect(p_cjk.lines().len >= 2);
        try std.testing.expectApproxEqAbs(@as(f32, 90.0), p_cjk.lines()[0].width, 1e-3);
    }

    // 4. max_lines + ellipsis + InlinePlaceholder + FailingAllocator sweep
    {
        const text = "AA\xEF\xBF\xBCAA AA AA AA";
        const spans = [_]ir.SpanOp{
            .{ .push = .{ .family = "RichTri", .size = 16 } },
            .{ .text = .{ .start = 0, .len = 2 } },
            .{ .placeholder = .{ .id = 11, .width = 22.0, .height = 18.0, .alignment = .middle } },
            .{ .text = .{ .start = 5, .len = @intCast(text.len - 5) } },
            .pop,
        };
        const pstyle = ir.ParagraphStyle{ .max_lines = 2, .ellipsis = "…" };

        var fail_at: usize = 0;
        var saw_ok = false;
        while (fail_at < 96) : (fail_at += 1) {
            var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
            if (paragraphBuild(failing.allocator(), ctx, pstyle, &spans, text, 50.0)) |p_val| {
                var p = p_val;
                defer p.release();
                try std.testing.expect(p.metrics().did_exceed_max_lines);
                try std.testing.expectEqual(@as(u32, 2), p.metrics().line_count);
                try std.testing.expectEqual(@as(usize, 1), p.placeholderRects().len);
                try std.testing.expectEqual(@as(u32, 11), p.placeholderRects()[0].id);
                saw_ok = true;
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
            }
        }
        try std.testing.expect(saw_ok);
    }
}

test "PR-3: multithreaded concurrent paragraphBuild sharing one TypoContext and SFNT/varfont hash checks" {
    const gpa = std.testing.allocator;

    // 1. Verify SFNT header discrimination (.otf accepted by looksLikeSfntHeader, rejected by looksLikeTrueTypeHeader)
    const otto_hdr = "OTTO\x00\x01\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00";
    try std.testing.expect(TtfFont.looksLikeSfntHeader(otto_hdr));
    try std.testing.expect(!TtfFont.looksLikeTrueTypeHeader(otto_hdr));

    // 2. Verify stable font_id variation hash collision-freedom and canonical axis ordering
    const h200 = types.computeFontHash(42, 0, &.{.{ .tag = "wght".*, .value = 200.0 }});
    const h800 = types.computeFontHash(42, 0, &.{.{ .tag = "wght".*, .value = 800.0 }});
    try std.testing.expect(h200 != h800);
    const h_ab = types.computeFontHash(42, 0, &.{
        .{ .tag = "wght".*, .value = 600.0 },
        .{ .tag = "wdth".*, .value = 85.0 },
    });
    const h_ba = types.computeFontHash(42, 0, &.{
        .{ .tag = "wdth".*, .value = 85.0 },
        .{ .tag = "wght".*, .value = 600.0 },
    });
    try std.testing.expectEqual(h_ab, h_ba);

    // 3. Multithreaded concurrent paragraphBuild stress test on one shared *TypoContext
    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "MtTri");

    const Worker = struct {
        ctx: *TypoContext,
        failed: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            const alloc = std.testing.allocator;
            const text = "AA Hello العالم 世界\xEF\xBF\xBCAA AA\nLine2 العربية";
            const ph_pos = std.mem.indexOf(u8, text, "\xEF\xBF\xBC").?;
            const spans = [_]ir.SpanOp{
                .{ .push = .{
                    .family = "MtTri",
                    .size = 18.0,
                    .letter_spacing = 1.5,
                    .decoration = .{ .underline = true },
                } },
                .{ .text = .{ .start = 0, .len = @intCast(ph_pos) } },
                .{ .placeholder = .{ .id = 7, .width = 16.0, .height = 14.0 } },
                .{ .text = .{ .start = @intCast(ph_pos + 3), .len = @intCast(text.len - (ph_pos + 3)) } },
                .pop,
            };
            const pstyle = ir.ParagraphStyle{ .max_lines = 2, .ellipsis = "…", .base_direction = .auto };
            var iter: usize = 0;
            while (iter < 24) : (iter += 1) {
                var para = paragraphBuild(alloc, self.ctx, pstyle, &spans, text, 140.0) catch {
                    self.failed.store(true, .release);
                    return;
                };
                defer para.release();
                if (para.lines().len == 0 or para.metrics().longest_line_width <= 0) {
                    self.failed.store(true, .release);
                    return;
                }
            }
        }
    };

    var w = Worker{ .ctx = ctx };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Worker.run, .{&w});
    }
    for (&threads) |t| t.join();
    try std.testing.expect(!w.failed.load(.acquire));
}

test "PR-3: HarfBuzz + SheenBidi BiDi, OTF CFF, variable font wght sync, and FailingAllocator OOM sweep" {
    if (comptime !types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "HbTri");

    // 1. FailingAllocator OOM sweep across HarfBuzz + SheenBidi pipeline (0 leaks)
    {
        const text = "AA Hello العالم\xEF\xBF\xBCAA AA";
        const ph_pos = std.mem.indexOf(u8, text, "\xEF\xBF\xBC").?;
        const spans = [_]ir.SpanOp{
            .{ .push = .{ .family = "HbTri", .size = 16.0, .decoration = .{ .underline = true } } },
            .{ .text = .{ .start = 0, .len = @intCast(ph_pos) } },
            .{ .placeholder = .{ .id = 3, .width = 14.0, .height = 12.0 } },
            .{ .text = .{ .start = @intCast(ph_pos + 3), .len = @intCast(text.len - (ph_pos + 3)) } },
            .pop,
        };
        const pstyle = ir.ParagraphStyle{ .max_lines = 1, .ellipsis = "…" };

        var fail_at: usize = 0;
        var saw_ok = false;
        while (fail_at < 160) : (fail_at += 1) {
            var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
            if (paragraphBuild(failing.allocator(), ctx, pstyle, &spans, text, 90.0)) |p_val| {
                var p = p_val;
                defer p.release();
                try std.testing.expectEqual(@as(u32, 1), p.metrics().line_count);
                saw_ok = true;
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
            }
        }
        try std.testing.expect(saw_ok);
    }

    // 2. OTF ('OTTO') CFF + Variable Font (wght 200 vs 800) sync & GlyphAtlas verification when present on POSIX host
    if (comptime ttf.is_posix_fs) {
        const readMaxFile = struct {
            fn load(alloc: std.mem.Allocator, path: []const u8) ?[]u8 {
                const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return null;
                defer std.Io.Threaded.closeFd(fd);
                var buf: std.ArrayListUnmanaged(u8) = .empty;
                var tmp: [32768]u8 = undefined;
                while (true) {
                    const n = std.posix.read(fd, &tmp) catch {
                        buf.deinit(alloc);
                        return null;
                    };
                    if (n == 0) break;
                    if (buf.items.len + n > 32 * 1024 * 1024) {
                        buf.deinit(alloc);
                        return null;
                    }
                    buf.appendSlice(alloc, tmp[0..n]) catch {
                        buf.deinit(alloc);
                        return null;
                    };
                }
                return buf.toOwnedSlice(alloc) catch {
                    buf.deinit(alloc);
                    return null;
                };
            }
        }.load;

        if (readMaxFile(gpa, "/System/Library/Fonts/Supplemental/STIXGeneral.otf")) |otf_bytes| {
            defer gpa.free(otf_bytes);
            try ctx.registerFont(otf_bytes, "OtfTest");
            const otf_text = "HM";
            const otf_spans = [_]ir.SpanOp{
                .{ .push = .{ .family = "OtfTest", .size = 24.0 } },
                .{ .text = .{ .start = 0, .len = @intCast(otf_text.len) } },
                .pop,
            };
            var otf_p = try paragraphBuild(gpa, ctx, .{}, &otf_spans, otf_text, 400.0);
            defer otf_p.release();
            const np: *const NativeParagraph = @ptrCast(@alignCast(otf_p.inner.?.native_para.?));
            try std.testing.expect(np.glyphs.len >= 2);
            var atlas = GlyphAtlas.init(gpa);
            defer atlas.deinit();
            var grew: ?u32 = null;
            const entry = try atlas.resolveGlyph(np.glyphs[0], 1.0, &grew);
            try std.testing.expect(entry.has_ink);
        }

        if (readMaxFile(gpa, "/System/Library/Fonts/SFNS.ttf")) |var_bytes| {
            defer gpa.free(var_bytes);
            try ctx.registerFont(var_bytes, "VarSf");
            const vtext = "MMMM";
            const v200 = [_]ir.FontVariation{.{ .tag = "wght".*, .value = 200.0 }};
            const v800 = [_]ir.FontVariation{.{ .tag = "wght".*, .value = 800.0 }};
            const s200 = [_]ir.SpanOp{
                .{ .push = .{ .family = "VarSf", .size = 28.0, .variations = &v200 } },
                .{ .text = .{ .start = 0, .len = @intCast(vtext.len) } },
                .pop,
            };
            const s800 = [_]ir.SpanOp{
                .{ .push = .{ .family = "VarSf", .size = 28.0, .variations = &v800 } },
                .{ .text = .{ .start = 0, .len = @intCast(vtext.len) } },
                .pop,
            };
            var p200 = try paragraphBuild(gpa, ctx, .{}, &s200, vtext, 400.0);
            defer p200.release();
            var p800 = try paragraphBuild(gpa, ctx, .{}, &s800, vtext, 400.0);
            defer p800.release();

            const np200: *const NativeParagraph = @ptrCast(@alignCast(p200.inner.?.native_para.?));
            const np800: *const NativeParagraph = @ptrCast(@alignCast(p800.inner.?.native_para.?));
            try std.testing.expect(np200.glyphs.len > 0 and np800.glyphs.len > 0);
            const h200 = switch (np200.glyphs[0].source) {
                .ct_font => |cf| cf.font_hash,
                .ft_face => |ff| ff.font_hash,
                .dw_face => |df| df.font_hash,
                else => @as(u64, 0),
            };
            const h800 = switch (np800.glyphs[0].source) {
                .ct_font => |cf| cf.font_hash,
                .ft_face => |ff| ff.font_hash,
                .dw_face => |df| df.font_hash,
                else => @as(u64, 0),
            };
            try std.testing.expect(h200 != 0 and h800 != 0 and h200 != h800);
            try std.testing.expect(p800.lines()[0].width > p200.lines()[0].width);
        }
    }
}

test "R1-H1: BiDi visual reordering preserves ClusterRecord utf8_start ordering for ir.zig binary search queries" {
    if (comptime !types.use_harfbuzz) return;
    const gpa = std.testing.allocator;

    const ttf_bytes = try buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const ctx = TypoContext.create(gpa).?;
    defer ctx.destroy();
    try ctx.registerFont(ttf_bytes, "BidiTri");

    const text = "ab\u{05D0}\u{05D1}cd";
    const spans = [_]ir.SpanOp{
        .{ .push = .{ .family = "BidiTri", .size = 18.0 } },
        .{ .text = .{ .start = 0, .len = @intCast(text.len) } },
        .pop,
    };

    var para = try paragraphBuild(gpa, ctx, .{}, &spans, text, 500.0);
    defer para.release();

    const pi = para.inner.?;
    try std.testing.expectEqual(@as(usize, 6), pi.clusters.len);
    const expected_starts = [_]u32{ 0, 1, 2, 4, 6, 7 };
    for (pi.clusters, 0..) |c, i| {
        try std.testing.expectEqual(expected_starts[i], c.utf8_start);
        if (i > 0) try std.testing.expect(c.utf8_start > pi.clusters[i - 1].utf8_start);
    }

    // Hebrew run [2..4] ('א') and [4..6] ('ב') must be visually reversed (L->R: ב then א).
    try std.testing.expectEqual(@as(u8, 1), pi.clusters[2].bidi_level);
    try std.testing.expectEqual(@as(u8, 1), pi.clusters[3].bidi_level);
    try std.testing.expect(pi.clusters[3].visual_x < pi.clusters[2].visual_x);

    // Editor queries depending on `lowerBoundStart` / `lineClusterSlice` must resolve accurately.
    try std.testing.expectEqual(@as(usize, 2), para.snapToGraphemeBoundary(3));
    try std.testing.expectEqual(@as(usize, 4), para.snapToGraphemeBoundary(5));

    const cm = para.caretMetricsForPosition(.{ .byte_offset = 2, .affinity = .downstream });
    try std.testing.expectEqual(ir.TextDirection.rtl, cm.direction);
    try std.testing.expectApproxEqAbs(pi.clusters[2].visual_x + pi.clusters[2].advance, cm.x, 1e-3);

    var sel_boxes: [8]ir.TextBox = undefined;
    const sel_count = para.selectionRectsBuf(2, 6, .tight, &sel_boxes);
    try std.testing.expect(sel_count >= 1);
    const expected_left = pi.clusters[3].visual_x;
    const expected_right = pi.clusters[2].visual_x + pi.clusters[2].advance;
    try std.testing.expectApproxEqAbs(expected_left, sel_boxes[0].rect.x, 1e-3);
    try std.testing.expectApproxEqAbs(expected_right, sel_boxes[0].rect.x + sel_boxes[0].rect.w, 1e-3);

    const hit_heb2 = para.hitTestPoint(.{ .x = pi.clusters[3].visual_x + pi.clusters[3].advance * 0.25, .y = 4.0 });
    try std.testing.expect(hit_heb2.byte_offset == 4 or hit_heb2.byte_offset == 6);
}

test "Issue #46: weight/italic matching (HarfBuzz + pure-Zig), auto family, TTC faces, zero-copy release balance & OOM sweep" {
    const gpa = std.testing.allocator;

    const reg_bytes = try ttf.buildTestTtfWithMeta(gpa, .{
        .family = "MatchFam",
        .weight = 400,
        .italic = false,
        .advance_w = 500,
    });
    defer gpa.free(reg_bytes);
    const bold_bytes = try ttf.buildTestTtfWithMeta(gpa, .{
        .family = "MatchFam",
        .typo_family = "MatchTypo",
        .weight = 700,
        .italic = false,
        .advance_w = 800,
    });
    defer gpa.free(bold_bytes);
    const italic_bytes = try ttf.buildTestTtfWithMeta(gpa, .{
        .family = "MatchFam",
        .weight = 400,
        .italic = true,
        .advance_w = 650,
    });
    defer gpa.free(italic_bytes);

    // 1. Same family alias: Regular registered first, then Bold, then Italic.
    {
        const ctx = TypoContext.create(gpa).?;
        defer ctx.destroy();
        var buf: [256]u8 = undefined;
        _ = try ctx.registerFontEx(reg_bytes, null, null, .{ .family_alias = "SameFam" }, &buf);
        _ = try ctx.registerFontEx(bold_bytes, null, null, .{ .family_alias = "SameFam" }, &buf);
        _ = try ctx.registerFontEx(italic_bytes, null, null, .{ .family_alias = "SameFam" }, &buf);

        // Pure-Zig findAlias selects exact weight/style & CSS Level 4 fallbacks.
        try std.testing.expectEqual(ir.FontWeight.w400, ctx.findAlias("SameFam", .w400, .normal).?.weight);
        try std.testing.expectEqual(ir.FontStyle.normal, ctx.findAlias("SameFam", .w400, .normal).?.style);
        try std.testing.expectEqual(ir.FontWeight.w700, ctx.findAlias("SameFam", .w700, .normal).?.weight);
        try std.testing.expectEqual(ir.FontStyle.italic, ctx.findAlias("SameFam", .w400, .italic).?.style);
        // CSS Fonts Level 4: w600 (>500) prefers >=600 ascending -> w700; w300 (<400) prefers >300 -> w400.
        try std.testing.expectEqual(ir.FontWeight.w700, ctx.findAlias("SameFam", .w600, .normal).?.weight);
        try std.testing.expectEqual(ir.FontWeight.w400, ctx.findAlias("SameFam", .w300, .normal).?.weight);

        // Verify Paragraph widths via paragraphBuild (exercises HarfBuzz on Linux/macOS or pure-Zig fallback).
        const measure = struct {
            fn width(a: std.mem.Allocator, c: *TypoContext, w: ir.FontWeight, s: ir.FontStyle) !f32 {
                const txt = "AAAA";
                const spans = [_]ir.SpanOp{
                    .{ .push = .{ .family = "SameFam", .size = 20.0, .weight = w, .style = s } },
                    .{ .text = .{ .start = 0, .len = @intCast(txt.len) } },
                    .pop,
                };
                var p = try paragraphBuild(a, c, .{}, &spans, txt, 500.0);
                defer p.release();
                return p.lines()[0].width;
            }
        }.width;

        const w_reg = try measure(gpa, ctx, .w400, .normal);
        const w_bold = try measure(gpa, ctx, .w700, .normal);
        const w_ital = try measure(gpa, ctx, .w400, .italic);
        const w_600 = try measure(gpa, ctx, .w600, .normal);
        const w_300 = try measure(gpa, ctx, .w300, .normal);
        try std.testing.expect(w_reg < w_ital);
        try std.testing.expect(w_ital < w_bold);
        try std.testing.expectApproxEqAbs(w_bold, w_600, 0.5);
        try std.testing.expectApproxEqAbs(w_reg, w_300, 0.5);
    }

    // 2. Auto family extraction (family_alias = null and "") + TTC face_index & register_all_faces.
    {
        const ttc = try ttf.buildTestTtc2Faces(gpa, reg_bytes, bold_bytes);
        defer gpa.free(ttc);

        const ctx = TypoContext.create(gpa).?;
        defer ctx.destroy();
        var buf: [256]u8 = undefined;
        const auto_name = try ctx.registerFontEx(bold_bytes, null, null, .{ .family_alias = null }, &buf);
        try std.testing.expectEqualStrings("MatchTypo", auto_name);
        const auto_empty = try ctx.registerFontEx(reg_bytes, null, null, .{ .family_alias = "" }, &buf);
        try std.testing.expectEqualStrings("MatchFam", auto_empty);

        // Single TTC face_index = 1
        const ttc_one = try ctx.registerFontEx(ttc, null, null, .{
            .family_alias = "TtcPickOne",
            .face_index = 1,
        }, &buf);
        try std.testing.expectEqualStrings("TtcPickOne", ttc_one);
        try std.testing.expectEqual(@as(u32, 1), ctx.findAlias("TtcPickOne", .w400, .normal).?.face_index);
        try std.testing.expectEqual(ir.FontWeight.w700, ctx.findAlias("TtcPickOne", .w400, .normal).?.weight);

        // register_all_faces = true registers both face 0 (w400) and face 1 (w700) under shared alias.
        _ = try ctx.registerFontEx(ttc, null, null, .{
            .family_alias = "TtcBoth",
            .register_all_faces = true,
        }, &buf);
        try std.testing.expectEqual(@as(u32, 0), ctx.findAlias("TtcBoth", .w400, .normal).?.face_index);
        try std.testing.expectEqual(@as(u32, 1), ctx.findAlias("TtcBoth", .w700, .normal).?.face_index);
    }

    // 3. Zero-copy release callback balance (Paragraph outliving FontContext) & OOM sweep.
    {
        const RelState = struct {
            count: std.atomic.Value(u32) = .init(0),
            fn cb(raw: ?*anyopaque, _: []const u8) void {
                const st: *@This() = @ptrCast(@alignCast(raw.?));
                _ = st.count.fetchAdd(1, .acq_rel);
            }
        };
        const Bound = ir.BoundBuilders(&canvas_hooks, true);

        var rel: RelState = .{};
        var fc = Bound.FontContext.init(gpa);
        try fc.registerMemoryFontOwned(reg_bytes, RelState.cb, &rel, .{ .family_alias = "OwnedFam" });
        try std.testing.expectEqual(@as(u32, 0), rel.count.load(.acquire));

        const txt = "AA";
        const spans = [_]ir.SpanOp{
            .{ .push = .{ .family = "OwnedFam", .size = 18.0 } },
            .{ .text = .{ .start = 0, .len = @intCast(txt.len) } },
            .pop,
        };
        var para = try paragraphBuild(gpa, fc.native_typo.?, .{}, &spans, txt, 400.0);
        fc.deinit();
        // Paragraph still holds references on native backends or drops once released.
        para.release();
        try std.testing.expectEqual(@as(u32, 1), rel.count.load(.acquire));

        // FailingAllocator OOM sweep: 0 leaks and on_release called exactly once on every attempt.
        var fail_idx: usize = 0;
        var saw_ok = false;
        while (fail_idx < 64) : (fail_idx += 1) {
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            var r2: RelState = .{};
            var fc2 = Bound.FontContext.init(fa.allocator());
            if (fc2.registerMemoryFontOwned(bold_bytes, RelState.cb, &r2, .{ .family_alias = null })) |_| {
                fc2.deinit();
                try std.testing.expectEqual(@as(u32, 1), r2.count.load(.acquire));
                saw_ok = true;
                break;
            } else |_| {
                fc2.deinit();
                try std.testing.expectEqual(@as(u32, 1), r2.count.load(.acquire));
            }
        }
        try std.testing.expect(saw_ok);
    }
}

test "Issue #56: 2 KiB single-line ASCII JSON shaping and wrapping stays linear without leaks" {
    const gpa = std.testing.allocator;
    const Bound = ir.BoundBuilders(&canvas_hooks, true);
    var fc = Bound.FontContext.init(gpa);
    defer fc.deinit();

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(gpa);
    const unit = "{\"id\":123456,\"name\":\"alpha-beta-gamma\",\"ok\":true},";
    while (buf.items.len < 2048) {
        try buf.appendSlice(gpa, unit);
    }

    const spans = [_]ir.SpanOp{
        .{ .push = .{ .family = "monospace", .size = 13.0 } },
        .{ .text = .{ .start = 0, .len = @intCast(buf.items.len) } },
        .pop,
    };

    var para = try paragraphBuild(gpa, fc.native_typo.?, .{ .text_align = .left }, &spans, buf.items, 480.0);
    defer para.release();

    const m = para.metrics();
    try std.testing.expect(m.line_count > 1);
    const clusters = para.inner.?.clusters;
    try std.testing.expect(clusters.len > 0);
    var prev_start: u32 = 0;
    for (clusters, 0..) |c, i| {
        if (i > 0) try std.testing.expect(c.utf8_start >= prev_start);
        prev_start = c.utf8_start;
    }
}

test "Issue #60: macOS register_all_faces batches .ttc into single CFDataRef with all faces valid" {
    if (comptime !is_apple_ct) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const blob = loadPosixTtfBlob(gpa, "/System/Library/Fonts/Menlo.ttc") orelse return error.SkipZigTest;
    defer blob.release();

    const ctx = TypoContext.create(gpa) orelse return error.OutOfMemory;
    defer ctx.destroy();

    var buf: [256]u8 = undefined;
    _ = try ctx.registerFontEx(blob.bytes, null, null, .{
        .family_alias = "MenloBatchTest",
        .register_all_faces = true,
    }, &buf);

    try std.testing.expectEqual(@as(usize, 4), ctx.fonts.items.len);
    for (ctx.fonts.items, 0..) |entry, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), entry.face_index);
        try std.testing.expect(entry.apple_cgfont != null);
    }
}

test {
    _ = glyph_atlas;
    _ = shaper_hb;
}

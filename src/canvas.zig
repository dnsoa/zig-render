//! Backend-agnostic 2D vector canvas, path, texture, and rich-typography API.
//!
//! Public handles (`DisplayList`, `Path`, `Texture`, `Paragraph`, `FontContext`)
//! expose zero backend-specific C symbols (`Impeller*`, `MTL*`, `GL*`). Under
//! `-Dbackend=headless`, operations record into deterministic pure-Zig structures
//! audited by `std.testing.allocator` with zero GPU or C SDK dependencies; under
//! `-Dbackend=impeller`, handles lower directly into immutable native Impeller
//! display lists, paragraphs, paths, and GPU textures.

const std = @import("std");
const build_options = @import("build_options");
const geom = @import("geom.zig");
const ext = @import("external_texture.zig");

const use_impeller = build_options.backend == .impeller;
const use_native = build_options.backend == .native;
const use_gpu_bridge = use_impeller or use_native;
const gpu_bridge = if (use_impeller)
    @import("impeller_backend.zig")
else if (use_native)
    @import("native_backend.zig")
else
    struct {};
const headless_nfont = if (!use_gpu_bridge) @import("native_font.zig") else struct {};

pub const ExternalTextureCommand = struct {
    stream: ext.ExternalStreamId,
    dst: geom.Rect,
    rotation: geom.Rotation = .r0,
    mirror_x: bool = false,
    sampling: geom.Sampling = .linear,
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

pub const TextAlign = enum(u8) {
    left,
    center,
    right,
};

pub const TextStyle = struct {
    family: []const u8 = "sans-serif",
    size: f32 = 14.0,
    line_height_multiplier: f32 = 1.25,
    weight: FontWeight = .w400,
    style: FontStyle = .normal,
    color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
    text_align: TextAlign = .left,
};

pub const LineMetric = struct {
    start_byte: usize,
    end_byte: usize,
    width: f32,
    height: f32,
    baseline: f32,
};

pub const ParagraphMetrics = struct {
    width: f32,
    max_intrinsic_width: f32,
    height: f32,
    alphabetic_baseline: f32,
    longest_line_width: f32,
    line_count: u32,
};

pub const SpanOp = union(enum) {
    push: TextStyle,
    pop,
    text: struct {
        start: u32,
        len: u32,
    },
};

pub const FontContext = struct {
    gpa: std.mem.Allocator,
    registered_families: std.ArrayListUnmanaged([]u8) = .empty,
    native_typo: ?*anyopaque = null,

    pub fn init(gpa: std.mem.Allocator) FontContext {
        return .{
            .gpa = gpa,
            .native_typo = if (comptime use_impeller)
                gpu_bridge.typoCreate()
            else if (comptime use_native)
                gpu_bridge.typoCreate(gpa)
            else
                null,
        };
    }

    pub fn deinit(self: *FontContext) void {
        if (comptime use_gpu_bridge) {
            gpu_bridge.typoRelease(self.native_typo);
        } else if (self.native_typo) |raw| {
            const ctx: *headless_nfont.TypoContext = @ptrCast(@alignCast(raw));
            ctx.destroy();
        }
        self.native_typo = null;
        for (self.registered_families.items) |name| {
            self.gpa.free(name);
        }
        self.registered_families.deinit(self.gpa);
        self.registered_families = .empty;
    }

    pub fn registerMemoryFont(self: *FontContext, font_bytes: []const u8, family_alias: []const u8) !void {
        if (font_bytes.len == 0 or family_alias.len == 0) return error.InvalidFontData;
        if (comptime use_gpu_bridge) {
            try gpu_bridge.typoRegisterFont(self.native_typo, font_bytes, family_alias);
        } else {
            if (self.native_typo == null) {
                if (headless_nfont.TypoContext.create(self.gpa)) |ctx| {
                    self.native_typo = @ptrCast(ctx);
                } else {
                    return error.OutOfMemory;
                }
            }
            const ctx: *headless_nfont.TypoContext = @ptrCast(@alignCast(self.native_typo.?));
            try ctx.registerFont(font_bytes, family_alias);
        }
        const owned = try self.gpa.dupe(u8, family_alias);
        errdefer self.gpa.free(owned);
        try self.registered_families.append(self.gpa, owned);
    }

    pub fn familyCount(self: *const FontContext) usize {
        return self.registered_families.items.len;
    }
};

pub const Paragraph = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        text: []u8,
        metrics: ParagraphMetrics,
        lines: []LineMetric,
        avg_advance: f32,
        native_para: ?*anyopaque = null,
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
                if (comptime use_gpu_bridge) {
                    gpu_bridge.paragraphRelease(p.native_para);
                } else if (p.native_para) |raw| {
                    const np: *headless_nfont.NativeParagraph = @ptrCast(@alignCast(raw));
                    np.destroy();
                }
                const gpa = p.gpa;
                gpa.free(p.text);
                gpa.free(p.lines);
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

    /// Map a local horizontal X coordinate on `line_idx` to the nearest UTF-8 byte boundary.
    pub fn hitTestByteOnLine(self: Paragraph, line_idx: usize, local_x: f32) usize {
        const p = self.inner orelse return 0;
        if (p.lines.len == 0) return 0;
        if (comptime use_gpu_bridge) {
            if (p.native_para) |np| {
                return gpu_bridge.paragraphHitTestByteOnLine(np, p.text, p.lines, line_idx, local_x);
            }
        } else if (p.native_para) |np| {
            return headless_nfont.paragraphHitTestByteOnLine(np, p.lines, line_idx, local_x);
        }
        const clamped_idx = @min(line_idx, p.lines.len - 1);
        const lm = p.lines[clamped_idx];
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

pub const ParagraphBuilder = struct {
    gpa: std.mem.Allocator,
    fonts: *FontContext,
    span_ops: std.ArrayListUnmanaged(SpanOp) = .empty,
    text_buf: std.ArrayListUnmanaged(u8) = .empty,
    style_depth: u32 = 0,
    max_font_size: f32 = 14.0,
    max_line_mult: f32 = 1.25,

    pub fn init(fonts: *FontContext) ParagraphBuilder {
        return .{ .gpa = fonts.gpa, .fonts = fonts };
    }

    pub fn deinit(self: *ParagraphBuilder) void {
        self.span_ops.deinit(self.gpa);
        self.text_buf.deinit(self.gpa);
    }

    pub fn pushStyle(self: *ParagraphBuilder, style: TextStyle) !void {
        const safe_size = @max(1.0, style.size);
        if (self.text_buf.items.len == 0 and self.style_depth == 0) {
            self.max_font_size = safe_size;
            self.max_line_mult = @max(1.0, style.line_height_multiplier);
        } else {
            self.max_font_size = @max(self.max_font_size, safe_size);
            self.max_line_mult = @max(self.max_line_mult, style.line_height_multiplier);
        }
        try self.span_ops.append(self.gpa, .{ .push = style });
        self.style_depth += 1;
    }

    pub fn popStyle(self: *ParagraphBuilder) void {
        if (self.style_depth == 0) return;
        self.style_depth -= 1;
        self.span_ops.append(self.gpa, .pop) catch {};
    }

    pub fn addText(self: *ParagraphBuilder, utf8_text: []const u8) !void {
        if (utf8_text.len == 0) return;
        const start: u32 = @intCast(self.text_buf.items.len);
        const len: u32 = @intCast(utf8_text.len);
        try self.text_buf.appendSlice(self.gpa, utf8_text);
        try self.span_ops.append(self.gpa, .{ .text = .{ .start = start, .len = len } });
    }

    pub fn build(self: *ParagraphBuilder, max_width: f32) !Paragraph {
        if (comptime use_gpu_bridge) {
            if (self.fonts.native_typo) |nt| {
                return gpu_bridge.paragraphBuild(
                    self.gpa,
                    nt,
                    self.span_ops.items,
                    self.text_buf.items,
                    max_width,
                );
            }
        } else if (self.fonts.native_typo) |nt| {
            return headless_nfont.paragraphBuild(
                self.gpa,
                nt,
                self.span_ops.items,
                self.text_buf.items,
                max_width,
            );
        }
        return self.buildHeadless(max_width);
    }

    fn buildHeadless(self: *ParagraphBuilder, max_width: f32) !Paragraph {
        const narrow_adv = self.max_font_size * 0.55;
        const line_h = @ceil(self.max_font_size * self.max_line_mult);
        const baseline = @ceil(self.max_font_size * 0.82);
        const wrap_limit = if (std.math.isFinite(max_width) and max_width > 0) max_width else std.math.inf(f32);

        const owned_text = try self.gpa.dupe(u8, self.text_buf.items);
        errdefer self.gpa.free(owned_text);

        var line_list: std.ArrayListUnmanaged(LineMetric) = .empty;
        defer line_list.deinit(self.gpa);

        var max_intrinsic: f32 = 0;
        var longest_line: f32 = 0;
        var para_intrinsic_acc: f32 = 0;

        var line_start: usize = 0;
        var line_w: f32 = 0;
        var i: usize = 0;
        while (i < owned_text.len) {
            if (owned_text[i] == '\n') {
                max_intrinsic = @max(max_intrinsic, para_intrinsic_acc);
                para_intrinsic_acc = 0;
                longest_line = @max(longest_line, line_w);
                try line_list.append(self.gpa, .{
                    .start_byte = line_start,
                    .end_byte = i,
                    .width = line_w,
                    .height = line_h,
                    .baseline = baseline,
                });
                i += 1;
                line_start = i;
                line_w = 0;
                continue;
            }

            const seq_len = std.unicode.utf8ByteSequenceLength(owned_text[i]) catch 1;
            const next_i = @min(i + seq_len, owned_text.len);
            const cp = std.unicode.utf8Decode(owned_text[i..next_i]) catch ' ';
            const adv = glyphAdvance(cp, narrow_adv);
            para_intrinsic_acc += adv;

            if (line_w > 0 and line_w + adv > wrap_limit) {
                longest_line = @max(longest_line, line_w);
                try line_list.append(self.gpa, .{
                    .start_byte = line_start,
                    .end_byte = i,
                    .width = line_w,
                    .height = line_h,
                    .baseline = baseline,
                });
                line_start = i;
                line_w = adv;
            } else {
                line_w += adv;
            }
            i = next_i;
        }

        max_intrinsic = @max(max_intrinsic, para_intrinsic_acc);
        longest_line = @max(longest_line, line_w);
        try line_list.append(self.gpa, .{
            .start_byte = line_start,
            .end_byte = owned_text.len,
            .width = line_w,
            .height = line_h,
            .baseline = baseline,
        });

        const owned_lines = try self.gpa.dupe(LineMetric, line_list.items);
        errdefer self.gpa.free(owned_lines);

        const inner = try self.gpa.create(Paragraph.Inner);
        const line_count: u32 = @intCast(owned_lines.len);
        inner.* = .{
            .gpa = self.gpa,
            .text = owned_text,
            .lines = owned_lines,
            .avg_advance = narrow_adv,
            .metrics = .{
                .width = if (std.math.isFinite(wrap_limit)) wrap_limit else max_intrinsic,
                .max_intrinsic_width = max_intrinsic,
                .height = line_h * @as(f32, @floatFromInt(line_count)),
                .alphabetic_baseline = baseline,
                .longest_line_width = longest_line,
                .line_count = line_count,
            },
        };
        return .{ .inner = inner };
    }
};

pub const PathOp = union(enum) {
    move_to: geom.Point,
    line_to: geom.Point,
    quad_to: struct { ctrl: geom.Point, to: geom.Point },
    cubic_to: struct { c1: geom.Point, c2: geom.Point, to: geom.Point },
    close,
};

pub const Path = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        ops: []PathOp,
        bounds: geom.Rect,
        native_path: ?*anyopaque = null,
    };

    pub fn retain(self: Path) Path {
        if (self.inner) |p| _ = p.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *Path) void {
        if (self.inner) |p| {
            self.inner = null;
            if (p.refs.fetchSub(1, .acq_rel) == 1) {
                if (comptime use_gpu_bridge) {
                    gpu_bridge.pathRelease(p.native_path);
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
};

pub const PathBuilder = struct {
    gpa: std.mem.Allocator,
    ops: std.ArrayListUnmanaged(PathOp) = .empty,
    min_x: f32 = std.math.inf(f32),
    min_y: f32 = std.math.inf(f32),
    max_x: f32 = -std.math.inf(f32),
    max_y: f32 = -std.math.inf(f32),

    pub fn init(gpa: std.mem.Allocator) PathBuilder {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *PathBuilder) void {
        self.ops.deinit(self.gpa);
    }

    fn includePt(self: *PathBuilder, pt: geom.Point) void {
        self.min_x = @min(self.min_x, pt.x);
        self.min_y = @min(self.min_y, pt.y);
        self.max_x = @max(self.max_x, pt.x);
        self.max_y = @max(self.max_y, pt.y);
    }

    pub fn moveTo(self: *PathBuilder, pt: geom.Point) !void {
        self.includePt(pt);
        try self.ops.append(self.gpa, .{ .move_to = pt });
    }

    pub fn lineTo(self: *PathBuilder, pt: geom.Point) !void {
        self.includePt(pt);
        try self.ops.append(self.gpa, .{ .line_to = pt });
    }

    pub fn quadraticTo(self: *PathBuilder, ctrl: geom.Point, to: geom.Point) !void {
        self.includePt(ctrl);
        self.includePt(to);
        try self.ops.append(self.gpa, .{ .quad_to = .{ .ctrl = ctrl, .to = to } });
    }

    pub fn cubicTo(self: *PathBuilder, c1: geom.Point, c2: geom.Point, to: geom.Point) !void {
        self.includePt(c1);
        self.includePt(c2);
        self.includePt(to);
        try self.ops.append(self.gpa, .{ .cubic_to = .{ .c1 = c1, .c2 = c2, .to = to } });
    }

    pub fn close(self: *PathBuilder) !void {
        try self.ops.append(self.gpa, .close);
    }

    pub fn build(self: *PathBuilder) !Path {
        const owned = try self.gpa.dupe(PathOp, self.ops.items);
        errdefer self.gpa.free(owned);

        var b: geom.Rect = if (self.max_x > self.min_x and self.max_y > self.min_y)
            .{ .x = self.min_x, .y = self.min_y, .w = self.max_x - self.min_x, .h = self.max_y - self.min_y }
        else
            .{};

        var native_path: ?*anyopaque = null;
        if (comptime use_gpu_bridge) {
            native_path = try gpu_bridge.pathCreate(owned, &b);
        }
        errdefer if (comptime use_gpu_bridge) gpu_bridge.pathRelease(native_path);

        const inner = try self.gpa.create(Path.Inner);
        inner.* = .{
            .gpa = self.gpa,
            .ops = owned,
            .bounds = b,
            .native_path = native_path,
        };
        return .{ .inner = inner };
    }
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
        cpu_rgba: ?[]u8 = null,
        owned_rgba: ?[*]const u8 = null,
        native_tex: ?*anyopaque = null,
        on_release: ?ext.ReleaseFn = null,
        release_ctx: ?*anyopaque = null,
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
                if (comptime use_gpu_bridge) {
                    gpu_bridge.textureRelease(t.native_tex);
                }
                if (t.cpu_rgba) |buf| t.gpa.free(buf);
                if (t.on_release) |cb| cb(t.release_ctx);
                t.gpa.destroy(t);
            }
        }
    }

    pub fn valid(self: Texture) bool {
        return self.inner != null;
    }
};

pub const RecordedOp = union(enum) {
    save,
    restore,
    translate: geom.Point,
    scale: geom.Point,
    rotate_deg: f32,
    clip_rect: geom.Rect,
    clip_rrect: geom.RRect,
    draw_paint: geom.Color,
    fill_rect: struct { rect: geom.Rect, color: geom.Color },
    fill_rrect: struct { rrect: geom.RRect, color: geom.Color },
    clear_rrect: geom.RRect,
    stroke_rrect: struct { rrect: geom.RRect, color: geom.Color, width: f32 },
    fill_linear_gradient: struct {
        rrect: geom.RRect,
        start: geom.Point,
        end: geom.Point,
        stops_off: u32,
        stops_len: u32,
    },
    fill_radial_gradient: struct {
        rrect: geom.RRect,
        center: geom.Point,
        radius: f32,
        stops_off: u32,
        stops_len: u32,
    },
    box_shadow: BoxShadow,
    backdrop_filter: geom.BackdropFilter,
    draw_line: struct { p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32 },
    fill_path: struct { path: Path, bounds: geom.Rect, color: geom.Color },
    stroke_path: struct { path: Path, bounds: geom.Rect, color: geom.Color, width: f32 },
    draw_texture: struct {
        tex: Texture,
        src: geom.Rect,
        dst: geom.Rect,
        tex_w: u32,
        tex_h: u32,
        sampling: geom.Sampling,
    },
    draw_paragraph: struct { para: Paragraph, origin: geom.Point, size: geom.Size },
    draw_external_texture: ExternalTextureCommand,
    draw_display_list: struct { child: DisplayList, bounds: geom.Rect, offset: geom.Point, opacity: f32 },
};

fn releaseOpHandles(op: *RecordedOp) void {
    switch (op.*) {
        .fill_path => |*fp| fp.path.release(),
        .stroke_path => |*sp| sp.path.release(),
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
        native_dl: ?*anyopaque = null,
    };

    pub fn retain(self: DisplayList) DisplayList {
        if (self.inner) |d| _ = d.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *DisplayList) void {
        if (self.inner) |d| {
            self.inner = null;
            if (d.refs.fetchSub(1, .acq_rel) == 1) {
                if (comptime use_gpu_bridge) {
                    gpu_bridge.displayListRelease(d.native_dl);
                }
                const gpa = d.gpa;
                for (d.ops) |*op| releaseOpHandles(op);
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
};

pub const Recorder = struct {
    gpa: std.mem.Allocator,
    cull_bounds: geom.Rect,
    save_depth: u32 = 0,
    ops: std.ArrayListUnmanaged(RecordedOp) = .empty,
    grad_stops: std.ArrayListUnmanaged(geom.GradientStop) = .empty,

    pub fn init(gpa: std.mem.Allocator, cull_bounds: geom.Rect) Recorder {
        return .{ .gpa = gpa, .cull_bounds = cull_bounds };
    }

    pub fn deinit(self: *Recorder) void {
        for (self.ops.items) |*op| releaseOpHandles(op);
        self.grad_stops.deinit(self.gpa);
        self.ops.deinit(self.gpa);
    }

    pub fn save(self: *Recorder) !void {
        self.save_depth += 1;
        try self.ops.append(self.gpa, .save);
    }

    pub fn restore(self: *Recorder) !void {
        if (self.save_depth == 0) return error.UnbalancedRestore;
        self.save_depth -= 1;
        try self.ops.append(self.gpa, .restore);
    }

    pub fn translate(self: *Recorder, dx: f32, dy: f32) !void {
        try self.ops.append(self.gpa, .{ .translate = .{ .x = dx, .y = dy } });
    }

    pub fn scale(self: *Recorder, sx: f32, sy: f32) !void {
        try self.ops.append(self.gpa, .{ .scale = .{ .x = sx, .y = sy } });
    }

    pub fn rotateDeg(self: *Recorder, deg: f32) !void {
        try self.ops.append(self.gpa, .{ .rotate_deg = deg });
    }

    pub fn clipRect(self: *Recorder, rect: geom.Rect) !void {
        try self.ops.append(self.gpa, .{ .clip_rect = rect });
    }

    pub fn clipRoundedRect(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii) !void {
        try self.ops.append(self.gpa, .{ .clip_rrect = .{ .rect = rect, .radii = radii } });
    }

    pub fn drawPaint(self: *Recorder, color: geom.Color) !void {
        try self.ops.append(self.gpa, .{ .draw_paint = color });
    }

    pub fn fillRect(self: *Recorder, rect: geom.Rect, color: geom.Color) !void {
        try self.ops.append(self.gpa, .{ .fill_rect = .{ .rect = rect, .color = color } });
    }

    pub fn fillRoundedRect(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii, color: geom.Color) !void {
        try self.ops.append(self.gpa, .{ .fill_rrect = .{
            .rrect = .{ .rect = rect, .radii = radii },
            .color = color,
        } });
    }

    pub fn clearRoundedRect(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii) !void {
        try self.ops.append(self.gpa, .{ .clear_rrect = .{ .rect = rect, .radii = radii } });
    }

    pub fn strokeRoundedRect(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii, color: geom.Color, width: f32) !void {
        try self.ops.append(self.gpa, .{ .stroke_rrect = .{
            .rrect = .{ .rect = rect, .radii = radii },
            .color = color,
            .width = width,
        } });
    }

    pub fn fillLinearGradient(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.LinearGradient) !void {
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

    pub fn fillRadialGradient(self: *Recorder, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.RadialGradient) !void {
        if (grad.stops.len < 2 or grad.radius <= 0) return;
        const off: u32 = @intCast(self.grad_stops.items.len);
        const len: u32 = @intCast(grad.stops.len);
        try self.grad_stops.appendSlice(self.gpa, grad.stops);
        try self.ops.append(self.gpa, .{ .fill_radial_gradient = .{
            .rrect = .{ .rect = rect, .radii = radii },
            .center = grad.center,
            .radius = grad.radius,
            .stops_off = off,
            .stops_len = len,
        } });
    }

    pub fn fillBoxShadow(self: *Recorder, shadow: BoxShadow) !void {
        try self.ops.append(self.gpa, .{ .box_shadow = shadow });
    }

    pub fn applyBackdropFilter(self: *Recorder, filter: geom.BackdropFilter) !void {
        try self.ops.append(self.gpa, .{ .backdrop_filter = filter });
    }

    pub fn drawLine(self: *Recorder, p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32) !void {
        try self.ops.append(self.gpa, .{ .draw_line = .{ .p0 = p0, .p1 = p1, .color = color, .width = width } });
    }

    pub fn fillPath(self: *Recorder, path: Path, color: geom.Color) !void {
        if (path.inner == null) return;
        var retained = path.retain();
        errdefer retained.release();
        try self.ops.append(self.gpa, .{ .fill_path = .{ .path = retained, .bounds = path.bounds(), .color = color } });
    }

    pub fn strokePath(self: *Recorder, path: Path, color: geom.Color, width: f32) !void {
        if (path.inner == null) return;
        var retained = path.retain();
        errdefer retained.release();
        try self.ops.append(self.gpa, .{ .stroke_path = .{ .path = retained, .bounds = path.bounds(), .color = color, .width = width } });
    }

    pub fn drawTexture(self: *Recorder, dst: geom.Rect, tex: Texture) !void {
        return self.drawTextureRect(
            .{ .x = 0, .y = 0, .w = @floatFromInt(tex.w), .h = @floatFromInt(tex.h) },
            dst,
            tex,
            .linear,
        );
    }

    pub fn drawTextureRect(self: *Recorder, src: geom.Rect, dst: geom.Rect, tex: Texture, sampling: geom.Sampling) !void {
        if (!tex.valid()) return;
        var retained = tex.retain();
        errdefer retained.release();
        try self.ops.append(self.gpa, .{ .draw_texture = .{
            .tex = retained,
            .src = src,
            .dst = dst,
            .tex_w = tex.w,
            .tex_h = tex.h,
            .sampling = sampling,
        } });
    }

    pub fn drawParagraph(self: *Recorder, para: Paragraph, origin: geom.Point) !void {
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

    pub fn drawExternalTexture(self: *Recorder, cmd: ExternalTextureCommand) !void {
        try self.ops.append(self.gpa, .{ .draw_external_texture = cmd });
    }

    pub fn drawDisplayList(self: *Recorder, child: DisplayList, offset: geom.Point, opacity: f32) !void {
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

    pub fn finish(self: *Recorder) !DisplayList {
        if (self.save_depth != 0) return error.UnbalancedSaveStack;

        const owned_ops = try self.gpa.dupe(RecordedOp, self.ops.items);
        errdefer self.gpa.free(owned_ops);

        const owned_stops: []geom.GradientStop = if (self.grad_stops.items.len > 0)
            try self.gpa.dupe(geom.GradientStop, self.grad_stops.items)
        else
            &.{};
        errdefer if (owned_stops.len > 0) self.gpa.free(owned_stops);

        var native_dl: ?*anyopaque = null;
        if (comptime use_gpu_bridge) {
            native_dl = gpu_bridge.displayListTryBuildStatic(self.cull_bounds, owned_ops, owned_stops);
        }
        errdefer if (comptime use_gpu_bridge) gpu_bridge.displayListRelease(native_dl);

        const inner = try self.gpa.create(DisplayList.Inner);
        // Transfer retained handle ownership from `self.ops` into `owned_ops`.
        self.ops.clearRetainingCapacity();
        self.grad_stops.clearRetainingCapacity();

        inner.* = .{
            .gpa = self.gpa,
            .cull_bounds = self.cull_bounds,
            .ops = owned_ops,
            .grad_stops = owned_stops,
            .native_dl = native_dl,
        };
        return .{ .inner = inner };
    }
};

test "Recorder, Paragraph UTF-8 wrapping + hit-test, and nested DisplayList refcounting" {
    const gpa = std.testing.allocator;

    var fonts = FontContext.init(gpa);
    defer fonts.deinit();

    var pb = ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "Inter", .size = 16, .weight = .w600 });
    try pb.addText("Hello 跨平台渲染");
    pb.popStyle();

    var para = try pb.build(80);
    defer para.release();
    const pm = para.metrics();
    try std.testing.expect(pm.line_count >= 2);
    try std.testing.expect(pm.max_intrinsic_width > 80);
    try std.testing.expectEqual(@as(usize, 0), para.hitTestByteOnLine(0, -5));
    try std.testing.expect(para.hitTestByteOnLine(0, 40) > 0);

    var child_rec = Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 100, .h = 50 });
    defer child_rec.deinit();
    try child_rec.fillRoundedRect(.{ .x = 0, .y = 0, .w = 100, .h = 50 }, geom.CornerRadii.all(8), geom.Color.hex(0x2563EB));
    try child_rec.drawParagraph(para, .{ .x = 8, .y = 8 });
    var child_dl = try child_rec.finish();

    var parent_rec = Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 200, .h = 200 });
    defer parent_rec.deinit();
    try parent_rec.save();
    try parent_rec.drawDisplayList(child_dl, .{ .x = 12, .y = 16 }, 0.9);
    // Drop local child_dl reference early: parent_dl must keep it alive until parent_dl releases.
    child_dl.release();
    try parent_rec.restore();

    var parent_dl = try parent_rec.finish();
    defer parent_dl.release();
    try std.testing.expectEqual(@as(usize, 3), parent_dl.opCount());
}

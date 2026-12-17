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

pub const CanvasHooks = struct {
    typo_create: ?*const fn (gpa: std.mem.Allocator) ?*anyopaque = null,
    typo_release: ?NativeReleaseFn = null,
    typo_register_font: ?*const fn (raw_typo: ?*anyopaque, font_bytes: []const u8, family_alias: []const u8) anyerror!void = null,
    paragraph_build: ?*const fn (
        gpa: std.mem.Allocator,
        raw_typo: *anyopaque,
        span_ops: []const SpanOp,
        full_text: []const u8,
        max_width: f32,
    ) anyerror!Paragraph = null,
    path_create: ?*const fn (ops: []const PathOp, io_bounds: *geom.Rect) anyerror!?*anyopaque = null,
    path_release: ?NativeReleaseFn = null,
    dl_try_build_static: ?*const fn (
        cull_bounds: geom.Rect,
        ops: []const RecordedOp,
        grad_stops: []const geom.GradientStop,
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
        if (p.native_para) |np| {
            if (p.native_hit_test) |htFn| {
                return htFn(np, p.text, p.lines, line_idx, local_x);
            }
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

pub const PathOp = union(enum) {
    move_to: geom.Point,
    line_to: geom.Point,
    quad_to: struct { ctrl: geom.Point, to: geom.Point },
    cubic_to: struct { c1: geom.Point, c2: geom.Point, to: geom.Point },
    close,
};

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

pub const Path = struct {
    inner: ?*Inner = null,

    pub const Inner = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        ops: []PathOp,
        bounds: geom.Rect,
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

/// Parameterizes mutable canvas builders with default backend hooks at comptime
/// while producing the exact same concrete Paragraph, Path, and DisplayList types.
pub fn BoundBuilders(comptime default_hooks: *const CanvasHooks, comptime eager_typo: bool) type {
    return struct {
        const Outer = @This();

        pub const FontContext = struct {
            const Self = @This();
            gpa: std.mem.Allocator,
            registered_families: std.ArrayListUnmanaged([]u8) = .empty,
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
                for (self.registered_families.items) |name| {
                    self.gpa.free(name);
                }
                self.registered_families.deinit(self.gpa);
                self.registered_families = .empty;
            }

            pub fn registerMemoryFont(self: *Self, font_bytes: []const u8, family_alias: []const u8) !void {
                if (font_bytes.len == 0 or family_alias.len == 0) return error.InvalidFontData;
                if (self.native_typo == null and self.lazy_typo_create) {
                    if (self.hooks.typo_create) |createFn| {
                        self.native_typo = createFn(self.gpa) orelse return error.OutOfMemory;
                    }
                }
                if (self.hooks.typo_register_font) |regFn| {
                    try regFn(self.native_typo, font_bytes, family_alias);
                }
                const owned = try self.gpa.dupe(u8, family_alias);
                errdefer self.gpa.free(owned);
                try self.registered_families.append(self.gpa, owned);
            }

            pub fn familyCount(self: *const Self) usize {
                return self.registered_families.items.len;
            }
        };

        pub const ParagraphBuilder = struct {
            const Self = @This();
            gpa: std.mem.Allocator,
            fonts: *Outer.FontContext,
            span_ops: std.ArrayListUnmanaged(SpanOp) = .empty,
            text_buf: std.ArrayListUnmanaged(u8) = .empty,
            style_depth: u32 = 0,
            max_font_size: f32 = 14.0,
            max_line_mult: f32 = 1.25,

            pub fn init(fonts: *Outer.FontContext) Self {
                return .{ .gpa = fonts.gpa, .fonts = fonts };
            }

            pub fn deinit(self: *Self) void {
                self.span_ops.deinit(self.gpa);
                self.text_buf.deinit(self.gpa);
            }

            pub fn pushStyle(self: *Self, style: TextStyle) !void {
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

            pub fn popStyle(self: *Self) void {
                if (self.style_depth == 0) return;
                self.style_depth -= 1;
                self.span_ops.append(self.gpa, .pop) catch {};
            }

            pub fn addText(self: *Self, utf8_text: []const u8) !void {
                if (utf8_text.len == 0) return;
                const start: u32 = @intCast(self.text_buf.items.len);
                const len: u32 = @intCast(utf8_text.len);
                try self.text_buf.appendSlice(self.gpa, utf8_text);
                try self.span_ops.append(self.gpa, .{ .text = .{ .start = start, .len = len } });
            }

            pub fn build(self: *Self, max_width: f32) !Paragraph {
                if (self.fonts.native_typo) |nt| {
                    if (self.fonts.hooks.paragraph_build) |buildFn| {
                        return buildFn(
                            self.gpa,
                            nt,
                            self.span_ops.items,
                            self.text_buf.items,
                            max_width,
                        );
                    }
                }
                return self.buildHeadless(max_width);
            }

            fn buildHeadless(self: *Self, max_width: f32) !Paragraph {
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
                const owned = try self.gpa.dupe(PathOp, self.ops.items);
                errdefer self.gpa.free(owned);

                var b: geom.Rect = if (self.max_x > self.min_x and self.max_y > self.min_y)
                    .{ .x = self.min_x, .y = self.min_y, .w = self.max_x - self.min_x, .h = self.max_y - self.min_y }
                else
                    .{};

                var native_path: ?*anyopaque = null;
                if (self.hooks.path_create) |createFn| {
                    native_path = try createFn(owned, &b);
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
            hooks: *const CanvasHooks = default_hooks,

            pub fn initWithHooks(gpa: std.mem.Allocator, cull_bounds: geom.Rect, hooks: *const CanvasHooks) Self {
                return .{ .gpa = gpa, .cull_bounds = cull_bounds, .hooks = hooks };
            }

            pub fn init(gpa: std.mem.Allocator, cull_bounds: geom.Rect) Self {
                return initWithHooks(gpa, cull_bounds, default_hooks);
            }

            pub fn deinit(self: *Self) void {
                for (self.ops.items) |*op| releaseOpHandles(op);
                self.grad_stops.deinit(self.gpa);
                self.ops.deinit(self.gpa);
            }

            pub fn save(self: *Self) !void {
                self.save_depth += 1;
                try self.ops.append(self.gpa, .save);
            }

            pub fn restore(self: *Self) !void {
                if (self.save_depth == 0) return error.UnbalancedRestore;
                self.save_depth -= 1;
                try self.ops.append(self.gpa, .restore);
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

            pub fn clipRect(self: *Self, rect: geom.Rect) !void {
                try self.ops.append(self.gpa, .{ .clip_rect = rect });
            }

            pub fn clipRoundedRect(self: *Self, rect: geom.Rect, radii: geom.CornerRadii) !void {
                try self.ops.append(self.gpa, .{ .clip_rrect = .{ .rect = rect, .radii = radii } });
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

            pub fn fillRadialGradient(self: *Self, rect: geom.Rect, radii: geom.CornerRadii, grad: geom.RadialGradient) !void {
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

            pub fn fillBoxShadow(self: *Self, shadow: BoxShadow) !void {
                try self.ops.append(self.gpa, .{ .box_shadow = shadow });
            }

            pub fn applyBackdropFilter(self: *Self, filter: geom.BackdropFilter) !void {
                try self.ops.append(self.gpa, .{ .backdrop_filter = filter });
            }

            pub fn drawLine(self: *Self, p0: geom.Point, p1: geom.Point, color: geom.Color, width: f32) !void {
                try self.ops.append(self.gpa, .{ .draw_line = .{ .p0 = p0, .p1 = p1, .color = color, .width = width } });
            }

            pub fn fillPath(self: *Self, path: Path, color: geom.Color) !void {
                if (path.inner == null) return;
                var retained = path.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .fill_path = .{ .path = retained, .bounds = path.bounds(), .color = color } });
            }

            pub fn strokePath(self: *Self, path: Path, color: geom.Color, width: f32) !void {
                if (path.inner == null) return;
                var retained = path.retain();
                errdefer retained.release();
                try self.ops.append(self.gpa, .{ .stroke_path = .{ .path = retained, .bounds = path.bounds(), .color = color, .width = width } });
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
                    .tex_w = tex.w,
                    .tex_h = tex.h,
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

            pub fn drawExternalTexture(self: *Self, cmd: ExternalTextureCommand) !void {
                try self.ops.append(self.gpa, .{ .draw_external_texture = cmd });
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

                var native_dl: ?*anyopaque = null;
                if (self.hooks.dl_try_build_static) |buildFn| {
                    native_dl = buildFn(self.cull_bounds, owned_ops, owned_stops);
                }
                errdefer if (native_dl != null) {
                    if (self.hooks.dl_release) |relFn| relFn(native_dl);
                };

                const inner = try self.gpa.create(DisplayList.Inner);
                self.ops.clearRetainingCapacity();
                self.grad_stops.clearRetainingCapacity();

                inner.* = .{
                    .gpa = self.gpa,
                    .cull_bounds = self.cull_bounds,
                    .ops = owned_ops,
                    .grad_stops = owned_stops,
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

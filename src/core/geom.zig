//! Core 2D geometry, color, gradient, and color-space value types.

const std = @import("std");

pub const Point = struct {
    x: f32 = 0,
    y: f32 = 0,

    pub fn zero() Point {
        return .{};
    }

    pub fn add(self: Point, other: Point) Point {
        return .{ .x = self.x + other.x, .y = self.y + other.y };
    }
};

pub const Size = struct {
    w: f32 = 0,
    h: f32 = 0,
};

pub const ISize = struct {
    w: i32 = 0,
    h: i32 = 0,
};

pub const Rect = struct {
    x: f32 = 0,
    y: f32 = 0,
    w: f32 = 0,
    h: f32 = 0,

    pub fn zero() Rect {
        return .{};
    }

    pub fn isValid(self: Rect) bool {
        return std.math.isFinite(self.x) and std.math.isFinite(self.y) and
            std.math.isFinite(self.w) and std.math.isFinite(self.h) and
            self.w > 0 and self.h > 0;
    }

    pub fn area(self: Rect) f32 {
        if (!self.isValid()) return 0;
        return self.w * self.h;
    }

    pub fn intersect(a: Rect, b: Rect) Rect {
        const x0 = @max(a.x, b.x);
        const y0 = @max(a.y, b.y);
        const x1 = @min(a.x + a.w, b.x + b.w);
        const y1 = @min(a.y + a.h, b.y + b.h);
        if (x1 <= x0 or y1 <= y0) return .{};
        return .{ .x = x0, .y = y0, .w = x1 - x0, .h = y1 - y0 };
    }

    pub fn unionRect(a: Rect, b: Rect) Rect {
        if (!a.isValid()) return if (b.isValid()) b else .{};
        if (!b.isValid()) return a;
        const x0 = @min(a.x, b.x);
        const y0 = @min(a.y, b.y);
        const x1 = @max(a.x + a.w, b.x + b.w);
        const y1 = @max(a.y + a.h, b.y + b.h);
        return .{ .x = x0, .y = y0, .w = x1 - x0, .h = y1 - y0 };
    }

    pub fn overlaps(a: Rect, b: Rect) bool {
        return intersect(a, b).isValid();
    }

    pub fn expand(self: Rect, pad: f32) Rect {
        if (!self.isValid()) return .{};
        const nx = self.x - pad;
        const ny = self.y - pad;
        const nw = self.w + pad * 2.0;
        const nh = self.h + pad * 2.0;
        if (nw <= 0 or nh <= 0) return .{};
        return .{ .x = nx, .y = ny, .w = nw, .h = nh };
    }
};

pub const CornerRadii = struct {
    top_left: f32 = 0,
    top_right: f32 = 0,
    bottom_right: f32 = 0,
    bottom_left: f32 = 0,

    pub fn all(r: f32) CornerRadii {
        return .{ .top_left = r, .top_right = r, .bottom_right = r, .bottom_left = r };
    }

    pub fn isZero(self: CornerRadii) bool {
        return self.top_left <= 0 and self.top_right <= 0 and
            self.bottom_right <= 0 and self.bottom_left <= 0;
    }

    pub fn hash(self: CornerRadii) u64 {
        var h: u64 = 0xcbf29ce484222325;
        inline for (.{ self.top_left, self.top_right, self.bottom_right, self.bottom_left }) |v| {
            const norm: f32 = if (v == 0) 0 else v;
            const bits: u32 = @bitCast(norm);
            h = (h ^ bits) *% 0x100000001b3;
        }
        return h;
    }
};

pub const RRect = struct {
    rect: Rect = .{},
    radii: CornerRadii = .{},
};

pub const LayerTransform = struct {
    tx: f32 = 0,
    ty: f32 = 0,
    sx: f32 = 1,
    sy: f32 = 1,
    rotation_deg: f32 = 0,
    origin_x: f32 = 0.5,
    origin_y: f32 = 0.5,
};

/// 2D affine matrix `[a c tx; b d ty; 0 0 1]` in top-left screen-Y-down coordinates.
pub const Mat2D = struct {
    a: f32 = 1,
    b: f32 = 0,
    c: f32 = 0,
    d: f32 = 1,
    tx: f32 = 0,
    ty: f32 = 0,

    pub fn identity() Mat2D {
        return .{};
    }

    pub fn translate(self: Mat2D, dx: f32, dy: f32) Mat2D {
        return .{
            .a = self.a,
            .b = self.b,
            .c = self.c,
            .d = self.d,
            .tx = self.tx + self.a * dx + self.c * dy,
            .ty = self.ty + self.b * dx + self.d * dy,
        };
    }

    pub fn scale(self: Mat2D, sx: f32, sy: f32) Mat2D {
        return .{
            .a = self.a * sx,
            .b = self.b * sx,
            .c = self.c * sy,
            .d = self.d * sy,
            .tx = self.tx,
            .ty = self.ty,
        };
    }

    pub fn rotateDeg(self: Mat2D, deg: f32) Mat2D {
        if (deg == 0) return self;
        const rad = deg * std.math.pi / 180.0;
        const cs = @cos(rad);
        const sn = @sin(rad);
        return .{
            .a = self.a * cs + self.c * sn,
            .b = self.b * cs + self.d * sn,
            .c = -self.a * sn + self.c * cs,
            .d = -self.b * sn + self.d * cs,
            .tx = self.tx,
            .ty = self.ty,
        };
    }

    pub fn applyTransform(self: Mat2D, xf: LayerTransform, pivot_w: f32, pivot_h: f32) Mat2D {
        const ox = xf.origin_x * pivot_w;
        const oy = xf.origin_y * pivot_h;
        var m = self.translate(ox + xf.tx, oy + xf.ty);
        if (xf.rotation_deg != 0) m = m.rotateDeg(xf.rotation_deg);
        if (xf.sx != 1 or xf.sy != 1) m = m.scale(xf.sx, xf.sy);
        return m.translate(-ox, -oy);
    }

    pub fn mapPoint(self: Mat2D, x: f32, y: f32) Point {
        return .{
            .x = self.a * x + self.c * y + self.tx,
            .y = self.b * x + self.d * y + self.ty,
        };
    }

    pub fn mapRect(self: Mat2D, r: Rect) Rect {
        if (!r.isValid()) return .{};
        const p0 = self.mapPoint(r.x, r.y);
        const p1 = self.mapPoint(r.x + r.w, r.y);
        const p2 = self.mapPoint(r.x, r.y + r.h);
        const p3 = self.mapPoint(r.x + r.w, r.y + r.h);
        const min_x = @min(@min(p0.x, p1.x), @min(p2.x, p3.x));
        const min_y = @min(@min(p0.y, p1.y), @min(p2.y, p3.y));
        const max_x = @max(@max(p0.x, p1.x), @max(p2.x, p3.x));
        const max_y = @max(@max(p0.y, p1.y), @max(p2.y, p3.y));
        return .{ .x = min_x, .y = min_y, .w = max_x - min_x, .h = max_y - min_y };
    }

    pub fn maxAxisScale(self: Mat2D) f32 {
        const sx = @sqrt(self.a * self.a + self.b * self.b);
        const sy = @sqrt(self.c * self.c + self.d * self.d);
        return @max(sx, sy);
    }

    pub fn hash(self: Mat2D) u64 {
        var h: u64 = 0xcbf29ce484222325;
        inline for (.{ self.a, self.b, self.c, self.d, self.tx, self.ty }) |v| {
            // Normalize -0.0 -> +0.0 so identical transforms hash deterministically.
            const norm: f32 = if (v == 0) 0 else v;
            const bits: u32 = @bitCast(norm);
            h = (h ^ bits) *% 0x100000001b3;
        }
        return h;
    }
};

pub const Color = struct {
    r: f32 = 0,
    g: f32 = 0,
    b: f32 = 0,
    a: f32 = 1,

    pub fn rgba(r: f32, g: f32, b: f32, a: f32) Color {
        return .{ .r = r, .g = g, .b = b, .a = a };
    }

    pub fn hex(rgb: u24) Color {
        return hexAlpha(rgb, 1.0);
    }

    pub fn hexAlpha(rgb: u24, a: f32) Color {
        const rf: f32 = @floatFromInt((rgb >> 16) & 0xFF);
        const gf: f32 = @floatFromInt((rgb >> 8) & 0xFF);
        const bf: f32 = @floatFromInt(rgb & 0xFF);
        return .{ .r = rf / 255.0, .g = gf / 255.0, .b = bf / 255.0, .a = a };
    }
};

pub const GradientStop = struct {
    offset: f32,
    color: Color,
};

pub const LinearGradient = struct {
    start: Point,
    end: Point,
    stops: []const GradientStop,
};

pub const RadialGradient = struct {
    center: Point,
    radius: f32,
    stops: []const GradientStop,
};

pub const SweepGradient = struct {
    center: Point,
    start_deg: f32 = 0.0,
    end_deg: f32 = 360.0,
    stops: []const GradientStop,
};

pub const StrokeCap = enum(u8) {
    butt,
    round,
    square,
};

pub const StrokeJoin = enum(u8) {
    miter,
    round,
    bevel,
};

pub const StrokeStyle = struct {
    width: f32 = 1.0,
    cap: StrokeCap = .round,
    join: StrokeJoin = .round,
    miter_limit: f32 = 4.0,
    dash: []const f32 = &.{},
    dash_offset: f32 = 0.0,
};

pub const BlendMode = enum(u8) {
    clear,
    source,
    source_over,
    destination_out,
    plus,
    multiply,
};

/// Exact premultiplied W3C / Porter-Duff blend evaluation on normalized `[0..1]` RGBA.
pub fn blendPremul(src: [4]f32, dst: [4]f32, mode: BlendMode) [4]f32 {
    const s = [4]f32{
        std.math.clamp(src[0], 0.0, 1.0),
        std.math.clamp(src[1], 0.0, 1.0),
        std.math.clamp(src[2], 0.0, 1.0),
        std.math.clamp(src[3], 0.0, 1.0),
    };
    const d = [4]f32{
        std.math.clamp(dst[0], 0.0, 1.0),
        std.math.clamp(dst[1], 0.0, 1.0),
        std.math.clamp(dst[2], 0.0, 1.0),
        std.math.clamp(dst[3], 0.0, 1.0),
    };
    return switch (mode) {
        .clear => .{ 0, 0, 0, 0 },
        .source => s,
        .source_over => .{
            std.math.clamp(s[0] + d[0] * (1.0 - s[3]), 0.0, 1.0),
            std.math.clamp(s[1] + d[1] * (1.0 - s[3]), 0.0, 1.0),
            std.math.clamp(s[2] + d[2] * (1.0 - s[3]), 0.0, 1.0),
            std.math.clamp(s[3] + d[3] * (1.0 - s[3]), 0.0, 1.0),
        },
        .destination_out => .{
            d[0] * (1.0 - s[3]),
            d[1] * (1.0 - s[3]),
            d[2] * (1.0 - s[3]),
            d[3] * (1.0 - s[3]),
        },
        .plus => .{
            @min(1.0, s[0] + d[0]),
            @min(1.0, s[1] + d[1]),
            @min(1.0, s[2] + d[2]),
            @min(1.0, s[3] + d[3]),
        },
        .multiply => .{
            std.math.clamp(s[0] * (1.0 - d[3]) + d[0] * (1.0 - s[3]) + s[0] * d[0], 0.0, 1.0),
            std.math.clamp(s[1] * (1.0 - d[3]) + d[1] * (1.0 - s[3]) + s[1] * d[1], 0.0, 1.0),
            std.math.clamp(s[2] * (1.0 - d[3]) + d[2] * (1.0 - s[3]) + s[2] * d[2], 0.0, 1.0),
            std.math.clamp(s[3] + d[3] * (1.0 - s[3]), 0.0, 1.0),
        },
    };
}

/// 4x5 row-major RGBA color matrix (normalized `[0..1]` coefficients and bias column `[4,9,14,19]`)
/// or foreground Porter-Duff / separable blend filter.
pub const ColorFilter = union(enum) {
    matrix: [20]f32,
    blend: struct {
        color: Color,
        mode: BlendMode = .source_over,
    },

    pub fn identity() ColorFilter {
        return .{ .matrix = .{
            1, 0, 0, 0, 0,
            0, 1, 0, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 0, 1, 0,
        } };
    }

    pub fn grayscale() ColorFilter {
        return .{ .matrix = .{
            0.2126, 0.7152, 0.0722, 0, 0,
            0.2126, 0.7152, 0.0722, 0, 0,
            0.2126, 0.7152, 0.0722, 0, 0,
            0,      0,      0,      1, 0,
        } };
    }

    pub fn sepia() ColorFilter {
        return .{ .matrix = .{
            0.393, 0.769, 0.189, 0, 0,
            0.349, 0.686, 0.168, 0, 0,
            0.272, 0.534, 0.131, 0, 0,
            0,     0,     0,     1, 0,
        } };
    }

    pub fn invert() ColorFilter {
        return .{ .matrix = .{
            -1, 0,  0,  0, 1,
            0,  -1, 0,  0, 1,
            0,  0,  -1, 0, 1,
            0,  0,  0,  1, 0,
        } };
    }

    pub fn tint(color: Color, mode: BlendMode) ColorFilter {
        return .{ .blend = .{ .color = color, .mode = mode } };
    }

    pub fn evalPremul(self: ColorFilter, pm: [4]f32) [4]f32 {
        return switch (self) {
            .matrix => |m| {
                const a = std.math.clamp(pm[3], 0.0, 1.0);
                const inv_a: f32 = if (a > 1e-5) 1.0 / a else 0.0;
                const ur = std.math.clamp(pm[0] * inv_a, 0.0, 1.0);
                const ug = std.math.clamp(pm[1] * inv_a, 0.0, 1.0);
                const ub = std.math.clamp(pm[2] * inv_a, 0.0, 1.0);
                const nr = std.math.clamp(m[0] * ur + m[1] * ug + m[2] * ub + m[3] * a + m[4], 0.0, 1.0);
                const ng = std.math.clamp(m[5] * ur + m[6] * ug + m[7] * ub + m[8] * a + m[9], 0.0, 1.0);
                const nb = std.math.clamp(m[10] * ur + m[11] * ug + m[12] * ub + m[13] * a + m[14], 0.0, 1.0);
                const na = std.math.clamp(m[15] * ur + m[16] * ug + m[17] * ub + m[18] * a + m[19], 0.0, 1.0);
                return .{ nr * na, ng * na, nb * na, na };
            },
            .blend => |b| {
                const fa = std.math.clamp(b.color.a, 0.0, 1.0);
                const fg = [4]f32{
                    std.math.clamp(b.color.r, 0.0, 1.0) * fa,
                    std.math.clamp(b.color.g, 0.0, 1.0) * fa,
                    std.math.clamp(b.color.b, 0.0, 1.0) * fa,
                    fa,
                };
                return blendPremul(fg, pm, b.mode);
            },
        };
    }

    pub fn evalColor(self: ColorFilter, c: Color) Color {
        const a = std.math.clamp(c.a, 0.0, 1.0);
        const pm = [4]f32{
            std.math.clamp(c.r, 0.0, 1.0) * a,
            std.math.clamp(c.g, 0.0, 1.0) * a,
            std.math.clamp(c.b, 0.0, 1.0) * a,
            a,
        };
        const out_pm = self.evalPremul(pm);
        if (out_pm[3] <= 1e-5) return .{ .r = 0, .g = 0, .b = 0, .a = 0 };
        const inv_a = 1.0 / out_pm[3];
        return .{
            .r = std.math.clamp(out_pm[0] * inv_a, 0.0, 1.0),
            .g = std.math.clamp(out_pm[1] * inv_a, 0.0, 1.0),
            .b = std.math.clamp(out_pm[2] * inv_a, 0.0, 1.0),
            .a = out_pm[3],
        };
    }
};

pub const ImageFilter = union(enum) {
    blur: struct {
        sigma_x: f32,
        sigma_y: f32,
    },

    pub fn blurUniform(sigma: f32) ImageFilter {
        const s = if (std.math.isFinite(sigma) and sigma > 0) sigma else 0;
        return .{ .blur = .{ .sigma_x = s, .sigma_y = s } };
    }

    pub fn blurXY(sigma_x: f32, sigma_y: f32) ImageFilter {
        return .{ .blur = .{
            .sigma_x = if (std.math.isFinite(sigma_x) and sigma_x > 0) sigma_x else 0,
            .sigma_y = if (std.math.isFinite(sigma_y) and sigma_y > 0) sigma_y else 0,
        } };
    }
};

pub const LayerOptions = struct {
    opacity: f32 = 1.0,
    blend_mode: BlendMode = .source_over,
    color_filter: ?ColorFilter = null,
    image_filter: ?ImageFilter = null,
};

pub const Sampling = enum(u8) {
    nearest,
    linear,
};

pub const Rotation = enum(u16) {
    r0 = 0,
    r90 = 90,
    r180 = 180,
    r270 = 270,

    pub fn uprightSize(self: Rotation, coded_w: u32, coded_h: u32) struct { w: u32, h: u32 } {
        return switch (self) {
            .r90, .r270 => .{ .w = coded_h, .h = coded_w },
            .r0, .r180 => .{ .w = coded_w, .h = coded_h },
        };
    }
};

pub const ColorMatrix = enum(u8) {
    bt709,
    bt601,
};

pub const ColorRange = enum(u8) {
    limited,
    full,
};

pub const ColorSpace = struct {
    matrix: ColorMatrix = .bt709,
    range: ColorRange = .limited,
};

pub const BackdropFilter = struct {
    rect: Rect,
    radii: CornerRadii = .{},
    blur_sigma: f32 = 0,
    tint: Color = Color.rgba(0, 0, 0, 0),
    opacity: f32 = 1.0,
};

test "Rect intersection, union, and Mat2D hash stability" {
    const a = Rect{ .x = 10, .y = 20, .w = 100, .h = 50 };
    const b = Rect{ .x = 60, .y = 40, .w = 80, .h = 60 };
    const inter = Rect.intersect(a, b);
    try std.testing.expectEqual(@as(f32, 60), inter.x);
    try std.testing.expectEqual(@as(f32, 40), inter.y);
    try std.testing.expectEqual(@as(f32, 50), inter.w);
    try std.testing.expectEqual(@as(f32, 30), inter.h);

    const m_pos = Mat2D{ .tx = 0.0, .ty = 0.0 };
    const m_neg = Mat2D{ .tx = -0.0, .ty = -0.0 };
    try std.testing.expectEqual(m_pos.hash(), m_neg.hash());

    const rot = Mat2D.identity().rotateDeg(90);
    const mapped = rot.mapRect(.{ .x = 0, .y = 0, .w = 40, .h = 20 });
    try std.testing.expectApproxEqAbs(@as(f32, 20), mapped.w, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 40), mapped.h, 1e-4);
}

test "blendPremul 6 modes, ColorFilter matrix/blend presets, and ImageFilter blur sanitization" {
    const src = [4]f32{ 0.4, 0.25, 0.1, 0.5 };
    const dst = [4]f32{ 0.2, 0.4, 0.5, 0.5 };

    const out_clear = blendPremul(src, dst, .clear);
    try std.testing.expectEqual([4]f32{ 0, 0, 0, 0 }, out_clear);

    const out_src = blendPremul(src, dst, .source);
    try std.testing.expectEqual(src, out_src);

    const out_over = blendPremul(src, dst, .source_over);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), out_over[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), out_over[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), out_over[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_over[3], 1e-5);

    const out_dout = blendPremul(src, dst, .destination_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.10), out_dout[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), out_dout[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out_dout[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out_dout[3], 1e-5);

    const out_plus = blendPremul(src, dst, .plus);
    try std.testing.expectApproxEqAbs(@as(f32, 0.60), out_plus[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), out_plus[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.60), out_plus[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.00), out_plus[3], 1e-5);

    const out_mul = blendPremul(src, dst, .multiply);
    try std.testing.expectApproxEqAbs(@as(f32, 0.38), out_mul[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.425), out_mul[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), out_mul[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_mul[3], 1e-5);

    const id_c = ColorFilter.identity().evalColor(Color.rgba(0.2, 0.5, 0.8, 0.5));
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), id_c.r, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), id_c.g, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), id_c.b, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), id_c.a, 1e-4);

    const inv_c = ColorFilter.invert().evalColor(Color.rgba(0.2, 0.6, 0.9, 0.5));
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), inv_c.r, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), inv_c.g, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), inv_c.b, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), inv_c.a, 1e-4);

    const gray_c = ColorFilter.grayscale().evalColor(Color.rgba(1.0, 0.0, 0.0, 1.0));
    try std.testing.expectApproxEqAbs(@as(f32, 0.2126), gray_c.r, 1e-4);
    try std.testing.expectApproxEqAbs(gray_c.r, gray_c.g, 1e-5);
    try std.testing.expectApproxEqAbs(gray_c.r, gray_c.b, 1e-5);

    const sepia_c = ColorFilter.sepia().evalColor(Color.rgba(1.0, 1.0, 1.0, 1.0));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sepia_c.r, 1e-4);
    try std.testing.expect(sepia_c.g > sepia_c.b);

    const tint_pm = ColorFilter.tint(Color.rgba(0.0, 1.0, 0.5, 1.0), .multiply).evalPremul(.{ 1.0, 0.5, 0.5, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), tint_pm[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), tint_pm[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), tint_pm[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tint_pm[3], 1e-5);

    const bu = ImageFilter.blurUniform(-3.0);
    try std.testing.expectEqual(@as(f32, 0.0), bu.blur.sigma_x);
    try std.testing.expectEqual(@as(f32, 0.0), bu.blur.sigma_y);
    const bxy = ImageFilter.blurXY(4.5, std.math.nan(f32));
    try std.testing.expectEqual(@as(f32, 4.5), bxy.blur.sigma_x);
    try std.testing.expectEqual(@as(f32, 0.0), bxy.blur.sigma_y);
}

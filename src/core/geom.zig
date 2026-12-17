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

pub const BlendMode = enum(u8) {
    clear,
    source,
    source_over,
    destination_out,
    plus,
    multiply,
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

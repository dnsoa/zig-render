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

    /// Right-multiply `self * other` in 2D affine form.
    pub fn concat(self: Mat2D, other: Mat2D) Mat2D {
        return .{
            .a = self.a * other.a + self.c * other.b,
            .b = self.b * other.a + self.d * other.b,
            .c = self.a * other.c + self.c * other.d,
            .d = self.b * other.c + self.d * other.d,
            .tx = self.a * other.tx + self.c * other.ty + self.tx,
            .ty = self.b * other.tx + self.d * other.ty + self.ty,
        };
    }

    pub fn invert(self: Mat2D) ?Mat2D {
        const det = self.a * self.d - self.b * self.c;
        if (@abs(det) < 1e-8 or !std.math.isFinite(det)) return null;
        const inv_det = 1.0 / det;
        const ia = self.d * inv_det;
        const ib = -self.b * inv_det;
        const ic = -self.c * inv_det;
        const id = self.a * inv_det;
        return .{
            .a = ia,
            .b = ib,
            .c = ic,
            .d = id,
            .tx = -(ia * self.tx + ic * self.ty),
            .ty = -(ib * self.tx + id * self.ty),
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

    pub const transparent: Color = .{ .r = 0, .g = 0, .b = 0, .a = 0 };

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

    /// Construct a `Color` (stored in canonical extended-sRGB) from linear-light Rec.709/sRGB
    /// components (`> 1.0` preserves HDR headroom; `< 0.0` preserves wide-gamut excursions).
    pub fn fromLinearRgba(lr: f32, lg: f32, lb: f32, a: f32) Color {
        return .{
            .r = linearToSrgb(lr),
            .g = linearToSrgb(lg),
            .b = linearToSrgb(lb),
            .a = a,
        };
    }

    /// Convert extended-sRGB `Color` to linear-light Rec.709/sRGB `[r, g, b, a]`.
    pub fn toLinearRgba(self: Color) [4]f32 {
        return .{
            srgbToLinear(self.r),
            srgbToLinear(self.g),
            srgbToLinear(self.b),
            self.a,
        };
    }

    /// Construct a Display P3 (sRGB transfer, SMPTE EG 432-1 D65 primaries) color in canonical extended-sRGB.
    pub fn displayP3(r: f32, g: f32, b: f32, a: f32) Color {
        const lin_p3 = [3]f32{ srgbToLinear(r), srgbToLinear(g), srgbToLinear(b) };
        const lin_709 = convertLinearGamut(lin_p3, .display_p3, .bt709);
        return fromLinearRgba(lin_709[0], lin_709[1], lin_709[2], a);
    }

    /// Construct an ITU-R BT.2020 (sRGB transfer, D65 primaries) wide-gamut color in canonical extended-sRGB.
    pub fn rec2020(r: f32, g: f32, b: f32, a: f32) Color {
        const lin_2020 = [3]f32{ srgbToLinear(r), srgbToLinear(g), srgbToLinear(b) };
        const lin_709 = convertLinearGamut(lin_2020, .bt2020, .bt709);
        return fromLinearRgba(lin_709[0], lin_709[1], lin_709[2], a);
    }

    /// Construct a `Color` from arbitrary `(primaries, transfer)` encoded components (`sdr_white_nits` anchors PQ/HLG).
    pub fn fromColorSpace(r: f32, g: f32, b: f32, a: f32, cs: ColorSpace, sdr_white_nits: f32) Color {
        const lin_src = decodeTransferToLinear(.{ r, g, b }, cs.transfer, sdr_white_nits);
        const lin_709 = convertLinearGamut(lin_src, cs.primaries, .bt709);
        return fromLinearRgba(lin_709[0], lin_709[1], lin_709[2], a);
    }

    /// Convert `Color` into target `cs` `(primaries, transfer)` `[r, g, b, a]`.
    pub fn toColorSpace(self: Color, cs: ColorSpace, sdr_white_nits: f32) [4]f32 {
        const lin_709 = [3]f32{ srgbToLinear(self.r), srgbToLinear(self.g), srgbToLinear(self.b) };
        const lin_dst = convertLinearGamut(lin_709, .bt709, cs.primaries);
        const enc = encodeLinearToTransfer(lin_dst, cs.transfer, sdr_white_nits);
        return .{ enc[0], enc[1], enc[2], self.a };
    }

    /// True when any RGB channel lies outside standard `[0..1]` sRGB (wide-gamut or HDR > 1.0).
    pub fn isExtended(self: Color) bool {
        return self.r < 0.0 or self.r > 1.0 or
            self.g < 0.0 or self.g > 1.0 or
            self.b < 0.0 or self.b > 1.0;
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

pub const FillRule = enum(u8) {
    non_zero = 0,
    even_odd = 1,
};

pub const RadialGradient = struct {
    center: Point,
    radius: f32,
    radius_y: f32 = 0.0,
    start_center: ?Point = null,
    start_radius: f32 = 0.0,
    stops: []const GradientStop,

    pub fn isConical(self: RadialGradient) bool {
        if (self.start_radius > 0.0) return true;
        if (self.start_center) |sc| {
            return @abs(sc.x - self.center.x) > 1e-4 or @abs(sc.y - self.center.y) > 1e-4;
        }
        return false;
    }
};

pub const SweepGradient = struct {
    center: Point,
    start_deg: f32 = 0.0,
    end_deg: f32 = 360.0,
    stops: []const GradientStop,
};

pub const PaintBrush = union(enum) {
    solid: Color,
    linear_gradient: LinearGradient,
    radial_gradient: RadialGradient,
    sweep_gradient: SweepGradient,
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
    clear = 0,
    source = 1,
    source_over = 2,
    destination_out = 3,
    plus = 4,
    multiply = 5,
    screen = 6,
    overlay = 7,
    darken = 8,
    lighten = 9,
    source_in = 10,
    source_atop = 11,
    destination_over = 12,
    destination_in = 13,
    xor = 14,
    difference = 15,
};

fn overlayChannel(sc: f32, sa: f32, dc: f32, da: f32) f32 {
    const b = if (2.0 * dc <= da)
        2.0 * sc * dc
    else
        sa * da - 2.0 * (da - dc) * (sa - sc);
    return sc * (1.0 - da) + dc * (1.0 - sa) + b;
}

/// Exact premultiplied W3C / Porter-Duff blend evaluation on `[0..max_val]` RGBA.
pub fn blendPremulWithHeadroom(src: [4]f32, dst: [4]f32, mode: BlendMode, max_val: f32) [4]f32 {
    const hi = @max(max_val, 1.0);
    const s = [4]f32{
        std.math.clamp(src[0], 0.0, hi),
        std.math.clamp(src[1], 0.0, hi),
        std.math.clamp(src[2], 0.0, hi),
        std.math.clamp(src[3], 0.0, 1.0),
    };
    const d = [4]f32{
        std.math.clamp(dst[0], 0.0, hi),
        std.math.clamp(dst[1], 0.0, hi),
        std.math.clamp(dst[2], 0.0, hi),
        std.math.clamp(dst[3], 0.0, 1.0),
    };
    const sa = s[3];
    const da = d[3];
    const inv_sa = 1.0 - sa;
    const inv_da = 1.0 - da;
    const union_a = std.math.clamp(sa + da * inv_sa, 0.0, 1.0);
    return switch (mode) {
        .clear => .{ 0, 0, 0, 0 },
        .source => s,
        .source_over => .{
            std.math.clamp(s[0] + d[0] * inv_sa, 0.0, hi),
            std.math.clamp(s[1] + d[1] * inv_sa, 0.0, hi),
            std.math.clamp(s[2] + d[2] * inv_sa, 0.0, hi),
            union_a,
        },
        .destination_out => .{
            d[0] * inv_sa,
            d[1] * inv_sa,
            d[2] * inv_sa,
            d[3] * inv_sa,
        },
        .plus => .{
            @min(hi, s[0] + d[0]),
            @min(hi, s[1] + d[1]),
            @min(hi, s[2] + d[2]),
            @min(1.0, sa + da),
        },
        .multiply => .{
            std.math.clamp(s[0] * inv_da + d[0] * inv_sa + s[0] * d[0], 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1] * inv_sa + s[1] * d[1], 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2] * inv_sa + s[2] * d[2], 0.0, hi),
            union_a,
        },
        .screen => .{
            std.math.clamp(s[0] + d[0] - s[0] * d[0], 0.0, hi),
            std.math.clamp(s[1] + d[1] - s[1] * d[1], 0.0, hi),
            std.math.clamp(s[2] + d[2] - s[2] * d[2], 0.0, hi),
            union_a,
        },
        .overlay => .{
            std.math.clamp(overlayChannel(s[0], sa, d[0], da), 0.0, hi),
            std.math.clamp(overlayChannel(s[1], sa, d[1], da), 0.0, hi),
            std.math.clamp(overlayChannel(s[2], sa, d[2], da), 0.0, hi),
            union_a,
        },
        .darken => .{
            std.math.clamp(s[0] * inv_da + d[0] * inv_sa + @min(s[0] * da, d[0] * sa), 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1] * inv_sa + @min(s[1] * da, d[1] * sa), 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2] * inv_sa + @min(s[2] * da, d[2] * sa), 0.0, hi),
            union_a,
        },
        .lighten => .{
            std.math.clamp(s[0] * inv_da + d[0] * inv_sa + @max(s[0] * da, d[0] * sa), 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1] * inv_sa + @max(s[1] * da, d[1] * sa), 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2] * inv_sa + @max(s[2] * da, d[2] * sa), 0.0, hi),
            union_a,
        },
        .source_in => .{
            std.math.clamp(s[0] * da, 0.0, hi),
            std.math.clamp(s[1] * da, 0.0, hi),
            std.math.clamp(s[2] * da, 0.0, hi),
            std.math.clamp(sa * da, 0.0, 1.0),
        },
        .source_atop => .{
            std.math.clamp(s[0] * da + d[0] * inv_sa, 0.0, hi),
            std.math.clamp(s[1] * da + d[1] * inv_sa, 0.0, hi),
            std.math.clamp(s[2] * da + d[2] * inv_sa, 0.0, hi),
            da,
        },
        .destination_over => .{
            std.math.clamp(s[0] * inv_da + d[0], 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1], 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2], 0.0, hi),
            union_a,
        },
        .destination_in => .{
            std.math.clamp(d[0] * sa, 0.0, hi),
            std.math.clamp(d[1] * sa, 0.0, hi),
            std.math.clamp(d[2] * sa, 0.0, hi),
            std.math.clamp(da * sa, 0.0, 1.0),
        },
        .xor => .{
            std.math.clamp(s[0] * inv_da + d[0] * inv_sa, 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1] * inv_sa, 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2] * inv_sa, 0.0, hi),
            std.math.clamp(sa * inv_da + da * inv_sa, 0.0, 1.0),
        },
        .difference => .{
            std.math.clamp(s[0] * inv_da + d[0] * inv_sa + @abs(s[0] * da - d[0] * sa), 0.0, hi),
            std.math.clamp(s[1] * inv_da + d[1] * inv_sa + @abs(s[1] * da - d[1] * sa), 0.0, hi),
            std.math.clamp(s[2] * inv_da + d[2] * inv_sa + @abs(s[2] * da - d[2] * sa), 0.0, hi),
            union_a,
        },
    };
}

/// Exact premultiplied W3C / Porter-Duff blend evaluation on normalized `[0..1]` RGBA.
pub fn blendPremul(src: [4]f32, dst: [4]f32, mode: BlendMode) [4]f32 {
    return blendPremulWithHeadroom(src, dst, mode, 1.0);
}

/// Evaluate Porter-Duff blend in physical linear light from straight sRGB/extended-sRGB `Color`s,
/// returning the resulting `Color` in extended-sRGB.
pub fn blendColorsLinear(src: Color, dst: Color, mode: BlendMode, max_headroom: f32) Color {
    const hi = @max(max_headroom, 1.0);
    const sa = std.math.clamp(src.a, 0.0, 1.0);
    const da = std.math.clamp(dst.a, 0.0, 1.0);
    const sl = [4]f32{
        std.math.clamp(srgbToLinear(src.r), 0.0, hi) * sa,
        std.math.clamp(srgbToLinear(src.g), 0.0, hi) * sa,
        std.math.clamp(srgbToLinear(src.b), 0.0, hi) * sa,
        sa,
    };
    const dl = [4]f32{
        std.math.clamp(srgbToLinear(dst.r), 0.0, hi) * da,
        std.math.clamp(srgbToLinear(dst.g), 0.0, hi) * da,
        std.math.clamp(srgbToLinear(dst.b), 0.0, hi) * da,
        da,
    };
    const out = blendPremulWithHeadroom(sl, dl, mode, hi);
    if (out[3] <= 1e-5) return .{ .r = 0, .g = 0, .b = 0, .a = 0 };
    const inv_a = 1.0 / out[3];
    return Color.fromLinearRgba(out[0] * inv_a, out[1] * inv_a, out[2] * inv_a, out[3]);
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

    pub fn evalPremulPipeline(self: ColorFilter, pm: [4]f32, pipeline: ColorPipeline) [4]f32 {
        if (!pipeline.useLinearBacking()) return self.evalPremul(pm);
        const hi = pipeline.effectiveHeadroom();
        return switch (self) {
            .matrix => |m| {
                const a = std.math.clamp(pm[3], 0.0, 1.0);
                const inv_a: f32 = if (a > 1e-5) 1.0 / a else 0.0;
                const ur = std.math.clamp(pm[0] * inv_a, 0.0, hi);
                const ug = std.math.clamp(pm[1] * inv_a, 0.0, hi);
                const ub = std.math.clamp(pm[2] * inv_a, 0.0, hi);
                const nr = std.math.clamp(m[0] * ur + m[1] * ug + m[2] * ub + m[3] * a + m[4], 0.0, hi);
                const ng = std.math.clamp(m[5] * ur + m[6] * ug + m[7] * ub + m[8] * a + m[9], 0.0, hi);
                const nb = std.math.clamp(m[10] * ur + m[11] * ug + m[12] * ub + m[13] * a + m[14], 0.0, hi);
                const na = std.math.clamp(m[15] * ur + m[16] * ug + m[17] * ub + m[18] * a + m[19], 0.0, 1.0);
                return .{ nr * na, ng * na, nb * na, na };
            },
            .blend => |b| {
                const fa = std.math.clamp(b.color.a, 0.0, 1.0);
                var lin = [3]f32{ srgbToLinear(b.color.r), srgbToLinear(b.color.g), srgbToLinear(b.color.b) };
                if (hi <= 1.001 and @max(@max(lin[0], lin[1]), lin[2]) > 1.001) {
                    lin = toneMapHdrToSdr(lin);
                }
                const dst_lin = convertLinearGamut(lin, .bt709, pipeline.primaries);
                const fg = [4]f32{
                    std.math.clamp(dst_lin[0], 0.0, hi) * fa,
                    std.math.clamp(dst_lin[1], 0.0, hi) * fa,
                    std.math.clamp(dst_lin[2], 0.0, hi) * fa,
                    fa,
                };
                return blendPremulWithHeadroom(fg, pm, b.mode, hi);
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

pub const ExternalAlphaLayout = enum(u8) {
    /// Opaque external video (default, zero regression).
    none = 0,
    /// Side-by-side: left half RGB, right half Alpha (Y/Luma or R channel).
    rgb_left_alpha_right = 1,
    /// Side-by-side: left half Alpha, right half RGB (common VAP / PAG layout).
    alpha_left_rgb_right = 2,
    /// Top-bottom: top half RGB, bottom half Alpha.
    rgb_top_alpha_bottom = 3,
    /// Top-bottom: top half Alpha, bottom half RGB.
    alpha_top_rgb_bottom = 4,
    /// Frame carries premultiplied alpha (e.g. HEVC-with-Alpha BGRA / CPU premul RGBA).
    premul_rgba = 5,
    /// Frame carries straight (non-premultiplied) alpha.
    straight_rgba = 6,

    pub inline fn isSplit(self: ExternalAlphaLayout) bool {
        return switch (self) {
            .rgb_left_alpha_right,
            .alpha_left_rgb_right,
            .rgb_top_alpha_bottom,
            .alpha_top_rgb_bottom,
            => true,
            .none, .premul_rgba, .straight_rgba => false,
        };
    }

    pub const ResolvedRects = struct { rgb: Rect, alpha: Rect };

    pub fn resolveRects(
        self: ExternalAlphaLayout,
        rgb_norm: ?Rect,
        alpha_norm: ?Rect,
    ) ResolvedRects {
        const unit = Rect{ .x = 0, .y = 0, .w = 1, .h = 1 };
        switch (self) {
            .none => return .{ .rgb = unit, .alpha = unit },
            .premul_rgba, .straight_rgba => {
                std.debug.assert(rgb_norm == null and alpha_norm == null);
                return .{ .rgb = unit, .alpha = unit };
            },
            .rgb_left_alpha_right,
            .alpha_left_rgb_right,
            .rgb_top_alpha_bottom,
            .alpha_top_rgb_bottom,
            => {
                std.debug.assert((rgb_norm == null) == (alpha_norm == null));
                if (rgb_norm != null and alpha_norm != null) {
                    const cr = clampUnitRect(rgb_norm.?);
                    const ca = clampUnitRect(alpha_norm.?);
                    if (cr.w > 0 and cr.h > 0 and ca.w > 0 and ca.h > 0) {
                        return .{ .rgb = cr, .alpha = ca };
                    }
                }
                return switch (self) {
                    .rgb_left_alpha_right => .{
                        .rgb = .{ .x = 0, .y = 0, .w = 0.5, .h = 1 },
                        .alpha = .{ .x = 0.5, .y = 0, .w = 0.5, .h = 1 },
                    },
                    .alpha_left_rgb_right => .{
                        .rgb = .{ .x = 0.5, .y = 0, .w = 0.5, .h = 1 },
                        .alpha = .{ .x = 0, .y = 0, .w = 0.5, .h = 1 },
                    },
                    .rgb_top_alpha_bottom => .{
                        .rgb = .{ .x = 0, .y = 0, .w = 1, .h = 0.5 },
                        .alpha = .{ .x = 0, .y = 0.5, .w = 1, .h = 0.5 },
                    },
                    .alpha_top_rgb_bottom => .{
                        .rgb = .{ .x = 0, .y = 0.5, .w = 1, .h = 0.5 },
                        .alpha = .{ .x = 0, .y = 0, .w = 1, .h = 0.5 },
                    },
                    else => unreachable,
                };
            },
        }
    }

    fn clampUnitRect(r: Rect) Rect {
        if (!std.math.isFinite(r.x) or !std.math.isFinite(r.y) or !std.math.isFinite(r.w) or !std.math.isFinite(r.h)) {
            return .{};
        }
        const x0 = std.math.clamp(r.x, 0.0, 1.0);
        const y0 = std.math.clamp(r.y, 0.0, 1.0);
        const x1 = std.math.clamp(r.x + r.w, 0.0, 1.0);
        const y1 = std.math.clamp(r.y + r.h, 0.0, 1.0);
        if (x1 <= x0 or y1 <= y0) return .{};
        return .{ .x = x0, .y = y0, .w = x1 - x0, .h = y1 - y0 };
    }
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
    bt709 = 0,
    bt601 = 1,
    bt2020_ncl = 2,
};

pub const ColorRange = enum(u8) {
    limited = 0,
    full = 1,
};

pub const ColorPrimaries = enum(u8) {
    bt709 = 0,
    bt601 = 1,
    display_p3 = 2,
    bt2020 = 3,
};

pub const ColorTransfer = enum(u8) {
    srgb = 0,
    linear = 1,
    /// SMPTE ST 2084 Perceptual Quantizer (10,000 cd/m^2 reference peak).
    pq = 2,
    /// ITU-R BT.2100 / ARIB STD-B67 Hybrid Log-Gamma (1,000 cd/m^2 nominal display peak, gamma 1.2).
    hlg = 3,
};

pub const ColorSpace = struct {
    matrix: ColorMatrix = .bt709,
    range: ColorRange = .limited,
    primaries: ColorPrimaries = .bt709,
    transfer: ColorTransfer = .srgb,

    pub const srgb: ColorSpace = .{ .matrix = .bt709, .range = .full, .primaries = .bt709, .transfer = .srgb };
    pub const bt709: ColorSpace = .{ .matrix = .bt709, .range = .limited, .primaries = .bt709, .transfer = .srgb };
    pub const bt601: ColorSpace = .{ .matrix = .bt601, .range = .limited, .primaries = .bt601, .transfer = .srgb };
    pub const display_p3: ColorSpace = .{ .matrix = .bt709, .range = .full, .primaries = .display_p3, .transfer = .srgb };
    pub const display_p3_linear: ColorSpace = .{ .matrix = .bt709, .range = .full, .primaries = .display_p3, .transfer = .linear };
    pub const extended_srgb_linear: ColorSpace = .{ .matrix = .bt709, .range = .full, .primaries = .bt709, .transfer = .linear };
    pub const bt2020_srgb: ColorSpace = .{ .matrix = .bt2020_ncl, .range = .limited, .primaries = .bt2020, .transfer = .srgb };
    pub const bt2020_pq: ColorSpace = .{ .matrix = .bt2020_ncl, .range = .limited, .primaries = .bt2020, .transfer = .pq };
    pub const bt2020_hlg: ColorSpace = .{ .matrix = .bt2020_ncl, .range = .limited, .primaries = .bt2020, .transfer = .hlg };
};

/// Surface / window output color space, HDR headroom, and linear-light blending configuration.
pub const ColorPipeline = struct {
    primaries: ColorPrimaries = .bt709,
    transfer: ColorTransfer = .srgb,
    /// Composite 2D primitives, gradients, blurs, and translucent video overlays in linear light (`RGBA16Float`).
    linear_blending: bool = false,
    /// ITU-R BT.2408 SDR diffuse reference white luminance in cd/m^2 (`nits`), anchoring linear `1.0` for PQ/HLG.
    sdr_white_nits: f32 = 203.0,
    /// Peak linear headroom relative to SDR white (`1.0` = SDR clamped/tone-mapped; `> 1.0` = direct HDR output).
    max_headroom: f32 = 1.0,

    pub const srgb: ColorPipeline = .{};
    pub const srgb_linear: ColorPipeline = .{ .linear_blending = true };
    pub const display_p3: ColorPipeline = .{ .primaries = .display_p3, .transfer = .srgb };
    pub const display_p3_linear: ColorPipeline = .{ .primaries = .display_p3, .transfer = .srgb, .linear_blending = true };
    pub const extended_linear_srgb: ColorPipeline = .{ .primaries = .bt709, .transfer = .linear, .linear_blending = true, .max_headroom = 16.0 };
    pub const extended_linear_display_p3: ColorPipeline = .{ .primaries = .display_p3, .transfer = .linear, .linear_blending = true, .max_headroom = 16.0 };
    pub const bt2020_pq: ColorPipeline = .{ .primaries = .bt2020, .transfer = .pq, .linear_blending = true, .sdr_white_nits = 203.0, .max_headroom = 10000.0 / 203.0 };
    pub const bt2020_hlg: ColorPipeline = .{ .primaries = .bt2020, .transfer = .hlg, .linear_blending = true, .sdr_white_nits = 203.0, .max_headroom = 1000.0 / 203.0 };

    pub fn isDefaultSrgb(self: ColorPipeline) bool {
        return (self.primaries == .bt709 or self.primaries == .bt601) and
            self.transfer == .srgb and
            !self.linear_blending and
            self.max_headroom <= 1.001;
    }

    pub fn useLinearBacking(self: ColorPipeline) bool {
        return !self.isDefaultSrgb();
    }

    pub fn effectiveSdrWhiteNits(self: ColorPipeline) f32 {
        return if (std.math.isFinite(self.sdr_white_nits) and self.sdr_white_nits > 1.0) self.sdr_white_nits else 203.0;
    }

    pub fn effectiveHeadroom(self: ColorPipeline) f32 {
        return if (std.math.isFinite(self.max_headroom) and self.max_headroom > 1.0) self.max_headroom else 1.0;
    }

    pub fn approxEq(a: ColorPipeline, b: ColorPipeline) bool {
        return a.primaries == b.primaries and
            a.transfer == b.transfer and
            a.linear_blending == b.linear_blending and
            @abs(a.effectiveSdrWhiteNits() - b.effectiveSdrWhiteNits()) <= 0.5 and
            @abs(a.effectiveHeadroom() - b.effectiveHeadroom()) <= 1e-3;
    }

    pub fn eql(self: ColorPipeline, other: ColorPipeline) bool {
        return approxEq(self, other);
    }
};

/// Sign-preserving extended-sRGB EOTF (`sRGB -> linear`).
pub fn srgbToLinear(v: f32) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    const av = @abs(v);
    const lin = if (av <= 0.04045)
        av / 12.92
    else
        std.math.pow(f32, (av + 0.055) / 1.055, 2.4);
    return if (v < 0.0) -lin else lin;
}

/// Sign-preserving extended-sRGB OETF (`linear -> sRGB`).
pub fn linearToSrgb(v: f32) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    const av = @abs(v);
    const enc = if (av <= 0.0031308)
        av * 12.92
    else
        1.055 * std.math.pow(f32, av, 1.0 / 2.4) - 0.055;
    return if (v < 0.0) -enc else enc;
}

/// SMPTE ST 2084 PQ EOTF returning display-linear luminance relative to `sdr_white_nits` (`1.0` = SDR white).
pub fn pqToLinear(e: f32, sdr_white_nits: f32) f32 {
    if (!std.math.isFinite(e) or e <= 0.0) return 0.0;
    const m1: f32 = 2610.0 / 16384.0;
    const m2: f32 = 2523.0 / 32.0;
    const c1: f32 = 3424.0 / 4096.0;
    const c2: f32 = 2413.0 / 128.0;
    const c3: f32 = 2392.0 / 128.0;
    const ep = std.math.pow(f32, std.math.clamp(e, 0.0, 1.0), 1.0 / m2);
    const num = @max(ep - c1, 0.0);
    const den = @max(c2 - c3 * ep, 1e-6);
    const y = std.math.pow(f32, num / den, 1.0 / m1);
    const white = if (std.math.isFinite(sdr_white_nits) and sdr_white_nits > 1.0) sdr_white_nits else 203.0;
    return (y * 10000.0) / white;
}

/// SMPTE ST 2084 PQ inverse EOTF encoding display-linear luminance relative to `sdr_white_nits` into `[0..1]`.
pub fn linearToPq(l_rel: f32, sdr_white_nits: f32) f32 {
    if (!std.math.isFinite(l_rel) or l_rel <= 0.0) return 0.0;
    const m1: f32 = 2610.0 / 16384.0;
    const m2: f32 = 2523.0 / 32.0;
    const c1: f32 = 3424.0 / 4096.0;
    const c2: f32 = 2413.0 / 128.0;
    const c3: f32 = 2392.0 / 128.0;
    const white = if (std.math.isFinite(sdr_white_nits) and sdr_white_nits > 1.0) sdr_white_nits else 203.0;
    const y = std.math.clamp((l_rel * white) / 10000.0, 0.0, 1.0);
    const ym = std.math.pow(f32, y, m1);
    return std.math.pow(f32, (c1 + c2 * ym) / (1.0 + c3 * ym), m2);
}

fn hlgInvOetfScalar(e: f32) f32 {
    if (!std.math.isFinite(e) or e <= 0.0) return 0.0;
    const a: f32 = 0.17883277;
    const b: f32 = 0.28466892;
    const c: f32 = 0.55991073;
    const ec = std.math.clamp(e, 0.0, 1.0);
    return if (ec <= 0.5) (ec * ec) / 3.0 else (@exp((ec - c) / a) + b) / 12.0;
}

fn hlgOetfScalar(s: f32) f32 {
    if (!std.math.isFinite(s) or s <= 0.0) return 0.0;
    const a: f32 = 0.17883277;
    const b: f32 = 0.28466892;
    const c: f32 = 0.55991073;
    const sc = std.math.clamp(s, 0.0, 1.0);
    return if (sc <= (1.0 / 12.0)) @sqrt(3.0 * sc) else a * @log(12.0 * sc - b) + c;
}

/// ITU-R BT.2100 HLG EOTF (inverse OETF + 1000-nit gamma-1.2 OOTF) normalized to `sdr_white_nits`.
pub fn hlgToLinear(rgb: [3]f32, sdr_white_nits: f32) [3]f32 {
    const rs = hlgInvOetfScalar(rgb[0]);
    const gs = hlgInvOetfScalar(rgb[1]);
    const bs = hlgInvOetfScalar(rgb[2]);
    const ys = @max(0.2627 * rs + 0.6780 * gs + 0.0593 * bs, 0.0);
    const ootf = if (ys > 1e-7) std.math.pow(f32, ys, 0.2) else 0.0;
    const white = if (std.math.isFinite(sdr_white_nits) and sdr_white_nits > 1.0) sdr_white_nits else 203.0;
    const gain = (1000.0 / white) * ootf;
    return .{ rs * gain, gs * gain, bs * gain };
}

/// ITU-R BT.2100 HLG inverse EOTF (inverse 1000-nit gamma-1.2 OOTF + HLG OETF).
pub fn linearToHlg(rgb_rel: [3]f32, sdr_white_nits: f32) [3]f32 {
    const white = if (std.math.isFinite(sdr_white_nits) and sdr_white_nits > 1.0) sdr_white_nits else 203.0;
    const inv_peak = white / 1000.0;
    const rd = if (std.math.isFinite(rgb_rel[0])) std.math.clamp(rgb_rel[0] * inv_peak, 0.0, 1.0) else 0.0;
    const gd = if (std.math.isFinite(rgb_rel[1])) std.math.clamp(rgb_rel[1] * inv_peak, 0.0, 1.0) else 0.0;
    const bd = if (std.math.isFinite(rgb_rel[2])) std.math.clamp(rgb_rel[2] * inv_peak, 0.0, 1.0) else 0.0;
    const yd = @max(0.2627 * rd + 0.6780 * gd + 0.0593 * bd, 0.0);
    const inv_ootf = if (yd > 1e-7) std.math.pow(f32, yd, -0.2 / 1.2) else 0.0;
    return .{
        hlgOetfScalar(rd * inv_ootf),
        hlgOetfScalar(gd * inv_ootf),
        hlgOetfScalar(bd * inv_ootf),
    };
}

pub fn decodeTransferToLinear(rgb: [3]f32, transfer: ColorTransfer, sdr_white_nits: f32) [3]f32 {
    return switch (transfer) {
        .srgb => .{ srgbToLinear(rgb[0]), srgbToLinear(rgb[1]), srgbToLinear(rgb[2]) },
        .linear => .{
            if (std.math.isFinite(rgb[0])) rgb[0] else 0.0,
            if (std.math.isFinite(rgb[1])) rgb[1] else 0.0,
            if (std.math.isFinite(rgb[2])) rgb[2] else 0.0,
        },
        .pq => .{
            pqToLinear(rgb[0], sdr_white_nits),
            pqToLinear(rgb[1], sdr_white_nits),
            pqToLinear(rgb[2], sdr_white_nits),
        },
        .hlg => hlgToLinear(rgb, sdr_white_nits),
    };
}

pub fn encodeLinearToTransfer(rgb: [3]f32, transfer: ColorTransfer, sdr_white_nits: f32) [3]f32 {
    return switch (transfer) {
        .srgb => .{ linearToSrgb(rgb[0]), linearToSrgb(rgb[1]), linearToSrgb(rgb[2]) },
        .linear => rgb,
        .pq => .{
            linearToPq(rgb[0], sdr_white_nits),
            linearToPq(rgb[1], sdr_white_nits),
            linearToPq(rgb[2], sdr_white_nits),
        },
        .hlg => linearToHlg(rgb, sdr_white_nits),
    };
}

/// Convert linear-light D65 RGB between `BT.709/sRGB`, `Display P3`, and `ITU-R BT.2020`.
pub fn convertLinearGamut(rgb: [3]f32, src: ColorPrimaries, dst: ColorPrimaries) [3]f32 {
    const s_norm: ColorPrimaries = if (src == .bt601) .bt709 else src;
    const d_norm: ColorPrimaries = if (dst == .bt601) .bt709 else dst;
    if (s_norm == d_norm) return rgb;

    const r709: [3]f32 = switch (s_norm) {
        .bt709, .bt601 => rgb,
        .display_p3 => .{
            1.2249401 * rgb[0] - 0.2249402 * rgb[1],
            -0.0420569 * rgb[0] + 1.0420571 * rgb[1],
            -0.0196376 * rgb[0] - 0.0786361 * rgb[1] + 1.0982735 * rgb[2],
        },
        .bt2020 => .{
            1.6604910 * rgb[0] - 0.5876411 * rgb[1] - 0.0728499 * rgb[2],
            -0.1245505 * rgb[0] + 1.1328999 * rgb[1] - 0.0083494 * rgb[2],
            -0.0181508 * rgb[0] - 0.1005789 * rgb[1] + 1.1187297 * rgb[2],
        },
    };

    return switch (d_norm) {
        .bt709, .bt601 => r709,
        .display_p3 => .{
            0.8224621 * r709[0] + 0.1775380 * r709[1],
            0.0331941 * r709[0] + 0.9668058 * r709[1],
            0.0170827 * r709[0] + 0.0723974 * r709[1] + 0.9105199 * r709[2],
        },
        .bt2020 => .{
            0.6274039 * r709[0] + 0.3292830 * r709[1] + 0.0433131 * r709[2],
            0.0690973 * r709[0] + 0.9195404 * r709[1] + 0.0113623 * r709[2],
            0.0163914 * r709[0] + 0.0880133 * r709[1] + 0.8955953 * r709[2],
        },
    };
}

/// Hue-preserving C1 rational shoulder HDR -> SDR tone map (`[0..0.75]` linear 1:1, `(0.75..inf)` -> `(0.75..1.0)`).
pub fn toneMapHdrToSdr(rgb: [3]f32) [3]f32 {
    const r = @max(rgb[0], 0.0);
    const g = @max(rgb[1], 0.0);
    const b = @max(rgb[2], 0.0);
    const m = @max(@max(r, g), b);
    if (m <= 0.75) return .{ r, g, b };
    const mapped = 0.75 + (0.25 * (m - 0.75)) / (m - 0.5);
    const gain = mapped / m;
    return .{
        std.math.clamp(r * gain, 0.0, 1.0),
        std.math.clamp(g * gain, 0.0, 1.0),
        std.math.clamp(b * gain, 0.0, 1.0),
    };
}

pub const BackdropFilter = struct {
    rect: Rect,
    radii: CornerRadii = .{},
    blur_sigma: f32 = 0,
    tint: Color = Color.rgba(0, 0, 0, 0),
    opacity: f32 = 1.0,
    color_filter: ?ColorFilter = null,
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

test "Display P3 / Rec.2020 gamut round-trip, PQ/HLG EOTF-OETF invertibility, HDR tone map, and linear-light blending" {
    // 1. Display P3 pure red is outside sRGB gamut (extended-sRGB R > 1, G < 0, B < 0) and round-trips to (1,0,0).
    const p3_red = Color.displayP3(1.0, 0.0, 0.0, 1.0);
    try std.testing.expect(p3_red.isExtended());
    try std.testing.expect(p3_red.r > 1.05 and p3_red.g < -0.1);
    const back_p3 = p3_red.toColorSpace(ColorSpace.display_p3, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), back_p3[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), back_p3[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), back_p3[2], 1e-4);

    // 2. Rec.2020 pure green round-trips and preserves D65 white (1,1,1) across all 3 gamuts.
    const r2020_green = Color.rec2020(0.0, 1.0, 0.0, 0.8);
    try std.testing.expect(r2020_green.isExtended());
    const back_2020 = r2020_green.toColorSpace(ColorSpace.bt2020_srgb, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), back_2020[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), back_2020[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), back_2020[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), back_2020[3], 1e-5);

    const w_p3_2020 = convertLinearGamut(.{ 1.0, 1.0, 1.0 }, .display_p3, .bt2020);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w_p3_2020[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w_p3_2020[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w_p3_2020[2], 1e-5);

    // 3. SMPTE ST 2084 PQ: 203 nits <-> 1.0 linear (PQ ~ 0.5807), 1000 nits <-> 4.9261 linear (PQ ~ 0.7518).
    const pq_203 = linearToPq(1.0, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5807), pq_203, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pqToLinear(pq_203, 203.0), 1e-3);
    const pq_1000 = linearToPq(1000.0 / 203.0, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7518), pq_1000, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1000.0 / 203.0), pqToLinear(pq_1000, 203.0), 1e-2);

    // 4. ITU-R BT.2100 HLG: 75% signal corresponds to 203 nits (1.0 relative linear), and round-trips.
    const hlg_75 = hlgToLinear(.{ 0.75, 0.75, 0.75 }, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), hlg_75[0], 2e-3);
    const hlg_enc = linearToHlg(.{ 2.5, 1.2, 0.4 }, 203.0);
    const hlg_dec = hlgToLinear(hlg_enc, 203.0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), hlg_dec[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), hlg_dec[1], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), hlg_dec[2], 1e-2);

    // 5. C1 shoulder HDR->SDR tone map preserves [0..0.75] 1:1 and compresses 10,000 nits into <= 1.0 preserving hue.
    const tm_sdr = toneMapHdrToSdr(.{ 0.6, 0.3, 0.15 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), tm_sdr[0], 1e-6);
    const tm_hdr = toneMapHdrToSdr(.{ 10.0, 5.0, 2.5 });
    try std.testing.expect(tm_hdr[0] > 0.95 and tm_hdr[0] <= 1.0);
    try std.testing.expectApproxEqAbs(tm_hdr[0] * 0.5, tm_hdr[1], 1e-5);
    try std.testing.expectApproxEqAbs(tm_hdr[0] * 0.25, tm_hdr[2], 1e-5);

    // 6. Linear-light 50% red over opaque green produces sRGB ~0.7354 (188/255), brighter than gamma-blended 0.5.
    const lin_mix = blendColorsLinear(Color.rgba(1.0, 0.0, 0.0, 0.5), Color.rgba(0.0, 1.0, 0.0, 1.0), .source_over, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.73536), lin_mix.r, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.73536), lin_mix.g, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), lin_mix.b, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lin_mix.a, 1e-5);
}

test "Mat2D.concat/invert, 10 extended BlendModes, ColorFilter.blend & BackdropFilter.color_filter" {
    const shear = Mat2D{ .a = 1.0, .b = 0.25, .c = 0.5, .d = 1.0, .tx = 12.0, .ty = 8.0 };
    const tr = Mat2D.identity().translate(4.0, -2.0).concat(shear);
    const pt = tr.mapPoint(10.0, 20.0);
    const sheared = shear.mapPoint(10.0, 20.0);
    const expected_pt = Mat2D.identity().translate(4.0, -2.0).mapPoint(sheared.x, sheared.y);
    try std.testing.expectApproxEqAbs(expected_pt.x, pt.x, 1e-4);
    try std.testing.expectApproxEqAbs(expected_pt.y, pt.y, 1e-4);

    const inv = tr.invert().?;
    const round_trip = tr.concat(inv);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), round_trip.a, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), round_trip.b, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), round_trip.c, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), round_trip.d, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), round_trip.tx, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), round_trip.ty, 1e-4);
    try std.testing.expect((Mat2D{ .a = 1, .b = 2, .c = 2, .d = 4 }).invert() == null);

    const src = [4]f32{ 0.4, 0.25, 0.1, 0.5 };
    const dst = [4]f32{ 0.2, 0.4, 0.5, 0.5 };

    const out_screen = blendPremul(src, dst, .screen);
    try std.testing.expectApproxEqAbs(@as(f32, 0.52), out_screen[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), out_screen[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), out_screen[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_screen[3], 1e-5);

    const out_overlay = blendPremul(src, dst, .overlay);
    try std.testing.expectApproxEqAbs(@as(f32, 0.46), out_overlay[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.525), out_overlay[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), out_overlay[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_overlay[3], 1e-5);

    const out_darken = blendPremul(src, dst, .darken);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), out_darken[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), out_darken[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), out_darken[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_darken[3], 1e-5);

    const out_lighten = blendPremul(src, dst, .lighten);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), out_lighten[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.525), out_lighten[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), out_lighten[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_lighten[3], 1e-5);

    const out_sin = blendPremul(src, dst, .source_in);
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), out_sin[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), out_sin[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), out_sin[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out_sin[3], 1e-5);

    const out_satop = blendPremul(src, dst, .source_atop);
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), out_satop[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.325), out_satop[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), out_satop[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), out_satop[3], 1e-5);

    const out_dover = blendPremul(src, dst, .destination_over);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), out_dover[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.525), out_dover[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), out_dover[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_dover[3], 1e-5);

    const out_din = blendPremul(src, dst, .destination_in);
    try std.testing.expectApproxEqAbs(@as(f32, 0.10), out_din[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), out_din[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out_din[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out_din[3], 1e-5);

    const out_xor = blendPremul(src, dst, .xor);
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), out_xor[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.325), out_xor[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), out_xor[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), out_xor[3], 1e-5);

    const out_diff = blendPremul(src, dst, .difference);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), out_diff[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), out_diff[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), out_diff[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), out_diff[3], 1e-5);

    const screen_cf = ColorFilter.tint(Color.rgba(0.5, 0.0, 0.0, 1.0), .screen).evalPremul(.{ 0.5, 0.5, 0.5, 1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), screen_cf[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), screen_cf[1], 1e-5);

    const bf = BackdropFilter{
        .rect = .{ .x = 0, .y = 0, .w = 10, .h = 10 },
        .color_filter = ColorFilter.grayscale(),
    };
    try std.testing.expect(bf.color_filter != null);
}

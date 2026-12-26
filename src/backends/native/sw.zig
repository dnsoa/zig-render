//! Pure-Zig `@Vector` SIMD Deterministic CPU Software 2D Rasterizer & Video Compositor (`N5`).
//!
//! Executes the shared `FrameCompiler` output (`GpuVertex`, `GpuPrim`, `GpuClip`, `GpuCmdC`),
//! `GlyphAtlas`, and `GradientAtlas` directly on CPU with zero GPU device, zero Xvfb/EGL/Metal/
//! D3D11/Vulkan context, and zero libc or external SDK dependencies:
//! - 24.8 fixed-point Top-Left Fill Rule triangle rasterizer with 4-pixel-wide `@Vector` SIMD
//!   horizontal span stepping (`@Vector(4, i64)` edge functions + `@Vector(4, f32)` SDF/clip/blend);
//! - Mathematical parity with the GPU ubershaders across all 9 `PrimKind`s, 32-level chained
//!   `GpuClip` stack, `DestinationOut` cutouts, `PUSH_LAYER`/`POP_LAYER` group isolation, and
//!   clamped two-pass separable Gaussian `BackdropFilter`;
//! - Persistent 1x `SwWindowBacking` + 64px-aligned dirty-tile `PartialPlan.atlas` merge +
//!   `0`-UI-raster `video_only` sub-rectangle compositing (`NV12` BT.601/BT.709 × Narrow/Full,
//!   `BGRA8`, `RGBA8`, 0°/90°/180°/270° rotation, mirror, rounded-rect clip) into premultiplied
//!   or straight (unpremultiplied, PNG-ready) `PresentTarget.cpu_rgba` buffers.

const std = @import("std");
const geom = @import("../../core/geom.zig");
const canvas = @import("../../core/ir.zig");
const ext = @import("../../core/external_texture.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const nfont = @import("../../text/font.zig");
const n2d = @import("native_2d.zig");
const color_conv = @import("../../core/color.zig");

pub const MAX_LAYER_STACK: usize = 8;

const Vec4f = @Vector(4, f32);
const Vec4i64 = @Vector(4, i64);
const Vec4b = @Vector(4, bool);

const kLaneOffsetsF = Vec4f{ 0.0, 1.0, 2.0, 3.0 };
const kLaneOffsetsI64 = Vec4i64{ 0, 1, 2, 3 };

pub const SwCopyRegion = struct {
    src_x: i32,
    src_y: i32,
    dst_x: i32,
    dst_y: i32,
    copy_w: u32,
    copy_h: u32,
};

pub fn computeSwCopyRegion(
    tile: compositor.TileRects,
    tile_w: i32,
    tile_h: i32,
    back_w: i32,
    back_h: i32,
) ?SwCopyRegion {
    var sx = tile.srcX();
    var sy = tile.srcY();
    var dx = tile.copy_x;
    var dy = tile.copy_y;
    var cw = tile.copy_w;
    var ch = tile.copy_h;

    if (sx < 0) {
        cw += sx;
        dx -= sx;
        sx = 0;
    }
    if (sy < 0) {
        ch += sy;
        dy -= sy;
        sy = 0;
    }
    if (dx < 0) {
        cw += dx;
        sx -= dx;
        dx = 0;
    }
    if (dy < 0) {
        ch += dy;
        sy -= dy;
        dy = 0;
    }
    if (sx + cw > tile_w) cw = tile_w - sx;
    if (sy + ch > tile_h) ch = tile_h - sy;
    if (dx + cw > back_w) cw = back_w - dx;
    if (dy + ch > back_h) ch = back_h - dy;
    if (cw <= 0 or ch <= 0) return null;

    return .{
        .src_x = sx,
        .src_y = sy,
        .dst_x = dx,
        .dst_y = dy,
        .copy_w = @intCast(cw),
        .copy_h = @intCast(ch),
    };
}

// ---- Grow-Only Tightly-Packed Premultiplied RGBA8 Render Buffer -------------

pub const SwRenderBuf = struct {
    buf: []u8 = &.{},
    w: i32 = 0,
    h: i32 = 0,
    is_f16: bool = false,

    const WARM_MAX_PIXELS: i64 = 512 * 512;

    pub inline fn bpp(self: *const SwRenderBuf) usize {
        return if (self.is_f16) 8 else 4;
    }

    pub fn destroy(self: *SwRenderBuf, gpa: std.mem.Allocator) void {
        if (self.buf.len > 0) gpa.free(self.buf);
        self.* = .{};
    }

    pub fn activeBytes(self: *const SwRenderBuf) []u8 {
        if (self.w <= 0 or self.h <= 0) return &.{};
        const n = @as(usize, @intCast(self.w)) * @as(usize, @intCast(self.h)) * self.bpp();
        return self.buf[0..n];
    }

    pub fn ensureExact(self: *SwRenderBuf, gpa: std.mem.Allocator, w: i32, h: i32) bool {
        return self.ensureExactFormat(gpa, w, h, false);
    }

    pub fn ensureExactFormat(self: *SwRenderBuf, gpa: std.mem.Allocator, w: i32, h: i32, want_f16: bool) bool {
        if (w <= 0 or h <= 0) return false;
        const px_bytes: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, @intCast(w), @intCast(h)) catch return false;
        const need = std.math.mul(usize, px, px_bytes) catch return false;
        if (self.buf.len != need) {
            const next = gpa.alloc(u8, need) catch return false;
            if (self.buf.len > 0) gpa.free(self.buf);
            self.buf = next;
        }
        self.w = w;
        self.h = h;
        self.is_f16 = want_f16;
        return true;
    }

    pub fn ensureGrowOnly(self: *SwRenderBuf, gpa: std.mem.Allocator, w: i32, h: i32) bool {
        return self.ensureGrowOnlyFormat(gpa, w, h, false);
    }

    pub fn ensureGrowOnlyFormat(self: *SwRenderBuf, gpa: std.mem.Allocator, w: i32, h: i32, want_f16: bool) bool {
        if (w <= 0 or h <= 0) return false;
        const px_bytes: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, @intCast(w), @intCast(h)) catch return false;
        const need = std.math.mul(usize, px, px_bytes) catch return false;
        if (self.buf.len < need) {
            const next = gpa.alloc(u8, need) catch return false;
            if (self.buf.len > 0) gpa.free(self.buf);
            self.buf = next;
        }
        self.w = w;
        self.h = h;
        self.is_f16 = want_f16;
        return true;
    }

    fn noteFrameUsage(self: *SwRenderBuf, gpa: std.mem.Allocator, used_w: i32, used_h: i32, want_f16: bool) void {
        if (self.buf.len == 0) return;
        const px_bytes: usize = if (want_f16) 8 else 4;
        const warm_max_bytes: usize = @as(usize, @intCast(WARM_MAX_PIXELS)) * px_bytes;
        if (used_w <= 0 or used_h <= 0 or self.buf.len > warm_max_bytes) {
            self.destroy(gpa);
        }
    }

    pub fn clearZero(self: *SwRenderBuf) void {
        @memset(self.activeBytes(), 0);
    }
};

pub const SwWindowBacking = struct {
    backing: SwRenderBuf = .{},
    tile: SwRenderBuf = .{},
    valid: bool = false,

    pub fn destroyAll(self: *SwWindowBacking, gpa: std.mem.Allocator) void {
        self.tile.destroy(gpa);
        self.backing.destroy(gpa);
        self.valid = false;
    }

    pub fn isValidFor(self: *const SwWindowBacking, w: i32, h: i32) bool {
        return self.valid and self.backing.buf.len > 0 and self.backing.w == w and self.backing.h == h;
    }

    pub fn isValidForFormat(self: *const SwWindowBacking, w: i32, h: i32, want_f16: bool) bool {
        return self.isValidFor(w, h) and self.backing.is_f16 == want_f16;
    }

    pub fn ensureBacking(self: *SwWindowBacking, gpa: std.mem.Allocator, w: i32, h: i32) bool {
        return self.ensureBackingFormat(gpa, w, h, false);
    }

    pub fn ensureBackingFormat(self: *SwWindowBacking, gpa: std.mem.Allocator, w: i32, h: i32, want_f16: bool) bool {
        if (self.backing.buf.len > 0 and self.backing.w == w and self.backing.h == h and self.backing.is_f16 == want_f16) return true;
        if (!self.backing.ensureExactFormat(gpa, w, h, want_f16)) return false;
        self.backing.clearZero();
        self.valid = false;
        return true;
    }

    pub fn ensureTile(self: *SwWindowBacking, gpa: std.mem.Allocator, w: i32, h: i32) bool {
        return self.ensureTileFormat(gpa, w, h, false);
    }

    pub fn ensureTileFormat(self: *SwWindowBacking, gpa: std.mem.Allocator, w: i32, h: i32, want_f16: bool) bool {
        if (w <= 0 or h <= 0) return false;
        const want_w: i32 = (w + 63) & ~@as(i32, 63);
        const want_h: i32 = (h + 63) & ~@as(i32, 63);
        const want_area: i64 = @as(i64, want_w) * @as(i64, want_h);
        if (self.tile.buf.len > 0 and self.tile.is_f16 == want_f16 and
            self.tile.w >= want_w and self.tile.h >= want_h and
            @as(i64, self.tile.w) * @as(i64, self.tile.h) <= SwRenderBuf.WARM_MAX_PIXELS)
        {
            return true;
        }
        var alloc_w = want_w;
        var alloc_h = want_h;
        if (want_area <= SwRenderBuf.WARM_MAX_PIXELS and self.tile.buf.len > 0 and self.tile.is_f16 == want_f16 and
            @as(i64, self.tile.w) * @as(i64, self.tile.h) <= SwRenderBuf.WARM_MAX_PIXELS)
        {
            if (self.tile.w > alloc_w) alloc_w = self.tile.w;
            if (self.tile.h > alloc_h) alloc_h = self.tile.h;
        }
        return self.tile.ensureExactFormat(gpa, alloc_w, alloc_h, want_f16);
    }
};

// ---- Offscreen CPU RGBA8 / RGB10A2 / RGBA16F Convenience Target -------------

pub const SwOffscreenTarget = struct {
    gpa: std.mem.Allocator,
    buf: []u8 = &.{},
    width: u32 = 0,
    height: u32 = 0,
    format: scheduler.CpuRgbaFormat = .rgba8_premul,

    pub fn init(gpa: std.mem.Allocator, width: u32, height: u32) !SwOffscreenTarget {
        return initWithFormat(gpa, width, height, .rgba8_premul);
    }

    pub fn initWithFormat(
        gpa: std.mem.Allocator,
        width: u32,
        height: u32,
        format: scheduler.CpuRgbaFormat,
    ) !SwOffscreenTarget {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const bpp: usize = format.bytesPerPixel();
        const px = try std.math.mul(usize, width, height);
        const byte_len = try std.math.mul(usize, px, bpp);
        const buf = try gpa.alloc(u8, byte_len);
        @memset(buf, 0);
        return .{ .gpa = gpa, .buf = buf, .width = width, .height = height, .format = format };
    }

    pub fn deinit(self: *SwOffscreenTarget) void {
        if (self.buf.len > 0) self.gpa.free(self.buf);
        self.* = .{ .gpa = self.gpa };
    }

    pub fn presentTarget(self: *SwOffscreenTarget) scheduler.PresentTarget {
        return self.presentTargetFormat(self.format);
    }

    pub fn presentTargetFormat(self: *SwOffscreenTarget, format: scheduler.CpuRgbaFormat) scheduler.PresentTarget {
        return .{
            .cpu_rgba = .{
                .pixels = self.buf,
                .stride_bytes = self.width * @as(u32, @intCast(format.bytesPerPixel())),
                .format = format,
            },
        };
    }

    pub fn pixels(self: *const SwOffscreenTarget) []const u8 {
        return self.buf;
    }

    pub fn readRgba(self: *const SwOffscreenTarget, out_rgba: []u8) bool {
        if (out_rgba.len < self.buf.len) return false;
        @memcpy(out_rgba[0..self.buf.len], self.buf);
        return true;
    }

    pub fn pixelAt(self: *const SwOffscreenTarget, x: u32, y: u32) [4]u8 {
        std.debug.assert(x < self.width and y < self.height);
        const off = (@as(usize, y) * @as(usize, self.width) + @as(usize, x)) * 4;
        return self.buf[off..][0..4].*;
    }

    pub fn pixelAt10a2(self: *const SwOffscreenTarget, x: u32, y: u32) [4]u16 {
        std.debug.assert(x < self.width and y < self.height);
        const off = (@as(usize, y) * @as(usize, self.width) + @as(usize, x)) * 4;
        const packed_px = std.mem.readInt(u32, self.buf[off..][0..4], .little);
        return .{
            @intCast(packed_px & 0x3ff),
            @intCast((packed_px >> 10) & 0x3ff),
            @intCast((packed_px >> 20) & 0x3ff),
            @intCast((packed_px >> 30) & 0x3),
        };
    }

    pub fn pixelAt16f(self: *const SwOffscreenTarget, x: u32, y: u32) [4]f32 {
        std.debug.assert(x < self.width and y < self.height);
        const off = (@as(usize, y) * @as(usize, self.width) + @as(usize, x)) * 8;
        return .{
            @as(f16, @bitCast(std.mem.readInt(u16, self.buf[off + 0 ..][0..2], .little))),
            @as(f16, @bitCast(std.mem.readInt(u16, self.buf[off + 2 ..][0..2], .little))),
            @as(f16, @bitCast(std.mem.readInt(u16, self.buf[off + 4 ..][0..2], .little))),
            @as(f16, @bitCast(std.mem.readInt(u16, self.buf[off + 6 ..][0..2], .little))),
        };
    }
};

// ---- Scalar & `@Vector` SIMD Math / Texture Helpers -------------------------

const TexView = struct {
    ptr: ?[*]const u8 = null,
    w: u32 = 0,
    h: u32 = 0,
    stride: u32 = 0,
    is_f16: bool = false,
    is_r8: bool = false,

    inline fn bpp(self: TexView) u32 {
        if (self.is_r8) return 1;
        return if (self.is_f16) 8 else 4;
    }

    inline fn valid(self: TexView) bool {
        return self.ptr != null and self.w > 0 and self.h > 0 and self.stride >= self.w * self.bpp();
    }
};

inline fn loadRgbaNorm(ptr: [*]const u8, off: usize) Vec4f {
    const inv255: Vec4f = @splat(1.0 / 255.0);
    return Vec4f{
        @floatFromInt(ptr[off + 0]),
        @floatFromInt(ptr[off + 1]),
        @floatFromInt(ptr[off + 2]),
        @floatFromInt(ptr[off + 3]),
    } * inv255;
}

inline fn loadRgba16f(ptr: [*]const u8, off: usize) Vec4f {
    const r: f32 = @as(f16, @bitCast(std.mem.readInt(u16, ptr[off + 0 ..][0..2], .little)));
    const g: f32 = @as(f16, @bitCast(std.mem.readInt(u16, ptr[off + 2 ..][0..2], .little)));
    const b: f32 = @as(f16, @bitCast(std.mem.readInt(u16, ptr[off + 4 ..][0..2], .little)));
    const a: f32 = @as(f16, @bitCast(std.mem.readInt(u16, ptr[off + 6 ..][0..2], .little)));
    return Vec4f{
        if (std.math.isFinite(r)) r else 0.0,
        if (std.math.isFinite(g)) g else 0.0,
        if (std.math.isFinite(b)) b else 0.0,
        if (std.math.isFinite(a)) a else 0.0,
    };
}

inline fn loadPixel(ptr: [*]const u8, px_idx: usize, is_f16: bool) Vec4f {
    return if (is_f16) loadRgba16f(ptr, px_idx * 8) else loadRgbaNorm(ptr, px_idx * 4);
}

inline fn storeRgbaNorm(dst: [*]u8, off: usize, col: Vec4f) void {
    const zero: Vec4f = @splat(0.0);
    const one: Vec4f = @splat(1.0);
    const scale: Vec4f = @splat(255.0);
    const half: Vec4f = @splat(0.5);
    const c = @min(one, @max(zero, col)) * scale + half;
    dst[off + 0] = @intFromFloat(c[0]);
    dst[off + 1] = @intFromFloat(c[1]);
    dst[off + 2] = @intFromFloat(c[2]);
    dst[off + 3] = @intFromFloat(c[3]);
}

inline fn storeRgba16f(dst: [*]u8, off: usize, col: Vec4f, headroom: f32) void {
    const hi = @max(headroom, 1.0);
    const max_v = Vec4f{ hi, hi, hi, 1.0 };
    const zero: Vec4f = @splat(0.0);
    const c = @min(max_v, @max(zero, col));
    inline for (0..4) |ch| {
        const h16: u16 = @bitCast(@as(f16, @floatCast(c[ch])));
        std.mem.writeInt(u16, dst[off + ch * 2 ..][0..2], h16, .little);
    }
}

inline fn storePixel(dst: [*]u8, px_idx: usize, col: Vec4f, is_f16: bool, headroom: f32) void {
    if (is_f16) {
        storeRgba16f(dst, px_idx * 8, col, headroom);
    } else {
        storeRgbaNorm(dst, px_idx * 4, col);
    }
}

inline fn sampleTexRgba(tex: TexView, u: f32, v: f32, nearest: bool) Vec4f {
    if (!tex.valid()) return @splat(1.0);
    const p = tex.ptr.?;
    const wf: f32 = @floatFromInt(tex.w);
    const hf: f32 = @floatFromInt(tex.h);
    const max_x: i32 = @as(i32, @intCast(tex.w)) - 1;
    const max_y: i32 = @as(i32, @intCast(tex.h)) - 1;
    const st: usize = tex.stride;
    const bpp: usize = tex.bpp();

    if (nearest) {
        const ix = std.math.clamp(@as(i32, @intFromFloat(@floor(u * wf))), 0, max_x);
        const iy = std.math.clamp(@as(i32, @intFromFloat(@floor(v * hf))), 0, max_y);
        const off = @as(usize, @intCast(iy)) * st + @as(usize, @intCast(ix)) * bpp;
        return if (tex.is_f16) loadRgba16f(p, off) else loadRgbaNorm(p, off);
    }

    const fx = u * wf - 0.5;
    const fy = v * hf - 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx: Vec4f = @splat(fx - x0f);
    const ty: Vec4f = @splat(fy - y0f);
    const one: Vec4f = @splat(1.0);

    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    const cx0 = @as(usize, @intCast(std.math.clamp(x0, 0, max_x))) * bpp;
    const cx1 = @as(usize, @intCast(std.math.clamp(x0 + 1, 0, max_x))) * bpp;
    const ry0 = @as(usize, @intCast(std.math.clamp(y0, 0, max_y))) * st;
    const ry1 = @as(usize, @intCast(std.math.clamp(y0 + 1, 0, max_y))) * st;

    const c00 = if (tex.is_f16) loadRgba16f(p, ry0 + cx0) else loadRgbaNorm(p, ry0 + cx0);
    const c10 = if (tex.is_f16) loadRgba16f(p, ry0 + cx1) else loadRgbaNorm(p, ry0 + cx1);
    const c01 = if (tex.is_f16) loadRgba16f(p, ry1 + cx0) else loadRgbaNorm(p, ry1 + cx0);
    const c11 = if (tex.is_f16) loadRgba16f(p, ry1 + cx1) else loadRgbaNorm(p, ry1 + cx1);

    const top = c00 * (one - tx) + c10 * tx;
    const bot = c01 * (one - tx) + c11 * tx;
    return top * (one - ty) + bot * ty;
}

inline fn samplePlaneR8(ptr: [*]const u8, w: u32, h: u32, stride: u32, u: f32, v: f32, nearest: bool) f32 {
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    const max_x: i32 = @as(i32, @intCast(w)) - 1;
    const max_y: i32 = @as(i32, @intCast(h)) - 1;
    const st: usize = stride;

    if (nearest) {
        const ix = std.math.clamp(@as(i32, @intFromFloat(@floor(u * wf))), 0, max_x);
        const iy = std.math.clamp(@as(i32, @intFromFloat(@floor(v * hf))), 0, max_y);
        return @as(f32, @floatFromInt(ptr[@as(usize, @intCast(iy)) * st + @as(usize, @intCast(ix))])) * (1.0 / 255.0);
    }

    const fx = u * wf - 0.5;
    const fy = v * hf - 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx = fx - x0f;
    const ty = fy - y0f;

    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    const cx0: usize = @intCast(std.math.clamp(x0, 0, max_x));
    const cx1: usize = @intCast(std.math.clamp(x0 + 1, 0, max_x));
    const ry0: usize = @as(usize, @intCast(std.math.clamp(y0, 0, max_y))) * st;
    const ry1: usize = @as(usize, @intCast(std.math.clamp(y0 + 1, 0, max_y))) * st;

    const v00: f32 = @floatFromInt(ptr[ry0 + cx0]);
    const v10: f32 = @floatFromInt(ptr[ry0 + cx1]);
    const v01: f32 = @floatFromInt(ptr[ry1 + cx0]);
    const v11: f32 = @floatFromInt(ptr[ry1 + cx1]);
    const top = v00 * (1.0 - tx) + v10 * tx;
    const bot = v01 * (1.0 - tx) + v11 * tx;
    return (top * (1.0 - ty) + bot * ty) * (1.0 / 255.0);
}

inline fn samplePlaneRg8(ptr: [*]const u8, w: u32, h: u32, stride: u32, u: f32, v: f32, nearest: bool) [2]f32 {
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    const max_x: i32 = @as(i32, @intCast(w)) - 1;
    const max_y: i32 = @as(i32, @intCast(h)) - 1;
    const st: usize = stride;

    if (nearest) {
        const ix = std.math.clamp(@as(i32, @intFromFloat(@floor(u * wf))), 0, max_x);
        const iy = std.math.clamp(@as(i32, @intFromFloat(@floor(v * hf))), 0, max_y);
        const off = @as(usize, @intCast(iy)) * st + @as(usize, @intCast(ix)) * 2;
        return .{
            @as(f32, @floatFromInt(ptr[off + 0])) * (1.0 / 255.0),
            @as(f32, @floatFromInt(ptr[off + 1])) * (1.0 / 255.0),
        };
    }

    const fx = u * wf - 0.5;
    const fy = v * hf - 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx = fx - x0f;
    const ty = fy - y0f;

    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    const cx0: usize = @as(usize, @intCast(std.math.clamp(x0, 0, max_x))) * 2;
    const cx1: usize = @as(usize, @intCast(std.math.clamp(x0 + 1, 0, max_x))) * 2;
    const ry0: usize = @as(usize, @intCast(std.math.clamp(y0, 0, max_y))) * st;
    const ry1: usize = @as(usize, @intCast(std.math.clamp(y0 + 1, 0, max_y))) * st;

    const cb00: f32 = @floatFromInt(ptr[ry0 + cx0 + 0]);
    const cr00: f32 = @floatFromInt(ptr[ry0 + cx0 + 1]);
    const cb10: f32 = @floatFromInt(ptr[ry0 + cx1 + 0]);
    const cr10: f32 = @floatFromInt(ptr[ry0 + cx1 + 1]);
    const cb01: f32 = @floatFromInt(ptr[ry1 + cx0 + 0]);
    const cr01: f32 = @floatFromInt(ptr[ry1 + cx0 + 1]);
    const cb11: f32 = @floatFromInt(ptr[ry1 + cx1 + 0]);
    const cr11: f32 = @floatFromInt(ptr[ry1 + cx1 + 1]);

    const ut = cb00 * (1.0 - tx) + cb10 * tx;
    const ub = cb01 * (1.0 - tx) + cb11 * tx;
    const vt = cr00 * (1.0 - tx) + cr10 * tx;
    const vb = cr01 * (1.0 - tx) + cr11 * tx;
    return .{
        (ut * (1.0 - ty) + ub * ty) * (1.0 / 255.0),
        (vt * (1.0 - ty) + vb * ty) * (1.0 / 255.0),
    };
}

inline fn readP010Sample10(ptr: [*]const u8, byte_off: usize) f32 {
    return @floatFromInt(std.mem.readInt(u16, ptr[byte_off..][0..2], .little) >> 6);
}

inline fn samplePlaneP010Y(ptr: [*]const u8, w: u32, h: u32, stride: u32, u: f32, v: f32, nearest: bool) f32 {
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    const max_x: i32 = @as(i32, @intCast(w)) - 1;
    const max_y: i32 = @as(i32, @intCast(h)) - 1;
    const st: usize = stride;

    if (nearest) {
        const ix = std.math.clamp(@as(i32, @intFromFloat(@floor(u * wf))), 0, max_x);
        const iy = std.math.clamp(@as(i32, @intFromFloat(@floor(v * hf))), 0, max_y);
        return readP010Sample10(ptr, @as(usize, @intCast(iy)) * st + @as(usize, @intCast(ix)) * 2);
    }

    const fx = u * wf - 0.5;
    const fy = v * hf - 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx = fx - x0f;
    const ty = fy - y0f;

    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    const cx0: usize = @as(usize, @intCast(std.math.clamp(x0, 0, max_x))) * 2;
    const cx1: usize = @as(usize, @intCast(std.math.clamp(x0 + 1, 0, max_x))) * 2;
    const ry0: usize = @as(usize, @intCast(std.math.clamp(y0, 0, max_y))) * st;
    const ry1: usize = @as(usize, @intCast(std.math.clamp(y0 + 1, 0, max_y))) * st;

    const v00 = readP010Sample10(ptr, ry0 + cx0);
    const v10 = readP010Sample10(ptr, ry0 + cx1);
    const v01 = readP010Sample10(ptr, ry1 + cx0);
    const v11 = readP010Sample10(ptr, ry1 + cx1);
    const top = v00 * (1.0 - tx) + v10 * tx;
    const bot = v01 * (1.0 - tx) + v11 * tx;
    return top * (1.0 - ty) + bot * ty;
}

inline fn samplePlaneP010Uv(ptr: [*]const u8, w: u32, h: u32, stride: u32, u: f32, v: f32, nearest: bool) [2]f32 {
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    const max_x: i32 = @as(i32, @intCast(w)) - 1;
    const max_y: i32 = @as(i32, @intCast(h)) - 1;
    const st: usize = stride;

    if (nearest) {
        const ix = std.math.clamp(@as(i32, @intFromFloat(@floor(u * wf))), 0, max_x);
        const iy = std.math.clamp(@as(i32, @intFromFloat(@floor(v * hf))), 0, max_y);
        const off = @as(usize, @intCast(iy)) * st + @as(usize, @intCast(ix)) * 4;
        return .{ readP010Sample10(ptr, off + 0), readP010Sample10(ptr, off + 2) };
    }

    const fx = u * wf - 0.5;
    const fy = v * hf - 0.5;
    const x0f = @floor(fx);
    const y0f = @floor(fy);
    const tx = fx - x0f;
    const ty = fy - y0f;

    const x0: i32 = @intFromFloat(x0f);
    const y0: i32 = @intFromFloat(y0f);
    const cx0: usize = @as(usize, @intCast(std.math.clamp(x0, 0, max_x))) * 4;
    const cx1: usize = @as(usize, @intCast(std.math.clamp(x0 + 1, 0, max_x))) * 4;
    const ry0: usize = @as(usize, @intCast(std.math.clamp(y0, 0, max_y))) * st;
    const ry1: usize = @as(usize, @intCast(std.math.clamp(y0 + 1, 0, max_y))) * st;

    const cb00 = readP010Sample10(ptr, ry0 + cx0 + 0);
    const cr00 = readP010Sample10(ptr, ry0 + cx0 + 2);
    const cb10 = readP010Sample10(ptr, ry0 + cx1 + 0);
    const cr10 = readP010Sample10(ptr, ry0 + cx1 + 2);
    const cb01 = readP010Sample10(ptr, ry1 + cx0 + 0);
    const cr01 = readP010Sample10(ptr, ry1 + cx0 + 2);
    const cb11 = readP010Sample10(ptr, ry1 + cx1 + 0);
    const cr11 = readP010Sample10(ptr, ry1 + cx1 + 2);

    const ut = cb00 * (1.0 - tx) + cb10 * tx;
    const ub = cb01 * (1.0 - tx) + cb11 * tx;
    const vt = cr00 * (1.0 - tx) + cr10 * tx;
    const vb = cr01 * (1.0 - tx) + cr11 * tx;
    return .{
        ut * (1.0 - ty) + ub * ty,
        vt * (1.0 - ty) + vb * ty,
    };
}

inline fn rrectSdfScalar(px: f32, py: f32, rect: [4]f32, radii: [4]f32) f32 {
    const hx = @max(rect[2] * 0.5, 0.0);
    const hy = @max(rect[3] * 0.5, 0.0);
    const qx = px - (rect[0] + hx);
    const qy = py - (rect[1] + hy);
    const r_raw = if (qy < 0.0)
        (if (qx < 0.0) radii[0] else radii[1])
    else
        (if (qx >= 0.0) radii[2] else radii[3]);
    const r = std.math.clamp(r_raw, 0.0, @min(hx, hy));
    const dx = @abs(qx) - hx + r;
    const dy = @abs(qy) - hy + r;
    const inside = @min(@max(dx, dy), 0.0);
    const ox = @max(dx, 0.0);
    const oy = @max(dy, 0.0);
    return inside + @sqrt(ox * ox + oy * oy) - r;
}

/// 4-pixel-wide `@Vector(4, f32)` SIMD rounded-rect Signed Distance Field.
inline fn rrectSdf4(px: Vec4f, py: Vec4f, rect: [4]f32, radii: [4]f32) Vec4f {
    const zero: Vec4f = @splat(0.0);
    const hx = @max(rect[2] * 0.5, 0.0);
    const hy = @max(rect[3] * 0.5, 0.0);
    const hxv: Vec4f = @splat(hx);
    const hyv: Vec4f = @splat(hy);
    const qx = px - @as(Vec4f, @splat(rect[0] + hx));
    const qy = py - @as(Vec4f, @splat(rect[1] + hy));

    const r_tl: Vec4f = @splat(radii[0]);
    const r_tr: Vec4f = @splat(radii[1]);
    const r_br: Vec4f = @splat(radii[2]);
    const r_bl: Vec4f = @splat(radii[3]);

    const top_r = @select(f32, qx < zero, r_tl, r_tr);
    const bot_r = @select(f32, qx >= zero, r_br, r_bl);
    const r_pick = @select(f32, qy < zero, top_r, bot_r);
    const max_r: Vec4f = @splat(@min(hx, hy));
    const r = @min(max_r, @max(zero, r_pick));

    const dx = @abs(qx) - hxv + r;
    const dy = @abs(qy) - hyv + r;
    const inside = @min(@max(dx, dy), zero);
    const ox = @max(dx, zero);
    const oy = @max(dy, zero);
    return inside + @sqrt(ox * ox + oy * oy) - r;
}

/// 4-pixel-wide `@Vector(4, f32)` SIMD chained analytic rounded-rect clip stack.
inline fn evalClips4(root_x: Vec4f, root_y: Vec4f, clip_idx: i32, clips: []const n2d.GpuClip) Vec4f {
    const zero: Vec4f = @splat(0.0);
    const one: Vec4f = @splat(1.0);
    const half: Vec4f = @splat(0.5);
    var cov: Vec4f = one;
    var ci = clip_idx;
    var depth: usize = 0;
    while (depth < 32 and ci >= 0 and @as(usize, @intCast(ci)) < clips.len) : (depth += 1) {
        const c = clips[@intCast(ci)];
        const lx = @as(Vec4f, @splat(c.inv_mat[0])) * root_x +
            @as(Vec4f, @splat(c.inv_mat[2])) * root_y +
            @as(Vec4f, @splat(c.inv_trans[0]));
        const ly = @as(Vec4f, @splat(c.inv_mat[1])) * root_x +
            @as(Vec4f, @splat(c.inv_mat[3])) * root_y +
            @as(Vec4f, @splat(c.inv_trans[1]));
        const d = rrectSdf4(lx, ly, c.rect, c.radii);
        const inv_sc: Vec4f = @splat(1.0 / @max(c.px_scale, 1e-4));
        const c_cov = @min(one, @max(zero, half - d * inv_sc));
        cov *= c_cov;
        if (!@reduce(.Or, cov > zero)) return zero;
        ci = c.parent_idx;
    }
    return cov;
}

inline fn zrErf(x: f32) f32 {
    const s: f32 = if (x < 0.0) -1.0 else if (x > 0.0) 1.0 else 0.0;
    const a = @abs(x);
    const t = 1.0 + (0.278393 + (0.230389 + (0.000972 + 0.078108 * a) * a) * a) * a;
    const t2 = t * t;
    return s * (1.0 - 1.0 / (t2 * t2));
}

fn boxShadowCovScalar(lp_x: f32, lp_y: f32, prim: *const n2d.GpuPrim) f32 {
    const sigma = prim.p0[0];
    const sc = @max(prim.px_scale, 1e-4);
    var raw: f32 = 0.0;
    if (sigma <= 0.1) {
        raw = std.math.clamp(0.5 - rrectSdfScalar(lp_x, lp_y, prim.rect, prim.radii) / sc, 0.0, 1.0);
    } else {
        const hx = @max(prim.rect[2] * 0.5, 0.0);
        const hy = @max(prim.rect[3] * 0.5, 0.0);
        const qx = lp_x - (prim.rect[0] + hx);
        const qy = lp_y - (prim.rect[1] + hy);
        const y_lo = @max(-hy, qy - 3.0 * sigma);
        const y_hi = @min(hy, qy + 3.0 * sigma);
        if (y_hi > y_lo) {
            const inv_s2 = 1.0 / (1.41421356 * sigma);
            const min_h = @min(hx, hy);
            const step_y = (y_hi - y_lo) / 7.0;
            var acc: f32 = 0.0;
            var k: usize = 0;
            while (k < 7) : (k += 1) {
                const yy = y_lo + (@as(f32, @floatFromInt(k)) + 0.5) * step_y;
                const ay = @abs(yy);
                const rL = std.math.clamp(if (yy < 0.0) prim.radii[0] else prim.radii[3], 0.0, min_h);
                var xL = -hx;
                if (ay > hy - rL) {
                    const dy = ay - (hy - rL);
                    xL = -(hx - rL + @sqrt(@max(0.0, rL * rL - dy * dy)));
                }
                const rR = std.math.clamp(if (yy < 0.0) prim.radii[1] else prim.radii[2], 0.0, min_h);
                var xR = hx;
                if (ay > hy - rR) {
                    const dy = ay - (hy - rR);
                    xR = hx - rR + @sqrt(@max(0.0, rR * rR - dy * dy));
                }
                const ix = 0.5 * (zrErf((xR - qx) * inv_s2) - zrErf((xL - qx) * inv_s2));
                const zn = (yy - qy) / sigma;
                acc += ix * @exp(-0.5 * zn * zn);
            }
            raw = std.math.clamp(acc * step_y / (2.50662827 * sigma), 0.0, 1.0);
        }
    }
    if (prim.flags == 0) {
        const cut = std.math.clamp(0.5 + rrectSdfScalar(lp_x, lp_y, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);
        return raw * cut;
    }
    if (prim.flags == 2) {
        const inner_cov = std.math.clamp(0.5 - rrectSdfScalar(lp_x, lp_y, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);
        return @max(0.0, raw - inner_cov);
    }
    const mask = std.math.clamp(0.5 - rrectSdfScalar(lp_x, lp_y, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);
    return (1.0 - raw) * mask;
}

fn applyColorFilterSw(pm: Vec4f, prim: *const n2d.GpuPrim, headroom: f32) Vec4f {
    const cf_kind = (prim.flags >> 2) & 3;
    if (cf_kind == 0) return pm;
    const hi = @max(headroom, 1.0);
    if (cf_kind == 1) {
        const a = std.math.clamp(pm[3], 0.0, 1.0);
        const ur: f32 = if (a > 1e-5) std.math.clamp(pm[0] / a, 0.0, hi) else 0.0;
        const ug: f32 = if (a > 1e-5) std.math.clamp(pm[1] / a, 0.0, hi) else 0.0;
        const ub: f32 = if (a > 1e-5) std.math.clamp(pm[2] / a, 0.0, hi) else 0.0;
        const rgba = Vec4f{ ur, ug, ub, a };
        const r0: Vec4f = prim.rect;
        const r1: Vec4f = prim.radii;
        const r2: Vec4f = prim.p0;
        const r3: Vec4f = prim.p1;
        const out_r = std.math.clamp(@reduce(.Add, r0 * rgba) + prim.aux_rect[0], 0.0, hi);
        const out_g = std.math.clamp(@reduce(.Add, r1 * rgba) + prim.aux_rect[1], 0.0, hi);
        const out_b = std.math.clamp(@reduce(.Add, r2 * rgba) + prim.aux_rect[2], 0.0, hi);
        const out_a = std.math.clamp(@reduce(.Add, r3 * rgba) + prim.aux_rect[3], 0.0, 1.0);
        return Vec4f{ out_r * out_a, out_g * out_a, out_b * out_a, out_a };
    }
    const bmode_raw: u8 = @intCast((prim.flags >> 8) & 15);
    const bmode: geom.BlendMode = @fromBackingInt(bmode_raw);
    return geom.blendPremulWithHeadroom(prim.aux_rect, @as([4]f32, pm), bmode, hi);
}

inline fn decodeSrgbToBackingSw(rgb: [3]f32, linear_mode: u32) [3]f32 {
    const lin = [3]f32{
        geom.srgbToLinear(rgb[0]),
        geom.srgbToLinear(rgb[1]),
        geom.srgbToLinear(rgb[2]),
    };
    return switch (linear_mode) {
        2 => geom.convertLinearGamut(lin, .bt709, .display_p3),
        3 => geom.convertLinearGamut(lin, .bt709, .bt2020),
        else => lin,
    };
}

fn blendVec4Premul(dst: Vec4f, src: Vec4f, headroom: f32) Vec4f {
    const hi = @max(headroom, 1.0);
    const max_v = Vec4f{ hi, hi, hi, 1.0 };
    const zero: Vec4f = @splat(0.0);
    const s = @min(max_v, @max(zero, src));
    return @min(max_v, s + dst * @as(Vec4f, @splat(1.0 - s[3])));
}

fn blendPixel(
    dst: [*]u8,
    px_idx: usize,
    is_f16: bool,
    headroom: f32,
    src: Vec4f,
    cov: f32,
    blend_kind: n2d.BlendKind,
) void {
    const zero: Vec4f = @splat(0.0);
    const hi: f32 = if (is_f16) @max(headroom, 1.0) else 1.0;
    const max_v = Vec4f{ hi, hi, hi, 1.0 };
    const s = @min(max_v, @max(zero, src));
    const sa = s[3];
    const c = std.math.clamp(cov, 0.0, 1.0);
    const eps_lo: f32 = if (is_f16) 1e-5 else (0.5 / 255.0);
    const eps_hi: f32 = if (is_f16) 0.9999 else (254.5 / 255.0);
    const bpp: usize = if (is_f16) 8 else 4;

    switch (blend_kind) {
        .src_over => {
            if (sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            if (sa >= eps_hi) {
                storePixel(dst, px_idx, s, is_f16, hi);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, @min(max_v, s + d * @as(Vec4f, @splat(1.0 - sa))), is_f16, hi);
        },
        .dst_out => {
            if (sa <= eps_lo) return;
            if (sa >= eps_hi) {
                @memset(dst[px_idx * bpp ..][0..bpp], 0);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, d * @as(Vec4f, @splat(1.0 - sa)), is_f16, hi);
        },
        .clear => {
            if (c <= eps_lo) return;
            if (c >= eps_hi) {
                @memset(dst[px_idx * bpp ..][0..bpp], 0);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, d * @as(Vec4f, @splat(1.0 - c)), is_f16, hi);
        },
        .source => {
            if (c <= 0.0 and sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            if (c >= eps_hi) {
                storePixel(dst, px_idx, s, is_f16, hi);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, @min(max_v, s + d * @as(Vec4f, @splat(1.0 - c))), is_f16, hi);
        },
        .plus => {
            if (sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, @min(max_v, s + d), is_f16, hi);
        },
        .multiply => {
            if (sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const da = d[3];
            var out = s * @as(Vec4f, @splat(1.0 - da)) + d * @as(Vec4f, @splat(1.0 - sa)) + s * d;
            out[3] = sa + da * (1.0 - sa);
            storePixel(dst, px_idx, @min(max_v, @max(zero, out)), is_f16, hi);
        },
        .mask_over => {
            if (c <= eps_lo) return;
            if (c >= eps_hi) {
                storePixel(dst, px_idx, Vec4f{ 0, 0, 0, 1 }, is_f16, hi);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            const inv_c = 1.0 - c;
            storePixel(dst, px_idx, Vec4f{ d[0] * inv_c, d[1] * inv_c, d[2] * inv_c, c + d[3] * inv_c }, is_f16, hi);
        },
        .screen, .dst_over, .src_atop, .xor, .overlay, .darken, .lighten, .difference => {
            if (sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const bm: geom.BlendMode = switch (blend_kind) {
                .screen => .screen,
                .dst_over => .destination_over,
                .src_atop => .source_atop,
                .xor => .xor,
                .overlay => .overlay,
                .darken => .darken,
                .lighten => .lighten,
                .difference => .difference,
                else => unreachable,
            };
            const res = geom.blendPremulWithHeadroom(@as([4]f32, s), @as([4]f32, d), bm, hi);
            storePixel(dst, px_idx, res, is_f16, hi);
        },
        .dst_in => {
            const m = std.math.clamp(c - sa, 0.0, 1.0);
            if (m <= eps_lo) return;
            if (m >= eps_hi) {
                @memset(dst[px_idx * bpp ..][0..bpp], 0);
                return;
            }
            const d = loadPixel(dst, px_idx, is_f16);
            storePixel(dst, px_idx, d * @as(Vec4f, @splat(1.0 - m)), is_f16, hi);
        },
        .src_in => {
            if (c <= 0.0 and sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const da = d[3];
            const inv_c = 1.0 - c;
            var out = s * @as(Vec4f, @splat(da)) + d * @as(Vec4f, @splat(inv_c));
            out[3] = sa * da + da * inv_c;
            storePixel(dst, px_idx, @min(max_v, @max(zero, out)), is_f16, hi);
        },
        .dst_in_mask => {
            const m = std.math.clamp(c - sa, 0.0, 1.0);
            if (m <= eps_lo) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const inv_m = 1.0 - m;
            storePixel(dst, px_idx, Vec4f{ d[0] * inv_m, d[1] * inv_m, d[2] * inv_m, m + d[3] * inv_m }, is_f16, hi);
        },
        .src_in_p1 => {
            if (sa <= eps_lo) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const inv_sa = 1.0 - sa;
            storePixel(dst, px_idx, Vec4f{ d[0] * inv_sa, d[1] * inv_sa, d[2] * inv_sa, d[3] }, is_f16, hi);
        },
        .src_in_p2 => {
            if (c <= 0.0 and sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const d = loadPixel(dst, px_idx, is_f16);
            const da = d[3];
            const inv_sa = 1.0 - sa;
            const out = Vec4f{
                s[0] * da + d[0],
                s[1] * da + d[1],
                s[2] * da + d[2],
                da * inv_sa,
            };
            storePixel(dst, px_idx, @min(max_v, @max(zero, out)), is_f16, hi);
        },
        .src_in_mask => {
            if (c <= 0.0 and sa <= 0.0 and !@reduce(.Or, s > zero)) return;
            const m = std.math.clamp(c - sa, 0.0, 1.0);
            const d = loadPixel(dst, px_idx, is_f16);
            const s_mask = Vec4f{ s[0], s[1], s[2], m };
            storePixel(dst, px_idx, @min(max_v, s_mask + d * @as(Vec4f, @splat(1.0 - m))), is_f16, hi);
        },
    }
}

pub fn unpremulRowSimd(dst: []u8, src: []const u8, pixel_count: usize) void {
    var i: usize = 0;
    while (i < pixel_count) : (i += 1) {
        const off = i * 4;
        const a = src[off + 3];
        if (a == 255) {
            if (dst.ptr != src.ptr) @memcpy(dst[off..][0..4], src[off..][0..4]);
        } else if (a == 0) {
            @memset(dst[off..][0..4], 0);
        } else {
            const inv_a = 255.0 / @as(f32, @floatFromInt(a));
            const rgb = Vec4f{
                @floatFromInt(src[off + 0]),
                @floatFromInt(src[off + 1]),
                @floatFromInt(src[off + 2]),
                0.0,
            } * @as(Vec4f, @splat(inv_a)) + @as(Vec4f, @splat(0.5));
            const clamped = @min(@as(Vec4f, @splat(255.0)), @max(@as(Vec4f, @splat(0.0)), rgb));
            dst[off + 0] = @intFromFloat(clamped[0]);
            dst[off + 1] = @intFromFloat(clamped[1]);
            dst[off + 2] = @intFromFloat(clamped[2]);
            dst[off + 3] = a;
        }
    }
}

pub const convertNv12ToRgbaCpu = color_conv.convertNv12ToRgbaCpu;
pub const convertP010ToRgbaCpu = color_conv.convertP010ToRgbaCpu;

// ---- Core `@Vector` SIMD Software 2D Rasterizer -----------------------------

pub const NativeSoftware2D = struct {
    layer_pool: [MAX_LAYER_STACK]SwRenderBuf = @splat(.{}),
    blur_ping: SwRenderBuf = .{},
    blur_pong: SwRenderBuf = .{},

    pub fn destroy(self: *NativeSoftware2D, gpa: std.mem.Allocator) void {
        for (&self.layer_pool) |*l| l.destroy(gpa);
        self.blur_ping.destroy(gpa);
        self.blur_pong.destroy(gpa);
    }

    pub fn render(
        self: *NativeSoftware2D,
        gpa: std.mem.Allocator,
        backing: *SwWindowBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_alpha: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        transients: []const n2d.TransientTexDesc,
    ) bool {
        return self.renderWithPipeline(
            gpa,
            backing,
            is_tile,
            phys_w,
            phys_h,
            tile_w,
            tile_h,
            tiles,
            .{},
            verts,
            prims,
            clips,
            cmds,
            glyph_alpha,
            glyph_w,
            glyph_h,
            &.{},
            0,
            0,
            grad_rgba,
            grad_w,
            grad_h,
            false,
            transients,
        );
    }

    pub fn renderWithPipeline(
        self: *NativeSoftware2D,
        gpa: std.mem.Allocator,
        backing: *SwWindowBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        pipeline: geom.ColorPipeline,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_alpha: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_color_rgba: []const u8,
        glyph_color_w: u32,
        glyph_color_h: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        grad_is_f16: bool,
        transients: []const n2d.TransientTexDesc,
    ) bool {
        if (phys_w <= 0 or phys_h <= 0) return false;
        const use_f16 = pipeline.useLinearBacking();
        const linear_mode = n2d.linearBackingMode(pipeline);
        const headroom = pipeline.effectiveHeadroom();

        if (!backing.ensureBackingFormat(gpa, phys_w, phys_h, use_f16)) return false;
        if (is_tile) {
            if (tile_w <= 0 or tile_h <= 0) return false;
            if (!backing.ensureTileFormat(gpa, tile_w, tile_h, use_f16)) return false;
        }

        const glyph_view: TexView = if (glyph_w > 0 and glyph_h > 0 and glyph_alpha.len >= @as(usize, glyph_w) * @as(usize, glyph_h))
            .{ .ptr = glyph_alpha.ptr, .w = glyph_w, .h = glyph_h, .stride = glyph_w, .is_r8 = true }
        else
            .{};
        const glyph_color_view: TexView = if (glyph_color_w > 0 and glyph_color_h > 0 and glyph_color_rgba.len >= @as(usize, glyph_color_w) * @as(usize, glyph_color_h) * 4)
            .{ .ptr = glyph_color_rgba.ptr, .w = glyph_color_w, .h = glyph_color_h, .stride = glyph_color_w * 4 }
        else
            .{};
        const grad_bpp: u32 = if (grad_is_f16) 8 else 4;
        const grad_view: TexView = if (grad_w > 0 and grad_h > 0 and grad_rgba.len >= @as(usize, grad_w) * @as(usize, grad_h) * grad_bpp)
            .{ .ptr = grad_rgba.ptr, .w = grad_w, .h = grad_h, .stride = grad_w * grad_bpp, .is_f16 = grad_is_f16 }
        else
            .{};

        const TargetEntry = struct {
            rt: *SwRenderBuf,
            logic_w: i32,
            logic_h: i32,
            origin_x: i32,
            origin_y: i32,
        };
        var stack: [MAX_LAYER_STACK + 1]TargetEntry = undefined;
        var depth: usize = 0;
        const root_rt: *SwRenderBuf = if (is_tile) &backing.tile else &backing.backing;
        root_rt.clearZero();
        var frame_max_layer_w: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_layer_h: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_blur_w: i32 = 0;
        var frame_max_blur_h: i32 = 0;
        stack[0] = .{
            .rt = root_rt,
            .logic_w = if (is_tile) tile_w else phys_w,
            .logic_h = if (is_tile) tile_h else phys_h,
            .origin_x = 0,
            .origin_y = 0,
        };

        for (cmds) |cmd| {
            const kind: n2d.CmdKind = @fromBackingInt(cmd.kind);
            switch (kind) {
                .draw_batch => {
                    if (cmd.vertex_count < 3) continue;
                    const cur = stack[depth];
                    const sc = clipScissor(cmd.scissor, cur.origin_x, cur.origin_y, cur.rt.w, cur.rt.h) orelse continue;
                    const tk: n2d.TexKind = @fromBackingInt(cmd.tex_kind);
                    const tex: TexView = switch (tk) {
                        .none => .{},
                        .glyph_atlas => glyph_view,
                        .glyph_color_atlas => glyph_color_view,
                        .grad_atlas => grad_view,
                        .external_gpu => if (cmd.gpu_tex) |p| @as(*const TexView, @ptrCast(@alignCast(p))).* else .{},
                        .transient => blk: {
                            if (cmd.transient_idx >= 0 and @as(usize, @intCast(cmd.transient_idx)) < transients.len) {
                                const td = transients[@intCast(cmd.transient_idx)];
                                const td_f16 = td.format == 1;
                                const td_bpp: u32 = if (td_f16) 8 else 4;
                                const st = if (td.stride >= td.width * td_bpp) td.stride else td.width * td_bpp;
                                break :blk .{ .ptr = td.rgba_ptr, .w = td.width, .h = td.height, .stride = st, .is_f16 = td_f16 };
                            }
                            break :blk .{};
                        },
                    };
                    if (tk != .none and !tex.valid()) continue;

                    rasterBatchTriangles(
                        cur.rt,
                        cur.origin_x,
                        cur.origin_y,
                        sc,
                        verts,
                        cmd.first_vertex,
                        cmd.vertex_count,
                        prims,
                        clips,
                        tex,
                        .{ 1.0, 1.0 },
                        cmd.sampling_nearest != 0,
                        @fromBackingInt(cmd.blend),
                        linear_mode,
                        headroom,
                    );
                },
                .push_layer => {
                    if (depth >= MAX_LAYER_STACK) continue;
                    const lw = @max(1, cmd.rect_px[2]);
                    const lh = @max(1, cmd.rect_px[3]);
                    frame_max_layer_w[depth] = @max(frame_max_layer_w[depth], lw);
                    frame_max_layer_h[depth] = @max(frame_max_layer_h[depth], lh);
                    const pool_rt = &self.layer_pool[depth];
                    if (!pool_rt.ensureGrowOnlyFormat(gpa, lw, lh, use_f16)) continue;
                    pool_rt.clearZero();
                    depth += 1;
                    stack[depth] = .{
                        .rt = pool_rt,
                        .logic_w = lw,
                        .logic_h = lh,
                        .origin_x = cmd.rect_px[0],
                        .origin_y = cmd.rect_px[1],
                    };
                },
                .pop_layer => {
                    if (depth == 0) continue;
                    const child = stack[depth];
                    depth -= 1;
                    const parent = stack[depth];
                    if (cmd.aux_prim_vert_count >= 6 and child.rt.w > 0 and child.rt.h > 0) {
                        var comp_rt: *const SwRenderBuf = child.rt;
                        const sig_x = if (std.math.isNan(cmd.params[0])) @as(f32, 0.0) else std.math.clamp(cmd.params[0], 0.0, 16.0);
                        const sig_y = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                        if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0) {
                            frame_max_blur_w = @max(frame_max_blur_w, child.logic_w);
                            frame_max_blur_h = @max(frame_max_blur_h, child.logic_h);
                        }
                        if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0 and
                            self.blur_ping.ensureGrowOnlyFormat(gpa, child.logic_w, child.logic_h, use_f16) and
                            self.blur_pong.ensureGrowOnlyFormat(gpa, child.logic_w, child.logic_h, use_f16))
                        {
                            const rad_x: i32 = if (sig_x > 0.1) @intFromFloat(@ceil(sig_x * 3.0)) else 0;
                            const rad_y: i32 = if (sig_y > 0.1) @intFromFloat(@ceil(sig_y * 3.0)) else 0;
                            runGaussianBlurTwoPass(
                                child.rt,
                                child.logic_w,
                                child.logic_h,
                                0,
                                0,
                                child.logic_w,
                                child.logic_h,
                                sig_x,
                                rad_x,
                                sig_y,
                                rad_y,
                                &self.blur_ping,
                                &self.blur_pong,
                                headroom,
                            );
                            comp_rt = &self.blur_pong;
                        }

                        if (clipScissor(cmd.scissor, parent.origin_x, parent.origin_y, parent.rt.w, parent.rt.h)) |sc| {
                            const child_bpp: u32 = if (comp_rt.is_f16) 8 else 4;
                            const child_tex = TexView{
                                .ptr = comp_rt.buf.ptr,
                                .w = @intCast(comp_rt.w),
                                .h = @intCast(comp_rt.h),
                                .stride = @as(u32, @intCast(comp_rt.w)) * child_bpp,
                                .is_f16 = comp_rt.is_f16,
                            };
                            rasterBatchTriangles(
                                parent.rt,
                                parent.origin_x,
                                parent.origin_y,
                                sc,
                                verts,
                                cmd.aux_prim_first_vert,
                                cmd.aux_prim_vert_count,
                                prims,
                                clips,
                                child_tex,
                                .{
                                    @as(f32, @floatFromInt(child.logic_w)) / @as(f32, @floatFromInt(comp_rt.w)),
                                    @as(f32, @floatFromInt(child.logic_h)) / @as(f32, @floatFromInt(comp_rt.h)),
                                },
                                false,
                                @fromBackingInt(cmd.blend),
                                linear_mode,
                                headroom,
                            );
                        }
                    }
                },
                .backdrop_blur => {
                    const cur = stack[depth];
                    const sx = cmd.rect_px[0] - cur.origin_x;
                    const sy = cmd.rect_px[1] - cur.origin_y;
                    const sw = cmd.rect_px[2];
                    const sh = cmd.rect_px[3];
                    if (sw <= 0 or sh <= 0 or cur.rt.w <= 0 or cur.rt.h <= 0) continue;
                    frame_max_blur_w = @max(frame_max_blur_w, sw);
                    frame_max_blur_h = @max(frame_max_blur_h, sh);
                    if (!self.blur_ping.ensureGrowOnlyFormat(gpa, sw, sh, use_f16) or
                        !self.blur_pong.ensureGrowOnlyFormat(gpa, sw, sh, use_f16))
                    {
                        continue;
                    }

                    const sigma = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    const radius: i32 = if (sigma > 0.1) @intFromFloat(@ceil(sigma * 3.0)) else 0;

                    runGaussianBlurTwoPass(cur.rt, cur.logic_w, cur.logic_h, sx, sy, sw, sh, sigma, radius, sigma, radius, &self.blur_ping, &self.blur_pong, headroom);

                    if (cmd.aux_prim_vert_count >= 6) {
                        if (clipScissor(cmd.scissor, cur.origin_x, cur.origin_y, cur.rt.w, cur.rt.h)) |sc| {
                            const blur_bpp: u32 = if (self.blur_pong.is_f16) 8 else 4;
                            const blur_tex = TexView{
                                .ptr = self.blur_pong.buf.ptr,
                                .w = @intCast(self.blur_pong.w),
                                .h = @intCast(self.blur_pong.h),
                                .stride = @as(u32, @intCast(self.blur_pong.w)) * blur_bpp,
                                .is_f16 = self.blur_pong.is_f16,
                            };
                            rasterBatchTriangles(
                                cur.rt,
                                cur.origin_x,
                                cur.origin_y,
                                sc,
                                verts,
                                cmd.aux_prim_first_vert,
                                cmd.aux_prim_vert_count,
                                prims,
                                clips,
                                blur_tex,
                                .{ 1.0, 1.0 },
                                false,
                                .src_over,
                                linear_mode,
                                headroom,
                            );
                        }
                    }
                },
            }
        }

        if (is_tile) {
            const bpp = backing.backing.bpp();
            const tile_stride: usize = @as(usize, @intCast(backing.tile.w)) * bpp;
            const back_stride: usize = @as(usize, @intCast(backing.backing.w)) * bpp;
            for (tiles) |t| {
                const reg = computeSwCopyRegion(t, backing.tile.w, backing.tile.h, backing.backing.w, backing.backing.h) orelse continue;
                const copy_bytes = @as(usize, reg.copy_w) * bpp;
                var row: usize = 0;
                while (row < reg.copy_h) : (row += 1) {
                    const s_off = (@as(usize, @intCast(reg.src_y)) + row) * tile_stride + @as(usize, @intCast(reg.src_x)) * bpp;
                    const d_off = (@as(usize, @intCast(reg.dst_y)) + row) * back_stride + @as(usize, @intCast(reg.dst_x)) * bpp;
                    @memcpy(backing.backing.buf[d_off .. d_off + copy_bytes], backing.tile.buf[s_off .. s_off + copy_bytes]);
                }
            }
        }

        if (!is_tile or @as(i64, backing.tile.w) * @as(i64, backing.tile.h) > SwRenderBuf.WARM_MAX_PIXELS) {
            if (backing.tile.buf.len > 0) backing.tile.destroy(gpa);
        }
        for (0..MAX_LAYER_STACK) |li| {
            self.layer_pool[li].noteFrameUsage(gpa, frame_max_layer_w[li], frame_max_layer_h[li], use_f16);
        }
        self.blur_ping.noteFrameUsage(gpa, frame_max_blur_w, frame_max_blur_h, use_f16);
        self.blur_pong.noteFrameUsage(gpa, frame_max_blur_w, frame_max_blur_h, use_f16);

        backing.valid = true;
        return true;
    }

    pub fn presentBackingOnly(
        self: *NativeSoftware2D,
        backing: *const SwWindowBacking,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        _ = self;
        return compositeSoftwarePresent(null, 0, 0, &.{}, 1.0, .{}, backing, target, full_w, full_h, true);
    }

    pub fn presentBackingOnlyWithPipeline(
        self: *NativeSoftware2D,
        pipeline: geom.ColorPipeline,
        backing: *const SwWindowBacking,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        _ = self;
        return compositeSoftwarePresent(null, 0, 0, &.{}, 1.0, pipeline, backing, target, full_w, full_h, true);
    }

    pub fn compositePresent(
        self: *NativeSoftware2D,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing: *const SwWindowBacking,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        _ = self;
        return compositeSoftwarePresent(reg, window_id, present_seq, slots, paint_scale, .{}, backing, target, full_w, full_h, false);
    }

    pub fn compositePresentWithPipeline(
        self: *NativeSoftware2D,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        pipeline: geom.ColorPipeline,
        backing: *const SwWindowBacking,
        target: scheduler.PresentTarget,
        full_w: i32,
        full_h: i32,
    ) bool {
        _ = self;
        return compositeSoftwarePresent(reg, window_id, present_seq, slots, paint_scale, pipeline, backing, target, full_w, full_h, false);
    }
};

fn clipScissor(sc: [4]i32, origin_x: i32, origin_y: i32, rt_w: i32, rt_h: i32) ?[4]i32 {
    const sx = sc[0] - origin_x;
    const sy = sc[1] - origin_y;
    const x0 = @max(0, sx);
    const y0 = @max(0, sy);
    const x1 = @min(rt_w, sx + sc[2]);
    const y1 = @min(rt_h, sy + sc[3]);
    if (x1 <= x0 or y1 <= y0) return null;
    return .{ x0, y0, x1, y1 };
}

inline fn loadBlurPx(comptime is_f16: bool, ptr: [*]const u8, px_idx: usize) Vec4f {
    if (is_f16) return loadRgba16f(ptr, px_idx * 8);
    const v: @Vector(4, u8) = ptr[px_idx * 4 ..][0..4].*;
    return @floatFromInt(v);
}

inline fn storeBlurPx(comptime is_f16: bool, dst: [*]u8, px_idx: usize, col: Vec4f, headroom: f32) void {
    if (is_f16) {
        storeRgba16f(dst, px_idx * 8, col, headroom);
        return;
    }
    const zero: Vec4f = @splat(0.0);
    const hi: Vec4f = @splat(255.0);
    const half: Vec4f = @splat(0.5);
    const c = @min(hi, @max(zero, col)) + half;
    const u8v: @Vector(4, u8) = @intFromFloat(c);
    dst[px_idx * 4 ..][0..4].* = u8v;
}

fn runGaussianBlurTwoPassImpl(
    comptime is_f16: bool,
    src_rt: *const SwRenderBuf,
    src_logic_w: i32,
    src_logic_h: i32,
    sx: i32,
    sy: i32,
    sw: i32,
    sh: i32,
    sigma_x: f32,
    radius_x: i32,
    sigma_y: f32,
    radius_y: i32,
    ping: *SwRenderBuf,
    pong: *SwRenderBuf,
    headroom: f32,
) void {
    const min_x = std.math.clamp(sx, 0, src_rt.w - 1);
    const max_x = @max(min_x, @min(@min(src_logic_w, src_rt.w) - 1, sx + sw - 1));
    const min_y = std.math.clamp(sy, 0, src_rt.h - 1);
    const max_y = @max(min_y, @min(@min(src_logic_h, src_rt.h) - 1, sy + sh - 1));

    const bpp: usize = if (is_f16) 8 else 4;
    const src_stride: usize = @as(usize, @intCast(src_rt.w)) * bpp;
    const dst_stride: usize = @as(usize, @intCast(sw)) * bpp;
    const rx: i32 = if (radius_x <= 0 or sigma_x <= 0.1) 0 else @min(radius_x, 48);
    const ry: i32 = if (radius_y <= 0 or sigma_y <= 0.1) 0 else @min(radius_y, 48);

    if (rx == 0) {
        var dy: i32 = 0;
        while (dy < sh) : (dy += 1) {
            const cy: usize = @intCast(std.math.clamp(sy + dy, min_y, max_y));
            const s_row = src_rt.buf.ptr + cy * src_stride;
            const d_row = (if (ry == 0) pong.buf.ptr else ping.buf.ptr) + @as(usize, @intCast(dy)) * dst_stride;
            var dx: i32 = 0;
            while (dx < sw) : (dx += 1) {
                const cx: usize = @intCast(std.math.clamp(sx + dx, min_x, max_x));
                @memcpy(d_row[@as(usize, @intCast(dx)) * bpp ..][0..bpp], s_row[cx * bpp ..][0..bpp]);
            }
        }
        if (ry == 0) return;
    } else {
        var weights_x: [49]Vec4f = undefined;
        const inv_2sx2 = 0.5 / (sigma_x * sigma_x);
        var raw_wx: [49]f32 = undefined;
        raw_wx[0] = 1.0;
        var wx_sum: f32 = 1.0;
        var k: i32 = 1;
        while (k <= rx) : (k += 1) {
            const fk: f32 = @floatFromInt(k);
            const w = @exp(-fk * fk * inv_2sx2);
            raw_wx[@intCast(k)] = w;
            wx_sum += 2.0 * w;
        }
        const inv_sum_x = 1.0 / wx_sum;
        k = 0;
        while (k <= rx) : (k += 1) {
            weights_x[@intCast(k)] = @splat(raw_wx[@intCast(k)] * inv_sum_x);
        }

        // Interior dx range where sx + dx - rx >= min_x and sx + dx + rx <= max_x (zero clamping needed).
        const int_start: i32 = std.math.clamp(min_x + rx - sx, 0, sw);
        const int_end: i32 = std.math.clamp(max_x - rx - sx + 1, int_start, sw);
        const rx_u: usize = @intCast(rx);

        var dy: i32 = 0;
        while (dy < sh) : (dy += 1) {
            const cy: usize = @intCast(std.math.clamp(sy + dy, min_y, max_y));
            const s_row = src_rt.buf.ptr + cy * src_stride;
            const p_row = (if (ry == 0) pong.buf.ptr else ping.buf.ptr) + @as(usize, @intCast(dy)) * dst_stride;

            var dx: i32 = 0;
            while (dx < int_start) : (dx += 1) {
                const bx = sx + dx;
                const c0: usize = @intCast(std.math.clamp(bx, min_x, max_x));
                var acc = loadBlurPx(is_f16, s_row, c0) * weights_x[0];
                var tap: i32 = 1;
                while (tap <= rx) : (tap += 1) {
                    const cp: usize = @intCast(std.math.clamp(bx + tap, min_x, max_x));
                    const cn: usize = @intCast(std.math.clamp(bx - tap, min_x, max_x));
                    acc += (loadBlurPx(is_f16, s_row, cp) + loadBlurPx(is_f16, s_row, cn)) * weights_x[@intCast(tap)];
                }
                storeBlurPx(is_f16, p_row, @intCast(dx), acc, headroom);
            }

            while (dx + 4 <= int_end) : (dx += 4) {
                const bx_u: usize = @intCast(sx + dx);
                var a0 = loadBlurPx(is_f16, s_row, bx_u + 0) * weights_x[0];
                var a1 = loadBlurPx(is_f16, s_row, bx_u + 1) * weights_x[0];
                var a2 = loadBlurPx(is_f16, s_row, bx_u + 2) * weights_x[0];
                var a3 = loadBlurPx(is_f16, s_row, bx_u + 3) * weights_x[0];
                var tap: usize = 1;
                while (tap <= rx_u) : (tap += 1) {
                    const wx = weights_x[tap];
                    a0 += (loadBlurPx(is_f16, s_row, bx_u + 0 + tap) + loadBlurPx(is_f16, s_row, bx_u + 0 - tap)) * wx;
                    a1 += (loadBlurPx(is_f16, s_row, bx_u + 1 + tap) + loadBlurPx(is_f16, s_row, bx_u + 1 - tap)) * wx;
                    a2 += (loadBlurPx(is_f16, s_row, bx_u + 2 + tap) + loadBlurPx(is_f16, s_row, bx_u + 2 - tap)) * wx;
                    a3 += (loadBlurPx(is_f16, s_row, bx_u + 3 + tap) + loadBlurPx(is_f16, s_row, bx_u + 3 - tap)) * wx;
                }
                const dx_u: usize = @intCast(dx);
                storeBlurPx(is_f16, p_row, dx_u + 0, a0, headroom);
                storeBlurPx(is_f16, p_row, dx_u + 1, a1, headroom);
                storeBlurPx(is_f16, p_row, dx_u + 2, a2, headroom);
                storeBlurPx(is_f16, p_row, dx_u + 3, a3, headroom);
            }
            while (dx < int_end) : (dx += 1) {
                const bx_u: usize = @intCast(sx + dx);
                var acc = loadBlurPx(is_f16, s_row, bx_u) * weights_x[0];
                var tap: usize = 1;
                while (tap <= rx_u) : (tap += 1) {
                    acc += (loadBlurPx(is_f16, s_row, bx_u + tap) + loadBlurPx(is_f16, s_row, bx_u - tap)) * weights_x[tap];
                }
                storeBlurPx(is_f16, p_row, @intCast(dx), acc, headroom);
            }

            while (dx < sw) : (dx += 1) {
                const bx = sx + dx;
                const c0: usize = @intCast(std.math.clamp(bx, min_x, max_x));
                var acc = loadBlurPx(is_f16, s_row, c0) * weights_x[0];
                var tap: i32 = 1;
                while (tap <= rx) : (tap += 1) {
                    const cp: usize = @intCast(std.math.clamp(bx + tap, min_x, max_x));
                    const cn: usize = @intCast(std.math.clamp(bx - tap, min_x, max_x));
                    acc += (loadBlurPx(is_f16, s_row, cp) + loadBlurPx(is_f16, s_row, cn)) * weights_x[@intCast(tap)];
                }
                storeBlurPx(is_f16, p_row, @intCast(dx), acc, headroom);
            }
        }
        if (ry == 0) return;
    }

    var weights_y: [49]Vec4f = undefined;
    var raw_wy: [49]f32 = undefined;
    const inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    raw_wy[0] = 1.0;
    var wy_sum: f32 = 1.0;
    var ky: i32 = 1;
    while (ky <= ry) : (ky += 1) {
        const fk: f32 = @floatFromInt(ky);
        const w = @exp(-fk * fk * inv_2sy2);
        raw_wy[@intCast(ky)] = w;
        wy_sum += 2.0 * w;
    }
    const inv_sum_y = 1.0 / wy_sum;
    ky = 0;
    while (ky <= ry) : (ky += 1) {
        weights_y[@intCast(ky)] = @splat(raw_wy[@intCast(ky)] * inv_sum_y);
    }

    const max_py = sh - 1;
    const ry_u: usize = @intCast(ry);
    const sw_u: usize = @intCast(sw);
    var rp_rows: [49][*]const u8 = undefined;
    var rn_rows: [49][*]const u8 = undefined;

    const tile_w: usize = 32;
    var acc_tile: [tile_w]Vec4f = undefined;

    var dy: i32 = 0;
    while (dy < sh) : (dy += 1) {
        const out_row = pong.buf.ptr + @as(usize, @intCast(dy)) * dst_stride;
        const row0 = ping.buf.ptr + @as(usize, @intCast(dy)) * dst_stride;
        var tap_i: i32 = 1;
        while (tap_i <= ry) : (tap_i += 1) {
            const yp: usize = @intCast(@min(max_py, dy + tap_i));
            const yn: usize = @intCast(@max(0, dy - tap_i));
            rp_rows[@intCast(tap_i)] = ping.buf.ptr + yp * dst_stride;
            rn_rows[@intCast(tap_i)] = ping.buf.ptr + yn * dst_stride;
        }

        var x_base: usize = 0;
        while (x_base < sw_u) : (x_base += tile_w) {
            const n = @min(tile_w, sw_u - x_base);
            for (0..n) |t| {
                acc_tile[t] = loadBlurPx(is_f16, row0, x_base + t) * weights_y[0];
            }
            var tap: usize = 1;
            while (tap <= ry_u) : (tap += 1) {
                const rp = rp_rows[tap];
                const rn = rn_rows[tap];
                const wy = weights_y[tap];
                for (0..n) |t| {
                    const xi = x_base + t;
                    acc_tile[t] += (loadBlurPx(is_f16, rp, xi) + loadBlurPx(is_f16, rn, xi)) * wy;
                }
            }
            for (0..n) |t| {
                storeBlurPx(is_f16, out_row, x_base + t, acc_tile[t], headroom);
            }
        }
    }
}

fn runGaussianBlurTwoPass(
    src_rt: *const SwRenderBuf,
    src_logic_w: i32,
    src_logic_h: i32,
    sx: i32,
    sy: i32,
    sw: i32,
    sh: i32,
    sigma_x: f32,
    radius_x: i32,
    sigma_y: f32,
    radius_y: i32,
    ping: *SwRenderBuf,
    pong: *SwRenderBuf,
    headroom: f32,
) void {
    if (src_rt.is_f16) {
        runGaussianBlurTwoPassImpl(true, src_rt, src_logic_w, src_logic_h, sx, sy, sw, sh, sigma_x, radius_x, sigma_y, radius_y, ping, pong, headroom);
    } else {
        runGaussianBlurTwoPassImpl(false, src_rt, src_logic_w, src_logic_h, sx, sy, sw, sh, sigma_x, radius_x, sigma_y, radius_y, ping, pong, headroom);
    }
}

fn rasterBatchTriangles(
    rt: *SwRenderBuf,
    origin_x: i32,
    origin_y: i32,
    sc: [4]i32,
    verts: []const n2d.GpuVertex,
    first_vertex: u32,
    vertex_count: u32,
    prims: []const n2d.GpuPrim,
    clips: []const n2d.GpuClip,
    tex: TexView,
    tex_uv_scale: [2]f32,
    nearest: bool,
    blend_kind: n2d.BlendKind,
    linear_mode: u32,
    headroom: f32,
) void {
    const end_v = @min(verts.len, @as(usize, first_vertex) + @as(usize, vertex_count));
    const f_ox: f32 = @floatFromInt(origin_x);
    const f_oy: f32 = @floatFromInt(origin_y);
    const rt_w_px: usize = @intCast(rt.w);
    const is_f16 = rt.is_f16;

    var vi: usize = first_vertex;
    while (vi + 2 < end_v) : (vi += 3) {
        const v0 = verts[vi + 0];
        var v1 = verts[vi + 1];
        var v2 = verts[vi + 2];
        if (v0.prim_idx >= prims.len) continue;
        const prim = &prims[v0.prim_idx];

        const p0x = v0.pos[0] - f_ox;
        const p0y = v0.pos[1] - f_oy;
        var p1x = v1.pos[0] - f_ox;
        var p1y = v1.pos[1] - f_oy;
        var p2x = v2.pos[0] - f_ox;
        var p2y = v2.pos[1] - f_oy;

        var area2 = (p1x - p0x) * (p2y - p0y) - (p1y - p0y) * (p2x - p0x);
        if (@abs(area2) < 1e-5) continue;
        if (area2 < 0.0) {
            std.mem.swap(n2d.GpuVertex, &v1, &v2);
            std.mem.swap(f32, &p1x, &p2x);
            std.mem.swap(f32, &p1y, &p2y);
            area2 = -area2;
        }

        const min_fx = @min(p0x, @min(p1x, p2x));
        const max_fx = @max(p0x, @max(p1x, p2x));
        const min_fy = @min(p0y, @min(p1y, p2y));
        const max_fy = @max(p0y, @max(p1y, p2y));
        if (!std.math.isFinite(min_fx) or !std.math.isFinite(max_fx) or
            !std.math.isFinite(min_fy) or !std.math.isFinite(max_fy))
        {
            continue;
        }

        const bx0 = @max(sc[0], @as(i32, @intFromFloat(@floor(min_fx - 0.5))));
        const by0 = @max(sc[1], @as(i32, @intFromFloat(@floor(min_fy - 0.5))));
        const bx1 = @min(sc[2], @as(i32, @intFromFloat(@ceil(max_fx + 0.5))) + 1);
        const by1 = @min(sc[3], @as(i32, @intFromFloat(@ceil(max_fy + 0.5))) + 1);
        if (bx1 <= bx0 or by1 <= by0) continue;

        // 24.8 subpixel fixed-point edge setup with Top-Left Fill Rule tie-breaking.
        const X0: i64 = @intFromFloat(@round(p0x * 256.0));
        const Y0: i64 = @intFromFloat(@round(p0y * 256.0));
        const X1: i64 = @intFromFloat(@round(p1x * 256.0));
        const Y1: i64 = @intFromFloat(@round(p1y * 256.0));
        const X2: i64 = @intFromFloat(@round(p2x * 256.0));
        const Y2: i64 = @intFromFloat(@round(p2y * 256.0));

        const fp_area2 = (X1 - X0) * (Y2 - Y0) - (Y1 - Y0) * (X2 - X0);
        if (fp_area2 <= 0) continue;

        const dx0 = X2 - X1;
        const dy0 = Y2 - Y1;
        const dx1 = X0 - X2;
        const dy1 = Y0 - Y2;
        const dx2 = X1 - X0;
        const dy2 = Y1 - Y0;

        const bias0: i64 = if (dy0 < 0 or (dy0 == 0 and dx0 > 0)) 0 else -1;
        const bias1: i64 = if (dy1 < 0 or (dy1 == 0 and dx1 > 0)) 0 else -1;
        const bias2: i64 = if (dy2 < 0 or (dy2 == 0 and dx2 > 0)) 0 else -1;

        const step_x0: Vec4i64 = @splat(-dy0 * 256);
        const step_x1: Vec4i64 = @splat(-dy1 * 256);
        const step_x2: Vec4i64 = @splat(-dy2 * 256);

        const inv_area2 = 1.0 / area2;
        const bw0_dx = -(p2y - p1y) * inv_area2;
        const bw1_dx = -(p0y - p2y) * inv_area2;

        const c0_vec: Vec4f = v0.color;
        const c1_vec: Vec4f = v1.color;
        const c2_vec: Vec4f = v2.color;
        const flat_color = @reduce(.And, c0_vec == c1_vec) and @reduce(.And, c0_vec == c2_vec);

        const start_px: i64 = @as(i64, bx0) * 256 + 128;
        var py_fp: i64 = @as(i64, by0) * 256 + 128;
        var e0_row = dx0 * (py_fp - Y1) - dy0 * (start_px - X1) + bias0;
        var e1_row = dx1 * (py_fp - Y2) - dy1 * (start_px - X2) + bias1;
        var e2_row = dx2 * (py_fp - Y0) - dy2 * (start_px - X0) + bias2;

        const start_fx = @as(f32, @floatFromInt(bx0)) + 0.5;
        const prim_kind: n2d.PrimKind = @fromBackingInt(prim.kind);
        const sc_val = @max(prim.px_scale, 1e-4);
        const inv_sc_vec: Vec4f = @splat(1.0 / sc_val);
        const zero_f: Vec4f = @splat(0.0);
        const one_f: Vec4f = @splat(1.0);
        const half_f: Vec4f = @splat(0.5);
        const zero_i64: Vec4i64 = @splat(0);

        var iy = by0;
        while (iy < by1) : ({
            iy += 1;
            py_fp += 256;
            e0_row += dx0 * 256;
            e1_row += dx1 * 256;
            e2_row += dx2 * 256;
        }) {
            const fy = @as(f32, @floatFromInt(iy)) + 0.5;
            const root_y_vec: Vec4f = @splat(fy + f_oy);
            const row_px = @as(usize, @intCast(iy)) * rt_w_px;

            var w0_base = ((p2x - p1x) * (fy - p1y) - (p2y - p1y) * (start_fx - p1x)) * inv_area2;
            var w1_base = ((p0x - p2x) * (fy - p2y) - (p0y - p2y) * (start_fx - p2x)) * inv_area2;

            var e0_cur = e0_row;
            var e1_cur = e1_row;
            var e2_cur = e2_row;

            var ix = bx0;
            while (ix < bx1) : ({
                ix += 4;
                e0_cur += -dy0 * 1024;
                e1_cur += -dy1 * 1024;
                e2_cur += -dy2 * 1024;
                w0_base += bw0_dx * 4.0;
                w1_base += bw1_dx * 4.0;
            }) {
                const e0_v = @as(Vec4i64, @splat(e0_cur)) + step_x0 * kLaneOffsetsI64;
                const e1_v = @as(Vec4i64, @splat(e1_cur)) + step_x1 * kLaneOffsetsI64;
                const e2_v = @as(Vec4i64, @splat(e2_cur)) + step_x2 * kLaneOffsetsI64;
                const x_lanes = @as(Vec4i64, @splat(@as(i64, ix))) + kLaneOffsetsI64;
                const in_bounds = x_lanes < @as(Vec4i64, @splat(@as(i64, bx1)));
                const inside: Vec4b = in_bounds & (e0_v >= zero_i64) & (e1_v >= zero_i64) & (e2_v >= zero_i64);
                if (!@reduce(.Or, inside)) continue;

                const fx_vec = @as(Vec4f, @splat(@as(f32, @floatFromInt(ix)) + 0.5)) + kLaneOffsetsF;
                const root_x_vec = fx_vec + @as(Vec4f, @splat(f_ox));

                const clip_cov = if (prim.clip_idx >= 0)
                    evalClips4(root_x_vec, root_y_vec, prim.clip_idx, clips)
                else
                    one_f;
                if (!@reduce(.Or, clip_cov > zero_f)) continue;

                const w0_v = @as(Vec4f, @splat(w0_base)) + @as(Vec4f, @splat(bw0_dx)) * kLaneOffsetsF;
                const w1_v = @as(Vec4f, @splat(w1_base)) + @as(Vec4f, @splat(bw1_dx)) * kLaneOffsetsF;
                const w2_v = one_f - w0_v - w1_v;

                const uv_x = w0_v * @as(Vec4f, @splat(v0.uv[0])) +
                    w1_v * @as(Vec4f, @splat(v1.uv[0])) +
                    w2_v * @as(Vec4f, @splat(v2.uv[0]));
                const uv_y = w0_v * @as(Vec4f, @splat(v0.uv[1])) +
                    w1_v * @as(Vec4f, @splat(v1.uv[1])) +
                    w2_v * @as(Vec4f, @splat(v2.uv[1]));

                switch (prim_kind) {
                    .solid_tri => {
                        if (prim.flags == 1) {
                            const pcol: Vec4f = prim.color0;
                            inline for (0..4) |lane| {
                                if (inside[lane] and clip_cov[lane] > 0.0) {
                                    const vc_a = if (flat_color)
                                        c0_vec[3]
                                    else
                                        c0_vec[3] * w0_v[lane] + c1_vec[3] * w1_v[lane] + c2_vec[3] * w2_v[lane];
                                    const cov = std.math.clamp(vc_a, 0.0, 1.0) * clip_cov[lane];
                                    if (cov > 0.0) {
                                        blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, pcol * @as(Vec4f, @splat(cov)), cov, blend_kind);
                                    }
                                }
                            }
                        } else if (flat_color) {
                            inline for (0..4) |lane| {
                                if (inside[lane] and clip_cov[lane] > 0.0) {
                                    const cov = clip_cov[lane];
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, c0_vec * @as(Vec4f, @splat(cov)), cov, blend_kind);
                                }
                            }
                        } else {
                            inline for (0..4) |lane| {
                                if (inside[lane] and clip_cov[lane] > 0.0) {
                                    const cov = clip_cov[lane];
                                    const vc = c0_vec * @as(Vec4f, @splat(w0_v[lane])) +
                                        c1_vec * @as(Vec4f, @splat(w1_v[lane])) +
                                        c2_vec * @as(Vec4f, @splat(w2_v[lane]));
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, vc * @as(Vec4f, @splat(cov)), cov, blend_kind);
                                }
                            }
                        }
                    },
                    .rrect_fill => {
                        const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                        const cov = @min(one_f, @max(zero_f, half_f - d * inv_sc_vec)) * clip_cov;
                        const pcol: Vec4f = prim.color0;
                        inline for (0..4) |lane| {
                            if (inside[lane] and cov[lane] > 0.0) {
                                blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, pcol * @as(Vec4f, @splat(cov[lane])), cov[lane], blend_kind);
                            }
                        }
                    },
                    .rrect_stroke => {
                        const hw: Vec4f = @splat(@max(prim.p0[0] * 0.5, 0.0));
                        const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                        const cov = @min(one_f, @max(zero_f, half_f - (@abs(d) - hw) * inv_sc_vec)) * clip_cov;
                        const pcol: Vec4f = prim.color0;
                        inline for (0..4) |lane| {
                            if (inside[lane] and cov[lane] > 0.0) {
                                blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, pcol * @as(Vec4f, @splat(cov[lane])), cov[lane], blend_kind);
                            }
                        }
                    },
                    .linear_grad => {
                        const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                        const cov = @min(one_f, @max(zero_f, half_f - d * inv_sc_vec)) * clip_cov;
                        if (!@reduce(.Or, cov > zero_f)) continue;
                        const abx = prim.p0[2] - prim.p0[0];
                        const aby = prim.p0[3] - prim.p0[1];
                        const inv_denom: Vec4f = @splat(1.0 / @max(abx * abx + aby * aby, 1e-6));
                        const t_v = @min(one_f, @max(zero_f, ((uv_x - @as(Vec4f, @splat(prim.p0[0]))) * @as(Vec4f, @splat(abx)) +
                            (uv_y - @as(Vec4f, @splat(prim.p0[1]))) * @as(Vec4f, @splat(aby))) * inv_denom));
                        const u_v = (t_v * @as(Vec4f, @splat(255.0)) + half_f) * @as(Vec4f, @splat(1.0 / 256.0));
                        inline for (0..4) |lane| {
                            if (inside[lane] and cov[lane] > 0.0) {
                                const gcol = sampleTexRgba(tex, u_v[lane], prim.p1[1], false);
                                blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, gcol * @as(Vec4f, @splat(prim.p1[0] * cov[lane])), cov[lane], blend_kind);
                            }
                        }
                    },
                    .radial_grad => {
                        const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                        const cov = @min(one_f, @max(zero_f, half_f - d * inv_sc_vec)) * clip_cov;
                        if (!@reduce(.Or, cov > zero_f)) continue;
                        if (prim.aux_rect[3] < 0.5) {
                            const inv_rx: Vec4f = @splat(1.0 / @max(prim.p0[2], 1e-6));
                            const raw_ry = if (prim.p0[3] > 0.0) prim.p0[3] else prim.p0[2];
                            const inv_ry: Vec4f = @splat(1.0 / @max(raw_ry, 1e-6));
                            const dx = (uv_x - @as(Vec4f, @splat(prim.p0[0]))) * inv_rx;
                            const dy = (uv_y - @as(Vec4f, @splat(prim.p0[1]))) * inv_ry;
                            const t_v = @min(one_f, @max(zero_f, @sqrt(dx * dx + dy * dy)));
                            const u_v = (t_v * @as(Vec4f, @splat(255.0)) + half_f) * @as(Vec4f, @splat(1.0 / 256.0));
                            inline for (0..4) |lane| {
                                if (inside[lane] and cov[lane] > 0.0) {
                                    const gcol = sampleTexRgba(tex, u_v[lane], prim.p1[1], false);
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, gcol * @as(Vec4f, @splat(prim.p1[0] * cov[lane])), cov[lane], blend_kind);
                                }
                            }
                        } else {
                            @setEvalBranchQuota(10000);
                            const c0x = prim.aux_rect[0];
                            const c0y = prim.aux_rect[1];
                            const r0 = prim.aux_rect[2];
                            const cdx = prim.p0[0] - c0x;
                            const cdy = prim.p0[1] - c0y;
                            const dr = prim.p0[2] - r0;
                            const a = (cdx * cdx + cdy * cdy) - dr * dr;
                            inline for (0..4) |lane| {
                                if (inside[lane] and cov[lane] > 0.0) {
                                    const pdx = uv_x[lane] - c0x;
                                    const pdy = uv_y[lane] - c0y;
                                    const b = pdx * cdx + pdy * cdy + r0 * dr;
                                    const cc = (pdx * pdx + pdy * pdy) - r0 * r0;
                                    var t_val: f32 = 0.0;
                                    var valid = false;
                                    if (@abs(a) < 1e-6) {
                                        if (@abs(b) > 1e-6) {
                                            const tc = cc / (2.0 * b);
                                            if (r0 + tc * dr >= 0.0) {
                                                t_val = std.math.clamp(tc, 0.0, 1.0);
                                                valid = true;
                                            }
                                        }
                                    } else {
                                        const disc = b * b - a * cc;
                                        if (disc >= 0.0) {
                                            const s = @sqrt(disc);
                                            const t1 = (b + s) / a;
                                            const t2 = (b - s) / a;
                                            const tmax = @max(t1, t2);
                                            const tmin = @min(t1, t2);
                                            if (r0 + tmax * dr >= 0.0) {
                                                t_val = std.math.clamp(tmax, 0.0, 1.0);
                                                valid = true;
                                            } else if (r0 + tmin * dr >= 0.0) {
                                                t_val = std.math.clamp(tmin, 0.0, 1.0);
                                                valid = true;
                                            }
                                        }
                                    }
                                    if (valid) {
                                        const u_coord = (t_val * 255.0 + 0.5) * (1.0 / 256.0);
                                        const gcol = sampleTexRgba(tex, u_coord, prim.p1[1], false);
                                        blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, gcol * @as(Vec4f, @splat(prim.p1[0] * cov[lane])), cov[lane], blend_kind);
                                    }
                                }
                            }
                        }
                    },
                    .box_shadow => {
                        const pcol: Vec4f = prim.color0;
                        inline for (0..4) |lane| {
                            if (inside[lane] and clip_cov[lane] > 0.0) {
                                const cov = boxShadowCovScalar(uv_x[lane], uv_y[lane], prim) * clip_cov[lane];
                                if (cov > 0.0) {
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, pcol * @as(Vec4f, @splat(cov)), cov, blend_kind);
                                }
                            }
                        }
                    },
                    .line_capsule => {
                        const bax = prim.p0[2] - prim.p0[0];
                        const bay = prim.p0[3] - prim.p0[1];
                        const denom = bax * bax + bay * bay;
                        const pax = uv_x - @as(Vec4f, @splat(prim.p0[0]));
                        const pay = uv_y - @as(Vec4f, @splat(prim.p0[1]));
                        const h_v = if (denom > 1e-6)
                            @min(one_f, @max(zero_f, (pax * @as(Vec4f, @splat(bax)) + pay * @as(Vec4f, @splat(bay))) * @as(Vec4f, @splat(1.0 / denom))))
                        else
                            zero_f;
                        const rx = pax - @as(Vec4f, @splat(bax)) * h_v;
                        const ry = pay - @as(Vec4f, @splat(bay)) * h_v;
                        const dist = @sqrt(rx * rx + ry * ry) - @as(Vec4f, @splat(prim.p1[0]));
                        const cov = @min(one_f, @max(zero_f, half_f - dist * inv_sc_vec)) * clip_cov;
                        const pcol: Vec4f = prim.color0;
                        inline for (0..4) |lane| {
                            if (inside[lane] and cov[lane] > 0.0) {
                                blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, pcol * @as(Vec4f, @splat(cov[lane])), cov[lane], blend_kind);
                            }
                        }
                    },
                    .tex_rgba => {
                        const base_mode = prim.flags & 3;
                        const decode_srgb = (prim.flags & 128) != 0 and linear_mode > 0;
                        const ef_headroom: f32 = if (is_f16) headroom else 1.0;
                        if (base_mode == 2) {
                            const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                            const cov = @min(one_f, @max(zero_f, half_f - d * inv_sc_vec)) * clip_cov;
                            if (!@reduce(.Or, cov > zero_f)) continue;
                            const htx = prim.p0[2] * 0.5;
                            const hty = prim.p0[3] * 0.5;
                            inline for (0..4) |lane| {
                                if (inside[lane] and cov[lane] > 0.0) {
                                    const nu = std.math.clamp((root_x_vec[lane] - prim.p0[0]) * prim.p0[2], htx, 1.0 - htx) * tex_uv_scale[0];
                                    const nv = std.math.clamp((root_y_vec[lane] - prim.p0[1]) * prim.p0[3], hty, 1.0 - hty) * tex_uv_scale[1];
                                    const c = sampleTexRgba(tex, nu, nv, nearest);
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, c * @as(Vec4f, @splat(prim.color0[3] * cov[lane])), cov[lane], blend_kind);
                                }
                            }
                        } else if (base_mode == 1) {
                            inline for (0..4) |lane| {
                                if (inside[lane] and clip_cov[lane] > 0.0) {
                                    const cov = clip_cov[lane];
                                    var c = sampleTexRgba(tex, uv_x[lane] * tex_uv_scale[0], uv_y[lane] * tex_uv_scale[1], nearest);
                                    c = applyColorFilterSw(c, prim, ef_headroom);
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, c * @as(Vec4f, @splat(prim.color0[3] * cov)), cov, blend_kind);
                                }
                            }
                        } else {
                            const is_pma = (prim.flags & 64) != 0;
                            const use_vcol = (prim.flags & 16) != 0;
                            const use_dark = (prim.flags & 32) != 0;
                            inline for (0..4) |lane| {
                                if (inside[lane] and clip_cov[lane] > 0.0) {
                                    const cov = clip_cov[lane];
                                    const raw = sampleTexRgba(tex, uv_x[lane] * tex_uv_scale[0], uv_y[lane] * tex_uv_scale[1], nearest);
                                    var c: Vec4f = undefined;
                                    if (is_pma) {
                                        c = raw;
                                        if (decode_srgb) {
                                            const a = std.math.clamp(c[3], 0.0, 1.0);
                                            if (a > 1e-5) {
                                                const inv_a = 1.0 / a;
                                                const u = decodeSrgbToBackingSw(.{
                                                    std.math.clamp(c[0] * inv_a, 0.0, 1.0),
                                                    std.math.clamp(c[1] * inv_a, 0.0, 1.0),
                                                    std.math.clamp(c[2] * inv_a, 0.0, 1.0),
                                                }, linear_mode);
                                                c = .{ @max(0.0, u[0]) * a, @max(0.0, u[1]) * a, @max(0.0, u[2]) * a, a };
                                            } else {
                                                c = .{ 0.0, 0.0, 0.0, a };
                                            }
                                        }
                                    } else {
                                        const rgb = if (decode_srgb)
                                            decodeSrgbToBackingSw(.{ raw[0], raw[1], raw[2] }, linear_mode)
                                        else
                                            [3]f32{ raw[0], raw[1], raw[2] };
                                        c = .{
                                            @max(0.0, rgb[0]) * raw[3],
                                            @max(0.0, rgb[1]) * raw[3],
                                            @max(0.0, rgb[2]) * raw[3],
                                            raw[3],
                                        };
                                    }
                                    if (use_vcol) {
                                        const vc = if (flat_color)
                                            c0_vec
                                        else
                                            c0_vec * @as(Vec4f, @splat(w0_v[lane])) +
                                                c1_vec * @as(Vec4f, @splat(w1_v[lane])) +
                                                c2_vec * @as(Vec4f, @splat(w2_v[lane]));
                                        if (use_dark) {
                                            c = .{
                                                c[0] * vc[0] + @max(c[3] - c[0], 0.0) * prim.color0[0] * vc[3],
                                                c[1] * vc[1] + @max(c[3] - c[1], 0.0) * prim.color0[1] * vc[3],
                                                c[2] * vc[2] + @max(c[3] - c[2], 0.0) * prim.color0[2] * vc[3],
                                                c[3] * vc[3],
                                            };
                                        } else {
                                            c = c * vc;
                                        }
                                    }
                                    c = applyColorFilterSw(c, prim, ef_headroom);
                                    blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, c * @as(Vec4f, @splat(prim.color0[3] * cov)), cov, blend_kind);
                                }
                            }
                        }
                    },
                    .glyph_mask => {
                        const decode_srgb = (prim.flags & 128) != 0 and linear_mode > 0;
                        const ef_headroom: f32 = if (is_f16) headroom else 1.0;
                        const is_color = (prim.flags & 1) != 0;
                        inline for (0..4) |lane| {
                            if (inside[lane] and clip_cov[lane] > 0.0) {
                                const vc = if (flat_color)
                                    c0_vec
                                else
                                    c0_vec * @as(Vec4f, @splat(w0_v[lane])) +
                                        c1_vec * @as(Vec4f, @splat(w1_v[lane])) +
                                        c2_vec * @as(Vec4f, @splat(w2_v[lane]));
                                if (is_color) {
                                    var s = sampleTexRgba(tex, uv_x[lane], uv_y[lane], nearest);
                                    const cov = s[3] * clip_cov[lane];
                                    if (cov > 0.0) {
                                        if (decode_srgb and s[3] > 1e-5) {
                                            const inv_sa = 1.0 / s[3];
                                            const lin = decodeSrgbToBackingSw(.{ s[0] * inv_sa, s[1] * inv_sa, s[2] * inv_sa }, linear_mode);
                                            s = Vec4f{ @max(0.0, lin[0]) * s[3], @max(0.0, lin[1]) * s[3], @max(0.0, lin[2]) * s[3], s[3] };
                                        }
                                        const out_c = applyColorFilterSw(s, prim, ef_headroom) * @as(Vec4f, @splat(vc[3] * clip_cov[lane]));
                                        blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, out_c, cov, blend_kind);
                                    }
                                } else {
                                    const alpha: f32 = if (tex.is_r8)
                                        samplePlaneR8(tex.ptr.?, tex.w, tex.h, tex.stride, uv_x[lane], uv_y[lane], nearest)
                                    else
                                        sampleTexRgba(tex, uv_x[lane], uv_y[lane], nearest)[3];
                                    const cov = alpha * clip_cov[lane];
                                    if (cov > 0.0) {
                                        const out_c = vc * @as(Vec4f, @splat(cov));
                                        blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, out_c, cov, blend_kind);
                                    }
                                }
                            }
                        }
                    },
                    .sweep_grad => {
                        const d = rrectSdf4(uv_x, uv_y, prim.rect, prim.radii);
                        const cov = @min(one_f, @max(zero_f, half_f - d * inv_sc_vec)) * clip_cov;
                        if (!@reduce(.Or, cov > zero_f)) continue;
                        inline for (0..4) |lane| {
                            if (inside[lane] and cov[lane] > 0.0) {
                                const rx = uv_x[lane] - prim.p0[0];
                                const ry = uv_y[lane] - prim.p0[1];
                                var turn: f32 = if (@abs(rx) + @abs(ry) > 1e-6)
                                    std.math.atan2(ry, rx) * 0.159154943
                                else
                                    0.0;
                                if (turn < 0.0) turn += 1.0;
                                const t = std.math.clamp((turn - prim.p0[2]) * prim.p0[3], 0.0, 1.0);
                                const u_coord = (t * 255.0 + 0.5) * (1.0 / 256.0);
                                const gcol = sampleTexRgba(tex, u_coord, prim.p1[1], false);
                                blendPixel(rt.buf.ptr, row_px + @as(usize, @intCast(ix + @as(i32, @intCast(lane)))), is_f16, headroom, gcol * @as(Vec4f, @splat(prim.p1[0] * cov[lane])), cov[lane], blend_kind);
                            }
                        }
                    },
                }
            }
        }
    }
}

// ---- External Video Underlay + Persistent 1x UI Backing Compositor ----------

const PreparedSwQuad = struct {
    frame: ext.ExternalFrame,
    cpu: ext.CpuPlanes,
    dst_rect: [4]f32,
    clip_rect: [4]f32,
    radii: [4]f32,
    box: [4]i32, // [x0, y0, x1, y1]
    rotation: geom.Rotation,
    mirror_x: bool,
    nearest: bool,
    alpha_layout: geom.ExternalAlphaLayout = .none,
    rgb_rect: geom.Rect = .{ .x = 0, .y = 0, .w = 1, .h = 1 },
    alpha_rect: geom.Rect = .{ .x = 0, .y = 0, .w = 1, .h = 1 },
    blend_mode: geom.BlendMode = .source_over,
    is_overlay: bool = false,
};

inline fn blendOverlayPremul(dst: Vec4f, src: Vec4f, mode: geom.BlendMode, headroom: f32) Vec4f {
    const out = switch (mode) {
        .plus => dst + src,
        .screen => blk: {
            const sa = std.math.clamp(src[3], 0.0, 1.0);
            const inv_sa: Vec4f = @splat(1.0 - sa);
            const inv_sc = Vec4f{ 1.0 - @min(src[0], 1.0), 1.0 - @min(src[1], 1.0), 1.0 - @min(src[2], 1.0), 1.0 - sa };
            break :blk Vec4f{
                src[0] + dst[0] * inv_sc[0],
                src[1] + dst[1] * inv_sc[1],
                src[2] + dst[2] * inv_sc[2],
                sa + dst[3] * inv_sa[3],
            };
        },
        else => return blendVec4Premul(dst, src, headroom),
    };
    const hi: Vec4f = @splat(headroom);
    const lo: Vec4f = @splat(0.0);
    var res = @min(hi, @max(lo, out));
    res[3] = std.math.clamp(out[3], 0.0, 1.0);
    return res;
}

inline fn writeTargetPixel(
    dst_row_ptr: [*]u8,
    px_x: usize,
    work_pm: Vec4f,
    backing_is_linear: bool,
    pipeline: geom.ColorPipeline,
    out_fmt: scheduler.CpuRgbaFormat,
) void {
    const a = std.math.clamp(work_pm[3], 0.0, 1.0);
    const white = pipeline.effectiveSdrWhiteNits();
    const headroom = pipeline.effectiveHeadroom();

    var pm_out = work_pm;
    var straight_rgb = [3]f32{ 0, 0, 0 };
    if (a > 1e-5) {
        const inv_a = 1.0 / a;
        var s_rgb = [3]f32{
            @max(0.0, work_pm[0] * inv_a),
            @max(0.0, work_pm[1] * inv_a),
            @max(0.0, work_pm[2] * inv_a),
        };
        if (backing_is_linear and pipeline.transfer != .linear) {
            s_rgb = geom.encodeLinearToTransfer(s_rgb, pipeline.transfer, white);
            pm_out = Vec4f{ s_rgb[0] * a, s_rgb[1] * a, s_rgb[2] * a, a };
        } else {
            pm_out[3] = a;
        }
        straight_rgb = s_rgb;
    } else {
        pm_out = @splat(0.0);
    }

    switch (out_fmt) {
        .rgba8_premul => storeRgbaNorm(dst_row_ptr, px_x * 4, pm_out),
        .rgba8_straight => storeRgbaNorm(dst_row_ptr, px_x * 4, Vec4f{ straight_rgb[0], straight_rgb[1], straight_rgb[2], a }),
        .rgb10a2_unorm => {
            const packed_px = color_conv.packRgb10a2(pm_out[0], pm_out[1], pm_out[2], a);
            std.mem.writeInt(u32, dst_row_ptr[px_x * 4 ..][0..4], packed_px, .little);
        },
        .rgba16f_premul => storeRgba16f(dst_row_ptr, px_x * 8, pm_out, headroom),
    }
}

fn compositeSoftwarePresent(
    reg_opt: ?*ext.ExternalTextureRegistry,
    window_id: u32,
    present_seq: u64,
    slots: []const compositor.PlannedExternalSlot,
    paint_scale: f32,
    pipeline: geom.ColorPipeline,
    backing: *const SwWindowBacking,
    target: scheduler.PresentTarget,
    full_w: i32,
    full_h: i32,
    backing_only: bool,
) bool {
    if (full_w <= 0 or full_h <= 0) return false;
    if (!backing.isValidFor(full_w, full_h)) return false;

    const out = switch (target) {
        .cpu_rgba => |c| c,
        else => return false,
    };

    const uw: usize = @intCast(full_w);
    const uh: usize = @intCast(full_h);
    const out_bpp: usize = out.format.bytesPerPixel();
    const row_bytes = std.math.mul(usize, uw, out_bpp) catch return false;
    const dst_stride: usize = if (out.stride_bytes == 0) row_bytes else @intCast(out.stride_bytes);
    if (dst_stride < row_bytes) return false;
    const last_row_off = std.math.mul(usize, dst_stride, uh - 1) catch return false;
    const min_buf_len = std.math.add(usize, last_row_off, row_bytes) catch return false;
    if (out.pixels.len < min_buf_len) return false;

    const scale = if (std.math.isFinite(paint_scale) and paint_scale > 0) paint_scale else 1.0;
    var quads: [compositor.MAX_PRESENT_UNDERLAY_SLOTS + compositor.MAX_PRESENT_OVERLAY_SLOTS]PreparedSwQuad = undefined;
    var quad_n: usize = 0;
    var vx0: i32 = full_w;
    var vy0: i32 = full_h;
    var vx1: i32 = 0;
    var vy1: i32 = 0;

    if (!backing_only and reg_opt != null) {
        for (slots) |slot| {
            const is_overlay = slot.mode == .present_overlay;
            if (!is_overlay and !slot.hasUnderlayQuads()) continue;
            if (quad_n >= quads.len) break;
            const acq = reg_opt.?.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
            const frame = acq.frame;
            if (frame.width == 0 or frame.height == 0) continue;
            const cpu = switch (frame.buffer) {
                .cpu => |c| c,
                else => continue,
            };
            if (cpu.planes[0].len == 0) continue;

            const valid_planes = switch (cpu.format) {
                .nv12 => blk: {
                    if (cpu.planes[1].len == 0) break :blk false;
                    const s0: usize = if (cpu.strides[0] >= frame.width) cpu.strides[0] else frame.width;
                    const uv_w: usize = (frame.width + 1) / 2;
                    const uv_h: usize = (frame.height + 1) / 2;
                    const s1: usize = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
                    break :blk cpu.planes[0].len >= s0 * (frame.height - 1) + frame.width and
                        cpu.planes[1].len >= s1 * (uv_h - 1) + uv_w * 2;
                },
                .p010 => blk: {
                    if (cpu.planes[1].len == 0) break :blk false;
                    const min_s0 = @as(usize, frame.width) * 2;
                    const uv_w: usize = (frame.width + 1) / 2;
                    const uv_h: usize = (frame.height + 1) / 2;
                    const min_s1 = uv_w * 4;
                    const s0: usize = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
                    const s1: usize = if (cpu.strides[1] >= min_s1) cpu.strides[1] else min_s1;
                    break :blk cpu.planes[0].len >= s0 * (frame.height - 1) + min_s0 and
                        cpu.planes[1].len >= s1 * (uv_h - 1) + min_s1;
                },
                .rgba8, .bgra8 => blk: {
                    const s0: usize = if (cpu.strides[0] >= frame.width * 4) cpu.strides[0] else frame.width * 4;
                    break :blk cpu.planes[0].len >= s0 * (frame.height - 1) + frame.width * 4;
                },
                .rgba16f => blk: {
                    const min_s0 = @as(usize, frame.width) * 8;
                    const s0: usize = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
                    break :blk cpu.planes[0].len >= s0 * (frame.height - 1) + min_s0;
                },
            };
            if (!valid_planes) continue;

            const dr = [4]f32{
                slot.world_rect.x * scale,
                slot.world_rect.y * scale,
                slot.world_rect.w * scale,
                slot.world_rect.h * scale,
            };
            if (dr[2] <= 1e-4 or dr[3] <= 1e-4) continue;

            const single_overlay = [_]geom.RRect{slot.clip_rrect};
            const clip_slice = if (is_overlay) single_overlay[0..] else slot.underlayClips();
            const resolved: geom.ExternalAlphaLayout.ResolvedRects = if (is_overlay)
                slot.cmd.alpha_layout.resolveRects(slot.cmd.rgb_rect_norm, slot.cmd.alpha_rect_norm)
            else
                .{ .rgb = .{ .x = 0, .y = 0, .w = 1, .h = 1 }, .alpha = .{ .x = 0, .y = 0, .w = 1, .h = 1 } };

            for (clip_slice) |clip_rr| {
                if (quad_n >= quads.len) break;
                const cr = [4]f32{
                    clip_rr.rect.x * scale,
                    clip_rr.rect.y * scale,
                    clip_rr.rect.w * scale,
                    clip_rr.rect.h * scale,
                };
                if (cr[2] <= 1e-4 or cr[3] <= 1e-4) continue;

                const bx0 = @max(0, @max(@as(i32, @intFromFloat(@floor(dr[0]))), @as(i32, @intFromFloat(@floor(cr[0] - 1.0)))));
                const by0 = @max(0, @max(@as(i32, @intFromFloat(@floor(dr[1]))), @as(i32, @intFromFloat(@floor(cr[1] - 1.0)))));
                const bx1 = @min(full_w, @min(@as(i32, @intFromFloat(@ceil(dr[0] + dr[2]))), @as(i32, @intFromFloat(@ceil(cr[0] + cr[2] + 1.0)))));
                const by1 = @min(full_h, @min(@as(i32, @intFromFloat(@ceil(dr[1] + dr[3]))), @as(i32, @intFromFloat(@ceil(cr[1] + cr[3] + 1.0)))));
                if (bx1 <= bx0 or by1 <= by0) continue;

                vx0 = @min(vx0, bx0);
                vy0 = @min(vy0, by0);
                vx1 = @max(vx1, bx1);
                vy1 = @max(vy1, by1);

                quads[quad_n] = .{
                    .frame = frame,
                    .cpu = cpu,
                    .dst_rect = dr,
                    .clip_rect = cr,
                    .radii = .{
                        clip_rr.radii.top_left * scale,
                        clip_rr.radii.top_right * scale,
                        clip_rr.radii.bottom_right * scale,
                        clip_rr.radii.bottom_left * scale,
                    },
                    .box = .{ bx0, by0, bx1, by1 },
                    .rotation = slot.cmd.rotation,
                    .mirror_x = slot.cmd.mirror_x,
                    .nearest = slot.cmd.sampling == .nearest,
                    .alpha_layout = if (is_overlay) slot.cmd.alpha_layout else .none,
                    .rgb_rect = resolved.rgb,
                    .alpha_rect = resolved.alpha,
                    .blend_mode = if (is_overlay) slot.cmd.blend_mode else .source_over,
                    .is_overlay = is_overlay,
                };
                quad_n += 1;
            }
        }
    }

    const back_is_f16 = backing.backing.is_f16;
    const back_bpp = backing.backing.bpp();
    const back_stride = uw * back_bpp;
    const headroom = pipeline.effectiveHeadroom();
    const work_headroom: f32 = if (back_is_f16) headroom else 1.0;

    if (!back_is_f16 and out.format == .rgba8_premul) {
        var y: usize = 0;
        while (y < uh) : (y += 1) {
            @memcpy(out.pixels[y * dst_stride ..][0..row_bytes], backing.backing.buf[y * back_stride ..][0..row_bytes]);
        }
    } else if (!back_is_f16 and out.format == .rgba8_straight) {
        var y: usize = 0;
        while (y < uh) : (y += 1) {
            unpremulRowSimd(out.pixels[y * dst_stride ..][0..row_bytes], backing.backing.buf[y * back_stride ..][0..row_bytes], uw);
        }
    } else if (back_is_f16 and pipeline.transfer == .linear and out.format == .rgba16f_premul) {
        var y: usize = 0;
        while (y < uh) : (y += 1) {
            @memcpy(out.pixels[y * dst_stride ..][0..row_bytes], backing.backing.buf[y * back_stride ..][0..row_bytes]);
        }
    } else {
        var y: usize = 0;
        while (y < uh) : (y += 1) {
            const b_row_ptr = backing.backing.buf.ptr + y * back_stride;
            const d_row_ptr = out.pixels.ptr + y * dst_stride;
            var x: usize = 0;
            while (x < uw) : (x += 1) {
                const ui = loadPixel(b_row_ptr, x, back_is_f16);
                writeTargetPixel(d_row_ptr, x, ui, back_is_f16, pipeline, out.format);
            }
        }
    }

    if (quad_n == 0 or vx1 <= vx0 or vy1 <= vy0) return true;

    var iy = vy0;
    while (iy < vy1) : (iy += 1) {
        const fy = @as(f32, @floatFromInt(iy)) + 0.5;
        const d_row_ptr = out.pixels.ptr + @as(usize, @intCast(iy)) * dst_stride;
        const b_row_ptr = backing.backing.buf.ptr + @as(usize, @intCast(iy)) * back_stride;

        var ix = vx0;
        while (ix < vx1) : (ix += 1) {
            const fx = @as(f32, @floatFromInt(ix)) + 0.5;
            var acc: Vec4f = @splat(0.0);

            inline for (0..2) |pass| {
                if (pass == 1) {
                    const ui = loadPixel(b_row_ptr, @intCast(ix), back_is_f16);
                    acc = blendVec4Premul(acc, ui, work_headroom);
                }
                for (quads[0..quad_n]) |*q| {
                    if ((pass == 0 and q.is_overlay) or (pass == 1 and !q.is_overlay)) continue;
                    if (ix < q.box[0] or ix >= q.box[2] or iy < q.box[1] or iy >= q.box[3]) continue;
                    const cov = std.math.clamp(0.5 - rrectSdfScalar(fx, fy, q.clip_rect, q.radii), 0.0, 1.0);
                    if (cov <= 0.0) continue;

                    var tu = (fx - q.dst_rect[0]) / q.dst_rect[2];
                    const tv = (fy - q.dst_rect[1]) / q.dst_rect[3];
                    if (tu < 0.0 or tu > 1.0 or tv < 0.0 or tv > 1.0) continue;
                    if (q.mirror_x) tu = 1.0 - tu;

                    const uv: [2]f32 = switch (q.rotation) {
                        .r0 => .{ tu, tv },
                        .r90 => .{ tv, 1.0 - tu },
                        .r180 => .{ 1.0 - tu, 1.0 - tv },
                        .r270 => .{ 1.0 - tv, tu },
                    };

                    const pm_vid = sampleExternalQuadPremul(q, uv[0], uv[1], cov, pipeline, !back_is_f16);
                    acc = if (pass == 1)
                        blendOverlayPremul(acc, pm_vid, q.blend_mode, work_headroom)
                    else
                        blendVec4Premul(acc, pm_vid, work_headroom);
                }
            }

            writeTargetPixel(d_row_ptr, @intCast(ix), acc, back_is_f16, pipeline, out.format);
        }
    }
    return true;
}

inline fn sampleExternalQuadPremul(
    q: *const PreparedSwQuad,
    u: f32,
    v: f32,
    cov: f32,
    pipeline: geom.ColorPipeline,
    encode_output: bool,
) Vec4f {
    const w = q.frame.width;
    const h = q.frame.height;
    const cs = q.frame.color_space;
    const is_split = q.alpha_layout.isSplit();
    const uv_rgb = if (is_split) color_conv.clampSplitUv(u, v, q.rgb_rect, w, h, 0.5) else [2]f32{ u, v };
    const uv_chroma = if (is_split) color_conv.clampSplitUv(u, v, q.rgb_rect, w, h, 1.0) else uv_rgb;
    const uv_a = if (is_split) color_conv.clampSplitUv(u, v, q.alpha_rect, w, h, 0.5) else uv_rgb;
    var raw_rgb: [3]f32 = .{ 0, 0, 0 };
    var raw_a: f32 = 1.0;

    switch (q.cpu.format) {
        .rgba8 => {
            const s0: u32 = if (q.cpu.strides[0] >= w * 4) q.cpu.strides[0] else w * 4;
            const tv = TexView{ .ptr = q.cpu.planes[0].ptr, .w = w, .h = h, .stride = s0 };
            const c = sampleTexRgba(tv, uv_rgb[0], uv_rgb[1], q.nearest);
            raw_rgb = .{ c[0], c[1], c[2] };
            raw_a = if (is_split) sampleTexRgba(tv, uv_a[0], uv_a[1], q.nearest)[0] else c[3];
        },
        .bgra8 => {
            const s0: u32 = if (q.cpu.strides[0] >= w * 4) q.cpu.strides[0] else w * 4;
            const tv = TexView{ .ptr = q.cpu.planes[0].ptr, .w = w, .h = h, .stride = s0 };
            const c = sampleTexRgba(tv, uv_rgb[0], uv_rgb[1], q.nearest);
            raw_rgb = .{ c[2], c[1], c[0] };
            raw_a = if (is_split) sampleTexRgba(tv, uv_a[0], uv_a[1], q.nearest)[2] else c[3];
        },
        .rgba16f => {
            const min_s0 = w * 8;
            const s0: u32 = if (q.cpu.strides[0] >= min_s0) q.cpu.strides[0] else min_s0;
            const tv = TexView{ .ptr = q.cpu.planes[0].ptr, .w = w, .h = h, .stride = s0, .is_f16 = true };
            const c = sampleTexRgba(tv, uv_rgb[0], uv_rgb[1], q.nearest);
            raw_rgb = .{ c[0], c[1], c[2] };
            raw_a = std.math.clamp(if (is_split) sampleTexRgba(tv, uv_a[0], uv_a[1], q.nearest)[0] else c[3], 0.0, 1.0);
        },
        .nv12 => {
            const s0: u32 = if (q.cpu.strides[0] >= w) q.cpu.strides[0] else w;
            const uv_w: u32 = (w + 1) / 2;
            const uv_h: u32 = (h + 1) / 2;
            const s1: u32 = if (q.cpu.strides[1] >= uv_w * 2) q.cpu.strides[1] else uv_w * 2;
            const y_raw = samplePlaneR8(q.cpu.planes[0].ptr, w, h, s0, uv_rgb[0], uv_rgb[1], q.nearest);
            const uv_raw = samplePlaneRg8(q.cpu.planes[1].ptr, uv_w, uv_h, s1, uv_chroma[0], uv_chroma[1], q.nearest);
            const full_range = cs.range == .full;

            const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            const cb: f32 = if (!full_range) (uv_raw[0] - (128.0 / 255.0)) * (255.0 / 224.0) else (uv_raw[0] - (128.0 / 255.0));
            const cr: f32 = if (!full_range) (uv_raw[1] - (128.0 / 255.0)) * (255.0 / 224.0) else (uv_raw[1] - (128.0 / 255.0));
            raw_rgb = color_conv.yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
            if (is_split) {
                const a_raw = samplePlaneR8(q.cpu.planes[0].ptr, w, h, s0, uv_a[0], uv_a[1], q.nearest);
                raw_a = std.math.clamp(if (!full_range) (a_raw - (16.0 / 255.0)) * (255.0 / 219.0) else a_raw, 0.0, 1.0);
            }
        },
        .p010 => {
            const min_s0 = w * 2;
            const s0: u32 = if (q.cpu.strides[0] >= min_s0) q.cpu.strides[0] else min_s0;
            const uv_w: u32 = (w + 1) / 2;
            const uv_h: u32 = (h + 1) / 2;
            const min_s1 = uv_w * 4;
            const s1: u32 = if (q.cpu.strides[1] >= min_s1) q.cpu.strides[1] else min_s1;
            const y10 = samplePlaneP010Y(q.cpu.planes[0].ptr, w, h, s0, uv_rgb[0], uv_rgb[1], q.nearest);
            const uv10 = samplePlaneP010Uv(q.cpu.planes[1].ptr, uv_w, uv_h, s1, uv_chroma[0], uv_chroma[1], q.nearest);
            const full_range = cs.range == .full;

            const y_val: f32 = if (!full_range) (y10 - 64.0) * (1.0 / 876.0) else (y10 * (1.0 / 1023.0));
            const cb: f32 = if (!full_range) (uv10[0] - 512.0) * (1.0 / 896.0) else ((uv10[0] - 512.0) * (1.0 / 1023.0));
            const cr: f32 = if (!full_range) (uv10[1] - 512.0) * (1.0 / 896.0) else ((uv10[1] - 512.0) * (1.0 / 1023.0));
            raw_rgb = color_conv.yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
            if (is_split) {
                const a10 = samplePlaneP010Y(q.cpu.planes[0].ptr, w, h, s0, uv_a[0], uv_a[1], q.nearest);
                raw_a = std.math.clamp(if (!full_range) (a10 - 64.0) * (1.0 / 876.0) else (a10 * (1.0 / 1023.0)), 0.0, 1.0);
            }
        },
    }

    if (q.alpha_layout == .premul_rgba) {
        const a_in = std.math.clamp(raw_a, 0.0, 1.0);
        const src_is_709 = cs.primaries == .bt709 or cs.primaries == .bt601;
        const dst_is_709 = pipeline.primaries == .bt709 or pipeline.primaries == .bt601;
        if (encode_output and src_is_709 and dst_is_709 and cs.transfer == .srgb and pipeline.transfer == .srgb and pipeline.max_headroom <= 1.001) {
            return .{ raw_rgb[0] * cov, raw_rgb[1] * cov, raw_rgb[2] * cov, a_in * cov };
        }
        const straight: [3]f32 = if (a_in > 1e-5) .{ raw_rgb[0] / a_in, raw_rgb[1] / a_in, raw_rgb[2] / a_in } else .{ 0, 0, 0 };
        const mapped = color_conv.mapColorToPipeline(straight, cs, pipeline, encode_output);
        const a = a_in * cov;
        return .{ mapped[0] * a, mapped[1] * a, mapped[2] * a, a };
    }

    const mapped = color_conv.mapColorToPipeline(raw_rgb, cs, pipeline, encode_output);
    const a = std.math.clamp(raw_a, 0.0, 1.0) * cov;
    return .{ mapped[0] * a, mapped[1] * a, mapped[2] * a, a };
}

// ---- Standalone Multi-Window Pure-Zig Software Presenter --------------------

pub const SwPresenter = struct {
    const Slot = struct {
        window_id: u32,
        backing: SwWindowBacking = .{},
        last_paint_scale: f32 = 0,
        last_phys_w: i32 = 0,
        last_phys_h: i32 = 0,
        last_color_pipeline: geom.ColorPipeline = .{},
    };

    const StagedCacheEntry = struct {
        plane0_addr: usize,
        plane1_addr: usize,
        frame_w: u32,
        frame_h: u32,
        color_space: geom.ColorSpace,
        pipeline: geom.ColorPipeline,
        sub: color_conv.SubRect,
        slice: n2d.StagedExternalSlice,
    };

    gpa: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    glyph_atlas: nfont.GlyphAtlas,
    grad_atlas: n2d.GradientAtlas,
    compiler: n2d.FrameCompiler,
    renderer: NativeSoftware2D = .{},
    slots: std.ArrayListUnmanaged(Slot) = .empty,
    staged_blobs: std.ArrayListUnmanaged([]u8) = .empty,
    staged_cache: std.ArrayListUnmanaged(StagedCacheEntry) = .empty,

    seed_frames: u64 = 0,
    partial_tile_frames: u64 = 0,
    video_only_frames: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) SwPresenter {
        return .{
            .gpa = gpa,
            .io = io,
            .glyph_atlas = nfont.GlyphAtlas.init(gpa),
            .grad_atlas = n2d.GradientAtlas.init(gpa),
            .compiler = n2d.FrameCompiler.init(gpa),
        };
    }

    pub fn deinit(self: *SwPresenter) void {
        self.mu.lockUncancelable(self.io);
        for (self.slots.items) |*s| s.backing.destroyAll(self.gpa);
        self.slots.deinit(self.gpa);
        self.slots = .empty;
        self.renderer.destroy(self.gpa);
        self.clearStagedLocked();
        self.staged_blobs.deinit(self.gpa);
        self.staged_cache.deinit(self.gpa);
        self.compiler.deinit();
        self.grad_atlas.deinit();
        self.glyph_atlas.deinit();
        self.mu.unlock(self.io);
    }

    pub fn destroyWindow(self: *SwPresenter, window_id: u32) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.slots.items, 0..) |*s, i| {
            if (s.window_id == window_id) {
                s.backing.destroyAll(self.gpa);
                _ = self.slots.swapRemove(i);
                return;
            }
        }
    }

    pub fn invalidateSurface(self: *SwPresenter, window_id: u32, ext_reg: ?*ext.ExternalTextureRegistry) void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.slots.items) |*s| {
                if (s.window_id == window_id) {
                    s.backing.destroyAll(self.gpa);
                    s.last_paint_scale = 0;
                    s.last_phys_w = 0;
                    s.last_phys_h = 0;
                    break;
                }
            }
        }
        if (ext_reg) |reg| reg.releaseWindowInFlight(window_id);
    }

    pub fn recoverDevice(self: *SwPresenter, ext_reg: ?*ext.ExternalTextureRegistry) void {
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.slots.items) |*s| {
                s.backing.destroyAll(self.gpa);
                s.last_paint_scale = 0;
                s.last_phys_w = 0;
                s.last_phys_h = 0;
            }
            self.clearStagedLocked();
            self.glyph_atlas.markAllDirty();
        }
        if (ext_reg) |reg| reg.resetAllInFlight(true);
    }

    fn clearStagedLocked(self: *SwPresenter) void {
        for (self.staged_blobs.items) |b| self.gpa.free(b);
        self.staged_blobs.clearRetainingCapacity();
        self.staged_cache.clearRetainingCapacity();
    }

    fn getOrCreateSlotLocked(self: *SwPresenter, window_id: u32) ?*Slot {
        for (self.slots.items) |*s| {
            if (s.window_id == window_id) return s;
        }
        self.slots.append(self.gpa, .{ .window_id = window_id }) catch return null;
        return &self.slots.items[self.slots.items.len - 1];
    }

    fn ensureTexHook(_: *anyopaque, _: canvas.Texture) ?*anyopaque {
        return null;
    }

    fn stageExtAlphaHook(
        raw: *anyopaque,
        frame: ext.ExternalFrame,
        cmd: canvas.ExternalTextureCommand,
        pipeline: geom.ColorPipeline,
    ) ?n2d.StagedExternalSlice {
        const self: *SwPresenter = @ptrCast(@alignCast(raw));
        if (frame.width == 0 or frame.height == 0 or cmd.alpha_layout == .none) return null;
        const cpu = switch (frame.buffer) {
            .cpu => |c| c,
            else => return null,
        };
        const rects = cmd.alpha_layout.resolveRects(cmd.rgb_rect_norm, cmd.alpha_rect_norm);
        const out_sz = color_conv.computeAlphaOutputSize(frame.width, frame.height, cmd.alpha_layout, rects.rgb);
        if (out_sz.w == 0 or out_sz.h == 0) return null;
        const want_f16 = pipeline.useLinearBacking();
        const bpp: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, out_sz.w, out_sz.h) catch return null;
        const byte_len = std.math.mul(usize, px, bpp) catch return null;
        const dst = self.gpa.alloc(u8, byte_len) catch return null;
        const ok = if (want_f16)
            color_conv.stageCpuPlanesWithAlphaToPremulRgba16f(cpu, frame.color_space, pipeline, frame.width, frame.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst)
        else
            color_conv.stageCpuPlanesWithAlphaToPremulRgba(cpu, frame.color_space, pipeline, frame.width, frame.height, cmd.alpha_layout, rects.rgb, rects.alpha, out_sz.w, out_sz.h, dst);
        if (!ok) {
            self.gpa.free(dst);
            return null;
        }
        self.staged_blobs.append(self.gpa, dst) catch {
            self.gpa.free(dst);
            return null;
        };
        return .{
            .bytes = dst,
            .width = out_sz.w,
            .height = out_sz.h,
            .format = if (want_f16) 1 else 0,
        };
    }

    fn stageExtHook(raw: *anyopaque, frame: ext.ExternalFrame) ?[]const u8 {
        const sub = color_conv.SubRect{ .x = 0, .y = 0, .w = frame.width, .h = frame.height };
        const staged = stageExtSubHook(raw, frame, sub, .{}) orelse return null;
        return staged.bytes;
    }

    fn stageExtSubHook(
        raw: *anyopaque,
        frame: ext.ExternalFrame,
        sub: color_conv.SubRect,
        pipeline: geom.ColorPipeline,
    ) ?n2d.StagedExternalSlice {
        const self: *SwPresenter = @ptrCast(@alignCast(raw));
        if (frame.width == 0 or frame.height == 0 or sub.w == 0 or sub.h == 0) return null;
        const want_f16 = pipeline.useLinearBacking();
        const fmt_code: u32 = if (want_f16) 1 else 0;

        const cpu = switch (frame.buffer) {
            .cpu => |c| c,
            else => return null,
        };
        if (cpu.planes[0].len == 0) return null;
        const p0_addr = @intFromPtr(cpu.planes[0].ptr);
        const p1_addr = if (cpu.planes[1].len > 0) @intFromPtr(cpu.planes[1].ptr) else 0;

        for (self.staged_cache.items) |entry| {
            if (entry.plane0_addr == p0_addr and
                entry.plane1_addr == p1_addr and
                entry.frame_w == frame.width and
                entry.frame_h == frame.height and
                std.meta.eql(entry.color_space, frame.color_space) and
                entry.pipeline.approxEq(pipeline) and
                entry.sub.x == sub.x and entry.sub.y == sub.y and
                entry.sub.w == sub.w and entry.sub.h == sub.h and
                entry.slice.format == fmt_code)
            {
                return entry.slice;
            }
        }

        const bpp: usize = if (want_f16) 8 else 4;
        const px = std.math.mul(usize, sub.w, sub.h) catch return null;
        const byte_len = std.math.mul(usize, px, bpp) catch return null;
        const dst = self.gpa.alloc(u8, byte_len) catch return null;

        const ok = if (want_f16)
            color_conv.stageCpuSubRectToRgba16f(cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst)
        else
            color_conv.stageCpuSubRectToRgba(cpu, frame.color_space, pipeline, frame.width, frame.height, sub, dst);
        if (!ok) {
            self.gpa.free(dst);
            return null;
        }
        self.staged_blobs.append(self.gpa, dst) catch {
            self.gpa.free(dst);
            return null;
        };
        const slice = n2d.StagedExternalSlice{
            .bytes = dst,
            .width = sub.w,
            .height = sub.h,
            .format = fmt_code,
        };
        self.staged_cache.append(self.gpa, .{
            .plane0_addr = p0_addr,
            .plane1_addr = p1_addr,
            .frame_w = frame.width,
            .frame_h = frame.height,
            .color_space = frame.color_space,
            .pipeline = pipeline,
            .sub = sub,
            .slice = slice,
        }) catch {};
        return slice;
    }

    fn compileTilesLocked(
        self: *SwPresenter,
        plan: *const compositor.CompositePlan,
        tiles: []const compositor.TileRects,
        window_id: u32,
        frame_seq: u64,
        ext_reg: ?*ext.ExternalTextureRegistry,
        hooks: n2d.BackendHooks,
    ) bool {
        var attempt: u8 = 0;
        while (attempt < 2) : (attempt += 1) {
            self.compiler.reset();
            self.grad_atlas.resetForFrame();
            for (tiles) |tile| {
                self.compiler.compileTile(
                    plan,
                    tile,
                    window_id,
                    frame_seq,
                    ext_reg,
                    &self.glyph_atlas,
                    &self.grad_atlas,
                    hooks,
                ) catch return false;
            }
            if (!self.glyph_atlas.full_hit or attempt == 1) return true;
            self.glyph_atlas.reset();
            self.clearStagedLocked();
        }
        return true;
    }

    fn submitCompiledLocked(
        self: *SwPresenter,
        backing: *SwWindowBacking,
        is_tile: bool,
        phys_w: i32,
        phys_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        pipeline: geom.ColorPipeline,
    ) bool {
        const ok = self.renderer.renderWithPipeline(
            self.gpa,
            backing,
            is_tile,
            phys_w,
            phys_h,
            tile_w,
            tile_h,
            tiles,
            pipeline,
            self.compiler.verts.items,
            self.compiler.prims.items,
            self.compiler.clips.items,
            self.compiler.cmds.items,
            self.glyph_atlas.pixels,
            self.glyph_atlas.width,
            self.glyph_atlas.height,
            self.glyph_atlas.colorPixels(),
            self.glyph_atlas.colorWidth(),
            self.glyph_atlas.colorHeight(),
            if (self.grad_atlas.row_count > 0) self.grad_atlas.pixels else &.{},
            n2d.GRAD_RAMP_WIDTH,
            self.grad_atlas.height,
            self.grad_atlas.is_float16,
            self.compiler.transients.items,
        );
        if (ok) {
            self.glyph_atlas.clearDirty();
            return true;
        }
        return false;
    }

    fn presentBackingLocked(
        self: *SwPresenter,
        backing: *const SwWindowBacking,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        window_id: u32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (ext_reg != null and plan.hasAnyPresentQuads()) {
            return self.renderer.compositePresentWithPipeline(
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                plan.color_pipeline,
                backing,
                target,
                phys_w,
                phys_h,
            );
        }
        return self.renderer.presentBackingOnlyWithPipeline(plan.color_pipeline, backing, target, phys_w, phys_h);
    }

    pub fn presentPlan(
        self: *SwPresenter,
        window_id: u32,
        target: scheduler.PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const compositor.CompositePlan,
        ext_reg: ?*ext.ExternalTextureRegistry,
    ) bool {
        if (phys_w <= 0 or phys_h <= 0) return false;
        if (target == .headless) {
            if (ext_reg) |reg| {
                for (plan.external_slots) |slot| {
                    _ = reg.acquireForPresent(slot.cmd.stream, window_id, frame_seq);
                }
            }
            if (plan.canSkipUiRaster()) {
                self.video_only_frames +|= 1;
            } else if (!plan.full_repaint and plan.damage.hasAny() and
                compositor.computePartialPlanForComposite(phys_w, phys_h, plan) == .atlas)
            {
                self.partial_tile_frames +|= 1;
            } else {
                self.seed_frames +|= 1;
            }
            return true;
        }
        if (target != .cpu_rgba) return false;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        defer self.clearStagedLocked();

        const slot = self.getOrCreateSlotLocked(window_id) orelse return false;
        const scale_changed = slot.last_paint_scale > 0 and @abs(slot.last_paint_scale - plan.paint_scale) > 1e-3;
        const size_changed = slot.last_phys_w > 0 and (slot.last_phys_w != phys_w or slot.last_phys_h != phys_h);
        const pipeline_changed = slot.last_phys_w > 0 and !slot.last_color_pipeline.approxEq(plan.color_pipeline);
        if (scale_changed or size_changed or pipeline_changed) {
            slot.backing.valid = false;
        }
        const want_f16 = plan.color_pipeline.useLinearBacking();
        const backing_valid = slot.backing.isValidForFormat(phys_w, phys_h, want_f16);

        if (plan.canSkipUiRaster() and backing_valid and ext_reg != null and (plan.hasAnyPresentQuads() or plan.overlay_removed_present)) {
            if (self.renderer.compositePresentWithPipeline(
                ext_reg.?,
                window_id,
                frame_seq,
                plan.external_slots,
                plan.paint_scale,
                plan.color_pipeline,
                &slot.backing,
                target,
                phys_w,
                phys_h,
            )) {
                slot.last_paint_scale = plan.paint_scale;
                slot.last_phys_w = phys_w;
                slot.last_phys_h = phys_h;
                slot.last_color_pipeline = plan.color_pipeline;
                self.video_only_frames +|= 1;
                return true;
            }
        }

        const hooks = n2d.BackendHooks{
            .ctx = self,
            .ensureTexture = SwPresenter.ensureTexHook,
            .stageExternalRgba = SwPresenter.stageExtHook,
            .stageExternalSubRect = SwPresenter.stageExtSubHook,
            .stageExternalAlpha = SwPresenter.stageExtAlphaHook,
        };
        if (self.glyph_atlas.full_hit) self.glyph_atlas.reset();
        self.glyph_atlas.beginFrame();

        const partial: compositor.PartialPlan = if (!backing_valid or plan.full_repaint or !plan.damage.hasAny())
            .full
        else
            compositor.computePartialPlanForComposite(phys_w, phys_h, plan);

        switch (partial) {
            .atlas => |*atlas| {
                if (self.compileTilesLocked(plan, atlas.slice(), window_id, frame_seq, ext_reg, hooks) and
                    self.submitCompiledLocked(&slot.backing, true, phys_w, phys_h, atlas.atlas_w, atlas.atlas_h, atlas.slice(), plan.color_pipeline) and
                    self.presentBackingLocked(&slot.backing, target, phys_w, phys_h, window_id, frame_seq, plan, ext_reg))
                {
                    slot.last_paint_scale = plan.paint_scale;
                    slot.last_phys_w = phys_w;
                    slot.last_phys_h = phys_h;
                    slot.last_color_pipeline = plan.color_pipeline;
                    self.partial_tile_frames +|= 1;
                    return true;
                }
                slot.backing.valid = false;
                self.clearStagedLocked();
            },
            .full => {},
        }

        const full_tile = [_]compositor.TileRects{.{
            .render_x = 0,
            .render_y = 0,
            .render_w = phys_w,
            .render_h = phys_h,
            .copy_x = 0,
            .copy_y = 0,
            .copy_w = phys_w,
            .copy_h = phys_h,
        }};
        if (!self.compileTilesLocked(plan, &full_tile, window_id, frame_seq, ext_reg, hooks)) {
            slot.backing.valid = false;
            return false;
        }
        if (self.submitCompiledLocked(&slot.backing, false, phys_w, phys_h, 0, 0, &.{}, plan.color_pipeline) and
            self.presentBackingLocked(&slot.backing, target, phys_w, phys_h, window_id, frame_seq, plan, ext_reg))
        {
            slot.last_paint_scale = plan.paint_scale;
            slot.last_phys_w = phys_w;
            slot.last_phys_h = phys_h;
            slot.last_color_pipeline = plan.color_pipeline;
            self.seed_frames +|= 1;
            return true;
        }
        slot.backing.valid = false;
        return false;
    }
};

// ---- Pure-CPU Golden Pixel Parity & SIMD Software Rasterizer Tests ----------

fn expectRgbaNear(actual: [4]u8, expected: [4]u8, tol: u8) !void {
    inline for (0..4) |c| {
        const diff: u8 = if (actual[c] >= expected[c]) actual[c] - expected[c] else expected[c] - actual[c];
        if (diff > tol) {
            std.debug.print(
                "Golden RGBA mismatch: actual=({d},{d},{d},{d}) expected=({d},{d},{d},{d}) tol={d}\n",
                .{ actual[0], actual[1], actual[2], actual[3], expected[0], expected[1], expected[2], expected[3], tol },
            );
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "Software SIMD rasterizer: dirty-tile computeSwCopyRegion clipping & Premul/Straight RGBA8 export" {
    const tile = compositor.TileRects{
        .atlas_x = 64,
        .atlas_y = 0,
        .render_x = 200,
        .render_y = 100,
        .render_w = 128,
        .render_h = 64,
        .copy_x = 212,
        .copy_y = 108,
        .copy_w = 120,
        .copy_h = 48,
    };
    const reg = computeSwCopyRegion(tile, 256, 128, 320, 200).?;
    try std.testing.expectEqual(@as(i32, 76), reg.src_x);
    try std.testing.expectEqual(@as(i32, 8), reg.src_y);
    try std.testing.expectEqual(@as(i32, 212), reg.dst_x);
    try std.testing.expectEqual(@as(i32, 108), reg.dst_y);
    try std.testing.expectEqual(@as(u32, 108), reg.copy_w);
    try std.testing.expectEqual(@as(u32, 48), reg.copy_h);

    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var sw = SwPresenter.init(gpa, io);
    defer sw.deinit();

    // Translucent badge over transparent background: verify premul vs PNG-ready straight RGBA8.
    const vp = geom.Rect{ .x = 0, .y = 0, .w = 64, .h = 64 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRoundedRect(.{ .x = 8, .y = 8, .w = 48, .h = 48 }, geom.CornerRadii.all(8), geom.Color.rgba(1.0, 0.2, 0.0, 0.5));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    var out_premul = try SwOffscreenTarget.init(gpa, 64, 64);
    defer out_premul.deinit();
    var out_straight = try SwOffscreenTarget.init(gpa, 64, 64);
    defer out_straight.deinit();

    try std.testing.expect(sw.presentPlan(1, out_premul.presentTargetFormat(.rgba8_premul), 64, 64, 1, &plan, null));
    try std.testing.expect(sw.presentPlan(2, out_straight.presentTargetFormat(.rgba8_straight), 64, 64, 1, &plan, null));

    try expectRgbaNear(out_premul.pixelAt(2, 2), .{ 0, 0, 0, 0 }, 0);
    try expectRgbaNear(out_straight.pixelAt(2, 2), .{ 0, 0, 0, 0 }, 0);
    try expectRgbaNear(out_premul.pixelAt(32, 32), .{ 128, 26, 0, 128 }, 2);
    try expectRgbaNear(out_straight.pixelAt(32, 32), .{ 255, 51, 0, 128 }, 2);

    // Reject undersized buffer / stride cleanly without corrupting memory.
    var tiny: [16]u8 = @splat(0);
    try std.testing.expect(!sw.presentPlan(1, .{ .cpu_rgba = .{ .pixels = &tiny } }, 64, 64, 2, &plan, null));
    try std.testing.expect(!sw.presentPlan(1, .{ .cpu_rgba = .{ .pixels = out_premul.buf, .stride_bytes = 32 } }, 64, 64, 2, &plan, null));
}

test "Golden Pixel Suite (Pure CPU SIMD): full 2D vector, gradients, outer/inset box_shadow, TTF typography, BackdropFilter, NV12 BT.601/709, PartialPlan.atlas === full-frame, and 0-UI-raster video_only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var sw = SwPresenter.init(gpa, io);
    defer sw.deinit();
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    var fonts = canvas.FontContext.initWithHooks(gpa, &nfont.canvas_hooks, false);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "GoldenTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "GoldenTtf", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(160);
    defer para.release();

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var concave_path = try path_b.build();
    defer concave_path.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 172 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 172 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 188 });
    var stroke_path = try stroke_pb.build();
    defer stroke_path.release();

    var cyan_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < cyan_px.len) : (i += 4) {
            cyan_px[i + 0] = 0;
            cyan_px[i + 1] = 220;
            cyan_px[i + 2] = 255;
            cyan_px[i + 3] = 255;
        }
    }
    var tex = canvas.Texture.createFromRgba(gpa, &cyan_px, 4, 4).?;
    defer tex.release();

    const W: u32 = 320;
    const H: u32 = 240;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };

    // NV12 BT.709 limited-range stream (left half red, right half blue) + BT.601 full-range stream (green).
    const stream_709 = try ext_reg.register();
    defer ext_reg.unregister(stream_709);
    const stream_601 = try ext_reg.register();
    defer ext_reg.unregister(stream_601);

    const vw: u32 = 64;
    const vh: u32 = 48;
    const y_709 = try gpa.alloc(u8, vw * vh);
    defer gpa.free(y_709);
    const uv_709 = try gpa.alloc(u8, vw * (vh / 2));
    defer gpa.free(uv_709);
    for (0..vh) |yy| {
        for (0..vw) |xx| {
            y_709[yy * vw + xx] = if (xx < vw / 2) 63 else 32;
        }
    }
    for (0..(vh / 2)) |yy| {
        for (0..(vw / 2)) |xx| {
            const is_left = xx < (vw / 4);
            uv_709[yy * vw + xx * 2 + 0] = if (is_left) 102 else 240;
            uv_709[yy * vw + xx * 2 + 1] = if (is_left) 240 else 118;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_709, .{
        .width = vw,
        .height = vh,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{ .planes = .{ y_709, uv_709 }, .strides = .{ vw, vw }, .format = .nv12 } },
    }));

    // BT.601 full-range pure green: Y=150, Cb=44, Cr=21 -> R≈0, G≈255, B≈0.
    var y_601: [16 * 16]u8 = @splat(150);
    var uv_601: [16 * 8]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_601.len) : (i += 2) {
            uv_601[i + 0] = 44;
            uv_601[i + 1] = 21;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_601, .{
        .width = 16,
        .height = 16,
        .color_space = .{ .matrix = .bt601, .range = .full },
        .buffer = .{ .cpu = .{ .planes = .{ &y_601, &uv_601 }, .strides = .{ 16, 16 }, .format = .nv12 } },
    }));

    // Background UI DisplayList (leaves `[220..308, 130..226]` punched out via `clearRoundedRect` for video underlays!).
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.rgba(0.05, 0.06, 0.09, 1.0));

    // Outer + inset box_shadow.
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = 14, .y = 12, .w = 146, .h = 44 },
        .radii = geom.CornerRadii.all(8),
        .offset = .{ .x = 0, .y = 4 },
        .blur_radius = 8,
        .color = geom.Color.rgba(0.0, 0.8, 1.0, 0.75),
    });
    try bg_rec.fillLinearGradient(.{ .x = 14, .y = 12, .w = 146, .h = 44 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 14, .y = 12 },
        .end = .{ .x = 160, .y = 12 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 0.5, .color = geom.Color.rgba(0, 0.8, 0.2, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try bg_rec.drawParagraph(para, .{ .x = 20, .y = 18 });
    try bg_rec.fillPath(concave_path, geom.Color.rgba(0.0, 1.0, 0.5, 1.0));

    try bg_rec.fillRadialGradient(.{ .x = 172, .y = 12, .w = 40, .h = 40 }, geom.CornerRadii.all(20), .{
        .center = .{ .x = 192, .y = 32 },
        .radius = 20,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });

    // Inset box_shadow inside white card `[224, 12, 80, 44]`.
    try bg_rec.fillRoundedRect(.{ .x = 224, .y = 12, .w = 80, .h = 44 }, geom.CornerRadii.all(8), geom.Color.rgba(0.95, 0.95, 0.98, 1.0));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = 224, .y = 12, .w = 80, .h = 44 },
        .radii = geom.CornerRadii.all(8),
        .offset = .{ .x = 0, .y = 0 },
        .blur_radius = 10,
        .spread = 2,
        .color = geom.Color.rgba(0.1, 0.2, 0.9, 0.85),
        .inset = true,
    });

    // Rotated rounded-rect clip + texture + translucent multi-segment strokePath + capsule line.
    try bg_rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 100, .y = 162, .w = 24, .h = 24 }, tex, .nearest);
    try bg_rec.save();
    try bg_rec.translate(270, 92);
    try bg_rec.rotateDeg(45);
    try bg_rec.clipRoundedRect(.{ .x = -20, .y = -20, .w = 40, .h = 40 }, geom.CornerRadii.all(8));
    try bg_rec.fillRect(.{ .x = -28, .y = -28, .w = 56, .h = 56 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try bg_rec.restore();
    try bg_rec.strokePath(stroke_path, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try bg_rec.drawLine(.{ .x = 136, .y = 174 }, .{ .x = 198, .y = 174 }, geom.Color.rgba(0, 1, 0, 1), 6.0);

    // Split red/blue backdrop zone `[16..96, 198..232]` to be blurred by BackdropFilter,
    // and DestinationOut punch-holes for the two NV12 video underlays!
    try bg_rec.fillRect(.{ .x = 16, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(1, 0, 0, 1));
    try bg_rec.fillRect(.{ .x = 56, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(0, 0, 1, 1));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 132, .w = 88, .h = 52 }, geom.CornerRadii.all(10));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 192, .w = 88, .h = 36 }, geom.CornerRadii.all(8));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    // `save_opacity = 0.5` overlapping white squares `[154..216, 72..124]`.
    var op_rec = canvas.Recorder.init(gpa, .{ .x = 154, .y = 72, .w = 62, .h = 52 });
    defer op_rec.deinit();
    try op_rec.fillRect(.{ .x = 154, .y = 72, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    try op_rec.fillRect(.{ .x = 174, .y = 86, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    var op_dl = try op_rec.finish();
    defer op_dl.release();

    // Dynamic badge layer `[120..180, 200..230]` (mutated on frame 2 to exercise `PartialPlan.atlas`).
    var badge_v1_rec = canvas.Recorder.init(gpa, .{ .x = 120, .y = 200, .w = 60, .h = 30 });
    defer badge_v1_rec.deinit();
    try badge_v1_rec.fillRoundedRect(.{ .x = 120, .y = 200, .w = 60, .h = 30 }, geom.CornerRadii.all(6), geom.Color.rgba(0.2, 0.4, 1.0, 1.0));
    var badge_v1 = try badge_v1_rec.finish();
    defer badge_v1.release();

    var badge_v2_rec = canvas.Recorder.init(gpa, .{ .x = 120, .y = 200, .w = 60, .h = 30 });
    defer badge_v2_rec.deinit();
    try badge_v2_rec.fillRoundedRect(.{ .x = 120, .y = 200, .w = 60, .h = 30 }, geom.CornerRadii.all(6), geom.Color.rgba(1.0, 0.55, 0.0, 1.0));
    var badge_v2 = try badge_v2_rec.finish();
    defer badge_v2.release();

    var out = try SwOffscreenTarget.init(gpa, W, H);
    defer out.deinit();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: Full seed frame.
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = badge_v1, .local_bounds = .{ .x = 120, .y = 200, .w = 60, .h = 30 }, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(sw.presentPlan(1, out.presentTarget(), W, H, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
        try std.testing.expectEqual(@as(u64, 1), sw.seed_frames);
    }

    // Golden pixel assertions on Frame 1:
    // - Multi-stop linear gradient midpoint (green)
    try expectRgbaNear(out.pixelAt(87, 46), .{ 0, 204, 51, 255 }, 6);
    // - Outer box_shadow halo below gradient card (`y = 59`)
    try std.testing.expect(out.pixelAt(87, 59)[2] > 70);
    // - Inset box_shadow border vs center on white card `[224, 12, 80, 44]`
    try std.testing.expect(out.pixelAt(226, 34)[2] > out.pixelAt(226, 34)[0] + 40);
    try expectRgbaNear(out.pixelAt(264, 34), .{ 242, 242, 250, 255 }, 12);
    // - Concave cubic Bézier Non-Zero winding interior vs concave dip exterior
    try expectRgbaNear(out.pixelAt(80, 112), .{ 0, 255, 128, 255 }, 4);
    // - Radial gradient pixel center (192.5, 32.5) at dist = sqrt(0.5)/20 => G = round(255 * (1 - 0.035355)) = 246
    try expectRgbaNear(out.pixelAt(192, 32), .{ 255, 246, 0, 255 }, 2);
    // - Custom in-memory TrueType (`GoldenTtf`) glyph ink in `[20..120, 18..48]`
    if (comptime @import("build_options").backend != .impeller) {
        var glyph_ink: usize = 0;
        for (18..46) |yy| {
            for (20..110) |xx| {
                const p = out.pixelAt(@intCast(xx), @intCast(yy));
                if (p[0] > 210 and p[1] > 210 and p[2] > 210) glyph_ink += 1;
            }
        }
        try std.testing.expect(glyph_ink >= 25);
    }
    // - `save_opacity = 0.5` overlap `[180, 96]` blends uniformly once against dark bg `(13,15,23)` -> `~134` (NOT double-blended `~194`!)
    try expectRgbaNear(out.pixelAt(180, 96), .{ 134, 135, 139, 255 }, 4);
    // - Translucent multi-segment `strokePath` corner `(80, 172)` blends uniformly once -> `~134`
    try expectRgbaNear(out.pixelAt(80, 172), .{ 134, 135, 139, 255 }, 5);
    // - Rotated 45° rounded-rect clip interior `(270, 92)` vs clipped corner `(246, 68)`
    try expectRgbaNear(out.pixelAt(270, 92), .{ 230, 51, 51, 255 }, 4);
    try expectRgbaNear(out.pixelAt(246, 68), .{ 13, 15, 23, 255 }, 3);
    // - `BackdropFilter` seam `(56, 215)` mixes red & blue into purple (`R > 80` and `B > 80`)
    const blur_seam = out.pixelAt(56, 215);
    try std.testing.expect(blur_seam[0] > 80 and blur_seam[2] > 80);
    // - NV12 BT.709 narrow-range underlay left red `(240, 158)` & right blue `(288, 158)`, rounded corner `(221, 133)` masked by UI bg
    try expectRgbaNear(out.pixelAt(240, 158), .{ 255, 0, 0, 255 }, 4);
    try expectRgbaNear(out.pixelAt(288, 158), .{ 0, 0, 255, 255 }, 4);
    try expectRgbaNear(out.pixelAt(220, 132), .{ 13, 15, 23, 255 }, 4);
    // - NV12 BT.601 full-range underlay green `(264, 210)`
    try expectRgbaNear(out.pixelAt(264, 210), .{ 0, 255, 0, 255 }, 4);
    // - Dynamic badge v1 (blue)
    try expectRgbaNear(out.pixelAt(150, 215), .{ 51, 102, 255, 255 }, 3);

    // Frame 2: Partial 64px dirty-tile update (`badge_v1` -> `badge_v2`) must match a fresh full-frame render pixel-for-pixel!
    var out_full_ref = try SwOffscreenTarget.init(gpa, W, H);
    defer out_full_ref.deinit();
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = badge_v2, .local_bounds = .{ .x = 120, .y = 200, .w = 60, .h = 30 }, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan_partial = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan_partial.deinit(gpa);
        try std.testing.expect(!plan_partial.full_repaint);
        try std.testing.expect(sw.presentPlan(1, out.presentTarget(), W, H, 2, &plan_partial, &ext_reg));
        ext_reg.onFramePresented(1, 2);
        try std.testing.expectEqual(@as(u64, 1), sw.partial_tile_frames);

        var ref_tracker: compositor.DamageTracker = .{};
        defer ref_tracker.deinit(gpa);
        const full_dmg = try ref_tracker.compute(gpa, &tree, vp);
        var plan_full = try compositor.CompositePlan.build(gpa, &tree, full_dmg, vp, 1.0);
        defer plan_full.deinit(gpa);
        try std.testing.expect(sw.presentPlan(99, out_full_ref.presentTarget(), W, H, 2, &plan_full, &ext_reg));
        ext_reg.onFramePresented(99, 2);

        try expectRgbaNear(out.pixelAt(150, 215), .{ 255, 140, 0, 255 }, 3);
        try std.testing.expectEqualSlices(u8, out_full_ref.pixels(), out.pixels());
    }

    // Frame 3: `0`-UI-raster `video_only` fast path (new BT.709 frame with swapped blue/red halves, static UI).
    for (0..vh) |yy| {
        for (0..vw) |xx| {
            y_709[yy * vw + xx] = if (xx < vw / 2) 32 else 63;
        }
    }
    for (0..(vh / 2)) |yy| {
        for (0..(vw / 2)) |xx| {
            const is_left = xx < (vw / 4);
            uv_709[yy * vw + xx * 2 + 0] = if (is_left) 240 else 102;
            uv_709[yy * vw + xx * 2 + 1] = if (is_left) 118 else 240;
        }
    }
    try std.testing.expect(ext_reg.publish(stream_709, .{
        .width = vw,
        .height = vh,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{ .planes = .{ y_709, uv_709 }, .strides = .{ vw, vw }, .format = .nv12 } },
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        const clip709 = try tree.addClipRRect(gpa, root, 9, .{ .rect = .{ .x = 220, .y = 132, .w = 88, .h = 52 }, .radii = geom.CornerRadii.all(10) });
        _ = try tree.addExternalTexture(gpa, clip709, 10, .{
            .cmd = .{ .stream = stream_709, .dst = .{ .x = 220, .y = 132, .w = 88, .h = 52 } },
            .frame_gen = ext_reg.frameGen(stream_709),
        });
        const clip601 = try tree.addClipRRect(gpa, root, 11, .{ .rect = .{ .x = 220, .y = 192, .w = 88, .h = 36 }, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip601, 12, .{
            .cmd = .{ .stream = stream_601, .dst = .{ .x = 220, .y = 192, .w = 88, .h = 36 } },
            .frame_gen = ext_reg.frameGen(stream_601),
        });
        const op_node = try tree.addOpacity(gpa, root, 30, 0.5);
        _ = try tree.addDisplayList(gpa, op_node, 31, .{ .dl = op_dl, .local_bounds = .{ .x = 154, .y = 72, .w = 62, .h = 52 }, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 40, .{
            .filter = .{ .rect = .{ .x = 32, .y = 200, .w = 48, .h = 30 }, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = badge_v2, .local_bounds = .{ .x = 120, .y = 200, .w = 60, .h = 30 }, .dl_gen = 2 });

        // Present into a brand-new uninitialized `SwOffscreenTarget` to prove `video_only` writes full valid UI outside video rects too!
        var fresh_out = try SwOffscreenTarget.init(gpa, W, H);
        defer fresh_out.deinit();

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan_vid = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan_vid.deinit(gpa);
        try std.testing.expect(plan_vid.canSkipUiRaster());
        try std.testing.expect(sw.presentPlan(1, fresh_out.presentTarget(), W, H, 3, &plan_vid, &ext_reg));
        ext_reg.onFramePresented(1, 3);
        try std.testing.expectEqual(@as(u64, 1), sw.video_only_frames);

        try expectRgbaNear(fresh_out.pixelAt(240, 158), .{ 0, 0, 255, 255 }, 4);
        try expectRgbaNear(fresh_out.pixelAt(288, 158), .{ 255, 0, 0, 255 }, 4);
        try expectRgbaNear(fresh_out.pixelAt(150, 215), .{ 255, 140, 0, 255 }, 3);
        try expectRgbaNear(fresh_out.pixelAt(80, 112), .{ 0, 255, 128, 255 }, 4);
    }
}

test "SwRenderBuf keeps small warm buffers and immediately frees oversized or unused buffers" {
    const gpa = std.testing.allocator;
    var buf: SwRenderBuf = .{};
    defer buf.destroy(gpa);

    // Warm size (<= 512x512) stays retained while used.
    try std.testing.expect(buf.ensureGrowOnlyFormat(gpa, 256, 256, false));
    buf.noteFrameUsage(gpa, 256, 256, false);
    try std.testing.expectEqual(@as(usize, 256 * 256 * 4), buf.buf.len);

    // Unused frame immediately releases without waiting 64 frames.
    buf.noteFrameUsage(gpa, 0, 0, false);
    try std.testing.expectEqual(@as(usize, 0), buf.buf.len);

    // Oversized (> 512x512) transient allocation is immediately released at end of frame.
    try std.testing.expect(buf.ensureGrowOnlyFormat(gpa, 1024, 1024, false));
    buf.noteFrameUsage(gpa, 1024, 1024, false);
    try std.testing.expectEqual(@as(usize, 0), buf.buf.len);
}

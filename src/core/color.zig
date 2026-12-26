//! Shared CPU pixel-format, 10-bit HDR (`P010` / `RGBA16F`), and wide-gamut (`Display P3` / `BT.2020`)
//! conversion utilities.
//!
//! Single source of truth shared across Impeller, Native GPU, and Software backends.

const std = @import("std");
const geom = @import("geom.zig");
const ext = @import("external_texture.zig");

pub const SubRect = struct {
    x: u32,
    y: u32,
    w: u32,
    h: u32,

    pub fn clampTo(self: SubRect, max_w: u32, max_h: u32) SubRect {
        if (max_w == 0 or max_h == 0 or self.x >= max_w or self.y >= max_h or self.w == 0 or self.h == 0) {
            return .{ .x = 0, .y = 0, .w = 0, .h = 0 };
        }
        return .{
            .x = self.x,
            .y = self.y,
            .w = @min(self.w, max_w - self.x),
            .h = @min(self.h, max_h - self.y),
        };
    }
};

pub const CroppedExternalPlacement = struct {
    draw_dst: geom.Rect,
    sub: SubRect,
    sub_uvs: [4][2]f32,
    full_uvs: [4][2]f32,
};

/// Compute cropped draw rectangle, even-aligned source texel `SubRect` (with 2-texel bilinear
/// margin), and remapped `[0..1]` UVs for localized `.inline_dl` staging (`rotation_quarters`:
/// `0 = r0`, `1 = r90`, `2 = r180`, `3 = r270`).
pub fn computeCroppedExternalSubRect(
    frame_w: u32,
    frame_h: u32,
    full_dst: geom.Rect,
    sub_dst_opt: ?geom.Rect,
    rotation_quarters: u2,
    mirror_x: bool,
) ?CroppedExternalPlacement {
    if (frame_w == 0 or frame_h == 0 or !full_dst.isValid()) return null;
    const draw_dst = if (sub_dst_opt) |sd| geom.Rect.intersect(sd, full_dst) else full_dst;
    if (!draw_dst.isValid()) return null;

    const inv_dw = 1.0 / full_dst.w;
    const inv_dh = 1.0 / full_dst.h;
    const cx0 = std.math.clamp((draw_dst.x - full_dst.x) * inv_dw, 0.0, 1.0);
    const cy0 = std.math.clamp((draw_dst.y - full_dst.y) * inv_dh, 0.0, 1.0);
    const cx1 = std.math.clamp((draw_dst.x + draw_dst.w - full_dst.x) * inv_dw, 0.0, 1.0);
    const cy1 = std.math.clamp((draw_dst.y + draw_dst.h - full_dst.y) * inv_dh, 0.0, 1.0);

    const corners = [4][2]f32{
        .{ cx0, cy0 },
        .{ cx1, cy0 },
        .{ cx1, cy1 },
        .{ cx0, cy1 },
    };

    var full_uvs: [4][2]f32 = undefined;
    var u_lo: f32 = 1.0;
    var u_hi: f32 = 0.0;
    var v_lo: f32 = 1.0;
    var v_hi: f32 = 0.0;
    for (corners, 0..) |c, i| {
        const ux = if (mirror_x) 1.0 - c[0] else c[0];
        const uy = c[1];
        const uv: [2]f32 = switch (rotation_quarters) {
            0 => .{ ux, uy },
            1 => .{ uy, 1.0 - ux },
            2 => .{ 1.0 - ux, 1.0 - uy },
            3 => .{ 1.0 - uy, ux },
        };
        full_uvs[i] = uv;
        u_lo = @min(u_lo, uv[0]);
        u_hi = @max(u_hi, uv[0]);
        v_lo = @min(v_lo, uv[1]);
        v_hi = @max(v_hi, uv[1]);
    }

    if (sub_dst_opt == null) {
        return .{
            .draw_dst = full_dst,
            .sub = .{ .x = 0, .y = 0, .w = frame_w, .h = frame_h },
            .sub_uvs = full_uvs,
            .full_uvs = full_uvs,
        };
    }

    const fw: f32 = @floatFromInt(frame_w);
    const fh: f32 = @floatFromInt(frame_h);
    const raw_x0: i32 = @as(i32, @intFromFloat(@floor(u_lo * fw))) - 2;
    const raw_y0: i32 = @as(i32, @intFromFloat(@floor(v_lo * fh))) - 2;
    const raw_x1: i32 = @as(i32, @intFromFloat(@ceil(u_hi * fw))) + 2;
    const raw_y1: i32 = @as(i32, @intFromFloat(@ceil(v_hi * fh))) + 2;

    const fw_i: i32 = @intCast(frame_w);
    const fh_i: i32 = @intCast(frame_h);
    const px0: u32 = @as(u32, @intCast(std.math.clamp(raw_x0, 0, @max(0, fw_i - 1)))) & ~@as(u32, 1);
    const py0: u32 = @as(u32, @intCast(std.math.clamp(raw_y0, 0, @max(0, fh_i - 1)))) & ~@as(u32, 1);
    const px1: u32 = @intCast(std.math.clamp(raw_x1, @as(i32, @intCast(px0)) + 1, fw_i));
    const py1: u32 = @intCast(std.math.clamp(raw_y1, @as(i32, @intCast(py0)) + 1, fh_i));

    const sub = SubRect{
        .x = px0,
        .y = py0,
        .w = px1 - px0,
        .h = py1 - py0,
    };
    const sx_f: f32 = @floatFromInt(sub.x);
    const sy_f: f32 = @floatFromInt(sub.y);
    const inv_sw = 1.0 / @as(f32, @floatFromInt(sub.w));
    const inv_sh = 1.0 / @as(f32, @floatFromInt(sub.h));

    var sub_uvs: [4][2]f32 = undefined;
    for (full_uvs, 0..) |uv, i| {
        sub_uvs[i] = .{
            (uv[0] * fw - sx_f) * inv_sw,
            (uv[1] * fh - sy_f) * inv_sh,
        };
    }

    return .{
        .draw_dst = draw_dst,
        .sub = sub,
        .sub_uvs = sub_uvs,
        .full_uvs = full_uvs,
    };
}

pub inline fn yuvToNonlinearRgb(y_val: f32, cb: f32, cr: f32, matrix: geom.ColorMatrix) [3]f32 {
    const raw: [3]f32 = switch (matrix) {
        .bt601 => .{
            y_val + 1.402 * cr,
            y_val - 0.344136 * cb - 0.714136 * cr,
            y_val + 1.772 * cb,
        },
        .bt2020_ncl => .{
            y_val + 1.4746 * cr,
            y_val - 0.164553 * cb - 0.571353 * cr,
            y_val + 1.8814 * cb,
        },
        .bt709 => .{
            y_val + 1.5748 * cr,
            y_val - 0.187324 * cb - 0.468124 * cr,
            y_val + 1.8556 * cb,
        },
    };
    return .{
        std.math.clamp(raw[0], 0.0, 1.0),
        std.math.clamp(raw[1], 0.0, 1.0),
        std.math.clamp(raw[2], 0.0, 1.0),
    };
}

/// Map source-encoded RGB in `src_cs` into `pipeline`'s linear working space (when `encode_output == false`)
/// or `pipeline`'s final display-encoded transfer space (when `encode_output == true`).
pub fn mapColorToPipeline(
    rgb_enc: [3]f32,
    src_cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    encode_output: bool,
) [3]f32 {
    const src_is_709 = src_cs.primaries == .bt709 or src_cs.primaries == .bt601;
    const dst_is_709 = pipeline.primaries == .bt709 or pipeline.primaries == .bt601;
    const in_unit_range = rgb_enc[0] >= 0.0 and rgb_enc[0] <= 1.0 and
        rgb_enc[1] >= 0.0 and rgb_enc[1] <= 1.0 and
        rgb_enc[2] >= 0.0 and rgb_enc[2] <= 1.0;
    if (encode_output and in_unit_range and src_is_709 and dst_is_709 and
        src_cs.transfer == .srgb and pipeline.transfer == .srgb and
        pipeline.max_headroom <= 1.001)
    {
        return rgb_enc;
    }

    const white = pipeline.effectiveSdrWhiteNits();
    const headroom = pipeline.effectiveHeadroom();
    const clamped_in: [3]f32 = if (src_cs.transfer == .linear or src_cs.transfer == .srgb)
        rgb_enc
    else
        .{
            std.math.clamp(rgb_enc[0], 0.0, 1.0),
            std.math.clamp(rgb_enc[1], 0.0, 1.0),
            std.math.clamp(rgb_enc[2], 0.0, 1.0),
        };

    const lin = geom.decodeTransferToLinear(clamped_in, src_cs.transfer, white);
    var dst_lin = geom.convertLinearGamut(lin, src_cs.primaries, pipeline.primaries);
    const is_hdr_src = src_cs.transfer == .pq or src_cs.transfer == .hlg or
        (src_cs.transfer == .linear and @max(@max(dst_lin[0], dst_lin[1]), dst_lin[2]) > 1.01);
    if (headroom <= 1.001 and is_hdr_src) {
        dst_lin = geom.toneMapHdrToSdr(dst_lin);
    }
    dst_lin[0] = std.math.clamp(dst_lin[0], 0.0, headroom);
    dst_lin[1] = std.math.clamp(dst_lin[1], 0.0, headroom);
    dst_lin[2] = std.math.clamp(dst_lin[2], 0.0, headroom);

    if (!encode_output) return dst_lin;
    const out = geom.encodeLinearToTransfer(dst_lin, pipeline.transfer, white);
    if (pipeline.transfer == .linear) return out;
    return .{
        std.math.clamp(out[0], 0.0, 1.0),
        std.math.clamp(out[1], 0.0, 1.0),
        std.math.clamp(out[2], 0.0, 1.0),
    };
}

/// Pack normalized `[0..1]` RGBA into 32-bit `R10G10B10A2_UNORM` (`R:[0..9], G:[10..19], B:[20..29], A:[30..31]`).
pub inline fn packRgb10a2(r: f32, g: f32, b: f32, a: f32) u32 {
    const r10: u32 = @intFromFloat(@round(std.math.clamp(r, 0.0, 1.0) * 1023.0));
    const g10: u32 = @intFromFloat(@round(std.math.clamp(g, 0.0, 1.0) * 1023.0));
    const b10: u32 = @intFromFloat(@round(std.math.clamp(b, 0.0, 1.0) * 1023.0));
    const a2: u32 = @intFromFloat(@round(std.math.clamp(a, 0.0, 1.0) * 3.0));
    return r10 | (g10 << 10) | (b10 << 20) | (a2 << 30);
}

/// Convert CPU bi-planar 4:2:0 `NV12` into tightly-packed SDR sRGB RGBA8 (`dst_rgba.len >= w * h * 4`).
pub fn convertNv12ToRgbaCpu(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    var nv12_cpu = cpu;
    nv12_cpu.format = .nv12;
    return stageCpuSubRectToRgba(nv12_cpu, cs, .{}, w, h, .{ .x = 0, .y = 0, .w = w, .h = h }, dst_rgba);
}

/// Convert CPU bi-planar 4:2:0 10-bit `P010` into tightly-packed RGBA8 (`dst_rgba.len >= w * h * 4`).
pub fn convertP010ToRgbaCpu(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    var p010_cpu = cpu;
    p010_cpu.format = .p010;
    return stageCpuSubRectToRgba(p010_cpu, cs, .{}, w, h, .{ .x = 0, .y = 0, .w = w, .h = h }, dst_rgba);
}

/// Convert any CPU `CpuPlanes` (`rgba8`, `bgra8`, `nv12`, `p010`, `rgba16f`) into tightly-packed SDR sRGB RGBA8.
pub fn stageCpuPlanesToRgba(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    return stageCpuSubRectToRgba(cpu, cs, .{}, w, h, .{ .x = 0, .y = 0, .w = w, .h = h }, dst_rgba);
}

fn validatePlanes(cpu: ext.CpuPlanes, w: u32, h: u32, out_s0: *usize, out_s1: *usize) bool {
    if (w == 0 or h == 0 or cpu.planes[0].len == 0) return false;
    switch (cpu.format) {
        .rgba8, .bgra8 => {
            const min_s0 = std.math.mul(usize, w, 4) catch return false;
            const s0: usize = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
            if (cpu.planes[0].len < s0 * (h - 1) + min_s0) return false;
            out_s0.* = s0;
            out_s1.* = 0;
            return true;
        },
        .rgba16f => {
            const min_s0 = std.math.mul(usize, w, 8) catch return false;
            const s0: usize = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
            if (cpu.planes[0].len < s0 * (h - 1) + min_s0) return false;
            out_s0.* = s0;
            out_s1.* = 0;
            return true;
        },
        .nv12 => {
            if (cpu.planes[1].len == 0) return false;
            const s0: usize = if (cpu.strides[0] >= w) cpu.strides[0] else w;
            const uv_w: usize = (w + 1) / 2;
            const uv_h: usize = (h + 1) / 2;
            const s1: usize = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
            if (cpu.planes[0].len < s0 * (h - 1) + w) return false;
            if (cpu.planes[1].len < s1 * (uv_h - 1) + uv_w * 2) return false;
            out_s0.* = s0;
            out_s1.* = s1;
            return true;
        },
        .p010 => {
            if (cpu.planes[1].len == 0) return false;
            const min_s0 = std.math.mul(usize, w, 2) catch return false;
            const s0: usize = if (cpu.strides[0] >= min_s0) cpu.strides[0] else min_s0;
            const uv_w: usize = (w + 1) / 2;
            const uv_h: usize = (h + 1) / 2;
            const min_s1 = std.math.mul(usize, uv_w, 4) catch return false;
            const s1: usize = if (cpu.strides[1] >= min_s1) cpu.strides[1] else min_s1;
            if (cpu.planes[0].len < s0 * (h - 1) + min_s0) return false;
            if (cpu.planes[1].len < s1 * (uv_h - 1) + min_s1) return false;
            out_s0.* = s0;
            out_s1.* = s1;
            return true;
        },
    }
}

inline fn readCpuSampleRgba(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    s0: usize,
    s1: usize,
    x: usize,
    y: usize,
) [4]f32 {
    const full_range = cs.range == .full;
    switch (cpu.format) {
        .rgba8 => {
            const p = cpu.planes[0][y * s0 + x * 4 ..];
            return .{
                @as(f32, @floatFromInt(p[0])) / 255.0,
                @as(f32, @floatFromInt(p[1])) / 255.0,
                @as(f32, @floatFromInt(p[2])) / 255.0,
                @as(f32, @floatFromInt(p[3])) / 255.0,
            };
        },
        .bgra8 => {
            const p = cpu.planes[0][y * s0 + x * 4 ..];
            return .{
                @as(f32, @floatFromInt(p[2])) / 255.0,
                @as(f32, @floatFromInt(p[1])) / 255.0,
                @as(f32, @floatFromInt(p[0])) / 255.0,
                @as(f32, @floatFromInt(p[3])) / 255.0,
            };
        },
        .rgba16f => {
            const p = cpu.planes[0][y * s0 + x * 8 ..];
            const r16: f16 = @bitCast(std.mem.readInt(u16, p[0..2], .little));
            const g16: f16 = @bitCast(std.mem.readInt(u16, p[2..4], .little));
            const b16: f16 = @bitCast(std.mem.readInt(u16, p[4..6], .little));
            const a16: f16 = @bitCast(std.mem.readInt(u16, p[6..8], .little));
            const rf: f32 = r16;
            const gf: f32 = g16;
            const bf: f32 = b16;
            const af: f32 = a16;
            return .{
                if (std.math.isFinite(rf)) rf else 0.0,
                if (std.math.isFinite(gf)) gf else 0.0,
                if (std.math.isFinite(bf)) bf else 0.0,
                if (std.math.isFinite(af)) std.math.clamp(af, 0.0, 1.0) else 1.0,
            };
        },
        .nv12 => {
            const y_raw = @as(f32, @floatFromInt(cpu.planes[0][y * s0 + x])) / 255.0;
            const uv = cpu.planes[1][(y / 2) * s1 + (x / 2) * 2 ..];
            const u_raw = @as(f32, @floatFromInt(uv[0])) / 255.0;
            const v_raw = @as(f32, @floatFromInt(uv[1])) / 255.0;
            const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            const cb: f32 = if (!full_range) (u_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (u_raw - (128.0 / 255.0));
            const cr: f32 = if (!full_range) (v_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (v_raw - (128.0 / 255.0));
            const rgb = yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
            return .{ rgb[0], rgb[1], rgb[2], 1.0 };
        },
        .p010 => {
            const y_bytes = cpu.planes[0][y * s0 + x * 2 ..];
            const uv_bytes = cpu.planes[1][(y / 2) * s1 + (x / 2) * 4 ..];
            const y10: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, y_bytes[0..2], .little))) / 64.0;
            const cb10: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, uv_bytes[0..2], .little))) / 64.0;
            const cr10: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, uv_bytes[2..4], .little))) / 64.0;
            const y_val: f32 = if (!full_range) (y10 - 64.0) / 876.0 else y10 / 1023.0;
            const cb: f32 = if (!full_range) (cb10 - 512.0) / 896.0 else (cb10 - 512.0) / 1023.0;
            const cr: f32 = if (!full_range) (cr10 - 512.0) / 896.0 else (cr10 - 512.0) / 1023.0;
            const rgb = yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
            return .{ rgb[0], rgb[1], rgb[2], 1.0 };
        },
    }
}

/// Convert a sub-rectangle `sub` of `cpu` into tightly-packed straight RGBA8 in `pipeline` output space.
pub fn stageCpuSubRectToRgba(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    w: u32,
    h: u32,
    sub: SubRect,
    dst_rgba: []u8,
) bool {
    if (sub.w == 0 or sub.h == 0 or sub.x >= w or sub.y >= h) return false;
    if (sub.w > w - sub.x or sub.h > h - sub.y) return false;
    var s0: usize = 0;
    var s1: usize = 0;
    if (!validatePlanes(cpu, w, h, &s0, &s1)) return false;

    const row_bytes = std.math.mul(usize, sub.w, 4) catch return false;
    const total_bytes = std.math.mul(usize, row_bytes, sub.h) catch return false;
    if (dst_rgba.len < total_bytes) return false;

    const is_passthrough_srgb = (cs.primaries == .bt709 or cs.primaries == .bt601) and
        cs.transfer == .srgb and pipeline.isDefaultSrgb();

    if (is_passthrough_srgb and cpu.format == .rgba8) {
        var row: usize = 0;
        while (row < sub.h) : (row += 1) {
            const src_off = (@as(usize, sub.y) + row) * s0 + @as(usize, sub.x) * 4;
            @memcpy(
                dst_rgba[row * row_bytes ..][0..row_bytes],
                cpu.planes[0][src_off..][0..row_bytes],
            );
        }
        return true;
    }

    if (is_passthrough_srgb and cpu.format == .bgra8) {
        var row: usize = 0;
        while (row < sub.h) : (row += 1) {
            const s_row = cpu.planes[0][(@as(usize, sub.y) + row) * s0 + @as(usize, sub.x) * 4 ..];
            const d_row = dst_rgba[row * row_bytes ..];
            var x: usize = 0;
            while (x < sub.w) : (x += 1) {
                d_row[x * 4 + 0] = s_row[x * 4 + 2];
                d_row[x * 4 + 1] = s_row[x * 4 + 1];
                d_row[x * 4 + 2] = s_row[x * 4 + 0];
                d_row[x * 4 + 3] = s_row[x * 4 + 3];
            }
        }
        return true;
    }

    var ry: usize = 0;
    while (ry < sub.h) : (ry += 1) {
        const sy = @as(usize, sub.y) + ry;
        var rx: usize = 0;
        while (rx < sub.w) : (rx += 1) {
            const sx = @as(usize, sub.x) + rx;
            const raw = readCpuSampleRgba(cpu, cs, s0, s1, sx, sy);
            const mapped = mapColorToPipeline(.{ raw[0], raw[1], raw[2] }, cs, pipeline, true);
            const out_off = (ry * @as(usize, sub.w) + rx) * 4;
            dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(mapped[0], 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(mapped[1], 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(mapped[2], 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 3] = @intFromFloat(@round(std.math.clamp(raw[3], 0.0, 1.0) * 255.0));
        }
    }
    return true;
}

/// Convert a sub-rectangle `sub` of `cpu` into tightly-packed straight `[4]f16` (`8` bytes/pixel)
/// in `pipeline`'s linear working primaries (preserving wide-gamut and HDR headroom up to `max_headroom`).
pub fn stageCpuSubRectToRgba16f(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    w: u32,
    h: u32,
    sub: SubRect,
    dst_bytes: []u8,
) bool {
    if (sub.w == 0 or sub.h == 0 or sub.x >= w or sub.y >= h) return false;
    if (sub.w > w - sub.x or sub.h > h - sub.y) return false;
    var s0: usize = 0;
    var s1: usize = 0;
    if (!validatePlanes(cpu, w, h, &s0, &s1)) return false;

    const row_bytes = std.math.mul(usize, sub.w, 8) catch return false;
    const total_bytes = std.math.mul(usize, row_bytes, sub.h) catch return false;
    if (dst_bytes.len < total_bytes) return false;

    var ry: usize = 0;
    while (ry < sub.h) : (ry += 1) {
        const sy = @as(usize, sub.y) + ry;
        var rx: usize = 0;
        while (rx < sub.w) : (rx += 1) {
            const sx = @as(usize, sub.x) + rx;
            const raw = readCpuSampleRgba(cpu, cs, s0, s1, sx, sy);
            const lin = mapColorToPipeline(.{ raw[0], raw[1], raw[2] }, cs, pipeline, false);
            const out_off = (ry * @as(usize, sub.w) + rx) * 8;
            const r16: u16 = @bitCast(@as(f16, @floatCast(lin[0])));
            const g16: u16 = @bitCast(@as(f16, @floatCast(lin[1])));
            const b16: u16 = @bitCast(@as(f16, @floatCast(lin[2])));
            const a16: u16 = @bitCast(@as(f16, @floatCast(std.math.clamp(raw[3], 0.0, 1.0))));
            std.mem.writeInt(u16, dst_bytes[out_off + 0 ..][0..2], r16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 2 ..][0..2], g16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 4 ..][0..2], b16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 6 ..][0..2], a16, .little);
        }
    }
    return true;
}

/// Clamp normalized `(u, v)` within `rect` inset by `inset_px` texels to prevent seam bleed on split alpha frames.
pub inline fn clampSplitUv(u: f32, v: f32, rect: geom.Rect, tex_w: u32, tex_h: u32, inset_px: f32) [2]f32 {
    const fw: f32 = @floatFromInt(@max(tex_w, 1));
    const fh: f32 = @floatFromInt(@max(tex_h, 1));
    const hx = @min(inset_px / fw, rect.w * 0.5);
    const hy = @min(inset_px / fh, rect.h * 0.5);
    return .{
        std.math.clamp(rect.x + u * rect.w, rect.x + hx, rect.x + rect.w - hx),
        std.math.clamp(rect.y + v * rect.h, rect.y + hy, rect.y + rect.h - hy),
    };
}

pub fn computeAlphaOutputSize(
    frame_w: u32,
    frame_h: u32,
    layout: geom.ExternalAlphaLayout,
    rgb_rect: geom.Rect,
) struct { w: u32, h: u32 } {
    if (frame_w == 0 or frame_h == 0) return .{ .w = 0, .h = 0 };
    if (!layout.isSplit()) return .{ .w = frame_w, .h = frame_h };
    const fw: f32 = @floatFromInt(frame_w);
    const fh: f32 = @floatFromInt(frame_h);
    const ow: u32 = @min(frame_w, @max(@as(u32, 1), @as(u32, @intFromFloat(@round(rgb_rect.w * fw)))));
    const oh: u32 = @min(frame_h, @max(@as(u32, 1), @as(u32, @intFromFloat(@round(rgb_rect.h * fh)))));
    return .{ .w = ow, .h = oh };
}

inline fn readCpuAlphaSample(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    s0: usize,
    w: u32,
    h: u32,
    u: f32,
    v: f32,
) f32 {
    const fx = std.math.clamp(u * @as(f32, @floatFromInt(w)) - 0.5, 0.0, @as(f32, @floatFromInt(w - 1)));
    const fy = std.math.clamp(v * @as(f32, @floatFromInt(h)) - 0.5, 0.0, @as(f32, @floatFromInt(h - 1)));
    const ix: usize = @intFromFloat(@round(fx));
    const iy: usize = @intFromFloat(@round(fy));
    const full_range = cs.range == .full;
    return switch (cpu.format) {
        .rgba8 => @as(f32, @floatFromInt(cpu.planes[0][iy * s0 + ix * 4])) / 255.0,
        .bgra8 => @as(f32, @floatFromInt(cpu.planes[0][iy * s0 + ix * 4 + 2])) / 255.0,
        .rgba16f => blk: {
            const p = cpu.planes[0][iy * s0 + ix * 8 ..];
            const r16: f16 = @bitCast(std.mem.readInt(u16, p[0..2], .little));
            const rf: f32 = r16;
            break :blk if (std.math.isFinite(rf)) std.math.clamp(rf, 0.0, 1.0) else 0.0;
        },
        .nv12 => blk: {
            const y_raw = @as(f32, @floatFromInt(cpu.planes[0][iy * s0 + ix])) / 255.0;
            const y_val = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            break :blk std.math.clamp(y_val, 0.0, 1.0);
        },
        .p010 => blk: {
            const yb = cpu.planes[0][iy * s0 + ix * 2 ..];
            const y10: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, yb[0..2], .little))) / 64.0;
            const y_val = if (!full_range) (y10 - 64.0) / 876.0 else y10 / 1023.0;
            break :blk std.math.clamp(y_val, 0.0, 1.0);
        },
    };
}

inline fn readCpuRgbSampleBilinear(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    s0: usize,
    s1: usize,
    w: u32,
    h: u32,
    u: f32,
    v: f32,
    u_chroma: f32,
    v_chroma: f32,
) [4]f32 {
    const fw: f32 = @floatFromInt(w);
    const fh: f32 = @floatFromInt(h);
    const px = std.math.clamp(u * fw - 0.5, 0.0, fw - 1.0);
    const py = std.math.clamp(v * fh - 0.5, 0.0, fh - 1.0);
    const x0: usize = @intFromFloat(@floor(px));
    const y0: usize = @intFromFloat(@floor(py));
    const x1 = @min(x0 + 1, w - 1);
    const y1 = @min(y0 + 1, h - 1);
    const fx = px - @as(f32, @floatFromInt(x0));
    const fy = py - @as(f32, @floatFromInt(y0));
    switch (cpu.format) {
        .rgba8, .bgra8, .rgba16f => {
            const c00 = readCpuSampleRgba(cpu, cs, s0, s1, x0, y0);
            const c10 = readCpuSampleRgba(cpu, cs, s0, s1, x1, y0);
            const c01 = readCpuSampleRgba(cpu, cs, s0, s1, x0, y1);
            const c11 = readCpuSampleRgba(cpu, cs, s0, s1, x1, y1);
            const w00 = (1.0 - fx) * (1.0 - fy);
            const w10 = fx * (1.0 - fy);
            const w01 = (1.0 - fx) * fy;
            const w11 = fx * fy;
            return .{
                c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
                c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
            };
        },
        .nv12, .p010 => {
            const uv_w: usize = (w + 1) / 2;
            const uv_h: usize = (h + 1) / 2;
            const cx = std.math.clamp(u_chroma * @as(f32, @floatFromInt(uv_w)) - 0.5, 0.0, @as(f32, @floatFromInt(uv_w - 1)));
            const cy = std.math.clamp(v_chroma * @as(f32, @floatFromInt(uv_h)) - 0.5, 0.0, @as(f32, @floatFromInt(uv_h - 1)));
            const cx0: usize = @intFromFloat(@floor(cx));
            const cy0: usize = @intFromFloat(@floor(cy));
            const cx1 = @min(cx0 + 1, uv_w - 1);
            const cy1 = @min(cy0 + 1, uv_h - 1);
            const cfx = cx - @as(f32, @floatFromInt(cx0));
            const cfy = cy - @as(f32, @floatFromInt(cy0));
            const w00 = (1.0 - fx) * (1.0 - fy);
            const w10 = fx * (1.0 - fy);
            const w01 = (1.0 - fx) * fy;
            const w11 = fx * fy;
            const cw00 = (1.0 - cfx) * (1.0 - cfy);
            const cw10 = cfx * (1.0 - cfy);
            const cw01 = (1.0 - cfx) * cfy;
            const cw11 = cfx * cfy;
            const full_range = cs.range == .full;
            if (cpu.format == .nv12) {
                const y00 = @as(f32, @floatFromInt(cpu.planes[0][y0 * s0 + x0])) / 255.0;
                const y10 = @as(f32, @floatFromInt(cpu.planes[0][y0 * s0 + x1])) / 255.0;
                const y01 = @as(f32, @floatFromInt(cpu.planes[0][y1 * s0 + x0])) / 255.0;
                const y11 = @as(f32, @floatFromInt(cpu.planes[0][y1 * s0 + x1])) / 255.0;
                const y_raw = y00 * w00 + y10 * w10 + y01 * w01 + y11 * w11;
                const p00 = cpu.planes[1][cy0 * s1 + cx0 * 2 ..];
                const p10 = cpu.planes[1][cy0 * s1 + cx1 * 2 ..];
                const p01 = cpu.planes[1][cy1 * s1 + cx0 * 2 ..];
                const p11 = cpu.planes[1][cy1 * s1 + cx1 * 2 ..];
                const u_raw = (@as(f32, @floatFromInt(p00[0])) * cw00 + @as(f32, @floatFromInt(p10[0])) * cw10 +
                    @as(f32, @floatFromInt(p01[0])) * cw01 + @as(f32, @floatFromInt(p11[0])) * cw11) / 255.0;
                const v_raw = (@as(f32, @floatFromInt(p00[1])) * cw00 + @as(f32, @floatFromInt(p10[1])) * cw10 +
                    @as(f32, @floatFromInt(p01[1])) * cw01 + @as(f32, @floatFromInt(p11[1])) * cw11) / 255.0;
                const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
                const cb: f32 = if (!full_range) (u_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (u_raw - (128.0 / 255.0));
                const cr: f32 = if (!full_range) (v_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (v_raw - (128.0 / 255.0));
                const rgb = yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
                return .{ rgb[0], rgb[1], rgb[2], 1.0 };
            } else {
                const y00: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, cpu.planes[0][y0 * s0 + x0 * 2 ..][0..2], .little))) / 64.0;
                const y10: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, cpu.planes[0][y0 * s0 + x1 * 2 ..][0..2], .little))) / 64.0;
                const y01: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, cpu.planes[0][y1 * s0 + x0 * 2 ..][0..2], .little))) / 64.0;
                const y11: f32 = @as(f32, @floatFromInt(std.mem.readInt(u16, cpu.planes[0][y1 * s0 + x1 * 2 ..][0..2], .little))) / 64.0;
                const y10_v = y00 * w00 + y10 * w10 + y01 * w01 + y11 * w11;
                const p00 = cpu.planes[1][cy0 * s1 + cx0 * 4 ..];
                const p10 = cpu.planes[1][cy0 * s1 + cx1 * 4 ..];
                const p01 = cpu.planes[1][cy1 * s1 + cx0 * 4 ..];
                const p11 = cpu.planes[1][cy1 * s1 + cx1 * 4 ..];
                const cb10 = (@as(f32, @floatFromInt(std.mem.readInt(u16, p00[0..2], .little))) * cw00 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p10[0..2], .little))) * cw10 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p01[0..2], .little))) * cw01 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p11[0..2], .little))) * cw11) / 64.0;
                const cr10 = (@as(f32, @floatFromInt(std.mem.readInt(u16, p00[2..4], .little))) * cw00 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p10[2..4], .little))) * cw10 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p01[2..4], .little))) * cw01 +
                    @as(f32, @floatFromInt(std.mem.readInt(u16, p11[2..4], .little))) * cw11) / 64.0;
                const y_val: f32 = if (!full_range) (y10_v - 64.0) / 876.0 else y10_v / 1023.0;
                const cb: f32 = if (!full_range) (cb10 - 512.0) / 896.0 else (cb10 - 512.0) / 1023.0;
                const cr: f32 = if (!full_range) (cr10 - 512.0) / 896.0 else (cr10 - 512.0) / 1023.0;
                const rgb = yuvToNonlinearRgb(y_val, cb, cr, cs.matrix);
                return .{ rgb[0], rgb[1], rgb[2], 1.0 };
            }
        },
    }
}

/// Stage CPU planes with `ExternalAlphaLayout` into tightly-packed **premultiplied** RGBA8.
pub fn stageCpuPlanesWithAlphaToPremulRgba(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    w: u32,
    h: u32,
    layout: geom.ExternalAlphaLayout,
    rgb_rect: geom.Rect,
    alpha_rect: geom.Rect,
    out_w: u32,
    out_h: u32,
    dst_rgba: []u8,
) bool {
    if (out_w == 0 or out_h == 0) return false;
    var s0: usize = 0;
    var s1: usize = 0;
    if (!validatePlanes(cpu, w, h, &s0, &s1)) return false;
    const row_bytes = std.math.mul(usize, out_w, 4) catch return false;
    const total = std.math.mul(usize, row_bytes, out_h) catch return false;
    if (dst_rgba.len < total) return false;

    const is_split = layout.isSplit();
    const is_passthrough = (cs.primaries == .bt709 or cs.primaries == .bt601) and
        cs.transfer == .srgb and pipeline.isDefaultSrgb();
    var oy: usize = 0;
    while (oy < out_h) : (oy += 1) {
        const v = (@as(f32, @floatFromInt(oy)) + 0.5) / @as(f32, @floatFromInt(out_h));
        var ox: usize = 0;
        while (ox < out_w) : (ox += 1) {
            const u = (@as(f32, @floatFromInt(ox)) + 0.5) / @as(f32, @floatFromInt(out_w));
            const out_off = oy * row_bytes + ox * 4;
            if (layout == .premul_rgba) {
                const ix: usize = @min(@as(usize, @intFromFloat(@round(u * @as(f32, @floatFromInt(w)) - 0.5))), w - 1);
                const iy: usize = @min(@as(usize, @intFromFloat(@round(v * @as(f32, @floatFromInt(h)) - 0.5))), h - 1);
                const raw = readCpuSampleRgba(cpu, cs, s0, s1, ix, iy);
                const a = std.math.clamp(raw[3], 0.0, 1.0);
                if (is_passthrough) {
                    dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(raw[0], 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(raw[1], 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(raw[2], 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 3] = @intFromFloat(@round(a * 255.0));
                } else {
                    const straight: [3]f32 = if (a > 1e-5) .{ raw[0] / a, raw[1] / a, raw[2] / a } else .{ 0, 0, 0 };
                    const mapped = mapColorToPipeline(straight, cs, pipeline, true);
                    dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(mapped[0] * a, 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(mapped[1] * a, 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(mapped[2] * a, 0.0, 1.0) * 255.0));
                    dst_rgba[out_off + 3] = @intFromFloat(@round(a * 255.0));
                }
                continue;
            }
            const uv_rgb = if (is_split) clampSplitUv(u, v, rgb_rect, w, h, 0.5) else [2]f32{ u, v };
            const uv_chroma = if (is_split) clampSplitUv(u, v, rgb_rect, w, h, 1.0) else uv_rgb;
            const raw = readCpuRgbSampleBilinear(cpu, cs, s0, s1, w, h, uv_rgb[0], uv_rgb[1], uv_chroma[0], uv_chroma[1]);
            const mapped = mapColorToPipeline(.{ raw[0], raw[1], raw[2] }, cs, pipeline, true);
            const a: f32 = if (is_split) blk: {
                const uv_a = clampSplitUv(u, v, alpha_rect, w, h, 0.5);
                break :blk readCpuAlphaSample(cpu, cs, s0, w, h, uv_a[0], uv_a[1]);
            } else if (layout == .straight_rgba)
                std.math.clamp(raw[3], 0.0, 1.0)
            else
                1.0;
            dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(mapped[0] * a, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(mapped[1] * a, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(mapped[2] * a, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 3] = @intFromFloat(@round(a * 255.0));
        }
    }
    return true;
}

/// Stage CPU planes with `ExternalAlphaLayout` into tightly-packed **premultiplied** linear RGBA16F.
pub fn stageCpuPlanesWithAlphaToPremulRgba16f(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    w: u32,
    h: u32,
    layout: geom.ExternalAlphaLayout,
    rgb_rect: geom.Rect,
    alpha_rect: geom.Rect,
    out_w: u32,
    out_h: u32,
    dst_bytes: []u8,
) bool {
    if (out_w == 0 or out_h == 0) return false;
    var s0: usize = 0;
    var s1: usize = 0;
    if (!validatePlanes(cpu, w, h, &s0, &s1)) return false;
    const row_bytes = std.math.mul(usize, out_w, 8) catch return false;
    const total = std.math.mul(usize, row_bytes, out_h) catch return false;
    if (dst_bytes.len < total) return false;

    const is_split = layout.isSplit();
    var oy: usize = 0;
    while (oy < out_h) : (oy += 1) {
        const v = (@as(f32, @floatFromInt(oy)) + 0.5) / @as(f32, @floatFromInt(out_h));
        var ox: usize = 0;
        while (ox < out_w) : (ox += 1) {
            const u = (@as(f32, @floatFromInt(ox)) + 0.5) / @as(f32, @floatFromInt(out_w));
            const out_off = oy * row_bytes + ox * 8;
            var lin: [3]f32 = undefined;
            var a: f32 = 1.0;
            if (layout == .premul_rgba) {
                const ix: usize = @min(@as(usize, @intFromFloat(@round(u * @as(f32, @floatFromInt(w)) - 0.5))), w - 1);
                const iy: usize = @min(@as(usize, @intFromFloat(@round(v * @as(f32, @floatFromInt(h)) - 0.5))), h - 1);
                const raw = readCpuSampleRgba(cpu, cs, s0, s1, ix, iy);
                a = std.math.clamp(raw[3], 0.0, 1.0);
                const straight: [3]f32 = if (a > 1e-5) .{ raw[0] / a, raw[1] / a, raw[2] / a } else .{ 0, 0, 0 };
                lin = mapColorToPipeline(straight, cs, pipeline, false);
            } else {
                const uv_rgb = if (is_split) clampSplitUv(u, v, rgb_rect, w, h, 0.5) else [2]f32{ u, v };
                const uv_chroma = if (is_split) clampSplitUv(u, v, rgb_rect, w, h, 1.0) else uv_rgb;
                const raw = readCpuRgbSampleBilinear(cpu, cs, s0, s1, w, h, uv_rgb[0], uv_rgb[1], uv_chroma[0], uv_chroma[1]);
                lin = mapColorToPipeline(.{ raw[0], raw[1], raw[2] }, cs, pipeline, false);
                a = if (is_split) blk: {
                    const uv_a = clampSplitUv(u, v, alpha_rect, w, h, 0.5);
                    break :blk readCpuAlphaSample(cpu, cs, s0, w, h, uv_a[0], uv_a[1]);
                } else if (layout == .straight_rgba)
                    std.math.clamp(raw[3], 0.0, 1.0)
                else
                    1.0;
            }
            const r16: u16 = @bitCast(@as(f16, @floatCast(lin[0] * a)));
            const g16: u16 = @bitCast(@as(f16, @floatCast(lin[1] * a)));
            const b16: u16 = @bitCast(@as(f16, @floatCast(lin[2] * a)));
            const a16: u16 = @bitCast(@as(f16, @floatCast(a)));
            std.mem.writeInt(u16, dst_bytes[out_off + 0 ..][0..2], r16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 2 ..][0..2], g16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 4 ..][0..2], b16, .little);
            std.mem.writeInt(u16, dst_bytes[out_off + 6 ..][0..2], a16, .little);
        }
    }
    return true;
}

/// Post-process an already-staged full-frame RGBA8/RGBA16F buffer (from DXGI/DMA-BUF/AHB readback)
/// into premultiplied RGBA8/RGBA16F using `layout`, `rgb_rect`, and `alpha_rect`.
pub fn combineStagedRgbaWithAlphaToPremul(
    src_bytes: []const u8,
    src_w: u32,
    src_h: u32,
    is_f16: bool,
    layout: geom.ExternalAlphaLayout,
    rgb_rect: geom.Rect,
    alpha_rect: geom.Rect,
    out_w: u32,
    out_h: u32,
    dst_bytes: []u8,
) bool {
    if (src_w == 0 or src_h == 0 or out_w == 0 or out_h == 0) return false;
    const bpp: u32 = if (is_f16) 8 else 4;
    const src_stride = std.math.mul(usize, src_w, bpp) catch return false;
    const src_total = std.math.mul(usize, src_stride, src_h) catch return false;
    const dst_stride = std.math.mul(usize, out_w, bpp) catch return false;
    const dst_total = std.math.mul(usize, dst_stride, out_h) catch return false;
    if (src_bytes.len < src_total or dst_bytes.len < dst_total) return false;

    const cpu = ext.CpuPlanes{
        .format = if (is_f16) .rgba16f else .rgba8,
        .planes = .{ src_bytes[0..src_total], &.{} },
        .strides = .{ @intCast(src_stride), 0 },
    };
    const is_split = layout.isSplit();
    var oy: usize = 0;
    while (oy < out_h) : (oy += 1) {
        const v = (@as(f32, @floatFromInt(oy)) + 0.5) / @as(f32, @floatFromInt(out_h));
        var ox: usize = 0;
        while (ox < out_w) : (ox += 1) {
            const u = (@as(f32, @floatFromInt(ox)) + 0.5) / @as(f32, @floatFromInt(out_w));
            const out_off = oy * dst_stride + ox * bpp;
            const uv_rgb = if (is_split) clampSplitUv(u, v, rgb_rect, src_w, src_h, 0.5) else [2]f32{ u, v };
            const raw = readCpuRgbSampleBilinear(cpu, geom.ColorSpace.srgb, src_stride, 0, src_w, src_h, uv_rgb[0], uv_rgb[1], uv_rgb[0], uv_rgb[1]);
            const a: f32 = if (is_split) blk: {
                const uv_a = clampSplitUv(u, v, alpha_rect, src_w, src_h, 0.5);
                break :blk readCpuAlphaSample(cpu, geom.ColorSpace.srgb, src_stride, src_w, src_h, uv_a[0], uv_a[1]);
            } else std.math.clamp(raw[3], 0.0, 1.0);
            const mul: f32 = if (layout == .premul_rgba) 1.0 else a;
            if (is_f16) {
                const r16: u16 = @bitCast(@as(f16, @floatCast(raw[0] * mul)));
                const g16: u16 = @bitCast(@as(f16, @floatCast(raw[1] * mul)));
                const b16: u16 = @bitCast(@as(f16, @floatCast(raw[2] * mul)));
                const a16: u16 = @bitCast(@as(f16, @floatCast(a)));
                std.mem.writeInt(u16, dst_bytes[out_off + 0 ..][0..2], r16, .little);
                std.mem.writeInt(u16, dst_bytes[out_off + 2 ..][0..2], g16, .little);
                std.mem.writeInt(u16, dst_bytes[out_off + 4 ..][0..2], b16, .little);
                std.mem.writeInt(u16, dst_bytes[out_off + 6 ..][0..2], a16, .little);
            } else {
                dst_bytes[out_off + 0] = @intFromFloat(@round(std.math.clamp(raw[0] * mul, 0.0, 1.0) * 255.0));
                dst_bytes[out_off + 1] = @intFromFloat(@round(std.math.clamp(raw[1] * mul, 0.0, 1.0) * 255.0));
                dst_bytes[out_off + 2] = @intFromFloat(@round(std.math.clamp(raw[2] * mul, 0.0, 1.0) * 255.0));
                dst_bytes[out_off + 3] = @intFromFloat(@round(a * 255.0));
            }
        }
    }
    return true;
}

test "stageCpuPlanesToRgba & Rgba16f convert RGBA8, BGRA8, NV12, 10-bit P010 BT.2020 PQ/HLG, and RGBA16F" {
    const bgra = [_]u8{ 10, 20, 30, 255 };
    var out: [4]u8 = undefined;
    try std.testing.expect(stageCpuPlanesToRgba(
        .{ .planes = .{ &bgra, &.{} }, .strides = .{ 4, 0 }, .format = .bgra8 },
        .{},
        1,
        1,
        &out,
    ));
    try std.testing.expectEqual([4]u8{ 30, 20, 10, 255 }, out);

    // 10-bit P010 neutral 1000-nit HDR PQ pixel (PQ(1000/10000) ~ 0.7518 -> Y10 = round(64 + 0.7518 * 876) = 723, Cb10=512, Cr10=512)
    var y_p010: [2 * 2 * 2]u8 = undefined;
    var uv_p010: [1 * 1 * 4]u8 = undefined;
    const y_raw: u16 = 723 << 6;
    const c_raw: u16 = 512 << 6;
    for (0..4) |i| {
        std.mem.writeInt(u16, y_p010[i * 2 ..][0..2], y_raw, .little);
    }
    std.mem.writeInt(u16, uv_p010[0..2], c_raw, .little);
    std.mem.writeInt(u16, uv_p010[2..4], c_raw, .little);

    const p010_planes = ext.CpuPlanes{
        .planes = .{ &y_p010, &uv_p010 },
        .strides = .{ 4, 4 },
        .format = .p010,
    };

    // Staged to SDR sRGB: tone-mapped 1000-nit neutral highlight -> ~253/255 without clipping midtones.
    var sdr_out: [2 * 2 * 4]u8 = undefined;
    try std.testing.expect(convertP010ToRgbaCpu(p010_planes, geom.ColorSpace.bt2020_pq, 2, 2, &sdr_out));
    try std.testing.expect(sdr_out[0] >= 250 and sdr_out[3] == 255);
    try std.testing.expectEqual(sdr_out[0], sdr_out[1]);
    try std.testing.expectEqual(sdr_out[1], sdr_out[2]);

    // Staged to HDR linear RGBA16F (extended_linear_srgb): preserves unclipped ~4.93x SDR white headroom!
    var hdr_f16: [2 * 2 * 8]u8 = undefined;
    try std.testing.expect(stageCpuSubRectToRgba16f(
        p010_planes,
        geom.ColorSpace.bt2020_pq,
        geom.ColorPipeline.extended_linear_srgb,
        2,
        2,
        .{ .x = 0, .y = 0, .w = 2, .h = 2 },
        &hdr_f16,
    ));
    const r_lin: f32 = @as(f16, @bitCast(std.mem.readInt(u16, hdr_f16[0..2], .little)));
    try std.testing.expect(r_lin > 4.7 and r_lin < 5.2);
}

test "stageCpuPlanesWithAlphaToPremulRgba supports all alpha layouts, custom rects, NV12, and prevents seam bleed" {
    // 4x2 RGBA8: left 2x2 bright green (0,255,0,255), right 2x2 alpha=128 gray (128,128,128,255).
    var sbs = [_]u8{
        0, 255, 0, 255, 0, 255, 0, 255, 128, 128, 128, 255, 128, 128, 128, 255,
        0, 255, 0, 255, 0, 255, 0, 255, 128, 128, 128, 255, 128, 128, 128, 255,
    };
    const cpu_sbs = ext.CpuPlanes{ .format = .rgba8, .planes = .{ &sbs, &.{} }, .strides = .{ 16, 0 } };
    const rects_lr = geom.ExternalAlphaLayout.rgb_left_alpha_right.resolveRects(null, null);
    var out_lr: [2 * 2 * 4]u8 = undefined;
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(
        cpu_sbs,
        geom.ColorSpace.srgb,
        .{},
        4,
        2,
        .rgb_left_alpha_right,
        rects_lr.rgb,
        rects_lr.alpha,
        2,
        2,
        &out_lr,
    ));
    // Must have zero red bleed from right half into left green edge, and premul green ~ 128.
    try std.testing.expectEqual(@as(u8, 0), out_lr[0]);
    try std.testing.expect(out_lr[1] >= 127 and out_lr[1] <= 129);
    try std.testing.expectEqual(@as(u8, 0), out_lr[2]);
    try std.testing.expectEqual(@as(u8, 128), out_lr[3]);

    // alpha_left_rgb_right swaps halves -> RGB comes from gray (128), alpha from R=0 on left.
    const rects_alr = geom.ExternalAlphaLayout.alpha_left_rgb_right.resolveRects(null, null);
    var out_alr: [2 * 2 * 4]u8 = undefined;
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(
        cpu_sbs,
        geom.ColorSpace.srgb,
        .{},
        4,
        2,
        .alpha_left_rgb_right,
        rects_alr.rgb,
        rects_alr.alpha,
        2,
        2,
        &out_alr,
    ));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, out_alr[0..4].*);

    // Top-bottom 2x4: top red (255,0,0,255), bottom alpha=255 white.
    var tb = [_]u8{
        255, 0,   0,   255, 255, 0,   0,   255,
        255, 0,   0,   255, 255, 0,   0,   255,
        255, 255, 255, 255, 255, 255, 255, 255,
        64,  64,  64,  255, 64,  64,  64,  255,
    };
    const cpu_tb = ext.CpuPlanes{ .format = .rgba8, .planes = .{ &tb, &.{} }, .strides = .{ 8, 0 } };
    const rects_tb = geom.ExternalAlphaLayout.rgb_top_alpha_bottom.resolveRects(null, null);
    var out_tb: [2 * 2 * 4]u8 = undefined;
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(
        cpu_tb,
        geom.ColorSpace.srgb,
        .{},
        2,
        4,
        .rgb_top_alpha_bottom,
        rects_tb.rgb,
        rects_tb.alpha,
        2,
        2,
        &out_tb,
    ));
    try std.testing.expectEqual([4]u8{ 255, 0, 0, 255 }, out_tb[0..4].*);
    try std.testing.expectEqual([4]u8{ 64, 0, 0, 64 }, out_tb[8..12].*);

    // Straight vs Premul RGBA.
    const sp = [_]u8{ 200, 100, 50, 128 };
    const cpu_sp = ext.CpuPlanes{ .format = .rgba8, .planes = .{ &sp, &.{} }, .strides = .{ 4, 0 } };
    var out_straight: [4]u8 = undefined;
    var out_premul: [4]u8 = undefined;
    const unit = geom.Rect{ .x = 0, .y = 0, .w = 1, .h = 1 };
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(cpu_sp, geom.ColorSpace.srgb, .{}, 1, 1, .straight_rgba, unit, unit, 1, 1, &out_straight));
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(cpu_sp, geom.ColorSpace.srgb, .{}, 1, 1, .premul_rgba, unit, unit, 1, 1, &out_premul));
    try std.testing.expect(out_straight[0] >= 99 and out_straight[0] <= 101 and out_straight[3] == 128);
    try std.testing.expectEqual(sp, out_premul);

    // NV12 limited-range: left 2x2 white (Y=235,UV=128), right 2x2 alpha ~0.5 (Y=126).
    const y_nv12 = [_]u8{
        235, 235, 126, 126,
        235, 235, 126, 126,
    };
    const uv_nv12 = [_]u8{ 128, 128, 128, 128 };
    const cpu_nv12 = ext.CpuPlanes{ .format = .nv12, .planes = .{ &y_nv12, &uv_nv12 }, .strides = .{ 4, 4 } };
    var out_nv12: [2 * 2 * 4]u8 = undefined;
    try std.testing.expect(stageCpuPlanesWithAlphaToPremulRgba(
        cpu_nv12,
        geom.ColorSpace.bt709,
        .{},
        4,
        2,
        .rgb_left_alpha_right,
        rects_lr.rgb,
        rects_lr.alpha,
        2,
        2,
        &out_nv12,
    ));
    try std.testing.expect(out_nv12[3] >= 126 and out_nv12[3] <= 130);
    try std.testing.expect(out_nv12[0] >= 126 and out_nv12[0] <= 130);

    // Custom VAP-like normalized rects on combined RGBA8.
    var out_comb: [4]u8 = undefined;
    const custom_rgb = geom.Rect{ .x = 0.0, .y = 0.0, .w = 0.25, .h = 1.0 };
    const custom_alpha = geom.Rect{ .x = 0.5, .y = 0.0, .w = 0.25, .h = 1.0 };
    const resolved = geom.ExternalAlphaLayout.rgb_left_alpha_right.resolveRects(custom_rgb, custom_alpha);
    try std.testing.expect(combineStagedRgbaWithAlphaToPremul(&sbs, 4, 2, false, .rgb_left_alpha_right, resolved.rgb, resolved.alpha, 1, 1, &out_comb));
    try std.testing.expect(out_comb[1] >= 127 and out_comb[1] <= 129 and out_comb[3] == 128);
}

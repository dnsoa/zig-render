//! Shared CPU pixel-format conversion utilities (NV12 / BGRA8 / RGBA8).
//!
//! Single source of truth shared across Impeller, Native GPU, and Software backends.

const std = @import("std");
const geom = @import("geom.zig");
const ext = @import("external_texture.zig");

/// Convert CPU bi-planar 4:2:0 `NV12` (BT.601 or BT.709, limited or full range)
/// into tightly-packed RGBA8 (`dst_rgba.len >= w * h * 4`).
pub fn convertNv12ToRgbaCpu(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    if (cpu.planes[0].len == 0 or cpu.planes[1].len == 0 or w == 0 or h == 0) return false;
    const s0: usize = if (cpu.strides[0] >= w) cpu.strides[0] else w;
    const uv_w: usize = (w + 1) / 2;
    const s1: usize = if (cpu.strides[1] >= uv_w * 2) cpu.strides[1] else uv_w * 2;
    if (cpu.planes[0].len < s0 * (h - 1) + w) return false;
    const uv_h: usize = (h + 1) / 2;
    if (cpu.planes[1].len < s1 * (uv_h - 1) + uv_w * 2) return false;
    const out_need = std.math.mul(usize, std.math.mul(usize, w, h) catch return false, 4) catch return false;
    if (dst_rgba.len < out_need) return false;

    const full_range = cs.range == .full;
    const bt601 = cs.matrix == .bt601;

    var y_idx: usize = 0;
    while (y_idx < h) : (y_idx += 1) {
        const y_row = cpu.planes[0][y_idx * s0 ..];
        const uv_row = cpu.planes[1][(y_idx / 2) * s1 ..];
        var x_idx: usize = 0;
        while (x_idx < w) : (x_idx += 1) {
            const y_raw: f32 = @as(f32, @floatFromInt(y_row[x_idx])) / 255.0;
            const u_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2])) / 255.0;
            const v_raw: f32 = @as(f32, @floatFromInt(uv_row[(x_idx / 2) * 2 + 1])) / 255.0;

            const y_val: f32 = if (!full_range) (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) else y_raw;
            const cb: f32 = if (!full_range) (u_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (u_raw - (128.0 / 255.0));
            const cr: f32 = if (!full_range) (v_raw - (128.0 / 255.0)) * (255.0 / 224.0) else (v_raw - (128.0 / 255.0));

            const rf = if (bt601) y_val + 1.402 * cr else y_val + 1.5748 * cr;
            const gf = if (bt601) y_val - 0.344136 * cb - 0.714136 * cr else y_val - 0.187324 * cb - 0.468124 * cr;
            const bf = if (bt601) y_val + 1.772 * cb else y_val + 1.8556 * cb;

            const out_off = (y_idx * w + x_idx) * 4;
            dst_rgba[out_off + 0] = @intFromFloat(@round(std.math.clamp(rf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 1] = @intFromFloat(@round(std.math.clamp(gf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 2] = @intFromFloat(@round(std.math.clamp(bf, 0.0, 1.0) * 255.0));
            dst_rgba[out_off + 3] = 255;
        }
    }
    return true;
}

/// Convert any CPU `CpuPlanes` (`rgba8`, `bgra8`, `nv12`) into tightly-packed RGBA8.
pub fn stageCpuPlanesToRgba(
    cpu: ext.CpuPlanes,
    cs: geom.ColorSpace,
    w: u32,
    h: u32,
    dst_rgba: []u8,
) bool {
    if (w == 0 or h == 0) return false;
    const row_bytes = std.math.mul(usize, w, 4) catch return false;
    const total_bytes = std.math.mul(usize, row_bytes, h) catch return false;
    if (dst_rgba.len < total_bytes) return false;

    switch (cpu.format) {
        .rgba8 => {
            const stride: usize = if (cpu.strides[0] >= row_bytes) cpu.strides[0] else row_bytes;
            if (cpu.planes[0].len < stride * (h - 1) + row_bytes) return false;
            var row: usize = 0;
            while (row < h) : (row += 1) {
                @memcpy(
                    dst_rgba[row * row_bytes ..][0..row_bytes],
                    cpu.planes[0][row * stride ..][0..row_bytes],
                );
            }
            return true;
        },
        .bgra8 => {
            const stride: usize = if (cpu.strides[0] >= row_bytes) cpu.strides[0] else row_bytes;
            if (cpu.planes[0].len < stride * (h - 1) + row_bytes) return false;
            var row: usize = 0;
            while (row < h) : (row += 1) {
                const s_row = cpu.planes[0][row * stride ..];
                const d_row = dst_rgba[row * row_bytes ..];
                var x: usize = 0;
                while (x < w) : (x += 1) {
                    d_row[x * 4 + 0] = s_row[x * 4 + 2];
                    d_row[x * 4 + 1] = s_row[x * 4 + 1];
                    d_row[x * 4 + 2] = s_row[x * 4 + 0];
                    d_row[x * 4 + 3] = s_row[x * 4 + 3];
                }
            }
            return true;
        },
        .nv12 => return convertNv12ToRgbaCpu(cpu, cs, w, h, dst_rgba),
    }
}

test "stageCpuPlanesToRgba converts RGBA8, BGRA8, and NV12" {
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
}

//! Pure-Zig verifier comparing Impeller vs Native capture files emitted by
//! `impeller_vs_native_runner.zig`.

const std = @import("std");
const fmt = @import("compare_format");

const Threshold = struct {
    max_mae: f64,
    min_within_16: f64,
    bg_rgb: [3]u8,
    min_ink: u64 = 0,
    min_lines: f32 = 0,
    min_video_only: f32 = 0,
};

fn thresholdFor(scene_name: []const u8) Threshold {
    if (std.mem.eql(u8, scene_name, "box_shadow_and_backdrop_blur")) {
        return .{ .max_mae = 10.0, .min_within_16 = 85.0, .bg_rgb = .{ 239, 68, 68 } };
    }
    if (std.mem.eql(u8, scene_name, "rich_text_paragraph")) {
        return .{
            .max_mae = 25.0,
            .min_within_16 = 70.0,
            .bg_rgb = .{ 15, 23, 42 },
            .min_ink = 200,
            .min_lines = 2.0,
        };
    }
    if (std.mem.eql(u8, scene_name, "nv12_video_underlay_and_hud")) {
        return .{
            .max_mae = 4.0,
            .min_within_16 = 96.0,
            .bg_rgb = .{ 16, 32, 48 },
            .min_video_only = 1.0,
        };
    }
    if (std.mem.eql(u8, scene_name, "texture_quad_fit_modes")) {
        return .{
            .max_mae = 1.0,
            .min_within_16 = 99.0,
            .bg_rgb = .{ 15, 23, 42 },
        };
    }
    return .{ .max_mae = 4.0, .min_within_16 = 96.0, .bg_rgb = .{ 15, 23, 42 } };
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    _ = it.next();
    const imp_path = it.next() orelse return error.MissingArgs;
    const nat_path = it.next() orelse return error.MissingArgs;

    var imp = try fmt.readCapture(gpa, io, imp_path);
    defer imp.deinit(gpa);
    var nat = try fmt.readCapture(gpa, io, nat_path);
    defer nat.deinit(gpa);

    var out_buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &stdout.interface;

    if (imp.scenes.len != nat.scenes.len or imp.benches.len != nat.benches.len or imp.mems.len != nat.mems.len) {
        try out.print("ERROR: capture count mismatch (scenes {d} vs {d}, benches {d} vs {d}, mems {d} vs {d})\n", .{
            imp.scenes.len,
            nat.scenes.len,
            imp.benches.len,
            nat.benches.len,
            imp.mems.len,
            nat.mems.len,
        });
        try out.flush();
        return error.CaptureMismatch;
    }

    try out.print("\n=== Visual Parity ({s} vs {s}) ===\n", .{ imp.backend_name, nat.backend_name });
    try out.print("  {s:<30} {s:>9} {s:>7} {s:>7} {s:>5} {s:>8} {s:>8}  {s}\n", .{
        "scene", "size", "MAE", "RMSE", "max", "<=4(%)", "<=16(%)", "status",
    });

    var failures: usize = 0;
    for (imp.scenes, nat.scenes) |sa, sb| {
        if (!std.mem.eql(u8, sa.name, sb.name) or sa.width != sb.width or sa.height != sb.height) {
            try out.print("  ERROR: scene mismatch {s} ({d}x{d}) vs {s} ({d}x{d})\n", .{
                sa.name, sa.width, sa.height, sb.name, sb.width, sb.height,
            });
            failures += 1;
            continue;
        }
        const th = thresholdFor(sa.name);
        const diff = try fmt.compareRgba(sa.rgba, sb.rgba, th.bg_rgb);
        var ok = diff.mae <= th.max_mae and diff.pct_within_16 >= th.min_within_16;
        if (th.min_ink > 0) {
            ok = ok and diff.ink_pixels_a >= th.min_ink and diff.ink_pixels_b >= th.min_ink;
        }
        if (th.min_lines > 0) {
            ok = ok and sa.extra_meta[0] >= th.min_lines and sb.extra_meta[0] >= th.min_lines;
        }
        if (th.min_video_only > 0) {
            ok = ok and sa.extra_meta[0] >= th.min_video_only and sb.extra_meta[0] >= th.min_video_only;
        }
        if (!ok) failures += 1;

        var size_buf: [24]u8 = undefined;
        const size_str = try std.fmt.bufPrint(&size_buf, "{d}x{d}", .{ sa.width, sa.height });
        try out.print("  {s:<30} {s:>9} {d:>7.2} {d:>7.2} {d:>5} {d:>8.2} {d:>8.2}  {s}\n", .{
            sa.name,
            size_str,
            diff.mae,
            diff.rmse,
            diff.max_abs_diff,
            diff.pct_within_4,
            diff.pct_within_16,
            if (ok) "PASS" else "FAIL",
        });

        if (std.mem.eql(u8, sa.name, "rich_text_paragraph")) {
            try out.print("      text meta: lines {d:.0} vs {d:.0}, max_w {d:.1} vs {d:.1}, h {d:.1} vs {d:.1}, ink {d} vs {d}\n", .{
                sa.extra_meta[0],  sb.extra_meta[0],
                sa.extra_meta[1],  sb.extra_meta[1],
                sa.extra_meta[2],  sb.extra_meta[2],
                diff.ink_pixels_a, diff.ink_pixels_b,
            });
        } else if (std.mem.eql(u8, sa.name, "nv12_video_underlay_and_hud")) {
            try out.print("      video_only_frames: {d:.0} vs {d:.0}\n", .{ sa.extra_meta[0], sb.extra_meta[0] });
        }
    }

    try out.print("\n=== Performance Comparison ({s} vs {s}) ===\n", .{ imp.backend_name, nat.backend_name });
    try out.print("  {s:<32} {s:>14} {s:>14} {s:>12}\n", .{
        "benchmark", "impeller us/op", "native us/op", "imp/nat",
    });
    for (imp.benches, nat.benches) |ba, bb| {
        const a_us = ba.usPerOp();
        const b_us = bb.usPerOp();
        const ratio = if (b_us > 0) a_us / b_us else 0;
        try out.print("  {s:<32} {d:>14.2} {d:>14.2} {d:>11.2}x\n", .{ ba.name, a_us, b_us, ratio });
    }
    if (imp.mems.len > 0) {
        try out.print("\n=== Memory Footprint Comparison ({s} vs {s}, phys_footprint delta) ===\n", .{ imp.backend_name, nat.backend_name });
        try out.print("  {s:<28} {s:>11} {s:>11} {s:>11} {s:>11} {s:>10}\n", .{
            "workload", "imp idle MB", "nat idle MB", "imp peak MB", "nat peak MB", "nat/imp",
        });
        const mib: f64 = 1024.0 * 1024.0;
        for (imp.mems, nat.mems) |ma, mb| {
            const imp_idle = @as(f64, @floatFromInt(ma.idle_0fps_bytes)) / mib;
            const nat_idle = @as(f64, @floatFromInt(mb.idle_0fps_bytes)) / mib;
            const imp_peak = @as(f64, @floatFromInt(ma.peak_bytes)) / mib;
            const nat_peak = @as(f64, @floatFromInt(mb.peak_bytes)) / mib;
            const imp_steady = @as(f64, @floatFromInt(ma.steady_bytes)) / mib;
            const nat_steady = @as(f64, @floatFromInt(mb.steady_bytes)) / mib;
            const ratio = if (imp_idle > 0.01) nat_idle / imp_idle else 0.0;
            const idle_limit = imp_idle * 1.15 + 4.0;
            const steady_limit = imp_steady * 1.25 + 4.0;
            const mem_ok = (imp_idle == 0.0 or nat_idle <= idle_limit) and
                (imp_steady == 0.0 or nat_steady <= steady_limit);
            if (!mem_ok) failures += 1;
            const steady_ratio: f64 = if (imp_steady > 0.0) nat_steady / imp_steady else 0.0;
            try out.print("  {s:<28} {d:>11.2} {d:>11.2} {d:>11.2} {d:>11.2} {d:>9.2}x  {s}\n", .{
                ma.name, imp_idle, nat_idle, imp_peak, nat_peak, ratio, if (mem_ok) "PASS" else "FAIL",
            });
            try out.print("      steady (after 10 partial frames): imp {d:.2} MB vs nat {d:.2} MB ({d:.2}x)\n", .{
                imp_steady, nat_steady, steady_ratio,
            });
        }
    }
    try out.print("\n", .{});
    try out.flush();

    if (failures > 0) return error.ParityCheckFailed;
}

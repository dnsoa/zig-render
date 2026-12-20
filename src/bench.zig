//! Production performance benchmark suite for `zig-render`.
//!
//! Run with:
//!   zig build bench -Dbackend=native -Doptimize=ReleaseFast

const std = @import("std");
const builtin = @import("builtin");
const zr = @import("zig_render");

const is_apple_metal = zr.active_backend == .native and
    (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios);
const is_impeller_metal = zr.active_backend == .impeller and
    (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios);
const has_sw_engine = zr.active_backend == .native or zr.active_backend == .headless;

fn nowNs(io: std.Io) u64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@max(@as(i96, 0), ts.nanoseconds));
}

fn printStat(out: *std.Io.Writer, name: []const u8, iters: usize, total_ns: u64, extra: []const u8) !void {
    const us_per_iter = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(@max(iters, 1))) / 1000.0;
    try out.print("  {s:<32} {d:>8.2} us/op  ({d} iters)  {s}\n", .{ name, us_per_iter, iters, extra });
}

fn benchDamageAndPlan(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const viewport = zr.Rect{ .x = 0, .y = 0, .w = 1280, .h = 800 };
    var rec = zr.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRoundedRect(.{ .x = 0, .y = 0, .w = 120, .h = 40 }, zr.CornerRadii.all(8), zr.Color.hex(0x3B82F6));
    var card_dl = try rec.finish();
    defer card_dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var plan: zr.CompositePlan = .{};
    defer plan.deinit(gpa);

    const iters: usize = 2000;
    const t0 = nowNs(io);
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        tree.clear();
        const root = try tree.addRoot(gpa);
        var j: u32 = 0;
        while (j < 100) : (j += 1) {
            const col = j % 10;
            const row = j / 10;
            const x: f32 = @floatFromInt(col * 124);
            const y: f32 = @floatFromInt(row * 76);
            const dx: f32 = if (j == 42) @floatFromInt(i % 16) else 0.0;
            _ = try tree.addDisplayList(gpa, root, 100 + j, .{
                .dl = card_dl,
                .local_bounds = .{ .x = x + dx, .y = y, .w = 120, .h = 40 },
                .dl_gen = if (j == 42) @as(u32, @intCast(i + 1)) else 1,
            });
        }
        const dmg = try tracker.computeWithScale(gpa, &tree, viewport, 2.0);
        try plan.buildInto(gpa, &tree, dmg, viewport, 2.0);
    }
    const elapsed = nowNs(io) - t0;
    try printStat(out, "damage_and_plan_100layers", iters, elapsed, "100 layers, 1 dirty");
}

fn benchComplexPathCompile(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    const viewport = zr.Rect{ .x = 0, .y = 0, .w = 800, .h = 600 };
    var pb = zr.PathBuilder.init(gpa);
    defer pb.deinit();
    const segs: usize = 120;
    const cx: f32 = 400.0;
    const cy: f32 = 300.0;
    for (0..segs) |k| {
        const a0 = (@as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
        const a1 = (@as(f32, @floatFromInt(k + 1)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
        const am = (a0 + a1) * 0.5;
        const r0: f32 = 180.0 + 40.0 * @sin(a0 * 5.0);
        const r1: f32 = 180.0 + 40.0 * @sin(a1 * 5.0);
        const rm: f32 = 220.0 + 50.0 * @cos(am * 7.0);
        const p0 = zr.Point{ .x = cx + r0 * @cos(a0), .y = cy + r0 * @sin(a0) };
        const pm = zr.Point{ .x = cx + rm * @cos(am), .y = cy + rm * @sin(am) };
        const p1 = zr.Point{ .x = cx + r1 * @cos(a1), .y = cy + r1 * @sin(a1) };
        if (k == 0) try pb.moveTo(p0);
        try pb.quadraticTo(pm, p1);
    }
    try pb.close();
    var path = try pb.build();
    defer path.release();

    var rec = zr.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillPath(path, zr.Color.rgba(0.2, 0.7, 1.0, 0.9));
    try rec.strokePathStyled(path, zr.Color.rgba(1.0, 0.9, 0.2, 1.0), .{
        .width = 2.5,
        .dash = &.{ 8.0, 4.0 },
    });
    var dl = try rec.finish();
    defer dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try zr.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);

    var compiler = zr.native_2d.FrameCompiler.init(gpa);
    defer compiler.deinit();
    var glyph_atlas = zr.native_font.GlyphAtlas.init(gpa);
    defer glyph_atlas.deinit();
    var grad_atlas = zr.native_2d.GradientAtlas.init(gpa);
    defer grad_atlas.deinit();

    const Dummy = struct {
        fn ensureTex(_: *anyopaque, _: zr.Texture) ?*anyopaque {
            return null;
        }
        fn stageExt(_: *anyopaque, _: zr.ExternalFrame) ?[]const u8 {
            return null;
        }
    };
    const hooks = zr.native_2d.BackendHooks{
        .ctx = @ptrFromInt(0x10),
        .ensureTexture = Dummy.ensureTex,
        .stageExternalRgba = Dummy.stageExt,
    };

    const tile = zr.TileRects{
        .render_x = 0,
        .render_y = 0,
        .render_w = 800,
        .render_h = 600,
        .atlas_x = 0,
        .atlas_y = 0,
        .copy_x = 0,
        .copy_y = 0,
        .copy_w = 800,
        .copy_h = 600,
    };
    const iters: usize = 50;
    var last_verts: usize = 0;
    const t0 = nowNs(io);
    for (0..iters) |_| {
        compiler.reset();
        grad_atlas.resetForFrame();
        try compiler.compileTile(&plan, tile, 1, 1, null, &glyph_atlas, &grad_atlas, hooks);
        last_verts = compiler.verts.items.len;
    }
    const elapsed = nowNs(io) - t0;
    var extra_buf: [64]u8 = undefined;
    const extra = std.mem.print(&extra_buf, "verts={d}", .{last_verts}) catch "";
    try printStat(out, "complex_path_fill_and_dash", iters, elapsed, extra);
}

fn benchRichTextShape(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    var fonts = zr.FontContext.init(gpa);
    defer fonts.deinit();

    const sample =
        "zig-render production typography benchmark: 跨平台高性能2D渲染引擎与复杂文本排版 " ++
        "HarfBuzz + SheenBidi + FreeType 1234567890! مرحبا بالعالم " ++
        "The quick brown fox jumps over the lazy dog. ";

    const iters: usize = 40;
    var last_lines: usize = 0;
    const t0 = nowNs(io);
    for (0..iters) |_| {
        var pb = zr.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .size = 15, .color = zr.Color.hex(0xE2E8F0) });
        for (0..8) |_| {
            try pb.addText(sample);
        }
        pb.popStyle();
        var para = try pb.build(600);
        last_lines = para.lines().len;
        para.release();
    }
    const elapsed = nowNs(io) - t0;
    var extra_buf: [64]u8 = undefined;
    const extra = std.mem.print(&extra_buf, "lines={d}", .{last_lines}) catch "";
    try printStat(out, "rich_text_shape_layout", iters, elapsed, extra);
}

fn benchBackdropBlurSw(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    if (comptime !has_sw_engine) return;

    const W: u32 = 640;
    const H: u32 = 360;
    const vp = zr.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var engine = try zr.Engine.init(gpa, io, .software);
    defer engine.deinit();
    var offscreen = try zr.SwOffscreenTarget.init(gpa, W, H);
    defer offscreen.deinit();

    var bg_rec = zr.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(.{ .x = 0, .y = 0, .w = 320, .h = 360 }, zr.Color.hex(0xEF4444));
    try bg_rec.fillRect(.{ .x = 320, .y = 0, .w = 320, .h = 360 }, zr.Color.hex(0x3B82F6));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{
            .rect = .{ .x = 120, .y = 60, .w = 400, .h = 240 },
            .radii = zr.CornerRadii.all(16),
            .blur_sigma = 12.0,
        },
        .dl_gen = 1,
    });

    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const iters: usize = 15;
    const t0 = nowNs(io);
    for (0..iters) |i| {
        tracker.invalidate();
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        _ = engine.presentPlan(1, offscreen.presentTarget(), @intCast(W), @intCast(H), @as(u64, i + 1), &plan, null);
    }
    const elapsed = nowNs(io) - t0;
    try printStat(out, "sw_backdrop_blur_640x360_s12", iters, elapsed, "400x240 sigma=12");
}

fn benchMetalGpu(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    if (comptime !is_apple_metal) return;

    const W: i32 = 1280;
    const H: i32 = 720;
    const vp = zr.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var engine = try zr.Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try zr.native_backend.OffscreenTarget.initMetal(@intCast(W), @intCast(H));
    defer offscreen.deinit();

    // 1. Backdrop blur sigma=12 on 1280x720 (800x480 frosted panel)
    {
        var bg_rec = zr.Recorder.init(gpa, vp);
        defer bg_rec.deinit();
        try bg_rec.fillRect(.{ .x = 0, .y = 0, .w = 640, .h = 720 }, zr.Color.hex(0xEF4444));
        try bg_rec.fillRect(.{ .x = 640, .y = 0, .w = 640, .h = 720 }, zr.Color.hex(0x3B82F6));
        var bg_dl = try bg_rec.finish();
        defer bg_dl.release();

        var tree: zr.LayerTree = .{};
        defer tree.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addBackdropFilter(gpa, root, 2, .{
            .filter = .{
                .rect = .{ .x = 240, .y = 120, .w = 800, .h = 480 },
                .radii = zr.CornerRadii.all(20),
                .blur_sigma = 12.0,
            },
            .dl_gen = 1,
        });

        var tracker: zr.DamageTracker = .{};
        defer tracker.deinit(gpa);
        const readback = try gpa.alloc(u8, @as(usize, @intCast(W)) * @as(usize, @intCast(H)) * 4);
        defer gpa.free(readback);

        // Warmup
        {
            const dmg = try tracker.compute(gpa, &tree, vp);
            var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
            defer plan.deinit(gpa);
            _ = engine.presentPlan(1, offscreen.presentTarget(), W, H, 1, &plan, null);
            _ = offscreen.readRgba(readback);
        }

        const iters: usize = 60;
        const t0 = nowNs(io);
        for (0..iters) |i| {
            tracker.invalidate();
            const dmg = try tracker.compute(gpa, &tree, vp);
            var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
            defer plan.deinit(gpa);
            _ = engine.presentPlan(1, offscreen.presentTarget(), W, H, @as(u64, i + 2), &plan, null);
        }
        _ = offscreen.readRgba(readback);
        const elapsed = nowNs(io) - t0;
        try printStat(out, "metal_backdrop_blur_1280x720_s12", iters, elapsed, "800x480 sigma=12");
    }

    // 2. Steady-state 200-frame UI (200 rounded cards + partial dirty update)
    {
        var bg_rec = zr.Recorder.init(gpa, vp);
        defer bg_rec.deinit();
        try bg_rec.fillRect(vp, zr.Color.hex(0x0F172A));
        var c: u32 = 0;
        while (c < 200) : (c += 1) {
            const x: f32 = @floatFromInt((c % 20) * 62 + 20);
            const y: f32 = @floatFromInt((c / 20) * 68 + 20);
            try bg_rec.fillRoundedRect(.{ .x = x, .y = y, .w = 56, .h = 56 }, zr.CornerRadii.all(10), zr.Color.hex(0x1E293B));
        }
        var ui_dl = try bg_rec.finish();
        defer ui_dl.release();

        var tree: zr.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: zr.DamageTracker = .{};
        defer tracker.deinit(gpa);

        const iters: usize = 200;
        const t0 = nowNs(io);
        for (0..iters) |i| {
            tree.clear();
            const root = try tree.addRoot(gpa);
            _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = ui_dl, .local_bounds = vp, .dl_gen = @as(u32, @intCast(i + 1)) });
            const dmg = try tracker.compute(gpa, &tree, vp);
            var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
            defer plan.deinit(gpa);
            _ = engine.presentPlan(1, offscreen.presentTarget(), W, H, @as(u64, i + 100), &plan, null);
        }
        const readback = try gpa.alloc(u8, @as(usize, @intCast(W)) * @as(usize, @intCast(H)) * 4);
        defer gpa.free(readback);
        _ = offscreen.readRgba(readback);
        const elapsed = nowNs(io) - t0;
        try printStat(out, "metal_steady_200cards_1280x720", iters, elapsed, "200 rrects full redraw");
    }
}

const ChurnTier = struct { name: []const u8, w: u32, h: u32 };
const churn_tiers = [_]ChurnTier{
    .{ .name = "480", .w = 480, .h = 480 },
    .{ .name = "720p", .w = 1280, .h = 720 },
    .{ .name = "1080p", .w = 1920, .h = 1080 },
};

fn streamingTexChurnTier(
    comptime desc: zr.BackendDesc,
    comptime Target: type,
    gpa: std.mem.Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    prefix: []const u8,
    tier: ChurnTier,
) !void {
    const iters: usize = 60;
    var engine = try zr.Engine.init(gpa, io, desc);
    defer engine.deinit();
    var offscreen = try if (comptime desc == .metal) Target.initMetal(tier.w, tier.h) else Target.init(gpa, tier.w, tier.h);
    defer offscreen.deinit();

    const Frame = struct {
        released: usize = 0,

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.released += 1;
        }
    };
    var frame: Frame = .{};
    const pixels = try gpa.alloc(u8, @as(usize, tier.w) * tier.h * 4);
    defer gpa.free(pixels);
    @memset(pixels, 0x80);

    const fw: f32 = @floatFromInt(tier.w);
    const fh: f32 = @floatFromInt(tier.h);
    const vp = zr.Rect{ .x = 0, .y = 0, .w = fw, .h = fh };
    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const t0 = nowNs(io);
    for (0..iters) |i| {
        // Guard bytes + offscreen submit keep the per-frame upload observable to the driver and compiler.
        const tag: u8 = @truncate(i);
        pixels[0] = tag;
        pixels[1] = tag ^ 0xFF;
        pixels[pixels.len - 2] = tag;
        pixels[pixels.len - 1] = tag ^ 0xFF;

        var tex = engine.createTextureRgbaOwnedWithUsage(pixels.ptr, pixels.len, tier.w, tier.h, Frame.onRelease, &frame, .streaming) orelse
            return error.TextureCreateFailed;

        var rec = zr.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = fw, .h = fh }, vp, tex, .linear);
        var dl = try rec.finish();

        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = @intCast(i + 1) });
        tracker.invalidate();
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(1, offscreen.presentTarget(), @intCast(tier.w), @intCast(tier.h), @intCast(i + 1), &plan, null))
            return error.PresentFailed;

        dl.release();
        tex.release();
    }
    const readback = try gpa.alloc(u8, pixels.len);
    defer gpa.free(readback);
    if (!offscreen.readRgba(readback)) return error.ReadbackFailed;
    const elapsed = nowNs(io) - t0;
    if (frame.released != iters) return error.ReleaseCountMismatch;

    var name_buf: [64]u8 = undefined;
    const name = std.mem.print(&name_buf, "{s}_streaming_tex_churn_{s}", .{ prefix, tier.name }) catch unreachable;
    var extra_buf: [96]u8 = undefined;
    const extra = std.mem.print(&extra_buf, "{d}x{d} create+sample+release, on_release={d}", .{ tier.w, tier.h, frame.released }) catch "";
    try printStat(out, name, iters, elapsed, extra);
}

fn benchStreamingTexChurn(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer) !void {
    if (comptime is_apple_metal or is_impeller_metal) {
        inline for (churn_tiers) |tier| try streamingTexChurnTier(.metal, zr.MetalOffscreenTarget, gpa, io, out, "gpu", tier);
    }
    if (comptime has_sw_engine) {
        inline for (churn_tiers) |tier| try streamingTexChurnTier(.software, zr.SwOffscreenTarget, gpa, io, out, "sw", tier);
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var out_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &stdout.interface;

    try out.print("=== zig-render bench (backend={t}, optimize={t}) ===\n", .{
        zr.active_backend,
        builtin.optimize,
    });
    try benchDamageAndPlan(gpa, io, out);
    try benchComplexPathCompile(gpa, io, out);
    try benchRichTextShape(gpa, io, out);
    try benchBackdropBlurSw(gpa, io, out);
    try benchMetalGpu(gpa, io, out);
    try benchStreamingTexChurn(gpa, io, out);
    try out.flush();
}

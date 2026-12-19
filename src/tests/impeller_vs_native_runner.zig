//! Scene runner compiled separately against `.impeller` and `.native` so the two
//! backends never collide at link time (libimpeller embeds its own HarfBuzz/Skia).

const std = @import("std");
const builtin = @import("builtin");
const zr = @import("zig_render");
const fmt = @import("compare_format");

const is_apple_metal = (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios) and
    (zr.active_backend == .impeller or zr.active_backend == .native);

const TestIosurface = switch (zr.active_backend) {
    .impeller => zr.impeller_backend.TestIosurface,
    .native => zr.native_backend.TestIosurface,
    else => @compileError("impeller_vs_native_runner requires .impeller or .native backend"),
};

const SCENE_W: u32 = 320;
const SCENE_H: u32 = 200;
const SCENE_VP = zr.Rect{ .x = 0, .y = 0, .w = @floatFromInt(SCENE_W), .h = @floatFromInt(SCENE_H) };

fn nowNs(io: std.Io) u64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@max(@as(i96, 0), ts.nanoseconds));
}

fn noOpRelease(_: ?*anyopaque) callconv(.c) void {}

fn renderDlScene(
    gpa: std.mem.Allocator,
    engine: *zr.Engine,
    offscreen: *zr.MetalOffscreenTarget,
    dl: zr.DisplayList,
    window_id: u32,
    frame_seq: u64,
    out_rgba: []u8,
) !void {
    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = SCENE_VP, .dl_gen = 1 });
    const dmg = try tracker.compute(gpa, &tree, SCENE_VP);
    var plan = try zr.CompositePlan.build(gpa, &tree, dmg, SCENE_VP, 1.0);
    defer plan.deinit(gpa);

    if (!engine.presentPlan(window_id, offscreen.presentTarget(), @intCast(SCENE_W), @intCast(SCENE_H), frame_seq, &plan, null)) {
        return error.PresentFailed;
    }
    if (!offscreen.readRgba(out_rgba)) return error.ReadbackFailed;
    engine.destroyWindow(window_id);
}

fn sceneSolidAndRrectCards(gpa: std.mem.Allocator, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var rec = zr.Recorder.init(gpa, SCENE_VP);
    defer rec.deinit();

    try rec.fillRect(SCENE_VP, zr.Color.hex(0x0F172A));
    try rec.fillRoundedRect(.{ .x = 20, .y = 20, .w = 130, .h = 90 }, zr.CornerRadii.all(14), zr.Color.hex(0x2563EB));
    try rec.fillRoundedRect(.{ .x = 170, .y = 24, .w = 128, .h = 80 }, .{
        .top_left = 4,
        .top_right = 24,
        .bottom_right = 12,
        .bottom_left = 20,
    }, zr.Color.hex(0x10B981));
    try rec.strokeRoundedRect(.{ .x = 20, .y = 126, .w = 278, .h = 52 }, zr.CornerRadii.all(12), zr.Color.hex(0xF59E0B), 3.0);
    try rec.fillRoundedRect(.{ .x = 95, .y = 65, .w = 130, .h = 80 }, zr.CornerRadii.all(18), zr.Color.rgba(0.95, 0.30, 0.45, 0.5));

    var dl = try rec.finish();
    defer dl.release();

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    try renderDlScene(gpa, engine, offscreen, dl, 1, 1, rgba);
    return .{ .name = "solid_and_rrect_cards", .width = SCENE_W, .height = SCENE_H, .rgba = rgba };
}

fn sceneGradientsAndLayers(gpa: std.mem.Allocator, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var rec = zr.Recorder.init(gpa, SCENE_VP);
    defer rec.deinit();

    try rec.fillRect(SCENE_VP, zr.Color.hex(0x0B1120));
    const lin_stops = [_]zr.GradientStop{
        .{ .offset = 0.0, .color = zr.Color.hex(0x3B82F6) },
        .{ .offset = 0.5, .color = zr.Color.hex(0x8B5CF6) },
        .{ .offset = 1.0, .color = zr.Color.hex(0xEC4899) },
    };
    try rec.fillLinearGradient(
        .{ .x = 16, .y = 16, .w = 136, .h = 168 },
        zr.CornerRadii.all(16),
        .{ .start = .{ .x = 16, .y = 16 }, .end = .{ .x = 152, .y = 184 }, .stops = &lin_stops },
    );

    const rad_stops = [_]zr.GradientStop{
        .{ .offset = 0.0, .color = zr.Color.hex(0xFDE047) },
        .{ .offset = 0.6, .color = zr.Color.hex(0xF97316) },
        .{ .offset = 1.0, .color = zr.Color.hex(0x1E293B) },
    };
    try rec.fillRadialGradient(
        .{ .x = 168, .y = 16, .w = 136, .h = 168 },
        zr.CornerRadii.all(16),
        .{ .center = .{ .x = 236, .y = 100 }, .radius = 72.0, .stops = &rad_stops },
    );

    try rec.save();
    try rec.clipRoundedRect(.{ .x = 70, .y = 40, .w = 180, .h = 120 }, zr.CornerRadii.all(20));
    try rec.saveLayer(.{ .x = 70, .y = 40, .w = 180, .h = 120 }, .{ .opacity = 0.5 });
    try rec.fillRect(.{ .x = 60, .y = 30, .w = 200, .h = 70 }, zr.Color.hex(0x22C55E));
    try rec.fillRect(.{ .x = 120, .y = 70, .w = 140, .h = 100 }, zr.Color.hex(0x06B6D4));
    try rec.restore();
    try rec.restore();

    var dl = try rec.finish();
    defer dl.release();

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    try renderDlScene(gpa, engine, offscreen, dl, 2, 2, rgba);
    return .{ .name = "gradients_and_layers", .width = SCENE_W, .height = SCENE_H, .rgba = rgba };
}

fn appendCircleSubpath(pb: *zr.PathBuilder, cx: f32, cy: f32, r: f32) !void {
    const k: f32 = 0.55228475 * r;
    try pb.moveTo(.{ .x = cx + r, .y = cy });
    try pb.cubicTo(.{ .x = cx + r, .y = cy + k }, .{ .x = cx + k, .y = cy + r }, .{ .x = cx, .y = cy + r });
    try pb.cubicTo(.{ .x = cx - k, .y = cy + r }, .{ .x = cx - r, .y = cy + k }, .{ .x = cx - r, .y = cy });
    try pb.cubicTo(.{ .x = cx - r, .y = cy - k }, .{ .x = cx - k, .y = cy - r }, .{ .x = cx, .y = cy - r });
    try pb.cubicTo(.{ .x = cx + k, .y = cy - r }, .{ .x = cx + r, .y = cy - k }, .{ .x = cx + r, .y = cy });
    try pb.close();
}

fn scenePathsAndStrokes(gpa: std.mem.Allocator, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var rec = zr.Recorder.init(gpa, SCENE_VP);
    defer rec.deinit();

    try rec.fillRect(SCENE_VP, zr.Color.hex(0x0F172A));

    var star_pb = zr.PathBuilder.init(gpa);
    defer star_pb.deinit();
    const star_cx: f32 = 82.0;
    const star_cy: f32 = 82.0;
    for (0..5) |i| {
        const idx: usize = (i * 2) % 5;
        const angle = -std.math.pi * 0.5 + (@as(f32, @floatFromInt(idx)) * std.math.tau / 5.0);
        const pt = zr.Point{ .x = star_cx + 52.0 * @cos(angle), .y = star_cy + 52.0 * @sin(angle) };
        if (i == 0) try star_pb.moveTo(pt) else try star_pb.lineTo(pt);
    }
    try star_pb.close();
    var star = try star_pb.buildWithRule(.non_zero);
    defer star.release();
    try rec.fillPath(star, zr.Color.hex(0x38BDF8));

    var ring_pb = zr.PathBuilder.init(gpa);
    defer ring_pb.deinit();
    try appendCircleSubpath(&ring_pb, 224.0, 80.0, 50.0);
    try appendCircleSubpath(&ring_pb, 224.0, 80.0, 26.0);
    var ring = try ring_pb.buildWithRule(.even_odd);
    defer ring.release();
    try rec.fillPath(ring, zr.Color.hex(0xF472B6));

    var wave_pb = zr.PathBuilder.init(gpa);
    defer wave_pb.deinit();
    try wave_pb.moveTo(.{ .x = 24, .y = 166 });
    try wave_pb.quadraticTo(.{ .x = 90, .y = 122 }, .{ .x = 160, .y = 164 });
    try wave_pb.quadraticTo(.{ .x = 230, .y = 196 }, .{ .x = 296, .y = 152 });
    var wave = try wave_pb.build();
    defer wave.release();
    try rec.strokePathStyled(wave, zr.Color.hex(0xFACC15), .{
        .width = 5.0,
        .cap = .round,
        .join = .round,
        .dash = &.{ 14.0, 8.0 },
    });

    var dl = try rec.finish();
    defer dl.release();

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    try renderDlScene(gpa, engine, offscreen, dl, 3, 3, rgba);
    return .{ .name = "paths_and_strokes", .width = SCENE_W, .height = SCENE_H, .rgba = rgba };
}

fn sceneShadowAndBackdropBlur(gpa: std.mem.Allocator, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var bg_rec = zr.Recorder.init(gpa, SCENE_VP);
    defer bg_rec.deinit();
    try bg_rec.fillRect(.{ .x = 0, .y = 0, .w = 160, .h = 200 }, zr.Color.hex(0xEF4444));
    try bg_rec.fillRect(.{ .x = 160, .y = 0, .w = 160, .h = 200 }, zr.Color.hex(0x3B82F6));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = 40, .y = 32, .w = 240, .h = 136 },
        .radii = zr.CornerRadii.all(18),
        .offset = .{ .x = 0, .y = 6 },
        .blur_radius = 16.0,
        .color = zr.Color.rgba(0, 0, 0, 0.45),
    });
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var fg_rec = zr.Recorder.init(gpa, SCENE_VP);
    defer fg_rec.deinit();
    try fg_rec.strokeRoundedRect(.{ .x = 40, .y = 32, .w = 240, .h = 136 }, zr.CornerRadii.all(18), zr.Color.rgba(1, 1, 1, 0.45), 1.5);
    var fg_dl = try fg_rec.finish();
    defer fg_dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = SCENE_VP, .dl_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{
            .rect = .{ .x = 40, .y = 32, .w = 240, .h = 136 },
            .radii = zr.CornerRadii.all(18),
            .blur_sigma = 10.0,
            .tint = zr.Color.rgba(1, 1, 1, 0.12),
        },
        .dl_gen = 1,
    });
    _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = fg_dl, .local_bounds = SCENE_VP, .dl_gen = 1 });

    const dmg = try tracker.compute(gpa, &tree, SCENE_VP);
    var plan = try zr.CompositePlan.build(gpa, &tree, dmg, SCENE_VP, 1.0);
    defer plan.deinit(gpa);

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    if (!engine.presentPlan(4, offscreen.presentTarget(), @intCast(SCENE_W), @intCast(SCENE_H), 4, &plan, null)) {
        return error.PresentFailed;
    }
    if (!offscreen.readRgba(rgba)) return error.ReadbackFailed;
    engine.destroyWindow(4);
    return .{ .name = "box_shadow_and_backdrop_blur", .width = SCENE_W, .height = SCENE_H, .rgba = rgba };
}

fn sceneRichTextParagraph(gpa: std.mem.Allocator, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var fonts = zr.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = zr.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.setParagraphStyle(.{ .text_align = .left });
    try pb.pushStyle(.{ .size = 18.0, .weight = .w700, .color = zr.Color.hex(0xF8FAFC) });
    try pb.addText("zig-render Parity 2026\n");
    pb.popStyle();
    try pb.pushStyle(.{ .size = 14.0, .weight = .w400, .color = zr.Color.hex(0x94A3B8) });
    try pb.addText("The quick brown fox jumps over the lazy dog 0123456789. ");
    pb.popStyle();
    try pb.pushStyle(.{
        .size = 14.0,
        .weight = .w600,
        .color = zr.Color.hex(0x38BDF8),
        .decoration = .{ .underline = true },
    });
    try pb.addText("Underlined rich span.");
    pb.popStyle();

    var para = try pb.build(280.0);
    defer para.release();
    const m = para.metrics();

    var rec = zr.Recorder.init(gpa, SCENE_VP);
    defer rec.deinit();
    try rec.fillRect(SCENE_VP, zr.Color.hex(0x0F172A));
    try rec.drawParagraph(para, .{ .x = 20, .y = 24 });
    var dl = try rec.finish();
    defer dl.release();

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    try renderDlScene(gpa, engine, offscreen, dl, 5, 5, rgba);

    return .{
        .name = "rich_text_paragraph",
        .width = SCENE_W,
        .height = SCENE_H,
        .extra_meta = .{ @floatFromInt(m.line_count), m.max_intrinsic_width, m.height, 0 },
        .rgba = rgba,
    };
}

fn sceneNv12VideoAndHud(gpa: std.mem.Allocator, io: std.Io, engine: *zr.Engine, offscreen: *zr.MetalOffscreenTarget) !fmt.SceneCapture {
    var ext_reg = zr.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    // BT.709 limited-range green: Y=173, Cb=42, Cr=26
    const y_green: [64 * 64]u8 = @splat(173);
    var uv_green: [64 * 32]u8 = undefined;
    var i: usize = 0;
    while (i < uv_green.len) : (i += 2) {
        uv_green[i] = 42;
        uv_green[i + 1] = 26;
    }
    var surf1 = try TestIosurface.initNv12(64, 64, &y_green, 64, &uv_green, 64);
    defer surf1.deinit();

    // BT.709 limited-range red: Y=63, Cb=102, Cr=240
    const y_red: [64 * 64]u8 = @splat(63);
    var uv_red: [64 * 32]u8 = undefined;
    i = 0;
    while (i < uv_red.len) : (i += 2) {
        uv_red[i] = 102;
        uv_red[i + 1] = 240;
    }
    var surf2 = try TestIosurface.initNv12(64, 64, &y_red, 64, &uv_red, 64);
    defer surf2.deinit();

    const video_box = zr.Rect{ .x = 40, .y = 30, .w = 240, .h = 140 };
    const hud_rect = zr.Rect{ .x = 70, .y = 120, .w = 180, .h = 34 };

    var bg_rec = zr.Recorder.init(gpa, SCENE_VP);
    defer bg_rec.deinit();
    try bg_rec.fillRect(SCENE_VP, zr.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = zr.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, zr.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const rgba = try gpa.alloc(u8, SCENE_W * SCENE_H * 4);
    errdefer gpa.free(rgba);
    const vo_before = engine.video_only_frames;

    // Frame 1: seed UI backing + green NV12 underlay.
    if (!ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = surf1.handle.?, .format = .nv12 } },
        .release = noOpRelease,
    })) return error.PublishFailed;
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = SCENE_VP, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = zr.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, SCENE_VP);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, SCENE_VP, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(6, offscreen.presentTarget(), @intCast(SCENE_W), @intCast(SCENE_H), 1, &plan, &ext_reg)) {
            return error.PresentFailed;
        }
        ext_reg.onFramePresented(6, 1);
    }

    // Frame 2: swap only video frame to red -> must hit video_only fast path.
    if (!ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = surf2.handle.?, .format = .nv12 } },
        .release = noOpRelease,
    })) return error.PublishFailed;
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = SCENE_VP, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = zr.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, SCENE_VP);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, SCENE_VP, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(6, offscreen.presentTarget(), @intCast(SCENE_W), @intCast(SCENE_H), 2, &plan, &ext_reg)) {
            return error.PresentFailed;
        }
        ext_reg.onFramePresented(6, 2);
    }

    if (!offscreen.readRgba(rgba)) return error.ReadbackFailed;
    const vo_delta = engine.video_only_frames - vo_before;
    engine.destroyWindow(6);

    return .{
        .name = "nv12_video_underlay_and_hud",
        .width = SCENE_W,
        .height = SCENE_H,
        .extra_meta = .{ @floatFromInt(vo_delta), 0, 0, 0 },
        .rgba = rgba,
    };
}

fn bench200Cards(gpa: std.mem.Allocator, io: std.Io, engine: *zr.Engine) !fmt.BenchCapture {
    const W: u32 = 1280;
    const H: u32 = 720;
    const vp = zr.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var offscreen = try zr.MetalOffscreenTarget.initMetal(W, H);
    defer offscreen.deinit();
    const readback = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(readback);

    var rec = zr.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, zr.Color.hex(0x0F172A));
    var c: u32 = 0;
    while (c < 200) : (c += 1) {
        const x: f32 = @floatFromInt((c % 20) * 62 + 20);
        const y: f32 = @floatFromInt((c / 20) * 68 + 20);
        try rec.fillRoundedRect(.{ .x = x, .y = y, .w = 56, .h = 56 }, zr.CornerRadii.all(10), zr.Color.hex(0x1E293B));
    }
    var ui_dl = try rec.finish();
    defer ui_dl.release();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Warmup
    {
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = ui_dl, .local_bounds = vp, .dl_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(10, offscreen.presentTarget(), @intCast(W), @intCast(H), 1, &plan, null)) return error.PresentFailed;
        if (!offscreen.readRgba(readback)) return error.ReadbackFailed;
    }

    const iters: u32 = 60;
    const t0 = nowNs(io);
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = ui_dl, .local_bounds = vp, .dl_gen = i + 2 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(10, offscreen.presentTarget(), @intCast(W), @intCast(H), i + 2, &plan, null)) return error.PresentFailed;
    }
    if (!offscreen.readRgba(readback)) return error.ReadbackFailed;
    const elapsed = nowNs(io) - t0;
    engine.destroyWindow(10);

    return .{ .name = "gpu_200_cards_1280x720", .iters = iters, .total_ns = elapsed };
}

fn benchBackdropBlur(gpa: std.mem.Allocator, io: std.Io, engine: *zr.Engine) !fmt.BenchCapture {
    const W: u32 = 1280;
    const H: u32 = 720;
    const vp = zr.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var offscreen = try zr.MetalOffscreenTarget.initMetal(W, H);
    defer offscreen.deinit();
    const readback = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(readback);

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

    // Warmup
    {
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(11, offscreen.presentTarget(), @intCast(W), @intCast(H), 1, &plan, null)) return error.PresentFailed;
        if (!offscreen.readRgba(readback)) return error.ReadbackFailed;
    }

    const iters: u32 = 40;
    const t0 = nowNs(io);
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        tracker.invalidate();
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try zr.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        if (!engine.presentPlan(11, offscreen.presentTarget(), @intCast(W), @intCast(H), i + 2, &plan, null)) return error.PresentFailed;
    }
    if (!offscreen.readRgba(readback)) return error.ReadbackFailed;
    const elapsed = nowNs(io) - t0;
    engine.destroyWindow(11);

    return .{ .name = "gpu_backdrop_blur_1280x720_s12", .iters = iters, .total_ns = elapsed };
}

fn benchTextWrap2k(gpa: std.mem.Allocator, io: std.Io) !fmt.BenchCapture {
    var fonts = zr.FontContext.init(gpa);
    defer fonts.deinit();

    var text_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer text_buf.deinit(gpa);
    const unit = "{\"id\":123456,\"name\":\"alpha-beta-gamma\",\"ok\":true},";
    while (text_buf.items.len < 2048) {
        try text_buf.appendSlice(gpa, unit);
    }

    // Warmup
    {
        var pb = zr.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .size = 13.0, .color = zr.Color.hex(0xE2E8F0) });
        try pb.addText(text_buf.items);
        pb.popStyle();
        var para = try pb.build(480.0);
        para.release();
    }

    const iters: u32 = 40;
    var sink: usize = 0;
    const t0 = nowNs(io);
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        var pb = zr.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .size = 13.0, .color = zr.Color.hex(0xE2E8F0) });
        try pb.addText(text_buf.items);
        pb.popStyle();
        var para = try pb.build(480.0);
        sink +%= para.lines().len;
        para.release();
    }
    const elapsed = nowNs(io) - t0;
    std.mem.doNotOptimizeAway(sink);

    return .{ .name = "text_shape_layout_2k_wrap", .iters = iters, .total_ns = elapsed };
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var out_path: ?[]const u8 = null;
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--out")) {
            out_path = it.next() orelse return error.MissingOutPath;
        }
    }
    const path = out_path orelse return error.MissingOutPath;

    if (comptime !is_apple_metal) {
        std.debug.print("impeller_vs_native_runner: Apple Metal is required on this target\n", .{});
        return error.UnsupportedPlatform;
    }

    var engine = try zr.Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try zr.MetalOffscreenTarget.initMetal(SCENE_W, SCENE_H);
    defer offscreen.deinit();

    var scenes: std.ArrayListUnmanaged(fmt.SceneCapture) = .empty;
    defer {
        for (scenes.items) |sc| gpa.free(sc.rgba);
        scenes.deinit(gpa);
    }

    try scenes.append(gpa, try sceneSolidAndRrectCards(gpa, &engine, &offscreen));
    try scenes.append(gpa, try sceneGradientsAndLayers(gpa, &engine, &offscreen));
    try scenes.append(gpa, try scenePathsAndStrokes(gpa, &engine, &offscreen));
    try scenes.append(gpa, try sceneShadowAndBackdropBlur(gpa, &engine, &offscreen));
    try scenes.append(gpa, try sceneRichTextParagraph(gpa, &engine, &offscreen));
    try scenes.append(gpa, try sceneNv12VideoAndHud(gpa, io, &engine, &offscreen));

    const benches = [_]fmt.BenchCapture{
        try bench200Cards(gpa, io, &engine),
        try benchBackdropBlur(gpa, io, &engine),
        try benchTextWrap2k(gpa, io),
    };

    try fmt.writeCapture(gpa, io, path, @tagName(zr.active_backend), scenes.items, &benches);
}

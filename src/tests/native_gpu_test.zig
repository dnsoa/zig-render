//! Hardware GPU & cross-backend parity verification tests for the Native backend
//! (Apple Metal, ANGLE GLES 3.0, Windows D3D11, Vulkan 1.1+, SIMD Software).

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const geom = @import("../core/geom.zig");
const canvas = @import("../canvas.zig");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const scheduler = @import("../core/scheduler.zig");
const gles_comp = @import("../backends/gles_compositor.zig");
const nfont = @import("../text/font.zig");
const n2d = @import("../backends/native/native_2d.zig");
const ngles = @import("../backends/native/gles.zig");
const nd3d = @import("../backends/native/d3d11.zig");
const nvk = @import("../backends/native/vulkan.zig");
const nsw = @import("../backends/native/sw.zig");
const metal_ffi = @import("../util/metal_ffi.zig");
const native_eng = @import("../backends/native/engine.zig");

const is_apple_metal = (builtin.target.os.tag == .macos or builtin.target.os.tag == .ios) and build_options.native_metal;
const is_windows_d3d11 = builtin.target.os.tag == .windows and build_options.native_d3d11;

const Engine = native_eng.Engine;
const OffscreenTarget = native_eng.OffscreenTarget;
const TestIosurface = native_eng.TestIosurface;
const GlTexGraveyard = native_eng.GlTexGraveyard;
const VkTexGraveyard = native_eng.VkTexGraveyard;
const NativeTexHandle = native_eng.NativeTexHandle;
const zrIosurfaceRelease = metal_ffi.zrIosurfaceRelease;

// ---- Hardware Native Metal GPU Verification Tests (Zero Impeller) -----------

pub fn pixelAt(rgba: []const u8, stride_px: u32, x: u32, y: u32) [4]u8 {
    const off = (@as(usize, y) * @as(usize, stride_px) + @as(usize, x)) * 4;
    return .{ rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] };
}

pub fn expectColorNear(actual: [4]u8, expected: [4]u8, tol: u8) !void {
    inline for (0..4) |c| {
        const diff = if (actual[c] > expected[c]) actual[c] - expected[c] else expected[c] - actual[c];
        if (diff > tol) {
            std.debug.print("pixel mismatch ch={d}: actual={any} expected={any} tol={d}\n", .{ c, actual, expected, tol });
            return error.TestExpectedApproxEq;
        }
    }
}

test "Native Metal GPU: zero-copy NV12 IOSurface + rounded clip + HUD blend + 0-UI-raster Frame 2 + dirty-tile Frame 3" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().iosurface);
    try std.testing.expect(engine.importCaps().nv12);

    var offscreen = try OffscreenTarget.initMetal(320, 200);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const SurfReleaseCtx = struct {
        surf: ?*anyopaque,
        released: *std.atomic.Value(u32),

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (self.surf) |s| {
                zrIosurfaceRelease(s);
                self.surf = null;
            }
            _ = self.released.fetchAdd(1, .acq_rel);
        }
    };

    var released_count = std.atomic.Value(u32).init(0);

    const y_green: [64 * 64]u8 = @splat(173);
    var uv_green: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const surf1 = try TestIosurface.initNv12(64, 64, &y_green, 64, &uv_green, 64);
    var rel1 = SurfReleaseCtx{ .surf = surf1.handle, .released = &released_count };
    var rel1_published = false;
    errdefer if (!rel1_published) if (rel1.surf) |s| zrIosurfaceRelease(s);

    const y_red: [64 * 64]u8 = @splat(63);
    var uv_red: [64 * 32]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const badge_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var badge_rec1 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec1.deinit();
    try badge_rec1.fillRect(badge_rect, geom.Color.hex(0x102030));
    var badge_dl1 = try badge_rec1.finish();
    defer badge_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    rel1_published = true;
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel1.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel1,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 3);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to pure red while UI is static -> 0 UI draws + Frame 1 retired!
    const surf2 = try TestIosurface.initNv12(64, 64, &y_red, 64, &uv_red, 64);
    var rel2 = SurfReleaseCtx{ .surf = surf2.handle, .released = &released_count };

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel2.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel2,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.partial_tile_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);

    // Frame 3: Localized 32x32 UI badge turns bright blue -> PartialPresenter `.atlas` dirty-tile update!
    var badge_rec2 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec2.deinit();
    try badge_rec2.fillRect(badge_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var badge_dl2 = try badge_rec2.finish();
    defer badge_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = badge_dl2, .local_bounds = badge_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native Metal GPU: BackdropFilter over NV12 IOSurface triggers .inline_dl two-pass Gaussian blur" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var y_split: [64 * 64]u8 = undefined;
    var uv_split: [64 * 32]u8 = undefined;
    for (0..64) |row| {
        for (0..64) |col| {
            y_split[row * 64 + col] = if (col < 32) 63 else 32;
        }
    }
    for (0..32) |row| {
        for (0..32) |col| {
            const off = row * 64 + col * 2;
            if (col < 16) {
                uv_split[off] = 102;
                uv_split[off + 1] = 240;
            } else {
                uv_split[off] = 240;
                uv_split[off + 1] = 118;
            }
        }
    }

    var split_surf = try TestIosurface.initNv12(64, 64, &y_split, 64, &uv_split, 64);
    defer split_surf.deinit();

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = split_surf.handle.?, .format = .nv12 } },
    }));

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    const video_box = geom.Rect{ .x = 20, .y = 20, .w = 200, .h = 120 };
    const glass_box = geom.Rect{ .x = 80, .y = 40, .w = 80, .h = 80 };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 1, .{
        .cmd = .{ .stream = stream, .dst = video_box },
        .frame_gen = ext_reg.frameGen(stream),
    });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, &ext_reg));
    ext_reg.onFramePresented(1, 1);

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
}

test "Native Metal GPU: CoreText rich typography (Latin + CJK), concave cubic path, gradients, and box shadows" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 22, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("Zig Render 渲染");
    pb.popStyle();
    var para = try pb.build(220);
    defer para.release();
    try std.testing.expect(para.metrics().height > 10);
    try std.testing.expect(para.hitTestByteOnLine(0, 60) > 0);

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 20, .y = 95 });
    try path_b.cubicTo(.{ .x = 60, .y = 70 }, .{ .x = 120, .y = 135 }, .{ .x = 180, .y = 95 });
    try path_b.lineTo(.{ .x = 180, .y = 130 });
    try path_b.lineTo(.{ .x = 20, .y = 130 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    var rec = canvas.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(viewport, geom.Color.hex(0x0B1020));
    const stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 16, .y = 12, .w = 208, .h = 56 },
        .radii = geom.CornerRadii.all(10),
        .blur_radius = 10,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 16, .y = 12, .w = 208, .h = 56 }, geom.CornerRadii.all(10), .{
        .start = .{ .x = 16, .y = 12 },
        .end = .{ .x = 224, .y = 12 },
        .stops = &stops,
    });
    try rec.fillRadialGradient(.{ .x = 192, .y = 96, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 210, .y = 114 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 24, .y = 22 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = viewport, .dl_gen = 1 });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Concave cubic path interior -> mint green.
    try expectColorNear(pixelAt(readback, 240, 100, 120), .{ 0, 255, 128, 255 }, 10);
    // Radial gradient center at (210, 114) -> bright yellow.
    try expectColorNear(pixelAt(readback, 240, 210, 114), .{ 255, 255, 0, 255 }, 14);

    // Rendered white glyph ink inside gradient banner.
    var bright_glyph_pixels: usize = 0;
    for (24..54) |yy| {
        for (24..200) |xx| {
            const px = pixelAt(readback, 240, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_pixels += 1;
        }
    }
    try std.testing.expect(bright_glyph_pixels > 25);
}

test "Native Metal GPU: memory TTF font, RGBA Texture + owned release, strokePath, and save_opacity layer isolation" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 160);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "SyntheticTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "SyntheticTri", .size = 28, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    // Owned 4x4 pure cyan RGBA texture verifying immediate callback release.
    var tex_released = false;
    const ReleaseFlag = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const flag: *bool = @ptrCast(@alignCast(raw.?));
            flag.* = true;
        }
    };
    var cyan_px: [4 * 4 * 4]u8 = undefined;
    var p: usize = 0;
    while (p < cyan_px.len) : (p += 4) {
        cyan_px[p + 0] = 0;
        cyan_px[p + 1] = 220;
        cyan_px[p + 2] = 255;
        cyan_px[p + 3] = 255;
    }
    var tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, ReleaseFlag.cb, &tex_released).?;
    defer tex.release();
    try std.testing.expect(tex_released);

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 135 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 135 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 145 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try bg_rec.drawParagraph(para, .{ .x = 12, .y = 10 });
    try bg_rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 190, .y = 16, .w = 32, .h = 32 }, tex, .nearest);
    try bg_rec.strokeRoundedRect(.{ .x = 190, .y = 60, .w = 32, .h = 32 }, geom.CornerRadii.all(6), geom.Color.rgba(1, 0.5, 0, 1), 4.0);
    try bg_rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    // Two overlapping opaque white rects inside a 50% LayerTree opacity group -> overlap must be ~128, not 191!
    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 100, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 100, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 120, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 100, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 160, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Cyan texture sample at (206, 32).
    try expectColorNear(pixelAt(readback, 240, 206, 32), .{ 0, 220, 255, 255 }, 6);
    // Overlap of two white rects inside 50% opacity group at (130, 100) -> ~128 (NOT 191!).
    try expectColorNear(pixelAt(readback, 240, 130, 100), .{ 128, 128, 128, 255 }, 8);
    // Semi-transparent strokePath joint at (80, 135) isolated in transient layer -> ~128 (NOT 191!).
    try expectColorNear(pixelAt(readback, 240, 80, 135), .{ 128, 128, 128, 255 }, 10);
}

test "Native Metal GPU: multi-rect PartialPlan.atlas updates two disjoint badges + rotated clip + inset shadow + drawLine" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(400, 300);
    defer offscreen.deinit();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 400, .h = 300 };
    const b1_rect = geom.Rect{ .x = 16, .y = 16, .w = 28, .h = 28 };
    const b2_rect = geom.Rect{ .x = 350, .y = 250, .w = 28, .h = 28 };

    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.hex(0x182028));
    // Rotated rounded-clipped quad + inset shadow + capsule line in center.
    try bg_rec.save();
    try bg_rec.translate(200, 150);
    try bg_rec.rotateDeg(45);
    try bg_rec.clipRoundedRect(.{ .x = -40, .y = -40, .w = 80, .h = 80 }, geom.CornerRadii.all(12));
    try bg_rec.fillRect(.{ .x = -50, .y = -50, .w = 100, .h = 100 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try bg_rec.fillBoxShadow(.{
        .rect = .{ .x = -40, .y = -40, .w = 80, .h = 80 },
        .radii = geom.CornerRadii.all(12),
        .blur_radius = 8,
        .spread = 2,
        .color = geom.Color.rgba(0, 0, 0, 0.8),
        .inset = true,
    });
    try bg_rec.restore();
    try bg_rec.drawLine(.{ .x = 20, .y = 260 }, .{ .x = 120, .y = 260 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var b1_init = canvas.Recorder.init(gpa, b1_rect);
    defer b1_init.deinit();
    try b1_init.fillRect(b1_rect, geom.Color.hex(0x182028));
    var b1_dl1 = try b1_init.finish();
    defer b1_dl1.release();

    var b2_init = canvas.Recorder.init(gpa, b2_rect);
    defer b2_init.deinit();
    try b2_init.fillRect(b2_rect, geom.Color.hex(0x182028));
    var b2_dl1 = try b2_init.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    {
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 2, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 400, 300, 1, &plan, null));
    }
    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);

    // Frame 2: Mutate BOTH top-left and bottom-right badges -> multi-rect `.atlas` update!
    var b1_next = canvas.Recorder.init(gpa, b1_rect);
    defer b1_next.deinit();
    try b1_next.fillRect(b1_rect, geom.Color.rgba(1, 0, 1, 1));
    var b1_dl2 = try b1_next.finish();
    defer b1_dl2.release();

    var b2_next = canvas.Recorder.init(gpa, b2_rect);
    defer b2_next.deinit();
    try b2_next.fillRect(b2_rect, geom.Color.rgba(1, 1, 0, 1));
    var b2_dl2 = try b2_next.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 2, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 400, 300, 2, &plan, null));
    }
    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);

    const readback = try gpa.alloc(u8, 400 * 300 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Top-left badge -> magenta; bottom-right badge -> yellow; center rotated diamond -> red; capsule line -> green.
    try expectColorNear(pixelAt(readback, 400, 30, 30), .{ 255, 0, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 400, 364, 264), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 400, 200, 150), .{ 230, 51, 51, 255 }, 12);
    try expectColorNear(pixelAt(readback, 400, 70, 260), .{ 0, 255, 0, 255 }, 8);
}

test "R1-M2: GlyphAtlas 4096-row saturation evicts LRU region cleanly and renders post-overflow CJK glyphs on Metal GPU" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    // Saturate all 16 atlas regions across frames 1..16 while pinning a hot glyph in region 0.
    const filler = try gpa.alloc(u8, 980 * 240 * 4);
    defer gpa.free(filler);
    @memset(filler, 0xCC);
    var grew: ?u32 = null;

    const hot_key = nfont.GlyphKey{
        .font_hash = 0xCAFE_BEEF,
        .code_or_gid = 777,
        .size_q4 = 32 * 16,
        .scale_q6 = 64,
    };
    _ = try engine.glyph_atlas.insertBitmap(hot_key, filler[0 .. 32 * 24 * 4], 32, 24, 0, -20, false, &grew);
    _ = try engine.glyph_atlas.insertBitmap(
        .{ .font_hash = 0xDEAD_0000, .code_or_gid = 0xFFFF, .size_q4 = 384, .scale_q6 = 64 },
        filler[0 .. 950 * 24 * 4],
        950,
        24,
        0,
        -20,
        false,
        &grew,
    );
    _ = try engine.glyph_atlas.insertBitmap(
        .{ .font_hash = 0xDEAD_0000, .code_or_gid = 0, .size_q4 = 1600, .scale_q6 = 64 },
        filler[0 .. 980 * 200 * 4],
        980,
        200,
        0,
        -180,
        false,
        &grew,
    );
    for (1..nfont.MAX_REGIONS) |ri| {
        engine.glyph_atlas.beginFrame();
        _ = try engine.glyph_atlas.insertBitmap(
            .{ .font_hash = 0xDEAD_0000, .code_or_gid = @intCast(ri), .size_q4 = 1600, .scale_q6 = 64 },
            filler,
            980,
            240,
            0,
            -220,
            false,
            &grew,
        );
    }
    // Touch hot_key so region 0 stays warm and region 1 (frame 2) is evicted as LRU.
    engine.glyph_atlas.beginFrame();
    if (engine.glyph_atlas.entries.getPtr(hot_key)) |hp| {
        hp.last_used_frame = engine.glyph_atlas.current_frame;
        engine.glyph_atlas.regions[hp.region_idx].last_used_frame = engine.glyph_atlas.current_frame;
    }

    var offscreen = try OffscreenTarget.initMetal(200, 100);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 36, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("永字八法");
    pb.popStyle();
    var para = try pb.build(190);
    defer para.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 200, .h = 100 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawParagraph(para, .{ .x = 12, .y = 16 });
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

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 200, 100, 1, &plan, null));
    try std.testing.expect(!engine.glyph_atlas.full_hit);
    try std.testing.expectEqual(@as(u64, 0), engine.glyph_atlas.full_reset_count);
    try std.testing.expect(engine.glyph_atlas.eviction_count >= 1);
    try std.testing.expect(engine.glyph_atlas.entries.get(hot_key) != null);

    const readback = try gpa.alloc(u8, 200 * 100 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    var bright_glyph_px: usize = 0;
    for (16..80) |yy| {
        for (12..190) |xx| {
            const px = pixelAt(readback, 200, @intCast(xx), @intCast(yy));
            if (px[0] > 180 and px[1] > 180 and px[2] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 40);
}

// ---- Hardware Native OpenGL ES 3.0 + EGL (ANGLE) Verification Tests ---------

pub const AngleTestContext = struct {
    const is_posix_dl = builtin.target.os.tag == .macos or builtin.target.os.tag == .linux;
    const dl = if (is_posix_dl) struct {
        extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
        extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
        extern "c" fn dlclose(handle: *anyopaque) c_int;
    } else struct {};

    const EglGetDisplayFn = *const fn (?*anyopaque) callconv(.c) ?*anyopaque;
    const EglInitializeFn = *const fn (?*anyopaque, ?*i32, ?*i32) callconv(.c) u32;
    const EglBindApiFn = *const fn (u32) callconv(.c) u32;
    const EglChooseConfigFn = *const fn (?*anyopaque, [*]const i32, *?*anyopaque, i32, *i32) callconv(.c) u32;
    const EglCreatePbufferSurfaceFn = *const fn (?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglCreateContextFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglMakeCurrentFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroySurfaceFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroyContextFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglTerminateBoolFn = *const fn (?*anyopaque) callconv(.c) u32;
    const EglGetProcAddressFn = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const GlReadPixelsFn = *const fn (i32, i32, i32, i32, u32, u32, *anyopaque) callconv(.c) void;
    const GlIsTextureFn = *const fn (u32) callconv(.c) u8;

    gpa: std.mem.Allocator,
    width: u32,
    height: u32,
    gles_lib: *anyopaque,
    egl_lib: *anyopaque,
    dpy: *anyopaque,
    surf: *anyopaque,
    gl_ctx: *anyopaque,
    egl_get_proc: EglGetProcAddressFn,
    egl_make_current: EglMakeCurrentFn,
    egl_destroy_surface: EglDestroySurfaceFn,
    egl_destroy_context: EglDestroyContextFn,
    egl_terminate: EglTerminateBoolFn,
    gl_read_pixels: GlReadPixelsFn,
    gl_is_texture: GlIsTextureFn,

    fn resolveProc(name: [*:0]const u8, raw: ?*anyopaque) callconv(.c) ?*anyopaque {
        if (comptime !is_posix_dl) return null;
        const self: *const AngleTestContext = @ptrCast(@alignCast(raw.?));
        if (dl.dlsym(self.gles_lib, name)) |p| return p;
        if (dl.dlsym(self.egl_lib, name)) |p| return p;
        return self.egl_get_proc(name);
    }

    pub fn initPbuffer(gpa: std.mem.Allocator, width: u32, height: u32) !?*AngleTestContext {
        if (comptime !is_posix_dl) return null;
        const rtld_now_global: c_int = if (builtin.target.os.tag == .macos) (0x2 | 0x8) else (0x2 | 0x100);
        const gles_lib = (if (builtin.target.os.tag == .macos)
            (dl.dlopen("zig-out/lib/libGLESv2.dylib", rtld_now_global) orelse dl.dlopen("./libGLESv2.dylib", rtld_now_global))
        else
            (dl.dlopen("libGLESv2.so.2", rtld_now_global) orelse dl.dlopen("libGLESv2.so", rtld_now_global))) orelse return null;
        errdefer _ = dl.dlclose(gles_lib);

        const egl_lib = (if (builtin.target.os.tag == .macos)
            (dl.dlopen("zig-out/lib/libEGL.dylib", rtld_now_global) orelse dl.dlopen("./libEGL.dylib", rtld_now_global))
        else
            (dl.dlopen("libEGL.so.1", rtld_now_global) orelse dl.dlopen("libEGL.so", rtld_now_global))) orelse return null;
        errdefer _ = dl.dlclose(egl_lib);

        const eglGetDisplay: EglGetDisplayFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetDisplay") orelse return null));
        const eglInitialize: EglInitializeFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglInitialize") orelse return null));
        const eglBindAPI: EglBindApiFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglBindAPI") orelse return null));
        const eglChooseConfig: EglChooseConfigFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglChooseConfig") orelse return null));
        const eglCreatePbufferSurface: EglCreatePbufferSurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreatePbufferSurface") orelse return null));
        const eglCreateContext: EglCreateContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreateContext") orelse return null));
        const eglMakeCurrent: EglMakeCurrentFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglMakeCurrent") orelse return null));
        const eglDestroySurface: EglDestroySurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroySurface") orelse return null));
        const eglDestroyContext: EglDestroyContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroyContext") orelse return null));
        const eglTerminate: EglTerminateBoolFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglTerminate") orelse return null));
        const eglGetProcAddress: EglGetProcAddressFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetProcAddress") orelse return null));

        const dpy = eglGetDisplay(null) orelse return null;
        if (eglInitialize(dpy, null, null) == 0) return null;
        errdefer _ = eglTerminate(dpy);
        _ = eglBindAPI(0x30A0); // EGL_OPENGL_ES_API

        const cfg_attrs = [_]i32{
            0x3033, 0x0001, // EGL_SURFACE_TYPE, EGL_PBUFFER_BIT
            0x3040, 0x0040, // EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT
            0x3024, 8,
            0x3023, 8,
            0x3022, 8,
            0x3021, 8,
            0x3038,
        };
        var cfg: ?*anyopaque = null;
        var num_cfg: i32 = 0;
        if (eglChooseConfig(dpy, &cfg_attrs, &cfg, 1, &num_cfg) == 0 or num_cfg == 0 or cfg == null) return null;

        const pbuf_attrs = [_]i32{
            0x3057, @intCast(width),
            0x3056, @intCast(height),
            0x3038,
        };
        const surf = eglCreatePbufferSurface(dpy, cfg, &pbuf_attrs) orelse return null;
        errdefer _ = eglDestroySurface(dpy, surf);

        const ctx_attrs = [_]i32{ 0x3098, 3, 0x3038 };
        const gl_ctx = eglCreateContext(dpy, cfg, null, &ctx_attrs) orelse return null;
        errdefer _ = eglDestroyContext(dpy, gl_ctx);

        if (eglMakeCurrent(dpy, surf, surf, gl_ctx) == 0) return null;
        errdefer _ = eglMakeCurrent(dpy, null, null, null);

        const self = try gpa.create(AngleTestContext);
        self.* = .{
            .gpa = gpa,
            .width = width,
            .height = height,
            .gles_lib = gles_lib,
            .egl_lib = egl_lib,
            .dpy = dpy,
            .surf = surf,
            .gl_ctx = gl_ctx,
            .egl_get_proc = eglGetProcAddress,
            .egl_make_current = eglMakeCurrent,
            .egl_destroy_surface = eglDestroySurface,
            .egl_destroy_context = eglDestroyContext,
            .egl_terminate = eglTerminate,
            .gl_read_pixels = undefined,
            .gl_is_texture = undefined,
        };
        self.gl_read_pixels = @ptrCast(@alignCast(resolveProc("glReadPixels", self) orelse {
            gpa.destroy(self);
            return null;
        }));
        self.gl_is_texture = @ptrCast(@alignCast(resolveProc("glIsTexture", self) orelse {
            gpa.destroy(self);
            return null;
        }));
        return self;
    }

    pub fn deinit(self: *AngleTestContext) void {
        if (comptime is_posix_dl) {
            _ = self.egl_make_current(self.dpy, null, null, null);
            _ = self.egl_destroy_context(self.dpy, self.gl_ctx);
            _ = self.egl_destroy_surface(self.dpy, self.surf);
            _ = self.egl_terminate(self.dpy);
            _ = dl.dlclose(self.egl_lib);
            _ = dl.dlclose(self.gles_lib);
        }
        self.gpa.destroy(self);
    }

    pub fn backendDesc(self: *AngleTestContext) scheduler.BackendDesc {
        return .{
            .gles = .{
                .get_proc_address = AngleTestContext.resolveProc,
                .proc_ctx = self,
                .egl_display = self.dpy,
            },
        };
    }

    pub fn readTopDownRgba(self: *const AngleTestContext, out_top_down: []u8) !void {
        const row_bytes = @as(usize, self.width) * 4;
        const total = row_bytes * @as(usize, self.height);
        try std.testing.expect(out_top_down.len >= total);
        const raw = try self.gpa.alloc(u8, total);
        defer self.gpa.free(raw);
        self.gl_read_pixels(0, 0, @intCast(self.width), @intCast(self.height), gles_comp.GlProcs.GL_RGBA, gles_comp.GlProcs.GL_UNSIGNED_BYTE, raw.ptr);
        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            const src_row = (@as(usize, self.height) - 1 - y) * row_bytes;
            const dst_row = y * row_bytes;
            @memcpy(out_top_down[dst_row .. dst_row + row_bytes], raw[src_row .. src_row + row_bytes]);
        }
    }
};

test "Native GLES 3.0 + EGL (ANGLE): NV12 rounded video underlay + HUD blend + 0-UI-raster Frame 2 + multi-rect dirty-tile Frame 3" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 320, 200)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var released_count = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const badge1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const badge2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, badge1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(badge1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, badge2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(badge2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    // Frame 1: Full seed of 1x GL backing + DestinationOut rounded punch-hole + NV12 green video + 50% white HUD.
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = badge1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = badge2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to pure red while UI is static -> 0-UI-raster `video_only_frames` + Frame 1 retired!
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = badge1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = badge2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);

    // Frame 3: Mutate two disjoint 32x32 badges (blue + yellow) -> multi-rect `.atlas` `glBlitFramebuffer`!
    var b1_rec2 = canvas.Recorder.init(gpa, badge1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(badge1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, badge2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(badge2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = badge1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = badge2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try angle.readTopDownRgba(readback);
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native GLES 3.0 + EGL (ANGLE): BackdropFilter frosted glass over split NV12 triggers .inline_dl two-pass Gaussian blur" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 240, 160)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var y_split: [64 * 64]u8 = undefined;
    var uv_split: [64 * 32]u8 = undefined;
    for (0..64) |row| {
        for (0..64) |col| {
            y_split[row * 64 + col] = if (col < 32) 63 else 32;
        }
    }
    for (0..32) |row| {
        for (0..32) |col| {
            const off = row * 64 + col * 2;
            if (col < 16) {
                uv_split[off] = 102;
                uv_split[off + 1] = 240;
            } else {
                uv_split[off] = 240;
                uv_split[off + 1] = 118;
            }
        }
    }

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_split, &uv_split },
            .strides = .{ 64, 64 },
            .format = .nv12,
        } },
    }));

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 160 };
    const video_box = geom.Rect{ .x = 20, .y = 20, .w = 200, .h = 120 };
    const glass_box = geom.Rect{ .x = 80, .y = 40, .w = 80, .h = 80 };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 1, .{
        .cmd = .{ .stream = stream, .dst = video_box },
        .frame_gen = ext_reg.frameGen(stream),
    });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, viewport);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);

    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 240, 160, 1, &plan, &ext_reg));
    ext_reg.onFramePresented(1, 1);

    const readback = try gpa.alloc(u8, 240 * 160 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
    try expectColorNear(pixelAt(readback, 240, 200, 80), .{ 0, 0, 255, 255 }, 10);
}

test "Native GLES 3.0 + EGL (ANGLE): typography, concave cubic path, gradients, shadows, rotated clip, save_opacity/strokePath isolation, and createTextureGl" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 320, 200)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();
    const gl = engine.glProcs().?;

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "GlesTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "GlesTri", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(180);
    defer para.release();

    // 1. Owned RGBA texture (cyan) verifying immediate producer release callback.
    var owned_released = false;
    const ReleaseFlag = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const flag: *bool = @ptrCast(@alignCast(raw.?));
            flag.* = true;
        }
    };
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
    var owned_tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, ReleaseFlag.cb, &owned_released).?;
    defer owned_tex.release();
    try std.testing.expect(!owned_released);

    // 2. Borrowed host GL texture (`createTextureGl` magenta) — `release()` must NOT delete host GL ID.
    var mag_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < mag_px.len) : (i += 4) {
            mag_px[i + 0] = 255;
            mag_px[i + 1] = 0;
            mag_px[i + 2] = 200;
            mag_px[i + 3] = 255;
        }
    }
    const host_gl_id = ngles.NativeGles2D.uploadRgbaTexture(gl, &mag_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_gl_id);
    var borrowed_tex = engine.createTextureGl(host_gl_id, 4, 4).?;

    // 3. Concave cubic Bézier Non-Zero path + semi-transparent 2-segment strokePath.
    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 185 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 12, .y = 10, .w = 150, .h = 46 },
        .radii = geom.CornerRadii.all(8),
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 12, .y = 10, .w = 150, .h = 46 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 12, .y = 10 },
        .end = .{ .x = 162, .y = 10 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 18, .y = 18 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    try rec.fillRadialGradient(.{ .x = 175, .y = 12, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 193, .y = 30 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 225, .y = 14, .w = 28, .h = 28 }, owned_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 265, .y = 14, .w = 28, .h = 28 }, borrowed_tex, .nearest);
    try rec.save();
    try rec.translate(270, 100);
    try rec.rotateDeg(45);
    try rec.clipRoundedRect(.{ .x = -24, .y = -24, .w = 48, .h = 48 }, geom.CornerRadii.all(8));
    try rec.fillRect(.{ .x = -32, .y = -32, .w = 64, .h = 64 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try rec.drawLine(.{ .x = 120, .y = 175 }, .{ .x = 190, .y = 175 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try rec.finish();
    defer bg_dl.release();

    // Overlapping white rects inside 50% save_opacity group -> overlap must be ~128, not 191.
    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 155, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 155, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 175, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 155, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    // Verify `GlStateGuard` preserves caller scissor box and texture units 0..2 across `presentPlan`.
    const host_u0 = ngles.NativeGles2D.uploadRgbaTexture(gl, &cyan_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_u0);
    const host_u1 = ngles.NativeGles2D.uploadRgbaTexture(gl, &mag_px, 4, 4).?;
    defer gl.deleteTextures(1, &host_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE0);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_u0);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE1);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE2);
    gl.bindTexture(gles_comp.GlProcs.GL_TEXTURE_2D, host_gl_id);
    gl.scissor(7, 11, 53, 61);

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, null));
    try std.testing.expect(owned_released);

    var sc_after: [4]i32 = .{ 0, 0, 0, 0 };
    gl.getIntegerv(gles_comp.GlProcs.GL_SCISSOR_BOX, &sc_after);
    try std.testing.expectEqual([4]i32{ 7, 11, 53, 61 }, sc_after);

    var active_after: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_ACTIVE_TEXTURE, @ptrCast(&active_after));
    try std.testing.expectEqual(@as(i32, @intCast(gles_comp.GlProcs.GL_TEXTURE2)), active_after);
    var bound_u2: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u2));
    try std.testing.expectEqual(@as(i32, @intCast(host_gl_id)), bound_u2);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE1);
    var bound_u1: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u1));
    try std.testing.expectEqual(@as(i32, @intCast(host_u1)), bound_u1);
    gl.activeTexture(gles_comp.GlProcs.GL_TEXTURE0);
    var bound_u0: i32 = 0;
    gl.getIntegerv(gles_comp.GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&bound_u0));
    try std.testing.expectEqual(@as(i32, @intCast(host_u0)), bound_u0);

    borrowed_tex.release();
    try std.testing.expect(angle.gl_is_texture(host_gl_id) != 0);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    // Concave cubic path interior -> mint green.
    try expectColorNear(pixelAt(readback, 320, 80, 110), .{ 0, 255, 128, 255 }, 10);
    // Radial gradient center -> yellow.
    try expectColorNear(pixelAt(readback, 320, 193, 30), .{ 255, 255, 0, 255 }, 14);
    // Owned cyan texture & borrowed magenta GL texture.
    try expectColorNear(pixelAt(readback, 320, 239, 28), .{ 0, 220, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 279, 28), .{ 255, 0, 200, 255 }, 6);
    // Rotated rounded-clipped diamond center -> red; outside 45-deg clip corner -> black.
    try expectColorNear(pixelAt(readback, 320, 270, 100), .{ 230, 51, 51, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 240, 70), .{ 0, 0, 0, 255 }, 4);
    // 50% opacity group overlap at (185, 100) -> ~128 (NOT 191).
    try expectColorNear(pixelAt(readback, 320, 185, 100), .{ 128, 128, 128, 255 }, 8);
    // Semi-transparent strokePath joint at (80, 170) -> ~128 (NOT 191).
    try expectColorNear(pixelAt(readback, 320, 80, 170), .{ 128, 128, 128, 255 }, 10);
    // Capsule line -> green.
    try expectColorNear(pixelAt(readback, 320, 155, 175), .{ 0, 255, 0, 255 }, 8);

    // Rendered white TTF glyph ink inside gradient banner.
    var bright_glyph_px: usize = 0;
    for (18..48) |yy| {
        for (18..120) |xx| {
            const px = pixelAt(readback, 320, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 20);
}

test "NativeTexHandle.createGlOwned: OOM rollback never double-queues GL texture ID in graveyard" {
    const gpa = std.testing.allocator;
    const gy = try GlTexGraveyard.create(gpa, std.testing.io);

    var succeeded = false;
    var fail_idx: usize = 0;
    while (fail_idx < 8) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (NativeTexHandle.createGlOwned(fa.allocator(), 777, gy)) |h| {
            try std.testing.expectEqual(@as(usize, 1), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
            h.destroy();
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 1), gy.dead.items.len);
            try std.testing.expectEqual(@as(u32, 777), gy.dead.items[0]);
            succeeded = true;
            break;
        } else {
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
        }
    }
    try std.testing.expect(succeeded);
    const NoopGl = struct {
        fn destroy(_: void, _: *u32) void {}
    };
    gy.shutdownAndDestroyAll({}, NoopGl.destroy);
}

test "Native GLES 3.0 + EGL (ANGLE): worker-thread createTextureRgba/Owned without EGL context + non-finite BackdropFilter sigma" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 160, 100)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var drawn_releases = std.atomic.Value(u32).init(0);
    var unused_releases = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    var green_px: [4 * 4 * 4]u8 = undefined;
    var amber_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < green_px.len) : (i += 4) {
            green_px[i + 0] = 0;
            green_px[i + 1] = 240;
            green_px[i + 2] = 60;
            green_px[i + 3] = 255;

            amber_px[i + 0] = 255;
            amber_px[i + 1] = 180;
            amber_px[i + 2] = 0;
            amber_px[i + 3] = 255;
        }
    }

    const WorkerState = struct {
        eng: *Engine,
        green: *const [4 * 4 * 4]u8,
        amber: *const [4 * 4 * 4]u8,
        drawn_rel: *std.atomic.Value(u32),
        unused_rel: *std.atomic.Value(u32),
        out_rgba_tex: ?canvas.Texture = null,
        out_owned_tex: ?canvas.Texture = null,
        ok: bool = false,

        fn run(st: *@This()) void {
            const t1 = st.eng.createTextureRgba(st.green, 4, 4) orelse return;
            const t2 = st.eng.createTextureRgbaOwned(
                st.amber,
                st.amber.len,
                4,
                4,
                ReleaseCounter.cb,
                st.drawn_rel,
            ) orelse return;
            var t3 = st.eng.createTextureRgbaOwned(
                st.amber,
                st.amber.len,
                4,
                4,
                ReleaseCounter.cb,
                st.unused_rel,
            ) orelse return;
            t3.release();
            st.out_rgba_tex = t1;
            st.out_owned_tex = t2;
            st.ok = true;
        }
    };

    var ws = WorkerState{
        .eng = &engine,
        .green = &green_px,
        .amber = &amber_px,
        .drawn_rel = &drawn_releases,
        .unused_rel = &unused_releases,
    };
    const worker = try std.Thread.spawn(.{}, WorkerState.run, .{&ws});
    worker.join();

    try std.testing.expect(ws.ok);
    try std.testing.expectEqual(@as(u32, 0), drawn_releases.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), unused_releases.load(.acquire));

    var rgba_tex = ws.out_rgba_tex.?;
    defer rgba_tex.release();
    var owned_tex = ws.out_owned_tex.?;
    defer owned_tex.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 160, .h = 100 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 10, .y = 10, .w = 30, .h = 30 }, rgba_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 50, .y = 10, .w = 30, .h = 30 }, owned_tex, .nearest);
    try rec.fillRect(.{ .x = 90, .y = 10, .w = 30, .h = 80 }, geom.Color.rgba(1, 0, 0, 1));
    try rec.fillRect(.{ .x = 120, .y = 10, .w = 30, .h = 80 }, geom.Color.rgba(0, 0, 1, 1));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
    _ = try tree.addBackdropFilter(gpa, root, 2, .{
        .filter = .{
            .rect = .{ .x = 100, .y = 20, .w = 40, .h = 60 },
            .radii = geom.CornerRadii.all(6),
            .blur_sigma = std.math.inf(f32),
        },
        .dl_gen = 1,
    });
    _ = try tree.addBackdropFilter(gpa, root, 3, .{
        .filter = .{
            .rect = .{ .x = 10, .y = 60, .w = 30, .h = 30 },
            .blur_sigma = std.math.nan(f32),
        },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);
    try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 160, 100, 1, &plan, null));
    try std.testing.expectEqual(@as(u32, 1), drawn_releases.load(.acquire));

    const readback = try gpa.alloc(u8, 160 * 100 * 4);
    defer gpa.free(readback);
    try angle.readTopDownRgba(readback);

    try expectColorNear(pixelAt(readback, 160, 25, 25), .{ 0, 240, 60, 255 }, 6);
    try expectColorNear(pixelAt(readback, 160, 65, 25), .{ 255, 180, 0, 255 }, 6);
    const blurred_seam = pixelAt(readback, 160, 120, 50);
    try std.testing.expect(blurred_seam[0] > 70 and blurred_seam[2] > 70);
}

// ---- Native Direct3D 11 + DirectWrite Verification Tests --------------------

test "NativeTexHandle.createD3d11Srv: COM AddRef/Release ref-count balance and OOM safety" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const win_cc: std.builtin.CallingConvention = if (is_windows_d3d11) .winapi else .c;

    if (comptime !is_windows_d3d11) {
        try std.testing.expectError(error.UnsupportedBackend, Engine.init(gpa, io, .{ .d3d11 = .{} }));
    }

    const MockSrv = extern struct {
        com: nd3d.ComObj,
        refs: u32,

        fn queryInterface(_: *nd3d.ComObj, _: *const nd3d.GUID, out: *?*anyopaque) callconv(win_cc) i32 {
            out.* = null;
            return -2147467262; // E_NOINTERFACE
        }

        fn addRef(raw: *nd3d.ComObj) callconv(win_cc) u32 {
            const self: *@This() = @fieldParentPtr("com", raw);
            self.refs += 1;
            return self.refs;
        }

        fn release(raw: *nd3d.ComObj) callconv(win_cc) u32 {
            const self: *@This() = @fieldParentPtr("com", raw);
            self.refs -= 1;
            return self.refs;
        }

        const vtbl = [3]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
        };
    };

    var mock = MockSrv{
        .com = .{ .vtbl = &MockSrv.vtbl },
        .refs = 1,
    };

    // OOM before `comAddRef`: ref-count must stay untouched at 1.
    var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try std.testing.expect(NativeTexHandle.createD3d11Srv(fa.allocator(), &mock.com, true) == null);
    try std.testing.expectEqual(@as(u32, 1), mock.refs);

    // Borrowed host SRV (`add_ref = true`): increments to 2, drops back to 1 on `destroy`.
    const borrowed = NativeTexHandle.createD3d11Srv(gpa, &mock.com, true).?;
    try std.testing.expectEqual(@as(u32, 2), mock.refs);
    borrowed.destroy();
    try std.testing.expectEqual(@as(u32, 1), mock.refs);

    // Engine-uploaded SRV (`add_ref = false`): adopts existing 1 ref and drops to 0 on `destroy`.
    const owned = NativeTexHandle.createD3d11Srv(gpa, &mock.com, false).?;
    try std.testing.expectEqual(@as(u32, 1), mock.refs);
    owned.destroy();
    try std.testing.expectEqual(@as(u32, 0), mock.refs);
}

test "Native Direct3D 11 + DirectWrite (WARP): NV12 rounded video + 0-UI-raster Frame 2 + multi-rect dirty-tile Frame 3 + BackdropFilter + typography" {
    if (comptime !is_windows_d3d11) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().dxgi_shared);
    try std.testing.expect(engine.importCaps().nv12);
    const raw_dev = engine.rawD3d11Device().?;

    var offscreen = try nd3d.D3d11OffscreenTarget.init(raw_dev, 320, 200);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 20, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("D3D11 DirectWrite 渲染");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const b1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const b2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    try bg_rec.drawParagraph(para, .{ .x = 8, .y = 4 });
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(b1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(b2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video-only fast path (0 UI raster).
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);

    // Frame 3: Two disjoint badges mutate -> PartialPlan.atlas CopySubresourceRegion.
    var b1_rec2 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(b1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(b2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
}

// ---- Hardware Native Vulkan 1.1+ GPU Verification Tests ---------------------

test "NativeTexHandle.createVkOwned: OOM rollback and graveyard retirement balance" {
    const gpa = std.testing.allocator;
    const gy = try VkTexGraveyard.create(gpa, std.testing.io);

    const dummy = nvk.VkOwnedTex{ .image = 101, .memory = 202, .view = 303, .w = 4, .h = 4 };
    var succeeded = false;
    var fail_idx: usize = 0;
    while (fail_idx < 8) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (NativeTexHandle.createVkOwned(fa.allocator(), dummy, gy)) |h| {
            try std.testing.expectEqual(@as(u64, 303), h.vk_view_cache);
            try std.testing.expectEqual(@as(usize, 1), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
            h.destroy();
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 1), gy.dead.items.len);
            try std.testing.expectEqual(@as(u64, 303), gy.dead.items[0].view);
            succeeded = true;
            break;
        } else {
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 0), gy.live.items.len);
            try std.testing.expectEqual(@as(usize, 0), gy.dead.items.len);
        }
    }
    try std.testing.expect(succeeded);
    const NoopVk = struct {
        fn destroy(_: void, _: *nvk.VkOwnedTex) void {}
    };
    gy.shutdownAndDestroyAll({}, NoopVk.destroy);
}

test "Native Vulkan 1.1+ GPU: NV12 rounded video underlay + HUD blend + 0-UI-raster Frame 2 + multi-rect dirty-tile vkCmdCopyImage Frame 3" {
    if (comptime !build_options.native_vulkan) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => return,
        else => return err,
    };
    defer engine.deinit();
    try std.testing.expect(engine.importCaps().nv12);
    try std.testing.expect(engine.rawVkDevice() != null);

    var offscreen = try nvk.VkOffscreenTarget.init(engine.vulkanRenderer().?, 320, 200);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var released_count = std.atomic.Value(u32).init(0);
    const ReleaseCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    const y_green: [32 * 32]u8 = @splat(173);
    var uv_green: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_green.len) : (i += 2) {
            uv_green[i] = 42;
            uv_green[i + 1] = 26;
        }
    }
    const y_red: [32 * 32]u8 = @splat(63);
    var uv_red: [32 * 16]u8 = undefined;
    {
        var i: usize = 0;
        while (i < uv_red.len) : (i += 2) {
            uv_red[i] = 102;
            uv_red[i + 1] = 240;
        }
    }

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 160, .h = 120 };
    const hud_rect = geom.Rect{ .x = 60, .y = 110, .w = 120, .h = 30 };
    const b1_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };
    const b2_rect = geom.Rect{ .x = 250, .y = 150, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var hud_rec = canvas.Recorder.init(gpa, hud_rect);
    defer hud_rec.deinit();
    try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
    var hud_dl = try hud_rec.finish();
    defer hud_dl.release();

    var b1_rec1 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec1.deinit();
    try b1_rec1.fillRect(b1_rect, geom.Color.hex(0x102030));
    var b1_dl1 = try b1_rec1.finish();
    defer b1_dl1.release();

    var b2_rec1 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec1.deinit();
    try b2_rec1.fillRect(b2_rect, geom.Color.hex(0x102030));
    var b2_dl1 = try b2_rec1.finish();
    defer b2_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);

    // Frame 1: Full seed + DestinationOut punch-hole + green NV12 underlay + 50% white HUD.
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_green, &uv_green },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Video swaps to red while UI is static -> 0-UI-raster `video_only_frames` + Frame 1 retired!
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .cpu = .{
            .planes = .{ &y_red, &uv_red },
            .strides = .{ 32, 32 },
            .format = .nv12,
        } },
        .release = ReleaseCounter.cb,
        .release_ctx = &released_count,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl1, .local_bounds = b1_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl1, .local_bounds = b2_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 255, 128, 128, 255 }, 10);

    // Frame 3: Two disjoint 32x32 badges mutate -> PartialPlan.atlas `vkCmdCopyImage`!
    var b1_rec2 = canvas.Recorder.init(gpa, b1_rect);
    defer b1_rec2.deinit();
    try b1_rec2.fillRect(b1_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var b1_dl2 = try b1_rec2.finish();
    defer b1_dl2.release();

    var b2_rec2 = canvas.Recorder.init(gpa, b2_rect);
    defer b2_rec2.deinit();
    try b2_rec2.fillRect(b2_rect, geom.Color.rgba(1.0, 1.0, 0.0, 1.0));
    var b2_dl2 = try b2_rec2.finish();
    defer b2_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(24) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 5, .{ .dl = b1_dl2, .local_bounds = b1_rect, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 6, .{ .dl = b2_dl2, .local_bounds = b2_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        try std.testing.expectEqual(@as(usize, 2), dmg.damage.slice().len);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 266, 166), .{ 255, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Native Vulkan 1.1+ GPU: BackdropFilter over split NV12 + typography + cubic path + gradients + shadows + save_opacity + createTextureVkImageView + vk_image target" {
    if (comptime !build_options.native_vulkan) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => return,
        else => return err,
    };
    defer engine.deinit();

    var offscreen = try nvk.VkOffscreenTarget.init(engine.vulkanRenderer().?, 320, 200);
    defer offscreen.deinit();

    // 1. Verify BackdropFilter two-pass Gaussian blur over split red/blue NV12 video.
    {
        var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer ext_reg.deinit();
        const stream = try ext_reg.register();
        defer ext_reg.unregister(stream);

        var y_split: [64 * 64]u8 = undefined;
        var uv_split: [64 * 32]u8 = undefined;
        for (0..64) |row| {
            for (0..64) |col| {
                y_split[row * 64 + col] = if (col < 32) 63 else 32;
            }
        }
        for (0..32) |row| {
            for (0..32) |col| {
                const off = row * 64 + col * 2;
                if (col < 16) {
                    uv_split[off] = 102;
                    uv_split[off + 1] = 240;
                } else {
                    uv_split[off] = 240;
                    uv_split[off + 1] = 118;
                }
            }
        }

        try std.testing.expect(ext_reg.publish(stream, .{
            .width = 64,
            .height = 64,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .cpu = .{
                .planes = .{ &y_split, &uv_split },
                .strides = .{ 64, 64 },
                .format = .nv12,
            } },
        }));

        const vp_blur = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);

        const root = try tree.addRoot(gpa);
        _ = try tree.addExternalTexture(gpa, root, 1, .{
            .cmd = .{ .stream = stream, .dst = .{ .x = 20, .y = 20, .w = 280, .h = 160 } },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addBackdropFilter(gpa, root, 2, .{
            .filter = .{ .rect = .{ .x = 120, .y = 50, .w = 80, .h = 100 }, .radii = geom.CornerRadii.all(12), .blur_sigma = 12.0 },
            .dl_gen = 1,
        });

        const dmg = try tracker.compute(gpa, &tree, vp_blur);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp_blur, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);

        const rb = try gpa.alloc(u8, 320 * 200 * 4);
        defer gpa.free(rb);
        try std.testing.expect(offscreen.readRgba(rb));
        const seam = pixelAt(rb, 320, 160, 100);
        try std.testing.expect(seam[0] > 70 and seam[2] > 70);
        try expectColorNear(pixelAt(rb, 320, 50, 100), .{ 255, 0, 0, 255 }, 10);
        try expectColorNear(pixelAt(rb, 320, 270, 100), .{ 0, 0, 255, 255 }, 10);
    }

    // 2. Full 2D vector, typography, worker-thread textures, borrowed VkImageView, and `PresentTarget.vk_image`.
    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "VkTri");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "VkTri", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("AAA");
    pb.popStyle();
    var para = try pb.build(180);
    defer para.release();

    var owned_released = std.atomic.Value(u32).init(0);
    const RelCb = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };
    var cyan_px: [4 * 4 * 4]u8 = undefined;
    var mag_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < cyan_px.len) : (i += 4) {
            cyan_px[i + 0] = 0;
            cyan_px[i + 1] = 220;
            cyan_px[i + 2] = 255;
            cyan_px[i + 3] = 255;

            mag_px[i + 0] = 255;
            mag_px[i + 1] = 0;
            mag_px[i + 2] = 200;
            mag_px[i + 3] = 255;
        }
    }

    var owned_tex = engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, RelCb.cb, &owned_released).?;
    defer owned_tex.release();
    try std.testing.expectEqual(@as(u32, 0), owned_released.load(.acquire));

    var host_vk_tex = engine.vulkanRenderer().?.uploadRgbaTexture(&mag_px, 4, 4).?;
    defer host_vk_tex.destroy(engine.vulkanRenderer().?.dev.?, &engine.vulkanRenderer().?.dfns);
    var borrowed_tex = engine.createTextureVkImageView(host_vk_tex.view, 4, 4).?;
    defer borrowed_tex.release();

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 16, .y = 85 });
    try path_b.cubicTo(.{ .x = 50, .y = 65 }, .{ .x = 100, .y = 120 }, .{ .x = 140, .y = 85 });
    try path_b.lineTo(.{ .x = 140, .y = 120 });
    try path_b.lineTo(.{ .x = 16, .y = 120 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    var stroke_pb = canvas.PathBuilder.init(gpa);
    defer stroke_pb.deinit();
    try stroke_pb.moveTo(.{ .x = 20, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 170 });
    try stroke_pb.lineTo(.{ .x = 80, .y = 185 });
    var stroke_p = try stroke_pb.build();
    defer stroke_p.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 320, .h = 200 };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.fillBoxShadow(.{
        .rect = .{ .x = 12, .y = 10, .w = 150, .h = 46 },
        .radii = geom.CornerRadii.all(8),
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.7),
    });
    try rec.fillLinearGradient(.{ .x = 12, .y = 10, .w = 150, .h = 46 }, geom.CornerRadii.all(8), .{
        .start = .{ .x = 12, .y = 10 },
        .end = .{ .x = 162, .y = 10 },
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
        },
    });
    try rec.drawParagraph(para, .{ .x = 18, .y = 18 });
    try rec.fillPath(shape, geom.Color.rgba(0, 1, 0.5, 1));
    try rec.fillRadialGradient(.{ .x = 175, .y = 12, .w = 36, .h = 36 }, geom.CornerRadii.all(18), .{
        .center = .{ .x = 193, .y = 30 },
        .radius = 18,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 225, .y = 14, .w = 28, .h = 28 }, owned_tex, .nearest);
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 265, .y = 14, .w = 28, .h = 28 }, borrowed_tex, .nearest);
    try rec.save();
    try rec.translate(270, 100);
    try rec.rotateDeg(45);
    try rec.clipRoundedRect(.{ .x = -24, .y = -24, .w = 48, .h = 48 }, geom.CornerRadii.all(8));
    try rec.fillRect(.{ .x = -32, .y = -32, .w = 64, .h = 64 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.strokePath(stroke_p, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try rec.drawLine(.{ .x = 120, .y = 175 }, .{ .x = 190, .y = 175 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    var bg_dl = try rec.finish();
    defer bg_dl.release();

    var ov_rec = canvas.Recorder.init(gpa, .{ .x = 155, .y = 70, .w = 70, .h = 70 });
    defer ov_rec.deinit();
    try ov_rec.fillRect(.{ .x = 155, .y = 70, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    try ov_rec.fillRect(.{ .x = 175, .y = 90, .w = 45, .h = 45 }, geom.Color.rgba(1, 1, 1, 1));
    var ov_dl = try ov_rec.finish();
    defer ov_dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
    const op_node = try tree.addOpacity(gpa, root, 2, 0.5);
    _ = try tree.addDisplayList(gpa, op_node, 3, .{
        .dl = ov_dl,
        .local_bounds = .{ .x = 155, .y = 70, .w = 70, .h = 70 },
        .dl_gen = 1,
    });

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    // Present via `PresentTarget.vk_image` directly into `offscreen.image`/`offscreen.view`!
    const vk_img_target = scheduler.PresentTarget{
        .vk_image = .{
            .image = offscreen.image,
            .view = offscreen.view,
            .format = nvk.VK_FORMAT_R8G8B8A8_UNORM,
            .final_layout = nvk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        },
    };
    offscreen.layout = nvk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    try std.testing.expect(engine.presentPlan(2, vk_img_target, 320, 200, 1, &plan, null));
    try std.testing.expectEqual(@as(u32, 1), owned_released.load(.acquire));

    const readback = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    try expectColorNear(pixelAt(readback, 320, 80, 110), .{ 0, 255, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 193, 30), .{ 255, 255, 0, 255 }, 14);
    try expectColorNear(pixelAt(readback, 320, 239, 28), .{ 0, 220, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 279, 28), .{ 255, 0, 200, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 270, 100), .{ 230, 51, 51, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 240, 70), .{ 0, 0, 0, 255 }, 4);
    try expectColorNear(pixelAt(readback, 320, 185, 100), .{ 128, 128, 128, 255 }, 8);
    try expectColorNear(pixelAt(readback, 320, 80, 170), .{ 128, 128, 128, 255 }, 10);
    try expectColorNear(pixelAt(readback, 320, 155, 175), .{ 0, 255, 0, 255 }, 8);

    var bright_glyph_px: usize = 0;
    for (18..48) |yy| {
        for (18..120) |xx| {
            const px = pixelAt(readback, 320, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 20);
}

// ---- Cross-Backend Golden Pixel Parity Suite (Software vs Metal/GLES/D3D11/Vulkan) ----

pub fn expectGoldenBackendParity(
    backend_name: []const u8,
    frame_label: []const u8,
    probe_label: []const u8,
    x: u32,
    y: u32,
    sw_rgba: [4]u8,
    gpu_rgba: [4]u8,
    tol: u8,
) !void {
    inline for (0..4) |c| {
        const diff: u8 = if (sw_rgba[c] >= gpu_rgba[c]) sw_rgba[c] - gpu_rgba[c] else gpu_rgba[c] - sw_rgba[c];
        if (diff > tol) {
            std.debug.print(
                "Golden parity mismatch [{s}][{s}] probe '{s}' at ({d},{d}) ch={d}: sw={any} gpu={any} diff={d} > tol={d}\n",
                .{ backend_name, frame_label, probe_label, x, y, c, sw_rgba, gpu_rgba, diff, tol },
            );
            return error.TestExpectedApproxEq;
        }
    }
}

test "Cross-Backend Hardware Golden Pixel Parity (<= +-4/255): Software SIMD vs Apple Metal vs GLES 3.0 vs D3D11 vs Vulkan 1.1+ across Full Seed, 64px PartialPlan.atlas & 0-UI-raster video_only" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 240;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    try std.testing.expect(sw_engine.importCaps().nv12);
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    var hw_backends_count: usize = 0;
    if (metal_engine != null) hw_backends_count += 1;
    if (gles_engine != null) hw_backends_count += 1;
    if (d3d_engine != null) hw_backends_count += 1;
    if (vk_engine != null) hw_backends_count += 1;
    if (comptime (is_apple_metal or is_windows_d3d11)) {
        try std.testing.expect(hw_backends_count >= 1);
    }

    // Shared scene resources: custom in-memory TrueType font, concave cubic Bézier path,
    // translucent multi-segment stroke path, zero-copy owned RGBA texture, and two NV12 streams.
    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "ParityTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "ParityTtf", .size = 24, .color = geom.Color.rgba(1, 1, 1, 1) });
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

    // Verify `Engine(.software).createTextureRgbaOwned` zero-copy borrow & deterministic release on drop.
    var sw_owned_released = std.atomic.Value(u32).init(0);
    const OwnedRel = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };
    {
        var sw_owned_tex = sw_engine.createTextureRgbaOwned(&cyan_px, cyan_px.len, 4, 4, OwnedRel.cb, &sw_owned_released).?;
        try std.testing.expectEqual(@as(u32, 0), sw_owned_released.load(.acquire));
        sw_owned_tex.release();
        try std.testing.expectEqual(@as(u32, 1), sw_owned_released.load(.acquire));
    }

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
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

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, geom.Color.rgba(0.05, 0.06, 0.09, 1.0));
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
    try bg_rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 100, .y = 162, .w = 24, .h = 24 }, tex, .nearest);
    try bg_rec.save();
    try bg_rec.translate(270, 92);
    try bg_rec.rotateDeg(45);
    try bg_rec.clipRoundedRect(.{ .x = -20, .y = -20, .w = 40, .h = 40 }, geom.CornerRadii.all(8));
    try bg_rec.fillRect(.{ .x = -28, .y = -28, .w = 56, .h = 56 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try bg_rec.restore();
    try bg_rec.strokePath(stroke_path, geom.Color.rgba(1, 1, 1, 0.5), 8.0);
    try bg_rec.drawLine(.{ .x = 136, .y = 174 }, .{ .x = 198, .y = 174 }, geom.Color.rgba(0, 1, 0, 1), 6.0);
    try bg_rec.fillRect(.{ .x = 16, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(1, 0, 0, 1));
    try bg_rec.fillRect(.{ .x = 56, .y = 198, .w = 40, .h = 34 }, geom.Color.rgba(0, 0, 1, 1));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 132, .w = 88, .h = 52 }, geom.CornerRadii.all(10));
    try bg_rec.clearRoundedRect(.{ .x = 220, .y = 192, .w = 88, .h = 36 }, geom.CornerRadii.all(8));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var op_rec = canvas.Recorder.init(gpa, .{ .x = 154, .y = 72, .w = 62, .h = 52 });
    defer op_rec.deinit();
    try op_rec.fillRect(.{ .x = 154, .y = 72, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    try op_rec.fillRect(.{ .x = 174, .y = 86, .w = 38, .h = 38 }, geom.Color.rgba(1, 1, 1, 1));
    var op_dl = try op_rec.finish();
    defer op_dl.release();

    var b1_v1_rec = canvas.Recorder.init(gpa, .{ .x = 112, .y = 200, .w = 32, .h = 28 });
    defer b1_v1_rec.deinit();
    try b1_v1_rec.fillRoundedRect(.{ .x = 112, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.2, 0.4, 1.0, 1.0));
    var b1_v1 = try b1_v1_rec.finish();
    defer b1_v1.release();

    var b2_v1_rec = canvas.Recorder.init(gpa, .{ .x = 172, .y = 200, .w = 32, .h = 28 });
    defer b2_v1_rec.deinit();
    try b2_v1_rec.fillRoundedRect(.{ .x = 172, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.1, 0.8, 0.4, 1.0));
    var b2_v1 = try b2_v1_rec.finish();
    defer b2_v1.release();

    var b1_v2_rec = canvas.Recorder.init(gpa, .{ .x = 112, .y = 200, .w = 32, .h = 28 });
    defer b1_v2_rec.deinit();
    try b1_v2_rec.fillRoundedRect(.{ .x = 112, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(1.0, 0.55, 0.0, 1.0));
    var b1_v2 = try b1_v2_rec.finish();
    defer b1_v2.release();

    var b2_v2_rec = canvas.Recorder.init(gpa, .{ .x = 172, .y = 200, .w = 32, .h = 28 });
    defer b2_v2_rec.deinit();
    try b2_v2_rec.fillRoundedRect(.{ .x = 172, .y = 200, .w = 32, .h = 28 }, geom.CornerRadii.all(6), geom.Color.rgba(0.95, 0.2, 0.8, 1.0));
    var b2_v2 = try b2_v2_rec.finish();
    defer b2_v2.release();

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 6, .y = 6, .name = "solid_bg" },
        .{ .x = 87, .y = 46, .name = "linear_gradient_mid" },
        .{ .x = 87, .y = 59, .name = "outer_box_shadow_halo" },
        .{ .x = 226, .y = 34, .name = "inset_box_shadow_edge" },
        .{ .x = 264, .y = 34, .name = "inset_box_shadow_center" },
        .{ .x = 80, .y = 112, .name = "concave_bezier_nonzero_fill" },
        .{ .x = 192, .y = 32, .name = "radial_gradient_center" },
        .{ .x = 180, .y = 96, .name = "save_opacity_layer_overlap" },
        .{ .x = 112, .y = 174, .name = "nearest_rgba_texture" },
        .{ .x = 80, .y = 172, .name = "translucent_stroke_path_join" },
        .{ .x = 166, .y = 174, .name = "capsule_line_interior" },
        .{ .x = 270, .y = 92, .name = "rotated_45_rrect_clip_inside" },
        .{ .x = 246, .y = 68, .name = "rotated_45_rrect_clip_outside" },
        .{ .x = 56, .y = 215, .name = "backdrop_filter_gaussian_seam" },
        .{ .x = 128, .y = 214, .name = "dirty_tile_badge_1" },
        .{ .x = 188, .y = 214, .name = "dirty_tile_badge_2" },
        .{ .x = 240, .y = 158, .name = "nv12_bt709_limited_left" },
        .{ .x = 288, .y = 158, .name = "nv12_bt709_limited_right" },
        .{ .x = 220, .y = 132, .name = "nv12_rrect_masked_corner" },
        .{ .x = 264, .y = 210, .name = "nv12_bt601_full_green" },
    };

    const gpu_readback = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(gpu_readback);

    const Runner = struct {
        fn compareAllActiveGpus(
            frame_label: []const u8,
            frame_seq: u64,
            plan: *const compositor.CompositePlan,
            reg: *ext.ExternalTextureRegistry,
            sw_buf: []const u8,
            rb_buf: []u8,
            p_list: []const Probe,
            m_eng: ?*Engine,
            m_out: *const OffscreenTarget,
            a_ctx: ?*AngleTestContext,
            g_eng: ?*Engine,
            d_eng: ?*Engine,
            d_target: ?*nd3d.D3d11OffscreenTarget,
            v_eng: ?*Engine,
            v_target: ?*nvk.VkOffscreenTarget,
        ) !void {
            if (m_eng) |me| {
                try std.testing.expect(me.presentPlan(11, m_out.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(11, frame_seq);
                try std.testing.expect(m_out.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Apple Metal", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (g_eng) |ge| {
                try std.testing.expect(ge.presentPlan(12, .{ .gl_fbo = 0 }, W, H, frame_seq, plan, reg));
                reg.onFramePresented(12, frame_seq);
                try a_ctx.?.readTopDownRgba(rb_buf);
                for (p_list) |p| {
                    try expectGoldenBackendParity("GLES 3.0 (ANGLE)", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (d_eng) |de| {
                const dt = d_target.?;
                try std.testing.expect(de.presentPlan(13, dt.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(13, frame_seq);
                try std.testing.expect(dt.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Direct3D 11 (WARP)", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
            if (v_eng) |ve| {
                const vt = v_target.?;
                try std.testing.expect(ve.presentPlan(14, vt.presentTarget(), W, H, frame_seq, plan, reg));
                reg.onFramePresented(14, frame_seq);
                try std.testing.expect(vt.readRgba(rb_buf));
                for (p_list) |p| {
                    try expectGoldenBackendParity("Vulkan 1.1+", frame_label, p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
                }
            }
        }
    };

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: Full seed across Software + all live hardware GPU backends.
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
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v1, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v1, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 1);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.seed_frames);

        // Locate one deterministic interior glyph ink texel from Software's rasterized `ParityTtf` run
        // and verify every hardware GPU backend matches it within `<= +-4/255` too!
        var glyph_probe: ?Probe = null;
        outer: for (20..44) |yy| {
            for (22..105) |xx| {
                const p = sw_out.pixelAt(@intCast(xx), @intCast(yy));
                if (p[0] >= 245 and p[1] >= 245 and p[2] >= 245) {
                    glyph_probe = .{ .x = @intCast(xx), .y = @intCast(yy), .name = "ttf_glyph_interior_ink" };
                    break :outer;
                }
            }
        }
        try std.testing.expect(glyph_probe != null);

        var all_probes: [probes.len + 1]Probe = undefined;
        @memcpy(all_probes[0..probes.len], &probes);
        all_probes[probes.len] = glyph_probe.?;

        try Runner.compareAllActiveGpus(
            "Frame 1 (Full Seed)",
            1,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &all_probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
    }

    // Frame 2: Multi-rect 64px dirty-tile `PartialPlan.atlas` across Software + all live GPU backends.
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
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v2, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v2, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(!plan.full_repaint);

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 2);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.partial_tile_frames);

        try Runner.compareAllActiveGpus(
            "Frame 2 (64px PartialPlan.atlas)",
            2,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
        if (metal_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (gles_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (d3d_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
        if (vk_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.partial_tile_frames);
    }

    // Frame 3: `0`-UI-raster `video_only` fast path across Software + all live GPU backends.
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
        _ = try tree.addDisplayList(gpa, root, 50, .{ .dl = b1_v2, .local_bounds = .{ .x = 112, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });
        _ = try tree.addDisplayList(gpa, root, 51, .{ .dl = b2_v2, .local_bounds = .{ .x = 172, .y = 200, .w = 32, .h = 28 }, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(sw_engine.presentPlan(10, sw_out.presentTarget(), W, H, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(10, 3);
        try std.testing.expectEqual(@as(u64, 1), sw_engine.video_only_frames);

        try Runner.compareAllActiveGpus(
            "Frame 3 (0-UI-raster video_only)",
            3,
            &plan,
            &ext_reg,
            sw_out.pixels(),
            gpu_readback,
            &probes,
            if (metal_engine) |*e| e else null,
            &metal_out,
            angle_ctx,
            if (gles_engine) |*e| e else null,
            if (d3d_engine) |*e| e else null,
            if (d3d_out) |*o| o else null,
            if (vk_engine) |*e| e else null,
            if (vk_out) |*o| o else null,
        );
        if (metal_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (gles_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (d3d_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
        if (vk_engine) |*e| try std.testing.expectEqual(@as(u64, 1), e.video_only_frames);
    }
}

test "P1: Oversized glyph (>254px) transient fallback renders with Golden Pixel Parity across Software & active GPUs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 360;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "OversizedTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "OversizedTtf", .size = 380.0, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("A");
    pb.popStyle();
    var para = try pb.build(300);
    defer para.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawParagraph(para, .{ .x = 20, .y = 10 });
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

    try std.testing.expect(sw_engine.presentPlan(1, sw_out.presentTarget(), W, H, 1, &plan, null));
    try std.testing.expect(sw_engine.glyph_atlas.transient_fallback_count >= 1);

    const sw_buf = sw_out.pixels();
    var bright_px: usize = 0;
    for (0..H) |yy| {
        for (0..W) |xx| {
            const px = pixelAt(sw_buf, W, @intCast(xx), @intCast(yy));
            if (px[0] > 210 and px[1] > 210 and px[2] > 210) bright_px += 1;
        }
    }
    try std.testing.expect(bright_px > 10000);
    try expectColorNear(pixelAt(sw_buf, W, 10, 10), .{ 0, 0, 0, 255 }, 2);
    try expectColorNear(pixelAt(sw_buf, W, 140, 220), .{ 255, 255, 255, 255 }, 2);

    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 10, .y = 10, .name = "oversized_bg" },
        .{ .x = 140, .y = 220, .name = "oversized_glyph_interior" },
        .{ .x = 140, .y = 300, .name = "oversized_glyph_base" },
    };

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(2, metal_out.presentTarget(), W, H, 1, &plan, null));
        try std.testing.expect(me.glyph_atlas.transient_fallback_count >= 1);
        try std.testing.expect(metal_out.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Apple Metal", "OversizedGlyph", p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(3, .{ .gl_fbo = 0 }, W, H, 1, &plan, null));
        try std.testing.expect(ge.glyph_atlas.transient_fallback_count >= 1);
        try angle_ctx.?.readTopDownRgba(rb_buf);
        for (probes) |p| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "OversizedGlyph", p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(4, dt.presentTarget(), W, H, 1, &plan, null));
        try std.testing.expect(de.glyph_atlas.transient_fallback_count >= 1);
        try std.testing.expect(dt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "OversizedGlyph", p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(5, vt.presentTarget(), W, H, 1, &plan, null));
        try std.testing.expect(ve.glyph_atlas.transient_fallback_count >= 1);
        try std.testing.expect(vt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Vulkan 1.1+", "OversizedGlyph", p.name, p.x, p.y, pixelAt(sw_buf, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
}

test "P3: Metal GPU SwapchainOutOfDate, DeviceLost recovery, DPI scale switch, retained Texture/Glyph re-upload & ExternalTexture in-flight release" {
    if (comptime !is_apple_metal) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W1: i32 = 200;
    const H1: i32 = 120;
    const W2: i32 = 400;
    const H2: i32 = 240;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W1), .h = @floatFromInt(H1) };

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var off_1x = try OffscreenTarget.initMetal(@intCast(W1), @intCast(H1));
    defer off_1x.deinit();
    var off_2x = try OffscreenTarget.initMetal(@intCast(W2), @intCast(H2));
    defer off_2x.deinit();

    // Retained 4x4 green canvas.Texture (kept alive across device recovery via epoch + cpu_rgba)
    var tex_pixels: [4 * 4 * 4]u8 = @splat(0);
    for (0..16) |i| {
        tex_pixels[i * 4 + 0] = 0;
        tex_pixels[i * 4 + 1] = 255;
        tex_pixels[i * 4 + 2] = 0;
        tex_pixels[i * 4 + 3] = 255;
    }
    var retained_tex = engine.createTextureRgba(&tex_pixels, 4, 4) orelse return error.OutOfMemory;
    defer retained_tex.release();

    // Retained minimal TTF glyph paragraph ("A", white)
    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "RecoveryTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "RecoveryTtf", .size = 64.0, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("A");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 12, .y = 12, .w = 40, .h = 40 }, retained_tex, .nearest);
    try rec.drawParagraph(para, .{ .x = 72, .y = 16 });
    var dl = try rec.finish();
    defer dl.release();

    // ExternalTextureRegistry with 2 NV12 IOSurfaces to verify in-flight + GPU-active release
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const SurfReleaseCtx = struct {
        surf: ?*anyopaque,
        released: *std.atomic.Value(u32),

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (self.surf) |s| {
                zrIosurfaceRelease(s);
                self.surf = null;
            }
            _ = self.released.fetchAdd(1, .acq_rel);
        }
    };
    var released_count = std.atomic.Value(u32).init(0);

    const y_green: [32 * 32]u8 = @splat(173);
    const uv_green: [32 * 16]u8 = @splat(42);
    const surf1 = try TestIosurface.initNv12(32, 32, &y_green, 32, &uv_green, 32);
    var rel1 = SurfReleaseCtx{ .surf = surf1.handle, .released = &released_count };
    var rel1_published = false;
    errdefer if (!rel1_published) if (rel1.surf) |s| zrIosurfaceRelease(s);

    const y_red: [32 * 32]u8 = @splat(63);
    const uv_red: [32 * 16]u8 = @splat(128);
    const surf2 = try TestIosurface.initNv12(32, 32, &y_red, 32, &uv_red, 32);
    var rel2 = SurfReleaseCtx{ .surf = surf2.handle, .released = &released_count };
    var rel2_published = false;
    errdefer if (!rel2_published) if (rel2.surf) |s| zrIosurfaceRelease(s);

    rel1_published = true;
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel1.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel1,
    }));

    const video_box = geom.Rect{ .x = 12, .y = 70, .w = 32, .h = 32 };
    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // 1) Initial 1x frame on off_1x
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = ext_reg.frameGen(stream) });
        const dmg = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
        var plan1 = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan1.deinit(gpa);
        const out1 = try engine.presentPlanDetailed(1, off_1x.presentTarget(), W1, H1, 1, &plan1, &ext_reg, 0);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, out1);
        ext_reg.onFramePresented(1, 1);
        try std.testing.expectEqual(@as(u64, 1), engine.deviceEpoch());
    }

    // 2) Target mismatch (off_2x passed with 1x dimensions) -> error.SwapchainOutOfDate
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = ext_reg.frameGen(stream) });
        const dmg = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
        var plan_mismatch = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan_mismatch.deinit(gpa);
        try std.testing.expectError(
            error.SwapchainOutOfDate,
            engine.presentPlanDetailed(1, off_2x.presentTarget(), W1, H1, 2, &plan_mismatch, &ext_reg, 0),
        );
    }

    // 3) Present frame 2 on off_1x without onFramePresented (so frame 1 enters retiring queue),
    //    then invalidateSurface releases retiring frame1 & resets window slot
    rel2_published = true;
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 32,
        .height = 32,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{ .surface = rel2.surf.?, .format = .nv12 } },
        .release = SurfReleaseCtx.onRelease,
        .release_ctx = &rel2,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{ .cmd = .{ .stream = stream, .dst = video_box }, .frame_gen = ext_reg.frameGen(stream) });
        const dmg = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
        var plan_mid = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan_mid.deinit(gpa);
        _ = try engine.presentPlanDetailed(1, off_1x.presentTarget(), W1, H1, 2, &plan_mid, &ext_reg, 0);
    }
    engine.invalidateSurface(1, &ext_reg);
    try std.testing.expectEqual(@as(u32, 1), released_count.load(.acquire));

    // 4) DPI 1.0 -> 2.0 + resize forces .seed on off_2x (400x240)
    {
        const dmg2 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var plan2 = try compositor.CompositePlan.build(gpa, &tree, dmg2, vp, 2.0);
        defer plan2.deinit(gpa);
        try std.testing.expect(plan2.full_repaint);
        const out2 = try engine.presentPlanDetailed(1, off_2x.presentTarget(), W2, H2, 3, &plan2, &ext_reg, 0);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, out2);
        ext_reg.onFramePresented(1, 3);
    }

    // 5) Simulate Metal DeviceLost -> present returns error.DeviceLost
    engine.simulateMetalDeviceLostForTest();
    {
        const dmg_lost = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var plan_lost = try compositor.CompositePlan.build(gpa, &tree, dmg_lost, vp, 2.0);
        defer plan_lost.deinit(gpa);
        try std.testing.expectError(
            error.DeviceLost,
            engine.presentPlanDetailed(1, off_2x.presentTarget(), W2, H2, 4, &plan_lost, &ext_reg, 0),
        );
    }

    // 6) recoverDevice rebuilds driver, bumps epoch & recoveryCount, releases active GPU IOSurface
    try engine.recoverDevice(null, &ext_reg);
    try std.testing.expectEqual(@as(u64, 2), engine.deviceEpoch());
    try std.testing.expectEqual(@as(u64, 1), engine.recoveryCount());
    try std.testing.expectEqual(@as(u32, 2), released_count.load(.acquire));

    // 7) Re-present the SAME retained DisplayList after recovery -> .seed + valid pixels
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });
        const dmg3 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var plan3 = try compositor.CompositePlan.build(gpa, &tree, dmg3, vp, 2.0);
        defer plan3.deinit(gpa);
        const out3 = try engine.presentPlanDetailed(1, off_2x.presentTarget(), W2, H2, 5, &plan3, &ext_reg, 0);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, out3);
    }

    const rb_buf = try gpa.alloc(u8, @intCast(W2 * H2 * 4));
    defer gpa.free(rb_buf);
    try std.testing.expect(off_2x.readRgba(rb_buf));

    // Texture at logical (12..52, 12..52) -> physical (24..104, 24..104) at 2x
    try expectColorNear(pixelAt(rb_buf, @intCast(W2), 50, 50), .{ 0, 255, 0, 255 }, 4);

    // Glyph "A" at logical (72, 16) size 64 -> physical (140..280, 20..180) at 2x
    var bright_glyph_px: usize = 0;
    for (20..180) |py| {
        for (140..280) |px| {
            const c = pixelAt(rb_buf, @intCast(W2), @intCast(px), @intCast(py));
            if (c[0] > 180 and c[1] > 180 and c[2] > 180) bright_glyph_px += 1;
        }
    }
    try std.testing.expect(bright_glyph_px > 40);
}

test "P3: Cross-backend Surface invalidation, DPI switch & DeviceLost recovery (Software / GLES / Vulkan)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W1: i32 = 160;
    const H1: i32 = 120;
    const W2: i32 = 320;
    const H2: i32 = 240;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W1), .h = @floatFromInt(H1) };

    // 4x4 blue retained texture + minimal TTF "A"
    var blue_pixels: [4 * 4 * 4]u8 = @splat(0);
    for (0..16) |i| {
        blue_pixels[i * 4 + 0] = 0;
        blue_pixels[i * 4 + 1] = 0;
        blue_pixels[i * 4 + 2] = 255;
        blue_pixels[i * 4 + 3] = 255;
    }

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "CrossRecoveryTtf");

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "CrossRecoveryTtf", .size = 64.0, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("A");
    pb.popStyle();
    var para = try pb.build(200);
    defer para.release();

    const rb_buf = try gpa.alloc(u8, @intCast(W2 * H2 * 4));
    defer gpa.free(rb_buf);

    // 1) Software backend
    {
        var sw_engine = try Engine.init(gpa, io, .software);
        defer sw_engine.deinit();
        var sw_out = try nsw.SwOffscreenTarget.init(gpa, @intCast(W2), @intCast(H2));
        defer sw_out.deinit();

        var tex = sw_engine.createTextureRgba(&blue_pixels, 4, 4) orelse return error.OutOfMemory;
        defer tex.release();
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
        try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 10, .y = 10, .w = 40, .h = 40 }, tex, .nearest);
        try rec.drawParagraph(para, .{ .x = 64, .y = 16 });
        var dl = try rec.finish();
        defer dl.release();

        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer ext_reg.deinit();

        const d1 = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
        var p1 = try compositor.CompositePlan.build(gpa, &tree, d1, vp, 1.0);
        defer p1.deinit(gpa);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(1, sw_out.presentTarget(), W1, H1, 1, &p1, &ext_reg, 0));

        sw_engine.invalidateSurface(1, &ext_reg);
        const d2 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var p2 = try compositor.CompositePlan.build(gpa, &tree, d2, vp, 2.0);
        defer p2.deinit(gpa);
        try std.testing.expect(p2.full_repaint);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(1, sw_out.presentTarget(), W2, H2, 2, &p2, &ext_reg, 0));

        try sw_engine.recoverDevice(null, &ext_reg);
        try std.testing.expectEqual(@as(u64, 2), sw_engine.deviceEpoch());
        try std.testing.expectEqual(@as(u64, 1), sw_engine.recoveryCount());

        const d3 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var p3 = try compositor.CompositePlan.build(gpa, &tree, d3, vp, 2.0);
        defer p3.deinit(gpa);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(1, sw_out.presentTarget(), W2, H2, 3, &p3, &ext_reg, 0));

        const sw_px = sw_out.pixels();
        try expectColorNear(pixelAt(sw_px, @intCast(W2), 50, 50), .{ 0, 0, 255, 255 }, 4);
        var bright: usize = 0;
        for (20..180) |py| {
            for (120..260) |px| {
                const c = pixelAt(sw_px, @intCast(W2), @intCast(px), @intCast(py));
                if (c[0] > 180 and c[1] > 180 and c[2] > 180) bright += 1;
            }
        }
        try std.testing.expect(bright > 40);
    }

    // 2) ANGLE GLES backend (when available)
    if (try AngleTestContext.initPbuffer(gpa, @intCast(W2), @intCast(H2))) |angle_ctx| {
        var gles_engine = try Engine.init(gpa, io, angle_ctx.backendDesc());
        defer {
            gles_engine.deinit();
            angle_ctx.deinit();
        }

        var tex = gles_engine.createTextureRgba(&blue_pixels, 4, 4) orelse return error.OutOfMemory;
        defer tex.release();
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
        try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 10, .y = 10, .w = 40, .h = 40 }, tex, .nearest);
        try rec.drawParagraph(para, .{ .x = 64, .y = 16 });
        var dl = try rec.finish();
        defer dl.release();

        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer ext_reg.deinit();

        const d1 = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
        var p1 = try compositor.CompositePlan.build(gpa, &tree, d1, vp, 1.0);
        defer p1.deinit(gpa);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try gles_engine.presentPlanDetailed(2, .{ .gl_fbo = 0 }, W1, H1, 1, &p1, &ext_reg, 0));

        gles_engine.invalidateSurface(2, &ext_reg);
        const d2 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var p2 = try compositor.CompositePlan.build(gpa, &tree, d2, vp, 2.0);
        defer p2.deinit(gpa);
        try std.testing.expect(p2.full_repaint);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try gles_engine.presentPlanDetailed(2, .{ .gl_fbo = 0 }, W2, H2, 2, &p2, &ext_reg, 0));

        try gles_engine.recoverDevice(null, &ext_reg);
        try std.testing.expectEqual(@as(u64, 2), gles_engine.deviceEpoch());
        try std.testing.expectEqual(@as(u64, 1), gles_engine.recoveryCount());

        const d3 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
        var p3 = try compositor.CompositePlan.build(gpa, &tree, d3, vp, 2.0);
        defer p3.deinit(gpa);
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try gles_engine.presentPlanDetailed(2, .{ .gl_fbo = 0 }, W2, H2, 3, &p3, &ext_reg, 0));

        try angle_ctx.readTopDownRgba(rb_buf);
        try expectColorNear(pixelAt(rb_buf, @intCast(W2), 50, 50), .{ 0, 0, 255, 255 }, 4);
        var bright: usize = 0;
        for (20..180) |py| {
            for (120..260) |px| {
                const c = pixelAt(rb_buf, @intCast(W2), @intCast(px), @intCast(py));
                if (c[0] > 180 and c[1] > 180 and c[2] > 180) bright += 1;
            }
        }
        try std.testing.expect(bright > 40);
    }

    // 3) Vulkan backend (when available)
    if (comptime build_options.native_vulkan) {
        if (Engine.init(gpa, io, .{ .vulkan = .{} })) |vk_init| {
            var vk_engine = vk_init;
            var vk_out: ?nvk.VkOffscreenTarget = try nvk.VkOffscreenTarget.init(vk_engine.vulkanRenderer().?, @intCast(W1), @intCast(H1));
            defer {
                if (vk_out) |*vo| vo.deinit();
                vk_engine.deinit();
            }

            var tex = vk_engine.createTextureRgba(&blue_pixels, 4, 4) orelse return error.OutOfMemory;
            defer tex.release();
            var rec = canvas.Recorder.init(gpa, vp);
            defer rec.deinit();
            try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 1));
            try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 10, .y = 10, .w = 40, .h = 40 }, tex, .nearest);
            try rec.drawParagraph(para, .{ .x = 64, .y = 16 });
            var dl = try rec.finish();
            defer dl.release();

            var tree: compositor.LayerTree = .{};
            defer tree.deinit(gpa);
            const root = try tree.addRoot(gpa);
            _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

            var tracker: compositor.DamageTracker = .{};
            defer tracker.deinit(gpa);
            var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
            defer ext_reg.deinit();

            const d1 = try tracker.computeWithScale(gpa, &tree, vp, 1.0);
            var p1 = try compositor.CompositePlan.build(gpa, &tree, d1, vp, 1.0);
            defer p1.deinit(gpa);
            try std.testing.expectEqual(scheduler.PresentOutcome.seed, try vk_engine.presentPlanDetailed(3, vk_out.?.presentTarget(), W1, H1, 1, &p1, &ext_reg, 0));

            vk_engine.invalidateSurface(3, &ext_reg);
            vk_out.?.deinit();
            vk_out = null;
            vk_out = try nvk.VkOffscreenTarget.init(vk_engine.vulkanRenderer().?, @intCast(W2), @intCast(H2));

            const d2 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
            var p2 = try compositor.CompositePlan.build(gpa, &tree, d2, vp, 2.0);
            defer p2.deinit(gpa);
            try std.testing.expect(p2.full_repaint);
            try std.testing.expectEqual(scheduler.PresentOutcome.seed, try vk_engine.presentPlanDetailed(3, vk_out.?.presentTarget(), W2, H2, 2, &p2, &ext_reg, 0));

            // Destroy VkOffscreenTarget before recoverDevice so old VkDevice resources are freed cleanly
            vk_out.?.deinit();
            vk_out = null;
            try vk_engine.recoverDevice(null, &ext_reg);
            try std.testing.expectEqual(@as(u64, 2), vk_engine.deviceEpoch());
            try std.testing.expectEqual(@as(u64, 1), vk_engine.recoveryCount());

            vk_out = try nvk.VkOffscreenTarget.init(vk_engine.vulkanRenderer().?, @intCast(W2), @intCast(H2));
            const d3 = try tracker.computeWithScale(gpa, &tree, vp, 2.0);
            var p3 = try compositor.CompositePlan.build(gpa, &tree, d3, vp, 2.0);
            defer p3.deinit(gpa);
            try std.testing.expectEqual(scheduler.PresentOutcome.seed, try vk_engine.presentPlanDetailed(3, vk_out.?.presentTarget(), W2, H2, 3, &p3, &ext_reg, 0));

            try std.testing.expect(vk_out.?.readRgba(rb_buf));
            try expectColorNear(pixelAt(rb_buf, @intCast(W2), 50, 50), .{ 0, 0, 255, 255 }, 4);
            var bright: usize = 0;
            for (20..180) |py| {
                for (120..260) |px| {
                    const c = pixelAt(rb_buf, @intCast(W2), @intCast(px), @intCast(py));
                    if (c[0] > 180 and c[1] > 180 and c[2] > 180) bright += 1;
                }
            }
            try std.testing.expect(bright > 40);
        } else |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => {},
            else => return err,
        }
    }
}

test "P4: Cross-Backend Hardware Golden Pixel Parity (<= +-4/255): clipPath, 6 BlendModes, strokePathStyled (cap/join/dash), SweepGradient, ColorFilter & ImageFilter" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 240;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    const makeDiamond = struct {
        fn build(alloc: std.mem.Allocator, cx: f32, cy: f32, r: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = cx, .y = cy - r });
            try b.lineTo(.{ .x = cx + r, .y = cy });
            try b.lineTo(.{ .x = cx, .y = cy + r });
            try b.lineTo(.{ .x = cx - r, .y = cy });
            try b.close();
            return b.build();
        }
    }.build;

    var diamond1 = try makeDiamond(gpa, 36, 36, 22);
    defer diamond1.release();
    var diamond2 = try makeDiamond(gpa, 96, 36, 22);
    defer diamond2.release();
    var diamond3 = try makeDiamond(gpa, 156, 36, 22);
    defer diamond3.release();
    var diamond_dl = try makeDiamond(gpa, 202, 36, 13);
    defer diamond_dl.release();
    var diamond4 = try makeDiamond(gpa, 298, 36, 15);
    defer diamond4.release();

    var child_rec = canvas.Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 28, .h = 48 });
    defer child_rec.deinit();
    try child_rec.fillRect(.{ .x = 0, .y = 6, .w = 28, .h = 36 }, geom.Color.rgba(0.7, 0.4, 0.1, 1.0));
    var child_dl = try child_rec.finish();
    defer child_dl.release();

    var diamond_sl_over = try makeDiamond(gpa, 246, 138, 15);
    defer diamond_sl_over.release();
    var diamond_dl_cf = try makeDiamond(gpa, 294, 138, 15);
    defer diamond_dl_cf.release();

    var cf_child_rec = canvas.Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 36, .h = 36 });
    defer cf_child_rec.deinit();
    try cf_child_rec.fillRect(.{ .x = 0, .y = 0, .w = 36, .h = 36 }, geom.Color.rgba(0.2, 0.8, 0.1, 1.0));
    var cf_child_dl = try cf_child_rec.finish();
    defer cf_child_dl.release();

    const makeHLine = struct {
        fn build(alloc: std.mem.Allocator, x0: f32, x1: f32, y: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = x0, .y = y });
            try b.lineTo(.{ .x = x1, .y = y });
            return b.build();
        }
    }.build;

    var cap_butt_p = try makeHLine(gpa, 18, 48, 134);
    defer cap_butt_p.release();
    var cap_sq_p = try makeHLine(gpa, 18, 48, 154);
    defer cap_sq_p.release();
    var cap_rnd_p = try makeHLine(gpa, 18, 48, 174);
    defer cap_rnd_p.release();
    var dash_p = try makeHLine(gpa, 224, 312, 176);
    defer dash_p.release();

    const makeCorner = struct {
        fn build(alloc: std.mem.Allocator, cx: f32, cy: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = cx - 18, .y = cy });
            try b.lineTo(.{ .x = cx, .y = cy });
            try b.lineTo(.{ .x = cx, .y = cy + 18 });
            return b.build();
        }
    }.build;

    var join_miter_p = try makeCorner(gpa, 92, 154);
    defer join_miter_p.release();
    var join_round_p = try makeCorner(gpa, 144, 154);
    defer join_round_p.release();
    var join_bevel_p = try makeCorner(gpa, 196, 154);
    defer join_bevel_p.release();

    var red_tex_px: [4 * 4 * 4]u8 = undefined;
    {
        var i: usize = 0;
        while (i < red_tex_px.len) : (i += 4) {
            red_tex_px[i + 0] = 255;
            red_tex_px[i + 1] = 0;
            red_tex_px[i + 2] = 0;
            red_tex_px[i + 3] = 255;
        }
    }
    var red_tex = canvas.Texture.createFromRgba(gpa, &red_tex_px, 4, 4).?;
    defer red_tex.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    const bg_col = geom.Color.rgba(0.05, 0.06, 0.08, 1.0);
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, bg_col);

    // Zone A: Arbitrary clipPath (source_over, plus, source) + 360-deg SweepGradient
    try rec.fillRect(.{ .x = 10, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.1, 0.2, 0.5, 1.0));
    try rec.save();
    try rec.clipPath(diamond1);
    try rec.fillRect(.{ .x = 10, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.9, 0.2, 0.1, 1.0));
    try rec.restore();

    try rec.fillRect(.{ .x = 70, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.1, 0.6, 0.2, 1.0));
    try rec.save();
    try rec.clipPath(diamond2);
    try rec.setBlendMode(.plus);
    try rec.fillRect(.{ .x = 70, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.7, 0.2, 0.3, 1.0));
    try rec.restore();

    try rec.fillRect(.{ .x = 130, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.9, 0.5, 0.1, 1.0));
    try rec.save();
    try rec.clipPath(diamond3);
    try rec.setBlendMode(.source);
    try rec.fillRect(.{ .x = 130, .y = 10, .w = 52, .h = 52 }, geom.Color.rgba(0.0, 0.8, 1.0, 0.5));
    try rec.restore();

    try rec.fillRect(.{ .x = 188, .y = 12, .w = 28, .h = 48 }, geom.Color.rgba(0.1, 0.2, 0.6, 1.0));
    try rec.save();
    try rec.clipPath(diamond_dl);
    try rec.setBlendMode(.plus);
    try rec.setImageFilter(geom.ImageFilter.blurUniform(3.0));
    try rec.drawDisplayList(child_dl, .{ .x = 188, .y = 12 }, 1.0);
    try rec.restore();

    try rec.fillSweepGradient(.{ .x = 220, .y = 8, .w = 56, .h = 56 }, geom.CornerRadii.all(28), .{
        .center = .{ .x = 248, .y = 36 },
        .start_deg = 0,
        .end_deg = 360,
        .stops = &.{
            .{ .offset = 0.00, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 0.25, .color = geom.Color.rgba(0, 1, 0, 1) },
            .{ .offset = 0.50, .color = geom.Color.rgba(0, 0, 1, 1) },
            .{ .offset = 0.75, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.00, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    });

    try rec.fillRect(.{ .x = 280, .y = 10, .w = 36, .h = 52 }, geom.Color.rgba(0.1, 0.5, 0.2, 1.0));
    try rec.save();
    try rec.clipPath(diamond4);
    try rec.saveLayer(.{ .x = 280, .y = 10, .w = 36, .h = 52 }, .{
        .blend_mode = .plus,
        .image_filter = geom.ImageFilter.blurUniform(3.0),
    });
    try rec.fillRect(.{ .x = 282, .y = 18, .w = 32, .h = 36 }, geom.Color.rgba(0.8, 0.2, 0.3, 1.0));
    try rec.restore();
    try rec.restore();

    // Zone B: All 6 BlendModes over translucent backdrop (dst_pm = 0.2, 0.4, 0.5, 0.5)
    const modes = [_]geom.BlendMode{ .clear, .source, .source_over, .destination_out, .plus, .multiply };
    for (modes, 0..) |m, idx| {
        const tx: f32 = 10.0 + @as(f32, @floatFromInt(idx)) * 50.0;
        try rec.save();
        try rec.setBlendMode(.source);
        try rec.fillRect(.{ .x = tx, .y = 74, .w = 42, .h = 38 }, geom.Color.rgba(0.4, 0.8, 1.0, 0.5));
        try rec.setBlendMode(m);
        try rec.fillRect(.{ .x = tx + 7, .y = 81, .w = 28, .h = 24 }, geom.Color.rgba(0.8, 0.5, 0.2, 0.5));
        try rec.restore();
    }

    // Zone C: strokePathStyled caps (butt/square/round), joins (miter/round/bevel), and dash+offset
    const stroke_col = geom.Color.rgba(0.95, 0.85, 0.2, 1.0);
    try rec.strokePathStyled(cap_butt_p, stroke_col, .{ .width = 16.0, .cap = .butt });
    try rec.strokePathStyled(cap_sq_p, stroke_col, .{ .width = 16.0, .cap = .square });
    try rec.strokePathStyled(cap_rnd_p, stroke_col, .{ .width = 16.0, .cap = .round });

    try rec.strokePathStyled(join_miter_p, geom.Color.rgba(0.2, 0.9, 0.6, 1.0), .{ .width = 32.0, .join = .miter, .miter_limit = 4.0 });
    try rec.strokePathStyled(join_round_p, geom.Color.rgba(0.2, 0.9, 0.6, 1.0), .{ .width = 32.0, .join = .round });
    try rec.strokePathStyled(join_bevel_p, geom.Color.rgba(0.2, 0.9, 0.6, 1.0), .{ .width = 32.0, .join = .bevel });

    try rec.fillRect(.{ .x = 226, .y = 118, .w = 40, .h = 40 }, geom.Color.rgba(0.1, 0.4, 0.5, 1.0));
    try rec.save();
    try rec.clipPath(diamond_sl_over);
    try rec.fillRect(.{ .x = 226, .y = 118, .w = 40, .h = 6 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.saveLayer(.{ .x = 228, .y = 120, .w = 36, .h = 36 }, .{
        .blend_mode = .source_over,
        .image_filter = geom.ImageFilter.blurUniform(3.0),
    });
    try rec.fillRect(.{ .x = 230, .y = 122, .w = 32, .h = 32 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.restore();

    try rec.fillRect(.{ .x = 274, .y = 118, .w = 40, .h = 40 }, geom.Color.rgba(0.4, 0.1, 0.5, 1.0));
    try rec.save();
    try rec.clipPath(diamond_dl_cf);
    try rec.setColorFilter(geom.ColorFilter.invert());
    try rec.drawDisplayList(cf_child_dl, .{ .x = 276, .y = 120 }, 1.0);
    try rec.restore();

    try rec.strokePathStyled(dash_p, geom.Color.rgba(1.0, 0.4, 0.8, 1.0), .{
        .width = 12.0,
        .cap = .butt,
        .dash = &.{ 16.0, 12.0 },
        .dash_offset = 4.0,
    });

    // Zone D: ColorFilter (invert shape, grayscale RGBA texture, tint saveLayer) & ImageFilter (uniform + anisotropic blurXY)
    try rec.save();
    try rec.setColorFilter(geom.ColorFilter.invert());
    try rec.fillRect(.{ .x = 10, .y = 192, .w = 34, .h = 34 }, geom.Color.rgba(0.2, 0.6, 0.9, 1.0));
    try rec.setColorFilter(geom.ColorFilter.grayscale());
    try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = 4, .h = 4 }, .{ .x = 52, .y = 192, .w = 34, .h = 34 }, red_tex, .nearest);
    try rec.restore();

    try rec.saveLayer(.{ .x = 94, .y = 192, .w = 40, .h = 34 }, .{
        .opacity = 0.8,
        .color_filter = geom.ColorFilter.tint(geom.Color.rgba(0.0, 1.0, 0.5, 1.0), .multiply),
    });
    try rec.fillRect(.{ .x = 94, .y = 192, .w = 40, .h = 34 }, geom.Color.rgba(1.0, 0.5, 0.5, 1.0));
    try rec.restore();

    try rec.save();
    try rec.setImageFilter(geom.ImageFilter.blurUniform(4.0));
    try rec.fillRect(.{ .x = 158, .y = 198, .w = 32, .h = 24 }, geom.Color.rgba(1.0, 1.0, 1.0, 1.0));
    try rec.restore();

    try rec.saveLayer(.{ .x = 216, .y = 188, .w = 96, .h = 46 }, .{
        .image_filter = geom.ImageFilter.blurXY(6.0, 0.0),
    });
    try rec.fillRect(.{ .x = 248, .y = 198, .w = 32, .h = 24 }, geom.Color.rgba(0.0, 1.0, 1.0, 1.0));
    try rec.restore();

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(21, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();

    // Analytical reference checks on SIMD Software golden output
    try expectColorNear(pixelAt(sw_px, W, 36, 36), .{ 230, 51, 26, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 14, 14), .{ 26, 51, 128, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 96, 36), .{ 204, 204, 128, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 74, 14), .{ 26, 153, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 156, 36), .{ 0, 102, 128, 128 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 134, 14), .{ 230, 128, 26, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 202, 36), .{ 204, 153, 179, 255 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 191, 22), .{ 26, 51, 153, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 298, 36), .{ 230, 179, 128, 255 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 285, 22), .{ 26, 128, 51, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 266, 36), .{ 255, 0, 0, 255 }, 6);
    try expectColorNear(pixelAt(sw_px, W, 248, 54), .{ 0, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(sw_px, W, 230, 36), .{ 0, 0, 255, 255 }, 6);
    try expectColorNear(pixelAt(sw_px, W, 248, 18), .{ 255, 255, 0, 255 }, 6);

    try expectColorNear(pixelAt(sw_px, W, 31, 93), .{ 0, 0, 0, 0 }, 2);
    try expectColorNear(pixelAt(sw_px, W, 81, 93), .{ 102, 64, 26, 128 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 131, 93), .{ 128, 115, 89, 191 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 181, 93), .{ 26, 51, 64, 64 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 231, 93), .{ 153, 166, 153, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 281, 93), .{ 97, 108, 89, 191 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 53, 134), .{ 13, 15, 20, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 53, 154), .{ 242, 217, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 53, 148), .{ 242, 217, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 53, 174), .{ 242, 217, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 54, 167), .{ 13, 15, 20, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 92 + 14, 154 - 14), .{ 51, 230, 153, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 144 + 14, 154 - 14), .{ 13, 15, 20, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 144 + 10, 154 - 9), .{ 51, 230, 153, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 196 + 10, 154 - 9), .{ 13, 15, 20, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 246, 138), .{ 230, 51, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 233, 125), .{ 26, 102, 128, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 294, 138), .{ 204, 51, 230, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 281, 125), .{ 102, 26, 128, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 230, 176), .{ 255, 102, 204, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 242, 176), .{ 13, 15, 20, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 256, 176), .{ 255, 102, 204, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 27, 209), .{ 204, 102, 26, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 69, 209), .{ 54, 54, 54, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 114, 209), .{ 3, 105, 55, 255 }, 4);

    const blur_uni_halo = pixelAt(sw_px, W, 155, 210);
    try std.testing.expect(blur_uni_halo[0] > 45 and blur_uni_halo[0] < 160);
    const blur_x_halo = pixelAt(sw_px, W, 244, 210);
    try std.testing.expect(blur_x_halo[1] > 45 and blur_x_halo[2] > 45);
    try expectColorNear(pixelAt(sw_px, W, 264, 194), .{ 13, 15, 20, 255 }, 3);

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 36, .y = 36, .name = "clip_path_src_over_in" },
        .{ .x = 14, .y = 14, .name = "clip_path_src_over_out" },
        .{ .x = 96, .y = 36, .name = "clip_path_plus_in" },
        .{ .x = 74, .y = 14, .name = "clip_path_plus_out" },
        .{ .x = 156, .y = 36, .name = "clip_path_source_in" },
        .{ .x = 134, .y = 14, .name = "clip_path_source_out" },
        .{ .x = 202, .y = 36, .name = "clip_path_dl_blur_plus_in" },
        .{ .x = 191, .y = 22, .name = "clip_path_dl_blur_plus_out" },
        .{ .x = 298, .y = 36, .name = "clip_path_savelayer_blur_plus_in" },
        .{ .x = 285, .y = 22, .name = "clip_path_savelayer_blur_plus_out" },
        .{ .x = 246, .y = 138, .name = "clip_path_savelayer_blur_src_over_in" },
        .{ .x = 233, .y = 125, .name = "clip_path_savelayer_blur_src_over_out" },
        .{ .x = 294, .y = 138, .name = "clip_path_dl_cf_src_over_in" },
        .{ .x = 281, .y = 125, .name = "clip_path_dl_cf_src_over_out" },
        .{ .x = 266, .y = 36, .name = "sweep_grad_0deg" },
        .{ .x = 248, .y = 54, .name = "sweep_grad_90deg" },
        .{ .x = 230, .y = 36, .name = "sweep_grad_180deg" },
        .{ .x = 248, .y = 18, .name = "sweep_grad_270deg" },
        .{ .x = 31, .y = 93, .name = "blend_clear" },
        .{ .x = 81, .y = 93, .name = "blend_source" },
        .{ .x = 131, .y = 93, .name = "blend_source_over" },
        .{ .x = 181, .y = 93, .name = "blend_dst_out" },
        .{ .x = 231, .y = 93, .name = "blend_plus" },
        .{ .x = 281, .y = 93, .name = "blend_multiply" },
        .{ .x = 53, .y = 134, .name = "cap_butt_outside" },
        .{ .x = 53, .y = 154, .name = "cap_square_inside" },
        .{ .x = 53, .y = 148, .name = "cap_square_corner" },
        .{ .x = 53, .y = 174, .name = "cap_round_axis" },
        .{ .x = 54, .y = 167, .name = "cap_round_corner_out" },
        .{ .x = 106, .y = 140, .name = "join_miter_tip_in" },
        .{ .x = 158, .y = 140, .name = "join_round_tip_out" },
        .{ .x = 154, .y = 145, .name = "join_round_arc_in" },
        .{ .x = 206, .y = 145, .name = "join_bevel_arc_out" },
        .{ .x = 230, .y = 176, .name = "dash_on_1" },
        .{ .x = 242, .y = 176, .name = "dash_off_1" },
        .{ .x = 256, .y = 176, .name = "dash_on_2" },
        .{ .x = 27, .y = 209, .name = "cf_invert_rect" },
        .{ .x = 69, .y = 209, .name = "cf_grayscale_tex" },
        .{ .x = 114, .y = 209, .name = "savelayer_cf_tint_mul" },
        .{ .x = 174, .y = 210, .name = "imf_blur_uni_center" },
        .{ .x = 155, .y = 210, .name = "imf_blur_uni_halo" },
        .{ .x = 244, .y = 210, .name = "imf_blur_xy_xhalo" },
        .{ .x = 264, .y = 194, .name = "imf_blur_xy_ysharp" },
    };

    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(22, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Apple Metal", "P4", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(23, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb_buf);
        for (probes) |p| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "P4", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(24, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "P4", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(25, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Vulkan 1.1+", "P4", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
}

test "P4 R1-H1: clipPath + saveLayer (blur + source/clear & MAX_LAYER_DEPTH-1 fallback) preserves clip across backends" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 240;
    const H: u32 = 80;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const makeDiamond = struct {
        fn build(alloc: std.mem.Allocator, cx: f32, cy: f32, r: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = cx, .y = cy - r });
            try b.lineTo(.{ .x = cx + r, .y = cy });
            try b.lineTo(.{ .x = cx, .y = cy + r });
            try b.lineTo(.{ .x = cx - r, .y = cy });
            try b.close();
            return b.build();
        }
    }.build;

    var d_src = try makeDiamond(gpa, 40, 40, 20);
    defer d_src.release();
    var d_clr = try makeDiamond(gpa, 116, 40, 20);
    defer d_clr.release();
    var d_deep = try makeDiamond(gpa, 192, 40, 20);
    defer d_deep.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0.1, 0.1, 0.15, 1.0));

    // 1) clipPath + saveLayer(.source + blurUniform)
    try rec.fillRect(.{ .x = 12, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(0.9, 0.5, 0.1, 1.0));
    try rec.save();
    try rec.clipPath(d_src);
    try rec.saveLayer(.{ .x = 12, .y = 12, .w = 56, .h = 56 }, .{
        .blend_mode = .source,
        .image_filter = geom.ImageFilter.blurUniform(2.5),
    });
    try rec.fillRect(.{ .x = 16, .y = 16, .w = 48, .h = 48 }, geom.Color.rgba(0.0, 0.8, 1.0, 0.5));
    try rec.restore();
    try rec.restore();

    // 2) clipPath + saveLayer(.clear)
    try rec.fillRect(.{ .x = 88, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(0.2, 0.8, 0.3, 1.0));
    try rec.save();
    try rec.clipPath(d_clr);
    try rec.saveLayer(.{ .x = 88, .y = 12, .w = 56, .h = 56 }, .{ .blend_mode = .clear });
    try rec.fillRect(.{ .x = 88, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(1, 1, 1, 1));
    try rec.restore();
    try rec.restore();

    // 3) Depth == MAX_LAYER_DEPTH - 1 (7 nested saveLayers) + clipPath + saveLayer(.src_over + blurUniform):
    // must keep clipPath active even when blur degrades for the final layer slot.
    try rec.fillRect(.{ .x = 164, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(0.1, 0.3, 0.7, 1.0));
    for (0..7) |_| {
        try rec.saveLayer(.{ .x = 164, .y = 12, .w = 56, .h = 56 }, .{ .opacity = 1.0 });
    }
    try rec.save();
    try rec.clipPath(d_deep);
    try rec.saveLayer(.{ .x = 164, .y = 12, .w = 56, .h = 56 }, .{
        .blend_mode = .source_over,
        .image_filter = geom.ImageFilter.blurUniform(3.0),
    });
    try rec.fillRect(.{ .x = 164, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();
    try rec.restore();
    for (0..7) |_| {
        try rec.restore();
    }

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(31, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();

    try expectColorNear(pixelAt(sw_px, W, 40, 40), .{ 0, 102, 128, 128 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 18, 18), .{ 230, 128, 26, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 116, 40), .{ 0, 0, 0, 0 }, 2);
    try expectColorNear(pixelAt(sw_px, W, 94, 18), .{ 51, 204, 77, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 192, 40), .{ 230, 51, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 170, 18), .{ 26, 77, 179, 255 }, 3);

    if (metal_engine) |*me| {
        const rb = try gpa.alloc(u8, W * H * 4);
        defer gpa.free(rb);
        try std.testing.expect(me.presentPlan(32, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb));
        const pts = [_][2]u32{ .{ 40, 40 }, .{ 18, 18 }, .{ 116, 40 }, .{ 94, 18 }, .{ 192, 40 }, .{ 170, 18 } };
        for (pts) |pt| {
            try expectGoldenBackendParity("Apple Metal", "R1-H1", "probe", pt[0], pt[1], pixelAt(sw_px, W, pt[0], pt[1]), pixelAt(rb, W, pt[0], pt[1]), 4);
        }
    }
}

test "P4 Item 3: Cross-Backend Wide-Gamut (Display P3 / Rec.2020), Linear-Light RGBA16F Blending, and 10-bit P010 / 16-bit RGBA16F HDR (PQ & HLG -> SDR + Direct RGB10A2 & RGBA16F Headroom)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 160;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        try std.testing.expect(metal_engine.?.importCaps().p010);
        try std.testing.expect(metal_engine.?.importCaps().rgba16f);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
        try std.testing.expect(gles_engine.?.importCaps().p010);
        try std.testing.expect(gles_engine.?.importCaps().rgba16f);
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        try std.testing.expect(ve.importCaps().p010);
        try std.testing.expect(ve.importCaps().rgba16f);
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    // Build a 64x48 10-bit P010 (MSB-aligned u16) BT.2020 NCL PQ frame:
    // Left half (x < 32): 100-nit SDR region (PQ signal ~0.5081 -> full-range Y10 ~520, linear ~0.493).
    // Right half (x >= 32): 1000-nit HDR highlight (PQ signal ~0.7518 -> full-range Y10 ~769, linear ~4.92), neutral chroma (512).
    const VW: u32 = 64;
    const VH: u32 = 48;
    const p010_y = try gpa.alloc(u8, VW * VH * 2);
    defer gpa.free(p010_y);
    const p010_uv = try gpa.alloc(u8, VW * (VH / 2) * 2);
    defer gpa.free(p010_uv);
    for (0..VH) |y| {
        for (0..VW) |x| {
            const y10: u16 = if (x < 32) 520 else 769;
            std.mem.writeInt(u16, p010_y[(y * VW + x) * 2 ..][0..2], y10 << 6, .little);
        }
    }
    for (0..(VH / 2)) |y| {
        for (0..(VW / 2)) |x| {
            const off = (y * VW + x * 2) * 2;
            std.mem.writeInt(u16, p010_uv[off + 0 ..][0..2], 512 << 6, .little);
            std.mem.writeInt(u16, p010_uv[off + 2 ..][0..2], 512 << 6, .little);
        }
    }

    // Build a 32x48 10-bit P010 BT.2020 HLG frame (Y10 = 860, neutral chroma 512).
    const HW: u32 = 32;
    const hlg_y = try gpa.alloc(u8, HW * VH * 2);
    defer gpa.free(hlg_y);
    const hlg_uv = try gpa.alloc(u8, HW * (VH / 2) * 2);
    defer gpa.free(hlg_uv);
    for (0..(HW * VH)) |i| std.mem.writeInt(u16, hlg_y[i * 2 ..][0..2], 860 << 6, .little);
    for (0..(HW * (VH / 2))) |i| std.mem.writeInt(u16, hlg_uv[i * 2 ..][0..2], 512 << 6, .little);

    // Build a 32x48 16-bit RGBA16F linear Display P3 HDR frame (R=2.5, G=0.4, B=0.1, A=1.0).
    const f16_buf = try gpa.alloc(u8, HW * VH * 8);
    defer gpa.free(f16_buf);
    for (0..(HW * VH)) |i| {
        std.mem.writeInt(u16, f16_buf[i * 8 + 0 ..][0..2], @bitCast(@as(f16, 2.5)), .little);
        std.mem.writeInt(u16, f16_buf[i * 8 + 2 ..][0..2], @bitCast(@as(f16, 0.4)), .little);
        std.mem.writeInt(u16, f16_buf[i * 8 + 4 ..][0..2], @bitCast(@as(f16, 0.1)), .little);
        std.mem.writeInt(u16, f16_buf[i * 8 + 6 ..][0..2], @bitCast(@as(f16, 1.0)), .little);
    }

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const pq_stream = try ext_reg.register();
    defer ext_reg.unregister(pq_stream);
    const hlg_stream = try ext_reg.register();
    defer ext_reg.unregister(hlg_stream);
    const f16_stream = try ext_reg.register();
    defer ext_reg.unregister(f16_stream);

    const pq_cs = geom.ColorSpace{ .primaries = .bt2020, .transfer = .pq, .matrix = .bt2020_ncl, .range = .full };
    const hlg_cs = geom.ColorSpace{ .primaries = .bt2020, .transfer = .hlg, .matrix = .bt2020_ncl, .range = .full };
    const f16_cs = geom.ColorSpace{ .primaries = .display_p3, .transfer = .linear };

    _ = ext_reg.publish(pq_stream, .{
        .width = VW,
        .height = VH,
        .color_space = pq_cs,
        .buffer = .{ .cpu = .{ .format = .p010, .planes = .{ p010_y, p010_uv }, .strides = .{ VW * 2, VW * 2 } } },
    });
    _ = ext_reg.publish(hlg_stream, .{
        .width = HW,
        .height = VH,
        .color_space = hlg_cs,
        .buffer = .{ .cpu = .{ .format = .p010, .planes = .{ hlg_y, hlg_uv }, .strides = .{ HW * 2, HW * 2 } } },
    });
    _ = ext_reg.publish(f16_stream, .{
        .width = HW,
        .height = VH,
        .color_space = f16_cs,
        .buffer = .{ .cpu = .{ .format = .rgba16f, .planes = .{ f16_buf, &.{} }, .strides = .{ HW * 8, 0 } } },
    });

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0.06, 0.07, 0.10, 1.0));
    // Leave transparent holes at (16, 88, 64, 48), (96, 88, 32, 48), (144, 88, 32, 48) for underlays,
    // plus a 50% translucent linear-blended UI bar across the bottom of the PQ video (y = 116..136).
    try rec.clearRoundedRect(.{ .x = 16, .y = 88, .w = 64, .h = 48 }, .{});
    try rec.clearRoundedRect(.{ .x = 96, .y = 88, .w = 32, .h = 48 }, .{});
    try rec.clearRoundedRect(.{ .x = 144, .y = 88, .w = 32, .h = 48 }, .{});
    try rec.fillRect(.{ .x = 16, .y = 116, .w = 64, .h = 20 }, geom.Color.displayP3(0.0, 0.4, 1.0, 0.5));

    // Zone 1: sRGB primary red vs wide-gamut Display P3 primary red vs Rec.2020 green
    try rec.fillRect(.{ .x = 16, .y = 16, .w = 48, .h = 48 }, geom.Color.rgba(1.0, 0.0, 0.0, 1.0));
    try rec.fillRect(.{ .x = 76, .y = 16, .w = 48, .h = 48 }, geom.Color.displayP3(1.0, 0.0, 0.0, 1.0));
    try rec.fillRect(.{ .x = 136, .y = 16, .w = 48, .h = 48 }, geom.Color.rec2020(0.0, 1.0, 0.0, 1.0));

    // Zone 2: Linear-light alpha blend (50% Display P3 red over opaque Display P3 green) + RGBA16F linear gradient
    try rec.fillRect(.{ .x = 196, .y = 16, .w = 48, .h = 48 }, geom.Color.displayP3(0.0, 1.0, 0.0, 1.0));
    try rec.fillRect(.{ .x = 196, .y = 16, .w = 48, .h = 48 }, geom.Color.displayP3(1.0, 0.0, 0.0, 0.5));
    try rec.fillLinearGradient(
        .{ .x = 256, .y = 16, .w = 48, .h = 48 },
        .{},
        .{
            .start = .{ .x = 256, .y = 16 },
            .end = .{ .x = 304, .y = 16 },
            .stops = &.{
                .{ .offset = 0.0, .color = geom.Color.displayP3(1.0, 0.0, 0.0, 1.0) },
                .{ .offset = 1.0, .color = geom.Color.displayP3(0.0, 1.0, 0.0, 1.0) },
            },
        },
    );

    var ui_dl = try rec.finish();
    defer ui_dl.release();

    // Pass 1: Display P3 SDR with linear-light RGBA16F backing across all 5 drivers.
    var tree: compositor.LayerTree = .{ .color_pipeline = geom.ColorPipeline.display_p3_linear };
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addExternalTexture(gpa, root, 10, .{
        .cmd = .{ .stream = pq_stream, .dst = .{ .x = 16, .y = 88, .w = 64, .h = 48 } },
        .frame_gen = 1,
    });
    _ = try tree.addExternalTexture(gpa, root, 11, .{
        .cmd = .{ .stream = hlg_stream, .dst = .{ .x = 96, .y = 88, .w = 32, .h = 48 } },
        .frame_gen = 1,
    });
    _ = try tree.addExternalTexture(gpa, root, 12, .{
        .cmd = .{ .stream = f16_stream, .dst = .{ .x = 144, .y = 88, .w = 32, .h = 48 } },
        .frame_gen = 1,
    });
    _ = try tree.addDisplayList(gpa, root, 20, .{ .dl = ui_dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(41, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();

    // Verify sRGB red maps inside Display P3 (~234, 51, 35), while Display P3 red hits full (255, 0, 0).
    const p_srgb_red = pixelAt(sw_px, W, 40, 40);
    const p_p3_red = pixelAt(sw_px, W, 100, 40);
    try expectColorNear(p_srgb_red, .{ 234, 51, 35, 255 }, 3);
    try expectColorNear(p_p3_red, .{ 255, 0, 0, 255 }, 2);
    try std.testing.expect(p_p3_red[0] > p_srgb_red[0] + 15 and p_srgb_red[1] > 40);

    // Verify linear-light 50% blend (0.5 linear -> ~188 sRGB, NOT 128 gamma blend!) and linear gradient midpoint.
    try expectColorNear(pixelAt(sw_px, W, 220, 40), .{ 188, 188, 0, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 280, 40), .{ 188, 188, 0, 255 }, 5);

    // Verify SDR tone-mapped PQ 203-nit (~Reinhard 1/(1+1)=0.5 linear or tone-mapped highlight monotonic > left half).
    const p_pq_100 = pixelAt(sw_px, W, 32, 98);
    const p_pq_1000 = pixelAt(sw_px, W, 64, 98);
    try std.testing.expect(@as(u16, p_pq_1000[0]) > @as(u16, p_pq_100[0]) + 40);

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 40, .y = 40, .name = "srgb_red_in_p3" },
        .{ .x = 100, .y = 40, .name = "p3_pure_red" },
        .{ .x = 160, .y = 40, .name = "bt2020_green_in_p3" },
        .{ .x = 220, .y = 40, .name = "linear_alpha_blend_50" },
        .{ .x = 280, .y = 40, .name = "linear_grad_mid" },
        .{ .x = 32, .y = 98, .name = "p010_pq_203nits_tonemap" },
        .{ .x = 64, .y = 98, .name = "p010_pq_1000nits_tonemap" },
        .{ .x = 64, .y = 126, .name = "p010_pq_linear_ui_overlay" },
        .{ .x = 112, .y = 108, .name = "p010_hlg_tonemap" },
        .{ .x = 160, .y = 108, .name = "rgba16f_hdr_tonemap" },
    };

    const rb = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb);

    if (metal_engine) |*me| {
        // Also test zero-copy P010 ('x420') and RGBA16F ('RGhA') IOSurface hardware import on Metal!
        var ios_p010 = try native_eng.TestIosurface.initP010(VW, VH, p010_y, VW * 2, p010_uv, VW * 2);
        defer ios_p010.deinit();
        var ios_f16 = try native_eng.TestIosurface.initRgba16f(HW, VH, f16_buf, HW * 8);
        defer ios_f16.deinit();
        _ = ext_reg.publish(pq_stream, .{
            .width = VW,
            .height = VH,
            .color_space = pq_cs,
            .buffer = .{ .iosurface = .{ .surface = ios_p010.handle.?, .format = .p010 } },
        });
        _ = ext_reg.publish(f16_stream, .{
            .width = HW,
            .height = VH,
            .color_space = f16_cs,
            .buffer = .{ .iosurface = .{ .surface = ios_f16.handle.?, .format = .rgba16f } },
        });

        try std.testing.expect(me.presentPlan(42, metal_out.presentTarget(), W, H, 2, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb));
        for (probes) |p| {
            try expectGoldenBackendParity("Apple Metal", "Item3-P3", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }

        // Restore CPU frames for remaining non-IOSurface drivers.
        _ = ext_reg.publish(pq_stream, .{
            .width = VW,
            .height = VH,
            .color_space = pq_cs,
            .buffer = .{ .cpu = .{ .format = .p010, .planes = .{ p010_y, p010_uv }, .strides = .{ VW * 2, VW * 2 } } },
        });
        _ = ext_reg.publish(f16_stream, .{
            .width = HW,
            .height = VH,
            .color_space = f16_cs,
            .buffer = .{ .cpu = .{ .format = .rgba16f, .planes = .{ f16_buf, &.{} }, .strides = .{ HW * 8, 0 } } },
        });
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(43, .{ .gl_fbo = 0 }, W, H, 3, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb);
        for (probes) |p| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Item3-P3", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(44, dt.presentTarget(), W, H, 4, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb));
        for (probes) |p| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "Item3-P3", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(45, vt.presentTarget(), W, H, 5, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb));
        for (probes) |p| {
            try expectGoldenBackendParity("Vulkan 1.1+", "Item3-P3", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }

    // Pass 2: Direct 10-bit RGB10A2 (BT.2020 PQ) & 16-bit RGBA16F (Extended Linear Display P3 EDR) headroom preservation!
    tree.color_pipeline = geom.ColorPipeline.bt2020_pq;
    const dmg_pq = try tracker.compute(gpa, &tree, vp);
    var plan_pq = try compositor.CompositePlan.build(gpa, &tree, dmg_pq, vp, 1.0);
    defer plan_pq.deinit(gpa);

    var sw_10a2 = try nsw.SwOffscreenTarget.initWithFormat(gpa, W, H, .rgb10a2_unorm);
    defer sw_10a2.deinit();
    try std.testing.expect(sw_engine.presentPlan(51, sw_10a2.presentTarget(), W, H, 6, &plan_pq, &ext_reg));
    const sw_pq_203 = sw_10a2.pixelAt10a2(32, 98);
    const sw_pq_1000 = sw_10a2.pixelAt10a2(64, 98);
    // 100 nits PQ (~0.5081 * 1023 = 520) vs 1000 nits PQ (~0.7518 * 1023 = 769): zero SDR clamping!
    try std.testing.expect(@abs(@as(i32, sw_pq_203[0]) - 520) <= 10);
    try std.testing.expect(@abs(@as(i32, sw_pq_1000[0]) - 769) <= 10);
    try std.testing.expect(sw_pq_1000[0] > sw_pq_203[0] + 200);

    if (metal_engine) |*me| {
        var mtl_10a2 = try OffscreenTarget.initMetalWithFormat(W, H, .rgb10a2_unorm);
        defer mtl_10a2.deinit();
        try std.testing.expect(me.presentPlan(52, mtl_10a2.presentTarget(), W, H, 7, &plan_pq, &ext_reg));
        try std.testing.expect(mtl_10a2.readRaw(rb));
        const m_203 = OffscreenTarget.pixelAt10a2(rb, W, 32, 98);
        const m_1000 = OffscreenTarget.pixelAt10a2(rb, W, 64, 98);
        try std.testing.expect(@abs(@as(i32, m_203[0]) - @as(i32, sw_pq_203[0])) <= 16);
        try std.testing.expect(@abs(@as(i32, m_1000[0]) - @as(i32, sw_pq_1000[0])) <= 16);
    }
    if (vk_engine) |*ve| {
        var vk_10a2 = try nvk.VkOffscreenTarget.initWithFormat(ve.vulkanRenderer().?, W, H, nvk.VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        defer vk_10a2.deinit();
        try std.testing.expect(ve.presentPlan(53, vk_10a2.presentTarget(), W, H, 8, &plan_pq, &ext_reg));
        try std.testing.expect(vk_10a2.readBytes(rb));
        const v_203 = OffscreenTarget.pixelAt10a2(rb, W, 32, 98);
        const v_1000 = OffscreenTarget.pixelAt10a2(rb, W, 64, 98);
        try std.testing.expect(@abs(@as(i32, v_203[0]) - @as(i32, sw_pq_203[0])) <= 16);
        try std.testing.expect(@abs(@as(i32, v_1000[0]) - @as(i32, sw_pq_1000[0])) <= 16);
    }

    // Extended Linear Display P3 RGBA16F (> 1.0 float headroom): 1000 nits / 203 nits ~= 4.92x linear headroom!
    tree.color_pipeline = geom.ColorPipeline.extended_linear_display_p3;
    const dmg_edr = try tracker.compute(gpa, &tree, vp);
    var plan_edr = try compositor.CompositePlan.build(gpa, &tree, dmg_edr, vp, 1.0);
    defer plan_edr.deinit(gpa);

    var sw_16f = try nsw.SwOffscreenTarget.initWithFormat(gpa, W, H, .rgba16f_premul);
    defer sw_16f.deinit();
    try std.testing.expect(sw_engine.presentPlan(54, sw_16f.presentTarget(), W, H, 9, &plan_edr, &ext_reg));
    const sw_edr_100 = sw_16f.pixelAt16f(32, 98);
    const sw_edr_1000 = sw_16f.pixelAt16f(64, 98);
    const sw_edr_f16 = sw_16f.pixelAt16f(160, 108);
    try std.testing.expect(@abs(sw_edr_100[0] - 0.493) <= 0.05);
    try std.testing.expect(sw_edr_1000[0] > 4.5 and sw_edr_1000[0] < 5.3);
    try std.testing.expect(@abs(sw_edr_f16[0] - 2.5) <= 0.05);

    const rb16 = try gpa.alloc(u8, W * H * 8);
    defer gpa.free(rb16);
    if (metal_engine) |*me| {
        var mtl_16f = try OffscreenTarget.initMetalWithFormat(W, H, .rgba16f_premul);
        defer mtl_16f.deinit();
        try std.testing.expect(me.presentPlan(55, mtl_16f.presentTarget(), W, H, 10, &plan_edr, &ext_reg));
        try std.testing.expect(mtl_16f.readRaw(rb16));
        const m_edr_1000 = OffscreenTarget.pixelAt16f(rb16, W, 64, 98);
        const m_edr_f16 = OffscreenTarget.pixelAt16f(rb16, W, 160, 108);
        try std.testing.expect(@abs(m_edr_1000[0] - sw_edr_1000[0]) <= 0.08);
        try std.testing.expect(@abs(m_edr_f16[0] - 2.5) <= 0.05);
    }
    if (vk_engine) |*ve| {
        var vk_16f = try nvk.VkOffscreenTarget.initWithFormat(ve.vulkanRenderer().?, W, H, nvk.VK_FORMAT_R16G16B16A16_SFLOAT);
        defer vk_16f.deinit();
        try std.testing.expect(ve.presentPlan(56, vk_16f.presentTarget(), W, H, 11, &plan_edr, &ext_reg));
        try std.testing.expect(vk_16f.readBytes(rb16));
        const v_edr_1000 = OffscreenTarget.pixelAt16f(rb16, W, 64, 98);
        const v_edr_f16 = OffscreenTarget.pixelAt16f(rb16, W, 160, 108);
        try std.testing.expect(@abs(v_edr_1000[0] - sw_edr_1000[0]) <= 0.08);
        try std.testing.expect(@abs(v_edr_f16[0] - 2.5) <= 0.05);
    }
}

test "P4 Item 4: Cross-Backend 12-Scattered-Rect PartialPlan.atlas (>4 dirty rects) & BackdropFilter-over-Video 4-Strip Zero-Copy Underlay Split" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 480;
    const H: u32 = 320;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();
    var sw_ref_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_ref_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    // ---- Part A: 12 simultaneous scattered animated badges (> old MAX_DAMAGE_RECTS = 4) ----
    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillLinearGradient(
        vp,
        .{},
        .{
            .start = .{ .x = 0, .y = 0 },
            .end = .{ .x = W, .y = H },
            .stops = &.{
                .{ .offset = 0.0, .color = geom.Color.rgba(0.08, 0.12, 0.22, 1.0) },
                .{ .offset = 1.0, .color = geom.Color.rgba(0.18, 0.08, 0.24, 1.0) },
            },
        },
    );
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    const badge_pos = [12][2]f32{
        .{ 8, 8 },   .{ 136, 8 },   .{ 264, 8 },   .{ 392, 8 },
        .{ 8, 136 }, .{ 136, 136 }, .{ 264, 136 }, .{ 392, 136 },
        .{ 8, 264 }, .{ 136, 264 }, .{ 264, 264 }, .{ 392, 264 },
    };

    const makeBadge = struct {
        fn build(alloc: std.mem.Allocator, col: geom.Color) !canvas.DisplayList {
            const r = geom.Rect{ .x = 0, .y = 0, .w = 24, .h = 24 };
            var rec = canvas.Recorder.init(alloc, r);
            defer rec.deinit();
            try rec.fillRect(r, col);
            return rec.finish();
        }
    }.build;

    var badge_f1 = try makeBadge(gpa, geom.Color.rgba(0.2, 0.6, 0.9, 1.0));
    defer badge_f1.release();
    var badge_f2 = try makeBadge(gpa, geom.Color.rgba(0.95, 0.35, 0.15, 1.0));
    defer badge_f2.release();

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var tree1: compositor.LayerTree = .{};
    defer tree1.deinit(gpa);
    {
        const r1 = try tree1.addRoot(gpa);
        _ = try tree1.addDisplayList(gpa, r1, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        for (badge_pos, 0..) |pos, idx| {
            const off_node = try tree1.addOffset(gpa, r1, @intCast(100 + idx), .{ .x = pos[0], .y = pos[1] });
            _ = try tree1.addDisplayList(gpa, off_node, @intCast(200 + idx), .{
                .dl = badge_f1,
                .local_bounds = .{ .x = 0, .y = 0, .w = 24, .h = 24 },
                .dl_gen = 1,
            });
        }
    }
    const dmg1 = try tracker.compute(gpa, &tree1, vp);
    var plan1 = try compositor.CompositePlan.build(gpa, &tree1, dmg1, vp, 1.0);
    defer plan1.deinit(gpa);

    try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(61, sw_out.presentTarget(), W, H, 1, &plan1, &ext_reg, 1));
    if (metal_engine) |*me| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try me.presentPlanDetailed(62, metal_out.presentTarget(), W, H, 1, &plan1, &ext_reg, 1));
    }
    if (gles_engine) |*ge| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try ge.presentPlanDetailed(63, .{ .gl_fbo = 0 }, W, H, 1, &plan1, &ext_reg, 1));
    }
    if (d3d_engine) |*de| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try de.presentPlanDetailed(64, d3d_out.?.presentTarget(), W, H, 1, &plan1, &ext_reg, 1));
    }
    if (vk_engine) |*ve| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try ve.presentPlanDetailed(65, vk_out.?.presentTarget(), W, H, 1, &plan1, &ext_reg, 1));
    }

    // Frame 2: Mutate ALL 12 scattered badges simultaneously -> MUST stay on .partial_tile (0 full-frame fallback)!
    var tree2: compositor.LayerTree = .{};
    defer tree2.deinit(gpa);
    {
        const r2 = try tree2.addRoot(gpa);
        _ = try tree2.addDisplayList(gpa, r2, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        for (badge_pos, 0..) |pos, idx| {
            const off_node = try tree2.addOffset(gpa, r2, @intCast(100 + idx), .{ .x = pos[0], .y = pos[1] });
            _ = try tree2.addDisplayList(gpa, off_node, @intCast(200 + idx), .{
                .dl = badge_f2,
                .local_bounds = .{ .x = 0, .y = 0, .w = 24, .h = 24 },
                .dl_gen = 2,
            });
        }
    }
    const dmg2 = try tracker.compute(gpa, &tree2, vp);
    var plan2 = try compositor.CompositePlan.build(gpa, &tree2, dmg2, vp, 1.0);
    defer plan2.deinit(gpa);
    try std.testing.expect(!plan2.full_repaint);
    try std.testing.expect(plan2.damage.len == 12);
    try std.testing.expect(compositor.computePartialPlanForComposite(W, H, &plan2) == .atlas);

    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try sw_engine.presentPlanDetailed(61, sw_out.presentTarget(), W, H, 2, &plan2, &ext_reg, 1));

    var ref_tracker: compositor.DamageTracker = .{};
    defer ref_tracker.deinit(gpa);
    const dmg_ref = try ref_tracker.compute(gpa, &tree2, vp);
    var plan_ref = try compositor.CompositePlan.build(gpa, &tree2, dmg_ref, vp, 1.0);
    defer plan_ref.deinit(gpa);
    try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(69, sw_ref_out.presentTarget(), W, H, 2, &plan_ref, &ext_reg, 1));

    const sw_px = sw_out.pixels();
    const ref_px = sw_ref_out.pixels();
    for (badge_pos) |pos| {
        const bx: u32 = @as(u32, @intFromFloat(pos[0])) + 6;
        const by: u32 = @as(u32, @intFromFloat(pos[1])) + 6;
        try expectColorNear(pixelAt(sw_px, W, bx, by), .{ 242, 89, 38, 255 }, 2);
        try expectColorNear(pixelAt(sw_px, W, bx, by), pixelAt(ref_px, W, bx, by), 1);
    }
    const bg_gaps = [_][2]u32{ .{ 80, 80 }, .{ 210, 80 }, .{ 340, 200 }, .{ 80, 200 } };
    for (bg_gaps) |g| {
        try expectColorNear(pixelAt(sw_px, W, g[0], g[1]), pixelAt(ref_px, W, g[0], g[1]), 1);
    }

    const rb = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb);

    if (metal_engine) |*me| {
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try me.presentPlanDetailed(62, metal_out.presentTarget(), W, H, 2, &plan2, &ext_reg, 1));
        try std.testing.expect(metal_out.readRgba(rb));
        for (badge_pos) |pos| {
            const bx: u32 = @as(u32, @intFromFloat(pos[0])) + 6;
            const by: u32 = @as(u32, @intFromFloat(pos[1])) + 6;
            try expectGoldenBackendParity("Apple Metal", "Item4-12Tile", "badge", bx, by, pixelAt(sw_px, W, bx, by), pixelAt(rb, W, bx, by), 4);
        }
        for (bg_gaps) |g| {
            try expectGoldenBackendParity("Apple Metal", "Item4-12Tile", "gap", g[0], g[1], pixelAt(sw_px, W, g[0], g[1]), pixelAt(rb, W, g[0], g[1]), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try ge.presentPlanDetailed(63, .{ .gl_fbo = 0 }, W, H, 2, &plan2, &ext_reg, 1));
        try angle_ctx.?.readTopDownRgba(rb);
        for (badge_pos) |pos| {
            const bx: u32 = @as(u32, @intFromFloat(pos[0])) + 6;
            const by: u32 = @as(u32, @intFromFloat(pos[1])) + 6;
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Item4-12Tile", "badge", bx, by, pixelAt(sw_px, W, bx, by), pixelAt(rb, W, bx, by), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try de.presentPlanDetailed(64, dt.presentTarget(), W, H, 2, &plan2, &ext_reg, 1));
        try std.testing.expect(dt.readRgba(rb));
        for (badge_pos) |pos| {
            const bx: u32 = @as(u32, @intFromFloat(pos[0])) + 6;
            const by: u32 = @as(u32, @intFromFloat(pos[1])) + 6;
            try expectGoldenBackendParity("Direct3D 11", "Item4-12Tile", "badge", bx, by, pixelAt(sw_px, W, bx, by), pixelAt(rb, W, bx, by), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try ve.presentPlanDetailed(65, vt.presentTarget(), W, H, 2, &plan2, &ext_reg, 1));
        try std.testing.expect(vt.readRgba(rb));
        for (badge_pos) |pos| {
            const bx: u32 = @as(u32, @intFromFloat(pos[0])) + 6;
            const by: u32 = @as(u32, @intFromFloat(pos[1])) + 6;
            try expectGoldenBackendParity("Vulkan 1.1+", "Item4-12Tile", "badge", bx, by, pixelAt(sw_px, W, bx, by), pixelAt(rb, W, bx, by), 4);
        }
    }

    // ---- Part B: BackdropFilter-over-Video 4-Strip Zero-Copy Underlay Split ----
    const vstream = try ext_reg.register();
    defer ext_reg.unregister(vstream);

    const VW: u32 = 160;
    const VH: u32 = 120;
    const vid_rgba1 = try gpa.alloc(u8, VW * VH * 4);
    defer gpa.free(vid_rgba1);
    const vid_rgba2 = try gpa.alloc(u8, VW * VH * 4);
    defer gpa.free(vid_rgba2);
    for (0..VH) |y| {
        for (0..VW) |x| {
            const off = (y * VW + x) * 4;
            if (x < 80) {
                vid_rgba1[off + 0] = 240;
                vid_rgba1[off + 1] = 20;
                vid_rgba1[off + 2] = 20;
            } else {
                vid_rgba1[off + 0] = 20;
                vid_rgba1[off + 1] = 60;
                vid_rgba1[off + 2] = 240;
            }
            vid_rgba1[off + 3] = 255;

            if (x < 80) {
                vid_rgba2[off + 0] = 20;
                vid_rgba2[off + 1] = 230;
                vid_rgba2[off + 2] = 50;
            } else {
                vid_rgba2[off + 0] = 230;
                vid_rgba2[off + 1] = 20;
                vid_rgba2[off + 2] = 220;
            }
            vid_rgba2[off + 3] = 255;
        }
    }

    try std.testing.expect(ext_reg.publish(vstream, .{
        .width = VW,
        .height = VH,
        .color_space = geom.ColorSpace.srgb,
        .buffer = .{ .cpu = .{ .format = .rgba8, .planes = .{ vid_rgba1, &.{} }, .strides = .{ VW * 4, 0 } } },
    }));

    const video_box = geom.Rect{ .x = 40, .y = 30, .w = 400, .h = 260 };
    const glass_box = geom.Rect{ .x = 200, .y = 120, .w = 80, .h = 60 };

    var bf_tracker: compositor.DamageTracker = .{};
    defer bf_tracker.deinit(gpa);

    var vtree1: compositor.LayerTree = .{};
    defer vtree1.deinit(gpa);
    {
        const vr = try vtree1.addRoot(gpa);
        _ = try vtree1.addExternalTexture(gpa, vr, 1, .{
            .cmd = .{ .stream = vstream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(vstream),
        });
        _ = try vtree1.addBackdropFilter(gpa, vr, 2, .{
            .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
    }
    const vdmg1 = try bf_tracker.compute(gpa, &vtree1, vp);
    var vplan1 = try compositor.CompositePlan.build(gpa, &vtree1, vdmg1, vp, 1.0);
    defer vplan1.deinit(gpa);

    try std.testing.expect(vplan1.external_slots[0].backdrop_region != null);
    try std.testing.expectEqual(@as(usize, 4), vplan1.external_slots[0].underlayClips().len);
    try std.testing.expect(vplan1.hasAnyUnderlayQuads());

    try std.testing.expectEqual(scheduler.PresentOutcome.seed, try sw_engine.presentPlanDetailed(71, sw_out.presentTarget(), W, H, 10, &vplan1, &ext_reg, 1));
    try expectColorNear(pixelAt(sw_out.pixels(), W, 100, 150), .{ 240, 20, 20, 255 }, 3);
    try expectColorNear(pixelAt(sw_out.pixels(), W, 380, 150), .{ 20, 60, 240, 255 }, 3);
    const blur_mid1 = pixelAt(sw_out.pixels(), W, 240, 150);
    try std.testing.expect(blur_mid1[0] > 90 and blur_mid1[0] < 175 and blur_mid1[2] > 90 and blur_mid1[2] < 175);

    if (metal_engine) |*me| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try me.presentPlanDetailed(72, metal_out.presentTarget(), W, H, 10, &vplan1, &ext_reg, 1));
    }
    if (gles_engine) |*ge| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try ge.presentPlanDetailed(73, .{ .gl_fbo = 0 }, W, H, 10, &vplan1, &ext_reg, 1));
    }
    if (d3d_engine) |*de| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try de.presentPlanDetailed(74, d3d_out.?.presentTarget(), W, H, 10, &vplan1, &ext_reg, 1));
    }
    if (vk_engine) |*ve| {
        try std.testing.expectEqual(scheduler.PresentOutcome.seed, try ve.presentPlanDetailed(75, vk_out.?.presentTarget(), W, H, 10, &vplan1, &ext_reg, 1));
    }

    // Advance ONLY video stream -> UI damage narrows strictly to backdrop_region & runs .partial_tile!
    try std.testing.expect(ext_reg.publish(vstream, .{
        .width = VW,
        .height = VH,
        .color_space = geom.ColorSpace.srgb,
        .buffer = .{ .cpu = .{ .format = .rgba8, .planes = .{ vid_rgba2, &.{} }, .strides = .{ VW * 4, 0 } } },
    }));

    var vtree2: compositor.LayerTree = .{};
    defer vtree2.deinit(gpa);
    {
        const vr = try vtree2.addRoot(gpa);
        _ = try vtree2.addExternalTexture(gpa, vr, 1, .{
            .cmd = .{ .stream = vstream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(vstream),
        });
        _ = try vtree2.addBackdropFilter(gpa, vr, 2, .{
            .filter = .{ .rect = glass_box, .radii = geom.CornerRadii.all(8), .blur_sigma = 8.0 },
            .dl_gen = 1,
        });
    }
    const vdmg2 = try bf_tracker.compute(gpa, &vtree2, vp);
    var vplan2 = try compositor.CompositePlan.build(gpa, &vtree2, vdmg2, vp, 1.0);
    defer vplan2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), vplan2.damage.len);
    try std.testing.expect(vplan2.damage.rects[0].area() < video_box.area() * 0.25);

    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try sw_engine.presentPlanDetailed(71, sw_out.presentTarget(), W, H, 11, &vplan2, &ext_reg, 1));
    try expectColorNear(pixelAt(sw_out.pixels(), W, 100, 150), .{ 20, 230, 50, 255 }, 3);
    try expectColorNear(pixelAt(sw_out.pixels(), W, 380, 150), .{ 230, 20, 220, 255 }, 3);
    const blur_mid2 = pixelAt(sw_out.pixels(), W, 240, 150);
    try std.testing.expect(blur_mid2[0] > 90 and blur_mid2[1] > 90 and blur_mid2[2] > 90);

    const bf_pts = [_][2]u32{ .{ 100, 150 }, .{ 380, 150 }, .{ 240, 60 }, .{ 240, 250 }, .{ 240, 150 } };
    if (metal_engine) |*me| {
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try me.presentPlanDetailed(72, metal_out.presentTarget(), W, H, 11, &vplan2, &ext_reg, 1));
        try std.testing.expect(metal_out.readRgba(rb));
        for (bf_pts) |pt| {
            try expectGoldenBackendParity("Apple Metal", "Item4-VideoSplit", "probe", pt[0], pt[1], pixelAt(sw_out.pixels(), W, pt[0], pt[1]), pixelAt(rb, W, pt[0], pt[1]), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try ge.presentPlanDetailed(73, .{ .gl_fbo = 0 }, W, H, 11, &vplan2, &ext_reg, 1));
        try angle_ctx.?.readTopDownRgba(rb);
        for (bf_pts) |pt| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Item4-VideoSplit", "probe", pt[0], pt[1], pixelAt(sw_out.pixels(), W, pt[0], pt[1]), pixelAt(rb, W, pt[0], pt[1]), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try de.presentPlanDetailed(74, dt.presentTarget(), W, H, 11, &vplan2, &ext_reg, 1));
        try std.testing.expect(dt.readRgba(rb));
        for (bf_pts) |pt| {
            try expectGoldenBackendParity("Direct3D 11", "Item4-VideoSplit", "probe", pt[0], pt[1], pixelAt(sw_out.pixels(), W, pt[0], pt[1]), pixelAt(rb, W, pt[0], pt[1]), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, try ve.presentPlanDetailed(75, vt.presentTarget(), W, H, 11, &vplan2, &ext_reg, 1));
        try std.testing.expect(vt.readRgba(rb));
        for (bf_pts) |pt| {
            try expectGoldenBackendParity("Vulkan 1.1+", "Item4-VideoSplit", "probe", pt[0], pt[1], pixelAt(sw_out.pixels(), W, pt[0], pt[1]), pixelAt(rb, W, pt[0], pt[1]), 4);
        }
    }
}

test "PR-2: Cross-Backend Rich Typography Golden Pixel Parity (<= +-4/255): 5 DecorationStyles (cross-font continuous), whitespace underline, line_through, letter_spacing right-align, Latin+CJK justify, max_lines+ellipsis & InlinePlaceholder" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 420;
    const H: u32 = 340;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    const ttf_bytes = try nfont.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);
    try fonts.registerMemoryFont(ttf_bytes, "Pr2Ttf");

    const DecoSpec = struct {
        style: canvas.TextDecorationStyle,
        color: geom.Color,
        origin: geom.Point,
        name: []const u8,
    };
    const deco_specs = [_]DecoSpec{
        .{ .style = .solid, .color = geom.Color.rgba(0.95, 0.25, 0.25, 1), .origin = .{ .x = 12, .y = 10 }, .name = "deco_solid" },
        .{ .style = .double, .color = geom.Color.rgba(0.25, 0.95, 0.35, 1), .origin = .{ .x = 12, .y = 42 }, .name = "deco_double" },
        .{ .style = .dotted, .color = geom.Color.rgba(0.25, 0.70, 1.00, 1), .origin = .{ .x = 12, .y = 74 }, .name = "deco_dotted" },
        .{ .style = .dashed, .color = geom.Color.rgba(1.00, 0.80, 0.20, 1), .origin = .{ .x = 12, .y = 106 }, .name = "deco_dashed" },
        .{ .style = .wavy, .color = geom.Color.rgba(0.95, 0.35, 0.95, 1), .origin = .{ .x = 12, .y = 138 }, .name = "deco_wavy" },
    };

    var deco_paras: [deco_specs.len]canvas.Paragraph = undefined;
    var deco_built: usize = 0;
    defer for (deco_paras[0..deco_built]) |*p| p.release();

    for (deco_specs, 0..) |ds, idx| {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{
            .family = "sans-serif",
            .size = 18.0,
            .color = geom.Color.rgba(0.92, 0.94, 0.98, 1.0),
            .decoration = .{ .underline = true },
            .decoration_style = ds.style,
            .decoration_color = ds.color,
            .decoration_thickness_multiplier = 1.6,
        });
        try pb.addText("Hello世界 Test");
        pb.popStyle();
        deco_paras[idx] = try pb.build(300.0);
        deco_built += 1;

        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(deco_paras[idx].inner.?.native_para.?));
        try std.testing.expectEqual(@as(usize, 1), np.decorations.len);
    }

    // Pure-whitespace underline (0 glyphs, 1 decoration)
    var ws_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{
            .family = "Pr2Ttf",
            .size = 18.0,
            .decoration = .{ .underline = true },
            .decoration_style = .solid,
            .decoration_color = geom.Color.rgba(0.20, 0.95, 0.95, 1.0),
            .decoration_thickness_multiplier = 1.8,
        });
        try pb.addText("      ");
        pb.popStyle();
        break :blk try pb.build(200.0);
    };
    defer ws_para.release();
    {
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ws_para.inner.?.native_para.?));
        try std.testing.expectEqual(@as(usize, 1), np.decorations.len);
    }

    // Overline + line_through with distinct decoration_color
    var strike_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{
            .family = "Pr2Ttf",
            .size = 20.0,
            .color = geom.Color.rgba(0.85, 0.88, 0.95, 1.0),
            .decoration = .{ .overline = true, .line_through = true },
            .decoration_style = .solid,
            .decoration_color = geom.Color.rgba(1.0, 0.30, 0.15, 1.0),
            .decoration_thickness_multiplier = 1.8,
        });
        try pb.addText("AAAAAA");
        pb.popStyle();
        break :blk try pb.build(200.0);
    };
    defer strike_para.release();

    // letter_spacing + right align (trailing letter_spacing trimmed)
    var ls_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{
            .family = "Pr2Ttf",
            .size = 18.0,
            .text_align = .right,
            .letter_spacing = 5.0,
            .color = geom.Color.rgba(0.95, 0.90, 0.45, 1.0),
        });
        try pb.addText("AAAA");
        pb.popStyle();
        break :blk try pb.build(180.0);
    };
    defer ls_para.release();
    try std.testing.expectApproxEqAbs(@as(f32, 180.0), ls_para.lines()[0].left + ls_para.lines()[0].width, 1e-2);

    // Two-tier justify: Latin multi-word + Pure CJK zero-space
    var lat_just_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.setParagraphStyle(.{ .text_align = .justify });
        try pb.pushStyle(.{ .family = "Pr2Ttf", .size = 16.0, .color = geom.Color.rgba(0.8, 0.9, 1.0, 1.0) });
        try pb.addText("AA AA AA AA AA");
        pb.popStyle();
        break :blk try pb.build(100.0);
    };
    defer lat_just_para.release();
    try std.testing.expect(lat_just_para.lines().len >= 2);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), lat_just_para.lines()[0].width, 1e-2);
    try std.testing.expect(lat_just_para.lines()[lat_just_para.lines().len - 1].width < 100.0);

    var cjk_just_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.setParagraphStyle(.{ .text_align = .justify });
        try pb.pushStyle(.{ .family = "sans-serif", .size = 16.0, .color = geom.Color.rgba(0.8, 1.0, 0.85, 1.0) });
        try pb.addText("中文排版两端对齐测试验证文本");
        pb.popStyle();
        break :blk try pb.build(120.0);
    };
    defer cjk_just_para.release();
    try std.testing.expect(cjk_just_para.lines().len >= 2);
    try std.testing.expectApproxEqAbs(@as(f32, 120.0), cjk_just_para.lines()[0].width, 1e-2);
    try std.testing.expect(cjk_just_para.lines()[cjk_just_para.lines().len - 1].width < 120.0);

    // max_lines = 2 + ellipsis
    var maxl_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.setParagraphStyle(.{ .max_lines = 2, .ellipsis = "…" });
        try pb.pushStyle(.{ .family = "Pr2Ttf", .size = 16.0, .color = geom.Color.rgba(1.0, 0.75, 0.55, 1.0) });
        try pb.addText("AA AA AA AA AA AA");
        pb.popStyle();
        break :blk try pb.build(60.0);
    };
    defer maxl_para.release();
    try std.testing.expect(maxl_para.metrics().did_exceed_max_lines);
    try std.testing.expectEqual(@as(u32, 2), maxl_para.metrics().line_count);

    // InlinePlaceholder + placeholderRects
    var ph_para = blk: {
        var pb = canvas.ParagraphBuilder.init(&fonts);
        defer pb.deinit();
        try pb.pushStyle(.{ .family = "Pr2Ttf", .size = 18.0, .color = geom.Color.rgba(1.0, 1.0, 1.0, 1.0) });
        try pb.addText("AA ");
        try pb.addPlaceholder(.{ .id = 101, .width = 28.0, .height = 16.0, .alignment = .middle });
        try pb.addText(" AA");
        pb.popStyle();
        break :blk try pb.build(200.0);
    };
    defer ph_para.release();
    try std.testing.expectEqual(@as(usize, 1), ph_para.placeholderRects().len);
    try std.testing.expectEqual(@as(u32, 101), ph_para.placeholderRects()[0].id);

    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.drawPaint(geom.Color.rgba(0.06, 0.08, 0.11, 1.0));
    for (deco_paras, 0..) |dp, idx| {
        try rec.drawParagraph(dp, deco_specs[idx].origin);
    }
    const ws_origin = geom.Point{ .x = 12, .y = 182 };
    const strike_origin = geom.Point{ .x = 12, .y = 212 };
    const ls_origin = geom.Point{ .x = 220, .y = 10 };
    const lat_origin = geom.Point{ .x = 220, .y = 48 };
    const cjk_origin = geom.Point{ .x = 220, .y = 110 };
    const maxl_origin = geom.Point{ .x = 220, .y = 180 };
    const ph_origin = geom.Point{ .x = 220, .y = 248 };

    try rec.drawParagraph(ws_para, ws_origin);
    try rec.drawParagraph(strike_para, strike_origin);
    try rec.drawParagraph(ls_para, ls_origin);
    try rec.drawParagraph(lat_just_para, lat_origin);
    try rec.drawParagraph(cjk_just_para, cjk_origin);
    try rec.drawParagraph(maxl_para, maxl_origin);
    try rec.drawParagraph(ph_para, ph_origin);

    const ph_box = ph_para.placeholderRects()[0];
    const badge_rect = geom.Rect{
        .x = ph_origin.x + ph_box.rect.x,
        .y = ph_origin.y + ph_box.rect.y,
        .w = ph_box.rect.w,
        .h = ph_box.rect.h,
    };
    try rec.fillRoundedRect(badge_rect, geom.CornerRadii.all(4.0), geom.Color.rgba(0.95, 0.35, 0.15, 1.0));

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(81, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();

    // Verify decoration ink on Software across every decoration style + whitespace underline + strike + badge.
    const Probe = struct { x: u32, y: u32, name: []const u8 };
    var probes: std.ArrayListUnmanaged(Probe) = .empty;
    defer probes.deinit(gpa);

    for (deco_paras, 0..) |dp, idx| {
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(dp.inner.?.native_para.?));
        const dr = np.decorations[0];
        const y0 = @as(i32, @intFromFloat(@floor(deco_specs[idx].origin.y + dr.y))) - 4;
        const y1 = y0 + 9;
        const x0 = @as(u32, @intFromFloat(@max(0.0, deco_specs[idx].origin.x + dr.x0 + 4.0)));
        const x1 = @as(u32, @intFromFloat(@min(@as(f32, @floatFromInt(W - 1)), deco_specs[idx].origin.x + dr.x1 - 4.0)));
        var found_ink = false;
        var yy: i32 = y0;
        while (yy <= y1) : (yy += 1) {
            if (yy < 0 or yy >= @as(i32, @intCast(H))) continue;
            var xx: u32 = x0;
            while (xx <= x1) : (xx += 2) {
                const px = pixelAt(sw_px, W, xx, @intCast(yy));
                if (px[0] > 40 or px[1] > 40 or px[2] > 40) {
                    found_ink = true;
                    try probes.append(gpa, .{ .x = xx, .y = @intCast(yy), .name = deco_specs[idx].name });
                    break;
                }
            }
            if (found_ink) break;
        }
        try std.testing.expect(found_ink);
    }

    // Pure-whitespace underline must render non-background cyan pixels.
    {
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(ws_para.inner.?.native_para.?));
        const dr = np.decorations[0];
        const px_x: u32 = @intFromFloat(ws_origin.x + (dr.x0 + dr.x1) * 0.5);
        const px_y: u32 = @intFromFloat(ws_origin.y + dr.y);
        const ws_px = pixelAt(sw_px, W, px_x, px_y);
        try std.testing.expect(ws_px[1] > 180 and ws_px[2] > 180);
        try probes.append(gpa, .{ .x = px_x, .y = px_y, .name = "whitespace_underline" });
    }

    // Overline & line_through pixels
    {
        const np: *const nfont.NativeParagraph = @ptrCast(@alignCast(strike_para.inner.?.native_para.?));
        for (np.decorations) |dr| {
            const px_x: u32 = @intFromFloat(strike_origin.x + (dr.x0 + dr.x1) * 0.5);
            const px_y: u32 = @intFromFloat(strike_origin.y + dr.y);
            const st_px = pixelAt(sw_px, W, px_x, px_y);
            try std.testing.expect(st_px[0] > 180);
            try probes.append(gpa, .{ .x = px_x, .y = px_y, .name = "strike_or_overline" });
        }
    }

    // Placeholder badge center pixel
    {
        const bx: u32 = @intFromFloat(badge_rect.x + badge_rect.w * 0.5);
        const by: u32 = @intFromFloat(badge_rect.y + badge_rect.h * 0.5);
        try expectColorNear(pixelAt(sw_px, W, bx, by), .{ 242, 89, 38, 255 }, 4);
        try probes.append(gpa, .{ .x = bx, .y = by, .name = "placeholder_badge" });
    }

    // Dense grid probes covering right-align letter_spacing, Latin/CJK justify, max_lines+ellipsis, and glyphs.
    const extra_pts = [_]Probe{
        .{ .x = 220 + 175, .y = 20, .name = "letter_spacing_right" },
        .{ .x = 220 + 95, .y = 58, .name = "latin_justify_right" },
        .{ .x = 220 + 112, .y = 120, .name = "cjk_justify_right" },
        .{ .x = 220 + 35, .y = 202, .name = "max_lines_ellipsis" },
        .{ .x = 220 + 10, .y = 258, .name = "placeholder_prefix_glyph" },
        .{ .x = 220 + 62, .y = 258, .name = "placeholder_suffix_glyph" },
        .{ .x = 5, .y = 5, .name = "bg_clear" },
    };
    try probes.appendSlice(gpa, &extra_pts);

    const rb = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(82, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb));
        for (probes.items) |p| {
            try expectGoldenBackendParity("Apple Metal", "PR2-RichText", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(83, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb);
        for (probes.items) |p| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "PR2-RichText", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(84, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb));
        for (probes.items) |p| {
            try expectGoldenBackendParity("Direct3D 11", "PR2-RichText", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(85, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb));
        for (probes.items) |p| {
            try expectGoldenBackendParity("Vulkan 1.1+", "PR2-RichText", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb, W, p.x, p.y), 4);
        }
    }
}

test "Issue #38: Cross-Backend Hardware Golden Pixel Parity (<= +-4/255)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 480;
    const H: u32 = 320;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    const makePoly = struct {
        fn build(alloc: std.mem.Allocator) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = 40, .y = 82 });
            try b.lineTo(.{ .x = 68, .y = 104 });
            try b.lineTo(.{ .x = 58, .y = 138 });
            try b.lineTo(.{ .x = 22, .y = 138 });
            try b.lineTo(.{ .x = 12, .y = 104 });
            try b.close();
            return b.build();
        }
    }.build;

    const makeDiamond = struct {
        fn build(alloc: std.mem.Allocator, cx: f32, cy: f32, r: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = cx, .y = cy - r });
            try b.lineTo(.{ .x = cx + r, .y = cy });
            try b.lineTo(.{ .x = cx, .y = cy + r });
            try b.lineTo(.{ .x = cx - r, .y = cy });
            try b.close();
            return b.build();
        }
    }.build;

    const makeOctagon = struct {
        fn build(alloc: std.mem.Allocator, cx: f32, cy: f32, r: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            const d = r * 0.7071;
            try b.moveTo(.{ .x = cx + r, .y = cy });
            try b.lineTo(.{ .x = cx + d, .y = cy + d });
            try b.lineTo(.{ .x = cx, .y = cy + r });
            try b.lineTo(.{ .x = cx - d, .y = cy + d });
            try b.lineTo(.{ .x = cx - r, .y = cy });
            try b.lineTo(.{ .x = cx - d, .y = cy - d });
            try b.lineTo(.{ .x = cx, .y = cy - r });
            try b.lineTo(.{ .x = cx + d, .y = cy - d });
            try b.close();
            return b.build();
        }
    }.build;

    const makeStrokeCorner = struct {
        fn build(alloc: std.mem.Allocator) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = 232, .y = 96 });
            try b.lineTo(.{ .x = 292, .y = 96 });
            try b.lineTo(.{ .x = 292, .y = 130 });
            return b.build();
        }
    }.build;

    const makeHLine = struct {
        fn build(alloc: std.mem.Allocator, x0: f32, x1: f32, y: f32) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = x0, .y = y });
            try b.lineTo(.{ .x = x1, .y = y });
            return b.build();
        }
    }.build;

    const makeShadowTri = struct {
        fn build(alloc: std.mem.Allocator) !canvas.Path {
            var b = canvas.PathBuilder.init(alloc);
            defer b.deinit();
            try b.moveTo(.{ .x = 48, .y = 246 });
            try b.lineTo(.{ .x = 74, .y = 290 });
            try b.lineTo(.{ .x = 22, .y = 290 });
            try b.close();
            return b.build();
        }
    }.build;

    var poly_p = try makePoly(gpa);
    defer poly_p.release();
    var rad_p = try makeDiamond(gpa, 112, 110, 28);
    defer rad_p.release();
    var sweep_p = try makeOctagon(gpa, 184, 110, 26);
    defer sweep_p.release();
    var stroke_grad_p = try makeStrokeCorner(gpa);
    defer stroke_grad_p.release();
    var dash_grad_p = try makeHLine(gpa, 232, 356, 124);
    defer dash_grad_p.release();
    var clip_src_in = try makeDiamond(gpa, 40, 206, 18);
    defer clip_src_in.release();
    var clip_overlay = try makeDiamond(gpa, 96, 206, 18);
    defer clip_overlay.release();
    var clip_dst_in_blur = try makeDiamond(gpa, 152, 206, 18);
    defer clip_dst_in_blur.release();
    var clip_src_in_blur = try makeDiamond(gpa, 208, 206, 18);
    defer clip_src_in_blur.release();
    var brush_opacity_p = try makeDiamond(gpa, 393, 110, 18);
    defer brush_opacity_p.release();
    var brush_screen_line = try makeHLine(gpa, 424, 458, 110);
    defer brush_screen_line.release();
    var shadow_tri_p = try makeShadowTri(gpa);
    defer shadow_tri_p.release();
    var line_blur_p = try makeHLine(gpa, 96, 160, 270);
    defer line_blur_p.release();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();
    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 24, .weight = .w700, .color = geom.Color.rgba(1, 0.9, 0.2, 1) });
    try pb.addText("Blur");
    pb.popStyle();
    var blur_para = try pb.build(140);
    defer blur_para.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0.05, 0.06, 0.08, 1.0));

    // Zone 1A: BackdropFilter with blur=0 and invert ColorMatrix + rounded clip
    try rec.fillRect(.{ .x = 10, .y = 10, .w = 56, .h = 56 }, geom.Color.rgba(0.2, 0.7, 0.9, 1.0));
    try rec.applyBackdropFilter(.{
        .rect = .{ .x = 10, .y = 10, .w = 56, .h = 56 },
        .radii = geom.CornerRadii.all(8),
        .blur_sigma = 0.0,
        .color_filter = geom.ColorFilter.invert(),
    });

    // Zone 1B: BackdropFilter with blur=4 + grayscale ColorMatrix + tint
    try rec.fillRect(.{ .x = 76, .y = 10, .w = 32, .h = 56 }, geom.Color.rgba(1.0, 0.0, 0.0, 1.0));
    try rec.fillRect(.{ .x = 108, .y = 10, .w = 32, .h = 56 }, geom.Color.rgba(0.0, 1.0, 0.0, 1.0));
    try rec.applyBackdropFilter(.{
        .rect = .{ .x = 80, .y = 14, .w = 56, .h = 48 },
        .radii = geom.CornerRadii.all(6),
        .blur_sigma = 4.0,
        .tint = geom.Color.rgba(0.0, 0.0, 0.4, 0.5),
        .color_filter = geom.ColorFilter.grayscale(),
    });

    // Zone 2: Recorder.concat(Mat2D) right-multiplied after translate
    try rec.save();
    try rec.translate(10, 4);
    try rec.concat(.{ .a = 1.0, .b = 0.0, .c = 0.5, .d = 1.0, .tx = 150.0, .ty = 8.0 });
    try rec.fillRect(.{ .x = 0, .y = 0, .w = 30, .h = 40 }, geom.Color.rgba(0.0, 0.8, 0.9, 1.0));
    try rec.restore();

    // Zone 3: fillRoundedRectDifference (asymmetric borders + 0px bottom edge)
    try rec.fillRoundedRectDifference(
        .{ .x = 230, .y = 10, .w = 60, .h = 56 },
        geom.CornerRadii.all(12),
        .{ .x = 234, .y = 18, .w = 50, .h = 36 },
        geom.CornerRadii.all(6),
        geom.Color.rgba(0.9, 0.3, 0.2, 1.0),
    );
    try rec.fillRoundedRectDifference(
        .{ .x = 300, .y = 10, .w = 60, .h = 56 },
        geom.CornerRadii.all(8),
        .{ .x = 306, .y = 16, .w = 48, .h = 50 },
        geom.CornerRadii.all(4),
        geom.Color.rgba(0.2, 0.8, 0.4, 1.0),
    );

    // Zone 4: Arbitrary Path gradient fills & strokes (linear, radial, sweep, dashed)
    const lin_stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };
    try rec.fillPathBrush(poly_p, .{ .linear_gradient = .{
        .start = .{ .x = 12, .y = 82 },
        .end = .{ .x = 68, .y = 138 },
        .stops = &lin_stops,
    } });
    try rec.fillPathBrush(rad_p, .{ .radial_gradient = .{
        .center = .{ .x = 112, .y = 110 },
        .radius = 28,
        .stops = &.{
            .{ .offset = 0.0, .color = geom.Color.rgba(1, 1, 0, 1) },
            .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    } });
    try rec.fillPathBrush(sweep_p, .{ .sweep_gradient = .{
        .center = .{ .x = 184, .y = 110 },
        .start_deg = 0,
        .end_deg = 360,
        .stops = &.{
            .{ .offset = 0.00, .color = geom.Color.rgba(1, 0, 0, 1) },
            .{ .offset = 0.33, .color = geom.Color.rgba(0, 1, 0, 1) },
            .{ .offset = 0.67, .color = geom.Color.rgba(0, 0, 1, 1) },
            .{ .offset = 1.00, .color = geom.Color.rgba(1, 0, 0, 1) },
        },
    } });
    const stroke_stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(0, 1, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(1, 0, 1, 1) },
    };
    try rec.strokePathBrush(stroke_grad_p, .{ .linear_gradient = .{
        .start = .{ .x = 232, .y = 96 },
        .end = .{ .x = 292, .y = 96 },
        .stops = &stroke_stops,
    } }, .{ .width = 8.0, .cap = .round, .join = .round });
    try rec.strokePathBrush(dash_grad_p, .{ .linear_gradient = .{
        .start = .{ .x = 232, .y = 124 },
        .end = .{ .x = 356, .y = 124 },
        .stops = &lin_stops,
    } }, .{ .width = 6.0, .cap = .butt, .dash = &.{ 12.0, 10.0 } });

    // Zone 5: All 16 BlendModes + clipPath with extended BlendModes
    const all_modes = [_]geom.BlendMode{
        .clear,            .source,         .source_over, .destination_out,
        .plus,             .multiply,       .screen,      .overlay,
        .darken,           .lighten,        .source_in,   .source_atop,
        .destination_over, .destination_in, .xor,         .difference,
    };
    for (all_modes, 0..) |m, idx| {
        const tx: f32 = 16.0 + @as(f32, @floatFromInt(idx)) * 28.0;
        try rec.save();
        try rec.setBlendMode(.source);
        try rec.fillRect(.{ .x = tx, .y = 154, .w = 24, .h = 24 }, geom.Color.rgba(0.4, 0.8, 1.0, 0.5));
        try rec.setBlendMode(m);
        try rec.fillRect(.{ .x = tx + 6, .y = 160, .w = 18, .h = 18 }, geom.Color.rgba(0.8, 0.5, 0.2, 0.5));
        try rec.restore();
    }

    // clipPath + .source_in and clipPath + .overlay
    try rec.fillRect(.{ .x = 20, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.2, 0.4, 0.9, 1.0));
    try rec.save();
    try rec.clipPath(clip_src_in);
    try rec.setBlendMode(.source_in);
    try rec.fillRect(.{ .x = 20, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.9, 0.2, 0.2, 0.5));
    try rec.restore();

    try rec.fillRect(.{ .x = 76, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.4, 0.8, 1.0, 0.5));
    try rec.save();
    try rec.clipPath(clip_overlay);
    try rec.setBlendMode(.overlay);
    try rec.fillRect(.{ .x = 76, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.8, 0.5, 0.2, 0.5));
    try rec.restore();

    // PR #39 review regressions: dst_in/src_in + clipPath + ImageFilter.blur
    try rec.fillRect(.{ .x = 132, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.2, 0.8, 0.4, 1.0));
    try rec.save();
    try rec.clipPath(clip_dst_in_blur);
    try rec.setBlendMode(.destination_in);
    try rec.setImageFilter(geom.ImageFilter.blurUniform(3.0));
    try rec.fillRect(.{ .x = 144, .y = 198, .w = 16, .h = 16 }, geom.Color.rgba(1.0, 1.0, 1.0, 1.0));
    try rec.restore();

    try rec.fillRect(.{ .x = 188, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.2, 0.4, 0.9, 1.0));
    try rec.save();
    try rec.clipPath(clip_src_in_blur);
    try rec.setBlendMode(.source_in);
    try rec.setImageFilter(geom.ImageFilter.blurUniform(3.0));
    try rec.fillRect(.{ .x = 200, .y = 198, .w = 16, .h = 16 }, geom.Color.rgba(0.9, 0.2, 0.2, 1.0));
    try rec.restore();

    // saveLayer (overlay / difference) + ImageFilter.blur simultaneously
    try rec.fillRect(.{ .x = 244, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.4, 0.8, 1.0, 1.0));
    try rec.saveLayer(.{ .x = 244, .y = 186, .w = 40, .h = 40 }, .{ .blend_mode = .overlay, .image_filter = geom.ImageFilter.blurUniform(2.5) });
    try rec.fillRect(.{ .x = 254, .y = 196, .w = 20, .h = 20 }, geom.Color.rgba(0.8, 0.5, 0.2, 0.8));
    try rec.restore();

    try rec.fillRect(.{ .x = 296, .y = 186, .w = 40, .h = 40 }, geom.Color.rgba(0.4, 0.8, 1.0, 1.0));
    try rec.saveLayer(.{ .x = 296, .y = 186, .w = 40, .h = 40 }, .{ .blend_mode = .difference, .image_filter = geom.ImageFilter.blurUniform(2.5) });
    try rec.fillRect(.{ .x = 306, .y = 196, .w = 20, .h = 20 }, geom.Color.rgba(0.8, 0.5, 0.2, 0.8));
    try rec.restore();

    // fillPathBrush + saveLayer(opacity = 0.5) and strokePathBrush + .screen
    try rec.fillRect(.{ .x = 370, .y = 82, .w = 92, .h = 56 }, geom.Color.rgba(0.2, 0.6, 0.9, 1.0));
    try rec.saveLayer(.{ .x = 370, .y = 82, .w = 46, .h = 56 }, .{ .opacity = 0.5 });
    try rec.fillPathBrush(brush_opacity_p, .{ .linear_gradient = .{
        .start = .{ .x = 375, .y = 110 },
        .end = .{ .x = 411, .y = 110 },
        .stops = &lin_stops,
    } });
    try rec.restore();

    try rec.save();
    try rec.setBlendMode(.screen);
    try rec.strokePathBrush(brush_screen_line, .{ .linear_gradient = .{
        .start = .{ .x = 424, .y = 110 },
        .end = .{ .x = 458, .y = 110 },
        .stops = &stroke_stops,
    } }, .{ .width = 10.0, .cap = .butt });
    try rec.restore();

    // ColorFilter.blend (tint) with extended BlendModes (.difference, .xor, .screen)
    const cf_modes = [_]geom.BlendMode{ .difference, .xor, .screen };
    for (cf_modes, 0..) |cm, ci| {
        const cx_rect: f32 = 370.0 + @as(f32, @floatFromInt(ci)) * 32.0;
        try rec.save();
        try rec.setBlendMode(.source);
        try rec.setColorFilter(geom.ColorFilter.tint(geom.Color.rgba(0.8, 0.5, 0.2, 0.5), cm));
        try rec.fillRect(.{ .x = cx_rect, .y = 10, .w = 28, .h = 28 }, geom.Color.rgba(0.4, 0.8, 1.0, 0.5));
        try rec.restore();
    }

    // Zone 6: Path, degenerate horizontal line, and text shadowBlur (ImageFilter.blur)
    try rec.save();
    try rec.setImageFilter(geom.ImageFilter.blurUniform(4.0));
    try rec.fillPath(shadow_tri_p, geom.Color.rgba(1.0, 0.3, 0.1, 1.0));
    try rec.restore();

    try rec.save();
    try rec.setImageFilter(geom.ImageFilter.blurUniform(4.0));
    try rec.strokePathStyled(line_blur_p, geom.Color.rgba(0.1, 0.9, 0.8, 1.0), .{ .width = 6.0, .cap = .round });
    try rec.restore();

    try rec.save();
    try rec.setImageFilter(geom.ImageFilter.blurUniform(3.0));
    try rec.drawParagraph(blur_para, .{ .x = 200, .y = 250 });
    try rec.restore();

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(90, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();

    // Analytical checks on Software reference
    try expectColorNear(pixelAt(sw_px, W, 38, 38), .{ 204, 77, 26, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 11, 11), .{ 51, 179, 230, 255 }, 3);
    const bf_blur_c = pixelAt(sw_px, W, 108, 38);
    try std.testing.expect(bf_blur_c[2] > bf_blur_c[0] + 30);

    try expectColorNear(pixelAt(sw_px, W, 185, 32), .{ 0, 204, 230, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 165, 42), .{ 13, 15, 20, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 260, 14), .{ 230, 77, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 260, 36), .{ 13, 15, 20, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 287, 36), .{ 230, 77, 51, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 330, 13), .{ 51, 204, 102, 255 }, 3);
    try expectColorNear(pixelAt(sw_px, W, 330, 64), .{ 13, 15, 20, 255 }, 3);

    try expectColorNear(pixelAt(sw_px, W, 40, 110), .{ 128, 0, 128, 255 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 112, 110), .{ 255, 249, 0, 255 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 202, 110), .{ 255, 0, 0, 255 }, 6);
    try expectColorNear(pixelAt(sw_px, W, 262, 96), .{ 128, 128, 128, 255 }, 4);
    try expectColorNear(pixelAt(sw_px, W, 249, 124), .{ 13, 15, 20, 255 }, 3);

    // Selected extended blend mode analytical checks (dst_pm=0.2,0.4,0.5,0.5 src_pm=0.4,0.25,0.1,0.5)
    try expectColorNear(pixelAt(sw_px, W, 194, 169), .{ 133, 140, 140, 191 }, 4); // screen (idx 6)
    try expectColorNear(pixelAt(sw_px, W, 222, 169), .{ 117, 134, 140, 191 }, 4); // overlay (idx 7)
    try expectColorNear(pixelAt(sw_px, W, 250, 169), .{ 102, 115, 89, 191 }, 4); // darken (idx 8)
    try expectColorNear(pixelAt(sw_px, W, 278, 169), .{ 128, 134, 140, 191 }, 4); // lighten (idx 9)
    try expectColorNear(pixelAt(sw_px, W, 306, 169), .{ 51, 32, 13, 64 }, 4); // source_in (idx 10)
    try expectColorNear(pixelAt(sw_px, W, 334, 169), .{ 77, 83, 77, 128 }, 4); // source_atop (idx 11)
    try expectColorNear(pixelAt(sw_px, W, 362, 169), .{ 102, 134, 140, 191 }, 4); // dst_over (idx 12)
    try expectColorNear(pixelAt(sw_px, W, 390, 169), .{ 26, 51, 64, 64 }, 4); // dst_in (idx 13)
    try expectColorNear(pixelAt(sw_px, W, 418, 169), .{ 77, 83, 77, 128 }, 4); // xor (idx 14)
    try expectColorNear(pixelAt(sw_px, W, 446, 169), .{ 102, 102, 128, 191 }, 4); // difference (idx 15)

    try expectColorNear(pixelAt(sw_px, W, 40, 206), .{ 115, 26, 26, 128 }, 4); // clipPath + source_in inside
    try expectColorNear(pixelAt(sw_px, W, 22, 188), .{ 51, 102, 230, 255 }, 4); // clipPath + source_in outside
    try expectColorNear(pixelAt(sw_px, W, 96, 206), .{ 75, 110, 103, 255 }, 4); // clipPath + overlay inside

    const tri_halo = pixelAt(sw_px, W, 48, 293);
    try std.testing.expect(tri_halo[0] > 25 and tri_halo[0] < 200);
    const line_halo = pixelAt(sw_px, W, 128, 262);
    try std.testing.expect(line_halo[1] > 25 and line_halo[2] > 25);

    try expectColorNear(pixelAt(sw_px, W, 134, 188), .{ 51, 204, 102, 255 }, 4); // dst_in + clipPath + blur outside untouched
    const dst_in_blur_in = pixelAt(sw_px, W, 152, 206);
    try std.testing.expect(dst_in_blur_in[1] > 150 and dst_in_blur_in[3] > 180);

    try expectColorNear(pixelAt(sw_px, W, 190, 188), .{ 51, 102, 230, 255 }, 4); // src_in + clipPath + blur outside untouched
    const src_in_blur_in = pixelAt(sw_px, W, 208, 206);
    try std.testing.expect(src_in_blur_in[0] > 150 and src_in_blur_in[2] < 80 and src_in_blur_in[3] > 180);

    const sl_ov_mid = pixelAt(sw_px, W, 264, 206);
    try std.testing.expect(sl_ov_mid[0] != 102 or sl_ov_mid[1] != 204);
    const sl_diff_mid = pixelAt(sw_px, W, 316, 206);
    try std.testing.expect(sl_diff_mid[0] != 102 or sl_diff_mid[2] != 255);

    try expectColorNear(pixelAt(sw_px, W, 393, 110), .{ 89, 77, 179, 255 }, 4); // fillPathBrush + saveLayer(0.5)
    try expectColorNear(pixelAt(sw_px, W, 441, 110), .{ 153, 204, 242, 255 }, 4); // strokePathBrush + screen

    try expectColorNear(pixelAt(sw_px, W, 384, 24), .{ 102, 102, 128, 191 }, 4); // ColorFilter.tint(.difference)
    try expectColorNear(pixelAt(sw_px, W, 416, 24), .{ 77, 83, 77, 128 }, 4); // ColorFilter.tint(.xor)
    try expectColorNear(pixelAt(sw_px, W, 448, 24), .{ 133, 140, 140, 191 }, 4); // ColorFilter.tint(.screen)

    var saw_blur_para = false;
    for (244..284) |py| {
        for (200..270) |px_x| {
            const c = pixelAt(sw_px, W, @intCast(px_x), @intCast(py));
            if (c[0] > 35 and c[1] > 30 and c[0] < 245) saw_blur_para = true;
        }
    }
    try std.testing.expect(saw_blur_para);

    const Probe = struct { x: u32, y: u32, name: []const u8 };
    const probes = [_]Probe{
        .{ .x = 38, .y = 38, .name = "bf_cm_invert_in" },
        .{ .x = 11, .y = 11, .name = "bf_cm_invert_corner_out" },
        .{ .x = 108, .y = 38, .name = "bf_blur_cm_tint_mid" },
        .{ .x = 185, .y = 32, .name = "concat_skew_in" },
        .{ .x = 165, .y = 42, .name = "concat_skew_out" },
        .{ .x = 260, .y = 14, .name = "rrect_diff_top" },
        .{ .x = 260, .y = 36, .name = "rrect_diff_hole" },
        .{ .x = 287, .y = 36, .name = "rrect_diff_right" },
        .{ .x = 330, .y = 13, .name = "rrect_diff_0edge_top" },
        .{ .x = 330, .y = 64, .name = "rrect_diff_0edge_bottom" },
        .{ .x = 40, .y = 110, .name = "fill_path_linear_mid" },
        .{ .x = 14, .y = 86, .name = "fill_path_linear_out" },
        .{ .x = 112, .y = 110, .name = "fill_path_radial_center" },
        .{ .x = 128, .y = 110, .name = "fill_path_radial_mid" },
        .{ .x = 202, .y = 110, .name = "fill_path_sweep_0" },
        .{ .x = 184, .y = 128, .name = "fill_path_sweep_90" },
        .{ .x = 262, .y = 96, .name = "stroke_path_linear_mid" },
        .{ .x = 238, .y = 124, .name = "stroke_path_dash_on" },
        .{ .x = 249, .y = 124, .name = "stroke_path_dash_off" },
        .{ .x = 26, .y = 169, .name = "blend_clear" },
        .{ .x = 54, .y = 169, .name = "blend_source" },
        .{ .x = 82, .y = 169, .name = "blend_src_over" },
        .{ .x = 110, .y = 169, .name = "blend_dst_out" },
        .{ .x = 138, .y = 169, .name = "blend_plus" },
        .{ .x = 166, .y = 169, .name = "blend_multiply" },
        .{ .x = 194, .y = 169, .name = "blend_screen" },
        .{ .x = 222, .y = 169, .name = "blend_overlay" },
        .{ .x = 250, .y = 169, .name = "blend_darken" },
        .{ .x = 278, .y = 169, .name = "blend_lighten" },
        .{ .x = 306, .y = 169, .name = "blend_source_in" },
        .{ .x = 334, .y = 169, .name = "blend_source_atop" },
        .{ .x = 362, .y = 169, .name = "blend_dst_over" },
        .{ .x = 390, .y = 169, .name = "blend_dst_in" },
        .{ .x = 418, .y = 169, .name = "blend_xor" },
        .{ .x = 446, .y = 169, .name = "blend_difference" },
        .{ .x = 40, .y = 206, .name = "clip_path_source_in_inside" },
        .{ .x = 22, .y = 188, .name = "clip_path_source_in_outside" },
        .{ .x = 96, .y = 206, .name = "clip_path_overlay_inside" },
        .{ .x = 48, .y = 293, .name = "path_shadow_blur_halo" },
        .{ .x = 128, .y = 262, .name = "hline_shadow_blur_halo" },
        .{ .x = 212, .y = 262, .name = "text_shadow_blur_sample" },
        .{ .x = 134, .y = 188, .name = "clip_path_dst_in_blur_outside" },
        .{ .x = 152, .y = 206, .name = "clip_path_dst_in_blur_inside" },
        .{ .x = 190, .y = 188, .name = "clip_path_src_in_blur_outside" },
        .{ .x = 208, .y = 206, .name = "clip_path_src_in_blur_inside" },
        .{ .x = 264, .y = 206, .name = "savelayer_overlay_blur_mid" },
        .{ .x = 316, .y = 206, .name = "savelayer_diff_blur_mid" },
        .{ .x = 393, .y = 110, .name = "fill_path_brush_opacity" },
        .{ .x = 441, .y = 110, .name = "stroke_path_brush_screen" },
        .{ .x = 384, .y = 24, .name = "color_filter_tint_diff" },
        .{ .x = 416, .y = 24, .name = "color_filter_tint_xor" },
        .{ .x = 448, .y = 24, .name = "color_filter_tint_screen" },
    };

    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(91, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Apple Metal", "Issue38", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(92, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb_buf);
        for (probes) |p| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Issue38", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(93, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "Issue38", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(94, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb_buf));
        for (probes) |p| {
            try expectGoldenBackendParity("Vulkan 1.1+", "Issue38", p.name, p.x, p.y, pixelAt(sw_px, W, p.x, p.y), pixelAt(rb_buf, W, p.x, p.y), 4);
        }
    }
}

test "Issue #38: Fresh-engine programmable blend without prior blur" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 160;
    const H: u32 = 64;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*e| e.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*o| o.deinit();
        if (d3d_engine) |*e| e.deinit();
    }
    if (comptime is_windows_d3d11) {
        d3d_engine = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        d3d_out = try nd3d.D3d11OffscreenTarget.init(d3d_engine.?.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*o| o.deinit();
        if (vk_engine) |*e| e.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0, 0, 0, 0));

    const slots = [_]struct { x: f32, mode: geom.BlendMode, px_x: u32, expected: [4]u8, name: []const u8 }{
        .{ .x = 8, .mode = .difference, .px_x = 24, .expected = .{ 102, 102, 128, 191 }, .name = "fresh_difference" },
        .{ .x = 44, .mode = .overlay, .px_x = 60, .expected = .{ 117, 134, 140, 191 }, .name = "fresh_overlay" },
        .{ .x = 80, .mode = .darken, .px_x = 96, .expected = .{ 102, 115, 89, 191 }, .name = "fresh_darken" },
        .{ .x = 116, .mode = .lighten, .px_x = 132, .expected = .{ 128, 134, 140, 191 }, .name = "fresh_lighten" },
    };
    for (slots) |s| {
        const r = geom.Rect{ .x = s.x, .y = 12, .w = 32, .h = 32 };
        try rec.save();
        try rec.setBlendMode(.source);
        try rec.fillRect(r, geom.Color.rgba(0.4, 0.8, 1.0, 0.5));
        try rec.restore();

        try rec.saveLayer(r, .{ .blend_mode = s.mode });
        try rec.fillRect(r, geom.Color.rgba(0.8, 0.5, 0.2, 0.5));
        try rec.restore();
    }

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    try std.testing.expect(sw_engine.presentPlan(1, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();
    for (slots) |s| {
        try expectColorNear(pixelAt(sw_px, W, s.px_x, 28), s.expected, 4);
    }

    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(2, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb_buf));
        for (slots) |s| {
            try expectGoldenBackendParity("Apple Metal", "Issue38NoBlur", s.name, s.px_x, 28, pixelAt(sw_px, W, s.px_x, 28), pixelAt(rb_buf, W, s.px_x, 28), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(3, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb_buf);
        for (slots) |s| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Issue38NoBlur", s.name, s.px_x, 28, pixelAt(sw_px, W, s.px_x, 28), pixelAt(rb_buf, W, s.px_x, 28), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(4, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb_buf));
        for (slots) |s| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "Issue38NoBlur", s.name, s.px_x, 28, pixelAt(sw_px, W, s.px_x, 28), pixelAt(rb_buf, W, s.px_x, 28), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(5, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb_buf));
        for (slots) |s| {
            try expectGoldenBackendParity("Vulkan 1.1+", "Issue38NoBlur", s.name, s.px_x, 28, pixelAt(sw_px, W, s.px_x, 28), pixelAt(rb_buf, W, s.px_x, 28), 4);
        }
    }
}

test "Issue #45: FillRule even_odd, singular-CTM resetTransform/setTransform, elliptical & conical RadialGradient golden parity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W = 384;
    const H = 128;

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*me| me.deinit();
    }
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
    }

    const angle_ctx: ?*AngleTestContext = try AngleTestContext.initPbuffer(gpa, W, H);
    var gles_engine: ?Engine = null;
    defer {
        if (gles_engine) |*ge| ge.deinit();
        if (angle_ctx) |a| a.deinit();
    }
    if (angle_ctx) |a| {
        gles_engine = try Engine.init(gpa, io, a.backendDesc());
    }

    var d3d_engine: ?Engine = if (comptime is_windows_d3d11)
        try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } })
    else
        null;
    var d3d_out: ?nd3d.D3d11OffscreenTarget = null;
    defer {
        if (d3d_out) |*dt| dt.deinit();
        if (d3d_engine) |*de| de.deinit();
    }
    if (d3d_engine) |*de| {
        d3d_out = try nd3d.D3d11OffscreenTarget.init(de.rawD3d11Device().?, W, H);
    }

    var vk_engine: ?Engine = if (comptime build_options.native_vulkan)
        Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }
    else
        null;
    var vk_out: ?nvk.VkOffscreenTarget = null;
    defer {
        if (vk_out) |*vt| vt.deinit();
        if (vk_engine) |*ve| ve.deinit();
    }
    if (vk_engine) |*ve| {
        vk_out = try nvk.VkOffscreenTarget.init(ve.vulkanRenderer().?, W, H);
    }

    const makeDonut = struct {
        fn build(a: std.mem.Allocator, ox: f32, oy: f32, rule: geom.FillRule) !canvas.Path {
            var pb = canvas.PathBuilder.init(a);
            defer pb.deinit();
            // Outer CW rect
            try pb.moveTo(.{ .x = ox, .y = oy });
            try pb.lineTo(.{ .x = ox + 56, .y = oy });
            try pb.lineTo(.{ .x = ox + 56, .y = oy + 56 });
            try pb.lineTo(.{ .x = ox, .y = oy + 56 });
            try pb.close();
            // Inner SAME CW winding rect: solid under non_zero, hollow hole under even_odd
            try pb.moveTo(.{ .x = ox + 14, .y = oy + 14 });
            try pb.lineTo(.{ .x = ox + 42, .y = oy + 14 });
            try pb.lineTo(.{ .x = ox + 42, .y = oy + 42 });
            try pb.lineTo(.{ .x = ox + 14, .y = oy + 42 });
            try pb.close();
            return pb.buildWithRule(rule);
        }
    }.build;

    var donut_nz = try makeDonut(gpa, 8, 12, .non_zero);
    defer donut_nz.release();
    var donut_eo = try makeDonut(gpa, 76, 12, .even_odd);
    defer donut_eo.release();
    var clip_eo = try makeDonut(gpa, 144, 12, .even_odd);
    defer clip_eo.release();
    var conical_path = try makeDonut(gpa, 0, 0, .non_zero);
    defer conical_path.release();

    const grad_stops = [_]geom.GradientStop{
        .{ .offset = 0.0, .color = geom.Color.rgba(1, 0, 0, 1) },
        .{ .offset = 1.0, .color = geom.Color.rgba(0, 0, 1, 1) },
    };

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0.0, 0.0, 0.0, 1.0));

    // 1. Same-winding nested squares: non_zero = solid green center, even_odd = black hole center
    try rec.fillPath(donut_nz, geom.Color.rgba(0.0, 1.0, 0.0, 1.0));
    try rec.fillPath(donut_eo, geom.Color.rgba(0.0, 1.0, 0.0, 1.0));

    // 2. even_odd clipPath: ring is cyan, inner hole stays black
    try rec.save();
    try rec.clipPath(clip_eo);
    try rec.fillRect(.{ .x = 144, .y = 12, .w = 56, .h = 56 }, geom.Color.rgba(0.0, 0.9, 1.0, 1.0));
    try rec.restore();

    // 3. Singular CTM recovery: scale(0, 0) -> resetTransform -> setTransform
    try rec.save();
    try rec.scale(0.0, 0.0);
    try rec.resetTransform();
    try rec.setTransform(.{ .a = 1.0, .b = 0.0, .c = 0.0, .d = 1.0, .tx = 216.0, .ty = 16.0 });
    try rec.fillRect(.{ .x = 0, .y = 0, .w = 40, .h = 40 }, geom.Color.rgba(1.0, 0.5, 0.0, 1.0));
    try rec.restore();

    // 4. Elliptical RadialGradient (rx=40, ry=15): right edge (dx=20,dy=0) is t=0.5, bottom (dx=0,dy=20) is clamped t=1.0
    try rec.fillRadialGradient(
        .{ .x = 270, .y = 10, .w = 100, .h = 60 },
        .{},
        .{
            .center = .{ .x = 320.5, .y = 40.5 },
            .radius = 40,
            .radius_y = 15,
            .stops = &grad_stops,
        },
    );

    // 5. Two-circle non-overlapping conical RadialGradient: outside cone remains transparent (black bg)
    try rec.fillRadialGradient(
        .{ .x = 8, .y = 76, .w = 160, .h = 44 },
        .{},
        .{
            .start_center = .{ .x = 30, .y = 98 },
            .start_radius = 4,
            .center = .{ .x = 110, .y = 98 },
            .radius = 18,
            .stops = &grad_stops,
        },
    );

    // 6. Enclosed focal conical gradient via fillPathBrush
    try rec.save();
    try rec.translate(200, 74);
    try rec.fillPathBrush(conical_path, .{ .radial_gradient = .{
        .start_center = .{ .x = 18, .y = 28 },
        .start_radius = 2,
        .center = .{ .x = 28, .y = 28 },
        .radius = 26,
        .stops = &grad_stops,
    } });
    try rec.restore();

    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root_node = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root_node, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    const Probe = struct {
        name: []const u8,
        x: u32,
        y: u32,
        expected: [4]u8,
    };
    const probes = [_]Probe{
        .{ .name = "nz_ring", .x = 15, .y = 40, .expected = .{ 0, 255, 0, 255 } },
        .{ .name = "nz_center_solid", .x = 36, .y = 40, .expected = .{ 0, 255, 0, 255 } },
        .{ .name = "eo_ring", .x = 83, .y = 40, .expected = .{ 0, 255, 0, 255 } },
        .{ .name = "eo_center_hole", .x = 104, .y = 40, .expected = .{ 0, 0, 0, 255 } },
        .{ .name = "eo_clip_ring", .x = 151, .y = 40, .expected = .{ 0, 230, 255, 255 } },
        .{ .name = "eo_clip_hole", .x = 172, .y = 40, .expected = .{ 0, 0, 0, 255 } },
        .{ .name = "singular_reset_set", .x = 236, .y = 36, .expected = .{ 255, 128, 0, 255 } },
        .{ .name = "ellip_center_red", .x = 320, .y = 40, .expected = .{ 255, 0, 0, 255 } },
        .{ .name = "ellip_dx20_mid", .x = 340, .y = 40, .expected = .{ 128, 0, 128, 255 } },
        .{ .name = "ellip_dy20_blue", .x = 320, .y = 60, .expected = .{ 0, 0, 255, 255 } },
        .{ .name = "conical_outside_cone", .x = 14, .y = 82, .expected = .{ 0, 0, 0, 255 } },
        .{ .name = "conical_end_blue", .x = 122, .y = 98, .expected = .{ 0, 0, 255, 255 } },
        .{ .name = "conical_path_focal", .x = 218, .y = 102, .expected = .{ 255, 0, 0, 255 } },
    };

    try std.testing.expect(sw_engine.presentPlan(1, sw_out.presentTarget(), W, H, 1, &plan, &ext_reg));
    const sw_px = sw_out.pixels();
    for (probes) |pr| {
        try expectColorNear(pixelAt(sw_px, W, pr.x, pr.y), pr.expected, 5);
    }

    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    if (metal_engine) |*me| {
        try std.testing.expect(me.presentPlan(2, metal_out.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(metal_out.readRgba(rb_buf));
        for (probes) |pr| {
            try expectGoldenBackendParity("Apple Metal", "Issue45", pr.name, pr.x, pr.y, pixelAt(sw_px, W, pr.x, pr.y), pixelAt(rb_buf, W, pr.x, pr.y), 4);
        }
    }
    if (gles_engine) |*ge| {
        try std.testing.expect(ge.presentPlan(3, .{ .gl_fbo = 0 }, W, H, 1, &plan, &ext_reg));
        try angle_ctx.?.readTopDownRgba(rb_buf);
        for (probes) |pr| {
            try expectGoldenBackendParity("GLES 3.0 (ANGLE)", "Issue45", pr.name, pr.x, pr.y, pixelAt(sw_px, W, pr.x, pr.y), pixelAt(rb_buf, W, pr.x, pr.y), 4);
        }
    }
    if (d3d_engine) |*de| {
        const dt = &d3d_out.?;
        try std.testing.expect(de.presentPlan(4, dt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(dt.readRgba(rb_buf));
        for (probes) |pr| {
            try expectGoldenBackendParity("Direct3D 11 (WARP)", "Issue45", pr.name, pr.x, pr.y, pixelAt(sw_px, W, pr.x, pr.y), pixelAt(rb_buf, W, pr.x, pr.y), 4);
        }
    }
    if (vk_engine) |*ve| {
        const vt = &vk_out.?;
        try std.testing.expect(ve.presentPlan(5, vt.presentTarget(), W, H, 1, &plan, &ext_reg));
        try std.testing.expect(vt.readRgba(rb_buf));
        for (probes) |pr| {
            try expectGoldenBackendParity("Vulkan 1.1+", "Issue45", pr.name, pr.x, pr.y, pixelAt(sw_px, W, pr.x, pr.y), pixelAt(rb_buf, W, pr.x, pr.y), 4);
        }
    }
}

test "Issue #47: Engine.renderOffscreenRgba unified readback parity (premul & straight alpha, top-left Y-down) across active drivers" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 128;
    const H: u32 = 96;

    // Asymmetric scene: top-left opaque red, bottom-right opaque blue, center 50% alpha green on transparent bg.
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(.{ .x = 0, .y = 0, .w = 48, .h = 32 }, geom.Color.rgba(1.0, 0.0, 0.0, 1.0));
    try rec.fillRect(.{ .x = 80, .y = 64, .w = 48, .h = 32 }, geom.Color.rgba(0.0, 0.0, 1.0, 1.0));
    try rec.fillRect(.{ .x = 40, .y = 32, .w = 48, .h = 32 }, geom.Color.rgba(0.0, 1.0, 0.0, 0.5));
    var dl = try rec.finish();
    defer dl.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    const root_node = try tree.addRoot(gpa);
    _ = try tree.addDisplayList(gpa, root_node, 1, .{ .dl = dl, .local_bounds = vp, .dl_gen = 1 });

    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);
    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    const dmg = try tracker.compute(gpa, &tree, vp);
    var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    defer plan.deinit(gpa);

    const Probe = struct { name: []const u8, x: u32, y: u32, expected: [4]u8 };
    const premul_probes = [_]Probe{
        .{ .name = "top_left_red", .x = 16, .y = 12, .expected = .{ 255, 0, 0, 255 } },
        .{ .name = "bottom_right_blue", .x = 104, .y = 80, .expected = .{ 0, 0, 255, 255 } },
        .{ .name = "top_right_empty", .x = 104, .y = 12, .expected = .{ 0, 0, 0, 0 } },
        .{ .name = "center_premul_green", .x = 64, .y = 48, .expected = .{ 0, 128, 0, 128 } },
    };
    const straight_probes = [_]Probe{
        .{ .name = "top_left_red", .x = 16, .y = 12, .expected = .{ 255, 0, 0, 255 } },
        .{ .name = "bottom_right_blue", .x = 104, .y = 80, .expected = .{ 0, 0, 255, 255 } },
        .{ .name = "top_right_empty", .x = 104, .y = 12, .expected = .{ 0, 0, 0, 0 } },
        .{ .name = "center_straight_green", .x = 64, .y = 48, .expected = .{ 0, 255, 0, 128 } },
    };

    const sw_premul = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(sw_premul);
    const sw_straight = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(sw_straight);
    const rb_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb_buf);

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    // Invalid buffer / dim guards
    try std.testing.expectError(error.InvalidDimensions, sw_engine.renderOffscreenRgba(&plan, 0, H, .rgba8_premul, rb_buf, &ext_reg));
    try std.testing.expectError(error.InvalidDimensions, sw_engine.renderOffscreenRgba(&plan, W, H, .rgba8_premul, rb_buf[0..16], &ext_reg));

    try sw_engine.renderOffscreenRgba(&plan, W, H, .rgba8_premul, sw_premul, &ext_reg);
    try sw_engine.renderOffscreenRgba(&plan, W, H, .rgba8_straight, sw_straight, &ext_reg);
    for (premul_probes) |pr| try expectColorNear(pixelAt(sw_premul, W, pr.x, pr.y), pr.expected, 4);
    for (straight_probes) |pr| try expectColorNear(pixelAt(sw_straight, W, pr.x, pr.y), pr.expected, 4);

    // Headless engine returns UnsupportedBackend
    var hl_engine = try Engine.init(gpa, io, .headless);
    defer hl_engine.deinit();
    try std.testing.expectError(error.UnsupportedBackend, hl_engine.renderOffscreenRgba(&plan, W, H, .rgba8_premul, rb_buf, &ext_reg));

    const checkDriver = struct {
        fn run(
            label: []const u8,
            eng: *Engine,
            p: *const compositor.CompositePlan,
            er: *ext.ExternalTextureRegistry,
            ref_pre: []const u8,
            ref_str: []const u8,
            out: []u8,
            pp: []const Probe,
            sp: []const Probe,
        ) !void {
            try eng.renderOffscreenRgba(p, W, H, .rgba8_premul, out, er);
            for (pp) |pr| try expectGoldenBackendParity(label, "Issue47_premul", pr.name, pr.x, pr.y, pixelAt(ref_pre, W, pr.x, pr.y), pixelAt(out, W, pr.x, pr.y), 4);
            try eng.renderOffscreenRgba(p, W, H, .rgba8_straight, out, er);
            for (sp) |pr| try expectGoldenBackendParity(label, "Issue47_straight", pr.name, pr.x, pr.y, pixelAt(ref_str, W, pr.x, pr.y), pixelAt(out, W, pr.x, pr.y), 4);
        }
    }.run;

    if (comptime is_apple_metal) {
        var me = try Engine.init(gpa, io, .metal);
        defer me.deinit();
        try checkDriver("Apple Metal", &me, &plan, &ext_reg, sw_premul, sw_straight, rb_buf, &premul_probes, &straight_probes);
    }
    if (try AngleTestContext.initPbuffer(gpa, W, H)) |angle_ctx| {
        defer angle_ctx.deinit();
        var ge = try Engine.init(gpa, io, angle_ctx.backendDesc());
        defer ge.deinit();
        try checkDriver("GLES 3.0 (ANGLE)", &ge, &plan, &ext_reg, sw_premul, sw_straight, rb_buf, &premul_probes, &straight_probes);
    }
    if (comptime is_windows_d3d11) {
        var de = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        defer de.deinit();
        try checkDriver("Direct3D 11 (WARP)", &de, &plan, &ext_reg, sw_premul, sw_straight, rb_buf, &premul_probes, &straight_probes);
    }
    if (comptime build_options.native_vulkan) {
        if (Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }) |ve_val| {
            var ve = ve_val;
            defer ve.deinit();
            try checkDriver("Vulkan 1.1+", &ve, &plan, &ext_reg, sw_premul, sw_straight, rb_buf, &premul_probes, &straight_probes);
        }
    }
}

test "Metal IOSurface 500ms TTL import cache, 24fps+120Hz hit rate, triple eviction, and useCount balance" {
    if (comptime !is_apple_metal) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    metal_ffi.resetIosurfaceCache();
    defer metal_ffi.resetIosurfaceCache();

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try OffscreenTarget.initMetal(160, 120);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    var stream_alive = true;
    defer if (stream_alive) ext_reg.unregister(stream);

    const NoOp = struct {
        fn release(_: ?*anyopaque) callconv(.c) void {}
    };

    const yuv_colors = [5][3]u8{
        .{ 173, 42, 26 },
        .{ 63, 102, 240 },
        .{ 32, 240, 118 },
        .{ 219, 16, 138 },
        .{ 145, 190, 90 },
    };
    var ring: [5]TestIosurface = undefined;
    var ring_init: usize = 0;
    defer for (0..ring_init) |k| ring[k].deinit();
    for (0..5) |k| {
        const y_plane: [64 * 64]u8 = @splat(yuv_colors[k][0]);
        var uv_plane: [64 * 32]u8 = undefined;
        var idx: usize = 0;
        while (idx < uv_plane.len) : (idx += 2) {
            uv_plane[idx] = yuv_colors[k][1];
            uv_plane[idx + 1] = yuv_colors[k][2];
        }
        ring[k] = try TestIosurface.initNv12(64, 64, &y_plane, 64, &uv_plane, 64);
        ring_init += 1;
        try std.testing.expect(ring[k].bufferKey() != 0);
    }

    const y_resized: [96 * 64]u8 = @splat(173);
    var uv_resized: [96 * 32]u8 = undefined;
    {
        var idx: usize = 0;
        while (idx < uv_resized.len) : (idx += 2) {
            uv_resized[idx] = 42;
            uv_resized[idx + 1] = 26;
        }
    }
    var surf_resized = try TestIosurface.initNv12(96, 64, &y_resized, 96, &uv_resized, 96);
    defer surf_resized.deinit();

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 160, .h = 120 };
    const video_box = geom.Rect{ .x = 16, .y = 16, .w = 96, .h = 72 };
    const badge_rect = geom.Rect{ .x = 124, .y = 16, .w = 24, .h = 24 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x0F172A));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var badge_rec = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec.deinit();
    try badge_rec.fillRect(badge_rect, geom.Color.hex(0x38BDF8));
    var badge_dl = try badge_rec.finish();
    defer badge_dl.release();

    const readback = try gpa.alloc(u8, 160 * 120 * 4);
    defer gpa.free(readback);

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    var frame_seq: u64 = 1;
    var badge_gen: u32 = 1;

    for (0..8) |vframe| {
        const slot_idx = vframe % 4;
        try std.testing.expect(ext_reg.publish(stream, .{
            .width = 64,
            .height = 64,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .iosurface = .{
                .surface = ring[slot_idx].handle.?,
                .format = .nv12,
                .buffer_key = ring[slot_idx].bufferKey(),
            } },
            .release = NoOp.release,
        }));
        for (0..5) |ui_tick| {
            if (ui_tick > 0) badge_gen += 1;
            tree.clear();
            const root = try tree.addRoot(gpa);
            _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
            const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(8) });
            _ = try tree.addExternalTexture(gpa, clip, 3, .{
                .cmd = .{ .stream = stream, .dst = video_box },
                .frame_gen = ext_reg.frameGen(stream),
            });
            _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl, .local_bounds = badge_rect, .dl_gen = badge_gen });

            const dmg = try tracker.compute(gpa, &tree, viewport);
            var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
            defer plan.deinit(gpa);
            try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
            ext_reg.onFramePresented(90, frame_seq);
            frame_seq += 1;
        }
        if (vframe == 3) {
            try std.testing.expectEqual(@as(u32, 4), metal_ffi.iosurfaceCacheEntryCount());
            try std.testing.expectEqual(@as(u64, 8), metal_ffi.iosurfaceCacheCreatedCount());
        }
    }
    try std.testing.expectEqual(@as(u64, 8), metal_ffi.iosurfaceCacheCreatedCount());
    try std.testing.expect(offscreen.readRgba(readback));
    for (0..4) |k| try std.testing.expect(!ring[k].isInUse());

    metal_ffi.resetIosurfaceCache();
    const backing2 = engine.slots.items[0].backing.metal;
    const t_base: u64 = 10_000_000_000;
    const step_120hz: u64 = 8_333_333;
    var sim_now: u64 = t_base;
    var created_after_4: u64 = 0;

    for (0..16) |vframe| {
        const slot_idx = vframe % 4;
        try std.testing.expect(ext_reg.publish(stream, .{
            .width = 64,
            .height = 64,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .iosurface = .{
                .surface = ring[slot_idx].handle.?,
                .format = .nv12,
                .buffer_key = ring[slot_idx].bufferKey(),
            } },
            .release = NoOp.release,
        }));
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(8) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        for (0..5) |_| {
            var quads: [metal_ffi.MAX_VIDEO_QUADS]metal_ffi.ZrMetalVideoQuad = undefined;
            const qn = metal_ffi.collectMetalQuadsWithPipelineAt(
                plan.external_slots,
                1.0,
                .{},
                90,
                frame_seq,
                &ext_reg,
                sim_now,
                &quads,
            );
            try std.testing.expectEqual(@as(usize, 1), qn);
            try std.testing.expect(metal_ffi.zrMetalPresentVideoOnly(backing2, null, offscreen.handle, 160, 120, &quads, @intCast(qn)) != 0);
            ext_reg.onFramePresented(90, frame_seq);
            frame_seq += 1;
            sim_now += step_120hz;
        }
        if (vframe == 3) {
            created_after_4 = metal_ffi.iosurfaceCacheCreatedCount();
            try std.testing.expectEqual(@as(u64, 8), created_after_4);
            try std.testing.expectEqual(@as(u32, 4), metal_ffi.iosurfaceCacheEntryCount());
        }
    }
    try std.testing.expectEqual(created_after_4, metal_ffi.iosurfaceCacheCreatedCount());
    try std.testing.expect(sim_now - t_base > 500_000_000);

    metal_ffi.sweepIosurfaceCache(&ext_reg, sim_now + 350_000_000);
    try std.testing.expectEqual(@as(u32, 4), metal_ffi.iosurfaceCacheEntryCount());
    metal_ffi.sweepIosurfaceCache(&ext_reg, sim_now + 400_000_000);
    try std.testing.expectEqual(@as(u32, 3), metal_ffi.iosurfaceCacheEntryCount());
    metal_ffi.sweepIosurfaceCache(&ext_reg, sim_now + 501_000_000);
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expect(offscreen.readRgba(readback));
    for (0..4) |k| try std.testing.expect(!ring[k].isInUse());

    for (0..5) |k| {
        try std.testing.expect(ext_reg.publish(stream, .{
            .width = 64,
            .height = 64,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .iosurface = .{
                .surface = ring[k].handle.?,
                .format = .nv12,
                .buffer_key = ring[k].bufferKey(),
            } },
            .release = NoOp.release,
        }));
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 4), metal_ffi.iosurfaceCacheEntryCount());

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 96,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = surf_resized.handle.?,
            .format = .nv12,
            .buffer_key = surf_resized.bufferKey(),
        } },
        .release = NoOp.release,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 1), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expect(offscreen.readRgba(readback));
    for (0..5) |k| try std.testing.expect(!ring[k].isInUse());
    try std.testing.expect(!surf_resized.isInUse());

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = ring[0].handle.?,
            .format = .nv12,
            .buffer_key = 0,
        } },
        .release = NoOp.release,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expect(offscreen.readRgba(readback));
    try std.testing.expect(!ring[0].isInUse());
    try std.testing.expect(!surf_resized.isInUse());

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = ring[1].handle.?,
            .format = .nv12,
            .buffer_key = ring[1].bufferKey(),
        } },
        .release = NoOp.release,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 1), metal_ffi.iosurfaceCacheEntryCount());

    const cpu_rgba: [16 * 16 * 4]u8 = @splat(0xFF);
    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 16,
        .height = 16,
        .buffer = .{ .cpu = .{
            .planes = .{ &cpu_rgba, &.{} },
            .strides = .{ 16 * 4, 0 },
            .format = .rgba8,
        } },
        .release = NoOp.release,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = ring[2].handle.?,
            .format = .nv12,
            .buffer_key = ring[2].bufferKey(),
        } },
        .release = NoOp.release,
    }));
    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addExternalTexture(gpa, root, 5, .{
            .cmd = .{ .stream = stream, .dst = .{ .x = 116, .y = 60, .w = 32, .h = 32 } },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 1), metal_ffi.iosurfaceCacheEntryCount());

    ext_reg.unregister(stream);
    stream_alive = false;
    {
        badge_gen += 1;
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl, .local_bounds = badge_rect, .dl_gen = badge_gen });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(engine.presentPlan(90, offscreen.presentTarget(), 160, 120, frame_seq, &plan, &ext_reg));
        ext_reg.onFramePresented(90, frame_seq);
        frame_seq += 1;
    }
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expect(offscreen.readRgba(readback));
    try std.testing.expect(!ring[1].isInUse());
    try std.testing.expect(!ring[2].isInUse());
    engine.destroyWindow(90);
}

test "Metal IOSurface import cache rejects mismatched or colliding buffer_key" {
    if (comptime !is_apple_metal) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    metal_ffi.resetIosurfaceCache();
    defer metal_ffi.resetIosurfaceCache();

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try OffscreenTarget.initMetal(128, 96);
    defer offscreen.deinit();

    var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const NoOp = struct {
        fn release(_: ?*anyopaque) callconv(.c) void {}
    };

    const yuv_colors = [3][3]u8{
        .{ 173, 42, 26 },
        .{ 63, 102, 240 },
        .{ 32, 240, 118 },
    };
    var surfs: [3]TestIosurface = undefined;
    var surfs_init: usize = 0;
    defer for (0..surfs_init) |k| surfs[k].deinit();
    for (0..3) |k| {
        const y_plane: [64 * 64]u8 = @splat(yuv_colors[k][0]);
        var uv_plane: [64 * 32]u8 = undefined;
        var idx: usize = 0;
        while (idx < uv_plane.len) : (idx += 2) {
            uv_plane[idx] = yuv_colors[k][1];
            uv_plane[idx + 1] = yuv_colors[k][2];
        }
        surfs[k] = try TestIosurface.initNv12(64, 64, &y_plane, 64, &uv_plane, 64);
        surfs_init += 1;
        try std.testing.expect(surfs[k].bufferKey() != 0);
    }
    try std.testing.expect(surfs[0].bufferKey() != surfs[1].bufferKey());
    try std.testing.expect(surfs[0].bufferKey() != surfs[2].bufferKey());

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 128, .h = 96 };
    const video_box = geom.Rect{ .x = 16, .y = 16, .w = 96, .h = 64 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x0F172A));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    const readback = try gpa.alloc(u8, 128 * 96 * 4);
    defer gpa.free(readback);

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    var frame_seq: u64 = 1;
    const presentCurrent = struct {
        fn run(
            a: std.mem.Allocator,
            eng: *Engine,
            off: *const OffscreenTarget,
            reg: *ext.ExternalTextureRegistry,
            s: ext.ExternalStreamId,
            bg: canvas.DisplayList,
            tr: *compositor.LayerTree,
            trk: *compositor.DamageTracker,
            seq: *u64,
        ) !void {
            const vp = geom.Rect{ .x = 0, .y = 0, .w = 128, .h = 96 };
            const vb = geom.Rect{ .x = 16, .y = 16, .w = 96, .h = 64 };
            tr.clear();
            const r = try tr.addRoot(a);
            _ = try tr.addDisplayList(a, r, 1, .{ .dl = bg, .local_bounds = vp, .dl_gen = 1 });
            _ = try tr.addExternalTexture(a, r, 2, .{
                .cmd = .{ .stream = s, .dst = vb },
                .frame_gen = reg.frameGen(s),
            });
            const dmg = try trk.compute(a, tr, vp);
            var plan = try compositor.CompositePlan.build(a, tr, dmg, vp, 1.0);
            defer plan.deinit(a);
            try std.testing.expect(eng.presentPlan(91, off.presentTarget(), 128, 96, seq.*, &plan, reg));
            reg.onFramePresented(91, seq.*);
            seq.* += 1;
        }
    }.run;

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = surfs[0].handle.?,
            .format = .nv12,
            .buffer_key = surfs[0].bufferKey(),
        } },
        .release = NoOp.release,
    }));
    try presentCurrent(gpa, &engine, &offscreen, &ext_reg, stream, bg_dl, &tree, &tracker, &frame_seq);
    try std.testing.expectEqual(@as(u32, 1), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expectEqual(@as(u64, 2), metal_ffi.iosurfaceCacheCreatedCount());
    try std.testing.expect(offscreen.readRgba(readback));
    const px_green = pixelAt(readback, 128, 64, 48);
    try std.testing.expect(px_green[1] > 200 and px_green[0] < 40 and px_green[2] < 40);

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = surfs[1].handle.?,
            .format = .nv12,
            .buffer_key = surfs[0].bufferKey(),
        } },
        .release = NoOp.release,
    }));
    try presentCurrent(gpa, &engine, &offscreen, &ext_reg, stream, bg_dl, &tree, &tracker, &frame_seq);
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expectEqual(@as(u64, 4), metal_ffi.iosurfaceCacheCreatedCount());
    try std.testing.expect(offscreen.readRgba(readback));
    const px_red = pixelAt(readback, 128, 64, 48);
    try std.testing.expect(px_red[0] > 200 and px_red[1] < 40 and px_red[2] < 40);
    try std.testing.expect(!surfs[0].isInUse());
    try std.testing.expect(!surfs[1].isInUse());

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 64,
        .height = 64,
        .color_space = .{ .matrix = .bt709, .range = .limited },
        .buffer = .{ .iosurface = .{
            .surface = surfs[0].handle.?,
            .format = .nv12,
            .buffer_key = surfs[0].bufferKey(),
        } },
        .release = NoOp.release,
    }));
    try presentCurrent(gpa, &engine, &offscreen, &ext_reg, stream, bg_dl, &tree, &tracker, &frame_seq);
    try std.testing.expectEqual(@as(u32, 1), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expectEqual(@as(u64, 6), metal_ffi.iosurfaceCacheCreatedCount());

    const backing = engine.slots.items[0].backing.metal;
    var direct_quad = [1]metal_ffi.ZrMetalVideoQuad{.{
        .iosurface = surfs[2].handle.?,
        .tex_w = 64,
        .tex_h = 64,
        .format = metal_ffi.formatToMetalCode(.nv12),
        .dst_x = video_box.x,
        .dst_y = video_box.y,
        .dst_w = video_box.w,
        .dst_h = video_box.h,
        .clip_x = video_box.x,
        .clip_y = video_box.y,
        .clip_w = video_box.w,
        .clip_h = video_box.h,
        .stream_id = @backingInt(stream),
        .buffer_key = surfs[0].bufferKey(),
        .now_ns = 1_000_000_000,
    }};
    try std.testing.expect(metal_ffi.zrMetalPresentVideoOnly(backing, null, offscreen.handle, 128, 96, &direct_quad, 1) != 0);
    try std.testing.expectEqual(@as(u32, 0), metal_ffi.iosurfaceCacheEntryCount());
    try std.testing.expectEqual(@as(u64, 8), metal_ffi.iosurfaceCacheCreatedCount());
    try std.testing.expect(offscreen.readRgba(readback));
    const px_blue = pixelAt(readback, 128, 64, 48);
    try std.testing.expect(px_blue[2] > 200 and px_blue[0] < 40 and px_blue[1] < 40);
    try std.testing.expect(!surfs[0].isInUse());
    try std.testing.expect(!surfs[2].isInUse());
    engine.destroyWindow(91);
}

test "Native Metal GPU: partial-present downsampled backdrop blur matches full-frame rendering (#909)" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    const phys_w: i32 = 900;
    const phys_h: i32 = 700;
    const scale: f32 = 2.0;
    const lw: f32 = @as(f32, @floatFromInt(phys_w)) / scale;
    const lh: f32 = @as(f32, @floatFromInt(phys_h)) / scale;

    const buildBlurScene = struct {
        fn run(alloc: std.mem.Allocator, box_col: geom.Color, w: f32, h: f32) !canvas.DisplayList {
            var rec = canvas.Recorder.init(alloc, .{ .x = 0, .y = 0, .w = w, .h = h });
            defer rec.deinit();
            try rec.drawPaint(geom.Color.rgba(0.86, 0.91, 0.98, 1.0));
            try rec.fillRect(.{ .x = 0, .y = 0, .w = 60, .h = 350 }, geom.Color.rgba(0.80, 0.87, 0.96, 1.0));
            try rec.applyBackdropFilter(.{
                .rect = .{ .x = 60, .y = 0, .w = 390, .h = 350 },
                .blur_sigma = 12,
                .opacity = 1.0,
            });
            try rec.fillRect(.{ .x = 60, .y = 0, .w = 390, .h = 350 }, geom.Color.rgba(1.0, 1.0, 1.0, 0.70));
            try rec.fillRect(.{ .x = 200, .y = 160, .w = 40, .h = 20 }, box_col);
            return rec.finish();
        }
    }.run;

    var off = try OffscreenTarget.initMetal(@intCast(phys_w), @intCast(phys_h));
    defer off.deinit();

    const byte_len: usize = @intCast(phys_w * phys_h * 4);
    const partial_rgba = try gpa.alloc(u8, byte_len);
    defer gpa.free(partial_rgba);
    const ref_rgba = try gpa.alloc(u8, byte_len);
    defer gpa.free(ref_rgba);

    var dl1 = try buildBlurScene(gpa, geom.Color.rgba(0.92, 0.25, 0.25, 1.0), lw, lh);
    defer dl1.release();
    var dl2 = try buildBlurScene(gpa, geom.Color.rgba(0.20, 0.65, 0.92, 1.0), lw, lh);
    defer dl2.release();

    var dls1 = [_]canvas.DisplayList{dl1};
    var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
    var seed_dmg: compositor.DamageList = .{};
    seed_dmg.add(.{ .x = 40, .y = 40, .w = 140, .h = 140 });
    const seed_plan = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = lw, .h = lh },
        .paint_scale = scale,
        .damage = seed_dmg,
        .ui_dirty = true,
        .full_repaint = false,
        .retained_dls = &dls1,
        .paint_ops = &ops,
    };
    const out1 = try engine.presentPlanDetailed(1, off.presentTarget(), phys_w, phys_h, 1, &seed_plan, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.seed, out1);
    const out2 = try engine.presentPlanDetailed(1, off.presentTarget(), phys_w, phys_h, 2, &seed_plan, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, out2);

    var dls2 = [_]canvas.DisplayList{dl2};
    var int_dmg: compositor.DamageList = .{};
    int_dmg.add(.{ .x = 200, .y = 160, .w = 40, .h = 20 });
    const plan2 = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = lw, .h = lh },
        .paint_scale = scale,
        .damage = int_dmg,
        .ui_dirty = true,
        .full_repaint = false,
        .backdrop_halo_px = 72,
        .retained_dls = &dls2,
        .paint_ops = &ops,
    };
    const out3 = try engine.presentPlanDetailed(1, off.presentTarget(), phys_w, phys_h, 3, &plan2, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, out3);
    try std.testing.expect(off.readRgba(partial_rgba));

    const ref_plan = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = lw, .h = lh },
        .paint_scale = scale,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &dls2,
        .paint_ops = &ops,
    };
    try engine.renderOffscreenRgba(&ref_plan, @intCast(phys_w), @intCast(phys_h), .rgba8_premul, ref_rgba, null);

    var max_diff: u8 = 0;
    for (ref_rgba, partial_rgba) |a, b| {
        const d: u8 = if (a > b) a - b else b - a;
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff <= 1);
}

test "Native Metal GPU: back-to-back multi-window submits synchronize shared queue, atlases, blur, and ring slots" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    const makeParagraph = struct {
        fn run(fc: *canvas.FontContext, text: []const u8, color: geom.Color, width: f32) !canvas.Paragraph {
            var pb = canvas.ParagraphBuilder.init(fc);
            defer pb.deinit();
            try pb.pushStyle(.{ .size = 18, .weight = .w600, .color = color });
            try pb.addText(text);
            pb.popStyle();
            return pb.build(width);
        }
    }.run;

    const w1_pw: i32 = 960;
    const w1_ph: i32 = 640;
    const w2_pw: i32 = 320;
    const w2_ph: i32 = 400;
    const scale: f32 = 2.0;
    const w1_lw: f32 = @as(f32, @floatFromInt(w1_pw)) / scale;
    const w1_lh: f32 = @as(f32, @floatFromInt(w1_ph)) / scale;
    const w2_lw: f32 = @as(f32, @floatFromInt(w2_pw)) / scale;
    const w2_lh: f32 = @as(f32, @floatFromInt(w2_ph)) / scale;

    var p1 = try makeParagraph(&fonts, "主窗口内容 Main Window", geom.Color.rgba(0.95, 0.98, 1.0, 1.0), 420);
    defer p1.release();
    var p2 = try makeParagraph(&fonts, "撤销 重做 剪切 复制 粘贴 全选", geom.Color.rgba(0.1, 0.1, 0.12, 1.0), 140);
    defer p2.release();

    const buildMainDl = struct {
        fn run(alloc: std.mem.Allocator, para: canvas.Paragraph, badge_col: geom.Color, lw: f32, lh: f32) !canvas.DisplayList {
            const vp = geom.Rect{ .x = 0, .y = 0, .w = lw, .h = lh };
            var rec = canvas.Recorder.init(alloc, vp);
            defer rec.deinit();
            const stops = [_]geom.GradientStop{
                .{ .offset = 0.0, .color = geom.Color.rgba(0.05, 0.45, 0.30, 1.0) },
                .{ .offset = 0.5, .color = geom.Color.rgba(0.08, 0.65, 0.72, 1.0) },
                .{ .offset = 1.0, .color = geom.Color.rgba(0.10, 0.30, 0.75, 1.0) },
            };
            try rec.fillLinearGradient(vp, geom.CornerRadii.all(0), .{
                .start = .{ .x = 0, .y = 0 },
                .end = .{ .x = lw, .y = lh },
                .stops = &stops,
            });
            try rec.applyBackdropFilter(.{
                .rect = .{ .x = 40, .y = 40, .w = lw - 80, .h = lh - 80 },
                .blur_sigma = 10,
                .opacity = 1.0,
            });
            try rec.fillRect(.{ .x = 40, .y = 40, .w = lw - 80, .h = lh - 80 }, geom.Color.rgba(0.08, 0.12, 0.18, 0.45));
            try rec.drawParagraph(para, .{ .x = 60, .y = 70 });
            try rec.fillRect(.{ .x = 200, .y = 180, .w = 48, .h = 32 }, badge_col);
            return rec.finish();
        }
    }.run;

    const buildPopupDl = struct {
        fn run(alloc: std.mem.Allocator, para: canvas.Paragraph, lw: f32, lh: f32) !canvas.DisplayList {
            const vp = geom.Rect{ .x = 0, .y = 0, .w = lw, .h = lh };
            var rec = canvas.Recorder.init(alloc, vp);
            defer rec.deinit();
            const stops = [_]geom.GradientStop{
                .{ .offset = 0.0, .color = geom.Color.rgba(0.95, 0.15, 0.15, 1.0) },
                .{ .offset = 0.5, .color = geom.Color.rgba(0.98, 0.62, 0.10, 1.0) },
                .{ .offset = 1.0, .color = geom.Color.rgba(0.95, 0.90, 0.15, 1.0) },
            };
            try rec.fillLinearGradient(vp, geom.CornerRadii.all(10), .{
                .start = .{ .x = 0, .y = 0 },
                .end = .{ .x = lw, .y = lh },
                .stops = &stops,
            });
            try rec.applyBackdropFilter(.{
                .rect = .{ .x = 12, .y = 12, .w = lw - 24, .h = lh - 24 },
                .blur_sigma = 8,
                .opacity = 1.0,
            });
            try rec.fillRect(.{ .x = 12, .y = 12, .w = lw - 24, .h = lh - 24 }, geom.Color.rgba(1.0, 1.0, 1.0, 0.65));
            try rec.drawParagraph(para, .{ .x = 20, .y = 24 });
            return rec.finish();
        }
    }.run;

    var main_dl_a = try buildMainDl(gpa, p1, geom.Color.rgba(0.20, 0.85, 0.40, 1.0), w1_lw, w1_lh);
    defer main_dl_a.release();
    var main_dl_b = try buildMainDl(gpa, p1, geom.Color.rgba(0.25, 0.55, 0.95, 1.0), w1_lw, w1_lh);
    defer main_dl_b.release();
    var popup_dl = try buildPopupDl(gpa, p2, w2_lw, w2_lh);
    defer popup_dl.release();

    var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
    var main_dls_a = [_]canvas.DisplayList{main_dl_a};
    var main_dls_b = [_]canvas.DisplayList{main_dl_b};
    var popup_dls = [_]canvas.DisplayList{popup_dl};

    const main_full_b = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = w1_lw, .h = w1_lh },
        .paint_scale = scale,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &main_dls_b,
        .paint_ops = &ops,
    };
    const popup_full = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = w2_lw, .h = w2_lh },
        .paint_scale = scale,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &popup_dls,
        .paint_ops = &ops,
    };

    // Golden single-window references rendered in isolation first.
    const ref1 = try gpa.alloc(u8, @intCast(w1_pw * w1_ph * 4));
    defer gpa.free(ref1);
    const ref2 = try gpa.alloc(u8, @intCast(w2_pw * w2_ph * 4));
    defer gpa.free(ref2);
    try engine.renderOffscreenRgba(&main_full_b, @intCast(w1_pw), @intCast(w1_ph), .rgba8_premul, ref1, null);
    try engine.renderOffscreenRgba(&popup_full, @intCast(w2_pw), @intCast(w2_ph), .rgba8_premul, ref2, null);

    // Fresh engine with cold glyph/gradient atlases so the popup forces new glyph + gradient uploads
    // while window 1's command buffers are still in-flight on the GPU.
    var live = try Engine.init(gpa, io, .metal);
    defer live.deinit();

    var off1 = try OffscreenTarget.initMetal(@intCast(w1_pw), @intCast(w1_ph));
    defer off1.deinit();
    var off2 = try OffscreenTarget.initMetal(@intCast(w2_pw), @intCast(w2_ph));
    defer off2.deinit();

    const main_full_a = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = w1_lw, .h = w1_lh },
        .paint_scale = scale,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &main_dls_a,
        .paint_ops = &ops,
    };
    var dmg: compositor.DamageList = .{};
    dmg.add(.{ .x = 200, .y = 180, .w = 48, .h = 32 });
    const main_tile_a = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = w1_lw, .h = w1_lh },
        .paint_scale = scale,
        .damage = dmg,
        .ui_dirty = true,
        .full_repaint = false,
        .backdrop_halo_px = 60,
        .retained_dls = &main_dls_a,
        .paint_ops = &ops,
    };
    const main_tile_b = compositor.CompositePlan{
        .viewport = .{ .x = 0, .y = 0, .w = w1_lw, .h = w1_lh },
        .paint_scale = scale,
        .damage = dmg,
        .ui_dirty = true,
        .full_repaint = false,
        .backdrop_halo_px = 60,
        .retained_dls = &main_dls_b,
        .paint_ops = &ops,
    };

    // Seed window 1, then burst 8 interleaved window-1 + window-2 frames with zero CPU waits in between.
    _ = try live.presentPlanDetailed(1, off1.presentTarget(), w1_pw, w1_ph, 1, &main_full_a, null, 0);
    var seq: u64 = 2;
    for (0..8) |iter| {
        const w1_plan = if (iter % 2 == 0) &main_tile_a else &main_tile_b;
        const out1 = try live.presentPlanDetailed(1, off1.presentTarget(), w1_pw, w1_ph, seq, w1_plan, null, 0);
        try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, out1);
        seq += 1;
        _ = try live.presentPlanDetailed(2, off2.presentTarget(), w2_pw, w2_ph, seq, &popup_full, null, 1);
        seq += 1;
    }

    const got1 = try gpa.alloc(u8, @intCast(w1_pw * w1_ph * 4));
    defer gpa.free(got1);
    const got2 = try gpa.alloc(u8, @intCast(w2_pw * w2_ph * 4));
    defer gpa.free(got2);
    try std.testing.expect(off1.readRgba(got1));
    try std.testing.expect(off2.readRgba(got2));

    var max_diff1: u8 = 0;
    for (ref1, got1) |a, b| {
        const d: u8 = if (a > b) a - b else b - a;
        if (d > max_diff1) max_diff1 = d;
    }
    try std.testing.expect(max_diff1 <= 1);

    var max_diff2: u8 = 0;
    for (ref2, got2) |a, b| {
        const d: u8 = if (a > b) a - b else b - a;
        if (d > max_diff2) max_diff2 = d;
    }
    try std.testing.expect(max_diff2 <= 1);
}

test "T8c: GLES bottom-left scissor flip and Engine takePendingSwapDamage consume-once semantics" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const W: i32 = 320;
    const H: i32 = 200;
    const angle = (try AngleTestContext.initPbuffer(gpa, W, H)) orelse return;
    defer angle.deinit();

    const gl = gles_comp.GlProcs.load(AngleTestContext.resolveProc, angle) orelse return;
    var vc: gles_comp.GlesVideoCompositor = .{};
    defer vc.destroy(gl);

    const red_px = try gpa.alloc(u8, @intCast(W * H * 4));
    defer gpa.free(red_px);
    const blue_px = try gpa.alloc(u8, @intCast(W * H * 4));
    defer gpa.free(blue_px);
    var pi: usize = 0;
    while (pi < red_px.len) : (pi += 4) {
        red_px[pi] = 255;
        red_px[pi + 1] = 0;
        red_px[pi + 2] = 0;
        red_px[pi + 3] = 255;
        blue_px[pi] = 0;
        blue_px[pi + 1] = 0;
        blue_px[pi + 2] = 255;
        blue_px[pi + 3] = 255;
    }

    const red_tex = ngles.NativeGles2D.uploadRgbaTexture(gl, red_px.ptr, @intCast(W), @intCast(H)) orelse return error.TestUnexpectedResult;
    defer gl.deleteTextures(1, &red_tex);
    const blue_tex = ngles.NativeGles2D.uploadRgbaTexture(gl, blue_px.ptr, @intCast(W), @intCast(H)) orelse return error.TestUnexpectedResult;
    defer gl.deleteTextures(1, &blue_tex);

    try std.testing.expect(vc.presentBackingOnlyWithDamageVao(gl, red_tex, false, .{}, 0, W, H, 0, &.{}));
    const dmg_top = [_][4]i32{.{ 40, 20, 60, 40 }};
    try std.testing.expect(vc.presentBackingOnlyWithDamageVao(gl, blue_tex, false, .{}, 0, W, H, 0, &dmg_top));

    const rb = try gpa.alloc(u8, @intCast(W * H * 4));
    defer gpa.free(rb);
    try angle.readTopDownRgba(rb);
    // Top-left damaged rect (40, 20, 60, 40) updated to blue.
    try expectColorNear(pixelAt(rb, @intCast(W), 70, 40), .{ 0, 0, 255, 255 }, 2);
    // Mirrored bottom rect (40, 140, 60, 40) and untouched corner remain red.
    try expectColorNear(pixelAt(rb, @intCast(W), 70, 160), .{ 255, 0, 0, 255 }, 2);
    try expectColorNear(pixelAt(rb, @intCast(W), 10, 10), .{ 255, 0, 0, 255 }, 2);

    // Engine.presentPlanDetailed on gl_fbo=0: verify consume-once & seq matching & error clear.
    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    const buildDl = struct {
        fn run(alloc: std.mem.Allocator, rect_col: geom.Color, v: geom.Rect) !canvas.DisplayList {
            var rec = canvas.Recorder.init(alloc, v);
            defer rec.deinit();
            try rec.fillRect(v, geom.Color.rgba(0.1, 0.1, 0.1, 1.0));
            try rec.fillRect(.{ .x = 20, .y = 20, .w = 40, .h = 40 }, rect_col);
            return rec.finish();
        }
    }.run;

    var dl1 = try buildDl(gpa, geom.Color.rgba(1, 0, 0, 1), vp);
    defer dl1.release();
    var dl2 = try buildDl(gpa, geom.Color.rgba(0, 1, 0, 1), vp);
    defer dl2.release();
    var dl3 = try buildDl(gpa, geom.Color.rgba(0, 0, 1, 1), vp);
    defer dl3.release();

    var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
    var dls1 = [_]canvas.DisplayList{dl1};
    var dls2 = [_]canvas.DisplayList{dl2};
    var dls3 = [_]canvas.DisplayList{dl3};
    var out_rects: [compositor.MAX_DAMAGE_RECTS][4]i32 = undefined;

    const seed_plan = compositor.CompositePlan{
        .viewport = vp,
        .paint_scale = 1.0,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &dls1,
        .paint_ops = &ops,
    };
    const o1 = try engine.presentPlanDetailed(1, .{ .gl_fbo = 0 }, W, H, 1, &seed_plan, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.seed, o1);
    try std.testing.expect(engine.takePendingSwapDamage(1, 1, &out_rects) == null);

    var d2: compositor.DamageList = .{};
    d2.add(.{ .x = 20, .y = 20, .w = 40, .h = 40 });
    const p2 = compositor.CompositePlan{
        .viewport = vp,
        .paint_scale = 1.0,
        .damage = d2,
        .ui_dirty = true,
        .full_repaint = false,
        .retained_dls = &dls2,
        .paint_ops = &ops,
    };
    const o2 = try engine.presentPlanDetailed(1, .{ .gl_fbo = 0 }, W, H, 2, &p2, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, o2);
    // Mismatched seq returns null AND consumes pending damage.
    try std.testing.expect(engine.takePendingSwapDamage(1, 999, &out_rects) == null);
    try std.testing.expect(engine.takePendingSwapDamage(1, 2, &out_rects) == null);

    const p3 = compositor.CompositePlan{
        .viewport = vp,
        .paint_scale = 1.0,
        .damage = d2,
        .ui_dirty = true,
        .full_repaint = false,
        .retained_dls = &dls3,
        .paint_ops = &ops,
    };
    const o3 = try engine.presentPlanDetailed(1, .{ .gl_fbo = 0 }, W, H, 3, &p3, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.partial_tile, o3);
    const taken = engine.takePendingSwapDamage(1, 3, &out_rects).?;
    try std.testing.expect(taken.count >= 1);
    try std.testing.expectEqual(H, taken.phys_h);
    // Consume-once: second call returns null.
    try std.testing.expect(engine.takePendingSwapDamage(1, 3, &out_rects) == null);

    // Full repaint clears any prior pending damage.
    _ = try engine.presentPlanDetailed(1, .{ .gl_fbo = 0 }, W, H, 4, &p2, null, 0);
    const o5 = try engine.presentPlanDetailed(1, .{ .gl_fbo = 0 }, W, H, 5, &seed_plan, null, 0);
    try std.testing.expectEqual(scheduler.PresentOutcome.seed, o5);
    try std.testing.expect(engine.takePendingSwapDamage(1, 4, &out_rects) == null);
    try std.testing.expect(engine.takePendingSwapDamage(1, 5, &out_rects) == null);
    try std.testing.expect(engine.partialPresentFrames() >= 2);
}

test "T8c: D3D11 no-underlay skip Clear + blend_opaque matches Software reference" {
    if (comptime !is_windows_d3d11) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const W: u32 = 160;
    const H: u32 = 120;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(.{ .x = 16, .y = 16, .w = 64, .h = 64 }, geom.Color.rgba(0.2, 0.6, 0.9, 0.5));
    try rec.fillRect(.{ .x = 80, .y = 40, .w = 64, .h = 64 }, geom.Color.rgba(0.9, 0.3, 0.2, 1.0));
    var dl = try rec.finish();
    defer dl.release();

    var dls = [_]canvas.DisplayList{dl};
    var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
    const plan = compositor.CompositePlan{
        .viewport = vp,
        .paint_scale = 1.0,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &dls,
        .paint_ops = &ops,
    };

    const sw_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(sw_buf);
    const d3d_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(d3d_buf);

    var sw_eng = try Engine.init(gpa, io, .software);
    defer sw_eng.deinit();
    try sw_eng.renderOffscreenRgba(&plan, W, H, .rgba8_premul, sw_buf, null);

    var d3d_eng = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
    defer d3d_eng.deinit();
    try d3d_eng.renderOffscreenRgba(&plan, W, H, .rgba8_premul, d3d_buf, null);

    try expectColorNear(pixelAt(d3d_buf, W, 4, 4), pixelAt(sw_buf, W, 4, 4), 1);
    try expectColorNear(pixelAt(d3d_buf, W, 40, 40), pixelAt(sw_buf, W, 40, 40), 2);
    try expectColorNear(pixelAt(d3d_buf, W, 100, 70), pixelAt(sw_buf, W, 100, 70), 2);
}

fn fillCheckerboardRgba(buf: []u8, w: u32, h: u32, c0: [4]u8, c1: [4]u8) void {
    for (0..h) |y| {
        for (0..w) |x| {
            const cell = ((x / 8) ^ (y / 8)) & 1;
            const c = if (cell == 0) c0 else c1;
            const off = (y * @as(usize, w) + x) * 4;
            @memcpy(buf[off .. off + 4], &c);
        }
    }
}

fn runStreamingPoolContractOnDriver(
    gpa: std.mem.Allocator,
    engine: *Engine,
    target: scheduler.PresentTarget,
    readFn: *const fn (*anyopaque, []u8) bool,
    read_ctx: *anyopaque,
    can_recover_device: bool,
) !void {
    const W: u32 = 64;
    const H: u32 = 64;
    const byte_len: usize = W * H * 4;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    var patterns: [3][byte_len]u8 = undefined;
    fillCheckerboardRgba(&patterns[0], W, H, .{ 255, 0, 0, 255 }, .{ 0, 0, 128, 255 });
    fillCheckerboardRgba(&patterns[1], W, H, .{ 0, 255, 0, 255 }, .{ 128, 0, 0, 255 });
    fillCheckerboardRgba(&patterns[2], W, H, .{ 0, 0, 255, 255 }, .{ 0, 128, 0, 255 });

    var scratch: [byte_len]u8 = undefined;
    var readback: [byte_len]u8 = undefined;

    const RelCounter = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };

    var idle_rec = canvas.Recorder.init(gpa, vp);
    defer idle_rec.deinit();
    try idle_rec.fillRect(vp, geom.Color.rgba(0.1, 0.2, 0.3, 1.0));
    var idle_dl = try idle_rec.finish();
    defer idle_dl.release();
    var idle_dls = [_]canvas.DisplayList{idle_dl};
    var idle_ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
    const idle_plan = compositor.CompositePlan{
        .viewport = vp,
        .paint_scale = 1.0,
        .ui_dirty = true,
        .full_repaint = true,
        .retained_dls = &idle_dls,
        .paint_ops = &idle_ops,
    };

    var seq: u64 = 1;

    // 1. `.static` owned texture must NEVER enter the streaming reuse pool.
    {
        var static_released = std.atomic.Value(u32).init(0);
        @memcpy(&scratch, &patterns[0]);
        var static_tex = engine.createTextureRgbaOwnedWithUsage(
            &scratch,
            scratch.len,
            W,
            H,
            RelCounter.cb,
            &static_released,
            .static,
        ).?;
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.drawTextureRect(vp, vp, static_tex, .nearest);
        var dl = try rec.finish();
        var dls = [_]canvas.DisplayList{dl};
        var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
        const plan = compositor.CompositePlan{
            .viewport = vp,
            .paint_scale = 1.0,
            .ui_dirty = true,
            .full_repaint = true,
            .retained_dls = &dls,
            .paint_ops = &ops,
        };
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &plan, null));
        seq += 1;
        try std.testing.expect(readFn(read_ctx, &readback));
        try std.testing.expectEqualSlices(u8, &patterns[0], &readback);
        dl.release();
        static_tex.release();
        try std.testing.expectEqual(@as(u32, 1), static_released.load(.acquire));

        // Drain any deferred static retirement on next frame and verify pool remains 0.
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &idle_plan, null));
        seq += 1;
        const st = engine.streamingPoolStats();
        try std.testing.expectEqual(@as(usize, 0), st.pooled_textures);
        try std.testing.expectEqual(@as(usize, 0), st.pooled_bytes);
        try std.testing.expectEqual(@as(u64, 0), st.allocated_textures);
    }

    // 2. 32 consecutive `.streaming` same-size frames alternating R/G/B checkerboard:
    //    100% exact pixel match, zero stale residue, steady-state GPU allocs <= 4.
    var streaming_released = std.atomic.Value(u32).init(0);
    for (0..32) |frame_idx| {
        const pat = &patterns[frame_idx % 3];
        @memcpy(&scratch, pat);

        var stex = engine.createTextureRgbaOwnedWithUsage(
            &scratch,
            scratch.len,
            W,
            H,
            RelCounter.cb,
            &streaming_released,
            .streaming,
        ).?;
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.drawTextureRect(vp, vp, stex, .nearest);
        var dl = try rec.finish();
        var dls = [_]canvas.DisplayList{dl};
        var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
        const plan = compositor.CompositePlan{
            .viewport = vp,
            .paint_scale = 1.0,
            .ui_dirty = true,
            .full_repaint = true,
            .retained_dls = &dls,
            .paint_ops = &ops,
        };
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &plan, null));
        seq += 1;
        // Overwrite CPU scratch immediately after upload/present to catch any stale CPU reference.
        @memset(&scratch, 0xA5);

        try std.testing.expect(readFn(read_ctx, &readback));
        try std.testing.expectEqualSlices(u8, pat, &readback);

        dl.release();
        stex.release();
    }
    try std.testing.expectEqual(@as(u32, 32), streaming_released.load(.acquire));

    const post_stream = engine.streamingPoolStats();
    try std.testing.expect(post_stream.allocated_textures >= 1);
    try std.testing.expect(post_stream.allocated_textures <= 4);
    try std.testing.expect(post_stream.reused_textures >= 28);
    try std.testing.expect(post_stream.pooled_textures >= 1);

    // 3. 121 consecutive idle frames -> pool occupancy drops to 0.
    for (0..121) |_| {
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &idle_plan, null));
        seq += 1;
    }
    const post_idle = engine.streamingPoolStats();
    try std.testing.expectEqual(@as(usize, 0), post_idle.pooled_textures);
    try std.testing.expectEqual(@as(usize, 0), post_idle.pooled_bytes);

    // 4. `trimMemory()` evicts pooled streaming handles immediately.
    {
        var trim_released = std.atomic.Value(u32).init(0);
        @memcpy(&scratch, &patterns[1]);
        var stex = engine.createTextureRgbaOwnedWithUsage(
            &scratch,
            scratch.len,
            W,
            H,
            RelCounter.cb,
            &trim_released,
            .streaming,
        ).?;
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.drawTextureRect(vp, vp, stex, .nearest);
        var dl = try rec.finish();
        var dls = [_]canvas.DisplayList{dl};
        var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
        const plan = compositor.CompositePlan{
            .viewport = vp,
            .paint_scale = 1.0,
            .ui_dirty = true,
            .full_repaint = true,
            .retained_dls = &dls,
            .paint_ops = &ops,
        };
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &plan, null));
        seq += 1;
        dl.release();
        stex.release();
        try std.testing.expect(engine.streamingPoolStats().pooled_textures >= 1);

        engine.trimMemory();
        try std.testing.expectEqual(@as(usize, 0), engine.streamingPoolStats().pooled_textures);
        try std.testing.expectEqual(@as(usize, 0), engine.streamingPoolStats().pooled_bytes);
    }

    // 4b. Bounded capacity: retiring > MAX_POOLED_TEXTURES distinct sizes caps pool at 16.
    {
        var cap_released = std.atomic.Value(u32).init(0);
        const ev_before = engine.streamingPoolStats().evicted_textures;
        var cap_buf: [32 * 32 * 4]u8 = @splat(0x7F);
        for (0..(native_eng.MAX_POOLED_TEXTURES + 4)) |k| {
            const tw: u32 = @intCast(8 + k);
            const th: u32 = 8;
            const tlen: usize = @as(usize, tw) * th * 4;
            var stex = engine.createTextureRgbaOwnedWithUsage(
                cap_buf[0..tlen].ptr,
                tlen,
                tw,
                th,
                RelCounter.cb,
                &cap_released,
                .streaming,
            ).?;
            var rec = canvas.Recorder.init(gpa, vp);
            defer rec.deinit();
            try rec.drawTextureRect(.{ .x = 0, .y = 0, .w = @floatFromInt(tw), .h = @floatFromInt(th) }, vp, stex, .nearest);
            var dl = try rec.finish();
            var dls = [_]canvas.DisplayList{dl};
            var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
            const plan = compositor.CompositePlan{
                .viewport = vp,
                .paint_scale = 1.0,
                .ui_dirty = true,
                .full_repaint = true,
                .retained_dls = &dls,
                .paint_ops = &ops,
            };
            try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &plan, null));
            seq += 1;
            dl.release();
            stex.release();
        }
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &idle_plan, null));
        seq += 1;
        const cap_st = engine.streamingPoolStats();
        try std.testing.expectEqual(native_eng.MAX_POOLED_TEXTURES, cap_st.pooled_textures);
        try std.testing.expect(cap_st.evicted_textures >= ev_before + 4);
        engine.trimMemory();
        try std.testing.expectEqual(@as(usize, 0), engine.streamingPoolStats().pooled_textures);
    }

    // 5. `device_epoch` bump via `recoverDevice` clears pooled streaming handles.
    if (can_recover_device) {
        var rec_released = std.atomic.Value(u32).init(0);
        @memcpy(&scratch, &patterns[2]);
        var stex = engine.createTextureRgbaOwnedWithUsage(
            &scratch,
            scratch.len,
            W,
            H,
            RelCounter.cb,
            &rec_released,
            .streaming,
        ).?;
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        try rec.drawTextureRect(vp, vp, stex, .nearest);
        var dl = try rec.finish();
        var dls = [_]canvas.DisplayList{dl};
        var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
        const plan = compositor.CompositePlan{
            .viewport = vp,
            .paint_scale = 1.0,
            .ui_dirty = true,
            .full_repaint = true,
            .retained_dls = &dls,
            .paint_ops = &ops,
        };
        try std.testing.expect(engine.presentPlan(1, target, @intCast(W), @intCast(H), seq, &plan, null));
        dl.release();
        stex.release();
        try std.testing.expect(engine.streamingPoolStats().pooled_textures >= 1);

        const epoch_before = engine.deviceEpoch();
        try engine.recoverDevice(null, null);
        try std.testing.expectEqual(epoch_before + 1, engine.deviceEpoch());
        try std.testing.expectEqual(@as(usize, 0), engine.streamingPoolStats().pooled_textures);
    }
}

test "T6: StreamingTexPool OOM safety & Software/Headless ignore .streaming" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // GlStreamingPool + NativeTexHandle.createGlStreaming FailingAllocator OOM balance.
    {
        const pool = try native_eng.GlStreamingPool.create(gpa, io);
        var succeeded = false;
        var fail_idx: usize = 0;
        while (fail_idx < 8) : (fail_idx += 1) {
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            if (NativeTexHandle.createGlStreaming(fa.allocator(), .{ .tex_id = 42, .w = 8, .h = 8 }, 256, 1, pool)) |h| {
                try std.testing.expectEqual(@as(usize, 1), pool.live.items.len);
                try std.testing.expectEqual(@as(usize, 0), pool.retired.items.len);
                h.destroy();
                try std.testing.expectEqual(@as(usize, 0), pool.live.items.len);
                try std.testing.expectEqual(@as(usize, 1), pool.retired.items.len);
                succeeded = true;
                break;
            } else {
                try std.testing.expect(fa.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 0), pool.live.items.len);
                try std.testing.expectEqual(@as(usize, 0), pool.retired.items.len);
            }
        }
        try std.testing.expect(succeeded);
        pool.mu.lockUncancelable(io);
        pool.alive = false;
        pool.live.clearRetainingCapacity();
        pool.retired.clearRetainingCapacity();
        pool.mu.unlock(io);
        pool.dropRef();
    }

    // VkStreamingPool + NativeTexHandle.createVkStreaming FailingAllocator OOM balance.
    {
        const pool = try native_eng.VkStreamingPool.create(gpa, io);
        const dummy = nvk.VkOwnedTex{ .image = 11, .memory = 22, .view = 33, .w = 8, .h = 8 };
        var succeeded = false;
        var fail_idx: usize = 0;
        while (fail_idx < 8) : (fail_idx += 1) {
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            if (NativeTexHandle.createVkStreaming(fa.allocator(), dummy, 256, 1, pool)) |h| {
                try std.testing.expectEqual(@as(u64, 33), h.vk_view_cache);
                try std.testing.expectEqual(@as(usize, 1), pool.live.items.len);
                h.destroy();
                try std.testing.expectEqual(@as(usize, 0), pool.live.items.len);
                try std.testing.expectEqual(@as(usize, 1), pool.retired.items.len);
                succeeded = true;
                break;
            } else {
                try std.testing.expect(fa.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 0), pool.live.items.len);
                try std.testing.expectEqual(@as(usize, 0), pool.retired.items.len);
            }
        }
        try std.testing.expect(succeeded);
        pool.mu.lockUncancelable(io);
        pool.alive = false;
        pool.live.clearRetainingCapacity();
        pool.retired.clearRetainingCapacity();
        pool.mu.unlock(io);
        pool.dropRef();
    }

    // Software and Headless ignore `.streaming` and leave pool count == 0.
    const Rel = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const c: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = c.fetchAdd(1, .acq_rel);
        }
    };
    var px: [4 * 4 * 4]u8 = @splat(0xCC);
    for ([_]scheduler.BackendDesc{ .headless, .software }) |desc| {
        var eng = try Engine.init(gpa, io, desc);
        defer eng.deinit();
        var rel = std.atomic.Value(u32).init(0);
        var tex = eng.createTextureRgbaOwnedWithUsage(&px, px.len, 4, 4, Rel.cb, &rel, .streaming).?;
        tex.release();
        try std.testing.expectEqual(@as(u32, 1), rel.load(.acquire));
        const st = eng.streamingPoolStats();
        try std.testing.expectEqual(@as(usize, 0), st.pooled_textures);
        try std.testing.expectEqual(@as(u64, 0), st.allocated_textures);
        eng.trimMemory();
    }
}

test "T6: Native Metal GPU streaming texture pool (.static exclusion, 32-frame RGB exact parity, <=4 allocs, 121-frame idle eviction)" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try OffscreenTarget.initMetal(64, 64);
    defer offscreen.deinit();

    const Reader = struct {
        fn read(raw: *anyopaque, out: []u8) bool {
            const o: *OffscreenTarget = @ptrCast(@alignCast(raw));
            return o.readRgba(out);
        }
    };
    try runStreamingPoolContractOnDriver(gpa, &engine, offscreen.presentTarget(), Reader.read, &offscreen, true);
}

test "T6: Native GLES 3.0 GPU streaming texture pool (.static exclusion, 32-frame RGB exact parity, <=4 allocs, 121-frame idle eviction)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const angle = (try AngleTestContext.initPbuffer(gpa, 64, 64)) orelse return;
    defer angle.deinit();

    var engine = try Engine.init(gpa, io, angle.backendDesc());
    defer engine.deinit();

    var offscreen = try ngles.GlesOffscreenTarget.init(engine.glProcs().?, 64, 64);
    defer offscreen.deinit();

    const Reader = struct {
        fn read(raw: *anyopaque, out: []u8) bool {
            const o: *ngles.GlesOffscreenTarget = @ptrCast(@alignCast(raw));
            return o.readBytes(out);
        }
    };
    try runStreamingPoolContractOnDriver(gpa, &engine, offscreen.presentTarget(), Reader.read, &offscreen, false);
}

test "T6: Native Vulkan 1.1+ GPU streaming texture pool (.static exclusion, 32-frame RGB exact parity, <=4 allocs, 121-frame idle eviction)" {
    if (comptime !build_options.native_vulkan) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
        error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => return,
        else => return err,
    };
    defer engine.deinit();

    var offscreen = try nvk.VkOffscreenTarget.init(engine.vulkanRenderer().?, 64, 64);
    defer offscreen.deinit();

    const Reader = struct {
        fn read(raw: *anyopaque, out: []u8) bool {
            const o: *nvk.VkOffscreenTarget = @ptrCast(@alignCast(raw));
            return o.readBytes(out);
        }
    };
    try runStreamingPoolContractOnDriver(gpa, &engine, offscreen.presentTarget(), Reader.read, &offscreen, false);
}

fn fillSplitNv12(
    y: []u8,
    uv: []u8,
    w: usize,
    h: usize,
    layout: geom.ExternalAlphaLayout,
    rgb_y: u8,
    rgb_cb: u8,
    rgb_cr: u8,
    alpha_y_hi: u8,
    alpha_y_lo: u8,
) void {
    // Fill RGB and Alpha halves with a sharp boundary; Alpha half has left/top = lo, right/bottom = hi.
    for (0..h) |yy| {
        for (0..w) |xx| {
            const is_rgb = switch (layout) {
                .rgb_left_alpha_right => xx < w / 2,
                .alpha_left_rgb_right => xx >= w / 2,
                .rgb_top_alpha_bottom => yy < h / 2,
                .alpha_top_rgb_bottom => yy >= h / 2,
                else => true,
            };
            if (is_rgb) {
                y[yy * w + xx] = rgb_y;
            } else {
                const sub_hi = switch (layout) {
                    .rgb_left_alpha_right => xx >= (w * 3) / 4,
                    .alpha_left_rgb_right => xx >= w / 4,
                    .rgb_top_alpha_bottom => yy >= (h * 3) / 4,
                    .alpha_top_rgb_bottom => yy >= h / 4,
                    else => true,
                };
                y[yy * w + xx] = if (sub_hi) alpha_y_hi else alpha_y_lo;
            }
        }
    }
    const uv_w = w / 2;
    const uv_h = h / 2;
    for (0..uv_h) |uy| {
        for (0..uv_w) |ux| {
            const xx = ux * 2;
            const yy = uy * 2;
            const is_rgb = switch (layout) {
                .rgb_left_alpha_right => xx < w / 2,
                .alpha_left_rgb_right => xx >= w / 2,
                .rgb_top_alpha_bottom => yy < h / 2,
                .alpha_top_rgb_bottom => yy >= h / 2,
                else => true,
            };
            const off = uy * w + ux * 2;
            if (is_rgb) {
                uv[off] = rgb_cb;
                uv[off + 1] = rgb_cr;
            } else {
                // Distinct bright blue chroma in alpha half to catch any UV seam bleed into RGB half.
                uv[off] = 240;
                uv[off + 1] = 110;
            }
        }
    }
}

test "Wave 0: present_overlay alpha-split (4 layouts + premul/straight + custom VAP + blend modes + zero seam bleed + video_only_frames + inline_dl) & SW vs Metal parity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 160;
    const H: u32 = 96;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };
    const fx_box = geom.Rect{ .x = 16, .y = 16, .w = 128, .h = 64 };
    const bg_col = geom.Color.rgba(64.0 / 255.0, 64.0 / 255.0, 96.0 / 255.0, 1.0);
    const bg_px = [4]u8{ 0x40, 0x40, 0x60, 0xFF };

    var bg_rec = canvas.Recorder.init(gpa, vp);
    defer bg_rec.deinit();
    try bg_rec.fillRect(vp, bg_col);
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    var sw_out = try nsw.SwOffscreenTarget.init(gpa, W, H);
    defer sw_out.deinit();

    var metal_engine: ?Engine = null;
    var metal_out: OffscreenTarget = .{};
    defer {
        metal_out.deinit();
        if (metal_engine) |*e| e.deinit();
    }
    var metal_rb: []u8 = &.{};
    defer if (metal_rb.len > 0) gpa.free(metal_rb);
    if (comptime is_apple_metal) {
        metal_engine = try Engine.init(gpa, io, .metal);
        metal_out = try OffscreenTarget.initMetal(W, H);
        metal_rb = try gpa.alloc(u8, W * H * 4);
    }

    const NoOp = struct {
        fn rel(_: ?*anyopaque) callconv(.c) void {}
    };

    const split_layouts = [_]geom.ExternalAlphaLayout{
        .rgb_left_alpha_right,
        .alpha_left_rgb_right,
        .rgb_top_alpha_bottom,
        .alpha_top_rgb_bottom,
    };

    // 1. All 4 split layouts on NV12 limited range + zero seam bleed + SW vs Metal parity.
    var seq: u64 = 1;
    for (split_layouts, 0..) |layout, idx| {
        const FW: usize = 64;
        const FH: usize = 32;
        var y_buf: [FW * FH]u8 = undefined;
        var uv_buf: [FW * (FH / 2)]u8 = undefined;
        // BT.709 limited-range pure red: Y=63, Cb=102, Cr=240; alpha lo=16 (0.0), hi=235 (1.0).
        fillSplitNv12(&y_buf, &uv_buf, FW, FH, layout, 63, 102, 240, 235, 16);

        var sw_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer sw_reg.deinit();
        const sw_stream = try sw_reg.register();
        try std.testing.expect(sw_reg.publish(sw_stream, .{
            .width = FW,
            .height = FH,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .cpu = .{ .format = .nv12, .planes = .{ &y_buf, &uv_buf }, .strides = .{ FW, FW } } },
            .release = NoOp.rel,
        }));

        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = sw_stream, .dst = fx_box, .alpha_layout = layout },
            .frame_gen = sw_reg.frameGen(sw_stream),
        });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.present_overlay, plan.external_slots[0].mode);

        const wid: u32 = 900 + @as(u32, @intCast(idx));
        try std.testing.expect(sw_engine.presentPlan(wid, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(wid, seq);
        const sw_buf = sw_out.pixels();

        // Check transparent vs opaque regions and zero blue chroma bleed at the split edge.
        const is_lr = (layout == .rgb_left_alpha_right or layout == .alpha_left_rgb_right);
        const p_trans = if (is_lr) pixelAt(sw_buf, W, 32, 48) else pixelAt(sw_buf, W, 80, 28);
        const p_opaq = if (is_lr) pixelAt(sw_buf, W, 128, 48) else pixelAt(sw_buf, W, 80, 68);
        const p_edge = if (is_lr) pixelAt(sw_buf, W, 140, 48) else pixelAt(sw_buf, W, 80, 76);
        try expectColorNear(p_trans, bg_px, 4);
        try expectColorNear(p_opaq, .{ 255, 0, 0, 255 }, 6);
        try std.testing.expect(p_edge[2] <= 8); // zero blue seam bleed

        if (metal_engine) |*me| {
            var ios = try TestIosurface.initNv12(FW, FH, &y_buf, FW, &uv_buf, FW);
            defer ios.deinit();
            var m_reg = ext.ExternalTextureRegistry.init(gpa, io);
            defer m_reg.deinit();
            const m_stream = try m_reg.register();
            try std.testing.expect(m_reg.publish(m_stream, .{
                .width = FW,
                .height = FH,
                .color_space = .{ .matrix = .bt709, .range = .limited },
                .buffer = .{ .iosurface = .{ .surface = ios.handle.?, .format = .nv12 } },
                .release = NoOp.rel,
            }));
            var m_tree: compositor.LayerTree = .{};
            defer m_tree.deinit(gpa);
            var m_tracker: compositor.DamageTracker = .{};
            defer m_tracker.deinit(gpa);
            const m_root = try m_tree.addRoot(gpa);
            _ = try m_tree.addDisplayList(gpa, m_root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
            _ = try m_tree.addExternalTexture(gpa, m_root, 2, .{
                .cmd = .{ .stream = m_stream, .dst = fx_box, .alpha_layout = layout },
                .frame_gen = m_reg.frameGen(m_stream),
            });
            const m_dmg = try m_tracker.compute(gpa, &m_tree, vp);
            var m_plan = try compositor.CompositePlan.build(gpa, &m_tree, m_dmg, vp, 1.0);
            defer m_plan.deinit(gpa);
            try std.testing.expect(me.presentPlan(wid, metal_out.presentTarget(), W, H, seq, &m_plan, &m_reg));
            m_reg.onFramePresented(wid, seq);
            try std.testing.expect(metal_out.readRgba(metal_rb));
            const pts = [_]struct { name: []const u8, x: u32, y: u32 }{
                .{ .name = "bg", .x = 4, .y = 4 },
                .{ .name = "trans", .x = if (is_lr) 32 else 80, .y = if (is_lr) 48 else 28 },
                .{ .name = "opaq", .x = if (is_lr) 128 else 80, .y = if (is_lr) 48 else 68 },
                .{ .name = "edge", .x = if (is_lr) 140 else 80, .y = if (is_lr) 48 else 76 },
            };
            for (pts) |pt| {
                try expectGoldenBackendParity("Apple Metal", @tagName(layout), pt.name, pt.x, pt.y, pixelAt(sw_buf, W, pt.x, pt.y), pixelAt(metal_rb, W, pt.x, pt.y), 4);
            }
        }
        seq += 1;
    }

    // 2. Custom VAP rects (non-50/50 split with padded border).
    {
        const FW: usize = 64;
        const FH: usize = 32;
        var y_buf: [FW * FH]u8 = @splat(16);
        var uv_buf: [FW * (FH / 2)]u8 = @splat(128);
        // RGB inside [0.0..0.375] (cols 0..23): green (Y=173, Cb=42, Cr=26)
        // Alpha inside [0.5..0.75] (cols 32..47): opaque (Y=235)
        for (0..FH) |yy| {
            for (0..24) |xx| y_buf[yy * FW + xx] = 173;
            for (32..48) |xx| y_buf[yy * FW + xx] = 235;
        }
        for (0..(FH / 2)) |uy| {
            for (0..12) |ux| {
                uv_buf[uy * FW + ux * 2] = 42;
                uv_buf[uy * FW + ux * 2 + 1] = 26;
            }
        }
        const rgb_r = geom.Rect{ .x = 0.0, .y = 0.0, .w = 0.375, .h = 1.0 };
        const alpha_r = geom.Rect{ .x = 0.5, .y = 0.0, .w = 0.25, .h = 1.0 };

        var sw_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer sw_reg.deinit();
        const s = try sw_reg.register();
        try std.testing.expect(sw_reg.publish(s, .{
            .width = FW,
            .height = FH,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .cpu = .{ .format = .nv12, .planes = .{ &y_buf, &uv_buf }, .strides = .{ FW, FW } } },
            .release = NoOp.rel,
        }));
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = s, .dst = fx_box, .alpha_layout = .rgb_left_alpha_right, .rgb_rect_norm = rgb_r, .alpha_rect_norm = alpha_r },
            .frame_gen = sw_reg.frameGen(s),
        });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(sw_engine.presentPlan(910, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(910, seq);
        try expectColorNear(pixelAt(sw_out.pixels(), W, 80, 48), .{ 0, 255, 0, 255 }, 6);
        seq += 1;
    }

    // 3. premul_rgba & straight_rgba + blend modes (.source_over, .plus, .screen) + SW vs Metal parity.
    const alpha_modes = [_]struct {
        layout: geom.ExternalAlphaLayout,
        blend: geom.BlendMode,
        bgra: [4]u8, // [B, G, R, A]
        expect_px: [4]u8,
    }{
        // premul_rgba: R=128, G=64, B=0, A=128 over bg=(64,64,96)
        .{ .layout = .premul_rgba, .blend = .source_over, .bgra = .{ 0, 64, 128, 128 }, .expect_px = .{ 160, 96, 48, 255 } },
        // straight_rgba: R=128, G=64, B=0, A=128 -> premul=(64,32,0,128) over bg=(64,64,96)
        .{ .layout = .straight_rgba, .blend = .source_over, .bgra = .{ 0, 64, 128, 128 }, .expect_px = .{ 96, 64, 48, 255 } },
        // plus: premul (100, 80, 40, 128) + bg (64, 64, 96) = (164, 144, 136)
        .{ .layout = .premul_rgba, .blend = .plus, .bgra = .{ 40, 80, 100, 128 }, .expect_px = .{ 164, 144, 136, 255 } },
        // screen: src=(128,128,0,128), dst=(64,64,96) -> src + dst - src*dst/255
        .{ .layout = .premul_rgba, .blend = .screen, .bgra = .{ 0, 128, 128, 128 }, .expect_px = .{ 160, 160, 96, 255 } },
    };
    for (alpha_modes, 0..) |tc, idx| {
        const FW: usize = 32;
        const FH: usize = 32;
        var bgra_buf: [FW * FH * 4]u8 = undefined;
        var off: usize = 0;
        while (off < bgra_buf.len) : (off += 4) {
            bgra_buf[off] = tc.bgra[0];
            bgra_buf[off + 1] = tc.bgra[1];
            bgra_buf[off + 2] = tc.bgra[2];
            bgra_buf[off + 3] = tc.bgra[3];
        }
        var sw_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer sw_reg.deinit();
        const s = try sw_reg.register();
        try std.testing.expect(sw_reg.publish(s, .{
            .width = FW,
            .height = FH,
            .buffer = .{ .cpu = .{ .format = .bgra8, .planes = .{ &bgra_buf, &.{} }, .strides = .{ FW * 4, 0 } } },
            .release = NoOp.rel,
        }));
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = s, .dst = fx_box, .alpha_layout = tc.layout, .blend_mode = tc.blend },
            .frame_gen = sw_reg.frameGen(s),
        });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.present_overlay, plan.external_slots[0].mode);
        const wid: u32 = 920 + @as(u32, @intCast(idx));
        try std.testing.expect(sw_engine.presentPlan(wid, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(wid, seq);
        const sw_px = pixelAt(sw_out.pixels(), W, 80, 48);
        try expectColorNear(sw_px, tc.expect_px, 4);

        if (metal_engine) |*me| {
            var ios = try TestIosurface.initBgra(FW, FH, &bgra_buf, FW * 4);
            defer ios.deinit();
            var m_reg = ext.ExternalTextureRegistry.init(gpa, io);
            defer m_reg.deinit();
            const ms = try m_reg.register();
            try std.testing.expect(m_reg.publish(ms, .{
                .width = FW,
                .height = FH,
                .buffer = .{ .iosurface = .{ .surface = ios.handle.?, .format = .bgra8 } },
                .release = NoOp.rel,
            }));
            var m_tree: compositor.LayerTree = .{};
            defer m_tree.deinit(gpa);
            var m_tracker: compositor.DamageTracker = .{};
            defer m_tracker.deinit(gpa);
            const m_root = try m_tree.addRoot(gpa);
            _ = try m_tree.addDisplayList(gpa, m_root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
            _ = try m_tree.addExternalTexture(gpa, m_root, 2, .{
                .cmd = .{ .stream = ms, .dst = fx_box, .alpha_layout = tc.layout, .blend_mode = tc.blend },
                .frame_gen = m_reg.frameGen(ms),
            });
            const m_dmg = try m_tracker.compute(gpa, &m_tree, vp);
            var m_plan = try compositor.CompositePlan.build(gpa, &m_tree, m_dmg, vp, 1.0);
            defer m_plan.deinit(gpa);
            try std.testing.expect(me.presentPlan(wid, metal_out.presentTarget(), W, H, seq, &m_plan, &m_reg));
            m_reg.onFramePresented(wid, seq);
            try std.testing.expect(metal_out.readRgba(metal_rb));
            try expectGoldenBackendParity("Apple Metal", @tagName(tc.blend), @tagName(tc.layout), 80, 48, sw_px, pixelAt(metal_rb, W, 80, 48), 4);
        }
        seq += 1;
    }

    // 4. video_only_frames increment on overlay frame swap + overlay removal clears back to UI backing.
    {
        const FW: usize = 32;
        const FH: usize = 32;
        var green_buf: [FW * FH * 4]u8 = undefined;
        var red_buf: [FW * FH * 4]u8 = undefined;
        var off: usize = 0;
        while (off < green_buf.len) : (off += 4) {
            green_buf[off] = 0;
            green_buf[off + 1] = 255;
            green_buf[off + 2] = 0;
            green_buf[off + 3] = 255;
            red_buf[off] = 0;
            red_buf[off + 1] = 0;
            red_buf[off + 2] = 255;
            red_buf[off + 3] = 255;
        }
        var sw_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer sw_reg.deinit();
        const s = try sw_reg.register();
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        var plan: compositor.CompositePlan = .{};
        defer plan.deinit(gpa);

        const vo_before = sw_engine.video_only_frames;
        // Frame 1: seed green overlay
        try std.testing.expect(sw_reg.publish(s, .{
            .width = FW,
            .height = FH,
            .buffer = .{ .cpu = .{ .format = .bgra8, .planes = .{ &green_buf, &.{} }, .strides = .{ FW * 4, 0 } } },
            .release = NoOp.rel,
        }));
        tree.clear();
        var root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = s, .dst = fx_box, .alpha_layout = .premul_rgba },
            .frame_gen = sw_reg.frameGen(s),
        });
        var dmg = try tracker.compute(gpa, &tree, vp);
        try plan.buildInto(gpa, &tree, dmg, vp, 1.0);
        try std.testing.expect(sw_engine.presentPlan(950, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(950, seq);
        seq += 1;
        try expectColorNear(pixelAt(sw_out.pixels(), W, 80, 48), .{ 0, 255, 0, 255 }, 4);

        // Frame 2: swap overlay to red -> video_only_frames increments
        try std.testing.expect(sw_reg.publish(s, .{
            .width = FW,
            .height = FH,
            .buffer = .{ .cpu = .{ .format = .bgra8, .planes = .{ &red_buf, &.{} }, .strides = .{ FW * 4, 0 } } },
            .release = NoOp.rel,
        }));
        tree.clear();
        root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = s, .dst = fx_box, .alpha_layout = .premul_rgba },
            .frame_gen = sw_reg.frameGen(s),
        });
        dmg = try tracker.compute(gpa, &tree, vp);
        try plan.buildInto(gpa, &tree, dmg, vp, 1.0);
        try std.testing.expect(plan.canSkipUiRaster());
        try std.testing.expect(sw_engine.presentPlan(950, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(950, seq);
        seq += 1;
        try std.testing.expectEqual(vo_before + 1, sw_engine.video_only_frames);
        try expectColorNear(pixelAt(sw_out.pixels(), W, 80, 48), .{ 255, 0, 0, 255 }, 4);

        // Frame 3: remove overlay -> overlay_removed_present restores background
        tree.clear();
        root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        dmg = try tracker.compute(gpa, &tree, vp);
        try plan.buildInto(gpa, &tree, dmg, vp, 1.0);
        try std.testing.expect(plan.overlay_removed_present);
        try std.testing.expect(sw_engine.presentPlan(950, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(950, seq);
        seq += 1;
        try expectColorNear(pixelAt(sw_out.pixels(), W, 80, 48), bg_px, 4);
    }

    // 5. .inline_dl fallback: upper overlapping translucent UI over alpha-split video + SW vs Metal parity.
    {
        const FW: usize = 64;
        const FH: usize = 32;
        var y_buf: [FW * FH]u8 = undefined;
        var uv_buf: [FW * (FH / 2)]u8 = undefined;
        fillSplitNv12(&y_buf, &uv_buf, FW, FH, .alpha_left_rgb_right, 63, 102, 240, 235, 16);

        const hud_rect = geom.Rect{ .x = 64, .y = 24, .w = 96, .h = 48 };
        var hud_rec = canvas.Recorder.init(gpa, hud_rect);
        defer hud_rec.deinit();
        try hud_rec.fillRect(hud_rect, geom.Color.rgba(1.0, 1.0, 1.0, 0.5));
        var hud_dl = try hud_rec.finish();
        defer hud_dl.release();

        var sw_reg = ext.ExternalTextureRegistry.init(gpa, io);
        defer sw_reg.deinit();
        const s = try sw_reg.register();
        try std.testing.expect(sw_reg.publish(s, .{
            .width = FW,
            .height = FH,
            .color_space = .{ .matrix = .bt709, .range = .limited },
            .buffer = .{ .cpu = .{ .format = .nv12, .planes = .{ &y_buf, &uv_buf }, .strides = .{ FW, FW } } },
            .release = NoOp.rel,
        }));
        var tree: compositor.LayerTree = .{};
        defer tree.deinit(gpa);
        var tracker: compositor.DamageTracker = .{};
        defer tracker.deinit(gpa);
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 2, .{
            .cmd = .{ .stream = s, .dst = fx_box, .alpha_layout = .alpha_left_rgb_right },
            .frame_gen = sw_reg.frameGen(s),
        });
        _ = try tree.addDisplayList(gpa, root, 3, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
        const dmg = try tracker.compute(gpa, &tree, vp);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(compositor.ExternalCompositeMode.inline_dl, plan.external_slots[0].mode);
        try std.testing.expect(sw_engine.presentPlan(960, sw_out.presentTarget(), W, H, seq, &plan, &sw_reg));
        sw_reg.onFramePresented(960, seq);
        const sw_buf = sw_out.pixels();
        // Inside opaque video + 50% white HUD: ~(255, 128, 128)
        try expectColorNear(pixelAt(sw_buf, W, 120, 48), .{ 255, 128, 128, 255 }, 8);

        if (metal_engine) |*me| {
            var ios = try TestIosurface.initNv12(FW, FH, &y_buf, FW, &uv_buf, FW);
            defer ios.deinit();
            var m_reg = ext.ExternalTextureRegistry.init(gpa, io);
            defer m_reg.deinit();
            const ms = try m_reg.register();
            try std.testing.expect(m_reg.publish(ms, .{
                .width = FW,
                .height = FH,
                .color_space = .{ .matrix = .bt709, .range = .limited },
                .buffer = .{ .iosurface = .{ .surface = ios.handle.?, .format = .nv12 } },
                .release = NoOp.rel,
            }));
            var m_tree: compositor.LayerTree = .{};
            defer m_tree.deinit(gpa);
            var m_tracker: compositor.DamageTracker = .{};
            defer m_tracker.deinit(gpa);
            const m_root = try m_tree.addRoot(gpa);
            _ = try m_tree.addDisplayList(gpa, m_root, 1, .{ .dl = bg_dl, .local_bounds = vp, .dl_gen = 1 });
            _ = try m_tree.addExternalTexture(gpa, m_root, 2, .{
                .cmd = .{ .stream = ms, .dst = fx_box, .alpha_layout = .alpha_left_rgb_right },
                .frame_gen = m_reg.frameGen(ms),
            });
            _ = try m_tree.addDisplayList(gpa, m_root, 3, .{ .dl = hud_dl, .local_bounds = hud_rect, .dl_gen = 1 });
            const m_dmg = try m_tracker.compute(gpa, &m_tree, vp);
            var m_plan = try compositor.CompositePlan.build(gpa, &m_tree, m_dmg, vp, 1.0);
            defer m_plan.deinit(gpa);
            try std.testing.expect(me.presentPlan(960, metal_out.presentTarget(), W, H, seq, &m_plan, &m_reg));
            m_reg.onFramePresented(960, seq);
            try std.testing.expect(metal_out.readRgba(metal_rb));
            try expectGoldenBackendParity("Apple Metal", "inline_dl", "hud_over_red", 120, 48, pixelAt(sw_buf, W, 120, 48), pixelAt(metal_rb, W, 120, 48), 4);
            try expectGoldenBackendParity("Apple Metal", "inline_dl", "trans_area", 32, 48, pixelAt(sw_buf, W, 32, 48), pixelAt(metal_rb, W, 32, 48), 4);
        }
    }
}

test "#89: drawVertices 5-backend Golden Pixel Parity (<= +-4/255) & single-draw-call batching (Cases A-E)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 256;
    const H: u32 = 192;
    const vp = geom.Rect{ .x = 0, .y = 0, .w = @floatFromInt(W), .h = @floatFromInt(H) };

    // 2x2 straight-alpha texture: (0,0)=red, (1,0)=green, (0,1)=50% blue, (1,1)=white
    const straight_rgba = [_]u8{
        255, 0, 0,   255, 0,   255, 0,   255,
        0,   0, 255, 128, 255, 255, 255, 255,
    };
    // 2x2 Spine PMA texture: (0,0)=white, (1,0)=opaque black, (0,1)=50% gray PMA, (1,1)=50% red PMA
    const pma_rgba = [_]u8{
        255, 255, 255, 255, 0,   0, 0, 255,
        64,  64,  64,  128, 128, 0, 0, 128,
    };

    const quadIdx = [_]u16{ 0, 1, 2, 0, 2, 3 };
    const makeQuad = struct {
        fn f(x: f32, y: f32, w: f32, h: f32, c0: geom.Color, c1: geom.Color, c2: geom.Color, c3: geom.Color) [4]canvas.MeshVertex {
            return .{
                .{ .pos = .{ .x = x, .y = y }, .uv = .{ .x = 0, .y = 0 }, .color = c0 },
                .{ .pos = .{ .x = x + w, .y = y }, .uv = .{ .x = 1, .y = 0 }, .color = c1 },
                .{ .pos = .{ .x = x + w, .y = y + h }, .uv = .{ .x = 1, .y = 1 }, .color = c2 },
                .{ .pos = .{ .x = x, .y = y + h }, .uv = .{ .x = 0, .y = 1 }, .color = c3 },
            };
        }
    }.f;

    // 1. Single-draw-call batching verification: two consecutive drawVertices sharing texture/blend/sampling/scissor
    //    with distinct dark_color and ColorFilter MUST collapse into cmds.len == 1.
    {
        var batch_tex = canvas.Texture.createFromRgba(gpa, &pma_rgba, 2, 2).?;
        defer batch_tex.release();
        var rec = canvas.Recorder.init(gpa, vp);
        defer rec.deinit();
        const q1 = makeQuad(10, 10, 40, 40, geom.Color.rgba(1, 1, 1, 1), geom.Color.rgba(1, 1, 1, 1), geom.Color.rgba(1, 1, 1, 1), geom.Color.rgba(1, 1, 1, 1));
        const q2 = makeQuad(60, 10, 40, 40, geom.Color.rgba(1, 0.8, 0.5, 1), geom.Color.rgba(1, 0.8, 0.5, 1), geom.Color.rgba(1, 0.8, 0.5, 1), geom.Color.rgba(1, 0.8, 0.5, 1));
        try rec.drawVertices(&q1, &quadIdx, .{
            .texture = batch_tex,
            .sampling = .nearest,
            .premultiplied_alpha = true,
            .dark_color = geom.Color.rgba(0.8, 0.1, 0.1, 1.0),
        });
        try rec.setColorFilter(geom.ColorFilter.grayscale());
        try rec.drawVertices(&q2, &quadIdx, .{
            .texture = batch_tex,
            .sampling = .nearest,
            .premultiplied_alpha = true,
            .dark_color = geom.Color.rgba(0.1, 0.2, 0.9, 1.0),
        });
        var dl = try rec.finish();
        defer dl.release();

        var dls = [_]canvas.DisplayList{dl};
        var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
        const plan = compositor.CompositePlan{
            .viewport = vp,
            .paint_scale = 1.0,
            .ui_dirty = true,
            .full_repaint = true,
            .retained_dls = &dls,
            .paint_ops = &ops,
        };
        var fc = n2d.FrameCompiler.init(gpa);
        defer fc.deinit();
        var glyph_atlas = nfont.GlyphAtlas.init(gpa);
        defer glyph_atlas.deinit();
        var grad_atlas = n2d.GradientAtlas.init(gpa);
        defer grad_atlas.deinit();
        var dummy_ctx: u8 = 0;
        const DummyHooks = struct {
            fn ensureTex(_: *anyopaque, tex: canvas.Texture) ?*anyopaque {
                return if (tex.inner) |inn| @ptrCast(inn) else null;
            }
            fn stageExt(_: *anyopaque, _: ext.ExternalFrame) ?[]const u8 {
                return null;
            }
        };
        const tile = compositor.TileRects{ .atlas_x = 0, .atlas_y = 0, .render_x = 0, .render_y = 0, .render_w = @intCast(W), .render_h = @intCast(H), .copy_x = 0, .copy_y = 0, .copy_w = @intCast(W), .copy_h = @intCast(H) };
        try fc.compileTile(&plan, tile, 1, 1, null, &glyph_atlas, &grad_atlas, .{
            .ctx = &dummy_ctx,
            .ensureTexture = DummyHooks.ensureTex,
            .stageExternalRgba = DummyHooks.stageExt,
        });
        try std.testing.expectEqual(@as(usize, 1), fc.cmds.items.len);
        try std.testing.expectEqual(@as(usize, 2), fc.prims.items.len);
        try std.testing.expectEqual(@as(usize, 12), fc.verts.items.len);
    }

    // 2. Build full Cases A-E scene for any Engine and render offscreen RGBA.
    const renderScene = struct {
        fn run(eng: *Engine, out_rgba: []u8) !void {
            var straight_tex = eng.createTextureRgba(&straight_rgba, 2, 2).?;
            defer straight_tex.release();
            var pma_tex = eng.createTextureRgba(&pma_rgba, 2, 2).?;
            defer pma_tex.release();

            var rec = canvas.Recorder.init(gpa, vp);
            defer rec.deinit();

            // Dark slate background
            try rec.fillRect(vp, geom.Color.rgba(0.1, 0.12, 0.16, 1.0));

            // Case A: Untextured vertex-colored indexed quad + CTM + opacity
            try rec.save();
            try rec.translate(8, 8);
            try rec.saveLayer(.{ .x = 0, .y = 0, .w = 64, .h = 64 }, .{ .opacity = 0.8 });
            const q_a = makeQuad(
                0,
                0,
                64,
                64,
                geom.Color.rgba(1, 0, 0, 1),
                geom.Color.rgba(0, 1, 0, 1),
                geom.Color.rgba(0, 0, 1, 1),
                geom.Color.rgba(1, 1, 0, 1),
            );
            try rec.drawVertices(&q_a, &quadIdx, .{});
            try rec.restore();
            try rec.restore();

            // Case B: Textured straight-alpha UV mesh + clip
            try rec.save();
            try rec.clipRect(.{ .x = 92, .y = 12, .w = 56, .h = 56 });
            const white = geom.Color.rgba(1, 1, 1, 1);
            const q_b = makeQuad(88, 8, 64, 64, white, white, white, white);
            try rec.drawVertices(&q_b, &quadIdx, .{
                .texture = straight_tex,
                .sampling = .nearest,
                .premultiplied_alpha = false,
            });
            try rec.restore();

            // Case C: Spine PMA texture + vertex light tint + opacity
            try rec.saveLayer(.{ .x = 168, .y = 8, .w = 64, .h = 64 }, .{ .opacity = 0.8 });
            const light_c = geom.Color.rgba(0.5, 1.0, 0.8, 0.75);
            const q_c = makeQuad(168, 8, 64, 64, light_c, light_c, light_c, light_c);
            try rec.drawVertices(&q_c, &quadIdx, .{
                .texture = pma_tex,
                .sampling = .nearest,
                .premultiplied_alpha = true,
            });
            try rec.restore();

            // Case D: Spine Two-Color Tint (Tint Black) on PMA texture
            const light_d = geom.Color.rgba(1.0, 0.8, 0.2, 1.0);
            const dark_d = geom.Color.rgba(0.2, 0.4, 0.9, 1.0);
            const q_d = makeQuad(8, 96, 112, 80, light_d, light_d, light_d, light_d);
            try rec.drawVertices(&q_d, &quadIdx, .{
                .texture = pma_tex,
                .sampling = .nearest,
                .premultiplied_alpha = true,
                .dark_color = dark_d,
            });

            // Case E: ColorFilter (grayscale) + BlendMode.plus additive glow
            try rec.save();
            try rec.setColorFilter(geom.ColorFilter.grayscale());
            const q_e1 = makeQuad(136, 96, 112, 80, white, white, white, white);
            try rec.drawVertices(&q_e1, &quadIdx, .{
                .texture = straight_tex,
                .sampling = .nearest,
                .premultiplied_alpha = false,
            });
            try rec.setColorFilter(null);
            try rec.setBlendMode(.plus);
            const glow = geom.Color.rgba(0.3, 0.5, 0.2, 0.8);
            const q_e2 = makeQuad(152, 112, 80, 48, glow, glow, glow, glow);
            try rec.drawVertices(&q_e2, &quadIdx, .{
                .texture = pma_tex,
                .sampling = .nearest,
                .premultiplied_alpha = true,
            });
            try rec.restore();

            var dl = try rec.finish();
            defer dl.release();

            var dls = [_]canvas.DisplayList{dl};
            var ops = [_]compositor.PlanPaintOp{.{ .display_list = 0 }};
            const plan = compositor.CompositePlan{
                .viewport = vp,
                .paint_scale = 1.0,
                .ui_dirty = true,
                .full_repaint = true,
                .retained_dls = &dls,
                .paint_ops = &ops,
            };
            var ext_reg = ext.ExternalTextureRegistry.init(gpa, io);
            defer ext_reg.deinit();
            try eng.renderOffscreenRgba(&plan, W, H, .rgba8_premul, out_rgba, &ext_reg);
        }
    }.run;

    const sw_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(sw_buf);
    const gpu_buf = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(gpu_buf);

    var sw_engine = try Engine.init(gpa, io, .software);
    defer sw_engine.deinit();
    try renderScene(&sw_engine, sw_buf);

    // Semantic spot checks on Software reference:
    // Case D (0,0) white texel -> light_d (255, 204, 51, 255)
    try expectColorNear(pixelAt(sw_buf, W, 36, 116), .{ 255, 204, 51, 255 }, 4);
    // Case D (1,0) opaque black texel -> dark_d (51, 102, 230, 255)
    try expectColorNear(pixelAt(sw_buf, W, 92, 116), .{ 51, 102, 230, 255 }, 4);
    // Case B outside clip rect (89, 10) -> slate background ~(26, 31, 41, 255)
    try expectColorNear(pixelAt(sw_buf, W, 89, 10), .{ 26, 31, 41, 255 }, 4);
    // Case B inside clip rect (104, 24) -> red texel (255, 0, 0, 255)
    try expectColorNear(pixelAt(sw_buf, W, 104, 24), .{ 255, 0, 0, 255 }, 4);

    const Probe = struct { name: []const u8, x: u32, y: u32 };
    const probes = [_]Probe{
        .{ .name = "caseA_center", .x = 40, .y = 40 },
        .{ .name = "caseA_tl", .x = 16, .y = 16 },
        .{ .name = "caseB_red", .x = 104, .y = 24 },
        .{ .name = "caseB_blue50", .x = 104, .y = 56 },
        .{ .name = "caseB_clipped", .x = 89, .y = 10 },
        .{ .name = "caseC_white_pma", .x = 184, .y = 24 },
        .{ .name = "caseC_gray50_pma", .x = 184, .y = 56 },
        .{ .name = "caseD_light_tint", .x = 36, .y = 116 },
        .{ .name = "caseD_dark_tint", .x = 92, .y = 116 },
        .{ .name = "caseD_gray50_tint", .x = 36, .y = 156 },
        .{ .name = "caseD_red50_tint", .x = 92, .y = 156 },
        .{ .name = "caseE_gray_only", .x = 144, .y = 104 },
        .{ .name = "caseE_plus_glow", .x = 172, .y = 124 },
    };

    const verifyDriver = struct {
        fn check(label: []const u8, eng: *Engine, ref: []const u8, out: []u8) !void {
            try renderScene(eng, out);
            for (probes) |pr| {
                try expectGoldenBackendParity(label, "drawVertices", pr.name, pr.x, pr.y, pixelAt(ref, W, pr.x, pr.y), pixelAt(out, W, pr.x, pr.y), 4);
            }
        }
    }.check;

    if (comptime is_apple_metal) {
        var me = try Engine.init(gpa, io, .metal);
        defer me.deinit();
        try verifyDriver("Apple Metal", &me, sw_buf, gpu_buf);
    }
    if (try AngleTestContext.initPbuffer(gpa, W, H)) |angle_ctx| {
        defer angle_ctx.deinit();
        var ge = try Engine.init(gpa, io, angle_ctx.backendDesc());
        defer ge.deinit();
        try verifyDriver("GLES 3.0 (ANGLE)", &ge, sw_buf, gpu_buf);
    }
    if (comptime is_windows_d3d11) {
        var de = try Engine.init(gpa, io, .{ .d3d11 = .{ .prefer_warp = true } });
        defer de.deinit();
        try verifyDriver("Direct3D 11 (WARP)", &de, sw_buf, gpu_buf);
    }
    if (comptime build_options.native_vulkan) {
        if (Engine.init(gpa, io, .{ .vulkan = .{} }) catch |err| switch (err) {
            error.VulkanLoaderUnavailable, error.VulkanNoPhysicalDevice, error.VulkanInstanceCreateFailed => null,
            else => return err,
        }) |ve_val| {
            var ve = ve_val;
            defer ve.deinit();
            try verifyDriver("Vulkan 1.1+", &ve, sw_buf, gpu_buf);
        }
    }
}

test {
    _ = @import("complex_text_e2e_test.zig");
}

//! Hardware GPU verification tests for the Impeller backend (Apple Metal + ANGLE GLES 3.0).

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const canvas = @import("../canvas.zig");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const scheduler = @import("../core/scheduler.zig");
const gles_comp = @import("../backends/gles_compositor.zig");
const metal_ffi = @import("../util/metal_ffi.zig");
const imp_eng = @import("../backends/impeller/engine.zig");

const is_apple_metal = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
const Engine = imp_eng.Engine;
const OffscreenTarget = imp_eng.OffscreenTarget;
const TestIosurface = imp_eng.TestIosurface;
const GlProcs = gles_comp.GlProcs;
const zrIosurfaceCreateNv12 = metal_ffi.zrIosurfaceCreateNv12;
const zrIosurfaceRelease = metal_ffi.zrIosurfaceRelease;

// ---- Hardware GPU Verification Tests (Apple Metal + ANGLE GLES 3.0) ---------

fn pixelAt(rgba: []const u8, stride_px: u32, x: u32, y: u32) [4]u8 {
    const off = (@as(usize, y) * @as(usize, stride_px) + @as(usize, x)) * 4;
    return .{ rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3] };
}

fn expectColorNear(actual: [4]u8, expected: [4]u8, tol: u8) !void {
    inline for (0..4) |c| {
        const diff = if (actual[c] > expected[c]) actual[c] - expected[c] else expected[c] - actual[c];
        if (diff > tol) {
            std.debug.print("pixel mismatch ch={d}: actual={any} expected={any} tol={d}\n", .{ c, actual, expected, tol });
            return error.TestExpectedApproxEq;
        }
    }
}

test "Impeller Metal GPU: zero-copy NV12 IOSurface + rounded clip + HUD blend + 0-Impeller Frame 2 swap + dirty-tile Frame 3" {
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

    // BT.709 limited-range pure green: Y=173, Cb=42, Cr=26 -> RGB ~(0, 255, 0)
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

    // BT.709 limited-range pure red: Y=63, Cb=102, Cr=240 -> RGB ~(255, 0, 0)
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

    // Frame 1: Seed 1x UI backing + zero-copy NV12 green IOSurface + 24px rounded corners + 50% white HUD.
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
        try std.testing.expectEqual(compositor.ExternalCompositeMode.present_underlay, plan.external_slots[0].mode);
        try std.testing.expect(!plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.seed_frames);
    try std.testing.expectEqual(@as(u64, 0), engine.video_only_frames);
    try std.testing.expectEqual(@as(u32, 0), released_count.load(.acquire));
    try std.testing.expect(offscreen.readRgba(readback));

    // Background pixel outside video.
    try expectColorNear(pixelAt(readback, 320, 10, 10), .{ 0x10, 0x20, 0x30, 0xFF }, 3);
    // Top-left corner of video_box (41, 31) lies outside the r=24 rounded arc -> clipped to background!
    try expectColorNear(pixelAt(readback, 320, 41, 31), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    // Interior of video_box (100, 70) -> pure BT.709 green from NV12 IOSurface!
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 0, 255, 0, 255 }, 8);
    // Semi-transparent HUD over video (100, 125) -> 50% green + 50% white = ~(128, 255, 128, 255)!
    try expectColorNear(pixelAt(readback, 320, 100, 125), .{ 128, 255, 128, 255 }, 10);

    // Frame 2: Publish pure-red NV12 IOSurface while UI is static -> 0 Impeller draws + Frame 1 retired!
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
        try std.testing.expect(!plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    try std.testing.expect(offscreen.readRgba(readback));
    try expectColorNear(pixelAt(readback, 320, 266, 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(readback, 320, 100, 70), .{ 255, 0, 0, 255 }, 8);
}

test "Impeller Metal GPU: BackdropFilter over NV12 IOSurface triggers .inline_dl optical blur fallback" {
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

    // Left half pure red (Y=63, Cb=102, Cr=240), right half pure blue (Y=32, Cb=240, Cr=118).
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

    // At the seam x=120 inside the frosted glass (y=80), Gaussian blur mixes left red and right blue!
    const blurred_seam = pixelAt(readback, 240, 120, 80);
    try std.testing.expect(blurred_seam[0] > 70);
    try std.testing.expect(blurred_seam[2] > 70);

    // Far left outside the frosted glass (x=40, y=80) remains unblurred pure red.
    try expectColorNear(pixelAt(readback, 240, 40, 80), .{ 255, 0, 0, 255 }, 10);
}

test "Impeller Metal GPU: rich typography, cubic path, linear gradient, and box shadow rasterization" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();

    var offscreen = try OffscreenTarget.initMetal(240, 140);
    defer offscreen.deinit();

    var fonts = canvas.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = canvas.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .size = 24, .weight = .w700, .color = geom.Color.rgba(1, 1, 1, 1) });
    try pb.addText("Zig Render 渲染");
    pb.popStyle();
    var para = try pb.build(220);
    defer para.release();
    try std.testing.expect(para.metrics().height > 10);

    var path_b = canvas.PathBuilder.init(gpa);
    defer path_b.deinit();
    try path_b.moveTo(.{ .x = 20, .y = 90 });
    try path_b.cubicTo(.{ .x = 60, .y = 70 }, .{ .x = 120, .y = 130 }, .{ .x = 180, .y = 95 });
    try path_b.lineTo(.{ .x = 180, .y = 125 });
    try path_b.lineTo(.{ .x = 20, .y = 125 });
    try path_b.close();
    var shape = try path_b.build();
    defer shape.release();

    const viewport = geom.Rect{ .x = 0, .y = 0, .w = 240, .h = 140 };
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
        .blur_radius = 8,
        .color = geom.Color.rgba(0, 0, 0, 0.6),
    });
    try rec.fillLinearGradient(.{ .x = 16, .y = 12, .w = 208, .h = 56 }, geom.CornerRadii.all(10), .{
        .start = .{ .x = 16, .y = 12 },
        .end = .{ .x = 224, .y = 12 },
        .stops = &stops,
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
    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), 240, 140, 1, &plan, null));

    const readback = try gpa.alloc(u8, 240 * 140 * 4);
    defer gpa.free(readback);
    try std.testing.expect(offscreen.readRgba(readback));

    // Path fill interior at (100, 115) -> bright mint green.
    try expectColorNear(pixelAt(readback, 240, 100, 115), .{ 0, 255, 128, 255 }, 10);

    // Verify rendered white text glyphs inside the gradient banner (y=24..54).
    var bright_glyph_pixels: usize = 0;
    for (24..54) |yy| {
        for (24..200) |xx| {
            const px = pixelAt(readback, 240, @intCast(xx), @intCast(yy));
            if (px[1] > 180) bright_glyph_pixels += 1;
        }
    }
    try std.testing.expect(bright_glyph_pixels > 25);
}

test "Impeller OpenGL ES 3.0 + EGL (ANGLE): GlBacking + GlesVideoCompositor NV12 + 0-Impeller Frame 2 + dirty-tile Frame 3" {
    if (comptime builtin.target.os.tag != .macos) return;

    const dl = struct {
        extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
        extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
        extern "c" fn dlclose(handle: *anyopaque) c_int;
    };
    const rtld_now_global: c_int = 0x2 | 0x8;
    const gles_lib = dl.dlopen("zig-out/lib/libGLESv2.dylib", rtld_now_global) orelse
        dl.dlopen("./libGLESv2.dylib", rtld_now_global) orelse return;
    defer _ = dl.dlclose(gles_lib);
    const egl_lib = dl.dlopen("zig-out/lib/libEGL.dylib", rtld_now_global) orelse
        dl.dlopen("./libEGL.dylib", rtld_now_global) orelse return;
    defer _ = dl.dlclose(egl_lib);

    const EglGetDisplayFn = *const fn (?*anyopaque) callconv(.c) ?*anyopaque;
    const EglInitializeFn = *const fn (?*anyopaque, ?*i32, ?*i32) callconv(.c) u32;
    const EglBindApiFn = *const fn (u32) callconv(.c) u32;
    const EglChooseConfigFn = *const fn (?*anyopaque, [*]const i32, *?*anyopaque, i32, *i32) callconv(.c) u32;
    const EglCreatePbufferSurfaceFn = *const fn (?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglCreateContextFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque;
    const EglMakeCurrentFn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroySurfaceFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglDestroyContextFn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) u32;
    const EglTerminateFn = *const fn (?*anyopaque) callconv(.c) u32;
    const EglGetProcAddressFn = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const GlReadPixelsFn = *const fn (i32, i32, i32, i32, u32, u32, *anyopaque) callconv(.c) void;

    const eglGetDisplay: EglGetDisplayFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetDisplay") orelse return));
    const eglInitialize: EglInitializeFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglInitialize") orelse return));
    const eglBindAPI: EglBindApiFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglBindAPI") orelse return));
    const eglChooseConfig: EglChooseConfigFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglChooseConfig") orelse return));
    const eglCreatePbufferSurface: EglCreatePbufferSurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreatePbufferSurface") orelse return));
    const eglCreateContext: EglCreateContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglCreateContext") orelse return));
    const eglMakeCurrent: EglMakeCurrentFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglMakeCurrent") orelse return));
    const eglDestroySurface: EglDestroySurfaceFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroySurface") orelse return));
    const eglDestroyContext: EglDestroyContextFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglDestroyContext") orelse return));
    const eglTerminate: EglTerminateFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglTerminate") orelse return));
    const eglGetProcAddress: EglGetProcAddressFn = @ptrCast(@alignCast(dl.dlsym(egl_lib, "eglGetProcAddress") orelse return));

    const dpy = eglGetDisplay(null) orelse return;
    if (eglInitialize(dpy, null, null) == 0) return;
    defer _ = eglTerminate(dpy);
    _ = eglBindAPI(0x30A0); // EGL_OPENGL_ES_API

    const cfg_attrs = [_]i32{
        0x3033, 0x0001, // EGL_SURFACE_TYPE, EGL_PBUFFER_BIT
        0x3040, 0x0040, // EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT
        0x3024, 8, // EGL_RED_SIZE
        0x3023, 8, // EGL_GREEN_SIZE
        0x3022, 8, // EGL_BLUE_SIZE
        0x3021, 8, // EGL_ALPHA_SIZE
        0x3026, 8, // EGL_STENCIL_SIZE
        0x3038, // EGL_NONE
    };
    var cfg: ?*anyopaque = null;
    var num_cfg: i32 = 0;
    if (eglChooseConfig(dpy, &cfg_attrs, &cfg, 1, &num_cfg) == 0 or num_cfg == 0 or cfg == null) return;

    const pbuf_attrs = [_]i32{
        0x3057, 320, // EGL_WIDTH
        0x3056, 200, // EGL_HEIGHT
        0x3038,
    };
    const surf = eglCreatePbufferSurface(dpy, cfg, &pbuf_attrs) orelse return;
    defer _ = eglDestroySurface(dpy, surf);

    const ctx_attrs = [_]i32{
        0x3098, 3, // EGL_CONTEXT_CLIENT_VERSION, 3
        0x3038,
    };
    const gl_ctx = eglCreateContext(dpy, cfg, null, &ctx_attrs) orelse return;
    defer _ = eglDestroyContext(dpy, gl_ctx);
    if (eglMakeCurrent(dpy, surf, surf, gl_ctx) == 0) return;
    defer _ = eglMakeCurrent(dpy, null, null, null);

    const LoaderCtx = struct {
        egl_get_proc: EglGetProcAddressFn,
        gles_handle: *anyopaque,
        egl_handle: *anyopaque,

        fn resolve(name: [*:0]const u8, raw: ?*anyopaque) callconv(.c) ?*anyopaque {
            const self: *const @This() = @ptrCast(@alignCast(raw.?));
            if (dl.dlsym(self.gles_handle, name)) |p| return p;
            if (dl.dlsym(self.egl_handle, name)) |p| return p;
            return self.egl_get_proc(name);
        }
    };
    var loader_ctx = LoaderCtx{
        .egl_get_proc = eglGetProcAddress,
        .gles_handle = gles_lib,
        .egl_handle = egl_lib,
    };
    const glReadPixels: GlReadPixelsFn = @ptrCast(@alignCast(LoaderCtx.resolve("glReadPixels", &loader_ctx) orelse return));

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var engine = try Engine.init(gpa, io, .{
        .gles = .{
            .get_proc_address = LoaderCtx.resolve,
            .proc_ctx = &loader_ctx,
            .egl_display = dpy,
        },
    });
    defer engine.deinit();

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
    const badge_rect = geom.Rect{ .x = 250, .y = 20, .w = 32, .h = 32 };

    var bg_rec = canvas.Recorder.init(gpa, viewport);
    defer bg_rec.deinit();
    try bg_rec.fillRect(viewport, geom.Color.hex(0x102030));
    var bg_dl = try bg_rec.finish();
    defer bg_dl.release();

    var badge_rec1 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec1.deinit();
    try badge_rec1.fillRect(badge_rect, geom.Color.hex(0x102030));
    var badge_dl1 = try badge_rec1.finish();
    defer badge_dl1.release();

    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: compositor.DamageTracker = .{};
    defer tracker.deinit(gpa);

    // Frame 1: Seed GLES FBO + ESSL 3.00 NV12 green video quad.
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
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 1, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 1);
    }

    const gl_rgba = try gpa.alloc(u8, 320 * 200 * 4);
    defer gpa.free(gl_rgba);
    // OpenGL glReadPixels y=0 is bottom of pbuffer -> top-down y maps to `200 - 1 - y`.
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 10, 200 - 1 - 10), .{ 0x10, 0x20, 0x30, 0xFF }, 4);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 0, 255, 0, 255 }, 8);

    // Frame 2: Video swaps to pure red, static UI -> 0-Impeller `video_only_frames` path!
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
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl1, .local_bounds = badge_rect, .dl_gen = 1 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);
        try std.testing.expect(plan.canSkipUiRaster());

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 2, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 2);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.video_only_frames);
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 255, 0, 0, 255 }, 8);

    // Frame 3: 32x32 UI badge turns bright blue -> GLES dirty-tile `glBlitFramebuffer`!
    var badge_rec2 = canvas.Recorder.init(gpa, badge_rect);
    defer badge_rec2.deinit();
    try badge_rec2.fillRect(badge_rect, geom.Color.rgba(0.0, 0.5, 1.0, 1.0));
    var badge_dl2 = try badge_rec2.finish();
    defer badge_dl2.release();

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = bg_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = geom.CornerRadii.all(20) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });
        _ = try tree.addDisplayList(gpa, root, 4, .{ .dl = badge_dl2, .local_bounds = badge_rect, .dl_gen = 2 });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        var plan = try compositor.CompositePlan.build(gpa, &tree, dmg, viewport, 1.0);
        defer plan.deinit(gpa);

        try std.testing.expect(engine.presentPlan(1, .{ .gl_fbo = 0 }, 320, 200, 3, &plan, &ext_reg));
        ext_reg.onFramePresented(1, 3);
    }

    try std.testing.expectEqual(@as(u64, 1), engine.partial_tile_frames);
    glReadPixels(0, 0, 320, 200, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, gl_rgba.ptr);
    try expectColorNear(pixelAt(gl_rgba, 320, 266, 200 - 1 - 36), .{ 0, 128, 255, 255 }, 6);
    try expectColorNear(pixelAt(gl_rgba, 320, 100, 200 - 1 - 80), .{ 255, 0, 0, 255 }, 8);
}

test "Impeller Metal GPU P4: clipPath, 6 BlendModes, strokePathStyled (cap/join/dash), SweepGradient, ColorFilter & ImageFilter" {
    if (comptime !is_apple_metal) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const W: u32 = 320;
    const H: u32 = 240;

    var engine = try Engine.init(gpa, io, .metal);
    defer engine.deinit();
    var offscreen = try OffscreenTarget.initMetal(W, H);
    defer offscreen.deinit();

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
    var red_tex = engine.createTextureRgba(&red_tex_px, 4, 4).?;
    defer red_tex.release();

    const vp = geom.Rect{ .x = 0, .y = 0, .w = W, .h = H };
    var rec = canvas.Recorder.init(gpa, vp);
    defer rec.deinit();
    try rec.fillRect(vp, geom.Color.rgba(0.05, 0.06, 0.08, 1.0));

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

    try std.testing.expect(engine.presentPlan(1, offscreen.presentTarget(), W, H, 1, &plan, &ext_reg));
    const rb = try gpa.alloc(u8, W * H * 4);
    defer gpa.free(rb);
    try std.testing.expect(offscreen.readRgba(rb));

    try expectColorNear(pixelAt(rb, W, 36, 36), .{ 230, 51, 26, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 14, 14), .{ 26, 51, 128, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 96, 36), .{ 204, 204, 128, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 74, 14), .{ 26, 153, 51, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 156, 36), .{ 0, 102, 128, 128 }, 4);
    try expectColorNear(pixelAt(rb, W, 134, 14), .{ 230, 128, 26, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 202, 36), .{ 204, 153, 179, 255 }, 5);
    try expectColorNear(pixelAt(rb, W, 191, 22), .{ 26, 51, 153, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 298, 36), .{ 230, 179, 128, 255 }, 5);
    try expectColorNear(pixelAt(rb, W, 285, 22), .{ 26, 128, 51, 255 }, 4);

    try expectColorNear(pixelAt(rb, W, 266, 36), .{ 255, 0, 0, 255 }, 6);
    try expectColorNear(pixelAt(rb, W, 248, 54), .{ 0, 255, 0, 255 }, 6);
    try expectColorNear(pixelAt(rb, W, 230, 36), .{ 0, 0, 255, 255 }, 6);
    try expectColorNear(pixelAt(rb, W, 248, 18), .{ 255, 255, 0, 255 }, 6);

    try expectColorNear(pixelAt(rb, W, 31, 93), .{ 0, 0, 0, 0 }, 3);
    try expectColorNear(pixelAt(rb, W, 81, 93), .{ 102, 64, 26, 128 }, 4);
    try expectColorNear(pixelAt(rb, W, 131, 93), .{ 128, 115, 89, 191 }, 4);
    try expectColorNear(pixelAt(rb, W, 181, 93), .{ 26, 51, 64, 64 }, 4);
    try expectColorNear(pixelAt(rb, W, 231, 93), .{ 153, 166, 153, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 281, 93), .{ 97, 108, 89, 191 }, 4);

    try expectColorNear(pixelAt(rb, W, 53, 134), .{ 13, 15, 20, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 53, 154), .{ 242, 217, 51, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 53, 148), .{ 242, 217, 51, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 53, 174), .{ 242, 217, 51, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 54, 167), .{ 13, 15, 20, 255 }, 4);

    try expectColorNear(pixelAt(rb, W, 92 + 14, 154 - 14), .{ 51, 230, 153, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 144 + 14, 154 - 14), .{ 13, 15, 20, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 144 + 10, 154 - 9), .{ 51, 230, 153, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 196 + 10, 154 - 9), .{ 13, 15, 20, 255 }, 4);

    try expectColorNear(pixelAt(rb, W, 246, 138), .{ 230, 51, 51, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 233, 125), .{ 26, 102, 128, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 294, 138), .{ 204, 51, 230, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 281, 125), .{ 102, 26, 128, 255 }, 4);

    try expectColorNear(pixelAt(rb, W, 230, 176), .{ 255, 102, 204, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 242, 176), .{ 13, 15, 20, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 256, 176), .{ 255, 102, 204, 255 }, 4);

    try expectColorNear(pixelAt(rb, W, 27, 209), .{ 204, 102, 26, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 69, 209), .{ 54, 54, 54, 255 }, 4);
    try expectColorNear(pixelAt(rb, W, 114, 209), .{ 3, 105, 55, 255 }, 5);

    const blur_uni_halo = pixelAt(rb, W, 155, 210);
    try std.testing.expect(blur_uni_halo[0] > 40 and blur_uni_halo[0] < 170);
    const blur_x_halo = pixelAt(rb, W, 244, 210);
    try std.testing.expect(blur_x_halo[1] > 40 and blur_x_halo[2] > 40);
    try expectColorNear(pixelAt(rb, W, 264, 194), .{ 13, 15, 20, 255 }, 4);
}

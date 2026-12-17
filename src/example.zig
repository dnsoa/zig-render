//! Standalone smoke demo exercising `zig-render`'s retained compositor,
//! rich-text paragraph builder, zero-copy `NV12` external texture seam,
//! dirty-atlas planner, and async `RasterThread`.

const std = @import("std");
const zr = @import("zig_render");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var out_buf: [2048]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &stdout.interface;

    var fonts = zr.FontContext.init(gpa);
    defer fonts.deinit();

    var pb = zr.ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "Inter", .size = 16, .weight = .w600, .color = zr.Color.hex(0xF8FAFC) });
    try pb.addText("zig-render: 5-platform zero-copy compositor");
    pb.popStyle();
    var title_para = try pb.build(360);
    defer title_para.release();

    const viewport = zr.Rect{ .x = 0, .y = 0, .w = 1280, .h = 800 };
    const video_box = zr.Rect{ .x = 64, .y = 64, .w = 640, .h = 360 };

    var rec = zr.Recorder.init(gpa, viewport);
    defer rec.deinit();
    try rec.fillRect(viewport, zr.Color.hex(0x0B0F19));
    try rec.drawParagraph(title_para, .{ .x = 64, .y = 24 });
    var ui_dl = try rec.finish();
    defer ui_dl.release();

    var ext_reg = zr.ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();
    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    const y_plane: [16]u8 = @splat(16);
    const uv_plane: [8]u8 = @splat(128);

    var engine = try zr.Engine.init(gpa, io, .headless);
    defer engine.deinit();

    const Host = struct {
        engine: *zr.Engine,
        reg: *zr.ExternalTextureRegistry,
        fn present(raw: *anyopaque, pkt: *const zr.FramePacket) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.engine.presentPlanDetailed(
                pkt.window_id,
                pkt.target,
                pkt.phys_w,
                pkt.phys_h,
                pkt.frame_seq,
                &pkt.plan,
                self.reg,
                pkt.swap_interval,
            ) catch return false;
            return true;
        }
        fn onDone(raw: *anyopaque, tel: zr.PresentTelemetry) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (tel.ok) self.reg.onFramePresented(tel.window_id, tel.frame_seq);
        }
    };
    var host = Host{ .engine = &engine, .reg = &ext_reg };
    var raster = zr.RasterThread.init(gpa, io, .{
        .ctx = &host,
        .presentPlan = Host.present,
        .onFramePresented = Host.onDone,
    });
    defer raster.deinit();

    var tree: zr.LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: zr.DamageTracker = .{};
    defer tracker.deinit(gpa);

    var seq: u64 = 1;
    while (seq <= 3) : (seq += 1) {
        _ = ext_reg.publish(stream, .{
            .width = 4,
            .height = 4,
            .buffer = .{ .cpu = .{
                .planes = .{ &y_plane, &uv_plane },
                .strides = .{ 4, 4 },
                .format = .nv12,
            } },
        });

        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 1, .{ .dl = ui_dl, .local_bounds = viewport, .dl_gen = 1 });
        const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_box, .radii = zr.CornerRadii.all(14) });
        _ = try tree.addExternalTexture(gpa, clip, 3, .{
            .cmd = .{ .stream = stream, .dst = video_box },
            .frame_gen = ext_reg.frameGen(stream),
        });

        const dmg = try tracker.compute(gpa, &tree, viewport);
        const partial = zr.computePartialPlan(2560, 1600, 2.0, dmg.damage.slice(), 0);
        const plan = try zr.CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        try out.print("frame #{d}: damage_rects={d} skip_ui_raster={} partial_mode={t}\n", .{
            seq,
            dmg.damage.len,
            plan.canSkipUiRaster(),
            partial,
        });
        try raster.submit(.{
            .window_id = 1,
            .phys_w = 2560,
            .phys_h = 1600,
            .frame_seq = seq,
            .plan = plan,
        });
    }

    raster.drainAll();
    const st = raster.stats();
    try out.print("done: submitted={d} presented={d} ui_raster_skipped={d}\n", .{
        st.frames_submitted,
        st.frames_presented,
        st.ui_raster_skipped,
    });
    try out.flush();
}

//! zig-render — windowing-agnostic retained 2D vector, rich-typography, and
//! zero-copy external-texture GPU compositing engine for Zig 0.17+.
//!
//! Layered Acyclic Architecture:
//! - `core/`: `geom`, `color`, `ir`, `external_texture`, `compositor`, `scheduler`.
//! - `text/`: Cross-platform typography engine (CoreText / DirectWrite / TrueType + glyph atlas).
//! - `util/`: Shared `deferred_queue` and Apple `metal_ffi` helpers.
//! - `backends/`: `gles_compositor`, `native/` (tagged-union Engine + Metal/GLES/D3D11/Vulkan/SW),
//!   and `impeller/` (Flutter Impeller C API).
//! - `canvas`: Top-level builder facade wiring active backend hooks into `core/ir.zig`.

const std = @import("std");
const build_options = @import("build_options");

pub const geom = @import("core/geom.zig");
pub const color = @import("core/color.zig");
pub const ir = @import("core/ir.zig");
pub const canvas = @import("canvas.zig");
pub const external_texture = @import("core/external_texture.zig");
pub const compositor = @import("core/compositor.zig");
pub const scheduler = @import("core/scheduler.zig");
pub const deferred_queue = @import("util/deferred_queue.zig");
pub const gles_compositor = @import("backends/gles_compositor.zig");
pub const native_font = @import("text/font.zig");
pub const native_2d = @import("backends/native/native_2d.zig");
pub const native_gles = @import("backends/native/gles.zig");
pub const native_d3d11 = @import("backends/native/d3d11.zig");
pub const native_vulkan = @import("backends/native/vulkan.zig");
pub const native_sw = @import("backends/native/sw.zig");

pub const MetalOffscreenTarget = @import("util/metal_ffi.zig").OffscreenTarget;
pub const GlesOffscreenTarget = native_gles.GlesOffscreenTarget;
pub const D3d11OffscreenTarget = native_d3d11.D3d11OffscreenTarget;
pub const VkOffscreenTarget = native_vulkan.VkOffscreenTarget;
pub const SwOffscreenTarget = native_sw.SwOffscreenTarget;
pub const DxgiSwapchainOptions = native_d3d11.DxgiSwapchainOptions;
pub const DxgiWindowSwapchain = native_d3d11.DxgiWindowSwapchain;
pub const VkSwapchainOptions = native_vulkan.VkSwapchainOptions;
pub const VkWindowSwapchain = native_vulkan.VkWindowSwapchain;
pub const impeller_backend = if (build_options.backend == .impeller) @import("backends/impeller/engine.zig") else struct {};
pub const native_backend = if (build_options.backend == .native) @import("backends/native/engine.zig") else struct {};

pub const active_backend = build_options.backend;

pub const Point = geom.Point;
pub const Size = geom.Size;
pub const ISize = geom.ISize;
pub const Rect = geom.Rect;
pub const CornerRadii = geom.CornerRadii;
pub const RRect = geom.RRect;
pub const LayerTransform = geom.LayerTransform;
pub const Mat2D = geom.Mat2D;
pub const Color = geom.Color;
pub const GradientStop = geom.GradientStop;
pub const LinearGradient = geom.LinearGradient;
pub const RadialGradient = geom.RadialGradient;
pub const SweepGradient = geom.SweepGradient;
pub const FillRule = geom.FillRule;
pub const PaintBrush = geom.PaintBrush;
pub const RecordedGradient = canvas.RecordedGradient;
pub const StrokeCap = geom.StrokeCap;
pub const StrokeJoin = geom.StrokeJoin;
pub const StrokeStyle = geom.StrokeStyle;
pub const BlendMode = geom.BlendMode;
pub const ColorFilter = geom.ColorFilter;
pub const ImageFilter = geom.ImageFilter;
pub const LayerOptions = geom.LayerOptions;
pub const Sampling = geom.Sampling;
pub const ExternalAlphaLayout = geom.ExternalAlphaLayout;
pub const Rotation = geom.Rotation;
pub const ColorMatrix = geom.ColorMatrix;
pub const ColorRange = geom.ColorRange;
pub const ColorPrimaries = geom.ColorPrimaries;
pub const ColorTransfer = geom.ColorTransfer;
pub const ColorSpace = geom.ColorSpace;
pub const ColorPipeline = geom.ColorPipeline;
pub const BackdropFilter = geom.BackdropFilter;

pub const FontWeight = canvas.FontWeight;
pub const FontStyle = canvas.FontStyle;
pub const FontBufferReleaseFn = ir.FontBufferReleaseFn;
pub const MemoryFontOptions = ir.MemoryFontOptions;
pub const TextDirection = canvas.TextDirection;
pub const TextAlign = canvas.TextAlign;
pub const TextDecorationLines = canvas.TextDecorationLines;
pub const TextDecorationStyle = canvas.TextDecorationStyle;
pub const PaintSpan = canvas.PaintSpan;
pub const FontVariation = canvas.FontVariation;
pub const PlaceholderAlignment = canvas.PlaceholderAlignment;
pub const InlinePlaceholder = canvas.InlinePlaceholder;
pub const ParagraphStyle = canvas.ParagraphStyle;
pub const TextStyle = canvas.TextStyle;
pub const ParagraphMetrics = canvas.ParagraphMetrics;
pub const LineMetric = canvas.LineMetric;
pub const ClusterRecord = canvas.ClusterRecord;
pub const CaretAffinity = canvas.CaretAffinity;
pub const TextPosition = canvas.TextPosition;
pub const CaretMetrics = canvas.CaretMetrics;
pub const BoxHeightStyle = canvas.BoxHeightStyle;
pub const TextBox = canvas.TextBox;
pub const PlaceholderBox = canvas.PlaceholderBox;
pub const FontContext = canvas.FontContext;
pub const ParagraphBuilder = canvas.ParagraphBuilder;
pub const Paragraph = canvas.Paragraph;
pub const PathBuilder = canvas.PathBuilder;
pub const Path = canvas.Path;
pub const TextureUsage = canvas.TextureUsage;
pub const Texture = canvas.Texture;
pub const BoxShadow = canvas.BoxShadow;
pub const ExternalTextureCommand = canvas.ExternalTextureCommand;
pub const MeshVertex = canvas.MeshVertex;
pub const DrawVerticesOptions = canvas.DrawVerticesOptions;
pub const DisplayList = canvas.DisplayList;
pub const Recorder = canvas.Recorder;

pub const ExternalStreamId = external_texture.ExternalStreamId;
pub const BufferFormat = external_texture.BufferFormat;
pub const DmabufPlane = external_texture.DmabufPlane;
pub const CpuPlanes = external_texture.CpuPlanes;
pub const PlatformBuffer = external_texture.PlatformBuffer;
pub const ImportCaps = external_texture.ImportCaps;
pub const ImportInfo = external_texture.ImportInfo;
pub const ExternalFrame = external_texture.ExternalFrame;
pub const ExternalTextureRegistry = external_texture.ExternalTextureRegistry;

pub const MAX_DAMAGE_RECTS = compositor.MAX_DAMAGE_RECTS;
pub const LayerId = compositor.LayerId;
pub const TextureQuadCmd = compositor.TextureQuadCmd;
pub const TextureQuadNode = compositor.TextureQuadNode;
pub const LayerKind = compositor.LayerKind;
pub const LayerNode = compositor.LayerNode;
pub const LayerTree = compositor.LayerTree;
pub const TileGridMask = compositor.TileGridMask;
pub const DamageList = compositor.DamageList;
pub const DamageResult = compositor.DamageResult;
pub const DamageTracker = compositor.DamageTracker;
pub const MAX_PRESENT_OVERLAY_SLOTS = compositor.MAX_PRESENT_OVERLAY_SLOTS;
pub const PresentCaps = compositor.PresentCaps;
pub const ExternalCompositeMode = compositor.ExternalCompositeMode;
pub const PlannedExternalSlot = compositor.PlannedExternalSlot;
pub const PlanPaintOp = compositor.PlanPaintOp;
pub const CompositePlan = compositor.CompositePlan;
pub const TileRects = compositor.TileRects;
pub const AtlasPlan = compositor.AtlasPlan;
pub const PartialPlan = compositor.PartialPlan;
pub const PendingSwapDamage = compositor.PendingSwapDamage;
pub const SwapchainDamageRing = compositor.SwapchainDamageRing;
pub const computePartialPlan = compositor.computePartialPlan;
pub const computePartialPlanForComposite = compositor.computePartialPlanForComposite;

pub const ProcAddressFn = scheduler.ProcAddressFn;
pub const BackendDesc = scheduler.BackendDesc;
pub const VulkanImageTarget = scheduler.VulkanImageTarget;
pub const VulkanSwapchainTarget = scheduler.VulkanSwapchainTarget;
pub const CpuRgbaFormat = scheduler.CpuRgbaFormat;
pub const CpuRgbaTarget = scheduler.CpuRgbaTarget;
pub const Win32HwndTarget = scheduler.Win32HwndTarget;
pub const PresentTarget = scheduler.PresentTarget;
pub const PresentError = scheduler.PresentError;
pub const PresentOutcome = scheduler.PresentOutcome;
pub const PresentTelemetry = scheduler.PresentTelemetry;
pub const FramePacket = scheduler.FramePacket;
pub const RasterHooks = scheduler.RasterHooks;
pub const VsyncPacer = scheduler.VsyncPacer;
pub const RasterThread = scheduler.RasterThread;

pub const HeadlessEngine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    sw: ?native_sw.SwPresenter = null,
    device_epoch: u64 = 1,
    recovery_count: u64 = 0,
    seed_frames: u64 = 0,
    partial_tile_frames: u64 = 0,
    video_only_frames: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, desc: BackendDesc) !HeadlessEngine {
        return .{
            .gpa = gpa,
            .io = io,
            .sw = if (desc == .software) native_sw.SwPresenter.init(gpa, io) else null,
        };
    }

    pub fn deinit(self: *HeadlessEngine) void {
        if (self.sw) |*sw| {
            sw.deinit();
            self.sw = null;
        }
    }

    pub fn importCaps(self: *const HeadlessEngine) ImportCaps {
        return if (self.sw != null) .{ .nv12 = true, .p010 = true, .rgba16f = true } else .headless;
    }

    pub fn importInfo(_: *const HeadlessEngine) ImportInfo {
        return .{};
    }

    pub fn destroyWindow(self: *HeadlessEngine, window_id: u32) void {
        if (self.sw) |*sw| sw.destroyWindow(window_id);
    }

    pub fn invalidateSurface(self: *HeadlessEngine, window_id: u32, ext_reg: ?*ExternalTextureRegistry) void {
        if (self.sw) |*sw| {
            sw.invalidateSurface(window_id, ext_reg);
        } else if (ext_reg) |reg| {
            reg.releaseWindowInFlight(window_id);
        }
    }

    pub fn recoverDevice(
        self: *HeadlessEngine,
        _: ?BackendDesc,
        ext_reg: ?*ExternalTextureRegistry,
    ) !void {
        if (self.sw) |*sw| {
            sw.recoverDevice(ext_reg);
        } else if (ext_reg) |reg| {
            reg.resetAllInFlight(true);
        }
        self.device_epoch += 1;
        self.recovery_count += 1;
    }

    pub fn deviceEpoch(self: *const HeadlessEngine) u64 {
        return self.device_epoch;
    }

    pub fn recoveryCount(self: *const HeadlessEngine) u64 {
        return self.recovery_count;
    }

    pub fn createTextureRgba(self: *HeadlessEngine, rgba: []const u8, w: u32, h: u32) ?Texture {
        return Texture.createFromRgba(self.gpa, rgba, w, h);
    }

    pub fn trimMemory(_: *HeadlessEngine) void {}

    pub fn createTextureRgbaOwned(
        self: *HeadlessEngine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: external_texture.ReleaseFn,
        release_ctx: ?*anyopaque,
    ) ?Texture {
        return self.createTextureRgbaOwnedWithUsage(rgba_ptr, len, w, h, on_release, release_ctx, .static);
    }

    pub fn createTextureRgbaOwnedWithUsage(
        self: *HeadlessEngine,
        rgba_ptr: [*]const u8,
        len: usize,
        w: u32,
        h: u32,
        on_release: external_texture.ReleaseFn,
        release_ctx: ?*anyopaque,
        _: TextureUsage,
    ) ?Texture {
        var tex = Texture.createFromRgbaOwned(self.gpa, len, w, h, on_release, release_ctx) orelse return null;
        if (self.sw != null) tex.inner.?.owned_rgba = rgba_ptr;
        return tex;
    }

    pub fn createTextureGl(_: *HeadlessEngine, _: u32, _: u32, _: u32) ?Texture {
        return null;
    }

    pub fn createTextureD3d11Srv(_: *HeadlessEngine, _: *anyopaque, _: u32, _: u32) ?Texture {
        return null;
    }

    pub fn rawD3d11Device(_: *const HeadlessEngine) ?*anyopaque {
        return null;
    }

    pub fn createTextureVkImageView(_: *HeadlessEngine, _: u64, _: u32, _: u32) ?Texture {
        return null;
    }

    pub fn rawVkInstance(_: *const HeadlessEngine) ?*anyopaque {
        return null;
    }

    pub fn rawVkPhysicalDevice(_: *const HeadlessEngine) ?*anyopaque {
        return null;
    }

    pub fn rawVkDevice(_: *const HeadlessEngine) ?*anyopaque {
        return null;
    }

    pub fn rawVkQueue(_: *const HeadlessEngine) ?*anyopaque {
        return null;
    }

    pub fn vkQueueFamilyIndex(_: *const HeadlessEngine) u32 {
        return 0;
    }

    pub fn presentPacket(self: *HeadlessEngine, pkt: *const FramePacket, ext_reg: ?*ExternalTextureRegistry) bool {
        return self.presentPlan(pkt.window_id, pkt.target, pkt.phys_w, pkt.phys_h, pkt.frame_seq, &pkt.plan, ext_reg);
    }

    pub fn presentPlan(
        self: *HeadlessEngine,
        window_id: u32,
        target: PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const CompositePlan,
        ext_reg: ?*ExternalTextureRegistry,
    ) bool {
        _ = self.presentPlanDetailed(window_id, target, phys_w, phys_h, frame_seq, plan, ext_reg, 1) catch return false;
        return true;
    }

    pub fn presentPlanDetailed(
        self: *HeadlessEngine,
        window_id: u32,
        target: PresentTarget,
        phys_w: i32,
        phys_h: i32,
        frame_seq: u64,
        plan: *const CompositePlan,
        ext_reg: ?*ExternalTextureRegistry,
        _: i32,
    ) PresentError!PresentOutcome {
        if (phys_w <= 0 or phys_h <= 0) return error.InvalidDimensions;
        if (self.sw) |*sw| {
            const prev_video = sw.video_only_frames;
            const prev_partial = sw.partial_tile_frames;
            const ok = sw.presentPlan(window_id, target, phys_w, phys_h, frame_seq, plan, ext_reg);
            self.seed_frames = sw.seed_frames;
            self.partial_tile_frames = sw.partial_tile_frames;
            self.video_only_frames = sw.video_only_frames;
            if (!ok) return error.PresentFailed;
            if (sw.video_only_frames > prev_video) return .video_only;
            if (sw.partial_tile_frames > prev_partial) return .partial_tile;
            return .seed;
        }
        if (ext_reg) |reg| {
            for (plan.external_slots) |slot| {
                _ = reg.acquireForPresent(slot.cmd.stream, window_id, frame_seq);
            }
        }
        if (plan.canSkipUiRaster()) {
            self.video_only_frames +|= 1;
            return .video_only;
        } else if (!plan.full_repaint and plan.damage.hasAny() and
            computePartialPlanForComposite(phys_w, phys_h, plan) == .atlas)
        {
            self.partial_tile_frames +|= 1;
            return .partial_tile;
        } else {
            self.seed_frames +|= 1;
            return .seed;
        }
    }

    pub fn renderOffscreenRgba(
        self: *HeadlessEngine,
        plan: *const CompositePlan,
        phys_w: u32,
        phys_h: u32,
        format: CpuRgbaFormat,
        out_rgba: []u8,
        ext_reg: ?*ExternalTextureRegistry,
    ) PresentError!void {
        if (self.sw == null) return error.UnsupportedBackend;
        if (phys_w == 0 or phys_h == 0 or phys_w > std.math.maxInt(i32) or phys_h > std.math.maxInt(i32)) {
            return error.InvalidDimensions;
        }
        const row_bytes = std.math.mul(usize, phys_w, format.bytesPerPixel()) catch return error.InvalidDimensions;
        const needed = std.math.mul(usize, row_bytes, phys_h) catch return error.InvalidDimensions;
        if (out_rgba.len < needed) return error.InvalidDimensions;
        const off_wid: u32 = 0xFFFF_FFFE;
        defer self.destroyWindow(off_wid);
        const target = PresentTarget{ .cpu_rgba = .{
            .pixels = out_rgba[0..needed],
            .stride_bytes = @intCast(row_bytes),
            .format = format,
        } };
        _ = try self.presentPlanDetailed(off_wid, target, @intCast(phys_w), @intCast(phys_h), 1, plan, ext_reg, 0);
    }

    pub fn takePendingSwapDamage(_: *HeadlessEngine, _: u32, _: u64, _: *[MAX_DAMAGE_RECTS][4]i32) ?PendingSwapDamage {
        return null;
    }

    pub fn partialPresentFrames(self: *const HeadlessEngine) u64 {
        return self.partial_tile_frames;
    }
};

pub const Engine = switch (build_options.backend) {
    .impeller => impeller_backend.Engine,
    .native => native_backend.Engine,
    .headless => HeadlessEngine,
};

test "end-to-end pipeline: ExternalTextureRegistry -> LayerTree -> CompositePlan -> RasterThread retirement" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const PresenterSim = struct {
        reg: *ExternalTextureRegistry,
        ui_rasters: std.atomic.Value(u32) = .init(0),
        video_composites: std.atomic.Value(u32) = .init(0),

        fn presentPlan(raw: *anyopaque, pkt: *const FramePacket) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!pkt.plan.canSkipUiRaster()) {
                _ = self.ui_rasters.fetchAdd(1, .monotonic);
            }
            for (pkt.plan.external_slots) |slot| {
                if (self.reg.acquireForPresent(slot.cmd.stream, pkt.window_id, pkt.frame_seq) != null) {
                    _ = self.video_composites.fetchAdd(1, .monotonic);
                }
            }
            return true;
        }

        fn onPresented(raw: *anyopaque, tel: PresentTelemetry) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (tel.ok) self.reg.onFramePresented(tel.window_id, tel.frame_seq);
        }
    };

    var ext_reg = ExternalTextureRegistry.init(gpa, io);
    defer ext_reg.deinit();

    var sim = PresenterSim{ .reg = &ext_reg };
    var raster = RasterThread.init(gpa, io, .{
        .ctx = &sim,
        .presentPlan = PresenterSim.presentPlan,
        .onFramePresented = PresenterSim.onPresented,
    });
    defer raster.deinit();

    const stream = try ext_reg.register();
    defer ext_reg.unregister(stream);

    var released_frames = std.atomic.Value(u32).init(0);
    const releaseCb = struct {
        fn cb(raw: ?*anyopaque) callconv(.c) void {
            const counter: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw.?));
            _ = counter.fetchAdd(1, .acq_rel);
        }
    }.cb;

    const viewport = Rect{ .x = 0, .y = 0, .w = 1280, .h = 720 };
    const video_rect = Rect{ .x = 80, .y = 60, .w = 640, .h = 360 };

    var ui_rec = Recorder.init(gpa, viewport);
    defer ui_rec.deinit();
    try ui_rec.fillRect(viewport, Color.hex(0x111827));
    var ui_dl = try ui_rec.finish();
    defer ui_dl.release();

    var tree: LayerTree = .{};
    defer tree.deinit(gpa);
    var tracker: DamageTracker = .{};
    defer tracker.deinit(gpa);

    const y_plane: [4]u8 = @splat(16);
    const uv_plane: [2]u8 = @splat(128);

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 2,
        .height = 2,
        .buffer = .{ .cpu = .{
            .planes = .{ &y_plane, &uv_plane },
            .strides = .{ 2, 2 },
            .format = .nv12,
        } },
        .release = releaseCb,
        .release_ctx = &released_frames,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 10, .{ .dl = ui_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 20, .{
            .cmd = .{ .stream = stream, .dst = video_rect },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        const plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        try raster.submit(.{ .window_id = 1, .phys_w = 2560, .phys_h = 1440, .frame_seq = 1, .plan = plan });
        raster.drainAll();
    }

    try std.testing.expectEqual(@as(u32, 1), sim.ui_rasters.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), sim.video_composites.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), released_frames.load(.acquire));

    try std.testing.expect(ext_reg.publish(stream, .{
        .width = 2,
        .height = 2,
        .buffer = .{ .cpu = .{
            .planes = .{ &y_plane, &uv_plane },
            .strides = .{ 2, 2 },
            .format = .nv12,
        } },
        .release = releaseCb,
        .release_ctx = &released_frames,
    }));

    {
        tree.clear();
        const root = try tree.addRoot(gpa);
        _ = try tree.addDisplayList(gpa, root, 10, .{ .dl = ui_dl, .local_bounds = viewport, .dl_gen = 1 });
        _ = try tree.addExternalTexture(gpa, root, 20, .{
            .cmd = .{ .stream = stream, .dst = video_rect },
            .frame_gen = ext_reg.frameGen(stream),
        });
        const dmg = try tracker.compute(gpa, &tree, viewport);
        const plan = try CompositePlan.build(gpa, &tree, dmg, viewport, 2.0);
        try raster.submit(.{ .window_id = 1, .phys_w = 2560, .phys_h = 1440, .frame_seq = 2, .plan = plan });
        raster.drainAll();
    }

    try std.testing.expectEqual(@as(u32, 1), sim.ui_rasters.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), sim.video_composites.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), released_frames.load(.acquire));
}

test "HeadlessEngine exports ImportInfo with default empty capabilities" {
    var engine = try HeadlessEngine.init(std.testing.allocator, std.testing.io, .headless);
    defer engine.deinit();
    const info: ImportInfo = engine.importInfo();
    try std.testing.expectEqual(ImportCaps.headless, info.caps);
    try std.testing.expectEqual(@as(?[8]u8, null), info.adapter_luid);
}

test {
    _ = geom;
    _ = color;
    _ = ir;
    _ = canvas;
    _ = external_texture;
    _ = compositor;
    _ = scheduler;
    _ = deferred_queue;
    _ = gles_compositor;
    _ = native_font;
    _ = @import("text/unicode.zig");
    _ = @import("text/layout.zig");
    _ = native_2d;
    _ = native_gles;
    _ = native_d3d11;
    _ = native_vulkan;
    _ = native_sw;
    if (build_options.backend == .impeller) {
        _ = impeller_backend;
        _ = @import("tests/impeller_gpu_test.zig");
    } else if (build_options.backend == .native) {
        _ = native_backend;
        _ = @import("tests/native_gpu_test.zig");
    }
}

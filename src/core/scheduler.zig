//! Window-system integration hooks, phase-locked `VsyncPacer`, and lazy
//! double-buffered `RasterThread` frame scheduler.

const std = @import("std");
const geom = @import("geom.zig");
const compositor = @import("compositor.zig");

pub const ProcAddressFn = *const fn (name: [*:0]const u8, ctx: ?*anyopaque) callconv(.c) ?*anyopaque;

pub const BackendDesc = union(enum) {
    metal,
    gles: struct {
        get_proc_address: ProcAddressFn,
        proc_ctx: ?*anyopaque = null,
        egl_get_proc_address: ?ProcAddressFn = null,
        egl_proc_ctx: ?*anyopaque = null,
        egl_display: ?*anyopaque = null,
    },
    /// Native Windows Direct3D 11.1+ backend (`0` external DLLs; dynamically loads inbox
    /// `d3d11.dll`, `d3dcompiler_47.dll`, and `dwrite.dll`).
    d3d11: struct {
        /// Optional host-owned `ID3D11Device*` (AddRef'd by `Engine`; when `null`, `Engine`
        /// creates a hardware `D3D_FEATURE_LEVEL_11_0+` device with automatic WARP fallback).
        device: ?*anyopaque = null,
        /// Force `D3D_DRIVER_TYPE_WARP` deterministic software adapter when `device == null`.
        prefer_warp: bool = false,
    },
    /// Header-free Vulkan 1.1+ backend (`0` `<vulkan/vulkan.h>` dependency; supports host
    /// `VkInstance`/`VkDevice`/`VkQueue` or standalone instance + device creation).
    vulkan: struct {
        /// Optional `PFN_vkGetInstanceProcAddr` (when `null`, dynamically loads `vulkan-1.dll`,
        /// `libvulkan.so.1`, or `libvulkan.1.dylib` / `libMoltenVK.dylib`).
        get_instance_proc_addr: ?*const anyopaque = null,
        /// Optional host-owned `VkInstance` (borrowed when non-null; pass alongside `physical_device`/`device` when sharing a host context).
        instance: ?*anyopaque = null,
        /// Optional host-owned `VkPhysicalDevice` (required when `device != null`).
        physical_device: ?*anyopaque = null,
        /// Optional host-owned `VkDevice` (borrowed when non-null).
        device: ?*anyopaque = null,
        /// Optional host-owned graphics `VkQueue` (required when `device != null`).
        queue: ?*anyopaque = null,
        /// Graphics queue family index for `physical_device` / `queue` (used when `physical_device != null`).
        queue_family_index: u32 = 0,
    },
    /// Deterministic pure-Zig `@Vector` SIMD CPU offscreen software rasterizer (`0` GPU / OS graphics dependencies).
    software,
    headless,
};

pub const VulkanImageTarget = struct {
    /// Non-dispatchable `VkImage` handle (`u64`).
    image: u64,
    /// Non-dispatchable `VkImageView` handle (`u64`).
    view: u64,
    /// `VkFormat` (`37` = `VK_FORMAT_R8G8B8A8_UNORM`, `44` = `VK_FORMAT_B8G8R8A8_UNORM`).
    format: u32 = 37,
    /// Layout to transition `image` into after compositing (`1000001002` = `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`).
    final_layout: u32 = 1000001002,
    /// Optional binary `VkSemaphore` awaited at `COLOR_ATTACHMENT_OUTPUT` before rendering.
    wait_semaphore: u64 = 0,
    /// Optional binary `VkSemaphore` signaled when compositing completes.
    signal_semaphore: u64 = 0,
    /// Optional `VkFence` signaled when compositing completes (when `0`, `Engine` synchronizes internally).
    signal_fence: u64 = 0,
};

pub const VulkanSwapchainTarget = struct {
    /// Non-dispatchable `VkSwapchainKHR` handle (`u64`).
    swapchain: u64,
    /// Per-index swapchain `VkImage` handles (`u64`).
    images: []const u64,
    /// Per-index swapchain `VkImageView` handles (`u64`).
    views: []const u64,
    /// `VkFormat` (`44` = `VK_FORMAT_B8G8R8A8_UNORM`, `37` = `VK_FORMAT_R8G8B8A8_UNORM`).
    format: u32 = 44,
};

pub const CpuRgbaFormat = enum(u8) {
    /// Premultiplied-alpha RGBA8 (`R*a, G*a, B*a, A`) — 1:1 with GPU `RGBA8_UNORM` render targets.
    rgba8_premul = 0,
    /// Straight (unpremultiplied) RGBA8 (`R, G, B, A`) — ready for direct PNG / `Canvas2D.toPng` encoding.
    rgba8_straight = 1,
    /// Packed 10-bit `R10G10B10A2_UNORM` (`u32` little-endian, 4 bytes/pixel) — 1:1 with HDR10 / Display P3 10-bit targets.
    rgb10a2_unorm = 2,
    /// Premultiplied IEEE-754 half-float `[4]f16` (`8` bytes/pixel) — 1:1 with `RGBA16Float` linear/EDR/HDR targets.
    rgba16f_premul = 3,

    pub fn bytesPerPixel(self: CpuRgbaFormat) usize {
        return if (self == .rgba16f_premul) 8 else 4;
    }
};

pub const CpuRgbaTarget = struct {
    /// Caller-owned output buffer (`len >= @as(usize, stride) * (phys_h - 1) + phys_w * 4`).
    pixels: []u8,
    /// Row stride in bytes (`0` defaults to tightly-packed `phys_w * 4`).
    stride_bytes: u32 = 0,
    format: CpuRgbaFormat = .rgba8_premul,
};

pub const Win32HwndTarget = struct {
    /// Win32 `HWND` handle managed by the host windowing layer; `Engine` owns the backing
    /// `DxgiWindowSwapchain` (regular HWND or DirectComposition premultiplied-alpha chain)
    /// inside `WindowSlot.backing.d3d11`.
    hwnd: *anyopaque,
    /// When `true`, binds via inbox `dcomp.dll` (`CreateSwapChainForComposition` with
    /// `DXGI_ALPHA_MODE_PREMULTIPLIED`) for per-pixel transparent popups and custom chrome.
    transparent: bool = false,
};

pub const PresentTarget = union(enum) {
    /// Apple `CAMetalLayer*` (`__bridge void*`).
    metal_layer: *anyopaque,
    /// Offscreen Metal test drawable created by `OffscreenTarget`.
    metal_offscreen: *anyopaque,
    /// OpenGL ES target framebuffer (`0` for window default FBO).
    gl_fbo: u32,
    /// Windows `IDXGISwapChain*` (renders into backbuffer 0 and calls `Present`).
    dxgi_swapchain: *anyopaque,
    /// Windows `HWND` whose `IDXGISwapChain1*` (and optional DirectComposition visual) is owned by `Engine`.
    win32_hwnd: Win32HwndTarget,
    /// Windows `ID3D11RenderTargetView*` bound directly without calling `Present`.
    d3d11_rtv: *anyopaque,
    /// Offscreen D3D11 render-target + CPU staging readback surface (`D3d11OffscreenTarget*`).
    d3d11_offscreen: *anyopaque,
    /// Host-acquired Vulkan target `VkImage` + `VkImageView` with optional semaphores/fence.
    vk_image: VulkanImageTarget,
    /// Vulkan `VkSwapchainKHR` acquired, composited, and presented directly by `Engine`.
    vk_swapchain: VulkanSwapchainTarget,
    /// Offscreen Vulkan render-target + CPU staging readback surface (`VkOffscreenTarget*`).
    vk_offscreen: *anyopaque,
    /// Pure-CPU RGBA8 pixel buffer target (`BackendDesc.software`).
    cpu_rgba: CpuRgbaTarget,
    headless,
};

/// Structured failure reasons for presentation & swapchain lifecycle recovery.
pub const PresentError = error{
    InvalidDimensions,
    TargetMismatch,
    UnsupportedBackend,
    SwapchainOutOfDate,
    DeviceLost,
    ShaderCompileFailed,
    CompilationFailed,
    OutOfMemory,
    PresentFailed,
};

/// Path executed by a successful `Engine.presentPlanDetailed` call.
pub const PresentOutcome = enum(u8) {
    seed,
    partial_tile,
    video_only,
    noop,
};

pub const PresentTelemetry = struct {
    window_id: u32,
    frame_seq: u64,
    submit_ns: u64 = 0,
    swap_ns: u64 = 0,
    present_done_ns: u64 = 0,
    skipped_ui_raster: bool = false,
    ok: bool = true,
    err: ?PresentError = null,
};

pub const FramePacket = struct {
    window_id: u32,
    target: PresentTarget = .headless,
    phys_w: i32,
    phys_h: i32,
    frame_seq: u64,
    submit_ns: u64 = 0,
    swap_interval: i32 = 1,
    plan: compositor.CompositePlan,
};

pub const RasterHooks = struct {
    ctx: *anyopaque,
    makeCurrent: ?*const fn (ctx: *anyopaque, window_id: ?u32) void = null,
    setSwapInterval: ?*const fn (ctx: *anyopaque, window_id: u32, interval: i32) void = null,
    presentPlan: *const fn (ctx: *anyopaque, packet: *const FramePacket) bool,
    presentPlanDetailed: ?*const fn (ctx: *anyopaque, packet: *const FramePacket) PresentError!PresentOutcome = null,
    swapBuffers: ?*const fn (ctx: *anyopaque, window_id: u32) void = null,
    /// Invoked after CPU present submission; tie `ExternalTextureRegistry.onFramePresented`
    /// to actual GPU completion (e.g. Metal `addPresentedHandler` or GLES fence) when zero-copy
    /// producers recycle buffers immediately on release.
    onFramePresented: ?*const fn (ctx: *anyopaque, telemetry: PresentTelemetry) void = null,
};

pub const VsyncPacer = struct {
    period_ns: u64 = 16_666_667,
    last_present_ns: ?u64 = null,
    active: bool = false,

    pub fn initHz(hz: f64) VsyncPacer {
        var p: VsyncPacer = .{};
        p.setRefreshHz(hz);
        return p;
    }

    pub fn setRefreshHz(self: *VsyncPacer, hz: f64) void {
        if (!std.math.isFinite(hz) or hz <= 1.0) return;
        const clamped = std.math.clamp(hz, 15.0, 500.0);
        self.period_ns = @intFromFloat(@round(1_000_000_000.0 / clamped));
    }

    pub fn recordPresent(self: *VsyncPacer, present_done_ns: u64) void {
        self.last_present_ns = present_done_ns;
    }

    pub fn timeUntilNextVsyncNs(self: *const VsyncPacer, now_ns: u64) u64 {
        const anchor = self.last_present_ns orelse return self.period_ns;
        if (now_ns <= anchor) return anchor - now_ns;
        const elapsed = now_ns - anchor;
        const rem = elapsed % self.period_ns;
        return self.period_ns - rem;
    }

    pub fn nextDisplayTimeNs(self: *const VsyncPacer, now_ns: u64) u64 {
        return now_ns + self.timeUntilNextVsyncNs(now_ns);
    }
};

pub const RasterStats = struct {
    frames_submitted: u64 = 0,
    frames_presented: u64 = 0,
    frames_coalesced: u64 = 0,
    ui_raster_skipped: u64 = 0,
    in_flight: u32 = 0,
};

/// Dedicated raster thread with lazy worker creation and bounded double-buffered
/// per-window coalescing (`<= 2` in-flight per window). When an unstarted frame
/// is superseded by a newer submission for the same window, dirty regions and
/// `ui_dirty` flags are unioned so skipped intermediate frames never drop damage.
pub const RasterThread = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    hooks: RasterHooks,
    pacer: ?*VsyncPacer = null,

    mu: std.Io.Mutex = .init,
    work_cv: std.Io.Condition = .init,
    done_cv: std.Io.Condition = .init,

    pending: std.ArrayListUnmanaged(FramePacket) = .empty,
    active_window: ?u32 = null,
    bound_window: ?u32 = null,
    started: bool = false,
    stopping: bool = false,
    thread: std.Thread = undefined,

    in_flight_atomic: std.atomic.Value(u32) = .init(0),
    frames_submitted: std.atomic.Value(u64) = .init(0),
    frames_presented: std.atomic.Value(u64) = .init(0),
    frames_coalesced: std.atomic.Value(u64) = .init(0),
    ui_raster_skipped: std.atomic.Value(u64) = .init(0),

    pub fn init(gpa: std.mem.Allocator, io: std.Io, hooks: RasterHooks) RasterThread {
        return .{
            .gpa = gpa,
            .io = io,
            .hooks = hooks,
        };
    }

    pub fn attachPacer(self: *RasterThread, pacer: ?*VsyncPacer) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.pacer = pacer;
    }

    fn monotonicNowNs(io: std.Io) u64 {
        const raw = std.Io.Clock.awake.now(io).nanoseconds;
        return if (raw > 0) @intCast(@min(raw, std.math.maxInt(u64))) else 0;
    }

    pub fn deinit(self: *RasterThread) void {
        self.stop();
        self.mu.lockUncancelable(self.io);
        for (self.pending.items) |*pkt| pkt.plan.deinit(self.gpa);
        self.pending.deinit(self.gpa);
        self.pending = .empty;
        self.mu.unlock(self.io);
    }

    pub fn isStarted(self: *RasterThread) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.started;
    }

    pub fn stats(self: *const RasterThread) RasterStats {
        return .{
            .frames_submitted = self.frames_submitted.load(.acquire),
            .frames_presented = self.frames_presented.load(.acquire),
            .frames_coalesced = self.frames_coalesced.load(.acquire),
            .ui_raster_skipped = self.ui_raster_skipped.load(.acquire),
            .in_flight = self.in_flight_atomic.load(.acquire),
        };
    }

    /// Submit ownership of `packet` (including `packet.plan`) to the raster thread.
    /// On error, `packet.plan` is freed before returning.
    pub fn submit(self: *RasterThread, packet: FramePacket) !void {
        var incoming = packet;
        if (incoming.submit_ns == 0) incoming.submit_ns = monotonicNowNs(self.io);
        var evicted_plan: ?compositor.CompositePlan = null;
        defer if (evicted_plan) |*old| old.deinit(self.gpa);

        self.mu.lockUncancelable(self.io);

        if (self.stopping) {
            self.mu.unlock(self.io);
            incoming.plan.deinit(self.gpa);
            return error.Stopped;
        }

        if (!self.started) {
            self.thread = std.Thread.spawn(.{}, workerMain, .{self}) catch {
                self.mu.unlock(self.io);
                incoming.plan.deinit(self.gpa);
                return error.ThreadSpawnFailed;
            };
            self.started = true;
        }

        for (self.pending.items) |*slot| {
            if (slot.window_id == incoming.window_id) {
                coalescePlans(&slot.plan, &incoming.plan);
                evicted_plan = slot.plan;
                slot.* = incoming;
                _ = self.frames_submitted.fetchAdd(1, .monotonic);
                _ = self.frames_coalesced.fetchAdd(1, .monotonic);
                self.work_cv.signal(self.io);
                self.mu.unlock(self.io);
                return;
            }
        }

        self.pending.append(self.gpa, incoming) catch |err| {
            self.mu.unlock(self.io);
            incoming.plan.deinit(self.gpa);
            return err;
        };
        _ = self.in_flight_atomic.fetchAdd(1, .release);
        _ = self.frames_submitted.fetchAdd(1, .monotonic);
        self.work_cv.signal(self.io);
        self.mu.unlock(self.io);
    }

    /// Drop any unstarted frame for `window_id` and wait for any active raster pass
    /// on `window_id` to complete before OS window destruction.
    pub fn drainWindow(self: *RasterThread, window_id: u32) void {
        var dropped: ?compositor.CompositePlan = null;
        defer if (dropped) |*p| p.deinit(self.gpa);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        for (self.pending.items, 0..) |*pkt, idx| {
            if (pkt.window_id == window_id) {
                dropped = pkt.plan;
                _ = self.pending.orderedRemove(idx);
                _ = self.in_flight_atomic.fetchSub(1, .release);
                break;
            }
        }
        while (self.active_window == window_id) {
            self.done_cv.waitUncancelable(self.io, &self.mu);
        }
    }

    pub fn drainAll(self: *RasterThread) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.pending.items.len > 0 or self.active_window != null) {
            self.done_cv.waitUncancelable(self.io, &self.mu);
        }
    }

    pub fn stop(self: *RasterThread) void {
        var dropped: std.ArrayListUnmanaged(compositor.CompositePlan) = .empty;
        defer {
            for (dropped.items) |*p| p.deinit(self.gpa);
            dropped.deinit(self.gpa);
        }

        var thread_to_join: ?std.Thread = null;
        {
            self.mu.lockUncancelable(self.io);
            if (!self.started) {
                self.stopping = true;
                self.mu.unlock(self.io);
                return;
            }
            if (!self.stopping) {
                self.stopping = true;
                for (self.pending.items) |pkt| {
                    dropped.append(self.gpa, pkt.plan) catch {
                        var copy = pkt.plan;
                        copy.deinit(self.gpa);
                    };
                    _ = self.in_flight_atomic.fetchSub(1, .release);
                }
                self.pending.clearRetainingCapacity();
                thread_to_join = self.thread;
                self.work_cv.broadcast(self.io);
            }
            self.mu.unlock(self.io);
        }

        if (thread_to_join) |t| {
            t.join();
            self.mu.lockUncancelable(self.io);
            self.started = false;
            self.mu.unlock(self.io);
        }
    }

    fn workerMain(self: *RasterThread) void {
        while (true) {
            var pkt: FramePacket = undefined;
            {
                self.mu.lockUncancelable(self.io);
                while (self.pending.items.len == 0 and !self.stopping) {
                    self.work_cv.waitUncancelable(self.io, &self.mu);
                }
                if (self.pending.items.len == 0 and self.stopping) {
                    if (self.bound_window != null) {
                        if (self.hooks.makeCurrent) |mc| mc(self.hooks.ctx, null);
                        self.bound_window = null;
                    }
                    self.done_cv.broadcast(self.io);
                    self.mu.unlock(self.io);
                    return;
                }
                pkt = self.pending.orderedRemove(0);
                self.active_window = pkt.window_id;
                self.mu.unlock(self.io);
            }

            if (self.hooks.makeCurrent) |mc| {
                if (self.bound_window != pkt.window_id) {
                    mc(self.hooks.ctx, pkt.window_id);
                    self.bound_window = pkt.window_id;
                }
            }
            if (self.hooks.setSwapInterval) |si| {
                si(self.hooks.ctx, pkt.window_id, pkt.swap_interval);
            }

            const skipped_ui = pkt.plan.canSkipUiRaster();
            if (skipped_ui) _ = self.ui_raster_skipped.fetchAdd(1, .monotonic);

            var present_err: ?PresentError = null;
            const ok = if (self.hooks.presentPlanDetailed) |detailed_fn| blk: {
                if (detailed_fn(self.hooks.ctx, &pkt)) |_| {
                    break :blk true;
                } else |err| {
                    present_err = err;
                    break :blk false;
                }
            } else self.hooks.presentPlan(self.hooks.ctx, &pkt);
            const swap_ns = monotonicNowNs(self.io);
            if (ok) {
                if (self.hooks.swapBuffers) |sb| sb(self.hooks.ctx, pkt.window_id);
                _ = self.frames_presented.fetchAdd(1, .monotonic);
            }
            const present_done_ns = monotonicNowNs(self.io);

            if (ok) {
                self.mu.lockUncancelable(self.io);
                const pacer = self.pacer;
                self.mu.unlock(self.io);
                if (pacer) |p| p.recordPresent(present_done_ns);
            }

            pkt.plan.deinit(self.gpa);

            if (self.hooks.onFramePresented) |cb| {
                cb(self.hooks.ctx, .{
                    .window_id = pkt.window_id,
                    .frame_seq = pkt.frame_seq,
                    .submit_ns = pkt.submit_ns,
                    .swap_ns = swap_ns,
                    .present_done_ns = present_done_ns,
                    .skipped_ui_raster = skipped_ui,
                    .ok = ok,
                    .err = if (ok) null else (present_err orelse PresentError.PresentFailed),
                });
            }

            self.mu.lockUncancelable(self.io);
            self.active_window = null;
            _ = self.in_flight_atomic.fetchSub(1, .release);
            self.done_cv.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }
};

/// Union dirty regions, `ui_dirty`, `full_repaint`, and `backdrop_halo_px` across a
/// superseded pending frame so coalescing never loses damage from an intermediate UI frame.
pub fn coalescePlans(older: *const compositor.CompositePlan, newer: *compositor.CompositePlan) void {
    const scale_or_vp_changed = @abs(older.paint_scale - newer.paint_scale) > 1e-3 or
        @abs(older.viewport.w - newer.viewport.w) > 0.5 or
        @abs(older.viewport.h - newer.viewport.h) > 0.5 or
        !older.color_pipeline.approxEq(newer.color_pipeline);
    newer.ui_dirty = older.ui_dirty or newer.ui_dirty or scale_or_vp_changed;
    newer.full_repaint = older.full_repaint or newer.full_repaint or scale_or_vp_changed;
    newer.backdrop_halo_px = @max(older.backdrop_halo_px, newer.backdrop_halo_px);
    if (newer.full_repaint) {
        newer.damage = compositor.DamageList.fromSingle(newer.viewport);
    } else {
        newer.damage.unionWith(older.damage);
        newer.damage.clampToViewport(newer.viewport);
    }
}

test "RasterThread lazy spawn, damage-preserving coalescing, and clean drain" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Host = struct {
        presented_count: std.atomic.Value(u32) = .init(0),
        last_seq: std.atomic.Value(u64) = .init(0),

        fn presentPlan(raw: *anyopaque, pkt: *const FramePacket) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.last_seq.store(pkt.frame_seq, .release);
            return true;
        }

        fn onPresented(raw: *anyopaque, tel: PresentTelemetry) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (tel.ok) _ = self.presented_count.fetchAdd(1, .acq_rel);
        }
    };

    var host: Host = .{};
    var rt = RasterThread.init(gpa, io, .{
        .ctx = &host,
        .presentPlan = Host.presentPlan,
        .onFramePresented = Host.onPresented,
    });
    defer rt.deinit();

    // Zero threads before first submission.
    try std.testing.expect(!rt.isStarted());

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 800, .h = 600 };
    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    _ = try tree.addRoot(gpa);

    var seq: u64 = 1;
    while (seq <= 8) : (seq += 1) {
        const dmg = compositor.DamageResult{
            .damage = compositor.DamageList.fromSingle(.{ .x = @floatFromInt(seq * 10), .y = 10, .w = 30, .h = 30 }),
            .ui_dirty = true,
            .full_repaint = false,
        };
        const plan = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
        try rt.submit(.{
            .window_id = 1,
            .phys_w = 800,
            .phys_h = 600,
            .frame_seq = seq,
            .plan = plan,
        });
    }

    rt.drainAll();
    try std.testing.expect(rt.isStarted());
    try std.testing.expectEqual(@as(u64, 8), host.last_seq.load(.acquire));
    const st = rt.stats();
    try std.testing.expectEqual(@as(u64, 8), st.frames_submitted);
    try std.testing.expectEqual(@as(u64, st.frames_presented + st.frames_coalesced), st.frames_submitted);
    try std.testing.expectEqual(@as(u32, 0), st.in_flight);
}

test "VsyncPacer phase alignment" {
    var pacer = VsyncPacer.initHz(60.0);
    pacer.recordPresent(100_000_000);
    const wait = pacer.timeUntilNextVsyncNs(105_000_000);
    try std.testing.expect(wait > 11_000_000 and wait < 12_000_000);
}

test "P3: coalescePlans forces full_repaint on DPI/viewport change and RasterThread forwards typed PresentError in PresentTelemetry" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const vp = geom.Rect{ .x = 0, .y = 0, .w = 400, .h = 300 };
    var tree: compositor.LayerTree = .{};
    defer tree.deinit(gpa);
    _ = try tree.addRoot(gpa);

    const dmg = compositor.DamageResult{
        .damage = compositor.DamageList.fromSingle(.{ .x = 10, .y = 10, .w = 20, .h = 20 }),
        .ui_dirty = true,
        .full_repaint = false,
    };
    const older = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    var newer = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 2.0);
    var older_mut = older;
    defer older_mut.deinit(gpa);
    defer newer.deinit(gpa);

    coalescePlans(&older_mut, &newer);
    try std.testing.expect(newer.full_repaint);
    try std.testing.expect(newer.ui_dirty);

    const Host = struct {
        seen_err: ?PresentError = null,
        seen_ok: bool = true,

        fn presentPlan(_: *anyopaque, _: *const FramePacket) bool {
            return false;
        }
        fn presentPlanDetailed(_: *anyopaque, pkt: *const FramePacket) PresentError!PresentOutcome {
            return if (pkt.frame_seq == 1) error.DeviceLost else error.SwapchainOutOfDate;
        }
        fn onPresented(raw: *anyopaque, tel: PresentTelemetry) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.seen_err = tel.err;
            self.seen_ok = tel.ok;
        }
    };

    var host: Host = .{};
    var rt = RasterThread.init(gpa, io, .{
        .ctx = &host,
        .presentPlan = Host.presentPlan,
        .presentPlanDetailed = Host.presentPlanDetailed,
        .onFramePresented = Host.onPresented,
    });
    defer rt.deinit();

    const p1 = try compositor.CompositePlan.build(gpa, &tree, dmg, vp, 1.0);
    try rt.submit(.{ .window_id = 1, .phys_w = 400, .phys_h = 300, .frame_seq = 1, .plan = p1 });
    rt.drainAll();
    try std.testing.expect(!host.seen_ok);
    try std.testing.expectEqual(@as(?PresentError, error.DeviceLost), host.seen_err);
}

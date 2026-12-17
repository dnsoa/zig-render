//! Renderer-agnostic external texture stream registry and OS buffer descriptors.
//!
//! Producers (camera capture, screen share, hardware video decoders, 3D views)
//! publish OS-level `PlatformBuffer` frames (`NV12`, `BGRA8`, or `RGBA8`) into a
//! generational stream slot. Superseded unpresented frames are released immediately
//! without back-pressuring the producer; presented frames remain pinned until the
//! raster presenter reports `onFramePresented` for the retiring GPU submission.

const std = @import("std");
const geom = @import("geom.zig");

/// Generational stream handle (low 32 bits: slot index, high 32 bits: non-zero generation).
pub const ExternalStreamId = enum(u64) {
    invalid = 0,
    _,

    pub fn pack(slot_index: u32, generation: u32) ExternalStreamId {
        std.debug.assert(generation != 0);
        const raw: u64 = (@as(u64, generation) << 32) | @as(u64, slot_index);
        return @fromBackingInt(raw);
    }

    pub fn unpack(self: ExternalStreamId) ?struct { index: u32, generation: u32 } {
        const raw = @backingInt(self);
        const gen: u32 = @truncate(raw >> 32);
        if (gen == 0) return null;
        return .{
            .index = @truncate(raw),
            .generation = gen,
        };
    }
};

pub const BufferFormat = enum(u8) {
    rgba8,
    bgra8,
    /// Bi-planar 4:2:0 (plane 0: Y R8, plane 1: UV RG8).
    nv12,
};

pub const DmabufPlane = struct {
    fd: i32 = -1,
    offset: u32 = 0,
    stride: u32 = 0,
};

pub const CpuPlanes = struct {
    planes: [2][]const u8 = .{ &.{}, &.{} },
    strides: [2]u32 = .{ 0, 0 },
    format: BufferFormat = .rgba8,
};

pub const PlatformBuffer = union(enum) {
    /// Universal CPU fallback for headless tests, CI, and software codecs.
    cpu: CpuPlanes,
    /// macOS / iOS `IOSurfaceRef`.
    iosurface: struct {
        surface: *anyopaque,
        format: BufferFormat,
    },
    /// Windows DXGI NT shared `ID3D11Texture2D` handle (with optional `IDXGIKeyedMutex`).
    dxgi_shared: struct {
        handle: *anyopaque,
        keyed_mutex: bool = false,
        format: BufferFormat,
    },
    /// Linux DRM/DMABUF multi-plane descriptor with format modifier.
    dmabuf: struct {
        fourcc: u32,
        modifier: u64,
        planes: [4]DmabufPlane = @splat(.{}),
        plane_count: u8,
        format: BufferFormat,
    },
    /// Android NDK `AHardwareBuffer*`.
    ahardware_buffer: struct {
        buffer: *anyopaque,
        format: BufferFormat,
    },
};

/// Which OS buffers and formats the active backend adopts without a CPU copy.
pub const ImportCaps = packed struct(u8) {
    iosurface: bool = false,
    dxgi_shared: bool = false,
    dmabuf: bool = false,
    ahardware_buffer: bool = false,
    nv12: bool = false,
    _pad: u3 = 0,

    pub const headless: ImportCaps = .{};
};

pub const ReleaseFn = *const fn (ctx: ?*anyopaque) callconv(.c) void;

fn noopRelease(_: ?*anyopaque) callconv(.c) void {}

pub const ExternalFrame = struct {
    width: u32,
    height: u32,
    color_space: geom.ColorSpace = .{},
    buffer: PlatformBuffer,
    release: ReleaseFn = noopRelease,
    release_ctx: ?*anyopaque = null,

    pub fn invokeRelease(self: ExternalFrame) void {
        self.release(self.release_ctx);
    }
};

pub const AcquiredFrame = struct {
    frame: ExternalFrame,
    frame_gen: u64,
};

/// Thread-safe external texture registry with latest-wins publishing and bounded
/// two-slot in-flight retirement tied to GPU frame presentation sequence numbers.
pub const ExternalTextureRegistry = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    slots: std.ArrayListUnmanaged(Slot) = .empty,
    free_list: std.ArrayListUnmanaged(u32) = .empty,

    const RetiringFrame = struct {
        frame: ExternalFrame,
        window_id: u32,
        retire_after_seq: u64,
    };

    const Slot = struct {
        generation: u32 = 1,
        alive: bool = false,
        frame_gen: u64 = 0,
        staged: ?ExternalFrame = null,
        active: ?ExternalFrame = null,
        active_gen: u64 = 0,
        retiring: ?RetiringFrame = null,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io) ExternalTextureRegistry {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn deinit(self: *ExternalTextureRegistry) void {
        var to_release: std.ArrayListUnmanaged(ExternalFrame) = .empty;
        defer to_release.deinit(self.gpa);

        self.mu.lockUncancelable(self.io);
        for (self.slots.items) |*s| {
            if (s.staged) |f| {
                to_release.append(self.gpa, f) catch f.invokeRelease();
                s.staged = null;
            }
            if (s.active) |f| {
                to_release.append(self.gpa, f) catch f.invokeRelease();
                s.active = null;
            }
            if (s.retiring) |r| {
                to_release.append(self.gpa, r.frame) catch r.frame.invokeRelease();
                s.retiring = null;
            }
            s.alive = false;
        }
        self.slots.deinit(self.gpa);
        self.slots = .empty;
        self.free_list.deinit(self.gpa);
        self.free_list = .empty;
        self.mu.unlock(self.io);

        for (to_release.items) |f| f.invokeRelease();
    }

    pub fn register(self: *ExternalTextureRegistry) !ExternalStreamId {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (self.free_list.pop()) |idx| {
            var s = &self.slots.items[idx];
            s.alive = true;
            s.frame_gen = 0;
            return ExternalStreamId.pack(idx, s.generation);
        }

        const idx: u32 = @intCast(self.slots.items.len);
        try self.slots.append(self.gpa, .{
            .generation = 1,
            .alive = true,
        });
        return ExternalStreamId.pack(idx, 1);
    }

    pub fn unregister(self: *ExternalTextureRegistry, id: ExternalStreamId) void {
        var release_buf: [3]ExternalFrame = undefined;
        var release_len: usize = 0;

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            const s = self.resolveMutLocked(id) orelse return;
            if (s.staged) |f| {
                release_buf[release_len] = f;
                release_len += 1;
                s.staged = null;
            }
            if (s.active) |f| {
                release_buf[release_len] = f;
                release_len += 1;
                s.active = null;
            }
            if (s.retiring) |r| {
                release_buf[release_len] = r.frame;
                release_len += 1;
                s.retiring = null;
            }
            s.alive = false;
            s.generation = if (s.generation == std.math.maxInt(u32)) 1 else s.generation + 1;
            const unpacked = id.unpack().?;
            self.free_list.append(self.gpa, unpacked.index) catch {};
        }

        for (release_buf[0..release_len]) |f| f.invokeRelease();
    }

    /// Publish a new frame from any producer thread ("latest frame wins").
    /// Any previously staged unconsumed frame is released immediately outside the lock.
    /// If `id` was already unregistered, `frame.release` is invoked immediately.
    pub fn publish(self: *ExternalTextureRegistry, id: ExternalStreamId, frame: ExternalFrame) bool {
        if (frame.width == 0 or frame.height == 0) {
            frame.invokeRelease();
            return false;
        }

        var evicted: ?ExternalFrame = null;
        var accepted = false;
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            if (self.resolveMutLocked(id)) |s| {
                evicted = s.staged;
                s.staged = frame;
                s.frame_gen +%= 1;
                if (s.frame_gen == 0) s.frame_gen = 1;
                accepted = true;
            }
        }

        if (!accepted) {
            frame.invokeRelease();
            return false;
        }
        if (evicted) |old| old.invokeRelease();
        return true;
    }

    /// Current monotonic frame generation for `id` (`0` when unregistered or before first publish).
    pub fn frameGen(self: *ExternalTextureRegistry, id: ExternalStreamId) u64 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = self.resolveConstLocked(id) orelse return 0;
        return s.frame_gen;
    }

    /// Called on the RasterThread during frame `present_seq` on `window_id` to promote any newly
    /// staged frame to active and borrow the current active frame for GPU sampling.
    /// The superseded active frame is queued to retire once `present_seq` finishes presenting on `window_id`.
    pub fn acquireForPresent(
        self: *ExternalTextureRegistry,
        id: ExternalStreamId,
        window_id: u32,
        present_seq: u64,
    ) ?AcquiredFrame {
        var forced_evict: ?ExternalFrame = null;
        var out: ?AcquiredFrame = null;

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            const s = self.resolveMutLocked(id) orelse return null;
            if (s.staged) |next| {
                s.staged = null;
                if (s.active) |prev_active| {
                    if (s.retiring) |older| {
                        forced_evict = older.frame;
                    }
                    s.retiring = .{
                        .frame = prev_active,
                        .window_id = window_id,
                        .retire_after_seq = present_seq,
                    };
                }
                s.active = next;
                s.active_gen = s.frame_gen;
            }
            if (s.active) |act| {
                out = .{ .frame = act, .frame_gen = s.active_gen };
            }
        }

        if (forced_evict) |f| f.invokeRelease();
        return out;
    }

    /// Called when the GPU finishes presenting frame `completed_seq` on `window_id`
    /// (e.g. Metal `addPresentedHandler` or GLES fence signal), releasing any
    /// superseded active frames whose final referencing frame has now scanned out.
    pub fn onFramePresented(self: *ExternalTextureRegistry, window_id: u32, completed_seq: u64) void {
        var stack_buf: [16]ExternalFrame = undefined;
        var stack_len: usize = 0;
        var extra: std.ArrayListUnmanaged(ExternalFrame) = .empty;
        defer extra.deinit(self.gpa);

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            for (self.slots.items) |*s| {
                if (s.retiring) |r| {
                    if (r.window_id == window_id and completed_seq >= r.retire_after_seq) {
                        if (stack_len < stack_buf.len) {
                            stack_buf[stack_len] = r.frame;
                            stack_len += 1;
                        } else {
                            extra.append(self.gpa, r.frame) catch r.frame.invokeRelease();
                        }
                        s.retiring = null;
                    }
                }
            }
        }

        for (stack_buf[0..stack_len]) |f| f.invokeRelease();
        for (extra.items) |f| f.invokeRelease();
    }

    fn resolveMutLocked(self: *ExternalTextureRegistry, id: ExternalStreamId) ?*Slot {
        const u = id.unpack() orelse return null;
        if (u.index >= self.slots.items.len) return null;
        const s = &self.slots.items[u.index];
        if (!s.alive or s.generation != u.generation) return null;
        return s;
    }

    fn resolveConstLocked(self: *const ExternalTextureRegistry, id: ExternalStreamId) ?*const Slot {
        const u = id.unpack() orelse return null;
        if (u.index >= self.slots.items.len) return null;
        const s = &self.slots.items[u.index];
        if (!s.alive or s.generation != u.generation) return null;
        return s;
    }
};

test "ExternalTextureRegistry latest-wins eviction, ABA generation safety, and present retirement" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tag_a: Entry = undefined,
        tag_b: Entry = undefined,
        tag_c: Entry = undefined,

        const Self = @This();

        const Entry = struct {
            parent: *Self,
            bit: u32,
        };

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const e: *Entry = @ptrCast(@alignCast(raw.?));
            e.parent.released_mask |= e.bit;
        }
    };

    var probe: Probe = .{};
    probe.tag_a = .{ .parent = &probe, .bit = 1 << 0 };
    probe.tag_b = .{ .parent = &probe, .bit = 1 << 1 };
    probe.tag_c = .{ .parent = &probe, .bit = 1 << 2 };

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const id1 = try reg.register();
    try std.testing.expectEqual(@as(u64, 0), reg.frameGen(id1));

    const dummy_px = [_]u8{ 0, 0, 0, 255 };
    const mkFrame = struct {
        fn make(px: []const u8, entry: *Probe.Entry) ExternalFrame {
            return .{
                .width = 1,
                .height = 1,
                .buffer = .{ .cpu = .{
                    .planes = .{ px, &.{} },
                    .strides = .{ 4, 0 },
                    .format = .rgba8,
                } },
                .release = Probe.onRelease,
                .release_ctx = entry,
            };
        }
    }.make;

    // Publish A then B before any present: A must be released immediately (latest-wins).
    try std.testing.expect(reg.publish(id1, mkFrame(&dummy_px, &probe.tag_a)));
    try std.testing.expectEqual(@as(u32, 0), probe.released_mask);
    try std.testing.expect(reg.publish(id1, mkFrame(&dummy_px, &probe.tag_b)));
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
    try std.testing.expectEqual(@as(u64, 2), reg.frameGen(id1));

    // Raster frame #10 acquires B -> B stays pinned while on screen.
    const acq1 = reg.acquireForPresent(id1, 1, 10).?;
    try std.testing.expectEqual(@as(u64, 2), acq1.frame_gen);
    reg.onFramePresented(1, 10);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    // Publish C, acquire on frame #11: B moves to retiring(win=1, seq=11) and releases only after win=1 present(11).
    try std.testing.expect(reg.publish(id1, mkFrame(&dummy_px, &probe.tag_c)));
    _ = reg.acquireForPresent(id1, 1, 11).?;
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
    reg.onFramePresented(2, 100);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
    reg.onFramePresented(1, 10);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
    reg.onFramePresented(1, 11);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), probe.released_mask);

    // Unregister releases active C and invalidates stale id1 via generation bump (ABA-safe).
    reg.unregister(id1);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2)), probe.released_mask);
    const id2 = try reg.register();
    try std.testing.expect(id1 != id2);

    probe.released_mask = 0;
    try std.testing.expect(!reg.publish(id1, mkFrame(&dummy_px, &probe.tag_a)));
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
}

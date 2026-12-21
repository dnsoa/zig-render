//! Renderer-agnostic external texture stream registry and OS buffer descriptors.
//!
//! Producers (camera capture, screen share, hardware video decoders, 3D views)
//! publish OS-level `PlatformBuffer` frames (`NV12`, `BGRA8`, or `RGBA8`) into a
//! generational stream slot. Superseded unpresented frames are released immediately
//! without back-pressuring the producer; presented frames remain pinned in a
//! bounded per-slot retiring queue (`MAX_RETIRING_PER_SLOT = 4`) keyed by
//! `(window_id, retire_after_seq)` until the GPU finishes scanning out.

const std = @import("std");
const builtin = @import("builtin");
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
    rgba8 = 0,
    bgra8 = 1,
    /// Bi-planar 4:2:0 8-bit (plane 0: Y R8, plane 1: UV RG8).
    nv12 = 2,
    /// Bi-planar 4:2:0 10-bit in high 10 bits of little-endian `u16` (plane 0: Y R16, plane 1: UV RG16).
    p010 = 3,
    /// Packed 64-bit IEEE-754 half-float `[4]f16` (`R16G16B16A16_SFLOAT`, 8 bytes/pixel).
    rgba16f = 4,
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
        /// Must equal `IOSurfaceGetID(surface)` for Metal import caching; `0` or mismatch bypasses and evicts.
        buffer_key: u64 = 0,
    },
    /// Windows DXGI NT shared `ID3D11Texture2D` handle (with optional `IDXGIKeyedMutex`).
    dxgi_shared: struct {
        handle: *anyopaque,
        keyed_mutex: bool = false,
        format: BufferFormat,
        buffer_key: u64 = 0,
    },
    /// Linux DRM/DMABUF multi-plane descriptor with format modifier.
    dmabuf: struct {
        fourcc: u32,
        modifier: u64,
        planes: [4]DmabufPlane = @splat(.{}),
        plane_count: u8,
        format: BufferFormat,
        buffer_key: u64 = 0,
        fence_fd: i32 = -1,
    },
    /// Android NDK `AHardwareBuffer*`.
    ahardware_buffer: struct {
        buffer: *anyopaque,
        format: BufferFormat,
        buffer_key: u64 = 0,
    },
};

/// Which OS buffers and formats the active backend adopts without a CPU copy.
pub const ImportCaps = packed struct(u8) {
    iosurface: bool = false,
    dxgi_shared: bool = false,
    dmabuf: bool = false,
    ahardware_buffer: bool = false,
    nv12: bool = false,
    p010: bool = false,
    rgba16f: bool = false,
    _pad: u1 = 0,

    pub const headless: ImportCaps = .{};
};

pub const ImportInfo = struct {
    caps: ImportCaps = .{},
    adapter_luid: ?[8]u8 = null,
    /// Linux `st_rdev` of the rendering DRM render node (`makedev(major, minor)`).
    drm_render_node_dev: ?u64 = null,
};

pub const IMPORT_CACHE_SLOTS: usize = 32;
pub const IMPORT_MAX_KEYS_PER_STREAM: usize = 4;
pub const IMPORT_TTL_NS: u64 = 500 * std.time.ns_per_ms;

pub const ImportKey = struct { stream: ExternalStreamId, buffer_key: u64 };

pub const ImportDesc = struct {
    width: u32,
    height: u32,
    format: BufferFormat,
    epoch: u64 = 0,
    tag: u64 = 0,
};

pub fn bufferKey(buf: PlatformBuffer) u64 {
    return switch (buf) {
        .iosurface => |b| b.buffer_key,
        .dxgi_shared => |b| b.buffer_key,
        .dmabuf => |b| b.buffer_key,
        .ahardware_buffer => |b| b.buffer_key,
        .cpu => 0,
    };
}

pub fn nowNs(reg: *const ExternalTextureRegistry) u64 {
    return @intCast(std.Io.Clock.awake.now(reg.io).nanoseconds);
}

/// Linux kernel `new_encode_dev`: matches `st_rdev` as reported by `statx` consumers.
pub fn makedev(major: u32, minor: u32) u64 {
    const lo: u64 = @as(u64, @intCast(minor & 0xff)) | (@as(u64, @intCast(major)) << 8);
    const hi: u64 = @as(u64, @intCast(minor & 0xffffff00)) << 12;
    return lo | hi;
}

/// Consumers only borrow `dmabuf.fence_fd`; import entry points take ownership, so always hand them a `dup`.
pub fn dupBorrowedFd(fd: i32) ?i32 {
    if (comptime builtin.target.os.tag != .linux) return null;
    if (fd < 0) return null;
    const rc = std.os.linux.dup(@intCast(fd));
    if (@as(isize, @bitCast(rc)) < 0) return null;
    return @intCast(rc);
}

pub fn closeFd(fd: i32) void {
    if (comptime builtin.target.os.tag == .linux) {
        if (fd >= 0) _ = std.os.linux.close(@intCast(fd));
    }
}

/// Consumer-side cache of imported hardware handles keyed by `(stream_id, buffer_key)` with
/// wall-clock TTL, per-stream key cap, downgrade flush, and stream-liveness/device-epoch eviction.
pub fn ImportCache(comptime H: type) type {
    return struct {
        const Self = @This();

        pub const Entry = struct { key: ImportKey, desc: ImportDesc, last_hit_ns: u64, handle: H };

        pub const Evicted = struct {
            items: [IMPORT_CACHE_SLOTS]H = undefined,
            len: usize = 0,

            pub fn slice(self: *const Evicted) []const H {
                return self.items[0..self.len];
            }
        };

        slots: [IMPORT_CACHE_SLOTS]?Entry = @splat(null),
        evictions: u64 = 0,

        pub fn count(self: *const Self) usize {
            var n: usize = 0;
            for (self.slots) |s| {
                if (s != null) n += 1;
            }
            return n;
        }

        pub fn lookup(self: *Self, key: ImportKey, desc: ImportDesc, now_ns: u64) ?*Entry {
            for (&self.slots) |*s| {
                if (s.* == null) continue;
                const e = &s.*.?;
                if (@backingInt(e.key.stream) != @backingInt(key.stream) or e.key.buffer_key != key.buffer_key) continue;
                if (e.desc.width != desc.width or e.desc.height != desc.height or e.desc.format != desc.format or
                    e.desc.epoch != desc.epoch or e.desc.tag != desc.tag) continue;
                e.last_hit_ns = now_ns;
                return e;
            }
            return null;
        }

        pub fn insert(self: *Self, entry: Entry, evicted: *Evicted) void {
            // Replace any existing slot for the same `(stream, buffer_key)` so differing
            // `desc.tag` values do not duplicate entries and churn the per-stream cap.
            for (self.slots, 0..) |s, i| {
                if (s != null and @backingInt(s.?.key.stream) == @backingInt(entry.key.stream) and
                    s.?.key.buffer_key == entry.key.buffer_key)
                {
                    self.evictAt(i, evicted);
                }
            }
            while (self.streamCount(entry.key.stream) >= IMPORT_MAX_KEYS_PER_STREAM) {
                self.evictAt(self.lruIndex(entry.key.stream).?, evicted);
            }
            var free: ?usize = null;
            for (self.slots, 0..) |s, i| {
                if (s == null) {
                    free = i;
                    break;
                }
            }
            if (free == null) free = self.lruIndex(null).?;
            if (self.slots[free.?] != null) self.evictAt(free.?, evicted);
            self.slots[free.?] = entry;
        }

        pub fn dropStream(self: *Self, stream: ExternalStreamId, evicted: *Evicted) void {
            for (self.slots, 0..) |s, i| {
                if (s != null and @backingInt(s.?.key.stream) == @backingInt(stream)) self.evictAt(i, evicted);
            }
        }

        pub fn dropAll(self: *Self, evicted: *Evicted) void {
            for (self.slots, 0..) |s, i| {
                if (s != null) self.evictAt(i, evicted);
            }
        }

        /// Rules A and C: TTL expiry and dead stream / stale device epoch.
        pub fn sweep(self: *Self, reg: *ExternalTextureRegistry, epoch: u64, now_ns: u64, evicted: *Evicted) void {
            for (self.slots, 0..) |s, i| {
                const e = s orelse continue;
                if (e.desc.epoch != epoch or now_ns -| e.last_hit_ns > IMPORT_TTL_NS or
                    !reg.isStreamAlive(e.key.stream))
                {
                    self.evictAt(i, evicted);
                }
            }
        }

        /// Rule B: `.cpu` / `buffer_key == 0` frames and geometry changes flush the whole stream.
        pub fn beginFrame(self: *Self, stream: ExternalStreamId, frame: ExternalFrame, epoch: u64, evicted: *Evicted) ?ImportKey {
            const bk = bufferKey(frame.buffer);
            if (frame.buffer == .cpu or bk == 0 or stream == .invalid) {
                self.dropStream(stream, evicted);
                return null;
            }
            const fmt: BufferFormat = switch (frame.buffer) {
                .iosurface => |b| b.format,
                .dxgi_shared => |b| b.format,
                .dmabuf => |b| b.format,
                .ahardware_buffer => |b| b.format,
                .cpu => |b| b.format,
            };
            for (self.slots) |s| {
                const e = s orelse continue;
                if (@backingInt(e.key.stream) != @backingInt(stream)) continue;
                if (e.desc.width != frame.width or e.desc.height != frame.height or e.desc.format != fmt or e.desc.epoch != epoch) {
                    self.dropStream(stream, evicted);
                    break;
                }
            }
            return .{ .stream = stream, .buffer_key = bk };
        }

        fn streamCount(self: *const Self, stream: ExternalStreamId) usize {
            var n: usize = 0;
            for (self.slots) |s| {
                if (s != null and @backingInt(s.?.key.stream) == @backingInt(stream)) n += 1;
            }
            return n;
        }

        fn lruIndex(self: *const Self, stream: ?ExternalStreamId) ?usize {
            var best: ?usize = null;
            for (self.slots, 0..) |s, i| {
                const e = s orelse continue;
                if (stream) |st| {
                    if (@backingInt(e.key.stream) != @backingInt(st)) continue;
                }
                if (best == null or e.last_hit_ns < self.slots[best.?].?.last_hit_ns) best = i;
            }
            return best;
        }

        fn evictAt(self: *Self, idx: usize, evicted: *Evicted) void {
            evicted.items[evicted.len] = self.slots[idx].?.handle;
            evicted.len += 1;
            self.slots[idx] = null;
            self.evictions += 1;
        }
    };
}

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

pub const MAX_RETIRING_PER_SLOT: usize = 4;

/// Thread-safe external texture registry with latest-wins publishing and bounded
/// multi-slot in-flight retirement tied to per-window GPU presentation sequence numbers.
pub const ExternalTextureRegistry = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    slots: std.ArrayListUnmanaged(Slot) = .empty,
    free_list: std.ArrayListUnmanaged(u32) = .empty,
    debug_active_producers: if (std.debug.runtime_safety) std.atomic.Value(u32) else void =
        if (std.debug.runtime_safety) .init(0) else {},

    const RetiringFrame = struct {
        frame: ExternalFrame,
        window_id: u32,
        retire_after_seq: u64,
    };

    const Slot = struct {
        generation: u32 = 1,
        alive: bool = false,
        zombie: bool = false,
        frame_gen: u64 = 0,
        staged: ?ExternalFrame = null,
        active: ?ExternalFrame = null,
        active_gen: u64 = 0,
        active_seq: u64 = 0,
        active_single_window: u32 = 0,
        active_multi_window: bool = false,
        dmabuf_rejected: std.atomic.Value(bool) = .init(false),
        retiring: [MAX_RETIRING_PER_SLOT]RetiringFrame = undefined,
        retiring_len: u8 = 0,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io) ExternalTextureRegistry {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn debugAcquireProducer(self: *ExternalTextureRegistry) void {
        if (comptime std.debug.runtime_safety) {
            _ = self.debug_active_producers.fetchAdd(1, .acq_rel);
        }
    }

    pub fn debugReleaseProducer(self: *ExternalTextureRegistry) void {
        if (comptime std.debug.runtime_safety) {
            const prev = self.debug_active_producers.fetchSub(1, .acq_rel);
            std.debug.assert(prev > 0);
        }
    }

    pub fn deinit(self: *ExternalTextureRegistry) void {
        if (comptime std.debug.runtime_safety) {
            std.debug.assert(self.debug_active_producers.load(.acquire) == 0);
        }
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
            for (s.retiring[0..s.retiring_len]) |r| {
                to_release.append(self.gpa, r.frame) catch r.frame.invokeRelease();
            }
            s.retiring_len = 0;
            s.alive = false;
            s.zombie = false;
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
            s.zombie = false;
            s.frame_gen = 0;
            s.staged = null;
            s.active = null;
            s.active_gen = 0;
            s.active_seq = 0;
            s.active_single_window = 0;
            s.active_multi_window = false;
            s.dmabuf_rejected.store(false, .release);
            s.retiring_len = 0;
            return ExternalStreamId.pack(idx, s.generation);
        }

        const idx: u32 = @intCast(self.slots.items.len);
        // Pre-reserve free_list so slot recycling in unregister/onFramePresented never allocates.
        try self.free_list.ensureTotalCapacity(self.gpa, self.slots.items.len + 1);
        try self.slots.append(self.gpa, .{
            .generation = 1,
            .alive = true,
        });
        return ExternalStreamId.pack(idx, 1);
    }

    pub fn isStreamAlive(self: *ExternalTextureRegistry, id: ExternalStreamId) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.resolveConstLocked(id) != null;
    }

    /// Flags that the active backend rejected a `.dmabuf` import for `id` so the producer
    /// can downgrade to shared memory without interrupting playback.
    pub fn markDmabufRejected(self: *ExternalTextureRegistry, id: ExternalStreamId) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = self.resolveMutLocked(id) orelse return;
        s.dmabuf_rejected.store(true, .release);
    }

    pub fn isDmabufRejected(self: *ExternalTextureRegistry, id: ExternalStreamId) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = self.resolveConstLocked(id) orelse return false;
        return s.dmabuf_rejected.load(.acquire);
    }

    pub fn unregister(self: *ExternalTextureRegistry, id: ExternalStreamId) void {
        var release_buf: [2]ExternalFrame = undefined;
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
            s.alive = false;
            s.generation = if (s.generation == std.math.maxInt(u32)) 1 else s.generation + 1;
            if (s.active == null and s.retiring_len == 0) {
                s.zombie = false;
                const unpacked = id.unpack().?;
                self.free_list.appendAssumeCapacity(unpacked.index);
            } else {
                s.zombie = true;
            }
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
    /// Up to `MAX_RETIRING_PER_SLOT` in-flight frames are tracked concurrently to support
    /// multi-buffered GPU pipelines and multi-window consumers without premature eviction.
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
                    if (s.retiring_len >= MAX_RETIRING_PER_SLOT) {
                        // Overflow guard: evict the oldest retiring entry only if queue is full.
                        forced_evict = s.retiring[0].frame;
                        var j: usize = 1;
                        while (j < s.retiring_len) : (j += 1) {
                            s.retiring[j - 1] = s.retiring[j];
                        }
                        s.retiring_len -= 1;
                    }
                    s.retiring[s.retiring_len] = .{
                        .frame = prev_active,
                        .window_id = window_id,
                        .retire_after_seq = present_seq,
                    };
                    s.retiring_len += 1;
                }
                s.active = next;
                s.active_gen = s.frame_gen;
                s.active_seq = present_seq;
                s.active_single_window = window_id;
                s.active_multi_window = false;
            } else if (s.active != null) {
                s.active_seq = @max(s.active_seq, present_seq);
                if (!s.active_multi_window and s.active_single_window != window_id) {
                    s.active_multi_window = true;
                    s.active_single_window = 0;
                }
            }
            if (s.active) |act| {
                out = .{ .frame = act, .frame_gen = s.active_gen };
            }
        }

        if (forced_evict) |f| f.invokeRelease();
        return out;
    }

    fn pushReleaseFrame(
        gpa: std.mem.Allocator,
        sbuf: *[16]ExternalFrame,
        slen: *usize,
        ext_list: *std.ArrayListUnmanaged(ExternalFrame),
        f: ExternalFrame,
    ) void {
        if (slen.* < sbuf.len) {
            sbuf[slen.*] = f;
            slen.* += 1;
        } else {
            ext_list.append(gpa, f) catch f.invokeRelease();
        }
    }

    /// Called when the GPU finishes presenting frame `completed_seq` on `window_id`
    /// (e.g. Metal `addPresentedHandler` or GLES/Vulkan fence signal), releasing any
    /// superseded active frames whose final referencing frame has now scanned out.
    pub fn onFramePresented(self: *ExternalTextureRegistry, window_id: u32, completed_seq: u64) void {
        var stack_buf: [16]ExternalFrame = undefined;
        var stack_len: usize = 0;
        var extra: std.ArrayListUnmanaged(ExternalFrame) = .empty;
        defer extra.deinit(self.gpa);

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            for (self.slots.items, 0..) |*s, idx| {
                var write_idx: usize = 0;
                var read_idx: usize = 0;
                while (read_idx < s.retiring_len) : (read_idx += 1) {
                    const r = s.retiring[read_idx];
                    if (r.window_id == window_id and completed_seq >= r.retire_after_seq) {
                        pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, r.frame);
                    } else {
                        s.retiring[write_idx] = r;
                        write_idx += 1;
                    }
                }
                s.retiring_len = @intCast(write_idx);

                if (s.zombie) {
                    if (s.active) |act| {
                        // Single-window zombies match the per-window retiring contract; multi-window
                        // zombies require a strictly newer global seq so same-seq siblings finish first.
                        const can_release = if (s.active_multi_window)
                            completed_seq > s.active_seq
                        else
                            s.active_single_window == window_id and completed_seq >= s.active_seq;
                        if (can_release) {
                            pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, act);
                            s.active = null;
                            s.active_gen = 0;
                            s.active_seq = 0;
                            s.active_single_window = 0;
                            s.active_multi_window = false;
                        }
                    }
                    if (s.active == null and s.retiring_len == 0) {
                        s.zombie = false;
                        self.free_list.appendAssumeCapacity(@intCast(idx));
                    }
                }
            }
        }

        for (stack_buf[0..stack_len]) |f| f.invokeRelease();
        for (extra.items) |f| f.invokeRelease();
    }

    /// Release all retiring in-flight frames bound to `window_id` immediately
    /// (called on surface/swapchain destruction or window teardown).
    pub fn releaseWindowInFlight(self: *ExternalTextureRegistry, window_id: u32) void {
        var stack_buf: [16]ExternalFrame = undefined;
        var stack_len: usize = 0;
        var extra: std.ArrayListUnmanaged(ExternalFrame) = .empty;
        defer extra.deinit(self.gpa);

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            for (self.slots.items, 0..) |*s, idx| {
                var write_idx: usize = 0;
                var read_idx: usize = 0;
                while (read_idx < s.retiring_len) : (read_idx += 1) {
                    const r = s.retiring[read_idx];
                    if (r.window_id == window_id) {
                        pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, r.frame);
                    } else {
                        s.retiring[write_idx] = r;
                        write_idx += 1;
                    }
                }
                s.retiring_len = @intCast(write_idx);

                if (s.zombie) {
                    if (s.active) |act| {
                        if (!s.active_multi_window and s.active_single_window == window_id) {
                            pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, act);
                            s.active = null;
                            s.active_gen = 0;
                            s.active_seq = 0;
                            s.active_single_window = 0;
                            s.active_multi_window = false;
                        }
                    }
                    if (s.active == null and s.retiring_len == 0) {
                        s.zombie = false;
                        self.free_list.appendAssumeCapacity(@intCast(idx));
                    }
                }
            }
        }

        for (stack_buf[0..stack_len]) |f| f.invokeRelease();
        for (extra.items) |f| f.invokeRelease();
    }

    /// Release all retiring in-flight frames across every window; when `drop_active_gpu_handles`
    /// is true (e.g. after GPU DeviceLost recovery), also drop staged/active frames backed by
    /// device-bound GPU handles (`.dxgi_shared`, `.dmabuf`, `.ahardware_buffer`, `.iosurface`)
    /// while preserving `.cpu` RAM frames.
    pub fn resetAllInFlight(self: *ExternalTextureRegistry, drop_active_gpu_handles: bool) void {
        var stack_buf: [16]ExternalFrame = undefined;
        var stack_len: usize = 0;
        var extra: std.ArrayListUnmanaged(ExternalFrame) = .empty;
        defer extra.deinit(self.gpa);

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            for (self.slots.items, 0..) |*s, idx| {
                for (s.retiring[0..s.retiring_len]) |r| {
                    pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, r.frame);
                }
                s.retiring_len = 0;

                if (s.zombie) {
                    if (s.active) |act| {
                        pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, act);
                        s.active = null;
                        s.active_gen = 0;
                        s.active_seq = 0;
                        s.active_single_window = 0;
                        s.active_multi_window = false;
                    }
                    s.zombie = false;
                    self.free_list.appendAssumeCapacity(@intCast(idx));
                    continue;
                }

                if (drop_active_gpu_handles) {
                    if (s.active) |act| {
                        if (act.buffer != .cpu) {
                            pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, act);
                            s.active = null;
                            s.active_gen = 0;
                            s.active_seq = 0;
                            s.active_single_window = 0;
                            s.active_multi_window = false;
                        }
                    }
                    if (s.staged) |stg| {
                        if (stg.buffer != .cpu) {
                            pushReleaseFrame(self.gpa, &stack_buf, &stack_len, &extra, stg);
                            s.staged = null;
                        }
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

test "ExternalTextureRegistry latest-wins eviction, ABA generation safety, and multi-in-flight retirement" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tag_a: Entry = undefined,
        tag_b: Entry = undefined,
        tag_c: Entry = undefined,
        tag_d: Entry = undefined,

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
    probe.tag_d = .{ .parent = &probe, .bit = 1 << 3 };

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

    // Double-buffered in-flight test: publish C (seq 11) and D (seq 12) before seq 11 finishes.
    // Neither B nor C should be prematurely force-evicted while in-flight.
    try std.testing.expect(reg.publish(id1, mkFrame(&dummy_px, &probe.tag_c)));
    _ = reg.acquireForPresent(id1, 1, 11).?;
    try std.testing.expect(reg.publish(id1, mkFrame(&dummy_px, &probe.tag_d)));
    _ = reg.acquireForPresent(id1, 1, 12).?;
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    // Unrelated window or older seq must not retire B or C.
    reg.onFramePresented(2, 100);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
    reg.onFramePresented(1, 10);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    // Completing seq 11 retires B only; completing seq 12 retires C.
    reg.onFramePresented(1, 11);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), probe.released_mask);
    reg.onFramePresented(1, 12);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2)), probe.released_mask);

    // Unregister keeps active D in zombie state until seq 12 finishes presenting, and
    // invalidates stale id1 immediately via generation bump (ABA-safe).
    reg.unregister(id1);
    try std.testing.expect(!reg.isStreamAlive(id1));
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2)), probe.released_mask);
    reg.onFramePresented(1, 12);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)), probe.released_mask);
    const id2 = try reg.register();
    try std.testing.expect(id1 != id2);
    try std.testing.expectEqual(id1.unpack().?.index, id2.unpack().?.index);

    probe.released_mask = 0;
    try std.testing.expect(!reg.publish(id1, mkFrame(&dummy_px, &probe.tag_a)));
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);
}

test "P3: ExternalTextureRegistry releaseWindowInFlight and resetAllInFlight release retiring and GPU active frames without leaks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tags: [5]Entry = undefined,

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
    for (&probe.tags, 0..) |*t, i| {
        t.* = .{ .parent = &probe, .bit = @as(u32, 1) << @intCast(i) };
    }

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const s_cpu = try reg.register();
    const s_gpu = try reg.register();
    const dummy_px = [_]u8{ 0, 0, 0, 255 };

    // CPU stream: retiring on win 1 + retiring on win 2 + active CPU frame.
    try std.testing.expect(reg.publish(s_cpu, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[0],
    }));
    _ = reg.acquireForPresent(s_cpu, 1, 1).?;
    try std.testing.expect(reg.publish(s_cpu, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[1],
    }));
    _ = reg.acquireForPresent(s_cpu, 1, 2).?;
    try std.testing.expect(reg.publish(s_cpu, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[2],
    }));
    _ = reg.acquireForPresent(s_cpu, 2, 1).?;

    // GPU handle stream: retiring + active iosurface handle.
    try std.testing.expect(reg.publish(s_gpu, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .iosurface = .{ .surface = @ptrFromInt(0x1000), .format = .nv12 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[3],
    }));
    _ = reg.acquireForPresent(s_gpu, 1, 1).?;
    try std.testing.expect(reg.publish(s_gpu, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .iosurface = .{ .surface = @ptrFromInt(0x2000), .format = .nv12 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[4],
    }));
    _ = reg.acquireForPresent(s_gpu, 1, 2).?;

    // Releasing window 1 drops tags[0] and tags[3], leaving window 2 retiring (tags[1]) and actives intact.
    reg.releaseWindowInFlight(1);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 3)), probe.released_mask);

    // resetAllInFlight(true) drops window 2 retiring (tags[1]) and GPU active (tags[4]), keeping CPU active (tags[2]).
    reg.resetAllInFlight(true);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)), probe.released_mask);
}

test "ExternalTextureRegistry zombie active retirement by frame_seq and ABA slot recycling" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tags: [3]Entry = undefined,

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
    for (&probe.tags, 0..) |*t, i| {
        t.* = .{ .parent = &probe, .bit = @as(u32, 1) << @intCast(i) };
    }

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const id1 = try reg.register();
    try std.testing.expect(reg.isStreamAlive(id1));

    const dummy_px = [_]u8{ 0, 0, 0, 255 };
    const mkCpu = struct {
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

    try std.testing.expect(reg.publish(id1, mkCpu(&dummy_px, &probe.tags[0])));
    _ = reg.acquireForPresent(id1, 1, 5).?;
    // Stage a newer unconsumed frame to verify unregister drops staged immediately but retains active.
    try std.testing.expect(reg.publish(id1, mkCpu(&dummy_px, &probe.tags[1])));

    reg.unregister(id1);
    try std.testing.expect(!reg.isStreamAlive(id1));
    try std.testing.expectEqual(@as(u32, 1 << 1), probe.released_mask);

    // Completing seq 4 must not release active (acquired at seq 5).
    reg.onFramePresented(1, 4);
    try std.testing.expectEqual(@as(u32, 1 << 1), probe.released_mask);

    // While zombie, a new register must allocate a distinct slot rather than clobbering slot 0.
    const id_other = try reg.register();
    try std.testing.expect(id_other.unpack().?.index != id1.unpack().?.index);
    reg.unregister(id_other);

    // Completing seq 5 retires zombie active and returns slot 0 to free_list.
    reg.onFramePresented(1, 5);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), probe.released_mask);

    // Next register picks up the freed slot (slot 1 or slot 0 depending on LIFO); drain free_list to verify slot 0 reuse.
    const id_r1 = try reg.register();
    const id_r2 = try reg.register();
    const reused_slot0 = if (id_r1.unpack().?.index == id1.unpack().?.index) id_r1 else id_r2;
    try std.testing.expectEqual(id1.unpack().?.index, reused_slot0.unpack().?.index);
    try std.testing.expectEqual(id1.unpack().?.generation + 1, reused_slot0.unpack().?.generation);

    try std.testing.expect(!reg.isStreamAlive(id1));
    try std.testing.expect(!reg.publish(id1, mkCpu(&dummy_px, &probe.tags[2])));
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2)), probe.released_mask);
}

test "ExternalTextureRegistry full 4-slot retiring plus active survives unregister without overflow eviction" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tags: [6]Entry = undefined,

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
    for (&probe.tags, 0..) |*t, i| {
        t.* = .{ .parent = &probe, .bit = @as(u32, 1) << @intCast(i) };
    }

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const id = try reg.register();
    const dummy_px = [_]u8{ 0, 0, 0, 255 };
    const mkCpu = struct {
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

    // Fill 4 retiring entries (tags 0..3) and keep tags[4] as active.
    var i: u64 = 0;
    while (i < 5) : (i += 1) {
        try std.testing.expect(reg.publish(id, mkCpu(&dummy_px, &probe.tags[i])));
        _ = reg.acquireForPresent(id, 1, i + 1).?;
    }
    try std.testing.expectEqual(@as(u32, 0), probe.released_mask);

    // Stage tags[5]; unregister releases only tags[5] and leaves all 5 in-flight frames pinned.
    try std.testing.expect(reg.publish(id, mkCpu(&dummy_px, &probe.tags[5])));
    reg.unregister(id);
    try std.testing.expectEqual(@as(u32, 1 << 5), probe.released_mask);

    reg.onFramePresented(1, 2);
    try std.testing.expectEqual(@as(u32, (1 << 5) | (1 << 0)), probe.released_mask);

    reg.onFramePresented(1, 3);
    try std.testing.expectEqual(@as(u32, (1 << 5) | (1 << 0) | (1 << 1)), probe.released_mask);

    reg.onFramePresented(1, 4);
    try std.testing.expectEqual(@as(u32, (1 << 5) | (1 << 0) | (1 << 1) | (1 << 2)), probe.released_mask);

    // Completing seq 5 retires both retiring[3] (retire_after_seq=5) and active tags[4] (active_seq=5).
    reg.onFramePresented(1, 5);
    try std.testing.expectEqual(@as(u32, 0b111111), probe.released_mask);

    const id_reused = try reg.register();
    try std.testing.expectEqual(id.unpack().?.index, id_reused.unpack().?.index);
    try std.testing.expectEqual(id.unpack().?.generation + 1, id_reused.unpack().?.generation);
}

test "ExternalTextureRegistry multi-window shared zombie retirement and single-window close reclamation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released_mask: u32 = 0,
        tags: [2]Entry = undefined,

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
    probe.tags[0] = .{ .parent = &probe, .bit = 1 << 0 };
    probe.tags[1] = .{ .parent = &probe, .bit = 1 << 1 };

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const dummy_px = [_]u8{ 0, 0, 0, 255 };

    // Case 1: dual-window shared stream (seq 10 on win 1, seq 11 on win 2).
    const id_shared = try reg.register();
    try std.testing.expect(reg.publish(id_shared, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[0],
    }));
    _ = reg.acquireForPresent(id_shared, 1, 10).?;
    _ = reg.acquireForPresent(id_shared, 2, 11).?;
    reg.unregister(id_shared);

    // Closing window 1 must not release active because window 2 still sampled it.
    reg.releaseWindowInFlight(1);
    try std.testing.expectEqual(@as(u32, 0), probe.released_mask);

    // seq 10 < active_seq 11 -> still pinned.
    reg.onFramePresented(1, 10);
    try std.testing.expectEqual(@as(u32, 0), probe.released_mask);

    // Same seq 11 on a multi-window stream stays pinned until a strictly newer seq completes.
    reg.onFramePresented(2, 11);
    try std.testing.expectEqual(@as(u32, 0), probe.released_mask);

    // seq 12 > active_seq 11 -> released and slot returned to free_list.
    reg.onFramePresented(2, 12);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    // Case 2: single-window exclusive stream -> releaseWindowInFlight reclaims immediately.
    const id_single = try reg.register();
    try std.testing.expectEqual(id_shared.unpack().?.index, id_single.unpack().?.index);
    try std.testing.expect(reg.publish(id_single, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe.tags[1],
    }));
    _ = reg.acquireForPresent(id_single, 7, 20).?;
    reg.unregister(id_single);

    // Another window presenting the same seq must not release a single-window zombie active frame.
    reg.onFramePresented(8, 20);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    reg.releaseWindowInFlight(8);
    try std.testing.expectEqual(@as(u32, 1 << 0), probe.released_mask);

    reg.releaseWindowInFlight(7);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), probe.released_mask);

    const id_reused = try reg.register();
    try std.testing.expectEqual(id_single.unpack().?.index, id_reused.unpack().?.index);
    try std.testing.expectEqual(id_single.unpack().?.generation + 1, id_reused.unpack().?.generation);
}

test "ExternalTextureRegistry concurrent producer/consumer unregister stress test" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const FrameTracker = struct {
        const magic_expected: u64 = 0xCAFE_BABE_1234_5678;

        const Ctx = struct {
            magic: u64 = magic_expected,
            released: *std.atomic.Value(u64),
            gpa: std.mem.Allocator,
        };

        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const ctx: *Ctx = @ptrCast(@alignCast(raw.?));
            std.debug.assert(ctx.magic == magic_expected);
            ctx.magic = 0;
            _ = ctx.released.fetchAdd(1, .acq_rel);
            ctx.gpa.destroy(ctx);
        }
    };

    const Shared = struct {
        reg: *ExternalTextureRegistry,
        current_id: std.atomic.Value(u64),
        stop: std.atomic.Value(bool) = .init(false),
        published: std.atomic.Value(u64) = .init(0),
        released: std.atomic.Value(u64) = .init(0),
        gpa: std.mem.Allocator,
    };

    const Producer = struct {
        fn run(shared: *Shared) void {
            shared.reg.debugAcquireProducer();
            defer shared.reg.debugReleaseProducer();
            const dummy_px = [_]u8{ 0, 0, 0, 255 };
            var i: usize = 0;
            while (!shared.stop.load(.acquire) and i < 400) : (i += 1) {
                const raw_id = shared.current_id.load(.acquire);
                const id: ExternalStreamId = @fromBackingInt(raw_id);
                const ctx = shared.gpa.create(FrameTracker.Ctx) catch continue;
                ctx.* = .{
                    .released = &shared.released,
                    .gpa = shared.gpa,
                };
                _ = shared.published.fetchAdd(1, .acq_rel);
                _ = shared.reg.publish(id, .{
                    .width = 1,
                    .height = 1,
                    .buffer = .{ .cpu = .{
                        .planes = .{ &dummy_px, &.{} },
                        .strides = .{ 4, 0 },
                        .format = .rgba8,
                    } },
                    .release = FrameTracker.onRelease,
                    .release_ctx = ctx,
                });
            }
        }
    };

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const init_id = try reg.register();
    var shared = Shared{
        .reg = &reg,
        .current_id = .init(@backingInt(init_id)),
        .gpa = gpa,
    };

    var t1 = try std.Thread.spawn(.{}, Producer.run, .{&shared});
    var t2 = try std.Thread.spawn(.{}, Producer.run, .{&shared});

    var seq: u64 = 1;
    while (seq <= 200) : (seq += 1) {
        const cur: ExternalStreamId = @fromBackingInt(shared.current_id.load(.acquire));
        _ = reg.acquireForPresent(cur, 1, seq);
        if (seq > 2) reg.onFramePresented(1, seq - 2);
        if (seq % 17 == 0) {
            reg.unregister(cur);
            const next_id = try reg.register();
            shared.current_id.store(@backingInt(next_id), .release);
        }
    }
    shared.stop.store(true, .release);

    t1.join();
    t2.join();

    const final_id: ExternalStreamId = @fromBackingInt(shared.current_id.load(.acquire));
    reg.unregister(final_id);
    reg.onFramePresented(1, seq + 10);

    try std.testing.expectEqual(shared.published.load(.acquire), shared.released.load(.acquire));
}

test "ExternalTextureRegistry OOM allocation failure zero-leak and ImportInfo/buffer_key defaults" {
    const io = std.testing.io;

    const OomCtx = struct {
        fn run(gpa: std.mem.Allocator, test_io: std.Io) !void {
            var reg = ExternalTextureRegistry.init(gpa, test_io);
            defer reg.deinit();
            const id = try reg.register();
            reg.unregister(id);
            const id2 = try reg.register();
            reg.unregister(id2);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, OomCtx.run, .{io});

    const info: ImportInfo = .{};
    try std.testing.expectEqual(ImportCaps.headless, info.caps);
    try std.testing.expectEqual(@as(?[8]u8, null), info.adapter_luid);

    const pb_iso: PlatformBuffer = .{ .iosurface = .{ .surface = @ptrFromInt(1), .format = .nv12 } };
    try std.testing.expectEqual(@as(u64, 0), pb_iso.iosurface.buffer_key);
    const pb_dxgi: PlatformBuffer = .{ .dxgi_shared = .{ .handle = @ptrFromInt(1), .format = .bgra8 } };
    try std.testing.expectEqual(@as(u64, 0), pb_dxgi.dxgi_shared.buffer_key);
    const pb_dma: PlatformBuffer = .{ .dmabuf = .{ .fourcc = 0, .modifier = 0, .plane_count = 1, .format = .nv12 } };
    try std.testing.expectEqual(@as(u64, 0), pb_dma.dmabuf.buffer_key);
    const pb_ahb: PlatformBuffer = .{ .ahardware_buffer = .{ .buffer = @ptrFromInt(1), .format = .rgba8 } };
    try std.testing.expectEqual(@as(u64, 0), pb_ahb.ahardware_buffer.buffer_key);
}

test "ExternalTextureRegistry unregister pins active when acquireForPresent used present_seq 0" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Probe = struct {
        released: bool = false,
        fn onRelease(raw: ?*anyopaque) callconv(.c) void {
            const p: *@This() = @ptrCast(@alignCast(raw.?));
            p.released = true;
        }
    };

    var probe: Probe = .{};
    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();

    const id = try reg.register();
    const dummy_px = [_]u8{ 0, 0, 0, 255 };
    try std.testing.expect(reg.publish(id, .{
        .width = 1,
        .height = 1,
        .buffer = .{ .cpu = .{ .planes = .{ &dummy_px, &.{} }, .strides = .{ 4, 0 }, .format = .rgba8 } },
        .release = Probe.onRelease,
        .release_ctx = &probe,
    }));
    _ = reg.acquireForPresent(id, 1, 0).?;

    reg.unregister(id);
    try std.testing.expect(!probe.released);

    reg.onFramePresented(1, 0);
    try std.testing.expect(probe.released);
}

test "ImportCache steady state: 4 rotating keys import exactly once, TTL flush, downgrade flush, unregister flush" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var reg = ExternalTextureRegistry.init(gpa, io);
    defer reg.deinit();
    const stream = try reg.register();

    const Harness = struct {
        cache: ImportCache(u64) = .{},
        imports: u64 = 0,
        freed: [64]u64 = @splat(0),
        freed_len: usize = 0,

        fn present(h: *@This(), r: *ExternalTextureRegistry, st: ExternalStreamId, frame: ExternalFrame, now_ns: u64) u64 {
            var evicted: ImportCache(u64).Evicted = .{};
            const key = h.cache.beginFrame(st, frame, 7, &evicted);
            h.release(&evicted);
            const handle: u64 = blk: {
                const k = key orelse {
                    h.imports += 1;
                    break :blk h.imports;
                };
                const desc = ImportDesc{ .width = frame.width, .height = frame.height, .format = .nv12, .epoch = 7 };
                if (h.cache.lookup(k, desc, now_ns)) |e| break :blk e.handle;
                h.imports += 1;
                h.cache.insert(.{ .key = k, .desc = desc, .last_hit_ns = now_ns, .handle = h.imports }, &evicted);
                break :blk h.imports;
            };
            h.release(&evicted);
            h.cache.sweep(r, 7, now_ns, &evicted);
            h.release(&evicted);
            return handle;
        }

        fn release(h: *@This(), evicted: *ImportCache(u64).Evicted) void {
            for (evicted.slice()) |hdl| {
                h.freed[h.freed_len] = hdl;
                h.freed_len += 1;
            }
            evicted.len = 0;
        }
    };
    var h = Harness{};
    const dmFrame = struct {
        fn make(key: u64, w: u32) ExternalFrame {
            return .{ .width = w, .height = w / 2, .buffer = .{ .dmabuf = .{
                .fourcc = 0,
                .modifier = 0,
                .plane_count = 1,
                .format = .nv12,
                .buffer_key = key,
            } } };
        }
    }.make;

    // 1. Steady state: frames 1..4 import, frames 5.. onwards are pure hits.
    var f: u64 = 0;
    var t: u64 = 1_000;
    while (f < 40) : (f += 1) {
        const key = 1 + f % 4;
        const got = h.present(&reg, stream, dmFrame(key, 1920), t);
        try std.testing.expectEqual(key, got);
        t += 41_666_667;
    }
    try std.testing.expectEqual(@as(u64, 4), h.imports);
    try std.testing.expectEqual(@as(u64, 0), h.cache.evictions);
    try std.testing.expectEqual(@as(usize, 0), h.freed_len);

    // 2. 24fps video (new slot every 41.67ms) under 120Hz unrelated UI presents (8.33ms sweeps, 20 per ring).
    h.imports = 0;
    const start_t = t;
    var presents: usize = 0;
    while (presents < 200) : (presents += 1) {
        // One 41.67ms video slot spans five 8.33ms UI presents, so each 20-present ring cycles all 4 slots.
        const slot = 1 + (presents / 5) % 4;
        _ = h.present(&reg, stream, dmFrame(slot, 1920), t);
        t = start_t + (presents + 1) * 8_333_333;
    }
    try std.testing.expectEqual(@as(u64, 0), h.imports);
    try std.testing.expectEqual(@as(u64, 0), h.cache.evictions);
    try std.testing.expectEqual(@as(u64, 4), h.cache.count());

    // 3. Resolution change flushes all 4 cached keys of the stream on the spot.
    _ = h.present(&reg, stream, dmFrame(1, 1280), t);
    try std.testing.expectEqual(@as(u64, 4), h.freed_len);
    try std.testing.expectEqual(@as(u64, 1), h.cache.count());

    // buffer_key == 0 (frozen compact frame) flushes the stream too.
    const cpu_px = [_]u8{ 0, 0, 0, 255 };
    _ = h.present(&reg, stream, .{ .width = 1, .height = 1, .buffer = .{ .cpu = .{ .planes = .{ &cpu_px, &.{} }, .strides = .{ 4, 0 } } } }, t);
    try std.testing.expectEqual(@as(usize, 5), h.freed_len);
    try std.testing.expectEqual(@as(u64, 0), h.cache.count());

    // 4. TTL: a key idle for > 500ms is evicted; unregister evicts immediately.
    _ = h.present(&reg, stream, dmFrame(7, 1920), t);
    var evicted: ImportCache(u64).Evicted = .{};
    h.cache.sweep(&reg, 7, t + 501 * std.time.ns_per_ms, &evicted);
    try std.testing.expectEqual(@as(usize, 1), evicted.len);
    try std.testing.expectEqual(@as(u64, 0), h.cache.count());

    _ = h.present(&reg, stream, dmFrame(8, 1920), t);
    evicted = .{};
    reg.unregister(stream);
    h.cache.sweep(&reg, 7, t, &evicted);
    try std.testing.expectEqual(@as(usize, 1), evicted.len);

    // Rule C: stale device epoch evicts even when the stream is alive.
    const s2 = try reg.register();
    _ = h.present(&reg, s2, dmFrame(9, 1920), t);
    evicted = .{};
    h.cache.sweep(&reg, 8, t, &evicted);
    try std.testing.expectEqual(@as(usize, 1), evicted.len);

    // Rule B is per-stream: another stream's downgrade leaves siblings intact.
    const s3 = try reg.register();
    const s4 = try reg.register();
    _ = h.present(&reg, s3, dmFrame(1, 1920), t);
    _ = h.present(&reg, s4, dmFrame(1, 1920), t);
    _ = h.present(&reg, s4, dmFrame(0, 1920), t);
    try std.testing.expectEqual(@as(u64, 1), h.cache.count());
}

test "ImportCache per-stream cap of 4 keys and global 32-slot LRU" {
    const io = std.testing.io;
    var reg = ExternalTextureRegistry.init(std.testing.allocator, io);
    defer reg.deinit();
    const a = try reg.register();
    const b = try reg.register();

    var cache = ImportCache(u32){};
    var evicted = ImportCache(u32).Evicted{};
    var desc = ImportDesc{ .width = 1, .height = 1, .format = .rgba8, .epoch = 1 };
    var k: u64 = 0;
    while (k < 5) : (k += 1) {
        cache.insert(.{ .key = .{ .stream = a, .buffer_key = k + 1 }, .desc = desc, .last_hit_ns = k, .handle = @as(u32, 1 << 31) | @as(u32, @intCast(k + 1)) }, &evicted);
    }
    try std.testing.expectEqual(@as(usize, 1), evicted.len);
    try std.testing.expectEqual(@as(u32, 1 << 31 | 1), evicted.slice()[0]);
    try std.testing.expectEqual(@as(u64, 4), cache.count());

    evicted = .{};
    desc.tag = 0;
    k = 0;
    while (k < 28) : (k += 1) {
        cache.insert(.{ .key = .{ .stream = b, .buffer_key = k + 100 }, .desc = desc, .last_hit_ns = 100 + k, .handle = @intCast(k + 100) }, &evicted);
    }
    // 28 more keys on stream b stay capped at 4 live; stream a untouched by the per-stream cap.
    try std.testing.expectEqual(@as(u64, 8), cache.count());
    try std.testing.expectEqual(@as(usize, 24), evicted.len);

    // Global 32-slot bound: 7 more full streams (36 new keys) push stream a's oldest entries out via LRU.
    evicted = .{};
    var s: u64 = 0;
    while (s < 7) : (s += 1) {
        const st = try reg.register();
        k = 0;
        while (k < 4) : (k += 1) {
            cache.insert(.{ .key = .{ .stream = st, .buffer_key = k + 1 }, .desc = desc, .last_hit_ns = 1000 + s * 10 + k, .handle = @intCast(200 + s * 4 + k) }, &evicted);
        }
    }
    try std.testing.expectEqual(@as(u64, 32), cache.count());
    try std.testing.expectEqual(@as(usize, 4), evicted.len);
    for (evicted.slice()) |hdl| try std.testing.expectEqual(@as(u32, 1), hdl >> 31);

    // Mismatched tag/format/epoch never hits.
    desc.tag = 5;
    evicted = .{};
    cache.dropAll(&evicted);
    try std.testing.expectEqual(@as(usize, 32), evicted.len);
    try std.testing.expectEqual(@as(u64, 0), cache.count());
    try std.testing.expect(cache.lookup(.{ .stream = a, .buffer_key = 2 }, desc, 0) == null);
}

test "ExternalTextureRegistry dmabuf_rejected flag is generation-isolated and resets on register" {
    const io = std.testing.io;
    var reg = ExternalTextureRegistry.init(std.testing.allocator, io);
    defer reg.deinit();

    const id1 = try reg.register();
    try std.testing.expect(!reg.isDmabufRejected(id1));
    reg.markDmabufRejected(id1);
    try std.testing.expect(reg.isDmabufRejected(id1));
    reg.markDmabufRejected(.invalid);
    try std.testing.expect(!reg.isDmabufRejected(.invalid));

    reg.unregister(id1);
    try std.testing.expect(!reg.isDmabufRejected(id1));

    const id2 = try reg.register();
    try std.testing.expectEqual(id1.unpack().?.index, id2.unpack().?.index);
    try std.testing.expect(!reg.isDmabufRejected(id2));
    try std.testing.expect(!reg.isDmabufRejected(id1));
    reg.markDmabufRejected(id2);
    try std.testing.expect(reg.isDmabufRejected(id2));
}

test "dupBorrowedFd duplicates without closing the producer-owned fence_fd" {
    if (comptime builtin.target.os.tag != .linux) return error.SkipZigTest;
    const fd: i32 = @intCast(std.os.linux.eventfd(0, 0));
    try std.testing.expect(fd >= 0);
    defer _ = std.os.linux.close(@intCast(fd));

    const dup_fd = dupBorrowedFd(fd) orelse return error.TestUnexpectedResult;
    try std.testing.expect(dup_fd != fd);
    try std.testing.expect(dupBorrowedFd(-1) == null);
    closeFd(dup_fd);
    // Original fd stays valid and usable after the consumer-side dup was closed.
    const val: u64 = 7;
    const w = std.os.linux.write(@intCast(fd), @ptrCast(&val), 8);
    try std.testing.expectEqual(@as(usize, 8), w);

    try std.testing.expectEqual(@as(u64, 0x10_e201), makedev(0xe2, 0x101));
    try std.testing.expectEqual(@as(u64, (226 << 8) | 0), makedev(226, 0));
}

test "dmabuf fence_fd and ImportInfo drm_render_node_dev default for source compatibility" {
    const pb_dma: PlatformBuffer = .{ .dmabuf = .{ .fourcc = 0, .modifier = 0, .plane_count = 1, .format = .nv12 } };
    try std.testing.expectEqual(@as(i32, -1), pb_dma.dmabuf.fence_fd);
    const info: ImportInfo = .{};
    try std.testing.expectEqual(@as(?u64, null), info.drm_render_node_dev);
}

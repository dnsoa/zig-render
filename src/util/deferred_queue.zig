//! Generic thread-safe, ref-counted deferred GPU resource destruction queue.
//!
//! Replaces hand-rolled spinlock graveyards (`GlTexGraveyard` / `VkTexGraveyard`)
//! with a blocking `std.Io.Mutex` so heap allocations never execute inside a
//! busy-wait spinlock, while remaining safe when handles outlive the owning Engine.

const std = @import("std");

pub fn DeferredDestroyQueue(
    comptime T: type,
    comptime Key: type,
    comptime keyOf: fn (T) Key,
) type {
    return struct {
        const Self = @This();

        gpa: std.mem.Allocator,
        io: std.Io,
        refs: std.atomic.Value(u32) = .init(1),
        mu: std.Io.Mutex = .init,
        alive: bool = true,
        live: std.ArrayListUnmanaged(T) = .empty,
        dead: std.ArrayListUnmanaged(T) = .empty,

        pub fn create(gpa: std.mem.Allocator, io: std.Io) !*Self {
            const q = try gpa.create(Self);
            q.* = .{ .gpa = gpa, .io = io };
            return q;
        }

        pub fn retain(self: *Self) *Self {
            _ = self.refs.fetchAdd(1, .monotonic);
            return self;
        }

        pub fn dropRef(self: *Self) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                const gpa = self.gpa;
                self.live.deinit(gpa);
                self.dead.deinit(gpa);
                gpa.destroy(self);
            }
        }

        /// Register a newly owned GPU handle. Pre-reserves capacity in `dead` so
        /// later `retireOwned` is infallible and cannot leak on OOM.
        pub fn trackOwned(self: *Self, item: T) bool {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (!self.alive) return false;
            self.dead.ensureTotalCapacity(self.gpa, self.live.items.len + self.dead.items.len + 1) catch return false;
            self.live.append(self.gpa, item) catch return false;
            return true;
        }

        /// Move a previously tracked handle from `live` to `dead` from any thread.
        pub fn retireOwned(self: *Self, key: Key) void {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (!self.alive) return;
            for (self.live.items, 0..) |item, idx| {
                if (keyOf(item) == key) {
                    const removed = self.live.swapRemove(idx);
                    self.dead.appendAssumeCapacity(removed);
                    return;
                }
            }
        }

        /// Drain all retired handles on the GPU thread outside the lock.
        pub fn drainDead(self: *Self, ctx: anytype, comptime destroyFn: fn (@TypeOf(ctx), *T) void) void {
            var batch: [32]T = undefined;
            while (true) {
                var n: usize = 0;
                self.mu.lockUncancelable(self.io);
                while (n < batch.len and self.dead.items.len > 0) {
                    batch[n] = self.dead.pop().?;
                    n += 1;
                }
                self.mu.unlock(self.io);
                if (n == 0) break;
                for (batch[0..n]) |*item| {
                    destroyFn(ctx, item);
                }
            }
        }

        /// Mark queue dead, destroy all live and dead handles outside the lock, and drop the engine's ref.
        pub fn shutdownAndDestroyAll(self: *Self, ctx: anytype, comptime destroyFn: fn (@TypeOf(ctx), *T) void) void {
            self.mu.lockUncancelable(self.io);
            self.alive = false;
            var live_local = self.live;
            self.live = .empty;
            var dead_local = self.dead;
            self.dead = .empty;
            self.mu.unlock(self.io);

            for (live_local.items) |*item| destroyFn(ctx, item);
            for (dead_local.items) |*item| destroyFn(ctx, item);
            live_local.deinit(self.gpa);
            dead_local.deinit(self.gpa);
            self.dropRef();
        }
    };
}

test "DeferredDestroyQueue tracks, retires, drains, and handles outliving refs without leaks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const IdKey = struct {
        fn of(v: u32) u32 {
            return v;
        }
    };
    const Queue = DeferredDestroyQueue(u32, u32, IdKey.of);

    const Counter = struct {
        destroyed_sum: u32 = 0,
        fn destroy(self: *@This(), item: *u32) void {
            self.destroyed_sum += item.*;
        }
    };

    var counter: Counter = .{};
    const q = try Queue.create(gpa, io);
    const extra_ref = q.retain();

    try std.testing.expect(q.trackOwned(10));
    try std.testing.expect(q.trackOwned(20));
    q.retireOwned(10);
    q.drainDead(&counter, Counter.destroy);
    try std.testing.expectEqual(@as(u32, 10), counter.destroyed_sum);

    q.shutdownAndDestroyAll(&counter, Counter.destroy);
    try std.testing.expectEqual(@as(u32, 30), counter.destroyed_sum);

    // Retiring after shutdown is a safe no-op; dropping final ref frees the queue.
    extra_ref.retireOwned(20);
    extra_ref.dropRef();
}

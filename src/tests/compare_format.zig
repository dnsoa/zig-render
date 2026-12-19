//! Pure-Zig binary capture format and pixel diff metrics for Impeller vs Native parity tests.

const std = @import("std");

pub const MAGIC = "ZRCMP002";

pub const SceneCapture = struct {
    name: []const u8,
    width: u32,
    height: u32,
    extra_meta: [4]f32 = .{ 0, 0, 0, 0 },
    rgba: []const u8,
};

pub const BenchCapture = struct {
    name: []const u8,
    iters: u32,
    total_ns: u64,

    pub fn usPerOp(self: BenchCapture) f64 {
        const denom: f64 = @floatFromInt(@max(self.iters, 1));
        return @as(f64, @floatFromInt(self.total_ns)) / denom / 1000.0;
    }
};

pub const MemCapture = struct {
    name: []const u8,
    idle_0fps_bytes: u64,
    peak_bytes: u64,
    steady_bytes: u64,
};

pub const OwnedCapture = struct {
    raw: []u8,
    backend_name: []const u8,
    scenes: []SceneCapture,
    benches: []BenchCapture,
    mems: []MemCapture,

    pub fn deinit(self: *OwnedCapture, gpa: std.mem.Allocator) void {
        gpa.free(self.scenes);
        gpa.free(self.benches);
        gpa.free(self.mems);
        gpa.free(self.raw);
        self.* = undefined;
    }
};

pub const ImageDiff = struct {
    max_abs_diff: u8,
    mae: f64,
    rmse: f64,
    pct_within_4: f64,
    pct_within_16: f64,
    ink_pixels_a: u64,
    ink_pixels_b: u64,
};

fn appendInt(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime T: type, value: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, value, .little);
    try out.appendSlice(gpa, &buf);
}

fn appendF32(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), value: f32) !void {
    try appendInt(gpa, out, u32, @bitCast(value));
}

fn appendBytes(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bytes: []const u8) !void {
    if (bytes.len > std.math.maxInt(u32)) return error.InvalidCapture;
    try appendInt(gpa, out, u32, @intCast(bytes.len));
    try out.appendSlice(gpa, bytes);
}

pub fn encodeCapture(
    gpa: std.mem.Allocator,
    backend_name: []const u8,
    scenes: []const SceneCapture,
    benches: []const BenchCapture,
    mems: []const MemCapture,
) ![]u8 {
    if (scenes.len > std.math.maxInt(u32) or benches.len > std.math.maxInt(u32) or mems.len > std.math.maxInt(u32)) {
        return error.InvalidCapture;
    }
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, MAGIC);
    try appendBytes(gpa, &out, backend_name);
    try appendInt(gpa, &out, u32, @intCast(scenes.len));
    try appendInt(gpa, &out, u32, @intCast(benches.len));
    try appendInt(gpa, &out, u32, @intCast(mems.len));

    for (scenes) |sc| {
        const expected_len = @as(usize, sc.width) * @as(usize, sc.height) * 4;
        if (sc.rgba.len != expected_len) return error.InvalidCapture;
        try appendBytes(gpa, &out, sc.name);
        try appendInt(gpa, &out, u32, sc.width);
        try appendInt(gpa, &out, u32, sc.height);
        for (sc.extra_meta) |m| try appendF32(gpa, &out, m);
        try appendBytes(gpa, &out, sc.rgba);
    }

    for (benches) |b| {
        try appendBytes(gpa, &out, b.name);
        try appendInt(gpa, &out, u32, b.iters);
        try appendInt(gpa, &out, u64, b.total_ns);
    }

    for (mems) |m| {
        try appendBytes(gpa, &out, m.name);
        try appendInt(gpa, &out, u64, m.idle_0fps_bytes);
        try appendInt(gpa, &out, u64, m.peak_bytes);
        try appendInt(gpa, &out, u64, m.steady_bytes);
    }

    return out.toOwnedSlice(gpa);
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readExact(self: *Reader, n: usize) ![]const u8 {
        if (n > self.data.len - self.pos) return error.InvalidCapture;
        const s = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    fn readInt(self: *Reader, comptime T: type) !T {
        const bytes = try self.readExact(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *Reader) !f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readBytes(self: *Reader) ![]const u8 {
        const len = try self.readInt(u32);
        return self.readExact(len);
    }
};

pub fn decodeCapture(gpa: std.mem.Allocator, raw: []u8) !OwnedCapture {
    var r = Reader{ .data = raw };
    const magic = try r.readExact(MAGIC.len);
    if (!std.mem.eql(u8, magic, MAGIC)) return error.InvalidCapture;

    const backend_name = try r.readBytes();
    const scene_count = try r.readInt(u32);
    const bench_count = try r.readInt(u32);
    const mem_count = try r.readInt(u32);

    const scenes = try gpa.alloc(SceneCapture, scene_count);
    errdefer gpa.free(scenes);
    const benches = try gpa.alloc(BenchCapture, bench_count);
    errdefer gpa.free(benches);
    const mems = try gpa.alloc(MemCapture, mem_count);
    errdefer gpa.free(mems);

    for (scenes) |*sc| {
        const name = try r.readBytes();
        const width = try r.readInt(u32);
        const height = try r.readInt(u32);
        var meta: [4]f32 = undefined;
        for (&meta) |*m| m.* = try r.readF32();
        const rgba = try r.readBytes();
        const expected_len = std.math.mul(usize, std.math.mul(usize, width, height) catch return error.InvalidCapture, 4) catch return error.InvalidCapture;
        if (rgba.len != expected_len) return error.InvalidCapture;
        sc.* = .{
            .name = name,
            .width = width,
            .height = height,
            .extra_meta = meta,
            .rgba = rgba,
        };
    }

    for (benches) |*b| {
        b.* = .{
            .name = try r.readBytes(),
            .iters = try r.readInt(u32),
            .total_ns = try r.readInt(u64),
        };
    }

    for (mems) |*m| {
        m.* = .{
            .name = try r.readBytes(),
            .idle_0fps_bytes = try r.readInt(u64),
            .peak_bytes = try r.readInt(u64),
            .steady_bytes = try r.readInt(u64),
        };
    }

    if (r.pos != raw.len) return error.InvalidCapture;

    return .{
        .raw = raw,
        .backend_name = backend_name,
        .scenes = scenes,
        .benches = benches,
        .mems = mems,
    };
}

pub fn writeCapture(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    backend_name: []const u8,
    scenes: []const SceneCapture,
    benches: []const BenchCapture,
    mems: []const MemCapture,
) !void {
    const encoded = try encodeCapture(gpa, backend_name, scenes, benches, mems);
    defer gpa.free(encoded);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = encoded });
}

pub fn readCapture(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !OwnedCapture {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024));
    errdefer gpa.free(raw);
    return decodeCapture(gpa, raw);
}

fn channelDiff(a: u8, b: u8) u8 {
    return if (a >= b) a - b else b - a;
}

pub fn compareRgba(a: []const u8, b: []const u8, bg_rgb: [3]u8) !ImageDiff {
    if (a.len != b.len or (a.len % 4) != 0) return error.DimensionMismatch;
    const pixels = a.len / 4;
    if (pixels == 0) {
        return .{
            .max_abs_diff = 0,
            .mae = 0,
            .rmse = 0,
            .pct_within_4 = 100.0,
            .pct_within_16 = 100.0,
            .ink_pixels_a = 0,
            .ink_pixels_b = 0,
        };
    }

    var max_diff: u8 = 0;
    var sum_abs: u64 = 0;
    var sum_sq: u64 = 0;
    var within_4: u64 = 0;
    var within_16: u64 = 0;
    var ink_a: u64 = 0;
    var ink_b: u64 = 0;

    var i: usize = 0;
    while (i < a.len) : (i += 4) {
        var px_max: u8 = 0;
        var a_ink = false;
        var b_ink = false;
        inline for (0..4) |c| {
            const d = channelDiff(a[i + c], b[i + c]);
            if (d > px_max) px_max = d;
            if (d > max_diff) max_diff = d;
            sum_abs += d;
            sum_sq += @as(u64, d) * @as(u64, d);
            if (c < 3) {
                if (channelDiff(a[i + c], bg_rgb[c]) > 16) a_ink = true;
                if (channelDiff(b[i + c], bg_rgb[c]) > 16) b_ink = true;
            }
        }
        if (px_max <= 4) within_4 += 1;
        if (px_max <= 16) within_16 += 1;
        if (a_ink) ink_a += 1;
        if (b_ink) ink_b += 1;
    }

    const total_ch: f64 = @floatFromInt(a.len);
    const total_px: f64 = @floatFromInt(pixels);
    return .{
        .max_abs_diff = max_diff,
        .mae = @as(f64, @floatFromInt(sum_abs)) / total_ch,
        .rmse = @sqrt(@as(f64, @floatFromInt(sum_sq)) / total_ch),
        .pct_within_4 = @as(f64, @floatFromInt(within_4)) * 100.0 / total_px,
        .pct_within_16 = @as(f64, @floatFromInt(within_16)) * 100.0 / total_px,
        .ink_pixels_a = ink_a,
        .ink_pixels_b = ink_b,
    };
}

test "compare_format: round-trip encode/decode, compareRgba metrics, and FailingAllocator sweep" {
    const gpa = std.testing.allocator;
    const rgba_a = [_]u8{
        15,  23,  42,  255,
        255, 255, 255, 255,
        15,  23,  42,  255,
        100, 120, 140, 255,
    };
    const rgba_b = [_]u8{
        15,  23,  42,  255,
        251, 255, 255, 255,
        15,  23,  42,  255,
        112, 120, 140, 255,
    };

    const scenes = [_]SceneCapture{.{
        .name = "sample",
        .width = 2,
        .height = 2,
        .extra_meta = .{ 2.0, 120.5, 32.0, 1.0 },
        .rgba = &rgba_a,
    }};
    const benches = [_]BenchCapture{.{
        .name = "bench_one",
        .iters = 10,
        .total_ns = 250_000,
    }};

    const mems = [_]MemCapture{.{
        .name = "chat_spike_idle",
        .idle_0fps_bytes = 12 * 1024 * 1024,
        .peak_bytes = 28 * 1024 * 1024,
        .steady_bytes = 11 * 1024 * 1024,
    }};

    const raw = try encodeCapture(gpa, "native", &scenes, &benches, &mems);
    var parsed = try decodeCapture(gpa, raw);
    defer parsed.deinit(gpa);

    try std.testing.expectEqualStrings("native", parsed.backend_name);
    try std.testing.expectEqual(@as(usize, 1), parsed.scenes.len);
    try std.testing.expectEqualStrings("sample", parsed.scenes[0].name);
    try std.testing.expectEqualSlices(u8, &rgba_a, parsed.scenes[0].rgba);
    try std.testing.expectApproxEqAbs(@as(f32, 120.5), parsed.scenes[0].extra_meta[1], 1e-4);
    try std.testing.expectEqual(@as(usize, 1), parsed.benches.len);
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), parsed.benches[0].usPerOp(), 1e-6);
    try std.testing.expectEqual(@as(usize, 1), parsed.mems.len);
    try std.testing.expectEqual(@as(u64, 12 * 1024 * 1024), parsed.mems[0].idle_0fps_bytes);

    const exact = try compareRgba(&rgba_a, &rgba_a, .{ 15, 23, 42 });
    try std.testing.expectEqual(@as(u8, 0), exact.max_abs_diff);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), exact.pct_within_4, 1e-6);
    try std.testing.expectEqual(@as(u64, 2), exact.ink_pixels_a);

    const diff = try compareRgba(&rgba_a, &rgba_b, .{ 15, 23, 42 });
    try std.testing.expectEqual(@as(u8, 12), diff.max_abs_diff);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), diff.mae, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 75.0), diff.pct_within_4, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), diff.pct_within_16, 1e-6);

    var fail_idx: usize = 0;
    while (fail_idx < 40) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const enc = encodeCapture(fa.allocator(), "impeller", &scenes, &benches, &mems) catch continue;
        var dec = decodeCapture(fa.allocator(), enc) catch {
            fa.allocator().free(enc);
            continue;
        };
        dec.deinit(fa.allocator());
        break;
    }
}

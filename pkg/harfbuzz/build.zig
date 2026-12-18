const std = @import("std");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
};

pub fn build(b: *std.Build, src_dep: *std.Build.Dependency, opts: Options) *std.Build.Step.Compile {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = opts.target.result.abi != .msvc,
    });
    mod.addIncludePath(src_dep.path("src"));

    // Thread-safe statics and POSIX pthread mutexes are required: shaper_hb uses hb-ot-font tables concurrently across threads.
    var flags: std.ArrayListUnmanaged([]const u8) = .empty;
    flags.appendSlice(b.allocator, &.{
        "-std=c++11",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-sanitize=undefined",
        "-DHAVE_OT",
        "-DHAVE_STDBOOL_H",
        "-DHB_NO_DEPRECATED",
        // Keep AAT (morx/kerx/ankr) enabled: Apple/CJK system fonts rely on AAT tables.
    }) catch @panic("OOM");

    if (opts.target.result.os.tag != .windows) {
        flags.appendSlice(b.allocator, &.{
            "-DHAVE_UNISTD_H",
            "-DHAVE_SYS_MMAN_H",
            "-DHAVE_PTHREAD=1",
        }) catch @panic("OOM");
    }

    mod.addCSourceFile(.{
        .file = src_dep.path("src/harfbuzz.cc"),
        .flags = flags.items,
    });

    return b.addLibrary(.{
        .name = "harfbuzz",
        .linkage = .static,
        .root_module = mod,
    });
}

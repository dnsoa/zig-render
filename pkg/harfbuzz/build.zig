const std = @import("std");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    enable_freetype: bool = false,
    freetype_lib: ?*std.Build.Step.Compile = null,
    freetype_inc: ?std.Build.LazyPath = null,
    freetype_custom_inc: ?std.Build.LazyPath = null,
};

pub fn build(b: *std.Build, src_dep: *std.Build.Dependency, opts: Options) *std.Build.Step.Compile {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = opts.target.result.abi != .msvc,
    });
    mod.addIncludePath(src_dep.path("src"));

    var flags: std.ArrayListUnmanaged([]const u8) = .empty;
    flags.appendSlice(b.allocator, &.{
        "-std=c++11",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-threadsafe-statics",
        "-fno-sanitize=undefined",
        "-DHAVE_OT",
        // Keep AAT (morx/kerx/ankr) enabled: Apple/CJK system fonts rely on AAT tables.
    }) catch @panic("OOM");

    if (opts.enable_freetype) {
        if (opts.freetype_custom_inc) |ci| mod.addIncludePath(ci);
        if (opts.freetype_inc) |fi| mod.addIncludePath(fi);
        if (opts.freetype_lib) |fl| {
            mod.linkLibrary(fl);
        } else {
            mod.linkSystemLibrary("freetype", .{});
        }
        flags.appendSlice(b.allocator, &.{
            "-DHAVE_FREETYPE=1",
            "-DHAVE_FT_GET_VAR_BLEND_COORDINATES=1",
            "-DHAVE_FT_SET_VAR_BLEND_COORDINATES=1",
            "-DHAVE_FT_DONE_MM_VAR=1",
            "-DHAVE_FT_GET_TRANSFORM=1",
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

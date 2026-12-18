const std = @import("std");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    libpng_lib: ?*std.Build.Step.Compile = null,
    libpng_inc: ?std.Build.LazyPath = null,
    libpng_gen_inc: ?std.Build.LazyPath = null,
    zlib_lib: ?*std.Build.Step.Compile = null,
    zlib_inc: ?std.Build.LazyPath = null,
};

pub const include_subpath = "include";

pub fn build(b: *std.Build, src_dep: *std.Build.Dependency, custom_inc: std.Build.LazyPath, opts: Options) *std.Build.Step.Compile {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    mod.addIncludePath(custom_inc);
    mod.addIncludePath(src_dep.path(include_subpath));
    if (opts.libpng_gen_inc) |gi| mod.addIncludePath(gi);
    if (opts.libpng_inc) |pi| mod.addIncludePath(pi);
    if (opts.zlib_inc) |zi| mod.addIncludePath(zi);

    if (opts.libpng_lib) |pl| {
        mod.linkLibrary(pl);
    } else {
        mod.linkSystemLibrary("png", .{});
    }
    if (opts.zlib_lib) |zl| {
        mod.linkLibrary(zl);
    } else {
        mod.linkSystemLibrary("z", .{});
    }

    const flags: []const []const u8 = if (opts.zlib_lib != null) &.{
        "-DFT2_BUILD_LIBRARY",
        "-DFT_CONFIG_MODULES_H=<ftmodule.h>",
        "-DFT_CONFIG_OPTIONS_H=<ftoption.h>",
        "-DZ_PREFIX",
        "-Dz_errmsg=zr_z_errmsg",
        "-fno-sanitize=undefined",
    } else &.{
        "-DFT2_BUILD_LIBRARY",
        "-DFT_CONFIG_MODULES_H=<ftmodule.h>",
        "-DFT_CONFIG_OPTIONS_H=<ftoption.h>",
        "-fno-sanitize=undefined",
    };

    const units = [_][]const u8{
        "src/base/ftbase.c",
        "src/base/ftinit.c",
        "src/base/ftsystem.c",
        "src/base/ftdebug.c",
        "src/base/ftbitmap.c",
        "src/base/ftglyph.c",
        "src/base/ftmm.c",
        "src/base/ftbbox.c",
        "src/base/ftsynth.c",
        "src/sfnt/sfnt.c",
        "src/truetype/truetype.c",
        "src/cff/cff.c",
        "src/psaux/psaux.c",
        "src/psnames/psnames.c",
        "src/pshinter/pshinter.c",
        "src/smooth/smooth.c",
        "src/autofit/autofit.c",
    };
    for (units) |u| {
        mod.addCSourceFile(.{
            .file = src_dep.path(u),
            .flags = flags,
        });
    }

    return b.addLibrary(.{
        .name = "freetype",
        .linkage = .static,
        .root_module = mod,
    });
}

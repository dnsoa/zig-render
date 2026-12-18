const std = @import("std");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    zlib_lib: ?*std.Build.Step.Compile = null,
    zlib_inc: ?std.Build.LazyPath = null,
};

pub const include_subpath = ".";

pub const Output = struct {
    lib: *std.Build.Step.Compile,
    gen_include_dir: std.Build.LazyPath,
};

pub fn build(b: *std.Build, src_dep: *std.Build.Dependency, opts: Options) Output {
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(src_dep.path("scripts/pnglibconf.h.prebuilt"), "pnglibconf_prebuilt.h");
    _ = wf.addCopyFile(b.path("pkg/libpng/include/zr_pngprefix.h"), "zr_pngprefix.h");
    // Prefix all vendored libpng symbols (`zr_png_*`) so static linking never
    // collides with a host application's own libpng or system libpng.
    _ = wf.add("pnglibconf.h",
        \\#include "pnglibconf_prebuilt.h"
        \\#define PNG_PREFIX zr_
        \\#include "zr_pngprefix.h"
        \\#define PNGPREFIX_H 1
        \\
    );
    const gen_dir = wf.getDirectory();

    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    mod.addIncludePath(gen_dir);
    mod.addIncludePath(src_dep.path(include_subpath));
    if (opts.zlib_inc) |zi| mod.addIncludePath(zi);
    if (opts.zlib_lib) |zl| {
        mod.linkLibrary(zl);
    } else {
        mod.linkSystemLibrary("z", .{});
    }

    const flags: []const []const u8 = if (opts.zlib_lib != null) &.{
        "-DPNG_ARM_NEON_OPT=0",
        "-DPNG_INTEL_SSE_OPT=0",
        "-DPNG_POWERPC_VSX_OPT=0",
        "-DPNG_MIPS_MSA_OPT=0",
        "-DPNG_LOONGARCH_LSX_OPT=0",
        "-DZ_PREFIX",
        "-Dz_errmsg=zr_z_errmsg",
        "-fno-sanitize=undefined",
    } else &.{
        "-DPNG_ARM_NEON_OPT=0",
        "-DPNG_INTEL_SSE_OPT=0",
        "-DPNG_POWERPC_VSX_OPT=0",
        "-DPNG_MIPS_MSA_OPT=0",
        "-DPNG_LOONGARCH_LSX_OPT=0",
        "-fno-sanitize=undefined",
    };
    const c_files = [_][]const u8{
        "png.c",
        "pngerror.c",
        "pngget.c",
        "pngmem.c",
        "pngpread.c",
        "pngread.c",
        "pngrio.c",
        "pngrtran.c",
        "pngrutil.c",
        "pngset.c",
        "pngtrans.c",
        "pngwio.c",
        "pngwrite.c",
        "pngwtran.c",
        "pngwutil.c",
    };
    for (c_files) |f| {
        mod.addCSourceFile(.{
            .file = src_dep.path(f),
            .flags = flags,
        });
    }

    return .{
        .lib = b.addLibrary(.{
            .name = "zr_png",
            .linkage = .static,
            .root_module = mod,
        }),
        .gen_include_dir = gen_dir,
    };
}

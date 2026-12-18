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
    _ = wf.addCopyFile(src_dep.path("scripts/pnglibconf.h.prebuilt"), "pnglibconf.h");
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

    const flags: []const []const u8 = &.{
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
            .name = "png",
            .linkage = .static,
            .root_module = mod,
        }),
        .gen_include_dir = gen_dir,
    };
}

const std = @import("std");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
};

pub const include_subpath = ".";

pub fn build(b: *std.Build, src_dep: *std.Build.Dependency, opts: Options) *std.Build.Step.Compile {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    mod.addIncludePath(src_dep.path(include_subpath));

    const flags: []const []const u8 = if (opts.target.result.os.tag != .windows)
        &.{ "-DZ_HAVE_UNISTD_H", "-fno-sanitize=undefined" }
    else
        &.{"-fno-sanitize=undefined"};

    const c_files = [_][]const u8{
        "adler32.c",
        "compress.c",
        "crc32.c",
        "deflate.c",
        "gzclose.c",
        "gzlib.c",
        "gzread.c",
        "gzwrite.c",
        "infback.c",
        "inffast.c",
        "inflate.c",
        "inftrees.c",
        "trees.c",
        "uncompr.c",
        "zutil.c",
    };
    for (c_files) |f| {
        mod.addCSourceFile(.{
            .file = src_dep.path(f),
            .flags = flags,
        });
    }

    return b.addLibrary(.{
        .name = "z",
        .linkage = .static,
        .root_module = mod,
    });
}

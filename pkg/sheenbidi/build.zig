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
    });
    mod.addIncludePath(src_dep.path("Headers"));
    mod.addIncludePath(src_dep.path("Source"));
    mod.addCSourceFile(.{
        .file = src_dep.path("Source/SheenBidi.c"),
        .flags = &.{ "-DSB_CONFIG_UNITY", "-std=c99", "-fno-sanitize=undefined" },
    });
    return b.addLibrary(.{
        .name = "sheenbidi",
        .linkage = .static,
        .root_module = mod,
    });
}

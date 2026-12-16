const std = @import("std");

pub const Backend = enum {
    headless,
    impeller,
    native,
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const backend = b.option(Backend, "backend", "Rendering backend (default: headless in R0; impeller/native land in R1+)") orelse .headless;

    const opts = b.addOptions();
    opts.addOption(Backend, "backend", backend);
    const build_options_mod = opts.createModule();

    const mod = b.addModule("zig_render", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("build_options", build_options_mod);

    const test_step = b.step("test", "Run unit and integration tests");
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("build_options", build_options_mod);
    const run_tests = b.addRunArtifact(b.addTest(.{
        .name = "zig-render-tests",
        .root_module = test_mod,
    }));
    test_step.dependOn(&run_tests.step);

    const example_mod = b.createModule(.{
        .root_source_file = b.path("src/example.zig"),
        .target = target,
        .optimize = optimize,
    });
    example_mod.addImport("zig_render", mod);
    const example_exe = b.addExecutable(.{
        .name = "zig-render-example",
        .root_module = example_mod,
    });
    const install_example = b.addInstallArtifact(example_exe, .{});
    const example_step = b.step("example", "Build and install the end-to-end compositor example");
    example_step.dependOn(&install_example.step);

    const check_step = b.step("check", "Cross-target semantic check across desktop & mobile triples");
    for ([_][]const u8{
        "aarch64-macos",
        "x86_64-linux-gnu",
        "aarch64-linux-gnu",
        "x86_64-windows-gnu",
        "aarch64-windows-gnu",
    }) |triple| {
        const query = std.Target.Query.parse(.{ .arch_os_abi = triple }) catch @panic("invalid target triple");
        const resolved = b.resolveTargetQuery(query);
        const cross_opts = b.addOptions();
        cross_opts.addOption(Backend, "backend", .headless);
        const cross_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = resolved,
            .optimize = .debug,
        });
        cross_mod.addImport("build_options", cross_opts.createModule());
        const obj = b.addObject(.{
            .name = b.fmt("check-{s}", .{triple}),
            .root_module = cross_mod,
        });
        check_step.dependOn(&obj.step);
    }

    const verify_step = b.step("verify", "Run tests, cross-target checks, and example smoke run");
    const run_example = b.addRunArtifact(example_exe);
    verify_step.dependOn(&run_tests.step);
    verify_step.dependOn(check_step);
    verify_step.dependOn(&run_example.step);
}

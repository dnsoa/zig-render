const std = @import("std");
const builtin = @import("builtin");

pub const Backend = enum {
    headless,
    impeller,
    native,
};

var apple_sdk_cache: std.StringHashMapUnmanaged([]const u8) = .empty;

fn addAppleSdkPaths(b: *std.Build, mod: *std.Build.Module, sdk_name: ?[]const u8) void {
    if (builtin.os.tag != .macos) return;
    const key = sdk_name orelse "macosx";
    const sdk = apple_sdk_cache.get(key) orelse blk: {
        const raw = if (sdk_name) |n|
            b.run(&.{ "xcrun", "--sdk", n, "--show-sdk-path" })
        else
            b.run(&.{ "xcrun", "--show-sdk-path" });
        const p = b.dupe(std.mem.trim(u8, raw, " \t\r\n"));
        apple_sdk_cache.put(b.allocator, b.dupe(key), p) catch @panic("OOM");
        break :blk p;
    };
    mod.addSystemFrameworkPath(.{ .cwd_relative = b.fmt("{s}/System/Library/Frameworks", .{sdk}) });
    mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
    mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/usr/lib", .{sdk}) });
}

pub fn impellerDepName(t: std.Target) ?[]const u8 {
    if (t.abi == .android) {
        return if (t.cpu.arch == .aarch64) "impeller_android_arm64" else null;
    }
    return switch (t.os.tag) {
        .macos => switch (t.cpu.arch) {
            .aarch64 => "impeller_macos_arm64",
            .x86_64 => "impeller_macos_x64",
            else => null,
        },
        .linux => switch (t.cpu.arch) {
            .x86_64 => "impeller_linux_x64",
            .aarch64 => "impeller_linux_arm64",
            else => null,
        },
        .windows => switch (t.cpu.arch) {
            .x86_64 => "impeller_windows_x64",
            else => null,
        },
        else => null,
    };
}

pub fn angleDepName(t: std.Target) ?struct { dep: []const u8, prefix: []const u8 } {
    return switch (t.os.tag) {
        .macos => switch (t.cpu.arch) {
            .aarch64 => .{ .dep = "angle_macos_arm64", .prefix = "" },
            .x86_64 => .{ .dep = "angle_macos_x64", .prefix = "" },
            else => null,
        },
        .windows => switch (t.cpu.arch) {
            .x86_64 => .{ .dep = "angle_windows_x64", .prefix = "" },
            .aarch64 => .{ .dep = "angle_windows_arm64", .prefix = "" },
            else => null,
        },
        else => null,
    };
}

fn configureImpellerModule(
    b: *std.Build,
    mod: *std.Build.Module,
    impeller_dep: *std.Build.Dependency,
    c_imp_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    static_impeller: bool,
) void {
    const t = target.result;
    const is_android = t.abi == .android;
    mod.link_libc = true;
    mod.addImport("c_imp", c_imp_mod);
    mod.addIncludePath(impeller_dep.path("include"));

    if (t.os.tag == .macos) {
        if (!target.query.isNativeOs()) addAppleSdkPaths(b, mod, null);
        mod.addCSourceFile(.{
            .file = b.path("native/metal_present.m"),
            .flags = &.{ "-fobjc-arc", "-fno-sanitize=undefined" },
        });
        for ([_][]const u8{
            "Foundation",
            "CoreFoundation",
            "CoreGraphics",
            "CoreServices",
            "QuartzCore",
            "Metal",
            "MetalPerformanceShaders",
            "IOKit",
            "AppKit",
            "IOSurface",
            "Accelerate",
        }) |fw| {
            mod.linkFramework(fw, .{});
        }
    }

    if (t.os.tag == .windows) {
        mod.addObjectFile(impeller_dep.path("lib/impeller.dll.lib"));
        return;
    }

    if (is_android) {
        mod.addLibraryPath(impeller_dep.path("lib"));
        mod.linkSystemLibrary("impeller", .{ .needed = true });
        return;
    }

    if (static_impeller) {
        mod.link_libcpp = true;
        mod.addObjectFile(impeller_dep.path("lib/libimpeller.a"));
        if (t.os.tag == .linux) {
            for ([_][]const u8{ "pthread", "dl", "m", "rt" }) |sys_lib| {
                mod.linkSystemLibrary(sys_lib, .{});
            }
        }
    } else {
        mod.addLibraryPath(impeller_dep.path("lib"));
        mod.linkSystemLibrary("impeller", .{});
        if (t.os.tag == .linux) {
            for ([_][]const u8{ "pthread", "dl", "m", "rt" }) |sys_lib| {
                mod.linkSystemLibrary(sys_lib, .{});
            }
        }
    }
}

/// Stage runtime shared libraries (`impeller.dll`, `libEGL.dll`, `libGLESv2.dll`,
/// `d3dcompiler_47.dll`) alongside consumer Windows executables (or macOS ANGLE dylibs).
pub fn installRuntimeLibs(
    b: *std.Build,
    zr_dep: *std.Build.Dependency,
    step: *std.Build.Step,
    target: std.Build.ResolvedTarget,
    dest_dir: std.Build.InstallDir,
) !void {
    return installRuntimeLibsFromBuilder(b, zr_dep.builder, step, target, dest_dir);
}

fn installRuntimeLibsFromBuilder(
    b: *std.Build,
    zb: *std.Build,
    step: *std.Build.Step,
    target: std.Build.ResolvedTarget,
    dest_dir: std.Build.InstallDir,
) !void {
    const t = target.result;
    var missing_lazy = false;

    if (t.os.tag == .windows) {
        if (impellerDepName(t)) |imp_name| {
            if (zb.dependencyLazy(imp_name, .{})) |imp_dep| {
                const inst = b.addInstallFileWithDir(imp_dep.path("lib/impeller.dll"), dest_dir, "impeller.dll");
                step.dependOn(&inst.step);
            } else |_| {
                missing_lazy = true;
            }
        }
        if (angleDepName(t)) |ang| {
            if (zb.dependencyLazy(ang.dep, .{})) |ang_dep| {
                for ([_][]const u8{ "libEGL.dll", "libGLESv2.dll", "d3dcompiler_47.dll" }) |dll| {
                    const src_rel = b.fmt("{s}bin/{s}", .{ ang.prefix, dll });
                    const inst = b.addInstallFileWithDir(ang_dep.path(src_rel), dest_dir, dll);
                    step.dependOn(&inst.step);
                }
            } else |_| {
                missing_lazy = true;
            }
        }
    } else if (t.os.tag == .macos) {
        if (angleDepName(t)) |ang| {
            if (zb.dependencyLazy(ang.dep, .{})) |ang_dep| {
                for ([_][]const u8{ "libEGL.dylib", "libGLESv2.dylib" }) |dylib| {
                    const inst = b.addInstallFileWithDir(ang_dep.path(dylib), dest_dir, dylib);
                    step.dependOn(&inst.step);
                }
            } else |_| {
                missing_lazy = true;
            }
        }
    }

    if (missing_lazy) return error.LazyDependencyNeeded;
}

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const backend = b.option(Backend, "backend", "Rendering backend (headless | impeller | native)") orelse .headless;
    const static_impeller = b.option(
        bool,
        "static-impeller",
        "Link libimpeller.a statically on macOS/Linux (default: true)",
    ) orelse (target.result.os.tag != .windows and target.result.abi != .android);

    const opts = b.addOptions();
    opts.addOption(Backend, "backend", backend);
    const build_options_mod = opts.createModule();

    const mod = b.addModule("zig_render", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("build_options", build_options_mod);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("build_options", build_options_mod);

    var macos_angle_dep: ?*std.Build.Dependency = null;
    var active_impeller_dep: ?*std.Build.Dependency = null;

    if (backend == .impeller) {
        const dep_name = impellerDepName(target.result) orelse
            std.debug.panic("-Dbackend=impeller is not yet supported on target '{s}'", .{
                target.result.zigTriple(b.allocator) catch "unknown",
            });

        var missing_lazy = false;
        const imp_dep_opt = if (b.dependencyLazy(dep_name, .{})) |d| d else |_| blk: {
            missing_lazy = true;
            break :blk null;
        };

        if (target.result.os.tag == .macos or target.result.os.tag == .windows) {
            if (angleDepName(target.result)) |ang| {
                if (b.dependencyLazy(ang.dep, .{})) |ad| {
                    if (target.result.os.tag == .macos) macos_angle_dep = ad;
                } else |_| {
                    missing_lazy = true;
                }
            }
        }

        if (missing_lazy) return error.LazyDependencyNeeded;
        const impeller_dep = imp_dep_opt.?;
        active_impeller_dep = impeller_dep;

        const tc = b.addTranslateC(.{
            .root_source_file = impeller_dep.path("include/impeller.h"),
            .target = target,
            .optimize = optimize,
        });
        tc.addIncludePath(impeller_dep.path("include"));
        if (target.result.abi == .android) {
            tc.defineCMacro("_Nonnull", "");
            tc.defineCMacro("_Nullable", "");
            tc.defineCMacro("_Null_unspecified", "");
        }
        const c_imp_mod = tc.createModule();

        configureImpellerModule(b, mod, impeller_dep, c_imp_mod, target, static_impeller);
        configureImpellerModule(b, test_mod, impeller_dep, c_imp_mod, target, static_impeller);
    }

    const test_step = b.step("test", "Run unit and integration tests");
    const run_tests = b.addRunArtifact(b.addTest(.{
        .name = "zig-render-tests",
        .root_module = test_mod,
    }));
    if (macos_angle_dep) |ang_dep| {
        run_tests.setCwd(ang_dep.path(""));
    }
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
    if (backend == .impeller and target.result.os.tag == .windows) {
        try installRuntimeLibsFromBuilder(b, b, &install_example.step, target, .bin);
    }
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

    if (active_impeller_dep) |imp_dep| {
        for ([_][]const u8{
            "aarch64-macos",
            "x86_64-macos",
            "x86_64-linux-gnu",
            "aarch64-linux-gnu",
            "x86_64-windows-gnu",
        }) |triple| {
            const query = std.Target.Query.parse(.{ .arch_os_abi = triple }) catch @panic("invalid target triple");
            const resolved = b.resolveTargetQuery(query);
            const cross_tc = b.addTranslateC(.{
                .root_source_file = imp_dep.path("include/impeller.h"),
                .target = resolved,
                .optimize = .debug,
            });
            cross_tc.addIncludePath(imp_dep.path("include"));
            const cross_opts = b.addOptions();
            cross_opts.addOption(Backend, "backend", .impeller);
            const cross_mod = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = resolved,
                .optimize = .debug,
                .link_libc = true,
            });
            cross_mod.addImport("build_options", cross_opts.createModule());
            cross_mod.addImport("c_imp", cross_tc.createModule());
            const obj = b.addObject(.{
                .name = b.fmt("check-impeller-{s}", .{triple}),
                .root_module = cross_mod,
            });
            check_step.dependOn(&obj.step);
        }
    }

    const verify_step = b.step("verify", "Run tests, cross-target checks, and example smoke run");
    const run_example = b.addRunArtifact(example_exe);
    verify_step.dependOn(&run_tests.step);
    verify_step.dependOn(check_step);
    verify_step.dependOn(&run_example.step);
}

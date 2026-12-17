const std = @import("std");
const builtin = @import("builtin");

pub const Backend = enum {
    headless,
    impeller,
    native,
};

pub const NativeDriverOptions = struct {
    metal: bool = true,
    gles: bool = true,
    d3d11: bool = true,
    vulkan: bool = true,
    sw: bool = true,
};

const AppleSdkCache = struct {
    entries: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn addPaths(self: *AppleSdkCache, b: *std.Build, mod: *std.Build.Module, sdk_name: ?[]const u8) void {
        if (builtin.os.tag != .macos) return;
        const key = sdk_name orelse "macosx";
        const sdk = self.entries.get(key) orelse blk: {
            const raw = if (sdk_name) |n|
                b.run(&.{ "xcrun", "--sdk", n, "--show-sdk-path" })
            else
                b.run(&.{ "xcrun", "--show-sdk-path" });
            const p = b.dupe(std.mem.trim(u8, raw, " \t\r\n"));
            self.entries.put(b.allocator, b.dupe(key), p) catch @panic("OOM");
            break :blk p;
        };
        mod.addSystemFrameworkPath(.{ .cwd_relative = b.fmt("{s}/System/Library/Frameworks", .{sdk}) });
        mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
        mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/usr/lib", .{sdk}) });
    }
};

fn createBuildOptionsModule(b: *std.Build, backend: Backend, drivers: NativeDriverOptions) *std.Build.Module {
    const opts = b.addOptions();
    opts.addOption(Backend, "backend", backend);
    opts.addOption(bool, "native_metal", drivers.metal);
    opts.addOption(bool, "native_gles", drivers.gles);
    opts.addOption(bool, "native_d3d11", drivers.d3d11);
    opts.addOption(bool, "native_vulkan", drivers.vulkan);
    opts.addOption(bool, "native_sw", drivers.sw);
    return opts.createModule();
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
    sdk_cache: *AppleSdkCache,
    mod: *std.Build.Module,
    impeller_inc: std.Build.LazyPath,
    impeller_lib: std.Build.LazyPath,
    impeller_dyn_lib: std.Build.LazyPath,
    c_imp_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    static_impeller: bool,
) void {
    const t = target.result;
    const is_android = t.abi == .android;
    const is_ios = t.os.tag == .ios;
    mod.link_libc = true;
    mod.addImport("c_imp", c_imp_mod);
    mod.addIncludePath(impeller_inc);
    mod.addIncludePath(b.path("native"));

    if (t.os.tag == .macos) {
        if (!target.query.isNativeOs()) sdk_cache.addPaths(b, mod, null);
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
    } else if (is_ios) {
        sdk_cache.addPaths(b, mod, if (t.abi == .simulator) "iphonesimulator" else "iphoneos");
        mod.addCSourceFile(.{
            .file = b.path("native/metal_present.m"),
            .flags = &.{ "-fobjc-arc", "-fno-sanitize=undefined" },
        });
        for ([_][]const u8{
            "UIKit",
            "Foundation",
            "CoreFoundation",
            "CoreGraphics",
            "QuartzCore",
            "Metal",
            "IOSurface",
            "Accelerate",
        }) |fw| {
            mod.linkFramework(fw, .{});
        }
    }

    if (t.os.tag == .windows) {
        mod.addObjectFile(impeller_lib.path(b, "impeller.dll.lib"));
        return;
    }

    if (is_android) {
        mod.addLibraryPath(impeller_lib);
        mod.linkSystemLibrary("impeller", .{ .needed = true });
        return;
    }

    if (static_impeller and !is_ios) {
        mod.link_libcpp = true;
        mod.addObjectFile(impeller_lib.path(b, "libimpeller.a"));
        if (t.os.tag == .linux) {
            for ([_][]const u8{ "pthread", "dl", "m", "rt" }) |sys_lib| {
                mod.linkSystemLibrary(sys_lib, .{});
            }
        }
    } else {
        mod.addLibraryPath(impeller_dyn_lib);
        mod.linkSystemLibrary("impeller", .{});
        // Prefer executable-relative rpaths for staged runtime libs over the build-cache
        // path, because Zig 0.17 lowers local-cache LazyPaths to cwd-relative -rpath
        // entries when --cache-dir lies under the build cwd.
        switch (t.os.tag) {
            .macos, .ios => {
                mod.addRPathSpecial("@loader_path");
                mod.addRPathSpecial("@loader_path/../lib");
            },
            else => {
                mod.addRPathSpecial("$ORIGIN");
                mod.addRPathSpecial("$ORIGIN/../lib");
            },
        }
        mod.addRPath(impeller_dyn_lib);
        if (t.os.tag == .linux) {
            for ([_][]const u8{ "pthread", "dl", "m", "rt" }) |sys_lib| {
                mod.linkSystemLibrary(sys_lib, .{});
            }
        }
    }
}

fn configureNativeModule(
    b: *std.Build,
    sdk_cache: *AppleSdkCache,
    mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    drivers: NativeDriverOptions,
) void {
    const t = target.result;
    if (t.os.tag == .macos) {
        mod.link_libc = true;
        if (!target.query.isNativeOs()) sdk_cache.addPaths(b, mod, null);
        for ([_][]const u8{ "CoreFoundation", "CoreGraphics", "CoreText" }) |fw| {
            mod.linkFramework(fw, .{});
        }
        if (drivers.metal) {
            mod.addIncludePath(b.path("native"));
            mod.addCSourceFiles(.{
                .files = &.{ "native/metal_present.m", "native/metal_native.m" },
                .flags = &.{ "-fobjc-arc", "-fno-sanitize=undefined" },
            });
            for ([_][]const u8{ "Foundation", "QuartzCore", "Metal", "IOSurface", "Accelerate" }) |fw| {
                mod.linkFramework(fw, .{});
            }
        }
    } else if (t.os.tag == .ios) {
        mod.link_libc = true;
        sdk_cache.addPaths(b, mod, if (t.abi == .simulator) "iphonesimulator" else "iphoneos");
        for ([_][]const u8{ "CoreFoundation", "CoreGraphics", "CoreText" }) |fw| {
            mod.linkFramework(fw, .{});
        }
        if (drivers.metal) {
            mod.addIncludePath(b.path("native"));
            mod.addCSourceFiles(.{
                .files = &.{ "native/metal_present.m", "native/metal_native.m" },
                .flags = &.{ "-fobjc-arc", "-fno-sanitize=undefined" },
            });
            for ([_][]const u8{ "UIKit", "Foundation", "QuartzCore", "Metal", "IOSurface", "Accelerate" }) |fw| {
                mod.linkFramework(fw, .{});
            }
        }
    }
}

fn registerAngleRuntimeLibs(
    b: *std.Build,
    t: std.Target,
    ang_prefix: []const u8,
    ang_dep: *std.Build.Dependency,
) void {
    switch (t.os.tag) {
        .macos => {
            b.addNamedLazyPath("angle_runtime_egl", ang_dep.path("libEGL.dylib"));
            b.addNamedLazyPath("angle_runtime_gles", ang_dep.path("libGLESv2.dylib"));
        },
        .windows => {
            b.addNamedLazyPath("angle_runtime_egl", ang_dep.path(b.fmt("{s}bin/libEGL.dll", .{ang_prefix})));
            b.addNamedLazyPath("angle_runtime_gles", ang_dep.path(b.fmt("{s}bin/libGLESv2.dll", .{ang_prefix})));
            b.addNamedLazyPath("angle_runtime_d3dcompiler", ang_dep.path(b.fmt("{s}bin/d3dcompiler_47.dll", .{ang_prefix})));
        },
        else => {},
    }
}

fn installNamedRuntimeLib(
    b: *std.Build,
    zb: *std.Build,
    step: *std.Build.Step,
    dest_dir: std.Build.InstallDir,
    named_key: []const u8,
    dest_name: []const u8,
) bool {
    const lp = zb.named_lazy_paths.get(named_key) orelse return false;
    const inst = b.addInstallFileWithDir(lp, dest_dir, dest_name);
    step.dependOn(&inst.step);
    return true;
}

/// Stage dynamic runtime shared libraries (`impeller.dll`, `libimpeller.dylib`,
/// `libimpeller.so`, and optional ANGLE `libEGL` / `libGLESv2` / `d3dcompiler_47`)
/// into `dest_dir` alongside consumer executables.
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
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "impeller.dll");
        const has_angle_named = installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_egl", "libEGL.dll");
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_gles", "libGLESv2.dll");
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_d3dcompiler", "d3dcompiler_47.dll");
        if (!has_angle_named) {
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
        }
    } else if (t.os.tag == .macos) {
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "libimpeller.dylib");
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_egl", "libEGL.dylib");
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_gles", "libGLESv2.dylib");
    } else if (t.os.tag == .linux and t.abi != .android) {
        _ = installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "libimpeller.so");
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
    ) orelse (target.result.os.tag != .windows and target.result.abi != .android and target.result.os.tag != .ios);
    const impeller_sdk_override = b.option(
        std.Build.LazyPath,
        "impeller-sdk-path",
        "Optional local Impeller SDK directory containing include/ and lib/ (e.g. for iOS Simulator)",
    );
    const with_angle = b.option(
        bool,
        "with-angle",
        "Fetch prebuilt ANGLE for GLES 3.0 testing/runtime",
    ) orelse (target.result.os.tag == .macos and b.pkg_hash.len == 0);

    const native_drivers: NativeDriverOptions = .{
        .metal = b.option(bool, "native-metal", "Enable Apple Metal driver in native backend (default: true)") orelse true,
        .gles = b.option(bool, "native-gles", "Enable OpenGL ES 3.0 / EGL driver in native backend (default: true)") orelse true,
        .d3d11 = b.option(bool, "native-d3d11", "Enable Windows Direct3D 11 driver in native backend (default: true)") orelse true,
        .vulkan = b.option(bool, "native-vulkan", "Enable Vulkan 1.1+ driver in native backend (default: true)") orelse true,
        .sw = b.option(bool, "native-sw", "Enable SIMD CPU software driver in native backend (default: true)") orelse true,
    };

    var sdk_cache: AppleSdkCache = .{};
    const build_options_mod = createBuildOptionsModule(b, backend, native_drivers);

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
    var active_impeller_inc: ?std.Build.LazyPath = null;

    if (backend == .impeller) {
        var missing_lazy = false;
        var resolved_inc: ?std.Build.LazyPath = null;
        var resolved_lib: ?std.Build.LazyPath = null;

        if (impeller_sdk_override) |sdk_root| {
            resolved_inc = sdk_root.path(b, "include");
            resolved_lib = sdk_root.path(b, "lib");
        } else {
            const dep_name = impellerDepName(target.result) orelse
                std.debug.panic("-Dbackend=impeller requires -Dimpeller-sdk-path=... on target '{s}'", .{
                    target.result.zigTriple(b.allocator) catch "unknown",
                });
            if (b.dependencyLazy(dep_name, .{})) |d| {
                resolved_inc = d.path("include");
                resolved_lib = d.path("lib");
            } else |_| {
                missing_lazy = true;
            }
        }

        if (with_angle) {
            if (angleDepName(target.result)) |ang| {
                if (b.dependencyLazy(ang.dep, .{})) |ad| {
                    registerAngleRuntimeLibs(b, target.result, ang.prefix, ad);
                    if (target.result.os.tag == .macos) macos_angle_dep = ad;
                } else |_| {
                    missing_lazy = true;
                }
            }
        }

        if (missing_lazy) return error.LazyDependencyNeeded;
        const impeller_inc = resolved_inc.?;
        const impeller_lib = resolved_lib.?;
        active_impeller_inc = impeller_inc;

        b.addNamedLazyPath("impeller_include", impeller_inc);
        b.addNamedLazyPath("impeller_lib", impeller_lib);

        var impeller_dyn_lib = impeller_lib;
        if (target.result.os.tag == .macos and builtin.os.tag == .macos) {
            // Upstream Flutter macOS SDK ships LC_ID_DYLIB = "./libimpeller.dylib";
            // rewrite to "@rpath/libimpeller.dylib" in a build-cache copy so @loader_path /
            // @loader_path/../lib (when staged via installRuntimeLibs) resolves from any cwd.
            const patch_cmd = b.addSystemCommand(&.{
                "/bin/sh",
                "-c",
                "cp \"$1\" \"$2\" && chmod u+w \"$2\" && install_name_tool -id @rpath/libimpeller.dylib \"$2\" && (codesign --force --sign - --timestamp=none \"$2\" >/dev/null 2>&1 || true)",
                "patch-impeller-dylib",
            });
            patch_cmd.addFileArg(impeller_lib.path(b, "libimpeller.dylib"));
            const patched_dylib = patch_cmd.addOutputFileArg("libimpeller.dylib");
            b.addNamedLazyPath("impeller_macos_dylib", patched_dylib);
            impeller_dyn_lib = patched_dylib.dirname();
            if (!static_impeller) {
                b.addNamedLazyPath("impeller_runtime_lib", patched_dylib);
            }
        } else if (target.result.os.tag == .macos and !static_impeller) {
            b.addNamedLazyPath("impeller_runtime_lib", impeller_lib.path(b, "libimpeller.dylib"));
        } else if (target.result.os.tag == .windows) {
            b.addNamedLazyPath("impeller_runtime_lib", impeller_lib.path(b, "impeller.dll"));
        } else if (target.result.os.tag == .linux and target.result.abi != .android and !static_impeller) {
            b.addNamedLazyPath("impeller_runtime_lib", impeller_lib.path(b, "libimpeller.so"));
        }

        const tc = b.addTranslateC(.{
            .root_source_file = impeller_inc.path(b, "impeller.h"),
            .target = target,
            .optimize = optimize,
        });
        tc.addIncludePath(impeller_inc);
        if (target.result.abi == .android) {
            tc.defineCMacro("_Nonnull", "");
            tc.defineCMacro("_Nullable", "");
            tc.defineCMacro("_Null_unspecified", "");
        }
        const c_imp_mod = tc.addModule("c_imp");

        configureImpellerModule(b, &sdk_cache, mod, impeller_inc, impeller_lib, impeller_dyn_lib, c_imp_mod, target, static_impeller);
        configureImpellerModule(b, &sdk_cache, test_mod, impeller_inc, impeller_lib, impeller_dyn_lib, c_imp_mod, target, static_impeller);
    } else if (backend == .native) {
        if (with_angle and native_drivers.gles) {
            if (angleDepName(target.result)) |ang| {
                if (b.dependencyLazy(ang.dep, .{})) |ad| {
                    registerAngleRuntimeLibs(b, target.result, ang.prefix, ad);
                    if (target.result.os.tag == .macos) macos_angle_dep = ad;
                } else |_| {
                    return error.LazyDependencyNeeded;
                }
            }
        }
        configureNativeModule(b, &sdk_cache, mod, target, native_drivers);
        configureNativeModule(b, &sdk_cache, test_mod, target, native_drivers);
    }

    const test_step = b.step("test", "Run unit and integration tests");
    const run_tests = b.addRunArtifact(b.addTest(.{
        .name = "zig-render-tests",
        .root_module = test_mod,
    }));
    if (macos_angle_dep) |ang_dep| {
        for ([_][]const u8{ "libEGL.dylib", "libGLESv2.dylib" }) |dylib| {
            const inst_ang = b.addInstallFileWithDir(ang_dep.path(dylib), .lib, dylib);
            run_tests.step.dependOn(&inst_ang.step);
        }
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
    if (backend == .impeller and (target.result.os.tag == .windows or !static_impeller)) {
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
        const cross_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = resolved,
            .optimize = .debug,
        });
        cross_mod.addImport("build_options", createBuildOptionsModule(b, .headless, .{}));
        const obj = b.addObject(.{
            .name = b.fmt("check-{s}", .{triple}),
            .root_module = cross_mod,
        });
        check_step.dependOn(&obj.step);
    }

    if (active_impeller_inc) |imp_inc| {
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
                .root_source_file = imp_inc.path(b, "impeller.h"),
                .target = resolved,
                .optimize = .debug,
            });
            cross_tc.addIncludePath(imp_inc);
            const cross_mod = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = resolved,
                .optimize = .debug,
                .link_libc = true,
            });
            cross_mod.addImport("build_options", createBuildOptionsModule(b, .impeller, .{}));
            cross_mod.addImport("c_imp", cross_tc.createModule());
            const obj = b.addObject(.{
                .name = b.fmt("check-impeller-{s}", .{triple}),
                .root_module = cross_mod,
            });
            check_step.dependOn(&obj.step);
        }
    }

    if (backend == .native) {
        for ([_][]const u8{
            "aarch64-macos",
            "x86_64-macos",
            "x86_64-linux-gnu",
            "aarch64-linux-gnu",
            "aarch64-linux-android",
            "x86_64-windows-gnu",
            "aarch64-windows-gnu",
        }) |triple| {
            const query = std.Target.Query.parse(.{ .arch_os_abi = triple }) catch @panic("invalid target triple");
            const resolved = b.resolveTargetQuery(query);
            const cross_opts_mod = createBuildOptionsModule(b, .native, native_drivers);
            const cross_mod = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = resolved,
                .optimize = .debug,
            });
            cross_mod.addImport("build_options", cross_opts_mod);
            const obj = b.addObject(.{
                .name = b.fmt("check-native-{s}", .{triple}),
                .root_module = cross_mod,
            });
            check_step.dependOn(&obj.step);

            if (resolved.result.os.tag == .windows) {
                const win_test_mod = b.createModule(.{
                    .root_source_file = b.path("src/lib.zig"),
                    .target = resolved,
                    .optimize = .debug,
                });
                win_test_mod.addImport("build_options", cross_opts_mod);
                const win_test_exe = b.addTest(.{
                    .name = b.fmt("check-test-native-{s}", .{triple}),
                    .root_module = win_test_mod,
                });
                check_step.dependOn(&win_test_exe.step);

                const win_ex_mod = b.createModule(.{
                    .root_source_file = b.path("src/example.zig"),
                    .target = resolved,
                    .optimize = .debug,
                });
                win_ex_mod.addImport("zig_render", cross_mod);
                const win_ex_exe = b.addExecutable(.{
                    .name = b.fmt("check-exe-native-{s}", .{triple}),
                    .root_module = win_ex_mod,
                });
                check_step.dependOn(&win_ex_exe.step);
            }
        }
    }

    const verify_step = b.step("verify", "Run tests, cross-target checks, and example smoke run");
    const run_example = b.addRunArtifact(example_exe);
    verify_step.dependOn(&run_tests.step);
    verify_step.dependOn(check_step);
    verify_step.dependOn(&run_example.step);
}

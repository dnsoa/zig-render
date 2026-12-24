const std = @import("std");
const builtin = @import("builtin");

const pkg_sheenbidi = @import("pkg/sheenbidi/build.zig");
const pkg_zlib = @import("pkg/zlib/build.zig");
const pkg_libpng = @import("pkg/libpng/build.zig");
const pkg_freetype = @import("pkg/freetype/build.zig");
const pkg_harfbuzz = @import("pkg/harfbuzz/build.zig");

pub const Backend = enum {
    headless,
    impeller,
    native,
};

pub const TextShaperMode = enum {
    auto,
    harfbuzz,
    pure_zig,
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
        mod.addSystemFrameworkPath(.{ .cwd_relative = b.fmt("{s}/System/Library/SubFrameworks", .{sdk}) });
        mod.addSystemIncludePath(.{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) });
        mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/usr/lib", .{sdk}) });
    }
};

fn resolveTextFlags(backend: Backend, t: std.Target, mode: TextShaperMode) struct { use_harfbuzz: bool, use_freetype: bool } {
    const use_hb = switch (mode) {
        .harfbuzz => true,
        .pure_zig => false,
        .auto => backend == .native,
    };
    // FreeType serves Linux/Android builds and `-Dbackend=headless -Dtext-shaper=harfbuzz` host tests.
    const use_ft = use_hb and (t.os.tag == .linux or backend == .headless);
    return .{ .use_harfbuzz = use_hb, .use_freetype = use_ft };
}

fn createBuildOptionsModule(
    b: *std.Build,
    backend: Backend,
    drivers: NativeDriverOptions,
    use_harfbuzz: bool,
    use_freetype: bool,
) *std.Build.Module {
    const opts = b.addOptions();
    opts.addOption(Backend, "backend", backend);
    opts.addOption(bool, "native_metal", drivers.metal);
    opts.addOption(bool, "native_gles", drivers.gles);
    opts.addOption(bool, "native_d3d11", drivers.d3d11);
    opts.addOption(bool, "native_vulkan", drivers.vulkan);
    opts.addOption(bool, "native_sw", drivers.sw);
    opts.addOption(bool, "use_harfbuzz", use_harfbuzz);
    opts.addOption(bool, "use_freetype", use_freetype);
    return opts.createModule();
}

const TextShaperLibs = struct {
    sheenbidi: ?*std.Build.Step.Compile = null,
    harfbuzz: ?*std.Build.Step.Compile = null,
    freetype: ?*std.Build.Step.Compile = null,
    libpng: ?*std.Build.Step.Compile = null,
    zlib: ?*std.Build.Step.Compile = null,
    sys_harfbuzz: bool = false,
    sys_freetype: bool = false,
    sys_libpng: bool = false,
    sys_zlib: bool = false,
    link_cpp: bool = false,

    fn applyTo(self: TextShaperLibs, mod: *std.Build.Module, enable_ft: bool) void {
        if (self.sheenbidi == null and self.harfbuzz == null and !self.sys_harfbuzz) return;
        mod.link_libc = true;
        if (self.link_cpp) mod.link_libcpp = true;
        if (self.sheenbidi) |sb| mod.linkLibrary(sb);
        if (self.harfbuzz) |hb| {
            mod.linkLibrary(hb);
        } else if (self.sys_harfbuzz) {
            mod.linkSystemLibrary("harfbuzz", .{});
        }
        if (enable_ft) {
            if (self.freetype) |ft| {
                mod.linkLibrary(ft);
            } else if (self.sys_freetype) {
                mod.linkSystemLibrary("freetype", .{});
            }
            if (self.libpng) |pl| {
                mod.linkLibrary(pl);
            } else if (self.sys_libpng) {
                mod.linkSystemLibrary("png", .{});
            }
            if (self.zlib) |zl| {
                mod.linkLibrary(zl);
            } else if (self.sys_zlib) {
                mod.linkSystemLibrary("z", .{});
            }
        }
    }
};

pub const TextLibSourceOptions = struct {
    system_zlib: bool = false,
    system_libpng: bool = false,
    system_freetype: bool = false,
    system_harfbuzz: bool = false,
};

fn buildTextShaperLibs(
    b: *std.Build,
    sdk_cache: *AppleSdkCache,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    use_harfbuzz: bool,
    use_freetype: bool,
    sources: TextLibSourceOptions,
) !TextShaperLibs {
    if (!use_harfbuzz) return .{};

    var out: TextShaperLibs = .{};
    const is_ios = target.result.os.tag == .ios;
    const need_apple_sdk = builtin.os.tag == .macos and
        (is_ios or (target.result.os.tag == .macos and !target.query.isNativeOs()));
    const apple_sdk_name: ?[]const u8 = if (is_ios)
        (if (target.result.abi == .simulator) "iphonesimulator" else "iphoneos")
    else
        null;

    const sb_dep = b.dependencyLazy("sheenbidi_src", .{}) catch return error.LazyDependencyNeeded;
    const sb_lib = pkg_sheenbidi.build(b, sb_dep, .{ .target = target, .optimize = optimize });
    if (need_apple_sdk) sdk_cache.addPaths(b, sb_lib.root_module, apple_sdk_name);
    out.sheenbidi = sb_lib;

    if (use_freetype) {
        const ft_custom_inc: std.Build.LazyPath = b.path("pkg/freetype/include");
        const sys_zlib = sources.system_zlib;
        const sys_png = sources.system_libpng;
        const sys_ft = sources.system_freetype;
        out.sys_zlib = sys_zlib;
        out.sys_libpng = sys_png;
        out.sys_freetype = sys_ft;

        var zlib_inc: ?std.Build.LazyPath = null;
        if (!sys_zlib) {
            const z_dep = b.dependencyLazy("zlib_src", .{}) catch return error.LazyDependencyNeeded;
            const z_lib = pkg_zlib.build(b, z_dep, .{ .target = target, .optimize = optimize });
            if (need_apple_sdk) sdk_cache.addPaths(b, z_lib.root_module, apple_sdk_name);
            out.zlib = z_lib;
            zlib_inc = z_dep.path(pkg_zlib.include_subpath);
        }

        var png_inc: ?std.Build.LazyPath = null;
        var png_gen_inc: ?std.Build.LazyPath = null;
        if (!sys_png) {
            const png_dep = b.dependencyLazy("libpng_src", .{}) catch return error.LazyDependencyNeeded;
            const png_out = pkg_libpng.build(b, png_dep, .{
                .target = target,
                .optimize = optimize,
                .zlib_lib = out.zlib,
                .zlib_inc = zlib_inc,
            });
            if (need_apple_sdk) sdk_cache.addPaths(b, png_out.lib.root_module, apple_sdk_name);
            out.libpng = png_out.lib;
            png_inc = png_dep.path(pkg_libpng.include_subpath);
            png_gen_inc = png_out.gen_include_dir;
        }

        if (!sys_ft) {
            const ft_dep = b.dependencyLazy("freetype_src", .{}) catch return error.LazyDependencyNeeded;
            const built_ft = pkg_freetype.build(b, ft_dep, ft_custom_inc, .{
                .target = target,
                .optimize = optimize,
                .libpng_lib = out.libpng,
                .libpng_inc = png_inc,
                .libpng_gen_inc = png_gen_inc,
                .zlib_lib = out.zlib,
                .zlib_inc = zlib_inc,
            });
            if (need_apple_sdk) sdk_cache.addPaths(b, built_ft.root_module, apple_sdk_name);
            out.freetype = built_ft;
        }
    }

    const sys_hb = sources.system_harfbuzz;
    out.sys_harfbuzz = sys_hb;
    if (!sys_hb) {
        const hb_dep = b.dependencyLazy("harfbuzz_src", .{}) catch return error.LazyDependencyNeeded;
        const hb_lib = pkg_harfbuzz.build(b, hb_dep, .{
            .target = target,
            .optimize = optimize,
        });
        if (need_apple_sdk) sdk_cache.addPaths(b, hb_lib.root_module, apple_sdk_name);
        out.harfbuzz = hb_lib;
        out.link_cpp = target.result.abi != .msvc;
    }

    return out;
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
                .flags = &.{ "-fobjc-arc", "-fno-sanitize=undefined", "-Wno-nullability-completeness" },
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
) void {
    const lp = zb.named_lazy_paths.get(named_key) orelse return;
    const inst = b.addInstallFileWithDir(lp, dest_dir, dest_name);
    step.dependOn(&inst.step);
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
) error{LazyDependencyNeeded}!void {
    return installRuntimeLibsFromBuilder(b, zr_dep.builder, step, target, dest_dir);
}

fn installRuntimeLibsFromBuilder(
    b: *std.Build,
    zb: *std.Build,
    step: *std.Build.Step,
    target: std.Build.ResolvedTarget,
    dest_dir: std.Build.InstallDir,
) error{LazyDependencyNeeded}!void {
    const t = target.result;

    if (t.os.tag == .windows) {
        installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "impeller.dll");
        installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_egl", "libEGL.dll");
        installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_gles", "libGLESv2.dll");
        installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_d3dcompiler", "d3dcompiler_47.dll");
    } else if (t.os.tag == .macos) {
        installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "libimpeller.dylib");
        installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_egl", "libEGL.dylib");
        installNamedRuntimeLib(b, zb, step, dest_dir, "angle_runtime_gles", "libGLESv2.dylib");
    } else if (t.os.tag == .linux and t.abi != .android) {
        installNamedRuntimeLib(b, zb, step, dest_dir, "impeller_runtime_lib", "libimpeller.so");
    }
}

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const backend = b.option(Backend, "backend", "Rendering backend (headless | impeller | native)") orelse .headless;
    const text_shaper = b.option(TextShaperMode, "text-shaper", "Text shaping engine (auto | harfbuzz | pure_zig)") orelse .auto;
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
    const compare_impeller = b.option(
        bool,
        "compare",
        "Build and run Impeller vs Native visual parity & performance comparison (default: false)",
    ) orelse false;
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

    const text_lib_sources: TextLibSourceOptions = .{
        .system_zlib = b.option(
            bool,
            "system-zlib",
            "Link system libz instead of vendored zlib (also enabled by -fsys=zlib)",
        ) orelse b.systemIntegrationOption("zlib", .{}),
        .system_libpng = b.option(
            bool,
            "system-libpng",
            "Link system libpng instead of vendored libpng (also enabled by -fsys=libpng)",
        ) orelse b.systemIntegrationOption("libpng", .{}),
        .system_freetype = b.option(
            bool,
            "system-freetype",
            "Link system freetype instead of vendored freetype (also enabled by -fsys=freetype)",
        ) orelse b.systemIntegrationOption("freetype", .{}),
        .system_harfbuzz = b.option(
            bool,
            "system-harfbuzz",
            "Link system harfbuzz instead of vendored harfbuzz (also enabled by -fsys=harfbuzz)",
        ) orelse b.systemIntegrationOption("harfbuzz", .{}),
    };

    var sdk_cache: AppleSdkCache = .{};
    const text_flags = resolveTextFlags(backend, target.result, text_shaper);
    const build_options_mod = createBuildOptionsModule(b, backend, native_drivers, text_flags.use_harfbuzz, text_flags.use_freetype);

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

    const host_text_libs = try buildTextShaperLibs(b, &sdk_cache, target, optimize, text_flags.use_harfbuzz, text_flags.use_freetype, text_lib_sources);
    host_text_libs.applyTo(mod, text_flags.use_freetype);
    host_text_libs.applyTo(test_mod, text_flags.use_freetype);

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

    // Verify vendored zlib/libpng export zero unprefixed symbols that would collide
    // with a host application's own static zlib or libpng.
    if (host_text_libs.zlib != null and host_text_libs.libpng != null and host_text_libs.freetype != null) {
        const iso_wf = b.addWriteFiles();
        const iso_src = iso_wf.add("symbol_isolation_test.zig",
            \\extern fn FT_Init_FreeType(alibrary: *?*anyopaque) c_int;
            \\extern fn FT_Done_FreeType(library: ?*anyopaque) c_int;
            \\extern fn z_zlibVersion() [*:0]const u8;
            \\extern fn zr_png_access_version_number() u32;
            \\
            \\// Deliberately define conflicting unprefixed host zlib & libpng symbols.
            \\export fn inflate(_: ?*anyopaque, _: c_int) c_int { return 0; }
            \\export fn deflate(_: ?*anyopaque, _: c_int) c_int { return 0; }
            \\export fn crc32(_: c_ulong, _: ?*const u8, _: c_uint) c_ulong { return 0; }
            \\export fn adler32(_: c_ulong, _: ?*const u8, _: c_uint) c_ulong { return 0; }
            \\export var z_errmsg: [10]?[*:0]const u8 = @splat(null);
            \\export fn png_create_read_struct(_: ?[*:0]const u8, _: ?*anyopaque, _: ?*anyopaque, _: ?*anyopaque) ?*anyopaque { return null; }
            \\export fn png_read_info(_: ?*anyopaque, _: ?*anyopaque) void {}
            \\export fn png_destroy_read_struct(_: ?*?*anyopaque, _: ?*?*anyopaque, _: ?*?*anyopaque) void {}
            \\
            \\test "vendored zlib/libpng symbols do not collide with host zlib/libpng" {
            \\    var lib: ?*anyopaque = null;
            \\    try @import("std").testing.expectEqual(@as(c_int, 0), FT_Init_FreeType(&lib));
            \\    defer _ = FT_Done_FreeType(lib);
            \\    try @import("std").testing.expect(z_zlibVersion()[0] != 0);
            \\    try @import("std").testing.expect(zr_png_access_version_number() >= 10600);
            \\}
            \\
        );
        const iso_mod = b.createModule(.{
            .root_source_file = iso_src,
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        iso_mod.linkLibrary(host_text_libs.freetype.?);
        iso_mod.linkLibrary(host_text_libs.libpng.?);
        iso_mod.linkLibrary(host_text_libs.zlib.?);
        const iso_test = b.addTest(.{
            .name = "check-zlib-libpng-symbol-isolation",
            .root_module = iso_mod,
        });
        test_step.dependOn(&b.addRunArtifact(iso_test).step);
    }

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

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/bench.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_mod.addImport("zig_render", mod);
    const bench_exe = b.addExecutable(.{
        .name = "zig-render-bench",
        .root_module = bench_mod,
    });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Build and run the production performance benchmark suite");
    bench_step.dependOn(&run_bench.step);

    const check_step = b.step("check", "Cross-target semantic check across desktop & mobile triples");

    // Hard architectural guardrail: `src/core/ir.zig` must compile and pass its unit tests
    // in complete isolation (zero `build_options`, zero `link_libc`/C modules, zero `text/` or `backends/`).
    const core_iso_test = b.addTest(.{
        .name = "check-core-ir-isolation",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/core/ir.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_core_iso_test = b.addRunArtifact(core_iso_test);
    test_step.dependOn(&run_core_iso_test.step);
    check_step.dependOn(&core_iso_test.step);

    const cmp_fmt_mod = b.createModule(.{
        .root_source_file = b.path("src/tests/compare_format.zig"),
        .target = target,
        .optimize = optimize,
    });
    const cmp_fmt_test = b.addTest(.{
        .name = "compare-format-tests",
        .root_module = cmp_fmt_mod,
    });
    test_step.dependOn(&b.addRunArtifact(cmp_fmt_test).step);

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
        cross_mod.addImport("build_options", createBuildOptionsModule(b, .headless, .{}, false, false));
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
            cross_mod.addImport("build_options", createBuildOptionsModule(b, .impeller, .{}, false, false));
            cross_mod.addImport("c_imp", cross_tc.createModule());
            const obj = b.addObject(.{
                .name = b.fmt("check-impeller-{s}", .{triple}),
                .root_module = cross_mod,
            });
            check_step.dependOn(&obj.step);
        }
    }

    if (backend == .native) {
        const tier1_opts_mod = createBuildOptionsModule(b, .native, native_drivers, false, false);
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
            const cross_mod = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = resolved,
                .optimize = .debug,
            });
            cross_mod.addImport("build_options", tier1_opts_mod);
            const obj = b.addObject(.{
                .name = b.fmt("check-native-{s}", .{triple}),
                .root_module = cross_mod,
            });
            check_step.dependOn(&obj.step);

            if (text_shaper != .pure_zig) {
                const is_builtin_libc_cross = (resolved.result.os.tag == .linux and resolved.result.abi == .gnu) or
                    (resolved.result.os.tag == .windows and resolved.result.abi == .gnu) or
                    (builtin.os.tag == .macos and resolved.result.os.tag == .macos and resolved.result.cpu.arch == builtin.cpu.arch);
                if (is_builtin_libc_cross) {
                    const hb_ft = (resolved.result.os.tag == .linux);
                    const hb_opts_mod = createBuildOptionsModule(b, .native, native_drivers, true, hb_ft);
                    const hb_libs = try buildTextShaperLibs(b, &sdk_cache, resolved, .debug, true, hb_ft, .{});
                    if (resolved.result.os.tag == .windows) {
                        // COFF `build-obj` cannot link static `.lib` archives directly; `win_test_exe`
                        // and `win_ex_exe` link the full Windows-GNU stack below.
                        if (hb_libs.sheenbidi) |sb| check_step.dependOn(&sb.step);
                        if (hb_libs.harfbuzz) |hb| check_step.dependOn(&hb.step);

                        const win_test_mod = b.createModule(.{
                            .root_source_file = b.path("src/lib.zig"),
                            .target = resolved,
                            .optimize = .debug,
                        });
                        win_test_mod.addImport("build_options", hb_opts_mod);
                        hb_libs.applyTo(win_test_mod, false);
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
                        const win_zig_mod = b.createModule(.{
                            .root_source_file = b.path("src/lib.zig"),
                            .target = resolved,
                            .optimize = .debug,
                        });
                        win_zig_mod.addImport("build_options", hb_opts_mod);
                        hb_libs.applyTo(win_zig_mod, false);
                        win_ex_mod.addImport("zig_render", win_zig_mod);
                        const win_ex_exe = b.addExecutable(.{
                            .name = b.fmt("check-exe-native-{s}", .{triple}),
                            .root_module = win_ex_mod,
                        });
                        check_step.dependOn(&win_ex_exe.step);
                    } else {
                        const hb_cross_mod = b.createModule(.{
                            .root_source_file = b.path("src/lib.zig"),
                            .target = resolved,
                            .optimize = .debug,
                        });
                        hb_cross_mod.addImport("build_options", hb_opts_mod);
                        hb_libs.applyTo(hb_cross_mod, hb_ft);
                        const hb_obj = b.addObject(.{
                            .name = b.fmt("check-native-hb-{s}", .{triple}),
                            .root_module = hb_cross_mod,
                        });
                        check_step.dependOn(&hb_obj.step);
                    }
                }
            } else if (resolved.result.os.tag == .windows) {
                const win_test_mod = b.createModule(.{
                    .root_source_file = b.path("src/lib.zig"),
                    .target = resolved,
                    .optimize = .debug,
                });
                win_test_mod.addImport("build_options", tier1_opts_mod);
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

    const compare_step = b.step("compare", "Run Impeller vs Native visual parity and performance comparison (requires -Dcompare=true)");
    if (!compare_impeller) {
        compare_step.dependOn(&b.addFail("pass -Dcompare=true (e.g. `zig build compare -Dcompare=true -Doptimize=ReleaseFast`) to run Impeller vs Native comparison").step);
    } else {
        var missing_imp = false;
        var cmp_imp_inc: ?std.Build.LazyPath = null;
        var cmp_imp_lib: ?std.Build.LazyPath = null;
        if (impeller_sdk_override) |sdk_root| {
            cmp_imp_inc = sdk_root.path(b, "include");
            cmp_imp_lib = sdk_root.path(b, "lib");
        } else {
            const dep_name = impellerDepName(target.result) orelse
                std.debug.panic("-Dcompare=true requires -Dimpeller-sdk-path=... on target '{s}'", .{
                    target.result.zigTriple(b.allocator) catch "unknown",
                });
            if (b.dependencyLazy(dep_name, .{})) |d| {
                cmp_imp_inc = d.path("include");
                cmp_imp_lib = d.path("lib");
            } else |_| {
                missing_imp = true;
            }
        }
        if (missing_imp) return error.LazyDependencyNeeded;

        const imp_inc = cmp_imp_inc.?;
        const imp_lib = cmp_imp_lib.?;
        var imp_dyn_lib = imp_lib;
        if (target.result.os.tag == .macos and builtin.os.tag == .macos and !static_impeller) {
            const patch_cmd = b.addSystemCommand(&.{
                "/bin/sh",
                "-c",
                "cp \"$1\" \"$2\" && chmod u+w \"$2\" && install_name_tool -id @rpath/libimpeller.dylib \"$2\" && (codesign --force --sign - --timestamp=none \"$2\" >/dev/null 2>&1 || true)",
                "patch-impeller-dylib-cmp",
            });
            patch_cmd.addFileArg(imp_lib.path(b, "libimpeller.dylib"));
            imp_dyn_lib = patch_cmd.addOutputFileArg("libimpeller.dylib").dirname();
        }

        const tc_cmp = b.addTranslateC(.{
            .root_source_file = imp_inc.path(b, "impeller.h"),
            .target = target,
            .optimize = optimize,
        });
        tc_cmp.addIncludePath(imp_inc);
        if (target.result.abi == .android) {
            tc_cmp.defineCMacro("_Nonnull", "");
            tc_cmp.defineCMacro("_Nullable", "");
            tc_cmp.defineCMacro("_Null_unspecified", "");
        }
        const c_imp_cmp_mod = tc_cmp.addModule("c_imp_cmp");

        const cmp_imp_zr_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = target,
            .optimize = optimize,
        });
        cmp_imp_zr_mod.addImport("build_options", createBuildOptionsModule(b, .impeller, native_drivers, false, false));
        configureImpellerModule(b, &sdk_cache, cmp_imp_zr_mod, imp_inc, imp_lib, imp_dyn_lib, c_imp_cmp_mod, target, static_impeller);

        const nat_text_flags = resolveTextFlags(.native, target.result, text_shaper);
        const cmp_nat_zr_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = target,
            .optimize = optimize,
        });
        cmp_nat_zr_mod.addImport("build_options", createBuildOptionsModule(b, .native, native_drivers, nat_text_flags.use_harfbuzz, nat_text_flags.use_freetype));
        const cmp_nat_text_libs = try buildTextShaperLibs(b, &sdk_cache, target, optimize, nat_text_flags.use_harfbuzz, nat_text_flags.use_freetype, text_lib_sources);
        cmp_nat_text_libs.applyTo(cmp_nat_zr_mod, nat_text_flags.use_freetype);
        configureNativeModule(b, &sdk_cache, cmp_nat_zr_mod, target, native_drivers);

        const imp_runner_mod = b.createModule(.{
            .root_source_file = b.path("src/tests/impeller_vs_native_runner.zig"),
            .target = target,
            .optimize = optimize,
        });
        imp_runner_mod.addImport("zig_render", cmp_imp_zr_mod);
        imp_runner_mod.addImport("compare_format", cmp_fmt_mod);
        const imp_runner = b.addExecutable(.{ .name = "zr-compare-impeller", .root_module = imp_runner_mod });

        const nat_runner_mod = b.createModule(.{
            .root_source_file = b.path("src/tests/impeller_vs_native_runner.zig"),
            .target = target,
            .optimize = optimize,
        });
        nat_runner_mod.addImport("zig_render", cmp_nat_zr_mod);
        nat_runner_mod.addImport("compare_format", cmp_fmt_mod);
        const nat_runner = b.addExecutable(.{ .name = "zr-compare-native", .root_module = nat_runner_mod });

        const verify_mod = b.createModule(.{
            .root_source_file = b.path("src/tests/impeller_vs_native_verify.zig"),
            .target = target,
            .optimize = optimize,
        });
        verify_mod.addImport("compare_format", cmp_fmt_mod);
        const cmp_verify = b.addExecutable(.{ .name = "zr-compare-verify", .root_module = verify_mod });

        const run_imp = b.addRunArtifact(imp_runner);
        run_imp.has_side_effects = true;
        run_imp.addArg("--out");
        const imp_cap = run_imp.addOutputFileArg("impeller_capture.bin");

        const run_nat = b.addRunArtifact(nat_runner);
        run_nat.has_side_effects = true;
        run_nat.addArg("--out");
        const nat_cap = run_nat.addOutputFileArg("native_capture.bin");

        const run_cmp_verify = b.addRunArtifact(cmp_verify);
        run_cmp_verify.has_side_effects = true;
        run_cmp_verify.addFileArg(imp_cap);
        run_cmp_verify.addFileArg(nat_cap);
        compare_step.dependOn(&run_cmp_verify.step);
    }
}

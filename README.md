# zig-render

A windowing-agnostic retained 2D vector, rich-typography, and zero-copy external-texture GPU compositing engine for Zig `0.17.1+`.

## Overview

`zig-render` separates retained 2D UI & media compositing from windowing frameworks (GLFW, SDL3, Cocoa, Win32, Wayland, Android `ANativeWindow`, iOS `UIView`) and from concrete graphics SDKs:

- **Zero windowing lock-in**: Bring your own OS window or offscreen target via `BackendDesc`, `PresentTarget`, and `RasterHooks`. Zero dependency on GLFW, SDL, JS runtimes, CSS, or widget trees.
- **Zero backend symbol leakage & lazy SDK fetching**: Public types (`Engine`, `DisplayList`, `Recorder`, `Path`, `Texture`, `Paragraph`, `FontContext`) expose zero `Impeller*`, `MTL*`, `GL*`, `ID3D11*`, `IDWrite*`, or `Vk*` symbols.
  - `-Dbackend=headless` (default): `0` bytes of C/C++ GPU SDK downloads, deterministic 2D recording & UTF-8/CJK paragraph metrics, pure-Zig `@Vector` SIMD CPU software rasterizer (`BackendDesc.software` -> `PresentTarget.cpu_rgba` premul/straight RGBA8, plus pure-Zig in-memory TrueType shaping & outline rasterization), and strict `std.testing.allocator` leak auditing.
  - `-Dbackend=native`: `0` bytes of external C/C++ GPU SDK downloads (`-Dwith-angle=false`) — modular layered architecture with pure-Zig 2D vector/SDF/path-tessellation/gradient-atlas core (`src/backends/native/native_2d.zig`), modular cross-platform typography (`src/text/{types,ttf,dwrite,atlas,font}.zig`), and a tagged-union `Engine` (`src/backends/native/engine.zig`) dispatching all 5 native drivers with fine-grained `-Dnative-{metal,gles,d3d11,vulkan,sw}` build toggles (N1: Apple Metal; N2: header-free OpenGL ES 3.0 / OpenGL 3.3 Core + EGL in `src/backends/native/gles.zig`; N3: header-free Windows Direct3D 11.1+ / DXGI / HLSL SM 5.0 in `src/backends/native/d3d11.zig`; N4: header-free Vulkan 1.1+ in `src/backends/native/vulkan.zig` with 2-frame-in-flight pipelining, canonical GLSL 450 sources in `shaders/`, and `DMABUF`/`AHB`/Win32 `VkSamplerYcbcrConversion` zero-copy; N5: deterministic pure-Zig `@Vector` SIMD CPU software rasterizer & cross-backend Golden Pixel Parity suite in `src/backends/native/sw.zig`).
  - `-Dbackend=impeller`: Lazily fetches **only** the active target's prebuilt Impeller `1.4.0` archive (plus opt-in prebuilt ANGLE `libEGL`/`libGLESv2` on Windows/macOS via `-Dwith-angle=true`) with zero source patches (`src/backends/impeller/engine.zig`), and exposes `installRuntimeLibs` for Windows/macOS/Linux runtime library staging.
- **5-platform zero-copy external textures (`NV12` / `BGRA8` / `RGBA8`)**: `PlatformBuffer` models native OS handles (`IOSurface`, `DXGI` NT shared handle with `IDXGIKeyedMutex`, `DMABUF` with DRM modifiers, `AHardwareBuffer`, and `cpu` fallback). `ExternalTextureRegistry` (`src/core/external_texture.zig`) provides generational ABA-safe stream slots, lock-free latest-wins publishing, and bounded multi-in-flight retirement queues (`MAX_RETIRING_PER_SLOT = 4`) keyed by `(window_id, frame_seq)`.
- **Dual-backend `PartialPresenter` & `VideoPresentCompositor`**:
  - **Apple Metal (`native/metal_present.m` + `src/util/metal_ffi.zig`)**: Persistent 1x `ZrMetalPartialBacking` + 64px-aligned `tileTexture`, inline MSL `VideoPresentCompositor` binding bi-planar `NV12` (`R8Unorm` + `RG8Unorm`) and `BGRA8`/`RGBA8` `IOSurfaceRef`s zero-copy on the same `MTLCommandBuffer`, `zrMetalPresentVideoOnly` (`0` UI draws when `CompositePlan.canSkipUiRaster()` is true), and `Accelerate` `vImage` SIMD `.inline_dl` optical fallback.
  - **OpenGL ES 3.0 + EGL (`src/backends/gles_compositor.zig`)**: Header-free dynamic `GlProcs` / `EglProcs` loader, runtime `detectImportCaps`, ESSL 3.00 planar (`NV12` / `RGBA` / Y-flipped 1x UI FBO) and `GL_OES_EGL_image_external_essl3` (`samplerExternalOES` for Linux `DMABUF` with DRM modifiers and Android `AHardwareBuffer`) shaders, GPU FBO `.inline_dl` staging (`stageExternalToRgba`), Windows ANGLE-D3D11 `ID3D11Device1::OpenSharedResource1` + `IDXGIKeyedMutex` `AcquireSync/ReleaseSync`, MSAA dirty-tile `glBlitFramebuffer`, and full `GlStateGuard`.
- **Retained `LayerTree`, multi-rect `DamageTracker`, and `CompositePlan`**:
  - Flat index-based `LayerTree` with zero raw widget pointers and zero steady-state heap allocations.
  - `DamageTracker` maintains up to `4` disjoint dirty rectangles (`DamageList`), tracking both UI `dl_gen` mutations and `ExternalTexture` `frame_gen` advances plus `3 * sigma` `BackdropFilter` blur halos.
  - `CompositePlan` automatically classifies each active external stream into `.present_underlay` (99% fast path: analytic rounded `DestinationOut` punch-hole in the persistent 1x UI backing + zero-copy native `NV12`/`EXTERNAL_OES` present compositing) or `.inline_dl` (1% optical fallback when overlapped by an upper `BackdropFilter` or fractional opacity).
  - `computePartialPlan` packs `1..4` dirty regions into a single 64px-aligned physical tile-atlas pass with 35%/50% full-frame fallback thresholds.
- **Lazy async `RasterThread` & `VsyncPacer`**: Spawns zero threads until first frame submission; coalesces rapid per-window submissions (`<= 2` in-flight) while unioning dirty regions so skipped intermediate frames never lose damage.

## Status & Roadmap

- **R0 (Completed)**: Complete public IR/API contract, `-Dbackend=headless` deterministic 2D recorder & UTF-8 rich-paragraph metrics/hit-testing, `ExternalTextureRegistry`, `LayerTree` + `DamageTracker`, `CompositePlan`, `PartialPlan`, `RasterThread` + `VsyncPacer`, and 5-target cross-checks.
- **R1 (Completed)**: `-Dbackend=impeller` integration with lazy per-target prebuilt Impeller `1.4.0` & ANGLE artifacts (`installRuntimeLibs`), unified `Engine`, dual-backend Metal (`IOSurface`) + GLES 3.0 (`GL_TEXTURE_EXTERNAL_OES` / ANGLE-D3D11 `IDXGIKeyedMutex`) `PartialPresenter` & `VideoPresentCompositor`, and hardware pixel-readback GPU tests across Apple Metal and ANGLE GLES 3.0 ([`docs/design.md`](docs/design.md)).
- **N1 (Completed)**: `-Dbackend=native` Step 1 — zero-download backend-agnostic Native 2D vector/SDF/path/gradient compiler (`src/native_2d.zig`), pure-Zig TrueType (`TTF`) + Apple CoreText typography & Shelf RGBA8 `GlyphAtlas` (`src/native_font.zig`), and pure Apple Metal GPU backend (`native/metal_native.m` + `src/native_backend.zig`) with full `PartialPresenter`, separable two-pass Gaussian `BackdropFilter`, and zero-copy `IOSurface` `NV12`/`BGRA8`/`RGBA8`.
- **N2 (Completed)**: `-Dbackend=native` Step 2 — header-free OpenGL ES 3.0 / OpenGL 3.3 Core + EGL native GPU backend (`src/native_gles.zig` + `src/gles_compositor.zig`, `GL_RGBA32UI` `usampler2D` primitive/clip data textures, 64px-aligned dirty-tile `glBlitFramebuffer`, separable two-pass Gaussian `BackdropFilter`, `0`-UI-raster `video_only` fast path, zero-copy `DMABUF`/`AHardwareBuffer` `samplerExternalOES` & Windows ANGLE-D3D11 `IDXGIKeyedMutex`, thread-safe `GlTexGraveyard`), plus TrueType Collection (`.ttc`) container parsing, ref-counted `SharedFontBlob`, and lazy Linux/Android system TrueType font discovery (`Roboto`/`NotoSans`/`DejaVu`/CJK fallback).
- **N3 (Completed)**: `-Dbackend=native` Step 3 — header-free Windows Direct3D 11.1+ / DXGI / HLSL SM 5.0 native GPU backend (`src/native_d3d11.zig`, `BackendDesc.d3d11` with automatic WARP fallback, `PresentTarget.dxgi_swapchain` / `.d3d11_rtv` / `.d3d11_offscreen`, `StructuredBuffer<ZrGpuPrim>` / `StructuredBuffer<ZrGpuClip>` 2D ubershader, 64px-aligned `CopySubresourceRegion` dirty-tile merge, two-pass Gaussian `BackdropFilter`, `0`-UI-raster `video_only` fast path, native `ID3D11Device1::OpenSharedResource1` + `IDXGIKeyedMutex` `DXGI_FORMAT_NV12` `R8_UNORM`/`R8G8_UNORM` zero-copy, and full `D3d11StateGuard`) paired with header-free DirectWrite typography (`IDWriteFactory2` `COLR`/`CPAL` color Emoji + custom `IDWriteFontFileLoader` memory fonts + `C:\Windows\Fonts` TTF/TTC fallback) and zero external DLLs.
- **N4 (Completed)**: `-Dbackend=native` Step 4 — header-free Vulkan 1.1+ native GPU backend (`src/native_vulkan.zig`, dynamic `vkGetInstanceProcAddr` across Linux/Android/Windows/MoltenVK, `BackendDesc.vulkan`, `PresentTarget.vk_image` / `.vk_swapchain` / `.vk_offscreen`, offline `SPV_ENV_VULKAN_1_1`-validated SPIR-V shaders, host-visible coherent `std430` `GpuPrim`/`GpuClip` SSBOs + 128B Push Constants, 64px-aligned `vkCmdCopyImage` dirty-tile merge, two-pass Gaussian `BackdropFilter`, `0`-UI-raster `video_only` fast path, thread-safe `VkTexGraveyard`, and zero-copy `DMABUF` + DRM modifiers / Android `AHardwareBuffer` / Windows `D3D11_TEXTURE` NT Handle + `VkWin32KeyedMutexAcquireReleaseInfoKHR` with immutable `VkSamplerYcbcrConversion`).
- **N5 (Completed)**: `-Dbackend=native` Step 5 — deterministic pure-Zig `@Vector` SIMD CPU offscreen software rasterizer & video compositor (`src/native_sw.zig`, `BackendDesc.software`, `PresentTarget.cpu_rgba` premultiplied & PNG-ready straight RGBA8, `SwOffscreenTarget`, 24.8 fixed-point Top-Left Fill Rule + 4-pixel-wide `@Vector` SIMD SDF/clip/blend, persistent 1x `SwWindowBacking` + 64px dirty-tile `PartialPlan.atlas`, `0`-UI-raster `video_only` sub-rect `NV12` BT.601/BT.709 compositing, works identically under `-Dbackend=headless` with zero GPU/window/download dependencies) and cross-backend hardware Golden Pixel Parity verification (`<= ±4/255` across `Software`, `Apple Metal`, `GLES 3.0`, `Direct3D 11`, and `Vulkan 1.1+`).

## Requirements

- **Zig `0.17.1`**

## Build & Verify

```sh
# Formatting & zero-download headless verification (unit tests + 5-target cross-check + example)
zig fmt --check build.zig build.zig.zon src
zig build verify --summary all

# Native GPU backend verification (Apple Metal + ANGLE GLES 3.0 + MoltenVK Vulkan + SIMD SW)
zig build verify -Dbackend=native --summary all
zig build check -Dbackend=native -Dwith-angle=false --summary all
zig build test -Dbackend=native -Doptimize=ReleaseFast --summary all
# Optional fine-grained native driver stripping (defaults: all true)
# zig build -Dbackend=native -Dnative-gles=false -Dnative-d3d11=false -Dnative-vulkan=false

# Impeller GPU backend verification (lazily fetches active target's Impeller + ANGLE archives)
zig build test -Dbackend=impeller --summary all
zig build test -Dbackend=impeller -Doptimize=ReleaseFast --summary all
zig build example -Dbackend=impeller --summary all
```

## Quick Start

Wire `zig_render` in your consumer `build.zig` (and stage dynamic runtime libraries alongside the executable — required on Windows, and on macOS/Linux when linking Impeller dynamically via `-Dstatic-impeller=false`; a no-op for static/headless builds):

```zig
const zig_render = @import("zig_render");

const zr_dep = b.dependency("zig_render", .{
    .target = target,
    .optimize = optimize,
    .backend = .impeller, // or .headless for zero-GPU unit tests
});
exe.root_module.addImport("zig_render", zr_dep.module("zig_render"));

try zig_render.installRuntimeLibs(b, zr_dep, b.getInstallStep(), target, .bin);
```

Initialize `Engine`, publish a native `NV12` frame, and present a damage-tracked `CompositePlan`:

```zig
const zr = @import("zig_render");

var engine = try zr.Engine.init(gpa, io, .metal); // or .{ .vulkan = .{} } / .{ .d3d11 = .{} } / .{ .gles = .{ ... } } / .software / .headless
defer engine.deinit();

var ext_reg = zr.ExternalTextureRegistry.init(gpa, io);
defer ext_reg.deinit();
const stream = try ext_reg.register();
defer ext_reg.unregister(stream);

_ = ext_reg.publish(stream, .{
    .width = 1920,
    .height = 1080,
    .color_space = .{ .matrix = .bt709, .range = .limited },
    .buffer = .{ .iosurface = .{ .surface = iosurface_ptr, .format = .nv12 } },
    .release = onFrameReleased,
    .release_ctx = frame_owner,
});

tree.clear();
const root = try tree.addRoot(gpa);
_ = try tree.addDisplayList(gpa, root, 1, .{ .dl = ui_dl, .local_bounds = viewport, .dl_gen = 1 });
const clip = try tree.addClipRRect(gpa, root, 2, .{ .rect = video_rect, .radii = zr.CornerRadii.all(12) });
_ = try tree.addExternalTexture(gpa, clip, 3, .{
    .cmd = .{ .stream = stream, .dst = video_rect },
    .frame_gen = ext_reg.frameGen(stream),
});

const dmg = try tracker.compute(gpa, &tree, viewport);
if (dmg.damage.hasAny()) {
    var plan = try zr.CompositePlan.build(gpa, &tree, dmg, viewport, paint_scale);
    defer plan.deinit(gpa);

    _ = engine.presentPlan(
        1,
        .{ .metal_layer = ca_metal_layer_ptr }, // or .{ .gl_fbo = 0 }
        2560,
        1600,
        next_seq,
        &plan,
        &ext_reg,
    );
    // Call on GPU completion (e.g. Metal addPresentedHandler / GLES fence) before recycling producer buffers.
    ext_reg.onFramePresented(1, next_seq);
}
```

## License

MIT

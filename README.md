# zig-render

A windowing-agnostic retained 2D vector, rich-typography, and zero-copy external-texture GPU compositing engine for Zig `0.17.1+`.

## Overview

`zig-render` separates retained 2D UI & media compositing from windowing frameworks (GLFW, SDL3, Cocoa, Win32, Wayland, Android `ANativeWindow`, iOS `UIView`) and from concrete graphics SDKs:

- **Zero windowing lock-in**: Bring your own OS window or offscreen target via `BackendDesc` and `RasterHooks`. Zero dependency on GLFW, SDL, JS runtimes, CSS, or widget trees.
- **Zero backend symbol leakage**: Public handles (`DisplayList`, `Path`, `Texture`, `Paragraph`, `FontContext`) expose zero `Impeller*`, `MTL*`, or `GL*` symbols. Compile-time `-Dbackend=headless | impeller | native` switches backends without changing a line of caller code.
- **5-platform zero-copy external textures (`NV12` / `BGRA8` / `RGBA8`)**: `PlatformBuffer` models native OS handles (`IOSurface`, `DXGI` NT shared handle with `IDXGIKeyedMutex`, `DMABUF` with DRM modifiers, `AHardwareBuffer`, and `cpu` fallback). `ExternalTextureRegistry` provides generational ABA-safe stream slots, lock-free latest-wins publishing, and bounded in-flight retirement tied to GPU presentation callbacks.
- **Retained `LayerTree`, multi-rect `DamageTracker`, and `CompositePlan`**:
  - Flat index-based `LayerTree` with zero raw widget pointers and zero steady-state heap allocations.
  - `DamageTracker` maintains up to `4` disjoint dirty rectangles (`DamageList`), tracking both UI `dl_gen` mutations and `ExternalTexture` `frame_gen` advances plus `3 * sigma` `BackdropFilter` blur halos.
  - `CompositePlan` automatically classifies each active external stream into `.present_underlay` (99% fast path: anti-aliased rounded `DstOut` punch-hole in the persistent 1x UI backing texture + zero-copy native `NV12`/`EXTERNAL_OES` present compositing, **skipping 2D UI rasterization completely when UI is static**) or `.inline_dl` (1% optical fallback when overlapped by an upper `BackdropFilter` or fractional opacity).
  - `computePartialPlan` packs `1..4` dirty regions into a single 64px-aligned physical tile-atlas pass with 35%/50% full-frame fallback thresholds.
- **Lazy async `RasterThread` & `VsyncPacer`**: Spawns zero threads until first frame submission; coalesces rapid per-window submissions (`<= 2` in-flight) while unioning dirty regions so skipped intermediate frames never lose damage.

## Status & Roadmap

- **R0 (Current)**: Complete public IR/API contract, `-Dbackend=headless` deterministic 2D recorder & UTF-8 rich-paragraph metrics/hit-testing, `ExternalTextureRegistry`, `LayerTree` + `DamageTracker`, `CompositePlan`, `PartialPlan`, `RasterThread` + `VsyncPacer`, cross-target checks (`macos`, `linux`, `windows`), and design specification ([`docs/design.md`](docs/design.md)).
- **R1**: `-Dbackend=impeller` integration with lazy per-target prebuilt SDK/ANGLE artifacts and dual-backend (Metal `IOSurface` + GLES 3.0 `GL_TEXTURE_EXTERNAL_OES` / ANGLE D3D11 `IDXGIKeyedMutex`) `PartialPresenter` + `VideoPresentCompositor`.
- **R2**: Downstream UI & media engine migration and optional lightweight `-Dbackend=native` SDF/glyph-atlas backend.

## Requirements

- **Zig `0.17.1`**

## Build & Verify

```sh
zig fmt --check build.zig build.zig.zon src
zig build test --summary all
zig build check
zig build example
zig build verify
```

## Quick Start

Wire `zig_render` in `build.zig`:

```zig
const zr_dep = b.dependency("zig_render", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("zig_render", zr_dep.module("zig_render"));
```

Record a UI layer, publish a native `NV12` frame, and submit a damage-tracked `CompositePlan`:

```zig
const zr = @import("zig_render");

var ext_reg = zr.ExternalTextureRegistry.init(gpa, io);
defer ext_reg.deinit();
const stream = try ext_reg.register();
defer ext_reg.unregister(stream);

_ = ext_reg.publish(stream, .{
    .width = 1920,
    .height = 1080,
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
    const plan = try zr.CompositePlan.build(gpa, &tree, dmg, viewport, paint_scale);
    try raster.submit(.{
        .window_id = 1,
        .phys_w = 2560,
        .phys_h = 1600,
        .frame_seq = next_seq,
        .plan = plan,
    });
}
```

## License

MIT

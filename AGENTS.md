# AGENTS.md — `dnsoa/zig-render` Engineering & Anti-Drift Guardrails

Target toolchain: **Zig `0.17.1`** (`build.zig.zon` `.minimum_zig_version = "0.17.1"`).

## 1. Core Architectural Invariants (Non-Negotiable)

1. **Strict Acyclic Layering & Zero Symbol Leakage**:
   - Dependency DAG: `src/core/` → `src/text/` & `src/util/` → `src/backends/` → `src/canvas.zig` / `src/lib.zig`.
   - `src/core/ir.zig` MUST compile and pass its unit tests in total isolation (`check-core-ir-isolation` in `build.zig`) with **zero** `build_options`, **zero** `link_libc` / C modules, and **zero** imports from `src/text/` or `src/backends/`. Pure-data query records (`ClusterRecord`, `PlaceholderBox`) live in `src/core/ir.zig` on `Paragraph.Inner` so editor queries execute in one backend-agnostic implementation.
   - Public types re-exported by `src/lib.zig` must never expose `Impeller*`, `MTL*`, `GL*`, `Vk*`, `ID3D11*`, `IDWrite*`, `hb_*`, or `FT_*` symbols.
2. **Zero-Download Headless Baseline**:
   - Default `zig build test` and `zig build verify` (`-Dbackend=headless`) MUST fetch **0 bytes** of external dependencies. Every external archive in `build.zig.zon` MUST be marked `.lazy = true` and resolved exclusively via `b.dependencyLazy` (and `"pkg"` must be listed in `build.zig.zon` `.paths` once `pkg/` is added).
3. **Two-Tier Cross-Target Check (Sysroot-Free 7-Target Zig + Bundled-Libc C/C++)**:
   - Use explicit `extern fn` C ABI declarations and headerless `dlopen` / dynamic proc tables instead of `b.addTranslateC` or host `<GL/*>`, `<vulkan/*>`, `<fontconfig/*>`, or `<android/*>` headers so all 7 targets (`aarch64-macos`, `x86_64-macos`, `x86_64-linux-gnu`, `aarch64-linux-gnu`, `aarch64-linux-android`, `x86_64-windows-gnu`, `aarch64-windows-gnu`) pass Zig semantic checks without target sysroots, while targets with Zig-bundled `libc`/`libc++` (`linux-gnu`, `windows-gnu`, and host `macos`) also compile all static C/C++ text libraries in `zig build check -Dbackend=native`.
4. **Zig `0.17.1` Idioms & Minimal Surgical Code**:
   - `@cImport` / `@cInclude` / `@cDefine` are removed in Zig 0.17 — use explicit `extern fn` FFI boundaries (or built-in `b.addTranslateC` where target SDK headers are guaranteed, such as `impeller.h`).
   - Use `@splat` (not `**`), `@backingInt` / `@fromBackingInt` (not `@intFromEnum` / `@enumFromInt`), `std.ArrayListUnmanaged` (`.empty`), `std.lang.Optimize`, and explicit `std.Io`.
   - Zero `what` comments or commented-out code; add a single-line `why` comment only for non-obvious platform/ABI workarounds or protocol constraints.
   - Do not add speculative options, single-use wrapper layers, or unrequested public knobs.

## 2. Issue #21 Typography & Rich-Text Anti-Drift Rules

All implementation work for [Issue #21](https://github.com/dnsoa/zig-render/issues/21) MUST follow [`docs/issue-21-text-shaping-plan.md`](docs/issue-21-text-shaping-plan.md) and its 4-PR serial file allowlists:

1. **NO Static Fontconfig / libxml2**: Never vendor or statically compile `fontconfig` or `libxml2`. Use headerless `dlopen("libfontconfig.so.1")` on Linux, dynamic NDK `ASystemFontIterator` on Android, and `IDWriteFactory2::GetSystemFontFallback` (`MapCharacters`) on Windows, with UAX #29 grapheme-cluster-atomic fallback and `VS15`/`VS16` presentation awareness.
2. **NO External `translate_c` / `apple-sdk` & Custom Slim FreeType Config**: Reuse `build.zig`'s built-in `AppleSdkCache`, declare C shaper/rasterizer symbols via explicit `extern fn`, ship custom `ftmodule.h`/`ftoption.h` locking `pkg/freetype` to the 17 modern C units (+ `pkg/zlib` & `pkg/libpng` for `CBDT` color emoji), and **never** define `HB_NO_AAT` (keep AAT + `hb_font_set_ptem` active; synchronize variable-font axes across both HarfBuzz and CoreText/DirectWrite/FreeType rasterizers with stable `font_id` hashing).
3. **Thread-Safe Shaping & Post-Wrap BiDi Reordering (UAX #9 L1/L2)**: Never hold an unlocked shared `hb_buffer_t` on `TypoContext` (use per-build local buffers reset with `hb_buffer_reset`, and pair Windows `TryGetFontTable` with `ReleaseFontTable` + `AddRef`/`Release` in `hb_blob_t` destroy callbacks). Never reorder BiDi runs per-span before line breaking: itemize across the full hard paragraph, shape with full paragraph context, apply `(x_offset, -y_offset)` without adding `x_offset` to `advance`, protect all Unicode cursive scripts from `letter_spacing` (trimming trailing line-end `letter_spacing`), and run UAX #9 L1/L2 visual reordering per wrapped line.
4. **Single-Point Merged Decoration Geometry in `native_2d.zig`**: Coalesce adjacent same-style decoration runs per visual line using font `post`/`OS/2` metrics first, fix the `np.glyphs.len == 0` early return so whitespace decorations render, and emit decorations once in `src/backends/native/native_2d.zig` (`6 * thickness` wavelength for `.wavy`) — never duplicate decoration shaders across drivers.
5. **Owned Slice Lifetimes & Locked Public Signatures**: Deep-copy `variations`, `family`, `locale`, and `ellipsis` inside `ParagraphBuilder` pools on `pushStyle`/`setParagraphStyle` to prevent dangling stack slices, and implement the exact public types and method signatures specified in `docs/issue-21-text-shaping-plan.md` §4–§5.

## 3. Mandatory Verification Gate Before Any Commit / PR

```bash
zig fmt --check src build.zig
zig build verify
zig build check -Dbackend=native -Dwith-angle=false
```

When touching GPU drivers, `native_2d.zig`, or `src/text/`, also run `zig build verify -Dbackend=native` (and `-Doptimize=ReleaseFast`), include `std.testing.FailingAllocator` OOM zero-leak coverage on new allocation paths, and verify `Software` vs hardware GPU readback parity (`<= ±4/255`).

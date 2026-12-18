# AGENTS.md — `dnsoa/zig-render` Engineering & Anti-Drift Guardrails

Target toolchain: **Zig `0.17.1`** (`build.zig.zon` `.minimum_zig_version = "0.17.1"`).

## 1. Core Architectural Invariants (Non-Negotiable)

1. **Strict Acyclic Layering & Zero Symbol Leakage**:
   - Dependency DAG: `src/core/` → `src/text/` & `src/util/` → `src/backends/` → `src/canvas.zig` / `src/lib.zig`.
   - `src/core/ir.zig` MUST compile in total isolation (`check-core-ir-isolation` in `build.zig`) with **zero** `build_options`, **zero** `link_libc` / translated C modules (`c_imp`, `c_text`), and **zero** imports from `src/text/` or `src/backends/`.
   - Public types re-exported by `src/lib.zig` must never expose `Impeller*`, `MTL*`, `GL*`, `Vk*`, `ID3D11*`, `IDWrite*`, `hb_*`, or `FT_*` symbols.
2. **Zero-Download Headless Baseline**:
   - Default `zig build test` and `zig build verify` (`-Dbackend=headless`) MUST fetch **0 bytes** of external dependencies. Every external archive in `build.zig.zon` MUST be marked `.lazy = true` and resolved exclusively via `b.dependencyLazy`.
3. **Sysroot-Free 7-Target Cross-Check**:
   - `zig build check -Dbackend=native` MUST succeed from a clean host without target Linux/Android/Windows sysroots (`aarch64-macos`, `x86_64-macos`, `x86_64-linux-gnu`, `aarch64-linux-gnu`, `aarch64-linux-android`, `x86_64-windows-gnu`, `aarch64-windows-gnu`). Use headerless `dlopen` / dynamic proc tables instead of host `<GL/*>`, `<vulkan/*>`, `<fontconfig/*>`, or `<android/*>` headers.
4. **Zig `0.17.1` Idioms & Minimal Surgical Code**:
   - `@cImport` / `@cInclude` / `@cDefine` are removed in Zig 0.17 — use built-in `b.addTranslateC` or explicit `extern fn` FFI boundaries.
   - Use `@splat` (not `**`), `@backingInt` / `@fromBackingInt` (not `@intFromEnum` / `@enumFromInt`), `std.ArrayListUnmanaged` (`.empty`), `std.lang.Optimize`, and explicit `std.Io`.
   - Zero `what` comments or commented-out code; add a single-line `why` comment only for non-obvious platform/ABI workarounds or protocol constraints.
   - Do not add speculative options, single-use wrapper layers, or unrequested public knobs.

## 2. Issue #21 Typography & Rich-Text Anti-Drift Rules

All implementation work for [Issue #21](https://github.com/dnsoa/zig-render/issues/21) MUST follow [`docs/issue-21-text-shaping-plan.md`](docs/issue-21-text-shaping-plan.md) and its 4-PR serial file allowlists:

1. **NO Static Fontconfig / libxml2**: Never vendor or statically compile `fontconfig` or `libxml2` (prevents dual-instance `.cache-8` `FcCompare` `SIGSEGV` and sysroot breakage). Use headerless `dlopen("libfontconfig.so.1")` on Linux and dynamic NDK `ASystemFontIterator` on Android with path-scan fallback.
2. **NO External `translate_c` or `apple-sdk` Packages**: Reuse `build.zig`'s built-in `AppleSdkCache` and `b.addTranslateC`. Keep `pkg/freetype` locked to the 18 modern C modules listed in `docs/issue-21-text-shaping-plan.md` §2.3.
3. **Post-Wrap BiDi Reordering Only (UAX #9 L1/L2)**: Never reorder BiDi runs per-span before line breaking. Itemize paragraph BiDi levels across the full hard paragraph, shape runs with full paragraph context (`hb_buffer_add_utf8`), wrap lines on grapheme/break boundaries, and apply UAX #9 L1/L2 visual reordering per wrapped visual line. Never apply `letter_spacing` inside Arabic cursive joins or between a base glyph and zero-advance combining marks.
4. **Single-Point Decoration Geometry in `native_2d.zig`**: Implement `underline`, `overline`, and `line_through` (`solid`, `double`, `dotted`, `dashed`, `wavy`) once in `src/backends/native/native_2d.zig` reusing analytic SDF rects and `ir.buildDashedPathOps` + `emitStrokePath` — never duplicate decoration shaders across Metal/GLES/D3D11/Vulkan/SW drivers.
5. **Locked Public Signatures**: Implement the exact `TextStyle`, `ParagraphStyle`, `InlinePlaceholder`, `CaretAffinity`, `TextPosition`, `CaretMetrics`, `TextBox`, and `Paragraph` method signatures specified in `docs/issue-21-text-shaping-plan.md` §4–§5.

## 3. Mandatory Verification Gate Before Any Commit / PR

```bash
zig fmt --check src build.zig
zig build verify
zig build check -Dbackend=native -Dwith-angle=false
```

When touching GPU drivers, `native_2d.zig`, or `src/text/`, also run `zig build verify -Dbackend=native` (and `-Doptimize=ReleaseFast`), include `std.testing.FailingAllocator` OOM zero-leak coverage on new allocation paths, and verify `Software` vs hardware GPU readback parity (`<= ±4/255`).

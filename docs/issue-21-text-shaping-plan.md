# zig-render Issue #21 优化实施方案：跨平台复杂文本塑形、富文本属性与编辑器选区架构

> 适用仓库：`dnsoa/zig-render`（基线 `main` @ `a67874d`）｜工具链：**Zig `0.17.1`**｜关联议题：[Issue #21](https://github.com/dnsoa/zig-render/issues/21)｜参考蓝本：`ghostty-org/ghostty` `pkg/`（MIT）

## 0. 现状代码审计与五个关键工程发现

结合 Issue #21 的诉求对当前 `dnsoa/zig-render` 源码（`build.zig`、`src/core/ir.zig`、`src/text/{types,font,ttf,dwrite,atlas}.zig`、`native/metal_native.m`、`src/backends/native/native_2d.zig`、`src/backends/impeller/engine.zig` 及 `impeller.h`）与 `ghostty/pkg` 主干逐文件对照后，以下五个事实直接决定实施方案的边界：

1. **Windows `dwrite.zig` 目前同样没有复杂脚本塑形、系统级 Font Fallback 与稳定字体哈希**：
   `src/text/dwrite.zig` 的 `shapeSegment` 当前仅按 UTF-8 码点逐个调用 `IDWriteFontFace::GetGlyphIndicesW` 与 `GetDesignGlyphMetrics`，**并未接入 `IDWriteTextAnalyzer` 的 GSUB/GPOS 塑形与 BiDi 分段**，且回退列表硬编码为 7 个字体家族（缺失阿拉伯、希伯来、天城文、泰语等系统字体）；此外 `dwrite.zig:436` 的 `hashFacePtr` 直接哈希 COM 裸指针地址（释放后堆地址复用会导致 `GlyphAtlas` 静默串字），`native/metal_native.m` 的 `zrHashCtFont` 也未混入可变字体轴坐标。
2. **macOS `zrCtShapeLine` 目前在断行前按独立 Span 调用 `CTLine`，跨 Span BiDi 与折行视觉顺序有缺陷**：
   `src/text/font.zig` 在 `shapeSpanIntoAtoms` 中按样式 Span 切分后逐段调用 `zrCtShapeLine`（`CTLineCreateWithAttributedString`），随后在逻辑顺序上折行。根据 Unicode UAX #9 规则 L1/L2，**双向文本必须在确定段落基础方向并完成折行后，按“每一视觉行”独立做 BiDi 视觉重排**；按 Span 提前重排会导致跨样式混排折行后顺序错乱。
3. **直接照搬 `ghostty/pkg` 全家桶或滥用 `b.addTranslateC` 会破坏 `zig-render` 的核心门禁**：
   - **静态打包 `pkg/fontconfig` + `pkg/libxml2` 的崩溃隐患**：Ghostty 静态编译 Fontconfig 与 libxml2 并维护 5 个目录的 Autoconf 生成头文件；当宿主进程（如 GTK/Mesa/桌面窗口层）同时动态加载系统 `libfontconfig.so.1` 时，双实例符号介入与 `.cache-8` mmap 偏移不一致触发了 `FcCompare` `SIGSEGV`（Ghostty `#10432`）。
   - **外部 `pkg/translate-c` / `pkg/apple-sdk` 与无 sysroot 交叉检查的冲突**：Ghostty 依赖外部 `translate_c` 包与 `pkg/apple-sdk`（曾触发下游 `error.DarwinSdkNotFound`，Ghostty `#10651`）；同时 Zig 并不内置 Android Bionic `libc` 头文件，若在 `aarch64-linux-android` 无 NDK sysroot 下对 C 头文件跑 `b.addTranslateC` 或强开 `link_libc = true`，会直接破坏现有的零 sysroot 交叉检查。
4. **`ghostty/pkg` 面向等宽终端网格，不含 UAX #9 BiDi 与富文本断行组件**：
   终端按固定单元格排布，因此 `ghostty/pkg` 只有 `freetype` 与 `harfbuzz`，没有双向文本重排库（如 `SheenBidi`）和富文本比例字体断行器。
5. **预编译 `impeller` C API（`1.4.0`）存在明确的富文本接口边界**：
   实测 `impeller.h` 原生提供 `ImpellerTextDecoration`、`SetMaxLines`、`SetEllipsis`、`SetLocale`、`Justify`/`Start`/`End`、`ImpellerLineMetricsIsHardbreak`、`GetMinIntrinsicWidth` 与 `ImpellerParagraphCreateGlyphInfoAtCodeUnitIndexNew`，但 **未暴露** `letter_spacing`、`word_spacing`、`FontVariation`、`AddPlaceholder` 与 `GetRectsForRange`，且 `SetTextDirection` 仅接受 `LTR`/`RTL`（无 `.auto`），方案必须显式定义跨后端降级契约与 `Paragraph.Inner` 统一查询模型。

## 1. 参考 `ghostty/pkg` 的裁剪与优化取舍矩阵

优化方案汲取 `ghostty/pkg`（MIT 许可证）**“树内 `pkg/<name>/build.zig` 薄构建层 + `build.zig.zon` `.lazy = true` 懒加载上游源码包 + `-fsys` 系统库逃生舱”** 的核心范式，同时剔除终端历史包袱并采用零头文件显式 `extern fn` C ABI：

| 组件维度 | `ghostty/pkg` 原始做法 | `zig-render` 优化后方案 | 优化收益 |
| :--- | :--- | :--- | :--- |
| **HarfBuzz** | `pkg/harfbuzz`：单文件 `src/harfbuzz.cc` Unity Build，依赖 `pkg/macos` + `pkg/apple-sdk` + 外部 `translate_c` | 保留 **`src/harfbuzz.cc` 单 TU Unity Build**（HarfBuzz `11.0.x`，**保持 AAT shaper 开启**）与 MSVC `-fno-sanitize=undefined` / `link_libcpp` 守卫；Zig 侧采用显式 `extern fn` FFI（零 `translate-c` 头文件依赖），支持 `hb-ft`（Linux/Android）与 `hb_face_create_for_tables`（macOS/Windows 零拷贝读系统字体表并缓存 `hb_face_t`） | 五端共享一致的 OpenType / AAT 塑形与断行宽度；消除 `translate-c` 对目标 sysroot 头文件的耦合 |
| **FreeType + PNG** | `pkg/freetype`：编译全部 40 个模块（含 X11 `bdf`/`pcf`/`type1`/`pfr`/`winfnt`/`bzip2`/`lzw`/`svg`） | 仅在 **Linux / Android**（及显式 `-Dtext-shaper=harfbuzz` 的 `headless` 对拍）按需编译；通过定制 `ftmodule.h`/`ftoption.h` **精确裁剪至 17 个 C 编译单元**，并配套轻量 `pkg/zlib` + `pkg/libpng`（`-DFT_CONFIG_OPTION_USE_PNG=1`）解码 `NotoColorEmoji.ttf` (`CBDT/CBLC`) | 剔除 57% 传统格式死代码且 `ftinit.c` 零悬空驱动引用，补齐 `.otf`（CFF/CFF2）、可变字体与 Linux/Android 彩色 Emoji；macOS/Windows 保持 0 FreeType 体积 |
| **BiDi (UAX #9)** | 无（终端等宽网格未引入） | 新增树内 **`pkg/sheenbidi`**：包装上游 `Tehreer/SheenBidi`（纯 C99 零依赖，`-DSB_CONFIG_UNITY` 编译单文件 `Source/SheenBidi.c`） | 约 45 KB 获得完整 Unicode UAX #9 段落方向探测、镜像括号与折行后视觉重排 |
| **系统字体发现与回退** | `pkg/fontconfig` + `pkg/libxml2` 静态编译 + 5 目录 Autoconf `override/` 头文件 | **不引入 `pkg/fontconfig` 与 `pkg/libxml2`**。Linux 走零头文件 `dlopen("libfontconfig.so.1")`（含 `FC_LANG`）；Android 走 NDK `ASystemFontIterator`；Windows 走 `IDWriteFactory2::GetSystemFontFallback` (`MapCharacters`)；macOS 走 CoreText 级联回退 | 根除双实例 `FcCompare` 崩溃，省去 `libxml2` 编译，全球复杂脚本与 Emoji 以字素簇为单位精准回退 |
| **字素簇与断行 (UAX #29 / #14)** | 依赖重型生成表与终端宽度表 | 在 `src/text/unicode.zig` 实现**纯 Zig 紧凑两级索引表**（UAX #29 扩展字素簇含 GB3 CRLF/ZWJ/Indic + UAX #14 基础断行属性，< 35 KB 只读表，0 C 依赖） | `-Dbackend=headless` 默认 0 外部下载即可运行全部字素簇光标、选区矩形与富文本属性单测 |

## 2. 模块分层与构建系统接入（Zig `0.17.1`）

### 2.1 严格无环目录演进与 `Paragraph.Inner` 跨层查询设计

延续 PR #25 建立的无环分层（`src/core/` 绝不导入 `src/text/`、`build_options` 或任何 C 符号，由 `build.zig` 的 `check-core-ir-isolation` 编译与单测硬门禁守护）：

- **跨层查询契约（纯数据值类型下沉至 `ir.zig`，零 VTable 膨胀）**：
  将 `ClusterRecord` 与 `PlaceholderBox` 定义为 `src/core/ir.zig` 中的后端无关纯数据值类型，作为切片 `clusters: []ClusterRecord` 与 `placeholders: []PlaceholderBox` 直接存储在 `Paragraph.Inner` 上（随 `Paragraph.release()` 统一释放）。所有编辑器查询方法（`prev/next/snapToGraphemeBoundary`、`hitTestPoint`、`caretMetricsForPosition`、`moveCaretVertical`、`selectionRects`、`selectionRectsBuf`、`placeholderRects`）**全部在 `src/core/ir.zig` 中基于 `Paragraph.Inner.{text, lines, clusters, placeholders}` 单点实现**：
  - `-Dbackend=native`（及注册了内存字体的 `headless`）：由 `src/text/layout.zig` 在排版阶段直接填充 `clusters` 与 `placeholders`；
  - `-Dbackend=headless`（`native_typo == null` 未加载任何字体的快速路径）：`CanvasHooks` 新增可选钩子 `paragraph_build_headless`，在 `src/canvas.zig` 中绑定至 `src/text/layout.zig` 的无字体度量构建器（复用 `src/text/unicode.zig` 完整 UAX #29 字素簇切分产出精确 `clusters`）；仅当独立测试直接实例化 `ir.BoundBuilders(&ir.noop_hooks, false)` 时，`ir.zig` 内置保底按 UTF-8 码点（合并 `\r\n` 为单簇）生成 `clusters`；
  - `-Dbackend=impeller`：在 `src/backends/impeller/engine.zig` 的 `paragraphBuild` 中通过 `ImpellerParagraphCreateGlyphInfoAtCodeUnitIndexNew` 一次性遍历提取每簇边界与方向写入 `Paragraph.Inner.clusters`，使三套后端共享同一套选区合并与光标亲和度算法。

```mermaid
flowchart TD
    Facade["src/lib.zig + src/canvas.zig (公开 API 与 CanvasHooks 装配)"]
    Core["src/core/ir.zig (TextStyle / ParagraphStyle / ClusterRecord / Paragraph 单点编辑器查询实现)"]
    Uni["src/text/unicode.zig (纯 Zig UAX #29 字素簇 / UAX #14 断行 / VS15&VS16 识别)"]
    Layout["src/text/layout.zig (统一分段、断行、justify、ellipsis、ClusterRecord 构建)"]
    Shaper["src/text/shaper_hb.zig (显式 extern fn HarfBuzz + SheenBidi 塑形与 hb_face 缓存)"]
    SysFont["src/text/{font.zig, freetype.zig, sys_fontconfig.zig, dwrite.zig, ttf.zig, atlas.zig}"]
    Pkg["pkg/{freetype, harfbuzz, sheenbidi, zlib, libpng}/build.zig (按需懒加载静态库)"]
    Nat2D["src/backends/native/native_2d.zig (字形图集批次 + 连续合并装饰线几何渲染)"]
    Imp["src/backends/impeller/engine.zig (Impeller 属性映射 + GlyphInfo 转 ClusterRecord)"]

    Facade --> Core
    Facade --> Layout
    Facade --> Nat2D
    Facade --> Imp
    Layout --> Core
    Layout --> Uni
    Layout --> Shaper
    Layout --> SysFont
    Shaper --> Pkg
    SysFont --> Pkg
    Nat2D --> Core
    Nat2D --> SysFont
    Imp --> Core
```

### 2.2 构建选项、懒加载与两级交叉编译门禁（`build.zig` + `build.zig.zon`）

1. **`-Dtext-shaper` 构建选项**：
   ```zig
   pub const TextShaperMode = enum {
       /// 默认策略：
       /// - backend == .headless: pure_zig（0 外部包下载，毫秒级编译）
       /// - backend == .native: 目标具备可用 libc/SDK 时启用 harfbuzz（HarfBuzz + SheenBidi 统一塑形，
       ///   Linux/Android 额外编译精简 FreeType + zlib + libpng）；无 NDK sysroot 的裸交叉检查自动切 pure_zig
       /// - backend == .impeller: 使用预编译 Impeller 内置排版引擎
       auto,
       harfbuzz,
       pure_zig,
   };
   ```
2. **`build.zig.zon` 懒加载与包路径完整性**：
   - 所有新增上游源码归档（`harfbuzz_src`、`sheenbidi_src`、`freetype_src`、`zlib_src`、`libpng_src`）必须全部标记 `.lazy = true`，仅在 `resolved_shaper == .harfbuzz` 时由 `b.dependencyLazy` 按需拉取；
   - **`build.zig.zon` 的 `.paths` 列表必须同步加入 `"pkg"`**，确保下游项目（如 `zi`）通过 Zig 包管理器依赖 `zig-render` 时包含完整的树内构建脚本与定制头文件。
3. **显式 `extern fn` C ABI 与两级 `zig build check` 门禁（解决 Android/异构宿主无 sysroot 矛盾）**：
   - **不用 `b.addTranslateC` 翻译 C 文本库头文件**：`src/text/shaper_hb.zig` 与 `src/text/freetype.zig` 对所需的约 45 个 HarfBuzz / SheenBidi / FreeType C 符号与不透明指针采用纯 Zig 显式 `extern fn` 声明（与 `src/text/types.zig`、`src/text/dwrite.zig` 一致），彻底解除 Zig 语义分析对目标平台 `<stdlib.h>` / Bionic NDK 头文件的依赖。
   - **Tier-1（七目标零 sysroot Zig 全语义检查）**：`zig build check -Dbackend=native -Dtext-shaper=pure_zig` 在任意干净宿主机上覆盖全部 7 个目标（`aarch64-macos`、`x86_64-macos`、`x86_64-linux-gnu`、`aarch64-linux-gnu`、`aarch64-linux-android`、`x86_64-windows-gnu`、`aarch64-windows-gnu`），无需安装 Linux/Windows/Android NDK sysroot。
   - **Tier-2（内置 libc/libcxx 目标的完整 C/C++ 静态库交叉编译检查）**：在 `zig build check -Dbackend=native`（默认 `auto`）中，对 Zig 自带完整 `libc` + `libc++` 的目标（`x86_64-linux-gnu`、`aarch64-linux-gnu`、`x86_64-windows-gnu`、`aarch64-windows-gnu` 及 macOS 宿主机上的 `aarch64/x86_64-macos`）完整编译 `SheenBidi.c`、`harfbuzz.cc` 及 Linux 目标下的 17 模块 `FreeType + zlib + libpng`；`aarch64-linux-android` 在未传 `--libc` / NDK sysroot 时在 `check` 中自动走 Tier-1 Zig 语义检查，在传入 NDK sysroot 的 Android CI 目标中走完整 C/C++ 编译链接。

### 2.3 `pkg/` 子目录编译清单与定制头文件规范

- **`pkg/sheenbidi/build.zig`**：仅编译 `Source/SheenBidi.c`（1 个编译单元），C 参数 `&.{"-DSB_CONFIG_UNITY", "-fno-sanitize=undefined"}`。
- **`pkg/harfbuzz/build.zig`**：仅编译 `src/harfbuzz.cc`（1 个编译单元）：
  - 公共宏：`"-DHAVE_STDBOOL_H"`, `"-DHB_NO_DEPRECATED"`, `"-fno-sanitize=undefined"`（**严禁定义 `HB_NO_AAT`**，必须保留 AAT `morx`/`kerx`/`trak` 塑形器以支持 macOS/iOS 系统字体 San Francisco、PingFang、Apple Color Emoji 与 Geeza Pro）；
  - POSIX 宏：`"-DHAVE_UNISTD_H"`, `"-DHAVE_SYS_MMAN_H"`, `"-DHAVE_PTHREAD=1"`；
  - Linux / Android / Headless-FT 附加宏：`"-DHAVE_FREETYPE=1"`, `"-DHAVE_FT_GET_VAR_BLEND_COORDINATES=1"`, `"-DHAVE_FT_SET_VAR_BLEND_COORDINATES=1"`, `"-DHAVE_FT_DONE_MM_VAR=1"`, `"-DHAVE_FT_GET_TRANSFORM=1"`；
  - Windows MSVC 守卫：`link_libcpp = (target.result.abi != .msvc)`。
- **`pkg/freetype/build.zig` + `pkg/zlib/build.zig` + `pkg/libpng/build.zig`**：
  - 在 `pkg/freetype/include/` 下内置裁剪定制版 **`ftmodule.h` 与 `ftoption.h`**（仅注册 `truetype_driver_class`、`cff_driver_class`、`sfnt_module_class`、`autofit_module_class`、`ft_smooth_renderer_class`、`pshinter_module_class`、`psnames_module_class` 共 7 个模块，开启 `FT_CONFIG_OPTION_USE_PNG` 与 `FT_CONFIG_OPTION_SYSTEM_ZLIB`，关闭 `BDF`/`PCF`/`Type1`/`LZW`/`BZIP2`），通过 `-DFT2_BUILD_LIBRARY` 与 `-DFT_CONFIG_MODULES_H="ftmodule.h"` 编译，杜绝 `ftinit.c` 引用已裁剪驱动符号；
  - 严格锁定以下 **17 个 C 编译单元**（已剔除无用的 `ftgzip.c`、`raster.c`、`ftstroke.c` 及全部 X11/PostScript Type1 旧格式，列表固定写入 `pkg/freetype/build.zig` 常量切片，禁止追加 legacy 格式驱动）：
    1. `src/base/ftbase.c`
    2. `src/base/ftbbox.c`
    3. `src/base/ftbitmap.c`
    4. `src/base/ftglyph.c`
    5. `src/base/ftinit.c`
    6. `src/base/ftmm.c`
    7. `src/base/ftsynth.c`
    8. `src/base/ftdebug.c`（Windows 下为 `builds/windows/ftdebug.c`）
    9. `ftsystem.c`（Linux 用 `builds/unix/ftsystem.c`，Windows 用 `builds/windows/ftsystem.c`，其余用 `src/base/ftsystem.c`）
    10. `src/sfnt/sfnt.c`
    11. `src/truetype/truetype.c`
    12. `src/cff/cff.c`（含 CFF 与 CFF2）
    13. `src/psaux/psaux.c`
    14. `src/pshinter/pshinter.c`
    15. `src/psnames/psnames.c`
    16. `src/autofit/autofit.c`
    17. `src/smooth/smooth.c`
  - 配套静态链接树内 `pkg/zlib` 与 `pkg/libpng`（支持 `-fsys=freetype -fsys=harfbuzz -fsys=zlib -fsys=libpng` 切换系统动态库），保证 Linux / Android 下 `NotoColorEmoji.ttf`（`CBDT/CBLC` PNG 位图）开箱可用。

## 3. 五端统一的复杂文本塑形、生命周期与可变字体管线

### 3.1 “塑形统一、光栅原生”跨平台策略与线程安全缓存契约

| 平台 (`-Dbackend=native`) | 字素簇级字体发现与回退 | OpenType / AAT 塑形 & BiDi | 字形光栅化 (`GlyphAtlas`) |
| :--- | :--- | :--- | :--- |
| **macOS / iOS** | CoreText (`CTFontCreateForString`，传入 `locale`）+ 内存 `CGFontRef` | **SheenBidi + HarfBuzz**（缓存 `CGFontCopyTableForTag` 构建的 `hb_face_t`，保留 AAT + `hb_font_set_ptem`） | CoreGraphics `zrCtRasterizeGlyph`（同步 `kCTFontVariationAttribute` 变体轴） |
| **Windows** | DirectWrite `IDWriteFactory2::GetSystemFontFallback` (`MapCharacters` + `locale`) + `DwMemLoader` | **SheenBidi + HarfBuzz**（缓存 `IDWriteFontFace::TryGetFontTable` 构建的 `hb_face_t`） | DirectWrite `dwrite.rasterizeGlyph`（Win10 RS3+ 通过 `IDWriteFontFace5` 同步变体轴） |
| **Linux** | 零头文件 `dlopen("libfontconfig.so.1")`（`FcFontSort`/`FcFontMatch` + `FC_LANG` + `FcCharSet`）+ 路径扫描保底 | **SheenBidi + HarfBuzz** (`hb_ft_font_create_referenced` + `hb_font_set_ptem`) | **FreeType**（灰度 AA + `FT_LOAD_COLOR` `CBDT`/`COLRv0` 转预乘 RGBA8） |
| **Android** | NDK API 29+ `ASystemFontIterator` / `AMatchingFont`（`libandroid.so` 动态符号）+ `/system/fonts` 保底 | **SheenBidi + HarfBuzz** (`hb-ft` + `hb_font_set_ptem`) | **FreeType**（支持 Roboto 可变字体与 `NotoColorEmoji.ttf`） |
| **Headless (`pure_zig` 默认)** | 内存注册字体 (`registerMemoryFont`) | 纯 Zig UAX #29 字素簇 + 基础 LTR/单行 BiDi + `TtfFont` `cmap`/`hmtx` | 纯 Zig `TtfFont` 4x 超采样扫描线光栅化（0 外部依赖） |

**并发安全与 FFI 生命周期硬约束**：
1. **`hb_buffer_t` 线程安全与 `hb_buffer_reset`**：`TypoContext` 可被多线程并发读取，**严禁在 `TypoContext` 上裸持无锁单例 `hb_buffer_t`**。每次 `paragraphBuild` 在当前调用栈帧内创建 1 个局部 `hb_buffer_t`（`defer hb_buffer_destroy(buf)`），在段内多个 `ItemRun` 循环间调用 **`hb_buffer_reset(buf)`**（而非 `hb_buffer_clear_contents`，确保彻底清空上次残留的 `direction`/`script`/`language`/`flags` 同时复用内部缓冲区容量）。
2. **`hb_face_t` 惰性缓存与稳定 `font_id`（修复指针地址复用 Bug）**：
   - 为每个加载的字体实体（`MemoryFontEntry`、`SharedFontBlob`、系统缓存的 `CTFont`/`IDWriteFontFace`/`FT_Face`）分配进程内全局原子单调递增的 `font_id: u64`（彻底取代 `dwrite.zig:436` 中直接哈希 COM 裸指针的 `hashFacePtr`），并在字体条目内原子缓存 `hb_face_t`，避免每次 `ItemRun` 重复解析字体表。
   - **Windows `TryGetFontTable` / `ReleaseFontTable` 配对契约**：`hb_face_create_for_tables` 的 `user_data` 持有 `comAddRef(dw_face)`（及内存字体的 `DwMemBlob.retain()`）；每次 `TryGetFontTable` 命中后，分配 `DwTableBlobCtx{ .dw_face = addRef(dw_face), .table_ctx = table_ctx }` 作为 `hb_blob_create` 的 `destroy` 回调参数，在 `hb_blob_t` 销毁时精确执行 `dw_face->ReleaseFontTable(table_ctx)` 与 `comRelease(dw_face)`，杜绝悬垂表指针。

### 3.2 六阶段段落排版流水线（`src/text/layout.zig`）

1. **阶段 1 — 逻辑文本归一与内联占位符锚定**：
   遍历 `SpanOp` 栈，将样式区间（引用 `ParagraphBuilder` 内部托管的字符串/变体轴池）拍平为覆盖 `full_text[0..N]` 的 `StyleRun` 切片；每个 `.placeholder` 对应 `full_text` 中的 3 字节 `U+FFFC`（`\xEF\xBF\xBC`）。
2. **阶段 2 — Unicode 边界预计算（`src/text/unicode.zig`）**：
   一次线性扫描 `full_text` 计算 UAX #29 扩展字素簇边界（含 GB3 `\r\n` CRLF 单簇合并、韩文 Jamo、国旗区域指示符对、Emoji 肤色修饰符与 ZWJ 序列、天城文 `InCB=Linker/Consonant` 连字簇、`VS15`/`VS16` 变体选择符标记）及 UAX #14 软/硬断行机会。
3. **阶段 3 — UAX #9 段落 BiDi 分段（`SheenBidi`）与字素簇级原子字体回退（Itemization）**：
   - 按硬换行（`\n` 或 `\r\n`）切分物理段落，调用 `SBAlgorithmCreate` + `SBParagraphCreate`（根据 `ParagraphStyle.base_direction` 传入 `.ltr`、`.rtl` 或 `.auto` 首强字符探测），产出每字节所属 `SBLevel`。
   - **字素簇级原子 Font Fallback**：以 **UAX #29 字素簇** 为最小不可分割单元解析目标字体（绝不按单码点把 `Base + Combining Mark` 或 `Emoji + VS16/ZWJ` 劈成两个字体；簇内含 `U+FE0F` `VS16` 或默认 Emoji 表现属性时优先匹配彩色 Emoji 字体，含 `U+FE0E` `VS15` 时优先匹配文本字体；Windows 调用 `IDWriteFontFallback::MapCharacters` 并传入生效 `locale`）。
   - 求 `(StyleRun) ∩ (BiDi Level) ∩ (Unicode Script) ∩ (Resolved Font Face)` 交集得到同质 `ItemRun`。
4. **阶段 4 — HarfBuzz 复杂脚本塑形与偏移/字距规则（`src/text/shaper_hb.zig`）**：
   - 调用 `hb_font_set_ptem(hb_font, safe_size)`，对 `hb_buffer_t` 设置 `HB_BUFFER_CLUSTER_LEVEL_MONOTONE_GRAPHEMES`、`direction`、`script` 与 `hb_language_from_string(effective_locale)`（激活 CJK `locl` 等本地化字形）；使用 `hb_buffer_add_utf8(buf, full_text.ptr, full_text.len, item.start, item.len)` **传入完整物理段落上下文**，保证跨颜色 Span 的连写脚本词首/词中/词尾形态不断裂。
   - **坐标系与 `x_offset` / `y_offset` 契约**：`ShapedAtom` 同时保存 `x_offset`、`y_offset` 与 `advance`。HarfBuzz 为 Y-up，转 `zig-render` Y-down 屏幕坐标时：**字形绘制原点为 `(pen_x + x_offset, line_baseline_y - hb_y_offset)`，画笔推进 `pen_x += advance`**（`x_offset` 严禁混入 `pen_x` 或 `ClusterRecord.advance`）。
   - **`letter_spacing` 与连写保护**：当 `|letter_spacing| > 1e-3` 时注入 `-liga`、`-clig`、`-calt` 禁用可选连字；但对所有 **Unicode 连写脚本**（Arabic、Syriac、N'Ko、Mongolian、Phags-pa、Manichaean、Psalter Pahlavi 等，不限于阿拉伯语）保留必需连写且**跳过簇间 `letter_spacing`**；非连写脚本仅在字素簇首字形附加 `letter_spacing`（严禁拆散 `x_advance == 0` 的组合音标），且在阶段 6 扣除每行**最后一个可见字素簇**尾部的额外 `letter_spacing`，防止右对齐/居中视觉偏左。
5. **阶段 5 — 字素簇级断行、`min_intrinsic_width` 与 `max_lines` + `ellipsis` 截断**：
   - 同步统计最长不可断单元宽度 `min_intrinsic_width`。在逻辑顺序上按断行机会贪心折行，超长无空格词降级到 **UAX #29 字素簇边界** 强制折行。
   - 若设置 `max_lines` 且总行数超出：置 `ParagraphMetrics.did_exceed_max_lines = true`，在第 `max_lines - 1` 行从逻辑行尾沿字素簇向前回退直至 `prefix_w + ellipsis_w <= wrap_limit`；**若截断点切开了连写脚本词（如阿拉伯语词中），对该被截断的尾词单独重跑一次局部 `hb_shape` 使其末字恢复正确的 `fina`/`isol` 收尾形态**，随后在逻辑行尾拼入与段落基础方向一致的 `ellipsis` 簇。
6. **阶段 6 — UAX #9 L1/L2 行内视觉重排、双级 `justify` 与 `ClusterRecord` 固化**：
   - 对每一折行后的视觉行执行 UAX #9 L1（行尾空白层级重置）与 L2（最高层级至最低奇数层级区间反转）产出从左到右的视觉 `Run` 序列（RTL 截断行的逻辑末尾 `ellipsis` 经 L2 重排后自然落于视觉最左端）。
   - **双级 `justify`（兼顾西文与纯 CJK）**：仅对非硬换行、非末行、非截断行生效——优先将剩余宽度 `slack` 按词间空白（`is_word_space`）均分；若行内无词间空白但存在 CJK 可断字素簇间隙（纯中/日文段落），则将 `slack` 均匀分配至相邻 CJK 字素簇之间。
   - 最终按**全文 `utf8_start` 严格单调递增（逻辑字节序）** 生成 `Paragraph.Inner.clusters` 与 `placeholders`。

### 3.3 `.otf`（CFF/CFF2）与跨平台可变字体塑形/光栅同步

1. **放开 SFNT 魔数过滤**：当 `FreeType` 启用时，系统与内存字体校验除 `0x00010000`、`true`、`ttcf` 外一并接受 **`0x4F54544F` (`'OTTO'` OpenType CFF/CFF2)**。
2. **塑形与光栅双侧变体轴强制同步（杜绝字距与字形错位）**：
   - 合并自动轴（`weight` → `wght`、`style == .italic` → `ital`/`slnt`、`size` → `opsz`）与用户显式 `TextStyle.variations`（显式优先）得到规范化轴表 `effective_axes`：
     - **Linux / Android**：同步应用至 `hb_font_set_variations` 与 `FT_Set_Var_Design_Coordinates`；
     - **macOS / iOS**：通过 `kCTFontVariationAttribute` 创建带同组轴坐标的 `CTFontRef` 用于光栅化，并调用 `CTFontCopyVariation` 读取系统字体（如 `.SFNS`）隐式注入的实际生效轴回填至 `hb_font_set_variations`；
     - **Windows**：在支持 `IDWriteFontFace5`（Win10 RS3+）的系统上用同一组 `DWRITE_FONT_AXIS_VALUE` 创建光栅 Face 并同步设置 `hb_font_set_variations`；若旧系统 `QueryInterface(IDWriteFontFace5)` 不可用，则**塑形侧与光栅侧同步回退至静态默认轴**，绝不单侧启用变体轴。
3. **无碰撞 `GlyphKey.font_hash`**：统一由 `Wyhash(stable_font_id, weight, is_italic, effective_axes_bytes)` 生成（同步替换 `dwrite.zig` 的 `hashFacePtr` 与 `metal_native.m` 的 `zrHashCtFont`），确保同一字体不同变体坐标在 `GlyphAtlas` 中严格隔离。

## 4. `src/core/ir.zig` 富文本属性契约、生命周期托管与后端能力矩阵

### 4.1 锁定的 IR 类型契约与 `ParagraphBuilder` 深拷贝生命周期

为彻底消除调用方传入临时栈上切片（如 `&[_]FontVariation{...}` 或动态拼接的 `locale`/`ellipsis`）导致的悬垂指针 UB，**`ParagraphBuilder` 内部维护自有 `variations_pool: std.ArrayListUnmanaged(FontVariation)` 与 `strings_pool: std.ArrayListUnmanaged(u8)`**，在 `pushStyle` 与 `setParagraphStyle` 调用当场完成深拷贝并以 `{ off: u32, len: u16 }` 索引存储：

```zig
pub const TextDirection = enum(u8) {
    auto,
    ltr,
    rtl,
};

pub const TextAlign = enum(u8) {
    left,
    center,
    right,
    justify,
    start,
    end,
};

pub const TextDecorationLines = packed struct(u8) {
    underline: bool = false,
    line_through: bool = false,
    overline: bool = false,
    _pad: u5 = 0,

    pub const none: TextDecorationLines = .{};
    pub fn hasAny(self: TextDecorationLines) bool {
        return self.underline or self.line_through or self.overline;
    }
};

pub const TextDecorationStyle = enum(u8) {
    solid,
    double,
    dotted,
    dashed,
    wavy,
};

pub const FontVariation = struct {
    tag: [4]u8,
    value: f32,
};

pub const PlaceholderAlignment = enum(u8) {
    baseline,
    above_baseline,
    below_baseline,
    top,
    middle,
    bottom,
};

pub const InlinePlaceholder = struct {
    id: u32 = 0,
    width: f32,
    height: f32,
    alignment: PlaceholderAlignment = .baseline,
    baseline_offset: f32 = 0.0,
};

pub const ParagraphStyle = struct {
    /// 为 null 时向后兼容沿用段落首个 pushStyle 的 TextStyle.text_align；非 null 时段落级优先。
    text_align: ?TextAlign = null,
    base_direction: TextDirection = .auto,
    max_lines: ?u32 = null,
    ellipsis: []const u8 = "…",
    locale: []const u8 = "",
};

pub const TextStyle = struct {
    family: []const u8 = "sans-serif",
    size: f32 = 14.0,
    line_height_multiplier: f32 = 1.25,
    weight: FontWeight = .w400,
    style: FontStyle = .normal,
    color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
    text_align: TextAlign = .left,
    locale: []const u8 = "",
    letter_spacing: f32 = 0.0,
    word_spacing: f32 = 0.0,
    decoration: TextDecorationLines = .none,
    decoration_style: TextDecorationStyle = .solid,
    decoration_color: ?geom.Color = null,
    decoration_thickness_multiplier: f32 = 1.0,
    variations: []const FontVariation = &.{},
};

pub const LineMetric = struct {
    start_byte: usize,
    end_byte: usize,
    left: f32 = 0,
    width: f32,
    height: f32,
    baseline: f32,
    ascent: f32 = 0,
    descent: f32 = 0,
    is_hard_break: bool = false,
};

pub const ParagraphMetrics = struct {
    width: f32,
    min_intrinsic_width: f32 = 0,
    max_intrinsic_width: f32,
    height: f32,
    alphabetic_baseline: f32,
    longest_line_width: f32,
    line_count: u32,
    did_exceed_max_lines: bool = false,
};
```

`ParagraphBuilder` 新增方法契约：
- `pub fn setParagraphStyle(self: *Self, style: ParagraphStyle) !void`（深拷贝 `ellipsis` 与 `locale` 至 `strings_pool`）
- `pub fn addPlaceholder(self: *Self, spec: InlinePlaceholder) !void`（向 `text_buf` 写入 `\xEF\xBF\xBC` 并压入 `SpanOp{ .placeholder = spec }`）

### 4.2 装饰线五驱动一致渲染与 `impeller` 后端能力边界

1. **`native_2d.zig` 装饰线度量、连续区间合批与早退修复**：
   - **修复空字形早退陷阱**：将 `src/backends/native/native_2d.zig` `emitDrawParagraph` 中的 `if (np.glyphs.len == 0) return;` 修改为 `if (np.glyphs.len == 0 and np.decorations.len == 0) return;`，防止纯空格下划线/删除线被跳过。
   - **字体表度量优先与跨字体连续合批**：优先读取字体 `post` / `OS/2` 表的 `underlinePosition`、`underlineThickness`、`yStrikeoutPosition`、`yStrikeoutSize`（缺失时按字号比例回退）；在同一视觉行内，将视觉相邻且 `(line_kind, style, color)` 一致的簇区间**合并为单条连续 `DecorationRun`**（取区间最大字号度量），确保中英混排字体回退切换处 `.dashed` / `.dotted` / `.wavy` 相位连续不断波。
   - **绘制顺序与原语复用（零新增底层 Shader）**：先画 `underline`/`overline` → 再画字形批次 → 最后画 `line_through`。`.solid`/`.double` 发射抗锯齿 SDF 矩形；`.dashed`/`.dotted` 复用 `ir.buildDashedPathOps` + `emitStrokePath`；`.wavy` 采用波长 `6.0 * @max(1.0, thickness)`、振幅 `1.2 * @max(1.0, thickness)`（对齐 Skia/Chromium 密度，避免长句顶点爆炸）二次贝塞尔路径描边。
2. **三后端特性支持矩阵（显式披露 `impeller.h` `1.4.0` 边界）**：

| 特性 | `-Dbackend=native` | `-Dbackend=headless` | `-Dbackend=impeller`（`impeller.h` `1.4.0`） |
| :--- | :--- | :--- | :--- |
| `decoration`（5 种线型 + 颜色 + 粗细） | 完整支持 | 完整支持（`Software` 光栅一致） | 完整支持（`ImpellerTextDecoration`） |
| `max_lines` + `ellipsis` + `did_exceed_max_lines` | 完整支持 | 完整支持 | 完整支持（`SetMaxLines` + `SetEllipsis` + `IsEllipsis`） |
| `TextAlign`（含 `justify` / `start` / `end`）+ `locale` | 完整支持（含 CJK 簇间 justify） | 完整支持 | 完整支持（`SetTextAlignment` + `SetLocale`） |
| `base_direction`（`auto` / `ltr` / `rtl`） | 完整支持（SheenBidi UAX #9） | 完整支持 | 支持（`.auto` 在 `engine.zig` 按 UAX #9 P2/P3 首强字符解析为 `LTR`/`RTL`） |
| 编辑器查询（`hitTestPoint` / `CaretAffinity` / `selectionRects` / 字素簇移动） | 完整支持 | 完整支持 | 完整支持（`paragraphBuild` 时由 `ImpellerGlyphInfo` 预构建 `Paragraph.Inner.clusters`） |
| `letter_spacing` / `word_spacing` / `variations` | 完整支持 | 完整支持 | **C API 未暴露（显式文档化 no-op，保持默认字距与默认轴）** |
| `InlinePlaceholder` / `placeholderRects` | 完整支持 | 完整支持 | **C API 无 `AddPlaceholder`（降级为空白占位字符，`placeholderRects()` 返回空切片）** |

## 5. 面向富文本编辑器的 `Paragraph` 命中、选区与光标导航契约

### 5.1 `Paragraph.Inner` 逻辑有序簇表（`ClusterRecord`）

`Paragraph.Inner.clusters` **严格按 `utf8_start` 升序（逻辑字节序）存储**，覆盖文本中所有可见字素簇、内联占位符（`U+FFFC`）及硬换行符（`\n` 或 `\r\n` 合并单簇，标记 `is_hard_break = true, advance = 0`），支持 $O(\log N)$ 二分检索与稳态 **0 堆分配**查询：

```zig
pub const ClusterRecord = struct {
    utf8_start: u32,
    utf8_end: u32,
    line_idx: u32,
    visual_x: f32,
    advance: f32,
    ascent: f32,
    descent: f32,
    bidi_level: u8 = 0, // 偶数 LTR，奇数 RTL
    flags: packed struct(u8) {
        is_placeholder: bool = false,
        is_hard_break: bool = false,
        is_trailing_ws: bool = false,
        _pad: u5 = 0,
    } = .{},
    placeholder_idx: u16 = 0,

    pub fn isRtl(self: ClusterRecord) bool {
        return (self.bidi_level & 1) != 0;
    }
};
```

**连字虚拟子簇的方向敏感切分公式**：当一个连字字形跨越 $K$ 个逻辑字素簇、整体视觉左边界为 `lig_x`、总进宽为 `lig_adv` 时，按逻辑字节序生成 $K$ 条 `ClusterRecord`（$k \in [0, K)$，每条 `advance = lig_adv / K`）：
- **LTR 连字（`isRtl() == false`，如 `ffi`）**：`visual_x = lig_x + @as(f32, @floatFromInt(k)) * (lig_adv / K)`；
- **RTL 连字（`isRtl() == true`，如阿拉伯语 `لا` Lam-Alef）**：阅读顺序从右向左，第 $k$ 个逻辑子簇位于右侧第 $k$ 槽，`visual_x = lig_x + @as(f32, @floatFromInt(K - 1 - k)) * (lig_adv / K)`。

### 5.2 锁定的 `Paragraph` 编辑器查询签名与边界契约

在保留 `hitTestByteOnLine(line_idx, local_x) usize` 向后兼容的基础上，在 `src/core/ir.zig` 锁定以下公开类型与方法签名：

```zig
pub const CaretAffinity = enum(u8) {
    downstream,
    upstream,
};

pub const TextPosition = struct {
    byte_offset: usize,
    affinity: CaretAffinity = .downstream,
};

pub const CaretMetrics = struct {
    x: f32,
    y: f32,
    height: f32,
    baseline_y: f32,
    line_idx: u32,
    direction: TextDirection,
};

pub const BoxHeightStyle = enum(u8) {
    tight,
    strut,
};

pub const TextBox = struct {
    rect: geom.Rect,
    line_idx: u32,
    direction: TextDirection,
};

pub const PlaceholderBox = struct {
    id: u32,
    byte_offset: usize,
    line_idx: u32,
    rect: geom.Rect,
    baseline_y: f32,
};
```

1. **逻辑字素簇边界导航（v1 水平方向移动基准，遵循 UAX #29 GB3 将 `\r\n` 视为单簇）**：
   - `pub fn prevGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
   - `pub fn nextGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
   - `pub fn snapToGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
2. **统一 `CaretAffinity` 消歧语义（同时覆盖软换行与 BiDi 方向切换边界）**：
   - **`.upstream`**：附着于逻辑前驱簇（`byte_offset` 左侧字节所属簇 `prev_c`）的前进尾端——若 `prev_c` 为 LTR 则取 `prev_c.visual_x + prev_c.advance`，若 `prev_c` 为 RTL 则取 `prev_c.visual_x`，行号取 `prev_c.line_idx`（软换行处停在上一行行尾）；
   - **`.downstream`**：附着于逻辑后继簇（`byte_offset` 处字节所属簇 `curr_c`）的起始首端——若 `curr_c` 为 LTR 则取 `curr_c.visual_x`，若 `curr_c` 为 RTL 则取 `curr_c.visual_x + curr_c.advance`，行号取 `curr_c.line_idx`（软换行处停在下一行行首）。
3. **二维命中与光标几何查询**：
   - `pub fn hitTestPoint(self: Paragraph, local_pt: geom.Point) TextPosition`（LTR 簇左半返回 `utf8_start/.downstream`、右半返回 `utf8_end/.upstream`；**RTL 簇右半返回 `utf8_start/.downstream`、左半返回 `utf8_end/.upstream`**；软换行行尾外侧点击返回 `line.end_byte/.upstream`）
   - `pub fn caretMetricsForPosition(self: Paragraph, pos: TextPosition) CaretMetrics`
   - `pub fn moveCaretVertical(self: Paragraph, pos: TextPosition, preferred_x: ?f32, delta_lines: i32) struct { pos: TextPosition, preferred_x: f32 }`（跨空行/短行保持首次锁定的视觉列 `preferred_x`）
4. **跨行与混排选区矩形集合（含换行窄矩形与缓冲区总需量返回契约）**：
   - `pub fn selectionRects(self: Paragraph, gpa: std.mem.Allocator, start_byte: usize, end_byte: usize, height_style: BoxHeightStyle) ![]TextBox`
   - `pub fn selectionRectsBuf(self: Paragraph, start_byte: usize, end_byte: usize, height_style: BoxHeightStyle, out: []TextBox) usize`
     - **返回值契约**：始终返回完整表示该选区**所需的总矩形条数 `total_needed`**（仅向 `out[0..@min(total_needed, out.len)]` 写入数据；调用方可先传栈缓冲 `var stack: [16]TextBox = undefined;`，若 `n > stack.len` 再按 `n` 一次性精确分配堆缓冲）；
     - **换行与空行表现**：当 `[min(start,end), max(start,end))` 包含某行的硬换行簇（`\n` 或 `\r\n`，含空行）时，在该行视觉前进末端输出宽度为 `font_size * 0.35` 的换行选中窄矩形；同视觉行相邻且 `direction` 相同的簇区间自动合并，LTR+RTL 混排行按真实视觉区间输出互不重叠的多段 `TextBox`。
5. **内联占位符包围盒查询**：
   - `pub fn placeholderRects(self: Paragraph) []const PlaceholderBox`（直接返回 `Paragraph.Inner.placeholders` 只读切片，0 分配）。

## 6. 分阶段串行 PR 交付清单与防偏离门禁

每个子 PR 必须独立通过 `zig fmt --check`、`zig build verify`（含 `check-core-ir-isolation` 编译与运行测试）及 `std.testing.allocator` / `FailingAllocator` 零泄漏检查，并严格遵守各阶段**允许修改文件白名单**：

### PR-1：锁定 `ir.zig` 编辑器数据契约、纯 Zig UAX #29/#14 引擎与选区/光标查询 API
- **允许修改文件白名单**：`src/core/ir.zig`、`src/canvas.zig`、`src/lib.zig`、`src/text/{unicode,layout,font,types}.zig`、`src/backends/impeller/engine.zig`（提取 `ImpellerGlyphInfo` 填充 `Paragraph.Inner.clusters`）。
- **阶段衔接约定**：在 PR-1 即一次性锁定 `ClusterRecord`、`CaretAffinity`、`TextPosition`、`CaretMetrics`、`BoxHeightStyle`、`TextBox`、`PlaceholderAlignment`、`InlinePlaceholder`、`PlaceholderBox` 及 `placeholderRects()` 全部公开签名（PR-1 中 `placeholders` 默认为空切片 `&.{}`，避免 PR-2 二次改签）。
- **禁止事项**：禁止修改 `build.zig.zon`，禁止引入任何外部 C/C++ 依赖或触碰 `src/backends/native/` 渲染管线。
- **验收门禁**：
  - Unicode `GraphemeBreakTest` 核心集（组合重音、`\r\n` CRLF 单簇、CJK、Emoji 肤色 + `VS15`/`VS16` + ZWJ 簇、国旗对、韩文 Jamo、天城文连字簇、`U+FFFC`）100% 通过；
  - 软换行与模拟 RTL `ClusterRecord` 下的 `.upstream`/`.downstream` 光标消歧、RTL 连字逆序子簇切分、`moveCaretVertical` 跨空行 `preferred_x` 保持、`selectionRectsBuf` 溢出返回 `total_needed` 及跨行换行窄矩形单测全绿（含隔离运行的 `check-core-ir-isolation` 单测）。

### PR-2：`TextStyle` / `ParagraphStyle` 深拷贝生命周期、富文本属性、`InlinePlaceholder` 与五驱动一致渲染
- **允许修改文件白名单**：`src/core/ir.zig`、`src/canvas.zig`、`src/lib.zig`、`src/text/{layout,font,types,ttf,dwrite}.zig`、`src/backends/native/native_2d.zig`、`src/backends/impeller/engine.zig`、`src/tests/native_gpu_test.zig`。
- **禁止事项**：禁止修改 Metal/GLES/D3D11/Vulkan/SW 底层着色器源码，装饰线必须在 `native_2d.zig` 合并连续同样式区间并复用现有 SDF 矩形与 `emitStrokePath`（同步修复 `np.glyphs.len == 0` 早退条件）。
- **验收门禁**：
  - 栈上临时 `variations` / `locale` / `ellipsis` 切片在 `pushStyle` 返回销毁后再 `build()` 的生命周期安全单测（0 UAF / 0 泄漏）；
  - `native_gpu_test.zig` 新增富文本黄金像素对拍（覆盖 5 种 `TextDecorationStyle` 跨字体连续不断波、纯空格下划线、`line_through`、`letter_spacing` 行尾不偏左、西文+纯 CJK 双级 `justify`、`max_lines` + `"…"` 截断 + `did_exceed_max_lines`、`addPlaceholder` + `placeholderRects`）：`Software` 对拍 `Metal` / `GLES 3.0` / `Vulkan 1.1` 最大像素偏差 `<= ±4/255`；
  - `FailingAllocator` 穷举 OOM 扫描 0 泄漏。

### PR-3：接入 `pkg/{sheenbidi,harfbuzz,freetype,zlib,libpng}`、零头文件系统字体回退与 `.otf` / 可变字体同步
- **允许修改文件白名单**：`build.zig`、`build.zig.zon`（含 `.paths` 加入 `"pkg"`）、`pkg/{sheenbidi/*,harfbuzz/*,freetype/*,zlib/*,libpng/*}`、`src/text/{shaper_hb,freetype,sys_fontconfig,font,types,ttf,dwrite,atlas}.zig`、`native/metal_native.m`。
- **禁止事项**：禁止静态编译 `fontconfig` 或 `libxml2`；禁止引入外部 `translate_c` / `apple-sdk` 包或定义 `HB_NO_AAT`；禁止在 `TypoContext` 裸持无锁 `hb_buffer_t`；禁止破坏默认 `-Dbackend=headless` 0 字节外部下载。
- **验收门禁**：
  - 默认 `zig build verify` 0 下载全绿；Tier-1 七目标 `-Dtext-shaper=pure_zig` 零 sysroot 语义检查全绿，Tier-2 内置 libc 目标（`linux-gnu` x64/arm64、`windows-gnu` x64/arm64、宿主 `macos`）完整 C/C++ 交叉编译全绿；
  - 多线程并发调用同一 `TypoContext` 的 `paragraphBuild` 压力测试 0 数据竞争 / 0 泄漏；
  - `.otf`（`OTTO` CFF）与可变字体（`wght` `100..900`）在塑形与光栅双侧同步及 `GlyphAtlas` 稳定 `font_id` 无碰撞单测全绿。

### PR-4：多语言复杂脚本（Latin + CJK `locl` + RTL 阿拉伯/希伯来 + 天城文/泰语 + Color Emoji）端到端验收套件
- **允许修改文件白名单**：`src/tests/*`、`src/text/*`（仅缺陷修复）、`docs/design.md`。
- **验收门禁**：
  - 连写脚本（跨颜色 Span 不断连、`letter_spacing` 不撕裂连写、`max_lines` 截断处尾词恢复 `fina`/`isol` 收尾形态）；
  - LTR + RTL + 数字混排折行视觉顺序（UAX #9 L1/L2）、RTL 半簇 `hitTestPoint` 方向翻转、混排非连续 `selectionRects` 多矩形验证；
  - 天城文/泰语组合音标 `(x_offset, -y_offset)` 精准锚定与 `nextGraphemeBoundary` 单步跨越、`locale`（`zh-Hans` vs `ja`）`locl` 特性验证；
  - `zig fmt --check`、`zig build verify`、`zig build verify -Dbackend=native`（Debug & `ReleaseFast`）全绿且 0 泄漏。

## 7. 非本议题范围的后续演进备注（Post-#21 Follow-up）

- **低分屏（1x DPI）小字号亚像素清晰度优化**：当前 `src/text/atlas.zig` 按整像素对齐光栅化并采用 `.linear` 采样；在 Issue #21 全部 4 个 PR 合入稳定后，可独立评估在 `GlyphKey` 中为 `<= 18px` 非彩色字形引入 4 档水平亚像素相位（`subpixel_x: u2`）与整数像素吸附采样优化，不在本轮混入以免干扰五驱动黄金像素基线。

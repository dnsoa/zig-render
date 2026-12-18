# zig-render Issue #21 优化实施方案：跨平台复杂文本塑形、富文本属性与编辑器选区架构

> 适用仓库：`dnsoa/zig-render`（基线 `main` @ `d48e092`）｜工具链：**Zig `0.17.1`**｜关联议题：[Issue #21](https://github.com/dnsoa/zig-render/issues/21)｜参考蓝本：`ghostty-org/ghostty` `pkg/`（MIT）

## 0. 现状代码审计与四个关键工程发现

结合 Issue #21 的诉求对当前 `dnsoa/zig-render` 源码（`build.zig`、`src/core/ir.zig`、`src/text/{types,font,ttf,dwrite,atlas}.zig`、`native/metal_native.m`、`src/backends/native/native_2d.zig`）与 `ghostty/pkg` 主干逐文件对照后，以下四个事实直接决定实施方案的边界：

1. **Windows `dwrite.zig` 目前同样没有复杂脚本塑形与 BiDi**：
   `src/text/dwrite.zig` 的 `shapeSegment` 当前仅按 UTF-8 码点逐个调用 `IDWriteFontFace::GetGlyphIndicesW` 与 `GetDesignGlyphMetrics`，**并未接入 `IDWriteTextAnalyzer` 的 GSUB/GPOS 塑形与 BiDi 分段**。因此复杂脚本（阿拉伯语连写、天城文/泰语组合音标、OpenType 连字）缺失并非仅限于 Linux/Android/`headless`，Windows 原生路径同样需要统一补齐。
2. **macOS `zrCtShapeLine` 目前在断行前按独立 Span 调用 `CTLine`，跨 Span BiDi 与折行视觉顺序有缺陷**：
   `src/text/font.zig` 在 `shapeSpanIntoAtoms` 中按样式 Span 切分后逐段调用 `zrCtShapeLine`（`CTLineCreateWithAttributedString`），随后在逻辑顺序上折行。根据 Unicode UAX #9 规则 L1/L2，**双向文本必须在确定段落基础方向并完成折行后，按“每一视觉行”独立做 BiDi 视觉重排**；按 Span 提前重排会导致跨样式混排（如 RTL 句子中夹带高亮 LTR 英文词）折行后顺序错乱。
3. **直接照搬 `ghostty/pkg` 全家桶会破坏 `zig-render` 的两条核心不变量**：
   - **静态打包 `pkg/fontconfig` + `pkg/libxml2` 的崩溃与交叉编译债务**：Ghostty 在 `pkg/fontconfig` 中静态编译了 Fontconfig 与 libxml2 并维护了 5 个目录的 Autoconf 生成头文件；当宿主进程（如 GTK/Mesa/桌面窗口层）同时动态加载系统 `libfontconfig.so.1` 时，双实例符号介入与 `.cache-8` mmap 偏移不一致触发了 `FcCompare` `SIGSEGV`（Ghostty `#10432`）。
   - **外部 `pkg/translate-c` + `pkg/apple-sdk` 的下游依赖传染**：Ghostty 依赖外部 `translate_c` 包与 `LibCInstallation.findNative`（`pkg/apple-sdk`），在作为库被下游引用时曾触发 `error.DarwinSdkNotFound`（Ghostty `#10651`）；而 `zig-render` 作为独立渲染底座已在 `build.zig` 内置 `AppleSdkCache` 与原生 `b.addTranslateC`，且必须守住 **`-Dbackend=headless` 默认 0 字节外部下载** 与 **`zig build check` 七目标零 sysroot 交叉检查全绿** 的门禁。
4. **`ghostty/pkg` 面向等宽终端网格，不含 UAX #9 BiDi 与富文本断行组件**：
   终端按固定单元格排布，因此 `ghostty/pkg` 只有 `freetype` 与 `harfbuzz`，没有双向文本重排库（如 `SheenBidi`）和富文本比例字体断行器，需针对 `zig-render` 的段落排版模型补齐。

## 1. 参考 `ghostty/pkg` 的裁剪与优化取舍矩阵

优化方案汲取 `ghostty/pkg`（MIT 许可证）**“树内 `pkg/<name>/build.zig` 薄构建层 + `build.zig.zon` `.lazy = true` 懒加载上游源码包 + `-fsys` 系统库逃生舱 + `hb_buffer_t` 缓冲池复用”** 的核心范式，同时剔除终端历史包袱并瘦身 C/C++ 编译面：

| 组件维度 | `ghostty/pkg` 原始做法 | `zig-render` 优化后方案 | 优化收益 |
| :--- | :--- | :--- | :--- |
| **HarfBuzz** | `pkg/harfbuzz`：单文件 `src/harfbuzz.cc` Unity Build，依赖 `pkg/macos` + `pkg/apple-sdk` + 外部 `translate_c` | 保留 **`src/harfbuzz.cc` 单 TU Unity Build**（HarfBuzz `11.0.x`）与 MSVC `-fno-sanitize=undefined` / `link_libcpp` 守卫；改用 `zig-render` 内置 `b.addTranslateC` 统一桥接，支持 `hb-ft`（Linux/Android）与 `hb_face_create_for_tables`（macOS/Windows 零拷贝读系统字体表） | 五端共享 **100% 一致的 OpenType GSUB/GPOS 塑形与断行宽度**；单文件编译 < 1.5s，Release 体积增量约 190 KB |
| **FreeType** | `pkg/freetype`：编译全部 40 个模块（含 X11 `bdf`/`pcf`/`type1`/`pfr`/`winfnt`/`bzip2`/`lzw`/`svg`），强制依赖 `pkg/zlib` + `pkg/libpng` | 仅在 **Linux / Android**（及显式开启 `-Dtext-shaper=harfbuzz` 的 `headless` 对拍）按需编译；**裁剪至 18 个现代模块**（`sfnt`、`truetype`、`cff`、`ftmm`、`autofit`、`smooth`、`ftbitmap`、`ftgzip` 内置解压等）；可选附加轻量 `zlib`+`libpng` 解码 `NotoColorEmoji.ttf` (`CBDT/CBLC`) | 剔除 55% 传统格式死代码，补齐 `.otf`（CFF/CFF2）、可变字体（`fvar`/`gvar`/`HVAR`）与 Linux/Android 彩色 Emoji；macOS/Windows 保持 0 FreeType 体积 |
| **BiDi (UAX #9)** | 无（终端等宽网格未引入） | 新增树内 **`pkg/sheenbidi`**：包装上游 `Tehreer/SheenBidi`（纯 C99 零依赖，`-DSB_CONFIG_UNITY` 编译单文件 `Source/SheenBidi.c`） | 约 45 KB 即可获得完整 Unicode UAX #9 段落方向探测、镜像括号与折行后视觉重排 |
| **Linux / Android 字体发现** | `pkg/fontconfig` + `pkg/libxml2` 静态编译 + 5 目录 Autoconf `override/` 头文件 | **不引入 `pkg/fontconfig` 与 `pkg/libxml2`**。Linux 采用**零头文件 `dlopen("libfontconfig.so.1")`** 动态解析 12 个 `Fc*` 符号（无库容器自动回退至扩展 `.otf`/`.ttc` 后的路径扫描器）；Android 动态调用 NDK `ASystemFontIterator` + `/system/fonts` 回退 | 根除双实例 `FcCompare` 崩溃，省去 `libxml2` 编译，且 macOS 宿主机无需 Linux sysroot 即可 `zig build check` 全绿 |
| **字素簇与断行 (UAX #29 / #14)** | 依赖重型生成表与终端宽度表 | 在 `src/text/unicode.zig` 实现**纯 Zig 紧凑两级索引表**（UAX #29 扩展字素簇 + UAX #14 基础断行属性，< 35 KB 只读表，0 C 依赖） | `-Dbackend=headless` 默认 0 外部下载即可运行全部字素簇光标、选区矩形与富文本属性单测 |

## 2. 模块分层与构建系统接入（Zig `0.17.1`）

### 2.1 严格无环目录演进

延续 PR #25 建立的无环分层（`src/core/` 绝不导入 `src/text/`、`build_options` 或任何 C 符号，`src/lib.zig` 零后端类型泄漏，并由 `build.zig` 的 `check-core-ir-isolation` 编译期硬门禁守护）：

```mermaid
flowchart TD
    Facade["src/lib.zig + src/canvas.zig (公开 API 与 CanvasHooks 装配)"]
    Core["src/core/ir.zig (TextStyle / ParagraphStyle / InlinePlaceholder / Paragraph 编辑器查询契约)"]
    Uni["src/text/unicode.zig (纯 Zig UAX #29 字素簇 / UAX #14 断行 / UTF-8 <-> UTF-16 映射)"]
    Layout["src/text/layout.zig (统一分段、断行、justify、ellipsis、selectionRects、caret 导航)"]
    Shaper["src/text/shaper_hb.zig (HarfBuzz + SheenBidi 统一塑形器，编译期可选)"]
    SysFont["src/text/{font.zig, freetype.zig, sys_fontconfig.zig, dwrite.zig, ttf.zig, atlas.zig}"]
    Pkg["pkg/{freetype, harfbuzz, sheenbidi}/build.zig (按需懒加载 C/C++ 静态库)"]
    Nat2D["src/backends/native/native_2d.zig (字形图集批次 + 下划线/删除线/波浪线几何渲染)"]
    Imp["src/backends/impeller/engine.zig (Impeller ParagraphStyle 属性与选区桥接)"]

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

### 2.2 构建选项与懒加载策略（`build.zig` + `build.zig.zon`）

为保证默认 `zig build test` / `zig build verify`（`-Dbackend=headless`）保持 **0 字节外部下载**，同时让 `-Dbackend=native` 开箱具备完整跨平台复杂文本能力，新增 `-Dtext-shaper` 构建选项：

```zig
pub const TextShaperMode = enum {
    /// 默认策略：
    /// - backend == .headless: 使用 pure_zig（0 外部包下载，毫秒级编译）
    /// - backend == .native: 全平台启用 HarfBuzz + SheenBidi 统一塑形；
    ///   其中 Linux / Android 额外启用 FreeType 光栅化，macOS/iOS 走 CoreText 光栅化，Windows 走 DirectWrite 光栅化
    /// - backend == .impeller: 由预编译 Impeller 内置 SkParagraph(HarfBuzz+ICU) 处理
    auto,
    /// 强制启用 HarfBuzz + SheenBidi (+ 非 Apple/Windows 或 headless 下启用 FreeType)，用于无头黄金像素对拍
    harfbuzz,
    /// 强制纯 Zig TtfFont + 纯 Zig UAX #29/#14（零 C/C++ 依赖极小体积裁剪模式）
    pure_zig,
};
```

`build.zig.zon` 中通过 `zig fetch --save` 引入的所有上游源码归档（`harfbuzz_src` `11.0.x`、`sheenbidi_src` `v2.7+`、`freetype_src` `2.13.x` 及可选 Linux/Android `CBDT` 彩绘依赖 `zlib_src` / `libpng_src`）必须全部标记 `.lazy = true`，仅当 `resolved_shaper == .harfbuzz` 时由 `b.dependencyLazy` 按需触发拉取：

```zig
// build.zig.zon 新增懒加载上游源码依赖示意（通过 zig fetch --save 锁定 hash，默认 headless 不触发下载）
.harfbuzz_src = .{ .url = "<harfbuzz-release-tarball>", .hash = "<zig-pkg-hash>", .lazy = true },
.sheenbidi_src = .{ .url = "<sheenbidi-release-tarball>", .hash = "<zig-pkg-hash>", .lazy = true },
.freetype_src = .{ .url = "<freetype-release-tarball>", .hash = "<zig-pkg-hash>", .lazy = true },
.zlib_src = .{ .url = "<zlib-release-tarball>", .hash = "<zig-pkg-hash>", .lazy = true },
.libpng_src = .{ .url = "<libpng-release-tarball>", .hash = "<zig-pkg-hash>", .lazy = true },
```

**Zig `0.17.1` C 互操作约束**：Zig 0.17 已移除 `@cImport` / `@cInclude`。禁止引入外部 `translate_c` 包，直接复用 `build.zig` 现有的 `b.addTranslateC`（聚合极简 `pkg/c_text.h` 包含 `<hb.h>`、`<SBAlgorithm.h>` 与可选 `<ft2build.h>`，生成 `c_text` 模块），并配合 `b.systemIntegrationOption("freetype", .{})` / `b.systemIntegrationOption("harfbuzz", .{})` 支持 Linux 发行版 `-fsys=freetype -fsys=harfbuzz` 动态链接切换。

### 2.3 `pkg/` 子目录瘦身编译清单（白名单锁定）

- **`pkg/sheenbidi/build.zig`**：仅编译 `Source/SheenBidi.c`，C 编译参数 `&.{"-DSB_CONFIG_UNITY", "-fno-sanitize=undefined"}`，导出 `Headers/`。
- **`pkg/harfbuzz/build.zig`**：仅编译 `src/harfbuzz.cc`，核心编译宏：
  - 全平台公共宏：`"-DHAVE_STDBOOL_H"`, `"-DHB_NO_MT=0"`, `"-DHB_NO_DEPRECATED"`, `"-fno-sanitize=undefined"`
  - POSIX 宏：`"-DHAVE_UNISTD_H"`, `"-DHAVE_SYS_MMAN_H"`, `"-DHAVE_PTHREAD=1"`
  - Linux / Android / Headless-FT 附加宏：`"-DHAVE_FREETYPE=1"`, `"-DHAVE_FT_GET_VAR_BLEND_COORDINATES=1"`, `"-DHAVE_FT_SET_VAR_BLEND_COORDINATES=1"`, `"-DHAVE_FT_DONE_MM_VAR=1"`, `"-DHAVE_FT_GET_TRANSFORM=1"`
  - Windows MSVC 兼容守卫（吸收自 `ghostty/pkg/harfbuzz`）：`link_libcpp = (target.result.abi != .msvc)`。
- **`pkg/freetype/build.zig`**：严格锁定以下 **18 个核心 C 单元**（禁止添加 `bdf`/`pcf`/`type1`/`type42`/`cid`/`pfr`/`winfnt`/`bzip2`/`lzw`/`ftcache`/`svg`）：
  - 基础与可变字体：`ftbase.c`, `ftbbox.c`, `ftbitmap.c`, `ftglyph.c`, `ftinit.c`, `ftmm.c`, `ftstroke.c`, `ftsynth.c`, `ftsystem.c`（按平台选 `builds/unix`、`builds/windows` 或 `src/base`）, `ftdebug.c`
  - 轮廓、Hinting 与光栅化：`sfnt.c`, `truetype.c`, `cff.c`（含 CFF 与 CFF2）, `psaux.c`, `pshinter.c`, `psnames.c`, `autofit.c`, `smooth.c`, `raster.c`, `ftgzip.c`（使用内置轻量 inflate，不强绑系统 zlib）。

## 3. 五端统一的复杂文本塑形与 `.otf` / 可变字体管线

### 3.1 “塑形统一、光栅原生”跨平台策略

| 平台 (`-Dbackend=native`) | 字体发现与回退 (Font Fallback) | OpenType 塑形 & BiDi | 字形光栅化 (`GlyphAtlas`) |
| :--- | :--- | :--- | :--- |
| **macOS / iOS** | CoreText (`CTFontCreateForString` 级联回退) + 内存 `CGFontRef` | **SheenBidi + HarfBuzz**（通过 `CGFontCopyTableForTag` 零拷贝读取 SFNT/CFF 表构建 `hb_face_t`） | CoreGraphics `zrCtRasterizeGlyph`（保留原生平滑与 `sbix` Apple Color Emoji） |
| **Windows** | DirectWrite 系统字体集 + `DwMemLoader` | **SheenBidi + HarfBuzz**（通过 `IDWriteFontFace::TryGetFontTable` 零拷贝委托构建 `hb_face_t`，补齐 Windows 复杂塑形） | DirectWrite `dwrite.rasterizeGlyph`（保留原生灰阶/彩色 `IDWriteFactory2` Emoji） |
| **Linux** | 零头文件 `dlopen("libfontconfig.so.1")`（`FcFontSort`/`FcFontMatch` 按语言与 `FcCharSet` 回退）+ 路径扫描保底 | **SheenBidi + HarfBuzz** (`hb_ft_font_create_referenced`) | **FreeType**（灰度 AA + `FT_LOAD_COLOR` `CBDT`/`COLRv0` 转预乘 RGBA8） |
| **Android** | NDK API 29+ `ASystemFontIterator` / `AMatchingFont`（`libandroid.so` 动态符号）+ `/system/fonts` 保底 | **SheenBidi + HarfBuzz** (`hb-ft`) | **FreeType**（支持 Roboto 可变字体与 `NotoColorEmoji.ttf`） |
| **Headless (`pure_zig` 默认)** | 内存注册字体 (`registerMemoryFont`) | 纯 Zig UAX #29 字素簇 + 基础 LTR/单行 BiDi + `TtfFont` `cmap`/`hmtx` | 纯 Zig `TtfFont` 4x 超采样扫描线光栅化（0 外部依赖） |

### 3.2 六阶段段落排版流水线（`src/text/layout.zig`）

禁止在断行前按 Span 提前重排，严格执行以下六阶段顺序：

1. **阶段 1 — 逻辑文本归一与内联占位符锚定**：
   遍历 `SpanOp` 栈，将所有样式区间拍平为覆盖 `full_text[0..N]` 的 `StyleRun` 切片；遇到 `.placeholder` 时在 `text_buf` 中已写入 3 字节 `U+FFFC`（`\xEF\xBF\xBC`），保证每个内联占位符在 UTF-8 字节流中拥有唯一、稳定的 `[start..start+3)` 逻辑坐标。
2. **阶段 2 — Unicode 边界预计算（`src/text/unicode.zig`）**：
   一次线性扫描 `full_text`，生成紧凑位图 `BoundaryFlags`（每 UTF-8 字节 4 bit：`is_utf8_lead`、`is_grapheme_boundary` [UAX #29]、`line_break_class` [软断行机会 / 硬换行 `\n` / 禁止断行]、`is_whitespace`）。
3. **阶段 3 — UAX #9 段落 BiDi 分段（`SheenBidi`）与脚本/字体级联（Itemization）**：
   - 按硬换行 `\n` 切分物理段落（Hard Paragraph），调用 `SBAlgorithmCreate` + `SBParagraphCreate`（根据 `ParagraphStyle.base_direction` 传入 `.ltr`、`.rtl` 或 `.auto` 首强字符探测），产出每个字符的 `SBLevel`（偶数 LTR，奇数 RTL）。
   - 求 `(StyleRun 边界) ∩ (BiDi Level 边界) ∩ (Unicode Script 边界) ∩ (Font Fallback 字体切换边界)` 的交集，得到最小同质 `ItemRun`。
4. **阶段 4 — HarfBuzz 复杂脚本塑形（`src/text/shaper_hb.zig`）**：
   - `TypoContext` 持有可复用的 `hb_buffer_t`（`hb_buffer_clear_contents`），设置 `HB_BUFFER_CLUSTER_LEVEL_MONOTONE_GRAPHEMES`；调用 `hb_buffer_add_utf8(buf, full_text.ptr, full_text.len, item.start, item.len)` **传入完整段落上下文**，使跨颜色高亮 Span 的阿拉伯语词首/词中/词尾连写（Contextual Joining）不因富文本变色而断裂。
   - 若当前 `StyleRun` 设置了 `|letter_spacing| > 1e-3`，自动向 `hb_shape` 注入 `-liga`、`-clig`、`-calt` 禁用可选连字（绝不禁用阿拉伯语必需连写 `isol`/`init`/`medi`/`fina`/`rlig`），且仅在非连写脚本的**字素簇首字形**上叠加 `letter_spacing`，严禁拆散基字符与零宽组合音标（`x_advance == 0`）。
5. **阶段 5 — 字素簇级断行与 `max_lines` + `ellipsis` 截断**：
   - 在逻辑顺序上按 `LineBreakOpportunity` 贪心累积簇宽度（当整词超宽时自动降级到 **UAX #29 字素簇边界** 强制断行，绝不在多码点 Emoji ZWJ 或天城文音标簇中间切断）。
   - 若启用 `max_lines` 且第 `max_lines - 1` 行溢出：使用行尾活跃 `TextStyle` 塑形 `ellipsis`（默认 `"…"`），从该行末尾沿**字素簇边界**向前回退直至 `line_prefix_w + ellipsis_w <= wrap_limit`，拼接省略号字形并记录截断状态。
6. **阶段 6 — UAX #9 L1/L2 行内视觉重排与对齐 / 两端对齐（`justify`）**：
   - 对每一折行后的视觉行：先按 UAX #9 规则 L1 将行尾空白的嵌入层级重置为段落基础层级，再按规则 L2（最高层级到最低奇数层级区间反转）将行内 `Run` 重排为最终从左到右的视觉顺序。
   - 计算行起始 `line_left`（`.start`/`.end` 根据段落基础 BiDi 层级自动映射为左或右）及 `.justify` 词间空白增量（仅对**非硬换行、非最后一行、非截断行**分配 `slack / space_count`）。

### 3.3 `.otf`（CFF/CFF2）与可变字体（Variable Fonts）落地方案

1. **放开 SFNT 魔数过滤**：
   将 `src/text/ttf.zig` 的 `looksLikeTrueTypeHeader` 升级为 `looksLikeSfntHeader(hdr, allow_cff)`：当 `FreeType` 启用时，除 `0x00010000`、`true`、`ttcf` 外，一并接受 **`0x4F54544F` (`'OTTO'` OpenType CFF/CFF2)**。
2. **可变字体轴自动绑定与显式覆盖**：
   - `TextStyle` 支持可选变体轴切片 `variations: []const FontVariation = &.{}`。
   - 当目标字体含 `fvar` 表时，自动将 `TextStyle.weight`（`100..900`）映射至 `wght` 轴、将 `TextStyle.style == .italic` 映射至 `ital = 1.0`（或 `slnt = -12.0`）、将 `TextStyle.size` 映射至 `opsz` 光学字号轴，并同步设置到 `hb_font_set_variations` 与 `FT_Set_Var_Design_Coordinates`。
   - **图集缓存键无碰撞扩展**：`src/text/atlas.zig` 的 `GlyphKey.font_hash` 混入 `(weight, style, variations_hash)` 的 `Wyhash`，确保同一可变字体文件在不同轴坐标下的字形在 `GlyphAtlas` 中拥有独立槽位。

## 4. `src/core/ir.zig` 富文本属性契约与五后端一致渲染

### 4.1 锁定的 IR 类型契约（实施时禁止随意改名或套壳）

所有新增字段均带默认值，保持现有 `TextStyle{ .family = ..., .size = ... }` 100% 源码兼容：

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
    text_align: TextAlign = .start,
    base_direction: TextDirection = .auto,
    max_lines: ?u32 = null,
    ellipsis: []const u8 = "…",
};

pub const TextStyle = struct {
    family: []const u8 = "sans-serif",
    size: f32 = 14.0,
    line_height_multiplier: f32 = 1.25,
    weight: FontWeight = .w400,
    style: FontStyle = .normal,
    color: geom.Color = geom.Color.rgba(0, 0, 0, 1),
    text_align: TextAlign = .left,
    letter_spacing: f32 = 0.0,
    word_spacing: f32 = 0.0,
    decoration: TextDecorationLines = .none,
    decoration_style: TextDecorationStyle = .solid,
    decoration_color: ?geom.Color = null,
    decoration_thickness_multiplier: f32 = 1.0,
    variations: []const FontVariation = &.{},
};
```

`ParagraphBuilder` 新增方法契约：
- `pub fn setParagraphStyle(self: *Self, style: ParagraphStyle) void`
- `pub fn addPlaceholder(self: *Self, spec: InlinePlaceholder) !void`（向 `text_buf` 写入 `\xEF\xBF\xBC` 并压入 `SpanOp{ .placeholder = spec }`）

### 4.2 装饰线跨后端像素一致渲染方案

禁止在 Metal / GLES / D3D11 / Vulkan / Software 五套驱动中各自新增装饰线 Shader，统一在 `src/backends/native/native_2d.zig` 的 `emitDrawParagraph` 中复用现有解析原语：

1. **绘制层次**：先绘制 `underline` 与 `overline`（字形下方）→ 再绘制字形图集批次 → 最后绘制 `line_through`（字形上方）。
2. **原语复用**：
   - `.solid` / `.double`：直接发射抗锯齿 SDF 矩形原语；
   - `.dashed` / `.dotted`：直接复用 PR #29 已合入的 `ir.buildDashedPathOps` + `emitStrokePath`（`.dotted` 采用 `cap = .round, dash = [0, thickness * 2.0]`，`.dashed` 采用 `cap = .butt, dash = [thickness * 3.0, thickness * 2.0]`）；
   - `.wavy`：生成波长 `4 * thickness`、振幅 `1.2 * thickness` 的二次贝塞尔路径并调用 `emitStrokePath`。
3. **`impeller` 后端桥接**：在 `src/backends/impeller/engine.zig` 的 `applyTextStyleToImpeller` 同步映射 `ImpellerParagraphStyleSetTextDecoration`、`SetMaxLines`、`SetEllipsis` 与 `kImpellerTextAlignmentJustify`。

## 5. 面向富文本编辑器的 `Paragraph` 命中、选区与光标导航契约

### 5.1 内部逻辑簇映射表（`ClusterRecord`）

`NativeParagraph` 在排版完成后固化紧凑只读表 `clusters: []ClusterRecord`（每字素簇 24 字节，稳态查询 **0 堆分配**）：

```zig
pub const ClusterRecord = struct {
    utf8_start: u32,
    utf8_end: u32,
    line_idx: u32,
    visual_x: f32,
    advance: f32,
    is_rtl: bool,
    is_placeholder: bool,
    placeholder_idx: u16,
};
```

多码点组合音标簇合并至同一 `ClusterRecord`；跨 $K$ 个字素簇的 OpenType 连字（如 `ffi`）按 $K$ 等分宽度生成虚拟子簇，确保光标可移入连字内部。

### 5.2 锁定的 `Paragraph` 编辑器查询签名

在保留 `hitTestByteOnLine(line_idx, local_x) usize` 向后兼容的基础上，锁定以下公开类型与方法签名：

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

- `pub fn prevGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
- `pub fn nextGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
- `pub fn snapToGraphemeBoundary(self: Paragraph, byte_offset: usize) usize`
- `pub fn hitTestPoint(self: Paragraph, local_pt: geom.Point) TextPosition`（RTL 簇右半侧返回 `utf8_start/.downstream`、左半侧返回 `utf8_end/.upstream`；软换行行尾右侧点击返回 `end_byte/.upstream`）
- `pub fn caretMetricsForPosition(self: Paragraph, pos: TextPosition) CaretMetrics`
- `pub fn moveCaretVertical(self: Paragraph, pos: TextPosition, preferred_x: ?f32, delta_lines: i32) struct { pos: TextPosition, preferred_x: f32 }`
- `pub fn selectionRects(self: Paragraph, gpa: std.mem.Allocator, start_byte: usize, end_byte: usize, height_style: BoxHeightStyle) ![]TextBox`
- `pub fn selectionRectsBuf(self: Paragraph, start_byte: usize, end_byte: usize, height_style: BoxHeightStyle, out: []TextBox) usize`
- `pub fn placeholderRects(self: Paragraph) []const PlaceholderBox`

## 6. 分阶段串行 PR 交付清单与防偏离门禁

每个子 PR 必须独立通过 `zig fmt --check`、`zig build verify`（含 `check-core-ir-isolation`）与 `std.testing.allocator` / `FailingAllocator` 零泄漏检查，且严格遵守各阶段的**允许修改文件白名单**：

### PR-1：纯 Zig Unicode 边界引擎（UAX #29 / #14）与编辑器选区/光标 API
- **允许修改文件白名单**：`src/core/ir.zig`、`src/canvas.zig`、`src/lib.zig`、`src/text/{unicode,layout,font,types}.zig`、`src/backends/impeller/engine.zig`（仅查询钩子对接）。
- **禁止事项**：禁止修改 `build.zig.zon`，禁止引入任何外部 C/C++ 依赖或触碰 `src/backends/native/` 渲染管线。
- **验收门禁**：
  - Unicode `GraphemeBreakTest` 核心集（组合重音、CJK、Emoji 肤色 + ZWJ 簇、国旗对、韩文 Jamo、天城文连字簇、`U+FFFC`）全绿；
  - 软换行 `.upstream` vs `.downstream` 消歧、`moveCaretVertical` 跨空行 `preferred_x` 保持、跨行 `selectionRects` / `selectionRectsBuf` 零泄漏单测全绿。

### PR-2：`TextStyle` / `ParagraphStyle` 富文本属性、`InlinePlaceholder` 与五驱动像素一致渲染
- **允许修改文件白名单**：`src/core/ir.zig`、`src/canvas.zig`、`src/lib.zig`、`src/text/{layout,font,types,ttf,dwrite}.zig`、`src/backends/native/native_2d.zig`、`src/backends/impeller/engine.zig`、`src/tests/native_gpu_test.zig`。
- **禁止事项**：禁止修改 Metal/GLES/D3D11/Vulkan/SW 底层着色器源码，所有装饰线必须在 `native_2d.zig` 复用现有 SDF 矩形与 `emitStrokePath`。
- **验收门禁**：
  - `native_gpu_test.zig` 新增富文本黄金像素对拍（覆盖 5 种 `TextDecorationStyle`、`line_through`、`letter_spacing`、`justify`、`max_lines` + `"…"` 截断、`InlinePlaceholder`）：`Software` 对拍 `Metal` / `GLES 3.0` / `Vulkan 1.1` 最大像素偏差 `<= ±4/255`；
  - `paragraphBuild` `FailingAllocator` 穷举 OOM 扫描 0 泄漏。

### PR-3：接入 `pkg/{sheenbidi,harfbuzz,freetype}`、零头文件 Fontconfig/NDK 与 `.otf` / 可变字体
- **允许修改文件白名单**：`build.zig`、`build.zig.zon`、`pkg/{c_text.h,sheenbidi/*,harfbuzz/*,freetype/*,zlib/*,libpng/*}`、`src/text/{shaper_hb,freetype,sys_fontconfig,font,types,ttf,dwrite,atlas}.zig`、`native/metal_native.m`。
- **禁止事项**：禁止静态编译 `fontconfig` 或 `libxml2`；禁止引入外部 `translate_c` / `apple-sdk` 包；禁止破坏默认 `-Dbackend=headless` 0 字节外部下载。
- **验收门禁**：
  - 默认 `zig build verify` 0 下载全绿；`zig build check -Dbackend=native` 七目标（macOS arm64/x64、Linux gnu x64/arm64、Android arm64、Windows gnu x64/arm64）零 sysroot 交叉编译全绿；
  - 内存注册 `.otf`（`OTTO` CFF）与可变字体（`wght` `100..900`）不同轴坐标图集无碰撞光栅化单测全绿。

### PR-4：多语言复杂脚本（Latin + CJK + RTL 阿拉伯语/希伯来语 + 天城文/泰语 + Emoji）端到端验收套件
- **允许修改文件白名单**：`src/tests/*`、`src/text/*`（仅缺陷修复）、`docs/design.md`。
- **验收门禁**：
  - 阿拉伯语连写（跨颜色 Span 不拍断连写、`letter_spacing` 不撕裂连写）；
  - LTR + RTL + 数字混排折行视觉顺序（UAX #9 L1/L2）、RTL 半簇 `hitTestPoint` 方向翻转、混排非连续 `selectionRects` 双矩形验证；
  - 天城文/泰语组合音标 `y_offset` 与 `nextGraphemeBoundary` 单步跨越；
  - `zig fmt --check`、`zig build verify`、`zig build verify -Dbackend=native`（Debug & `ReleaseFast`）全绿且 0 泄漏。

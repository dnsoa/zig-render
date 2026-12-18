# zig-render 架构设计

> 状态：**v1.1（R0、R1、Native N1–N5 与 Issue #21 跨平台复杂文本 P2 全部落地）**　｜　最低工具链：**Zig `0.17.1`**

## 0. 定位与设计目标

`zig-render` 是面向跨平台桌面与移动应用（macOS、iOS、Windows、Linux X11/Wayland、Android）以及无头 CI 环境的**保留式 2D 矢量、富文本排版与硬件视频零拷贝 GPU 合成底座库**。

核心设计准则：
1. **零窗口框架绑定（Bring Your Own Window）**：不耦合 GLFW、SDL3、QuickJS、CSS 或任何 Widget 布局树；仅通过极简 `BackendDesc`、`PresentTarget` 与 `RasterHooks` 对接宿主窗口或离屏缓冲。
2. **零后端符号泄漏与编译期多后端（`-Dbackend=headless | impeller | native`）**：公开 API（`Engine`、`DisplayList`、`Recorder`、`Path`、`Texture`、`FontContext`、`Paragraph`）不出现任何 `Impeller*`、`MTL*` 或 `GL*` 类型。`headless` 后端零 C/C++ GPU SDK 下载，秒级编译并支持 `std.testing.allocator` 严格泄漏审计；`impeller` 后端通过 `b.dependencyLazy` 按目标平台懒加载单个预编译包；远期 `native` 后端可无缝接入原生 SDF/字形图集管线。
3. **五端统一的真零拷贝视频合成（`NV12` / `BGRA8` / `RGBA8`）**：一字不改上游预编译 Impeller SDK，依托持久化 1x UI 离屏缓冲（`PartialPresenter`）与双后端（Metal + GLES 3.0）`VideoPresentCompositor` 在呈现阶段直接零拷贝采样原生硬件缓冲。
4. **稳态零分配与局部脏区光栅化**：扁平索引式 `LayerTree`、`MAX_DAMAGE_RECTS = 4` 多脏区追踪、64px 对齐脏区图集（`PartialPlan`），以及“UI 静止仅视频刷新时 0 次 2D UI 光栅化”快路径。

## 1. 模块分层（严格无环 DAG）

```mermaid
flowchart TD
    Caller["宿主引擎 / UI 框架 / 媒体引擎（零 GPU SDK 耦合）"]
    subgraph ZR["dnsoa/zig-render"]
        Facade["src/lib.zig + src/canvas.zig：顶层门面与编译期 CanvasHooks 装配"]
        Core["src/core/：geom / color / ir(无后端依赖句柄+原子Texture) / external_texture(4槽位多帧在途队列) / compositor(O(N) HashMap DamageTracker) / scheduler(PresentError & PresentOutcome + 单调时钟)"]
        Util["src/util/：deferred_queue(阻塞Mutex泛型延迟销毁队列) / metal_ffi(共享Apple Metal FFI)"]
        Pkg["pkg/ (lazy .zon)：sheenbidi / harfbuzz(AAT+FT) / freetype(17单元) / zlib / libpng"]
        Text["src/text/：unicode(UAX #29/#14) / layout / shaper_hb / freetype / sys_fontconfig / types / ttf(.otf/.ttf/.ttc) / dwrite / atlas / font"]
        Gles["src/backends/gles_compositor.zig：GlProcs / EglProcs / ESSL 3.00 & EXTERNAL_OES / GPU .inline_dl 回读 / ANGLE D3D11 IDXGIKeyedMutex"]
        Nat["src/backends/native/：native_2d(含单点合并五态装饰线与子树裁剪) + engine(Tagged-Union DriverState/WindowBacking) + gles / d3d11 / vulkan / sw + native/metal_native.m"]
        Imp["src/backends/impeller/engine.zig + native/metal_present.m：Impeller Engine / GlBacking / ZrMetalPartialBacking"]
        Tests["src/tests/：native_gpu_test.zig + complex_text_e2e_test.zig + impeller_gpu_test.zig"]
    end

    Caller --> Facade
    Facade --> Core
    Facade --> Text
    Facade --> Nat
    Facade --> Imp
    Text --> Core
    Text --> Pkg
    Gles --> Core
    Nat --> Core
    Nat --> Util
    Nat --> Text
    Nat --> Gles
    Imp --> Core
    Imp --> Util
    Imp --> Gles
    Tests --> Facade
```

## 2. 为什么必须在 `PartialPresenter` 呈现层做跨平台视频零拷贝？

官方预编译 Impeller SDK 在五端均无法仅靠其现有 C 纹理入口实现硬件视频真零拷贝：

| 平台瓶颈 | 根因 | `zig-render` 的解法 |
| :--- | :--- | :--- |
| **macOS / iOS (Metal)** | Impeller C API 无 `MTLTexture` / `IOSurface` 导入入口 | 在 `flutterPrepareForPresent:` 同一条 `MTLCommandBuffer` 内用 `[device newTextureWithDescriptor:iosurface:plane:]` 直接零拷贝绑定双平面 `NV12`（`R8Unorm` + `RG8Unorm`）或 `BGRA8`/`RGBA8` `IOSurface` |
| **Linux (EGL) & Android (`AHardwareBuffer`)** | Impeller GLES 仅采样 `GL_TEXTURE_2D`，不支持 `GL_OES_EGL_image_external_essl3`（`samplerExternalOES`）；NVIDIA 及带 tiled/compressed modifier 或 `NV12` 的 `DMABUF` / `AHB` 绑 `GL_TEXTURE_2D` 会报 `GL_INVALID_OPERATION` | 在 `src/gles_compositor.zig` 呈现阶段使用自建 ESSL 3.00 `samplerExternalOES` 着色器直接零拷贝采样 `EGL_LINUX_DMA_BUF_EXT` / `EGL_NATIVE_BUFFER_ANDROID` `EGLImage` |
| **Windows (ANGLE-D3D11)** | Media Foundation 硬解使用独立 `ID3D11Device`，跨设备共享需 `IDXGIKeyedMutex`；塞进延迟 DisplayList 无法围绕单次采样精确配对 `AcquireSync / ReleaseSync` | 通过 `eglQueryDisplayAttribEXT` + `eglQueryDeviceAttribEXT(EGL_D3D11_DEVICE_ANGLE)` 取回 ANGLE D3D11 设备，单次合成 draw call 前后精确执行 `OpenSharedResource1 → AcquireSync(0, 16ms) → EGL_D3D_TEXTURE_ANGLE(plane 0/1) → Draw → glFlush → ReleaseSync` |
| **五端共同带宽税** | 硬解/采集原生输出均为 `NV12`（12 bpp），Impeller 仅收 `RGBA8888`（32 bpp），强转带来 **2.67×** 显存带宽膨胀与额外 VPP pass | `PlatformBuffer`、`ImportCaps` 与 MSL/ESSL 3.00 着色器原生一等支持 `nv12` + `ColorSpace`（BT.601/709，limited/full） |

## 3. `CompositePlan` 双路径自动路由

`CompositePlan.build` 在每次构建帧计划时对 `LayerTree` 做一次线性扫描，生成供 GPU 后端直接回放的扁平 `PlanPaintOp` 序列（含自动紧致子树包围盒的 `.save_opacity`），无需上层手动指定合成模式：

1. **`.present_underlay` 快路径（覆盖 99% 视频通话、会议宫格、录屏预览、本地播放）**：
   - **条件**：`external_texture` 节点累计不透明度 `== 1.0`、轴对齐，且绘制顺序在其上方的图层中没有与之包围盒相交的 `BackdropFilter`（常规半透明悬浮控制条、字幕、弹窗、圆角裁剪均完全兼容）。
   - **执行**：UI 离屏 1x `backing` 在视频区录制抗锯齿圆角 `DestinationOut` 挖孔，上方悬浮控件照常预乘 `SrcOver` 绘制进 `backing`；`Engine.presentPlan` 上屏阶段先零拷贝绘制视频 quad（片段着色器解析 SDF 圆角抗锯齿覆盖度 `cov`），再预乘 `SrcOver` 叠合 `backing`（代数上与顺序内联混合等价）。
   - **静默跳过 UI 光栅化**：当 `DamageTracker` 判定 `ui_dirty == false`（仅 `external_texture.frame_gen` 推进）时，`plan.canSkipUiRaster() == true`，Metal（`zrMetalPresentVideoOnly`）与 GLES（`GlesVideoCompositor.compositePresent`）均完全跳过 Impeller（**0 次 DisplayList 光栅化**），直接将新视频帧与缓存的 1x UI `backing` 合成上屏。
2. **`.inline_dl` 光学回退路径（1% 复杂光学混合场景）**：
   - **条件**：视频自身处于 `0 < opacity < 1` 交叉淡入淡出，或上方盖有相交的 `BackdropFilter` 毛玻璃需直接模糊视频像素。
   - **执行**：`plan.ui_dirty` 自动置为 `true`；Metal 端经 `Accelerate` `vImage` SIMD 转换、CPU 缓冲端经内联解码路径上传为瞬态 `ImpellerTexture`，交由 Impeller `SaveLayer` + `ImageFilter(Blur)` 统一完成高斯模糊或半透明混合。

## 4. R1 双后端实现与懒加载构建隔离

1. **按需懒加载预编译依赖（`build.zig.zon` + `build.zig`）**：
   - 所有预编译 Impeller `1.4.0`（`macos-arm64/x64`、`linux-x64/arm64`、`windows-x64`、`android-arm64`）与 ANGLE（`macos-arm64/x64`、`windows-x64/arm64`）均标记为 `.lazy = true`。
   - 默认 `-Dbackend=headless` 下载 `0` 字节外部包；`-Dbackend=impeller` 仅通过 `b.dependencyLazy` 拉取当前交叉目标所需的归档。
   - 提供 `zig_render.installRuntimeLibs` 构建辅助函数，在 Windows 目标自动部署 `impeller.dll`、`libEGL.dll`、`libGLESv2.dll` 与 `d3dcompiler_47.dll`。
2. **无头文件 GLES 3.0 / EGL / D3D11 动态绑定（`src/gles_compositor.zig`）**：
   - 不依赖宿主系统的 `<GLES3/gl3.h>`、`<EGL/egl.h>` 或 `<d3d11_1.h>`，任意宿主机均可零配置交叉编译五端目标。
   - `GlStateGuard` 完整保存并隔离 Impeller GLES 3.0 上下文状态（含 `GL_SAMPLER_BINDING`、`GL_PIXEL_UNPACK_BUFFER_BINDING`、`GL_COLOR_WRITEMASK`、VAO、Program、Blend、Scissor/Stencil/Depth 与目标 `target_fbo`），杜绝纹理单元采样器对象污染。
3. **保留式 `DisplayList` 子树缓存与局部瓦片图集**：
   - 不含动态外部纹理的 `canvas.DisplayList` 编译一次后即缓存原生 `ImpellerDisplayList` 句柄，跨帧复用复杂度 `O(1)`。
   - 局部脏区命中 `.atlas` 时，Metal 渲染至 64px 对齐 `tileTexture` 并在同一 `MTLCommandBuffer` 内 `MTLBlitCommandEncoder` 拷入 `backingTexture`；GLES 渲染至最高 4x MSAA 的瓦片 FBO 后经 `computeGlBlitCoords`（自动翻转 OpenGL 底部原点 Y 轴）`glBlitFramebuffer` 合并回 `backing_fbo`。

## 5. 线程与生命周期不变量

1. **UI 线程不触碰 GL/Metal 外部导入**：UI 线程仅构造纯数据 `LayerTree` → `DamageResult` → `CompositePlan`，所有 `ExternalTextureRegistry.acquireForPresent` 与原生句柄绑定均在光栅化/呈现侧执行。
2. **有界双缓冲合并（`<= 2` in-flight / window）**：当 `RasterThread` 正在光栅化帧 `N`，而 UI 线程连续提交帧 `N+1` 与 `N+2` 时，`N+2` 原地覆盖尚未开始的 `N+1`，并通过 `coalescePlans` 合并 `N+1` 的 `DamageList`、`ui_dirty` 与 `backdrop_halo_px`，绝不丢失中间帧脏区，也绝不产生队列积压延迟。
3. **无背压最新帧胜出与多帧在途保护**：生产者任意线程调用 `publish` 覆盖未消费帧时立即在锁外 `release` 旧帧；已被 `acquireForPresent(id, window_id, seq)` 取走上屏的帧，在被下一帧替换后进入每流独立的有界环形队列（`MAX_RETIRING_PER_SLOT = 4`，按 `(window_id, retire_after_seq)` 键控），支持双/三缓冲及多窗口并发呈现，直到对应窗口 `onFramePresented(window_id, completed_seq >= seq)` 确认 GPU 扫描完成后才在锁外安全 `release`。
4. **结构化错误与双帧流水线**：`Engine.presentPlanDetailed` 返回 `PresentError!PresentOutcome`（明确区分 `SwapchainOutOfDate` / `DeviceLost` / `OutOfMemory` 等可恢复错误与 `.seed` / `.partial_tile` / `.video_only` 路径）；`NativeVulkan2D` 通过 `FRAMES_IN_FLIGHT = 2` 帧槽（独立 CommandBuffer、Fence、Semaphore 与 Present DescriptorPool）消除稳态呈现后的同步 `vkWaitForFences` 气泡。
4. **窗口销毁安全排空**：宿主销毁操作系统窗口前调用 `RasterThread.drainWindow(window_id)` 与 `Engine.destroyWindow(window_id)`，安全回收离屏 `backing` 与瓦片纹理。

## 6. 路线图（R0 → R1 → Native N1..N5）

| 阶段 | 交付范围 | 验收门禁 |
| :--- | :--- | :--- |
| **R0（已完成）** | 独立仓库基线、`geom`、`canvas`（含 `Paragraph` UTF-8 换行与光标命中无头模型）、`external_texture`（世代防 ABA + 在途回收）、`compositor`（`LayerTree` + 4 脏区 `DamageTracker` + `CompositePlan` + 64px 脏区图集 `PartialPlan`）、`scheduler`（`RasterThread` + `VsyncPacer`）、五目标交叉编译 `check` | `zig fmt --check`、`zig build verify`（单测 + 5 目标交叉检查 + 示例运行）全绿，`std.testing.allocator` 0 泄漏 |
| **R1（已完成）** | `build.zig.zon` 按目标平台 `lazy = true` 接入预编译 Impeller `1.4.0` 与 Windows/macOS ANGLE（含 `installRuntimeLibs` DLL 部署）；落地统一 `Engine`、Metal `ZrMetalPartialBacking` 与 GLES 3.0 `GlBacking` 双后端 `PartialPresenter` + `VideoPresentCompositor`（`IOSurface` / `GL_TEXTURE_EXTERNAL_OES` / `IDXGIKeyedMutex`） | `-Dbackend=headless` 0 下载全绿；`-Dbackend=impeller` Debug & ReleaseFast 硬件 GPU 像素回读测试全绿，0 泄漏 |
| **N1（已完成）** | `-Dbackend=native` 第一步：跨后端共享纯 Zig `native_2d`（解析 SDF 圆角/描边/`DestinationOut` 挖孔、多停点渐变图集、解析高斯积分 `box_shadow`、自适应贝塞尔细分 + Non-Zero 环绕梯形扫描带路径填充与抗锯齿羽化、嵌套解析 `GpuClip` 栈、`save_opacity` 离屏组层、双通道可分离高斯 `BackdropFilter`）+ `native_font`（纯 Zig TrueType `TTF` 轮廓解析光栅化 + Apple CoreText/CoreGraphics 混排与 Retina 动态 Shelf RGBA8 `GlyphAtlas`）+ 纯原生 Apple Metal 后端（`native/metal_native.m` + `src/native_backend.zig`，`0` 字节外部 C++ SDK 下载） | `zig build verify -Dbackend=native` 与 `-Doptimize=ReleaseFast` Metal GPU 硬件像素回读全绿，0 泄漏 |
| **N2（已完成）** | `-Dbackend=native` OpenGL ES 3.0 / OpenGL 3.3 Core + EGL 原生后端（`src/native_gles.zig`，Linux X11/Wayland、Android、Windows/macOS ANGLE）：无头文件 `GlProcs` + `GL_RGBA32UI` `usampler2D` 2D 数据纹理复放全部 9 类 `PrimKind`、32 层 `GpuClip`、`save_opacity` 池化 FBO、双通道可分离高斯 `BackdropFilter`、64px 局部瓦片 `glBlitFramebuffer`、`0`-UI-raster `video_only` 快路径、跨线程安全 `GlTexGraveyard`，对接 `GlesVideoCompositor`（`DMABUF` `samplerExternalOES` / `AHardwareBuffer` / ANGLE `IDXGIKeyedMutex`），并支持 `.ttc` 字体集解析、引用计数 `SharedFontBlob` 与 Linux/Android 系统字体按需发现 | Apple Metal + ANGLE EGL Pbuffer 双 GPU 硬件像素回读全绿；`-Dwith-angle=false` 零下载 5 端交叉编译全绿，0 泄漏 |
| **N3（已完成）** | `-Dbackend=native` Windows Direct3D 11.1+ + DirectWrite 原生后端（`src/native_d3d11.zig` + `src/native_font.zig`，x64 / arm64 免 ANGLE、零外部 DLL）：无头文件 COM `ID3D11Device1` / `IDXGISwapChain` + HLSL SM 5.0 `StructuredBuffer` 2D 管线、64px 局部脏区 `CopySubresourceRegion`、双通道高斯 `BackdropFilter`、`0`-UI-raster `video_only` 快路径、原生 `OpenSharedResource1` + `IDXGIKeyedMutex` `DXGI_FORMAT_NV12` 双平面 SRV 零拷贝、`D3d11StateGuard`，以及 DirectWrite `IDWriteFactory2` 彩色 Emoji / 内存自定义 `IDWriteFontFileLoader` / `C:\Windows\Fonts` TTF-TTC 回退 | Windows `x86_64` / `aarch64` 零外部 DLL 测试与示例 PE 可执行文件交叉编译链接全绿，COM 引用计数与 OOM 单测 0 泄漏 |
| **N4（已完成）** | `-Dbackend=native` Vulkan 1.1+ 原生后端（`src/native_vulkan.zig`）：无头文件动态 `vkGetInstanceProcAddr`、离线 `SPV_ENV_VULKAN_1_1` 校验 SPIR-V + Coherent `std430` SSBO & Push Constants 2D 管线、64px 局部脏区 `vkCmdCopyImage`、双通道高斯 `BackdropFilter`、`0`-UI-raster `video_only` 快路径、跨线程安全 `VkTexGraveyard`，以及 Linux `DMABUF`（`dup` 安全 + DRM modifier）/ Android `AHardwareBuffer` / Windows `D3D11_TEXTURE` `VkWin32KeyedMutexAcquireReleaseInfoKHR` + `VkSamplerYcbcrConversion` 零拷贝 | Metal + ANGLE GLES 3.0 + Vulkan 1.1+（MoltenVK）三套硬件 GPU 像素回读全绿；七端零头文件交叉编译全绿，0 泄漏 |
| **N5（已完成）** | `-Dbackend=native` & `-Dbackend=headless` 确定性纯 Zig `@Vector` SIMD CPU 离屏软件光栅与视频合成后端（`src/native_sw.zig`：`BackendDesc.software`、`PresentTarget.cpu_rgba` 预乘/非预乘直通 RGBA8、`SwOffscreenTarget`、24.8 定点 Top-Left Fill Rule + 4 像素宽 `@Vector` SIMD SDF/Clip/高斯模糊、持久化 1x `SwWindowBacking` + 64px 局部脏区合并、`0`-UI-raster `video_only` 子矩形 `NV12` BT.601/709 合成）及跨后端黄金像素一致性套件 | 无 GPU `-Dbackend=headless` 纯 CPU 黄金像素测试全绿；`Software` 对拍 `Metal` / `GLES 3.0` / `Vulkan 1.1+` 硬件像素偏差 `<= ±4/255`，0 泄漏 |
| **P2（已完成，#21）** | 跨平台“塑形统一（SheenBidi + HarfBuzz）、光栅原生（CoreText / DirectWrite / FreeType）”文本管线：`pkg/{sheenbidi,harfbuzz,freetype,zlib,libpng}` 懒加载（含 AAT 与 `CBDT` 彩色 Emoji）、零头文件 OS 回退（`dlopen("libfontconfig.so.1")` / Android NDK / `IDWriteFontFallback`）、`.otf` CFF/CFF2 与可变字体双侧同步（含稳定 `font_id` 哈希）、每段落局部线程安全 `hb_buffer_t`、`ParagraphBuilder` 深拷贝切片池（`family`/`locale`/`variations`/`ellipsis`）、`native_2d.zig` 五态连续合并装饰线、`InlinePlaceholder`、换行后 UAX #9 L1/L2 视觉重排，以及 `Paragraph.Inner` 单点编辑器 UAX #29/UAX #14 字素簇光标/`CaretAffinity`/`selectionRects` API | 默认 `headless` 0 下载全绿；两级七端交叉检查全绿；PR-1~PR-4 多语言端到端验收套件（Latin + CJK `locl` + Arabic 连写/截断收尾 + BiDi 混排选区/半簇命中 + Devanagari/Thai 音标 + Color Emoji `VS15/VS16`）与五驱动黄金像素偏差 `<= ±4/255`，0 泄漏 |

# zig-render 架构设计

> 状态：**v0.1（R0 基线已落地，R1/R2 推进中）**　｜　最低工具链：**Zig `0.17.1`**

## 0. 定位与设计目标

`zig-render` 是面向跨平台桌面与移动应用（macOS、iOS、Windows、Linux X11/Wayland、Android）以及无头 CI 环境的**保留式 2D 矢量、富文本排版与硬件视频零拷贝 GPU 合成底座库**。

核心设计准则：
1. **零窗口框架绑定（Bring Your Own Window）**：不耦合 GLFW、SDL3、QuickJS、CSS 或任何 Widget 布局树；仅通过极简 `BackendDesc` 与 `RasterHooks` 对接宿主窗口或离屏缓冲。
2. **零后端符号泄漏与编译期多后端（`-Dbackend=headless | impeller | native`）**：公开 API 不出现任何 `Impeller*`、`MTL*` 或 `GL*` 类型。`headless` 后端零 C/C++ GPU SDK 下载，秒级编译并支持 `std.testing.allocator` 严格泄漏审计；`impeller` 后端按目标平台懒加载单个预编译包；远期 `native` 后端可无缝接入原生 SDF/字形图集管线。
3. **五端统一的真零拷贝视频合成（`NV12` / `BGRA8` / `RGBA8`）**：一字不改上游预编译 Impeller SDK，依托持久化 1x UI 离屏缓冲（`PartialPresenter`）与双后端（Metal + GLES 3.0）`VideoPresentCompositor` 在 `RasterThread` 上屏阶段直接零拷贝采样原生硬件缓冲。
4. **稳态零分配与局部脏区光栅化**：扁平索引式 `LayerTree`、`MAX_DAMAGE_RECTS = 4` 多脏区追踪、64px 对齐脏区图集（`PartialPlan`），以及“UI 静止仅视频刷新时 0 次 2D UI 光栅化”快路径。

## 1. 模块分层

```mermaid
flowchart TD
    Caller["宿主引擎 / UI 框架 / 媒体引擎（零 GPU SDK 耦合）"]
    subgraph ZR["dnsoa/zig-render"]
        Geom["src/geom.zig：Point / Rect / RRect / Mat2D / Color / ColorSpace"]
        Canvas["src/canvas.zig：Recorder / DisplayList / Path / Texture / FontContext / Paragraph"]
        Ext["src/external_texture.zig：PlatformBuffer(NV12/BGRA/RGBA) / ImportCaps / ExternalTextureRegistry"]
        Comp["src/compositor.zig：LayerTree / DamageTracker / CompositePlan / PartialPlan"]
        Sched["src/scheduler.zig：RasterThread（双缓冲合并） / VsyncPacer"]
        Backend["Backend 层（编译期切换）：headless（R0） | impeller + VideoPresentCompositor（R1） | native（R2+）"]
    end

    Caller --> Canvas
    Caller --> Ext
    Caller --> Comp
    Caller --> Sched
    Canvas --> Geom
    Ext --> Geom
    Comp --> Canvas
    Comp --> Ext
    Sched --> Comp
    Backend --> Sched
```

## 2. 为什么必须在 `PartialPresenter` 呈现层做跨平台视频零拷贝？

官方预编译 Impeller SDK 在五端均无法仅靠其现有 C 纹理入口实现硬件视频真零拷贝：

| 平台瓶颈 | 根因 | `zig-render` 的解法 |
| :--- | :--- | :--- |
| **macOS / iOS (Metal)** | Impeller C API 无 `MTLTexture` / `IOSurface` 导入入口 | 在 Metal 呈现回调同一条 `MTLCommandBuffer` 内用 `[device newTextureWithDescriptor:iosurface:plane:]` 直接采样双平面 `NV12` / `BGRA` `IOSurface` |
| **Linux (EGL) & Android (`AHardwareBuffer`)** | Impeller GLES 仅采样 `GL_TEXTURE_2D`，不支持 `GL_OES_EGL_image_external_essl3`（`samplerExternalOES`）；NVIDIA 及带 tiled/compressed modifier 或 `NV12` 的 `DMABUF` / `AHB` 绑 `GL_TEXTURE_2D` 会报 `GL_INVALID_OPERATION` | 在 GLES 3.0 呈现阶段使用自建 ESSL 3.00 `samplerExternalOES` 着色器直接零拷贝采样 `EGLImage` |
| **Windows (ANGLE-D3D11)** | Media Foundation 硬解使用独立 `ID3D11Device`，跨设备共享需 `IDXGIKeyedMutex`；塞进延迟 DisplayList 无法围绕单次采样精确配对 `AcquireSync / ReleaseSync` | 在呈现阶段单次合成 draw call 前后精确执行 `OpenSharedResource1 → AcquireSync → Draw → glFlush → ReleaseSync` |
| **五端共同带宽税** | 硬解/采集原生输出均为 `NV12`（12 bpp），Impeller 仅收 `RGBA8888`（32 bpp），强转带来 **2.67×** 显存带宽膨胀与额外 VPP pass | `PlatformBuffer` 与 `ImportCaps` 原生一等支持 `nv12` + `ColorSpace`（BT.601/709，limited/full） |

## 3. `CompositePlan` 双路径自动路由

`CompositePlan.build` 在每次构建帧计划时对 `LayerTree` 做一次线性扫描，无需上层手动指定模式：

1. **`.present_underlay` 快路径（覆盖 99% 视频通话、会议宫格、录屏预览、本地播放）**：
   - **条件**：`external_texture` 节点累计不透明度 `== 1.0`、轴对齐，且绘制顺序在其上方的图层中没有与之包围盒相交的 `BackdropFilter`（常规半透明悬浮控制条、字幕、弹窗、圆角裁剪均完全兼容）。
   - **执行**：UI 离屏 1x `backing` 在视频区录制抗锯齿圆角 `DstOut` 挖孔，上方悬浮控件照常预乘 `SrcOver` 绘制进 `backing`；`RasterThread` 上屏阶段先零拷贝画视频 quad，再预乘 `SrcOver` 叠合 `backing`（代数上与顺序内联混合逐比特等价）。
   - **静默跳过 UI 光栅化**：当 `DamageTracker` 判定 `ui_dirty == false`（仅 `external_texture.frame_gen` 推进）时，`plan.canSkipUiRaster() == true`，五端均无需重跑 2D UI 引擎光栅化，直接复用上一帧 UI `backing` 与新视频帧合成上屏。
2. **`.inline_dl` 光学回退路径（1% 复杂光学混合场景）**：
   - **条件**：视频自身处于 `0 < opacity < 1` 交叉淡入淡出，或上方盖有相交的 `BackdropFilter` 毛玻璃需直接模糊视频像素。
   - **执行**：`plan.ui_dirty` 自动置为 `true`；在 `RasterThread` 持有图形上下文时，GLES 端复用同一着色器先将 `EXTERNAL_OES` / `NV12` 离屏 blit 到流复用的 `RGBA8 GL_TEXTURE_2D`（仍 0 CPU 拷贝），Metal 端经 `vImage` 上传为内联纹理，随后交由 2D 引擎统一做高斯模糊或半透明混合。

## 4. 线程与生命周期不变量

1. **UI 线程不触碰 GL/Metal 外部导入**：UI 线程仅构造纯数据 `LayerTree` → `DamageResult` → `CompositePlan`，所有 `ExternalTextureRegistry.acquireForPresent` 与原生句柄绑定均在 `RasterThread` 执行。
2. **有界双缓冲合并（`<= 2` in-flight / window）**：当 `RasterThread` 正在光栅化帧 `N`，而 UI 线程连续提交帧 `N+1` 与 `N+2` 时，`N+2` 原地覆盖尚未开始的 `N+1`，并通过 `coalescePlans` 合并 `N+1` 的 `DamageList`、`ui_dirty` 与 `backdrop_halo_px`，绝不丢失中间帧脏区，也绝不产生队列积压延迟。
3. **无背压最新帧胜出与在途保护**：生产者任意线程调用 `publish` 覆盖未消费帧时立即在锁外 `release` 旧帧；已被 `acquireForPresent(id, seq)` 取走上屏的帧，在被下一帧替换后保留于 `retiring` 槽位，直到 `onFramePresented(completed_seq >= seq)` 确认 GPU 扫描完成后才调用 `release`。
4. **窗口销毁安全排空**：宿主销毁操作系统窗口前调用 `RasterThread.drainWindow(window_id)`，丢弃待执行帧并同步等待该窗口正在执行的帧完成。

## 5. 路线图（R0 → R2）

| 阶段 | 交付范围 | 验收门禁 |
| :--- | :--- | :--- |
| **R0（已完成）** | 独立仓库基线、`geom`、`canvas`（含 `Paragraph` UTF-8 换行与光标命中无头模型）、`external_texture`（世代防 ABA + 在途回收）、`compositor`（`LayerTree` + 4 脏区 `DamageTracker` + `CompositePlan` + 64px 脏区图集 `PartialPlan`）、`scheduler`（`RasterThread` + `VsyncPacer`）、五目标交叉编译 `check` | `zig fmt --check`、`zig build verify`（单测 + 5 目标交叉检查 + 示例运行）全绿，`std.testing.allocator` 0 泄漏 |
| **R1** | `build.zig.zon` 按目标平台 `lazy = true` 接入预编译 Impeller SDK 与 Windows/macOS ANGLE（含 `installRuntimeLibs` DLL 部署）；迁入 Metal `ZiMetalPartialBacking` 与 GLES 3.0 `GlBacking`，落地双后端 `VideoPresentCompositor`（`IOSurface` / `GL_TEXTURE_EXTERNAL_OES` / `IDXGIKeyedMutex`） | 五端快路径 1080p60 持续 60 s CPU `memcpy` = 0；UI 静止时 2D 光栅化调用 = 0；圆角 + 半透明叠层与内联路径像素误差 ≤ 1 LSB |
| **R2** | `millken/zi` 切换依赖 `dnsoa/zig-render`（移除 `zi` 内置 `third_party/impeller` 与 `c.imp`）；`podto/zi-media` 与 `podto/zi-video` 接入零拷贝外部纹理；按需演进 `-Dbackend=native` 轻量 SDF 后端 | `zi` 既有测试集 100% 零回归；无头 `zi test` 免下载图形 SDK |

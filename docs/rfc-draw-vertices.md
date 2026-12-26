# `zig-render` `drawVertices` 通用三角形网格绘制接缝 RFC 与实施计划

> **状态**: Draft v2（已响应 PR #89 初审意见）
> **仓库**: `dnsoa/zig-render`（Zig 0.17.1，基准提交 `main @ 2115eb6`）
> **关联下游**: `millken/zi`（最小 `PaintTarget` 接缝）、`podto/zi-spine`（Spine 骨骼动画扩展）、3D 翻牌/搓牌网格组件

---

## 1. 背景、目标与非目标

### 1.1 背景

`dnsoa/zig-render` 已具备 5 端原生 GPU/SIMD 2D 渲染管线（Apple Metal、GLES 3.0/EGL、D3D11、Vulkan 1.1+、`@Vector` SIMD CPU）、`PaintSpan` 富文本绘制（`#87`）以及透明外部纹理叠层通道（`#88`，支撑 `podto/zi-fx` 的 `.plist` 粒子与 Alpha Video / PAG-BMP）。

面向棋牌、互动动效与轻量 2D 游戏场景，上层还缺少一个通用的**带 UV 与逐顶点色的三角形网格绘制原语（`drawVertices`）**。一旦在 `zig-render` 补齐该底层原语，可一次性解锁三类高频能力：

1. **骨骼与蒙皮网格（Spine / DragonBones）**：支持任意三角形网格、逐顶点染色、**Spine Two-Color Tint（明暗双色染色）**、Premultiplied Alpha（PMA）图集以及多 Slot 合批。
2. **牌面 3D 透视翻转与搓牌/掀牌弯曲变形**：上层在 CPU 计算 `4×6` / `8×8` 细分网格的透视投影坐标与弯曲顶点，直接通过 `drawVertices` 提交纹理网格，**无需把整套 2D `Mat2D` 合成与 UI 命中测试改造成 3D `Mat4x4`**。
3. **自定义拖尾（Ribbon）/ 刀光 / 顶点渐变网格**：无需为不规则几何体反复构造 `Path` 并触发 CPU 三角剖分。

### 1.2 核心目标

- **零 GPU ABI 破坏**：保持 `GpuVertex`（48B）、`GpuPrim`（128B）、`GpuClip`（64B）与 `GpuCmdC` 结构体布局完全不变，不修改 5 端顶点属性描述。
- **单 Draw Call 合批**：同图集页、同可合并混合模式（`.source_over` / `.plus` / `.screen` 等）下的连续多次 `drawVertices` 调用——即使每个 Slot 携带不同的 `dark_color` 或 `ColorFilter`——在 `FrameCompiler` 中自动合并为单次 GPU Draw Call。
- **完整语义继承**：自动继承当前 `Recorder` 状态的 `CTM`、`clipRect` / `clipRRect` / `clipPath`、`saveLayer`、`opacity`、`blend_mode`、`ColorFilter`（如置灰）与 `ImageFilter`（模糊）。
- **5 端原生像素一致**：Metal、GLES 3.0、D3D11、Vulkan 与 SIMD CPU（`sw.zig`）满足 `<= ±4/255` 黄金像素校验。
- **OOM 零泄漏与录制期防越界**：越界索引在录制期立即返回错误，纹理引用计数严格配对释放。

### 1.3 明确非目标

- 不引入开放式自定义片元 Shader 语言（保留 5 端 uber-shader 确定性与像素一致红线）。
- 不新增 3D 深度缓冲（Z-Buffer）或全管线 `Mat4x4` 透视矩阵。
- 不为 GPU 后端新增独立 Index Buffer 管线（编译期在 `FrameCompiler` 稳态复用缓冲中展开为 `GpuVertex` 三角形列表，与 `native_2d` 既有架构保持一致）。
- 不在 `impeller` 后端模拟网格绘制（Flutter Impeller C API 未暴露通用 `DrawVertices` 入口）。

---

## 2. 公共 API 与 IR 设计

### 2.1 新增公共类型（`src/core/ir.zig` 并在 `src/lib.zig` 重导出）

```zig
/// 通用 2D 三角形网格顶点。
pub const MeshVertex = extern struct {
    /// 逻辑坐标；编译期由当前 CTM (`Mat2D`) 变换到屏幕像素空间。
    pos: geom.Point,
    /// 归一化纹理坐标 `[0..1]`（左上原点，top-down）；当 `texture == null` 时忽略。
    uv: geom.Point = .{ .x = 0, .y = 0 },
    /// Straight-alpha 扩展 sRGB 顶点色（编译期转为当前 `ColorPipeline` 预乘色）。
    color: geom.Color = .{ .r = 1, .g = 1, .b = 1, .a = 1 },
};

/// `Recorder.drawVertices` 绘制选项。
pub const DrawVerticesOptions = struct {
    /// 可选采样纹理；为 `null` 时按纯顶点色三角形绘制。
    texture: ?Texture = null,
    /// 纹理采样过滤方式（`.linear` 或 `.nearest`）。
    sampling: geom.Sampling = .linear,
    /// 为 `true` 时表示上传纹理像素本身已是 Premultiplied Alpha（Spine PMA 图集常见导出格式），
    /// 避免二次预乘导致半透明边缘发黑。仅 `texture != null` 时生效。
    premultiplied_alpha: bool = false,
    /// 可选 Spine Two-Color Tint 暗部染色（使用 `.r/.g/.b`，忽略 `.a`）。
    /// 仅 `texture != null` 时生效；为 `null` 时退化为标准单色顶点调制。
    dark_color: ?geom.Color = null,
};
```

> **UV 寻址约定**：沿用 `zig-render` 既有纹理采样器配置（`CLAMP_TO_EDGE`），不在此 RFC 中新增重复平铺（`REPEAT`）采样器状态。

### 2.2 `Recorder.drawVertices` 签名与录制期契约

```zig
pub fn drawVertices(
    self: *Self,
    vertices: []const MeshVertex,
    indices: ?[]const u16,
    opts: DrawVerticesOptions,
) !void
```

**校验与边界不变量**：

| 条件 | 行为 |
| :--- | :--- |
| `vertices.len < 3` 或 `indices != null and indices.?.len < 3` | 直接 no-op 返回 `void`，不写入 IR、不增加纹理引用 |
| `vertices.len > 65535` | 返回 `error.InvalidVertices`（保证 `u16` 索引空间闭合） |
| `indices != null and indices.?.len % 3 != 0` | 返回 `error.InvalidVertices` |
| `indices == null and vertices.len % 3 != 0` | 返回 `error.InvalidVertices` |
| `indices != null` 且存在 `idx >= vertices.len` | 返回 `error.InvalidVertices`（录制期失败，杜绝编译期 OOB） |
| `v.pos.x` 或 `v.pos.y` 含 `NaN` / `Inf` | 计算 `local_bounds` 时跳过非有限点；编译期跳过包含任意非有限顶点的退化三角形（与 `ir.zig` 既有 `setTransform` 容错风格一致） |
| 全部顶点非有限导致 `local_bounds` 无效 | 直接 no-op 返回 `void` |

### 2.3 `DisplayListAux` 与 `RecordedOp` 编码

在 `src/core/ir.zig` 的 `DisplayListAux` 中新增三段平铺存储，保持 `RecordedOp` 联合体尺寸零增长：

```zig
pub const RecordedDrawVertices = struct {
    texture: ?Texture = null,
    verts_off: u32,
    verts_len: u32,
    indices_off: u32,
    /// `0` 表示非索引三角形列表；`> 0` 表示从 `mesh_indices[indices_off..]` 读取。
    indices_len: u32,
    /// 录制期预计算的局部坐标 AABB，供 `beginDrawPasses` 确定离屏层/模糊边界。
    bounds: geom.Rect,
    sampling: geom.Sampling = .linear,
    premultiplied_alpha: bool = false,
    dark_color: ?geom.Color = null,
};
```

- `DisplayListAux` 新增字段：
  - `mesh_vertices: []MeshVertex = &.{}`
  - `mesh_indices: []u16 = &.{}`
  - `draw_vertices: []RecordedDrawVertices = &.{}`
- `DisplayListAux.deinit(gpa)`：遍历 `self.draw_vertices`，对非空 `dv.texture` 调用 `release()`，再依次释放三个切片。
- `Recorder` 在所有数组追加均成功后才对 `opts.texture` 执行 `retain()`（或使用 `errdefer` 回滚），确保 OOM 注入测试下零泄漏。
- `RecordedOp` 新增 1 个成员：`draw_vertices: u32`（指向 `aux.draw_vertices` 下标）。
- **边界与合成器兼容**：与 `fill_rect` / `draw_texture` 保持一致，`Recorder.cull_bounds` 仍由调用方在 `Recorder.init(gpa, cull_bounds)` 时声明（不逐 op 扩张）；`RecordedDrawVertices.bounds` 专用于 `beginDrawPasses` 计算离屏层与模糊区域。`DamageTracker`（`compositor.zig`）基于 `LayerSnapshot` diff，**`src/core/compositor.zig` 零改动**。

---

## 3. 零 ABI 改动编译方案（`src/backends/native/native_2d.zig`）

### 3.1 `GpuVertex` 与 `GpuPrim` 槽位复用

`native_2d.zig` 中已锁定的 GPU 结构体天然满足需求：

- `GpuVertex`（48B）：已有 `pos: [2]f32`、`uv: [2]f32`、`color: [4]f32`、`prim_idx: u32`、`_pad: [3]u32`。
- `GpuPrim`（128B）在 `PrimKind.tex_rgba`（`kind == 7`）下的标志位与字段复用如下：

| `GpuPrim` 字段 / bit | 现有用途（`PrimKind.tex_rgba`） | 本 RFC 新增用途 |
| :--- | :--- | :--- |
| `flags` bits `0..1` (`& 3`) | `0`=straight 上传纹理；`1`=离屏 FBO 预乘层；`2`=backdrop blur | **保持不变**（详见下方 GLES Y 翻转避坑说明） |
| `flags` bits `2..3` (`>> 2 & 3`) | `ColorFilter` 模式（`0`=无、`1`=matrix、`2`=blend） | 保持不变，正交兼容 |
| `flags` bit `4` (`16`) | 空闲 | **`FLAG_VERTEX_COLOR`**：启用 `v_color` 逐顶点调制 |
| `flags` bit `5` (`32`) | 空闲 | **`FLAG_DARK_TINT`**：启用 Spine Two-Color Tint |
| `flags` bit `6` (`64`) | 空闲 | **`FLAG_PMA_TEXTURE`**：标记 `base_mode == 0` 的上传纹理为 Premultiplied Alpha |
| `flags` bit `7` (`128`) | `decode_srgb`（线性帧缓冲解码开关） | 保持不变，正交兼容 |
| `flags` bits `8..11` (`>> 8 & 15`) | `ColorFilter.blend.mode` | 保持不变，正交兼容 |
| `color0.rgb` | 未读取（固定 `{1,1,1}`） | 存放已转至当前色彩空间的 `dark_color.rgb` |
| `color0.a` | 继承的 `cur.opacity` | 保持不变 |

> **关键避坑：为什么上传型 PMA 纹理必须用 `FLAG_PMA_TEXTURE (bit 6)`，而不能复用 `base_mode == 1`？**
> 在 `src/backends/native/gles.zig:434` 中，`base_mode == 1` 专用于**离屏 FBO 层**，会执行 `1.0 - v_uv.y * u_tex_uv_scale.y` 的 Y 轴翻转，且跳过 sRGB 解码。上传的 Spine PMA 图集是 top-down 纹理且可能需要 sRGB->Linear 解码，因此必须走 `base_mode == 0` 路径并通过 `bit 6 (64)` 区分 PMA 与 Straight Alpha。

> **前向兼容预留**：对于 3D 翻牌/搓牌，CPU 细分 `4×6` 或 `8×8` 网格即可消除仿射 UV 畸变且本身也是弯曲变形所需；若未来需要单 Quad 透视校正插值，`GpuVertex._pad[0]`（空闲 32-bit）可直接承载 `inv_w`，仍不破坏 48B 布局。

### 3.2 `emitDrawVertices` 编译路径

1. **早退检查**：
   - `cur.scissor[2] <= 0 or cur.scissor[3] <= 0` 或 `!dv.bounds.isValid()` 直接返回。
   - `cur.opacity <= 0.001 and eff_blend.isNoopOnZeroColor()` 直接返回。
2. **多 Pass 包装**：
   - 调用 `beginDrawPasses(dv.bounds, null)` + `while (try self.nextDrawPass(&scope)) |pass_blend|`，自动兼容可编程混合模式（`overlay`/`darken`/`lighten`/`difference`）、`clipRRect`/`clipPath`、`saveLayer` 与 `ImageFilter.blur`。
3. **路径 A：带纹理网格（`dv.texture != null`）**：
   - 复用 `emitDrawTexture` 相同纹理上传逻辑：`hooks.ensureTexture(hooks.ctx, tex)` -> `.external_gpu`，否则回退 `.transient`。
   - 构造 1 个 `GpuPrim`：
     - `kind = @backingInt(PrimKind.tex_rgba)`
     - `clip_idx = st.clip_idx`
     - `px_scale = 1.0`
     - `flags`: 置位 `16`（`FLAG_VERTEX_COLOR`）；若 `dv.premultiplied_alpha` 置位 `64`（`FLAG_PMA_TEXTURE`）；若 `dv.dark_color != null` 置位 `32`（`FLAG_DARK_TINT`）；若 `self.color_pipeline.useLinearBacking()` 置位 `128`。
     - `color0`: `{ dark_rgb[0], dark_rgb[1], dark_rgb[2], std.math.clamp(cur.opacity, 0.0, 1.0) }`（其中 `dark_rgb` 按 `color_pipeline` 转换，**不做 alpha 预乘**；无 `dark_color` 时为 `{ 0, 0, 0 }`）。
     - 调用 `encodeColorFilterInPrim(&prim, cur.color_filter, self.color_pipeline)`。
   - 遍历三角形（按 `mesh_indices` 或顺序 3 顶点）：
     - 跳过任一顶点 `pos` 非有限的退化三角形；
     - 用 `st.ctm.mapPoint(v.pos.x, v.pos.y)` 变换位置；
     - 写入 `uv = .{ v.uv.x, v.uv.y }`；
     - 写入 `color = premulColorForPipeline(v.color, 1.0, self.color_pipeline)`（注意这里传 `1.0` 而非 `cur.opacity`，由片元着色器末尾统一乘 `prim.color0.a`，避免透明度被平方）。
   - 调用 `appendBatchVerts(pass_blend, tex_kind, gpu_ptr, trans_idx, dv.sampling, st.scissor, first_v, v_count)`。
4. **路径 B：无纹理网格（`dv.texture == null`）**：
   - 使用现有 `PrimKind.solid_tri`（`kind = 0`, `flags = 0`），`tex_kind = .none`，**无需修改 5 端 `solid_tri` 着色器**。
   - 每个顶点在 CPU 侧计算 `vc = premulColorForPipeline(v.color, cur.opacity, self.color_pipeline)`；若 `cur.color_filter != null`，在 CPU 侧调用辅助函数 `applyColorFilterCpu(vc, cur.color_filter.?, self.color_pipeline)` 后写入 `GpuVertex.color`。
   - 调用 `appendBatchVerts(pass_blend, .none, null, 0, .linear, st.scissor, first_v, v_count)`。

### 3.3 合批行为分析

`appendBatchVerts` 的合批键为 `(blend, tex_kind, sampling_nearest, gpu_tex, transient_idx, scissor, contiguous_verts)`（且 `can_merge` 排除 `.source` / `.multiply` / `.src_in`）。

由于 `FLAG_DARK_TINT`、`dark_color`、`FLAG_PMA_TEXTURE`、`ColorFilter` 和 `clip_idx` 均存储在 SSBO `prims[v_prim_idx]` 中：
- 一个 40 个 Slot、共享同一张图集页的 Spine 角色，只要混合模式相同（如 `.source_over` 或 `.plus`），即便各 Slot 有独立的 `dark_color` 或透明度，最终也会合并为 **1 次 GPU Draw Call**。
- `.multiply` 混合模式沿用现有规则不跨绘制合并，保证像素正确性。

---

## 4. 5 端原生着色器与软光栅统一规范

### 4.1 统一片元求值顺序（`PrimKind.tex_rgba`，`base_mode == 0`）

所有 5 端原生实现必须严格遵循以下 5 步顺序：

```glsl
// 1. 采样原始纹理 (top-down UV)
vec4 raw = sample_tex0(tuv);

// 2. 转至当前帧缓冲色彩空间并统一为 Premultiplied Alpha `c`
vec4 c;
if ((pr.flags & 64) != 0) {
    // Premultiplied Alpha 上传纹理 (如 Spine PMA 图集)
    c = raw;
    if ((pr.flags & 128) != 0 && linear_mode > 0) {
        float a = clamp(c.a, 0.0, 1.0);
        vec3 u = (a > 1e-5)
            ? max(vec3(0.0), zrDecodeSrgbToBacking(clamp(c.rgb / a, vec3(0.0), vec3(1.0)), linear_mode))
            : vec3(0.0);
        c = vec4(u * a, a);
    }
} else {
    // Straight Alpha 上传纹理 (既有逻辑)
    vec3 rgb = ((pr.flags & 128) != 0 && linear_mode > 0)
        ? max(vec3(0.0), zrDecodeSrgbToBacking(raw.rgb, linear_mode))
        : raw.rgb;
    c = vec4(rgb * raw.a, raw.a);
}

// 3. 逐顶点染色 / Spine Two-Color Tint
if ((pr.flags & 16) != 0) {
    if ((pr.flags & 32) != 0) {
        c = vec4(
            c.rgb * v_color.rgb + max(c.a - c.rgb, vec3(0.0)) * pr.color0.rgb * v_color.a,
            c.a * v_color.a
        );
    } else {
        c = c * v_color;
    }
}

// 4. 应用 Paint / Layer ColorFilter (如 Grayscale 置灰)
c = zrApplyColorFilter(c, pr.flags, ...);

// 5. 应用继承透明度
out_col = c * pr.color0.a;
```

**数学一致性验证（对齐 Esoteric Software 官方 Spine Two-Color Tint / Tint Black 规范）**：
- Spine 官方 Two-Color Tint（又称 **Tint Black**，见 `spine-unity` Rendering 文档 `Spine/Skeleton Tint` 以及 `EsotericSoftware/spine-runtimes` 的 `spine-webgl` / `spine-cocos2dx` / `spine-libgdx` 着色器）将纹理**亮部**用 `light`（`Tint Color`）染色、**暗部**用 `dark`（`Black Point`）染色：
  - Straight Alpha 形式：`out.rgb = (tex.rgb * light.rgb + (1 - tex.rgb) * dark.rgb) * tex.a * light.a`，`out.a = tex.a * light.a`。
  - 转为 Premultiplied Alpha（设 `c = (tex.rgb * tex.a, tex.a)`，`v_color = (light.rgb * light.a, light.a)`）：
    `out.rgb = c.rgb * v_color.rgb + (c.a - c.rgb) * dark.rgb * v_color.a`，`out.a = c.a * v_color.a`（与 `spine-runtimes` 官方 PMA 着色器 `((texColor.a - 1.0) * v_dark.a + 1.0 - texColor.rgb) * v_dark.rgb + texColor.rgb * v_light.rgb` 在 `v_dark.a = 1.0` 且 `v_dark.rgb` 预乘 `light.a` 时逐项恒等）。
- 边界校验：
  - 当 `dark = (0,0,0)`：`out = c * v_color`，退化为标准单色顶点调制。
  - 当 `tex = (0,0,0,1)`（不透明黑）且 `light = (1,1,1,1)`：`c.a - c.rgb = (1,1,1)`，输出 `dark.rgb`（暗部染黑点色）。
  - 当 `tex = (1,1,1,1)`（不透明白）：`c.a - c.rgb = (0,0,0)`，输出 `light.rgb`（亮部染亮色）。
  - 当 `light = dark`：输出纯色覆盖 `light.rgb * tex.a * light.a`；当 `light = (0,0,0,1), dark = (1,1,1)`：反色。
  - 当 `tex.a == 0`：`c = (0,0,0,0)`，输出 `(0,0,0,0)`，透明区域无溢色。
  - `max(c.a - c.rgb, 0.0)` 防护 HDR / FP16 下 `c.rgb > c.a` 导致的负值伪影。

### 4.2 5 端改动点清单

| 后端 | 目标文件 | 具体改动 |
| :--- | :--- | :--- |
| **Vulkan** | `shaders/vk_2d.frag` | 在 `pr.kind == 7` 的 `else`（`base_mode == 0`）分支按 4.1 节更新，随后执行 `shaders/compile_spirv.sh` 重新生成 SPIR-V |
| **Metal** | `native/metal_native.m` | 在 `prim.kind == 7` 的 `else` 分支按 4.1 节更新（保留既有 `tex_uv_min`/`tex_uv_max` clamp） |
| **GLES 3.0** | `src/backends/native/gles.zig` | 在 `prim_kind == 7` 的 `else` 分支按 4.1 节更新（注意使用 `v_color`、`prim_color0.rgb`、`u_linear_mode`；不碰 `base_mode == 1` 的 FBO Y 翻转分支） |
| **D3D11** | `src/backends/native/d3d11.zig` | 在 `prim.kind == 7` 的 `else` 分支按 4.1 节更新（使用 `inp.color`、`prim.color0.rgb`、`saturate`/`max`） |
| **SIMD CPU** | `src/backends/native/sw.zig` | 在 `.tex_rgba` 的 `else` 分支按 4.1 节更新，复用既有 `flat_color` 快路径与 `c0_vec`/`c1_vec`/`c2_vec` 重心插值 |

### 4.3 非原生后端策略

- **`headless`**：完整支持 IR 录制、边界计算、验证与释放。
- **`impeller`**（`src/backends/impeller/engine.zig`）：在 `displayListTryBuildStatic`（`engine.zig:943-965`，含 `else => {}` 兜底）中显式新增 `.draw_vertices => return null` 分支，并在 `buildImpellerDisplayList` 穷举 `switch` 中显式补齐 `.draw_vertices => {}` no-op 分支；黄金像素对比测试将 `draw_vertices` 用例限定于 5 端原生后端互验（Metal/GLES/D3D11/Vulkan 对齐 SIMD SW 参考）。

---

## 5. 下游 `millken/zi` 最小接缝契约（后续独立 PR）

本 RFC 合入 `dnsoa/zig-render` 后，`millken/zi` 只需在 `PaintTarget.VTable` 新增 1 个可选槽位（与 `zi#1171` 风格一致），零 Spine/游戏概念渗入：

```zig
drawVertices: ?*const fn (
    ctx: *anyopaque,
    vertices: []const zr.MeshVertex,
    indices: ?[]const u16,
    opts: zr.DrawVerticesOptions,
) void = null,
```

并在 `src/zi.zig` 重新导出 `MeshVertex` 与 `DrawVerticesOptions`。上层 `podto/zi-spine` 与 3D 翻牌/搓牌组件直接通过该接缝提交网格。

---

## 6. 分阶段实施计划

本功能体量清晰、接缝聚焦，建议按 1 个代码 PR 内的 4 个有序检查点推进：

1. **Step 1 — IR 与公共门面（`src/core/ir.zig`, `src/lib.zig`, `src/backends/impeller/engine.zig`）**
   - 定义 `MeshVertex`、`DrawVerticesOptions`、`RecordedDrawVertices`。
   - 扩展 `DisplayListAux`、`RecordedOp`、`Recorder.drawVertices`（含完整校验、纹理 `retain`/`release`、局部 `dv.bounds` 预计算）。
   - `impeller/engine.zig` 在 `displayListTryBuildStatic` 与 `buildImpellerDisplayList` 中显式补齐 `.draw_vertices` 分支。
   - 补齐 `src/core/ir.zig` 单元测试与 OOM 零泄漏测试。
2. **Step 2 — 编译器与参考软光栅（`src/backends/native/native_2d.zig`, `src/backends/native/sw.zig`）**
   - 实现 `emitDrawVertices`（纹理路径 + 无纹理路径 + CPU 侧 `ColorFilter` 辅助函数）。
   - 实现 `sw.zig` `.tex_rgba` 路径的 `FLAG_PMA_TEXTURE`、`FLAG_VERTEX_COLOR`、`FLAG_DARK_TINT`。
   - 先用 `zig build verify` + `sw` 单元测试锁定参考像素输出。
3. **Step 3 — 4 端 GPU 着色器同步（`shaders/vk_2d.frag`, `native/metal_native.m`, `src/backends/native/gles.zig`, `src/backends/native/d3d11.zig`）**
   - 同步 4 端 `kind == 7` `base_mode == 0` 片元逻辑，并执行 `shaders/compile_spirv.sh` 重新编译 SPIR-V。
4. **Step 4 — 5 端像素一致性与合批测试（`src/tests/native_gpu_test.zig`）**
   - 覆盖全部黄金像素场景与合批断言，跑通全部 CI 门禁。

---

## 7. 测试与验收门禁

### 7.1 必测用例矩阵

1. **IR 与内存安全（`src/core/ir.zig`）**：
   - 索引与非索引网格录制与局部 `dv.bounds` 验证；
   - `vertices.len < 3` no-op、`vertices.len % 3 != 0`（无索引）、`indices.len % 3 != 0`、越界 `idx >= vertices.len`、`vertices.len > 65535` 均返回 `error.InvalidVertices`；
   - 含 `NaN`/`Inf` 顶点不崩溃、不污染 `dv.bounds`；
   - OOM 注入循环下 `Texture` 引用计数与 `DisplayListAux` 零泄漏。
2. **5 端黄金像素一致性（`src/tests/native_gpu_test.zig`，阈值 `<= ±4/255`）**：
   - **Case A（无纹理顶点色）**：红/绿/蓝三顶点渐变三角形 + 叠加 `ColorFilter.grayscale()`；
   - **Case B（纹理 + 顶点 Alpha 渐变）**：同时覆盖 `premultiplied_alpha = false` 与 `premultiplied_alpha = true`，验证半透明过渡区无黑边；
   - **Case C（Spine Two-Color Tint + 置灰）**：带 `light`（顶点色）与 `dark_color` 的纹理网格，验证纯黑像素染暗色、纯白像素染亮色、透明像素保持零值，并叠加 `ColorFilter.grayscale()`；
   - **Case D（合批断言）**：同一张图集连续 3 次 `drawVertices`（分别携带不同 `dark_color`），断言编译产物 `cmds.len == 1`；
   - **Case E（3D 透视翻牌细分网格）**：`4×4` 细分投影四边形配合 `clipRRect` 剪裁，验证 5 端像素对齐。

### 7.2 CI 验收命令

```bash
zig fmt --check src build.zig
zig build verify
zig build verify -Dbackend=native
zig build check -Dbackend=native -Dwith-angle=false
```

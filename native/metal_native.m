// Zero-Impeller Native Metal 2D Vector/SDF/Atlas/Blur Renderer & CoreText Typography Bridge.
// Shared across macOS and iOS; compiled with -fobjc-arc under -Dbackend=native.

#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <TargetConditionals.h>
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#import "metal_present.h"

// ---- ABI-Locked GPU Structs (Must Match src/native_2d.zig) ------------------

typedef struct ZrGpuVertex {
  float pos[2];
  float uv[2];
  float color[4];
  uint32_t prim_idx;
  uint32_t _pad[3];
} ZrGpuVertex;

typedef struct ZrGpuClip {
  float rect[4];
  float radii[4];
  float inv_mat[4];
  float inv_trans[2];
  float px_scale;
  int32_t parent_idx;
} ZrGpuClip;

typedef struct ZrGpuPrim {
  int32_t kind;
  int32_t clip_idx;
  float px_scale;
  int32_t flags;
  float rect[4];
  float radii[4];
  float color0[4];
  float p0[4];
  float p1[4];
  float aux_rect[4];
  float aux_radii[4];
} ZrGpuPrim;

enum {
  ZR_CMD_DRAW_BATCH = 0,
  ZR_CMD_PUSH_LAYER = 1,
  ZR_CMD_POP_LAYER = 2,
  ZR_CMD_BACKDROP_BLUR = 3,
};

enum {
  ZR_TEX_NONE = 0,
  ZR_TEX_GLYPH_ATLAS = 1,
  ZR_TEX_GRAD_ATLAS = 2,
  ZR_TEX_EXTERNAL_GPU = 3,
  ZR_TEX_TRANSIENT = 4,
  ZR_TEX_GLYPH_COLOR_ATLAS = 5,
};

enum {
  ZR_BLEND_SRC_OVER = 0,
  ZR_BLEND_DST_OUT = 1,
  ZR_BLEND_CLEAR = 2,
  ZR_BLEND_SOURCE = 3,
  ZR_BLEND_PLUS = 4,
  ZR_BLEND_MULTIPLY = 5,
  ZR_BLEND_MASK_OVER = 6,
  ZR_BLEND_SCREEN = 7,
  ZR_BLEND_DST_OVER = 8,
  ZR_BLEND_SRC_ATOP = 9,
  ZR_BLEND_XOR = 10,
  ZR_BLEND_DST_IN = 11,
  ZR_BLEND_SRC_IN = 12,
  ZR_BLEND_OVERLAY = 13,
  ZR_BLEND_DARKEN = 14,
  ZR_BLEND_LIGHTEN = 15,
  ZR_BLEND_DIFFERENCE = 16,
  ZR_BLEND_DST_IN_MASK = 17,
  ZR_BLEND_SRC_IN_P1 = 18,
  ZR_BLEND_SRC_IN_P2 = 19,
  ZR_BLEND_SRC_IN_MASK = 20,
};

typedef struct ZrGpuCmdC {
  int32_t kind;
  int32_t blend;
  int32_t tex_kind;
  int32_t sampling_nearest;
  uint32_t first_vertex;
  uint32_t vertex_count;
  int32_t transient_idx;
  int32_t clip_idx;
  void* gpu_tex;
  int32_t scissor[4];
  int32_t rect_px[4];
  float params[4];
  uint32_t aux_prim_first_vert;
  uint32_t aux_prim_vert_count;
} ZrGpuCmdC;

typedef struct ZrTransientTexDesc {
  const uint8_t* rgba_ptr;
  uint32_t width;
  uint32_t height;
  uint32_t stride;
  uint32_t format; // 0 = RGBA8_UNORM, 1 = RGBA16F
} ZrTransientTexDesc;

_Static_assert(sizeof(ZrGpuVertex) == 48, "ZrGpuVertex must be 48 bytes");
_Static_assert(sizeof(ZrGpuClip) == 64, "ZrGpuClip must be 64 bytes");
_Static_assert(sizeof(ZrGpuPrim) == 128, "ZrGpuPrim must be 128 bytes");

typedef struct Zr2DUniforms {
  float target_origin[2];
  float target_size[2];
  float tex_uv_scale[2];
  float _pad[2];
  float tex_uv_offset[2];
  float tex_uv_min[2];
  float tex_uv_max[2];
  float _pad2[2];
} Zr2DUniforms;

#define ZR_BLUR_MAX_TAPS 25
#define ZR_RING_SLOTS 3

typedef struct ZrBlurUniforms {
  float dst_size[2];
  float inv_src_size[2];
  float src_offset[2];
  float src_min[2];
  float src_max[2];
  float dir[2];
  float center_weight;
  int32_t tap_count;
  float _pad[2];
  float taps[ZR_BLUR_MAX_TAPS][2];
} ZrBlurUniforms;

static void zrFillBlurKernel(ZrBlurUniforms* bu, float sigma, int radius) {
  int r = (radius <= 0 || sigma <= 0.1f) ? 0 : (radius > 48 ? 48 : radius);
  if (r == 0) {
    bu->center_weight = 1.0f;
    bu->tap_count = 0;
    return;
  }
  float w[49];
  float inv_2s2 = 0.5f / (sigma * sigma);
  w[0] = 1.0f;
  float w_sum = 1.0f;
  for (int i = 1; i <= r; ++i) {
    float fi = (float)i;
    w[i] = expf(-fi * fi * inv_2s2);
    w_sum += 2.0f * w[i];
  }
  float inv_sum = 1.0f / w_sum;
  bu->center_weight = w[0] * inv_sum;
  int k = 0;
  for (int i = 1; i <= r && k < ZR_BLUR_MAX_TAPS; i += 2) {
    if (i + 1 <= r) {
      float wp = w[i] + w[i + 1];
      float off = (wp > 1e-8f) ? (((float)i * w[i] + (float)(i + 1) * w[i + 1]) / wp) : (float)i;
      bu->taps[k][0] = off;
      bu->taps[k][1] = wp * inv_sum;
    } else {
      bu->taps[k][0] = (float)i;
      bu->taps[k][1] = w[i] * inv_sum;
    }
    ++k;
  }
  bu->tap_count = k;
}

// ---- Inline MSL 2D Vector/SDF/Atlas & Separable Gaussian Blur Shaders -------

static NSString* const kZrNative2DMslSource = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct ZrGpuVertex {\n"
    "  float2 pos;\n"
    "  float2 uv;\n"
    "  float4 color;\n"
    "  uint prim_idx;\n"
    "  uint _pad0; uint _pad1; uint _pad2;\n"
    "};\n"
    "\n"
    "struct ZrGpuClip {\n"
    "  float4 rect;\n"
    "  float4 radii;\n"
    "  float4 inv_mat;\n"
    "  float2 inv_trans;\n"
    "  float px_scale;\n"
    "  int parent_idx;\n"
    "};\n"
    "\n"
    "struct ZrGpuPrim {\n"
    "  int kind;\n"
    "  int clip_idx;\n"
    "  float px_scale;\n"
    "  int flags;\n"
    "  float4 rect;\n"
    "  float4 radii;\n"
    "  float4 color0;\n"
    "  float4 p0;\n"
    "  float4 p1;\n"
    "  float4 aux_rect;\n"
    "  float4 aux_radii;\n"
    "};\n"
    "\n"
    "struct Zr2DUniforms {\n"
    "  float2 target_origin;\n"
    "  float2 target_size;\n"
    "  float2 tex_uv_scale;\n"
    "  float2 _pad;\n"
    "  float2 tex_uv_offset;\n"
    "  float2 tex_uv_min;\n"
    "  float2 tex_uv_max;\n"
    "  float2 _pad2;\n"
    "};\n"
    "\n"
    "struct VS2DOut {\n"
    "  float4 pos [[position]];\n"
    "  float2 uv;\n"
    "  float4 color;\n"
    "  uint prim_idx [[flat]];\n"
    "};\n"
    "\n"
    "static float zrRRectSdf(float2 p, float4 rect, float4 radii) {\n"
    "  float2 half_sz = max(rect.zw * 0.5, float2(0.0));\n"
    "  float2 center = rect.xy + half_sz;\n"
    "  float2 q = p - center;\n"
    "  float r = (q.y < 0.0)\n"
    "              ? ((q.x < 0.0) ? radii.x : radii.y)\n"
    "              : ((q.x >= 0.0) ? radii.z : radii.w);\n"
    "  r = clamp(r, 0.0, min(half_sz.x, half_sz.y));\n"
    "  float2 d = abs(q) - half_sz + r;\n"
    "  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;\n"
    "}\n"
    "\n"
    "static float zrErf(float x) {\n"
    "  float s = sign(x);\n"
    "  float a = abs(x);\n"
    "  float t = 1.0 + (0.278393 + (0.230389 + (0.000972 + 0.078108 * a) * a) * a) * a;\n"
    "  float t2 = t * t;\n"
    "  return s * (1.0 - 1.0 / (t2 * t2));\n"
    "}\n"
    "\n"
    "static float zrBoxShadowCov(float2 lp, ZrGpuPrim prim) {\n"
    "  float sigma = prim.p0.x;\n"
    "  float sc = max(prim.px_scale, 1e-4);\n"
    "  float raw = 0.0;\n"
    "  if (sigma <= 0.1) {\n"
    "    raw = clamp(0.5 - zrRRectSdf(lp, prim.rect, prim.radii) / sc, 0.0, 1.0);\n"
    "  } else {\n"
    "    float2 half_sz = max(prim.rect.zw * 0.5, float2(0.0));\n"
    "    float2 q = lp - (prim.rect.xy + half_sz);\n"
    "    float y_lo = max(-half_sz.y, q.y - 3.0 * sigma);\n"
    "    float y_hi = min(half_sz.y, q.y + 3.0 * sigma);\n"
    "    if (y_hi > y_lo) {\n"
    "      float inv_s2 = 1.0 / (1.41421356 * sigma);\n"
    "      float min_h = min(half_sz.x, half_sz.y);\n"
    "      float step_y = (y_hi - y_lo) / 7.0;\n"
    "      float acc = 0.0;\n"
    "      for (int k = 0; k < 7; ++k) {\n"
    "        float yy = y_lo + (float(k) + 0.5) * step_y;\n"
    "        float ay = abs(yy);\n"
    "        float rL = clamp((yy < 0.0) ? prim.radii.x : prim.radii.w, 0.0, min_h);\n"
    "        float xL = -half_sz.x;\n"
    "        if (ay > half_sz.y - rL) {\n"
    "          float dy = ay - (half_sz.y - rL);\n"
    "          xL = -(half_sz.x - rL + sqrt(max(0.0, rL * rL - dy * dy)));\n"
    "        }\n"
    "        float rR = clamp((yy < 0.0) ? prim.radii.y : prim.radii.z, 0.0, min_h);\n"
    "        float xR = half_sz.x;\n"
    "        if (ay > half_sz.y - rR) {\n"
    "          float dy = ay - (half_sz.y - rR);\n"
    "          xR = (half_sz.x - rR + sqrt(max(0.0, rR * rR - dy * dy)));\n"
    "        }\n"
    "        float ix = 0.5 * (zrErf((xR - q.x) * inv_s2) - zrErf((xL - q.x) * inv_s2));\n"
    "        float zn = (yy - q.y) / sigma;\n"
    "        acc += ix * exp(-0.5 * zn * zn);\n"
    "      }\n"
    "      raw = clamp(acc * step_y / (2.50662827 * sigma), 0.0, 1.0);\n"
    "    }\n"
    "  }\n"
    "  if (prim.flags == 0) {\n"
    "    float cut = clamp(0.5 + zrRRectSdf(lp, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);\n"
    "    return raw * cut;\n"
    "  } else if (prim.flags == 2) {\n"
    "    float inner_cov = clamp(0.5 - zrRRectSdf(lp, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);\n"
    "    return max(0.0, raw - inner_cov);\n"
    "  } else {\n"
    "    float mask = clamp(0.5 - zrRRectSdf(lp, prim.aux_rect, prim.aux_radii) / sc, 0.0, 1.0);\n"
    "    return (1.0 - raw) * mask;\n"
    "  }\n"
    "}\n"
    "\n"
    "static float zrEvalClips(float2 root_px, int clip_idx, const device ZrGpuClip* clips) {\n"
    "  float cov = 1.0;\n"
    "  int ci = clip_idx;\n"
    "  for (int i = 0; i < 32 && ci >= 0; ++i) {\n"
    "    ZrGpuClip c = clips[ci];\n"
    "    float2 lp = float2(\n"
    "      c.inv_mat.x * root_px.x + c.inv_mat.z * root_px.y + c.inv_trans.x,\n"
    "      c.inv_mat.y * root_px.x + c.inv_mat.w * root_px.y + c.inv_trans.y\n"
    "    );\n"
    "    float d = zrRRectSdf(lp, c.rect, c.radii);\n"
    "    cov *= clamp(0.5 - d / max(c.px_scale, 1e-4), 0.0, 1.0);\n"
    "    if (cov <= 0.0) return 0.0;\n"
    "    ci = c.parent_idx;\n"
    "  }\n"
    "  return cov;\n"
    "}\n"
    "\n"
    "static float zrSrgbToLinear1(float c) {\n"
    "  float s = (c < 0.0) ? -1.0 : 1.0;\n"
    "  float a = abs(c);\n"
    "  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);\n"
    "  return s * lin;\n"
    "}\n"
    "\n"
    "static float3 zrDecodeSrgbToBacking(float3 srgb, int linear_mode) {\n"
    "  if (linear_mode <= 0) return srgb;\n"
    "  float3 lin = float3(zrSrgbToLinear1(srgb.r), zrSrgbToLinear1(srgb.g), zrSrgbToLinear1(srgb.b));\n"
    "  if (linear_mode == 2) {\n"
    "    return float3(\n"
    "      0.8224621 * lin.r + 0.1775380 * lin.g,\n"
    "      0.0331941 * lin.r + 0.9668058 * lin.g,\n"
    "      0.0170827 * lin.r + 0.0723974 * lin.g + 0.9105199 * lin.b\n"
    "    );\n"
    "  }\n"
    "  if (linear_mode == 3) {\n"
    "    return float3(\n"
    "      0.6274039 * lin.r + 0.3292830 * lin.g + 0.0433131 * lin.b,\n"
    "      0.0690973 * lin.r + 0.9195404 * lin.g + 0.0113623 * lin.b,\n"
    "      0.0163914 * lin.r + 0.0880133 * lin.g + 0.8955953 * lin.b\n"
    "    );\n"
    "  }\n"
    "  return lin;\n"
    "}\n"
    "\n"
    "static float zrOverlayCh(float sc, float sa, float dc, float da) {\n"
    "  float b = (2.0 * dc <= da) ? (2.0 * sc * dc) : (sa * da - 2.0 * (da - dc) * (sa - sc));\n"
    "  return sc * (1.0 - da) + dc * (1.0 - sa) + b;\n"
    "}\n"
    "\n"
    "static float4 zrEvalBlendMode(float4 fg, float4 bg, int bmode, float min_rgb, float max_rgb) {\n"
    "  float sa = fg.a;\n"
    "  float da = bg.a;\n"
    "  float inv_sa = 1.0 - sa;\n"
    "  float inv_da = 1.0 - da;\n"
    "  float ua = clamp(sa + da * inv_sa, 0.0, 1.0);\n"
    "  if (bmode == 0) return float4(0.0);\n"
    "  if (bmode == 1) return fg;\n"
    "  if (bmode == 2) return float4(clamp(fg.rgb + bg.rgb * inv_sa, float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 3) return bg * inv_sa;\n"
    "  if (bmode == 4) return float4(clamp(fg.rgb + bg.rgb, float3(min_rgb), float3(max_rgb)), min(1.0, sa + da));\n"
    "  if (bmode == 5) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + fg.rgb * bg.rgb, float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 6) return float4(clamp(fg.rgb + bg.rgb - fg.rgb * bg.rgb, float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 7) {\n"
    "    float3 rgb = float3(zrOverlayCh(fg.r, sa, bg.r, da), zrOverlayCh(fg.g, sa, bg.g, da), zrOverlayCh(fg.b, sa, bg.b, da));\n"
    "    return float4(clamp(rgb, float3(min_rgb), float3(max_rgb)), ua);\n"
    "  }\n"
    "  if (bmode == 8) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + min(fg.rgb * da, bg.rgb * sa), float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 9) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + max(fg.rgb * da, bg.rgb * sa), float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 10) return float4(clamp(fg.rgb * da, float3(min_rgb), float3(max_rgb)), clamp(sa * da, 0.0, 1.0));\n"
    "  if (bmode == 11) return float4(clamp(fg.rgb * da + bg.rgb * inv_sa, float3(min_rgb), float3(max_rgb)), da);\n"
    "  if (bmode == 12) return float4(clamp(fg.rgb * inv_da + bg.rgb, float3(min_rgb), float3(max_rgb)), ua);\n"
    "  if (bmode == 13) return float4(clamp(bg.rgb * sa, float3(min_rgb), float3(max_rgb)), clamp(da * sa, 0.0, 1.0));\n"
    "  if (bmode == 14) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa, float3(min_rgb), float3(max_rgb)), clamp(sa * inv_da + da * inv_sa, 0.0, 1.0));\n"
    "  if (bmode == 15) return float4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + abs(fg.rgb * da - bg.rgb * sa), float3(min_rgb), float3(max_rgb)), ua);\n"
    "  return bg;\n"
    "}\n"
    "\n"
    "static float4 zrApplyColorFilter(\n"
    "    float4 pm, int flags, float4 r0, float4 r1, float4 r2, float4 r3, float4 aux, int linear_mode) {\n"
    "  int cf_kind = (flags >> 2) & 3;\n"
    "  if (cf_kind == 0) return pm;\n"
    "  float min_rgb = (linear_mode > 0) ? -65504.0 : 0.0;\n"
    "  float max_rgb = (linear_mode > 0) ? 65504.0 : 1.0;\n"
    "  if (cf_kind == 1) {\n"
    "    float a = clamp(pm.a, 0.0, 1.0);\n"
    "    float3 u = (a > 1e-5) ? clamp(pm.rgb / a, float3(min_rgb), float3(max_rgb)) : float3(0.0);\n"
    "    float4 rgba = float4(u, a);\n"
    "    float3 out_rgb = clamp(float3(\n"
    "      dot(r0, rgba) + aux.x,\n"
    "      dot(r1, rgba) + aux.y,\n"
    "      dot(r2, rgba) + aux.z\n"
    "    ), float3(min_rgb), float3(max_rgb));\n"
    "    float out_a = clamp(dot(r3, rgba) + aux.w, 0.0, 1.0);\n"
    "    return float4(out_rgb * out_a, out_a);\n"
    "  }\n"
    "  float4 fg = float4(clamp(aux.rgb, float3(min_rgb), float3(max_rgb)), clamp(aux.a, 0.0, 1.0));\n"
    "  float4 bg = float4(clamp(pm.rgb, float3(min_rgb), float3(max_rgb)), clamp(pm.a, 0.0, 1.0));\n"
    "  int bmode = (flags >> 8) & 15;\n"
    "  return zrEvalBlendMode(fg, bg, bmode, min_rgb, max_rgb);\n"
    "}\n"
    "\n"
    "vertex VS2DOut zr2dVS(\n"
    "    uint vid [[vertex_id]],\n"
    "    constant Zr2DUniforms& u [[buffer(0)]],\n"
    "    const device ZrGpuVertex* verts [[buffer(1)]]) {\n"
    "  ZrGpuVertex v = verts[vid];\n"
    "  float2 local_px = v.pos - u.target_origin;\n"
    "  float2 ndc = float2(\n"
    "    (local_px.x / u.target_size.x) * 2.0 - 1.0,\n"
    "    1.0 - (local_px.y / u.target_size.y) * 2.0\n"
    "  );\n"
    "  VS2DOut out;\n"
    "  out.pos = float4(ndc, 0.0, 1.0);\n"
    "  out.uv = v.uv;\n"
    "  out.color = v.color;\n"
    "  out.prim_idx = v.prim_idx;\n"
    "  return out;\n"
    "}\n"
    "\n"
    "fragment float4 zr2dFS(\n"
    "    VS2DOut in [[stage_in]],\n"
    "    constant Zr2DUniforms& u [[buffer(0)]],\n"
    "    const device ZrGpuPrim* prims [[buffer(1)]],\n"
    "    const device ZrGpuClip* clips [[buffer(2)]],\n"
    "    texture2d<float> tex0 [[texture(0)]],\n"
    "    sampler samp [[sampler(0)]]) {\n"
    "  const device ZrGpuPrim& prim = prims[in.prim_idx];\n"
    "  int linear_mode = int(u._pad.y + 0.5);\n"
    "  float2 root_px = in.pos.xy + u.target_origin;\n"
    "  float clip_cov = zrEvalClips(root_px, prim.clip_idx, clips);\n"
    "  if (clip_cov <= 0.0) return float4(0.0);\n"
    "\n"
    "  float sc = max(prim.px_scale, 1e-4);\n"
    "  float4 out_col = float4(0.0);\n"
    "  float geom_cov = 0.0;\n"
    "\n"
    "  if (prim.kind == 0) {\n"
    "    if (prim.flags == 1) {\n"
    "      geom_cov = clamp(in.color.a, 0.0, 1.0);\n"
    "      out_col = prim.color0 * geom_cov;\n"
    "    } else {\n"
    "      geom_cov = 1.0;\n"
    "      out_col = in.color;\n"
    "    }\n"
    "  } else if (prim.kind == 1) {\n"
    "    float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "    float cov = clamp(0.5 - d / sc, 0.0, 1.0);\n"
    "    geom_cov = cov;\n"
    "    out_col = prim.color0 * cov;\n"
    "  } else if (prim.kind == 2) {\n"
    "    float hw = max(prim.p0.x * 0.5, 0.0);\n"
    "    float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "    float cov = clamp(0.5 - (abs(d) - hw) / sc, 0.0, 1.0);\n"
    "    geom_cov = cov;\n"
    "    out_col = prim.color0 * cov;\n"
    "  } else if (prim.kind == 3) {\n"
    "    float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "    float cov = clamp(0.5 - d / sc, 0.0, 1.0);\n"
    "    geom_cov = cov;\n"
    "    if (cov > 0.0) {\n"
    "      float2 ab = prim.p0.zw - prim.p0.xy;\n"
    "      float denom = max(dot(ab, ab), 1e-6);\n"
    "      float t = clamp(dot(in.uv - prim.p0.xy, ab) / denom, 0.0, 1.0);\n"
    "      float u_coord = (t * 255.0 + 0.5) / 256.0;\n"
    "      out_col = tex0.sample(samp, float2(u_coord, prim.p1.y)) * (prim.p1.x * cov);\n"
    "    }\n"
    "  } else if (prim.kind == 4) {\n"
    "    float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "    float cov = clamp(0.5 - d / sc, 0.0, 1.0);\n"
    "    if (cov > 0.0) {\n"
    "      float t = 0.0;\n"
    "      bool valid = false;\n"
    "      if (prim.aux_rect.w < 0.5) {\n"
    "        float rx = max(prim.p0.z, 1e-6);\n"
    "        float ry = max((prim.p0.w > 0.0) ? prim.p0.w : prim.p0.z, 1e-6);\n"
    "        t = clamp(length((in.uv - prim.p0.xy) / float2(rx, ry)), 0.0, 1.0);\n"
    "        valid = true;\n"
    "      } else {\n"
    "        float2 cd = prim.p0.xy - prim.aux_rect.xy;\n"
    "        float r0 = prim.aux_rect.z;\n"
    "        float dr = prim.p0.z - r0;\n"
    "        float2 pd = in.uv - prim.aux_rect.xy;\n"
    "        float a = dot(cd, cd) - dr * dr;\n"
    "        float b = dot(pd, cd) + r0 * dr;\n"
    "        float c = dot(pd, pd) - r0 * r0;\n"
    "        if (abs(a) < 1e-6) {\n"
    "          if (abs(b) > 1e-6) {\n"
    "            float tc = c / (2.0 * b);\n"
    "            if (r0 + tc * dr >= 0.0) { t = clamp(tc, 0.0, 1.0); valid = true; }\n"
    "          }\n"
    "        } else {\n"
    "          float disc = b * b - a * c;\n"
    "          if (disc >= 0.0) {\n"
    "            float s = sqrt(disc);\n"
    "            float t1 = (b + s) / a;\n"
    "            float t2 = (b - s) / a;\n"
    "            float tmax = max(t1, t2);\n"
    "            float tmin = min(t1, t2);\n"
    "            if (r0 + tmax * dr >= 0.0) { t = clamp(tmax, 0.0, 1.0); valid = true; }\n"
    "            else if (r0 + tmin * dr >= 0.0) { t = clamp(tmin, 0.0, 1.0); valid = true; }\n"
    "          }\n"
    "        }\n"
    "      }\n"
    "      if (valid) {\n"
    "        geom_cov = cov;\n"
    "        float u_coord = (t * 255.0 + 0.5) / 256.0;\n"
    "        out_col = tex0.sample(samp, float2(u_coord, prim.p1.y)) * (prim.p1.x * cov);\n"
    "      }\n"
    "    }\n"
    "  } else if (prim.kind == 5) {\n"
    "    float cov = zrBoxShadowCov(in.uv, prim);\n"
    "    geom_cov = cov;\n"
    "    out_col = prim.color0 * cov;\n"
    "  } else if (prim.kind == 6) {\n"
    "    float2 pa = in.uv - prim.p0.xy;\n"
    "    float2 ba = prim.p0.zw - prim.p0.xy;\n"
    "    float denom = dot(ba, ba);\n"
    "    float h = (denom > 1e-6) ? clamp(dot(pa, ba) / denom, 0.0, 1.0) : 0.0;\n"
    "    float dist = length(pa - ba * h) - prim.p1.x;\n"
    "    float cov = clamp(0.5 - dist / sc, 0.0, 1.0);\n"
    "    geom_cov = cov;\n"
    "    out_col = prim.color0 * cov;\n"
    "  } else if (prim.kind == 7) {\n"
    "    int base_mode = prim.flags & 3;\n"
    "    if (base_mode == 2) {\n"
    "      float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "      float cov = clamp(0.5 - d / sc, 0.0, 1.0);\n"
    "      geom_cov = cov;\n"
    "      if (cov > 0.0) {\n"
    "        float2 half_texel = prim.p0.zw * 0.5;\n"
    "        float2 norm_uv = clamp((root_px - prim.p0.xy) * prim.p0.zw, half_texel, 1.0 - half_texel);\n"
    "        float2 tuv = norm_uv * u.tex_uv_scale + u.tex_uv_offset;\n"
    "        if (u.tex_uv_max.x > 0.0 && u.tex_uv_max.y > 0.0) {\n"
    "          tuv = clamp(tuv, u.tex_uv_min, u.tex_uv_max);\n"
    "        }\n"
    "        out_col = tex0.sample(samp, tuv) * (prim.color0.a * cov);\n"
    "      }\n"
    "    } else if (base_mode == 1) {\n"
    "      geom_cov = 1.0;\n"
    "      float2 tuv = in.uv * u.tex_uv_scale + u.tex_uv_offset;\n"
    "      if (u.tex_uv_max.x > 0.0 && u.tex_uv_max.y > 0.0) {\n"
    "        tuv = clamp(tuv, u.tex_uv_min, u.tex_uv_max);\n"
    "      }\n"
    "      float4 c = tex0.sample(samp, tuv);\n"
    "      if ((prim.flags & 128) != 0 && linear_mode > 0) {\n"
    "        float a = clamp(c.a, 0.0, 1.0);\n"
    "        float3 uu = (a > 1e-5) ? zrDecodeSrgbToBacking(clamp(c.rgb / a, float3(0.0), float3(1.0)), linear_mode) : float3(0.0);\n"
    "        c = float4(uu * a, a);\n"
    "      }\n"
    "      c = zrApplyColorFilter(c, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);\n"
    "      out_col = c * prim.color0.a;\n"
    "    } else {\n"
    "      geom_cov = 1.0;\n"
    "      float2 tuv = in.uv * u.tex_uv_scale + u.tex_uv_offset;\n"
    "      if (u.tex_uv_max.x > 0.0 && u.tex_uv_max.y > 0.0) {\n"
    "        tuv = clamp(tuv, u.tex_uv_min, u.tex_uv_max);\n"
    "      }\n"
    "      float4 raw = tex0.sample(samp, tuv);\n"
    "      float4 c;\n"
    "      if ((prim.flags & 64) != 0) {\n"
    "        c = raw;\n"
    "        if ((prim.flags & 128) != 0 && linear_mode > 0) {\n"
    "          float a = clamp(c.a, 0.0, 1.0);\n"
    "          float3 uu = (a > 1e-5) ? max(float3(0.0), zrDecodeSrgbToBacking(clamp(c.rgb / a, float3(0.0), float3(1.0)), linear_mode)) : float3(0.0);\n"
    "          c = float4(uu * a, a);\n"
    "        }\n"
    "      } else {\n"
    "        float3 rgb = ((prim.flags & 128) != 0) ? max(float3(0.0), zrDecodeSrgbToBacking(raw.rgb, linear_mode)) : raw.rgb;\n"
    "        c = float4(rgb * raw.a, raw.a);\n"
    "      }\n"
    "      if ((prim.flags & 16) != 0) {\n"
    "        if ((prim.flags & 32) != 0) {\n"
    "          c = float4(c.rgb * in.color.rgb + max(c.a - c.rgb, float3(0.0)) * prim.color0.rgb * in.color.a, c.a * in.color.a);\n"
    "        } else {\n"
    "          c = c * in.color;\n"
    "        }\n"
    "      }\n"
    "      c = zrApplyColorFilter(c, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);\n"
    "      out_col = c * prim.color0.a;\n"
    "    }\n"
    "  } else if (prim.kind == 8) {\n"
    "    float4 s = tex0.sample(samp, in.uv);\n"
    "    if ((prim.flags & 1) != 0) {\n"
    "      geom_cov = s.a;\n"
    "      float4 s_col = s;\n"
    "      if ((prim.flags & 128) != 0 && linear_mode > 0) {\n"
    "        float a = clamp(s.a, 0.0, 1.0);\n"
    "        float3 uu = (a > 1e-5) ? zrDecodeSrgbToBacking(clamp(s.rgb / a, float3(0.0), float3(1.0)), linear_mode) : float3(0.0);\n"
    "        s_col = float4(uu * a, a);\n"
    "      }\n"
    "      float4 c = zrApplyColorFilter(s_col, prim.flags, prim.rect, prim.radii, prim.p0, prim.p1, prim.aux_rect, linear_mode);\n"
    "      out_col = c * in.color.a;\n"
    "    } else {\n"
    "      float alpha = ((prim.flags & 2) != 0) ? s.a : s.r;\n"
    "      geom_cov = alpha;\n"
    "      out_col = in.color * alpha;\n"
    "    }\n"
    "  } else if (prim.kind == 9) {\n"
    "    float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "    float cov = clamp(0.5 - d / sc, 0.0, 1.0);\n"
    "    geom_cov = cov;\n"
    "    if (cov > 0.0) {\n"
    "      float2 rel = in.uv - prim.p0.xy;\n"
    "      float turn = (abs(rel.x) + abs(rel.y) > 1e-6) ? (atan2(rel.y, rel.x) * 0.159154943) : 0.0;\n"
    "      if (turn < 0.0) turn += 1.0;\n"
    "      float t = clamp((turn - prim.p0.z) * prim.p0.w, 0.0, 1.0);\n"
    "      float u_coord = (t * 255.0 + 0.5) / 256.0;\n"
    "      out_col = tex0.sample(samp, float2(u_coord, prim.p1.y)) * (prim.p1.x * cov);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  int mask_mode = int(u._pad.x + 0.5);\n"
    "  if (mask_mode == 1) return float4(0.0, 0.0, 0.0, geom_cov * clip_cov);\n"
    "  if (mask_mode == 2) return float4(0.0, 0.0, 0.0, max(0.0, (geom_cov - out_col.a) * clip_cov));\n"
    "  if (mask_mode == 3) return float4(out_col.rgb * clip_cov, max(0.0, (geom_cov - out_col.a) * clip_cov));\n"
    "  return out_col * clip_cov;\n"
    "}\n"
    "\n"
    "struct ZrBlendUniforms {\n"
    "  float4 dst_rect;\n"
    "  float2 inv_parent_size;\n"
    "  float2 inv_src_size;\n"
    "  float2 inv_dst_size;\n"
    "  int mode;\n"
    "  int linear_mode;\n"
    "};\n"
    "\n"
    "struct VSBlendOut {\n"
    "  float4 pos [[position]];\n"
    "  float2 local_px;\n"
    "};\n"
    "\n"
    "vertex VSBlendOut zrBlendVS(uint vid [[vertex_id]], constant ZrBlendUniforms& b [[buffer(0)]]) {\n"
    "  const float2 corners[6] = {\n"
    "    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),\n"
    "    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)\n"
    "  };\n"
    "  float2 c = corners[vid];\n"
    "  float2 local_px = c * b.dst_rect.zw;\n"
    "  float2 parent_px = b.dst_rect.xy + local_px;\n"
    "  VSBlendOut out;\n"
    "  out.pos = float4(\n"
    "    (parent_px.x * b.inv_parent_size.x) * 2.0 - 1.0,\n"
    "    1.0 - (parent_px.y * b.inv_parent_size.y) * 2.0,\n"
    "    0.0, 1.0\n"
    "  );\n"
    "  out.local_px = local_px;\n"
    "  return out;\n"
    "}\n"
    "\n"
    "fragment float4 zrBlendFS(\n"
    "    VSBlendOut in [[stage_in]],\n"
    "    constant ZrBlendUniforms& b [[buffer(0)]],\n"
    "    texture2d<float> srcTex [[texture(0)]],\n"
    "    texture2d<float> dstTex [[texture(1)]],\n"
    "    sampler samp [[sampler(0)]]) {\n"
    "  float4 src = srcTex.sample(samp, in.local_px * b.inv_src_size);\n"
    "  float4 dst = dstTex.sample(samp, in.local_px * b.inv_dst_size);\n"
    "  float min_rgb = (b.linear_mode > 0) ? -65504.0 : 0.0;\n"
    "  float max_rgb = (b.linear_mode > 0) ? 65504.0 : 1.0;\n"
    "  float4 fg = float4(clamp(src.rgb, float3(min_rgb), float3(max_rgb)), clamp(src.a, 0.0, 1.0));\n"
    "  float4 bg = float4(clamp(dst.rgb, float3(min_rgb), float3(max_rgb)), clamp(dst.a, 0.0, 1.0));\n"
    "  int bmode = 7;\n"
    "  if (b.mode == 1) bmode = 8;\n"
    "  else if (b.mode == 2) bmode = 9;\n"
    "  else if (b.mode == 3) bmode = 15;\n"
    "  return zrEvalBlendMode(fg, bg, bmode, min_rgb, max_rgb);\n"
    "}\n"
    "\n"
    "struct ZrBlurUniforms {\n"
    "  float2 dst_size;\n"
    "  float2 inv_src_size;\n"
    "  float2 src_offset;\n"
    "  float2 src_min;\n"
    "  float2 src_max;\n"
    "  float2 dir;\n"
    "  float center_weight;\n"
    "  int tap_count;\n"
    "  float2 _pad;\n"
    "  float2 taps[25];\n"
    "};\n"
    "\n"
    "struct VSBlurOut {\n"
    "  float4 pos [[position]];\n"
    "  float2 px;\n"
    "};\n"
    "\n"
    "vertex VSBlurOut zrBlurVS(uint vid [[vertex_id]], constant ZrBlurUniforms& b [[buffer(0)]]) {\n"
    "  const float2 corners[6] = {\n"
    "    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),\n"
    "    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)\n"
    "  };\n"
    "  float2 c = corners[vid];\n"
    "  VSBlurOut out;\n"
    "  out.pos = float4(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0);\n"
    "  out.px = c * b.dst_size;\n"
    "  return out;\n"
    "}\n"
    "\n"
    "fragment float4 zr2dFastFS(\n"
    "    VS2DOut in [[stage_in]],\n"
    "    const device ZrGpuPrim* prims [[buffer(1)]]) {\n"
    "  const device ZrGpuPrim& prim = prims[in.prim_idx];\n"
    "  if (prim.kind == 0) return in.color;\n"
    "  float d = zrRRectSdf(in.uv, prim.rect, prim.radii);\n"
    "  float cov = clamp(0.5 - d / max(prim.px_scale, 1e-4), 0.0, 1.0);\n"
    "  return prim.color0 * cov;\n"
    "}\n"
    "\n"
    "fragment float4 zrBlurFS(\n"
    "    VSBlurOut in [[stage_in]],\n"
    "    constant ZrBlurUniforms& b [[buffer(0)]],\n"
    "    texture2d<float> srcTex [[texture(0)]],\n"
    "    sampler samp [[sampler(0)]]) {\n"
    "  float2 src_scale = (b._pad.x > 0.0) ? b._pad : float2(1.0);\n"
    "  float2 base_px = b.src_offset + in.pos.xy * src_scale;\n"
    "  if (b.tap_count <= 0) {\n"
    "    float2 p = clamp(base_px, b.src_min, b.src_max);\n"
    "    return srcTex.sample(samp, p * b.inv_src_size);\n"
    "  }\n"
    "  float4 acc = srcTex.sample(samp, clamp(base_px, b.src_min, b.src_max) * b.inv_src_size) * b.center_weight;\n"
    "  int n = min(b.tap_count, 25);\n"
    "  for (int i = 0; i < n; ++i) {\n"
    "    float2 tap = b.taps[i];\n"
    "    float2 delta = b.dir * tap.x;\n"
    "    float2 p_pos = clamp(base_px + delta, b.src_min, b.src_max);\n"
    "    float2 p_neg = clamp(base_px - delta, b.src_min, b.src_max);\n"
    "    acc += (srcTex.sample(samp, p_pos * b.inv_src_size) +\n"
    "            srcTex.sample(samp, p_neg * b.inv_src_size)) * tap.y;\n"
    "  }\n"
    "  return acc;\n"
    "}\n";

#define ZR_MAX_LAYER_STACK 8

typedef struct ZrBlendUniforms {
  float dst_rect[4];
  float inv_parent_size[2];
  float inv_src_size[2];
  float inv_dst_size[2];
  int32_t mode;
  int32_t linear_mode;
} ZrBlendUniforms;

@interface ZrMetalNative2D : NSObject {
 @public
  id<MTLTexture> _layerPool[ZR_MAX_LAYER_STACK];
  id<MTLBuffer> _vertRing[ZR_RING_SLOTS];
  id<MTLBuffer> _primRing[ZR_RING_SLOTS];
  id<MTLBuffer> _clipRing[ZR_RING_SLOTS];
  dispatch_semaphore_t _slotSem[ZR_RING_SLOTS];
  int _ringIdx;
  BOOL _glyphTexNeedsFullUpload;
  BOOL _glyphColorTexNeedsFullUpload;
  _Atomic int _deviceLost;
  os_unfair_lock _serialLock;
  uint64_t _activeSerials[ZR_RING_SLOTS];
  _Atomic uint64_t _submitSerial;
  _Atomic uint64_t _completedSerial;
}
@property(nonatomic, strong, nullable) id<MTLDevice> device;
@property(nonatomic, strong, nullable) id<MTLCommandQueue> commandQueue;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> srcOverPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> fastSrcOverPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> dstOutPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> plusPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> mulP1Pso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> mulP2Pso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> screenPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> dstOverPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> srcAtopPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> xorPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> srcInP1Pso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> srcInP2Pso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> blurPso;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> blendPso;
@property(nonatomic, strong, nullable) id<MTLSamplerState> linearSampler;
@property(nonatomic, strong, nullable) id<MTLSamplerState> nearestSampler;
@property(nonatomic, strong, nullable) id<MTLTexture> whiteTex;
@property(nonatomic, strong, nullable) id<MTLTexture> glyphTex;
@property(nonatomic, strong, nullable) id<MTLTexture> glyphColorTex;
@property(nonatomic, strong, nullable) id<MTLTexture> gradTex;
@property(nonatomic, strong, nullable) id<MTLTexture> blurPing;
@property(nonatomic, strong, nullable) id<MTLTexture> blurPong;
@property(nonatomic, assign) MTLPixelFormat psoFormat;
@property(nonatomic, assign) int lastStatus;
@end

static const NSUInteger ZR_WARM_VERT_BYTES = 128u * 1024u;
static const NSUInteger ZR_WARM_PRIM_BYTES = 64u * 1024u;
static const NSUInteger ZR_WARM_CLIP_BYTES = 16u * 1024u;
static const int64_t ZR_WARM_RT_MAX_PIXELS = 512LL * 512LL;

static NSUInteger zrRoundBufferSize(NSUInteger byteLen) {
  if (byteLen <= 65536u) {
    NSUInteger pow2 = 4096u;
    while (pow2 < byteLen) pow2 <<= 1;
    return pow2;
  }
  return (byteLen + 65535u) & ~(NSUInteger)65535u;
}

static id<MTLBuffer> zrUploadRingBuffer(id<MTLDevice> dev,
                                        id<MTLBuffer> __strong* slot,
                                        const void* src,
                                        NSUInteger byteLen,
                                        NSUInteger warmCap) {
  if (src == NULL || byteLen == 0) return nil;
  if (byteLen > warmCap) {
    // Transient command-buffer-scoped upload buffer (Impeller HostBuffer style):
    // freed automatically when the command buffer completes, even at 0 FPS idle.
    NSUInteger allocLen = zrRoundBufferSize(byteLen);
    id<MTLBuffer> transient = [dev newBufferWithLength:allocLen options:MTLResourceStorageModeShared];
    if (transient == nil) return nil;
    memcpy(transient.contents, src, byteLen);
    return transient;
  }
  id<MTLBuffer> buf = *slot;
  if (buf == nil || buf.device != dev || buf.length < byteLen || buf.length > warmCap) {
    NSUInteger allocLen = zrRoundBufferSize(byteLen);
    if (allocLen > warmCap) allocLen = warmCap;
    buf = [dev newBufferWithLength:allocLen options:MTLResourceStorageModeShared];
    *slot = buf;
    if (buf == nil) return nil;
  }
  memcpy(buf.contents, src, byteLen);
  return buf;
}

@implementation ZrMetalNative2D

- (instancetype)init {
  self = [super init];
  if (self != nil) {
    _ringIdx = 0;
    _glyphTexNeedsFullUpload = YES;
    _glyphColorTexNeedsFullUpload = YES;
    _serialLock = OS_UNFAIR_LOCK_INIT;
    for (int i = 0; i < ZR_RING_SLOTS; ++i) {
      _slotSem[i] = dispatch_semaphore_create(1);
      _activeSerials[i] = 0;
    }
    atomic_store_explicit(&_submitSerial, 0, memory_order_relaxed);
    atomic_store_explicit(&_completedSerial, 0, memory_order_relaxed);
  }
  return self;
}

- (BOOL)ensurePipelinesForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt {
  if (dev == nil) return NO;
  if (_device == dev && _psoFormat == fmt && _commandQueue != nil &&
      _srcOverPso != nil && _fastSrcOverPso != nil && _dstOutPso != nil &&
      _plusPso != nil && _mulP1Pso != nil && _mulP2Pso != nil &&
      _screenPso != nil && _dstOverPso != nil && _srcAtopPso != nil &&
      _xorPso != nil && _srcInP1Pso != nil && _srcInP2Pso != nil &&
      _blurPso != nil && _blendPso != nil && _linearSampler != nil &&
      _nearestSampler != nil && _whiteTex != nil) {
    return YES;
  }

  if (_device != dev) {
    _commandQueue = nil;
    _glyphTex = nil;
    _glyphColorTex = nil;
    _gradTex = nil;
    _glyphTexNeedsFullUpload = YES;
    _glyphColorTexNeedsFullUpload = YES;
    _blurPing = nil;
    _blurPong = nil;
    for (int i = 0; i < ZR_MAX_LAYER_STACK; ++i) {
      _layerPool[i] = nil;
    }
    for (int i = 0; i < ZR_RING_SLOTS; ++i) {
      _vertRing[i] = nil;
      _primRing[i] = nil;
      _clipRing[i] = nil;
    }

    MTLSamplerDescriptor* sdesc = [[MTLSamplerDescriptor alloc] init];
    sdesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.minFilter = MTLSamplerMinMagFilterLinear;
    sdesc.magFilter = MTLSamplerMinMagFilterLinear;
    _linearSampler = [dev newSamplerStateWithDescriptor:sdesc];

    sdesc.minFilter = MTLSamplerMinMagFilterNearest;
    sdesc.magFilter = MTLSamplerMinMagFilterNearest;
    _nearestSampler = [dev newSamplerStateWithDescriptor:sdesc];

    MTLTextureDescriptor* wdesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    wdesc.usage = MTLTextureUsageShaderRead;
    _whiteTex = [dev newTextureWithDescriptor:wdesc];
    const uint8_t white_px[4] = {255, 255, 255, 255};
    [_whiteTex replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                 mipmapLevel:0
                   withBytes:white_px
                 bytesPerRow:4];
  }

  if (_commandQueue == nil) {
    _commandQueue = [dev newCommandQueue];
    if (_commandQueue == nil) return NO;
  }

  NSError* err = nil;
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  id<MTLLibrary> lib = [dev newLibraryWithSource:kZrNative2DMslSource options:opts error:&err];
  if (lib == nil) return NO;

  id<MTLFunction> vs2d = [lib newFunctionWithName:@"zr2dVS"];
  id<MTLFunction> fs2d = [lib newFunctionWithName:@"zr2dFS"];
  id<MTLFunction> fs2dFast = [lib newFunctionWithName:@"zr2dFastFS"];
  id<MTLFunction> vsBlur = [lib newFunctionWithName:@"zrBlurVS"];
  id<MTLFunction> fsBlur = [lib newFunctionWithName:@"zrBlurFS"];
  id<MTLFunction> vsBlend = [lib newFunctionWithName:@"zrBlendVS"];
  id<MTLFunction> fsBlend = [lib newFunctionWithName:@"zrBlendFS"];
  if (vs2d == nil || fs2d == nil || fs2dFast == nil || vsBlur == nil || fsBlur == nil || vsBlend == nil || fsBlend == nil) return NO;

  MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
  pdesc.vertexFunction = vs2d;
  pdesc.fragmentFunction = fs2d;
  MTLRenderPipelineColorAttachmentDescriptor* att = pdesc.colorAttachments[0];
  att.pixelFormat = fmt;
  att.blendingEnabled = YES;
  att.rgbBlendOperation = MTLBlendOperationAdd;
  att.alphaBlendOperation = MTLBlendOperationAdd;
  // Premultiplied SrcOver: out = src + dst * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorOne;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorOne;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> srcOver = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (srcOver == nil) return NO;

  pdesc.fragmentFunction = fs2dFast;
  id<MTLRenderPipelineState> fastSrcOver = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (fastSrcOver == nil) return NO;
  pdesc.fragmentFunction = fs2d;

  // Premultiplied DestinationOut: out = dst * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorZero;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorZero;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> dstOut = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (dstOut == nil) return NO;

  // Premultiplied Plus: out = min(1, src + dst)
  att.sourceRGBBlendFactor = MTLBlendFactorOne;
  att.destinationRGBBlendFactor = MTLBlendFactorOne;
  att.sourceAlphaBlendFactor = MTLBlendFactorOne;
  att.destinationAlphaBlendFactor = MTLBlendFactorOne;
  id<MTLRenderPipelineState> plusPso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (plusPso == nil) return NO;

  // Premultiplied Multiply Pass 1: rgb = src.rgb * dst.rgb + dst.rgb * (1 - src.a), a = dst.a
  att.sourceRGBBlendFactor = MTLBlendFactorDestinationColor;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorZero;
  att.destinationAlphaBlendFactor = MTLBlendFactorOne;
  id<MTLRenderPipelineState> mulP1 = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (mulP1 == nil) return NO;

  // Premultiplied Multiply Pass 2: rgb += src.rgb * (1 - dst.a), a = src.a + dst.a * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
  att.destinationRGBBlendFactor = MTLBlendFactorOne;
  att.sourceAlphaBlendFactor = MTLBlendFactorOne;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> mulP2 = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (mulP2 == nil) return NO;

  // Screen: rgb = src + dst * (1 - src), a = src.a + dst.a * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorOne;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
  att.sourceAlphaBlendFactor = MTLBlendFactorOne;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> screenPso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (screenPso == nil) return NO;

  // DestinationOver: out = src * (1 - dst.a) + dst
  att.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
  att.destinationRGBBlendFactor = MTLBlendFactorOne;
  att.sourceAlphaBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
  att.destinationAlphaBlendFactor = MTLBlendFactorOne;
  id<MTLRenderPipelineState> dstOverPso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (dstOverPso == nil) return NO;

  // SourceATop: out = src * dst.a + dst * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorDestinationAlpha;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorDestinationAlpha;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> srcAtopPso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (srcAtopPso == nil) return NO;

  // Xor: out = src * (1 - dst.a) + dst * (1 - src.a)
  att.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> xorPso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (xorPso == nil) return NO;

  // SourceIn Pass 1: rgb = dst.rgb * (1 - cov), a = dst.a
  att.sourceRGBBlendFactor = MTLBlendFactorZero;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorZero;
  att.destinationAlphaBlendFactor = MTLBlendFactorOne;
  id<MTLRenderPipelineState> srcInP1 = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (srcInP1 == nil) return NO;

  // SourceIn Pass 2: rgb += src.rgb * dst.a, a = dst.a * (1 - (cov - src.a))
  att.sourceRGBBlendFactor = MTLBlendFactorDestinationAlpha;
  att.destinationRGBBlendFactor = MTLBlendFactorOne;
  att.sourceAlphaBlendFactor = MTLBlendFactorZero;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  id<MTLRenderPipelineState> srcInP2 = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (srcInP2 == nil) return NO;

  MTLRenderPipelineDescriptor* bdesc = [[MTLRenderPipelineDescriptor alloc] init];
  bdesc.vertexFunction = vsBlur;
  bdesc.fragmentFunction = fsBlur;
  bdesc.colorAttachments[0].pixelFormat = fmt;
  bdesc.colorAttachments[0].blendingEnabled = NO;
  id<MTLRenderPipelineState> blurPso = [dev newRenderPipelineStateWithDescriptor:bdesc error:&err];
  if (blurPso == nil) return NO;

  MTLRenderPipelineDescriptor* pldesc = [[MTLRenderPipelineDescriptor alloc] init];
  pldesc.vertexFunction = vsBlend;
  pldesc.fragmentFunction = fsBlend;
  pldesc.colorAttachments[0].pixelFormat = fmt;
  pldesc.colorAttachments[0].blendingEnabled = NO;
  id<MTLRenderPipelineState> blendPso = [dev newRenderPipelineStateWithDescriptor:pldesc error:&err];
  if (blendPso == nil) return NO;

  _device = dev;
  _psoFormat = fmt;
  _srcOverPso = srcOver;
  _fastSrcOverPso = fastSrcOver;
  _dstOutPso = dstOut;
  _plusPso = plusPso;
  _mulP1Pso = mulP1;
  _mulP2Pso = mulP2;
  _screenPso = screenPso;
  _dstOverPso = dstOverPso;
  _srcAtopPso = srcAtopPso;
  _xorPso = xorPso;
  _srcInP1Pso = srcInP1;
  _srcInP2Pso = srcInP2;
  _blurPso = blurPso;
  _blendPso = blendPso;
  return _linearSampler != nil && _nearestSampler != nil && _whiteTex != nil;
}

- (id<MTLTexture>)ensureLayerTexAtDepth:(int)depth
                                  width:(int)w
                                 height:(int)h
                                 format:(MTLPixelFormat)fmt {
  if (depth < 0 || depth >= ZR_MAX_LAYER_STACK || _device == nil || w <= 0 || h <= 0) return nil;
  int allocW = (w + 63) & ~63;
  int allocH = (h + 63) & ~63;
  id<MTLTexture> cur = _layerPool[depth];
  if (cur != nil && cur.pixelFormat == fmt &&
      (int)cur.width >= allocW && (int)cur.height >= allocH) {
    return cur;
  }
  if (cur != nil && cur.pixelFormat == fmt) {
    if ((int)cur.width > allocW) allocW = (int)cur.width;
    if ((int)cur.height > allocH) allocH = (int)cur.height;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                         width:(NSUInteger)allocW
                                                        height:(NSUInteger)allocH
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  desc.storageMode = MTLStorageModePrivate;
  id<MTLTexture> tex = [_device newTextureWithDescriptor:desc];
  _layerPool[depth] = tex;
  return tex;
}

- (BOOL)ensureBlurTexturesWidth:(int)w height:(int)h format:(MTLPixelFormat)fmt {
  if (_device == nil || w <= 0 || h <= 0) return NO;
  int allocW = (w + 63) & ~63;
  int allocH = (h + 63) & ~63;
  if (_blurPing != nil && _blurPong != nil &&
      _blurPing.pixelFormat == fmt &&
      (int)_blurPing.width >= allocW && (int)_blurPing.height >= allocH) {
    return YES;
  }
  if (_blurPing != nil && _blurPing.pixelFormat == fmt) {
    if ((int)_blurPing.width > allocW) allocW = (int)_blurPing.width;
    if ((int)_blurPing.height > allocH) allocH = (int)_blurPing.height;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                         width:(NSUInteger)allocW
                                                        height:(NSUInteger)allocH
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  desc.storageMode = MTLStorageModePrivate;
  _blurPing = [_device newTextureWithDescriptor:desc];
  _blurPong = [_device newTextureWithDescriptor:desc];
  return _blurPing != nil && _blurPong != nil;
}

- (BOOL)encodeAtlasUpload:(id<MTLCommandBuffer>)cb
                  blitEnc:(id<MTLBlitCommandEncoder> __strong*)ioBlit
                    ioTex:(id<MTLTexture> __strong*)ioTex
                     data:(const uint8_t*)data
                    width:(uint32_t)w
                   height:(uint32_t)h
                  dirtyY0:(uint32_t)dirtyY0
                  dirtyY1:(uint32_t)dirtyY1
               formatMode:(int)formatMode
          needsFullUpload:(BOOL*)ioNeedsFull {
  if (_device == nil || cb == nil || data == NULL || w == 0 || h == 0) return NO;
  MTLPixelFormat expectedFmt =
      (formatMode == 2) ? MTLPixelFormatR8Unorm
                        : (formatMode == 1 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm);
  size_t bpp = (formatMode == 2) ? 1u : (formatMode == 1 ? 8u : 4u);
  id<MTLTexture> tex = *ioTex;
  BOOL recreated = NO;
  if (tex == nil || (uint32_t)tex.width != w || (uint32_t)tex.height != h ||
      tex.pixelFormat != expectedFmt) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:expectedFmt
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    tex = [_device newTextureWithDescriptor:desc];
    *ioTex = tex;
    recreated = YES;
    if (ioNeedsFull != NULL) *ioNeedsFull = YES;
  }
  if (tex == nil) return NO;
  BOOL doFull = (ioNeedsFull != NULL) ? (*ioNeedsFull || recreated) : NO;
  uint32_t y0 = doFull ? 0 : dirtyY0;
  uint32_t y1 = doFull ? h : (dirtyY1 > h ? h : dirtyY1);
  if (y1 <= y0) return NO;

  NSUInteger rowBytes = (NSUInteger)w * bpp;
  NSUInteger rows = (NSUInteger)(y1 - y0);
  NSUInteger byteLen = rows * rowBytes;
  id<MTLBuffer> staging = [_device newBufferWithBytes:(data + (size_t)y0 * rowBytes)
                                               length:byteLen
                                              options:MTLResourceStorageModeShared];
  if (staging == nil) return NO;
  id<MTLBlitCommandEncoder> blit = *ioBlit;
  if (blit == nil) {
    blit = [cb blitCommandEncoder];
    if (blit == nil) return NO;
    *ioBlit = blit;
  }
  [blit copyFromBuffer:staging
          sourceOffset:0
     sourceBytesPerRow:rowBytes
   sourceBytesPerImage:byteLen
            sourceSize:MTLSizeMake((NSUInteger)w, rows, 1)
             toTexture:tex
      destinationSlice:0
      destinationLevel:0
     destinationOrigin:MTLOriginMake(0, (NSUInteger)y0, 0)];
  return YES;
}

@end

// ---- Exported Native Metal Texture & Frame Render C ABI ---------------------

void* zrMetalNative2DCreate(void) {
  void* result = NULL;
  @autoreleasepool {
    ZrMetalNative2D* r = [[ZrMetalNative2D alloc] init];
    if (r != nil) result = (__bridge_retained void*)r;
  }
  return result;
}

void zrMetalNative2DDestroy(void* renderer_ptr) {
  if (renderer_ptr != NULL) CFRelease(renderer_ptr);
}

int zrMetalNative2DLastStatus(void* renderer_ptr) {
  if (renderer_ptr == NULL) return 2;
  ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
  if (atomic_load(&r->_deviceLost) != 0) return 2;
  return r.lastStatus;
}

void zrMetalNative2DMarkDeviceLost(void* renderer_ptr) {
  if (renderer_ptr == NULL) return;
  ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
  atomic_store(&r->_deviceLost, 1);
  r.lastStatus = 2;
}

void zrMetalNative2DReset(void* renderer_ptr) {
  if (renderer_ptr == NULL) return;
  @autoreleasepool {
    ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
    r.srcOverPso = nil;
    r.fastSrcOverPso = nil;
    r.dstOutPso = nil;
    r.plusPso = nil;
    r.mulP1Pso = nil;
    r.mulP2Pso = nil;
    r.screenPso = nil;
    r.dstOverPso = nil;
    r.srcAtopPso = nil;
    r.xorPso = nil;
    r.srcInP1Pso = nil;
    r.srcInP2Pso = nil;
    r.blurPso = nil;
    r.blendPso = nil;
    r.linearSampler = nil;
    r.nearestSampler = nil;
    r.whiteTex = nil;
    r.glyphTex = nil;
    r.glyphColorTex = nil;
    r.gradTex = nil;
    r->_glyphTexNeedsFullUpload = YES;
    r->_glyphColorTexNeedsFullUpload = YES;
    r.blurPing = nil;
    r.blurPong = nil;
    for (int i = 0; i < ZR_MAX_LAYER_STACK; ++i) {
      r->_layerPool[i] = nil;
    }
    for (int i = 0; i < ZR_RING_SLOTS; ++i) {
      r->_vertRing[i] = nil;
      r->_primRing[i] = nil;
      r->_clipRing[i] = nil;
    }
    r.commandQueue = nil;
    r.device = nil;
    r.psoFormat = MTLPixelFormatInvalid;
    r.lastStatus = 0;
    atomic_store(&r->_deviceLost, 0);
  }
}

void zrMetalNative2DPinTargetDevice(void* renderer_ptr,
                                    void* layer_ptr,
                                    void* test_dest_ptr,
                                    int full_w,
                                    int full_h) {
  if (renderer_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL)) return;
  @autoreleasepool {
    ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
    id<MTLDevice> dev = nil;
    MTLPixelFormat fmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &fmt);
    if (dev != nil) {
      [r ensurePipelinesForDevice:dev format:fmt];
    }
  }
}

void* zrMetalNative2DUploadRgba(void* renderer_ptr,
                                const uint8_t* rgba,
                                uint32_t width,
                                uint32_t height) {
  if (rgba == NULL || width == 0 || height == 0) return NULL;
  void* result = NULL;
  @autoreleasepool {
    ZrMetalNative2D* r =
        renderer_ptr != NULL ? (__bridge ZrMetalNative2D*)renderer_ptr : nil;
    id<MTLDevice> dev = (r != nil && r.device != nil) ? r.device : MTLCreateSystemDefaultDevice();
    if (dev == nil) return NULL;
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    if (tex != nil) {
      [tex replaceRegion:MTLRegionMake2D(0, 0, width, height)
             mipmapLevel:0
               withBytes:rgba
             bytesPerRow:(size_t)width * 4u];
      result = (__bridge_retained void*)tex;
    }
  }
  return result;
}

int zrMetalTexMatchesRendererDevice(void* renderer_ptr, void* tex_ptr) {
  if (tex_ptr == NULL) return 0;
  if (renderer_ptr == NULL) return 1;
  ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
  if (r.device == nil) return 1;
  id<MTLTexture> tex = (__bridge id<MTLTexture>)tex_ptr;
  return tex.device == r.device ? 1 : 0;
}

void zrMetalTexRelease(void* tex_ptr) {
  if (tex_ptr != NULL) CFRelease(tex_ptr);
}

int zrMetalTexUpdateRgba(void* tex_ptr,
                         const uint8_t* rgba,
                         uint32_t width,
                         uint32_t height) {
  if (tex_ptr == NULL || rgba == NULL || width == 0 || height == 0) return 0;
  id<MTLTexture> tex = (__bridge id<MTLTexture>)tex_ptr;
  if (tex.width != width || tex.height != height) return 0;
  [tex replaceRegion:MTLRegionMake2D(0, 0, width, height)
         mipmapLevel:0
           withBytes:rgba
         bytesPerRow:(size_t)width * 4u];
  return 1;
}

uint64_t zrMetalNative2DSubmitSerial(void* renderer_ptr) {
  if (renderer_ptr == NULL) return 0;
  ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
  return atomic_load_explicit(&r->_submitSerial, memory_order_acquire);
}

uint64_t zrMetalNative2DCompletedSerial(void* renderer_ptr) {
  if (renderer_ptr == NULL) return 0;
  ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
  return atomic_load_explicit(&r->_completedSerial, memory_order_acquire);
}

static id<MTLRenderCommandEncoder> zrOpen2DEncoder(id<MTLCommandBuffer> cb,
                                                   id<MTLTexture> targetTex,
                                                   BOOL clearTarget,
                                                   id<MTLBuffer> vertBuf,
                                                   id<MTLBuffer> primBuf,
                                                   id<MTLBuffer> clipBuf) {
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = targetTex;
  rp.colorAttachments[0].loadAction = clearTarget ? MTLLoadActionClear : MTLLoadActionLoad;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
  id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
  if (enc != nil) {
    if (vertBuf != nil) [enc setVertexBuffer:vertBuf offset:0 atIndex:1];
    if (primBuf != nil) [enc setFragmentBuffer:primBuf offset:0 atIndex:1];
    if (clipBuf != nil) [enc setFragmentBuffer:clipBuf offset:0 atIndex:2];
  }
  return enc;
}

static BOOL zrApplyScissor(id<MTLRenderCommandEncoder> enc,
                           const int32_t sc[4],
                           int originX,
                           int originY,
                           int targetW,
                           int targetH) {
  int x0 = sc[0] - originX;
  int y0 = sc[1] - originY;
  int x1 = x0 + sc[2];
  int y1 = y0 + sc[3];
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  if (x1 > targetW) x1 = targetW;
  if (y1 > targetH) y1 = targetH;
  if (x1 <= x0 || y1 <= y0) return NO;
  MTLScissorRect sr = {(NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0)};
  [enc setScissorRect:sr];
  return YES;
}

static BOOL zrEncodeBlurPass(id<MTLCommandBuffer> cb,
                             ZrMetalNative2D* r,
                             id<MTLTexture> dstTex,
                             int dstW,
                             int dstH,
                             id<MTLTexture> srcTex,
                             float srcOffX,
                             float srcOffY,
                             float srcMinX,
                             float srcMinY,
                             float srcMaxX,
                             float srcMaxY,
                             float scaleX,
                             float scaleY,
                             float dirX,
                             float dirY,
                             float sigma,
                             int radius) {
  MTLRenderPassDescriptor* brp = [MTLRenderPassDescriptor renderPassDescriptor];
  brp.colorAttachments[0].texture = dstTex;
  brp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
  brp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> benc = [cb renderCommandEncoderWithDescriptor:brp];
  if (benc == nil) return NO;
  [benc setRenderPipelineState:r.blurPso];
  MTLViewport bvp = {0.0, 0.0, (double)dstW, (double)dstH, 0.0, 1.0};
  [benc setViewport:bvp];

  ZrBlurUniforms bu;
  memset(&bu, 0, sizeof(bu));
  bu.dst_size[0] = (float)dstW;
  bu.dst_size[1] = (float)dstH;
  bu.inv_src_size[0] = 1.0f / (float)srcTex.width;
  bu.inv_src_size[1] = 1.0f / (float)srcTex.height;
  bu.src_offset[0] = srcOffX;
  bu.src_offset[1] = srcOffY;
  bu.src_min[0] = srcMinX;
  bu.src_min[1] = srcMinY;
  bu.src_max[0] = srcMaxX;
  bu.src_max[1] = srcMaxY;
  bu.dir[0] = dirX;
  bu.dir[1] = dirY;
  bu._pad[0] = scaleX;
  bu._pad[1] = scaleY;
  zrFillBlurKernel(&bu, sigma, radius);
  [benc setVertexBytes:&bu length:sizeof(bu) atIndex:0];
  [benc setFragmentBytes:&bu length:sizeof(bu) atIndex:0];
  [benc setFragmentTexture:srcTex atIndex:0];
  [benc setFragmentSamplerState:r.linearSampler atIndex:0];
  [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
  [benc endEncoding];
  return YES;
}

static void zrMetalEmit2DDraw(id<MTLRenderCommandEncoder> enc,
                              ZrMetalNative2D* r,
                              Zr2DUniforms u,
                              uint32_t blend,
                              uint32_t first_vertex,
                              uint32_t vertex_count) {
  if (blend == ZR_BLEND_SOURCE) {
    u._pad[0] = 1.0f;
    [enc setRenderPipelineState:r.dstOutPso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
    u._pad[0] = 0.0f;
    [enc setRenderPipelineState:r.plusPso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
  } else if (blend == ZR_BLEND_MULTIPLY) {
    u._pad[0] = 0.0f;
    [enc setRenderPipelineState:r.mulP1Pso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
    [enc setRenderPipelineState:r.mulP2Pso];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
  } else if (blend == ZR_BLEND_SRC_IN) {
    u._pad[0] = 1.0f;
    [enc setRenderPipelineState:r.srcInP1Pso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
    u._pad[0] = 3.0f;
    [enc setRenderPipelineState:r.srcInP2Pso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
  } else {
    id<MTLRenderPipelineState> pso = r.srcOverPso;
    if (blend == ZR_BLEND_DST_OUT || blend == ZR_BLEND_CLEAR || blend == ZR_BLEND_DST_IN) {
      pso = r.dstOutPso;
    } else if (blend == ZR_BLEND_PLUS) {
      pso = r.plusPso;
    } else if (blend == ZR_BLEND_SCREEN) {
      pso = r.screenPso;
    } else if (blend == ZR_BLEND_DST_OVER) {
      pso = r.dstOverPso;
    } else if (blend == ZR_BLEND_SRC_ATOP) {
      pso = r.srcAtopPso;
    } else if (blend == ZR_BLEND_XOR) {
      pso = r.xorPso;
    } else if (blend == ZR_BLEND_SRC_IN_P1) {
      pso = r.srcInP1Pso;
    } else if (blend == ZR_BLEND_SRC_IN_P2) {
      pso = r.srcInP2Pso;
    }
    float mask_mode = 0.0f;
    if (blend == ZR_BLEND_CLEAR || blend == ZR_BLEND_MASK_OVER) {
      mask_mode = 1.0f;
    } else if (blend == ZR_BLEND_DST_IN || blend == ZR_BLEND_DST_IN_MASK) {
      mask_mode = 2.0f;
    } else if (blend == ZR_BLEND_SRC_IN_MASK) {
      mask_mode = 3.0f;
    }
    u._pad[0] = mask_mode;
    [enc setRenderPipelineState:pso];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count];
  }
}

int zrMetalNative2DRenderWithPipeline(
    void* renderer_ptr,
    void* backing_ptr,
    void* layer_ptr,
    void* test_dest_ptr,
    int full_w,
    int full_h,
    int is_tile,
    int tile_w,
    int tile_h,
    const ZrMetalCopyRegion* regions,
    int region_count,
    const ZrMetalVideoQuad* quads,
    int quad_count,
    const ZrGpuVertex* verts,
    uint32_t vert_count,
    const ZrGpuPrim* prims,
    uint32_t prim_count,
    const ZrGpuClip* clips,
    uint32_t clip_count,
    const ZrGpuCmdC* cmds,
    uint32_t cmd_count,
    const uint8_t* glyph_alpha,
    uint32_t glyph_w,
    uint32_t glyph_h,
    uint32_t glyph_dirty_y0,
    uint32_t glyph_dirty_y1,
    const uint8_t* glyph_color_rgba,
    uint32_t glyph_color_w,
    uint32_t glyph_color_h,
    uint32_t glyph_color_dirty_y0,
    uint32_t glyph_color_dirty_y1,
    const uint8_t* grad_rgba,
    uint32_t grad_w,
    uint32_t grad_h,
    uint32_t grad_dirty_rows,
    int grad_is_f16,
    const ZrTransientTexDesc* transients,
    uint32_t transient_count,
    int backing_linear_mode,
    int dst_primaries,
    int dst_transfer,
    float sdr_white_nits,
    float max_headroom) {
  if (renderer_ptr == NULL || backing_ptr == NULL ||
      (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0) {
    return 0;
  }

  int ok = 0;
  @autoreleasepool {
    ZrMetalNative2D* r = (__bridge ZrMetalNative2D*)renderer_ptr;
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    if (atomic_load(&r->_deviceLost) != 0) {
      r.lastStatus = 2;
      return 0;
    }
    r.lastStatus = 0;

    id<MTLDevice> dev = nil;
    MTLPixelFormat dstFmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &dstFmt);
    if (dev == nil) {
      r.lastStatus = 2;
      return 0;
    }

    int linMode = backing_linear_mode > 0 ? backing_linear_mode : 0;
    MTLPixelFormat fmt = (linMode > 0) ? MTLPixelFormatRGBA16Float : dstFmt;

    if (is_tile) {
      if (!b.backingValid || b.backingTexture == nil ||
          b.fullWidth != full_w || b.fullHeight != full_h ||
          b.device != dev || b.pixelFormat != fmt || b.backingLinearMode != linMode) {
        b.backingValid = NO;
        r.lastStatus = 1;
        return 0;
      }
      if (tile_w <= 0 || tile_h <= 0 || regions == NULL || region_count <= 0) {
        r.lastStatus = 4;
        return 0;
      }
      if (![b ensureTileForDevice:dev format:fmt width:tile_w height:tile_h]) {
        r.lastStatus = 2;
        return 0;
      }
    } else {
      if (![b ensureBackingForDevice:dev format:fmt width:full_w height:full_h]) {
        r.lastStatus = 2;
        return 0;
      }
    }

    b.backingLinearMode = linMode;
    b.dstPrimaries = dst_primaries;
    b.dstTransfer = dst_transfer;
    b.sdrWhiteNits = sdr_white_nits;
    b.maxHeadroom = max_headroom;

    if (![r ensurePipelinesForDevice:dev format:fmt]) {
      r.lastStatus = 3;
      return 0;
    }
    if (r.commandQueue == nil) {
      r.lastStatus = 2;
      return 0;
    }
    // All windows sharing `ZrMetalNative2D` MUST submit to the single shared
    // command queue so Metal tracks GPU read/write hazards on shared textures
    // (`glyphTex`, `glyphColorTex`, `gradTex`, `blurPing`/`blurPong`, `_layerPool`)
    // across multi-window batches (e.g., main window + popup window).
    b.commandQueue = r.commandQueue;

    NSMutableArray<id<MTLTexture>>* transTexs = nil;
    if (transients != NULL && transient_count > 0) {
      transTexs = [NSMutableArray arrayWithCapacity:transient_count];
      for (uint32_t i = 0; i < transient_count; ++i) {
        const ZrTransientTexDesc* td = &transients[i];
        if (td->rgba_ptr != NULL && td->width > 0 && td->height > 0) {
          BOOL tdIsF16 = (td->format == 1);
          MTLPixelFormat tdFmt = tdIsF16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
          uint32_t minStride = td->width * (tdIsF16 ? 8u : 4u);
          MTLTextureDescriptor* tdesc =
              [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tdFmt
                                                                 width:td->width
                                                                height:td->height
                                                             mipmapped:NO];
          tdesc.usage = MTLTextureUsageShaderRead;
          id<MTLTexture> t = [dev newTextureWithDescriptor:tdesc];
          if (t != nil) {
            uint32_t stride = td->stride >= minStride ? td->stride : minStride;
            [t replaceRegion:MTLRegionMake2D(0, 0, td->width, td->height)
                 mipmapLevel:0
                   withBytes:td->rgba_ptr
                 bytesPerRow:stride];
            [transTexs addObject:t];
            continue;
          }
        }
        [transTexs addObject:r.whiteTex];
      }
    }

    int ringSlot = r->_ringIdx;
    r->_ringIdx = (r->_ringIdx + 1) % ZR_RING_SLOTS;
    dispatch_semaphore_t inFlightSem = r->_slotSem[ringSlot];
    BOOL semAcquired = NO;
    if (inFlightSem != nil) {
      dispatch_semaphore_wait(inFlightSem, DISPATCH_TIME_FOREVER);
      semAcquired = YES;
    }

    ZrGpuClip dummy_clip;
    memset(&dummy_clip, 0, sizeof(dummy_clip));
    dummy_clip.parent_idx = -1;

    id<MTLBuffer> vertBuf = zrUploadRingBuffer(
        dev, &r->_vertRing[ringSlot],
        (vert_count > 0 ? verts : NULL), (NSUInteger)vert_count * sizeof(ZrGpuVertex),
        ZR_WARM_VERT_BYTES);
    id<MTLBuffer> primBuf = zrUploadRingBuffer(
        dev, &r->_primRing[ringSlot],
        (prim_count > 0 ? prims : NULL), (NSUInteger)prim_count * sizeof(ZrGpuPrim),
        ZR_WARM_PRIM_BYTES);
    id<MTLBuffer> clipBuf = (clip_count > 0 && clips != NULL)
        ? zrUploadRingBuffer(dev, &r->_clipRing[ringSlot], clips, (NSUInteger)clip_count * sizeof(ZrGpuClip), ZR_WARM_CLIP_BYTES)
        : zrUploadRingBuffer(dev, &r->_clipRing[ringSlot], &dummy_clip, sizeof(ZrGpuClip), ZR_WARM_CLIP_BYTES);

    id<MTLCommandBuffer> cb = [r.commandQueue commandBuffer];
    if (cb == nil) {
      if (semAcquired) dispatch_semaphore_signal(inFlightSem);
      r.lastStatus = 2;
      return 0;
    }

    // Upload dirty atlas slices via GPU blit on `cb` instead of CPU `replaceRegion`
    // so previous in-flight command buffers finish sampling `glyphTex`/`gradTex`
    // before this frame's updates land in private GPU memory.
    id<MTLBlitCommandEncoder> atlasBlit = nil;
    BOOL uploadedGlyph = NO;
    BOOL uploadedGlyphColor = NO;
    if (glyph_alpha != NULL && glyph_w > 0 && glyph_h > 0) {
      id<MTLTexture> gTex = r.glyphTex;
      uploadedGlyph = [r encodeAtlasUpload:cb
                                   blitEnc:&atlasBlit
                                     ioTex:&gTex
                                      data:glyph_alpha
                                     width:glyph_w
                                    height:glyph_h
                                   dirtyY0:glyph_dirty_y0
                                   dirtyY1:glyph_dirty_y1
                                formatMode:2
                           needsFullUpload:&r->_glyphTexNeedsFullUpload];
      r.glyphTex = gTex;
    }
    if (glyph_color_rgba != NULL && glyph_color_w > 0 && glyph_color_h > 0) {
      id<MTLTexture> gcTex = r.glyphColorTex;
      uploadedGlyphColor = [r encodeAtlasUpload:cb
                                        blitEnc:&atlasBlit
                                          ioTex:&gcTex
                                           data:glyph_color_rgba
                                          width:glyph_color_w
                                         height:glyph_color_h
                                        dirtyY0:glyph_color_dirty_y0
                                        dirtyY1:glyph_color_dirty_y1
                                     formatMode:0
                                needsFullUpload:&r->_glyphColorTexNeedsFullUpload];
      r.glyphColorTex = gcTex;
    }
    if (grad_rgba != NULL && grad_w > 0 && grad_h > 0) {
      id<MTLTexture> grTex = r.gradTex;
      [r encodeAtlasUpload:cb
                   blitEnc:&atlasBlit
                     ioTex:&grTex
                      data:grad_rgba
                     width:grad_w
                    height:grad_h
                   dirtyY0:0
                   dirtyY1:grad_dirty_rows
                formatMode:(grad_is_f16 != 0 ? 1 : 0)
           needsFullUpload:NULL];
      r.gradTex = grTex;
    }
    if (atlasBlit != nil) {
      [atlasBlit endEncoding];
    }

    id<MTLTexture> rootTarget = is_tile ? b.tileTexture : b.backingTexture;
    int rootLogicW = is_tile ? (int)rootTarget.width : full_w;
    int rootLogicH = is_tile ? (int)rootTarget.height : full_h;

    typedef struct TargetStackEntry {
      __unsafe_unretained id<MTLTexture> tex;
      int origin_x;
      int origin_y;
      int logic_w;
      int logic_h;
    } TargetStackEntry;

    TargetStackEntry stack[ZR_MAX_LAYER_STACK + 1];
    int sp = 0;
    int skipped_layers = 0;
    stack[0].tex = rootTarget;
    stack[0].origin_x = 0;
    stack[0].origin_y = 0;
    stack[0].logic_w = rootLogicW;
    stack[0].logic_h = rootLogicH;

    id<MTLRenderCommandEncoder> enc =
        zrOpen2DEncoder(cb, rootTarget, YES, vertBuf, primBuf, clipBuf);
    if (enc == nil) {
      if (semAcquired) dispatch_semaphore_signal(inFlightSem);
      return 0;
    }

    int lastVpW = -1, lastVpH = -1;
    int lastScissor[4] = {-1, -1, -1, -1};
    __unsafe_unretained id<MTLTexture> lastTex = nil;
    int lastSamplingNearest = -1;
    int frameMaxLayerW[ZR_MAX_LAYER_STACK] = {0};
    int frameMaxLayerH[ZR_MAX_LAYER_STACK] = {0};
    int frameMaxBlurW = 0;
    int frameMaxBlurH = 0;
    BOOL allFastSolidRRect = (prim_count > 0 && prims != NULL);
    for (uint32_t pi = 0; pi < prim_count && allFastSolidRRect; ++pi) {
      const ZrGpuPrim* p = &prims[pi];
      if (p->clip_idx >= 0 || p->flags != 0 || (p->kind != 0 && p->kind != 1)) {
        allFastSolidRRect = NO;
      }
    }

    for (uint32_t ci = 0; ci < cmd_count; ++ci) {
      const ZrGpuCmdC* cmd = &cmds[ci];
      if (cmd->kind == ZR_CMD_DRAW_BATCH) {
        if (cmd->vertex_count == 0 || vertBuf == nil || primBuf == nil) continue;
        TargetStackEntry cur = stack[sp];
        int texW = (int)cur.tex.width;
        int texH = (int)cur.tex.height;

        if (lastVpW != texW || lastVpH != texH) {
          MTLViewport vp = {0.0, 0.0, (double)texW, (double)texH, 0.0, 1.0};
          [enc setViewport:vp];
          lastVpW = texW;
          lastVpH = texH;
        }
        if (lastScissor[0] != cmd->scissor[0] || lastScissor[1] != cmd->scissor[1] ||
            lastScissor[2] != cmd->scissor[2] || lastScissor[3] != cmd->scissor[3]) {
          if (!zrApplyScissor(enc, cmd->scissor, cur.origin_x, cur.origin_y, cur.logic_w, cur.logic_h)) {
            continue;
          }
          lastScissor[0] = cmd->scissor[0];
          lastScissor[1] = cmd->scissor[1];
          lastScissor[2] = cmd->scissor[2];
          lastScissor[3] = cmd->scissor[3];
        }

        Zr2DUniforms u = {0};
        u.target_origin[0] = (float)cur.origin_x;
        u.target_origin[1] = (float)cur.origin_y;
        u.target_size[0] = (float)texW;
        u.target_size[1] = (float)texH;
        u.tex_uv_scale[0] = 1.0f;
        u.tex_uv_scale[1] = 1.0f;
        u._pad[0] = 0.0f;
        u._pad[1] = (float)linMode;
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];

        if (allFastSolidRRect && cmd->blend == ZR_BLEND_SRC_OVER && cmd->tex_kind == ZR_TEX_NONE) {
          [enc setRenderPipelineState:r.fastSrcOverPso];
          [enc drawPrimitives:MTLPrimitiveTypeTriangle
                  vertexStart:cmd->first_vertex
                  vertexCount:cmd->vertex_count];
        } else {
          id<MTLTexture> bindTex = r.whiteTex;
          if (cmd->tex_kind == ZR_TEX_GLYPH_ATLAS && r.glyphTex != nil) {
            bindTex = r.glyphTex;
          } else if (cmd->tex_kind == ZR_TEX_GLYPH_COLOR_ATLAS && r.glyphColorTex != nil) {
            bindTex = r.glyphColorTex;
          } else if (cmd->tex_kind == ZR_TEX_GRAD_ATLAS && r.gradTex != nil) {
            bindTex = r.gradTex;
          } else if (cmd->tex_kind == ZR_TEX_EXTERNAL_GPU && cmd->gpu_tex != NULL) {
            id<MTLTexture> extTex = (__bridge id<MTLTexture>)cmd->gpu_tex;
            if (extTex.device == dev) bindTex = extTex;
          } else if (cmd->tex_kind == ZR_TEX_TRANSIENT && transTexs != nil &&
                     cmd->transient_idx >= 0 && (NSUInteger)cmd->transient_idx < transTexs.count) {
            bindTex = transTexs[(NSUInteger)cmd->transient_idx];
          }
          if (bindTex != lastTex) {
            [enc setFragmentTexture:bindTex atIndex:0];
            lastTex = bindTex;
          }
          int sn = cmd->sampling_nearest ? 1 : 0;
          if (sn != lastSamplingNearest) {
            [enc setFragmentSamplerState:(sn ? r.nearestSampler : r.linearSampler) atIndex:0];
            lastSamplingNearest = sn;
          }

          zrMetalEmit2DDraw(enc, r, u, cmd->blend, cmd->first_vertex, cmd->vertex_count);
        }
      } else if (cmd->kind == ZR_CMD_PUSH_LAYER) {
        if (skipped_layers > 0 || sp >= ZR_MAX_LAYER_STACK) {
          skipped_layers += 1;
          continue;
        }
        int lw = cmd->rect_px[2];
        int lh = cmd->rect_px[3];
        if (lw <= 0 || lh <= 0) {
          skipped_layers += 1;
          continue;
        }
        if (lw > frameMaxLayerW[sp]) frameMaxLayerW[sp] = lw;
        if (lh > frameMaxLayerH[sp]) frameMaxLayerH[sp] = lh;
        id<MTLTexture> layerTex = [r ensureLayerTexAtDepth:sp width:lw height:lh format:fmt];
        if (layerTex == nil) {
          skipped_layers += 1;
          continue;
        }
        [enc endEncoding];
        sp += 1;
        stack[sp].tex = layerTex;
        stack[sp].origin_x = cmd->rect_px[0];
        stack[sp].origin_y = cmd->rect_px[1];
        stack[sp].logic_w = lw;
        stack[sp].logic_h = lh;
        enc = zrOpen2DEncoder(cb, layerTex, YES, vertBuf, primBuf, clipBuf);
        if (enc == nil) {
          if (semAcquired) dispatch_semaphore_signal(inFlightSem);
          return 0;
        }
        lastVpW = -1; lastVpH = -1; lastScissor[0] = -1; lastTex = nil; lastSamplingNearest = -1;
      } else if (cmd->kind == ZR_CMD_POP_LAYER) {
        if (skipped_layers > 0) {
          skipped_layers -= 1;
          continue;
        }
        if (sp <= 0) continue;
        TargetStackEntry child = stack[sp];
        sp -= 1;
        TargetStackEntry parent = stack[sp];
        [enc endEncoding];

        id<MTLTexture> compTex = child.tex;
        int compTexW = (int)child.tex.width;
        int compTexH = (int)child.tex.height;
        float raw_sx = cmd->params[0];
        float raw_sy = cmd->params[1];
        float sig_x = (isfinite(raw_sx) && raw_sx > 0.0f) ? (raw_sx > 16.0f ? 16.0f : raw_sx) : 0.0f;
        float sig_y = (isfinite(raw_sy) && raw_sy > 0.0f) ? (raw_sy > 16.0f ? 16.0f : raw_sy) : 0.0f;
        if ((sig_x > 0.05f || sig_y > 0.05f) && child.logic_w > 0 && child.logic_h > 0) {
          if (child.logic_w > frameMaxBlurW) frameMaxBlurW = child.logic_w;
          if (child.logic_h > frameMaxBlurH) frameMaxBlurH = child.logic_h;
        }
        if ((sig_x > 0.05f || sig_y > 0.05f) && child.logic_w > 0 && child.logic_h > 0 &&
            [r ensureBlurTexturesWidth:child.logic_w height:child.logic_h format:fmt]) {
          int lw = child.logic_w;
          int lh = child.logic_h;
          int rad_x = (sig_x > 0.1f) ? (int)ceilf(sig_x * 3.0f) : 0;
          int rad_y = (sig_y > 0.1f) ? (int)ceilf(sig_y * 3.0f) : 0;
          if (!zrEncodeBlurPass(cb, r, r.blurPing, lw, lh, child.tex,
                                0.0f, 0.0f, 0.5f, 0.5f, (float)lw - 0.5f, (float)lh - 0.5f,
                                1.0f, 1.0f, 1.0f, 0.0f, sig_x, rad_x) ||
              !zrEncodeBlurPass(cb, r, r.blurPong, lw, lh, r.blurPing,
                                0.0f, 0.0f, 0.5f, 0.5f, (float)lw - 0.5f, (float)lh - 0.5f,
                                1.0f, 1.0f, 0.0f, 1.0f, sig_y, rad_y)) {
            if (semAcquired) dispatch_semaphore_signal(inFlightSem);
            return 0;
          }
          compTex = r.blurPong;
          compTexW = (int)r.blurPong.width;
          compTexH = (int)r.blurPong.height;
        }

        BOOL isProgBlend =
            (cmd->blend == ZR_BLEND_OVERLAY || cmd->blend == ZR_BLEND_DARKEN ||
             cmd->blend == ZR_BLEND_LIGHTEN || cmd->blend == ZR_BLEND_DIFFERENCE);
        if (isProgBlend && cmd->aux_prim_vert_count >= 6 && vertBuf != nil && primBuf != nil &&
            child.logic_w > 0 && child.logic_h > 0) {
          if (child.logic_w > frameMaxBlurW) frameMaxBlurW = child.logic_w;
          if (child.logic_h > frameMaxBlurH) frameMaxBlurH = child.logic_h;
        }
        if (isProgBlend && cmd->aux_prim_vert_count >= 6 && vertBuf != nil && primBuf != nil &&
            child.logic_w > 0 && child.logic_h > 0 &&
            [r ensureBlurTexturesWidth:child.logic_w height:child.logic_h format:fmt]) {
          int lw = child.logic_w;
          int lh = child.logic_h;
          id<MTLTexture> srcResolvedTex = (compTex == r.blurPong) ? child.tex : r.blurPong;

          // Step A: resolve aux_prim (color filter + opacity + GPU clip) into srcResolvedTex
          {
            id<MTLRenderCommandEncoder> aenc =
                zrOpen2DEncoder(cb, srcResolvedTex, YES, vertBuf, primBuf, clipBuf);
            if (aenc == nil) {
              if (semAcquired) dispatch_semaphore_signal(inFlightSem);
              return 0;
            }
            int atw = (int)srcResolvedTex.width;
            int ath = (int)srcResolvedTex.height;
            MTLViewport avp = {0.0, 0.0, (double)atw, (double)ath, 0.0, 1.0};
            [aenc setViewport:avp];
            MTLScissorRect asr = {0, 0, (NSUInteger)lw, (NSUInteger)lh};
            [aenc setScissorRect:asr];
            Zr2DUniforms au = {0};
            au.target_origin[0] = (float)cmd->rect_px[0];
            au.target_origin[1] = (float)cmd->rect_px[1];
            au.target_size[0] = (float)atw;
            au.target_size[1] = (float)ath;
            au.tex_uv_scale[0] = (float)lw / (float)compTexW;
            au.tex_uv_scale[1] = (float)lh / (float)compTexH;
            au.tex_uv_min[0] = 0.5f / (float)compTexW;
            au.tex_uv_min[1] = 0.5f / (float)compTexH;
            au.tex_uv_max[0] = ((float)lw - 0.5f) / (float)compTexW;
            au.tex_uv_max[1] = ((float)lh - 0.5f) / (float)compTexH;
            au._pad[0] = 0.0f;
            au._pad[1] = (float)linMode;
            [aenc setVertexBytes:&au length:sizeof(au) atIndex:0];
            [aenc setFragmentTexture:compTex atIndex:0];
            [aenc setFragmentSamplerState:r.linearSampler atIndex:0];
            zrMetalEmit2DDraw(aenc, r, au, ZR_BLEND_SRC_OVER, cmd->aux_prim_first_vert, 6);
            [aenc endEncoding];
          }

          // Step B: snapshot parent region into blurPing[0..lw, 0..lh]
          {
            int sx = cmd->rect_px[0] - parent.origin_x;
            int sy = cmd->rect_px[1] - parent.origin_y;
            MTLRenderPassDescriptor* brp = [MTLRenderPassDescriptor renderPassDescriptor];
            brp.colorAttachments[0].texture = r.blurPing;
            brp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            brp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> benc = [cb renderCommandEncoderWithDescriptor:brp];
            if (benc == nil) {
              if (semAcquired) dispatch_semaphore_signal(inFlightSem);
              return 0;
            }
            [benc setRenderPipelineState:r.blurPso];
            MTLViewport bvp = {0.0, 0.0, (double)lw, (double)lh, 0.0, 1.0};
            [benc setViewport:bvp];

            ZrBlurUniforms bu;
            memset(&bu, 0, sizeof(bu));
            bu.dst_size[0] = (float)lw;
            bu.dst_size[1] = (float)lh;
            bu.inv_src_size[0] = 1.0f / (float)parent.tex.width;
            bu.inv_src_size[1] = 1.0f / (float)parent.tex.height;
            bu.src_offset[0] = (float)sx;
            bu.src_offset[1] = (float)sy;
            bu.src_min[0] = 0.5f;
            bu.src_min[1] = 0.5f;
            bu.src_max[0] = (float)parent.logic_w - 0.5f;
            bu.src_max[1] = (float)parent.logic_h - 0.5f;
            bu.dir[0] = 1.0f;
            bu.dir[1] = 0.0f;
            zrFillBlurKernel(&bu, 0.0f, 0);
            [benc setVertexBytes:&bu length:sizeof(bu) atIndex:0];
            [benc setFragmentBytes:&bu length:sizeof(bu) atIndex:0];
            [benc setFragmentTexture:parent.tex atIndex:0];
            [benc setFragmentSamplerState:r.linearSampler atIndex:0];
            [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            [benc endEncoding];
          }

          // Step C: composite srcResolvedTex over blurPing into parent.tex using programmable blend shader
          {
            MTLRenderPassDescriptor* crp = [MTLRenderPassDescriptor renderPassDescriptor];
            crp.colorAttachments[0].texture = parent.tex;
            crp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            crp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:crp];
            if (cenc == nil) {
              if (semAcquired) dispatch_semaphore_signal(inFlightSem);
              return 0;
            }
            int ptw = (int)parent.tex.width;
            int pth = (int)parent.tex.height;
            MTLViewport cvp = {0.0, 0.0, (double)ptw, (double)pth, 0.0, 1.0};
            [cenc setViewport:cvp];
            if (zrApplyScissor(cenc, cmd->scissor, parent.origin_x, parent.origin_y, parent.logic_w, parent.logic_h)) {
              ZrBlendUniforms bu;
              bu.dst_rect[0] = (float)(cmd->rect_px[0] - parent.origin_x);
              bu.dst_rect[1] = (float)(cmd->rect_px[1] - parent.origin_y);
              bu.dst_rect[2] = (float)lw;
              bu.dst_rect[3] = (float)lh;
              bu.inv_parent_size[0] = 1.0f / (float)ptw;
              bu.inv_parent_size[1] = 1.0f / (float)pth;
              bu.inv_src_size[0] = 1.0f / (float)srcResolvedTex.width;
              bu.inv_src_size[1] = 1.0f / (float)srcResolvedTex.height;
              bu.inv_dst_size[0] = 1.0f / (float)r.blurPing.width;
              bu.inv_dst_size[1] = 1.0f / (float)r.blurPing.height;
              int bmode = 0;
              if (cmd->blend == ZR_BLEND_DARKEN) bmode = 1;
              else if (cmd->blend == ZR_BLEND_LIGHTEN) bmode = 2;
              else if (cmd->blend == ZR_BLEND_DIFFERENCE) bmode = 3;
              bu.mode = bmode;
              bu.linear_mode = linMode;
              [cenc setRenderPipelineState:r.blendPso];
              [cenc setVertexBytes:&bu length:sizeof(bu) atIndex:0];
              [cenc setFragmentBytes:&bu length:sizeof(bu) atIndex:0];
              [cenc setFragmentTexture:srcResolvedTex atIndex:0];
              [cenc setFragmentTexture:r.blurPing atIndex:1];
              [cenc setFragmentSamplerState:r.linearSampler atIndex:0];
              [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
            [cenc endEncoding];
          }

          enc = zrOpen2DEncoder(cb, parent.tex, NO, vertBuf, primBuf, clipBuf);
          if (enc == nil) {
            if (semAcquired) dispatch_semaphore_signal(inFlightSem);
            return 0;
          }
          lastVpW = -1; lastVpH = -1; lastScissor[0] = -1; lastTex = nil; lastSamplingNearest = -1;
        } else {
          enc = zrOpen2DEncoder(cb, parent.tex, NO, vertBuf, primBuf, clipBuf);
          if (enc == nil) {
            if (semAcquired) dispatch_semaphore_signal(inFlightSem);
            return 0;
          }
          lastVpW = -1; lastVpH = -1; lastScissor[0] = -1; lastTex = nil; lastSamplingNearest = -1;

          if (cmd->aux_prim_vert_count >= 6 && vertBuf != nil && primBuf != nil) {
            int texW = (int)parent.tex.width;
            int texH = (int)parent.tex.height;
            MTLViewport vp = {0.0, 0.0, (double)texW, (double)texH, 0.0, 1.0};
            [enc setViewport:vp];
            if (zrApplyScissor(enc, cmd->scissor, parent.origin_x, parent.origin_y, parent.logic_w, parent.logic_h)) {
              Zr2DUniforms u = {0};
              u.target_origin[0] = (float)parent.origin_x;
              u.target_origin[1] = (float)parent.origin_y;
              u.target_size[0] = (float)texW;
              u.target_size[1] = (float)texH;
              u.tex_uv_scale[0] = (float)child.logic_w / (float)compTexW;
              u.tex_uv_scale[1] = (float)child.logic_h / (float)compTexH;
              u.tex_uv_min[0] = 0.5f / (float)compTexW;
              u.tex_uv_min[1] = 0.5f / (float)compTexH;
              u.tex_uv_max[0] = ((float)child.logic_w - 0.5f) / (float)compTexW;
              u.tex_uv_max[1] = ((float)child.logic_h - 0.5f) / (float)compTexH;
              u._pad[0] = 0.0f;
              u._pad[1] = (float)linMode;
              [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
              [enc setFragmentTexture:compTex atIndex:0];
              [enc setFragmentSamplerState:r.linearSampler atIndex:0];

              zrMetalEmit2DDraw(enc, r, u, cmd->blend, cmd->aux_prim_first_vert, 6);
            }
          }
        }
      } else if (cmd->kind == ZR_CMD_BACKDROP_BLUR) {
        TargetStackEntry cur = stack[sp];
        int sx = cmd->rect_px[0] - cur.origin_x;
        int sy = cmd->rect_px[1] - cur.origin_y;
        int sw = cmd->rect_px[2];
        int sh = cmd->rect_px[3];
        if (sw <= 0 || sh <= 0) continue;

        float raw_sigma = cmd->params[1];
        float sigma = (isfinite(raw_sigma) && raw_sigma > 0.0f) ? (raw_sigma > 16.0f ? 16.0f : raw_sigma) : 0.0f;
        // Sigma-proportional downsampling (Impeller GaussianBlurFilterContents style):
        // large sigmas are band-limited so 2x (sigma >= 3.5) or 4x (sigma >= 8.0, via 2x pre-downsample)
        // cuts GPU tap fetches by 8x–46x and keeps blurPing/blurPong within ZR_WARM_RT_MAX_PIXELS.
        int ds = 1;
        // Align downsampling to the FULL-FRAME ds-pixel lattice (not atlas-local coords).
        // `cur.origin == 0` only excludes nested `push_layer` offscreen targets; when `is_tile`
        // is set, map atlas-local (gx, gy) back to full-frame via the enclosing copy region.
        int gx = cur.origin_x + sx;
        int gy = cur.origin_y + sy;
        BOOL hasFullCoords = (cur.origin_x == 0 && cur.origin_y == 0);
        int fullX = gx;
        int fullY = gy;
        if (hasFullCoords && is_tile) {
          hasFullCoords = NO;
          for (int ri = 0; ri < region_count && regions != NULL; ++ri) {
            ZrMetalCopyRegion cr = regions[ri];
            if (gx < cr.src_x + cr.copy_w && gx + sw > cr.src_x &&
                gy < cr.src_y + cr.copy_h && gy + sh > cr.src_y) {
              fullX = gx + (cr.dst_x - cr.src_x);
              fullY = gy + (cr.dst_y - cr.src_y);
              hasFullCoords = YES;
              break;
            }
          }
        }
        // Choose ds solely from sigma when full-frame coordinates are known, then snap
        // downsample cells to the absolute full-frame ds-pixel lattice (R3-H1) so clipped
        // tiles and full-frame renders share identical cell centers and sigma/ds.
        if (hasFullCoords) {
          if (sigma >= 8.0f) {
            ds = 4;
          } else if (sigma >= 3.5f) {
            ds = 2;
          }
        }
        int cellX0 = (ds == 1) ? fullX : (fullX / ds);
        int cellY0 = (ds == 1) ? fullY : (fullY / ds);
        int phaseX = (ds == 1) ? 0 : (fullX - cellX0 * ds);
        int phaseY = (ds == 1) ? 0 : (fullY - cellY0 * ds);
        int bw = (ds == 1) ? sw : (((fullX + sw + ds - 1) / ds) - cellX0);
        int bh = (ds == 1) ? sh : (((fullY + sh + ds - 1) / ds) - cellY0);
        int hw = (ds == 4) ? (bw * 2) : sw;
        int hh = (ds == 4) ? (bh * 2) : sh;
        int allocW = (ds == 4) ? hw : bw;
        int allocH = (ds == 4) ? hh : bh;
        if (allocW > frameMaxBlurW) frameMaxBlurW = allocW;
        if (allocH > frameMaxBlurH) frameMaxBlurH = allocH;
        if (![r ensureBlurTexturesWidth:allocW height:allocH format:fmt]) continue;

        [enc endEncoding];

        id<MTLTexture> hSrcTex = cur.tex;
        float hSrcOffX = (float)(sx - phaseX);
        float hSrcOffY = (float)(sy - phaseY);
        float hSrcMinX = (float)sx + 0.5f;
        float hSrcMinY = (float)sy + 0.5f;
        float hSrcMaxX = (float)(sx + sw) - 0.5f;
        float hSrcMaxY = (float)(sy + sh) - 0.5f;
        float hScaleX = (float)ds;
        float hScaleY = (float)ds;

        // Pre-downsample pass (2x box/bilinear) for ds == 4 so Pass 1 samples a band-limited 1/2x pyramid.
        if (ds == 4) {
          if (!zrEncodeBlurPass(cb, r, r.blurPong, hw, hh, cur.tex,
                                (float)(sx - phaseX), (float)(sy - phaseY), (float)sx + 0.5f, (float)sy + 0.5f,
                                (float)(sx + sw) - 0.5f, (float)(sy + sh) - 0.5f,
                                2.0f, 2.0f,
                                0.0f, 0.0f, 0.0f, 0)) {
            if (semAcquired) dispatch_semaphore_signal(inFlightSem);
            return 0;
          }
          hSrcTex = r.blurPong;
          hSrcOffX = 0.0f;
          hSrcOffY = 0.0f;
          hSrcMinX = 0.5f;
          hSrcMinY = 0.5f;
          hSrcMaxX = (float)hw - 0.5f;
          hSrcMaxY = (float)hh - 0.5f;
          hScaleX = 2.0f;
          hScaleY = 2.0f;
        }

        float sigmaX = sigma / (float)ds;
        float sigmaY = sigma / (float)ds;
        int radiusX = (sigmaX > 0.1f) ? (int)ceilf(sigmaX * 3.0f) : 0;
        int radiusY = (sigmaY > 0.1f) ? (int)ceilf(sigmaY * 3.0f) : 0;

        // Pass 1 (H-blur -> blurPing) + Pass 2 (V-blur -> blurPong) at bw x bh.
        if (!zrEncodeBlurPass(cb, r, r.blurPing, bw, bh, hSrcTex,
                              hSrcOffX, hSrcOffY, hSrcMinX, hSrcMinY, hSrcMaxX, hSrcMaxY,
                              hScaleX, hScaleY, hScaleX, 0.0f, sigmaX, radiusX) ||
            !zrEncodeBlurPass(cb, r, r.blurPong, bw, bh, r.blurPing,
                              0.0f, 0.0f, 0.5f, 0.5f, (float)bw - 0.5f, (float)bh - 0.5f,
                              1.0f, 1.0f, 0.0f, 1.0f, sigmaY, radiusY)) {
          if (semAcquired) dispatch_semaphore_signal(inFlightSem);
          return 0;
        }

        // Re-open cur.tex and composite rounded-clipped blurred backdrop (+ optional tint).
        enc = zrOpen2DEncoder(cb, cur.tex, NO, vertBuf, primBuf, clipBuf);
        if (enc == nil) {
          if (semAcquired) dispatch_semaphore_signal(inFlightSem);
          return 0;
        }
        lastVpW = -1; lastVpH = -1; lastScissor[0] = -1; lastTex = nil; lastSamplingNearest = -1;

        if (cmd->aux_prim_vert_count >= 6 && vertBuf != nil && primBuf != nil) {
          int texW = (int)cur.tex.width;
          int texH = (int)cur.tex.height;
          MTLViewport vp = {0.0, 0.0, (double)texW, (double)texH, 0.0, 1.0};
          [enc setViewport:vp];
          if (zrApplyScissor(enc, cmd->scissor, cur.origin_x, cur.origin_y, cur.logic_w, cur.logic_h)) {
            [enc setRenderPipelineState:r.srcOverPso];

            Zr2DUniforms u = {0};
            u.target_origin[0] = (float)cur.origin_x;
            u.target_origin[1] = (float)cur.origin_y;
            u.target_size[0] = (float)texW;
            u.target_size[1] = (float)texH;
            float invPongW = 1.0f / (float)r.blurPong.width;
            float invPongH = 1.0f / (float)r.blurPong.height;
            u.tex_uv_scale[0] = (float)sw / ((float)ds * (float)r.blurPong.width);
            u.tex_uv_scale[1] = (float)sh / ((float)ds * (float)r.blurPong.height);
            u.tex_uv_offset[0] = (float)phaseX / ((float)ds * (float)r.blurPong.width);
            u.tex_uv_offset[1] = (float)phaseY / ((float)ds * (float)r.blurPong.height);
            u.tex_uv_min[0] = 0.5f * invPongW;
            u.tex_uv_min[1] = 0.5f * invPongH;
            u.tex_uv_max[0] = ((float)bw - 0.5f) * invPongW;
            u.tex_uv_max[1] = ((float)bh - 0.5f) * invPongH;
            u._pad[0] = 0.0f;
            u._pad[1] = (float)linMode;
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [enc setFragmentTexture:r.blurPong atIndex:0];
            [enc setFragmentSamplerState:r.linearSampler atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:cmd->aux_prim_first_vert
                    vertexCount:6];

            if (cmd->aux_prim_vert_count >= 12) {
              u.tex_uv_scale[0] = 1.0f;
              u.tex_uv_scale[1] = 1.0f;
              u.tex_uv_offset[0] = 0.0f;
              u.tex_uv_offset[1] = 0.0f;
              u.tex_uv_min[0] = 0.0f;
              u.tex_uv_min[1] = 0.0f;
              u.tex_uv_max[0] = 0.0f;
              u.tex_uv_max[1] = 0.0f;
              [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
              [enc setFragmentTexture:r.whiteTex atIndex:0];
              [enc drawPrimitives:MTLPrimitiveTypeTriangle
                      vertexStart:cmd->aux_prim_first_vert + 6
                      vertexCount:6];
            }
          }
        }
      }
    }

    [enc endEncoding];

    // Copy dirty tiles into persistent 1x backingTexture (or mark full seed backingValid).
    if (is_tile) {
      id<MTLTexture> tile = b.tileTexture;
      if (tile != nil && region_count > 0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit != nil) {
          int tw = (int)tile.width;
          int th = (int)tile.height;
          int n = region_count > ZR_MAX_PARTIAL_REGIONS ? ZR_MAX_PARTIAL_REGIONS : region_count;
          for (int i = 0; i < n; ++i) {
            ZrMetalCopyRegion cr = regions[i];
            if (cr.copy_w > 0 && cr.copy_h > 0 &&
                cr.src_x >= 0 && cr.src_y >= 0 && cr.src_x + cr.copy_w <= tw &&
                cr.src_y + cr.copy_h <= th &&
                cr.dst_x >= 0 && cr.dst_y >= 0 && cr.dst_x + cr.copy_w <= full_w &&
                cr.dst_y + cr.copy_h <= full_h) {
              [blit copyFromTexture:tile
                        sourceSlice:0
                        sourceLevel:0
                       sourceOrigin:MTLOriginMake((NSUInteger)cr.src_x, (NSUInteger)cr.src_y, 0)
                         sourceSize:MTLSizeMake((NSUInteger)cr.copy_w, (NSUInteger)cr.copy_h, 1)
                          toTexture:b.backingTexture
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake((NSUInteger)cr.dst_x, (NSUInteger)cr.dst_y, 0)];
            }
          }
          [blit endEncoding];
        }
      }
      if (tile != nil && (int64_t)tile.width * (int64_t)tile.height > ZR_WARM_RT_MAX_PIXELS) {
        b.tileTexture = nil;
        b.tileWidth = 0;
        b.tileHeight = 0;
      }
    }

    // Frame-scoped transient render target reclamation (Impeller RenderTargetCache style):
    // unused targets and oversized (> 512x512) offscreens are released immediately so 0-FPS idle
    // never pins multi-MB Private textures; the command buffer retains them until GPU completion.
    for (int d = 0; d < ZR_MAX_LAYER_STACK; ++d) {
      id<MTLTexture> lt = r->_layerPool[d];
      if (lt == nil) continue;
      if (frameMaxLayerW[d] == 0 || frameMaxLayerH[d] == 0 ||
          (int64_t)lt.width * (int64_t)lt.height > ZR_WARM_RT_MAX_PIXELS) {
        r->_layerPool[d] = nil;
      }
    }
    if (r.blurPing != nil || r.blurPong != nil) {
      if (frameMaxBlurW == 0 || frameMaxBlurH == 0 || r.blurPing == nil ||
          (int64_t)r.blurPing.width * (int64_t)r.blurPing.height > ZR_WARM_RT_MAX_PIXELS) {
        r.blurPing = nil;
        r.blurPong = nil;
      }
    }

    // Acquire destination drawable / offscreen target and composite zero-copy video quads + 1x UI backing.
    id<CAMetalDrawable> real = nil;
    id<MTLTexture> dstTex = nil;
    ZrOffscreenMetalDrawable* td = nil;

    if (layer_ptr != NULL) {
      CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
      real = [layer nextDrawable];
      if (real != nil && real.texture != nil &&
          (int)real.texture.width == full_w && (int)real.texture.height == full_h) {
        dstTex = real.texture;
      }
    } else if (test_dest_ptr != NULL) {
      td = (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr;
      if (td.texture != nil &&
          (int)td.texture.width == full_w && (int)td.texture.height == full_h) {
        dstTex = td.texture;
      }
    }

    if (dstTex != nil && (b.backingValid || !is_tile)) {
      if (!is_tile) {
        b.backingValid = YES;
        if (b.tileTexture != nil) {
          b.tileTexture = nil;
          b.tileWidth = 0;
          b.tileHeight = 0;
        }
      }
      if (uploadedGlyph) r->_glyphTexNeedsFullUpload = NO;
      if (uploadedGlyphColor) r->_glyphColorTexNeedsFullUpload = NO;

      BOOL needShaderPresent =
          (quad_count > 0 && quads != NULL) ||
          (linMode != 0) ||
          (dst_transfer != 0) ||
          (b.backingTexture.pixelFormat != dstTex.pixelFormat);
      BOOL composited = NO;
      if (needShaderPresent) {
        composited = [b encodeVideoAndBackingComposite:cb
                                                dstTex:dstTex
                                                 quads:quads
                                             quadCount:quad_count];
      }
      if (!composited) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit != nil) {
          [blit copyFromTexture:b.backingTexture
                    sourceSlice:0
                    sourceLevel:0
                   sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake((NSUInteger)full_w, (NSUInteger)full_h, 1)
                      toTexture:dstTex
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
#if TARGET_OS_OSX
          if (td != nil && dstTex.storageMode == MTLStorageModeManaged) {
            [blit synchronizeResource:dstTex];
          }
#endif
          [blit endEncoding];
        }
      }
#if TARGET_OS_OSX
      else if (td != nil && dstTex.storageMode == MTLStorageModeManaged) {
        id<MTLBlitCommandEncoder> syncBlit = [cb blitCommandEncoder];
        if (syncBlit != nil) {
          [syncBlit synchronizeResource:dstTex];
          [syncBlit endEncoding];
        }
      }
#endif
      if (td != nil) td.waitCommandBuffer = cb;
      if (real != nil) [cb presentDrawable:real];
      uint64_t cbSerial = 0;
      os_unfair_lock_lock(&r->_serialLock);
      cbSerial = atomic_load_explicit(&r->_submitSerial, memory_order_relaxed) + 1;
      atomic_store_explicit(&r->_submitSerial, cbSerial, memory_order_release);
      r->_activeSerials[ringSlot] = cbSerial;
      os_unfair_lock_unlock(&r->_serialLock);
      __weak ZrMetalNative2D* weakR = r;
      dispatch_semaphore_t doneSem = semAcquired ? inFlightSem : nil;
      semAcquired = NO;
      [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        ZrMetalNative2D* strongR = weakR;
        if (strongR != nil) {
          if (completed.status == MTLCommandBufferStatusError) {
            atomic_store(&strongR->_deviceLost, 1);
            strongR.lastStatus = 2;
          }
          os_unfair_lock_lock(&strongR->_serialLock);
          if (strongR->_activeSerials[ringSlot] == cbSerial) {
            strongR->_activeSerials[ringSlot] = 0;
          }
          uint64_t minActive = UINT64_MAX;
          for (int i = 0; i < ZR_RING_SLOTS; ++i) {
            uint64_t s = strongR->_activeSerials[i];
            if (s != 0 && s < minActive) minActive = s;
          }
          uint64_t done = (minActive == UINT64_MAX)
              ? atomic_load_explicit(&strongR->_submitSerial, memory_order_relaxed)
              : (minActive - 1);
          uint64_t prev = atomic_load_explicit(&strongR->_completedSerial, memory_order_relaxed);
          if (done > prev) {
            atomic_store_explicit(&strongR->_completedSerial, done, memory_order_release);
          }
          os_unfair_lock_unlock(&strongR->_serialLock);
        }
        if (doneSem != nil) dispatch_semaphore_signal(doneSem);
      }];
      [cb commit];
      ok = 1;
    } else {
      if (semAcquired) dispatch_semaphore_signal(inFlightSem);
      r.lastStatus = 1;
    }
  }
  return ok;
}

int zrMetalNative2DRender(
    void* renderer_ptr,
    void* backing_ptr,
    void* layer_ptr,
    void* test_dest_ptr,
    int full_w,
    int full_h,
    int is_tile,
    int tile_w,
    int tile_h,
    const ZrMetalCopyRegion* regions,
    int region_count,
    const ZrMetalVideoQuad* quads,
    int quad_count,
    const ZrGpuVertex* verts,
    uint32_t vert_count,
    const ZrGpuPrim* prims,
    uint32_t prim_count,
    const ZrGpuClip* clips,
    uint32_t clip_count,
    const ZrGpuCmdC* cmds,
    uint32_t cmd_count,
    const uint8_t* glyph_rgba,
    uint32_t glyph_w,
    uint32_t glyph_h,
    uint32_t glyph_dirty_y0,
    uint32_t glyph_dirty_y1,
    const uint8_t* grad_rgba,
    uint32_t grad_w,
    uint32_t grad_h,
    uint32_t grad_dirty_rows,
    const ZrTransientTexDesc* transients,
    uint32_t transient_count) {
  return zrMetalNative2DRenderWithPipeline(
      renderer_ptr, backing_ptr, layer_ptr, test_dest_ptr, full_w, full_h,
      is_tile, tile_w, tile_h, regions, region_count, quads, quad_count,
      verts, vert_count, prims, prim_count, clips, clip_count, cmds, cmd_count,
      glyph_rgba, glyph_w, glyph_h, glyph_dirty_y0, glyph_dirty_y1,
      NULL, 0, 0, 0, 0,
      grad_rgba, grad_w, grad_h, grad_dirty_rows, 0,
      transients, transient_count, 0, 0, 0, 203.0f, 1.0f);
}

// ---- CoreText + CoreGraphics Typography & Glyph Rasterization Bridge --------

typedef struct ZrCtShapedGlyph {
  void* run_ct_font;
  uint64_t font_hash;
  uint32_t utf8_start;
  uint32_t utf8_end;
  float x;
  float y;
  float advance;
  uint16_t glyph_id;
  uint16_t is_color;
} ZrCtShapedGlyph;

typedef struct ZrCtGlyphBitmapInfo {
  int32_t bearing_x;
  int32_t bearing_y;
  uint32_t width;
  uint32_t height;
  int32_t is_color;
  int32_t _pad;
} ZrCtGlyphBitmapInfo;

typedef struct {
  uint32_t tag;
  float value;
} ZrCtVariationAxis;

_Static_assert(sizeof(ZrCtShapedGlyph) == 40, "ZrCtShapedGlyph must be 40 bytes");
_Static_assert(sizeof(ZrCtGlyphBitmapInfo) == 24, "ZrCtGlyphBitmapInfo must be 24 bytes");
_Static_assert(sizeof(ZrCtVariationAxis) == 8, "ZrCtVariationAxis must be 8 bytes");

// Uses a single CFDataCreate (C-heap copy) per call because Apple's libFontParser caches
// CGDataProviderRef process-wide past CFRelease(cgFont), so retaining Zig-owned backing pointers
// or caller release_ctx here would trip scoped Zig allocators and cause cross-test UAF.
// Extracting all requested faces from one CFDataRef avoids N× full-buffer copies for .ttc files.
void zrCtRegisterFontBytesFaces(const uint8_t* bytes,
                                size_t len,
                                uint32_t start_face,
                                uint32_t face_count,
                                void** out_cgfonts) {
  if (out_cgfonts == NULL || face_count == 0) return;
  for (uint32_t i = 0; i < face_count; ++i) out_cgfonts[i] = NULL;
  if (bytes == NULL || len == 0) return;

  CFDataRef data = CFDataCreate(kCFAllocatorDefault, bytes, (CFIndex)len);
  if (data == NULL) return;

  if (face_count == 1 && start_face == 0) {
    CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
    CFRelease(data);
    if (provider == NULL) return;
    CGFontRef cgFont = CGFontCreateWithDataProvider(provider);
    CGDataProviderRelease(provider);
    out_cgfonts[0] = (void*)cgFont;
    return;
  }

  CFArrayRef descs = CTFontManagerCreateFontDescriptorsFromData(data);
  if (descs != NULL) {
    CFIndex count = CFArrayGetCount(descs);
    for (uint32_t i = 0; i < face_count; ++i) {
      uint32_t fi = start_face + i;
      if ((CFIndex)fi >= count) break;
      CTFontDescriptorRef desc = (CTFontDescriptorRef)CFArrayGetValueAtIndex(descs, (CFIndex)fi);
      CTFontRef ctFont = CTFontCreateWithFontDescriptor(desc, 0.0, NULL);
      if (ctFont != NULL) {
        out_cgfonts[i] = (void*)CTFontCopyGraphicsFont(ctFont, NULL);
        CFRelease(ctFont);
      }
    }
    CFRelease(descs);
  } else if (start_face == 0) {
    CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
    if (provider != NULL) {
      out_cgfonts[0] = (void*)CGFontCreateWithDataProvider(provider);
      CGDataProviderRelease(provider);
    }
  }
  CFRelease(data);
}

void* zrCtRegisterFontBytesFace(const uint8_t* bytes, size_t len, uint32_t face_index) {
  void* cg = NULL;
  zrCtRegisterFontBytesFaces(bytes, len, face_index, 1, &cg);
  return cg;
}

void* zrCtRegisterFontBytes(const uint8_t* bytes, size_t len) {
  return zrCtRegisterFontBytesFace(bytes, len, 0);
}

void zrCtReleaseRef(void* cf_ref) {
  if (cf_ref != NULL) CFRelease(cf_ref);
}

static CGFloat zrMapCtWeight(int weight_num) {
  if (weight_num <= 100) return -0.8;
  if (weight_num <= 200) return -0.6;
  if (weight_num <= 300) return -0.4;
  if (weight_num <= 400) return 0.0;
  if (weight_num <= 500) return 0.23;
  if (weight_num <= 600) return 0.3;
  if (weight_num <= 700) return 0.4;
  if (weight_num <= 800) return 0.56;
  return 0.62;
}

static NSDictionary* zrBuildCtVariationDict(const ZrCtVariationAxis* axes, int axis_count) {
  if (axes == NULL || axis_count <= 0) return nil;
  int n = axis_count > 32 ? 32 : axis_count;
  NSMutableDictionary* dict = [NSMutableDictionary dictionaryWithCapacity:(NSUInteger)n];
  for (int i = 0; i < n; ++i) {
    NSNumber* key = @((int32_t)axes[i].tag);
    NSNumber* val = @(axes[i].value);
    dict[key] = val;
  }
  return dict;
}

void* zrCtCreateFontWithVariations(const char* family_utf8,
                                   float size,
                                   int weight_num,
                                   int is_italic,
                                   void* custom_cgfont,
                                   const ZrCtVariationAxis* axes,
                                   int axis_count) {
  CGFloat sz = size >= 1.0f ? (CGFloat)size : 1.0;
  CGAffineTransform oblique =
      is_italic ? CGAffineTransformMake(1.0, 0.0, 0.21, 1.0, 0.0, 0.0) : CGAffineTransformIdentity;

  @autoreleasepool {
    NSDictionary* varDict = zrBuildCtVariationDict(axes, axis_count);

    if (custom_cgfont != NULL) {
      CTFontRef probe = CTFontCreateWithGraphicsFont((CGFontRef)custom_cgfont, sz, NULL, NULL);
      if (probe == NULL) return NULL;

      NSMutableDictionary* mergedDict = nil;
      BOOL appliedItalicAxis = NO;
      CFArrayRef availAxes = CTFontCopyVariationAxes(probe);
      if (availAxes != NULL) {
        CFIndex availCount = CFArrayGetCount(availAxes);
        if (availCount > 0) {
          mergedDict = [NSMutableDictionary dictionaryWithCapacity:(NSUInteger)availCount];
          for (CFIndex i = 0; i < availCount; ++i) {
            CFDictionaryRef ax = (CFDictionaryRef)CFArrayGetValueAtIndex(availAxes, i);
            CFNumberRef idNum = (CFNumberRef)CFDictionaryGetValue(ax, kCTFontVariationAxisIdentifierKey);
            CFNumberRef minNum = (CFNumberRef)CFDictionaryGetValue(ax, kCTFontVariationAxisMinimumValueKey);
            CFNumberRef maxNum = (CFNumberRef)CFDictionaryGetValue(ax, kCTFontVariationAxisMaximumValueKey);
            int32_t tag = 0;
            double minV = 0.0, maxV = 0.0;
            if (idNum && CFNumberGetValue(idNum, kCFNumberSInt32Type, &tag)) {
              BOOL hasBounds = (minNum && maxNum &&
                                CFNumberGetValue(minNum, kCFNumberFloat64Type, &minV) &&
                                CFNumberGetValue(maxNum, kCFNumberFloat64Type, &maxV));
              double val = 0.0;
              BOOL wantAuto = NO;
              if (tag == 0x77676874) {
                val = (double)weight_num;
                wantAuto = YES;
              } else if (tag == 0x6F70737A) {
                val = (double)sz;
                wantAuto = YES;
              } else if (is_italic && tag == 0x6974616C) {
                val = 1.0;
                wantAuto = YES;
                appliedItalicAxis = YES;
              } else if (is_italic && tag == 0x736C6E74) {
                val = -12.0;
                wantAuto = YES;
                appliedItalicAxis = YES;
              }
              if (wantAuto) {
                if (hasBounds) {
                  if (val < minV) val = minV;
                  if (val > maxV) val = maxV;
                }
                mergedDict[@(tag)] = @((float)val);
              }
            }
          }
          if (varDict != nil) {
            for (NSNumber* k in varDict) {
              mergedDict[k] = varDict[k];
              int32_t tag = [k intValue];
              if (tag == 0x6974616C || tag == 0x736C6E74) appliedItalicAxis = YES;
            }
          }
        }
        CFRelease(availAxes);
      }

      CTFontRef base = probe;
      if (mergedDict != nil && [mergedDict count] > 0) {
        CTFontDescriptorRef varDesc = CTFontDescriptorCreateWithAttributes(
            (__bridge CFDictionaryRef)@{(id)kCTFontVariationAttribute : mergedDict});
        if (varDesc != NULL) {
          CTFontRef varied = CTFontCreateWithGraphicsFont((CGFontRef)custom_cgfont, sz, NULL, varDesc);
          CFRelease(varDesc);
          if (varied != NULL) {
            CFRelease(base);
            base = varied;
          }
        }
      }
      if (is_italic && !appliedItalicAxis) {
        CTFontRef italicCopy = CTFontCreateCopyWithSymbolicTraits(
            base, sz, NULL, kCTFontTraitItalic, kCTFontTraitItalic);
        if (italicCopy != NULL) {
          CFRelease(base);
          return (void*)italicCopy;
        }
        CTFontRef slanted =
            CTFontCreateCopyWithAttributes(base, sz, &oblique, NULL);
        if (slanted != NULL) {
          CFRelease(base);
          return (void*)slanted;
        }
      }
      return (void*)base;
    }

    CTFontRef result = NULL;
    NSString* fam = (family_utf8 != NULL && family_utf8[0] != '\0')
                        ? [NSString stringWithUTF8String:family_utf8]
                        : @"sans-serif";
    BOOL genericSans = [fam isEqualToString:@"sans-serif"] ||
                       [fam isEqualToString:@"system-ui"] ||
                       [fam isEqualToString:@"-apple-system"];
    if ([fam isEqualToString:@"monospace"] || [fam isEqualToString:@"ui-monospace"]) {
      fam = @"Menlo";
    } else if ([fam isEqualToString:@"serif"] || [fam isEqualToString:@"ui-serif"]) {
      fam = @"Times New Roman";
    }

    NSMutableDictionary* traits = [NSMutableDictionary dictionaryWithCapacity:2];
    traits[(id)kCTFontWeightTrait] = @(zrMapCtWeight(weight_num));
    if (is_italic) {
      traits[(id)kCTFontSymbolicTrait] = @(kCTFontTraitItalic);
    }

    if (genericSans) {
      CTFontRef sysBase = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, sz, NULL);
      if (sysBase != NULL) {
        CTFontDescriptorRef baseDesc = CTFontCopyFontDescriptor(sysBase);
        CFRelease(sysBase);
        if (baseDesc != NULL) {
          NSMutableDictionary* copyAttrs =
              [NSMutableDictionary dictionaryWithObject:traits forKey:(id)kCTFontTraitsAttribute];
          if (varDict != nil) copyAttrs[(id)kCTFontVariationAttribute] = varDict;
          CTFontDescriptorRef modDesc = CTFontDescriptorCreateCopyWithAttributes(
              baseDesc, (__bridge CFDictionaryRef)copyAttrs);
          CFRelease(baseDesc);
          if (modDesc != NULL) {
            result = CTFontCreateWithFontDescriptor(modDesc, sz, NULL);
            CFRelease(modDesc);
          }
        }
      }
    } else {
      NSMutableDictionary* attrs = [@{
        (id)kCTFontFamilyNameAttribute : fam,
        (id)kCTFontTraitsAttribute : traits,
      } mutableCopy];
      if (varDict != nil) attrs[(id)kCTFontVariationAttribute] = varDict;
      CTFontDescriptorRef desc =
          CTFontDescriptorCreateWithAttributes((__bridge CFDictionaryRef)attrs);
      if (desc != NULL) {
        result = CTFontCreateWithFontDescriptor(desc, sz, NULL);
        CFRelease(desc);
      }
    }

    if (result == NULL) {
      result = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, sz, NULL);
    }
    if (result != NULL && is_italic &&
        (CTFontGetSymbolicTraits(result) & kCTFontTraitItalic) == 0) {
      CTFontRef slanted = CTFontCreateCopyWithAttributes(result, sz, &oblique, NULL);
      if (slanted != NULL) {
        CFRelease(result);
        result = slanted;
      }
    }
    return (void*)result;
  }
}

void* zrCtCreateFont(const char* family_utf8,
                     float size,
                     int weight_num,
                     int is_italic,
                     void* custom_cgfont) {
  return zrCtCreateFontWithVariations(
      family_utf8, size, weight_num, is_italic, custom_cgfont, NULL, 0);
}

void zrCtFontGetMetrics(void* ct_font_ptr,
                        float* out_ascent,
                        float* out_descent,
                        float* out_leading) {
  if (ct_font_ptr == NULL) {
    if (out_ascent) *out_ascent = 12.0f;
    if (out_descent) *out_descent = 3.0f;
    if (out_leading) *out_leading = 0.0f;
    return;
  }
  CTFontRef f = (CTFontRef)ct_font_ptr;
  if (out_ascent) *out_ascent = (float)CTFontGetAscent(f);
  if (out_descent) *out_descent = (float)CTFontGetDescent(f);
  if (out_leading) *out_leading = (float)CTFontGetLeading(f);
}

static int zrCtReadVariations(CTFontRef f, ZrCtVariationAxis* out_axes, int max_axes) {
  if (f == NULL || out_axes == NULL || max_axes <= 0) return 0;
  CFDictionaryRef varDict = CTFontCopyVariation(f);
  if (varDict == NULL) return 0;
  CFIndex cnt = CFDictionaryGetCount(varDict);
  int n = 0;
  if (cnt > 0) {
    CFIndex allocCnt = cnt > 64 ? 64 : cnt;
    const void* keys[64];
    const void* vals[64];
    if (cnt <= 64) {
      CFDictionaryGetKeysAndValues(varDict, keys, vals);
      for (CFIndex i = 0; i < allocCnt && n < max_axes; ++i) {
        int32_t tag_i = 0;
        float val_f = 0.0f;
        if (CFGetTypeID(keys[i]) == CFNumberGetTypeID() &&
            CFGetTypeID(vals[i]) == CFNumberGetTypeID() &&
            CFNumberGetValue((CFNumberRef)keys[i], kCFNumberSInt32Type, &tag_i) &&
            CFNumberGetValue((CFNumberRef)vals[i], kCFNumberFloat32Type, &val_f)) {
          out_axes[n].tag = (uint32_t)tag_i;
          out_axes[n].value = val_f;
          n += 1;
        }
      }
    }
  }
  CFRelease(varDict);
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (out_axes[j].tag < out_axes[i].tag) {
        ZrCtVariationAxis tmp = out_axes[i];
        out_axes[i] = out_axes[j];
        out_axes[j] = tmp;
      }
    }
  }
  return n;
}

static uint64_t zrHashCtFaceIdentity(CTFontRef f) {
  uint64_t h = 14695981039346656037ULL;
  CFStringRef ps = CTFontCopyPostScriptName(f);
  if (ps != NULL) {
    CFIndex n = CFStringGetLength(ps);
    for (CFIndex i = 0; i < n; ++i) {
      UniChar ch = CFStringGetCharacterAtIndex(ps, i);
      h ^= (uint64_t)ch;
      h *= 1099511628211ULL;
    }
    CFRelease(ps);
  }
  CFURLRef url = (CFURLRef)CTFontCopyAttribute(f, kCTFontURLAttribute);
  if (url != NULL) {
    CFStringRef ustr = CFURLGetString(url);
    if (ustr != NULL) {
      CFIndex n = CFStringGetLength(ustr);
      for (CFIndex i = 0; i < n; ++i) {
        UniChar ch = CFStringGetCharacterAtIndex(ustr, i);
        h ^= (uint64_t)ch;
        h *= 1099511628211ULL;
      }
    }
    CFRelease(url);
  } else {
    CFDataRef head = CTFontCopyTable(f, 0x68656164u, kCTFontTableOptionNoOptions);
    if (head != NULL) {
      const uint8_t* ptr = CFDataGetBytePtr(head);
      CFIndex len = CFDataGetLength(head);
      CFIndex lim = len > 64 ? 64 : len;
      for (CFIndex i = 0; i < lim; ++i) {
        h ^= (uint64_t)ptr[i];
        h *= 1099511628211ULL;
      }
      CFRelease(head);
    }
  }
  return h | 1ULL;
}

static uint64_t zrHashCtFont(CTFontRef f) {
  uint64_t h = zrHashCtFaceIdentity(f);
  CGAffineTransform m = CTFontGetMatrix(f);
  uint32_t slant_bits = (uint32_t)llround(m.c * 1000.0 + 5000.0);
  h ^= (uint64_t)slant_bits;
  h *= 1099511628211ULL;

  ZrCtVariationAxis axes[32];
  int ac = zrCtReadVariations(f, axes, 32);
  for (int i = 0; i < ac; ++i) {
    uint32_t vbits = 0;
    memcpy(&vbits, &axes[i].value, sizeof(vbits));
    h ^= (uint64_t)axes[i].tag;
    h *= 1099511628211ULL;
    h ^= (uint64_t)vbits;
    h *= 1099511628211ULL;
  }
  return h | 1ULL;
}

uint64_t zrCtFontGetFaceKey(void* ct_font_ptr) {
  if (ct_font_ptr == NULL) return 1ULL;
  return zrHashCtFaceIdentity((CTFontRef)ct_font_ptr);
}

uint64_t zrCtFontGetHash(void* ct_font_ptr) {
  if (ct_font_ptr == NULL) return 1ULL;
  return zrHashCtFont((CTFontRef)ct_font_ptr);
}

int zrCtFontCopyVariations(void* ct_font_ptr, ZrCtVariationAxis* out_axes, int max_axes) {
  if (ct_font_ptr == NULL) return 0;
  return zrCtReadVariations((CTFontRef)ct_font_ptr, out_axes, max_axes);
}

uint16_t zrCtFontGetGlyphForCodepoint(void* ct_font_ptr, uint32_t cp) {
  if (ct_font_ptr == NULL) return 0;
  UniChar chars[2];
  CFIndex len = 0;
  if (cp <= 0xFFFF) {
    chars[0] = (UniChar)cp;
    len = 1;
  } else if (cp <= 0x10FFFF) {
    uint32_t v = cp - 0x10000u;
    chars[0] = (UniChar)(0xD800u + (v >> 10));
    chars[1] = (UniChar)(0xDC00u + (v & 0x3FFu));
    len = 2;
  } else {
    return 0;
  }
  CGGlyph glyphs[2] = {0, 0};
  if (!CTFontGetGlyphsForCharacters((CTFontRef)ct_font_ptr, chars, glyphs, len)) return 0;
  return (uint16_t)glyphs[0];
}

int zrCtFontHasColorTables(void* ct_font_ptr) {
  if (ct_font_ptr == NULL) return 0;
  CTFontRef f = (CTFontRef)ct_font_ptr;
  if ((CTFontGetSymbolicTraits(f) & kCTFontTraitColorGlyphs) != 0) return 1;
  const CTFontTableTag tags[4] = {0x73626978u, 0x434F4C52u, 0x43424454u, 0x53564720u};
  for (int i = 0; i < 4; ++i) {
    CFDataRef tbl = CTFontCopyTable(f, tags[i], kCTFontTableOptionNoOptions);
    if (tbl != NULL) {
      CFRelease(tbl);
      return 1;
    }
  }
  return 0;
}

void* zrCtFontCreateFallbackForString(void* base_ct_font,
                                      const uint8_t* utf8_ptr,
                                      size_t utf8_len,
                                      const uint8_t* locale_ptr,
                                      size_t locale_len,
                                      int prefer_emoji) {
  if (base_ct_font == NULL || utf8_ptr == NULL || utf8_len == 0) return NULL;
  CTFontRef base = (CTFontRef)base_ct_font;
  CFStringRef str = CFStringCreateWithBytes(
      kCFAllocatorDefault, utf8_ptr, (CFIndex)utf8_len, kCFStringEncodingUTF8, false);
  if (str == NULL) return NULL;
  CFIndex u16_len = CFStringGetLength(str);
  if (u16_len <= 0) {
    CFRelease(str);
    return NULL;
  }

  if (prefer_emoji != 0) {
    CTFontRef emojiFont = CTFontCreateWithName(CFSTR("Apple Color Emoji"), CTFontGetSize(base), NULL);
    if (emojiFont != NULL) {
      UniChar stack_chars[16];
      CGGlyph stack_glyphs[16];
      CFIndex check_len = u16_len > 16 ? 16 : u16_len;
      CFStringGetCharacters(str, CFRangeMake(0, check_len), stack_chars);
      if (CTFontGetGlyphsForCharacters(emojiFont, stack_chars, stack_glyphs, check_len)) {
        CFRelease(str);
        return (void*)emojiFont;
      }
      CFRelease(emojiFont);
    }
  }

  CFStringRef lang = NULL;
  if (locale_ptr != NULL && locale_len > 0) {
    lang = CFStringCreateWithBytes(
        kCFAllocatorDefault, locale_ptr, (CFIndex)locale_len, kCFStringEncodingUTF8, false);
  }
  CTFontRef fb = NULL;
  if (lang != NULL) {
    fb = CTFontCreateForStringWithLanguage(base, str, CFRangeMake(0, u16_len), lang);
    CFRelease(lang);
  } else {
    fb = CTFontCreateForString(base, str, CFRangeMake(0, u16_len));
  }
  CFRelease(str);
  return (void*)fb;
}

int zrCtShapeLine(void* base_ct_font,
                  const uint8_t* utf8_ptr,
                  size_t utf8_len,
                  ZrCtShapedGlyph* out_glyphs,
                  int max_glyphs,
                  float* out_width) {
  if (out_width) *out_width = 0.0f;
  if (base_ct_font == NULL || utf8_ptr == NULL || utf8_len == 0) return 0;

  int total_glyphs = 0;
  @autoreleasepool {
    NSString* str = [[NSString alloc] initWithBytes:utf8_ptr
                                             length:utf8_len
                                           encoding:NSUTF8StringEncoding];
    if (str == nil || str.length == 0) return 0;

    NSUInteger u16_len = str.length;
    uint32_t* u16_to_u8 = (uint32_t*)malloc((u16_len + 1) * sizeof(uint32_t));
    if (u16_to_u8 == NULL) return 0;

    size_t b_idx = 0;
    NSUInteger u_idx = 0;
    while (b_idx < utf8_len && u_idx < u16_len) {
      uint8_t lead = utf8_ptr[b_idx];
      size_t seq = 1;
      if ((lead & 0x80) == 0) {
        seq = 1;
      } else if ((lead & 0xE0) == 0xC0) {
        seq = 2;
      } else if ((lead & 0xF0) == 0xE0) {
        seq = 3;
      } else if ((lead & 0xF8) == 0xF0) {
        seq = 4;
      }
      if (b_idx + seq > utf8_len) seq = utf8_len - b_idx;
      u16_to_u8[u_idx] = (uint32_t)b_idx;
      if (seq == 4 && u_idx + 1 < u16_len) {
        u16_to_u8[u_idx + 1] = (uint32_t)b_idx;
        u_idx += 2;
      } else {
        u_idx += 1;
      }
      b_idx += seq;
    }
    while (u_idx <= u16_len) {
      u16_to_u8[u_idx] = (uint32_t)utf8_len;
      u_idx += 1;
    }

    NSDictionary* attrs = @{(id)kCTFontAttributeName : (__bridge id)base_ct_font};
    NSAttributedString* attrStr = [[NSAttributedString alloc] initWithString:str attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)attrStr);
    if (line == NULL) {
      free(u16_to_u8);
      return 0;
    }

    double typo_w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    if (out_width) *out_width = (float)(typo_w > 0.0 ? typo_w : 0.0);

    CFArrayRef runs = CTLineGetGlyphRuns(line);
    CFIndex run_count = CFArrayGetCount(runs);

    for (CFIndex ri = 0; ri < run_count; ++ri) {
      CTRunRef run = (CTRunRef)CFArrayGetValueAtIndex(runs, ri);
      CFIndex g_count = CTRunGetGlyphCount(run);
      if (g_count <= 0) continue;
      total_glyphs += (int)g_count;
    }

    if (out_glyphs == NULL || total_glyphs > max_glyphs) {
      CFRelease(line);
      free(u16_to_u8);
      return total_glyphs;
    }

    int out_i = 0;
    for (CFIndex ri = 0; ri < run_count; ++ri) {
      CTRunRef run = (CTRunRef)CFArrayGetValueAtIndex(runs, ri);
      CFIndex g_count = CTRunGetGlyphCount(run);
      if (g_count <= 0) continue;

      CFDictionaryRef runAttrs = CTRunGetAttributes(run);
      CTFontRef runFont = (CTFontRef)CFDictionaryGetValue(runAttrs, kCTFontAttributeName);
      if (runFont == NULL) runFont = (CTFontRef)base_ct_font;
      uint64_t fhash = zrHashCtFont(runFont);
      uint16_t is_col =
          (CTFontGetSymbolicTraits(runFont) & kCTFontTraitColorGlyphs) != 0 ? 1 : 0;

      CFRange fullRange = CFRangeMake(0, g_count);
      CGGlyph* glyphs = (CGGlyph*)malloc((size_t)g_count * sizeof(CGGlyph));
      CGPoint* positions = (CGPoint*)malloc((size_t)g_count * sizeof(CGPoint));
      CGSize* advances = (CGSize*)malloc((size_t)g_count * sizeof(CGSize));
      CFIndex* indices = (CFIndex*)malloc((size_t)g_count * sizeof(CFIndex));
      if (!glyphs || !positions || !advances || !indices) {
        free(glyphs);
        free(positions);
        free(advances);
        free(indices);
        break;
      }

      CTRunGetGlyphs(run, fullRange, glyphs);
      CTRunGetPositions(run, fullRange, positions);
      CTRunGetAdvances(run, fullRange, advances);
      CTRunGetStringIndices(run, fullRange, indices);
      CFRange strRange = CTRunGetStringRange(run);
      NSUInteger run_u16_end = (NSUInteger)(strRange.location + strRange.length);
      if (run_u16_end > u16_len) run_u16_end = u16_len;

      for (CFIndex gi = 0; gi < g_count; ++gi) {
        NSUInteger c_u16 = (indices[gi] >= 0 && (NSUInteger)indices[gi] <= u16_len)
                               ? (NSUInteger)indices[gi]
                               : u16_len;
        NSUInteger next_u16 = run_u16_end;
        for (CFIndex kj = 0; kj < g_count; ++kj) {
          NSUInteger cand = (indices[kj] >= 0) ? (NSUInteger)indices[kj] : u16_len;
          if (cand > c_u16 && cand < next_u16) next_u16 = cand;
        }
        if (next_u16 < c_u16) next_u16 = c_u16;

        ZrCtShapedGlyph* dst = &out_glyphs[out_i++];
        dst->run_ct_font = (void*)CFRetain(runFont);
        dst->font_hash = fhash;
        dst->utf8_start = u16_to_u8[c_u16];
        dst->utf8_end = u16_to_u8[next_u16];
        dst->x = (float)positions[gi].x;
        dst->y = (float)(-positions[gi].y);
        dst->advance = (float)advances[gi].width;
        dst->glyph_id = (uint16_t)glyphs[gi];
        dst->is_color = is_col;
      }

      free(glyphs);
      free(positions);
      free(advances);
      free(indices);
    }

    total_glyphs = out_i;
    CFRelease(line);
    free(u16_to_u8);
  }
  return total_glyphs;
}

int zrCtRasterizeGlyph(void* ct_font_ptr,
                       uint16_t glyph_id,
                       float raster_scale,
                       int want_color,
                       ZrCtGlyphBitmapInfo* out_info,
                       uint8_t* out_rgba,
                       size_t rgba_cap) {
  if (ct_font_ptr == NULL || out_info == NULL) return 0;
  memset(out_info, 0, sizeof(*out_info));

  float sc = (raster_scale >= 0.25f && raster_scale <= 8.0f) ? raster_scale : 1.0f;
  CTFontRef baseFont = (CTFontRef)ct_font_ptr;
  CTFontRef scaledOwned = NULL;
  CTFontRef font = baseFont;
  if (fabsf(sc - 1.0f) > 0.01f) {
    scaledOwned = CTFontCreateCopyWithAttributes(
        baseFont, CTFontGetSize(baseFont) * (CGFloat)sc, NULL, NULL);
    if (scaledOwned != NULL) font = scaledOwned;
  }

  CGGlyph g = (CGGlyph)glyph_id;
  CGRect bbox = CTFontGetBoundingRectsForGlyphs(font, kCTFontOrientationHorizontal, &g, NULL, 1);
  if (CGRectIsNull(bbox) || CGRectIsEmpty(bbox) || bbox.size.width <= 0.01 ||
      bbox.size.height <= 0.01) {
    if (scaledOwned != NULL) CFRelease(scaledOwned);
    return 1; // Valid whitespace / zero-ink glyph.
  }

  int min_x = (int)floor(CGRectGetMinX(bbox)) - 1;
  int max_x = (int)ceil(CGRectGetMaxX(bbox)) + 1;
  int min_y = (int)floor(CGRectGetMinY(bbox)) - 1;
  int max_y = (int)ceil(CGRectGetMaxY(bbox)) + 1;
  int w = max_x - min_x;
  int h = max_y - min_y;
  if (w <= 0 || h <= 0 || w > 2048 || h > 2048) {
    if (scaledOwned != NULL) CFRelease(scaledOwned);
    return 1;
  }

  int is_col =
      (want_color != 0 || (CTFontGetSymbolicTraits(font) & kCTFontTraitColorGlyphs) != 0) ? 1 : 0;
  out_info->bearing_x = min_x;
  out_info->bearing_y = -max_y;
  out_info->width = (uint32_t)w;
  out_info->height = (uint32_t)h;
  out_info->is_color = is_col;

  size_t needed = (size_t)w * (size_t)h * 4u;
  if (out_rgba == NULL || rgba_cap < needed) {
    if (scaledOwned != NULL) CFRelease(scaledOwned);
    return 2; // Caller should resize buffer to `needed` and retry.
  }

  memset(out_rgba, 0, needed);
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  if (cs == NULL) {
    if (scaledOwned != NULL) CFRelease(scaledOwned);
    return 0;
  }
  CGContextRef ctx = CGBitmapContextCreate(
      out_rgba,
      (size_t)w,
      (size_t)h,
      8,
      (size_t)w * 4u,
      cs,
      (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
  CGColorSpaceRelease(cs);
  if (ctx == NULL) {
    if (scaledOwned != NULL) CFRelease(scaledOwned);
    return 0;
  }

  CGContextSetAllowsAntialiasing(ctx, true);
  CGContextSetShouldAntialias(ctx, true);
  // Keep CoreGraphics font smoothing disabled: white-on-transparent smoothing
  // applies +41% stem dilation and horizontal LCD blur to the shared monochrome
  // atlas, making dark-on-light Retina text overly bold and soft vs Impeller.
  // Sharpness comes from 1:1 device-pixel snapping + nearest atlas sampling.
  CGContextSetAllowsFontSmoothing(ctx, false);
  CGContextSetShouldSmoothFonts(ctx, false);
  CGContextSetAllowsFontSubpixelPositioning(ctx, true);
  CGContextSetShouldSubpixelPositionFonts(ctx, true);
  CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);

  CGPoint pt = CGPointMake((CGFloat)(-min_x), (CGFloat)(-min_y));
  CTFontDrawGlyphs(font, &g, &pt, 1, ctx);
  CGContextRelease(ctx);
  if (scaledOwned != NULL) CFRelease(scaledOwned);
  return 1;
}

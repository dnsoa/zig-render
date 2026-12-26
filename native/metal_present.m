// Metal PartialPresenter + Zero-Copy IOSurface (NV12 / P010 / BGRA / RGBA / RGBA16F) VideoPresentCompositor.
// Shared across macOS and iOS without AppKit/UIKit dependencies; compiled with -fobjc-arc.

#import <Accelerate/Accelerate.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <TargetConditionals.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#import "metal_present.h"

extern void* objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void* pool);

typedef struct ZrShaderQuadParams {
  float viewport[2];
  float sdr_white_nits;
  float max_headroom;
  float dst_rect[4];
  float clip_rect[4];
  float radii[4];
  int32_t mode; // 0 = rgba/bgra/rgba16f tex0, 1 = nv12, 2 = premul backing fullscreen, 3 = p010
  int32_t color_matrix; // 0 = bt709, 1 = bt601, 2 = bt2020_ncl
  int32_t full_range;
  int32_t rotation;
  int32_t mirror_x;
  int32_t src_primaries;
  int32_t src_transfer;
  int32_t dst_primaries;
  int32_t dst_transfer;
  int32_t backing_is_linear;
  int32_t alpha_layout;
  int32_t _pad0;
  float rgb_rect[4];
  float alpha_rect[4];
} ZrShaderQuadParams;

_Static_assert(sizeof(ZrShaderQuadParams) == 144, "ZrShaderQuadParams must be 144 bytes");
_Static_assert(sizeof(ZrMetalVideoQuad) == 208, "ZrMetalVideoQuad must be 208 bytes");

static NSString* const kZrCompositorMslSource = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct QuadParams {\n"
    "  float2 viewport;\n"
    "  float sdr_white_nits;\n"
    "  float max_headroom;\n"
    "  float4 dst_rect;\n"
    "  float4 clip_rect;\n"
    "  float4 radii;\n"
    "  int mode;\n"
    "  int color_matrix;\n"
    "  int full_range;\n"
    "  int rotation;\n"
    "  int mirror_x;\n"
    "  int src_primaries;\n"
    "  int src_transfer;\n"
    "  int dst_primaries;\n"
    "  int dst_transfer;\n"
    "  int backing_is_linear;\n"
    "  int alpha_layout;\n"
    "  int _pad0;\n"
    "  float4 rgb_rect;\n"
    "  float4 alpha_rect;\n"
    "};\n"
    "\n"
    "struct VSOut {\n"
    "  float4 pos [[position]];\n"
    "  float2 uv;\n"
    "};\n"
    "\n"
    "vertex VSOut zrQuadVS(uint vid [[vertex_id]], constant QuadParams& p [[buffer(0)]]) {\n"
    "  const float2 corners[6] = {\n"
    "    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),\n"
    "    float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)\n"
    "  };\n"
    "  float2 c = corners[vid];\n"
    "  float2 px = p.dst_rect.xy + c * p.dst_rect.zw;\n"
    "  float2 ndc = float2((px.x / p.viewport.x) * 2.0 - 1.0, 1.0 - (px.y / p.viewport.y) * 2.0);\n"
    "  VSOut out;\n"
    "  out.pos = float4(ndc, 0.0, 1.0);\n"
    "  out.uv = c;\n"
    "  return out;\n"
    "}\n"
    "\n"
    "static float zrSrgbToLinear1(float c) {\n"
    "  float a = abs(c);\n"
    "  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);\n"
    "  return (c < 0.0) ? -lin : lin;\n"
    "}\n"
    "static float zrLinearToSrgb1(float l) {\n"
    "  float a = abs(l);\n"
    "  float enc = (a <= 0.0031308) ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055);\n"
    "  return (l < 0.0) ? -enc : enc;\n"
    "}\n"
    "static float zrPqToLinear1(float e, float white_nits) {\n"
    "  float v = clamp(e, 0.0, 1.0);\n"
    "  if (v <= 0.0) return 0.0;\n"
    "  float vp = pow(v, 1.0 / 78.84375);\n"
    "  float num = max(vp - 0.8359375, 0.0);\n"
    "  float den = max(18.8515625 - 18.6875 * vp, 1e-6);\n"
    "  float l_norm = pow(num / den, 1.0 / 0.1593017578125);\n"
    "  return (l_norm * 10000.0) / max(white_nits, 80.0);\n"
    "}\n"
    "static float zrLinearToPq1(float l, float white_nits) {\n"
    "  if (l <= 0.0) return 0.0;\n"
    "  float y = clamp((l * max(white_nits, 80.0)) / 10000.0, 0.0, 1.0);\n"
    "  float ym = pow(y, 0.1593017578125);\n"
    "  return pow((0.8359375 + 18.8515625 * ym) / (1.0 + 18.6875 * ym), 78.84375);\n"
    "}\n"
    "static float zrHlgInvOetf1(float e) {\n"
    "  float v = clamp(e, 0.0, 1.0);\n"
    "  return (v <= 0.5) ? ((v * v) / 3.0) : ((exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0);\n"
    "}\n"
    "static float zrHlgOetf1(float s) {\n"
    "  float v = clamp(s, 0.0, 1.0);\n"
    "  return (v <= (1.0 / 12.0)) ? sqrt(3.0 * v) : (0.17883277 * log(12.0 * v - 0.28466892) + 0.55991073);\n"
    "}\n"
    "static float3 zrDecodeTransfer(float3 v, int xfer, float white_nits) {\n"
    "  if (xfer == 1) return v;\n"
    "  if (xfer == 2) {\n"
    "    return float3(zrPqToLinear1(v.r, white_nits), zrPqToLinear1(v.g, white_nits), zrPqToLinear1(v.b, white_nits));\n"
    "  }\n"
    "  if (xfer == 3) {\n"
    "    float3 s = float3(zrHlgInvOetf1(v.r), zrHlgInvOetf1(v.g), zrHlgInvOetf1(v.b));\n"
    "    float ys = max(0.2627 * s.r + 0.6780 * s.g + 0.0593 * s.b, 1e-6);\n"
    "    float ootf = pow(ys, 0.2) * (1000.0 / max(white_nits, 80.0));\n"
    "    return s * ootf;\n"
    "  }\n"
    "  return float3(zrSrgbToLinear1(v.r), zrSrgbToLinear1(v.g), zrSrgbToLinear1(v.b));\n"
    "}\n"
    "static float3 zrEncodeTransfer(float3 lin, int xfer, float white_nits) {\n"
    "  if (xfer == 1) return lin;\n"
    "  if (xfer == 2) {\n"
    "    return float3(zrLinearToPq1(lin.r, white_nits), zrLinearToPq1(lin.g, white_nits), zrLinearToPq1(lin.b, white_nits));\n"
    "  }\n"
    "  if (xfer == 3) {\n"
    "    float scale = max(white_nits, 80.0) / 1000.0;\n"
    "    float3 d = max(lin * scale, float3(0.0));\n"
    "    float yd = 0.2627 * d.r + 0.6780 * d.g + 0.0593 * d.b;\n"
    "    if (yd <= 1e-7) return float3(0.0);\n"
    "    float inv_ootf = pow(yd, -0.2 / 1.2);\n"
    "    return float3(zrHlgOetf1(d.r * inv_ootf), zrHlgOetf1(d.g * inv_ootf), zrHlgOetf1(d.b * inv_ootf));\n"
    "  }\n"
    "  return float3(zrLinearToSrgb1(lin.r), zrLinearToSrgb1(lin.g), zrLinearToSrgb1(lin.b));\n"
    "}\n"
    "static float3 zrToneMapHdrToSdr(float3 rgb) {\n"
    "  float3 c = max(rgb, float3(0.0));\n"
    "  float m = max(c.r, max(c.g, c.b));\n"
    "  if (m <= 0.75) return c;\n"
    "  float mapped = 0.75 + 0.25 * ((m - 0.75) / (m - 0.5));\n"
    "  return c * (mapped / m);\n"
    "}\n"
    "static float3 zrConvertGamut(float3 c, int src_p, int dst_p) {\n"
    "  int s = (src_p == 1) ? 0 : src_p;\n"
    "  int d = (dst_p == 1) ? 0 : dst_p;\n"
    "  if (s == d) return c;\n"
    "  float3 b = c;\n"
    "  if (s == 2) {\n"
    "    b = float3(\n"
    "      1.2249401 * c.r - 0.2249402 * c.g,\n"
    "     -0.0420569 * c.r + 1.0420571 * c.g,\n"
    "     -0.0196376 * c.r - 0.0786361 * c.g + 1.0982735 * c.b\n"
    "    );\n"
    "  } else if (s == 3) {\n"
    "    b = float3(\n"
    "      1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b,\n"
    "     -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b,\n"
    "     -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b\n"
    "    );\n"
    "  }\n"
    "  if (d == 2) {\n"
    "    return float3(\n"
    "      0.8224621 * b.r + 0.1775380 * b.g,\n"
    "      0.0331941 * b.r + 0.9668058 * b.g,\n"
    "      0.0170827 * b.r + 0.0723974 * b.g + 0.9105199 * b.b\n"
    "    );\n"
    "  }\n"
    "  if (d == 3) {\n"
    "    return float3(\n"
    "      0.6274040 * b.r + 0.3292820 * b.g + 0.0433136 * b.b,\n"
    "      0.0690970 * b.r + 0.9195400 * b.g + 0.0113612 * b.b,\n"
    "      0.0163916 * b.r + 0.0880132 * b.g + 0.8955950 * b.b\n"
    "    );\n"
    "  }\n"
    "  return b;\n"
    "}\n"
    "static float3 zrMapVideoColor(float3 rgb_enc, constant QuadParams& p) {\n"
    "  float wn = (p.sdr_white_nits > 1.0) ? p.sdr_white_nits : 203.0;\n"
    "  float hr = (p.max_headroom > 0.01) ? p.max_headroom : 1.0;\n"
    "  if (p.src_primaries <= 1 && p.dst_primaries <= 1 && p.src_transfer == 0 && p.dst_transfer == 0 && hr <= 1.001 &&\n"
    "      rgb_enc.r >= 0.0 && rgb_enc.r <= 1.0 &&\n"
    "      rgb_enc.g >= 0.0 && rgb_enc.g <= 1.0 &&\n"
    "      rgb_enc.b >= 0.0 && rgb_enc.b <= 1.0) {\n"
    "    return rgb_enc;\n"
    "  }\n"
    "  float3 in_c = (p.src_transfer == 2 || p.src_transfer == 3) ? clamp(rgb_enc, float3(0.0), float3(1.0)) : rgb_enc;\n"
    "  float3 lin = zrDecodeTransfer(in_c, p.src_transfer, wn);\n"
    "  float3 dst_lin = zrConvertGamut(lin, p.src_primaries, p.dst_primaries);\n"
    "  if (hr <= 1.001 && (p.src_transfer == 2 || p.src_transfer == 3 || (p.src_transfer == 1 && max(dst_lin.r, max(dst_lin.g, dst_lin.b)) > 1.01))) {\n"
    "    dst_lin = zrToneMapHdrToSdr(dst_lin);\n"
    "  }\n"
    "  dst_lin = clamp(dst_lin, float3(0.0), float3(max(hr, 1.0)));\n"
    "  if (p.dst_transfer == 1) return dst_lin;\n"
    "  return clamp(zrEncodeTransfer(dst_lin, p.dst_transfer, wn), float3(0.0), float3(1.0));\n"
    "}\n"
    "\n"
    "static float rrectSdf(float2 p, float4 clip_rect, float4 radii) {\n"
    "  float2 half_sz = clip_rect.zw * 0.5;\n"
    "  float2 center = clip_rect.xy + half_sz;\n"
    "  float2 q = p - center;\n"
    "  float r = (q.y < 0.0)\n"
    "              ? ((q.x < 0.0) ? radii.x : radii.y)\n"
    "              : ((q.x >= 0.0) ? radii.z : radii.w);\n"
    "  r = min(r, min(half_sz.x, half_sz.y));\n"
    "  float2 d = abs(q) - half_sz + r;\n"
    "  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;\n"
    "}\n"
    "\n"
    "fragment float4 zrQuadFS(\n"
    "    VSOut in [[stage_in]],\n"
    "    constant QuadParams& p [[buffer(0)]],\n"
    "    texture2d<float> tex0 [[texture(0)]],\n"
    "    texture2d<float> tex1 [[texture(1)]],\n"
    "    sampler samp [[sampler(0)]]) {\n"
    "  if (p.mode == 2) {\n"
    "    float4 c = tex0.sample(samp, in.uv);\n"
    "    if (p.backing_is_linear != 0 && p.dst_transfer != 1) {\n"
    "      float a = clamp(c.a, 0.0, 1.0);\n"
    "      if (a <= 1e-5) return float4(0.0);\n"
    "      float wn = (p.sdr_white_nits > 1.0) ? p.sdr_white_nits : 203.0;\n"
    "      float hr = max(p.max_headroom, 1.0);\n"
    "      float3 s_lin = clamp(c.rgb / a, float3(0.0), float3(hr));\n"
    "      float3 enc = clamp(zrEncodeTransfer(s_lin, p.dst_transfer, wn), float3(0.0), float3(1.0));\n"
    "      return float4(enc * a, a);\n"
    "    }\n"
    "    return c;\n"
    "  }\n"
    "  float cov = clamp(0.5 - rrectSdf(in.pos.xy, p.clip_rect, p.radii), 0.0, 1.0);\n"
    "  if (cov <= 0.0) {\n"
    "    return float4(0.0);\n"
    "  }\n"
    "  float2 u0 = in.uv;\n"
    "  if (p.mirror_x != 0) {\n"
    "    u0.x = 1.0 - u0.x;\n"
    "  }\n"
    "  float2 uv = u0;\n"
    "  if (p.rotation == 1 || p.rotation == 90) {\n"
    "    uv = float2(u0.y, 1.0 - u0.x);\n"
    "  } else if (p.rotation == 2 || p.rotation == 180) {\n"
    "    uv = float2(1.0 - u0.x, 1.0 - u0.y);\n"
    "  } else if (p.rotation == 3 || p.rotation == 270) {\n"
    "    uv = float2(1.0 - u0.y, u0.x);\n"
    "  }\n"
    "  bool is_split = (p.alpha_layout >= 1 && p.alpha_layout <= 4);\n"
    "  float2 tex_sz = float2(max((uint)1, tex0.get_width()), max((uint)1, tex0.get_height()));\n"
    "  float2 uv_rgb = uv;\n"
    "  float2 uv_chroma = uv;\n"
    "  float2 uv_a = uv;\n"
    "  if (is_split) {\n"
    "    float2 h0 = min(0.5 / tex_sz, p.rgb_rect.zw * 0.5);\n"
    "    float2 hc = min(1.0 / tex_sz, p.rgb_rect.zw * 0.5);\n"
    "    float2 ha = min(0.5 / tex_sz, p.alpha_rect.zw * 0.5);\n"
    "    uv_rgb = clamp(p.rgb_rect.xy + uv * p.rgb_rect.zw, p.rgb_rect.xy + h0, p.rgb_rect.xy + p.rgb_rect.zw - h0);\n"
    "    uv_chroma = clamp(p.rgb_rect.xy + uv * p.rgb_rect.zw, p.rgb_rect.xy + hc, p.rgb_rect.xy + p.rgb_rect.zw - hc);\n"
    "    uv_a = clamp(p.alpha_rect.xy + uv * p.alpha_rect.zw, p.alpha_rect.xy + ha, p.alpha_rect.xy + p.alpha_rect.zw - ha);\n"
    "  }\n"
    "  if (p.mode == 0) {\n"
    "    float4 c = tex0.sample(samp, uv_rgb);\n"
    "    if (p.alpha_layout == 5) {\n"
    "      float a_in = clamp(c.a, 0.0, 1.0);\n"
    "      if (p.src_primaries <= 1 && p.dst_primaries <= 1 && p.src_transfer == 0 && p.dst_transfer == 0 && p.max_headroom <= 1.001) {\n"
    "        return float4(c.rgb * cov, a_in * cov);\n"
    "      }\n"
    "      float3 straight = (a_in > 1e-5) ? (c.rgb / a_in) : float3(0.0);\n"
    "      float3 mapped = zrMapVideoColor(straight, p);\n"
    "      float a = a_in * cov;\n"
    "      return float4(mapped * a, a);\n"
    "    }\n"
    "    float3 mapped = zrMapVideoColor(c.rgb, p);\n"
    "    float a_src = is_split ? tex0.sample(samp, uv_a).r : c.a;\n"
    "    float a = clamp(a_src, 0.0, 1.0) * cov;\n"
    "    return float4(mapped * a, a);\n"
    "  }\n"
    "  float y, cb, cr;\n"
    "  float alpha_sample = 1.0;\n"
    "  if (p.mode == 3) {\n"
    "    const float kP010Scale = 65535.0 / 64.0;\n"
    "    float y10 = tex0.sample(samp, uv_rgb).r * kP010Scale;\n"
    "    float2 uv10 = tex1.sample(samp, uv_chroma).rg * kP010Scale;\n"
    "    if (p.full_range == 0) {\n"
    "      y = (y10 - 64.0) / 876.0;\n"
    "      cb = (uv10.x - 512.0) / 896.0;\n"
    "      cr = (uv10.y - 512.0) / 896.0;\n"
    "    } else {\n"
    "      y = y10 / 1023.0;\n"
    "      cb = (uv10.x - 512.0) / 1023.0;\n"
    "      cr = (uv10.y - 512.0) / 1023.0;\n"
    "    }\n"
    "    if (is_split) {\n"
    "      float a10 = tex0.sample(samp, uv_a).r * kP010Scale;\n"
    "      alpha_sample = clamp((p.full_range == 0) ? ((a10 - 64.0) / 876.0) : (a10 / 1023.0), 0.0, 1.0);\n"
    "    }\n"
    "  } else {\n"
    "    float y_raw = tex0.sample(samp, uv_rgb).r;\n"
    "    float2 uv_raw = tex1.sample(samp, uv_chroma).rg;\n"
    "    if (p.full_range == 0) {\n"
    "      y = (y_raw - (16.0 / 255.0)) * (255.0 / 219.0);\n"
    "      cb = (uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0);\n"
    "      cr = (uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0);\n"
    "    } else {\n"
    "      y = y_raw;\n"
    "      cb = uv_raw.x - (128.0 / 255.0);\n"
    "      cr = uv_raw.y - (128.0 / 255.0);\n"
    "    }\n"
    "    if (is_split) {\n"
    "      float a_raw = tex0.sample(samp, uv_a).r;\n"
    "      alpha_sample = clamp((p.full_range == 0) ? ((a_raw - (16.0 / 255.0)) * (255.0 / 219.0)) : a_raw, 0.0, 1.0);\n"
    "    }\n"
    "  }\n"
    "  float3 rgb;\n"
    "  if (p.color_matrix == 1) {\n"
    "    rgb = float3(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb);\n"
    "  } else if (p.color_matrix == 2) {\n"
    "    rgb = float3(y + 1.4746 * cr, y - 0.164553 * cb - 0.571353 * cr, y + 1.8814 * cb);\n"
    "  } else {\n"
    "    rgb = float3(y + 1.5748 * cr, y - 0.187324 * cb - 0.468124 * cr, y + 1.8556 * cb);\n"
    "  }\n"
    "  rgb = clamp(rgb, 0.0, 1.0);\n"
    "  float3 mapped = zrMapVideoColor(rgb, p);\n"
    "  float final_a = alpha_sample * cov;\n"
    "  return float4(mapped * final_a, final_a);\n"
    "}\n";

static BOOL zrIsFlutterDrawableProtocol(Protocol* proto) {
  if (proto == nil) return NO;
  const char* name = protocol_getName(proto);
  return name != NULL && strcmp(name, "FlutterMetalDrawable") == 0;
}

@implementation ZrOffscreenMetalDrawable
@synthesize texture = _texture;
@synthesize layer = _layer;
@synthesize drawableID = _drawableID;
@synthesize presentedTime = _presentedTime;
@synthesize outFormat = _outFormat;

- (BOOL)conformsToProtocol:(Protocol*)aProtocol {
  return zrIsFlutterDrawableProtocol(aProtocol) || [super conformsToProtocol:aProtocol];
}

- (nullable instancetype)initWithWidth:(int)width height:(int)height {
  return [self initWithWidth:width height:height format:ZR_OUT_BGRA8];
}

- (nullable instancetype)initWithWidth:(int)width height:(int)height format:(int)outFmt {
  if (width <= 0 || height <= 0) return nil;
  self = [super init];
  if (!self) return nil;
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (device == nil) return nil;
  MTLPixelFormat mfmt = MTLPixelFormatBGRA8Unorm;
  if (outFmt == ZR_OUT_RGB10A2) {
    mfmt = MTLPixelFormatRGB10A2Unorm;
  } else if (outFmt == ZR_OUT_RGBA16F) {
    mfmt = MTLPixelFormatRGBA16Float;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mfmt
                                                         width:(NSUInteger)width
                                                        height:(NSUInteger)height
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
#if TARGET_OS_OSX
  desc.storageMode = device.hasUnifiedMemory ? MTLStorageModeShared : MTLStorageModeManaged;
#else
  desc.storageMode = MTLStorageModeShared;
#endif
  _texture = [device newTextureWithDescriptor:desc];
  if (_texture == nil) return nil;
  _outFormat = outFmt;
  return self;
}

- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer {
  _waitCommandBuffer = commandBuffer;
#if TARGET_OS_OSX
  if (_texture != nil && _texture.storageMode == MTLStorageModeManaged && commandBuffer != nil) {
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (blit != nil) {
      [blit synchronizeResource:_texture];
      [blit endEncoding];
    }
  }
#endif
}

- (void)present {
}
- (void)presentAtTime:(CFTimeInterval)presentationTime {
  (void)presentationTime;
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration {
  (void)duration;
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block {
  if (block != nil) block(self);
}
@end

#define ZR_CPU_VID_RING 3
#define ZR_CPU_VID_SLOTS 8

@implementation ZrMetalPartialBacking {
  id<MTLTexture> _cpuVidTex0[ZR_CPU_VID_RING][ZR_CPU_VID_SLOTS];
  id<MTLTexture> _cpuVidTex1[ZR_CPU_VID_RING][ZR_CPU_VID_SLOTS];
  int _cpuVidRingIdx;
}

- (BOOL)ensureBackingForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h {
  if (dev == nil || w <= 0 || h <= 0) return NO;
  if (_backingTexture != nil && _device == dev && _pixelFormat == fmt &&
      _fullWidth == w && _fullHeight == h) {
    return YES;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                         width:(NSUInteger)w
                                                        height:(NSUInteger)h
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  desc.storageMode = MTLStorageModePrivate;
  id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
  if (tex == nil) return NO;
  if (_device != dev) {
    _commandQueue = [dev newCommandQueue];
    _linearSampler = nil;
    _nearestSampler = nil;
    _compositePipeline = nil;
    _compositePlusPipeline = nil;
    _compositeScreenPipeline = nil;
    _linearCompositePipeline = nil;
    _linearCompositePlusPipeline = nil;
    _linearCompositeScreenPipeline = nil;
    _linearCompTexture = nil;
    for (int r = 0; r < ZR_CPU_VID_RING; ++r) {
      for (int s = 0; s < ZR_CPU_VID_SLOTS; ++s) {
        _cpuVidTex0[r][s] = nil;
        _cpuVidTex1[r][s] = nil;
      }
    }
  }
  if (_device != dev || _pixelFormat != fmt) {
    _tileTexture = nil;
    _tileWidth = 0;
    _tileHeight = 0;
  }
  if (_fullWidth != w || _fullHeight != h) {
    _linearCompTexture = nil;
  }
  _device = dev;
  _pixelFormat = fmt;
  _backingTexture = tex;
  _fullWidth = w;
  _fullHeight = h;
  _backingValid = NO;
  return YES;
}

- (BOOL)ensureLinearCompForDevice:(id<MTLDevice>)dev width:(int)w height:(int)h {
  if (dev == nil || w <= 0 || h <= 0) return NO;
  if (_linearCompTexture != nil && _linearCompTexture.device == dev &&
      (int)_linearCompTexture.width == w && (int)_linearCompTexture.height == h) {
    return YES;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                         width:(NSUInteger)w
                                                        height:(NSUInteger)h
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  desc.storageMode = MTLStorageModePrivate;
  _linearCompTexture = [dev newTextureWithDescriptor:desc];
  return _linearCompTexture != nil;
}

- (BOOL)ensureTileForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h {
  if (dev == nil || w <= 0 || h <= 0) return NO;
  int wantW = (w + 63) & ~63;
  int wantH = (h + 63) & ~63;
  int64_t wantArea = (int64_t)wantW * (int64_t)wantH;
  if (_tileTexture != nil && _device == dev && _tileTexture.pixelFormat == fmt &&
      _tileWidth >= wantW && _tileHeight >= wantH &&
      (int64_t)_tileWidth * (int64_t)_tileHeight <= 512LL * 512LL) {
    return YES;
  }
  int allocW = wantW;
  int allocH = wantH;
  if (wantArea <= 512LL * 512LL &&
      _tileTexture != nil && _device == dev && _tileTexture.pixelFormat == fmt &&
      (int64_t)_tileWidth * (int64_t)_tileHeight <= 512LL * 512LL) {
    if (_tileWidth > allocW) allocW = _tileWidth;
    if (_tileHeight > allocH) allocH = _tileHeight;
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                         width:(NSUInteger)allocW
                                                        height:(NSUInteger)allocH
                                                     mipmapped:NO];
  desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  desc.storageMode = MTLStorageModePrivate;
  id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
  if (tex == nil) return NO;
  _tileTexture = tex;
  _tileWidth = allocW;
  _tileHeight = allocH;
  return YES;
}

static id<MTLRenderPipelineState> zrBuildCompositePsoMode(id<MTLDevice> dev, MTLPixelFormat fmt, int blend_mode) {
  NSError* err = nil;
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  id<MTLLibrary> lib = [dev newLibraryWithSource:kZrCompositorMslSource options:opts error:&err];
  if (lib == nil) return nil;
  id<MTLFunction> vs = [lib newFunctionWithName:@"zrQuadVS"];
  id<MTLFunction> fs = [lib newFunctionWithName:@"zrQuadFS"];
  if (vs == nil || fs == nil) return nil;

  MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
  pdesc.vertexFunction = vs;
  pdesc.fragmentFunction = fs;
  MTLRenderPipelineColorAttachmentDescriptor* att = pdesc.colorAttachments[0];
  att.pixelFormat = fmt;
  att.blendingEnabled = YES;
  att.rgbBlendOperation = MTLBlendOperationAdd;
  att.alphaBlendOperation = MTLBlendOperationAdd;
  if (blend_mode == 1) {
    // Plus (Additive)
    att.sourceRGBBlendFactor = MTLBlendFactorOne;
    att.destinationRGBBlendFactor = MTLBlendFactorOne;
    att.sourceAlphaBlendFactor = MTLBlendFactorOne;
    att.destinationAlphaBlendFactor = MTLBlendFactorOne;
  } else if (blend_mode == 2) {
    // Screen
    att.sourceRGBBlendFactor = MTLBlendFactorOne;
    att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
    att.sourceAlphaBlendFactor = MTLBlendFactorOne;
    att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  } else {
    // Premultiplied SrcOver
    att.sourceRGBBlendFactor = MTLBlendFactorOne;
    att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    att.sourceAlphaBlendFactor = MTLBlendFactorOne;
    att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  }
  return [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
}

- (BOOL)ensurePipelineForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt {
  if (dev == nil) return NO;
  if (_compositePipeline != nil && _compositePlusPipeline != nil && _compositeScreenPipeline != nil &&
      _device == dev && _pipelineFormat == fmt && _linearSampler != nil && _nearestSampler != nil) {
    return YES;
  }
  id<MTLRenderPipelineState> pso = zrBuildCompositePsoMode(dev, fmt, 0);
  id<MTLRenderPipelineState> psoPlus = zrBuildCompositePsoMode(dev, fmt, 1);
  id<MTLRenderPipelineState> psoScreen = zrBuildCompositePsoMode(dev, fmt, 2);
  if (pso == nil || psoPlus == nil || psoScreen == nil) return NO;

  if (_linearSampler == nil || _nearestSampler == nil) {
    MTLSamplerDescriptor* sdesc = [[MTLSamplerDescriptor alloc] init];
    sdesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.minFilter = MTLSamplerMinMagFilterLinear;
    sdesc.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> lin = [dev newSamplerStateWithDescriptor:sdesc];

    sdesc.minFilter = MTLSamplerMinMagFilterNearest;
    sdesc.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> near = [dev newSamplerStateWithDescriptor:sdesc];
    if (lin == nil || near == nil) return NO;
    _linearSampler = lin;
    _nearestSampler = near;
  }

  _compositePipeline = pso;
  _compositePlusPipeline = psoPlus;
  _compositeScreenPipeline = psoScreen;
  _pipelineFormat = fmt;
  return YES;
}

- (BOOL)ensureLinearPipelineForDevice:(id<MTLDevice>)dev {
  if (dev == nil) return NO;
  if (_linearCompositePipeline != nil && _linearCompositePlusPipeline != nil &&
      _linearCompositeScreenPipeline != nil && _device == dev) {
    return YES;
  }
  _linearCompositePipeline = zrBuildCompositePsoMode(dev, MTLPixelFormatRGBA16Float, 0);
  _linearCompositePlusPipeline = zrBuildCompositePsoMode(dev, MTLPixelFormatRGBA16Float, 1);
  _linearCompositeScreenPipeline = zrBuildCompositePsoMode(dev, MTLPixelFormatRGBA16Float, 2);
  return _linearCompositePipeline != nil && _linearCompositePlusPipeline != nil &&
         _linearCompositeScreenPipeline != nil;
}

static id<MTLTexture> zrEnsureCpuTex(id<MTLDevice> dev,
                                     id<MTLTexture> __strong* slot,
                                     MTLPixelFormat fmt,
                                     NSUInteger w,
                                     NSUInteger h) {
  if (slot != NULL) {
    id<MTLTexture> cur = *slot;
    if (cur != nil && cur.device == dev && cur.pixelFormat == fmt && cur.width == w && cur.height == h) {
      return cur;
    }
  }
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
  desc.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
  if (slot != NULL && tex != nil) *slot = tex;
  return tex;
}

#define ZR_IOSURFACE_CACHE_CAP 32
#define ZR_IOSURFACE_CACHE_MAX_PER_STREAM 4
#define ZR_IOSURFACE_CACHE_IDLE_TTL_NS 500000000ULL

typedef struct ZrIosurfaceCacheMeta {
  BOOL occupied;
  uint64_t device_registry_id;
  uint64_t stream_id;
  uint64_t buffer_key;
  uint32_t width;
  uint32_t height;
  int format;
  int32_t mode;
  uint64_t last_hit_ns;
  uint64_t last_hit_seq;
} ZrIosurfaceCacheMeta;

typedef struct ZrPinnedIosurfaces {
  IOSurfaceRef surfs[ZR_MAX_VIDEO_QUADS];
  int count;
} ZrPinnedIosurfaces;

static os_unfair_lock gZrIosCacheLock = OS_UNFAIR_LOCK_INIT;
static ZrIosurfaceCacheMeta gZrIosCacheMeta[ZR_IOSURFACE_CACHE_CAP];
static id<MTLTexture> gZrIosCacheTex0[ZR_IOSURFACE_CACHE_CAP];
static id<MTLTexture> gZrIosCacheTex1[ZR_IOSURFACE_CACHE_CAP];
static atomic_uint gZrIosCacheCount = 0;
static atomic_uint_fast64_t gZrIosCacheCreatedCount = 0;
static uint64_t gZrIosCacheHitSeq = 0;

static dispatch_group_t zrInFlightIosPinGroup(void) {
  static dispatch_once_t once;
  static dispatch_group_t group = nil;
  dispatch_once(&once, ^{
    group = dispatch_group_create();
  });
  return group;
}

static uint64_t zrMonotonicNowNs(void) {
  uint64_t ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  return ns != 0 ? ns : 1ULL;
}

// Keep textures alive outside the spin lock while decrementing ARC refs.
static void zrIosCacheClearSlotLocked(int idx,
                                      id<MTLTexture> __strong* outRel,
                                      int* outRelCount,
                                      int maxRel) {
  if (!gZrIosCacheMeta[idx].occupied) return;
  if (gZrIosCacheTex0[idx] != nil && *outRelCount < maxRel) {
    outRel[(*outRelCount)++] = gZrIosCacheTex0[idx];
  }
  if (gZrIosCacheTex1[idx] != nil && gZrIosCacheTex1[idx] != gZrIosCacheTex0[idx] &&
      *outRelCount < maxRel) {
    outRel[(*outRelCount)++] = gZrIosCacheTex1[idx];
  }
  gZrIosCacheTex0[idx] = nil;
  gZrIosCacheTex1[idx] = nil;
  memset(&gZrIosCacheMeta[idx], 0, sizeof(gZrIosCacheMeta[idx]));
  atomic_fetch_sub_explicit(&gZrIosCacheCount, 1u, memory_order_release);
}

void zrMetalIosurfaceCacheEvictStream(uint64_t stream_id) {
  if (stream_id == 0 || atomic_load_explicit(&gZrIosCacheCount, memory_order_acquire) == 0) {
    return;
  }
  @autoreleasepool {
    id<MTLTexture> toRelease[ZR_IOSURFACE_CACHE_CAP * 2];
    int relCount = 0;
    os_unfair_lock_lock(&gZrIosCacheLock);
    for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
      if (gZrIosCacheMeta[i].occupied && gZrIosCacheMeta[i].stream_id == stream_id) {
        zrIosCacheClearSlotLocked(i, toRelease, &relCount, ZR_IOSURFACE_CACHE_CAP * 2);
      }
    }
    os_unfair_lock_unlock(&gZrIosCacheLock);
    for (int i = 0; i < relCount; ++i) {
      toRelease[i] = nil;
    }
  }
}

void zrMetalIosurfaceCacheSweep(uint64_t now_ns, ZrMetalStreamAliveFn is_alive_fn, void* ctx) {
  if (atomic_load_explicit(&gZrIosCacheCount, memory_order_acquire) == 0) return;
  uint64_t now = (now_ns != 0) ? now_ns : zrMonotonicNowNs();
  @autoreleasepool {
    id<MTLTexture> toRelease[ZR_IOSURFACE_CACHE_CAP * 2];
    int relCount = 0;
    uint64_t uniqueStreams[ZR_IOSURFACE_CACHE_CAP];
    int streamCount = 0;

    os_unfair_lock_lock(&gZrIosCacheLock);
    for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
      if (!gZrIosCacheMeta[i].occupied) continue;
      uint64_t lastHit = gZrIosCacheMeta[i].last_hit_ns;
      if (now > lastHit && (now - lastHit) > ZR_IOSURFACE_CACHE_IDLE_TTL_NS) {
        zrIosCacheClearSlotLocked(i, toRelease, &relCount, ZR_IOSURFACE_CACHE_CAP * 2);
        continue;
      }
      uint64_t sid = gZrIosCacheMeta[i].stream_id;
      if (is_alive_fn != NULL && sid != 0) {
        BOOL seen = NO;
        for (int k = 0; k < streamCount; ++k) {
          if (uniqueStreams[k] == sid) {
            seen = YES;
            break;
          }
        }
        if (!seen && streamCount < ZR_IOSURFACE_CACHE_CAP) {
          uniqueStreams[streamCount++] = sid;
        }
      }
    }
    os_unfair_lock_unlock(&gZrIosCacheLock);

    for (int i = 0; i < relCount; ++i) {
      toRelease[i] = nil;
    }

    if (is_alive_fn != NULL && streamCount > 0) {
      uint64_t deadStreams[ZR_IOSURFACE_CACHE_CAP];
      int deadCount = 0;
      for (int k = 0; k < streamCount; ++k) {
        if (is_alive_fn(ctx, uniqueStreams[k]) == 0) {
          deadStreams[deadCount++] = uniqueStreams[k];
        }
      }
      if (deadCount > 0) {
        relCount = 0;
        os_unfair_lock_lock(&gZrIosCacheLock);
        for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
          if (!gZrIosCacheMeta[i].occupied) continue;
          uint64_t sid = gZrIosCacheMeta[i].stream_id;
          for (int d = 0; d < deadCount; ++d) {
            if (sid == deadStreams[d]) {
              zrIosCacheClearSlotLocked(i, toRelease, &relCount, ZR_IOSURFACE_CACHE_CAP * 2);
              break;
            }
          }
        }
        os_unfair_lock_unlock(&gZrIosCacheLock);
        for (int i = 0; i < relCount; ++i) {
          toRelease[i] = nil;
        }
      }
    }
  }
}

void zrMetalIosurfaceCacheReset(void) {
  @autoreleasepool {
    id<MTLTexture> toRelease[ZR_IOSURFACE_CACHE_CAP * 2];
    int relCount = 0;
    os_unfair_lock_lock(&gZrIosCacheLock);
    for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
      if (gZrIosCacheMeta[i].occupied) {
        zrIosCacheClearSlotLocked(i, toRelease, &relCount, ZR_IOSURFACE_CACHE_CAP * 2);
      }
    }
    gZrIosCacheHitSeq = 0;
    os_unfair_lock_unlock(&gZrIosCacheLock);
    atomic_store_explicit(&gZrIosCacheCreatedCount, 0, memory_order_release);
    for (int i = 0; i < relCount; ++i) {
      toRelease[i] = nil;
    }
  }
}

uint64_t zrMetalIosurfaceCacheCreatedCount(void) {
  return (uint64_t)atomic_load_explicit(&gZrIosCacheCreatedCount, memory_order_acquire);
}

uint32_t zrMetalIosurfaceCacheEntryCount(void) {
  return (uint32_t)atomic_load_explicit(&gZrIosCacheCount, memory_order_acquire);
}

static BOOL zrIosCacheLookup(uint64_t devId,
                             uint64_t streamId,
                             uint64_t bufferKey,
                             uint32_t w,
                             uint32_t h,
                             int format,
                             uint64_t nowNs,
                             id<MTLTexture> __strong* outTex0,
                             id<MTLTexture> __strong* outTex1,
                             int32_t* outMode) {
  id<MTLTexture> toRelease[ZR_IOSURFACE_CACHE_CAP * 2];
  int relCount = 0;
  id<MTLTexture> hit0 = nil;
  id<MTLTexture> hit1 = nil;
  int32_t hitMode = 0;

  os_unfair_lock_lock(&gZrIosCacheLock);
  for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
    if (!gZrIosCacheMeta[i].occupied) continue;
    ZrIosurfaceCacheMeta* m = &gZrIosCacheMeta[i];
    if (streamId != 0 && m->stream_id == streamId &&
        (m->device_registry_id != devId || m->width != w || m->height != h || m->format != format)) {
      zrIosCacheClearSlotLocked(i, toRelease, &relCount, ZR_IOSURFACE_CACHE_CAP * 2);
      continue;
    }
    if (hit0 == nil && m->device_registry_id == devId && m->stream_id == streamId &&
        m->buffer_key == bufferKey && m->width == w && m->height == h && m->format == format) {
      m->last_hit_ns = nowNs;
      m->last_hit_seq = ++gZrIosCacheHitSeq;
      hit0 = gZrIosCacheTex0[i];
      hit1 = gZrIosCacheTex1[i];
      hitMode = m->mode;
    }
  }
  os_unfair_lock_unlock(&gZrIosCacheLock);

  for (int i = 0; i < relCount; ++i) {
    toRelease[i] = nil;
  }
  if (hit0 != nil && hit1 != nil) {
    *outTex0 = hit0;
    *outTex1 = hit1;
    *outMode = hitMode;
    return YES;
  }
  return NO;
}

static void zrIosCacheInsert(uint64_t devId,
                             uint64_t streamId,
                             uint64_t bufferKey,
                             uint32_t w,
                             uint32_t h,
                             int format,
                             int32_t mode,
                             uint64_t nowNs,
                             id<MTLTexture> tex0,
                             id<MTLTexture> tex1) {
  id<MTLTexture> toRelease[4];
  int relCount = 0;

  os_unfair_lock_lock(&gZrIosCacheLock);
  int target = -1;
  int emptySlot = -1;
  int streamCount = 0;
  int streamOldest = -1;
  int globalOldest = -1;

  for (int i = 0; i < ZR_IOSURFACE_CACHE_CAP; ++i) {
    if (!gZrIosCacheMeta[i].occupied) {
      if (emptySlot < 0) emptySlot = i;
      continue;
    }
    ZrIosurfaceCacheMeta* m = &gZrIosCacheMeta[i];
    if (m->device_registry_id == devId && m->stream_id == streamId &&
        m->buffer_key == bufferKey && m->width == w && m->height == h && m->format == format) {
      target = i;
      break;
    }
    if (globalOldest < 0 ||
        m->last_hit_ns < gZrIosCacheMeta[globalOldest].last_hit_ns ||
        (m->last_hit_ns == gZrIosCacheMeta[globalOldest].last_hit_ns &&
         m->last_hit_seq < gZrIosCacheMeta[globalOldest].last_hit_seq)) {
      globalOldest = i;
    }
    if (streamId != 0 && m->stream_id == streamId) {
      streamCount += 1;
      if (streamOldest < 0 ||
          m->last_hit_ns < gZrIosCacheMeta[streamOldest].last_hit_ns ||
          (m->last_hit_ns == gZrIosCacheMeta[streamOldest].last_hit_ns &&
           m->last_hit_seq < gZrIosCacheMeta[streamOldest].last_hit_seq)) {
        streamOldest = i;
      }
    }
  }

  if (target < 0) {
    if (streamId != 0 && streamCount >= ZR_IOSURFACE_CACHE_MAX_PER_STREAM && streamOldest >= 0) {
      target = streamOldest;
    } else if (emptySlot >= 0) {
      target = emptySlot;
    } else {
      target = (globalOldest >= 0) ? globalOldest : 0;
    }
  }

  if (gZrIosCacheMeta[target].occupied) {
    zrIosCacheClearSlotLocked(target, toRelease, &relCount, 4);
  }
  gZrIosCacheMeta[target] = (ZrIosurfaceCacheMeta){
      .occupied = YES,
      .device_registry_id = devId,
      .stream_id = streamId,
      .buffer_key = bufferKey,
      .width = w,
      .height = h,
      .format = format,
      .mode = mode,
      .last_hit_ns = nowNs,
      .last_hit_seq = ++gZrIosCacheHitSeq,
  };
  gZrIosCacheTex0[target] = tex0;
  gZrIosCacheTex1[target] = tex1;
  atomic_fetch_add_explicit(&gZrIosCacheCount, 1u, memory_order_release);
  os_unfair_lock_unlock(&gZrIosCacheLock);

  for (int i = 0; i < relCount; ++i) {
    toRelease[i] = nil;
  }
}

static void zrPinInFlightIosurfaces(id<MTLCommandBuffer> cb, const ZrPinnedIosurfaces* pinned) {
  if (cb == nil || pinned == NULL || pinned->count <= 0) return;
  ZrPinnedIosurfaces captured = *pinned;
  dispatch_group_t group = zrInFlightIosPinGroup();
  for (int i = 0; i < captured.count; ++i) {
    // Retain alongside useCount so completedHandler never touches a released IOSurface.
    CFRetain(captured.surfs[i]);
    IOSurfaceIncrementUseCount(captured.surfs[i]);
  }
  dispatch_group_enter(group);
  [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> completedCb) {
    for (int i = 0; i < captured.count; ++i) {
      IOSurfaceDecrementUseCount(captured.surfs[i]);
      CFRelease(captured.surfs[i]);
    }
    dispatch_group_leave(group);
  }];
}

static BOOL zrBindQuadTextures(id<MTLDevice> dev,
                               const ZrMetalVideoQuad* q,
                               id<MTLTexture> __strong* cache0,
                               id<MTLTexture> __strong* cache1,
                               id<MTLTexture> __strong* outTex0,
                               id<MTLTexture> __strong* outTex1,
                               int32_t* outMode) {
  if (q->iosurface != NULL) {
    IOSurfaceRef surf = (IOSurfaceRef)q->iosurface;
    BOOL isBiplanar =
        ((q->format == ZR_FMT_NV12 || q->format == ZR_FMT_P010) && IOSurfaceGetPlaneCount(surf) >= 2);
    size_t w0 = isBiplanar ? IOSurfaceGetWidthOfPlane(surf, 0) : IOSurfaceGetWidth(surf);
    size_t h0 = isBiplanar ? IOSurfaceGetHeightOfPlane(surf, 0) : IOSurfaceGetHeight(surf);
    size_t uvW = isBiplanar ? IOSurfaceGetWidthOfPlane(surf, 1) : 0;
    size_t uvH = isBiplanar ? IOSurfaceGetHeightOfPlane(surf, 1) : 0;
    if (w0 == 0 || h0 == 0 || (isBiplanar && (uvW == 0 || uvH == 0))) return NO;

    uint64_t devId = dev.registryID;
    uint64_t nowNs = (q->now_ns != 0) ? q->now_ns : zrMonotonicNowNs();
    uint64_t surfId = (uint64_t)IOSurfaceGetID(surf);
    // Reject mismatched keys so a cached texture can never alias a different IOSurface than outPinned protects.
    uint64_t cacheKey = (q->buffer_key != 0 && surfId != 0 && q->buffer_key == surfId) ? surfId : 0;
    if (cacheKey == 0) {
      if (q->stream_id != 0) {
        zrMetalIosurfaceCacheEvictStream(q->stream_id);
      }
    } else if (zrIosCacheLookup(devId,
                                q->stream_id,
                                cacheKey,
                                (uint32_t)w0,
                                (uint32_t)h0,
                                q->format,
                                nowNs,
                                outTex0,
                                outTex1,
                                outMode)) {
      return YES;
    }

    id<MTLTexture> t0 = nil;
    id<MTLTexture> t1 = nil;
    int32_t mode = 0;
    if (isBiplanar) {
      BOOL isP010 = (q->format == ZR_FMT_P010);
      MTLTextureDescriptor* yDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(isP010 ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm)
                                                             width:w0
                                                            height:h0
                                                         mipmapped:NO];
      yDesc.usage = MTLTextureUsageShaderRead;
      MTLTextureDescriptor* uvDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(isP010 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm)
                                                             width:uvW
                                                            height:uvH
                                                         mipmapped:NO];
      uvDesc.usage = MTLTextureUsageShaderRead;

      t0 = [dev newTextureWithDescriptor:yDesc iosurface:surf plane:0];
      t1 = [dev newTextureWithDescriptor:uvDesc iosurface:surf plane:1];
      if (t0 == nil || t1 == nil) return NO;
      atomic_fetch_add_explicit(&gZrIosCacheCreatedCount, 2, memory_order_relaxed);
      mode = isP010 ? 3 : 1;
    } else {
      MTLPixelFormat mfmt = MTLPixelFormatBGRA8Unorm;
      if (q->format == ZR_FMT_RGBA8) {
        mfmt = MTLPixelFormatRGBA8Unorm;
      } else if (q->format == ZR_FMT_RGBA16F) {
        mfmt = MTLPixelFormatRGBA16Float;
      }
      MTLTextureDescriptor* desc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mfmt
                                                             width:w0
                                                            height:h0
                                                         mipmapped:NO];
      desc.usage = MTLTextureUsageShaderRead;
      t0 = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
      if (t0 == nil) return NO;
      atomic_fetch_add_explicit(&gZrIosCacheCreatedCount, 1, memory_order_relaxed);
      t1 = t0;
      mode = 0;
    }

    if (cacheKey != 0) {
      zrIosCacheInsert(devId,
                       q->stream_id,
                       cacheKey,
                       (uint32_t)w0,
                       (uint32_t)h0,
                       q->format,
                       mode,
                       nowNs,
                       t0,
                       t1);
    }
    *outTex0 = t0;
    *outTex1 = t1;
    *outMode = mode;
    return YES;
  }

  if (q->stream_id != 0) {
    zrMetalIosurfaceCacheEvictStream(q->stream_id);
  }
  if (q->cpu_plane0 == NULL || q->tex_w == 0 || q->tex_h == 0) return NO;
  if (q->format == ZR_FMT_NV12 || q->format == ZR_FMT_P010) {
    if (q->cpu_plane1 == NULL || q->tex_w < 2 || q->tex_h < 2) return NO;
    BOOL isP010 = (q->format == ZR_FMT_P010);
    NSUInteger yW = (NSUInteger)q->tex_w;
    NSUInteger yH = (NSUInteger)q->tex_h;
    NSUInteger uvW = (yW + 1) / 2;
    NSUInteger uvH = (yH + 1) / 2;

    id<MTLTexture> yTex = zrEnsureCpuTex(
        dev, cache0, isP010 ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm, yW, yH);
    id<MTLTexture> uvTex = zrEnsureCpuTex(
        dev, cache1, isP010 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm, uvW, uvH);
    if (yTex == nil || uvTex == nil) return NO;

    NSUInteger minS0 = isP010 ? (yW * 2u) : yW;
    NSUInteger minS1 = isP010 ? (uvW * 4u) : (uvW * 2u);
    NSUInteger s0 = q->stride0 >= minS0 ? (NSUInteger)q->stride0 : minS0;
    NSUInteger s1 = q->stride1 >= minS1 ? (NSUInteger)q->stride1 : minS1;
    [yTex replaceRegion:MTLRegionMake2D(0, 0, yW, yH)
            mipmapLevel:0
              withBytes:q->cpu_plane0
            bytesPerRow:s0];
    [uvTex replaceRegion:MTLRegionMake2D(0, 0, uvW, uvH)
             mipmapLevel:0
               withBytes:q->cpu_plane1
             bytesPerRow:s1];
    *outTex0 = yTex;
    *outTex1 = uvTex;
    *outMode = isP010 ? 3 : 1;
    return YES;
  }

  NSUInteger w = (NSUInteger)q->tex_w;
  NSUInteger h = (NSUInteger)q->tex_h;
  MTLPixelFormat mfmt = MTLPixelFormatRGBA8Unorm;
  NSUInteger minBpr = w * 4u;
  if (q->format == ZR_FMT_BGRA8) {
    mfmt = MTLPixelFormatBGRA8Unorm;
  } else if (q->format == ZR_FMT_RGBA16F) {
    mfmt = MTLPixelFormatRGBA16Float;
    minBpr = w * 8u;
  }
  id<MTLTexture> tex = zrEnsureCpuTex(dev, cache0, mfmt, w, h);
  if (tex == nil) return NO;
  NSUInteger s0 = q->stride0 >= minBpr ? (NSUInteger)q->stride0 : minBpr;
  [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
         mipmapLevel:0
           withBytes:q->cpu_plane0
         bytesPerRow:s0];
  *outTex0 = tex;
  *outTex1 = tex;
  *outMode = 0;
  return YES;
}

- (void)encodeQuadsAndUiPass:(id<MTLRenderCommandEncoder>)enc
                         pso:(id<MTLRenderPipelineState>)pso
                         dev:(id<MTLDevice>)dev
                       quads:(const ZrMetalVideoQuad*)quads
                   quadCount:(int)quadCount
              forceLinearDst:(BOOL)forceLinearDst
                       uiTex:(id<MTLTexture>)uiTex
                  uiIsLinear:(BOOL)uiIsLinear
               uiDstTransfer:(int)uiDstTransfer
                   outPinned:(ZrPinnedIosurfaces*)outPinned {
  [enc setRenderPipelineState:pso];
  MTLViewport vp = {0.0, 0.0, (double)_fullWidth, (double)_fullHeight, 0.0, 1.0};
  [enc setViewport:vp];

  int n = (quads != NULL && quadCount > 0)
              ? (quadCount > ZR_MAX_VIDEO_QUADS ? ZR_MAX_VIDEO_QUADS : quadCount)
              : 0;
  int vidRing = 0;
  if (n > 0) {
    vidRing = _cpuVidRingIdx;
    _cpuVidRingIdx = (_cpuVidRingIdx + 1) % ZR_CPU_VID_RING;
  }
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      [enc setRenderPipelineState:pso];
      ZrShaderQuadParams uiP;
      memset(&uiP, 0, sizeof(uiP));
      uiP.viewport[0] = (float)_fullWidth;
      uiP.viewport[1] = (float)_fullHeight;
      uiP.sdr_white_nits = _sdrWhiteNits > 1.0f ? _sdrWhiteNits : 203.0f;
      uiP.max_headroom = _maxHeadroom > 0.01f ? _maxHeadroom : 1.0f;
      uiP.dst_rect[0] = 0.0f;
      uiP.dst_rect[1] = 0.0f;
      uiP.dst_rect[2] = (float)_fullWidth;
      uiP.dst_rect[3] = (float)_fullHeight;
      uiP.mode = 2;
      uiP.dst_transfer = uiDstTransfer;
      uiP.backing_is_linear = uiIsLinear ? 1 : 0;

      [enc setVertexBytes:&uiP length:sizeof(uiP) atIndex:0];
      [enc setFragmentBytes:&uiP length:sizeof(uiP) atIndex:0];
      [enc setFragmentTexture:uiTex atIndex:0];
      [enc setFragmentTexture:uiTex atIndex:1];
      [enc setFragmentSamplerState:_nearestSampler atIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    for (int i = 0; i < n; ++i) {
      const ZrMetalVideoQuad* q = &quads[i];
      if ((pass == 0 && q->is_overlay != 0) || (pass == 1 && q->is_overlay == 0)) continue;
      if (q->dst_w <= 0.0f || q->dst_h <= 0.0f || q->clip_w <= 0.0f || q->clip_h <= 0.0f) continue;

      id<MTLTexture> t0 = nil;
      id<MTLTexture> t1 = nil;
      int32_t mode = 0;
      id<MTLTexture> __strong* c0 = (i < ZR_CPU_VID_SLOTS) ? &_cpuVidTex0[vidRing][i] : NULL;
      id<MTLTexture> __strong* c1 = (i < ZR_CPU_VID_SLOTS) ? &_cpuVidTex1[vidRing][i] : NULL;
      if (!zrBindQuadTextures(dev, q, c0, c1, &t0, &t1, &mode)) continue;
      if (q->iosurface != NULL && outPinned != NULL) {
        IOSurfaceRef surf = (IOSurfaceRef)q->iosurface;
        BOOL seen = NO;
        for (int k = 0; k < outPinned->count; ++k) {
          if (outPinned->surfs[k] == surf) {
            seen = YES;
            break;
          }
        }
        if (!seen && outPinned->count < ZR_MAX_VIDEO_QUADS) {
          outPinned->surfs[outPinned->count++] = surf;
        }
      }

      if (pass == 1) {
        id<MTLRenderPipelineState> overlayPso = pso;
        if (q->blend_mode == 1) {
          overlayPso = forceLinearDst ? _linearCompositePlusPipeline : _compositePlusPipeline;
        } else if (q->blend_mode == 2) {
          overlayPso = forceLinearDst ? _linearCompositeScreenPipeline : _compositeScreenPipeline;
        }
        [enc setRenderPipelineState:(overlayPso != nil ? overlayPso : pso)];
      }

      ZrShaderQuadParams p;
      memset(&p, 0, sizeof(p));
      p.viewport[0] = (float)_fullWidth;
      p.viewport[1] = (float)_fullHeight;
      p.sdr_white_nits = q->sdr_white_nits > 1.0f ? q->sdr_white_nits : 203.0f;
      p.max_headroom = q->max_headroom > 0.01f ? q->max_headroom : 1.0f;
      p.dst_rect[0] = q->dst_x;
      p.dst_rect[1] = q->dst_y;
      p.dst_rect[2] = q->dst_w;
      p.dst_rect[3] = q->dst_h;
      p.clip_rect[0] = q->clip_x;
      p.clip_rect[1] = q->clip_y;
      p.clip_rect[2] = q->clip_w;
      p.clip_rect[3] = q->clip_h;
      memcpy(p.radii, q->radii, sizeof(p.radii));
      p.mode = mode;
      p.color_matrix = q->color_matrix;
      p.full_range = q->full_range;
      p.rotation = q->rotation;
      p.mirror_x = q->mirror_x;
      p.src_primaries = q->src_primaries;
      p.src_transfer = q->src_transfer;
      p.dst_primaries = q->dst_primaries;
      p.dst_transfer = forceLinearDst ? 1 : q->dst_transfer;
      p.alpha_layout = q->alpha_layout;
      memcpy(p.rgb_rect, q->rgb_rect, sizeof(p.rgb_rect));
      memcpy(p.alpha_rect, q->alpha_rect, sizeof(p.alpha_rect));

      [enc setVertexBytes:&p length:sizeof(p) atIndex:0];
      [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
      [enc setFragmentTexture:t0 atIndex:0];
      [enc setFragmentTexture:t1 atIndex:1];
      [enc setFragmentSamplerState:(q->sampling_nearest ? _nearestSampler : _linearSampler)
                           atIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
  }
}

- (BOOL)encodeVideoAndBackingComposite:(id<MTLCommandBuffer>)cb
                                dstTex:(id<MTLTexture>)dstTex
                                 quads:(const ZrMetalVideoQuad*)quads
                             quadCount:(int)quadCount {
  if (cb == nil || dstTex == nil || _backingTexture == nil || !_backingValid) return NO;
  if (![self ensurePipelineForDevice:dstTex.device format:dstTex.pixelFormat]) return NO;

  ZrPinnedIosurfaces pinned;
  pinned.count = 0;
  BOOL hasQuads = (quads != NULL && quadCount > 0);
  BOOL twoStepLinear = hasQuads && (_backingLinearMode != 0) && (_dstTransfer != 1);

  if (twoStepLinear) {
    if (![self ensureLinearCompForDevice:dstTex.device width:_fullWidth height:_fullHeight]) return NO;
    if (![self ensureLinearPipelineForDevice:dstTex.device]) return NO;

    MTLRenderPassDescriptor* rpLin = [MTLRenderPassDescriptor renderPassDescriptor];
    rpLin.colorAttachments[0].texture = _linearCompTexture;
    rpLin.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpLin.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpLin.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> encLin = [cb renderCommandEncoderWithDescriptor:rpLin];
    if (encLin == nil) return NO;
    [self encodeQuadsAndUiPass:encLin
                           pso:_linearCompositePipeline
                           dev:dstTex.device
                         quads:quads
                     quadCount:quadCount
                forceLinearDst:YES
                         uiTex:_backingTexture
                    uiIsLinear:YES
                 uiDstTransfer:1
                     outPinned:&pinned];
    [encLin endEncoding];

    MTLRenderPassDescriptor* rpOut = [MTLRenderPassDescriptor renderPassDescriptor];
    rpOut.colorAttachments[0].texture = dstTex;
    rpOut.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpOut.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpOut.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> encOut = [cb renderCommandEncoderWithDescriptor:rpOut];
    if (encOut == nil) return NO;
    [self encodeQuadsAndUiPass:encOut
                           pso:_compositePipeline
                           dev:dstTex.device
                         quads:NULL
                     quadCount:0
                forceLinearDst:NO
                         uiTex:_linearCompTexture
                    uiIsLinear:YES
                 uiDstTransfer:_dstTransfer
                     outPinned:NULL];
    [encOut endEncoding];
    zrPinInFlightIosurfaces(cb, &pinned);
    return YES;
  }

  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = dstTex;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

  id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
  if (enc == nil) return NO;

  [self encodeQuadsAndUiPass:enc
                         pso:_compositePipeline
                         dev:dstTex.device
                       quads:quads
                   quadCount:quadCount
              forceLinearDst:NO
                       uiTex:_backingTexture
                  uiIsLinear:(_backingLinearMode != 0)
               uiDstTransfer:_dstTransfer
                   outPinned:&pinned];
  [enc endEncoding];
  zrPinInFlightIosurfaces(cb, &pinned);
  return YES;
}

@end

@interface ZrMetalPresentDrawable : NSObject <FlutterMetalDrawable>
@property(nonatomic, strong, readonly) id<MTLTexture> texture;
@property(nonatomic, strong, readonly) CAMetalLayer* layer;
@property(nonatomic, assign, readonly) NSUInteger drawableID;
@property(nonatomic, assign, readonly) CFTimeInterval presentedTime;
@property(nonatomic, strong) ZrMetalPartialBacking* backing;
@property(nonatomic, strong, nullable) CAMetalLayer* targetLayer;
@property(nonatomic, strong, nullable) ZrOffscreenMetalDrawable* testDestDrawable;
@property(nonatomic, strong, nullable) id<CAMetalDrawable> realDrawable;
@property(nonatomic, assign) BOOL isTile;
@property(nonatomic, assign) int fullW;
@property(nonatomic, assign) int fullH;
- (instancetype)initWithTexture:(id<MTLTexture>)tex;
- (void)setCopyRegions:(const ZrMetalCopyRegion*)regions count:(int)count;
- (void)setVideoQuads:(const ZrMetalVideoQuad*)quads count:(int)count;
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

@implementation ZrMetalPresentDrawable {
  ZrMetalCopyRegion _regions[ZR_MAX_PARTIAL_REGIONS];
  int _regionCount;
  ZrMetalVideoQuad _quads[ZR_MAX_VIDEO_QUADS];
  int _quadCount;
}

@synthesize texture = _texture;
@synthesize layer = _layer;
@synthesize drawableID = _drawableID;
@synthesize presentedTime = _presentedTime;

- (BOOL)conformsToProtocol:(Protocol*)aProtocol {
  return zrIsFlutterDrawableProtocol(aProtocol) || [super conformsToProtocol:aProtocol];
}

- (instancetype)initWithTexture:(id<MTLTexture>)tex {
  self = [super init];
  if (self) _texture = tex;
  return self;
}

- (void)setCopyRegions:(const ZrMetalCopyRegion*)regions count:(int)count {
  if (regions == NULL || count <= 0) {
    _regionCount = 0;
    return;
  }
  int n = count > ZR_MAX_PARTIAL_REGIONS ? ZR_MAX_PARTIAL_REGIONS : count;
  memcpy(_regions, regions, (size_t)n * sizeof(ZrMetalCopyRegion));
  _regionCount = n;
}

- (void)setVideoQuads:(const ZrMetalVideoQuad*)quads count:(int)count {
  if (quads == NULL || count <= 0) {
    _quadCount = 0;
    return;
  }
  int n = count > ZR_MAX_VIDEO_QUADS ? ZR_MAX_VIDEO_QUADS : count;
  memcpy(_quads, quads, (size_t)n * sizeof(ZrMetalVideoQuad));
  _quadCount = n;
}

- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer {
  if (commandBuffer == nil || _backing == nil || _backing.backingTexture == nil) return;

  id<MTLTexture> dstTex = nil;
  if (_targetLayer != nil) {
    id<CAMetalDrawable> real = [_targetLayer nextDrawable];
    if (real != nil && real.texture != nil &&
        (int)real.texture.width == _fullW && (int)real.texture.height == _fullH) {
      _realDrawable = real;
      dstTex = real.texture;
    }
  } else if (_testDestDrawable != nil) {
    _testDestDrawable.waitCommandBuffer = commandBuffer;
    if (_testDestDrawable.texture != nil &&
        (int)_testDestDrawable.texture.width == _fullW &&
        (int)_testDestDrawable.texture.height == _fullH) {
      dstTex = _testDestDrawable.texture;
    }
  }

  if (_isTile) {
    id<MTLTexture> tile = _backing.tileTexture;
    if (tile != nil && _regionCount > 0) {
      id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
      if (blit != nil) {
        int tw = (int)tile.width;
        int th = (int)tile.height;
        for (int i = 0; i < _regionCount; ++i) {
          ZrMetalCopyRegion r = _regions[i];
          if (r.copy_w > 0 && r.copy_h > 0 &&
              r.src_x >= 0 && r.src_y >= 0 && r.src_x + r.copy_w <= tw &&
              r.src_y + r.copy_h <= th &&
              r.dst_x >= 0 && r.dst_y >= 0 && r.dst_x + r.copy_w <= _fullW &&
              r.dst_y + r.copy_h <= _fullH) {
            [blit copyFromTexture:tile
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake((NSUInteger)r.src_x, (NSUInteger)r.src_y, 0)
                       sourceSize:MTLSizeMake((NSUInteger)r.copy_w, (NSUInteger)r.copy_h, 1)
                        toTexture:_backing.backingTexture
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake((NSUInteger)r.dst_x, (NSUInteger)r.dst_y, 0)];
          }
        }
        [blit endEncoding];
      }
      if ((int64_t)tile.width * (int64_t)tile.height > 512LL * 512LL) {
        _backing.tileTexture = nil;
        _backing.tileWidth = 0;
        _backing.tileHeight = 0;
      }
    }
  } else {
    _backing.backingValid = YES;
    if (_backing.tileTexture != nil) {
      _backing.tileTexture = nil;
      _backing.tileWidth = 0;
      _backing.tileHeight = 0;
    }
  }

  if (dstTex != nil && _backing.backingValid) {
    BOOL composited = NO;
    if (_quadCount > 0 || _backing.dstTransfer != 0 || _backing.backingTexture.pixelFormat != dstTex.pixelFormat) {
      composited = [_backing encodeVideoAndBackingComposite:commandBuffer
                                                     dstTex:dstTex
                                                      quads:_quads
                                                  quadCount:_quadCount];
    }
    if (!composited) {
      id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
      if (blit != nil) {
        [blit copyFromTexture:_backing.backingTexture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake((NSUInteger)_fullW, (NSUInteger)_fullH, 1)
                    toTexture:dstTex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
      }
    }
#if TARGET_OS_OSX
    if (_testDestDrawable != nil && dstTex.storageMode == MTLStorageModeManaged) {
      id<MTLBlitCommandEncoder> syncBlit = [commandBuffer blitCommandEncoder];
      if (syncBlit != nil) {
        [syncBlit synchronizeResource:dstTex];
        [syncBlit endEncoding];
      }
    }
#endif
  }
}

- (void)present {
  if (_realDrawable != nil) {
    [_realDrawable present];
    _realDrawable = nil;
  }
}
- (void)presentAtTime:(CFTimeInterval)presentationTime {
  if (_realDrawable != nil) {
    [_realDrawable presentAtTime:presentationTime];
    _realDrawable = nil;
  }
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration {
  if (_realDrawable != nil) {
    id target = _realDrawable;
    if ([target respondsToSelector:@selector(presentAfterMinimumDuration:)]) {
      [target presentAfterMinimumDuration:duration];
    } else {
      [target present];
    }
    _realDrawable = nil;
  }
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block {
  if (_realDrawable != nil && block != nil) {
    id target = _realDrawable;
    if ([target respondsToSelector:@selector(addPresentedHandler:)]) {
      [target addPresentedHandler:block];
    } else {
      block(self);
    }
  } else if (block != nil) {
    block(self);
  }
}
@end

// ---- Exported C ABI for Zig ------------------------------------------------

void* zrMetalPoolPush(void) {
  return objc_autoreleasePoolPush();
}

void zrMetalPoolPop(void* pool) {
  objc_autoreleasePoolPop(pool);
}

void* zrMetalOffscreenCreateWithFormat(int width, int height, int out_fmt) {
  void* result = NULL;
  @autoreleasepool {
    ZrOffscreenMetalDrawable* d =
        [[ZrOffscreenMetalDrawable alloc] initWithWidth:width height:height format:out_fmt];
    if (d != nil) result = (__bridge_retained void*)d;
  }
  return result;
}

void* zrMetalOffscreenCreate(int width, int height) {
  return zrMetalOffscreenCreateWithFormat(width, height, ZR_OUT_BGRA8);
}

void zrMetalOffscreenRelease(void* drawable_ptr) {
  if (drawable_ptr != NULL) CFRelease(drawable_ptr);
}

static BOOL zrWaitOffscreenCompleted(ZrOffscreenMetalDrawable* d, id<MTLTexture> tex) {
  id<MTLCommandBuffer> wait_cb = d.waitCommandBuffer;
  if (wait_cb != nil) {
    [wait_cb waitUntilCompleted];
    // Drain async completedHandler blocks so IOSurfaceDecrementUseCount finishes before readback returns.
    dispatch_group_wait(zrInFlightIosPinGroup(), dispatch_time(DISPATCH_TIME_NOW, 1000000000LL));
    if (wait_cb.status == MTLCommandBufferStatusError) {
      d.waitCommandBuffer = nil;
      return NO;
    }
    d.waitCommandBuffer = nil;
  } else {
    id<MTLCommandQueue> q = [tex.device newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
#if TARGET_OS_OSX
    if (tex.storageMode == MTLStorageModeManaged && cb != nil) {
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      if (blit != nil) {
        [blit synchronizeResource:tex];
        [blit endEncoding];
      }
    }
#endif
    [cb commit];
    [cb waitUntilCompleted];
  }
  return YES;
}

int zrMetalOffscreenReadRaw(void* drawable_ptr, uint8_t* out_bytes, int width, int height) {
  if (drawable_ptr == NULL || out_bytes == NULL || width <= 0 || height <= 0) return 0;
  int ok = 0;
  @autoreleasepool {
    ZrOffscreenMetalDrawable* d = (__bridge ZrOffscreenMetalDrawable*)drawable_ptr;
    id<MTLTexture> tex = d.texture;
    if (tex == nil || (int)tex.width != width || (int)tex.height != height) return 0;
    if (!zrWaitOffscreenCompleted(d, tex)) return 0;

    NSUInteger bpp = (tex.pixelFormat == MTLPixelFormatRGBA16Float) ? 8u : 4u;
    NSUInteger row_bytes = (NSUInteger)width * bpp;
    [tex getBytes:out_bytes
      bytesPerRow:row_bytes
       fromRegion:MTLRegionMake2D(0, 0, (NSUInteger)width, (NSUInteger)height)
      mipmapLevel:0];

    if (tex.pixelFormat == MTLPixelFormatBGRA8Unorm) {
      size_t total = (size_t)width * (size_t)height * 4u;
      for (size_t i = 0; i + 3 < total; i += 4) {
        uint8_t b = out_bytes[i];
        out_bytes[i] = out_bytes[i + 2];
        out_bytes[i + 2] = b;
      }
    } else if (tex.pixelFormat == MTLPixelFormatBGR10A2Unorm) {
      size_t px_count = (size_t)width * (size_t)height;
      uint32_t* words = (uint32_t*)out_bytes;
      for (size_t i = 0; i < px_count; ++i) {
        uint32_t w = words[i];
        uint32_t b10 = w & 0x3FFu;
        uint32_t g10 = (w >> 10) & 0x3FFu;
        uint32_t r10 = (w >> 20) & 0x3FFu;
        uint32_t a2 = (w >> 30) & 0x3u;
        words[i] = r10 | (g10 << 10) | (b10 << 20) | (a2 << 30);
      }
    }
    ok = 1;
  }
  return ok;
}

int zrMetalOffscreenReadRgba(void* drawable_ptr, uint8_t* out_rgba, int width, int height) {
  if (drawable_ptr == NULL || out_rgba == NULL || width <= 0 || height <= 0) return 0;
  @autoreleasepool {
    ZrOffscreenMetalDrawable* d = (__bridge ZrOffscreenMetalDrawable*)drawable_ptr;
    if (d.texture == nil || d.texture.pixelFormat == MTLPixelFormatRGBA16Float) return 0;
    if (!zrMetalOffscreenReadRaw(drawable_ptr, out_rgba, width, height)) return 0;
    if (d.texture.pixelFormat == MTLPixelFormatRGB10A2Unorm ||
        d.texture.pixelFormat == MTLPixelFormatBGR10A2Unorm) {
      size_t px_count = (size_t)width * (size_t)height;
      const uint32_t* words = (const uint32_t*)out_rgba;
      for (size_t i = 0; i < px_count; ++i) {
        uint32_t w = words[i];
        uint8_t r = (uint8_t)(((w & 0x3FFu) * 255u + 511u) / 1023u);
        uint8_t g = (uint8_t)((((w >> 10) & 0x3FFu) * 255u + 511u) / 1023u);
        uint8_t b = (uint8_t)((((w >> 20) & 0x3FFu) * 255u + 511u) / 1023u);
        uint8_t a = (uint8_t)((((w >> 30) & 0x3u) * 255u + 1u) / 3u);
        out_rgba[i * 4 + 0] = r;
        out_rgba[i * 4 + 1] = g;
        out_rgba[i * 4 + 2] = b;
        out_rgba[i * 4 + 3] = a;
      }
    }
    return 1;
  }
}

void* zrMetalBackingCreate(void) {
  void* result = NULL;
  @autoreleasepool {
    ZrMetalPartialBacking* b = [[ZrMetalPartialBacking alloc] init];
    if (b != nil) {
      b.sdrWhiteNits = 203.0f;
      b.maxHeadroom = 1.0f;
      result = (__bridge_retained void*)b;
    }
  }
  return result;
}

void zrMetalBackingDestroy(void* backing_ptr) {
  if (backing_ptr != NULL) CFRelease(backing_ptr);
}

void zrMetalBackingInvalidate(void* backing_ptr, int keep_w, int keep_h) {
  if (backing_ptr == NULL) return;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    b.backingValid = NO;
    if (keep_w <= 0 || keep_h <= 0 || b.fullWidth != keep_w || b.fullHeight != keep_h) {
      b.backingTexture = nil;
      b.tileTexture = nil;
      b.linearCompTexture = nil;
      b.fullWidth = 0;
      b.fullHeight = 0;
      b.tileWidth = 0;
      b.tileHeight = 0;
    }
  }
}

int zrMetalBackingIsValid(void* backing_ptr, int full_w, int full_h) {
  if (backing_ptr == NULL || full_w <= 0 || full_h <= 0) return 0;
  ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
  return (b.backingValid && b.backingTexture != nil &&
          b.fullWidth == full_w && b.fullHeight == full_h)
             ? 1
             : 0;
}

int zrMetalBackingIsValidForMode(void* backing_ptr, int full_w, int full_h, int linear_mode) {
  if (backing_ptr == NULL || full_w <= 0 || full_h <= 0) return 0;
  ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
  return (b.backingValid && b.backingTexture != nil &&
          b.fullWidth == full_w && b.fullHeight == full_h &&
          b.backingLinearMode == linear_mode)
             ? 1
             : 0;
}

int zrMetalBackingLastStatus(void* backing_ptr) {
  if (backing_ptr == NULL) return 2;
  ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
  return b.lastStatus;
}

void zrResolveTarget(void* layer_ptr,
                     void* test_dest_ptr,
                     int full_w,
                     int full_h,
                     id<MTLDevice>* out_dev,
                     MTLPixelFormat* out_fmt) {
  id<MTLDevice> dev = nil;
  MTLPixelFormat fmt = MTLPixelFormatBGRA8Unorm;
  if (layer_ptr != NULL) {
    CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
    CGSize target = CGSizeMake((CGFloat)full_w, (CGFloat)full_h);
    if (!CGSizeEqualToSize(layer.drawableSize, target)) {
      layer.drawableSize = target;
    }
    dev = layer.device;
    if (layer.pixelFormat != MTLPixelFormatInvalid) fmt = layer.pixelFormat;
  } else if (test_dest_ptr != NULL) {
    ZrOffscreenMetalDrawable* td = (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr;
    if (td.texture != nil) {
      dev = td.texture.device;
      fmt = td.texture.pixelFormat;
    }
  }
  if (dev == nil) dev = MTLCreateSystemDefaultDevice();
  *out_dev = dev;
  *out_fmt = fmt;
}

void* zrMetalSeedDrawableCreateWithPipeline(void* backing_ptr,
                                            void* layer_ptr,
                                            void* test_dest_ptr,
                                            int full_w,
                                            int full_h,
                                            const ZrMetalVideoQuad* quads,
                                            int quad_count,
                                            int dst_primaries,
                                            int dst_transfer,
                                            float sdr_white_nits,
                                            float max_headroom) {
  if (backing_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0) {
    return NULL;
  }
  void* result = NULL;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    id<MTLDevice> dev = nil;
    MTLPixelFormat dstFmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &dstFmt);
    MTLPixelFormat backingFmt =
        (dstFmt == MTLPixelFormatRGBA8Unorm) ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatBGRA8Unorm;
    if (![b ensureBackingForDevice:dev format:backingFmt width:full_w height:full_h]) return NULL;
    b.backingLinearMode = 0;
    b.dstPrimaries = dst_primaries;
    b.dstTransfer = dst_transfer;
    b.sdrWhiteNits = sdr_white_nits;
    b.maxHeadroom = max_headroom;
    b.backingValid = NO;

    ZrMetalPresentDrawable* d =
        [[ZrMetalPresentDrawable alloc] initWithTexture:b.backingTexture];
    if (d != nil) {
      d.backing = b;
      d.targetLayer = layer_ptr != NULL ? (__bridge CAMetalLayer*)layer_ptr : nil;
      d.testDestDrawable =
          test_dest_ptr != NULL ? (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr : nil;
      d.isTile = NO;
      d.fullW = full_w;
      d.fullH = full_h;
      [d setVideoQuads:quads count:quad_count];
      result = (__bridge_retained void*)d;
    }
  }
  return result;
}

void* zrMetalSeedDrawableCreate(void* backing_ptr,
                                void* layer_ptr,
                                void* test_dest_ptr,
                                int full_w,
                                int full_h,
                                const ZrMetalVideoQuad* quads,
                                int quad_count) {
  return zrMetalSeedDrawableCreateWithPipeline(
      backing_ptr, layer_ptr, test_dest_ptr, full_w, full_h,
      quads, quad_count, 0, 0, 203.0f, 1.0f);
}

void* zrMetalTileDrawableCreateWithPipeline(void* backing_ptr,
                                            void* layer_ptr,
                                            void* test_dest_ptr,
                                            int full_w,
                                            int full_h,
                                            int tile_w,
                                            int tile_h,
                                            const ZrMetalCopyRegion* regions,
                                            int region_count,
                                            const ZrMetalVideoQuad* quads,
                                            int quad_count,
                                            int dst_primaries,
                                            int dst_transfer,
                                            float sdr_white_nits,
                                            float max_headroom) {
  if (backing_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0 || tile_w <= 0 || tile_h <= 0 ||
      regions == NULL || region_count <= 0 || region_count > ZR_MAX_PARTIAL_REGIONS) {
    return NULL;
  }
  void* result = NULL;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    if (!b.backingValid || b.backingTexture == nil ||
        b.fullWidth != full_w || b.fullHeight != full_h) {
      return NULL;
    }
    id<MTLDevice> dev = nil;
    MTLPixelFormat dstFmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &dstFmt);
    MTLPixelFormat backingFmt =
        (dstFmt == MTLPixelFormatRGBA8Unorm) ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatBGRA8Unorm;
    if (b.device != dev || b.pixelFormat != backingFmt) {
      b.backingValid = NO;
      return NULL;
    }
    if (![b ensureTileForDevice:dev format:backingFmt width:tile_w height:tile_h]) return NULL;
    b.dstPrimaries = dst_primaries;
    b.dstTransfer = dst_transfer;
    b.sdrWhiteNits = sdr_white_nits;
    b.maxHeadroom = max_headroom;

    ZrMetalPresentDrawable* d =
        [[ZrMetalPresentDrawable alloc] initWithTexture:b.tileTexture];
    if (d != nil) {
      d.backing = b;
      d.targetLayer = layer_ptr != NULL ? (__bridge CAMetalLayer*)layer_ptr : nil;
      d.testDestDrawable =
          test_dest_ptr != NULL ? (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr : nil;
      d.isTile = YES;
      d.fullW = full_w;
      d.fullH = full_h;
      [d setCopyRegions:regions count:region_count];
      [d setVideoQuads:quads count:quad_count];
      result = (__bridge_retained void*)d;
    }
  }
  return result;
}

void* zrMetalTileDrawableCreate(void* backing_ptr,
                                void* layer_ptr,
                                void* test_dest_ptr,
                                int full_w,
                                int full_h,
                                int tile_w,
                                int tile_h,
                                const ZrMetalCopyRegion* regions,
                                int region_count,
                                const ZrMetalVideoQuad* quads,
                                int quad_count) {
  return zrMetalTileDrawableCreateWithPipeline(
      backing_ptr, layer_ptr, test_dest_ptr, full_w, full_h,
      tile_w, tile_h, regions, region_count, quads, quad_count,
      0, 0, 203.0f, 1.0f);
}

int zrMetalPresentVideoOnly(void* backing_ptr,
                            void* layer_ptr,
                            void* test_dest_ptr,
                            int full_w,
                            int full_h,
                            const ZrMetalVideoQuad* quads,
                            int quad_count) {
  if (backing_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0 || quad_count < 0 || (quad_count > 0 && quads == NULL)) {
    return 0;
  }
  int ok = 0;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    b.lastStatus = 0;
    if (!b.backingValid || b.backingTexture == nil || b.commandQueue == nil ||
        b.fullWidth != full_w || b.fullHeight != full_h) {
      b.lastStatus = (b.commandQueue == nil) ? 2 : 1;
      return 0;
    }

    id<CAMetalDrawable> real = nil;
    id<MTLTexture> dstTex = nil;
    ZrOffscreenMetalDrawable* td = nil;

    if (layer_ptr != NULL) {
      CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
      real = [layer nextDrawable];
      if (real == nil || real.texture == nil ||
          (int)real.texture.width != full_w || (int)real.texture.height != full_h) {
        b.lastStatus = 1;
        return 0;
      }
      dstTex = real.texture;
    } else {
      td = (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr;
      if (td.texture == nil ||
          (int)td.texture.width != full_w || (int)td.texture.height != full_h) {
        b.lastStatus = 1;
        return 0;
      }
      dstTex = td.texture;
    }

    BOOL fmtOk = (b.backingLinearMode != 0)
        ? (b.pixelFormat == MTLPixelFormatRGBA16Float)
        : (b.pixelFormat == dstTex.pixelFormat || b.pixelFormat == MTLPixelFormatBGRA8Unorm);
    if (b.device != dstTex.device || !fmtOk) {
      b.backingValid = NO;
      b.lastStatus = 1;
      return 0;
    }

    id<MTLCommandBuffer> cb = [b.commandQueue commandBuffer];
    if (cb == nil) {
      b.lastStatus = 2;
      return 0;
    }

    if (![b encodeVideoAndBackingComposite:cb dstTex:dstTex quads:quads quadCount:quad_count]) {
      b.lastStatus = 4;
      return 0;
    }
#if TARGET_OS_OSX
    if (td != nil && dstTex.storageMode == MTLStorageModeManaged) {
      id<MTLBlitCommandEncoder> syncBlit = [cb blitCommandEncoder];
      if (syncBlit != nil) {
        [syncBlit synchronizeResource:dstTex];
        [syncBlit endEncoding];
      }
    }
#endif
    if (td != nil) td.waitCommandBuffer = cb;
    if (real != nil) [cb presentDrawable:real];
    [cb commit];
    ok = 1;
  }
  return ok;
}

int zrIosurfaceLockPlanes(void* iosurface_ptr, ZrLockedIosurface* out_info) {
  if (iosurface_ptr == NULL || out_info == NULL) return 0;
  IOSurfaceRef surf = (IOSurfaceRef)iosurface_ptr;
  if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != KERN_SUCCESS) return 0;
  memset(out_info, 0, sizeof(*out_info));
  out_info->width = (uint32_t)IOSurfaceGetWidth(surf);
  out_info->height = (uint32_t)IOSurfaceGetHeight(surf);
  size_t pc = IOSurfaceGetPlaneCount(surf);
  out_info->plane_count = (uint32_t)pc;
  if (pc >= 2) {
    out_info->plane0 = (const uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 0);
    out_info->stride0 = (uint32_t)IOSurfaceGetBytesPerRowOfPlane(surf, 0);
    out_info->plane1 = (const uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 1);
    out_info->stride1 = (uint32_t)IOSurfaceGetBytesPerRowOfPlane(surf, 1);
  } else {
    out_info->plane0 = (const uint8_t*)IOSurfaceGetBaseAddress(surf);
    out_info->stride0 = (uint32_t)IOSurfaceGetBytesPerRow(surf);
  }
  if (out_info->plane0 == NULL || out_info->width == 0 || out_info->height == 0) {
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
    return 0;
  }
  return 1;
}

void zrIosurfaceUnlockPlanes(void* iosurface_ptr) {
  if (iosurface_ptr == NULL) return;
  IOSurfaceUnlock((IOSurfaceRef)iosurface_ptr, kIOSurfaceLockReadOnly, NULL);
}

int zrMetalStageIosurfaceToRgba(void* iosurface_ptr,
                                int format,
                                int color_matrix,
                                int full_range,
                                uint8_t* dst_rgba,
                                uint32_t dst_w,
                                uint32_t dst_h) {
  if (iosurface_ptr == NULL || dst_rgba == NULL || dst_w == 0 || dst_h == 0) return 0;
  IOSurfaceRef surf = (IOSurfaceRef)iosurface_ptr;
  if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != KERN_SUCCESS) return 0;

  int ok = 0;
  if (format == ZR_FMT_NV12 && IOSurfaceGetPlaneCount(surf) >= 2 && color_matrix <= 1) {
    vImage_Buffer srcY = {
      .data = IOSurfaceGetBaseAddressOfPlane(surf, 0),
      .height = (vImagePixelCount)dst_h,
      .width = (vImagePixelCount)dst_w,
      .rowBytes = IOSurfaceGetBytesPerRowOfPlane(surf, 0),
    };
    vImage_Buffer srcUV = {
      .data = IOSurfaceGetBaseAddressOfPlane(surf, 1),
      .height = (vImagePixelCount)((dst_h + 1) / 2),
      .width = (vImagePixelCount)((dst_w + 1) / 2),
      .rowBytes = IOSurfaceGetBytesPerRowOfPlane(surf, 1),
    };
    vImage_Buffer dst = {
      .data = dst_rgba,
      .height = (vImagePixelCount)dst_h,
      .width = (vImagePixelCount)dst_w,
      .rowBytes = (size_t)dst_w * 4u,
    };
    vImage_YpCbCrPixelRange range = full_range
        ? (vImage_YpCbCrPixelRange){0, 128, 255, 255, 255, 0, 255, 0}
        : (vImage_YpCbCrPixelRange){16, 128, 235, 240, 255, 0, 255, 1};
    const vImage_YpCbCrToARGBMatrix* matrix =
        color_matrix == 1 ? kvImage_YpCbCrToARGBMatrix_ITU_R_601_4
                          : kvImage_YpCbCrToARGBMatrix_ITU_R_709_2;
    vImage_YpCbCrToARGB info;
    if (vImageConvert_YpCbCrToARGB_GenerateConversion(
            matrix,
            &range,
            &info,
            kvImage420Yp8_CbCr8,
            kvImageARGB8888,
            kvImageNoFlags) == kvImageNoError) {
      const uint8_t permute[4] = {1, 2, 3, 0};
      if (vImageConvert_420Yp8_CbCr8ToARGB8888(&srcY, &srcUV, &dst, &info, permute, 255, kvImageNoFlags) ==
          kvImageNoError) {
        ok = 1;
      }
    }
  } else if (format == ZR_FMT_RGBA8 || format == ZR_FMT_BGRA8) {
    void* base = IOSurfaceGetBaseAddress(surf);
    size_t stride = IOSurfaceGetBytesPerRow(surf);
    if (base != NULL && stride >= (size_t)dst_w * 4u) {
      if (format == ZR_FMT_RGBA8) {
        const uint8_t* src_row = (const uint8_t*)base;
        for (uint32_t y = 0; y < dst_h; ++y) {
          memcpy(dst_rgba + (size_t)y * dst_w * 4u, src_row + (size_t)y * stride, (size_t)dst_w * 4u);
        }
        ok = 1;
      } else {
        vImage_Buffer src = {
          .data = base,
          .height = (vImagePixelCount)dst_h,
          .width = (vImagePixelCount)dst_w,
          .rowBytes = stride,
        };
        vImage_Buffer dst = {
          .data = dst_rgba,
          .height = (vImagePixelCount)dst_h,
          .width = (vImagePixelCount)dst_w,
          .rowBytes = (size_t)dst_w * 4u,
        };
        const uint8_t permute[4] = {2, 1, 0, 3};
        if (vImagePermuteChannels_ARGB8888(&src, &dst, permute, kvImageNoFlags) == kvImageNoError) {
          ok = 1;
        }
      }
    }
  }

  IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
  return ok;
}

// ---- Test & Producer Helpers for Creating NV12 / P010 / BGRA / RGBA16F IOSurfaces --

void* zrIosurfaceCreateNv12(uint32_t width,
                            uint32_t height,
                            const uint8_t* y_src,
                            uint32_t y_stride,
                            const uint8_t* uv_src,
                            uint32_t uv_stride) {
  if (width < 2 || height < 2 || (width & 1) != 0 || (height & 1) != 0) return NULL;
  uint32_t y_bpr = (width + 63u) & ~63u;
  uint32_t uv_bpr = (width + 63u) & ~63u;
  uint32_t uv_h = height / 2u;
  size_t total_alloc = (size_t)y_bpr * height + (size_t)uv_bpr * uv_h;

  NSDictionary* plane0 = @{
    (id)kIOSurfacePlaneWidth : @(width),
    (id)kIOSurfacePlaneHeight : @(height),
    (id)kIOSurfacePlaneBytesPerElement : @(1),
    (id)kIOSurfacePlaneBytesPerRow : @(y_bpr),
    (id)kIOSurfacePlaneSize : @((size_t)y_bpr * height),
    (id)kIOSurfacePlaneOffset : @(0),
  };
  NSDictionary* plane1 = @{
    (id)kIOSurfacePlaneWidth : @(width / 2u),
    (id)kIOSurfacePlaneHeight : @(uv_h),
    (id)kIOSurfacePlaneBytesPerElement : @(2),
    (id)kIOSurfacePlaneBytesPerRow : @(uv_bpr),
    (id)kIOSurfacePlaneSize : @((size_t)uv_bpr * uv_h),
    (id)kIOSurfacePlaneOffset : @((size_t)y_bpr * height),
  };
  NSDictionary* props = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(height),
    (id)kIOSurfacePixelFormat : @((uint32_t)'420v'),
    (id)kIOSurfaceAllocSize : @(total_alloc),
    (id)kIOSurfacePlaneInfo : @[ plane0, plane1 ],
  };

  IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
  if (surf == NULL) return NULL;

  if (y_src != NULL && uv_src != NULL) {
    if (IOSurfaceLock(surf, 0, NULL) == KERN_SUCCESS) {
      uint8_t* dstY = (uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 0);
      size_t dstYStride = IOSurfaceGetBytesPerRowOfPlane(surf, 0);
      for (uint32_t r = 0; r < height; ++r) {
        memcpy(dstY + r * dstYStride, y_src + (size_t)r * y_stride, width);
      }
      uint8_t* dstUV = (uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 1);
      size_t dstUVStride = IOSurfaceGetBytesPerRowOfPlane(surf, 1);
      for (uint32_t r = 0; r < uv_h; ++r) {
        memcpy(dstUV + r * dstUVStride, uv_src + (size_t)r * uv_stride, width);
      }
      IOSurfaceUnlock(surf, 0, NULL);
    }
  }
  return (void*)surf;
}

void* zrIosurfaceCreateP010(uint32_t width,
                            uint32_t height,
                            const uint8_t* y_src,
                            uint32_t y_stride,
                            const uint8_t* uv_src,
                            uint32_t uv_stride) {
  if (width < 2 || height < 2 || (width & 1) != 0 || (height & 1) != 0) return NULL;
  uint32_t row_bytes = width * 2u;
  uint32_t y_bpr = (row_bytes + 63u) & ~63u;
  uint32_t uv_bpr = (row_bytes + 63u) & ~63u;
  uint32_t uv_h = height / 2u;
  size_t total_alloc = (size_t)y_bpr * height + (size_t)uv_bpr * uv_h;

  NSDictionary* plane0 = @{
    (id)kIOSurfacePlaneWidth : @(width),
    (id)kIOSurfacePlaneHeight : @(height),
    (id)kIOSurfacePlaneBytesPerElement : @(2),
    (id)kIOSurfacePlaneBytesPerRow : @(y_bpr),
    (id)kIOSurfacePlaneSize : @((size_t)y_bpr * height),
    (id)kIOSurfacePlaneOffset : @(0),
  };
  NSDictionary* plane1 = @{
    (id)kIOSurfacePlaneWidth : @(width / 2u),
    (id)kIOSurfacePlaneHeight : @(uv_h),
    (id)kIOSurfacePlaneBytesPerElement : @(4),
    (id)kIOSurfacePlaneBytesPerRow : @(uv_bpr),
    (id)kIOSurfacePlaneSize : @((size_t)uv_bpr * uv_h),
    (id)kIOSurfacePlaneOffset : @((size_t)y_bpr * height),
  };
  NSDictionary* props = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(height),
    (id)kIOSurfacePixelFormat : @((uint32_t)'x420'),
    (id)kIOSurfaceAllocSize : @(total_alloc),
    (id)kIOSurfacePlaneInfo : @[ plane0, plane1 ],
  };

  IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
  if (surf == NULL) return NULL;

  if (y_src != NULL && uv_src != NULL) {
    if (IOSurfaceLock(surf, 0, NULL) == KERN_SUCCESS) {
      uint8_t* dstY = (uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 0);
      size_t dstYStride = IOSurfaceGetBytesPerRowOfPlane(surf, 0);
      for (uint32_t r = 0; r < height; ++r) {
        memcpy(dstY + r * dstYStride, y_src + (size_t)r * y_stride, row_bytes);
      }
      uint8_t* dstUV = (uint8_t*)IOSurfaceGetBaseAddressOfPlane(surf, 1);
      size_t dstUVStride = IOSurfaceGetBytesPerRowOfPlane(surf, 1);
      for (uint32_t r = 0; r < uv_h; ++r) {
        memcpy(dstUV + r * dstUVStride, uv_src + (size_t)r * uv_stride, row_bytes);
      }
      IOSurfaceUnlock(surf, 0, NULL);
    }
  }
  return (void*)surf;
}

void* zrIosurfaceCreateBgra(uint32_t width,
                            uint32_t height,
                            const uint8_t* bgra_src,
                            uint32_t src_stride) {
  if (width == 0 || height == 0) return NULL;
  uint32_t bpr = ((width * 4u) + 63u) & ~63u;
  NSDictionary* props = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(height),
    (id)kIOSurfaceBytesPerElement : @(4),
    (id)kIOSurfaceBytesPerRow : @(bpr),
    (id)kIOSurfaceAllocSize : @((size_t)bpr * height),
    (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
  };
  IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
  if (surf == NULL) return NULL;

  if (bgra_src != NULL) {
    if (IOSurfaceLock(surf, 0, NULL) == KERN_SUCCESS) {
      uint8_t* dst = (uint8_t*)IOSurfaceGetBaseAddress(surf);
      size_t dstStride = IOSurfaceGetBytesPerRow(surf);
      for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst + r * dstStride, bgra_src + (size_t)r * src_stride, (size_t)width * 4u);
      }
      IOSurfaceUnlock(surf, 0, NULL);
    }
  }
  return (void*)surf;
}

void* zrIosurfaceCreateRgba16f(uint32_t width,
                               uint32_t height,
                               const uint8_t* rgba16f_src,
                               uint32_t src_stride) {
  if (width == 0 || height == 0) return NULL;
  uint32_t bpr = ((width * 8u) + 63u) & ~63u;
  NSDictionary* props = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(height),
    (id)kIOSurfaceBytesPerElement : @(8),
    (id)kIOSurfaceBytesPerRow : @(bpr),
    (id)kIOSurfaceAllocSize : @((size_t)bpr * height),
    (id)kIOSurfacePixelFormat : @((uint32_t)'RGhA'),
  };
  IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
  if (surf == NULL) return NULL;

  if (rgba16f_src != NULL) {
    if (IOSurfaceLock(surf, 0, NULL) == KERN_SUCCESS) {
      uint8_t* dst = (uint8_t*)IOSurfaceGetBaseAddress(surf);
      size_t dstStride = IOSurfaceGetBytesPerRow(surf);
      for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst + r * dstStride, rgba16f_src + (size_t)r * src_stride, (size_t)width * 8u);
      }
      IOSurfaceUnlock(surf, 0, NULL);
    }
  }
  return (void*)surf;
}

void zrIosurfaceRelease(void* iosurface_ptr) {
  if (iosurface_ptr != NULL) CFRelease((CFTypeRef)iosurface_ptr);
}

int zrIosurfaceIsInUse(void* iosurface_ptr) {
  if (iosurface_ptr == NULL) return 0;
  return IOSurfaceIsInUse((IOSurfaceRef)iosurface_ptr) ? 1 : 0;
}

uint64_t zrIosurfaceGetId(void* iosurface_ptr) {
  if (iosurface_ptr == NULL) return 0;
  return (uint64_t)IOSurfaceGetID((IOSurfaceRef)iosurface_ptr);
}

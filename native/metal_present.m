// Metal PartialPresenter + Zero-Copy IOSurface (NV12 / BGRA / RGBA) VideoPresentCompositor.
// Shared across macOS and iOS without AppKit/UIKit dependencies; compiled with -fobjc-arc.

#import <Accelerate/Accelerate.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <TargetConditionals.h>
#import <objc/runtime.h>
#include <stdint.h>
#include <string.h>

extern void* objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void* pool);

#define ZR_MAX_PARTIAL_REGIONS 4
#define ZR_MAX_VIDEO_QUADS 16

enum {
  ZR_FMT_RGBA8 = 0,
  ZR_FMT_BGRA8 = 1,
  ZR_FMT_NV12 = 2,
};

typedef struct ZrMetalCopyRegion {
  int src_x;
  int src_y;
  int dst_x;
  int dst_y;
  int copy_w;
  int copy_h;
} ZrMetalCopyRegion;

typedef struct ZrMetalVideoQuad {
  void* iosurface;
  const uint8_t* cpu_plane0;
  const uint8_t* cpu_plane1;
  uint32_t stride0;
  uint32_t stride1;
  uint32_t tex_w;
  uint32_t tex_h;
  int format;
  int color_matrix; // 0 = bt709, 1 = bt601
  int full_range;   // 0 = limited, 1 = full
  int rotation;     // 0, 90, 180, 270
  int mirror_x;
  int sampling_nearest;
  float dst_x;
  float dst_y;
  float dst_w;
  float dst_h;
  float clip_x;
  float clip_y;
  float clip_w;
  float clip_h;
  float radii[4]; // tl, tr, br, bl in physical px
} ZrMetalVideoQuad;

// Uniform layout passed directly to setVertexBytes / setFragmentBytes (16-byte SIMD aligned).
typedef struct ZrShaderQuadParams {
  float viewport[2];
  float _pad_vp[2];
  float dst_rect[4];
  float clip_rect[4];
  float radii[4];
  int32_t mode; // 0 = rgba/bgra tex0, 1 = nv12 (tex0=Y, tex1=UV), 2 = premul backing fullscreen
  int32_t color_matrix;
  int32_t full_range;
  int32_t rotation;
  int32_t mirror_x;
  int32_t _pad[3];
} ZrShaderQuadParams;

static NSString* const kZrCompositorMslSource = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct QuadParams {\n"
    "  float2 viewport;\n"
    "  float2 _pad_vp;\n"
    "  float4 dst_rect;\n"
    "  float4 clip_rect;\n"
    "  float4 radii;\n"
    "  int mode;\n"
    "  int color_matrix;\n"
    "  int full_range;\n"
    "  int rotation;\n"
    "  int mirror_x;\n"
    "  int _pad0; int _pad1; int _pad2;\n"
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
    "    return tex0.sample(samp, in.uv);\n"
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
    "  if (p.rotation == 90) {\n"
    "    uv = float2(u0.y, 1.0 - u0.x);\n"
    "  } else if (p.rotation == 180) {\n"
    "    uv = float2(1.0 - u0.x, 1.0 - u0.y);\n"
    "  } else if (p.rotation == 270) {\n"
    "    uv = float2(1.0 - u0.y, u0.x);\n"
    "  }\n"
    "  if (p.mode == 0) {\n"
    "    float4 c = tex0.sample(samp, uv);\n"
    "    float a = c.a * cov;\n"
    "    return float4(c.rgb * a, a);\n"
    "  }\n"
    "  float y_raw = tex0.sample(samp, uv).r;\n"
    "  float2 uv_raw = tex1.sample(samp, uv).rg;\n"
    "  float y, cb, cr;\n"
    "  if (p.full_range == 0) {\n"
    "    y = (y_raw - (16.0 / 255.0)) * (255.0 / 219.0);\n"
    "    cb = (uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0);\n"
    "    cr = (uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0);\n"
    "  } else {\n"
    "    y = y_raw;\n"
    "    cb = uv_raw.x - (128.0 / 255.0);\n"
    "    cr = uv_raw.y - (128.0 / 255.0);\n"
    "  }\n"
    "  float3 rgb;\n"
    "  if (p.color_matrix == 1) {\n"
    "    rgb = float3(\n"
    "      y + 1.402 * cr,\n"
    "      y - 0.344136 * cb - 0.714136 * cr,\n"
    "      y + 1.772 * cb\n"
    "    );\n"
    "  } else {\n"
    "    rgb = float3(\n"
    "      y + 1.5748 * cr,\n"
    "      y - 0.187324 * cb - 0.468124 * cr,\n"
    "      y + 1.8556 * cb\n"
    "    );\n"
    "  }\n"
    "  rgb = clamp(rgb, 0.0, 1.0);\n"
    "  return float4(rgb * cov, cov);\n"
    "}\n";

@protocol FlutterMetalDrawable <CAMetalDrawable>
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

static BOOL zrIsFlutterDrawableProtocol(Protocol* proto) {
  if (proto == nil) return NO;
  const char* name = protocol_getName(proto);
  return name != NULL && strcmp(name, "FlutterMetalDrawable") == 0;
}

@interface ZrOffscreenMetalDrawable : NSObject <FlutterMetalDrawable>
@property(nonatomic, strong, readonly) id<MTLTexture> texture;
@property(nonatomic, strong, readonly) CAMetalLayer* layer;
@property(nonatomic, assign, readonly) NSUInteger drawableID;
@property(nonatomic, assign, readonly) CFTimeInterval presentedTime;
@property(nonatomic, strong, nullable) id<MTLCommandBuffer> waitCommandBuffer;
- (nullable instancetype)initWithWidth:(int)width height:(int)height;
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

@implementation ZrOffscreenMetalDrawable
@synthesize texture = _texture;
@synthesize layer = _layer;
@synthesize drawableID = _drawableID;
@synthesize presentedTime = _presentedTime;

- (BOOL)conformsToProtocol:(Protocol*)aProtocol {
  return zrIsFlutterDrawableProtocol(aProtocol) || [super conformsToProtocol:aProtocol];
}

- (nullable instancetype)initWithWidth:(int)width height:(int)height {
  if (width <= 0 || height <= 0) return nil;
  self = [super init];
  if (!self) return nil;
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (device == nil) return nil;
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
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

@interface ZrMetalPartialBacking : NSObject
@property(nonatomic, strong, nullable) id<MTLDevice> device;
@property(nonatomic, strong, nullable) id<MTLCommandQueue> commandQueue;
@property(nonatomic, strong, nullable) id<MTLTexture> backingTexture;
@property(nonatomic, strong, nullable) id<MTLTexture> tileTexture;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> compositePipeline;
@property(nonatomic, strong, nullable) id<MTLSamplerState> linearSampler;
@property(nonatomic, strong, nullable) id<MTLSamplerState> nearestSampler;
@property(nonatomic, assign) MTLPixelFormat pixelFormat;
@property(nonatomic, assign) MTLPixelFormat pipelineFormat;
@property(nonatomic, assign) int fullWidth;
@property(nonatomic, assign) int fullHeight;
@property(nonatomic, assign) int tileWidth;
@property(nonatomic, assign) int tileHeight;
@property(nonatomic, assign) int tileShrinkStreak;
@property(nonatomic, assign) BOOL backingValid;
- (BOOL)ensureBackingForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensureTileForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensurePipelineForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt;
- (BOOL)encodeVideoAndBackingComposite:(id<MTLCommandBuffer>)cb
                                dstTex:(id<MTLTexture>)dstTex
                                 quads:(const ZrMetalVideoQuad*)quads
                             quadCount:(int)quadCount;
@end

@implementation ZrMetalPartialBacking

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
  if (_device != dev || _pixelFormat != fmt) {
    if (_device != dev) {
      _commandQueue = [dev newCommandQueue];
      _linearSampler = nil;
      _nearestSampler = nil;
    }
    _compositePipeline = nil;
    _tileTexture = nil;
    _tileWidth = 0;
    _tileHeight = 0;
    _tileShrinkStreak = 0;
  }
  _device = dev;
  _pixelFormat = fmt;
  _backingTexture = tex;
  _fullWidth = w;
  _fullHeight = h;
  _backingValid = NO;
  return YES;
}

- (BOOL)ensureTileForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h {
  if (dev == nil || w <= 0 || h <= 0) return NO;
  int wantW = (w + 63) & ~63;
  int wantH = (h + 63) & ~63;
  if (_tileTexture != nil && _device == dev && _tileTexture.pixelFormat == fmt &&
      _tileWidth >= wantW && _tileHeight >= wantH) {
    int64_t curArea = (int64_t)_tileWidth * (int64_t)_tileHeight;
    int64_t wantArea = (int64_t)wantW * (int64_t)wantH;
    if (curArea > wantArea * 4 && curArea > 512LL * 512LL) {
      _tileShrinkStreak += 1;
      if (_tileShrinkStreak < 64) return YES;
    } else {
      _tileShrinkStreak = 0;
      return YES;
    }
  }
  int allocW = wantW;
  int allocH = wantH;
  if (_tileTexture != nil && _device == dev && _tileTexture.pixelFormat == fmt &&
      _tileShrinkStreak < 64) {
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
  _tileShrinkStreak = 0;
  return YES;
}

- (BOOL)ensurePipelineForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt {
  if (dev == nil) return NO;
  if (_compositePipeline != nil && _device == dev && _pipelineFormat == fmt &&
      _linearSampler != nil && _nearestSampler != nil) {
    return YES;
  }
  NSError* err = nil;
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  id<MTLLibrary> lib = [dev newLibraryWithSource:kZrCompositorMslSource options:opts error:&err];
  if (lib == nil) return NO;
  id<MTLFunction> vs = [lib newFunctionWithName:@"zrQuadVS"];
  id<MTLFunction> fs = [lib newFunctionWithName:@"zrQuadFS"];
  if (vs == nil || fs == nil) return NO;

  MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
  pdesc.vertexFunction = vs;
  pdesc.fragmentFunction = fs;
  MTLRenderPipelineColorAttachmentDescriptor* att = pdesc.colorAttachments[0];
  att.pixelFormat = fmt;
  att.blendingEnabled = YES;
  att.rgbBlendOperation = MTLBlendOperationAdd;
  att.alphaBlendOperation = MTLBlendOperationAdd;
  att.sourceRGBBlendFactor = MTLBlendFactorOne;
  att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  att.sourceAlphaBlendFactor = MTLBlendFactorOne;
  att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;

  id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
  if (pso == nil) return NO;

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

  _compositePipeline = pso;
  _linearSampler = lin;
  _nearestSampler = near;
  _pipelineFormat = fmt;
  return YES;
}

static BOOL zrBindQuadTextures(id<MTLDevice> dev,
                               const ZrMetalVideoQuad* q,
                               id<MTLTexture>* outTex0,
                               id<MTLTexture>* outTex1,
                               int32_t* outMode) {
  if (q->iosurface != NULL) {
    IOSurfaceRef surf = (IOSurfaceRef)q->iosurface;
    if (q->format == ZR_FMT_NV12 && IOSurfaceGetPlaneCount(surf) >= 2) {
      size_t yW = IOSurfaceGetWidthOfPlane(surf, 0);
      size_t yH = IOSurfaceGetHeightOfPlane(surf, 0);
      size_t uvW = IOSurfaceGetWidthOfPlane(surf, 1);
      size_t uvH = IOSurfaceGetHeightOfPlane(surf, 1);
      if (yW == 0 || yH == 0 || uvW == 0 || uvH == 0) return NO;

      MTLTextureDescriptor* yDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                             width:yW
                                                            height:yH
                                                         mipmapped:NO];
      yDesc.usage = MTLTextureUsageShaderRead;
      MTLTextureDescriptor* uvDesc =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                             width:uvW
                                                            height:uvH
                                                         mipmapped:NO];
      uvDesc.usage = MTLTextureUsageShaderRead;

      id<MTLTexture> yTex = [dev newTextureWithDescriptor:yDesc iosurface:surf plane:0];
      id<MTLTexture> uvTex = [dev newTextureWithDescriptor:uvDesc iosurface:surf plane:1];
      if (yTex == nil || uvTex == nil) return NO;
      *outTex0 = yTex;
      *outTex1 = uvTex;
      *outMode = 1;
      return YES;
    }

    size_t w = IOSurfaceGetWidth(surf);
    size_t h = IOSurfaceGetHeight(surf);
    if (w == 0 || h == 0) return NO;
    MTLPixelFormat mfmt =
        (q->format == ZR_FMT_RGBA8) ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatBGRA8Unorm;
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mfmt
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
    if (tex == nil) return NO;
    *outTex0 = tex;
    *outTex1 = tex;
    *outMode = 0;
    return YES;
  }

  // CPU fallback planes (CI / software codecs).
  if (q->cpu_plane0 == NULL || q->tex_w == 0 || q->tex_h == 0) return NO;
  if (q->format == ZR_FMT_NV12) {
    if (q->cpu_plane1 == NULL || q->tex_w < 2 || q->tex_h < 2) return NO;
    NSUInteger yW = (NSUInteger)q->tex_w;
    NSUInteger yH = (NSUInteger)q->tex_h;
    NSUInteger uvW = (yW + 1) / 2;
    NSUInteger uvH = (yH + 1) / 2;

    MTLTextureDescriptor* yDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                           width:yW
                                                          height:yH
                                                       mipmapped:NO];
    yDesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> yTex = [dev newTextureWithDescriptor:yDesc];

    MTLTextureDescriptor* uvDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                           width:uvW
                                                          height:uvH
                                                       mipmapped:NO];
    uvDesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> uvTex = [dev newTextureWithDescriptor:uvDesc];
    if (yTex == nil || uvTex == nil) return NO;

    NSUInteger s0 = q->stride0 >= yW ? (NSUInteger)q->stride0 : yW;
    NSUInteger s1 = q->stride1 >= uvW * 2 ? (NSUInteger)q->stride1 : uvW * 2;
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
    *outMode = 1;
    return YES;
  }

  NSUInteger w = (NSUInteger)q->tex_w;
  NSUInteger h = (NSUInteger)q->tex_h;
  MTLPixelFormat mfmt =
      (q->format == ZR_FMT_BGRA8) ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mfmt width:w height:h mipmapped:NO];
  desc.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
  if (tex == nil) return NO;
  NSUInteger s0 = q->stride0 >= w * 4 ? (NSUInteger)q->stride0 : w * 4;
  [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
         mipmapLevel:0
           withBytes:q->cpu_plane0
         bytesPerRow:s0];
  *outTex0 = tex;
  *outTex1 = tex;
  *outMode = 0;
  return YES;
}

- (BOOL)encodeVideoAndBackingComposite:(id<MTLCommandBuffer>)cb
                                dstTex:(id<MTLTexture>)dstTex
                                 quads:(const ZrMetalVideoQuad*)quads
                             quadCount:(int)quadCount {
  if (cb == nil || dstTex == nil || _backingTexture == nil || !_backingValid) return NO;
  if (![self ensurePipelineForDevice:dstTex.device format:dstTex.pixelFormat]) return NO;

  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = dstTex;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

  id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
  if (enc == nil) return NO;

  [enc setRenderPipelineState:_compositePipeline];
  MTLViewport vp = {0.0, 0.0, (double)_fullWidth, (double)_fullHeight, 0.0, 1.0};
  [enc setViewport:vp];

  int n = quadCount > ZR_MAX_VIDEO_QUADS ? ZR_MAX_VIDEO_QUADS : quadCount;
  for (int i = 0; i < n; ++i) {
    const ZrMetalVideoQuad* q = &quads[i];
    if (q->dst_w <= 0.0f || q->dst_h <= 0.0f || q->clip_w <= 0.0f || q->clip_h <= 0.0f) continue;

    id<MTLTexture> t0 = nil;
    id<MTLTexture> t1 = nil;
    int32_t mode = 0;
    if (!zrBindQuadTextures(dstTex.device, q, &t0, &t1, &mode)) continue;

    ZrShaderQuadParams p;
    memset(&p, 0, sizeof(p));
    p.viewport[0] = (float)_fullWidth;
    p.viewport[1] = (float)_fullHeight;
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

    [enc setVertexBytes:&p length:sizeof(p) atIndex:0];
    [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
    [enc setFragmentTexture:t0 atIndex:0];
    [enc setFragmentTexture:t1 atIndex:1];
    [enc setFragmentSamplerState:(q->sampling_nearest ? _nearestSampler : _linearSampler)
                         atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
  }

  // Overlay persistent 1x UI backing texture (premultiplied SrcOver over video Holes).
  ZrShaderQuadParams uiP;
  memset(&uiP, 0, sizeof(uiP));
  uiP.viewport[0] = (float)_fullWidth;
  uiP.viewport[1] = (float)_fullHeight;
  uiP.dst_rect[0] = 0.0f;
  uiP.dst_rect[1] = 0.0f;
  uiP.dst_rect[2] = (float)_fullWidth;
  uiP.dst_rect[3] = (float)_fullHeight;
  uiP.mode = 2;

  [enc setVertexBytes:&uiP length:sizeof(uiP) atIndex:0];
  [enc setFragmentBytes:&uiP length:sizeof(uiP) atIndex:0];
  [enc setFragmentTexture:_backingTexture atIndex:0];
  [enc setFragmentTexture:_backingTexture atIndex:1];
  [enc setFragmentSamplerState:_nearestSampler atIndex:0];
  [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

  [enc endEncoding];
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
              r.src_y >= 0 && r.src_y + r.copy_h <= th &&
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
    }
  } else {
    _backing.backingValid = YES;
  }

  if (dstTex != nil && _backing.backingValid) {
    BOOL composited = NO;
    if (_quadCount > 0) {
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
    [_realDrawable presentAfterMinimumDuration:duration];
    _realDrawable = nil;
  }
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block {
  if (_realDrawable != nil && block != nil) {
    [_realDrawable addPresentedHandler:block];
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

void* zrMetalOffscreenCreate(int width, int height) {
  void* result = NULL;
  @autoreleasepool {
    ZrOffscreenMetalDrawable* d =
        [[ZrOffscreenMetalDrawable alloc] initWithWidth:width height:height];
    if (d != nil) result = (__bridge_retained void*)d;
  }
  return result;
}

void zrMetalOffscreenRelease(void* drawable_ptr) {
  if (drawable_ptr != NULL) CFRelease(drawable_ptr);
}

int zrMetalOffscreenReadRgba(void* drawable_ptr, uint8_t* out_rgba, int width, int height) {
  if (drawable_ptr == NULL || out_rgba == NULL || width <= 0 || height <= 0) return 0;
  int ok = 0;
  @autoreleasepool {
    ZrOffscreenMetalDrawable* d = (__bridge ZrOffscreenMetalDrawable*)drawable_ptr;
    id<MTLTexture> tex = d.texture;
    if (tex == nil || (int)tex.width != width || (int)tex.height != height) return 0;

    id<MTLCommandBuffer> wait_cb = d.waitCommandBuffer;
    if (wait_cb != nil) {
      [wait_cb waitUntilCompleted];
      if (wait_cb.status == MTLCommandBufferStatusError) {
        d.waitCommandBuffer = nil;
        return 0;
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

    NSUInteger row_bytes = (NSUInteger)width * 4u;
    [tex getBytes:out_rgba
      bytesPerRow:row_bytes
       fromRegion:MTLRegionMake2D(0, 0, (NSUInteger)width, (NSUInteger)height)
      mipmapLevel:0];

    size_t total = (size_t)width * (size_t)height * 4u;
    for (size_t i = 0; i + 3 < total; i += 4) {
      uint8_t b = out_rgba[i];
      out_rgba[i] = out_rgba[i + 2];
      out_rgba[i + 2] = b;
    }
    ok = 1;
  }
  return ok;
}

void* zrMetalBackingCreate(void) {
  void* result = NULL;
  @autoreleasepool {
    ZrMetalPartialBacking* b = [[ZrMetalPartialBacking alloc] init];
    if (b != nil) result = (__bridge_retained void*)b;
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
      b.fullWidth = 0;
      b.fullHeight = 0;
      b.tileWidth = 0;
      b.tileHeight = 0;
      b.tileShrinkStreak = 0;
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

static void zrResolveTarget(void* layer_ptr,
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

void* zrMetalSeedDrawableCreate(void* backing_ptr,
                                void* layer_ptr,
                                void* test_dest_ptr,
                                int full_w,
                                int full_h,
                                const ZrMetalVideoQuad* quads,
                                int quad_count) {
  if (backing_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0) {
    return NULL;
  }
  void* result = NULL;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    id<MTLDevice> dev = nil;
    MTLPixelFormat fmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &fmt);
    if (![b ensureBackingForDevice:dev format:fmt width:full_w height:full_h]) return NULL;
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
    MTLPixelFormat fmt = MTLPixelFormatBGRA8Unorm;
    zrResolveTarget(layer_ptr, test_dest_ptr, full_w, full_h, &dev, &fmt);
    if (b.device != dev || b.pixelFormat != fmt) {
      b.backingValid = NO;
      return NULL;
    }
    if (![b ensureTileForDevice:dev format:fmt width:tile_w height:tile_h]) return NULL;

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

/// Fast path when `CompositePlan.canSkipUiRaster()` is true: bypasses Impeller
/// completely (0 DisplayList draws) and composites new video quads + cached UI backing.
int zrMetalPresentVideoOnly(void* backing_ptr,
                            void* layer_ptr,
                            void* test_dest_ptr,
                            int full_w,
                            int full_h,
                            const ZrMetalVideoQuad* quads,
                            int quad_count) {
  if (backing_ptr == NULL || (layer_ptr == NULL && test_dest_ptr == NULL) ||
      full_w <= 0 || full_h <= 0 || quads == NULL || quad_count <= 0) {
    return 0;
  }
  int ok = 0;
  @autoreleasepool {
    ZrMetalPartialBacking* b = (__bridge ZrMetalPartialBacking*)backing_ptr;
    if (!b.backingValid || b.backingTexture == nil || b.commandQueue == nil ||
        b.fullWidth != full_w || b.fullHeight != full_h) {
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
        return 0;
      }
      dstTex = real.texture;
    } else {
      td = (__bridge ZrOffscreenMetalDrawable*)test_dest_ptr;
      if (td.texture == nil ||
          (int)td.texture.width != full_w || (int)td.texture.height != full_h) {
        return 0;
      }
      dstTex = td.texture;
    }

    if (b.device != dstTex.device || b.pixelFormat != dstTex.pixelFormat) {
      b.backingValid = NO;
      return 0;
    }

    id<MTLCommandBuffer> cb = [b.commandQueue commandBuffer];
    if (cb == nil) return 0;

    if (![b encodeVideoAndBackingComposite:cb dstTex:dstTex quads:quads quadCount:quad_count]) {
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

/// SIMD stage an IOSurface (BGRA8 / RGBA8 / NV12) into caller-provided RGBA8 buffer
/// for the 1% `.inline_dl` optical fallback path (BackdropFilter / fractional opacity).
int zrMetalStageIosurfaceToRgba(void* iosurface_ptr,
                                int format,
                                int color_matrix,
                                int full_range,
                                uint8_t* dst_rgba,
                                uint32_t dst_w,
                                uint32_t dst_h) {
  if (iosurface_ptr == NULL || dst_rgba == NULL || dst_w == 0 || dst_h == 0) return 0;
  IOSurfaceRef surf = (IOSurfaceRef)iosurface_ptr;
  if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) return 0;

  int ok = 0;
  if (format == ZR_FMT_NV12 && IOSurfaceGetPlaneCount(surf) >= 2) {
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
      // Permute ARGB -> RGBA via permuteMap {1, 2, 3, 0}.
      const uint8_t permute[4] = {1, 2, 3, 0};
      if (vImageConvert_420Yp8_CbCr8ToARGB8888(&srcY, &srcUV, &dst, &info, permute, 255, kvImageNoFlags) ==
          kvImageNoError) {
        ok = 1;
      }
    }
  } else {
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
        const uint8_t permute[4] = {2, 1, 0, 3}; // BGRA -> RGBA
        if (vImagePermuteChannels_ARGB8888(&src, &dst, permute, kvImageNoFlags) == kvImageNoError) {
          ok = 1;
        }
      }
    }
  }

  IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
  return ok;
}

// ---- Test & Producer Helpers for Creating Bi-Planar NV12 / BGRA IOSurfaces --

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
    if (IOSurfaceLock(surf, 0, NULL) == kIOReturnSuccess) {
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
    if (IOSurfaceLock(surf, 0, NULL) == kIOReturnSuccess) {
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

void zrIosurfaceRelease(void* iosurface_ptr) {
  if (iosurface_ptr != NULL) CFRelease((CFTypeRef)iosurface_ptr);
}

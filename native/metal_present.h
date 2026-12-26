// Shared Objective-C / C declarations for Metal PartialPresenter, Zero-Copy IOSurface
// VideoPresentCompositor, and the zero-Impeller Native Metal 2D backend.

#ifndef ZR_METAL_PRESENT_H
#define ZR_METAL_PRESENT_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>

#define ZR_MAX_PARTIAL_REGIONS 16
#define ZR_MAX_VIDEO_QUADS 68

enum {
  ZR_FMT_RGBA8 = 0,
  ZR_FMT_BGRA8 = 1,
  ZR_FMT_NV12 = 2,
  ZR_FMT_P010 = 3,
  ZR_FMT_RGBA16F = 4,
};

enum {
  ZR_OUT_BGRA8 = 0,
  ZR_OUT_RGB10A2 = 1,
  ZR_OUT_RGBA16F = 2,
};

typedef struct ZrMetalCopyRegion {
  int src_x;
  int src_y;
  int dst_x;
  int dst_y;
  int copy_w;
  int copy_h;
} ZrMetalCopyRegion;

typedef struct ZrLockedIosurface {
  const uint8_t* plane0;
  const uint8_t* plane1;
  uint32_t stride0;
  uint32_t stride1;
  uint32_t width;
  uint32_t height;
  uint32_t plane_count;
} ZrLockedIosurface;

typedef struct ZrMetalVideoQuad {
  void* iosurface;
  const uint8_t* cpu_plane0;
  const uint8_t* cpu_plane1;
  uint32_t stride0;
  uint32_t stride1;
  uint32_t tex_w;
  uint32_t tex_h;
  int format;
  int color_matrix; // 0 = bt709, 1 = bt601, 2 = bt2020_ncl
  int full_range;   // 0 = limited, 1 = full
  int rotation;     // 0..3 or 0, 90, 180, 270
  int mirror_x;
  int sampling_nearest;
  int src_primaries; // 0 = bt709, 1 = bt601, 2 = display_p3, 3 = bt2020
  int src_transfer;  // 0 = srgb, 1 = linear, 2 = pq, 3 = hlg
  int dst_primaries;
  int dst_transfer;
  float sdr_white_nits;
  float max_headroom;
  float dst_x;
  float dst_y;
  float dst_w;
  float dst_h;
  float clip_x;
  float clip_y;
  float clip_w;
  float clip_h;
  float radii[4]; // tl, tr, br, bl in physical px
  uint64_t stream_id;
  uint64_t buffer_key;
  uint64_t now_ns;
  int alpha_layout;
  int blend_mode; // 0 = source_over, 1 = plus, 2 = screen
  int is_overlay;
  int _pad_alpha;
  float rgb_rect[4];   // x, y, w, h normalized [0..1]
  float alpha_rect[4]; // x, y, w, h normalized [0..1]
} ZrMetalVideoQuad;

@protocol FlutterMetalDrawable <CAMetalDrawable>
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

@interface ZrOffscreenMetalDrawable : NSObject <FlutterMetalDrawable>
@property(nonatomic, strong, readonly) id<MTLTexture> texture;
@property(nonatomic, strong, readonly) CAMetalLayer* layer;
@property(nonatomic, assign, readonly) NSUInteger drawableID;
@property(nonatomic, assign, readonly) CFTimeInterval presentedTime;
@property(nonatomic, assign, readonly) int outFormat;
@property(nonatomic, strong, nullable) id<MTLCommandBuffer> waitCommandBuffer;
- (nullable instancetype)initWithWidth:(int)width height:(int)height;
- (nullable instancetype)initWithWidth:(int)width height:(int)height format:(int)outFmt;
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

@interface ZrMetalPartialBacking : NSObject
@property(nonatomic, strong, nullable) id<MTLDevice> device;
@property(nonatomic, strong, nullable) id<MTLCommandQueue> commandQueue;
@property(nonatomic, strong, nullable) id<MTLTexture> backingTexture;
@property(nonatomic, strong, nullable) id<MTLTexture> tileTexture;
@property(nonatomic, strong, nullable) id<MTLTexture> linearCompTexture;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> compositePipeline;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> compositePlusPipeline;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> compositeScreenPipeline;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> linearCompositePipeline;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> linearCompositePlusPipeline;
@property(nonatomic, strong, nullable) id<MTLRenderPipelineState> linearCompositeScreenPipeline;
@property(nonatomic, strong, nullable) id<MTLSamplerState> linearSampler;
@property(nonatomic, strong, nullable) id<MTLSamplerState> nearestSampler;
@property(nonatomic, assign) MTLPixelFormat pixelFormat;
@property(nonatomic, assign) MTLPixelFormat pipelineFormat;
@property(nonatomic, assign) int backingLinearMode;
@property(nonatomic, assign) int dstPrimaries;
@property(nonatomic, assign) int dstTransfer;
@property(nonatomic, assign) float sdrWhiteNits;
@property(nonatomic, assign) float maxHeadroom;
@property(nonatomic, assign) int fullWidth;
@property(nonatomic, assign) int fullHeight;
@property(nonatomic, assign) int tileWidth;
@property(nonatomic, assign) int tileHeight;
@property(nonatomic, assign) int lastStatus;
@property(nonatomic, assign) BOOL backingValid;
- (BOOL)ensureBackingForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensureTileForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensureLinearCompForDevice:(id<MTLDevice>)dev width:(int)w height:(int)h;
- (BOOL)ensurePipelineForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt;
- (BOOL)ensureLinearPipelineForDevice:(id<MTLDevice>)dev;
- (BOOL)encodeVideoAndBackingComposite:(id<MTLCommandBuffer>)cb
                                dstTex:(id<MTLTexture>)dstTex
                                 quads:(const ZrMetalVideoQuad*)quads
                             quadCount:(int)quadCount;
@end

void zrResolveTarget(void* layer_ptr,
                     void* test_dest_ptr,
                     int full_w,
                     int full_h,
                     id<MTLDevice>* out_dev,
                     MTLPixelFormat* out_fmt);

typedef int (*ZrMetalStreamAliveFn)(void* ctx, uint64_t stream_id);
void zrMetalIosurfaceCacheSweep(uint64_t now_ns, ZrMetalStreamAliveFn is_alive_fn, void* ctx);
void zrMetalIosurfaceCacheEvictStream(uint64_t stream_id);
void zrMetalIosurfaceCacheReset(void);
uint64_t zrMetalIosurfaceCacheCreatedCount(void);
uint32_t zrMetalIosurfaceCacheEntryCount(void);
int zrIosurfaceIsInUse(void* iosurface_ptr);
uint64_t zrIosurfaceGetId(void* iosurface_ptr);

#endif // ZR_METAL_PRESENT_H

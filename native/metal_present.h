// Shared Objective-C / C declarations for Metal PartialPresenter, Zero-Copy IOSurface
// VideoPresentCompositor, and the zero-Impeller Native Metal 2D backend.

#ifndef ZR_METAL_PRESENT_H
#define ZR_METAL_PRESENT_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>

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

@protocol FlutterMetalDrawable <CAMetalDrawable>
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
@end

@interface ZrOffscreenMetalDrawable : NSObject <FlutterMetalDrawable>
@property(nonatomic, strong, readonly) id<MTLTexture> texture;
@property(nonatomic, strong, readonly) CAMetalLayer* layer;
@property(nonatomic, assign, readonly) NSUInteger drawableID;
@property(nonatomic, assign, readonly) CFTimeInterval presentedTime;
@property(nonatomic, strong, nullable) id<MTLCommandBuffer> waitCommandBuffer;
- (nullable instancetype)initWithWidth:(int)width height:(int)height;
- (void)flutterPrepareForPresent:(id<MTLCommandBuffer>)commandBuffer;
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
@property(nonatomic, assign) int lastStatus;
@property(nonatomic, assign) BOOL backingValid;
- (BOOL)ensureBackingForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensureTileForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt width:(int)w height:(int)h;
- (BOOL)ensurePipelineForDevice:(id<MTLDevice>)dev format:(MTLPixelFormat)fmt;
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

#endif // ZR_METAL_PRESENT_H

//! Zero-Impeller Native OpenGL ES 3.0 / OpenGL 3.3 Core 2D Vector, Analytic SDF,
//! Atlas, Layer, and Separable Gaussian `BackdropFilter` GPU Driver (`-Dbackend=native`).
//!
//! Replays `native_2d.FrameCompiler` buffers directly through header-free `GlProcs`,
//! pairing persistent 1x `NativeGlBacking` + 64px dirty-tile FBOs with zero-copy
//! `GlesVideoCompositor` across Linux (X11/Wayland DMABUF), Android (`AHardwareBuffer`),
//! and Windows/macOS (ANGLE).

const std = @import("std");
const geom = @import("../../core/geom.zig");
const compositor = @import("../../core/compositor.zig");
const scheduler = @import("../../core/scheduler.zig");
const gles_comp = @import("../gles_compositor.zig");
const n2d = @import("native_2d.zig");

const GlProcs = gles_comp.GlProcs;

const DATA_TEX_WIDTH: u32 = 2048;
const PRIMS_PER_ROW: usize = DATA_TEX_WIDTH / 8; // 8 x uvec4 (128B) per GpuPrim = 256 prims/row
const CLIPS_PER_ROW: usize = DATA_TEX_WIDTH / 4; // 4 x uvec4 (64B) per GpuClip = 512 clips/row
const MAX_LAYER_STACK: usize = 8;

comptime {
    std.debug.assert(@sizeOf(n2d.GpuVertex) == 48);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "pos") == 0);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "uv") == 8);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "color") == 16);
    std.debug.assert(@offsetOf(n2d.GpuVertex, "prim_idx") == 32);

    std.debug.assert(@sizeOf(n2d.GpuClip) == 64);
    std.debug.assert(@offsetOf(n2d.GpuClip, "rect") == 0);
    std.debug.assert(@offsetOf(n2d.GpuClip, "radii") == 16);
    std.debug.assert(@offsetOf(n2d.GpuClip, "inv_mat") == 32);
    std.debug.assert(@offsetOf(n2d.GpuClip, "inv_trans") == 48);
    std.debug.assert(@offsetOf(n2d.GpuClip, "px_scale") == 56);
    std.debug.assert(@offsetOf(n2d.GpuClip, "parent_idx") == 60);

    std.debug.assert(@sizeOf(n2d.GpuPrim) == 128);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "kind") == 0);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "clip_idx") == 4);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "px_scale") == 8);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "flags") == 12);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "rect") == 16);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "radii") == 32);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "color0") == 48);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "p0") == 64);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "p1") == 80);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "aux_rect") == 96);
    std.debug.assert(@offsetOf(n2d.GpuPrim, "aux_radii") == 112);
}

// ---- ESSL 3.00 / GLSL 330 Core 2D Vector/SDF/Atlas & Blur Shaders -----------

const kNative2DVsBody: [:0]const u8 =
    \\layout(location = 0) in vec2 a_pos;
    \\layout(location = 1) in vec2 a_uv;
    \\layout(location = 2) in vec4 a_color;
    \\layout(location = 3) in uint a_prim_idx;
    \\
    \\uniform vec2 u_target_origin;
    \\uniform vec2 u_target_size;
    \\
    \\out vec2 v_uv;
    \\out vec4 v_color;
    \\flat out uint v_prim_idx;
    \\
    \\void main() {
    \\  vec2 local_px = a_pos - u_target_origin;
    \\  vec2 ndc = vec2(
    \\    (local_px.x / u_target_size.x) * 2.0 - 1.0,
    \\    1.0 - (local_px.y / u_target_size.y) * 2.0
    \\  );
    \\  gl_Position = vec4(ndc, 0.0, 1.0);
    \\  v_uv = a_uv;
    \\  v_color = a_color;
    \\  v_prim_idx = a_prim_idx;
    \\}
;

const kNative2DFsBody: [:0]const u8 =
    \\in vec2 v_uv;
    \\in vec4 v_color;
    \\flat in uint v_prim_idx;
    \\out vec4 out_color;
    \\
    \\uniform vec2 u_target_origin;
    \\uniform vec2 u_target_size;
    \\uniform vec2 u_tex_uv_scale;
    \\uniform float u_mask_only;
    \\uniform int u_linear_mode;
    \\uniform sampler2D u_tex0;
    \\uniform usampler2D u_prim_tex;
    \\uniform usampler2D u_clip_tex;
    \\
    \\float zrSrgbToLinear1(float c) {
    \\  float a = abs(c);
    \\  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    \\  return (c < 0.0) ? -lin : lin;
    \\}
    \\
    \\vec3 zrDecodeSrgbToBacking(vec3 rgb, int mode) {
    \\  vec3 lin = vec3(zrSrgbToLinear1(rgb.r), zrSrgbToLinear1(rgb.g), zrSrgbToLinear1(rgb.b));
    \\  if (mode == 2) {
    \\    return vec3(
    \\      0.8224621 * lin.r + 0.1775380 * lin.g,
    \\      0.0331941 * lin.r + 0.9668058 * lin.g,
    \\      0.0170827 * lin.r + 0.0723974 * lin.g + 0.9105199 * lin.b
    \\    );
    \\  }
    \\  if (mode == 3) {
    \\    return vec3(
    \\      0.6274040 * lin.r + 0.3292820 * lin.g + 0.0433136 * lin.b,
    \\      0.0690970 * lin.r + 0.9195400 * lin.g + 0.0113612 * lin.b,
    \\      0.0163916 * lin.r + 0.0880132 * lin.g + 0.8955950 * lin.b
    \\    );
    \\  }
    \\  return lin;
    \\}
    \\
    \\float zrRRectSdf(vec2 p, vec4 rect, vec4 radii) {
    \\  vec2 half_sz = max(rect.zw * 0.5, vec2(0.0));
    \\  vec2 center = rect.xy + half_sz;
    \\  vec2 q = p - center;
    \\  float r = (q.y < 0.0)
    \\              ? ((q.x < 0.0) ? radii.x : radii.y)
    \\              : ((q.x >= 0.0) ? radii.z : radii.w);
    \\  r = clamp(r, 0.0, min(half_sz.x, half_sz.y));
    \\  vec2 d = abs(q) - half_sz + r;
    \\  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;
    \\}
    \\
    \\float zrErf(float x) {
    \\  float s = sign(x);
    \\  float a = abs(x);
    \\  float t = 1.0 + (0.278393 + (0.230389 + (0.000972 + 0.078108 * a) * a) * a) * a;
    \\  float t2 = t * t;
    \\  return s * (1.0 - 1.0 / (t2 * t2));
    \\}
    \\
    \\float zrBoxShadowCov(
    \\    vec2 lp,
    \\    float px_scale,
    \\    int flags,
    \\    vec4 rect,
    \\    vec4 radii,
    \\    float sigma,
    \\    vec4 aux_rect,
    \\    vec4 aux_radii) {
    \\  float sc = max(px_scale, 1e-4);
    \\  float raw = 0.0;
    \\  if (sigma <= 0.1) {
    \\    raw = clamp(0.5 - zrRRectSdf(lp, rect, radii) / sc, 0.0, 1.0);
    \\  } else {
    \\    vec2 half_sz = max(rect.zw * 0.5, vec2(0.0));
    \\    vec2 q = lp - (rect.xy + half_sz);
    \\    float y_lo = max(-half_sz.y, q.y - 3.0 * sigma);
    \\    float y_hi = min(half_sz.y, q.y + 3.0 * sigma);
    \\    if (y_hi > y_lo) {
    \\      float inv_s2 = 1.0 / (1.41421356 * sigma);
    \\      float min_h = min(half_sz.x, half_sz.y);
    \\      float step_y = (y_hi - y_lo) / 7.0;
    \\      float acc = 0.0;
    \\      for (int k = 0; k < 7; ++k) {
    \\        float yy = y_lo + (float(k) + 0.5) * step_y;
    \\        float ay = abs(yy);
    \\        float rL = clamp((yy < 0.0) ? radii.x : radii.w, 0.0, min_h);
    \\        float xL = -half_sz.x;
    \\        if (ay > half_sz.y - rL) {
    \\          float dy = ay - (half_sz.y - rL);
    \\          xL = -(half_sz.x - rL + sqrt(max(0.0, rL * rL - dy * dy)));
    \\        }
    \\        float rR = clamp((yy < 0.0) ? radii.y : radii.z, 0.0, min_h);
    \\        float xR = half_sz.x;
    \\        if (ay > half_sz.y - rR) {
    \\          float dy = ay - (half_sz.y - rR);
    \\          xR = (half_sz.x - rR + sqrt(max(0.0, rR * rR - dy * dy)));
    \\        }
    \\        float ix = 0.5 * (zrErf((xR - q.x) * inv_s2) - zrErf((xL - q.x) * inv_s2));
    \\        float zn = (yy - q.y) / sigma;
    \\        acc += ix * exp(-0.5 * zn * zn);
    \\      }
    \\      raw = clamp(acc * step_y / (2.50662827 * sigma), 0.0, 1.0);
    \\    }
    \\  }
    \\  if (flags == 0) {
    \\    float cut = clamp(0.5 + zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
    \\    return raw * cut;
    \\  } else if (flags == 2) {
    \\    float inner_cov = clamp(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
    \\    return max(0.0, raw - inner_cov);
    \\  } else {
    \\    float mask = clamp(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
    \\    return (1.0 - raw) * mask;
    \\  }
    \\}
    \\
    \\float zrEvalClips(vec2 root_px, int clip_idx) {
    \\  float cov = 1.0;
    \\  int ci = clip_idx;
    \\  for (int i = 0; i < 32 && ci >= 0; ++i) {
    \\    int crow = ci >> 9;
    \\    int cbase = (ci & 511) << 2;
    \\    vec4 c_rect = uintBitsToFloat(texelFetch(u_clip_tex, ivec2(cbase + 0, crow), 0));
    \\    vec4 c_radii = uintBitsToFloat(texelFetch(u_clip_tex, ivec2(cbase + 1, crow), 0));
    \\    vec4 c_inv_mat = uintBitsToFloat(texelFetch(u_clip_tex, ivec2(cbase + 2, crow), 0));
    \\    uvec4 c_tail = texelFetch(u_clip_tex, ivec2(cbase + 3, crow), 0);
    \\    vec2 c_inv_trans = uintBitsToFloat(c_tail.xy);
    \\    float c_px_scale = uintBitsToFloat(c_tail.z);
    \\    int c_parent = int(c_tail.w);
    \\    vec2 lp = vec2(
    \\      c_inv_mat.x * root_px.x + c_inv_mat.z * root_px.y + c_inv_trans.x,
    \\      c_inv_mat.y * root_px.x + c_inv_mat.w * root_px.y + c_inv_trans.y
    \\    );
    \\    float d = zrRRectSdf(lp, c_rect, c_radii);
    \\    cov *= clamp(0.5 - d / max(c_px_scale, 1e-4), 0.0, 1.0);
    \\    if (cov <= 0.0) return 0.0;
    \\    ci = c_parent;
    \\  }
    \\  return cov;
    \\}
    \\
    \\vec4 zrEvalBlendMode(vec4 fg, vec4 bg, int bmode, vec3 min_rgb, vec3 max_rgb) {
    \\  float sa = fg.a;
    \\  float da = bg.a;
    \\  float inv_sa = 1.0 - sa;
    \\  float inv_da = 1.0 - da;
    \\  float ua = clamp(sa + da * inv_sa, 0.0, 1.0);
    \\  if (bmode == 0) return vec4(0.0);
    \\  if (bmode == 1) return fg;
    \\  if (bmode == 2) return vec4(clamp(fg.rgb + bg.rgb * inv_sa, min_rgb, max_rgb), ua);
    \\  if (bmode == 3) return bg * inv_sa;
    \\  if (bmode == 4) return vec4(clamp(fg.rgb + bg.rgb, min_rgb, max_rgb), min(1.0, sa + da));
    \\  if (bmode == 5) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 6) return vec4(clamp(fg.rgb + bg.rgb - fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 7) {
    \\    vec3 ov_lo = 2.0 * fg.rgb * bg.rgb;
    \\    vec3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
    \\    vec3 blend_rgb = vec3(
    \\      (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
    \\      (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
    \\      (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
    \\    );
    \\    return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
    \\  }
    \\  if (bmode == 8) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + min(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  if (bmode == 9) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + max(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  if (bmode == 10) return vec4(clamp(fg.rgb * da, min_rgb, max_rgb), clamp(sa * da, 0.0, 1.0));
    \\  if (bmode == 11) return vec4(clamp(fg.rgb * da + bg.rgb * inv_sa, min_rgb, max_rgb), da);
    \\  if (bmode == 12) return vec4(clamp(fg.rgb * inv_da + bg.rgb, min_rgb, max_rgb), ua);
    \\  if (bmode == 13) return vec4(clamp(bg.rgb * sa, min_rgb, max_rgb), clamp(da * sa, 0.0, 1.0));
    \\  if (bmode == 14) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa, min_rgb, max_rgb), clamp(sa * inv_da + da * inv_sa, 0.0, 1.0));
    \\  if (bmode == 15) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + abs(fg.rgb * da - bg.rgb * sa), min_rgb, max_rgb), ua);
    \\  return bg;
    \\}
    \\
    \\vec4 zrApplyColorFilter(vec4 pm, int flags, vec4 r0, vec4 r1, vec4 r2, vec4 r3, vec4 aux) {
    \\  int cf_kind = (flags >> 2) & 3;
    \\  if (cf_kind == 0) return pm;
    \\  bool is_hdr = (u_linear_mode > 0);
    \\  vec3 min_rgb = is_hdr ? vec3(-65504.0) : vec3(0.0);
    \\  vec3 max_rgb = is_hdr ? vec3(65504.0) : vec3(1.0);
    \\  if (cf_kind == 1) {
    \\    float a = clamp(pm.a, 0.0, 1.0);
    \\    vec3 u = (a > 1e-5) ? clamp(pm.rgb / a, min_rgb, max_rgb) : vec3(0.0);
    \\    vec4 rgba = vec4(u, a);
    \\    vec3 out_rgb = clamp(vec3(
    \\      dot(r0, rgba) + aux.x,
    \\      dot(r1, rgba) + aux.y,
    \\      dot(r2, rgba) + aux.z
    \\    ), min_rgb, max_rgb);
    \\    float out_a = clamp(dot(r3, rgba) + aux.w, 0.0, 1.0);
    \\    return vec4(out_rgb * out_a, out_a);
    \\  }
    \\  vec4 fg = vec4(clamp(aux.rgb, min_rgb, max_rgb), clamp(aux.a, 0.0, 1.0));
    \\  vec4 bg = vec4(clamp(pm.rgb, min_rgb, max_rgb), clamp(pm.a, 0.0, 1.0));
    \\  int bmode = (flags >> 8) & 15;
    \\  return zrEvalBlendMode(fg, bg, bmode, min_rgb, max_rgb);
    \\}
    \\
    \\void main() {
    \\  int pidx = int(v_prim_idx);
    \\  int prow = pidx >> 8;
    \\  int pbase = (pidx & 255) << 3;
    \\  uvec4 t0 = texelFetch(u_prim_tex, ivec2(pbase + 0, prow), 0);
    \\  int prim_kind = int(t0.x);
    \\  int prim_clip_idx = int(t0.y);
    \\  float prim_px_scale = uintBitsToFloat(t0.z);
    \\  int prim_flags = int(t0.w);
    \\
    \\  // Top-down pixel (0,0) maps to gl_FragCoord.y == u_target_size.y in every FBO.
    \\  vec2 root_px = vec2(gl_FragCoord.x, u_target_size.y - gl_FragCoord.y) + u_target_origin;
    \\  float clip_cov = zrEvalClips(root_px, prim_clip_idx);
    \\  if (clip_cov <= 0.0) {
    \\    out_color = vec4(0.0);
    \\    return;
    \\  }
    \\
    \\  float sc = max(prim_px_scale, 1e-4);
    \\  vec4 out_col = vec4(0.0);
    \\  float geom_cov = 0.0;
    \\
    \\  if (prim_kind == 0) {
    \\    if (prim_flags == 1) {
    \\      vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\      geom_cov = clamp(v_color.a, 0.0, 1.0);
    \\      out_col = prim_color0 * geom_cov;
    \\    } else {
    \\      geom_cov = 1.0;
    \\      out_col = v_color;
    \\    }
    \\  } else if (prim_kind == 1) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\    float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\    float cov = clamp(0.5 - d / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    out_col = prim_color0 * cov;
    \\  } else if (prim_kind == 2) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\    vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\    float hw = max(prim_p0.x * 0.5, 0.0);
    \\    float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\    float cov = clamp(0.5 - (abs(d) - hw) / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    out_col = prim_color0 * cov;
    \\  } else if (prim_kind == 3) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\    float cov = clamp(0.5 - d / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    if (cov > 0.0) {
    \\      vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\      vec4 prim_p1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\      vec2 ab = prim_p0.zw - prim_p0.xy;
    \\      float denom = max(dot(ab, ab), 1e-6);
    \\      float t = clamp(dot(v_uv - prim_p0.xy, ab) / denom, 0.0, 1.0);
    \\      float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\      out_col = texture(u_tex0, vec2(u_coord, prim_p1.y)) * (prim_p1.x * cov);
    \\    }
    \\  } else if (prim_kind == 4) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\    float cov = clamp(0.5 - d / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    geom_cov = 0.0;
    \\    if (cov > 0.0) {
    \\      vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\      vec4 prim_p1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\      vec4 prim_aux_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 6, prow), 0));
    \\      float t = 0.0;
    \\      bool valid = false;
    \\      if (prim_aux_rect.w < 0.5) {
    \\        float rx = max(prim_p0.z, 1e-6);
    \\        float ry = max((prim_p0.w > 0.0) ? prim_p0.w : prim_p0.z, 1e-6);
    \\        t = clamp(length((v_uv - prim_p0.xy) / vec2(rx, ry)), 0.0, 1.0);
    \\        valid = true;
    \\      } else {
    \\        vec2 cd = prim_p0.xy - prim_aux_rect.xy;
    \\        float r0 = prim_aux_rect.z;
    \\        float dr = prim_p0.z - r0;
    \\        vec2 pd = v_uv - prim_aux_rect.xy;
    \\        float a = dot(cd, cd) - dr * dr;
    \\        float b = dot(pd, cd) + r0 * dr;
    \\        float c = dot(pd, pd) - r0 * r0;
    \\        if (abs(a) < 1e-6) {
    \\          if (abs(b) > 1e-6) {
    \\            float tc = c / (2.0 * b);
    \\            if (r0 + tc * dr >= 0.0) { t = clamp(tc, 0.0, 1.0); valid = true; }
    \\          }
    \\        } else {
    \\          float disc = b * b - a * c;
    \\          if (disc >= 0.0) {
    \\            float s = sqrt(disc);
    \\            float t1 = (b + s) / a;
    \\            float t2 = (b - s) / a;
    \\            float tmax = max(t1, t2);
    \\            float tmin = min(t1, t2);
    \\            if (r0 + tmax * dr >= 0.0) { t = clamp(tmax, 0.0, 1.0); valid = true; }
    \\            else if (r0 + tmin * dr >= 0.0) { t = clamp(tmin, 0.0, 1.0); valid = true; }
    \\          }
    \\        }
    \\      }
    \\      if (valid) {
    \\        geom_cov = cov;
    \\        float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\        out_col = texture(u_tex0, vec2(u_coord, prim_p1.y)) * (prim_p1.x * cov);
    \\      }
    \\    }
    \\  } else if (prim_kind == 5) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\    vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\    vec4 prim_aux_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 6, prow), 0));
    \\    vec4 prim_aux_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 7, prow), 0));
    \\    float cov = zrBoxShadowCov(v_uv, prim_px_scale, prim_flags, prim_rect, prim_radii, prim_p0.x, prim_aux_rect, prim_aux_radii);
    \\    geom_cov = cov;
    \\    out_col = prim_color0 * cov;
    \\  } else if (prim_kind == 6) {
    \\    vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\    vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\    vec4 prim_p1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\    vec2 pa = v_uv - prim_p0.xy;
    \\    vec2 ba = prim_p0.zw - prim_p0.xy;
    \\    float denom = dot(ba, ba);
    \\    float h = (denom > 1e-6) ? clamp(dot(pa, ba) / denom, 0.0, 1.0) : 0.0;
    \\    float dist = length(pa - ba * h) - prim_p1.x;
    \\    float cov = clamp(0.5 - dist / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    out_col = prim_color0 * cov;
    \\  } else if (prim_kind == 7) {
    \\    vec4 prim_color0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 3, prow), 0));
    \\    int base_mode = prim_flags & 3;
    \\    if (base_mode == 2) {
    \\      vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\      vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\      vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\      float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\      float cov = clamp(0.5 - d / sc, 0.0, 1.0);
    \\      geom_cov = cov;
    \\      if (cov > 0.0) {
    \\        vec2 half_texel = prim_p0.zw * 0.5;
    \\        vec2 norm_uv = clamp((root_px - prim_p0.xy) * prim_p0.zw, half_texel, 1.0 - half_texel);
    \\        vec2 tuv = vec2(norm_uv.x * u_tex_uv_scale.x, 1.0 - norm_uv.y * u_tex_uv_scale.y);
    \\        out_col = texture(u_tex0, tuv) * (prim_color0.a * cov);
    \\      }
    \\    } else if (base_mode == 1) {
    \\      geom_cov = 1.0;
    \\      vec2 tuv = vec2(v_uv.x * u_tex_uv_scale.x, 1.0 - v_uv.y * u_tex_uv_scale.y);
    \\      vec4 c = texture(u_tex0, tuv);
    \\      if (((prim_flags >> 2) & 3) != 0) {
    \\        vec4 r0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\        vec4 r1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\        vec4 r2 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\        vec4 r3 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\        vec4 aux = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 6, prow), 0));
    \\        c = zrApplyColorFilter(c, prim_flags, r0, r1, r2, r3, aux);
    \\      }
    \\      out_col = c * prim_color0.a;
    \\    } else {
    \\      geom_cov = 1.0;
    \\      vec4 raw = texture(u_tex0, v_uv * u_tex_uv_scale);
    \\      vec4 c;
    \\      if ((prim_flags & 64) != 0) {
    \\        c = raw;
    \\        if ((prim_flags & 128) != 0 && u_linear_mode > 0) {
    \\          float a = clamp(c.a, 0.0, 1.0);
    \\          vec3 u = (a > 1e-5)
    \\            ? max(vec3(0.0), zrDecodeSrgbToBacking(clamp(c.rgb / a, vec3(0.0), vec3(1.0)), u_linear_mode))
    \\            : vec3(0.0);
    \\          c = vec4(u * a, a);
    \\        }
    \\      } else {
    \\        vec3 rgb = ((prim_flags & 128) != 0 && u_linear_mode > 0)
    \\          ? max(vec3(0.0), zrDecodeSrgbToBacking(raw.rgb, u_linear_mode))
    \\          : raw.rgb;
    \\        c = vec4(rgb * raw.a, raw.a);
    \\      }
    \\      if ((prim_flags & 16) != 0) {
    \\        if ((prim_flags & 32) != 0) {
    \\          c = vec4(c.rgb * v_color.rgb + max(c.a - c.rgb, vec3(0.0)) * prim_color0.rgb * v_color.a, c.a * v_color.a);
    \\        } else {
    \\          c = c * v_color;
    \\        }
    \\      }
    \\      if (((prim_flags >> 2) & 3) != 0) {
    \\        vec4 r0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\        vec4 r1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\        vec4 r2 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\        vec4 r3 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\        vec4 aux = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 6, prow), 0));
    \\        c = zrApplyColorFilter(c, prim_flags, r0, r1, r2, r3, aux);
    \\      }
    \\      out_col = c * prim_color0.a;
    \\    }
    \\  } else if (prim_kind == 8) {
    \\    vec4 s = texture(u_tex0, v_uv);
    \\    if ((prim_flags & 1) != 0) {
    \\      geom_cov = s.a;
    \\      vec4 c = s;
    \\      if ((prim_flags & 128) != 0 && u_linear_mode > 0 && c.a > 1e-5) {
    \\        vec3 lin = max(vec3(0.0), zrDecodeSrgbToBacking(c.rgb / c.a, u_linear_mode));
    \\        c = vec4(lin * c.a, c.a);
    \\      }
    \\      if (((prim_flags >> 2) & 3) != 0) {
    \\        vec4 r0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\        vec4 r1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\        vec4 r2 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\        vec4 r3 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\        vec4 aux = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 6, prow), 0));
    \\        c = zrApplyColorFilter(c, prim_flags, r0, r1, r2, r3, aux);
    \\      }
    \\      out_col = c * v_color.a;
    \\    } else {
    \\      float alpha = ((prim_flags & 2) != 0) ? s.a : s.r;
    \\      geom_cov = alpha;
    \\      out_col = v_color * alpha;
    \\    }
    \\  } else if (prim_kind == 9) {
    \\    vec4 prim_rect = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 1, prow), 0));
    \\    vec4 prim_radii = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 2, prow), 0));
    \\    float d = zrRRectSdf(v_uv, prim_rect, prim_radii);
    \\    float cov = clamp(0.5 - d / sc, 0.0, 1.0);
    \\    geom_cov = cov;
    \\    if (cov > 0.0) {
    \\      vec4 prim_p0 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 4, prow), 0));
    \\      vec4 prim_p1 = uintBitsToFloat(texelFetch(u_prim_tex, ivec2(pbase + 5, prow), 0));
    \\      vec2 rel = v_uv - prim_p0.xy;
    \\      float turn = (abs(rel.x) + abs(rel.y) > 1e-6) ? (atan(rel.y, rel.x) * 0.159154943) : 0.0;
    \\      if (turn < 0.0) turn += 1.0;
    \\      float t = clamp((turn - prim_p0.z) * prim_p0.w, 0.0, 1.0);
    \\      float u_coord = (t * 255.0 + 0.5) / 256.0;
    \\      out_col = texture(u_tex0, vec2(u_coord, prim_p1.y)) * (prim_p1.x * cov);
    \\    }
    \\  }
    \\
    \\  int mask_mode = int(u_mask_only + 0.5);
    \\  if (mask_mode == 1) { out_color = vec4(0.0, 0.0, 0.0, geom_cov * clip_cov); return; }
    \\  if (mask_mode == 2) { out_color = vec4(0.0, 0.0, 0.0, max(0.0, (geom_cov - out_col.a) * clip_cov)); return; }
    \\  if (mask_mode == 3) { out_color = vec4(out_col.rgb * clip_cov, max(0.0, (geom_cov - out_col.a) * clip_cov)); return; }
    \\  out_color = out_col * clip_cov;
    \\}
;

const kBlurVsBody: [:0]const u8 =
    \\uniform vec2 u_dst_size;
    \\uniform vec2 u_target_tex_size;
    \\
    \\void main() {
    \\  const vec2 corners[6] = vec2[6](
    \\    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    \\    vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    \\  );
    \\  vec2 c = corners[gl_VertexID];
    \\  vec2 dst_px = c * u_dst_size;
    \\  vec2 ndc = vec2(
    \\    (dst_px.x / u_target_tex_size.x) * 2.0 - 1.0,
    \\    1.0 - (dst_px.y / u_target_tex_size.y) * 2.0
    \\  );
    \\  gl_Position = vec4(ndc, 0.0, 1.0);
    \\}
;

const kBlurFsBody: [:0]const u8 =
    \\out vec4 out_color;
    \\uniform vec2 u_target_tex_size;
    \\uniform vec2 u_inv_src_size;
    \\uniform vec2 u_src_offset;
    \\uniform vec2 u_src_min;
    \\uniform vec2 u_src_max;
    \\uniform vec2 u_dir;
    \\uniform float u_sigma;
    \\uniform int u_radius;
    \\uniform sampler2D u_src_tex;
    \\
    \\vec2 sampleTopDownUv(vec2 p) {
    \\  return vec2(p.x * u_inv_src_size.x, 1.0 - p.y * u_inv_src_size.y);
    \\}
    \\
    \\void main() {
    \\  vec2 local_dst_px = vec2(gl_FragCoord.x, u_target_tex_size.y - gl_FragCoord.y);
    \\  vec2 base_px = u_src_offset + local_dst_px;
    \\  if (u_radius <= 0 || u_sigma <= 0.1) {
    \\    out_color = texture(u_src_tex, sampleTopDownUv(clamp(base_px, u_src_min, u_src_max)));
    \\    return;
    \\  }
    \\  float inv_2s2 = 0.5 / (u_sigma * u_sigma);
    \\  vec4 acc = texture(u_src_tex, sampleTopDownUv(clamp(base_px, u_src_min, u_src_max)));
    \\  float w_sum = 1.0;
    \\  int r = min(u_radius, 48);
    \\  for (int i = 1; i <= r; i += 2) {
    \\    float fi = float(i);
    \\    float wa = exp(-fi * fi * inv_2s2);
    \\    float off = fi;
    \\    float wt = wa;
    \\    if (i + 1 <= r) {
    \\      float fj = float(i + 1);
    \\      float wb = exp(-fj * fj * inv_2s2);
    \\      wt = wa + wb;
    \\      off = (fi * wa + fj * wb) / max(wt, 1e-12);
    \\    }
    \\    vec2 p_pos = clamp(base_px + u_dir * off, u_src_min, u_src_max);
    \\    vec2 p_neg = clamp(base_px - u_dir * off, u_src_min, u_src_max);
    \\    acc += (texture(u_src_tex, sampleTopDownUv(p_pos)) +
    \\            texture(u_src_tex, sampleTopDownUv(p_neg))) * wt;
    \\    w_sum += 2.0 * wt;
    \\  }
    \\  out_color = acc / w_sum;
    \\}
;

const kEsslHeader: [:0]const u8 =
    "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\n";
const kGlsl330Header: [:0]const u8 = "#version 330 core\n";

const kNative2DVsEssl: [:0]const u8 = kEsslHeader ++ kNative2DVsBody;
const kNative2DFsEssl: [:0]const u8 = kEsslHeader ++ kNative2DFsBody;
const kBlendVsBody: [:0]const u8 =
    \\uniform vec4 u_dst_rect;
    \\uniform vec2 u_parent_tex_size;
    \\
    \\out vec2 v_local_px;
    \\
    \\void main() {
    \\  const vec2 corners[6] = vec2[6](
    \\    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    \\    vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    \\  );
    \\  vec2 local_px = corners[gl_VertexID] * u_dst_rect.zw;
    \\  vec2 parent_px = u_dst_rect.xy + local_px;
    \\  vec2 ndc = vec2(
    \\    (parent_px.x / u_parent_tex_size.x) * 2.0 - 1.0,
    \\    1.0 - (parent_px.y / u_parent_tex_size.y) * 2.0
    \\  );
    \\  gl_Position = vec4(ndc, 0.0, 1.0);
    \\  v_local_px = local_px;
    \\}
;

const kBlendFsBody: [:0]const u8 =
    \\in vec2 v_local_px;
    \\out vec4 out_color;
    \\
    \\uniform vec2 u_inv_src_size;
    \\uniform vec2 u_inv_dst_size;
    \\uniform int u_mode;
    \\uniform int u_linear_mode;
    \\uniform sampler2D u_src_tex;
    \\uniform sampler2D u_dst_tex;
    \\
    \\void main() {
    \\  vec2 src_uv = vec2(v_local_px.x * u_inv_src_size.x, 1.0 - v_local_px.y * u_inv_src_size.y);
    \\  vec2 dst_uv = vec2(v_local_px.x * u_inv_dst_size.x, 1.0 - v_local_px.y * u_inv_dst_size.y);
    \\  vec4 src = texture(u_src_tex, src_uv);
    \\  vec4 dst = texture(u_dst_tex, dst_uv);
    \\  vec3 min_rgb = (u_linear_mode > 0) ? vec3(-65504.0) : vec3(0.0);
    \\  vec3 max_rgb = (u_linear_mode > 0) ? vec3(65504.0) : vec3(1.0);
    \\  vec4 fg = vec4(clamp(src.rgb, min_rgb, max_rgb), clamp(src.a, 0.0, 1.0));
    \\  vec4 bg = vec4(clamp(dst.rgb, min_rgb, max_rgb), clamp(dst.a, 0.0, 1.0));
    \\  float sa = fg.a;
    \\  float da = bg.a;
    \\  float inv_sa = 1.0 - sa;
    \\  float inv_da = 1.0 - da;
    \\  float ua = clamp(sa + da * inv_sa, 0.0, 1.0);
    \\  vec3 blend_rgb;
    \\  if (u_mode == 0) {
    \\    vec3 ov_lo = 2.0 * fg.rgb * bg.rgb;
    \\    vec3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
    \\    blend_rgb = vec3(
    \\      (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
    \\      (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
    \\      (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
    \\    );
    \\  } else if (u_mode == 1) {
    \\    blend_rgb = min(fg.rgb * da, bg.rgb * sa);
    \\  } else if (u_mode == 2) {
    \\    blend_rgb = max(fg.rgb * da, bg.rgb * sa);
    \\  } else {
    \\    blend_rgb = abs(fg.rgb * da - bg.rgb * sa);
    \\  }
    \\  out_color = vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
    \\}
;

const kBlurVsEssl: [:0]const u8 = kEsslHeader ++ kBlurVsBody;
const kBlurFsEssl: [:0]const u8 = kEsslHeader ++ kBlurFsBody;
const kBlendVsEssl: [:0]const u8 = kEsslHeader ++ kBlendVsBody;
const kBlendFsEssl: [:0]const u8 = kEsslHeader ++ kBlendFsBody;

const kNative2DVsGlsl330: [:0]const u8 = kGlsl330Header ++ kNative2DVsBody;
const kNative2DFsGlsl330: [:0]const u8 = kGlsl330Header ++ kNative2DFsBody;
const kBlurVsGlsl330: [:0]const u8 = kGlsl330Header ++ kBlurVsBody;
const kBlurFsGlsl330: [:0]const u8 = kGlsl330Header ++ kBlurFsBody;
const kBlendVsGlsl330: [:0]const u8 = kGlsl330Header ++ kBlendVsBody;
const kBlendFsGlsl330: [:0]const u8 = kGlsl330Header ++ kBlendFsBody;

// ---- Per-Window Persistent 1x Backing + 64px Dirty-Tile Color FBOs ----------

fn createColorTargetFormat(gl: GlProcs, w: i32, h: i32, want_f16: bool) ?struct { fbo: u32, tex: u32, is_f16: bool } {
    if (w <= 0 or h <= 0) return null;
    if (want_f16) {
        _ = gl.getError();
        var tex16: u32 = 0;
        gl.genTextures(1, &tex16);
        if (tex16 != 0) {
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex16);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                @intCast(GlProcs.GL_RGBA16F),
                w,
                h,
                0,
                GlProcs.GL_RGBA,
                GlProcs.GL_HALF_FLOAT,
                null,
            );
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, 0);
            if (gl.getError() == GlProcs.GL_NO_ERROR) {
                var fbo16: u32 = 0;
                gl.genFramebuffers(1, &fbo16);
                if (fbo16 != 0) {
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo16);
                    gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, tex16, 0);
                    const complete16 = gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE;
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
                    if (complete16 and gl.getError() == GlProcs.GL_NO_ERROR) {
                        return .{ .fbo = fbo16, .tex = tex16, .is_f16 = true };
                    }
                    gl.deleteFramebuffers(1, &fbo16);
                }
            }
            gl.deleteTextures(1, &tex16);
        }
    }

    var tex: u32 = 0;
    gl.genTextures(1, &tex);
    if (tex == 0) return null;

    gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
    gl.texImage2D(
        GlProcs.GL_TEXTURE_2D,
        0,
        @intCast(GlProcs.GL_RGBA8),
        w,
        h,
        0,
        GlProcs.GL_RGBA,
        GlProcs.GL_UNSIGNED_BYTE,
        null,
    );
    gl.bindTexture(GlProcs.GL_TEXTURE_2D, 0);

    var fbo: u32 = 0;
    gl.genFramebuffers(1, &fbo);
    if (fbo == 0) {
        gl.deleteTextures(1, &tex);
        return null;
    }
    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, tex, 0);
    const complete = gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, 0);
    if (!complete) {
        gl.deleteFramebuffers(1, &fbo);
        gl.deleteTextures(1, &tex);
        return null;
    }
    return .{ .fbo = fbo, .tex = tex, .is_f16 = false };
}

pub const NativeGlBacking = struct {
    backing_fbo: u32 = 0,
    backing_tex: u32 = 0,
    full_w: i32 = 0,
    full_h: i32 = 0,
    backing_is_f16: bool = false,
    backing_req_f16: bool = false,
    valid: bool = false,

    tile_fbo: u32 = 0,
    tile_tex: u32 = 0,
    tile_w: i32 = 0,
    tile_h: i32 = 0,
    tile_is_f16: bool = false,
    tile_req_f16: bool = false,

    // Per-context GL container objects (VAO / FBO are NOT shared across GLES share contexts).
    vao: u32 = 0,
    vao_vbo: u32 = 0,
    empty_vao: u32 = 0,
    layer_pool: [MAX_LAYER_STACK]PooledTarget = @splat(.{}),
    blur_ping: PooledTarget = .{},
    blur_pong: PooledTarget = .{},

    pub fn ensureContextObjects(self: *NativeGlBacking, gl: GlProcs, vbo: u32) bool {
        if (self.vao != 0 and self.vao_vbo == vbo and self.empty_vao != 0) {
            return true;
        }
        if (vbo == 0) return false;
        const gva = gl.genVertexArrays orelse return false;
        const bva = gl.bindVertexArray orelse return false;
        const bb = gl.bindBuffer orelse return false;
        const evaa = gl.enableVertexAttribArray orelse return false;
        const vap = gl.vertexAttribPointer orelse return false;
        const vaip = gl.vertexAttribIPointer orelse return false;

        if (self.vao == 0) {
            gva(1, &self.vao);
            if (self.vao == 0) return false;
        }
        if (self.vao_vbo != vbo) {
            bva(self.vao);
            bb(GlProcs.GL_ARRAY_BUFFER, vbo);
            evaa(0);
            vap(0, 2, GlProcs.GL_FLOAT, GlProcs.GL_FALSE, @sizeOf(n2d.GpuVertex), null);
            evaa(1);
            vap(1, 2, GlProcs.GL_FLOAT, GlProcs.GL_FALSE, @sizeOf(n2d.GpuVertex), @ptrFromInt(8));
            evaa(2);
            vap(2, 4, GlProcs.GL_FLOAT, GlProcs.GL_FALSE, @sizeOf(n2d.GpuVertex), @ptrFromInt(16));
            evaa(3);
            vaip(3, 1, GlProcs.GL_UNSIGNED_INT, @sizeOf(n2d.GpuVertex), @ptrFromInt(32));
            bva(0);
            self.vao_vbo = vbo;
        }
        if (self.empty_vao == 0) {
            gva(1, &self.empty_vao);
            if (self.empty_vao == 0) return false;
        }
        return true;
    }

    pub fn destroyBacking(self: *NativeGlBacking, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.backing_fbo != 0) gl.deleteFramebuffers(1, &self.backing_fbo);
            if (self.backing_tex != 0) gl.deleteTextures(1, &self.backing_tex);
        }
        self.backing_fbo = 0;
        self.backing_tex = 0;
        self.full_w = 0;
        self.full_h = 0;
        self.backing_is_f16 = false;
        self.backing_req_f16 = false;
        self.valid = false;
    }

    pub fn destroyTile(self: *NativeGlBacking, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.tile_fbo != 0) gl.deleteFramebuffers(1, &self.tile_fbo);
            if (self.tile_tex != 0) gl.deleteTextures(1, &self.tile_tex);
        }
        self.tile_fbo = 0;
        self.tile_tex = 0;
        self.tile_w = 0;
        self.tile_h = 0;
        self.tile_is_f16 = false;
        self.tile_req_f16 = false;
    }

    pub fn destroyAll(self: *NativeGlBacking, gl_opt: ?GlProcs) void {
        for (&self.layer_pool) |*lp| lp.destroy(gl_opt);
        self.blur_ping.destroy(gl_opt);
        self.blur_pong.destroy(gl_opt);
        if (gl_opt) |gl| {
            if (self.vao != 0) {
                if (gl.deleteVertexArrays) |dva| dva(1, &self.vao);
            }
            if (self.empty_vao != 0) {
                if (gl.deleteVertexArrays) |dva| dva(1, &self.empty_vao);
            }
        }
        self.vao = 0;
        self.vao_vbo = 0;
        self.empty_vao = 0;
        self.destroyTile(gl_opt);
        self.destroyBacking(gl_opt);
    }

    pub fn isValidFor(self: *const NativeGlBacking, w: i32, h: i32) bool {
        return self.isValidForFormat(w, h, false);
    }

    pub fn isValidForFormat(self: *const NativeGlBacking, w: i32, h: i32, want_f16: bool) bool {
        return self.valid and self.backing_fbo != 0 and self.backing_tex != 0 and
            self.full_w == w and self.full_h == h and self.backing_req_f16 == want_f16;
    }

    pub fn ensureBacking(self: *NativeGlBacking, gl: GlProcs, w: i32, h: i32) bool {
        return self.ensureBackingFormat(gl, w, h, false);
    }

    pub fn ensureBackingFormat(self: *NativeGlBacking, gl: GlProcs, w: i32, h: i32, want_f16: bool) bool {
        if (self.backing_fbo != 0 and self.backing_tex != 0 and self.full_w == w and self.full_h == h and self.backing_req_f16 == want_f16) {
            return true;
        }
        self.destroyBacking(gl);
        const rt = createColorTargetFormat(gl, w, h, want_f16) orelse return false;
        self.backing_fbo = rt.fbo;
        self.backing_tex = rt.tex;
        self.full_w = w;
        self.full_h = h;
        self.backing_is_f16 = rt.is_f16;
        self.backing_req_f16 = want_f16;
        self.valid = false;
        return true;
    }

    pub fn ensureTile(self: *NativeGlBacking, gl: GlProcs, w: i32, h: i32) bool {
        return self.ensureTileFormat(gl, w, h, false);
    }

    pub fn ensureTileFormat(self: *NativeGlBacking, gl: GlProcs, w: i32, h: i32, want_f16: bool) bool {
        if (w <= 0 or h <= 0) return false;
        const want_w: i32 = (w + 63) & ~@as(i32, 63);
        const want_h: i32 = (h + 63) & ~@as(i32, 63);
        const want_area: i64 = @as(i64, want_w) * @as(i64, want_h);
        if (self.tile_fbo != 0 and self.tile_tex != 0 and self.tile_req_f16 == want_f16 and
            self.tile_w >= want_w and self.tile_h >= want_h and
            @as(i64, self.tile_w) * @as(i64, self.tile_h) <= WARM_RT_MAX_PIXELS)
        {
            return true;
        }
        var alloc_w = want_w;
        var alloc_h = want_h;
        if (want_area <= WARM_RT_MAX_PIXELS and self.tile_fbo != 0 and self.tile_req_f16 == want_f16 and
            @as(i64, self.tile_w) * @as(i64, self.tile_h) <= WARM_RT_MAX_PIXELS)
        {
            if (self.tile_w > alloc_w) alloc_w = self.tile_w;
            if (self.tile_h > alloc_h) alloc_h = self.tile_h;
        }
        self.destroyTile(gl);
        const rt = createColorTargetFormat(gl, alloc_w, alloc_h, want_f16) orelse return false;
        self.tile_fbo = rt.fbo;
        self.tile_tex = rt.tex;
        self.tile_w = alloc_w;
        self.tile_h = alloc_h;
        self.tile_is_f16 = rt.is_f16;
        self.tile_req_f16 = want_f16;
        return true;
    }
};

// ---- Shared GLES 3.0 / GL 3.3 Native 2D Renderer ----------------------------

const Prog2D = struct {
    prog: u32 = 0,
    u_target_origin: i32 = -1,
    u_target_size: i32 = -1,
    u_tex_uv_scale: i32 = -1,
    u_mask_only: i32 = -1,
    u_linear_mode: i32 = -1,
    u_tex0: i32 = -1,
    u_prim_tex: i32 = -1,
    u_clip_tex: i32 = -1,
};

const ProgBlur = struct {
    prog: u32 = 0,
    u_dst_size: i32 = -1,
    u_target_tex_size: i32 = -1,
    u_inv_src_size: i32 = -1,
    u_src_offset: i32 = -1,
    u_src_min: i32 = -1,
    u_src_max: i32 = -1,
    u_dir: i32 = -1,
    u_sigma: i32 = -1,
    u_radius: i32 = -1,
    u_src_tex: i32 = -1,
};

const ProgBlend = struct {
    prog: u32 = 0,
    u_dst_rect: i32 = -1,
    u_parent_tex_size: i32 = -1,
    u_inv_src_size: i32 = -1,
    u_inv_dst_size: i32 = -1,
    u_mode: i32 = -1,
    u_linear_mode: i32 = -1,
    u_src_tex: i32 = -1,
    u_dst_tex: i32 = -1,
};

const WARM_RT_MAX_PIXELS: i64 = 512 * 512;

const PooledTarget = struct {
    fbo: u32 = 0,
    tex: u32 = 0,
    w: i32 = 0,
    h: i32 = 0,
    is_f16: bool = false,
    req_f16: bool = false,

    fn destroy(self: *PooledTarget, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.fbo != 0) gl.deleteFramebuffers(1, &self.fbo);
            if (self.tex != 0) gl.deleteTextures(1, &self.tex);
        }
        self.* = .{};
    }

    fn ensure(self: *PooledTarget, gl: GlProcs, min_w: i32, min_h: i32, want_f16: bool) bool {
        if (min_w <= 0 or min_h <= 0) return false;
        var alloc_w: i32 = (min_w + 63) & ~@as(i32, 63);
        var alloc_h: i32 = (min_h + 63) & ~@as(i32, 63);
        if (self.fbo != 0 and self.tex != 0 and self.req_f16 == want_f16 and self.w >= alloc_w and self.h >= alloc_h) {
            return true;
        }
        if (self.fbo != 0 and self.req_f16 == want_f16) {
            if (self.w > alloc_w) alloc_w = self.w;
            if (self.h > alloc_h) alloc_h = self.h;
        }
        self.destroy(gl);
        const rt = createColorTargetFormat(gl, alloc_w, alloc_h, want_f16) orelse return false;
        self.fbo = rt.fbo;
        self.tex = rt.tex;
        self.w = alloc_w;
        self.h = alloc_h;
        self.is_f16 = rt.is_f16;
        self.req_f16 = want_f16;
        return true;
    }

    fn noteFrameUsage(self: *PooledTarget, gl: GlProcs, used_w: i32, used_h: i32) void {
        if (self.fbo == 0) return;
        if (used_w <= 0 or used_h <= 0 or @as(i64, self.w) * @as(i64, self.h) > WARM_RT_MAX_PIXELS) {
            self.destroy(gl);
        }
    }
};

/// Offscreen OpenGL ES 3.0 render target (`RGBA8` / `RGBA16F`) with top-left `Y-down`
/// CPU readback via `glReadPixels` + in-place vertical row flip.
pub const GlesOffscreenTarget = struct {
    gl: GlProcs,
    fbo: u32 = 0,
    tex: u32 = 0,
    width: u32 = 0,
    height: u32 = 0,
    format: scheduler.CpuRgbaFormat = .rgba8_premul,

    pub fn init(gl: GlProcs, width: u32, height: u32) !GlesOffscreenTarget {
        return initWithFormat(gl, width, height, .rgba8_premul);
    }

    pub fn initWithFormat(gl: GlProcs, width: u32, height: u32, format: scheduler.CpuRgbaFormat) !GlesOffscreenTarget {
        if (width == 0 or height == 0 or width > std.math.maxInt(i32) or height > std.math.maxInt(i32)) {
            return error.InvalidDimensions;
        }
        if (format == .rgb10a2_unorm) return error.UnsupportedBackend;
        const want_f16 = (format == .rgba16f_premul);
        const guard = gles_comp.GlStateGuard.capture(gl);
        defer guard.restore(gl);

        const rt = createColorTargetFormat(gl, @intCast(width), @intCast(height), want_f16) orelse
            return error.GlesOffscreenAllocFailed;
        if (want_f16 and !rt.is_f16) {
            gl.deleteFramebuffers(1, &rt.fbo);
            gl.deleteTextures(1, &rt.tex);
            return error.UnsupportedBackend;
        }
        return .{
            .gl = gl,
            .fbo = rt.fbo,
            .tex = rt.tex,
            .width = width,
            .height = height,
            .format = format,
        };
    }

    pub fn deinit(self: *GlesOffscreenTarget) void {
        if (self.fbo != 0) self.gl.deleteFramebuffers(1, &self.fbo);
        if (self.tex != 0) self.gl.deleteTextures(1, &self.tex);
        self.fbo = 0;
        self.tex = 0;
        self.width = 0;
        self.height = 0;
    }

    pub fn presentTarget(self: *const GlesOffscreenTarget) scheduler.PresentTarget {
        return .{ .gl_fbo = self.fbo };
    }

    pub fn bytesPerPixel(self: *const GlesOffscreenTarget) usize {
        return self.format.bytesPerPixel();
    }

    pub fn readRgba(self: *const GlesOffscreenTarget, out_rgba: []u8) bool {
        return self.readBytes(out_rgba);
    }

    pub fn readBytes(self: *const GlesOffscreenTarget, out_bytes: []u8) bool {
        const read_px = self.gl.readPixels orelse return false;
        if (self.fbo == 0 or self.width == 0 or self.height == 0) return false;
        const bpp = self.bytesPerPixel();
        const row_bytes = std.math.mul(usize, self.width, bpp) catch return false;
        const needed = std.math.mul(usize, row_bytes, self.height) catch return false;
        if (out_bytes.len < needed) return false;

        const guard = gles_comp.GlStateGuard.capture(self.gl);
        defer guard.restore(self.gl);

        self.gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, self.fbo);
        self.gl.pixelStorei(GlProcs.GL_PACK_ALIGNMENT, if (bpp == 8) 2 else 1);
        const px_type: u32 = if (self.format == .rgba16f_premul) GlProcs.GL_HALF_FLOAT else GlProcs.GL_UNSIGNED_BYTE;
        read_px(0, 0, @intCast(self.width), @intCast(self.height), GlProcs.GL_RGBA, px_type, out_bytes.ptr);

        // Flip GL bottom-up origin into unified top-left Y-down origin in-place.
        var y_top: usize = 0;
        var y_bot: usize = @as(usize, self.height) - 1;
        while (y_top < y_bot) : ({
            y_top += 1;
            y_bot -= 1;
        }) {
            const top_row = out_bytes[y_top * row_bytes ..][0..row_bytes];
            const bot_row = out_bytes[y_bot * row_bytes ..][0..row_bytes];
            for (top_row, bot_row) |*a, *b| {
                const tmp = a.*;
                a.* = b.*;
                b.* = tmp;
            }
        }
        return true;
    }
};

pub const NativeGles2D = struct {
    prog_2d: ?Prog2D = null,
    prog_blur: ?ProgBlur = null,
    prog_blend: ?ProgBlend = null,
    vbo: u32 = 0,
    linear_sampler: u32 = 0,
    nearest_sampler: u32 = 0,
    white_tex: u32 = 0,
    glyph_tex: u32 = 0,
    glyph_w: u32 = 0,
    glyph_h: u32 = 0,
    glyph_fmt: AtlasFormat = .r8,
    glyph_color_tex: u32 = 0,
    glyph_color_w: u32 = 0,
    glyph_color_h: u32 = 0,
    glyph_color_fmt: AtlasFormat = .rgba8,
    grad_tex: u32 = 0,
    grad_w: u32 = 0,
    grad_h: u32 = 0,
    grad_fmt: AtlasFormat = .rgba8,
    prim_tex: u32 = 0,
    prim_tex_rows: u32 = 0,
    clip_tex: u32 = 0,
    clip_tex_rows: u32 = 0,
    last_err: ?scheduler.PresentError = null,

    const AtlasFormat = enum { rgba8, rgba16f, r8 };

    pub fn destroy(self: *NativeGles2D, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.prog_2d) |p| gl.deleteProgram(p.prog);
            if (self.prog_blur) |p| gl.deleteProgram(p.prog);
            if (self.prog_blend) |p| gl.deleteProgram(p.prog);
            if (self.vbo != 0) {
                if (gl.deleteBuffers) |db| db(1, &self.vbo);
            }
            if (self.linear_sampler != 0) {
                if (gl.deleteSamplers) |ds| ds(1, &self.linear_sampler);
            }
            if (self.nearest_sampler != 0) {
                if (gl.deleteSamplers) |ds| ds(1, &self.nearest_sampler);
            }
            for ([_]u32{ self.white_tex, self.glyph_tex, self.glyph_color_tex, self.grad_tex, self.prim_tex, self.clip_tex }) |tid| {
                if (tid != 0) gl.deleteTextures(1, &tid);
            }
        }
        self.* = .{};
    }

    pub fn checkDeviceHealth(self: *NativeGles2D, gl: GlProcs, egl: gles_comp.EglProcs) ?scheduler.PresentError {
        const reset_status: u32 = if (gl.getGraphicsResetStatus) |f| f() else GlProcs.GL_NO_ERROR;
        const gl_err: u32 = gl.getError();
        const egl_err: i32 = if (egl.getError) |f| f() else gles_comp.EglProcs.EGL_SUCCESS;
        if (gles_comp.classifyGlEglError(gl_err, reset_status, egl_err)) |perr| {
            self.last_err = perr;
            return perr;
        }
        return null;
    }

    pub fn lastPresentError(self: *const NativeGles2D) scheduler.PresentError {
        return self.last_err orelse error.PresentFailed;
    }

    pub fn uploadRgbaTexture(gl: GlProcs, rgba: [*]const u8, w: u32, h: u32) ?u32 {
        if (w == 0 or h == 0) return null;
        const guard = gles_comp.GlStateGuard.capture(gl);
        defer guard.restore(gl);

        var tex: u32 = 0;
        gl.genTextures(1, &tex);
        if (tex == 0) return null;

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            @intCast(GlProcs.GL_RGBA8),
            @intCast(w),
            @intCast(h),
            0,
            GlProcs.GL_RGBA,
            GlProcs.GL_UNSIGNED_BYTE,
            rgba,
        );
        return tex;
    }

    pub fn updateRgbaTexture(gl: GlProcs, tex: u32, rgba: [*]const u8, w: u32, h: u32) bool {
        if (tex == 0 or w == 0 or h == 0) return false;
        const guard = gles_comp.GlStateGuard.capture(gl);
        defer guard.restore(gl);

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex);
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);
        gl.texSubImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            0,
            0,
            @intCast(w),
            @intCast(h),
            GlProcs.GL_RGBA,
            GlProcs.GL_UNSIGNED_BYTE,
            rgba,
        );
        return true;
    }

    fn ensurePipelines(self: *NativeGles2D, gl: GlProcs) bool {
        if (self.prog_2d != null and self.prog_blur != null and self.prog_blend != null and
            self.vbo != 0 and self.white_tex != 0)
        {
            return true;
        }

        const gb = gl.genBuffers orelse return false;
        if (gl.bindBuffer == null or gl.bufferData == null or gl.uniform1f == null) return false;

        if (self.prog_2d == null) {
            const p2d = if (gl.isGlesContext())
                (gles_comp.linkGlProgram(gl, kNative2DVsEssl, kNative2DFsEssl) orelse
                    gles_comp.linkGlProgram(gl, kNative2DVsGlsl330, kNative2DFsGlsl330))
            else
                (gles_comp.linkGlProgram(gl, kNative2DVsGlsl330, kNative2DFsGlsl330) orelse
                    gles_comp.linkGlProgram(gl, kNative2DVsEssl, kNative2DFsEssl));
            const prog = p2d orelse return false;
            const info = Prog2D{
                .prog = prog,
                .u_target_origin = gl.getUniformLocation(prog, "u_target_origin"),
                .u_target_size = gl.getUniformLocation(prog, "u_target_size"),
                .u_tex_uv_scale = gl.getUniformLocation(prog, "u_tex_uv_scale"),
                .u_mask_only = gl.getUniformLocation(prog, "u_mask_only"),
                .u_linear_mode = gl.getUniformLocation(prog, "u_linear_mode"),
                .u_tex0 = gl.getUniformLocation(prog, "u_tex0"),
                .u_prim_tex = gl.getUniformLocation(prog, "u_prim_tex"),
                .u_clip_tex = gl.getUniformLocation(prog, "u_clip_tex"),
            };
            gl.useProgram(prog);
            if (info.u_tex0 >= 0) gl.uniform1i(info.u_tex0, 0);
            if (info.u_prim_tex >= 0) gl.uniform1i(info.u_prim_tex, 1);
            if (info.u_clip_tex >= 0) gl.uniform1i(info.u_clip_tex, 2);
            self.prog_2d = info;
        }

        if (self.prog_blur == null) {
            const pb = if (gl.isGlesContext())
                (gles_comp.linkGlProgram(gl, kBlurVsEssl, kBlurFsEssl) orelse
                    gles_comp.linkGlProgram(gl, kBlurVsGlsl330, kBlurFsGlsl330))
            else
                (gles_comp.linkGlProgram(gl, kBlurVsGlsl330, kBlurFsGlsl330) orelse
                    gles_comp.linkGlProgram(gl, kBlurVsEssl, kBlurFsEssl));
            const prog = pb orelse return false;
            const info = ProgBlur{
                .prog = prog,
                .u_dst_size = gl.getUniformLocation(prog, "u_dst_size"),
                .u_target_tex_size = gl.getUniformLocation(prog, "u_target_tex_size"),
                .u_inv_src_size = gl.getUniformLocation(prog, "u_inv_src_size"),
                .u_src_offset = gl.getUniformLocation(prog, "u_src_offset"),
                .u_src_min = gl.getUniformLocation(prog, "u_src_min"),
                .u_src_max = gl.getUniformLocation(prog, "u_src_max"),
                .u_dir = gl.getUniformLocation(prog, "u_dir"),
                .u_sigma = gl.getUniformLocation(prog, "u_sigma"),
                .u_radius = gl.getUniformLocation(prog, "u_radius"),
                .u_src_tex = gl.getUniformLocation(prog, "u_src_tex"),
            };
            gl.useProgram(prog);
            if (info.u_src_tex >= 0) gl.uniform1i(info.u_src_tex, 0);
            self.prog_blur = info;
        }

        if (self.prog_blend == null) {
            const pm = if (gl.isGlesContext())
                (gles_comp.linkGlProgram(gl, kBlendVsEssl, kBlendFsEssl) orelse
                    gles_comp.linkGlProgram(gl, kBlendVsGlsl330, kBlendFsGlsl330))
            else
                (gles_comp.linkGlProgram(gl, kBlendVsGlsl330, kBlendFsGlsl330) orelse
                    gles_comp.linkGlProgram(gl, kBlendVsEssl, kBlendFsEssl));
            const prog = pm orelse return false;
            const info = ProgBlend{
                .prog = prog,
                .u_dst_rect = gl.getUniformLocation(prog, "u_dst_rect"),
                .u_parent_tex_size = gl.getUniformLocation(prog, "u_parent_tex_size"),
                .u_inv_src_size = gl.getUniformLocation(prog, "u_inv_src_size"),
                .u_inv_dst_size = gl.getUniformLocation(prog, "u_inv_dst_size"),
                .u_mode = gl.getUniformLocation(prog, "u_mode"),
                .u_linear_mode = gl.getUniformLocation(prog, "u_linear_mode"),
                .u_src_tex = gl.getUniformLocation(prog, "u_src_tex"),
                .u_dst_tex = gl.getUniformLocation(prog, "u_dst_tex"),
            };
            gl.useProgram(prog);
            if (info.u_src_tex >= 0) gl.uniform1i(info.u_src_tex, 0);
            if (info.u_dst_tex >= 0) gl.uniform1i(info.u_dst_tex, 1);
            self.prog_blend = info;
        }

        if (self.vbo == 0) {
            gb(1, &self.vbo);
            if (self.vbo == 0) return false;
        }

        if (self.linear_sampler == 0 and gl.genSamplers != null and gl.samplerParameteri != null and gl.bindSampler != null) {
            const gs = gl.genSamplers.?;
            const sp = gl.samplerParameteri.?;
            gs(1, &self.linear_sampler);
            gs(1, &self.nearest_sampler);
            if (self.linear_sampler != 0) {
                sp(self.linear_sampler, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
                sp(self.linear_sampler, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
                sp(self.linear_sampler, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                sp(self.linear_sampler, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            }
            if (self.nearest_sampler != 0) {
                sp(self.nearest_sampler, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_NEAREST);
                sp(self.nearest_sampler, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_NEAREST);
                sp(self.nearest_sampler, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                sp(self.nearest_sampler, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            }
        }

        if (self.white_tex == 0) {
            gl.genTextures(1, &self.white_tex);
            if (self.white_tex == 0) return false;
            const white_px = [4]u8{ 255, 255, 255, 255 };
            gl.activeTexture(GlProcs.GL_TEXTURE0);
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, self.white_tex);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 1);
            gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);
            gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(GlProcs.GL_RGBA8), 1, 1, 0, GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, &white_px);
        }

        return true;
    }

    fn syncAtlasTexture(
        gl: GlProcs,
        io_tex: *u32,
        io_w: *u32,
        io_h: *u32,
        io_fmt: *AtlasFormat,
        data: []const u8,
        w: u32,
        h: u32,
        dirty_y0: u32,
        dirty_y1: u32,
        fmt: AtlasFormat,
    ) void {
        if (data.len == 0 or w == 0 or h == 0) return;
        const bpp: usize = switch (fmt) {
            .r8 => 1,
            .rgba8 => 4,
            .rgba16f => 8,
        };
        const row_bytes = @as(usize, w) * bpp;
        if (data.len < row_bytes * @as(usize, h)) return;

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, if (fmt == .rgba16f) 2 else 1);
        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);

        const internal_fmt: i32 = switch (fmt) {
            .r8 => @intCast(GlProcs.GL_R8),
            .rgba8 => @intCast(GlProcs.GL_RGBA8),
            .rgba16f => @intCast(GlProcs.GL_RGBA16F),
        };
        const upload_fmt: u32 = if (fmt == .r8) GlProcs.GL_RED else GlProcs.GL_RGBA;
        const px_type: u32 = if (fmt == .rgba16f) GlProcs.GL_HALF_FLOAT else GlProcs.GL_UNSIGNED_BYTE;

        if (io_tex.* == 0 or io_w.* != w or io_h.* != h or io_fmt.* != fmt) {
            if (io_tex.* == 0) gl.genTextures(1, io_tex);
            if (io_tex.* == 0) return;
            io_w.* = w;
            io_h.* = h;
            io_fmt.* = fmt;
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, io_tex.*);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                internal_fmt,
                @intCast(w),
                @intCast(h),
                0,
                upload_fmt,
                px_type,
                data.ptr,
            );
            return;
        }

        const y0 = dirty_y0;
        const y1 = @min(dirty_y1, h);
        if (y1 > y0) {
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, io_tex.*);
            gl.texSubImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                0,
                @intCast(y0),
                @intCast(w),
                @intCast(y1 - y0),
                upload_fmt,
                px_type,
                data.ptr + @as(usize, y0) * row_bytes,
            );
        }
    }

    fn uploadUintDataTex(
        gl: GlProcs,
        tex_unit: u32,
        io_tex: *u32,
        io_rows: *u32,
        items_per_row: usize,
        texels_per_item: usize,
        raw_bytes: []const u8,
        item_count: usize,
    ) bool {
        if (item_count == 0) return false;
        const needed_rows: u32 = @intCast((item_count + items_per_row - 1) / items_per_row);
        gl.activeTexture(tex_unit);
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 4);
        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);

        const should_realloc = (io_tex.* == 0 or io_rows.* < needed_rows or
            (io_rows.* > 16 and io_rows.* > needed_rows *| 4));

        if (should_realloc) {
            if (io_tex.* == 0) gl.genTextures(1, io_tex);
            if (io_tex.* == 0) return false;
            var cap: u32 = 4;
            while (cap < needed_rows) cap *= 2;
            io_rows.* = cap;

            gl.bindTexture(GlProcs.GL_TEXTURE_2D, io_tex.*);
            // GLES 3.0 §3.8.13: integer textures require GL_NEAREST filters for completeness.
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_NEAREST);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_NEAREST);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
            gl.texImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                @intCast(GlProcs.GL_RGBA32UI),
                @intCast(DATA_TEX_WIDTH),
                @intCast(cap),
                0,
                GlProcs.GL_RGBA_INTEGER,
                GlProcs.GL_UNSIGNED_INT,
                null,
            );
        } else {
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, io_tex.*);
        }

        const full_rows = item_count / items_per_row;
        const rem_items = item_count % items_per_row;
        const row_byte_stride = @as(usize, DATA_TEX_WIDTH) * 16;

        if (full_rows > 0) {
            gl.texSubImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                0,
                0,
                @intCast(DATA_TEX_WIDTH),
                @intCast(full_rows),
                GlProcs.GL_RGBA_INTEGER,
                GlProcs.GL_UNSIGNED_INT,
                raw_bytes.ptr,
            );
        }
        if (rem_items > 0) {
            gl.texSubImage2D(
                GlProcs.GL_TEXTURE_2D,
                0,
                0,
                @intCast(full_rows),
                @intCast(rem_items * texels_per_item),
                1,
                GlProcs.GL_RGBA_INTEGER,
                GlProcs.GL_UNSIGNED_INT,
                raw_bytes.ptr + full_rows * row_byte_stride,
            );
        }
        return true;
    }

    fn bindTex0AndSampling(self: *const NativeGles2D, gl: GlProcs, tex_id: u32, want_nearest: bool) void {
        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, if (tex_id != 0) tex_id else self.white_tex);
        if (gl.bindSampler) |bs| {
            const sid = if (want_nearest) self.nearest_sampler else self.linear_sampler;
            if (sid != 0) {
                bs(0, sid);
                return;
            }
        }
        const flt: i32 = if (want_nearest) GlProcs.GL_NEAREST else GlProcs.GL_LINEAR;
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, flt);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, flt);
    }

    fn applyScissor(
        gl: GlProcs,
        sc: [4]i32,
        origin_x: i32,
        origin_y: i32,
        logic_w: i32,
        logic_h: i32,
        tex_h: i32,
    ) bool {
        const x0 = @max(@as(i32, 0), sc[0] - origin_x);
        const y0 = @max(@as(i32, 0), sc[1] - origin_y);
        const x1 = @min(logic_w, sc[0] - origin_x + sc[2]);
        const y1 = @min(logic_h, sc[1] - origin_y + sc[3]);
        if (x1 <= x0 or y1 <= y0) return false;
        gl.scissor(x0, tex_h - y1, x1 - x0, y1 - y0);
        return true;
    }

    pub fn render(
        self: *NativeGles2D,
        gpa: std.mem.Allocator,
        gl: GlProcs,
        backing: *NativeGlBacking,
        is_tile: bool,
        full_w: i32,
        full_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_alpha: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_dirty_y0: u32,
        glyph_dirty_y1: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        grad_dirty_rows: u32,
        transients: []const n2d.TransientTexDesc,
    ) bool {
        return self.renderWithPipeline(
            gpa,
            gl,
            backing,
            is_tile,
            full_w,
            full_h,
            tile_w,
            tile_h,
            tiles,
            verts,
            prims,
            clips,
            cmds,
            glyph_alpha,
            glyph_w,
            glyph_h,
            glyph_dirty_y0,
            glyph_dirty_y1,
            &.{},
            0,
            0,
            0,
            0,
            grad_rgba,
            grad_w,
            grad_h,
            grad_dirty_rows,
            transients,
            .srgb,
        );
    }

    pub fn renderWithPipeline(
        self: *NativeGles2D,
        gpa: std.mem.Allocator,
        gl: GlProcs,
        backing: *NativeGlBacking,
        is_tile: bool,
        full_w: i32,
        full_h: i32,
        tile_w: i32,
        tile_h: i32,
        tiles: []const compositor.TileRects,
        verts: []const n2d.GpuVertex,
        prims: []const n2d.GpuPrim,
        clips: []const n2d.GpuClip,
        cmds: []const n2d.GpuCmdC,
        glyph_alpha: []const u8,
        glyph_w: u32,
        glyph_h: u32,
        glyph_dirty_y0: u32,
        glyph_dirty_y1: u32,
        glyph_color_rgba: []const u8,
        glyph_color_w: u32,
        glyph_color_h: u32,
        glyph_color_dirty_y0: u32,
        glyph_color_dirty_y1: u32,
        grad_rgba: []const u8,
        grad_w: u32,
        grad_h: u32,
        grad_dirty_rows: u32,
        transients: []const n2d.TransientTexDesc,
        pipeline: geom.ColorPipeline,
    ) bool {
        self.last_err = null;
        if (full_w <= 0 or full_h <= 0) return false;
        if (self.checkDeviceHealth(gl, .{}) != null) {
            backing.valid = false;
            return false;
        }

        const want_f16 = pipeline.useLinearBacking();

        const guard = gles_comp.GlStateGuard.capture(gl);
        defer guard.restore(gl);

        if (is_tile) {
            if (!backing.isValidForFormat(full_w, full_h, want_f16)) {
                backing.valid = false;
                return false;
            }
            if (tile_w <= 0 or tile_h <= 0 or tiles.len == 0) return false;
            if (!backing.ensureTileFormat(gl, tile_w, tile_h, want_f16)) {
                _ = self.checkDeviceHealth(gl, .{});
                return false;
            }
        } else {
            if (!backing.ensureBackingFormat(gl, full_w, full_h, want_f16)) {
                _ = self.checkDeviceHealth(gl, .{});
                return false;
            }
        }

        const active_f16 = backing.backing_is_f16;
        const lin_mode: i32 = if (active_f16) @intCast(n2d.linearBackingMode(pipeline)) else 0;

        if (!self.ensurePipelines(gl)) {
            _ = self.checkDeviceHealth(gl, .{});
            return false;
        }
        if (!backing.ensureContextObjects(gl, self.vbo)) {
            _ = self.checkDeviceHealth(gl, .{});
            return false;
        }
        const p2d = self.prog_2d.?;
        const pblur = self.prog_blur.?;
        const bva = gl.bindVertexArray.?;
        const bb = gl.bindBuffer.?;
        const bdata = gl.bufferData.?;
        const u1f = gl.uniform1f.?;

        syncAtlasTexture(gl, &self.glyph_tex, &self.glyph_w, &self.glyph_h, &self.glyph_fmt, glyph_alpha, glyph_w, glyph_h, glyph_dirty_y0, glyph_dirty_y1, .r8);
        syncAtlasTexture(gl, &self.glyph_color_tex, &self.glyph_color_w, &self.glyph_color_h, &self.glyph_color_fmt, glyph_color_rgba, glyph_color_w, glyph_color_h, glyph_color_dirty_y0, glyph_color_dirty_y1, .rgba8);
        const grad_is_f16 = want_f16 and grad_rgba.len >= @as(usize, grad_w) * @as(usize, grad_h) * 8;
        syncAtlasTexture(gl, &self.grad_tex, &self.grad_w, &self.grad_h, &self.grad_fmt, grad_rgba, grad_w, grad_h, 0, grad_dirty_rows, if (grad_is_f16) .rgba16f else .rgba8);

        var stack_trans: [32]u32 = @splat(0);
        var heap_trans: ?[]u32 = null;
        var trans_slice: []u32 = &.{};
        if (transients.len > 0) {
            if (transients.len <= stack_trans.len) {
                trans_slice = stack_trans[0..transients.len];
            } else {
                const ht = gpa.alloc(u32, transients.len) catch return false;
                @memset(ht, 0);
                heap_trans = ht;
                trans_slice = ht;
            }
        }
        defer {
            for (trans_slice) |tid| {
                if (tid != 0) gl.deleteTextures(1, &tid);
            }
            if (heap_trans) |ht| gpa.free(ht);
        }

        if (transients.len > 0) {
            gl.activeTexture(GlProcs.GL_TEXTURE0);
            for (transients, 0..) |td, i| {
                const ptr = td.rgba_ptr orelse continue;
                if (td.width == 0 or td.height == 0) continue;
                var tid: u32 = 0;
                gl.genTextures(1, &tid);
                if (tid == 0) continue;
                trans_slice[i] = tid;
                const td_f16 = (td.format == 1);
                const bpp: u32 = if (td_f16) 8 else 4;
                gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, if (td_f16) 2 else 1);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, tid);
                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
                const row_len: i32 = if (td.stride > td.width * bpp and td.stride % bpp == 0)
                    @intCast(td.stride / bpp)
                else
                    0;
                gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, row_len);
                gl.texImage2D(
                    GlProcs.GL_TEXTURE_2D,
                    0,
                    if (td_f16) @intCast(GlProcs.GL_RGBA16F) else @intCast(GlProcs.GL_RGBA8),
                    @intCast(td.width),
                    @intCast(td.height),
                    0,
                    GlProcs.GL_RGBA,
                    if (td_f16) GlProcs.GL_HALF_FLOAT else GlProcs.GL_UNSIGNED_BYTE,
                    ptr,
                );
            }
            gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);
        }

        if (verts.len > 0) {
            bb(GlProcs.GL_ARRAY_BUFFER, self.vbo);
            bdata(GlProcs.GL_ARRAY_BUFFER, @intCast(verts.len * @sizeOf(n2d.GpuVertex)), verts.ptr, GlProcs.GL_STREAM_DRAW);
        }

        const dummy_prim = [1]n2d.GpuPrim{.{ .kind = 0, .clip_idx = -1, .px_scale = 1.0 }};
        const prim_slice = if (prims.len > 0) prims else &dummy_prim;
        if (!uploadUintDataTex(gl, GlProcs.GL_TEXTURE1, &self.prim_tex, &self.prim_tex_rows, PRIMS_PER_ROW, 8, std.mem.sliceAsBytes(prim_slice), prim_slice.len)) {
            return false;
        }

        const dummy_clip = [1]n2d.GpuClip{.{
            .rect = @splat(0),
            .radii = @splat(0),
            .inv_mat = @splat(0),
            .inv_trans = @splat(0),
            .px_scale = 1.0,
            .parent_idx = -1,
        }};
        const clip_slice = if (clips.len > 0) clips else &dummy_clip;
        if (!uploadUintDataTex(gl, GlProcs.GL_TEXTURE2, &self.clip_tex, &self.clip_tex_rows, CLIPS_PER_ROW, 4, std.mem.sliceAsBytes(clip_slice), clip_slice.len)) {
            return false;
        }

        const TargetStackEntry = struct {
            fbo: u32,
            tex: u32,
            tex_w: i32,
            tex_h: i32,
            origin_x: i32,
            origin_y: i32,
            logic_w: i32,
            logic_h: i32,
        };

        const root_entry: TargetStackEntry = if (is_tile) .{
            .fbo = backing.tile_fbo,
            .tex = backing.tile_tex,
            .tex_w = backing.tile_w,
            .tex_h = backing.tile_h,
            .origin_x = 0,
            .origin_y = 0,
            .logic_w = backing.tile_w,
            .logic_h = backing.tile_h,
        } else .{
            .fbo = backing.backing_fbo,
            .tex = backing.backing_tex,
            .tex_w = full_w,
            .tex_h = full_h,
            .origin_x = 0,
            .origin_y = 0,
            .logic_w = full_w,
            .logic_h = full_h,
        };

        var stack: [MAX_LAYER_STACK + 1]TargetStackEntry = undefined;
        stack[0] = root_entry;
        var sp: usize = 0;
        var skipped_layers: usize = 0;
        var frame_max_layer_w: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_layer_h: [MAX_LAYER_STACK]i32 = @splat(0);
        var frame_max_blur_w: i32 = 0;
        var frame_max_blur_h: i32 = 0;

        gl.colorMask(1, 1, 1, 1);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, root_entry.fbo);
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.viewport(0, 0, root_entry.tex_w, root_entry.tex_h);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);

        gl.enable(GlProcs.GL_SCISSOR_TEST);
        gl.enable(GlProcs.GL_BLEND);
        gl.blendEquation(GlProcs.GL_FUNC_ADD);
        bva(backing.vao);
        gl.useProgram(p2d.prog);
        if (p2d.u_linear_mode >= 0) gl.uniform1i(p2d.u_linear_mode, lin_mode);

        for (cmds) |cmd| {
            const kind: n2d.CmdKind = @fromBackingInt(cmd.kind);
            switch (kind) {
                .draw_batch => {
                    if (cmd.vertex_count == 0 or verts.len == 0) continue;
                    const cur = stack[sp];
                    gl.viewport(0, 0, cur.tex_w, cur.tex_h);
                    if (!applyScissor(gl, cmd.scissor, cur.origin_x, cur.origin_y, cur.logic_w, cur.logic_h, cur.tex_h)) {
                        continue;
                    }

                    gl.uniform2f(p2d.u_target_origin, @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y));
                    gl.uniform2f(p2d.u_target_size, @floatFromInt(cur.tex_w), @floatFromInt(cur.tex_h));
                    gl.uniform2f(p2d.u_tex_uv_scale, 1.0, 1.0);

                    const tk: n2d.TexKind = @fromBackingInt(cmd.tex_kind);
                    var bind_tex: u32 = self.white_tex;
                    switch (tk) {
                        .none => bind_tex = self.white_tex,
                        .glyph_atlas => if (self.glyph_tex != 0) {
                            bind_tex = self.glyph_tex;
                        },
                        .glyph_color_atlas => if (self.glyph_color_tex != 0) {
                            bind_tex = self.glyph_color_tex;
                        },
                        .grad_atlas => if (self.grad_tex != 0) {
                            bind_tex = self.grad_tex;
                        },
                        .external_gpu => if (cmd.gpu_tex) |p| {
                            const gid: u32 = @truncate(@intFromPtr(p));
                            if (gid != 0) bind_tex = gid;
                        },
                        .transient => if (cmd.transient_idx >= 0 and @as(usize, @intCast(cmd.transient_idx)) < trans_slice.len) {
                            const tid = trans_slice[@intCast(cmd.transient_idx)];
                            if (tid != 0) bind_tex = tid;
                        },
                    }
                    self.bindTex0AndSampling(gl, bind_tex, cmd.sampling_nearest != 0);
                    drawGles2DBatch(gl, p2d, @fromBackingInt(cmd.blend), @intCast(cmd.first_vertex), @intCast(cmd.vertex_count));
                },
                .push_layer => {
                    if (skipped_layers > 0 or sp >= MAX_LAYER_STACK) {
                        skipped_layers += 1;
                        continue;
                    }
                    const lw = cmd.rect_px[2];
                    const lh = cmd.rect_px[3];
                    if (lw > 0 and lh > 0) {
                        frame_max_layer_w[sp] = @max(frame_max_layer_w[sp], lw);
                        frame_max_layer_h[sp] = @max(frame_max_layer_h[sp], lh);
                    }
                    if (lw <= 0 or lh <= 0 or !backing.layer_pool[sp].ensure(gl, lw, lh, active_f16)) {
                        skipped_layers += 1;
                        continue;
                    }
                    const lp = backing.layer_pool[sp];
                    sp += 1;
                    stack[sp] = .{
                        .fbo = lp.fbo,
                        .tex = lp.tex,
                        .tex_w = lp.w,
                        .tex_h = lp.h,
                        .origin_x = cmd.rect_px[0],
                        .origin_y = cmd.rect_px[1],
                        .logic_w = lw,
                        .logic_h = lh,
                    };
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, lp.fbo);
                    gl.disable(GlProcs.GL_SCISSOR_TEST);
                    gl.viewport(0, 0, lp.w, lp.h);
                    gl.clearColor(0, 0, 0, 0);
                    gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);
                    gl.enable(GlProcs.GL_SCISSOR_TEST);
                },
                .pop_layer => {
                    if (skipped_layers > 0) {
                        skipped_layers -= 1;
                        continue;
                    }
                    if (sp == 0) continue;
                    const child = stack[sp];
                    sp -= 1;
                    const parent = stack[sp];

                    var comp_tex = child.tex;
                    var comp_tex_w = child.tex_w;
                    var comp_tex_h = child.tex_h;
                    const sig_x = if (std.math.isNan(cmd.params[0])) @as(f32, 0.0) else std.math.clamp(cmd.params[0], 0.0, 16.0);
                    const sig_y = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0) {
                        frame_max_blur_w = @max(frame_max_blur_w, child.logic_w);
                        frame_max_blur_h = @max(frame_max_blur_h, child.logic_h);
                    }
                    if ((sig_x > 0.05 or sig_y > 0.05) and child.logic_w > 0 and child.logic_h > 0 and
                        backing.blur_ping.ensure(gl, child.logic_w, child.logic_h, active_f16) and
                        backing.blur_pong.ensure(gl, child.logic_w, child.logic_h, active_f16))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const rad_x: i32 = if (sig_x > 0.1) @intFromFloat(@ceil(sig_x * 3.0)) else 0;
                        const rad_y: i32 = if (sig_y > 0.1) @intFromFloat(@ceil(sig_y * 3.0)) else 0;

                        gl.disable(GlProcs.GL_BLEND);
                        gl.disable(GlProcs.GL_SCISSOR_TEST);
                        bva(backing.empty_vao);
                        gl.useProgram(pblur.prog);

                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, backing.blur_ping.fbo);
                        gl.viewport(0, 0, backing.blur_ping.w, backing.blur_ping.h);
                        gl.uniform2f(pblur.u_dst_size, f_lw, f_lh);
                        gl.uniform2f(pblur.u_target_tex_size, @floatFromInt(backing.blur_ping.w), @floatFromInt(backing.blur_ping.h));
                        gl.uniform2f(pblur.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(child.tex_w)), 1.0 / @as(f32, @floatFromInt(child.tex_h)));
                        gl.uniform2f(pblur.u_src_offset, 0.0, 0.0);
                        gl.uniform2f(pblur.u_src_min, 0.5, 0.5);
                        gl.uniform2f(pblur.u_src_max, f_lw - 0.5, f_lh - 0.5);
                        gl.uniform2f(pblur.u_dir, 1.0, 0.0);
                        u1f(pblur.u_sigma, sig_x);
                        gl.uniform1i(pblur.u_radius, rad_x);
                        self.bindTex0AndSampling(gl, child.tex, false);
                        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, backing.blur_pong.fbo);
                        gl.viewport(0, 0, backing.blur_pong.w, backing.blur_pong.h);
                        gl.uniform2f(pblur.u_dst_size, f_lw, f_lh);
                        gl.uniform2f(pblur.u_target_tex_size, @floatFromInt(backing.blur_pong.w), @floatFromInt(backing.blur_pong.h));
                        gl.uniform2f(pblur.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(backing.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(backing.blur_ping.h)));
                        gl.uniform2f(pblur.u_src_offset, 0.0, 0.0);
                        gl.uniform2f(pblur.u_src_min, 0.5, 0.5);
                        gl.uniform2f(pblur.u_src_max, f_lw - 0.5, f_lh - 0.5);
                        gl.uniform2f(pblur.u_dir, 0.0, 1.0);
                        u1f(pblur.u_sigma, sig_y);
                        gl.uniform1i(pblur.u_radius, rad_y);
                        self.bindTex0AndSampling(gl, backing.blur_ping.tex, false);
                        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                        gl.enable(GlProcs.GL_SCISSOR_TEST);
                        gl.enable(GlProcs.GL_BLEND);
                        bva(backing.vao);
                        gl.useProgram(p2d.prog);

                        comp_tex = backing.blur_pong.tex;
                        comp_tex_w = backing.blur_pong.w;
                        comp_tex_h = backing.blur_pong.h;
                    }

                    const pop_bkind: n2d.BlendKind = @fromBackingInt(cmd.blend);
                    const is_prog_blend = (pop_bkind == .overlay or pop_bkind == .darken or pop_bkind == .lighten or pop_bkind == .difference);
                    if (is_prog_blend and cmd.aux_prim_vert_count >= 6 and verts.len > 0 and
                        child.logic_w > 0 and child.logic_h > 0)
                    {
                        frame_max_blur_w = @max(frame_max_blur_w, child.logic_w);
                        frame_max_blur_h = @max(frame_max_blur_h, child.logic_h);
                    }
                    if (is_prog_blend and cmd.aux_prim_vert_count >= 6 and verts.len > 0 and
                        child.logic_w > 0 and child.logic_h > 0 and
                        backing.blur_ping.ensure(gl, child.logic_w, child.logic_h, active_f16) and
                        backing.blur_pong.ensure(gl, child.logic_w, child.logic_h, active_f16))
                    {
                        const lw = child.logic_w;
                        const lh = child.logic_h;
                        const f_lw: f32 = @floatFromInt(lw);
                        const f_lh: f32 = @floatFromInt(lh);
                        const blur_used = (comp_tex == backing.blur_pong.tex);
                        const src_res_fbo = if (blur_used) child.fbo else backing.blur_pong.fbo;
                        const src_res_tex = if (blur_used) child.tex else backing.blur_pong.tex;
                        const src_res_w = if (blur_used) child.tex_w else backing.blur_pong.w;
                        const src_res_h = if (blur_used) child.tex_h else backing.blur_pong.h;

                        // Step A: resolve aux_prim (color filter + opacity + GPU clip) into src_res_fbo
                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, src_res_fbo);
                        gl.disable(GlProcs.GL_SCISSOR_TEST);
                        gl.viewport(0, 0, src_res_w, src_res_h);
                        gl.clearColor(0, 0, 0, 0);
                        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);
                        gl.enable(GlProcs.GL_SCISSOR_TEST);
                        gl.scissor(0, src_res_h - lh, lw, lh);
                        gl.enable(GlProcs.GL_BLEND);
                        bva(backing.vao);
                        gl.useProgram(p2d.prog);
                        gl.uniform2f(p2d.u_target_origin, @floatFromInt(cmd.rect_px[0]), @floatFromInt(cmd.rect_px[1]));
                        gl.uniform2f(p2d.u_target_size, @floatFromInt(src_res_w), @floatFromInt(src_res_h));
                        gl.uniform2f(
                            p2d.u_tex_uv_scale,
                            f_lw / @as(f32, @floatFromInt(comp_tex_w)),
                            f_lh / @as(f32, @floatFromInt(comp_tex_h)),
                        );
                        self.bindTex0AndSampling(gl, comp_tex, false);
                        drawGles2DBatch(gl, p2d, .src_over, @intCast(cmd.aux_prim_first_vert), 6);

                        // Step B: snapshot parent region into blur_ping[0..lw, 0..lh]
                        const sx = cmd.rect_px[0] - parent.origin_x;
                        const sy = cmd.rect_px[1] - parent.origin_y;
                        gl.disable(GlProcs.GL_BLEND);
                        gl.disable(GlProcs.GL_SCISSOR_TEST);
                        bva(backing.empty_vao);
                        gl.useProgram(pblur.prog);
                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, backing.blur_ping.fbo);
                        gl.viewport(0, 0, backing.blur_ping.w, backing.blur_ping.h);
                        gl.uniform2f(pblur.u_dst_size, f_lw, f_lh);
                        gl.uniform2f(pblur.u_target_tex_size, @floatFromInt(backing.blur_ping.w), @floatFromInt(backing.blur_ping.h));
                        gl.uniform2f(pblur.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(parent.tex_w)), 1.0 / @as(f32, @floatFromInt(parent.tex_h)));
                        gl.uniform2f(pblur.u_src_offset, @floatFromInt(sx), @floatFromInt(sy));
                        gl.uniform2f(pblur.u_src_min, 0.5, 0.5);
                        gl.uniform2f(pblur.u_src_max, @as(f32, @floatFromInt(parent.logic_w)) - 0.5, @as(f32, @floatFromInt(parent.logic_h)) - 0.5);
                        gl.uniform2f(pblur.u_dir, 1.0, 0.0);
                        u1f(pblur.u_sigma, 0.0);
                        gl.uniform1i(pblur.u_radius, 0);
                        self.bindTex0AndSampling(gl, parent.tex, false);
                        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                        // Step C: composite src_res_tex over blur_ping into parent.fbo with programmable blend shader
                        const pblend = self.prog_blend.?;
                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, parent.fbo);
                        gl.viewport(0, 0, parent.tex_w, parent.tex_h);
                        gl.enable(GlProcs.GL_SCISSOR_TEST);
                        if (applyScissor(gl, cmd.scissor, parent.origin_x, parent.origin_y, parent.logic_w, parent.logic_h, parent.tex_h)) {
                            gl.useProgram(pblend.prog);
                            gl.uniform4f(
                                pblend.u_dst_rect,
                                @floatFromInt(sx),
                                @floatFromInt(sy),
                                f_lw,
                                f_lh,
                            );
                            gl.uniform2f(pblend.u_parent_tex_size, @floatFromInt(parent.tex_w), @floatFromInt(parent.tex_h));
                            gl.uniform2f(pblend.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(src_res_w)), 1.0 / @as(f32, @floatFromInt(src_res_h)));
                            gl.uniform2f(pblend.u_inv_dst_size, 1.0 / @as(f32, @floatFromInt(backing.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(backing.blur_ping.h)));
                            const bmode: i32 = switch (pop_bkind) {
                                .overlay => 0,
                                .darken => 1,
                                .lighten => 2,
                                .difference => 3,
                                else => 0,
                            };
                            gl.uniform1i(pblend.u_mode, bmode);
                            if (pblend.u_linear_mode >= 0) gl.uniform1i(pblend.u_linear_mode, lin_mode);
                            self.bindTex0AndSampling(gl, src_res_tex, false);
                            gl.activeTexture(GlProcs.GL_TEXTURE1);
                            gl.bindTexture(GlProcs.GL_TEXTURE_2D, backing.blur_ping.tex);
                            if (gl.bindSampler) |bs| {
                                if (self.linear_sampler != 0) bs(1, self.linear_sampler);
                            } else {
                                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_LINEAR);
                                gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_LINEAR);
                            }
                            gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                            // Restore u_prim_tex on GL_TEXTURE1 before switching back to p2d.prog
                            gl.activeTexture(GlProcs.GL_TEXTURE1);
                            gl.bindTexture(GlProcs.GL_TEXTURE_2D, self.prim_tex);
                            if (gl.bindSampler) |bs| bs(1, 0);
                            gl.activeTexture(GlProcs.GL_TEXTURE0);
                        }
                        gl.enable(GlProcs.GL_BLEND);
                        bva(backing.vao);
                        gl.useProgram(p2d.prog);
                    } else {
                        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, parent.fbo);
                        gl.viewport(0, 0, parent.tex_w, parent.tex_h);

                        if (cmd.aux_prim_vert_count >= 6 and verts.len > 0) {
                            if (applyScissor(gl, cmd.scissor, parent.origin_x, parent.origin_y, parent.logic_w, parent.logic_h, parent.tex_h)) {
                                gl.uniform2f(p2d.u_target_origin, @floatFromInt(parent.origin_x), @floatFromInt(parent.origin_y));
                                gl.uniform2f(p2d.u_target_size, @floatFromInt(parent.tex_w), @floatFromInt(parent.tex_h));
                                gl.uniform2f(
                                    p2d.u_tex_uv_scale,
                                    @as(f32, @floatFromInt(child.logic_w)) / @as(f32, @floatFromInt(comp_tex_w)),
                                    @as(f32, @floatFromInt(child.logic_h)) / @as(f32, @floatFromInt(comp_tex_h)),
                                );
                                self.bindTex0AndSampling(gl, comp_tex, false);
                                drawGles2DBatch(gl, p2d, pop_bkind, @intCast(cmd.aux_prim_first_vert), 6);
                            }
                        }
                    }
                },
                .backdrop_blur => {
                    const cur = stack[sp];
                    const sx = cmd.rect_px[0] - cur.origin_x;
                    const sy = cmd.rect_px[1] - cur.origin_y;
                    const sw = cmd.rect_px[2];
                    const sh = cmd.rect_px[3];
                    if (sw <= 0 or sh <= 0) continue;
                    frame_max_blur_w = @max(frame_max_blur_w, sw);
                    frame_max_blur_h = @max(frame_max_blur_h, sh);
                    if (!backing.blur_ping.ensure(gl, sw, sh, active_f16) or !backing.blur_pong.ensure(gl, sw, sh, active_f16)) continue;

                    const sigma = if (std.math.isNan(cmd.params[1])) @as(f32, 0.0) else std.math.clamp(cmd.params[1], 0.0, 16.0);
                    const radius: i32 = if (sigma > 0.1) @intFromFloat(@ceil(sigma * 3.0)) else 0;
                    const f_sw: f32 = @floatFromInt(sw);
                    const f_sh: f32 = @floatFromInt(sh);
                    const f_sx: f32 = @floatFromInt(sx);
                    const f_sy: f32 = @floatFromInt(sy);

                    gl.disable(GlProcs.GL_BLEND);
                    gl.disable(GlProcs.GL_SCISSOR_TEST);
                    bva(backing.empty_vao);
                    gl.useProgram(pblur.prog);

                    // Pass 1: Horizontal Gaussian blur from cur.tex[sx..sx+sw, sy..sy+sh] -> blur_ping[0..sw, 0..sh]
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, backing.blur_ping.fbo);
                    gl.viewport(0, 0, backing.blur_ping.w, backing.blur_ping.h);
                    gl.uniform2f(pblur.u_dst_size, f_sw, f_sh);
                    gl.uniform2f(pblur.u_target_tex_size, @floatFromInt(backing.blur_ping.w), @floatFromInt(backing.blur_ping.h));
                    gl.uniform2f(pblur.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(cur.tex_w)), 1.0 / @as(f32, @floatFromInt(cur.tex_h)));
                    gl.uniform2f(pblur.u_src_offset, f_sx, f_sy);
                    gl.uniform2f(pblur.u_src_min, f_sx + 0.5, f_sy + 0.5);
                    gl.uniform2f(pblur.u_src_max, f_sx + f_sw - 0.5, f_sy + f_sh - 0.5);
                    gl.uniform2f(pblur.u_dir, 1.0, 0.0);
                    u1f(pblur.u_sigma, sigma);
                    gl.uniform1i(pblur.u_radius, radius);
                    self.bindTex0AndSampling(gl, cur.tex, false);
                    gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                    // Pass 2: Vertical Gaussian blur from blur_ping[0..sw, 0..sh] -> blur_pong[0..sw, 0..sh]
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, backing.blur_pong.fbo);
                    gl.viewport(0, 0, backing.blur_pong.w, backing.blur_pong.h);
                    gl.uniform2f(pblur.u_dst_size, f_sw, f_sh);
                    gl.uniform2f(pblur.u_target_tex_size, @floatFromInt(backing.blur_pong.w), @floatFromInt(backing.blur_pong.h));
                    gl.uniform2f(pblur.u_inv_src_size, 1.0 / @as(f32, @floatFromInt(backing.blur_ping.w)), 1.0 / @as(f32, @floatFromInt(backing.blur_ping.h)));
                    gl.uniform2f(pblur.u_src_offset, 0.0, 0.0);
                    gl.uniform2f(pblur.u_src_min, 0.5, 0.5);
                    gl.uniform2f(pblur.u_src_max, f_sw - 0.5, f_sh - 0.5);
                    gl.uniform2f(pblur.u_dir, 0.0, 1.0);
                    u1f(pblur.u_sigma, sigma);
                    gl.uniform1i(pblur.u_radius, radius);
                    self.bindTex0AndSampling(gl, backing.blur_ping.tex, false);
                    gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

                    // Re-open cur.fbo and composite rounded-clipped blurred backdrop (+ optional tint).
                    gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, cur.fbo);
                    gl.viewport(0, 0, cur.tex_w, cur.tex_h);
                    gl.enable(GlProcs.GL_SCISSOR_TEST);
                    gl.enable(GlProcs.GL_BLEND);
                    bva(backing.vao);
                    gl.useProgram(p2d.prog);

                    if (cmd.aux_prim_vert_count >= 6 and verts.len > 0) {
                        if (applyScissor(gl, cmd.scissor, cur.origin_x, cur.origin_y, cur.logic_w, cur.logic_h, cur.tex_h)) {
                            gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
                            if (p2d.u_mask_only >= 0) u1f(p2d.u_mask_only, 0.0);
                            gl.uniform2f(p2d.u_target_origin, @floatFromInt(cur.origin_x), @floatFromInt(cur.origin_y));
                            gl.uniform2f(p2d.u_target_size, @floatFromInt(cur.tex_w), @floatFromInt(cur.tex_h));
                            gl.uniform2f(
                                p2d.u_tex_uv_scale,
                                f_sw / @as(f32, @floatFromInt(backing.blur_pong.w)),
                                f_sh / @as(f32, @floatFromInt(backing.blur_pong.h)),
                            );
                            self.bindTex0AndSampling(gl, backing.blur_pong.tex, false);
                            gl.drawArrays(GlProcs.GL_TRIANGLES, @intCast(cmd.aux_prim_first_vert), 6);

                            if (cmd.aux_prim_vert_count >= 12) {
                                gl.uniform2f(p2d.u_tex_uv_scale, 1.0, 1.0);
                                self.bindTex0AndSampling(gl, self.white_tex, false);
                                gl.drawArrays(GlProcs.GL_TRIANGLES, @intCast(cmd.aux_prim_first_vert + 6), 6);
                            }
                        }
                    }
                },
            }
        }

        if (is_tile) {
            gl.disable(GlProcs.GL_SCISSOR_TEST);
            gl.bindFramebuffer(GlProcs.GL_READ_FRAMEBUFFER, backing.tile_fbo);
            gl.bindFramebuffer(GlProcs.GL_DRAW_FRAMEBUFFER, backing.backing_fbo);
            for (tiles) |tile| {
                const bc = gles_comp.computeGlBlitCoords(full_h, backing.tile_h, tile);
                gl.blitFramebuffer(
                    bc.src_x0,
                    bc.src_y0,
                    bc.src_x1,
                    bc.src_y1,
                    bc.dst_x0,
                    bc.dst_y0,
                    bc.dst_x1,
                    bc.dst_y1,
                    GlProcs.GL_COLOR_BUFFER_BIT,
                    @intCast(GlProcs.GL_NEAREST),
                );
            }
        } else {
            backing.valid = true;
            if (backing.tile_fbo != 0 or backing.tile_tex != 0) {
                backing.destroyTile(gl);
            }
        }
        if (is_tile and @as(i64, backing.tile_w) * @as(i64, backing.tile_h) > WARM_RT_MAX_PIXELS) {
            backing.destroyTile(gl);
        }
        for (0..MAX_LAYER_STACK) |li| {
            backing.layer_pool[li].noteFrameUsage(gl, frame_max_layer_w[li], frame_max_layer_h[li]);
        }
        backing.blur_ping.noteFrameUsage(gl, frame_max_blur_w, frame_max_blur_h);
        backing.blur_pong.noteFrameUsage(gl, frame_max_blur_w, frame_max_blur_h);

        if (self.checkDeviceHealth(gl, .{}) != null) {
            backing.valid = false;
            return false;
        }
        return backing.valid;
    }
};

fn drawGles2DBatch(
    gl: GlProcs,
    p2d: Prog2D,
    bkind: n2d.BlendKind,
    first_vert: i32,
    vert_count: i32,
) void {
    switch (bkind) {
        .source => {
            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, 1.0);
            }
            gl.blendFuncSeparate(GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);

            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, 0.0);
            }
            gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);
        },
        .multiply => {
            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, 0.0);
            }
            gl.blendFuncSeparate(GlProcs.GL_DST_COLOR, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ZERO, GlProcs.GL_ONE);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);

            gl.blendFuncSeparate(GlProcs.GL_ONE_MINUS_DST_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);
        },
        .src_in => {
            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, 1.0);
            }
            gl.blendFuncSeparate(GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ZERO, GlProcs.GL_ONE);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);

            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, 3.0);
            }
            gl.blendFuncSeparate(GlProcs.GL_DST_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);
        },
        else => {
            const mask_val: f32 = switch (bkind) {
                .clear, .mask_over => 1.0,
                .dst_in, .dst_in_mask => 2.0,
                .src_in_mask => 3.0,
                else => 0.0,
            };
            if (p2d.u_mask_only >= 0) {
                if (gl.uniform1f) |uf| uf(p2d.u_mask_only, mask_val);
            }
            switch (bkind) {
                .dst_out, .clear, .dst_in => gl.blendFuncSeparate(GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                .plus => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE),
                .screen => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_COLOR, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                .dst_over => gl.blendFuncSeparate(GlProcs.GL_ONE_MINUS_DST_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_DST_ALPHA, GlProcs.GL_ONE),
                .src_atop => gl.blendFuncSeparate(GlProcs.GL_DST_ALPHA, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_DST_ALPHA, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                .xor => gl.blendFuncSeparate(GlProcs.GL_ONE_MINUS_DST_ALPHA, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE_MINUS_DST_ALPHA, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                .src_in_p1 => gl.blendFuncSeparate(GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ZERO, GlProcs.GL_ONE),
                .src_in_p2 => gl.blendFuncSeparate(GlProcs.GL_DST_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ZERO, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                else => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
            }
            gl.drawArrays(GlProcs.GL_TRIANGLES, first_vert, vert_count);
        },
    }
}

test "NativeGles2D and GlesVideoCompositor isolate per-context VAOs and FBOs across shared contexts" {
    const Mock = struct {
        const max_ids = 128;

        var current_ctx: u8 = 1;
        var vao_owner: [max_ids]u8 = @splat(0);
        var fbo_owner: [max_ids]u8 = @splat(0);
        var bound_vao: [3]u32 = @splat(0);
        var bound_draw_fbo: [3]u32 = @splat(0);
        var bound_read_fbo: [3]u32 = @splat(0);
        var next_vao: u32 = 1;
        var next_fbo: u32 = 1;
        var next_tex: u32 = 1;
        var next_buf: u32 = 1;
        var next_prog: u32 = 1;
        var next_shader: u32 = 1;
        var next_sampler: u32 = 1;
        var cross_ctx_vao_violations: u32 = 0;
        var cross_ctx_fbo_violations: u32 = 0;
        var draw_calls: u32 = 0;

        fn reset() void {
            current_ctx = 1;
            vao_owner = @splat(0);
            fbo_owner = @splat(0);
            bound_vao = @splat(0);
            bound_draw_fbo = @splat(0);
            bound_read_fbo = @splat(0);
            next_vao = 1;
            next_fbo = 1;
            next_tex = 1;
            next_buf = 1;
            next_prog = 1;
            next_shader = 1;
            next_sampler = 1;
            cross_ctx_vao_violations = 0;
            cross_ctx_fbo_violations = 0;
            draw_calls = 0;
        }

        fn liveCount(table: *const [max_ids]u8) u32 {
            var n: u32 = 0;
            for (table) |owner| {
                if (owner != 0) n += 1;
            }
            return n;
        }

        fn getError() callconv(.c) u32 {
            return GlProcs.GL_NO_ERROR;
        }
        fn getString(name: u32) callconv(.c) ?[*:0]const u8 {
            return if (name == GlProcs.GL_VERSION) "OpenGL ES 3.0 Mock" else "";
        }
        fn getIntegerv(name: u32, params: [*]i32) callconv(.c) void {
            switch (name) {
                GlProcs.GL_VERTEX_ARRAY_BINDING => params[0] = @intCast(bound_vao[current_ctx]),
                GlProcs.GL_DRAW_FRAMEBUFFER_BINDING => params[0] = @intCast(bound_draw_fbo[current_ctx]),
                GlProcs.GL_READ_FRAMEBUFFER_BINDING => params[0] = @intCast(bound_read_fbo[current_ctx]),
                GlProcs.GL_COLOR_WRITEMASK => {
                    params[0] = 1;
                    params[1] = 1;
                    params[2] = 1;
                    params[3] = 1;
                },
                GlProcs.GL_VIEWPORT, GlProcs.GL_SCISSOR_BOX => {
                    params[0] = 0;
                    params[1] = 0;
                    params[2] = 64;
                    params[3] = 64;
                },
                else => params[0] = 0,
            }
        }
        fn isEnabled(_: u32) callconv(.c) u8 {
            return 0;
        }
        fn enable(_: u32) callconv(.c) void {}
        fn disable(_: u32) callconv(.c) void {}
        fn viewport(_: i32, _: i32, _: i32, _: i32) callconv(.c) void {}
        fn scissor(_: i32, _: i32, _: i32, _: i32) callconv(.c) void {}
        fn clearColor(_: f32, _: f32, _: f32, _: f32) callconv(.c) void {}
        fn clear(_: u32) callconv(.c) void {}
        fn colorMask(_: u8, _: u8, _: u8, _: u8) callconv(.c) void {}
        fn flush() callconv(.c) void {}
        fn blendFuncSeparate(_: u32, _: u32, _: u32, _: u32) callconv(.c) void {}
        fn blendEquation(_: u32) callconv(.c) void {}
        fn pixelStorei(_: u32, _: i32) callconv(.c) void {}
        fn genBuffers(_: i32, out: *u32) callconv(.c) void {
            out.* = next_buf;
            next_buf += 1;
        }
        fn deleteBuffers(_: i32, _: *const u32) callconv(.c) void {}
        fn bindBuffer(_: u32, _: u32) callconv(.c) void {}
        fn bufferData(_: u32, _: isize, _: ?*const anyopaque, _: u32) callconv(.c) void {}
        fn genSamplers(_: i32, out: *u32) callconv(.c) void {
            out.* = next_sampler;
            next_sampler += 1;
        }
        fn deleteSamplers(_: i32, _: *const u32) callconv(.c) void {}
        fn samplerParameteri(_: u32, _: u32, _: i32) callconv(.c) void {}
        fn bindSampler(_: u32, _: u32) callconv(.c) void {}
        fn activeTexture(_: u32) callconv(.c) void {}
        fn genTextures(_: i32, out: *u32) callconv(.c) void {
            out.* = next_tex;
            next_tex += 1;
        }
        fn bindTexture(_: u32, _: u32) callconv(.c) void {}
        fn deleteTextures(_: i32, _: *const u32) callconv(.c) void {}
        fn texImage2D(_: u32, _: i32, _: i32, _: i32, _: i32, _: i32, _: u32, _: u32, _: ?*const anyopaque) callconv(.c) void {}
        fn texSubImage2D(_: u32, _: i32, _: i32, _: i32, _: i32, _: i32, _: u32, _: u32, _: ?*const anyopaque) callconv(.c) void {}
        fn texParameteri(_: u32, _: u32, _: i32) callconv(.c) void {}
        fn genFramebuffers(_: i32, out: *u32) callconv(.c) void {
            const id = next_fbo;
            next_fbo += 1;
            if (id < max_ids) fbo_owner[id] = current_ctx;
            out.* = id;
        }
        fn bindFramebuffer(target: u32, id: u32) callconv(.c) void {
            if (id != 0 and (id >= max_ids or fbo_owner[id] != current_ctx)) {
                cross_ctx_fbo_violations += 1;
            }
            if (target == GlProcs.GL_FRAMEBUFFER or target == GlProcs.GL_DRAW_FRAMEBUFFER) {
                bound_draw_fbo[current_ctx] = id;
            }
            if (target == GlProcs.GL_FRAMEBUFFER or target == GlProcs.GL_READ_FRAMEBUFFER) {
                bound_read_fbo[current_ctx] = id;
            }
        }
        fn deleteFramebuffers(_: i32, id_ptr: *const u32) callconv(.c) void {
            const id = id_ptr.*;
            if (id == 0) return;
            if (id >= max_ids or fbo_owner[id] != current_ctx) {
                cross_ctx_fbo_violations += 1;
                return;
            }
            fbo_owner[id] = 0;
        }
        fn checkFramebufferStatus(_: u32) callconv(.c) u32 {
            return GlProcs.GL_FRAMEBUFFER_COMPLETE;
        }
        fn framebufferTexture2D(_: u32, _: u32, _: u32, _: u32, _: i32) callconv(.c) void {}
        fn framebufferRenderbuffer(_: u32, _: u32, _: u32, _: u32) callconv(.c) void {}
        fn blitFramebuffer(_: i32, _: i32, _: i32, _: i32, _: i32, _: i32, _: i32, _: i32, _: u32, _: u32) callconv(.c) void {}
        fn genRenderbuffers(_: i32, out: *u32) callconv(.c) void {
            out.* = 1;
        }
        fn bindRenderbuffer(_: u32, _: u32) callconv(.c) void {}
        fn deleteRenderbuffers(_: i32, _: *const u32) callconv(.c) void {}
        fn renderbufferStorage(_: u32, _: u32, _: i32, _: i32) callconv(.c) void {}
        fn createShader(_: u32) callconv(.c) u32 {
            const id = next_shader;
            next_shader += 1;
            return id;
        }
        fn deleteShader(_: u32) callconv(.c) void {}
        fn shaderSource(_: u32, _: i32, _: [*]const [*:0]const u8, _: ?[*]const i32) callconv(.c) void {}
        fn compileShader(_: u32) callconv(.c) void {}
        fn getShaderiv(_: u32, pname: u32, out: *i32) callconv(.c) void {
            out.* = if (pname == GlProcs.GL_COMPILE_STATUS) 1 else 0;
        }
        fn createProgram() callconv(.c) u32 {
            const id = next_prog;
            next_prog += 1;
            return id;
        }
        fn deleteProgram(_: u32) callconv(.c) void {}
        fn attachShader(_: u32, _: u32) callconv(.c) void {}
        fn linkProgram(_: u32) callconv(.c) void {}
        fn getProgramiv(_: u32, pname: u32, out: *i32) callconv(.c) void {
            out.* = if (pname == GlProcs.GL_LINK_STATUS) 1 else 0;
        }
        fn useProgram(_: u32) callconv(.c) void {}
        fn getUniformLocation(_: u32, _: [*:0]const u8) callconv(.c) i32 {
            return 0;
        }
        fn uniform1i(_: i32, _: i32) callconv(.c) void {}
        fn uniform1f(_: i32, _: f32) callconv(.c) void {}
        fn uniform2f(_: i32, _: f32, _: f32) callconv(.c) void {}
        fn uniform4f(_: i32, _: f32, _: f32, _: f32, _: f32) callconv(.c) void {}
        fn genVertexArrays(_: i32, out: *u32) callconv(.c) void {
            const id = next_vao;
            next_vao += 1;
            if (id < max_ids) vao_owner[id] = current_ctx;
            out.* = id;
        }
        fn bindVertexArray(id: u32) callconv(.c) void {
            if (id != 0 and (id >= max_ids or vao_owner[id] != current_ctx)) {
                cross_ctx_vao_violations += 1;
            }
            bound_vao[current_ctx] = id;
        }
        fn deleteVertexArrays(_: i32, id_ptr: *const u32) callconv(.c) void {
            const id = id_ptr.*;
            if (id == 0) return;
            if (id >= max_ids or vao_owner[id] != current_ctx) {
                cross_ctx_vao_violations += 1;
                return;
            }
            vao_owner[id] = 0;
        }
        fn enableVertexAttribArray(_: u32) callconv(.c) void {}
        fn vertexAttribPointer(_: u32, _: i32, _: u32, _: u8, _: i32, _: ?*const anyopaque) callconv(.c) void {}
        fn vertexAttribIPointer(_: u32, _: i32, _: u32, _: i32, _: ?*const anyopaque) callconv(.c) void {}
        fn drawArrays(_: u32, _: i32, _: i32) callconv(.c) void {
            draw_calls += 1;
        }
    };

    Mock.reset();
    const gl = GlProcs{
        .getError = Mock.getError,
        .getString = Mock.getString,
        .getStringi = null,
        .getIntegerv = Mock.getIntegerv,
        .isEnabled = Mock.isEnabled,
        .enable = Mock.enable,
        .disable = Mock.disable,
        .viewport = Mock.viewport,
        .scissor = Mock.scissor,
        .clearColor = Mock.clearColor,
        .clear = Mock.clear,
        .colorMask = Mock.colorMask,
        .flush = Mock.flush,
        .blendFuncSeparate = Mock.blendFuncSeparate,
        .blendEquation = Mock.blendEquation,
        .pixelStorei = Mock.pixelStorei,
        .genBuffers = Mock.genBuffers,
        .deleteBuffers = Mock.deleteBuffers,
        .bindBuffer = Mock.bindBuffer,
        .bufferData = Mock.bufferData,
        .genSamplers = Mock.genSamplers,
        .deleteSamplers = Mock.deleteSamplers,
        .samplerParameteri = Mock.samplerParameteri,
        .bindSampler = Mock.bindSampler,
        .activeTexture = Mock.activeTexture,
        .genTextures = Mock.genTextures,
        .bindTexture = Mock.bindTexture,
        .deleteTextures = Mock.deleteTextures,
        .texImage2D = Mock.texImage2D,
        .texSubImage2D = Mock.texSubImage2D,
        .texParameteri = Mock.texParameteri,
        .genFramebuffers = Mock.genFramebuffers,
        .bindFramebuffer = Mock.bindFramebuffer,
        .deleteFramebuffers = Mock.deleteFramebuffers,
        .checkFramebufferStatus = Mock.checkFramebufferStatus,
        .framebufferTexture2D = Mock.framebufferTexture2D,
        .framebufferRenderbuffer = Mock.framebufferRenderbuffer,
        .blitFramebuffer = Mock.blitFramebuffer,
        .genRenderbuffers = Mock.genRenderbuffers,
        .bindRenderbuffer = Mock.bindRenderbuffer,
        .deleteRenderbuffers = Mock.deleteRenderbuffers,
        .renderbufferStorage = Mock.renderbufferStorage,
        .renderbufferStorageMultisample = null,
        .createShader = Mock.createShader,
        .deleteShader = Mock.deleteShader,
        .shaderSource = Mock.shaderSource,
        .compileShader = Mock.compileShader,
        .getShaderiv = Mock.getShaderiv,
        .createProgram = Mock.createProgram,
        .deleteProgram = Mock.deleteProgram,
        .attachShader = Mock.attachShader,
        .linkProgram = Mock.linkProgram,
        .getProgramiv = Mock.getProgramiv,
        .useProgram = Mock.useProgram,
        .getUniformLocation = Mock.getUniformLocation,
        .uniform1i = Mock.uniform1i,
        .uniform1f = Mock.uniform1f,
        .uniform2f = Mock.uniform2f,
        .uniform4f = Mock.uniform4f,
        .genVertexArrays = Mock.genVertexArrays,
        .bindVertexArray = Mock.bindVertexArray,
        .deleteVertexArrays = Mock.deleteVertexArrays,
        .enableVertexAttribArray = Mock.enableVertexAttribArray,
        .vertexAttribPointer = Mock.vertexAttribPointer,
        .vertexAttribIPointer = Mock.vertexAttribIPointer,
        .drawArrays = Mock.drawArrays,
        .eglImageTargetTexture2DOES = null,
    };

    var renderer: NativeGles2D = .{};
    var video: gles_comp.GlesVideoCompositor = .{};
    var backing1: NativeGlBacking = .{};
    var backing2: NativeGlBacking = .{};

    const verts = [_]n2d.GpuVertex{
        .{ .pos = .{ 0, 0 }, .uv = .{ 0, 0 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
        .{ .pos = .{ 16, 0 }, .uv = .{ 1, 0 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
        .{ .pos = .{ 0, 16 }, .uv = .{ 0, 1 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
        .{ .pos = .{ 0, 16 }, .uv = .{ 0, 1 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
        .{ .pos = .{ 16, 0 }, .uv = .{ 1, 0 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
        .{ .pos = .{ 16, 16 }, .uv = .{ 1, 1 }, .color = .{ 1, 1, 1, 1 }, .prim_idx = 0 },
    };
    const cmds = [_]n2d.GpuCmdC{
        .{ .kind = @backingInt(n2d.CmdKind.draw_batch), .vertex_count = 6, .scissor = .{ 0, 0, 64, 64 } },
        .{ .kind = @backingInt(n2d.CmdKind.push_layer), .rect_px = .{ 0, 0, 16, 16 } },
        .{ .kind = @backingInt(n2d.CmdKind.draw_batch), .vertex_count = 6, .scissor = .{ 0, 0, 16, 16 } },
        .{ .kind = @backingInt(n2d.CmdKind.pop_layer), .rect_px = .{ 0, 0, 16, 16 }, .params = .{ 1.5, 1.5, 0, 0 }, .scissor = .{ 0, 0, 64, 64 }, .aux_prim_vert_count = 6 },
        .{ .kind = @backingInt(n2d.CmdKind.backdrop_blur), .rect_px = .{ 0, 0, 16, 16 }, .params = .{ 0, 2.0, 0, 0 }, .scissor = .{ 0, 0, 64, 64 } },
    };
    const empty_rgba: [4]u8 = @splat(0);

    // Context 1 (primary window)
    Mock.current_ctx = 1;
    try std.testing.expect(renderer.renderWithPipeline(
        std.testing.allocator,
        gl,
        &backing1,
        false,
        64,
        64,
        0,
        0,
        &.{},
        &verts,
        &.{},
        &.{},
        &cmds,
        &empty_rgba,
        1,
        1,
        0,
        0,
        &empty_rgba,
        1,
        1,
        0,
        0,
        &empty_rgba,
        1,
        1,
        0,
        &.{},
        .srgb,
    ));
    try std.testing.expect(video.presentBackingOnlyWithPipelineVao(gl, backing1.backing_tex, false, .srgb, 0, 64, 64, backing1.empty_vao));
    try std.testing.expectEqual(@as(u8, 1), Mock.vao_owner[backing1.vao]);
    try std.testing.expectEqual(@as(u8, 1), Mock.vao_owner[backing1.empty_vao]);
    try std.testing.expectEqual(@as(u8, 1), Mock.fbo_owner[backing1.backing_fbo]);

    // Context 2 (secondary window sharing VBO/programs/textures, NOT VAOs/FBOs)
    Mock.current_ctx = 2;
    try std.testing.expect(renderer.renderWithPipeline(
        std.testing.allocator,
        gl,
        &backing2,
        false,
        64,
        64,
        0,
        0,
        &.{},
        &verts,
        &.{},
        &.{},
        &cmds,
        &empty_rgba,
        1,
        1,
        0,
        0,
        &empty_rgba,
        1,
        1,
        0,
        0,
        &empty_rgba,
        1,
        1,
        0,
        &.{},
        .srgb,
    ));
    try std.testing.expect(video.presentBackingOnlyWithPipelineVao(gl, backing2.backing_tex, false, .srgb, 0, 64, 64, backing2.empty_vao));
    try std.testing.expect(video.presentBackingOnlyWithPipeline(gl, backing2.backing_tex, false, .srgb, 0, 64, 64));
    try std.testing.expectEqual(@as(u8, 2), Mock.vao_owner[backing2.vao]);
    try std.testing.expectEqual(@as(u8, 2), Mock.vao_owner[backing2.empty_vao]);
    try std.testing.expectEqual(@as(u8, 2), Mock.fbo_owner[backing2.backing_fbo]);
    try std.testing.expect(backing1.vao != backing2.vao);
    try std.testing.expect(backing1.empty_vao != backing2.empty_vao);
    try std.testing.expect(backing1.backing_fbo != backing2.backing_fbo);

    // Tear down each backing on its owning context, then shared engine resources on context 1.
    Mock.current_ctx = 2;
    backing2.destroyAll(gl);
    Mock.current_ctx = 1;
    backing1.destroyAll(gl);
    video.destroy(gl);
    renderer.destroy(gl);

    try std.testing.expectEqual(@as(u32, 0), Mock.cross_ctx_vao_violations);
    try std.testing.expectEqual(@as(u32, 0), Mock.cross_ctx_fbo_violations);
    try std.testing.expectEqual(@as(u32, 0), Mock.liveCount(&Mock.vao_owner));
    try std.testing.expectEqual(@as(u32, 0), Mock.liveCount(&Mock.fbo_owner));
}

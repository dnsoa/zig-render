#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_2d_frag.
// Matches ABI-locked GpuPrim (128B) and GpuClip (64B) in src/backends/native/native_2d.zig.

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 2) flat in uint v_prim_idx;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform DrawPush {
    vec2 target_origin;
    vec2 target_size;
    vec2 tex_uv_scale;
    vec2 _pad0;
} pc;

struct GpuPrim {
    int kind;
    int clip_idx;
    float px_scale;
    int flags;
    vec4 rect;
    vec4 radii;
    vec4 color0;
    vec4 p0;
    vec4 p1;
    vec4 aux_rect;
    vec4 aux_radii;
};

struct GpuClip {
    vec4 rect;
    vec4 radii;
    vec4 inv_mat;
    vec2 inv_trans;
    float px_scale;
    int parent_idx;
};

layout(set = 0, binding = 0) uniform sampler2D u_tex0;
layout(std430, set = 0, binding = 1) readonly buffer PrimBuf { GpuPrim prims[]; };
layout(std430, set = 0, binding = 2) readonly buffer ClipBuf { GpuClip clips[]; };

float zrSrgbToLinear1(float c) {
    float s = (c < 0.0) ? -1.0 : 1.0;
    float a = abs(c);
    float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    return s * lin;
}

vec3 zrDecodeSrgbToBacking(vec3 srgb, int linear_mode) {
    if (linear_mode <= 0) return srgb;
    vec3 lin = vec3(zrSrgbToLinear1(srgb.r), zrSrgbToLinear1(srgb.g), zrSrgbToLinear1(srgb.b));
    if (linear_mode == 2) {
        return vec3(
            0.8224621 * lin.r + 0.1775380 * lin.g,
            0.0331941 * lin.r + 0.9668058 * lin.g,
            0.0170827 * lin.r + 0.0723974 * lin.g + 0.9105199 * lin.b
        );
    }
    if (linear_mode == 3) {
        return vec3(
            0.6274039 * lin.r + 0.3292830 * lin.g + 0.0433131 * lin.b,
            0.0690973 * lin.r + 0.9195404 * lin.g + 0.0113623 * lin.b,
            0.0163914 * lin.r + 0.0880133 * lin.g + 0.8955953 * lin.b
        );
    }
    return lin;
}

float zrRRectSdf(vec2 p, vec4 rect, vec4 radii) {
    vec2 half_sz = max(rect.zw * 0.5, vec2(0.0));
    vec2 center = rect.xy + half_sz;
    vec2 q = p - center;
    float r = (q.y < 0.0)
        ? ((q.x < 0.0) ? radii.x : radii.y)
        : ((q.x >= 0.0) ? radii.z : radii.w);
    r = clamp(r, 0.0, min(half_sz.x, half_sz.y));
    vec2 d = abs(q) - half_sz + r;
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;
}

float zrErf(float x) {
    float s = sign(x);
    float a = abs(x);
    float t = 1.0 + (0.278393 + (0.230389 + (0.000972 + 0.078108 * a) * a) * a) * a;
    float t2 = t * t;
    return s * (1.0 - 1.0 / (t2 * t2));
}

float zrBoxShadowCov(
    vec2 lp, float px_scale, int flags, vec4 rect, vec4 radii,
    float sigma, vec4 aux_rect, vec4 aux_radii
) {
    float sc = max(px_scale, 1e-4);
    float raw = 0.0;
    if (sigma <= 0.1) {
        raw = clamp(0.5 - zrRRectSdf(lp, rect, radii) / sc, 0.0, 1.0);
    } else {
        vec2 half_sz = max(rect.zw * 0.5, vec2(0.0));
        vec2 q = lp - (rect.xy + half_sz);
        float y_lo = max(-half_sz.y, q.y - 3.0 * sigma);
        float y_hi = min(half_sz.y, q.y + 3.0 * sigma);
        if (y_hi > y_lo) {
            float inv_s2 = 1.0 / (1.41421356 * sigma);
            float min_h = min(half_sz.x, half_sz.y);
            float step_y = (y_hi - y_lo) / 7.0;
            float acc = 0.0;
            for (int k = 0; k < 7; ++k) {
                float yy = y_lo + (float(k) + 0.5) * step_y;
                float ay = abs(yy);
                float rL = clamp((yy < 0.0) ? radii.x : radii.w, 0.0, min_h);
                float xL = -half_sz.x;
                if (ay > half_sz.y - rL) {
                    float dy = ay - (half_sz.y - rL);
                    xL = -(half_sz.x - rL + sqrt(max(0.0, rL * rL - dy * dy)));
                }
                float rR = clamp((yy < 0.0) ? radii.y : radii.z, 0.0, min_h);
                float xR = half_sz.x;
                if (ay > half_sz.y - rR) {
                    float dy = ay - (half_sz.y - rR);
                    xR = half_sz.x - rR + sqrt(max(0.0, rR * rR - dy * dy));
                }
                float ix = 0.5 * (zrErf((xR - q.x) * inv_s2) - zrErf((xL - q.x) * inv_s2));
                float zn = (yy - q.y) / sigma;
                acc += ix * exp(-0.5 * zn * zn);
            }
            raw = clamp(acc * step_y / (2.50662827 * sigma), 0.0, 1.0);
        }
    }
    if (flags == 0) {
        return raw * clamp(0.5 + zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
    } else if (flags == 2) {
        float inner_cov = clamp(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
        return max(0.0, raw - inner_cov);
    }
    return (1.0 - raw) * clamp(0.5 - zrRRectSdf(lp, aux_rect, aux_radii) / sc, 0.0, 1.0);
}

float zrEvalClips(vec2 root_px, int clip_idx) {
    float cov = 1.0;
    int ci = clip_idx;
    for (int i = 0; i < 32 && ci >= 0; ++i) {
        GpuClip c = clips[ci];
        vec2 lp = vec2(
            c.inv_mat.x * root_px.x + c.inv_mat.z * root_px.y + c.inv_trans.x,
            c.inv_mat.y * root_px.x + c.inv_mat.w * root_px.y + c.inv_trans.y
        );
        float d = zrRRectSdf(lp, c.rect, c.radii);
        cov *= clamp(0.5 - d / max(c.px_scale, 1e-4), 0.0, 1.0);
        if (cov <= 0.0) return 0.0;
        ci = c.parent_idx;
    }
    return cov;
}

vec4 zrEvalBlendMode(vec4 fg, vec4 bg, int bmode, vec3 min_rgb, vec3 max_rgb) {
    float sa = fg.a;
    float da = bg.a;
    float inv_sa = 1.0 - sa;
    float inv_da = 1.0 - da;
    float ua = clamp(sa + da * inv_sa, 0.0, 1.0);
    if (bmode == 0) return vec4(0.0);
    if (bmode == 1) return fg;
    if (bmode == 2) return vec4(clamp(fg.rgb + bg.rgb * inv_sa, min_rgb, max_rgb), ua);
    if (bmode == 3) return bg * inv_sa;
    if (bmode == 4) return vec4(clamp(fg.rgb + bg.rgb, min_rgb, max_rgb), min(1.0, sa + da));
    if (bmode == 5) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    if (bmode == 6) return vec4(clamp(fg.rgb + bg.rgb - fg.rgb * bg.rgb, min_rgb, max_rgb), ua);
    if (bmode == 7) {
        vec3 ov_lo = 2.0 * fg.rgb * bg.rgb;
        vec3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
        vec3 blend_rgb = vec3(
            (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
            (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
            (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
        );
        return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
    }
    if (bmode == 8) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + min(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    if (bmode == 9) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + max(fg.rgb * da, bg.rgb * sa), min_rgb, max_rgb), ua);
    if (bmode == 10) return vec4(clamp(fg.rgb * da, min_rgb, max_rgb), clamp(sa * da, 0.0, 1.0));
    if (bmode == 11) return vec4(clamp(fg.rgb * da + bg.rgb * inv_sa, min_rgb, max_rgb), da);
    if (bmode == 12) return vec4(clamp(fg.rgb * inv_da + bg.rgb, min_rgb, max_rgb), ua);
    if (bmode == 13) return vec4(clamp(bg.rgb * sa, min_rgb, max_rgb), clamp(da * sa, 0.0, 1.0));
    if (bmode == 14) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa, min_rgb, max_rgb), clamp(sa * inv_da + da * inv_sa, 0.0, 1.0));
    if (bmode == 15) return vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + abs(fg.rgb * da - bg.rgb * sa), min_rgb, max_rgb), ua);
    return bg;
}

vec4 zrApplyColorFilter(vec4 pm, int flags, vec4 r0, vec4 r1, vec4 r2, vec4 r3, vec4 aux, int linear_mode) {
    int cf_kind = (flags >> 2) & 3;
    if (cf_kind == 0) return pm;
    float min_v = (linear_mode > 0) ? -65504.0 : 0.0;
    float max_v = (linear_mode > 0) ? 65504.0 : 1.0;
    vec3 min_rgb = vec3(min_v);
    vec3 max_rgb = vec3(max_v);
    if (cf_kind == 1) {
        float a = clamp(pm.a, 0.0, 1.0);
        vec3 u = (a > 1e-5) ? clamp(pm.rgb / a, min_rgb, max_rgb) : vec3(0.0);
        vec4 rgba = vec4(u, a);
        vec3 out_rgb = clamp(vec3(
            dot(r0, rgba) + aux.x,
            dot(r1, rgba) + aux.y,
            dot(r2, rgba) + aux.z
        ), min_rgb, max_rgb);
        float out_a = clamp(dot(r3, rgba) + aux.w, 0.0, 1.0);
        return vec4(out_rgb * out_a, out_a);
    }
    vec4 fg = vec4(clamp(aux.rgb, min_rgb, max_rgb), clamp(aux.a, 0.0, 1.0));
    vec4 bg = vec4(clamp(pm.rgb, min_rgb, max_rgb), clamp(pm.a, 0.0, 1.0));
    int bmode = (flags >> 8) & 15;
    return zrEvalBlendMode(fg, bg, bmode, min_rgb, max_rgb);
}

void main() {
    GpuPrim pr = prims[v_prim_idx];
    int linear_mode = int(pc._pad0.y + 0.5);
    vec2 root_px = gl_FragCoord.xy + pc.target_origin;
    float clip_cov = zrEvalClips(root_px, pr.clip_idx);
    if (clip_cov <= 0.0) {
        out_color = vec4(0.0);
        return;
    }

    float sc = max(pr.px_scale, 1e-4);
    vec4 out_col = vec4(0.0);
    float geom_cov = 0.0;

    if (pr.kind == 0) {
        if (pr.flags == 1) {
            geom_cov = clamp(v_color.a, 0.0, 1.0);
            out_col = pr.color0 * geom_cov;
        } else {
            geom_cov = 1.0;
            out_col = v_color;
        }
    } else if (pr.kind == 1) {
        float cov = clamp(0.5 - zrRRectSdf(v_uv, pr.rect, pr.radii) / sc, 0.0, 1.0);
        geom_cov = cov;
        out_col = pr.color0 * cov;
    } else if (pr.kind == 2) {
        float hw = max(pr.p0.x * 0.5, 0.0);
        float d = zrRRectSdf(v_uv, pr.rect, pr.radii);
        float cov = clamp(0.5 - (abs(d) - hw) / sc, 0.0, 1.0);
        geom_cov = cov;
        out_col = pr.color0 * cov;
    } else if (pr.kind == 3) {
        float cov = clamp(0.5 - zrRRectSdf(v_uv, pr.rect, pr.radii) / sc, 0.0, 1.0);
        geom_cov = cov;
        if (cov > 0.0) {
            vec2 ab = pr.p0.zw - pr.p0.xy;
            float t = clamp(dot(v_uv - pr.p0.xy, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
            out_col = texture(u_tex0, vec2((t * 255.0 + 0.5) / 256.0, pr.p1.y)) * (pr.p1.x * cov);
        }
    } else if (pr.kind == 4) {
        float cov = clamp(0.5 - zrRRectSdf(v_uv, pr.rect, pr.radii) / sc, 0.0, 1.0);
        if (cov > 0.0) {
            float t = 0.0;
            bool valid = false;
            if (pr.aux_rect.w < 0.5) {
                float rx = max(pr.p0.z, 1e-6);
                float ry = max((pr.p0.w > 0.0) ? pr.p0.w : pr.p0.z, 1e-6);
                t = clamp(length((v_uv - pr.p0.xy) / vec2(rx, ry)), 0.0, 1.0);
                valid = true;
            } else {
                vec2 cd = pr.p0.xy - pr.aux_rect.xy;
                float r0 = pr.aux_rect.z;
                float dr = pr.p0.z - r0;
                vec2 pd = v_uv - pr.aux_rect.xy;
                float a = dot(cd, cd) - dr * dr;
                float b = dot(pd, cd) + r0 * dr;
                float c = dot(pd, pd) - r0 * r0;
                if (abs(a) < 1e-6) {
                    if (abs(b) > 1e-6) {
                        float tc = c / (2.0 * b);
                        if (r0 + tc * dr >= 0.0) { t = clamp(tc, 0.0, 1.0); valid = true; }
                    }
                } else {
                    float disc = b * b - a * c;
                    if (disc >= 0.0) {
                        float s = sqrt(disc);
                        float t1 = (b + s) / a;
                        float t2 = (b - s) / a;
                        float tmax = max(t1, t2);
                        float tmin = min(t1, t2);
                        if (r0 + tmax * dr >= 0.0) { t = clamp(tmax, 0.0, 1.0); valid = true; }
                        else if (r0 + tmin * dr >= 0.0) { t = clamp(tmin, 0.0, 1.0); valid = true; }
                    }
                }
            }
            if (valid) {
                geom_cov = cov;
                out_col = texture(u_tex0, vec2((t * 255.0 + 0.5) / 256.0, pr.p1.y)) * (pr.p1.x * cov);
            }
        }
    } else if (pr.kind == 5) {
        float cov = zrBoxShadowCov(v_uv, pr.px_scale, pr.flags, pr.rect, pr.radii, pr.p0.x, pr.aux_rect, pr.aux_radii);
        geom_cov = cov;
        out_col = pr.color0 * cov;
    } else if (pr.kind == 6) {
        vec2 pa = v_uv - pr.p0.xy;
        vec2 ba = pr.p0.zw - pr.p0.xy;
        float denom = dot(ba, ba);
        float h = (denom > 1e-6) ? clamp(dot(pa, ba) / denom, 0.0, 1.0) : 0.0;
        float dist = length(pa - ba * h) - pr.p1.x;
        float cov = clamp(0.5 - dist / sc, 0.0, 1.0);
        geom_cov = cov;
        out_col = pr.color0 * cov;
    } else if (pr.kind == 7) {
        int base_mode = pr.flags & 3;
        if (base_mode == 2) {
            float cov = clamp(0.5 - zrRRectSdf(v_uv, pr.rect, pr.radii) / sc, 0.0, 1.0);
            geom_cov = cov;
            if (cov > 0.0) {
                vec2 half_texel = pr.p0.zw * 0.5;
                vec2 norm_uv = clamp((root_px - pr.p0.xy) * pr.p0.zw, half_texel, 1.0 - half_texel);
                out_col = texture(u_tex0, norm_uv * pc.tex_uv_scale) * (pr.color0.a * cov);
            }
        } else if (base_mode == 1) {
            geom_cov = 1.0;
            vec4 c = texture(u_tex0, v_uv * pc.tex_uv_scale);
            if ((pr.flags & 128) != 0 && linear_mode > 0) {
                float a = clamp(c.a, 0.0, 1.0);
                vec3 u = (a > 1e-5) ? zrDecodeSrgbToBacking(clamp(c.rgb / a, vec3(0.0), vec3(1.0)), linear_mode) : vec3(0.0);
                c = vec4(u * a, a);
            }
            c = zrApplyColorFilter(c, pr.flags, pr.rect, pr.radii, pr.p0, pr.p1, pr.aux_rect, linear_mode);
            out_col = c * pr.color0.a;
        } else {
            geom_cov = 1.0;
            vec4 raw = texture(u_tex0, v_uv * pc.tex_uv_scale);
            vec4 c;
            if ((pr.flags & 64) != 0) {
                c = raw;
                if ((pr.flags & 128) != 0 && linear_mode > 0) {
                    float a = clamp(c.a, 0.0, 1.0);
                    vec3 u = (a > 1e-5) ? max(vec3(0.0), zrDecodeSrgbToBacking(clamp(c.rgb / a, vec3(0.0), vec3(1.0)), linear_mode)) : vec3(0.0);
                    c = vec4(u * a, a);
                }
            } else {
                vec3 rgb = ((pr.flags & 128) != 0) ? max(vec3(0.0), zrDecodeSrgbToBacking(raw.rgb, linear_mode)) : raw.rgb;
                c = vec4(rgb * raw.a, raw.a);
            }
            if ((pr.flags & 16) != 0) {
                if ((pr.flags & 32) != 0) {
                    c = vec4(c.rgb * v_color.rgb + max(c.a - c.rgb, vec3(0.0)) * pr.color0.rgb * v_color.a, c.a * v_color.a);
                } else {
                    c = c * v_color;
                }
            }
            c = zrApplyColorFilter(c, pr.flags, pr.rect, pr.radii, pr.p0, pr.p1, pr.aux_rect, linear_mode);
            out_col = c * pr.color0.a;
        }
    } else if (pr.kind == 8) {
        // Note: `glyph_tex` (VK_FORMAT_R8_UNORM) is created with VkComponentMapping
        // `(ONE, ONE, ONE, R)` in `src/backends/native/vulkan.zig`, so `s.a` reads
        // coverage uniformly for both R8_UNORM mono atlas and RGBA8 transient glyphs.
        // Do NOT switch mono sampling to `s.r` unless that swizzle is removed.
        vec4 s = texture(u_tex0, v_uv);
        geom_cov = s.a;
        if ((pr.flags & 1) != 0) {
            vec4 s_col = s;
            if ((pr.flags & 128) != 0 && linear_mode > 0) {
                float a = clamp(s.a, 0.0, 1.0);
                vec3 u = (a > 1e-5) ? zrDecodeSrgbToBacking(clamp(s.rgb / a, vec3(0.0), vec3(1.0)), linear_mode) : vec3(0.0);
                s_col = vec4(u * a, a);
            }
            vec4 c = zrApplyColorFilter(s_col, pr.flags, pr.rect, pr.radii, pr.p0, pr.p1, pr.aux_rect, linear_mode);
            out_col = c * v_color.a;
        } else {
            out_col = v_color * s.a;
        }
    } else if (pr.kind == 9) {
        float cov = clamp(0.5 - zrRRectSdf(v_uv, pr.rect, pr.radii) / sc, 0.0, 1.0);
        geom_cov = cov;
        if (cov > 0.0) {
            vec2 rel = v_uv - pr.p0.xy;
            float turn = (abs(rel.x) + abs(rel.y) > 1e-6) ? (atan(rel.y, rel.x) * 0.159154943) : 0.0;
            if (turn < 0.0) turn += 1.0;
            float t = clamp((turn - pr.p0.z) * pr.p0.w, 0.0, 1.0);
            out_col = texture(u_tex0, vec2((t * 255.0 + 0.5) / 256.0, pr.p1.y)) * (pr.p1.x * cov);
        }
    }

    int mask_mode = int(pc._pad0.x + 0.5);
    if (mask_mode == 1) { out_color = vec4(0.0, 0.0, 0.0, geom_cov * clip_cov); return; }
    if (mask_mode == 2) { out_color = vec4(0.0, 0.0, 0.0, max(0.0, (geom_cov - out_col.a) * clip_cov)); return; }
    if (mask_mode == 3) { out_color = vec4(out_col.rgb * clip_cov, max(0.0, (geom_cov - out_col.a) * clip_cov)); return; }
    out_color = out_col * clip_cov;
}

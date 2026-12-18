#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_ycbcr_frag.
// Used with immutable VkSamplerYcbcrConversion (hardware DMABUF / AHardwareBuffer / DXGI NV12 & P010).

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform VideoPush {
    vec2 viewport;
    int mode;
    int color_matrix;
    vec4 dst_rect;
    vec4 clip_rect;
    vec4 radii;
    int full_range;
    int rotation;
    int mirror_x;
    int backing_linear;
    int src_primaries;
    int src_transfer;
    int dst_primaries;
    int dst_transfer;
    float sdr_white_nits;
    float max_headroom;
    float p010_scale;
    float _pad_v2;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_ycbcr_tex;

float zrSrgbToLinear1(float c) {
    float a = abs(c);
    float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    return (c < 0.0) ? -lin : lin;
}

float zrLinearToSrgb1(float l) {
    float a = abs(l);
    float enc = (a <= 0.0031308) ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055);
    return (l < 0.0) ? -enc : enc;
}

float zrPqToLinear1(float e, float white_nits) {
    float v = clamp(e, 0.0, 1.0);
    if (v <= 0.0) return 0.0;
    float vp = pow(v, 1.0 / 78.84375);
    float num = max(vp - 0.8359375, 0.0);
    float den = max(18.8515625 - 18.6875 * vp, 1e-6);
    float l_norm = pow(num / den, 1.0 / 0.1593017578125);
    return (l_norm * 10000.0) / max(white_nits, 80.0);
}

float zrLinearToPq1(float l, float white_nits) {
    if (l <= 0.0) return 0.0;
    float y = clamp((l * max(white_nits, 80.0)) / 10000.0, 0.0, 1.0);
    float ym = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * ym) / (1.0 + 18.6875 * ym), 78.84375);
}

float zrHlgInvOetf1(float e) {
    float v = clamp(e, 0.0, 1.0);
    return (v <= 0.5) ? ((v * v) / 3.0) : ((exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0);
}

float zrHlgOetf1(float s) {
    float v = clamp(s, 0.0, 1.0);
    return (v <= (1.0 / 12.0)) ? sqrt(3.0 * v) : (0.17883277 * log(12.0 * v - 0.28466892) + 0.55991073);
}

vec3 zrDecodeTransfer(vec3 v, int xfer, float white_nits) {
    if (xfer == 1) return v;
    if (xfer == 2) {
        return vec3(zrPqToLinear1(v.r, white_nits), zrPqToLinear1(v.g, white_nits), zrPqToLinear1(v.b, white_nits));
    }
    if (xfer == 3) {
        vec3 s = vec3(zrHlgInvOetf1(v.r), zrHlgInvOetf1(v.g), zrHlgInvOetf1(v.b));
        float ys = max(0.2627 * s.r + 0.6780 * s.g + 0.0593 * s.b, 1e-6);
        return s * (pow(ys, 0.2) * (1000.0 / max(white_nits, 80.0)));
    }
    return vec3(zrSrgbToLinear1(v.r), zrSrgbToLinear1(v.g), zrSrgbToLinear1(v.b));
}

vec3 zrEncodeTransfer(vec3 lin, int xfer, float white_nits) {
    if (xfer == 1) return lin;
    if (xfer == 2) {
        return vec3(zrLinearToPq1(lin.r, white_nits), zrLinearToPq1(lin.g, white_nits), zrLinearToPq1(lin.b, white_nits));
    }
    if (xfer == 3) {
        float scale = max(white_nits, 80.0) / 1000.0;
        vec3 d = max(lin * scale, vec3(0.0));
        float yd = 0.2627 * d.r + 0.6780 * d.g + 0.0593 * d.b;
        if (yd <= 1e-7) return vec3(0.0);
        float inv_ootf = pow(yd, -0.2 / 1.2);
        return vec3(zrHlgOetf1(d.r * inv_ootf), zrHlgOetf1(d.g * inv_ootf), zrHlgOetf1(d.b * inv_ootf));
    }
    return vec3(zrLinearToSrgb1(lin.r), zrLinearToSrgb1(lin.g), zrLinearToSrgb1(lin.b));
}

vec3 zrToneMapHdrToSdr(vec3 rgb) {
    vec3 c = max(rgb, vec3(0.0));
    float m = max(c.r, max(c.g, c.b));
    if (m <= 0.75) return c;
    float mapped = 0.75 + 0.25 * ((m - 0.75) / (m - 0.5));
    return c * (mapped / m);
}

vec3 zrConvertGamut(vec3 c, int src_p, int dst_p) {
    int s = (src_p == 1) ? 0 : src_p;
    int d = (dst_p == 1) ? 0 : dst_p;
    if (s == d) return c;
    vec3 b = c;
    if (s == 2) {
        b = vec3(
            1.2249401 * c.r - 0.2249402 * c.g,
           -0.0420569 * c.r + 1.0420571 * c.g,
           -0.0196376 * c.r - 0.0786361 * c.g + 1.0982735 * c.b
        );
    } else if (s == 3) {
        b = vec3(
            1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b,
           -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b,
           -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b
        );
    }
    if (d == 2) {
        return vec3(
            0.8224621 * b.r + 0.1775380 * b.g,
            0.0331941 * b.r + 0.9668058 * b.g,
            0.0170827 * b.r + 0.0723974 * b.g + 0.9105199 * b.b
        );
    }
    if (d == 3) {
        return vec3(
            0.6274040 * b.r + 0.3292820 * b.g + 0.0433136 * b.b,
            0.0690970 * b.r + 0.9195400 * b.g + 0.0113612 * b.b,
            0.0163916 * b.r + 0.0880132 * b.g + 0.8955950 * b.b
        );
    }
    return b;
}

vec3 zrMapVideoColor(vec3 rgb_enc, int src_p, int src_t, int dst_p, int dst_t, float white_nits, float headroom) {
    if (src_p <= 1 && dst_p <= 1 && src_t == 0 && dst_t == 0 && headroom <= 1.001 &&
        rgb_enc.r >= 0.0 && rgb_enc.r <= 1.0 &&
        rgb_enc.g >= 0.0 && rgb_enc.g <= 1.0 &&
        rgb_enc.b >= 0.0 && rgb_enc.b <= 1.0) {
        return rgb_enc;
    }
    vec3 in_c = (src_t == 2 || src_t == 3) ? clamp(rgb_enc, vec3(0.0), vec3(1.0)) : rgb_enc;
    vec3 lin = zrDecodeTransfer(in_c, src_t, white_nits);
    vec3 dst_lin = zrConvertGamut(lin, src_p, dst_p);
    if (headroom <= 1.001 && (src_t == 2 || src_t == 3 || (src_t == 1 && max(dst_lin.r, max(dst_lin.g, dst_lin.b)) > 1.01))) {
        dst_lin = zrToneMapHdrToSdr(dst_lin);
    }
    dst_lin = clamp(dst_lin, vec3(0.0), vec3(max(headroom, 1.0)));
    if (dst_t == 1) return dst_lin;
    return clamp(zrEncodeTransfer(dst_lin, dst_t, white_nits), vec3(0.0), vec3(1.0));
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

void main() {
    float cov = clamp(0.5 - zrRRectSdf(gl_FragCoord.xy, pc.clip_rect, pc.radii), 0.0, 1.0);
    if (cov <= 0.0) {
        out_color = vec4(0.0);
        return;
    }
    vec2 uv = v_uv;
    if (pc.mirror_x != 0) uv.x = 1.0 - uv.x;
    if (pc.rotation == 1) uv = vec2(uv.y, 1.0 - uv.x);
    else if (pc.rotation == 2) uv = vec2(1.0 - uv.x, 1.0 - uv.y);
    else if (pc.rotation == 3) uv = vec2(1.0 - uv.y, uv.x);

    vec3 rgb = clamp(texture(u_ycbcr_tex, uv).rgb, vec3(0.0), vec3(1.0));
    vec3 mapped = zrMapVideoColor(rgb, pc.src_primaries, pc.src_transfer, pc.dst_primaries, pc.dst_transfer, pc.sdr_white_nits, pc.max_headroom);
    out_color = vec4(mapped * cov, cov);
}

#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_vid_frag.
// mode 0 = bi-planar NV12 (R8 Y + RG8 UV), mode 1 = RGBA/BGRA video, mode 2 = premultiplied UI backing.

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_px;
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
    int _pad_v;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_tex0;
layout(set = 0, binding = 1) uniform sampler2D u_tex1;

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

vec3 yuvToRgb(float y, float cb, float cr) {
    float yf = (pc.full_range != 0) ? y : clamp((y - 16.0 / 255.0) * (255.0 / 219.0), 0.0, 1.0);
    float u = (pc.full_range != 0) ? (cb - 0.5) : ((cb - 128.0 / 255.0) * (255.0 / 224.0));
    float v = (pc.full_range != 0) ? (cr - 0.5) : ((cr - 128.0 / 255.0) * (255.0 / 224.0));
    if (pc.color_matrix == 1) {
        return clamp(vec3(yf + 1.402 * v, yf - 0.344136 * u - 0.714136 * v, yf + 1.772 * u), 0.0, 1.0);
    } else if (pc.color_matrix == 2) {
        return clamp(vec3(yf + 1.4746 * v, yf - 0.164553 * u - 0.571353 * v, yf + 1.8814 * u), 0.0, 1.0);
    }
    return clamp(vec3(yf + 1.5748 * v, yf - 0.187324 * u - 0.468124 * v, yf + 1.8556 * u), 0.0, 1.0);
}

void main() {
    if (pc.mode == 2) {
        out_color = texture(u_tex0, v_uv);
        return;
    }
    float cov = clamp(0.5 - zrRRectSdf(v_px, pc.clip_rect, pc.radii), 0.0, 1.0);
    if (cov <= 0.0) discard;
    vec4 c;
    if (pc.mode == 0) {
        float y = texture(u_tex0, v_uv).r;
        vec2 uv = texture(u_tex1, v_uv).rg;
        c = vec4(yuvToRgb(y, uv.x, uv.y), 1.0);
    } else {
        c = texture(u_tex0, v_uv);
    }
    out_color = vec4(c.rgb * c.a * cov, c.a * cov);
}

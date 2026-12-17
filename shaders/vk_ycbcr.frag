#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_ycbcr_frag.
// Used with immutable VkSamplerYcbcrConversion (hardware DMABUF / AHardwareBuffer / DXGI NV12).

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

layout(set = 0, binding = 0) uniform sampler2D u_ycbcr_tex;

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
    float cov = clamp(0.5 - zrRRectSdf(v_px, pc.clip_rect, pc.radii), 0.0, 1.0);
    if (cov <= 0.0) discard;
    vec3 rgb = texture(u_ycbcr_tex, v_uv).rgb;
    out_color = vec4(rgb * cov, cov);
}

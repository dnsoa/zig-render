#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_blend_frag.

layout(location = 0) in vec2 v_local_px;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform BlendPush {
    vec4 dst_rect;
    vec2 inv_parent_size;
    vec2 inv_src_size;
    vec2 inv_dst_size;
    int mode;
    int linear_mode;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_src_tex;
layout(set = 0, binding = 1) uniform sampler2D u_dst_tex;

void main() {
    vec4 src = texture(u_src_tex, v_local_px * pc.inv_src_size);
    vec4 dst = texture(u_dst_tex, v_local_px * pc.inv_dst_size);
    float min_v = (pc.linear_mode > 0) ? -65504.0 : 0.0;
    float max_v = (pc.linear_mode > 0) ? 65504.0 : 1.0;
    vec3 min_rgb = vec3(min_v);
    vec3 max_rgb = vec3(max_v);
    vec4 fg = vec4(clamp(src.rgb, min_rgb, max_rgb), clamp(src.a, 0.0, 1.0));
    vec4 bg = vec4(clamp(dst.rgb, min_rgb, max_rgb), clamp(dst.a, 0.0, 1.0));
    float sa = fg.a;
    float da = bg.a;
    float inv_sa = 1.0 - sa;
    float inv_da = 1.0 - da;
    float ua = clamp(sa + da * inv_sa, 0.0, 1.0);
    vec3 blend_rgb;
    if (pc.mode == 0) {
        vec3 ov_lo = 2.0 * fg.rgb * bg.rgb;
        vec3 ov_hi = da * sa - 2.0 * (sa - fg.rgb) * (da - bg.rgb);
        blend_rgb = vec3(
            (2.0 * bg.r <= da) ? ov_lo.r : ov_hi.r,
            (2.0 * bg.g <= da) ? ov_lo.g : ov_hi.g,
            (2.0 * bg.b <= da) ? ov_lo.b : ov_hi.b
        );
    } else if (pc.mode == 1) {
        blend_rgb = min(fg.rgb * da, bg.rgb * sa);
    } else if (pc.mode == 2) {
        blend_rgb = max(fg.rgb * da, bg.rgb * sa);
    } else {
        blend_rgb = abs(fg.rgb * da - bg.rgb * sa);
    }
    out_color = vec4(clamp(fg.rgb * inv_da + bg.rgb * inv_sa + blend_rgb, min_rgb, max_rgb), ua);
}

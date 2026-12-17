#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_blur_frag.
// Separable 1D Gaussian backdrop blur with clamped ROI sampling.

layout(location = 0) out vec4 out_color;

layout(push_constant) uniform BlurPush {
    vec2 dst_size;
    vec2 target_tex_size;
    vec2 inv_src_size;
    vec2 src_offset;
    vec2 src_min;
    vec2 src_max;
    vec2 dir;
    float sigma;
    int radius;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_src_tex;

void main() {
    vec2 center = gl_FragCoord.xy + pc.src_offset;
    float s2 = max(2.0 * pc.sigma * pc.sigma, 1e-4);
    vec4 acc = texture(u_src_tex, clamp(center, pc.src_min, pc.src_max) * pc.inv_src_size);
    float wsum = 1.0;
    for (int i = 1; i <= 64; ++i) {
        if (i > pc.radius) break;
        float fi = float(i);
        float w = exp(-(fi * fi) / s2);
        vec2 off = pc.dir * fi;
        acc += texture(u_src_tex, clamp(center + off, pc.src_min, pc.src_max) * pc.inv_src_size) * w;
        acc += texture(u_src_tex, clamp(center - off, pc.src_min, pc.src_max) * pc.inv_src_size) * w;
        wsum += 2.0 * w;
    }
    out_color = acc / wsum;
}

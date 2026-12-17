#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_blur_vert.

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

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    );
    vec2 dst_px = corners[gl_VertexIndex] * pc.dst_size;
    vec2 ndc = (dst_px / pc.target_tex_size) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}

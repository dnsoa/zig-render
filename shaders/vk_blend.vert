#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_blend_vert.

layout(location = 0) out vec2 v_local_px;

layout(push_constant) uniform BlendPush {
    vec4 dst_rect;
    vec2 inv_parent_size;
    vec2 inv_src_size;
    vec2 inv_dst_size;
    int mode;
    int linear_mode;
} pc;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    );
    vec2 local_px = corners[gl_VertexIndex] * pc.dst_rect.zw;
    vec2 parent_px = pc.dst_rect.xy + local_px;
    vec2 ndc = (parent_px * pc.inv_parent_size) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_local_px = local_px;
}

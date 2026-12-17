#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_2d_vert.
// Compile: glslangValidator -V --target-env vulkan1.1 -o vk_2d.vert.spv vk_2d.vert

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_color;
layout(location = 3) in uint a_prim_idx;

layout(push_constant) uniform DrawPush {
    vec2 target_origin;
    vec2 target_size;
    vec2 tex_uv_scale;
    vec2 _pad0;
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) flat out uint v_prim_idx;

void main() {
    vec2 local_px = a_pos - pc.target_origin;
    vec2 ndc = (local_px / pc.target_size) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = a_uv;
    v_color = a_color;
    v_prim_idx = a_prim_idx;
}

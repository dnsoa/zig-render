#version 450
// Canonical GLSL 450 source for NativeVulkan2D::kSpv_vid_vert.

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

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_px;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    );
    vec2 c = corners[gl_VertexIndex];
    vec2 px = pc.dst_rect.xy + c * pc.dst_rect.zw;
    vec2 ndc = (px / pc.viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);

    vec2 uv = c;
    if (pc.mirror_x != 0) uv.x = 1.0 - uv.x;
    if (pc.rotation == 1) {
        uv = vec2(uv.y, 1.0 - uv.x);
    } else if (pc.rotation == 2) {
        uv = vec2(1.0 - uv.x, 1.0 - uv.y);
    } else if (pc.rotation == 3) {
        uv = vec2(1.0 - uv.y, uv.x);
    }
    v_uv = uv;
    v_px = px;
}

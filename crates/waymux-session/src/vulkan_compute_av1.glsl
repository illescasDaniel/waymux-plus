#version 450
// BGRA -> 2-plane YUV 4:2:0 for the AV1 recorder (`av1_vk_record.rs`), BT.709 limited range.
//
// Built twice (see the header of `av1_vk_record.rs`):
//   glslc -O                vulkan_compute_av1.glsl -o vulkan_compute_av1_8.spv    (NV12: r8 / rg8)
//   glslc -O -DTEN_BIT=1    vulkan_compute_av1.glsl -o vulkan_compute_av1_10.spv   (P010: r16 / rg16, value << 6)
//
// Float math (no 8-bit integer rounding in between), so the 10-bit output keeps the extra precision
// that avoids banding in gradients. Chroma = BT.709 of the 2x2 average (left/top-left siting is the
// encoder's default; the error is invisible on desktop content).
//
// Bindings:
//   binding 0: sampler2D u_src (BGRA8, texelFetch only)
//   binding 1: image2D u_y   (full res)
//   binding 2: image2D u_uv  (half res, interleaved Cb Cr)
// One invocation per 2x2 block, 16x16 workgroups: dispatch (w/2/16, h/2/16, 1).

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_src;
#ifdef TEN_BIT
layout(set = 0, binding = 1, r16)  uniform writeonly image2D u_y;
layout(set = 0, binding = 2, rg16) uniform writeonly image2D u_uv;
const float MAXV = 1023.0;
const float SCALE = 64.0 / 65535.0;   // P010: 10 significant bits in the high bits of 16
#else
layout(set = 0, binding = 1, r8)   uniform writeonly image2D u_y;
layout(set = 0, binding = 2, rg8)  uniform writeonly image2D u_uv;
const float MAXV = 255.0;
const float SCALE = 1.0 / 255.0;
#endif

const float Y_OFF = (MAXV + 1.0) / 16.0;          // 16 / 64
const float Y_RNG = (MAXV + 1.0) * 219.0 / 256.0; // 219 / 876
const float C_OFF = (MAXV + 1.0) / 2.0;           // 128 / 512
const float C_RNG = (MAXV + 1.0) * 224.0 / 256.0; // 224 / 896

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float q(float v) { return clamp(floor(v + 0.5), 0.0, MAXV) * SCALE; }

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy) * 2;
    ivec2 size = imageSize(u_y);
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    vec3 p00 = texelFetch(u_src, px + ivec2(0, 0), 0).rgb;
    vec3 p10 = texelFetch(u_src, px + ivec2(1, 0), 0).rgb;
    vec3 p01 = texelFetch(u_src, px + ivec2(0, 1), 0).rgb;
    vec3 p11 = texelFetch(u_src, px + ivec2(1, 1), 0).rgb;

    imageStore(u_y, px + ivec2(0, 0), vec4(q(Y_OFF + Y_RNG * luma(p00)), 0, 0, 1));
    imageStore(u_y, px + ivec2(1, 0), vec4(q(Y_OFF + Y_RNG * luma(p10)), 0, 0, 1));
    imageStore(u_y, px + ivec2(0, 1), vec4(q(Y_OFF + Y_RNG * luma(p01)), 0, 0, 1));
    imageStore(u_y, px + ivec2(1, 1), vec4(q(Y_OFF + Y_RNG * luma(p11)), 0, 0, 1));

    vec3 a = (p00 + p10 + p01 + p11) * 0.25;
    float y = luma(a);
    float cb = (a.b - y) / 1.8556;
    float cr = (a.r - y) / 1.5748;
    imageStore(u_uv, px / 2, vec4(q(C_OFF + C_RNG * cb), q(C_OFF + C_RNG * cr), 0, 1));
}

#version 450
// BGRA -> NV12 BT.709 limited range with an integer box-filter DOWNSCALE, GPU-side.
//
// Same conversion math as vulkan_compute.glsl, but the source (u_src) may be
// k times larger than the output planes in each axis (k = textureSize / imageSize,
// an integer >= 1). Each output pixel is the average of its k x k source block,
// which is the right filter for integer downscales (3840x2160 -> 1280x720 is k=3,
// -> 1920x1080 is k=2). Used by the live viewer so a 4K desktop streams at 720p/1080p
// without touching the full-resolution recording path.
//
// Rebuild: glslc -fshader-stage=compute --target-env=vulkan1.3 -O vulkan_compute_scaled.glsl -o vulkan_compute_scaled.spv

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_src;
layout(set = 0, binding = 1, r8)   uniform writeonly image2D u_y;
layout(set = 0, binding = 2, rg8)  uniform writeonly image2D u_uv;

float clamp_byte(int v) {
    return float(clamp(v, 0, 255)) / 255.0;
}

float to_y(vec3 rgb) {
    int r = int(rgb.r * 255.0 + 0.5);
    int g = int(rgb.g * 255.0 + 0.5);
    int b = int(rgb.b * 255.0 + 0.5);
    int y = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16;
    return clamp_byte(y);
}

vec2 to_uv(vec3 rgb) {
    int r = int(rgb.r * 255.0 + 0.5);
    int g = int(rgb.g * 255.0 + 0.5);
    int b = int(rgb.b * 255.0 + 0.5);
    int cb = ((-26 * r -  87 * g + 112 * b + 128) >> 8) + 128;
    int cr = ((112 * r - 102 * g -  10 * b + 128) >> 8) + 128;
    return vec2(clamp_byte(cb), clamp_byte(cr));
}

// Average of the k x k source block behind output pixel `o`.
vec3 box(ivec2 o, int k) {
    vec3 acc = vec3(0.0);
    ivec2 base = o * k;
    for (int dy = 0; dy < k; dy++) {
        for (int dx = 0; dx < k; dx++) {
            acc += texelFetch(u_src, base + ivec2(dx, dy), 0).rgb;
        }
    }
    return acc / float(k * k);
}

void main() {
    ivec2 block = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_y);
    ivec2 px = block * 2;
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    int k = max(1, textureSize(u_src, 0).x / size.x);

    vec3 p00 = box(px + ivec2(0, 0), k);
    vec3 p10 = box(px + ivec2(1, 0), k);
    vec3 p01 = box(px + ivec2(0, 1), k);
    vec3 p11 = box(px + ivec2(1, 1), k);

    imageStore(u_y, px + ivec2(0, 0), vec4(to_y(p00), 0, 0, 1));
    imageStore(u_y, px + ivec2(1, 0), vec4(to_y(p10), 0, 0, 1));
    imageStore(u_y, px + ivec2(0, 1), vec4(to_y(p01), 0, 0, 1));
    imageStore(u_y, px + ivec2(1, 1), vec4(to_y(p11), 0, 0, 1));

    vec3 avg = (p00 + p10 + p01 + p11) * 0.25;
    vec2 uv = to_uv(avg);
    imageStore(u_uv, block, vec4(uv.x, uv.y, 0, 1));
}

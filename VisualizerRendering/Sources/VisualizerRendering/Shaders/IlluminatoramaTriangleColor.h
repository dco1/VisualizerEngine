// The painted colour of a ray-traced triangle (Daydream DH-2046).
//
// The rasteriser multiplies a surface's albedo by its vertex colour. A ray hit read only the
// instance's albedo, so anything whose colour is painted into its vertices bounced and reflected
// light as if unpainted: a potted plant (white instance, green paint) was a pure white mirror of
// light to every neighbouring surface, a street painted down to 0.48 returned twice its light.
//
// Each triangle's mean vertex colour rides in the `w` of its object normal, which nothing read:
// 0 = unpainted (white, exactly as before), else 1 + r + g·256 + b·65536, each channel
// 255·sqrt(c / 8). Written by `IlluminatoramaMesh.packTriangleColor` — keep the two in step.
#pragma once

#include <metal_stdlib>
using namespace metal;

static inline float3 triangleColorFromNormalW(float w) {
    if (w < 0.5f) return float3(1.0f);
    uint q = uint(w) - 1u;
    float3 c = float3(float(q & 255u), float((q >> 8u) & 255u), float((q >> 16u) & 255u)) * (1.0f / 255.0f);
    return 8.0f * c * c;
}

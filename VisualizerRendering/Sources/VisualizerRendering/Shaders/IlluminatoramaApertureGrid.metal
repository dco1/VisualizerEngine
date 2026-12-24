// ── ILLUMINATORAMA — WINDOW PROXIMITY, BAKED (Daydream DH-1992) ────────────────────────────────
//
// The interior bands' daylight grade (IlluminatoramaLighting.metal, S3.5 Stage D) sums A / (d² + A) over
// every glazed opening at every pixel. The sum depends on position alone and is smooth over a window's own
// size, so a live canvas bakes it into a small volume when an opening changes and reads it with one tap.

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaApertureGrid.h"
using namespace metal;

kernel void illumi_aperture_grid_bake(constant ApertureGridParams& G            [[buffer(0)]],
                                      const device InteriorAperture* apertures  [[buffer(1)]],
                                      texture3d<half, access::write> out        [[texture(0)]],
                                      uint3 id                                  [[thread_position_in_grid]]) {
    float3 dims = float3(out.get_width(), out.get_height(), out.get_depth());
    if (any(float3(id) >= dims)) return;
    float3 cell = 1.0f / (G.invSize.xyz * dims);
    float3 p = G.origin.xyz + (float3(id) + 0.5f) * cell;
    float omega = 0.0f;
    for (uint i = 0; i < G.count; ++i) {
        const device InteriorAperture& ap = apertures[i];
        float3 toP = p - ap.center;
        // The pixel loop drops an opening from points behind its plane. Here the cut sits one cell further
        // out, so a point on the inner face of the window's own wall is never filtered with a dropped cell.
        if (dot(ap.inward, toP) < -0.05f - dot(abs(ap.inward), cell)) continue;
        float d2 = max(dot(toP, toP), 1e-3f), area = ap.width * ap.height;
        omega += area / (d2 + area);
    }
    out.write(half4(half(omega)), id);
}

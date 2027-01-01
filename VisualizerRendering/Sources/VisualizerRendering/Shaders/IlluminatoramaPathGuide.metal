#include <metal_stdlib>
#include "IlluminatoramaPathGuide.h"
using namespace metal;

/// Daydream DH-1884 — the fill frames' notes → what the later frames draw from. The best density for a cell follows the
/// ROOT of its mean SQUARED light (a cell lit by one small bright patch deserves more rays than its mean says).
kernel void illumi_path_guide_build(
    const device float*        raw   [[buffer(0)]],
    device float*              table [[buffer(1)]],
    constant PathGuideParams&  p     [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.sets) return;
    // A tile's own notes are a few dozen samples a cell: with its neighbours' (same facing) the aim follows the light, not
    // the luck of the draw, and two tiles side by side aim alike.
    int2 tile = int2(int(i / 6u) % int(p.tilesX), int(i / 6u) / int(p.tilesX));
    int rows = int(p.sets / 6u / p.tilesX);
    float a[64];
    for (uint k = 0u; k < 64u; ++k) a[k] = 0.0;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        int2 t = tile + int2(dx, dy);
        if (any(t < 0) || t.x >= int(p.tilesX) || t.y >= rows) continue;
        const device float* n = raw + (uint(t.y * int(p.tilesX) + t.x) * 6u + i % 6u) * kGuideRaw;
        float w = (dx == 0 ? 2.0 : 1.0) * (dy == 0 ? 2.0 : 1.0);
        for (uint k = 0u; k < 64u; ++k) a[k] += w * n[k];
    }
    device float* g = table + i * kGuideSet;
    float w[64], sum = 0.0;
    for (uint k = 0u; k < 64u; ++k) { w[k] = sqrt(max(a[k], 0.0)); sum += w[k]; }
    for (uint r = 0u; r < kGuideN; ++r) {
        float m = 0.0;
        for (uint c = 0u; c < kGuideN; ++c) {
            uint k = r * kGuideN + c;
            float pr = sum > 1e-9 ? p.defensive / 64.0 + (1.0 - p.defensive) * w[k] / sum : 1.0 / 64.0;
            g[kGuideN + k] = pr * 64.0; m += pr;
        }
        g[r] = m;
    }
}

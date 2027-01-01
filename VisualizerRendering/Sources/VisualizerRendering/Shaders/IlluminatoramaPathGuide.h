#pragma once
// Daydream DH-1884 — AIMED BOUNCES. A still's first bounce is drawn by cosine: as many rays at a dim ceiling as at the
// sunlit floor the wall gets its light from. The radiance cache's fill frames already walk full paths, so they also note,
// per screen tile, where their light came from; the later frames draw their first bounce from that.
//
// The note lives on the UNIT SQUARE the cosine sampler maps to the hemisphere, 8x8 cells, one set per tile and per
// dominant axis of the surface normal. Under cosine sampling every cell is equally likely, so "cell probability" is at
// once light x cosine, and aiming is a warp of the sample point: a stratified point set stays stratified, no direction can
// fall below the surface, and the density is the cosine's times one number (`ratio`). Every cell keeps a share of the plain
// cosine (`defensive`), so a wrong or empty note costs noise, never light.
#include <metal_stdlib>
#include "IlluminatoramaSampling.h"
using namespace metal;

constant uint kGuideTile = 32u;     // pixels
constant uint kGuideN    = 8u;      // cells a side
constant uint kGuideRaw  = 64u;     // floats per set: the sum of squared light per cell
constant uint kGuideSet  = 72u;     // floats per set: 8 row masses, then 64 ratios (64 x the cell's probability)

struct PathGuideParams { uint mode; uint tilesX; float defensive; uint sets; };   // mode 0 off, 1 note, 2 aim

static inline uint pathGuideSet(uint2 gid, float3 N, uint tilesX) {
    float3 a = abs(N);
    uint face = a.x >= a.y && a.x >= a.z ? (N.x < 0.0 ? 1u : 0u) : a.y >= a.z ? (N.y < 0.0 ? 3u : 2u) : (N.z < 0.0 ? 5u : 4u);
    uint2 t = gid / kGuideTile;
    return (t.y * tilesX + t.x) * 6u + face;
}

static inline uint pathGuideCell(float2 q) {
    uint2 c = min(uint2(saturate(q) * float(kGuideN)), uint2(kGuideN - 1u));
    return c.x * kGuideN + c.y;      // rows along x
}

/// `illumiConcentricDisk`, backwards.
static inline float2 illumiConcentricDiskInverse(float2 d) {
    float r = length(d);
    if (r < 1e-7) return float2(0.5);
    const float q = M_PI_F * 0.25;
    float phi = atan2(d.y, d.x);
    if (phi < -q) phi += 2.0 * M_PI_F;
    float2 o;
    if (phi < q)            { o.x = r;  o.y = phi * o.x / q; }
    else if (phi < 3.0 * q) { o.y = r;  o.x = (2.0 * q - phi) * o.y / q; }
    else if (phi < 5.0 * q) { o.x = -r; o.y = (phi - 4.0 * q) * o.x / q; }
    else                    { o.y = -r; o.x = (6.0 * q - phi) * o.y / q; }
    return o * 0.5 + 0.5;
}

/// The point of the unit square `illumiCosineHemisphereAxisSafe` maps to direction `d` about `n`.
static inline float2 pathGuidePoint(float3 n, float3 d) {
    float3 t, b; illumiONBAxisSafe(n, t, b);
    return illumiConcentricDiskInverse(float2(dot(d, t), dot(d, b)));
}

/// Warp `q` by the set's cells; `ratio` is the density over the cosine's.
static inline float2 pathGuideWarp(const device float* g, float2 q, thread float& ratio) {
    const float last = 0.99999994;
    float x = q.x, acc = 0.0; uint row = kGuideN - 1u; float m = 0.0;
    for (uint i = 0u; i < kGuideN; ++i) { m = g[i]; if (x < acc + m || i + 1u == kGuideN) { row = i; break; } acc += m; }
    float fx = clamp((x - acc) / max(m, 1e-9), 0.0, last);
    const device float* r = g + kGuideN + row * kGuideN;
    float y = q.y * m * 64.0; acc = 0.0; uint col = kGuideN - 1u; float c = 1.0;
    for (uint i = 0u; i < kGuideN; ++i) { c = r[i]; if (y < acc + c || i + 1u == kGuideN) { col = i; break; } acc += c; }
    float fy = clamp((y - acc) / max(c, 1e-9), 0.0, last);
    ratio = c;
    return float2((float(row) + fx) / float(kGuideN), (float(col) + fy) / float(kGuideN));
}

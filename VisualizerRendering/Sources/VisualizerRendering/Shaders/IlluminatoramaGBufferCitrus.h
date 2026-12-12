// ── ILLUMINATORAMA — CITRUS PEEL (vertex-alpha skin) ─────────────────────────────────────────
//
// The surface of an orange or a lemon (Daydream DH-1825): the oil glands that pit the rind, a
// gentle unevenness between them, a waxy sheen that is duller inside each pit, and a little
// colour mottle. Selected by vertex-colour alpha 0.985 (band 0.982–0.988; no other writer uses
// it — it sits between the SSS band, ≤ 0.98, and the hair-fibre band, > 0.99). The G-buffer class
// tag stays "opaque".
//
// The pattern is laid out on the surface NORMAL, not on position: a fruit is round enough that its
// normal is a seamless coordinate on it, it needs no uv or tangent (a tree's carry wind data), and
// the pits ride along with the fruit as the crown sways. Spacing is therefore a fraction of the
// fruit's radius — about 2 mm on an orange.
//
// The pits are millimetres across, so they fade out with distance before they can sparkle; only
// the broad mottle and the sheen remain on a tree seen from the garden.
#pragma once

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaGBufferDeform.h"
using namespace metal;

static inline float3 citrusHash3(float3 p) {
    uint3 q = uint3(int3(p)) * uint3(1597334673u, 3812015801u, 2798796415u);
    uint  n = q.x ^ q.y ^ q.z;
    uint3 h = uint3(n * 1597334673u, n * 3812015801u, n * 2798796415u);
    return float3(h) * (1.0f / 4294967295.0f);
}

/// 1 at the middle of an oil gland, 0 between them (jittered cells, nearest of the 8 around `p`).
static inline float citrusPit(float3 p) {
    float3 base = floor(p - 0.5f);
    float  d2 = 8.0f;
    for (int k = 0; k < 8; k++) {
        float3 cell = base + float3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        float3 at = cell + 0.2f + 0.6f * citrusHash3(cell + 64.0f);
        float3 r = at - p;
        d2 = min(d2, dot(r, r));
    }
    return 1.0f - smoothstep(0.10f, 0.52f, sqrt(d2));
}

static inline float citrusNoise(float3 p) {
    float3 i = floor(p), f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    i += 64.0f;
    float a = mix(citrusHash3(i).x,                     citrusHash3(i + float3(1, 0, 0)).x, f.x);
    float b = mix(citrusHash3(i + float3(0, 1, 0)).x,   citrusHash3(i + float3(1, 1, 0)).x, f.x);
    float c = mix(citrusHash3(i + float3(0, 0, 1)).x,   citrusHash3(i + float3(1, 0, 1)).x, f.x);
    float d = mix(citrusHash3(i + float3(0, 1, 1)).x,   citrusHash3(i + float3(1, 1, 1)).x, f.x);
    return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}

/// Height of the rind at surface direction `d`: pits sunk into a slightly uneven skin.
static inline float citrusHeight(float3 d) {
    return -0.60f * citrusPit(d * 19.0f)
           -0.12f * citrusPit(d * 41.0f + 7.3f)
           +0.55f * citrusNoise(d * 7.0f);
}

static inline __attribute__((always_inline)) void illumiSurfaceCitrus(VSOut in, float3 cameraWorldPos,
                                                                      thread float3& n, thread float3& albedo,
                                                                      thread float& roughness) {
    if (kGBufferPlain || in.vertexColor.a <= 0.982f || in.vertexColor.a >= 0.988f) return;
    float3 d = normalize(in.worldNormal);
    // Pits resolve to a couple of pixels at about 1.5 m; gone by 2.4 m.
    float near = 1.0f - smoothstep(0.9f, 2.4f, distance(cameraWorldPos, in.worldPos));

    // Broad mottle: shows at any distance without aliasing.
    float mottle = citrusNoise(d * 3.1f + 11.0f) * 0.65f + citrusNoise(d * 8.0f) * 0.35f;
    albedo *= 0.91f + 0.18f * mottle;
    float pit = 0.0f;
    if (near > 0.0f) {
        float3 ref = abs(d.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 t = normalize(cross(ref, d));
        float3 b = cross(d, t);
        const float e = 0.006f;
        float h0 = citrusHeight(d);
        float ht = citrusHeight(normalize(d + t * e));
        float hb = citrusHeight(normalize(d + b * e));
        float2 slope = float2(ht - h0, hb - h0) / e;
        n = normalize(n - (t * slope.x + b * slope.y) * (0.016f * near));
        pit = citrusPit(d * 19.0f) * near;
        albedo *= 1.0f - 0.13f * pit;
    }
    // A waxed rind: soft sheen on the skin, matte down in the glands.
    roughness = mix(0.58f, 0.46f, near) + 0.22f * pit;
}

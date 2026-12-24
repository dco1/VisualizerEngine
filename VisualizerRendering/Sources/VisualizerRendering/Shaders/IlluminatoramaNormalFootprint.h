// ── ILLUMINATORAMA — A SURFACE THAT TURNS WITHIN A PIXEL (Daydream DH-1984) ─────────────────────
//
// A softened edge a few millimetres wide is thinner than a pixel across a room, and its normal sweeps from one
// face to the other — or right round to edge-on, at a silhouette — inside it. One sample shades the whole pixel
// as whatever sliver it hit: every few rows that is the sliver turned edge-on, where any surface reflects like a
// mirror, and a black chair post wears a dashed bright line. An accumulating lane averages the hits; a lane with
// no history has to shade the pixel for the average of the turn instead, which is what this does.
#ifndef ILLUMINATORAMA_NORMAL_FOOTPRINT_H
#define ILLUMINATORAMA_NORMAL_FOOTPRINT_H

#include <metal_stdlib>

/// Is a neighbour the same surface? `1 − depth` goes as 1 / distance, so its ratio is one of distances (2 %: 6 cm at 3 m).
static inline bool footprintSameSurface(float d, float dn) {
    return metal::abs((1.0f - dn) - (1.0f - d)) < 0.02f * (1.0f - d);
}

/// Along one axis: how far the surface turns at this pixel (1 − cos). A flat face beside a hard corner has its own
/// normal on one side and does not turn; a pixel between two directions turns on both, or on the one side that is
/// still the same surface.
static inline float footprintAxisTurn(float ta, bool aSame, float tb, bool bSame) {
    return aSame ? (bSame ? metal::min(ta, tb) : ta) : (bSame ? tb : 0.0f);
}

/// The N·V a pixel's REFLECTION OF ITS SURROUNDINGS is weighed with. Its own, unless it is seen nearly edge-on
/// (< 0.35, so nearly every pixel costs one compare) and the surface turns there by more than ~10°: then the N·V
/// whose Fresnel rise, (1 − c)⁵, is the MEAN of the rise over the pixels it turns through. The sun, the lamps and
/// the diffuse light keep the sample's own normal: averaging those wrote specks down every sunlit window jamb.
static inline float footprintReflectionNdotV(metal::texture2d<half, metal::access::read> gNormalRgh,
                                             metal::depth2d<float, metal::access::read> gDepth,
                                             uint2 gid, uint w, uint h, float depth, float3 N, float3 V)
{
    float c0 = metal::saturate(metal::dot(N, V));
    if (c0 >= 0.35f) return c0;
    const uint2 at[4] = { uint2(gid.x > 0u ? gid.x - 1u : 0u, gid.y), uint2(metal::min(gid.x + 1u, w - 1u), gid.y),
                          uint2(gid.x, gid.y > 0u ? gid.y - 1u : 0u), uint2(gid.x, metal::min(gid.y + 1u, h - 1u)) };
    float4 turn, rise; bool4 same;
    for (uint i = 0u; i < 4u; ++i) {
        float3 n = octDecode(float2(gNormalRgh.read(at[i]).rg));
        same[i] = footprintSameSurface(depth, gDepth.read(at[i]));
        turn[i] = 1.0f - metal::dot(N, n);
        float g = 1.0f - metal::saturate(metal::dot(n, V)), g2 = g * g;
        rise[i] = g2 * g2 * g;
    }
    float tx = footprintAxisTurn(turn.x, same.x, turn.y, same.y), ty = footprintAxisTurn(turn.z, same.z, turn.w, same.w);
    float k = metal::smoothstep(0.015f, 0.08f, metal::max(tx, ty)) * metal::smoothstep(0.35f, 0.25f, c0);
    if (k <= 0.0f) return c0;
    float2 s = tx >= ty ? float2(same.xy) : float2(same.zw), r = tx >= ty ? rise.xy : rise.zw;
    float g = 1.0f - c0, g2 = g * g;
    // The edge-on sliver is narrower than the pixel that happened to hit it (the pixels it was missed in show nothing
    // of it), so its own sample counts for a quarter of a neighbour's: weighed equally the dashes were only halved.
    const float own = 0.25f;
    float mean = (own * g2 * g2 * g + metal::dot(s, r)) / (own + s.x + s.y);
    return metal::max(c0, metal::mix(c0, 1.0f - metal::pow(mean, 0.2f), k));
}

#endif

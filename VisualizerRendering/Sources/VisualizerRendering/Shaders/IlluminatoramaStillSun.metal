// IlluminatoramaStillSun.metal — a still's soft sun shadow, its samples shared between neighbours (Daydream DH-2169).
//
// The lighting kernel's traced sun (`rtSunSoftVisibility`) asks every pixel alone: 256 rays over a still. Where the sun comes
// through small gaps (leaves, a chair's slats) few of them get through, and the faint patch is sand.
//
// A shadow cast from d metres away is blurred by the sun's disc over 2·d·θ (θ its half-angle): nothing finer is in it. So
// neighbours closer than a fraction of that, measured across the sun's direction, hold the same value and can share their rays.
// Near the thing that casts it d is small and nothing is shared: a contact shadow stays as sharp as it was traced.
#include <metal_stdlib>
#include <metal_raytracing>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaSampling.h"
#include "IlluminatoramaSecondary.h"
using namespace metal;
using namespace raytracing;

/// Mirror of Swift `StillSunUniforms` (16 bytes).
struct StillSunUniforms { uint first; float share; uint width; uint height; };   // share: sigma as a part of d·θ

static inline float3 stillSunWorldPos(float2 ndc, float depth, float4x4 invVP) {
    const float4 p = invVP * float4(ndc, depth, 1.0);
    return p.xyz / p.w;
}

constant float kStillSunFar = 6e4;   // no occluder met (it must fit a half)

/// This frame's visibility and the nearest occluder any of the still's rays met so far.
kernel void illumi_still_sun_trace(
    depth2d<float, access::read>         gDepth   [[texture(0)]],
    texture2d<half, access::read>        gNormal  [[texture(1)]],
    texture2d<float, access::write>      outVis   [[texture(2)]],   // r: visibility, −1 = not asked (sky, turned from the sun)
    texture2d<float, access::read_write> nearest  [[texture(3)]],
    constant FrameUniforms&              frame    [[buffer(0)]],
    constant StillSunUniforms&           u        [[buffer(1)]],
    instance_acceleration_structure      accel    [[buffer(2)]],
    uint2                                gid      [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const float depth = gDepth.read(gid);
    const half4 n4 = gNormal.read(gid);
    const float3 N = octDecode(float2(n4.rg)), Ld = normalize(frame.directionalLightDir);
    if (u.first != 0u) nearest.write(float4(kStillSunFar), gid);
    if (depth >= 1.0 || (dot(N, Ld) <= 0.0 && n4.a >= 1.0h)) { outVis.write(float4(-1.0), gid); return; }
    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0; ndc.y = -ndc.y;
    const float3 P = illumiSnapToVisibleSurface(accel, stillSunWorldPos(ndc, depth, frame.invViewProjection), frame.cameraWorldPos, ndc, depth,
                                                frame.invViewProjection, frame.rtSurfaceSnap.x, N, frame.rtSurfaceSnap.y, frame.rtSurfaceSnap.z);
    // From here on `rtSunSoftVisibility`, ray for ray.
    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);
    const uint rays = clamp(frame.rtSunShadowRayCount, 1u, 32u), seed = illumiPixelSeed(gid, 0x53554Eu);
    uint hits = 0u;
    float d = u.first != 0u ? kStillSunFar : nearest.read(gid).r;
    for (uint s = 0u; s < rays; ++s) {
        const float2 q = illumiSobolOwen2DShuffled(frame.rtSunShadowSeed * rays + s, seed);
        ray r;
        r.origin = P + (dot(N, Ld) >= 0.0 ? N : -N) * 2e-3;
        r.direction = coneSample(Ld, frame.rtSunShadowAngle, q.x, q.y);
        r.min_distance = 2e-3; r.max_distance = 1e4;
        const auto hit = isect.intersect(r, accel, 0x01u | 0x04u);
        if (hit.type != intersection_type::none) { hits++; d = min(d, min(hit.distance, kStillSunFar * 0.5)); }
    }
    nearest.write(float4(d), gid);
    outVis.write(float4(1.0 - float(hits) / float(rays)), gid);
}

constant int kStillSunReach = 5;

kernel void illumi_still_sun_share(
    depth2d<float, access::read>    gDepth   [[texture(0)]],
    texture2d<float, access::read>  vis      [[texture(1)]],
    texture2d<float, access::read>  nearest  [[texture(2)]],
    texture2d<float, access::write> outVis   [[texture(3)]],
    constant FrameUniforms&         frame    [[buffer(0)]],
    constant StillSunUniforms&      u        [[buffer(1)]],
    uint2                           gid      [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    const float v = vis.read(gid).r;
    if (v < 0.0) { outVis.write(float4(0.0), gid); return; }
    const int2 dim = int2(u.width, u.height);
    float d = nearest.read(gid).r, lo = v, hi = v;
    for (int j = -kStillSunReach; j <= kStillSunReach; ++j) for (int i = -kStillSunReach; i <= kStillSunReach; ++i) {
        const int2 q = int2(gid) + int2(i, j);
        if (any(q < 0) || any(q >= dim)) continue;
        const float vq = vis.read(uint2(q)).r;
        if (vq < 0.0) continue;
        d = min(d, nearest.read(uint2(q)).r); lo = min(lo, vq); hi = max(hi, vq);
    }
    const float half_ = u.share * frame.rtSunShadowAngle;
    if (hi - lo <= 0.0 || d >= kStillSunFar) { outVis.write(float4(v), gid); return; }
    const float2 inv = 1.0 / float2(u.width, u.height);
    auto world = [&](int2 q, float z) { float2 n = (float2(q) + 0.5) * inv * 2.0 - 1.0; n.y = -n.y; return stillSunWorldPos(n, z, frame.invViewProjection); };
    const float3 P = world(int2(gid), gDepth.read(gid)), Ld = normalize(frame.directionalLightDir);
    // Far from what casts it the blur is wider than the window: step over pixels (their noise is independent).
    const float px = max(length(world(int2(gid) + int2(gid.x + 1 < u.width ? 1 : -1, 0), gDepth.read(gid)) - P), 1e-6);
    const int step = clamp(int(2.0 * d * half_ / px / float(kStillSunReach) + 0.5), 1, 3);
    float sum = v, weight = 1.0;
    for (int j = -kStillSunReach; j <= kStillSunReach; ++j) for (int i = -kStillSunReach; i <= kStillSunReach; ++i) {
        const int2 q = int2(gid) + int2(i, j) * step;
        if ((i == 0 && j == 0) || any(q < 0) || any(q >= dim)) continue;
        const float vq = vis.read(uint2(q)).r;
        if (vq < 0.0) continue;
        const float sigma = half_ * min(d, nearest.read(uint2(q)).r);
        const float3 D = world(q, gDepth.read(uint2(q))) - P;
        const float along = dot(D, Ld), across2 = max(dot(D, D) - along * along, 0.0);
        const float w = exp(-0.5 * across2 / max(sigma * sigma, 1e-12));
        sum += vq * w; weight += w;
    }
    outVis.write(float4(sum / weight), gid);
}

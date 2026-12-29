// IlluminatoramaSunProbe.metal — how much of a rectangle the sun reaches (Daydream DH-1915).
//
// One thread per sample of an n × n lattice over each rectangle: a hard ray toward the sun against the scene's TLAS,
// with the sun-shadow mask (opaque + invisible occluders; clear glass passes), × the cloud deck's transmittance. The
// host averages a rectangle's samples. Used for the glow a closed translucent curtain passes on: the window it hangs in
// may be shaded by an eave, a neighbour or a tree, and the glow's sun share follows what actually reaches the glass.
//
// Each sample also looks OUT, one cosine-weighted ray over the hemisphere the rectangle faces (Daydream DH-2112): does it reach
// the sky, or the ground, or something that stands there — and what of the sun and the sky does that thing get itself?
#include <metal_stdlib>
#include <metal_raytracing>
#include "IlluminatoramaCloudShadow.h"
#include "IlluminatoramaSecondary.h"
using namespace metal;
using namespace raytracing;

/// Mirror of Swift `IlluminatoramaSunProbeRect` (48 bytes).
struct SunProbeRect { float4 center; float4 ex; float4 ey; };
/// Mirror of Swift `IlluminatoramaSunProbeUniforms` (32 bytes).
struct SunProbeUniforms { float4 sunDir; uint4 counts; };   // sunDir.xyz toward the sun, w = 1 ⇒ it is up; counts.x rects, .y n

kernel void illumi_sun_probe(
    instance_acceleration_structure accel       [[buffer(0)]],
    constant SunProbeUniforms&      u           [[buffer(1)]],
    const device SunProbeRect*      rects       [[buffer(2)]],
    const device float*             cloudShadow [[buffer(3)]],
    device float*                   out         [[buffer(4)]],
    device float4*                  outlook     [[buffer(5)]],   // x sky met, y ground met, z the sun on what stands there (cosine), w 1 ⇒ it sees sky
    const device RTInstanceData*    insts       [[buffer(6)]],
    const device float4*            objNormal   [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint n = max(u.counts.y, 1u), nn = n * n;
    if (tid >= u.counts.x * nn) return;
    SunProbeRect r = rects[tid / nn];
    uint k = tid % nn;
    float2 q = (float2(float(k % n), float(k / n)) + 0.5) / float(n) * 2.0 - 1.0;
    float3 P = r.center.xyz + r.ex.xyz * q.x + r.ey.xyz * q.y;
    bool sunUp = u.sunDir.w > 0.5;
    float3 Ld = normalize(u.sunDir.xyz);
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);
    ray ry;
    ry.origin = P; ry.direction = Ld; ry.min_distance = 1e-3; ry.max_distance = 1e4;
    bool blocked = !sunUp || isect.intersect(ry, accel, 0x01u | 0x04u).type != intersection_type::none;
    out[tid] = blocked ? 0.0 : illumiCloudSunTransmittance(cloudShadow, P, Ld);

    // Out over the hemisphere: an even walk of the directions, the same for every rectangle.
    float4 look = float4(0.0);
    float3 facing = cross(r.ey.xyz, r.ex.xyz);                        // away from the room: `ex × ey` points into it
    float2 xi = fract(0.5 + (float(k) + 0.5) * float2(0.7548776662, 0.5698402910));
    float3 d = cosineSample(normalize(facing), xi.x, xi.y);
    ry.direction = d;
    isect.accept_any_intersection(false);
    auto res = isect.intersect(ry, accel, 0x01u | 0x04u);
    if (res.type == intersection_type::none) { outlook[tid] = d.y >= 0.0 ? float4(1, 0, 0, 0) : float4(0, 1, 0, 0); return; }
    if (res.type == intersection_type::triangle) {
        float3 N = hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal);
        if (dot(N, d) > 0.0) N = -N;
        if (N.y > 0.7) { outlook[tid] = float4(0, 1, 0, 0); return; }  // the ground, a deck: what the host calls the ground's light
        isect.accept_any_intersection(true);
        ry.origin = P + d * res.distance + N * 2e-3;
        ry.direction = Ld;
        if (sunUp && dot(N, Ld) > 0.0 && isect.intersect(ry, accel, 0x01u | 0x04u).type == intersection_type::none)
            look.z = dot(N, Ld) * illumiCloudSunTransmittance(cloudShadow, ry.origin, Ld);
        ry.direction = cosineSample(N, xi.y, xi.x);
        if (ry.direction.y > 0.0 && isect.intersect(ry, accel, 0x01u | 0x04u).type == intersection_type::none) look.w = 1.0;
    }
    outlook[tid] = look;
}

// IlluminatoramaSunProbe.metal — how much of a rectangle the sun reaches (Daydream DH-1915).
//
// One thread per sample of an n × n lattice over each rectangle: a hard ray toward the sun against the scene's TLAS,
// with the sun-shadow mask (opaque + invisible occluders; clear glass passes), × the cloud deck's transmittance. The
// host averages a rectangle's samples. Used for the glow a closed translucent curtain passes on: the window it hangs in
// may be shaded by an eave, a neighbour or a tree, and the glow's sun share follows what actually reaches the glass.
#include <metal_stdlib>
#include <metal_raytracing>
#include "IlluminatoramaCloudShadow.h"
using namespace metal;
using namespace raytracing;

/// Mirror of Swift `IlluminatoramaSunProbeRect` (48 bytes).
struct SunProbeRect { float4 center; float4 ex; float4 ey; };
/// Mirror of Swift `IlluminatoramaSunProbeUniforms` (32 bytes).
struct SunProbeUniforms { float4 sunDir; uint4 counts; };   // sunDir.xyz toward the sun; counts.x rects, .y n

kernel void illumi_sun_probe(
    instance_acceleration_structure accel       [[buffer(0)]],
    constant SunProbeUniforms&      u           [[buffer(1)]],
    const device SunProbeRect*      rects       [[buffer(2)]],
    const device float*             cloudShadow [[buffer(3)]],
    device float*                   out         [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint n = max(u.counts.y, 1u), nn = n * n;
    if (tid >= u.counts.x * nn) return;
    SunProbeRect r = rects[tid / nn];
    uint k = tid % nn;
    float2 q = (float2(float(k % n), float(k / n)) + 0.5) / float(n) * 2.0 - 1.0;
    float3 P = r.center.xyz + r.ex.xyz * q.x + r.ey.xyz * q.y;
    float3 Ld = normalize(u.sunDir.xyz);
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);
    ray ry;
    ry.origin = P; ry.direction = Ld; ry.min_distance = 1e-3; ry.max_distance = 1e4;
    bool blocked = isect.intersect(ry, accel, 0x01u | 0x04u).type != intersection_type::none;
    out[tid] = blocked ? 0.0 : illumiCloudSunTransmittance(cloudShadow, P, Ld);
}

// ── ILLUMINATORAMA — OCTAHEDRAL IMPOSTOR BAKE (Daydream DH-1973) ─────────────────────────────
//
// Photographs an object-space mesh from every frame direction of the hemi-octahedral grid into ONE
// supersampled target (one instanced draw: instance = frame), then reduces it 2×2 at a time to the
// atlas's mip chain. The host (`IlluminatoramaOctahedralImpostor+Bake.swift`) reads the chain back
// to fill empty texels, keep each mip's coverage and fit each frame's card.

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaLeafCutout.h"
#include "IlluminatoramaOctaImpostor.h"
using namespace metal;

struct OctaBakeOut {
    float4 position [[position]];
    float3 normal;          // object space
    float3 color;
    float  flag;
    float  h;               // depth toward the frame's camera, units of R
    float2 cardUV;
    float3 towardCamera [[flat]];
};

vertex OctaBakeOut illumi_octa_bake_vs(uint vid [[vertex_id]], uint frame [[instance_id]],
                                       const device Vertex* verts [[buffer(0)]],
                                       constant OctaImpostorParams& P [[buffer(1)]],
                                       constant float4& colorScale [[buffer(2)]]) {
    Vertex v = verts[vid];
    uint2 ij = uint2(frame % P.grid, frame / P.grid);
    OctaFrameBasis b = octaFrameBasis(octaFrameDirection(ij, P.grid));
    float3 l = octaFrameLocal(float3(v.position), b, P);
    float n = float(P.grid);
    OctaBakeOut o;
    o.position = float4(-1.0f + (2.0f * float(ij.x) + 1.0f + l.x) / n,
                         1.0f - (2.0f * float(ij.y) + 1.0f - l.y) / n,
                         clamp(0.5f - 0.5f * l.z, 0.0f, 1.0f), 1.0f);
    o.normal = float3(v.normal);
    o.color = float4(v.color).rgb * colorScale.rgb;
    o.flag = float4(v.color).a;
    o.h = l.z;
    o.cardUV = float2(v.cardUV);
    o.towardCamera = b.d;
    return o;
}

struct OctaBakeTargets {
    float4 albedo [[color(0)]];   // rgb albedo, a = coverage (1 where drawn)
    float4 normal [[color(1)]];   // xyz object normal facing the camera, w = vertex flag
    float  depth  [[color(2)]];   // h
};

fragment OctaBakeTargets illumi_octa_bake_fs(OctaBakeOut in [[stage_in]]) {
    if (!illumiLeafCutoutKeep(in.cardUV)) discard_fragment();
    float3 n = normalize(in.normal);
    if (dot(n, in.towardCamera) < 0.0f) n = -n;   // a card is seen from both sides
    OctaBakeTargets o;
    o.albedo = float4(max(in.color, 0.0f), 1.0f);
    o.normal = float4(n, in.flag);
    o.depth = in.h;
    return o;
}

/// One 2×2 reduction: coverage averages; colour, normal and depth average over the COVERED
/// children only (an empty texel carries nothing); the flag is the most-covered child's — a flag
/// is a category, never a mean.
kernel void illumi_octa_bake_reduce(texture2d<float, access::read>  srcA [[texture(0)]],
                                    texture2d<float, access::read>  srcN [[texture(1)]],
                                    texture2d<float, access::read>  srcD [[texture(2)]],
                                    texture2d<float, access::write> dstA [[texture(3)]],
                                    texture2d<float, access::write> dstN [[texture(4)]],
                                    texture2d<float, access::write> dstD [[texture(5)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dstA.get_width() || gid.y >= dstA.get_height()) return;
    float cov = 0, best = -1, flag = 0, depth = 0;
    float3 col = 0, nrm = 0;
    for (uint k = 0; k < 4; ++k) {
        uint2 p = gid * 2 + uint2(k & 1, k >> 1);
        float4 a = srcA.read(p);
        float4 n = srcN.read(p);
        float c = a.a;
        cov += c; col += a.rgb * c; nrm += n.xyz * c; depth += srcD.read(p).r * c;
        if (c > best) { best = c; flag = n.w; }
    }
    float inv = cov > 0 ? 1.0f / cov : 0.0f;
    float3 nn = length(nrm) > 1e-6f ? normalize(nrm) : float3(0, 1, 0);
    dstA.write(float4(col * inv, cov * 0.25f), gid);
    dstN.write(float4(nn, flag), gid);
    dstD.write(float4(depth * inv, 0, 0, 0), gid);
}

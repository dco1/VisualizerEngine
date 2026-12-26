// IlluminatoramaOctaImpostor.h — the math an OCTAHEDRAL IMPOSTOR shares between its bake and its draws
// (Daydream DH-1973).
//
// An impostor is the object photographed from N×N directions over the upper hemisphere, the
// directions laid on a hemi-octahedral grid (frames at the grid's VERTICES, so the corners of the
// square are the horizon and its centre looks straight down). Each frame is an orthographic picture
// of the object's bounding sphere, `extent`·R across, holding albedo + coverage and an octahedral
// normal + depth + the vertex flag. A draw finds the triangle of the grid the camera's direction
// falls in and blends those three frames by their barycentric weights — no pop as the view turns.
//
// Everything here is in the impostor's OBJECT space (y up); the host mirror is
// `IlluminatoramaOctahedralImpostor` (Swift), which re-implements `octaHemiEncode` / `Decode` /
// `octaFrameBasis` for its own polygon fit and is held to these by tests.
#pragma once
#include <metal_stdlib>
using namespace metal;

/// Mirror of `IlluminatoramaOctahedralImpostor.Params` (64 B).
struct OctaImpostorParams {
    float4 sphere;          // object-space centre (xyz) + radius R (w)
    float4 albedoRef;       // rgb: the albedo the drawing instance carries for this impostor (atlas ÷ this × instance)
    uint   grid;            // N frames per side
    uint   frameSize;       // texels per frame side at mip 0
    uint   polygonVerts;    // K — vertices of each frame's fitted card (K − 2 triangles)
    uint   mipCount;
    float  cutoff;          // blended coverage below this is empty
    float  extent;          // a frame spans ±extent·R (a little over the sphere — a margin for mips)
    float  opaqueTintShare;   // share of the instance tint an OPAQUE texel (bark) takes; foliage takes all of it
    float  foliageSphereNormal;   // 0…1: how far a foliage texel's normal bends toward the crown sphere's
};

/// Direction (unit, y up) → hemi-octahedral square [0, 1]². Below the horizon clamps to it.
inline float2 octaHemiEncode(float3 d) {
    d.y = max(d.y, 0.0f);
    d /= max(abs(d.x) + d.y + abs(d.z), 1e-6f);
    return float2(d.x + d.z, d.x - d.z) * 0.5f + 0.5f;
}

/// Hemi-octahedral square [0, 1]² → direction (unit, y ≥ 0).
inline float3 octaHemiDecode(float2 uv) {
    float2 e = uv * 2.0f - 1.0f;
    float x = (e.x + e.y) * 0.5f, z = (e.x - e.y) * 0.5f;
    return normalize(float3(x, max(1.0f - abs(x) - abs(z), 0.0f), z));
}

/// Frame `(i, j)`'s direction toward its camera.
inline float3 octaFrameDirection(uint2 ij, uint grid) {
    return octaHemiDecode(float2(ij) / float(max(grid, 2u) - 1u));
}

/// A frame's picture plane: `right`, `up` span it, `d` looks back at the camera.
struct OctaFrameBasis { float3 d, right, up; };

inline OctaFrameBasis octaFrameBasis(float3 d) {
    OctaFrameBasis b;
    b.d = d;
    b.right = abs(d.y) < 0.999f ? normalize(cross(float3(0, 1, 0), d)) : float3(1, 0, 0);
    b.up = cross(d, b.right);
    return b;
}

/// The three frames a direction blends, and their weights (sum 1). `ids` are frame indices
/// (j·N + i); the first is the DOMINANT one (largest weight).
struct OctaBlend { uint3 ids; float3 w; };

inline OctaBlend octaBlend(float3 towardCamera, uint grid) {
    float n1 = float(max(grid, 2u) - 1u);
    float2 g = octaHemiEncode(towardCamera) * n1;
    float2 cell = clamp(floor(g), float2(0), float2(n1 - 1.0f));
    float2 f = clamp(g - cell, 0.0f, 1.0f);
    uint2 c = uint2(cell);
    uint2 a, b, e; float3 w;
    if (f.x + f.y < 1.0f) {
        a = c; b = c + uint2(1, 0); e = c + uint2(0, 1);
        w = float3(1.0f - f.x - f.y, f.x, f.y);
    } else {
        a = c + uint2(1, 1); b = c + uint2(1, 0); e = c + uint2(0, 1);
        w = float3(f.x + f.y - 1.0f, 1.0f - f.y, 1.0f - f.x);
    }
    uint3 ids = uint3(a.y * grid + a.x, b.y * grid + b.x, e.y * grid + e.x);
    // Dominant first.
    if (w.y > w.x && w.y >= w.z) { ids = ids.yxz; w = w.yxz; }
    else if (w.z > w.x && w.z > w.y) { ids = ids.zyx; w = w.zyx; }
    OctaBlend o; o.ids = ids; o.w = w;
    return o;
}

/// Object point → its frame-local coordinates: (a, b) across the plane in units of extent·R
/// (each in [−1, 1] on the frame) and h, the depth toward the camera in units of R.
inline float3 octaFrameLocal(float3 p, OctaFrameBasis b, constant OctaImpostorParams& P) {
    float3 q = p - P.sphere.xyz;
    float s = 1.0f / (P.sphere.w * P.extent);
    return float3(dot(q, b.right) * s, dot(q, b.up) * s, dot(q, b.d) / P.sphere.w);
}

/// Frame-local (a, b) → the atlas uv of frame `id` (v down).
/// The local uv stays half a coarsest-mip texel inside its tile, so no mip reads a neighbour frame.
inline float2 octaAtlasUV(float2 ab, uint id, constant OctaImpostorParams& P) {
    float inset = 0.5f * float(1u << (max(P.mipCount, 1u) - 1u)) / float(max(P.frameSize, 1u));
    float2 local = clamp(float2(ab.x * 0.5f + 0.5f, 0.5f - ab.y * 0.5f), inset, 1.0f - inset);
    float2 tile = float2(id % P.grid, id / P.grid);
    return (tile + local) / float(P.grid);
}

/// Inverse of an affine matrix (rotation · scale · translation), for taking the camera into the
/// impostor's object space.
inline float4x4 octaAffineInverse(float4x4 m) {
    float3 a = m[0].xyz, b = m[1].xyz, c = m[2].xyz;
    float3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
    float det = dot(a, r0);
    float3x3 inv = transpose(float3x3(r0, r1, r2)) * (1.0f / (abs(det) > 1e-20f ? det : 1e-20f));
    float3 t = -(inv * m[3].xyz);
    return float4x4(float4(inv[0], 0), float4(inv[1], 0), float4(inv[2], 0), float4(t, 1));
}

/// One frame's look along a ray (object space): where the ray meets the frame's plane, then ONE
/// parallax step to the depth the frame recorded there — so the three blended frames agree on
/// where the surface is instead of ghosting past each other.
struct OctaFrameSample { float cov; float3 albedo; float3 normal; float flag; float t; };

inline OctaFrameSample octaSampleFrame(uint id, float3 o, float3 dir, constant OctaImpostorParams& P,
                                       texture2d<float> texA, texture2d<float> texN,
                                       sampler lin, sampler near, bool wantShade) {
    OctaFrameSample s; s.cov = 0; s.albedo = 0; s.normal = float3(0, 1, 0); s.flag = 0; s.t = 0;
    OctaFrameBasis b = octaFrameBasis(octaFrameDirection(uint2(id % P.grid, id / P.grid), P.grid));
    float denom = dot(dir, b.d);
    if (denom > -0.02f) return s;                       // the ray runs along (or away from) this frame
    float base = dot(P.sphere.xyz - o, b.d);
    float3 l = octaFrameLocal(o + dir * (base / denom), b, P);
    float2 uv = octaAtlasUV(l.xy, id, P);
    // DH-2038 — the mip comes from the ray's own footprint on the frame's plane. The parallax step below moves
    // the uv by the leaf depth under each pixel, so the moved uv's derivatives are the crown's roughness: they
    // picked the coarsest mips, and every crown was a smooth lump whatever its frames held.
    gradient2d fp = gradient2d(dfdx(uv), dfdy(uv));
    float h = texN.sample(lin, uv).z * 2.0f - 1.0f;
    float t = (base + h * P.sphere.w) / denom;
    l = octaFrameLocal(o + dir * t, b, P);
    uv = octaAtlasUV(l.xy, id, P);
    float4 a = texA.sample(lin, uv, fp);
    s.cov = a.a;
    s.t = t;
    if (!wantShade) return s;
    float4 nd = texN.sample(lin, uv, fp);
    float2 xy = nd.xy * 2.0f - 1.0f;
    float z = sqrt(max(1.0f - dot(xy, xy), 0.0f));
    s.albedo = a.rgb;
    s.normal = normalize(b.right * xy.x + b.up * xy.y + b.d * z);
    s.flag = texN.sample(near, uv, fp).w;
    s.t = (base + (nd.z * 2.0f - 1.0f) * P.sphere.w) / denom;
    return s;
}

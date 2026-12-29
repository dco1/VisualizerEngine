// ── ILLUMINATORAMA — G-BUFFER TRIPLANAR SAMPLING (shared) ─────────────────────────────────────
//
// A material read for a surface that has no sensible uv: a rock (Daydream DH-1768).
//
// A mesh's uv is one planar projection per vertex or per face. On a rounded solid that leaves a
// line wherever two projections meet — the pattern on one side has nothing to do with the pattern
// on the other — and stretches the texture on every face tilted away from its plane. No choice of
// uv fixes it: a sphere cannot be unwrapped without a seam.
//
// Here the uv is not read at all. The fragment's OBJECT-space position is projected along all
// three axes, the material is sampled once per projection, and the three are blended by how
// squarely the surface faces each axis. Nothing is discontinuous anywhere on the solid, and
// because the position is the object's own, the stone stays put on the rock as the rock is moved
// or turned.
//
// Opt-in per instance: `Instance.thinFilm.w` = tiles per object-space metre (0 — the default, and
// every existing instance — skips all of this: the uv path below is untouched). It replaces the
// albedo, normal-map, roughness and metallic reads. It does NOT sample the detail-normal band or
// its occlusion: that band is sub-pixel relief on a polished surface, and here it would cost three
// more taps to shade a rough stone.
//
// The object-space position is recovered from the interpolated world position through the
// instance's own matrix, so it is exact for an instance the vertex stage only TRANSFORMS. An
// instance it also deforms (wind, sway) would see its texture slide by the deformation — don't
// flag one.
#pragma once

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaMaterial.h"
#include "IlluminatoramaGBufferDeform.h"   // kGBufferPlain
using namespace metal;

struct IllumiTriplanar {
    bool   on;
    float2 uvX, uvY, uvZ;          // tile-space coordinates of the three projections
    float2 dxX, dyX;               // …and their screen-space gradients
    float2 dxY, dyY;
    float2 dxZ, dyZ;
    float3 w;                      // blend weights, sum 1
    float3 nObj;                   // unit object-space normal
    float3 r0, r1, r2;             // rows of the model matrix's adjugate (object ← world, × det)
    float  invDet;
};

/// How sharply the blend favours the axis a face looks along. Higher = a narrower blend band (less
/// of the surface pays two or three reads, and less of it shows two patterns at once); lower = a
/// softer hand-over.
constant float kTriplanarSharpness = 4.0f;
/// Below this share of the blend a projection is not sampled at all.
constant float kTriplanarMinWeight = 0.004f;

static inline __attribute__((always_inline)) IllumiTriplanar illumiTriplanarSetup(
    float3 worldPos, float3 worldPosDx, float3 worldPosDy, float3 worldNormal, Instance inst
) {
    IllumiTriplanar t = {};
    const float scale = inst.thinFilm.w;
    t.on = kGBufferTri && scale > 0.0f
        && (inst.albedoTextureSlice >= 0 || inst.normalTextureSlice >= 0
            || inst.roughnessTextureSlice >= 0 || inst.metallicTextureSlice >= 0);
    if (!t.on) { return t; }

    // object = M⁻¹ (world − origin), with M⁻¹ = adj(M) / det spelled out as three cross products —
    // any affine instance matrix, no reliance on `normalMatrix` being exactly the inverse-transpose.
    float3 a = inst.modelMatrix[0].xyz, b = inst.modelMatrix[1].xyz, c = inst.modelMatrix[2].xyz;
    t.r0 = cross(b, c); t.r1 = cross(c, a); t.r2 = cross(a, b);
    float det = dot(a, t.r0);
    t.invDet = fabs(det) > 1e-12f ? 1.0f / det : 0.0f;
    float3 rel = worldPos - inst.modelMatrix[3].xyz;
    float3 k = float3(scale * t.invDet);
    float3 p  = float3(dot(t.r0, rel),        dot(t.r1, rel),        dot(t.r2, rel))        * k;
    float3 px = float3(dot(t.r0, worldPosDx), dot(t.r1, worldPosDx), dot(t.r2, worldPosDx)) * k;
    float3 py = float3(dot(t.r0, worldPosDy), dot(t.r1, worldPosDy), dot(t.r2, worldPosDy)) * k;

    // The object-space normal is Mᵀ n (up to length). Same three planes as a box-projected uv:
    // facing ±X reads (z, y), ±Y reads (x, z), ±Z reads (x, y). Each projection is shifted by a
    // constant so the three never show the same texel at the same place where planes meet.
    float3 no = float3(dot(a, worldNormal), dot(b, worldNormal), dot(c, worldNormal));
    t.nObj = normalize(no);
    t.uvX = p.zy + float2(0.37f, 0.11f);  t.dxX = px.zy;  t.dyX = py.zy;
    t.uvY = p.xz + float2(0.59f, 0.73f);  t.dxY = px.xz;  t.dyY = py.xz;
    t.uvZ = p.xy;                         t.dxZ = px.xy;  t.dyZ = py.xy;

    float3 w = pow(fabs(t.nObj), float3(kTriplanarSharpness));
    w /= max(w.x + w.y + w.z, 1e-6f);
    // Drop the projections that contribute nothing and renormalise, so most of the surface — every
    // face that looks mainly along one axis — pays for one read, not three.
    w = max(w - kTriplanarMinWeight, 0.0f);
    t.w = w / max(w.x + w.y + w.z, 1e-6f);
    return t;
}

/// The three projections of one atlas slice, blended. Each is the same de-repeated read the uv
/// path makes (`sampleAtlasHex`). `preserveContrast`: an average of two unrelated samples has less
/// contrast than either, so the blend band would read as a smooth belt round the stone; rescaling
/// about the slice mean by 1/√Σw² restores the variance (the hex blend's own correction, one level
/// up). Colour and roughness want it; a normal map does not go through here.
static inline float4 illumiTriplanarSample(
    IllumiTriplanar t, texture2d_array<float, access::sample> atlas, sampler s, uint slice,
    const device float2* uvScale, const device float4* sliceMean, float strength, bool preserveContrast
) {
    float4 acc = float4(0.0f);
    if (t.w.x > 0.0f) { acc += t.w.x * sampleAtlasHex(atlas, s, t.uvX, slice, uvScale, sliceMean, strength, t.dxX, t.dyX); }
    if (t.w.y > 0.0f) { acc += t.w.y * sampleAtlasHex(atlas, s, t.uvY, slice, uvScale, sliceMean, strength, t.dxY, t.dyY); }
    if (t.w.z > 0.0f) { acc += t.w.z * sampleAtlasHex(atlas, s, t.uvZ, slice, uvScale, sliceMean, strength, t.dxZ, t.dyZ); }
    float4 mu = sliceMean[slice];
    if (preserveContrast && mu.w > 0.5f) {
        float rescale = rsqrt(max(dot(t.w, t.w), 1e-6f));
        acc.rgb = clamp(mu.rgb + (acc.rgb - mu.rgb) * rescale, 0.0f, 1.0f);
    }
    return acc;
}

/// The normal map over three projections, onto the WORLD normal `n`. Each projection's tangent-
/// space normal is laid over the object-space normal in its own plane (the "whiteout" blend: add
/// the in-plane slopes, keep the facing sign of the axis), the three are blended, and the result
/// goes back to world through the inverse-transpose.
static inline void illumiTriplanarNormal(
    IllumiTriplanar t, texture2d_array<float, access::sample> atlas, sampler s, uint slice,
    const device float2* uvScale, const device float4* sliceMean, float strength, thread float3& n
) {
    float3 no = t.nObj;
    float3 acc = float3(0.0f);
    if (t.w.x > 0.0f) {
        float3 tn = normalize(illumiNormalMapVector(sampleAtlasHex(atlas, s, t.uvX, slice, uvScale, sliceMean, strength, t.dxX, t.dyX).xyz));
        acc += t.w.x * float3(fabs(tn.z) * no.x, tn.y + no.y, tn.x + no.z);     // u = z, v = y
    }
    if (t.w.y > 0.0f) {
        float3 tn = normalize(illumiNormalMapVector(sampleAtlasHex(atlas, s, t.uvY, slice, uvScale, sliceMean, strength, t.dxY, t.dyY).xyz));
        acc += t.w.y * float3(tn.x + no.x, fabs(tn.z) * no.y, tn.y + no.z);     // u = x, v = z
    }
    if (t.w.z > 0.0f) {
        float3 tn = normalize(illumiNormalMapVector(sampleAtlasHex(atlas, s, t.uvZ, slice, uvScale, sliceMean, strength, t.dxZ, t.dyZ).xyz));
        acc += t.w.z * float3(tn.x + no.x, tn.y + no.y, fabs(tn.z) * no.z);     // u = x, v = y
    }
    // world normal ∝ M⁻ᵀ n_obj = (r0 n.x + r1 n.y + r2 n.z) / det.
    float3 world = (t.r0 * acc.x + t.r1 * acc.y + t.r2 * acc.z) * t.invDet;
    if (length_squared(world) > 1e-12f) { n = normalize(world); }
}

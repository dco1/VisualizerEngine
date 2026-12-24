// ── ILLUMINATORAMA — OCTAHEDRAL IMPOSTOR DRAWS (Daydream DH-1973) ─────────────────────────────
//
// A far tree as three triangles. The vertex stage puts the DOMINANT frame's fitted card (K points,
// baked to hold every silhouette that frame can be blended with) on that frame's plane; the fragment
// casts the camera's ray through the pixel, blends the three nearest frames (each parallax-corrected
// by its own recorded depth), and writes the G-buffer through the SAME material evaluation every
// mesh uses (`illumiGBufferShade`) — the impostor is relit by the sun, sky and every light like the
// tree it stands for — plus the surface's true depth. The shadow stage draws the same card facing
// the light and keeps what the frames cover.

#include <metal_stdlib>
#include "IlluminatoramaGBufferShade.h"
#include "IlluminatoramaOctaImpostor.h"
using namespace metal;

struct OctaVSOut {
    float4 clipPos [[position]];
    float3 objPos;                    // on the dominant frame's plane
    float3 objCam   [[flat]];         // perspective: the camera; orthographic: unused
    float3 objDir   [[flat]];         // orthographic: the view direction (object space)
    uint   ortho    [[flat]];
    uint3  ids      [[flat]];
    float3 w        [[flat]];
    uint   instanceID [[flat]];
};

/// The dominant frame's card point `vid` for an instance seen from `towardCamera` (object space).
static inline float3 octaCardPoint(uint vid, OctaBlend bl, constant OctaImpostorParams& P,
                                   const device float2* polygons) {
    uint f = bl.ids.x;
    OctaFrameBasis b = octaFrameBasis(octaFrameDirection(uint2(f % P.grid, f / P.grid), P.grid));
    float2 ab = polygons[f * P.polygonVerts + min(vid, P.polygonVerts - 1u)];
    return P.sphere.xyz + (b.right * ab.x + b.up * ab.y) * (P.sphere.w * P.extent);
}

/// How far toward the eye, in sphere radii, the card's rasterised depth leads its plane. The surface lies
/// inside the sphere and the plane passes through its centre, tilted from the ray by at most the frame
/// grid's spacing: 1.5 radii covers the entry point of every ray through the card.
constant float kOctaDepthLead = 1.5f;

vertex OctaVSOut illumi_octa_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                                constant FrameUniforms& frame [[buffer(1)]],
                                const device Instance* instances [[buffer(2)]],
                                constant OctaImpostorParams& P [[buffer(11)]],
                                const device float2* polygons [[buffer(12)]]) {
    Instance inst = instances[iid];
    float4x4 inv = octaAffineInverse(inst.modelMatrix);
    bool ortho = frame.projection[2][3] == 0.0f;
    float3 objCam = (inv * float4(frame.cameraWorldPos, 1)).xyz;
    float3 worldFwd = -normalize(frame.invView[2].xyz);
    float3 objDir = normalize((inv * float4(worldFwd, 0)).xyz);
    float3 toward = ortho ? -objDir : normalize(objCam - P.sphere.xyz);
    OctaBlend bl = octaBlend(toward, P.grid);
    float3 p = octaCardPoint(vid, bl, P, polygons);
    OctaVSOut o;
    o.clipPos = frame.viewProjection * (inst.modelMatrix * float4(p, 1));
    // DH-1989 — the card is RASTERISED at the near side of the tree's sphere, so the depth the fragment
    // writes (the recorded surface, always inside the sphere) is never nearer than the rasterised one:
    // `depth(greater)` then lets the depth test refuse a hidden card pixel BEFORE its fragment runs.
    // (With `depth(any)` every pixel of every card ran the whole blend and material, hidden or not.)
    float3 towardEye = ortho ? -objDir : normalize(objCam - p);
    float4 nearClip = frame.viewProjection * (inst.modelMatrix * float4(p + towardEye * (kOctaDepthLead * P.sphere.w), 1));
    if (nearClip.w > 1e-6f) o.clipPos.z = max(nearClip.z / nearClip.w, 0.0f) * o.clipPos.w;
    o.objPos = p; o.objCam = objCam; o.objDir = objDir; o.ortho = ortho ? 1u : 0u;
    o.ids = bl.ids; o.w = bl.w; o.instanceID = iid;
    return o;
}

/// The G-buffer targets + the surface's own depth.
struct OctaGBufferOut {
    half4 albedoMetallic   [[color(0)]];
    half4 normalRoughness  [[color(1)]];
    half4 emission         [[color(2)]];
    half2 velocity         [[color(3)]];
    uint  layer            [[color(4)]];
    half4 material         [[color(5), function_constant(kExtendedGBuffer)]];
    uint  materialLayer    [[color(7)]];
    float depth            [[depth(greater)]];
};

/// The three frames blended along one ray: coverage, and (when `shade`) the covered mean of each term.
struct OctaBlended { float cov; float3 albedo; float3 normal; float flag; float t; };

static inline OctaBlended octaBlendAlong(float3 o, float3 dir, uint3 ids, float3 w, constant OctaImpostorParams& P,
                                         texture2d<float> texA, texture2d<float> texN, bool shade) {
    constexpr sampler lin(filter::linear, mip_filter::linear, address::clamp_to_edge);
    constexpr sampler near(filter::nearest, mip_filter::nearest, address::clamp_to_edge);
    OctaBlended r; r.cov = 0; r.albedo = 0; r.normal = 0; r.flag = 0; r.t = 0;
    float best = -1, wsum = 0;
    for (uint k = 0; k < 3; ++k) {
        if (w[k] < 1e-3f) continue;
        OctaFrameSample s = octaSampleFrame(ids[k], o, dir, P, texA, texN, lin, near, shade);
        float c = w[k] * s.cov;
        r.cov += c; wsum += w[k]; r.t += s.t * c;
        if (!shade) continue;
        r.albedo += s.albedo * c; r.normal += s.normal * c;
        if (c > best) { best = c; r.flag = s.flag; }
    }
    // A frame the ray cannot use (seen edge-on) gives its weight to the others.
    float k = wsum > 1e-4f ? 1.0f / wsum : 0.0f;
    if (r.cov > 1e-5f) r.t /= r.cov;
    if (shade && r.cov > 1e-5f) {
        float inv = 1.0f / r.cov;
        r.albedo *= inv;
        r.normal = length(r.normal) > 1e-5f ? normalize(r.normal) : float3(0, 1, 0);
    }
    r.cov *= k;
    return r;
}

fragment OctaGBufferOut illumi_octa_fs(
    OctaVSOut                               in              [[stage_in]],
    constant FrameUniforms&                 frame           [[buffer(1)]],
    const device Instance*                  instances       [[buffer(2)]],
    const device float2*                    albedoUVScale   [[buffer(3)]],
    const device Instance*                  prevInstances   [[buffer(4)]],
    const device float2*                    nonColorUVScale [[buffer(5)]],
    const device float4*                    albedoSliceMean [[buffer(7)]],
    const device float4*                    nonColorSliceMean [[buffer(8)]],
    constant uint&                          layerSlotBase   [[buffer(10)]],
    constant OctaImpostorParams&            P               [[buffer(11)]],
    texture2d_array<float, access::sample>  albedoAtlas     [[texture(0)]],
    texture2d_array<float, access::sample>  nonColorAtlas   [[texture(1)]],
    texture2d<float>                        octaAlbedo      [[texture(6)]],
    texture2d<float>                        octaNormalDepth [[texture(7)]]
) {
    float3 dir = in.ortho != 0u ? in.objDir : normalize(in.objPos - in.objCam);
    float3 origin = in.ortho != 0u ? in.objPos - dir * (4.0f * P.sphere.w) : in.objCam;
    OctaBlended b = octaBlendAlong(origin, dir, in.ids, in.w, P, octaAlbedo, octaNormalDepth, true);
    Instance inst = instances[in.instanceID];
    Instance prev = prevInstances[in.instanceID];
    float3 objSurface = b.cov > 1e-5f ? origin + dir * b.t : in.objPos;
    float4 world = inst.modelMatrix * float4(objSurface, 1);
    // Derivatives first (uniform control flow), then leave: a hole in the card costs the blend, not the material.
    float3 fw = fwidth(world.xyz), dx = dfdx(world.xyz), dy = dfdy(world.xyz);
    if (b.cov < P.cutoff) {
        discard_fragment();
        OctaGBufferOut none;
        none.depth = in.clipPos.z;
        return none;
    }

    VSOut v;
    v.clipPos = in.clipPos;
    v.worldPos = world.xyz;
    // A frame's normal is the AVERAGE of the leaves under a texel: a smooth clump whose underside
    // goes dark where the leaves themselves scatter every way. Foliage bends toward the crown's
    // sphere normal by `foliageSphereNormal` — the distribution, not a fill light.
    float3 objN = b.normal;
    if (b.flag < 0.5f && P.foliageSphereNormal > 0.0f) {
        float3 s = objSurface - P.sphere.xyz;
        float ls = length(s);
        if (ls > 1e-4f) objN = normalize(mix(objN, s / ls, P.foliageSphereNormal));
    }
    v.worldNormal = normalize((inst.normalMatrix * float4(objN, 0)).xyz);
    v.uv = 0;
    v.instanceID = in.instanceID;
    v.layer = inst.layer;
    v.currentClip = frame.viewProjection * world;
    v.previousClip = frame.previousViewProjection * (prev.modelMatrix * float4(objSurface, 1));
    v.worldTangent = 0;                                   // no normal map: the frames' normals are the detail
    // The frames hold the tree's own albedo; the instance carries the reference albedo × this plant's
    // tint. Foliage takes the whole tint, an opaque texel (bark) only `opaqueTintShare` of it — the
    // split the real parts' instances make.
    float3 ref = max(P.albedoRef.rgb, float3(1e-4f));
    float3 tint = inst.albedo.rgb / ref;
    float3 own = b.flag < 0.5f ? b.albedo * tint : b.albedo * (1.0f + (tint - 1.0f) * P.opaqueTintShare);
    v.vertexColor = float4(own / max(inst.albedo.rgb, float3(1e-4f)), b.flag);
    v.cardUV = 0;

    InteriorMapParams ip = {};
    GBufferOut g = illumiGBufferShade(v, true, float2(0), float2(0), fw, dx, dy, instances, frame,
                                      albedoUVScale, nonColorUVScale, albedoSliceMean, nonColorSliceMean,
                                      ip, albedoAtlas, nonColorAtlas);
    uint localSlot = illumiMaterialLayerSlot(g.materialLayer);
    if (localSlot != kMaterialLayerNone) {
        uint slot = (layerSlotBase == kMaterialLayerNone) ? kMaterialLayerSlotMask
                                                          : min(layerSlotBase + localSlot, kMaterialLayerSlotMask);
        g.materialLayer = (g.materialLayer & ~kMaterialLayerSlotMask) | slot;
    }
    OctaGBufferOut o;
    o.albedoMetallic = g.albedoMetallic; o.normalRoughness = g.normalRoughness; o.emission = g.emission;
    o.velocity = g.velocity; o.layer = g.layer; o.materialLayer = g.materialLayer;
    if (kExtendedGBuffer) { o.material = g.material; }
    o.depth = saturate(v.currentClip.z / v.currentClip.w);
    return o;
}

// ── Shadow stage ─────────────────────────────────────────────────────────────────────────────

struct OctaShadowOut {
    float4 position [[position]];
    float3 objPos;
    float3 objLight [[flat]];     // perspective light: its position (object space)
    float3 objDir   [[flat]];     // directional light: the direction light travels (object space)
    uint   persp    [[flat]];
    uint3  ids      [[flat]];
    float3 w        [[flat]];
    float4 zRow     [[flat]];     // (lightVP · model) z and w rows: object point → light depth
    float4 wRow     [[flat]];
};

/// A light's view-projection read back into where the light is: a perspective one's eye (the point
/// its x, y and w rows all vanish at) or an orthographic one's travel direction (the depth row).
static inline bool octaLightEye(float4x4 m, thread float3& eye, thread float3& travel) {
    float3 r0 = float3(m[0][0], m[1][0], m[2][0]), r1 = float3(m[0][1], m[1][1], m[2][1]);
    float3 r2 = float3(m[0][2], m[1][2], m[2][2]), r3 = float3(m[0][3], m[1][3], m[2][3]);
    travel = normalize(r2);
    if (length(r3) < 1e-6f) return false;
    float3 k = float3(m[3][0], m[3][1], m[3][3]);
    float det = dot(r0, cross(r1, r3));
    eye = -(cross(r1, r3) * k.x + cross(r3, r0) * k.y + cross(r0, r1) * k.z) / det;
    return true;
}

vertex OctaShadowOut illumi_octa_shadow_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                                           const device Instance* instances [[buffer(2)]],
                                           constant float4x4& lightVP [[buffer(3)]],
                                           constant OctaImpostorParams& P [[buffer(11)]],
                                           const device float2* polygons [[buffer(12)]],
                                           constant uint& nearestFrame [[buffer(13)]]) {
    Instance inst = instances[iid];
    float4x4 inv = octaAffineInverse(inst.modelMatrix);
    float3 eye = 0, travel = float3(0, -1, 0);
    bool persp = octaLightEye(lightVP, eye, travel);
    float3 objLight = (inv * float4(eye, 1)).xyz;
    float3 objDir = normalize((inv * float4(travel, 0)).xyz);
    float3 toward = persp ? normalize(objLight - P.sphere.xyz) : -objDir;
    OctaBlend bl = octaBlend(toward, P.grid);
    float3 p = octaCardPoint(vid, bl, P, polygons);
    OctaShadowOut o;
    o.position = lightVP * (inst.modelMatrix * float4(p, 1));
    o.objPos = p; o.objLight = objLight; o.objDir = objDir; o.persp = persp ? 1u : 0u;
    // DH-1989 — on a live canvas the sun's maps take the frame nearest the light alone. Blending three keeps a
    // crown from popping as the CAMERA goes round it; the sun does not go round it, and the blend ran for
    // every texel a card covers.
    o.ids = bl.ids; o.w = nearestFrame != 0u && !persp ? float3(1, 0, 0) : bl.w;
    float4x4 M = lightVP * inst.modelMatrix;
    o.zRow = float4(M[0][2], M[1][2], M[2][2], M[3][2]);
    o.wRow = float4(M[0][3], M[1][3], M[2][3], M[3][3]);
    return o;
}

/// The shadow caster writes the depth the frames recorded, not its card's: a flat card at the
/// crown's centre cannot shadow the trunk under it, and darkens every clump behind its plane.
struct OctaShadowDepth { float depth [[depth(any)]]; };

fragment OctaShadowDepth illumi_octa_shadow_fs(OctaShadowOut in [[stage_in]],
                                    constant OctaImpostorParams& P [[buffer(11)]],
                                    texture2d<float> octaAlbedo [[texture(6)]],
                                    texture2d<float> octaNormalDepth [[texture(7)]]) {
    float3 dir = in.persp != 0u ? normalize(in.objPos - in.objLight) : in.objDir;
    float3 origin = in.persp != 0u ? in.objLight : in.objPos - dir * (4.0f * P.sphere.w);
    OctaBlended b = octaBlendAlong(origin, dir, in.ids, in.w, P, octaAlbedo, octaNormalDepth, false);
    if (b.cov < P.cutoff) discard_fragment();
    float4 p = float4(origin + dir * b.t, 1);
    OctaShadowDepth o;
    o.depth = saturate(dot(in.zRow, p) / dot(in.wRow, p));
    return o;
}

#include <metal_stdlib>
#include <metal_raytracing>
// The one secondary-ray surface shader, shared with the TLAS lighting kernel and the glass pass.
#include "IlluminatoramaSecondary.h"
#include "IlluminatoramaLiveGI.h"
using namespace metal;
using namespace raytracing;

// ── Daydream DH-1567 — the live GI probe grid's UPDATE ───────────────────────────────────────────────
//
// WIDE, not deep: one thread per RAY (`illumi_live_gi_trace`), then one thread per probe that folds its
// rays in (`illumi_live_gi_resolve`). Measured on an M1 Max with one thread per probe looping over its
// rays, the pass took the same 2.6 ms for 256 probes as for 2048 — the time was one thread's chain of
// sixteen traces end to end, with the GPU otherwise idle. A frame's slice is `update.y` entries of the
// host's LIVE LIST (the probes that stand in a room, and a rotating eighth of the rest), `update.z`
// rays each.
//
// Each ray goes out on a jittered spiral over the sphere, and one that lands on a room surface brings
// back the light LEAVING it: the hit shaded by `shadeSecondarySurface` — its sun (one shadow ray), its
// lamps, its window apertures — plus the grid's own light at the hit, which is what carries the second
// bounce and every one after it across frames. A ray that leaves the room — the sky, or the yard
// through an opening — brings back nothing: that light reaches a pixel as its own direct term, and what
// it does to the room is already in the hits.
//
// The pass has a floor of its own — 0.4 ms on an M1 Max for 128 rays as for 1,500, any traced pass's
// cost of starting — so a grid with nothing to follow is updated one frame in `liveGIRestInterval`.
//
// THE SUN IS THE NOISE. Measured on a sunlit living room (`LiveGITests.testLiveGIHoldsStill`): with the
// sun's share left out the walls swing no more than the picture without a grid does; with it, a wall
// near a sun patch breathes — a probe's rays either find the patch or miss it. Two things answer that
// at the source:
//   • DIRECTION BINS. The sphere is cut into sixteen equal cells; every update fires one ray into each
//     and `update.z − 16` more into the cells that have recently returned sunlit hits (a two-bit heat
//     per cell, in the probe). A cell's answer is the mean of its rays, so the estimate stays unbiased
//     while the rays go where the variance is.
//   • (and the room a probe belongs to is not voted on by those jittered rays at all: see the census.)
//   • TWO MEMORIES. The sun's share and everything else are folded separately (the sun's own sum lives
//     in a second buffer; the probe holds the total). Each is a running mean over its last `misc.z` /
//     `misc.w` updates: the host shortens the one a change touches — a lamp switched on shortens the
//     lamps' memory and leaves the sun's alone — and lets both grow long while nothing changes.

/// Mirror of Swift `IlluminatoramaLiveGIUpdateUniforms` (160 bytes).
struct LiveGIUpdateUniforms {
    LiveGIGrid grid;
    float4 sunDir;      // xyz = toward the sun; w = spare
    float4 sunColor;    // rgb; w = spare
    uint4  counts;      // x = point lights, y = spot lights, z = area lights, w = shadow rays per area light
    uint4  update;      // x = first live-list entry, y = entries this dispatch, z = rays per probe (16 + extras), w = update index
    float4 trace;       // x = max ray distance (m), y = spare, z = radiance clamp (luma), w = diffuse roughness on
    uint4  masks;       // x = interior layer mask, y = transport ray mask, z = albedo atlas on, w = objUV count
    uint4  misc;        // x = live-list length, y = 1 on a census sweep, z = memory (updates remembered) of all but the sun, w = of the sun
};

/// One ray's answer, trace → resolve (32 bytes).
struct LiveGIRay {
    packed_float3 rest;   // radiance leaving the hit toward the probe, the sun's share left out
    uint bits;            // the hit's room bits; 0 ⇒ nothing of a room; `kLiveGIBackFace` ⇒ the inside of a solid
    packed_float3 sun;    // the sun's share
    uint sky;             // 1 ⇒ the ray met nothing at all (open sky)
};
/// The sun's share of a probe, as the probe holds the total (64 bytes; the update's own buffer).
struct LiveGISunPart {
    float4 mean;
    float4 dirX;
    float4 dirY;
    float4 dirZ;
};
constant uint kLiveGIBackFace = 0xFFFFFFFFu;
constant uint kLiveGIBins = 16u;
constant uint kLiveGIMaxRays = 64u;

static inline uint liveGIProbeIndex(const device uint* liveList, LiveGIUpdateUniforms u, uint slot) {
    return liveList[(u.update.x + slot) % max(u.misc.x, 1u)];
}
static inline bool liveGIBinHot(uint heat, uint bin) { return ((heat >> (2u * bin)) & 3u) != 0u; }
static inline uint liveGIHotCount(uint heat) {
    uint n = 0u;
    for (uint b = 0u; b < kLiveGIBins; ++b) n += liveGIBinHot(heat, b) ? 1u : 0u;
    return n;
}
/// The cell ray `i` goes into: its own for the first sixteen, then the hot cells in turn.
/// `kLiveGIBins` ⇒ no ray (an extra with no hot cell to go to).
static inline uint liveGIRayBin(uint i, uint heat, uint hot) {
    if (i < kLiveGIBins) return i;
    if (hot == 0u) return kLiveGIBins;
    uint want = (i - kLiveGIBins) % hot;
    for (uint b = 0u; b < kLiveGIBins; ++b) {
        if (!liveGIBinHot(heat, b)) continue;
        if (want == 0u) return b;
        want--;
    }
    return kLiveGIBins;
}
/// Where in its cell ray `i` of probe `idx` goes on update `k`: a point of the R2 sequence (so a
/// probe's updates fill each cell evenly instead of at random), offset per probe and per ray.
///
/// THE CENSUS: on the sweep after the scene changes (and on a probe's first update) the sixteen even
/// rays go through their cells' CENTRES instead, and only then is the probe's room decided. Voted on
/// by jittered rays, a probe that sees a second room through a sixth of its sphere gained and lost
/// that room's bit every few updates — 457 of 4,000 probes on the living room this was measured on —
/// and the wall beside every doorway flickered with it. Fixed rays give a fixed answer.
static inline float2 liveGIRayJitter(uint idx, uint i, uint k, bool census) {
    if (census && i < kLiveGIBins) return float2(0.5);
    uint h = pcgHash(idx * 0x9E3779B9u + i * 0x85EBCA6Bu);
    uint a = h + k * 3242174889u;
    uint b = pcgHash(h) + k * 2447445414u;
    return float2(float(a >> 8u), float(b >> 8u)) * (1.0 / 16777216.0);
}
/// A direction in cell `bin`: four bands of equal height by four sectors — sixteen equal solid angles.
static inline float3 liveGIBinDirection(uint bin, float2 j) {
    float z = 1.0 - 2.0 * (float(bin >> 2u) + j.x) * 0.25;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = 6.2831853 * (float(bin & 3u) + j.y) * 0.25;
    return float3(r * cos(phi), z, r * sin(phi));
}

kernel void illumi_live_gi_trace(
    instance_acceleration_structure        accel         [[buffer(0)]],
    const device RTInstanceData*           insts         [[buffer(1)]],
    const device float4*                   objNormal     [[buffer(2)]],
    constant LiveGIUpdateUniforms&         u             [[buffer(3)]],
    const device LiveGIProbe*              probes        [[buffer(4)]],
    const device float2*                   objUV         [[buffer(5)]],
    const device float2*                   albedoUVScale [[buffer(6)]],
    const device RTPointLight*             pointLights   [[buffer(7)]],
    const device RTSpotLight*              spotLights    [[buffer(8)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    const device float*                    spotProfiles  [[buffer(10)]],
    const device float*                    cloudShadow   [[buffer(11)]],
    const device uint*                     liveList      [[buffer(12)]],
    device LiveGIRay*                      results       [[buffer(13)]],
    texturecube<float, access::sample>     irrCube       [[texture(0)]],
    texture2d_array<float, access::sample> albedoAtlas   [[texture(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint rays = clamp(u.update.z, kLiveGIBins, kLiveGIMaxRays);
    uint slot = tid / rays, i = tid % rays;
    if (slot >= u.update.y) return;
    uint idx = liveGIProbeIndex(liveList, u, slot);
    bool traced = probes[idx].dirX.w > 0.5;
    uint heat = traced ? as_type<uint>(probes[idx].dirY.w) : 0u;
    uint bin = liveGIRayBin(i, heat, liveGIHotCount(heat));
    if (bin >= kLiveGIBins) return;                                   // an extra ray with nowhere to go
    uint3 dims = u.grid.dimsEnabled.xyz;
    uint3 c = uint3(idx % dims.x, (idx / dims.x) % dims.y, idx / (dims.x * dims.y));
    float3 P = u.grid.originSpacing.xyz + float3(c) * u.grid.originSpacing.w;
    float3 d = liveGIBinDirection(bin, liveGIRayJitter(idx, i, u.update.w, u.misc.y != 0u || !traced));
    uint seed = pcgHash(pcgHash(idx * 0x9E3779B9u ^ u.update.w) ^ ((i + 1u) * 0x85EBCA6Bu));

    LiveGIRay out;
    out.rest = float3(0.0);
    out.sun = float3(0.0);
    out.bits = 0u;
    out.sky = 0u;

    // Triangles only, as the RTAO kernel: no curve assume block (see `illumi_rtao_tlas`).
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    ray ry;
    ry.origin = P; ry.direction = d;
    ry.min_distance = 1e-3; ry.max_distance = u.trace.x;
    isect.accept_any_intersection(false);
    auto res = isect.intersect(ry, accel, u.masks.y);
    if (res.type == intersection_type::none) { out.sky = 1u; results[tid] = out; return; }   // open sky: a direct term's job
    uint iid = res.instance_id, prim = res.primitive_id;
    float3 hitN = hitWorldNormal(iid, prim, insts, objNormal);
    if (dot(hitN, d) > 0.0) { out.bits = kLiveGIBackFace; results[tid] = out; return; }   // the inside of a solid
    uint bits = secondaryLayerBits(iid, insts);
    if (bits == 0xFFFFFFFFu || (bits & u.masks.x) == 0u) { results[tid] = out; return; }  // the yard, through an opening

    SecondaryShadeParams p;
    p.sunDir = u.sunDir.xyz;            p.sunSoftnessRad = 0.0;
    p.sunColor = u.sunColor.rgb;        p.skyIntensity = 0.0;
    p.skyAmbient = float3(0.0);         p.shadowRays = 1u;
    p.interiorMask = 0u;
    p.interiorIBLUp = 1.0; p.interiorIBLSide = 1.0; p.interiorAmbient = 1.0;
    p.interiorIrrUp = float3(0.0);      p.interiorIrrW = 0.0;
    p.interiorIrrSide = float3(0.0);    p._padIrrS = 0.0;
    p.interiorIrrDown = float3(0.0);    p._padIrrD = 0.0;
    p.interiorRoomGains = nullptr;      p.interiorRoomGainEnabled = 0.0;
    p.diffuseRoughnessOn = u.trace.w;   p._padRoomGain1 = 0.0; p._padRoomGain2 = 0.0;
    p.albedoAtlasEnabled = u.masks.z;   p.objUVCount = u.masks.w;
    p.pointLightCount = u.counts.x;     p.spotLightCount = u.counts.y;
    p.areaLightCount = u.counts.z;      p.areaShadowRays = u.counts.w;
    p.occluderMask = u.masks.y;
    p.sunShadowProven = 1u;             // the sun is shaded below, on its own

    SecondaryScene sc;
    sc.insts = insts;                   sc.objNormal = objNormal;
    sc.objUV = objUV;                   sc.uvScale = albedoUVScale;
    sc.pointLights = pointLights;       sc.spotLights = spotLights;
    sc.areaLights = areaLights;         sc.spotProfiles = spotProfiles;
    sc.cloudShadow = cloudShadow;
    sc.layerInsts = nullptr;            sc.layerCount = 0u;

    SecondaryHit h;
    h.P = ry.origin + d * res.distance;
    h.N = hitN;
    h.bary = res.triangle_barycentric_coord;
    h.instanceID = iid; h.primitiveID = prim;
    h.muO = saturate(-dot(hitN, d));
    // The grid's own light at the hit — the bounce after this one. A probe counts here from its
    // first update (a held-back lookup would hold every later bounce back with it).
    LiveGIGrid g = u.grid;
    g.params.y = 0.5;
    float4 gi = liveGISample(probes, g, h.P, h.N, bits);
    float3 cacheTerm;
    float3 rest = shadeSecondarySurface(isect, accel, h, p, sc, irrCube, albedoAtlas, seed,
                                        true, gi.rgb * gi.a, cacheTerm);
    // A glow a light already delivers (a lamp's shade) is that light's to count, not this ray's.
    if (secondaryGlowCounted(iid, insts)) rest -= secondaryEmission(iid, insts);
    rest = max(rest, float3(0.0));
    // The sun at the hit, as `shadeSecondarySurface` shades it — kept apart, because it is the noise.
    float3 sun = float3(0.0);
    float3 Ld = normalize(p.sunDir);
    float nl = saturate(dot(h.N, Ld));
    if (nl > 0.0) {
        float3 A = secondaryAlbedo(h, p, sc, albedoAtlas);
        if (p.diffuseRoughnessOn > 0.5) A *= secondaryEONRatio(A, iid, h.muO, insts);
        float vis = secondarySunVisibility(isect, accel, h.P, h.N, Ld, p, seed)
                  * illumiCloudSunTransmittance(cloudShadow, h.P, Ld);
        sun = A * (1.0 / M_PI_F) * p.sunColor * (nl * vis);
    }
    float luma = dot(rest + sun, float3(0.2126, 0.7152, 0.0722));
    if (u.trace.z > 0.0 && luma > u.trace.z) { rest *= u.trace.z / luma; sun *= u.trace.z / luma; }
    out.rest = rest;
    out.sun = sun;
    out.bits = bits & u.masks.x;
    results[tid] = out;
}

kernel void illumi_live_gi_resolve(
    constant LiveGIUpdateUniforms&         u             [[buffer(3)]],
    device LiveGIProbe*                    probes        [[buffer(4)]],
    const device uint*                     liveList      [[buffer(12)]],
    const device LiveGIRay*                results       [[buffer(13)]],
    device LiveGISunPart*                  sunParts      [[buffer(14)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= u.update.y) return;
    uint rays = clamp(u.update.z, kLiveGIBins, kLiveGIMaxRays);
    uint idx = liveGIProbeIndex(liveList, u, slot);
    LiveGIProbe old = probes[idx];
    bool traced = old.dirX.w > 0.5;
    uint heat = traced ? as_type<uint>(old.dirY.w) : 0u;
    uint hot = liveGIHotCount(heat);
    bool census = u.misc.y != 0u || !traced;

    // Rays per cell: its own, and its share of the extras.
    float perBin[16];
    for (uint b = 0u; b < kLiveGIBins; ++b) perBin[b] = 1.0;
    for (uint i = kLiveGIBins; i < rays; ++i) {
        uint b = liveGIRayBin(i, heat, hot);
        if (b < kLiveGIBins) perBin[b] += 1.0;
    }

    float3 rm = float3(0.0), rx = float3(0.0), ry = float3(0.0), rz = float3(0.0);   // all but the sun
    float3 sm = float3(0.0), sx = float3(0.0), sy = float3(0.0), sz = float3(0.0);   // the sun
    uint back = 0u, escaped = 0u, escapedDown = 0u, skyAbove = 0u, sunny = 0u;
    uchar votes[32];
    for (uint b = 0u; b < 32u; ++b) votes[b] = uchar(0);
    for (uint i = 0u; i < rays; ++i) {
        uint bin = liveGIRayBin(i, heat, hot);
        if (bin >= kLiveGIBins) break;                                // no hot cell: no extras at all
        LiveGIRay r = results[slot * rays + i];
        // The room and the buried test are the sixteen even rays' to decide; the extras are aimed.
        if (r.bits == kLiveGIBackFace) { if (i < kLiveGIBins) back++; continue; }
        if (r.bits == 0u) {
            if (i < kLiveGIBins) {                                    // cells 0…7 look up, 8…15 down
                escaped++;
                if (i >= kLiveGIBins / 2u) escapedDown++; else if (r.sky != 0u) skyAbove++;
            }
            continue;
        }
        if (i < kLiveGIBins) {
            uint m = r.bits;
            while (m != 0u) { uint b = uint(ctz(m)); m &= (m - 1u); votes[b] = uchar(min(255u, uint(votes[b]) + 1u)); }
        }
        float3 d = liveGIBinDirection(bin, liveGIRayJitter(idx, i, u.update.w, census));
        float w = 1.0 / (float(kLiveGIBins) * perBin[bin]);
        float3 a = float3(r.rest) * w, s = float3(r.sun) * w;
        rm += a; rx += a * d.x; ry += a * d.y; rz += a * d.z;
        sm += s; sx += s * d.x; sy += s * d.y; sz += s * d.z;
        if (dot(s, float3(1.0)) > 0.0) sunny |= (1u << bin);
    }
    // A cell that returned sun is hot for the next three updates; one that did not cools by a step.
    uint newHeat = 0u;
    for (uint b = 0u; b < kLiveGIBins; ++b) {
        uint was = (heat >> (2u * b)) & 3u;
        uint now = ((sunny >> b) & 1u) != 0u ? 3u : (was > 0u ? was - 1u : 0u);
        newHeat |= now << (2u * b);
    }

    // Its room, decided on a census only: the light-layer bits a third of its even rays agree on.
    // Buried (two rays in five strike a back face), OUTDOORS (three in five leave for the sky or the
    // yard; or half of the eight that look down do — a room has a floor; or half of the eight that
    // look up meet open sky — it has a ceiling, the invisible one of a cut-away view included), or
    // seeing too little of any room ⇒ no room, and it lights nothing. The outdoors tests are not a
    // nicety: a wall's outer face and a ceiling slab's top carry their room's bits, so the probes
    // standing over the slab's edge in open sun passed the vote, filled with sunlight, and lit the tops
    // of the walls inside (measured on the sealed room of `LiveGITests`: the only light in it, and
    // every ray that brought any back had read it from those probes).
    uint oldMask = traced ? as_type<uint>(old.mean.w) : 0u;
    uint mask = oldMask;
    if (census) {
        mask = 0u;
        uint need = max(2u, kLiveGIBins / 3u);
        if (back * 5u <= kLiveGIBins * 2u && escaped * 5u < kLiveGIBins * 3u
            && escapedDown * 4u < kLiveGIBins && skyAbove * 4u < kLiveGIBins) {
            for (uint b = 0u; b < 32u; ++b) {
                if (uint(votes[b]) >= need) mask |= (1u << b);
            }
        }
    }

    // A probe whose room changed under it outright (a wall moved) starts over. One that only lost its
    // room, or found it again, keeps what it knew: the light at its point is what it was.
    bool restart = !traced || (oldMask != 0u && mask != 0u && (oldMask & mask) == 0u);
    LiveGISunPart oldSun = sunParts[idx];
    if (restart) { oldSun.mean = float4(0.0); oldSun.dirX = float4(0.0); oldSun.dirY = float4(0.0); oldSun.dirZ = float4(0.0); }
    float restMemory = max(1.0, float(u.misc.z)), sunMemory = max(1.0, float(u.misc.w));
    float nr = restart ? 0.0 : min(old.dirX.w, restMemory);
    float ns = restart ? 0.0 : min(old.dirZ.w, sunMemory);
    float keepR = nr / (nr + 1.0), keepS = ns / (ns + 1.0);

    LiveGISunPart s;
    s.mean = float4(mix(sm, oldSun.mean.xyz, keepS), 0.0);
    s.dirX = float4(mix(sx, oldSun.dirX.xyz, keepS), 0.0);
    s.dirY = float4(mix(sy, oldSun.dirY.xyz, keepS), 0.0);
    s.dirZ = float4(mix(sz, oldSun.dirZ.xyz, keepS), 0.0);
    sunParts[idx] = s;

    // The probe holds the total; what it held less the sun's old share is the rest's.
    LiveGIProbe o;
    o.mean = float4(mix(rm, max(old.mean.xyz - oldSun.mean.xyz, float3(0.0)), keepR) + s.mean.xyz, as_type<float>(mask));
    o.dirX = float4(mix(rx, old.dirX.xyz - oldSun.dirX.xyz, keepR) + s.dirX.xyz, min(nr + 1.0, restMemory));
    o.dirY = float4(mix(ry, old.dirY.xyz - oldSun.dirY.xyz, keepR) + s.dirY.xyz, as_type<float>(newHeat));
    o.dirZ = float4(mix(rz, old.dirZ.xyz - oldSun.dirZ.xyz, keepR) + s.dirZ.xyz, min(ns + 1.0, sunMemory));
    probes[idx] = o;
}

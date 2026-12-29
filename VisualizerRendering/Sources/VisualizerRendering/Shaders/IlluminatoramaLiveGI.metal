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

//
// A LAMP IS THE OTHER NOISE, and the same answer would not do. A lamp's pool is a square metre of floor a
// hundred times brighter than the room: a probe's sixteen rays find it or miss it, and a grid filling from
// nothing showed it as half-metre blotches for seconds (Daydream's 4000 Sunset at night: a red patch on the
// wall above the television). So a lamp's FIRST bounce is not left to the probe's rays at all:
//   • `liveGILampRay` fires a few rays from every lamp out of its own opening each update and records
//     where they land and what leaves there (a lit point: position, normal, the light it sends on).
//   • every probe then CONNECTS to `lamps.x` of those points with one visibility ray each, picked
//     (`illumi_live_gi_pick`, once per probe) in proportion to what each would deliver unoccluded — so the only thing left to chance is whether the
//     point is in view, and every probe that frame works from the same points: its neighbours' errors are
//     its own, which is a smooth field, not a blotchy one.
//   • and the hits of a probe's own rays take NO lamp (their counts are zero in the shade below): the
//     lamp's first bounce is counted once, here, and its later bounces ride the grid as before.
// A lamp ray is a traced ray, so a lamp behind a solid wall lights nothing through it — the unshadowed
// lamp fill at a hit needed a room mask to say so, and a shadow-mapped candle had none.

/// Mirror of Swift `IlluminatoramaLiveGIUpdateUniforms` (176 bytes).
struct LiveGIUpdateUniforms {
    LiveGIGrid grid;
    float4 sunDir;      // xyz = toward the sun; w = spare
    float4 sunColor;    // rgb; w = spare
    uint4  counts;      // x = point lights, y = spot lights, z = area lights, w = shadow rays per area light
    uint4  update;      // x = first live-list entry, y = entries this dispatch, z = rays per probe (16 + extras), w = update index
    float4 trace;       // x = max ray distance (m), y = spare, z = radiance clamp (luma), w = diffuse roughness on
    uint4  masks;       // x = interior layer mask, y = transport ray mask, z = albedo atlas on, w = objUV count
    uint4  misc;        // x = live-list length, y = 1 on a census sweep, z = memory (updates remembered) of all but the sun, w = of the sun
    uint4  lamps;       // x = connections per probe, y = lit points to connect to (the last update's), z = rays per lamp, w = lamp rays this update
};

/// One point a lamp's ray lit (48 bytes). `power` is what the patch the ray stands for sends on, per
/// steradian·m² toward a receiver: albedo/π × the lamp's intensity down that ray × the solid angle the
/// ray stands for — so a probe at distance d, seeing it at cosine c, receives `power · c / d²`.
struct LiveGILampPoint {
    packed_float3 P;      uint bits;      // the room bits of the surface; 0 ⇒ the ray lit nothing
    packed_float3 N;      float luma;     // luma of `power`
    packed_float3 power;  uint shut;   // bit k: something stands close before the point in cell k of its hemisphere (`liveGIShutBit`)
};
// A lamp's ray passes through the lamp's OWN glowing parts (its shade, its globe, its flame: the instances
// whose glow the light already delivers) and stops at anything else. A fixed gap — the path lane's shadow
// ray stops 25 cm short of a lamp — would not do from this end: a candle stands 15 cm off the floor, and
// two fifths of what it sends down lands inside that gap (measured: its room read a quarter dark).
constant float kLiveGILampGap = 0.01;
constant uint  kLiveGILampHops = 4u;

/// One ray's answer, trace → resolve (32 bytes).
struct LiveGIRay {
    packed_float3 rest;   // radiance leaving the hit toward the probe, the sun's share left out
    uint bits;            // the hit's room bits; 0 ⇒ nothing of a room; `kLiveGIBackFace` ⇒ the inside of a solid
    packed_float3 sun;    // the sun's share
    uint sky;             // 1 ⇒ the ray met nothing at all (open sky)
};
/// The sun's share of a probe, as the probe holds the total (64 bytes; the update's own buffer).
struct LiveGISunPart {
    half4 face[6];
    float4 spare;
};
/// A probe's six facings while they are being summed.
struct LiveGIFaces {
    float3 face[6];
};
static inline LiveGIFaces liveGINoLight() {
    LiveGIFaces s;
    for (uint k = 0u; k < 6u; ++k) s.face[k] = float3(0.0);
    return s;
}
/// Add light arriving from direction `d`, `a` = its radiance × its share of the whole sphere: E/π on a surface
/// facing n is (1/π) ∫ L max(0, n·ω) dω = 4 · Σ a · max(0, n·d).
static inline void liveGIAddLight(thread LiveGIFaces& s, float3 a, float3 d) {
    float3 a4 = a * 4.0;
    s.face[d.x >= 0.0 ? 0 : 1] += a4 * abs(d.x);
    s.face[d.y >= 0.0 ? 2 : 3] += a4 * abs(d.y);
    s.face[d.z >= 0.0 ? 4 : 5] += a4 * abs(d.z);
}
static inline half4 liveGIPackFace(float3 v) { return half4(half3(min(v, float3(65000.0))), 0.0h); }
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

// (`liveGIShutFrame`, `liveGIShutDirection`, `liveGIShutBit`: IlluminatoramaLiveGI.h.)

/// What lit point `v` would deliver to a probe at `P` with nothing in the way but what stands at the point itself: `power · cos / d²`, the
/// distance held to half a probe spacing (a point at a probe's elbow is one sample of a patch, not a
/// singularity). `w` is the pick weight: its luma, quartered for a point in a room the probe is not in
/// (probably behind a wall — still picked, or a doorway's light would never be found).
static inline float3 liveGILampTerm(LiveGILampPoint v, float3 P, float minD2, uint mask, thread float& w, thread float3& dir) {
    w = 0.0;
    if (v.bits == 0u) return float3(0.0);
    float3 to = float3(v.P) - P;
    float d2 = dot(to, to);
    dir = to * rsqrt(max(d2, 1e-8));
    float c = -dot(float3(v.N), dir);
    if (c <= 0.0) return float3(0.0);
    if (v.shut != 0u && (v.shut & liveGIShutBit(-dir, float3(v.N))) != 0u) return float3(0.0);
    float g = c / max(d2, minD2);
    w = v.luma * g * ((v.bits & mask) != 0u ? 1.0 : 0.25);
    return float3(v.power) * g;
}

/// One connection a probe will make this update (8 bytes): which lit point, and what its term is scaled by
/// — (total / its pick weight) / (connections · 4π). `index` past the count ⇒ none.
struct LiveGIPick { uint index; float scale; };

/// THE PICKS — one thread per probe: its `lamps.x` connections, drawn in proportion to what each lit point
/// would deliver unoccluded (stratified: connection j takes the j-th slice of the total). Done once per
/// probe, here, and not once per ray: with 234 lit points and 16 connections that walk, repeated in every
/// ray's thread, cost more than the rays did (the update went from 1.0 to 2.0 ms on an M1 Max).
kernel void illumi_live_gi_pick(
    constant LiveGIUpdateUniforms&         u             [[buffer(3)]],
    const device LiveGIProbe*              probes        [[buffer(4)]],
    const device uint*                     liveList      [[buffer(12)]],
    const device LiveGILampPoint*          lampPoints    [[buffer(15)]],
    device LiveGIPick*                     picks         [[buffer(16)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= u.update.y) return;
    uint count = u.lamps.y, K = u.lamps.x;
    for (uint j = 0u; j < K; ++j) { picks[slot * K + j].index = 0xFFFFFFFFu; picks[slot * K + j].scale = 0.0; }
    if (count == 0u || K == 0u) return;
    uint idx = liveGIProbeIndex(liveList, u, slot);
    uint3 dims = u.grid.dimsEnabled.xyz;
    uint3 c = uint3(idx % dims.x, (idx / dims.x) % dims.y, idx / (dims.x * dims.y));
    float3 P = u.grid.originSpacing.xyz + float3(c) * u.grid.originSpacing.w;
    uint mask = probes[idx].updates > 0.5 ? probes[idx].room : 0xFFFFFFFFu;
    float minD2 = 0.25 * u.grid.originSpacing.w * u.grid.originSpacing.w;
    float total = 0.0, w; float3 dir;
    for (uint v = 0u; v < count; ++v) { liveGILampTerm(lampPoints[v], P, minD2, mask, w, dir); total += w; }
    if (total <= 0.0) return;
    float xi = float(pcgHash(idx * 0x9E3779B9u ^ u.update.w) >> 8u) * (1.0 / 16777216.0);   // one offset for all K
    float step = total / float(K), target = xi * step, run = 0.0;
    uint j = 0u;
    for (uint v = 0u; v < count && j < K; ++v) {
        liveGILampTerm(lampPoints[v], P, minD2, mask, w, dir);
        if (w <= 0.0) continue;
        run += w;
        while (j < K && target <= run) {                              // a heavy point takes several slices
            picks[slot * K + j].index = v;
            picks[slot * K + j].scale = total / (w * float(K) * 4.0 * M_PI_F);
            j++; target += step;
        }
    }
}

/// Connection `j` of the probe in `slot`: the lit point it was dealt, and one ray to see whether that
/// point is in view. Comes back as `rest` = its share of the probe's sphere mean, `sun` = the direction.
static inline LiveGIRay liveGIConnect(instance_acceleration_structure accel, LiveGIUpdateUniforms u,
                                      const device LiveGIProbe* probes, const device LiveGILampPoint* points,
                                      const device LiveGIPick* picks, uint idx, uint slot, uint j) {
    LiveGIRay out;
    out.rest = float3(0.0); out.sun = float3(0.0); out.bits = 0u; out.sky = 0u;
    LiveGIPick pk = picks[slot * u.lamps.x + j];
    if (pk.index >= u.lamps.y) return out;
    uint3 dims = u.grid.dimsEnabled.xyz;
    uint3 c = uint3(idx % dims.x, (idx / dims.x) % dims.y, idx / (dims.x * dims.y));
    float3 P = u.grid.originSpacing.xyz + float3(c) * u.grid.originSpacing.w;
    float minD2 = 0.25 * u.grid.originSpacing.w * u.grid.originSpacing.w;
    float w; float3 dir;
    float3 term = liveGILampTerm(points[pk.index], P, minD2, 0xFFFFFFFFu, w, dir);
    if (w <= 0.0) return out;
    float dist = length(float3(points[pk.index].P) - P);
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);
    ray ry;
    ry.origin = P; ry.direction = dir;
    ry.min_distance = 1e-3; ry.max_distance = max(dist - 0.02, 2e-3);
    if (isect.intersect(ry, accel, u.masks.y).type != intersection_type::none) return out;
    float3 L = term * pk.scale;
    float luma = dot(L, float3(0.2126, 0.7152, 0.0722));
    if (u.trace.z > 0.0 && luma > u.trace.z) L *= u.trace.z / luma;
    out.rest = L;
    out.sun = dir;
    out.bits = 1u;
    return out;
}

/// Where a lamp's ray (o, d) lands and what leaves there, as lit point `tid`. `intensity · solid` is the flux the ray's
/// lamp sends, `m` its rays; `reach` the lamp's fall-off radius, measured from `from`.
static inline void liveGILampLands(instance_acceleration_structure accel, const device RTInstanceData* insts,
                                   const device float4* objNormal, uint4 masks, const device float2* objUV,
                                   const device float2* albedoUVScale, texture2d_array<float, access::sample> albedoAtlas,
                                   device LiveGILampPoint* lampPoints, uint tid,
                                   float3 origin, float3 d, float3 from, float radius, float soft, float3 flux, uint m)
{
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(false);
    ray ry;
    ry.origin = origin; ry.direction = d;
    ry.min_distance = kLiveGILampGap; ry.max_distance = radius;
    auto res = isect.intersect(ry, accel, masks.y);
    for (uint hop = 0u; hop < kLiveGILampHops; ++hop) {
        if (res.type == intersection_type::none) return;
        if (!secondaryGlowCounted(res.instance_id, insts)) break;
        if (hop + 1u == kLiveGILampHops) return;
        ry.min_distance = res.distance + 1e-3;
        res = isect.intersect(ry, accel, masks.y);
    }
    uint iid = res.instance_id, prim = res.primitive_id;
    float3 N = hitWorldNormal(iid, prim, insts, objNormal);
    if (dot(N, d) >= 0.0) return;                                     // a back face: nothing leaves toward the room
    uint bits = secondaryLayerBits(iid, insts);
    if (bits == 0xFFFFFFFFu || (bits & masks.x) == 0u) return;        // the yard: not a room's light

    SecondaryShadeParams p;
    p.albedoAtlasEnabled = masks.z;     p.objUVCount = masks.w;
    SecondaryScene sc;
    sc.insts = insts;                   sc.objNormal = objNormal;
    sc.objUV = objUV;                   sc.uvScale = albedoUVScale;
    SecondaryHit hit;
    hit.P = origin + d * res.distance;
    hit.N = N;
    hit.bary = res.triangle_barycentric_coord;
    hit.instanceID = iid; hit.primitiveID = prim;
    hit.muO = saturate(-dot(N, d));
    float3 A = secondaryAlbedo(hit, p, sc, albedoAtlas);
    // E·dA = I · window² · d²/(d² + r²) · dΩ — the cosine and the 1/d² of the irradiance are the patch's own area.
    float dist = distance(hit.P, from);
    float window = saturate(1.0 - pow(dist / radius, 4.0));
    float fall = window * window * (dist * dist) / max(dist * dist + soft * soft, 1e-4);
    float3 power = A * (1.0 / M_PI_F) * flux * (fall / float(m));
    LiveGILampPoint out;
    out.P = hit.P; out.N = N; out.power = power; out.shut = 0u;
    out.bits = bits & masks.x;
    out.luma = dot(power, float3(0.2126, 0.7152, 0.0722));
    lampPoints[tid] = out;
}

/// THE LAMPS' RAYS — one thread per ray, `lamps.z` per lamp (points first, then spots): where the lamp's
/// light lands and what leaves there. Directions follow the R2 sequence over updates, so a lamp's pool
/// is covered evenly in a few updates instead of at random. They ride the probes' own dispatch (the
/// threads past the last probe's): a traced pass costs 0.4–0.7 ms on an M1 Max just to start, whatever
/// it traces, and a pass of their own was most of what the lamps added. So the points a probe connects
/// to are the PREVIOUS update's — the lamps have not moved, or the grid would not be tracing.
static inline void liveGILampRay(instance_acceleration_structure accel, const device RTInstanceData* insts,
                                 const device float4* objNormal, LiveGIUpdateUniforms u,
                                 const device float2* objUV, const device float2* albedoUVScale,
                                 const device RTPointLight* pointLights, const device RTSpotLight* spotLights,
                                 const device float* spotProfiles, device LiveGILampPoint* lampPoints,
                                 texture2d_array<float, access::sample> albedoAtlas, uint tid)
{
    if (tid >= u.lamps.w) return;
    uint m = max(u.lamps.z, 1u);
    uint lamp = tid / m, k = tid % m;
    LiveGILampPoint out;
    out.P = float3(0.0); out.N = float3(0.0); out.power = float3(0.0); out.bits = 0u; out.luma = 0.0; out.shut = 0u;
    lampPoints[tid] = out;

    // A stratum per ray (k of m), walked by the R2 sequence over updates, offset per lamp.
    uint h = pcgHash(lamp * 0x9E3779B9u + 0x51u);
    float2 xi = fract(float2(float(h >> 8u), float(pcgHash(h) >> 8u)) * (1.0 / 16777216.0)
                      + float(u.update.w % 4096u) * float2(0.7548776662, 0.5698402910));
    xi.x = (float(k) + xi.x) / float(m);
    xi.y = fract(xi.y + float(k) * 0.6180339887);                    // each ray its own azimuth, not one meridian

    float3 origin, d, intensity; float radius, soft, solid;
    if (lamp < u.counts.x) {
        RTPointLight pl = pointLights[lamp];
        if (pl.giVisible == 0u) return;
        float z = 1.0 - 2.0 * xi.x, r = sqrt(max(0.0, 1.0 - z * z)), phi = 6.2831853 * xi.y;
        d = float3(r * cos(phi), z, r * sin(phi));
        origin = pl.position; intensity = pl.color; radius = pl.radius; soft = pl.softRadius;
        solid = 4.0 * M_PI_F;
    } else {
        RTSpotLight sl = spotLights[lamp - u.counts.x];
        if (sl.giVisible == 0u) return;
        float cosOuter = clamp(sl.outerCone, -1.0, 0.9999);
        float cosT = 1.0 - xi.x * (1.0 - cosOuter), sinT = sqrt(max(0.0, 1.0 - cosT * cosT)), phi = 6.2831853 * xi.y;
        float3 axis = normalize(sl.direction);
        float3 t = normalize(abs(axis.y) < 0.99 ? cross(axis, float3(0.0, 1.0, 0.0)) : cross(axis, float3(1.0, 0.0, 0.0)));
        float3 b = cross(axis, t);
        d = axis * cosT + (t * cos(phi) + b * sin(phi)) * sinT;
        float cone = smoothstep(sl.outerCone, sl.innerCone, cosT) * illumiSpotProfile(spotProfiles, sl.profileIndex, cosT);
        if (cone <= 0.0) return;
        origin = sl.position; intensity = sl.color * cone; radius = sl.radius; soft = sl.softRadius;
        solid = 2.0 * M_PI_F * (1.0 - cosOuter);
        // Its light leaves through its OPENING (the shade's rim, DH-1363), as the path lane's lamp sample
        // has it: a point on that disc, not the bulb behind it — from the bulb, a 55° cone behind a 45 mm
        // rim ends in the shade (measured on Daydream's 4000 Sunset: two fixtures lit nothing at all).
        if (sl.openingRadius > 0.0) {
            uint q = pcgHash(h ^ (u.update.w * 0x85EBCA6Bu + k * 0xC2B2AE35u));
            float rr = sl.openingRadius * sqrt(float(q >> 8u) * (1.0 / 16777216.0));
            float ph = 6.2831853 * float(pcgHash(q) >> 8u) * (1.0 / 16777216.0);
            origin += axis * max(sl.openingOffset, 0.0) + (t * cos(ph) + b * sin(ph)) * rr;
        }
    }
    if (radius <= kLiveGILampGap) return;
    liveGILampLands(accel, insts, objNormal, u.masks, objUV, albedoUVScale, albedoAtlas, lampPoints, tid,
                    origin, d, origin, radius, soft, intensity * solid, m);
}

/// A GLOWING RECTANGLE'S RAYS (Daydream DH-2111) — a closed curtain with the daylight behind it, a light strip. The deferred
/// pass lights a room with it directly; what comes back off the walls was in no list here, and a room behind closed
/// linen stood at half its light. Ray `k` of `m`: an even walk over the rectangle, the cosine law over the directions.
static inline void liveGIEmitterRay(instance_acceleration_structure accel, const device RTInstanceData* insts,
                                    const device float4* objNormal, uint4 masks, const device float2* objUV,
                                    const device float2* albedoUVScale, texture2d_array<float, access::sample> albedoAtlas,
                                    device LiveGILampPoint* lampPoints, uint tid, RTAreaLight al, uint emitter, uint k, uint m)
{
    float3 nL = cross(al.ex, al.ey);
    float len = length(nL);
    if (len < 1e-8 || al.radius <= kLiveGILampGap) return;
    nL /= len;
    uint h = pcgHash(emitter * 0x9E3779B9u + 0x7Fu);
    float2 off = float2(float(h >> 8u), float(pcgHash(h) >> 8u)) * (1.0 / 16777216.0);
    float2 q = fract(off + (float(k) + 0.5) * float2(0.7548776662, 0.5698402910)) * 2.0 - 1.0;
    float sides = 1.0;
    if (al.twoSided > 0.5) { sides = 2.0; if ((k & 1u) != 0u) nL = -nL; }
    float3 origin = al.center + al.ex * q.x + al.ey * q.y;
    float3 d = cosineSample(nL, (float(k) + 0.5) / float(m), fract(off.y + float(k) * 0.6180339887));
    // A rectangle of colour C lights like an emitter of radiance C / 2π (the scale of `ltcPolygonForm`): it sends π times that per m².
    liveGILampLands(accel, insts, objNormal, masks, objUV, albedoUVScale, albedoAtlas, lampPoints, tid,
                    origin, d, al.center, al.radius, 0.0, al.color * (0.5 * 4.0 * len * sides), m);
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
    const device LiveGILampPoint*          lampPoints    [[buffer(15)]],
    const device LiveGIPick*               picks         [[buffer(16)]],
    device LiveGILampPoint*                lampOut       [[buffer(17)]],
    texturecube<float, access::sample>     irrCube       [[texture(0)]],
    texture2d_array<float, access::sample> albedoAtlas   [[texture(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint rays = clamp(u.update.z, kLiveGIBins, kLiveGIMaxRays);
    uint per = rays + u.lamps.x;                                      // a probe's rays, then its connections
    if (tid >= u.update.y * per) {                                    // …and after the probes, the lamps' own rays
        liveGILampRay(accel, insts, objNormal, u, objUV, albedoUVScale, pointLights, spotLights, spotProfiles,
                      lampOut, albedoAtlas, tid - u.update.y * per);
        return;
    }
    uint slot = tid / per, i = tid % per;
    uint idx = liveGIProbeIndex(liveList, u, slot);
    if (i >= rays) {
        results[tid] = liveGIConnect(accel, u, probes, lampPoints, picks, idx, slot, i - rays);
        return;
    }
    bool traced = probes[idx].updates > 0.5;
    uint heat = traced ? probes[idx].heat : 0u;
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
    p.pointLightCount = 0u;             p.spotLightCount = 0u;        // a lamp's first bounce is `liveGIConnect`'s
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
    uint per = rays + u.lamps.x;
    uint idx = liveGIProbeIndex(liveList, u, slot);
    LiveGIProbe old = probes[idx];
    bool traced = old.updates > 0.5;
    uint heat = traced ? old.heat : 0u;
    uint hot = liveGIHotCount(heat);
    bool census = u.misc.y != 0u || !traced;

    // Rays per cell: its own, and its share of the extras.
    float perBin[16];
    for (uint b = 0u; b < kLiveGIBins; ++b) perBin[b] = 1.0;
    for (uint i = kLiveGIBins; i < rays; ++i) {
        uint b = liveGIRayBin(i, heat, hot);
        if (b < kLiveGIBins) perBin[b] += 1.0;
    }

    LiveGIFaces rest = liveGINoLight(), sunLight = liveGINoLight();
    uint back = 0u, escaped = 0u, escapedDown = 0u, skyAbove = 0u, sunny = 0u;
    uchar votes[32];
    for (uint b = 0u; b < 32u; ++b) votes[b] = uchar(0);
    for (uint i = 0u; i < rays; ++i) {
        uint bin = liveGIRayBin(i, heat, hot);
        if (bin >= kLiveGIBins) break;                                // no hot cell: no extras at all
        LiveGIRay r = results[slot * per + i];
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
        liveGIAddLight(rest, a, d);
        liveGIAddLight(sunLight, s, d);
        if (dot(s, float3(1.0)) > 0.0) sunny |= (1u << bin);
    }
    // The lamps' first bounce: each connection already carries its share of the sphere mean, and its direction.
    for (uint j = 0u; j < u.lamps.x; ++j) {
        LiveGIRay r = results[slot * per + rays + j];
        if (r.bits == 0u) continue;
        float3 a = float3(r.rest), d = float3(r.sun);
        liveGIAddLight(rest, a, d);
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
    uint oldMask = traced ? old.room : 0u;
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
    if (restart) for (uint k = 0u; k < 6u; ++k) oldSun.face[k] = half4(0.0h);
    float restMemory = max(1.0, float(u.misc.z)), sunMemory = max(1.0, float(u.misc.w));
    float nr = restart ? 0.0 : min(old.updates, restMemory);
    float ns = restart ? 0.0 : min(old.sunUpdates, sunMemory);
    float keepR = nr / (nr + 1.0), keepS = ns / (ns + 1.0);

    // The probe holds the total; what it held less the sun's old share is the rest's.
    LiveGISunPart sp;
    LiveGIProbe o;
    sp.spare = float4(0.0);
    for (uint k = 0u; k < 6u; ++k) {
        float3 was = float3(oldSun.face[k].xyz), now = mix(sunLight.face[k], was, keepS);
        sp.face[k] = liveGIPackFace(now);
        o.face[k] = liveGIPackFace(mix(rest.face[k], max(float3(old.face[k].xyz) - was, float3(0.0)), keepR) + now);
    }
    sunParts[idx] = sp;
    o.room = mask;
    o.heat = newHeat;
    o.updates = min(nr + 1.0, restMemory);
    o.sunUpdates = min(ns + 1.0, sunMemory);
    probes[idx] = o;
}

// ═════════════════════════════════════════════════════════════════════════════════════════════════════
// THE ONE-FRAME SOLVE (Daydream DH-1842) — the whole grid, complete, in the frame something changed.
//
// The update above spreads its rays over frames and averages them over time: the bounce ARRIVES. This
// solves the same field with no memory at all, so the picture a change leaves is there on the next frame
// and never moves again. What makes that affordable is that nothing is left to chance:
//
//   • WHAT A PROBE HOLDS is everything that reaches its point except the sun and the lamps seen directly
//     (the deferred pass lights a pixel with those, shadowed, itself): the sky and the sunlit yard through
//     every opening, the glow of emissive surfaces, and every bounce of all of it and of the sun and the
//     lamps. The window apertures the deferred pass used to add are therefore NOT added there any more
//     where a probe answers — a window's light is traced here, to the sky it actually shows.
//   • THE SPHERE RAYS ARE THE SAME FOR EVERY PROBE — fixed directions, so a neighbour's error is its own
//     and the field is smooth, not blotchy. They bring back what is low-frequency: the room's surfaces.
//   • AN OPENING IS SAMPLED, NOT FOUND. Each probe aims a fixed lattice of rays at its eight largest
//     apertures; a sphere ray that leaves through one of those is dropped (the path lane's own partition).
//   • THE SUN'S AND THE LAMPS' FIRST BOUNCE IS TRACED FROM THE LIGHT — rays through each opening along the
//     sun, rays out of each lamp — to lit points every probe of that room then sums.
//   • A LIT POINT IN ANOTHER ROOM COUNTS AS FAR AS THE PROBE SEES THAT ROOM (`liveGIRoomInView`): its own
//     room's points arrive whole; a neighbour's — through a doorway, across an open plan — in the share
//     of the probe's own rays that way that ended in that room. A wall passes none.
//   • THE LATER BOUNCES ARE ITERATED IN THE FRAME: a sphere ray's hit is recorded once, and each pass
//     re-reads the grid at those hits (no rays), one bounce per pass.

/// Mirror of Swift `IlluminatoramaLiveGISolveUniforms` (192 bytes).
struct LiveGISolveUniforms {
    LiveGIGrid grid;
    float4 sunDir;      // xyz = toward the sun; w = sky intensity
    float4 sunColor;    // rgb; w = scotopic desaturation
    float4 skyAmbient;  // rgb; w = max ray distance (m)
    uint4  counts;      // x = probes on the live list, y = sphere rays per probe (16·k), z = samples per aperture side (n: n² each), w = area lights
    uint4  lights;      // x = point lights, y = spot lights, z = rays per lamp, w = lamp rays
    uint4  points;      // x = lit points (lamp rays + glowing rectangles' + sun rays), y = sun rays per aperture side (n: n² each), z = sun rays, w = pass (0 = first arrival, ≥ 1 = a bounce)
    uint4  masks;       // x = interior layer mask, y = transport ray mask, z = albedo atlas on, w = objUV count
    float4 misc;        // x = diffuse roughness on, y = 1 ⇒ aperture samples on Fibonacci lattices (0 ⇒ the n × n grid), z = probes in the grid, w = parts left OUT (a diagnostic: 1 sphere rays' outdoors + glow, 2 aperture samples, 4 the sun's lit points, 8 the lamps', 16 the lit points of rooms a probe is not in, 32 what the yard keeps of the sky: it gets the whole dome, 64 what stands close before a sunlit point: nothing does, 128 the glowing rectangles' lit points, 256 the census's rule for a point on top of a room)
    uint4  stage;       // x = 0 every probe, 1 the open air's only, 2 the rooms' only (DH-1998: the open air is solved first, and lights the yard the rooms see); y = glowing rectangles, z = rays to each (DH-2111)
};

/// `LiveGIHit.bits` of a yard surface an open-air point's ray landed on: the open air's own light falls on it (DH-1998).
constant uint kLiveGIOpenAirHit = 0xFFFFFFFEu;
/// What a sphere ray found on a room's surface, kept for the bounce passes (32 bytes).
struct LiveGIHit {
    packed_float3 P;  uint bits;      // 0 ⇒ no room surface there
    packed_float3 N;  uint albedo;    // 10·10·10 bits
};
constant uint kLiveGIAperturesPerProbe = 8u;
/// Aperture samples per probe, in units of n² (`counts.z`), shared out by `liveGIApertureLattice`.
constant uint kLiveGIApertureBudget = 4u;

/// The samples aimed at a probe's m-th largest opening, and the step of their Fibonacci lattice.
static inline uint2 liveGIApertureLattice(uint n, uint m) {
    const uint z[8] = { 233u, 233u, 144u, 144u, 89u, 89u, 55u, 34u };  // n = 16: 1021 of 1024, the reference
    const uint a[8] = { 34u, 34u, 21u, 21u, 13u, 8u, 8u, 5u };         // n ≥ 6: 144
    const uint b[8] = { 21u, 21u, 13u, 13u, 8u, 8u, 8u, 8u };          // n = 5: 100
    const uint c[8] = { 13u, 13u, 8u, 8u, 8u, 5u, 5u, 3u };            // n = 4: 63 of 64
    const uint e[8] = { 8u, 8u, 5u, 5u, 3u, 3u, 2u, 2u };              // n ≤ 3: 36
    uint count = n >= 16u ? z[m] : n >= 6u ? a[m] : n == 5u ? b[m] : n == 4u ? c[m] : e[m];
    uint step = count == 233u ? 144u : count == 144u ? 89u : count == 89u ? 55u : count == 55u ? 34u : count == 34u ? 21u : count == 21u ? 13u : count == 13u ? 8u : count == 8u ? 5u : count == 5u ? 3u : count == 3u ? 2u : 1u;
    return uint2(count, step);
}

/// The sphere rays of a point in the open air (DH-2000). 32 save 3–4 ms a solve and leave the paving up to a quarter stop uneven.
constant uint kLiveGIOpenAirRays = 64u;

static inline uint liveGIPackAlbedo(float3 a) {
    uint3 q = uint3(saturate(a) * 1023.0 + 0.5);
    return q.x | (q.y << 10u) | (q.z << 20u);
}
static inline float3 liveGIUnpackAlbedo(uint v) {
    return float3(float(v & 1023u), float((v >> 10u) & 1023u), float((v >> 20u) & 1023u)) * (1.0 / 1023.0);
}
/// Sphere ray `i` of every probe: the first sixteen through their cells' centres (the census rays), the
/// rest at fixed R2 points of their cells.
static inline float3 liveGISolveDirection(uint i) {
    uint s = i / kLiveGIBins;
    float2 j = s == 0u ? float2(0.5) : fract(float2(0.5) + float(s) * float2(0.7548776662, 0.5698402910));
    return liveGIBinDirection(i % kLiveGIBins, j);
}
static inline uint3 liveGIProbeCell(LiveGIGrid g, uint idx) {
    uint3 d = max(g.dimsEnabled.xyz, uint3(1u));
    return uint3(idx % d.x, (idx / d.x) % d.y, idx / (d.x * d.y));
}
static inline float3 liveGIProbePoint(LiveGIGrid g, uint idx) {
    uint3 dims = g.dimsEnabled.xyz;
    uint3 c = uint3(idx % dims.x, (idx / dims.x) % dims.y, idx / (dims.x * dims.y));
    return g.originSpacing.xyz + float3(c) * g.originSpacing.w;
}
/// Is `X` in a room? Yes if the census put ANY corner of its lattice cell in one (kept in `heat`).
/// Any, not the nearest: beside a wall the nearest lattice point is often the one inside that wall,
/// which has no room, and a room's own corners then read as the outdoors. The price is a rim one cell
/// wide outside the house that reads as indoors (a surface there brings nothing back).
static inline bool liveGIInARoom(const device LiveGIProbe* probes, LiveGIGrid g, float3 X) {
    float3 c = (X - g.originSpacing.xyz) / g.originSpacing.w;
    int3 dims = int3(g.dimsEnabled.xyz);
    int3 i0 = int3(floor(c));
    for (int k = 0; k < 8; ++k) {
        int3 i = i0 + int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        if (any(i < int3(0)) || any(i >= dims)) continue;
        if (probes[uint(i.x) + uint(dims.x) * (uint(i.y) + uint(dims.y) * uint(i.z))].heat != 0u) return true;
    }
    return false;
}
/// Does a surface near `X`, met by a probe in the OPEN AIR, belong to the outdoors? The nearer points decide: a wall's
/// outer face has open-air points in front of it and room points a hand behind, and "any corner in a room"
/// (`liveGIInARoom`) called every outer wall and the deck along it indoors — black, seen from the yard (DH-2000).
static inline bool liveGIInTheOpen(const device LiveGIProbe* probes, LiveGIGrid g, float3 X) {
    float3 c = (X - g.originSpacing.xyz) / g.originSpacing.w;
    int3 dims = int3(g.dimsEnabled.xyz);
    float3 f = floor(c), t = c - f;
    float open = 0.0, roomed = 0.0;
    for (int k = 0; k < 8; ++k) {
        int3 o = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1), i = int3(f) + o;
        if (any(i < int3(0)) || any(i >= dims)) continue;
        float3 tw = mix(1.0 - t, t, float3(o));
        const device LiveGIProbe& p = probes[uint(i.x) + uint(dims.x) * (uint(i.y) + uint(dims.y) * uint(i.z))];
        if (p.heat != 0u) roomed += tw.x * tw.y * tw.z; else if (p.sunUpdates < 0.0) open += tw.x * tw.y * tw.z;
    }
    return open >= roomed;
}

/// An opening as a point sees it: its rectangle in a frame at the point, and the solid angle it fills (Ureña, Fajardo
/// & King 2013, "An area-preserving parametrization for spherical rectangles").
struct LiveGIOpeningView {
    float3 x, y, z;
    float x0, x1, y0, y1, z0, b0, b1, k, S;
};
static inline LiveGIOpeningView liveGIViewOpening(RTAreaLight al, float3 P) {
    LiveGIOpeningView v;
    float lx = max(length(al.ex), 1e-6), ly = max(length(al.ey), 1e-6);
    v.x = al.ex / lx; v.y = al.ey / ly; v.z = normalize(cross(v.x, v.y));
    float3 d = al.center - P;
    v.z0 = dot(d, v.z);
    if (v.z0 > 0.0) { v.z = -v.z; v.z0 = -v.z0; }
    v.z0 = min(v.z0, -1e-3);
    float cx = dot(d, v.x), cy = dot(d, v.y);
    v.x0 = cx - lx; v.x1 = cx + lx; v.y0 = cy - ly; v.y1 = cy + ly;
    float3 v00 = float3(v.x0, v.y0, v.z0), v01 = float3(v.x0, v.y1, v.z0);
    float3 v10 = float3(v.x1, v.y0, v.z0), v11 = float3(v.x1, v.y1, v.z0);
    float3 n0 = normalize(cross(v00, v10)), n1 = normalize(cross(v10, v11));
    float3 n2 = normalize(cross(v11, v01)), n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0)), g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0)), g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    v.b0 = n0.z; v.b1 = n2.z;
    v.k = 2.0 * M_PI_F - g2 - g3;
    v.S = max(g0 + g1 - v.k, 1e-6);
    return v;
}
/// The point of the opening at (u, w) of the unit square, even over what the viewer SEES of it.
static inline float3 liveGIOpeningPoint(LiveGIOpeningView v, float3 P, float2 uw) {
    float au = uw.x * v.S + v.k, sa = sin(au);
    float fu = (cos(au) * v.b0 - v.b1) / (abs(sa) < 1e-6 ? (sa < 0.0 ? -1e-6 : 1e-6) : sa);
    float cu = clamp((fu > 0.0 ? 1.0 : -1.0) * rsqrt(fu * fu + v.b0 * v.b0), -1.0, 1.0);
    float xu = clamp(-(cu * v.z0) / max(sqrt(max(1.0 - cu * cu, 0.0)), 1e-6), v.x0, v.x1);
    float d2 = xu * xu + v.z0 * v.z0, d = sqrt(d2);
    float h0 = v.y0 * rsqrt(d2 + v.y0 * v.y0), h1 = v.y1 * rsqrt(d2 + v.y1 * v.y1);
    float hv = h0 + uw.y * (h1 - h0), hv2 = hv * hv;
    float yv = hv2 < 1.0 - 1e-6 ? hv * d * rsqrt(1.0 - hv2) : v.y1;
    return P + v.x * xu + v.y * clamp(yv, v.y0, v.y1) + v.z * v.z0;
}

/// Distance along (o, d) to aperture `al`'s rectangle when the ray leaves its lit side through it, or −1
/// (`pathPortalCrossing`, the path lane's).
static inline float liveGIApertureCrossing(RTAreaLight al, float3 o, float3 d) {
    if (al.isAperture <= 0.5) return -1.0;
    float3 nL = cross(al.ex, al.ey);
    float nLlen = length(nL);
    if (nLlen < 1e-8) return -1.0;
    nL /= nLlen;
    float side = dot(nL, o - al.center);
    if (al.twoSided <= 0.5 && side <= 0.0) return -1.0;
    float denom = dot(d, nL);
    if (abs(denom) < 1e-6) return -1.0;
    float t = -side / denom;
    if (t <= 1e-4) return -1.0;
    float3 q = o + d * t - al.center;
    float a = dot(q, al.ex) / max(dot(al.ex, al.ex), 1e-12);
    float b = dot(q, al.ey) / max(dot(al.ey, al.ey), 1e-12);
    return (abs(a) <= 1.0 && abs(b) <= 1.0) ? t : -1.0;
}
static inline SecondaryShadeParams liveGIOutdoorParams(LiveGISolveUniforms u) {
    SecondaryShadeParams p;
    p.sunDir = u.sunDir.xyz;            p.sunSoftnessRad = 0.0;
    p.sunColor = u.sunColor.rgb;        p.skyIntensity = u.sunDir.w;
    p.skyAmbient = u.skyAmbient.rgb;    p.shadowRays = 1u;
    p.interiorMask = u.masks.x;
    p.interiorIBLUp = 1.0; p.interiorIBLSide = 1.0; p.interiorAmbient = 1.0;
    p.interiorIrrUp = float3(0.0);      p.interiorIrrW = 0.0;
    p.interiorIrrSide = float3(0.0);    p._padIrrS = 0.0;
    p.interiorIrrDown = float3(0.0);    p._padIrrD = 0.0;
    p.interiorRoomGains = nullptr;      p.interiorRoomGainEnabled = 0.0;
    p.diffuseRoughnessOn = u.misc.x;    p._padRoomGain1 = 0.0; p._padRoomGain2 = 0.0;
    p.albedoAtlasEnabled = u.masks.z;   p.objUVCount = u.masks.w;
    p.pointLightCount = u.lights.x;     p.spotLightCount = u.lights.y;
    p.areaLightCount = 0u;              p.areaShadowRays = 0u;
    p.occluderMask = u.masks.y;
    p.sunShadowProven = 0u;
    return p;
}
/// What a ray that has left the room brings back: the sky it reaches, or the yard surface it lands on
/// lit by its sun and its sky (`pathOutdoorFromResult`, the path lane's).
template <typename Isect, typename Res>
static inline float3 liveGIOutdoor(thread Isect& isect, instance_acceleration_structure accel, thread Res& res,
                                   float3 o, float3 d, LiveGISolveUniforms u, const device LiveGIProbe* probes, SecondaryScene sc,
                                   texture2d<float, access::sample> sky,
                                   texturecube<float, access::sample> irrCube,
                                   texture2d_array<float, access::sample> albedoAtlas, thread uint& seed)
{
    if (res.type == intersection_type::triangle) {
        SecondaryHit h;
        h.P = o + d * res.distance;
        h.N = hitWorldNormal(res.instance_id, res.primitive_id, sc.insts, sc.objNormal);
        if (dot(h.N, d) > 0.0) h.N = -h.N;
        h.bary = res.triangle_barycentric_coord;
        h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
        h.muO = saturate(-dot(h.N, d));
        // DH-1998 — under the sky it has, not the whole dome: read off the open air's own points, solved just before.
        // A place those points themselves see is lit in their bounce passes (`liveGIOpenAirHit`): here, its sun alone.
        // Past their reach the ground does see the open sky.
        if ((uint(u.misc.w) & 32u) == 0u && u.grid.params.z > 1.5 && liveGIOutdoorReach(u.grid, h.P, h.N) >= 0.5) {
            float4 away, over = u.stage.x == 2u ? liveGISampleOutdoorPair(probes, u.grid, h.P, h.N, h.N, h.N, &away) : float4(0.0);
            float3 share;
            return shadeSecondarySurface(isect, accel, h, liveGIOutdoorParams(u), sc, irrCube, albedoAtlas, seed, true,
                                         over.rgb * saturate(over.a * 2.0), share);
        }
        return shadeSecondarySurface(isect, accel, h, liveGIOutdoorParams(u), sc, irrCube, albedoAtlas, seed);
    }
    if (res.type != intersection_type::none) return float3(0.0);
    constexpr sampler skySamp(filter::linear, s_address::repeat, t_address::clamp_to_edge);
    float3 s = sky.sample(skySamp, dirToEquirectUV(d), level(0.0)).rgb;
    if (u.sunColor.w > 0.0) s = mix(s, float3(dot(s, float3(0.2126, 0.7152, 0.0722))), u.sunColor.w);
    return s * u.sunDir.w;
}

/// Does the ray (o, d) leave through one of the house's openings, from its room side, before `tHit`?
static inline bool liveGILeavesByAnOpening(const device RTAreaLight* areaLights, uint count, float3 o, float3 d, float tHit) {
    for (uint i = 0u; i < count; ++i) {
        float tc = liveGIApertureCrossing(areaLights[i], o, d);
        if (tc > 0.0 && tc < tHit) return true;
    }
    return false;
}

/// What a sphere ray that leaves through an opening NO sample is aimed at may count for: one ray stands for 1/H of
/// the sphere, and never for more than the opening itself shows the probe. 1 when it leaves through none.
static inline float liveGIUnaimedShare(const device RTAreaLight* areaLights, uint count, float3 o, float3 d, float tHit, uint H) {
    float tBest = tHit, share = 1.0;
    for (uint i = 0u; i < count; ++i) {
        RTAreaLight al = areaLights[i];
        float tc = liveGIApertureCrossing(al, o, d);
        if (tc <= 0.0 || tc >= tBest) continue;
        tBest = tc;
        float3 nL = cross(al.ex, al.ey), to = al.center - o;
        float area4 = 4.0 * length(nL), d2 = max(dot(to, to), 1e-4);
        float omega = area4 * abs(dot(normalize(nL), to)) * rsqrt(d2) / max(d2, area4);
        share = min(1.0, omega * float(H) / (4.0 * M_PI_F));
    }
    return share;
}

/// A ray has met the FRONT of something at `t`: was it on its way out through the inside of ANOTHER solid's face, at
/// that same spot? A picture hangs with its back flat on the wall, so from inside the wall the two are one distance
/// away and either may be the hit; when the picture's won, the points in the wall behind it read as standing in the
/// room, and being shut in there they put a dark rectangle on the wall around the picture — in some launches and not
/// in others (Daydream DH-1999). Culling tells the two apart; both senses are asked, for a mirrored instance.
/// Flush means touching AND parallel: one leaf of a houseplant behind another is neither, and the air among the
/// leaves is the room's.
static inline bool liveGIInsideFaceAt(instance_acceleration_structure accel, const device RTInstanceData* insts,
                                      const device float4* objNormal, float3 o, float3 d, float t, float3 N, uint iid, uint rayMask) {
    ray ry;
    float reach = 0.0015 / max(abs(dot(N, d)), 0.05);                 // a millimetre and a half either side, across the face
    ry.origin = o + d * max(t - reach, 0.0); ry.direction = d;
    ry.min_distance = 0.0; ry.max_distance = 2.0 * reach;
    intersector<triangle_data, instancing, curve_data> isect;
    isect.accept_any_intersection(false);
    for (uint k = 0u; k < 2u; ++k) {
        isect.set_triangle_cull_mode(k == 0u ? triangle_cull_mode::front : triangle_cull_mode::back);
        auto res = isect.intersect(ry, accel, rayMask);
        if (res.type == intersection_type::triangle && res.instance_id != iid
            && dot(hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal), N) < -0.9995) return true;
    }
    return false;
}

/// THE CENSUS — one thread per probe of the whole grid, when the rooms themselves may have changed: which
/// room a probe stands in (its sixteen centre rays vote), or none. Writes the masks only.
///
/// A ray that leaves through an opening from the room's side says nothing about whether the probe is
/// outdoors: only a probe that is indoors can send one. Counted as an escape, four of the eight downward
/// rays going out through a big window read as "no floor under it", and the probe was refused — and as the
/// grid owns the window's light indoors, the ceiling over it got neither: a dark diamond on 4000 Sunset's
/// kitchen ceiling (Danny, 2026-12-21).
kernel void illumi_live_gi_solve_census(
    instance_acceleration_structure        accel         [[buffer(0)]],
    const device RTInstanceData*           insts         [[buffer(1)]],
    const device float4*                   objNormal     [[buffer(2)]],
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    device LiveGIProbe*                    probes        [[buffer(4)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= uint(u.misc.z)) return;
    float3 P = liveGIProbePoint(u.grid, idx);
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(false);
    uint back = 0u, escaped = 0u, escapedDown = 0u, skyAbove = 0u, ownedAbove = 0u;
    uchar votes[32];
    for (uint b = 0u; b < 32u; ++b) votes[b] = uchar(0);
    for (uint i = 0u; i < kLiveGIBins; ++i) {
        ray ry;
        ry.origin = P; ry.direction = liveGISolveDirection(i);
        ry.min_distance = 1e-3; ry.max_distance = u.skyAmbient.w;
        auto res = isect.intersect(ry, accel, u.masks.y);
        if (res.type == intersection_type::none) {
            if (liveGILeavesByAnOpening(areaLights, u.counts.w, P, ry.direction, INFINITY)) continue;
            escaped++;
            if (i >= kLiveGIBins / 2u) escapedDown++; else skyAbove++;
            continue;
        }
        float3 N = hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal);
        if (dot(N, ry.direction) > 0.0
            || liveGIInsideFaceAt(accel, insts, objNormal, P, ry.direction, res.distance, N, res.instance_id, u.masks.y)) { back++; continue; }
        uint bits = secondaryLayerBits(res.instance_id, insts);
        if (bits == 0xFFFFFFFFu || (bits & u.masks.x) == 0u) {
            if (liveGILeavesByAnOpening(areaLights, u.counts.w, P, ry.direction, res.distance)) continue;
            escaped++;
            if (i >= kLiveGIBins / 2u) escapedDown++;
            continue;
        }
        uint m = bits & u.masks.x;
        if (i < kLiveGIBins / 2u) ownedAbove++;
        while (m != 0u) { uint b = uint(ctz(m)); m &= (m - 1u); votes[b] = uchar(min(255u, uint(votes[b]) + 1u)); }
    }
    uint mask = 0u;
    uint need = max(2u, kLiveGIBins / 3u);
    // Standing ON a room, not in it (Daydream DH-2112): over a wall's head or the edge of a ceiling slab all eight downward rays
    // meet the room's own bits, and trees and neighbours beside it keep the sky's share under a quarter. Such a point took the
    // yard's light and lit the tops of the walls inside. A room has something of its own above the point too; under the
    // invisible lid of a cut-away view it may not, but there no ray meets the sky or the inside of a roof either.
    bool above = ownedAbove == 0u && skyAbove + back > 0u && (uint(u.misc.w) & 256u) == 0u;
    if (!above && back * 5u <= kLiveGIBins * 2u && escaped * 5u < kLiveGIBins * 3u
        && escapedDown * 4u < kLiveGIBins && skyAbove * 4u < kLiveGIBins) {
        for (uint b = 0u; b < 32u; ++b) if (uint(votes[b]) >= need) mask |= (1u << b);
    }
    LiveGIProbe p = probes[idx];
    uint was = p.heat;
    // In the open air: in no room, buried in nothing, and the sky is in sight above (DH-2000).
    bool open = u.grid.params.z > 1.5 && mask == 0u && back * 5u <= kLiveGIBins * 2u && skyAbove > 0u;
    if (open ? p.sunUpdates >= 0.0 : (mask == 0u || (was & mask) == 0u)) {                           // out of a room, or into another: its light is not its own
        for (uint k = 0u; k < 6u; ++k) p.face[k] = half4(0.0h);
        p.updates = 0.0; p.sunUpdates = 0.0;
    }
    p.room = mask;
    p.heat = mask;
    if (open) p.sunUpdates = -1.0; else if (p.sunUpdates < 0.0) { p.sunUpdates = 0.0; }
    probes[idx] = p;
}

/// How far inside an opening's plane something hung before it may stand (metres).
constant float kLiveGICurtainGap = 0.5;

/// THE LIT POINTS — one thread per ray: the lamps' (`liveGILampRay`, with nothing left to the frame),
/// then the sun's through every aperture.
kernel void illumi_live_gi_solve_points(
    instance_acceleration_structure        accel         [[buffer(0)]],
    const device RTInstanceData*           insts         [[buffer(1)]],
    const device float4*                   objNormal     [[buffer(2)]],
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    const device float2*                   objUV         [[buffer(5)]],
    const device float2*                   albedoUVScale [[buffer(6)]],
    const device RTPointLight*             pointLights   [[buffer(7)]],
    const device RTSpotLight*              spotLights    [[buffer(8)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    const device float*                    spotProfiles  [[buffer(10)]],
    const device float*                    cloudShadow   [[buffer(11)]],
    device LiveGILampPoint*                litPoints     [[buffer(15)]],
    texture2d_array<float, access::sample> albedoAtlas   [[texture(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= u.points.x) return;
    if (tid < u.lights.w) {
        if ((uint(u.misc.w) & 8u) != 0u) { LiveGILampPoint z; z.P = float3(0.0); z.N = float3(0.0); z.power = float3(0.0); z.bits = 0u; z.luma = 0.0; z.shut = 0u; litPoints[tid] = z; return; }
        LiveGIUpdateUniforms lu;
        lu.grid = u.grid;
        lu.sunDir = float4(u.sunDir.xyz, 0.0);  lu.sunColor = float4(u.sunColor.rgb, 0.0);
        lu.counts = uint4(u.lights.x, u.lights.y, 0u, 0u);
        lu.update = uint4(0u);
        lu.trace = float4(u.skyAmbient.w, 0.0, 0.0, u.misc.x);
        lu.masks = u.masks;
        lu.misc = uint4(0u);
        lu.lamps = uint4(0u, 0u, u.lights.z, u.lights.w);
        liveGILampRay(accel, insts, objNormal, lu, objUV, albedoUVScale, pointLights, spotLights, spotProfiles,
                      litPoints, albedoAtlas, tid);
        return;
    }
    LiveGILampPoint out;
    out.P = float3(0.0); out.N = float3(0.0); out.power = float3(0.0); out.bits = 0u; out.luma = 0.0; out.shut = 0u;
    litPoints[tid] = out;
    uint glowRays = u.stage.y * u.stage.z;
    if (tid < u.lights.w + glowRays) {                                // the glowing rectangles, kept behind the openings
        uint g = (tid - u.lights.w) / u.stage.z;
        if ((uint(u.misc.w) & 128u) != 0u) return;
        liveGIEmitterRay(accel, insts, objNormal, u.masks, objUV, albedoUVScale, albedoAtlas, litPoints, tid,
                         areaLights[u.counts.w + g], g, (tid - u.lights.w) % u.stage.z, u.stage.z);
        return;
    }
    uint n = max(u.points.y, 1u), per = n * n;
    uint s = tid - u.lights.w - glowRays, ap = s / per, k = s % per;
    if (ap >= u.counts.w || (uint(u.misc.w) & 4u) != 0u) return;
    RTAreaLight al = areaLights[ap];
    if (al.isAperture <= 0.5) return;
    float3 nL = cross(al.ex, al.ey);
    float area4 = 4.0 * length(nL);
    if (area4 < 1e-6) return;
    nL = normalize(nL);
    float3 Ld = normalize(u.sunDir.xyz);
    float into = dot(nL, -Ld);                                        // the sun travels along −Ld, into the room along nL
    if (al.twoSided > 0.5) into = abs(into);
    if (into <= 1e-3 || dot(u.sunColor.rgb, float3(1.0)) <= 0.0) return;
    float2 q = (float2(float(k % n), float(k / n)) + 0.5) / float(n) * 2.0 - 1.0;
    float3 X = al.center + al.ex * q.x + al.ey * q.y;

    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    ray ry;
    ry.origin = X; ry.direction = Ld; ry.min_distance = 0.05; ry.max_distance = 1e4;
    isect.accept_any_intersection(true);
    if (isect.intersect(ry, accel, u.masks.y).type != intersection_type::none) return;   // the sun does not reach the opening here
    isect.accept_any_intersection(false);
    ry.direction = -Ld; ry.min_distance = 0.02; ry.max_distance = u.skyAmbient.w;
    auto res = isect.intersect(ry, accel, u.masks.y);
    if (res.type != intersection_type::triangle) return;
    uint iid = res.instance_id, prim = res.primitive_id;
    float3 N = hitWorldNormal(iid, prim, insts, objNormal);
    if (dot(N, Ld) <= 0.0) return;                                    // a back face
    uint bits = secondaryLayerBits(iid, insts);
    if (bits == 0xFFFFFFFFu || (bits & u.masks.x) == 0u) return;

    SecondaryShadeParams p = liveGIOutdoorParams(u);
    SecondaryScene sc;
    sc.insts = insts;                   sc.objNormal = objNormal;
    sc.objUV = objUV;                   sc.uvScale = albedoUVScale;
    SecondaryHit hit;
    hit.P = X - Ld * res.distance;
    hit.N = N;
    hit.bary = res.triangle_barycentric_coord;
    hit.instanceID = iid; hit.primitiveID = prim;
    hit.muO = saturate(dot(N, Ld));
    float3 A = secondaryAlbedo(hit, p, sc, albedoAtlas);
    float cloud = illumiCloudSunTransmittance(cloudShadow, hit.P, Ld);
    // The flux through this piece of the opening, sent on by the surface it lands on — less what the pane keeps, by the law an
    // export's sun obeys (`illumiSunThroughPanes`, DH-2068): a steep sun loses near half at the glass, and undimmed its
    // bounce lit the room that much too bright (Daydream DH-2114).
    float graze = 1.0 - saturate(into), g2 = graze * graze, pass = 0.96 * (1.0 - g2 * g2 * graze);
    float pane = al.apertureOpacity > 0.0 && (uint(u.misc.w) & 1024u) == 0u
               ? min((1.0 - saturate(al.apertureOpacity)) * pass * pass * (1.0 / 0.8478), 1.0) : 1.0;
    float3 power = A * (1.0 / M_PI_F) * u.sunColor.rgb * (pane * cloud * area4 * into / float(per));
    out.P = hit.P; out.N = N; out.power = power;
    out.bits = bits & u.masks.x;
    out.luma = dot(power, float3(0.2126, 0.7152, 0.0722));
    // DAYLIGHT CAUGHT BEHIND A CURTAIN (Daydream DH-2111). A room's lit points reach all its probes unshadowed, which
    // holds for a patch on the floor. A closed curtain is lit on its WINDOW side, and its folds turn that side to the
    // left and right: the wall the sunny fold faces was lit straight through the cloth, a blackout's as much as a
    // linen's. So a point close behind the opening asks, once, which ways out of it are shut.
    if (res.distance * into < kLiveGICurtainGap && (uint(u.misc.w) & 64u) == 0u) {
        isect.accept_any_intersection(true);
        ry.origin = hit.P + N * 0.002; ry.min_distance = 1e-3; ry.max_distance = 1.2 * kLiveGICurtainGap;
        for (uint c = 0u; c < 32u; ++c) {
            ry.direction = liveGIShutDirection(c, N);
            if (isect.intersect(ry, accel, u.masks.y).type != intersection_type::none) out.shut |= 1u << c;
        }
    }
    litPoints[tid] = out;
}

/// THE APERTURES A PROBE AIMS AT — one thread per probe: its eight largest, by the solid angle each shows it.
/// Eight, though a room rarely shows a probe more than four: the choice knows nothing of walls, so the big openings
/// of the rooms next door take places. With four, an opening the probe really saw was left to whichever single
/// sphere ray happened to leave through it — a sixty-fourth of the whole sphere at the sky's brightness, or
/// nothing — and one cell of a plain wall stood out as a pale block beside the next (Daydream DH-1996).
kernel void illumi_live_gi_solve_pick(
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    const device uint*                     liveList      [[buffer(12)]],
    device uint*                           picks         [[buffer(16)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= u.counts.x) return;
    float3 P = liveGIProbePoint(u.grid, liveList[slot]);
    uint best[kLiveGIAperturesPerProbe]; float bw[kLiveGIAperturesPerProbe];
    for (uint m = 0u; m < kLiveGIAperturesPerProbe; ++m) { best[m] = 0xFFFFFFFFu; bw[m] = 0.0; }
    float reach2 = u.skyAmbient.w * u.skyAmbient.w;
    for (uint i = 0u; i < u.counts.w; ++i) {
        RTAreaLight al = areaLights[i];
        if (al.isAperture <= 0.5) continue;
        float3 nL = cross(al.ex, al.ey);
        float area4 = 4.0 * length(nL);
        if (area4 < 1e-6) continue;
        nL = normalize(nL);
        float3 to = al.center - P;
        float side = -dot(nL, to);
        if (al.twoSided <= 0.5 && side <= 0.01) continue;
        float d2 = dot(to, to);
        if (d2 > reach2) continue;
        float w = area4 * max(abs(side) * rsqrt(max(d2, 1e-6)), 0.15) / max(d2, area4);
        if (w < 2e-4) continue;                                       // under a fifty-thousandth of the sphere: the sphere rays' job
        for (uint m = 0u; m < kLiveGIAperturesPerProbe; ++m) {
            if (w > bw[m]) {
                for (uint k = kLiveGIAperturesPerProbe - 1u; k > m; --k) { bw[k] = bw[k - 1u]; best[k] = best[k - 1u]; }
                bw[m] = w; best[m] = i;
                break;
            }
        }
    }
    for (uint m = 0u; m < kLiveGIAperturesPerProbe; ++m) picks[slot * kLiveGIAperturesPerProbe + m] = best[m];
}

/// THE RAYS — one thread per ray: a probe's sphere rays, then its aperture samples.
kernel void illumi_live_gi_solve_trace(
    instance_acceleration_structure        accel         [[buffer(0)]],
    const device RTInstanceData*           insts         [[buffer(1)]],
    const device float4*                   objNormal     [[buffer(2)]],
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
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
    const device uint*                     picks         [[buffer(16)]],
    device LiveGIHit*                      hits          [[buffer(17)]],
    texturecube<float, access::sample>     irrCube       [[texture(0)]],
    texture2d_array<float, access::sample> albedoAtlas   [[texture(1)]],
    texture2d<float, access::sample>       sky           [[texture(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint H = u.counts.y, n = max(u.counts.z, 1u), nn = n * n;
    uint per = H + kLiveGIApertureBudget * nn;
    if (tid >= u.counts.x * per) return;
    uint slot = tid / per, i = tid % per;
    uint idx = liveList[slot];
    if (u.stage.x != 0u && (u.stage.x == 1u) != (probes[idx].sunUpdates < 0.0)) return;               // the other stage's
    if (i >= min(H, kLiveGIOpenAirRays) && probes[idx].sunUpdates < 0.0) { results[tid].bits = 0u; return; }   // the open air looks through no window
    float3 P = liveGIProbePoint(u.grid, idx);
    uint seed = pcgHash(idx * 0x9E3779B9u ^ ((i + 1u) * 0x85EBCA6Bu));

    LiveGIRay out;
    out.rest = float3(0.0); out.sun = float3(0.0); out.bits = 0u; out.sky = 0u;
    SecondaryScene sc;
    sc.insts = insts;                   sc.objNormal = objNormal;
    sc.objUV = objUV;                   sc.uvScale = albedoUVScale;
    sc.pointLights = pointLights;       sc.spotLights = spotLights;
    sc.areaLights = areaLights;         sc.spotProfiles = spotProfiles;
    sc.cloudShadow = cloudShadow;
    sc.layerInsts = nullptr;            sc.layerCount = 0u;
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(false);
    ray ry;
    ry.origin = P; ry.min_distance = 1e-3;

    if (i >= H) {
        // ── an aperture sample: through the opening, to whatever is out there ──
        // Spread by the Fibonacci lattice (the shipped arm): the budget of 4·n² goes mostly to the openings that
        // show the probe the most, and every sample has its own height and its own width. On an n × n grid a rail,
        // a sill or a table edge across the view meets only n heights, so it was in or out for a third of the opening
        // at once, and probes half a metre apart disagreed — soft patches on a plain wall (Daydream DH-1993).
        uint j = i - H, m = j / nn, k = j % nn, count = nn, step = 0u;
        if (u.misc.y > 0.5) {
            m = 0u; k = j;
            uint2 lat = liveGIApertureLattice(n, 0u);
            while (k >= lat.x) {
                k -= lat.x;
                if (++m >= kLiveGIAperturesPerProbe) { results[tid] = out; return; }   // the budget's last few: no lattice point
                lat = liveGIApertureLattice(n, m);
            }
            count = lat.x; step = lat.y;
        }
        uint ap = picks[slot * kLiveGIAperturesPerProbe + m];
        if (ap >= u.counts.w || (uint(u.misc.w) & 2u) != 0u) { results[tid] = out; return; }
        RTAreaLight al = areaLights[ap];
        float2 q = (step != 0u ? (float2(float(k), float((k * step) % count)) + 0.5) / float(count)
                                   : (float2(float(k % n), float(k / n)) + 0.5) / float(n)) * 2.0 - 1.0;
        if (u.misc.y > 1.5) {                                          // neighbours read each other's: no two alike (below)
            uint3 c = liveGIProbeCell(u.grid, idx) & 1u;
            float s = float(c.x + 2u * c.y + 4u * c.z);
            q = fract(q * 0.5 + 0.5 + s * float2(0.7548777, 0.5698403)) * 2.0 - 1.0;
        }
        float3 toX = al.center + al.ex * q.x + al.ey * q.y - P;
        // DH-2003 — spread evenly over what the point SEES of the opening, not over the opening: beside a wide one
        // nearly all of the view is the metre nearest, and most of a hundred even samples went to the far end.
        if (u.misc.y > 1.5) {
            LiveGIOpeningView v = liveGIViewOpening(al, P);
            if (v.S > 0.01) toX = liveGIOpeningPoint(v, P, q * 0.5 + 0.5) - P;   // a far one: the two are the same, and floats run out
        }
        float dist = length(toX);
        float3 nL = cross(al.ex, al.ey);
        float3 d = toX / max(dist, 1e-6);
        float cosL = abs(dot(normalize(nL), d));
        if (dist < 1e-3 || cosL < 1e-3) { results[tid] = out; return; }
        out.sun = P + toX;                                             // the point on the opening
        out.bits = count;
        out.sky = ap;
        ry.direction = d; ry.max_distance = 1e4;
        auto res = isect.intersect(ry, accel, u.masks.y);
        if (res.type != intersection_type::none && res.distance < dist - 2e-3) { results[tid] = out; return; }   // something in the room is in the way
        float3 Lo = liveGIOutdoor(isect, accel, res, P, d, u, probes, sc, sky, irrCube, albedoAtlas, seed);
        out.rest = Lo * (1.0 - saturate(al.apertureOpacity));
        results[tid] = out;
        return;
    }

    // ── a sphere ray ──
    LiveGIHit hit;
    hit.P = float3(0.0); hit.N = float3(0.0); hit.bits = 0u; hit.albedo = 0u;
    hits[slot * H + i] = hit;
    float3 d = liveGISolveDirection(i);
    ry.direction = d; ry.max_distance = u.skyAmbient.w;
    bool inTheOpen = probes[idx].sunUpdates < 0.0;                    // this probe stands outside (DH-2000)
    auto res = isect.intersect(ry, accel, u.masks.y);
    // WHERE A RAY ENDS decides what it brings back, and "outdoors" is a place, not a kind of surface:
    //   • the sky, or a surface standing where no room is (the yard, a balcony open to the sky — whatever
    //     its rooms are called) ⇒ the outdoors, lit by its own sun and sky;
    //   • a surface in a room, owned by a room ⇒ recorded, for the bounce (and its glow, now);
    //   • a surface in a room that no room owns (the lid that stands for a hidden ceiling, trim nobody
    //     stamped) ⇒ nothing. Shaded as the outdoors, each of those poured sky into a sealed room.
    bool missed = res.type == intersection_type::none;
    uint iid = 0u, prim = 0u, bits = 0u;
    float3 hitN = float3(0.0);
    bool outdoors = missed;
    if (!missed) {
        iid = res.instance_id; prim = res.primitive_id;
        hitN = hitWorldNormal(iid, prim, insts, objNormal);
        if (dot(hitN, d) > 0.0) { out.bits = kLiveGIBackFace; results[tid] = out; return; }   // the inside of a solid
        bits = secondaryLayerBits(iid, insts);
        bits = bits == 0xFFFFFFFFu ? 0u : (bits & u.masks.x);
        float3 beside = P + d * res.distance + hitN * (0.6 * u.grid.originSpacing.w);
        outdoors = inTheOpen ? liveGIInTheOpen(probes, u.grid, beside) : !liveGIInARoom(probes, u.grid, beside);
        if (!outdoors && bits == 0u) { results[tid] = out; return; }
    }
    if (outdoors) {
        float tHit = missed ? INFINITY : res.distance;
        bool owned = false;                                           // an aimed-at aperture's samples cover that direction
        for (uint m = 0u; m < kLiveGIAperturesPerProbe && !owned && !inTheOpen; ++m) {
            uint ap = picks[slot * kLiveGIAperturesPerProbe + m];
            if (ap >= u.counts.w) continue;
            float tc = liveGIApertureCrossing(areaLights[ap], P, d);
            owned = tc > 0.0 && tc < tHit;
        }
        out.sky = missed ? 1u : 0u;
        if (!owned && (uint(u.misc.w) & 1u) == 0u) out.rest = liveGIOutdoor(isect, accel, res, P, d, u, probes, sc, sky, irrCube, albedoAtlas, seed)
                                                                * (inTheOpen ? 1.0 : liveGIUnaimedShare(areaLights, u.counts.w, P, d, tHit, H));
        results[tid] = out;
        if (missed || !inTheOpen || res.type != intersection_type::triangle || (uint(u.misc.w) & 33u) != 0u
            || liveGIOutdoorReach(u.grid, P + d * res.distance, hitN) < 0.5) return;
        bits = kLiveGIOpenAirHit;                                     // its sky and its bounce: the passes to come (DH-1998)
    }
    SecondaryShadeParams p = liveGIOutdoorParams(u);
    SecondaryHit h;
    h.P = P + d * res.distance;
    h.N = hitN;
    h.bary = res.triangle_barycentric_coord;
    h.instanceID = iid; h.primitiveID = prim;
    h.muO = saturate(-dot(hitN, d));
    float3 A = secondaryAlbedo(h, p, sc, albedoAtlas);
    if (p.diffuseRoughnessOn > 0.5) A *= secondaryEONRatio(A, iid, h.muO, insts);
    hit.P = h.P; hit.N = hitN; hit.bits = bits; hit.albedo = liveGIPackAlbedo(A);
    hits[slot * H + i] = hit;
    if (outdoors) return;
    if (!secondaryGlowCounted(iid, insts) && (uint(u.misc.w) & 1u) == 0u) out.rest = max(secondaryEmission(iid, insts), float3(0.0));   // a glow no lamp stands for
    out.bits = bits;
    results[tid] = out;
}

/// How much of room `roomBits` a probe has in view around direction `dir`, 0…1, read off where its own
/// sphere rays ended (`rayBits`: each ray's hit's room bits). The lit points of a room the probe is NOT
/// in are scaled by this: a doorway's or an open plan's light arrives in proportion to how much of that
/// room the probe can see that way, and a wall — which none of its rays pass — lets nothing through.
/// Bilinear over the four direction cells around `dir` (sectors wrap; bands do not), so it varies
/// smoothly from probe to probe. No rays of its own.
static inline float liveGIRoomInView(thread uint* rayBits, uint H, float3 dir, uint roomBits) {
    float zb = (1.0 - dir.y) * 2.0 - 0.5;                              // band coordinate, cell centres at integers
    float phi = atan2(dir.z, dir.x);
    float sb = (phi < 0.0 ? phi + 6.2831853 : phi) * (4.0 / 6.2831853) - 0.5;
    float z0 = floor(zb), s0 = floor(sb);
    float tz = zb - z0, ts = sb - s0;
    uint per = max(H / kLiveGIBins, 1u);
    float seen = 0.0;
    for (uint k = 0u; k < 4u; ++k) {
        float w = ((k & 1u) != 0u ? ts : 1.0 - ts) * ((k & 2u) != 0u ? tz : 1.0 - tz);
        if (w <= 0.0) continue;
        uint band = uint(clamp(int(z0) + int(k >> 1u), 0, 3));
        uint sector = uint((int(s0) + int(k & 1u) + 4) % 4);
        uint bin = (band << 2u) | sector, n = 0u;
        for (uint j = 0u; j < per; ++j) n += (rayBits[bin + kLiveGIBins * j] & roomBits) != 0u ? 1u : 0u;
        seen += w * float(n) / float(per);
    }
    return seen;
}

/// One aperture sample as a probe at `P` receives it — its own, or a neighbour's: what came through that point of the
/// opening, over the solid angle that piece of the opening shows `P`.
static inline void liveGIAddOpening(thread LiveGIFaces& s, LiveGIRay r, float3 P, RTAreaLight al) {
    float3 toX = float3(r.sun) - P, nL = cross(al.ex, al.ey);
    float d2 = max(dot(toX, toX), 1e-6), len = max(length(nL), 1e-8), piece = 4.0 * len / float(r.bits);
    float3 d = toX * rsqrt(d2);
    float omega = piece * abs(dot(nL / len, d)) / max(d2, piece);
    liveGIAddLight(s, float3(r.rest) * (omega * (1.0 / (4.0 * M_PI_F))), d);
}
/// The same for samples spread by solid angle (DH-2003): `from` took the sample, `v`/`P` receive it. Each counts by how
/// much of the receiver's view it stands for, held down where the receiver would have sampled more densely itself (the
/// balance heuristic over the two) — so a far neighbour's one sample beside a near point cannot speak for its whole view.
static inline void liveGIAddOpeningSeen(thread LiveGIFaces& light, thread LiveGIFaces& even, LiveGIRay r, float w,
                                        float3 P, float S, float3 from, float Sfrom, float3 nL) {
    float3 X = float3(r.sun), a = X - P, b = X - from;
    float a2 = max(dot(a, a), 1e-6), b2 = max(dot(b, b), 1e-6);
    float qa = abs(dot(nL, a)) * rsqrt(a2) / a2, qb = abs(dot(nL, b)) * rsqrt(b2) / b2;     // solid angle per area
    float pa = qa / S, pb = qb / Sfrom;
    float g = w * qa / max(pa + pb, 1e-9) / float(r.bits);
    float3 d = a * rsqrt(a2);
    liveGIAddLight(light, float3(r.rest) * g, d);
    liveGIAddLight(even, float3(g), d);
}
/// What a facing of direction `k` (0…5, the probe's order) at `P` receives from the whole of an evenly bright opening
/// (E/π, 0…1): Lambert's edge sum over its rectangle, cut at the facing's own horizon. Exact, at any distance.
static inline float liveGIOpeningSeen(RTAreaLight al, float3 P, uint k) {
    uint axis = k >> 1u;
    float sgn = (k & 1u) == 0u ? 1.0 : -1.0;
    float3 c = al.center - P;
    float3 v[4] = { c - al.ex - al.ey, c + al.ex - al.ey, c + al.ex + al.ey, c - al.ex + al.ey };
    float3 q[5]; uint n = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        float3 a = v[i], b = v[(i + 1u) & 3u];
        float ha = a[axis] * sgn, hb = b[axis] * sgn;
        if (ha > 0.0 && n < 5u) q[n++] = a;
        if ((ha > 0.0) != (hb > 0.0) && n < 5u) q[n++] = mix(a, b, ha / (ha - hb));
    }
    if (n < 3u) return 0.0;
    float sum = 0.0;
    for (uint i = 0u; i < n; ++i) {
        float3 a = normalize(q[i]), b = normalize(q[(i + 1u) % n]);
        float3 x = cross(a, b);
        float len = length(x);
        if (len > 1e-6) sum += atan2(len, dot(a, b)) * x[axis] / len;
    }
    return saturate(abs(sum) / (2.0 * M_PI_F));
}
/// The slot of probe `idx` in the solve's list (ascending), or 0xFFFFFFFF.
static inline uint liveGISlotOf(const device uint* liveList, uint count, uint idx) {
    uint lo = 0u, hi = count;
    while (lo < hi) { uint mid = (lo + hi) >> 1u; if (liveList[mid] < idx) lo = mid + 1u; else hi = mid; }
    return lo < count && liveList[lo] == idx ? lo : 0xFFFFFFFFu;
}

/// THE GATHER — one thread per probe. Pass 0: what arrives first (the openings, the glow, the lit points)
/// and, on a census, the room. Pass ≥ 1: that, plus the grid's own light leaving every recorded hit — one
/// more bounce per pass. Reads `probesIn`, writes `probesOut` (the host alternates them).
kernel void illumi_live_gi_solve_gather(
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    const device LiveGIProbe*              probesIn      [[buffer(4)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    const device uint*                     liveList      [[buffer(12)]],
    const device LiveGIRay*                results       [[buffer(13)]],
    device LiveGIProbe*                    probesOut     [[buffer(14)]],
    const device LiveGILampPoint*          litPoints     [[buffer(15)]],
    const device uint*                     picks         [[buffer(16)]],
    const device LiveGIHit*                hits          [[buffer(17)]],
    device LiveGISunPart*                  base          [[buffer(18)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= u.counts.x) return;
    uint H = u.counts.y, n = max(u.counts.z, 1u), nn = n * n;
    uint per = H + kLiveGIApertureBudget * nn;
    uint idx = liveList[slot];
    float3 P = liveGIProbePoint(u.grid, idx);
    LiveGIProbe old = probesIn[idx];
    uint roomed = old.heat;                          // the census's answer
    bool outside = old.sunUpdates < 0.0;                // …or the open air (DH-2000)
    if (u.stage.x != 0u && (u.stage.x == 1u) != outside) {                                            // the other stage's
        if (u.points.w != 0u) probesOut[idx] = old;                   // (a bounce pass writes the other copy: carry it over)
        return;
    }
    uint sphere = outside ? min(H, kLiveGIOpenAirRays) : H;
    float inv = 1.0 / float(sphere);
    LiveGIFaces sum = liveGINoLight();
    uint mask;

    if (u.points.w == 0u) {
        uint back = 0u;
        uint rayBits[kLiveGIMaxRays];
        for (uint i = 0u; i < kLiveGIMaxRays; ++i) rayBits[i] = 0u;
        for (uint i = 0u; i < sphere; ++i) {
            LiveGIRay r = results[slot * per + i];
            if (r.bits == kLiveGIBackFace) { if (i < kLiveGIBins) back++; continue; }
            rayBits[i] = r.bits;
            float3 d = liveGISolveDirection(i);
            float3 a = float3(r.rest) * inv;
            liveGIAddLight(sum, a, d);
        }
        // THE OPENINGS, through the neighbours' samples as well as its own (Daydream DH-1996). A few dozen rays per
        // opening leave each probe an error of its own — a chair, a post or the edge of the sunlit deck caught by one
        // more ray or one fewer — and beside the next probe's it is a soft patch on a plain wall. What stands in the
        // opening's light barely changes over half a metre; what does change is how the opening faces the probe, and
        // that is worked out here exactly, for this probe, at every sample. The eight shifts of the lattice alternate
        // over the grid, and the 1-2-1 weights give each shift an eighth: every probe answers with all eight.
        bool share = u.misc.y > 1.5;
        int3 cell = int3(liveGIProbeCell(u.grid, idx)), dims = int3(u.grid.dimsEnabled.xyz);
        LiveGIFaces open[kLiveGIAperturesPerProbe], even[kLiveGIAperturesPerProbe];   // the light; the same samples, evenly bright
        float openW[kLiveGIAperturesPerProbe];
        uint mine[kLiveGIAperturesPerProbe];
        float seenHere[kLiveGIAperturesPerProbe];                      // the solid angle each fills from here
        for (uint m = 0u; m < kLiveGIAperturesPerProbe; ++m) {
            open[m] = liveGINoLight(); even[m] = liveGINoLight(); openW[m] = 0.0; mine[m] = picks[slot * kLiveGIAperturesPerProbe + m];
            seenHere[m] = mine[m] < u.counts.w ? liveGIViewOpening(areaLights[mine[m]], P).S : 1.0;
        }
        for (uint k = 0u; k < 27u && !outside; ++k) {
            int3 o = int3(int(k % 3u), int((k / 3u) % 3u), int(k / 9u)) - 1;
            bool self = all(o == 0);
            if (!self && !share) continue;
            uint from = slot;
            if (!self) {
                int3 c = cell + o;
                if (any(c < 0) || any(c >= dims)) continue;
                uint at = uint(c.x) + uint(dims.x) * (uint(c.y) + uint(dims.y) * uint(c.z));
                if ((probesIn[at].heat & roomed) == 0u) continue;       // another room's, or nobody's
                from = liveGISlotOf(liveList, u.counts.x, at);
                if (from == 0xFFFFFFFFu) continue;
                uint inside = 0u;
                for (uint i = 0u; i < kLiveGIBins; ++i) inside += results[from * per + i].bits == kLiveGIBackFace ? 1u : 0u;
                if (inside * 5u > kLiveGIBins * 2u) continue;           // buried since the census
            }
            float w = float((2 - abs(o.x)) * (2 - abs(o.y)) * (2 - abs(o.z)));
            uint m = kLiveGIAperturesPerProbe, last = 0xFFFFFFFFu;
            float3 Pfrom = P + float3(o) * u.grid.originSpacing.w, faceN = float3(0.0, 1.0, 0.0);
            float seenThere = 1.0;
            for (uint j = 0u; j < kLiveGIApertureBudget * nn; ++j) {
                LiveGIRay r = results[from * per + H + j];
                if (r.bits == 0u) continue;
                if (r.sky != last) {                                   // the next opening: which of this probe's is it?
                    last = r.sky; m = 0u;
                    while (m < kLiveGIAperturesPerProbe && mine[m] != last) ++m;
                    if (m < kLiveGIAperturesPerProbe) {
                        openW[m] += w;
                        RTAreaLight al = areaLights[last];
                        faceN = normalize(cross(al.ex, al.ey));
                        seenThere = self ? seenHere[m] : liveGIViewOpening(al, Pfrom).S;
                    }
                }
                if (m >= kLiveGIAperturesPerProbe) continue;
                if (share) { liveGIAddOpeningSeen(open[m], even[m], r, w, P, seenHere[m], Pfrom, seenThere, faceN); continue; }
                r.rest = packed_float3(float3(r.rest) * w);
                liveGIAddOpening(open[m], r, P, areaLights[last]);
            }
        }
        for (uint m = 0u; m < kLiveGIAperturesPerProbe; ++m) {
            if (openW[m] <= 0.0) continue;
            // The samples say how bright the opening is; how much of it a facing sees is known exactly (DH-2003). A point a
            // hand from a wide opening has most of its light from the hand's breadth beside it, which a hundred samples
            // spread over the whole opening step over: it answered with a fifth of its light, its neighbours with theirs.
            for (uint k = 0u; k < 6u; ++k) {
                float got = even[m].face[k].x;
                if (share && got > 1e-6) sum.face[k] += open[m].face[k] * (liveGIOpeningSeen(areaLights[mine[m]], P, k) / got);
                else sum.face[k] += open[m].face[k] / openW[m];
            }
        }
        // Buried since the census (a sofa set down on it): its rays strike back faces, and it lights nothing.
        mask = back * 5u > kLiveGIBins * 2u ? 0u : roomed;
        if (back * 5u > kLiveGIBins * 2u) outside = false;
        float minD2 = 0.25 * u.grid.originSpacing.w * u.grid.originSpacing.w;
        for (uint v = 0u; v < u.points.x && mask != 0u; ++v) {
            LiveGILampPoint lp = litPoints[v];
            bool away = (lp.bits & mask) == 0u;                       // in a room this probe is not in
            if (away && (uint(u.misc.w) & 16u) != 0u) continue;
            float w; float3 dir;
            float3 a = liveGILampTerm(lp, P, minD2, mask, w, dir) * (1.0 / (4.0 * M_PI_F));
            if (w <= 0.0) continue;
            if (away) {
                float seen = liveGIRoomInView(rayBits, H, dir, lp.bits);
                if (seen <= 0.0) continue;
                a *= seen;
            }
            liveGIAddLight(sum, a, dir);
        }
        LiveGISunPart b;
        for (uint k = 0u; k < 6u; ++k) b.face[k] = liveGIPackFace(sum.face[k]);
        b.spare = float4(0.0);
        base[idx] = b;
    } else {
        mask = old.room;
        LiveGISunPart b = base[idx];
        for (uint k = 0u; k < 6u; ++k) sum.face[k] = float3(b.face[k].xyz);
        LiveGIGrid g = u.grid;
        g.params.y = 0.5;
        for (uint i = 0u; i < sphere && (mask != 0u || outside); ++i) {
            LiveGIHit h = hits[slot * H + i];
            if (h.bits == 0u) continue;
            float4 gi, away;
            if (h.bits == kLiveGIOpenAirHit) {
                gi = liveGISampleOutdoorPair(probesIn, g, float3(h.P), float3(h.N), float3(h.N), float3(h.N), &away);
                gi.a = saturate(gi.a * 2.0);
            } else gi = liveGISample(probesIn, g, float3(h.P), float3(h.N), h.bits);
            float3 d = liveGISolveDirection(i);
            float3 a = liveGIUnpackAlbedo(h.albedo) * gi.rgb * (gi.a * inv);
            liveGIAddLight(sum, a, d);
        }
    }
    LiveGIProbe o;
    for (uint k = 0u; k < 6u; ++k) o.face[k] = mask == 0u && !outside ? half4(0.0h) : liveGIPackFace(sum.face[k]);
    o.room = mask;
    o.heat = roomed;
    o.updates = 1024.0;                                               // solved: readable at once
    o.sunUpdates = outside ? -1.0 : 0.0;
    probesOut[idx] = o;
}

/// Daydream DH-2114 — THE SUN PATCHES A SURFACE STANDS CLOSE TO (IlluminatoramaLiveGI.h): each opening's sunlit points, gathered into the lit
/// shape they sample, one per flat surface (two at most: a floor and the wall it meets). One thread, after the points.
kernel void illumi_live_gi_solve_near_patches(
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    device LiveGIProbe*                    probes        [[buffer(4)]],
    const device RTAreaLight*              areaLights    [[buffer(9)]],
    const device LiveGILampPoint*          litPoints     [[buffer(15)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    device LiveGINear& near = *(device LiveGINear*)(probes + 2u * uint(u.misc.z));
    near.count = 0u;
    if ((uint(u.misc.w) & 512u) != 0u || u.points.z == 0u) return;
    uint n = min(max(u.points.y, 1u), 8u), per = n * n, from = u.lights.w + u.stage.y * u.stage.z, made = 0u;
    float3 Ld = normalize(u.sunDir.xyz);
    for (uint ap = 0u; ap < u.counts.w; ++ap) {
        RTAreaLight al = areaLights[ap];
        uint source = from + ap * per;
        uint2 left = uint2(0u);
        for (uint k = 0u; k < per; ++k) {
            LiveGILampPoint v = litPoints[source + k];
            if (liveGIPointIsNear(v.bits, v.shut, float3(v.N))) left[k >> 5u] |= 1u << (k & 31u);
        }
        for (uint turn = 0u; turn < 2u && made < kLiveGINearPatches; ++turn) {
            // The surface most of what is left lies on.
            uint2 best = uint2(0u); uint most = 2u, lead = 0u;
            for (uint k = 0u; k < per; ++k) {
                if ((left[k >> 5u] & (1u << (k & 31u))) == 0u) continue;
                float3 P0 = float3(litPoints[source + k].P), N0 = float3(litPoints[source + k].N);
                uint2 on = uint2(0u); uint c = 0u;
                for (uint j = 0u; j < per; ++j) {
                    if ((left[j >> 5u] & (1u << (j & 31u))) == 0u) continue;
                    if (abs(dot(float3(litPoints[source + j].P) - P0, N0)) > 0.02 || dot(float3(litPoints[source + j].N), N0) < 0.98) continue;
                    on[j >> 5u] |= 1u << (j & 31u); ++c;
                }
                if (c > most) { most = c; best = on; lead = k; }
            }
            if (all(best == 0u)) break;
            left &= ~best;
            // The part of the opening those points stand for, laid along the sun on their surface.
            float3 N = float3(litPoints[source + lead].N), P0 = float3(litPoints[source + lead].P), power = float3(0.0);
            float2 q0 = float2(1.0), q1 = float2(-1.0);
            LiveGINearPatch q;
            q.bits = 0u;
            for (uint k = 0u; k < per; ++k) {
                if ((best[k >> 5u] & (1u << (k & 31u))) == 0u) continue;
                float2 at = (float2(float(k % n), float(k / n)) + 0.5) / float(n) * 2.0 - 1.0;
                q0 = min(q0, at - 1.0 / float(n)); q1 = max(q1, at + 1.0 / float(n));
                power += float3(litPoints[source + k].power); q.bits |= litPoints[source + k].bits;
            }
            float slant = max(dot(N, Ld), 0.02);
            float3 X = al.center + al.ex * (0.5 * (q0.x + q1.x)) + al.ey * (0.5 * (q0.y + q1.y));
            X -= Ld * (dot(X - P0, N) / slant);
            float3 a = al.ex * (0.5 * (q1.x - q0.x)), b = al.ey * (0.5 * (q1.y - q0.y));
            a -= Ld * (dot(a, N) / slant); b -= Ld * (dot(b, N) / slant);
            float area = 4.0 * length(cross(a, b));
            if (area < 1e-5) continue;
            float3 reach = abs(a) + abs(b);
            q.center = X; q.ex = a; q.ey = b; q.N = N; q.radiance = power / area;
            q.lo = X - reach; q.hi = X + reach; q.source = source; q.points = best;
            q.spare0 = q.spare1 = q.spare2 = q.spare3 = q.spare4 = 0.0; q.spare5 = uint2(0u);
            near.patches[made++] = q;
        }
        if (made >= kLiveGINearPatches) break;
    }
    near.count = made;
}

/// …and what each probe has of its light from those patches at close quarters, in the same six facings, TAKEN OUT of it: a surface asks
/// the patch itself (`liveGINearSun`). What was taken stays beside the probe, with (`room`) which patches reach into the cell it is
/// the first corner of. One thread per probe of the grid, the last thing a solve does.
kernel void illumi_live_gi_solve_near_probes(
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    device LiveGIProbe*                    probes        [[buffer(4)]],
    const device LiveGILampPoint*          litPoints     [[buffer(15)]],
    uint idx [[thread_position_in_grid]])
{
    uint count = uint(u.misc.z);
    if (idx >= count) return;
    const device LiveGINear& near = *(const device LiveGINear*)(probes + 2u * count);
    LiveGIProbe p = probes[idx];
    LiveGIFaces sum = liveGINoLight();
    float3 P = liveGIProbePoint(u.grid, idx);
    uint per = max(u.points.y, 1u) * max(u.points.y, 1u);
    float minD2 = 0.25 * u.grid.originSpacing.w * u.grid.originSpacing.w;
    for (uint m = 0u; m < near.count && p.room != 0u; ++m) {
        LiveGINearPatch q = near.patches[m];
        float share = liveGINearShare(liveGIBoxDistance(q.lo, q.hi, P));
        if ((q.bits & p.room) == 0u || share <= 0.0) continue;
        for (uint k = 0u; k < per; ++k) {
            if ((q.points[k >> 5u] & (1u << (k & 31u))) == 0u) continue;
            LiveGILampPoint v = litPoints[q.source + k];
            if ((v.bits & p.room) == 0u) continue;
            float w; float3 dir;
            float3 a = liveGILampTerm(v, P, minD2, p.room, w, dir) * (1.0 / (4.0 * M_PI_F));
            if (w > 0.0) liveGIAddLight(sum, a * share, dir);
        }
    }
    LiveGIProbe part = p;
    for (uint k = 0u; k < 6u; ++k) {
        half3 out = min(half3(liveGIPackFace(sum.face[k]).xyz), p.face[k].xyz);
        part.face[k] = half4(out, 0.0h);
        p.face[k].xyz -= out;
    }
    // The cell, wider by what a lookup steps off its surface; the outermost ones speak for what lies past the grid too.
    float s = u.grid.originSpacing.w;
    int3 c = int3(liveGIProbeCell(u.grid, idx)), last = int3(u.grid.dimsEnabled.xyz) - 1;
    float3 lo = P - s * select(float3(0.06), float3(1.0), c == 0), hi = P + s * select(float3(1.06), float3(2.0), c == last);
    part.room = 0u;
    for (uint m = 0u; m < near.count; ++m) {
        LiveGINearPatch q = near.patches[m];
        if (length(max(max(float3(q.lo) - hi, lo - float3(q.hi)), float3(0.0))) < kLiveGINearReach) part.room |= 1u << m;
    }
    probes[count + idx] = part;
    probes[idx] = p;
}

/// Daydream DH-2009 — which corners of each open-air lattice cell are open air (bit i: x, y, z = the bits of i), kept in
/// the cell's first point for `liveGIOpenAirReflection`. The last thing a solve does; one thread per probe of the grid.
kernel void illumi_live_gi_solve_cells(
    constant LiveGISolveUniforms&          u             [[buffer(3)]],
    device LiveGIProbe*                    probes        [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= uint(u.misc.z)) return;
    int3 c = int3(liveGIProbeCell(u.grid, idx)), dims = int3(u.grid.dimsEnabled.xyz);
    if (any(c % kLiveGIOutdoorStep != 0)) return;
    uint corners = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        int3 k = c + int3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u) * kLiveGIOutdoorStep;
        if (any(k >= dims)) continue;
        const device LiveGIProbe& p = probes[uint(k.x) + uint(dims.x) * (uint(k.y) + uint(dims.y) * uint(k.z))];
        if (p.sunUpdates < 0.0 && p.updates >= 0.5) corners |= 1u << i;
    }
    probes[idx].face[0].w = half(corners);
}

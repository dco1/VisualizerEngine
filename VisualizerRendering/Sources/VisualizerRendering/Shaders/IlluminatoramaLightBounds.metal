// IlluminatoramaLightBounds.metal — tiled light masks for the deferred lighting kernel (Daydream DH-1625).
//
// `illumi_lighting` walks every point, spot and area light for every pixel. Each light has an exact reach —
// outside it the light contributes exactly 0 — but finding that out costs the pixel a distance (and for a cone a
// normalise, a dot and a smoothstep) per light. On 4000 Sunset (34 cones, 21 points, 17 portals) those loops were
// 4.0 ms of a 5.2 ms orbit lighting pass and ~15 ms of a 21 ms settled one, though a pixel is lit by a handful.
//
// `illumi_light_tiles` runs once per frame, one thread per 16 × 16 pixel TILE. It reads the tile's depth range
// from the G-buffer, unprojects the tile's slab of the view frustum to a world box (the eight corners, through the
// same `invViewProjection` the lighting kernel rebuilds positions with), and tests every light's reach against
// it; the lights that can touch the box get a bit in the tile's mask (IlluminatoramaLightTiles.h). The lighting
// kernel then tests ONE BIT per light instead of the light. Every test is conservative, so the picture is
// unchanged — a light is dropped only where the lighting kernel would have computed exactly 0 for every surface
// in the tile:
//   point  — ball `radius`:                `if (dist > pl.radius) continue`
//   area   — ball `radius` about the centre (`evalAreaLight`: `dist > al.radius → 0`), and for a one-sided light
//            the half-space in front of it  (`!twoSided && facing <= 0 → 0`)
//   spot   — (a) the ball `radius` about the apex and about the opening disc's centre (the two laws' ranges);
//            (b) the cone, from a VIRTUAL apex far enough behind both the apex and the opening disc that one cone
//            of the same half-angle contains the apex law's cone and every disc tap's cone (back by r/tan θ from
//            the disc), tested against the tile box's bounding sphere. Skipped for half-angles ≥ ~87°.
// A tile with no geometry (all sky) gets an empty mask. `enabled == 0` writes all-ones (the A/B lever).
#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaLightTiles.h"
using namespace metal;

/// Squared distance from `p` to the box [lo, hi] (0 inside).
static inline float lightTileDist2(float3 p, float3 lo, float3 hi) {
    float3 d = max(max(lo - p, p - hi), 0.0);
    return dot(d, d);
}

/// Whether light `i` (points, then spots, then areas) can light any surface in the tile's box; `lampNear` takes how near a spot's opening is.
static inline bool lightTileReach(uint i, uint nP, uint nS, constant FrameUniforms& frame, const device PointLight* pointLights,
                                  const device SpotLight* spotLights, const device AreaLight* areaLights, uint enabled,
                                  float3 lo, float3 hi, float3 bc, float br, uint tileLayers, uint roomLayers, thread uint& lampNear) {
    bool reach;
    if (i < nP) {
        float r = pointLights[i].radius;
        reach = !(lightTileDist2(pointLights[i].position, lo, hi) > r * r);
        // (a SHADOWED point light ignores the layers in the lighting kernel: so here)
        if (pointLights[i].castsShadow == 0u && (pointLights[i].layerMask & tileLayers) == 0u) reach = false;
    } else if (i < nP + nS) {
        uint s = i - nP;
        float3 pos = spotLights[s].position, d = spotLights[s].direction;
        float  R = spotLights[s].radius, off = spotLights[s].openingOffset;
        float  ro = max(spotLights[s].openingRadius, 0.0), oc = spotLights[s].outerCone;
        float  dl = length(d);
        float3 ax = dl > 1e-6 ? d / dl : float3(0.0, -1.0, 0.0);
        float3 c = pos + ax * off;   // the opening disc's centre (the disc law's range origin)
        // (a) range: inside the apex law's ball OR the disc law's.
        reach = !(lightTileDist2(pos, lo, hi) > R * R) || !(lightTileDist2(c, lo, hi) > R * R);
        if ((spotLights[s].layerMask & tileLayers) == 0u) reach = false;
        // (b) cone, where the angle bounds anything.
        if (reach && dl > 1e-6 && oc > 0.05 && oc < 0.99999) {
            float sn = sqrt(max(1.0 - oc * oc, 0.0));
            float3 apex = pos + ax * (min(off, 0.0) - ro * oc / sn);
            float3 v = bc - apex;
            float  along = dot(v, ax);
            float  lateral = sqrt(max(dot(v, v) - along * along, 0.0));
            // Signed distance from the box's centre to the cone's surface (positive outside); also behind
            // the apex, where the nearest point is the apex itself.
            float  outside = lateral * oc - along * sn;
            if (outside > br && (along > 0.0 || dot(v, v) > br * br)) reach = false;
        }
        if (reach && ro > 0.0) {
            float d2 = lightTileDist2(c, lo, hi), r2 = ro * ro;
            if (d2 < 100.0 * r2)      lampNear = kLightTileLampNear;
            else if (d2 < 400.0 * r2) lampNear = max(lampNear, kLightTileLampRim);
        }
    } else {
        uint a = i - nP - nS;
        float3 c = areaLights[a].center;
        float  r = areaLights[a].radius;
        reach = !(lightTileDist2(c, lo, hi) > r * r);
        uint layers = areaLights[a].roomOnly > 0.5 ? roomLayers : tileLayers;   // Daydream DH-2040
        if ((areaLights[a].layerMask & layers) == 0u) reach = false;
        // Bit 2 of `enabled`: the bounced-light grid answers for the windows on every indoor pixel (`gridOwnsApertures`
        // in the lighting kernel), so on a tile with nothing else in it they are no lights at all (Daydream DH-2027).
        if ((enabled & 4u) != 0u && areaLights[a].isAperture > 0.5 && frame.interiorMask != 0u
            && (layers & ~frame.interiorMask) == 0u) reach = false;
        if (reach && areaLights[a].twoSided <= 0.5) {
            float3 nL = cross(areaLights[a].ex, areaLights[a].ey);
            float  nl = length(nL);
            if (nl > 1e-8) {
                nL /= nl;
                // The box's farthest reach along +nL: centre projection + its half-extent's support.
                float front = dot(nL, bc - c) + dot(abs(nL), 0.5 * (hi - lo));
                if (front <= 0.0) reach = false;   // every point of the tile is behind the emitting face
            }
        }
    }
    return reach;
}

kernel void illumi_light_tiles(
    constant FrameUniforms&       frame       [[buffer(0)]],
    const device PointLight*      pointLights [[buffer(1)]],
    const device SpotLight*       spotLights  [[buffer(3)]],
    const device AreaLight*       areaLights  [[buffer(4)]],
    device uint*                  tileMasks   [[buffer(12)]],
    constant uint&                enabled     [[buffer(13)]],
    depth2d<float, access::sample> gDepth     [[texture(3)]],
    texture2d<uint, access::sample> gLayer    [[texture(4)]],
    uint2                         tile        [[thread_position_in_grid]])
{
    uint w = gDepth.get_width(), h = gDepth.get_height();
    uint tilesWide = (w + kLightTileSize - 1u) / kLightTileSize;
    uint tilesHigh = (h + kLightTileSize - 1u) / kLightTileSize;
    if (tile.x >= tilesWide || tile.y >= tilesHigh) return;
    uint base = (tile.y * tilesWide + tile.x) * kLightTileWords;
    uint nearAt = tilesWide * tilesHigh * kLightTileWords + tile.y * tilesWide + tile.x;
    if ((enabled & 1u) == 0u) {
        for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0xFFFFFFFFu;
        tileMasks[nearAt] = kLightTileLampNear;
        return;
    }

    // No local lights: nothing to mask, so the depth scan below (the pass's whole cost) is skipped. The
    // lighting kernel's loops run zero times either way.
    if (frame.pointLightCount + frame.spotLightCount + frame.areaLightCount == 0u) {
        for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0u;
        tileMasks[nearAt] = kLightTileLampFar;
        return;
    }

    // The tile's depth range over its geometry (sky = the cleared 1.0, which the lighting kernel never lights).
    // Read four texels a call (`gather` at the shared corner of a 2 × 2 block returns exactly those texels,
    // unfiltered): the scan is this pass's cost — 256 serial reads a thread measured ~0.9 ms a frame whatever
    // the light count. A tile clipped by the frame edge to an odd extent gathers past the edge, where
    // clamp-to-edge repeats the tile's own last texel, so the range is the same one the per-texel scan found.
    constexpr sampler tileDepthSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    uint2 p0 = tile * kLightTileSize, p1 = min(p0 + kLightTileSize, uint2(w, h));
    float2 invSize = 1.0 / float2(w, h);
    float zMin = 1.0, zMax = 0.0;
    for (uint y = p0.y; y < p1.y; y += 2u) {
        for (uint x = p0.x; x < p1.x; x += 2u) {
            float4 z = gDepth.gather(tileDepthSampler, (float2(x, y) + 1.0) * invSize);
            bool4 geo = z < 0.99999;
            zMin = min(zMin, min(min(select(1.0, z.x, geo.x), select(1.0, z.y, geo.y)),
                                 min(select(1.0, z.z, geo.z), select(1.0, z.w, geo.w))));
            zMax = max(zMax, max(max(select(0.0, z.x, geo.x), select(0.0, z.y, geo.y)),
                                 max(select(0.0, z.z, geo.z), select(0.0, z.w, geo.w))));
        }
    }
    uint mask[kLightTileWords];
    for (uint k = 0u; k < kLightTileWords; ++k) mask[k] = 0u;
    if (zMax < zMin) {   // no geometry
        for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0u;
        tileMasks[nearAt] = kLightTileLampFar;
        return;
    }

    // World box of the tile's frustum slab: the lighting kernel's own NDC (pixel centres, y up) and depth.
    // The slab is convex, so the box of its eight corners holds every position the kernel can rebuild in it.
    float2 n0 = float2(p0) / float2(w, h) * 2.0 - 1.0, n1 = float2(p1) / float2(w, h) * 2.0 - 1.0;
    float3 lo = float3(1e30), hi = float3(-1e30);
    bool ok = true;
    for (uint k = 0u; k < 8u; ++k) {
        float4 clip = float4((k & 1u) != 0u ? n1.x : n0.x, -((k & 2u) != 0u ? n1.y : n0.y),
                             (k & 4u) != 0u ? zMax : zMin, 1.0);
        float4 wp = frame.invViewProjection * clip;
        if (!(abs(wp.w) > 1e-12)) { ok = false; break; }
        float3 q = wp.xyz / wp.w;
        if (!all(isfinite(q))) { ok = false; break; }
        lo = min(lo, q); hi = max(hi, q);
    }
    if (!ok) {   // cannot bound the tile: every light
        for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0xFFFFFFFFu;
        tileMasks[nearAt] = kLightTileLampNear;
        return;
    }
    // Rounding slack: a centimetre plus a part in a thousand of the box.
    float3 pad = 0.01 + 1e-3 * (hi - lo);
    lo -= pad; hi += pad;
    float3 bc = 0.5 * (lo + hi);
    float  br = 0.5 * length(hi - lo);

    // The light LAYERS the tile's pixels carry, OR-ed (Daydream DH-1977). The lighting kernel drops a light
    // from a fragment when `(light.layerMask & fragLayer) == 0` — a lamp in another room, within reach
    // through the wall. Its reach test above cannot see walls, so in a house a tile kept about half of all
    // the lights (79 cones, 19 portals: the two loops 8.0 ms of a 16 ms lighting pass, 17 ms with no masks
    // at all), nearly every one of them to be refused by that one comparison, per pixel. A light sharing no
    // bit with ANY pixel of the tile is refused by every one of them: the same test, once a tile. (Every
    // pixel is read, sky included: a superset is conservative.) Bit 1 of `enabled`: the layer plane is bound.
    // `roomLayers`: the same over the pixels that belong to a room (the rest carry every bit) — a room-only light's pixels.
    uint tileLayers = 0xFFFFFFFFu, roomLayers = 0xFFFFFFFFu;
    if ((enabled & 2u) != 0u) {
        tileLayers = 0u; roomLayers = 0u;
        // Four texels a call, as the depth scan above (and for its reason).
        for (uint y = p0.y; y < p1.y; y += 2u) {
            for (uint x = p0.x; x < p1.x; x += 2u) {
                uint4 l = gLayer.gather(tileDepthSampler, (float2(x, y) + 1.0) * invSize);
                tileLayers |= l.x | l.y | l.z | l.w;
                l = select(l, uint4(0u), l == 0xFFFFFFFFu);
                roomLayers |= l.x | l.y | l.z | l.w;
            }
        }
    }
    uint nP = frame.pointLightCount, nS = frame.spotLightCount, nA = frame.areaLightCount;
    uint n = min(nP + nS + nA, kLightTileBits);
    uint lampNear = nP + nS > kLightTileBits ? kLightTileLampNear : kLightTileLampFar;
    for (uint i = 0u; i < n; ++i) {
        bool reach = lightTileReach(i, nP, nS, frame, pointLights, spotLights, areaLights, enabled, lo, hi, bc, br, tileLayers, roomLayers, lampNear);
        if (reach) mask[i >> 5u] |= 1u << (i & 31u);
    }
    for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = mask[k];
    tileMasks[nearAt] = lampNear;
}

// ── Which kernel each tile needs (Daydream DH-2016) ─────────────────────────────────────────────────
// Split lighting's kernels run on lists of tiles instead of the whole frame: the lamps' kernel where a lamp's bit is set,
// and the base kernel in the smallest form that draws the tile. A tile GPU sizes every thread for the widest path compiled
// in, so a bare wall otherwise pays for cloth, grain, leaves, hair and the sky. The tests are the lighting kernel's own,
// so a tile's pixels are the ones the full kernel would write.
//   list 0  lamps     — some light reaches the tile, a rectangular one among them (list 5: none is; elsewhere this kernel writes the lamps' sum itself: 0. The base kernel
//                       could ask the mask instead, but that read alone cost it 0.5 ms a frame on an M1 Max)
//   list 1  full      — whatever fits none of the others
//   list 2  room      — nothing but indoor pixels: opaque untagged surfaces, coated or not
//   list 3  outdoors  — the same with no indoor pixel
//   list 4  garden    — outdoors: leaves, sky and uncoated untagged surfaces
//   list 5  bulbs     — lamps, none of them rectangular: their code alone cost 0.55 ms where nothing ran it (DH-2027)
//   list 7  bulbs    — as 5, every surface 10 or more opening radii from the lamps that reach it
//   list 8  bulbs    — as 5, 20 or more: what samples a lamp's opening up close is compiled out (DH-2032)
//   list 9  mirrors   — an indoor surface smooth enough to show a window, or coated, is in the tile: `illumi_window_mirror` runs on
//                       these beside the base kernel; elsewhere this kernel writes its answer itself: 0 (DH-2138)
//   list 6  room, any — nothing but indoor pixels, some of them grained, cloth, leaf or lamp shade
//   list 10 yard, any — no indoor pixel, whatever else: leaves before a varnished fence or deck were list 1's, with a room's code (DH-2141)
// `args`: each list's indirect dispatch (the host resets it to 0, 1, 1). `lists`: each list's tiles, x | y << 16.
kernel void illumi_light_tile_lists(
    constant FrameUniforms&         frame      [[buffer(0)]],
    const device uint*              tileMasks  [[buffer(12)]],
    device atomic_uint*             args       [[buffer(18)]],
    device uint*                    lists      [[buffer(17)]],
    texture2d<half, access::sample> gNormalRgh [[texture(1)]],
    texture2d<half, access::sample> gEmission  [[texture(2)]],
    texture2d<half, access::write>  lampSum    [[texture(4)]],
    texture2d<uint, access::sample> gLayer     [[texture(18)]],
    texture2d<half, access::write>  windows    [[texture(11)]],
    uint2                           tile       [[thread_position_in_grid]])
{
    uint w = gNormalRgh.get_width(), h = gNormalRgh.get_height();
    uint tilesWide = (w + kLightTileSize - 1u) / kLightTileSize;
    uint tilesHigh = (h + kLightTileSize - 1u) / kLightTileSize;
    if (tile.x >= tilesWide || tile.y >= tilesHigh) return;
    uint index = tile.y * tilesWide + tile.x, capacity = tilesWide * tilesHigh, packed = tile.x | (tile.y << 16u);
    uint2 p0 = tile * kLightTileSize, p1 = min(p0 + kLightTileSize, uint2(w, h));

    uint areaBit0 = frame.pointLightCount + frame.spotLightCount;
    bool rects = areaBit0 + frame.areaLightCount > kLightTileBits;   // (past the bits: lit by anything)
    uint lit = rects ? 1u : 0u;
    for (uint k = 0u; k < kLightTileWords; ++k) {
        uint m = tileMasks[index * kLightTileWords + k];
        lit |= m;
        uint first = areaBit0 > k * 32u ? min(areaBit0 - k * 32u, 32u) : 0u;   // this word's first area light
        if (first < 32u) rects = rects || (m >> first) != 0u;
    }
    if (lit != 0u) {
        uint near = tileMasks[capacity * kLightTileWords + index];
        uint lamps = rects ? 0u : near == kLightTileLampFar ? 8u : near == kLightTileLampRim ? 7u : 5u;
        lists[lamps * capacity + atomic_fetch_add_explicit(&args[lamps * 3u], 1u, memory_order_relaxed)] = packed;
    } else {
        for (uint y = p0.y; y < p1.y; ++y)
            for (uint x = p0.x; x < p1.x; ++x) lampSum.write(half4(0.0h, 0.0h, 0.0h, 1.0h), uint2(x, y));
    }

    // Four texels a call, as `illumi_light_tiles` scans its depth.
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 invSize = 1.0 / float2(w, h);
    bool untagged = true, orLeaf = true, coated = false, sheen = false, mirrors = false, indoors = false, onlyIndoors = frame.interiorMask != 0u;
    for (uint y = p0.y; y < p1.y; y += 2u) {
        for (uint x = p0.x; x < p1.x; x += 2u) {
            float2 uv = (float2(x, y) + 1.0) * invSize;
            half4 tag = gNormalRgh.gather(s, uv, int2(0), component::w);   // 1 = opaque and untagged, < 0.5 a leaf; the sky is cleared to 0
            half4 em  = gEmission.gather(s, uv, int2(0), component::w);    // > 0.001 a coat, < -0.001 a sheen
            bool4 bare = tag >= 1.0h && tag <= 1.001h;
            untagged = untagged && all(bare);
            orLeaf   = orLeaf && all(bare || tag < 0.5h);
            coated   = coated || any(em > 0.001h);
            sheen    = sheen || any(em < -0.001h);
            if (frame.interiorMask != 0u) {
                uint4 l = gLayer.gather(s, uv);
                bool4 inRoom = l != 0xFFFFFFFFu && (l & frame.interiorMask) != 0u;
                indoors = indoors || any(inRoom);
                if (!mirrors && any(inRoom))
                    mirrors = any(inRoom && tag >= 0.5h && (em > 0.03h || gNormalRgh.gather(s, uv, int2(0), component::z) < 0.6h));
                onlyIndoors = onlyIndoors && all(inRoom);
            }
        }
    }
    if (mirrors) {
        lists[9u * capacity + atomic_fetch_add_explicit(&args[9u * 3u], 1u, memory_order_relaxed)] = packed;
    } else if (indoors) {
        for (uint y = p0.y; y < p1.y; ++y)
            for (uint x = p0.x; x < p1.x; ++x) windows.write(half4(0.0h), uint2(x, y));
    }
    uint list = 1u;
    if (onlyIndoors)                                      list = !sheen && untagged ? 2u : 6u;
    else if (!sheen && untagged && !indoors)              list = 3u;
    else if (!sheen && orLeaf && !coated && !indoors)     list = 4u;
    else if (!indoors)                                    list = 10u;
    lists[list * capacity + atomic_fetch_add_explicit(&args[list * 3u], 1u, memory_order_relaxed)] = packed;
}

// ── The same two, 64 threads a tile (Daydream DH-2173) ──────────────────────────────────────────────
// One thread a tile reads its 256 pixels one gather after another, and a thread waits for each: two dispatches of some 8000 threads that
// spent their time on memory latency with the GPU all but empty. Here each thread reads one 2 x 2 block, all at once, and the answers are
// combined (`illumi_dof_tile_parallel`'s way). Same masks, same lists.
constant uint kLightTileThreads = kLightTileSize / 2u;   // a side; the host dispatches a threadgroup a tile

kernel void illumi_light_tiles_parallel(
    constant FrameUniforms&       frame       [[buffer(0)]],
    const device PointLight*      pointLights [[buffer(1)]],
    const device SpotLight*       spotLights  [[buffer(3)]],
    const device AreaLight*       areaLights  [[buffer(4)]],
    device uint*                  tileMasks   [[buffer(12)]],
    constant uint&                enabled     [[buffer(13)]],
    depth2d<float, access::sample> gDepth     [[texture(3)]],
    texture2d<uint, access::sample> gLayer    [[texture(4)]],
    threadgroup float2*           groupZ      [[threadgroup(0)]],
    threadgroup uint4*            groupBits   [[threadgroup(1)]],
    threadgroup uint*             groupNear   [[threadgroup(2)]],
    uint2                         tile        [[threadgroup_position_in_grid]],
    uint2                         lid         [[thread_position_in_threadgroup]],
    uint                          li          [[thread_index_in_threadgroup]],
    uint                          sg          [[simdgroup_index_in_threadgroup]],
    uint                          sgs         [[simdgroups_per_threadgroup]])
{
    uint w = gDepth.get_width(), h = gDepth.get_height();
    uint tilesWide = (w + kLightTileSize - 1u) / kLightTileSize, tilesHigh = (h + kLightTileSize - 1u) / kLightTileSize;
    uint index = tile.y * tilesWide + tile.x, base = index * kLightTileWords, nearAt = tilesWide * tilesHigh * kLightTileWords + index;
    uint nP = frame.pointLightCount, nS = frame.spotLightCount, nA = frame.areaLightCount;
    bool every = (enabled & 1u) == 0u;
    if (every || nP + nS + nA == 0u) {
        if (li == 0u) {
            for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = every ? 0xFFFFFFFFu : 0u;
            tileMasks[nearAt] = every ? kLightTileLampNear : kLightTileLampFar;
        }
        return;
    }

    // This thread's 2 x 2 block: the nearest and farthest surface in it (the sky's 1.0 left out), and the layers of its pixels.
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    uint2 p0 = tile * kLightTileSize, p1 = min(p0 + kLightTileSize, uint2(w, h)), at = p0 + lid * 2u;
    float2 zr = float2(1.0, 0.0);
    uint2 layers = (enabled & 2u) != 0u ? uint2(0u) : uint2(0xFFFFFFFFu);
    if (all(at < p1)) {
        float2 uv = (float2(at) + 1.0) / float2(w, h);
        float4 z = gDepth.gather(s, uv);
        bool4 geo = z < 0.99999;
        float4 n = select(float4(1.0), z, geo), f = select(float4(0.0), z, geo);
        zr = float2(min(min(n.x, n.y), min(n.z, n.w)), max(max(f.x, f.y), max(f.z, f.w)));
        if ((enabled & 2u) != 0u) {
            uint4 l = gLayer.gather(s, uv), r = select(l, uint4(0u), l == 0xFFFFFFFFu);
            layers = uint2(l.x | l.y | l.z | l.w, r.x | r.y | r.z | r.w);
        }
    }
    zr = float2(simd_min(zr.x), simd_max(zr.y)); layers = simd_or(layers);
    groupZ[sg] = zr; groupBits[sg] = uint4(layers, 0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < sgs; ++k) {
        zr = float2(min(zr.x, groupZ[k].x), max(zr.y, groupZ[k].y)); layers |= groupBits[k].xy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (zr.y < zr.x) {   // no geometry
        if (li == 0u) {
            for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0u;
            tileMasks[nearAt] = kLightTileLampFar;
        }
        return;
    }

    // The world box, as above.
    float2 n0 = float2(p0) / float2(w, h) * 2.0 - 1.0, n1 = float2(p1) / float2(w, h) * 2.0 - 1.0;
    float3 lo = float3(1e30), hi = float3(-1e30);
    bool ok = true;
    for (uint k = 0u; k < 8u; ++k) {
        float4 clip = float4((k & 1u) != 0u ? n1.x : n0.x, -((k & 2u) != 0u ? n1.y : n0.y), (k & 4u) != 0u ? zr.y : zr.x, 1.0);
        float4 wp = frame.invViewProjection * clip;
        float3 q = wp.xyz / wp.w;
        ok = ok && abs(wp.w) > 1e-12 && all(isfinite(q));
        lo = min(lo, q); hi = max(hi, q);
    }
    if (!ok) {
        if (li == 0u) {
            for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = 0xFFFFFFFFu;
            tileMasks[nearAt] = kLightTileLampNear;
        }
        return;
    }
    float3 pad = 0.01 + 1e-3 * (hi - lo);
    lo -= pad; hi += pad;
    float3 bc = 0.5 * (lo + hi);
    float  br = 0.5 * length(hi - lo);

    // The lights, shared out among the threads.
    uint n = min(nP + nS + nA, kLightTileBits);
    uint lampNear = nP + nS > kLightTileBits ? kLightTileLampNear : kLightTileLampFar;
    uint4 mask = uint4(0u);
    for (uint i = li; i < n; i += kLightTileThreads * kLightTileThreads)
        if (lightTileReach(i, nP, nS, frame, pointLights, spotLights, areaLights, enabled, lo, hi, bc, br, layers.x, layers.y, lampNear))
            mask |= select(uint4(0u), uint4(1u << (i & 31u)), uint4(0u, 1u, 2u, 3u) == (i >> 5u));
    groupBits[sg] = simd_or(mask); groupNear[sg] = simd_max(lampNear);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li != 0u) return;
    for (uint k = 0u; k < sgs; ++k) { mask |= groupBits[k]; lampNear = max(lampNear, groupNear[k]); }
    for (uint k = 0u; k < kLightTileWords; ++k) tileMasks[base + k] = mask[k];
    tileMasks[nearAt] = lampNear;
}

kernel void illumi_light_tile_lists_parallel(
    constant FrameUniforms&         frame      [[buffer(0)]],
    const device uint*              tileMasks  [[buffer(12)]],
    device atomic_uint*             args       [[buffer(18)]],
    device uint*                    lists      [[buffer(17)]],
    texture2d<half, access::sample> gNormalRgh [[texture(1)]],
    texture2d<half, access::sample> gEmission  [[texture(2)]],
    texture2d<half, access::write>  lampSum    [[texture(4)]],
    texture2d<uint, access::sample> gLayer     [[texture(18)]],
    texture2d<half, access::write>  windows    [[texture(11)]],
    threadgroup uint*               groupBits  [[threadgroup(0)]],
    uint2                           tile       [[threadgroup_position_in_grid]],
    uint2                           lid        [[thread_position_in_threadgroup]],
    uint                            li         [[thread_index_in_threadgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]],
    uint                            sgs        [[simdgroups_per_threadgroup]])
{
    uint w = gNormalRgh.get_width(), h = gNormalRgh.get_height();
    uint tilesWide = (w + kLightTileSize - 1u) / kLightTileSize, tilesHigh = (h + kLightTileSize - 1u) / kLightTileSize;
    uint index = tile.y * tilesWide + tile.x, capacity = tilesWide * tilesHigh, packed = tile.x | (tile.y << 16u);
    uint2 p0 = tile * kLightTileSize, p1 = min(p0 + kLightTileSize, uint2(w, h)), at = p0 + lid * 2u;
    bool mine = all(at < p1);

    uint areaBit0 = frame.pointLightCount + frame.spotLightCount;
    bool rects = areaBit0 + frame.areaLightCount > kLightTileBits;
    uint lit = rects ? 1u : 0u;
    for (uint k = 0u; k < kLightTileWords; ++k) {
        uint m = tileMasks[index * kLightTileWords + k];
        lit |= m;
        uint first = areaBit0 > k * 32u ? min(areaBit0 - k * 32u, 32u) : 0u;
        if (first < 32u) rects = rects || (m >> first) != 0u;
    }
    if (lit == 0u && mine)
        for (uint k = 0u; k < 4u; ++k) {
            uint2 p = at + uint2(k & 1u, k >> 1u);
            if (all(p < p1)) lampSum.write(half4(0.0h, 0.0h, 0.0h, 1.0h), p);
        }

    // What this thread's 2 x 2 block holds (the tests above), a bit each.
    enum : uint { tagged = 1u, notLeaf = 2u, coated = 4u, sheen = 8u, mirrors = 16u, indoors = 32u, notIndoors = 64u };
    uint found = 0u;
    if (mine) {
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
        float2 uv = (float2(at) + 1.0) / float2(w, h);
        half4 tag = gNormalRgh.gather(s, uv, int2(0), component::w), em = gEmission.gather(s, uv, int2(0), component::w);
        bool4 bare = tag >= 1.0h && tag <= 1.001h;
        found = (all(bare) ? 0u : uint(tagged)) | (all(bare || tag < 0.5h) ? 0u : uint(notLeaf)) | (any(em > 0.001h) ? uint(coated) : 0u) | (any(em < -0.001h) ? uint(sheen) : 0u);
        if (frame.interiorMask != 0u) {
            uint4 l = gLayer.gather(s, uv);
            bool4 inRoom = l != 0xFFFFFFFFu && (l & frame.interiorMask) != 0u;
            if (any(inRoom)) {
                found |= indoors;
                if (any(inRoom && tag >= 0.5h && (em > 0.03h || gNormalRgh.gather(s, uv, int2(0), component::z) < 0.6h))) found |= mirrors;
            }
            if (!all(inRoom)) found |= notIndoors;
        } else found |= notIndoors;
    }
    groupBits[sg] = simd_or(found);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < sgs; ++k) found |= groupBits[k];

    if ((found & (mirrors | indoors)) == indoors && mine)
        for (uint k = 0u; k < 4u; ++k) {
            uint2 p = at + uint2(k & 1u, k >> 1u);
            if (all(p < p1)) windows.write(half4(0.0h), p);
        }
    if (li != 0u) return;

    if (lit != 0u) {
        uint near = tileMasks[capacity * kLightTileWords + index];
        uint lamps = rects ? 0u : near == kLightTileLampFar ? 8u : near == kLightTileLampRim ? 7u : 5u;
        lists[lamps * capacity + atomic_fetch_add_explicit(&args[lamps * 3u], 1u, memory_order_relaxed)] = packed;
    }
    if ((found & mirrors) != 0u) lists[9u * capacity + atomic_fetch_add_explicit(&args[9u * 3u], 1u, memory_order_relaxed)] = packed;
    bool inRooms = (found & notIndoors) == 0u, outside = (found & indoors) == 0u, plain = (found & (sheen | tagged)) == 0u;
    uint list = inRooms ? (plain ? 2u : 6u) : !outside ? 1u : plain ? 3u : (found & (sheen | notLeaf | coated)) == 0u ? 4u : 10u;
    lists[list * capacity + atomic_fetch_add_explicit(&args[list * 3u], 1u, memory_order_relaxed)] = packed;
}

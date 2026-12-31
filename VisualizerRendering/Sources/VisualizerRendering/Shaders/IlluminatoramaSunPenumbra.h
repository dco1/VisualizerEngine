// The sun's penumbra from the shadow map (Daydream DH-2010). Included by IlluminatoramaLighting.metal, after `sampleCascade`.
//
// The sun is a disc, so a shadow's edge is as wide as its caster is far: 2 · angle · distance. A leaf 16 m up the ray
// draws an edge 15 cm wide, a table leg one of millimetres. The fixed 5×5 filter drew both alike, so light through a
// tree fell in small sharp spots. Here the disc is searched for what stands in its way, and the filter is as wide as
// that is far. The taps are turned from pixel to pixel over a 4×4 tile and `illumi_sun_light_smooth` averages the tile,
// so an edge has 16 times the taps a pixel pays for. Nothing is random and nothing is kept between frames. A pixel in full sun stops after the
// search (8 gathers).
#ifndef ILLUMINATORAMA_SUN_PENUMBRA_H
#define ILLUMINATORAMA_SUN_PENUMBRA_H

/// Texels a side of one cell of the farthest-caster map.
constant uint kSunFarCell = 32u;
/// The farthest caster the search allows for, in metres along the ray.
constant float kSunCasterReach = 20.0;
/// The widest filter, in texels: past it the taps stand too far apart to read as one edge.
constant float kSunPenumbraMaxTexels = 40.0;
/// The steepest receiver, as depth per width, whose own plane is followed.
constant float kSunPlaneMaxSlope = 12.0;
constant uint kSunSearchGathers = 8u, kSunFilterTaps = 16u, kSunFilterTapsWide = 40u;

/// The sun's disc as one receiver sees it. `angle` 0 = the fixed filter; `farCells` 0 = no farthest-caster map.
struct SunDisc {
    float  angle;     // angular radius, radians
    float  turn;      // how far this pixel's taps are turned, radians
    uint2  px, dims;  // the receiver's pixel: its own plane is read off the depth buffer
    uint   farCells;  // cells a side of `farthest` (illumi_sun_farthest), one square of them per cascade
    const device float* farthest;
};

static inline float3 illumiDepthNormal(depth2d<float, access::read> gDepth, constant FrameUniforms& frame, float3 viewPos, uint2 px, uint2 dims);

/// The receiver's own normal, world space (not the bumped one: wide taps follow the plane).
static inline float3 sunReceiverPlane(depth2d<float, access::read> gDepth, constant FrameUniforms& frame, float3 P, SunDisc disc) {
    float3 n = illumiDepthNormal(gDepth, frame, (frame.view * float4(P, 1.0)).xyz, disc.px, disc.dims);
    return normalize(float3(dot(frame.view[0].xyz, n), dot(frame.view[1].xyz, n), dot(frame.view[2].xyz, n)));
}

/// The turn of a pixel's taps: 16 even steps over each 4×4 tile, neighbours far apart (a 4×4 ordered-dither matrix).
static inline float sunDiscTurn(uint2 px) {
    uint x = px.x & 3u, y = px.y & 3u, q = x ^ y;
    uint k = ((q & 1u) << 3u) | ((y & 1u) << 2u) | (q & 2u) | ((y & 2u) >> 1u);
    return float(k) * (2.0 * M_PI_F / 16.0);
}

/// cos and sin of the golden angle: each tap's direction is the last one's, turned by it (Daydream DH-2142). A sine and a cosine
/// a tap cost up to 0.1 ms of a 4K frame; a table of them costs 0.5, for the threads its registers take.
constant float2 kSunGolden = float2(-0.737368878, 0.675490294);
/// Each turn has its own radii too: tap i of n stands at sqrt((i + this) / n).
static inline float sunDiscRing(float turn) { return fract(turn * (7.0 / (2.0 * M_PI_F)) + 1.0 / 32.0); }

static inline float sampleCascadeDisc(depth2d_array<float, access::sample> shadowMap, sampler shadowSampler,
                                      depth2d<float, access::read> gDepth,
                                      constant FrameUniforms& frame, float3 receiver,
                                      float3 worldPos, float4x4 vp, uint cascade, float bias, uint pcfRadius, SunDisc disc,
                                      thread float& sharp) {
    float4 lp = vp * float4(worldPos, 1.0);
    float3 ndc = lp.xyz / lp.w;
    if (any(abs(ndc.xy) > 1.0) || ndc.z < 0.0 || ndc.z > 1.0) return 1.0;
    float2 uv = float2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    float  refZ = ndc.z - bias;

    float3 rx = float3(vp[0][0], vp[1][0], vp[2][0]), ry = float3(vp[0][1], vp[1][1], vp[2][1]), rz = float3(vp[0][2], vp[1][2], vp[2][2]);
    float  size = float(shadowMap.get_width());
    float  texelsPerMetre = 0.5 * length(rx) * size, depthPerMetre = max(length(rz), 1e-6);
    float reach = min(kSunCasterReach, refZ / depthPerMetre);
    float widen = disc.angle * texelsPerMetre;                         // texels of filter radius per metre of distance
    float R = clamp(widen * reach, 2.5, kSunPenumbraMaxTexels);
    float3 plane = sunReceiverPlane(gDepth, frame, receiver, disc);
    // How the receiver's own plane falls away across the map, in depth per texel.
    float  nz = min(dot(plane, rz / depthPerMetre), -1e-3);
    float2 slope = float2(-dot(plane, normalize(rx)), dot(plane, normalize(ry))) / nz;
    slope *= min(1.0, kSunPlaneMaxSlope / max(length(slope), 1e-4)) * (depthPerMetre / texelsPerMetre);

    float closed = 0.0, inWay = 0.0, far = 0.0;
    float  ring = sunDiscRing(disc.turn);
    float2 p = float2(cos(disc.turn), sin(disc.turn));
    for (uint i = 0u; i < kSunSearchGathers; ++i) {
        float2 o = p * (sqrt((float(i) + ring) / float(kSunSearchGathers)) * R);
        p = float2(p.x * kSunGolden.x - p.y * kSunGolden.y, p.y * kSunGolden.x + p.x * kSunGolden.y);
        float4 d = (refZ + dot(slope, o)) - shadowMap.gather(shadowSampler, uv + o / size, cascade);
        float4 hit = float4(d > 0.0);
        closed += dot(hit, float4(1.0));
        // In full shadow (Daydream DH-2024): where even the farthest caster anywhere under the widest filter stands nearer the
        // sun than the receiver's plane, every tap below would read 0. Most of a room is that, and each such pixel paid for the
        // whole search and the wide filter to find it out (2.2 of 14 ms of lighting in a kitchen at 4K). A handful of taps finding no gap
        // is no proof (it prints mottle where a faint spot falls); this is.
        if (i == 0u && closed == 4.0 && disc.farCells != 0u) {   // (never where the first taps see the sun)
            float widest = clamp(widen * refZ / depthPerMetre, 2.5, kSunPenumbraMaxTexels) + 4.0;   // + the gathers' own reach
            float nearest = refZ - length(slope) * widest;
            int   last = int(disc.farCells) - 1;
            int2  a = clamp(int2(floor((uv * size - widest) / float(kSunFarCell))), 0, last);
            int2  b = clamp(int2(floor((uv * size + widest) / float(kSunFarCell))), 0, last);
            const device float* cells = disc.farthest + cascade * disc.farCells * disc.farCells;
            bool dark = true;
            for (int y = a.y; y <= b.y && dark; ++y)
                for (int x = a.x; x <= b.x && dark; ++x) dark = cells[uint(y) * disc.farCells + uint(x)] < nearest;
            if (dark) { sharp = 1.0; return 0.0; }
        }
        float4 metres = d / depthPerMetre;
        hit *= float4(metres * widen + 2.5 >= length(o));              // near casters only cover the middle of the disc
        inWay += dot(hit, float4(1.0));
        far   += dot(hit, metres);
    }
    if (closed == 0.0) return 1.0;
    // How wide the edge is on the screen. One of a few pixels is drawn as it is; averaging a tile would only blur it.
    float r = inWay > 0.0 ? min(widen * far / inWay, kSunPenumbraMaxTexels) : 0.0;
    float away = max(-(frame.view * float4(receiver, 1.0)).z, 0.05);
    // (A filter narrower than the map's own 2.5 texels is drawn that wide, and in a far map that is many pixels: called sharp there, every
    // other pixel of an edge kept its own few taps and the edge came out in rows of dots, DH-2144.)
    float pixels = max(r, 2.5) / texelsPerMetre * frame.projection[1][1] * 0.5 * float(disc.dims.y) / away;
    sharp = max(sharp, 1.0 - smoothstep(2.0, 4.0, pixels));
    if (r <= 2.5) return sampleCascade(shadowMap, shadowSampler, worldPos, vp, cascade, bias, pcfRadius);
    // Past 12 texels the taps stand far enough apart to print themselves behind a pinhole between leaves: more of them.
    // (Fewer where the search found no gap saves 0.3 ms at 4K and brings the mottle back in the faint spots.)
    uint  taps = r > 12.0 ? kSunFilterTapsWide : kSunFilterTaps;
    float lit = 0.0;
    p = float2(cos(disc.turn), sin(disc.turn));
    for (uint i = 0u; i < taps; ++i) {
        float2 o = p * (sqrt((float(i) + ring) / float(taps)) * r);
        p = float2(p.x * kSunGolden.x - p.y * kSunGolden.y, p.y * kSunGolden.x + p.x * kSunGolden.y);
        lit += dot(shadowMap.gather_compare(shadowSampler, uv + o / size, cascade, refZ + dot(slope, o)), float4(0.25));
    }
    return lit / float(taps);
}
#endif

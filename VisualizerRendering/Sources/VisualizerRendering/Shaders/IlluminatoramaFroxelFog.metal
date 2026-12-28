#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaSpotProfile.h"
#include "IlluminatoramaCloudShadow.h"
using namespace metal;

// ── ILLUMINATORAMA FROXEL FOG (Daydream DH-1568) ─────────────────────────────────────────────
//
// Light shafts in the air WITHOUT a ray trace and WITHOUT history: the raster sibling of
// `illumi_volumetric_rt` (IlluminatoramaRTInstanced.metal), for a lane that has no TLAS and may not
// accumulate frames. A view-aligned grid — one column per `tile`×`tile` pixels, `slices` cells deep,
// exponentially spaced from `near` to `far` — is marched ONCE per frame:
//
//   • the SUN: each cell's visibility is the cascaded shadow map's (the map the surfaces are already
//     shadowed with), × the cloud deck's transmittance. The grid stores the running length of sunlit
//     medium along each column (metres), NOT radiance: the phase function is applied per PIXEL in the
//     apply kernel, at full resolution, with the measured dust amount.
//   • LAMPS: every shadowed spot cone, tested against its own slice of the spot shadow atlas, with the
//     surface pass's falloff law (so a beam and its pool on the floor agree). Unshadowed spots are
//     skipped: without a shadow test a cone would glow through the wall behind it.
//   • the MEDIUM exists where the host says it does (`mask`, a top-down coverage map per height band —
//     a house's rooms). No mask ⇒ open air: every cell is in the medium.
//
// The same SUNLIT-DUST model as the traced pass (DH-0999): a sun-only forward scatterer whose amount
// follows the direct-sun ADMITTANCE of the medium in view, A = sunlit length / medium length, both
// summed here over the part of each column in front of the depth buffer. A room no sun enters gets
// exactly none. The dust's extinction cancels its diffuse in-scatter, so nothing here dims the frame.
//
// Deterministic: fixed steps with the sun's edge located inside them, no jitter, no temporal term. Smooth because the grid is sampled
// trilinearly and each pixel reads the running integral at its OWN depth (so a depth edge never mixes
// the air in front of two surfaces).

struct FroxelFogUniforms {
    float4 dust;        // x σ dust (1/m, full strength), y dust g, z admittance ref, w sun term on (1/0)
    float4 lamp;        // x σ lamp (1/m), y lamp g, z entries in the apply kernel's lamp index list (as float), w unused
    float4 range;       // x near, y far, z ln(far/near), w mask on (1/0)
    float4 maskRect;    // x origin X, y origin Z, z 1/size X, w 1/size Z
    float4 bands[8];    // x yMin, y yMax (world, metres)
    uint gridW; uint gridH; uint slices; uint bandCount;
    uint width; uint height; uint tile; uint debug;   // debug 1 ⇒ the apply kernel PAINTS the surface's cascade sun visibility
};

static inline float froxelPhaseHG(float cosT, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * M_PI_F * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));
}

/// Far edge of slice `k` along the view ray (metres). Slice 0 starts at the eye.
static inline float froxelSliceEnd(constant FroxelFogUniforms& u, uint k) {
    return u.range.x * exp(u.range.z * float(k + 1u) / float(u.slices));
}

/// How much of the medium is at `P` (0…1).
static inline float froxelMedium(constant FroxelFogUniforms& u, texture2d_array<float, access::sample> mask,
                                 float3 P) {
    if (u.range.w < 0.5) return 1.0;
    constexpr sampler ms(filter::linear, address::clamp_to_zero);
    float2 uv = (P.xz - u.maskRect.xy) * u.maskRect.zw;
    if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
    float m = 0.0;
    for (uint b = 0u; b < u.bandCount; ++b) {
        if (P.y >= u.bands[b].x && P.y <= u.bands[b].y) m = max(m, mask.sample(ms, uv, b).r);
    }
    return m;
}

/// The sun's visibility at an air sample, from the cascade the surfaces at that depth use (falling
/// outward to the wider ones). A sample no cascade covers is DARK: unknown air never glows.
static inline float froxelSunVisibility(constant FrameUniforms& frame,
                                        depth2d_array<float, access::sample> shadowMap, float3 P) {
    constexpr sampler ss(filter::linear, compare_func::less_equal, address::clamp_to_edge);
    float viewDist = -(frame.view * float4(P, 1.0)).z;
    float3 splits = frame.cascadeSplitsView.xyz;
    uint first = viewDist < splits.x ? 0u : (viewDist < splits.y ? 1u : 2u);
    for (uint c = first; c < 3u; ++c) {
        float4x4 vp = c == 0u ? frame.shadowVP0 : (c == 1u ? frame.shadowVP1 : frame.shadowVP2);
        float4 lp = vp * float4(P, 1.0);
        float3 n = lp.xyz / lp.w;
        if (any(abs(n.xy) > 1.0) || n.z < 0.0 || n.z > 1.0) continue;
        float2 uv = float2(n.x * 0.5 + 0.5, -n.y * 0.5 + 0.5);
        float bias = frame.shadowBias * (1.0 + float(c) * 0.5);
        return shadowMap.sample_compare(ss, uv, c, n.z - bias);
    }
    return 0.0;
}

/// Sunlit medium at an air sample (0…1): how much medium is there × how much sun reaches it. `m` returns the medium.
static inline float froxelSunlit(constant FrameUniforms& frame, constant FroxelFogUniforms& u,
                                 depth2d_array<float, access::sample> shadowMap,
                                 texture2d_array<float, access::sample> mask, const device float* cloudShadow,
                                 float3 toSun, bool sunOn, float3 P, thread float& m) {
    m = froxelMedium(u, mask, P);
    if (m <= 0.0 || !sunOn) return 0.0;
    float vis = froxelSunVisibility(frame, shadowMap, P);
    return vis > 0.0 ? m * vis * illumiCloudSunTransmittance(cloudShadow, P, toSun) : 0.0;
}

/// Where along the ray the medium can be at all: the mask's rectangle × its height bands, 1 cm wide of it. Everywhere else
/// `froxelMedium` is 0, so the march asks nothing there (Daydream DH-2106: from the street most columns never meet the
/// house). y < x ⇒ the ray misses it. No mask ⇒ the medium is everywhere.
static inline float2 froxelMediumSpan(constant FroxelFogUniforms& u, float3 ro, float3 rd) {
    if (u.range.w < 1.5) return float2(0.0, INFINITY);
    float yMin = INFINITY, yMax = -INFINITY;
    for (uint b = 0u; b < u.bandCount; ++b) { yMin = min(yMin, u.bands[b].x); yMax = max(yMax, u.bands[b].y); }
    float3 lo = float3(u.maskRect.x, yMin, u.maskRect.y) - 0.01;
    float3 hi = float3(u.maskRect.x + 1.0 / u.maskRect.z, yMax, u.maskRect.y + 1.0 / u.maskRect.w) + 0.01;
    float3 inv = 1.0 / select(rd, float3(1e-6), abs(rd) < 1e-6);
    float3 a = (lo - ro) * inv, b = (hi - ro) * inv;
    float3 n = min(a, b), f = max(a, b);
    return float2(max(max(n.x, n.y), max(n.z, 0.0)), min(f.x, min(f.y, f.z)));
}

kernel void illumi_froxel_fog_march(
    texture2d<float, access::read>         gDepth       [[texture(0)]],
    texture3d<half, access::write>         outFog       [[texture(1)]],
    depth2d_array<float, access::sample>   shadowMap    [[texture(2)]],
    depth2d_array<float, access::sample>   spotAtlas    [[texture(3)]],
    texture2d_array<float, access::sample> mask         [[texture(4)]],
    constant FrameUniforms&                frame        [[buffer(0)]],
    constant FroxelFogUniforms&            u            [[buffer(1)]],
    const device SpotLight*                spots        [[buffer(2)]],
    const device float*                    spotProfiles [[buffer(3)]],
    const device float*                    cloudShadow  [[buffer(4)]],
    device atomic_uint*                    counts       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.gridW || gid.y >= u.gridH) return;

    uint2 px = min(gid * u.tile + u.tile / 2u, uint2(u.width - 1u, u.height - 1u));
    float2 ndc = (float2(px) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 ro = frame.cameraWorldPos;
    float4 fw = frame.invViewProjection * float4(ndc, 1.0, 1.0);
    float3 rd = normalize(fw.xyz / fw.w - ro);
    float depth = gDepth.read(px).r;
    float tDepth = u.range.y;
    if (depth < 0.99999) {
        float4 w = frame.invViewProjection * float4(ndc, depth, 1.0);
        tDepth = min(tDepth, length(w.xyz / w.w - ro));
    }

    float2 span = froxelMediumSpan(u, ro, rd);
    if (span.y < span.x) {
        for (uint k = 0u; k < u.slices; ++k) outFog.write(half4(0.0h), uint3(gid, k));
        return;
    }
    bool sunOn = u.dust.w > 0.5;
    float3 toSun = normalize(frame.directionalLightDir);

    float  sunLen = 0.0;            // running: metres of sunlit medium
    float  mediumSeen = 0.0, sunSeen = 0.0;   // the admittance sums, in front of the depth buffer only
    float  t0 = 0.0;
    // Daydream DH-2042 — sampled at the ENDS of each step, and where the two ends disagree the sun's edge is found
    // between them. One sample per step counted the whole step (0.3 m at 8 m away) as lit or not, so neighbouring
    // columns' beams differed by whole steps and a window's beam ended in a staircase.
    const uint kEdgeSteps = 5u;
    float ta = 0.0, ma = 0.0;
    float fa = froxelSunlit(frame, u, shadowMap, mask, cloudShadow, toSun, sunOn, ro, ma);
    for (uint k = 0u; k < u.slices; ++k) {
        float t1 = froxelSliceEnd(u, k);
        // A slice thinner than 0.2 m (the first 2 m or so) is one step, a deeper one two.
        uint sub = t1 - t0 < 0.2 ? 1u : 2u;
        float dts = (t1 - t0) / float(sub);
        for (uint s = 0u; s < sub; ++s) {
            float tb = t0 + float(s + 1u) * dts, mb = 0.0;
            float fb = tb < span.x || tb > span.y ? 0.0 : froxelSunlit(frame, u, shadowMap, mask, cloudShadow, toSun, sunOn, ro + rd * tb, mb);
            float lit = 0.5 * (fa + fb) * dts;
            if (abs(fa - fb) > 0.1) {
                float lo = ta, hi = tb, mid = 0.5 * (fa + fb);
                for (uint e = 0u; e < kEdgeSteps; ++e) {
                    float tm = 0.5 * (lo + hi), mm = 0.0;
                    float fm = froxelSunlit(frame, u, shadowMap, mask, cloudShadow, toSun, sunOn, ro + rd * tm, mm);
                    if ((fm > mid) == (fa > mid)) lo = tm; else hi = tm;
                }
                float edge = 0.5 * (lo + hi);
                lit = fa * (edge - ta) + fb * (tb - edge);
            }
            sunLen += lit;
            if (0.5 * (ta + tb) < tDepth) { mediumSeen += 0.5 * (ma + mb) * dts; sunSeen += lit; }
            ta = tb; ma = mb; fa = fb;
        }
        outFog.write(half4(half(min(sunLen, 60000.0))), uint3(gid, k));
        t0 = t1;
    }
    // Centimetres of medium / of sunlit medium in view (a 40 m column is 4 000; 32 k columns fit a uint).
    uint mc = uint(mediumSeen * 100.0), sc = uint(sunSeen * 100.0);
    if (mc > 0u) atomic_fetch_add_explicit(&counts[0], mc, memory_order_relaxed);
    if (sc > 0u) atomic_fetch_add_explicit(&counts[1], sc, memory_order_relaxed);
}

/// **Lamp beams, per pixel.** A cone's apex is narrower than any fog cell, so the lamps are not in the
/// grid: each shadowed spot's cone is cut against this pixel's view ray analytically (range sphere ∩
/// cone ∩ the depth buffer), and the in-scatter is integrated over that span alone with samples
/// spaced evenly in ANGLE as seen from the lamp — the spacing under which the `1/(d² + r²)` falloff
/// integrates exactly, leaving the samples only the smooth terms (cone profile, phase, shadow,
/// medium). The edge of a beam is therefore the cone's own edge at this pixel, at any distance.
static inline float3 froxelLampBeams(constant FrameUniforms& frame, constant FroxelFogUniforms& u,
                                     const device SpotLight* spots, const device float* spotProfiles,
                                     const device uint* lampIndices,
                                     depth2d_array<float, access::sample> spotAtlas,
                                     texture2d_array<float, access::sample> mask,
                                     float3 ro, float3 rd, float tMax) {
    float sigma = u.lamp.x;
    if (sigma <= 0.0) return float3(0.0);
    constexpr sampler spotSampler(filter::linear, compare_func::less_equal, address::clamp_to_edge);
    float g = clamp(u.lamp.y, -0.95, 0.95);
    // The host lists the SHADOWED spots (an unshadowed one would glow through walls), so a pixel
    // reads only the lamps that can draw a beam, not the whole light table.
    uint lampCount = uint(u.lamp.z);
    const uint kSteps = 8u;
    float3 sum = float3(0.0);
    for (uint n = 0u; n < lampCount; ++n) {
        SpotLight sl = spots[lampIndices[n]];
        float3 D = normalize(sl.direction);
        float co = sl.outerCone;
        // **Where the beam leaves the fixture.** A light's apex is a modelling point (a can's sits
        // 10 cm below the ceiling to clear its housing); its light leaves through the OPENING, a disc
        // of `openingRadius` at `openingOffset` along the axis. The beam the eye sees is the cone that
        // passes through that disc's rim: same axis and angle, apex moved back so the cone is exactly
        // the opening wide at the opening, and nothing drawn behind the opening's plane.
        float3 open = sl.position + D * sl.openingOffset;
        bool hasOpening = sl.openingRadius > 0.0 && co > 1e-3 && co < 0.9999;
        float3 apex = hasOpening ? open - D * (sl.openingRadius * co / sqrt(1.0 - co * co)) : sl.position;
        float3 oc = ro - apex;
        float b = dot(oc, rd);
        float cc = dot(oc, oc);
        float disc = b * b - (cc - sl.radius * sl.radius);
        if (disc <= 0.0) continue;
        float sq = sqrt(disc);
        float ta = max(-b - sq, 0.0), tb = min(-b + sq, tMax);
        if (tb <= ta) continue;
        if (co > 1e-3) {
            // The forward nappe of the outer cone is convex: the ray is inside it over one span.
            // dot(P − A, D)² = co² |P − A|², P = ro + rd t.
            float dv = dot(rd, D), ov = dot(oc, D);
            float qa = dv * dv - co * co;
            float qb = dv * ov - co * co * b;           // half the linear coefficient
            float qc = ov * ov - co * co * cc;
            float r0 = ta, r1 = tb;
            if (abs(qa) > 1e-6) {
                float qd = qb * qb - qa * qc;
                if (qd > 0.0) {
                    float qs = sqrt(qd);
                    r0 = (-qb - qs) / qa; r1 = (-qb + qs) / qa;
                    if (r0 > r1) { float tmp = r0; r0 = r1; r1 = tmp; }
                }
            } else if (abs(qb) > 1e-6) {
                r0 = r1 = -qc / (2.0 * qb);
            }
            // Candidate cuts ta ≤ c0 ≤ c1 ≤ tb: keep the spans whose midpoint is inside the cone.
            float c0 = clamp(r0, ta, tb), c1 = clamp(r1, ta, tb);
            float lo = tb, hi = ta;
            float e0[3] = { ta, c0, c1 }, e1[3] = { c0, c1, tb };
            for (uint k = 0u; k < 3u; ++k) {
                if (e1[k] - e0[k] < 1e-4) continue;
                float3 M = oc + rd * (0.5 * (e0[k] + e1[k]));
                if (dot(M, D) >= co * length(M)) { lo = min(lo, e0[k]); hi = max(hi, e1[k]); }
            }
            if (hi <= lo) continue;
            ta = lo; tb = hi;
        }
        if (hasOpening) {
            float s0 = dot(ro - open, D), dv = dot(rd, D);
            if (abs(dv) < 1e-5) { if (s0 < 0.0) continue; }
            else if (dv > 0.0) ta = max(ta, -s0 / dv);
            else tb = min(tb, -s0 / dv);
            if (tb <= ta) continue;
        }
        // The medium once per span, at its middle: a lamp's own shadow map already ends its beam
        // at the walls, so the room map only has to say whether this span is indoor air at all.
        float m = froxelMedium(u, mask, ro + rd * (0.5 * (ta + tb)));
        if (m <= 0.0) continue;
        // Equi-angular samples about the ray's closest approach to the lamp.
        float tc = -b;
        float h = sqrt(max(cc - b * b + sl.softRadius * sl.softRadius, 1e-2));   // floored at 10 cm, as the surface pass
        float th0 = atan((ta - tc) / h), th1 = atan((tb - tc) / h);
        float w = (th1 - th0) / (h * float(kSteps));
        float3 acc = float3(0.0);
        for (uint k = 0u; k < kSteps; ++k) {
            float th = mix(th0, th1, (float(k) + 0.5) / float(kSteps));
            float tk = tc + h * tan(th);
            float3 P = ro + rd * tk;
            float3 L = P - apex;
            float dist = length(L);
            if (dist < 1e-3) continue;
            float3 Ln = L / dist;
            float coneCos = dot(D, Ln);
            float cone = smoothstep(sl.outerCone, sl.innerCone, coneCos);
            if (cone <= 0.0) continue;
            cone *= illumiSpotProfile(spotProfiles, sl.profileIndex, coneCos);
            float4 ls = sl.shadowMatrix * float4(P, 1.0);
            float3 ln = ls.xyz / ls.w;
            float2 suv = float2(ln.x * 0.5 + 0.5, -ln.y * 0.5 + 0.5);
            if (ln.z > 0.0 && ln.z < 1.0 && all(suv >= 0.0) && all(suv <= 1.0)) {
                cone *= spotAtlas.sample_compare(spotSampler, suv, uint(sl.shadowSliceIndex),
                                                 ln.z - frame.spotShadowBias);
            }
            float window = saturate(1.0 - pow(dist / sl.radius, 4.0));
            // Light travels along Ln and scatters toward the eye (−rd): forward when looking INTO the beam.
            acc += cone * window * window * froxelPhaseHG(-dot(Ln, rd), g);
        }
        sum += sl.color * (acc * (w * sigma * m));
    }
    return min(sum, float3(60000.0));
}

/// Lamp beams at half resolution: one view ray per 2×2 block (its top-left pixel's depth), stored
/// with the distance it was integrated to so the apply kernel can refuse a mismatched neighbour.
kernel void illumi_froxel_fog_lamps(
    texture2d<float, access::read>       gDepth [[texture(0)]],
    texture2d<half,  access::write>      outLamp [[texture(1)]],
    depth2d_array<float, access::sample> spotAtlas [[texture(2)]],
    texture2d_array<float, access::sample> mask  [[texture(3)]],
    constant FrameUniforms&              frame  [[buffer(0)]],
    constant FroxelFogUniforms&          u      [[buffer(1)]],
    const device SpotLight*              spots  [[buffer(2)]],
    const device float*                  spotProfiles [[buffer(3)]],
    const device uint*                   lampIndices [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= outLamp.get_width() || gid.y >= outLamp.get_height()) return;
    uint2 px = min(gid * 2u, uint2(u.width - 1u, u.height - 1u));
    float2 ndc = (float2(px) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 ro = frame.cameraWorldPos;
    float4 fw = frame.invViewProjection * float4(ndc, 1.0, 1.0);
    float3 rd = normalize(fw.xyz / fw.w - ro);
    float depth = gDepth.read(px).r;
    float t = u.range.y;
    if (depth < 0.99999) {
        float4 w = frame.invViewProjection * float4(ndc, depth, 1.0);
        t = min(t, length(w.xyz / w.w - ro));
    }
    float3 beams = froxelLampBeams(frame, u, spots, spotProfiles, lampIndices, spotAtlas, mask, ro, rd, t);
    outLamp.write(half4(half3(beams), half(min(t, 60000.0))), gid);
}

kernel void illumi_froxel_fog_apply(
    texture2d<float, access::read>       gDepth [[texture(0)]],
    texture2d<half,  access::read_write> outHDR [[texture(1)]],
    texture3d<half,  access::sample>     fog    [[texture(2)]],
    depth2d_array<float, access::sample> shadowMap [[texture(3)]],
    constant FrameUniforms&              frame  [[buffer(0)]],
    constant FroxelFogUniforms&          u      [[buffer(1)]],
    const device uint*                   counts [[buffer(2)]],
    texture2d<half, access::read>        lampTex [[texture(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height) return;
    // No lamp beam and no sunlit medium in view: nothing to add anywhere.
    if (u.debug == 0u && !(u.lamp.x > 0.0 && u.lamp.z > 0.5) && (u.dust.w < 0.5 || counts[1] == 0u)) return;
    constexpr sampler fs(filter::linear, address::clamp_to_edge);
    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 ro = frame.cameraWorldPos;
    float4 fw = frame.invViewProjection * float4(ndc, 1.0, 1.0);
    float3 rd = normalize(fw.xyz / fw.w - ro);
    float depth = gDepth.read(gid).r;
    float t = u.range.y;
    if (depth < 0.99999) {
        float4 w = frame.invViewProjection * float4(ndc, depth, 1.0);
        t = min(t, length(w.xyz / w.w - ro));
    }
    if (t <= 1e-3) return;
    if (u.debug == 1u) {
        // Instrument: what the cascades say about the SURFACE in this pixel, pulled 5 cm toward the
        // eye (green = the sun reaches it, red = it does not, blue = no cascade covers it).
        float3 P = ro + rd * max(t - 0.05, 0.0);
        float v = froxelSunVisibility(frame, shadowMap, P);
        float4 lp = frame.shadowVP2 * float4(P, 1.0);
        bool covered = all(abs(lp.xy / lp.w) <= 1.0);
        outHDR.write(half4(covered ? half3(half(1.0 - v), half(v), 0.0h) * 0.5h : half3(0.0h, 0.0h, 0.5h), 1.0h), gid);
        return;
    }

    // The grid holds the running integral at each slice's FAR edge: slice coordinate s (1 at the end
    // of slice 0) lands on texel centre s − ½. Inside slice 0 the integral grows linearly from the eye.
    float D = float(u.slices);
    float tEnd0 = froxelSliceEnd(u, 0u);
    float s = t <= tEnd0 ? 1.0 : 1.0 + (log(t / tEnd0) / u.range.z) * D;
    float nearScale = t < tEnd0 ? t / tEnd0 : 1.0;
    float2 uv = (float2(gid) + 0.5) / (float2(u.gridW, u.gridH) * float(u.tile));
    float sunLen = float(fog.sample(fs, float3(uv, (s - 0.5) / D)).r) * nearScale;

    // Lamp beams, integrated at half resolution (`illumi_froxel_fog_lamps`; rgb = the beam, a = the
    // distance it was integrated to) and brought up with a bilinear weight that drops any texel
    // integrated to a different depth — a beam behind a chair's edge does not smear onto the chair.
    float3 add = float3(0.0);
    if (u.lamp.x > 0.0 && u.lamp.z > 0.5) {
        int2 hs = int2(lampTex.get_width(), lampTex.get_height());
        float2 hp = (float2(gid) + 0.5) * 0.5 - 0.5;
        int2 h0 = int2(floor(hp));
        float2 fr = hp - float2(h0);
        float3 acc = float3(0.0); float wsum = 0.0;
        float3 nearest = float3(0.0); float nearestD = 1e30;
        for (int j = 0; j < 4; ++j) {
            int2 o = int2(j & 1, j >> 1);
            half4 v = lampTex.read(uint2(clamp(h0 + o, int2(0), hs - 1)));
            float dz = abs(float(v.a) - t) / max(t, 1e-3);
            float wb = (o.x == 1 ? fr.x : 1.0 - fr.x) * (o.y == 1 ? fr.y : 1.0 - fr.y);
            float w = wb / (1e-3 + dz * dz * 400.0);
            acc += float3(v.rgb) * w; wsum += w;
            if (dz < nearestD) { nearestD = dz; nearest = float3(v.rgb); }
        }
        add = wsum > 1e-4 ? acc / wsum : nearest;
    }
    if (u.dust.w > 0.5 && counts[0] > 0u && sunLen > 0.0) {
        float A = float(counts[1]) / float(counts[0]);
        float sigmaDust = u.dust.x * saturate(A / max(u.dust.z, 1e-4));
        float3 toSun = normalize(frame.directionalLightDir);
        add += frame.directionalLightColor
             * (sigmaDust * froxelPhaseHG(dot(rd, toSun), clamp(u.dust.y, -0.95, 0.95)) * sunLen);
    }
    if (add.x + add.y + add.z <= 0.0) return;
    half4 prev = outHDR.read(gid);
    outHDR.write(half4(prev.rgb + half3(add), prev.a), gid);
}

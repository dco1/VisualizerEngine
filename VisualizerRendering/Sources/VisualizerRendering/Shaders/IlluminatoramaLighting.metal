// ── ILLUMINATORAMA — DEFERRED LIGHTING ──────────────────────────────────────
//
// Cascaded shadow sampling, the BRDF lobes, LTC area lights, contact shadows,
// the deferred resolve kernel, and the subsurface blur/composite that follows it.

#include <metal_stdlib>
#include "IlluminatoramaApertureGrid.h"
#include "IlluminatoramaSpotProfile.h"
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaNormalFootprint.h"
#include "IlluminatoramaLightTiles.h"
#include "IlluminatoramaCloudShadow.h"
#include "IlluminatoramaAOV.h"
// S4.1 — ray-traced soft sun shadows in this kernel's `kLightingRTSunShadow`
// variant. The header carries the shared RNG (`pcgHash`/`rnd`) and disc sampling
// (`coneSample`) plus <metal_raytracing>; the non-RT variant dead-strips the
// whole path at pipeline-specialization time.
#include "IlluminatoramaSecondary.h"
#include "IlluminatoramaLiveGI.h"   // Daydream DH-1567 — the live GI probe grid
// DH-1014 — the layered BSDF's energy bookkeeping (multiscatter, the diffuse base's share,
// the sheen LUT) and the cloth-sheen lobe itself, shared with the DFG bake + the RT kernel.
#include "IlluminatoramaBSDF.h"
#include "IlluminatoramaSpecularBand.h"
#include "IlluminatoramaLeafOptics.h"
#include "IlluminatoramaHairBSDF.h"
using namespace metal;

static inline float distributionGGX(float NdotH, float roughness) {
    float a  = roughness * roughness;
    float a2 = a * a;
    float d  = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / (M_PI_F * d * d + 1e-7);
}

/// Daydream DH-1306 — the direct lobe's D toward a light of angular radius `sourceTan`.
/// `relative` false ⇒ `distributionGGX` exactly (the absolute `+1e-7` guard, which clips the peak
/// below roughness ~0.2: 24 % kept at 0.1, 0.1 % at 0.05). `relative` true ⇒ the path lane's
/// relative-guarded `pathGGXD`, with the lobe convolved by the source's disc — √(α² + (ρ/2)²),
/// unit energy preserved (the coat's `layeredCoatDirect` form). A point (`sourceTan` 0) is the
/// ideal GGX peak, 1/(π α²).
static inline float distributionGGXSource(float NdotH, float roughness, float sourceTan, bool relative) {
    if (!relative) return distributionGGX(NdotH, roughness);
    float a = roughness * roughness;
    float aEff = min(1.0, sqrt(a * a + 0.25 * sourceTan * sourceTan));
    return pathGGXD(aEff, NdotH);
}

static inline float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

static inline float3 worldPosFromDepth(float2 ndcXY, float depth, float4x4 invViewProj) {
    float4 clip = float4(ndcXY, depth, 1.0);
    float4 world = invViewProj * clip;
    return world.xyz / world.w;
}

// ── Cascaded shadow sampling (Phase 2.5) ─────────────────────────────────────
//
// Per pixel: pick a cascade from the view-space depth, project worldPos into
// that cascade's light space, then PCF-compare against the depth slice. The
// returned float is "sun visibility" in [0, 1] — 1 = lit, 0 = fully shadowed.

static inline uint pickCascade(float viewZ, float3 splits) {
    // viewZ here is a positive distance from the camera (i.e. -view.z), so
    // cascades fall into [0, splits.x), [splits.x, splits.y), [splits.y, splits.z).
    if (viewZ < splits.x) return 0u;
    if (viewZ < splits.y) return 1u;
    return 2u;
}

static inline float sampleCascade(
    depth2d_array<float, access::sample> shadowMap,
    sampler                              shadowSampler,
    float3 worldPos,
    float4x4 cascadeVP,
    uint cascade,
    float bias,
    uint pcfRadius
) {
    float4 lp = cascadeVP * float4(worldPos, 1.0);
    float3 ndc = lp.xyz / lp.w;
    // Outside the cascade's frustum → fall back to "lit" so we don't shadow
    // pixels that simply aren't covered by this cascade.
    if (any(abs(ndc.xy) > 1.0) || ndc.z < 0.0 || ndc.z > 1.0) return 1.0;
    float2 uv = float2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    float refZ = ndc.z - bias;

    if (pcfRadius == 0u) {
        return shadowMap.sample_compare(shadowSampler, uv, cascade, refZ);
    }
    // 3×3 PCF (radius 1) or 5×5 (radius 2). The sample_compare hardware filter
    // gives us bilinear-filtered comparisons per tap, so a small grid here is
    // usually enough for nice soft contact shadows.
    // The (2r+1)^2 grid of bilinear compares at whole-texel offsets is one fixed kernel over the
    // (2r+2)^2 texels they touch: per axis the weights are [1-f, 1, ..., 1, f] (f = the bilinear
    // fraction). Fetch those texels' compare results with (r+1)^2 gathers (4 each) and weight them:
    // the same filter in under half the texture operations (9 sample_compare -> 4 gather_compare at r = 1).
    int r = int(min(pcfRadius, 2u));
    float2 size = float2(shadowMap.get_width(), shadowMap.get_height());
    float2 pt = uv * size - 0.5;
    float2 b = floor(pt), f = pt - b;
    float sum = 0.0;
    for (int qy = 0; qy <= r; ++qy) {
        // Rows b-r+2qy (top) and b-r+2qy+1 (bottom); their weights in the [1-f, 1, ..., 1, f] pattern.
        float wt = (qy == 0) ? 1.0 - f.y : 1.0;
        float wb = (qy == r) ? f.y : 1.0;
        for (int qx = 0; qx <= r; ++qx) {
            float wl = (qx == 0) ? 1.0 - f.x : 1.0;
            float wr = (qx == r) ? f.x : 1.0;
            // The corner shared by the quad's four texels: a gather there returns exactly them.
            float2 corner = (b + float2(float(2 * qx - r + 1), float(2 * qy - r + 1))) / size;
            float4 g = shadowMap.gather_compare(shadowSampler, corner, cascade, refZ);
            // Metal's gather order: x (left, bottom), y (right, bottom), z (right, top), w (left, top).
            sum += g.w * wl * wt + g.z * wr * wt + g.x * wl * wb + g.y * wr * wb;
        }
    }
    return sum / float((2 * r + 1) * (2 * r + 1));
}

// ── Phase 4.42 — function-constant specialization of illumi_lighting (WWDC23 #10127) ──
//
// These gate the lighting kernel's STABLE per-config feature branches at COMPILE
// time. The Metal compiler constant-folds the branch and dead-code-eliminates the
// untaken path (and drops its register pressure) — the "Optimize GPU renderers with
// Metal" headline technique. The host (IlluminatoramaRenderer) sets them via
// MTLFunctionConstantValues and the shared cache memoises ONE pipeline variant per
// combination, so the lab's runtime A/B toggles still work (a toggle compiles its
// variant once, then hits the cache). Only flags that are constant across frames for
// a given config live here — per-frame-flipping flags (taa/ssao/ssr IsFirstFrame) and
// float intensities stay runtime in FrameUniforms.
//
// INVARIANT: each constant MUST equal the matching `frame.*Enabled` uniform the host
// still writes — both are derived from the same Swift Bool in `updateFrameUniforms`
// and `lightingFeatureConstants()`. The uniforms are kept (struct layout is shared
// Swift↔Metal) but no longer read by this kernel.
constant bool kLightingIBLEnabled          [[function_constant(0)]];
constant bool kLightingShadowEnabled       [[function_constant(1)]];
constant bool kLightingDFGLUTEnabled       [[function_constant(2)]];
// S4.1 — ray-traced soft sun shadows (Export Photo lane, opt-in). When true the
// kernel REPLACES `sunVisibility`'s cascade-map answer with cone-sampled shadow
// rays traced against the TLAS at buffer(8) — a physically-sized penumbra the
// cascades cannot produce (their blur is a fixed PCF footprint, not distance-
// proportional). The host sets this bit only when the TLAS is live
// (`rtSunSoftShadowsEnabled && rtTLASActive`), so the accel binding below is
// present exactly when the bit is.
constant bool kLightingRTSunShadow         [[function_constant(5)]];
// Daydream DH-1304 — the per-term AOV capture (`IlluminatoramaAOV.h`). Defined and true ONLY in
// the capture variants the host builds while `aovCaptureEnabled`; every other variant (the
// default, the rate variants, every Visualizer host) leaves it undefined ⇒ false ⇒ the writes
// below are dead code and the kernel is the one it always was. (Indices 6 / 7 are the shading-rate
// pair, declared further down beside the code they gate.)
constant bool kLightingAOVEnabledFC        [[function_constant(8)]];
constant bool kLightingAOVEnabled = is_function_constant_defined(kLightingAOVEnabledFC) && kLightingAOVEnabledFC;

#include "IlluminatoramaSunPenumbra.h"

// One cascade's answer, everything that depends on the cascade index in one place.
// Factored out of `sunVisibility` for S1.4 (cascade-split blending), which needs to
// evaluate TWO cascades for the pixels inside a boundary's fade band — every one of
// the three cascade-dependent quantities below (matrix, depth bias, normal-offset
// push) has to travel with the index, and having them inline made a second
// evaluation impossible without duplicating them.
static inline float4x4 cascadeViewProj(constant FrameUniforms& frame, uint cascade) {
    if (cascade == 0u) return frame.shadowVP0;
    if (cascade == 1u) return frame.shadowVP1;
    return frame.shadowVP2;
}

// World size of one shadow-map texel in `cascade`. Derived from the cascade's ortho extent: the
// first matrix row's linear length is 1/radius, and the map spans 2·radius across `width` texels.
static inline float cascadeTexelWorld(constant FrameUniforms& frame, uint cascade, uint mapWidth) {
    float4x4 vp = cascadeViewProj(frame, cascade);
    float3 row0 = float3(vp[0][0], vp[1][0], vp[2][0]);
    return 2.0 / max(length(row0), 1e-6) / float(mapWidth);
}

// `pushTexelWorld` is the texel size the normal offset below is scaled by. It is the caller's,
// not this cascade's own, so that two cascades blended at a split can push the receiver by the
// SAME world distance (DH-1450 — see `sunVisibility`). It is never smaller than this cascade's
// own texel, which is what keeps the offset acne-free.
static inline float cascadeVisibility(
    depth2d_array<float, access::sample> shadowMap,
    sampler                              shadowSampler,
    constant FrameUniforms&              frame,
    float3 worldPos,
    float3 N,
    float  slope,
    uint   cascade,
    uint   pcfRadius,
    float  pushTexelWorld,
    depth2d<float, access::read> gDepth,
    SunDisc disc,
    thread float& sharp       // how sharp the shadow's edge is here: 1 = draw it as it is
) {
    // Slope-scaled depth bias — surfaces nearly parallel to the light direction
    // need more bias to avoid acne, but biasing too much causes peter-panning.
    float bias = frame.shadowBias + frame.shadowSlopeBias * slope;
    // Outer cascades cover larger world extents, so a fixed bias becomes too
    // tight in light-NDC space — scale by cascade index.
    bias *= (1.0 + float(cascade) * 0.5);

    float4x4 cascadeVP = cascadeViewProj(frame, cascade);

    // Normal-offset bias. Depth bias along the light ray peter-pans grazing
    // surfaces (it scales with 1-NdotL, so walls detach from their contact
    // line — the classic offset artifact). Instead push the *receiver sample*
    // out along its own surface normal by ~1 shadow texel of WORLD size, so a
    // flat top no longer samples its own occluder (kills self-shadow acne)
    // while the in-plane shift barely moves the shadow edge. Texel world size
    // is `cascadeTexelWorld` — passed in by the caller (see the note on the signature).
    float  texelWorld = pushTexelWorld;
    // How far the sample must be pushed is set by TWO things, and the old factor
    // `(0.4 + 0.8 * slope)` — a 0.4…1.2 ramp, then clamped to an absolute 6 mm — carried
    // only a weak version of one of them.
    //
    // One texel of the map spans `texelWorld` across the receiver, and the depth stored for
    // it is the surface's depth at the texel CENTRE. So the depth error a receiver sees is
    // its own depth gradient across that texel — and for a surface lying at angle θ to the
    // light, that gradient is `texelWorld * tan(θ)`. The tangent is the whole story: it is 0
    // for a surface facing the light and diverges as the surface turns edge-on. At the
    // 6.8° golden-hour sun this app opens with, the ground sits at θ ≈ 83° to the sun, so
    // tan(θ) ≈ 8.4 — the old ramp topped out at 1.2, seven times short, and the 6 mm clamp
    // then removed even that. A 6 mm push along the normal converts to 6 mm × NdotL = 0.7 mm
    // of depth at this angle, against a quantisation error of ~60 mm.
    //
    // So the ground shadowed ITSELF across the whole cascade — measured on the launch
    // document as **17.4 % of the sun lost** by open ground merely for being inside the
    // cascade's box, with the box's rim drawn on the yard as a hard-edged polygon (DH-0617;
    // Danny: "a workable space in the canvas is showing a darker space"). PCF was hiding part
    // of it — with `shadowPcfRadius 0` the same measurement reads 22.3 %, which is the tell
    // that it is acne and not a shadow.
    //
    // Scaling by tan(θ) fixes the term rather than the symptom, and it is self-limiting where
    // it matters: a surface facing the light gets ~0.4 texels exactly as before, so nothing
    // that was tuned against head-on geometry moves — the wall-foot seal and the contact
    // shadows are untouched. The cap stays TEXEL-relative (the quantity the error is actually
    // made of) instead of an absolute distance, with a generous absolute backstop so a 200 m
    // context cascade cannot push a sample by metres.
    // …and the push has to clear the PCF KERNEL, not just the centre tap. Every tap compares
    // the SAME biased depth against a texel up to `pcfRadius` away, and each texel of that
    // reach is another `texelWorld * tan(θ)` of the receiver's own recession. So the offset
    // that makes the centre tap safe still leaves the outer taps landing on the receiver —
    // which is why a first cut of this fix measured clean in the mid field and still drew the
    // cascade box's rim and corners across the far ground, where the outer cascade's texel is
    // coarsest (Danny, on siterect-baseline-smd20.png: "i am still seeing the edges and
    // corners of the polygon at the top of the image").
    float  ndotl    = clamp(1.0 - slope, 0.0, 1.0);
    float  tanTheta = sqrt(saturate(1.0 - ndotl * ndotl)) / max(ndotl, 0.02);
    float  pcfReach = 1.0 + float(min(pcfRadius, 2u));   // centre tap + the kernel's reach
    float3 biasedPos = worldPos
                     + N * min(texelWorld * clamp(tanTheta, 0.4, 12.0) * pcfReach, 0.25);

    if (disc.angle > 0.0)
        return sampleCascadeDisc(shadowMap, shadowSampler, gDepth, frame, worldPos, biasedPos, cascadeVP, cascade, bias, pcfRadius, disc, sharp);
    return sampleCascade(shadowMap, shadowSampler, biasedPos,
                         cascadeVP, cascade, bias, pcfRadius);
}

// ── S1.4 — cascade-split blending ────────────────────────────────────────────
//
// Fraction of a cascade's own depth range, at its FAR end, over which its answer
// cross-fades into the next cascade's. `pickCascade` alone is a hard select, and
// the three quantities above ALL change with the index at once: the PCF kernel's
// world footprint (each cascade is fitted to its own sub-frustum sphere, so the
// outer ones are several times coarser), the depth bias, and the normal-offset
// push. A shadow edge crossing a split therefore kinks, and open ground picks up
// a line — the artefact this fixes.
//
// 0.10 is the usual figure and it costs what it looks like: only pixels inside
// the band take the second tap, i.e. ~10 % of the *depth* range of the cascades
// that have a successor (cascade 2 has none), and far less than 10 % of a typical
// frame's pixels. Outside the band `t == 0` and this is bit-identical to the hard
// select, so nothing but the seam moves.
// RAISED 0.10 → 0.30 when the normal offset gained its grazing-angle term. The offset is
// texel-relative and each cascade owns a different texel, so the sample displacement now JUMPS
// at a split — ~10 cm between the outer two here — and a shadow edge crossing one kinked by
// 9.66 px against an 8.0 px bar (`testCascadeSplitDoesNotKinkAShadowEdgeCrossingIt`). Widening
// the band spreads that step into a gradient across three times the depth. The cost is the one
// the constant already documents — a second cascade tap for pixels inside the band — now paid
// over 30 % of a cascade's depth range rather than 10 %.
constant float kCascadeBlendFraction = 0.30;

static inline float sunVisibility(
    depth2d_array<float, access::sample> shadowMap,
    sampler                              shadowSampler,
    constant FrameUniforms&              frame,
    float3 worldPos,
    float3 N,
    float  NdotL,
    depth2d<float, access::read> gDepth,
    SunDisc disc,
    thread float& sharp       // how sharp the shadow's edge is here: 1 = draw it as it is
) {
    if (!kLightingShadowEnabled) return 1.0;  // function_constant(1) — see decls above
    // Pick the cascade from view-space depth. We use -view.z (positive
    // distance) so the splits in frame.cascadeSplitsView are also positive.
    float4 vp = frame.view * float4(worldPos, 1.0);
    float viewDist = -vp.z;
    float3 splits = frame.cascadeSplitsView.xyz;
    uint cascade = pickCascade(viewDist, splits);
    float slope = clamp(1.0 - NdotL, 0.0, 1.0);

    // ── DH-1450: one push for both sides of a split ──────────────────────────────────────
    // The normal offset in `cascadeVisibility` moves the lookup sideways by
    // push · tanθ along the light, and the push is texel-relative — so each cascade drew the
    // shadow edge at a DIFFERENT place (measured on a wall's shadow at a 29.5° sun:
    // 30 / 61 / 160 mm for cascades 0 / 1 / 2, ≈ 3·texel·tan²θ). A visibility cross-fade cannot
    // reconcile two edges further apart than their penumbra: the 50 % crossing stays on the
    // first edge until t = ½ and then JUMPS to the second, which is the kink (≈ 3 px at
    // 15 m). So the push is made continuous instead: over the band-length stretch BEFORE the
    // fade, this cascade's push eases from its own texel up to the next cascade's, and inside
    // the fade both taps push by that same next-cascade texel. The two taps then look up the
    // same world point and agree on where the edge is, and the edge's displacement changes
    // smoothly with depth instead of stepping. The push is never below the texel of the
    // cascade being sampled, so no tap gains acne; the cost is the coarser cascade's
    // (already shipping) offset arriving one band-length early.
    uint  mapW   = shadowMap.get_width();
    float texelC = cascadeTexelWorld(frame, cascade, mapW);
    float pushTexel = texelC;
    float t = 0.0;
    if (cascade < 2u) {
        float nearZ = (cascade == 0u) ? 0.0 : splits.x;
        float farZ  = (cascade == 0u) ? splits.x : splits.y;
        float band  = (farZ - nearZ) * kCascadeBlendFraction;
        if (band > 1e-4) {
            float rampStart = (cascade == 0u) ? (farZ - 2.0 * band) : nearZ;
            float r = saturate((viewDist - rampStart) / max(farZ - band - rampStart, 1e-4));
            r = r * r * (3.0 - 2.0 * r);
            pushTexel = mix(texelC, cascadeTexelWorld(frame, cascade + 1u, mapW), r);
            t = saturate((viewDist - (farZ - band)) / band);
            // Ease the ramp (DH-1450): smoothstep has zero slope at both ends, so the fade
            // leaves each cascade tangentially rather than stopping dead at the split.
            t = t * t * (3.0 - 2.0 * t);
        }
    }

    float v = cascadeVisibility(shadowMap, shadowSampler, frame, worldPos, N, slope, cascade,
                                frame.shadowPcfRadius, pushTexel, gDepth, disc, sharp);

    // Inside the last `kCascadeBlendFraction` of this cascade's range, fade into the
    // next one. `cascade == 2` is the outermost, so it has nothing to fade into (its
    // far edge is `shadowMaxDistance`, where `sampleCascade` already falls back to
    // "lit" — a different boundary with a different fix).
    if (t > 0.0) {
        float vNext = cascadeVisibility(shadowMap, shadowSampler, frame,
                                        worldPos, N, slope, cascade + 1u,
                                        frame.shadowPcfRadius, pushTexel, gDepth, disc, sharp);
        v = mix(v, vNext, t);
    }
    return v;
}

// ── S4.1 — ray-traced soft sun shadows (the kLightingRTSunShadow variant) ────
//
// Replaces `sunVisibility`'s cascade-map answer with `rtSunShadowRayCount` shadow
// rays cone-sampled across the sun's angular disc (`rtSunShadowAngle`, radians)
// and traced against the TLAS. The penumbra this produces WIDENS with distance
// from the occluder — the physical behaviour a fixed-footprint PCF blur cannot
// reproduce. The contact-shadow multiply at the call site composes after it,
// exactly as it does over the shadow-map answer.
//
// Ray mask: 0x01 (opaque) + 0x04 (invisible occluder) — the C3 transport-ray
// convention (`rtTransportRayMask`), same as the RT-instanced sun loop. Glass
// (0x02) is excluded so a clear pane does not cast a fully hard opaque shadow.
//
// 0x04 was MEASURED both ways on the real document (s41-softsun-doc-off/phys,
// 2026-08-16) before this was settled. The shadow-map arm lights a roofless
// dollhouse interior at ≈25 % sun — the ceiling slab IS in the cascade map, but
// PCF softness leaks that much through. The traced arm cannot reproduce a leak:
// WITH 0x04 the interiors read −19 mean luma vs today (airtight slab shadow,
// the documented "slabs are invisible sun-blockers by day" intent); WITHOUT it
// they read +58 (fully sunlit — three times farther from the shipped look, and
// against the doctrine). So the slab stays an occluder here; the residual −19
// is flagged as a Danny look-call in known-issues § S4.1.
constant uint kRTSunShadowRayMask = 0x01 | 0x04;
// Below this unshadowed luminance (HDR, pre-exposure) a portal's visibility is not traced —
// the light's whole contribution is under a rounding error of the frame's exposure range.
constant float kRTAreaShadowSkipLuma = 0.002;
/// FrameUniforms.frameFlags bit 15 (32768) — Daydream DH-0952 (`IlluminatoramaRenderer.skipHandedApertures`):
/// the deferred kernel does not evaluate a window aperture whose share is handed to the traced pass
/// this frame (see the area-light loop). The term cancels, so this only removes dead work.
#define kFrameFlagSkipHandedApertures 32768u
/// FrameUniforms.frameFlags bit 16 (65536) — Daydream DH-1406 (`IlluminatoramaRenderer.spotOpeningDiscEnabled`):
/// a spot with an `openingRadius` lights the primary from its real emitting DISC (`illumiSpotDiscLaw`).
#define kFrameFlagSpotOpeningDisc 65536u
/// Beyond this many opening radii the far law averages the rim feather over ONE tap (the disc's centre) instead
/// of four — the perf half of DH-1406 (hero orbit lighting +0.45 ms with four taps everywhere).
constant float kSpotDiscFeatherTapsRadii = 20.0;

// ── Daydream DH-1406 — the deferred spot's OPENING DISC ─────────────────────────────────────────────
//
// Since DH-1363 inc. 2 a path vertex draws a lamp's NEE target uniformly on the fixture's opening disc
// (radius `openingRadius`, plane ⊥ the axis at `openingOffset` from the apex) and evaluates the cone's own
// law FROM the sampled point: rim feather × IES row × N·L × 1/(d² + soft²) × window. The deferred pass —
// which owns every lane's PRIMARY lamps — lit from the apex as a point, so a wall beside a sconce took one
// law at the primary and another at every bounce. Here the same integral, deterministically (no noise):
//   E(P) = mean over the disc of g(o) / (|P − o|² + soft²),   g = feather · IES · N·L
//        = M(P) · ⟨g⟩_w,   M = the disc mean of 1/(d² + soft²) — EXACT, closed form below,
//                          ⟨g⟩_w = g's mean weighted by each point's own 1/(d² + soft²).
// ⟨g⟩_w is exact when g is constant over the disc. Near the disc (< 6 radii) it is a fixed ring rule
// (4 + 8 taps, 4 + 8 + 12 + 16 inside 2 radii; equal-area radii, odd rings turned half a step: symmetric, so a g
// linear across the disc integrates exactly); far from it (> 10 radii) the feather is averaged over four
// taps (one, the centre's, past kSpotDiscFeatherTapsRadii, where M takes its 1/d² limit too) and N·L is its
// exact disc mean CLIPPED at the receiver's horizon (computed only where that plane cuts the disc) — what a sconce's mouth needs, since the wall it hangs on cuts
// through its disc and only the part in front of the wall lights it. Between 6 and 10 radii the two blend.
// Checked against a 400 k-sample Monte-Carlo of the same integral (sconce half-moon / cylinder, wall and
// floor, can and lamp pools): within 0.03 st wherever E > 1 % of the peak, except the hottest wall point under
// a half-moon mouth (−0.13 st) and a lamp pool's outermost fringe (0.11 st at 1.5 % of the peak). The apex
// law it replaces is off by +1.8 st (hot wedge) to −0.46 st (the wall a metre below) on the same sconce.

/// Mean of 1/(z² + |q − o|²) over a uniform disc of radius r, P at height z off the disc's plane and radial
/// offset s from its axis — exact. With B = s² + z² − r² and Q = √((r² + z² − s²)² + 4s²z²):
///   M = ln(1 + ε) / r²,  ε = 2r² / (Q + B)  (B ≥ 0),  ε = (Q − B) / (2z²)  (B < 0)
/// (one identity, Q² − B² = 4r²z², in the form that does not cancel). On the axis it is ln(1 + r²/z²)/r²;
/// far away ε → r²/d², M → 1/d². A source-size `soft` enters as z² → z² + soft², exactly.
static inline float illumiDiscMeanInvSq(float z, float s, float r) {
    float r2 = r * r, z2 = max(z * z, 1e-6), s2 = s * s;
    float B = s2 + z2 - r2;
    float A = r2 + z2 - s2;
    float Q = sqrt(A * A + 4.0 * s2 * z2);
    float e = B >= 0.0 ? 2.0 * r2 / max(Q + B, 1e-12) : (Q - B) / (2.0 * z2);
    float l = e < 1e-3 ? e * (1.0 - e * (0.5 - e * (1.0 / 3.0))) : log(1.0 + e);   // log1p, no cancellation
    return l / r2;
}

/// The deferred spot's law from its opening disc. Returns the attenuation to hand `brdf` (per unit light
/// colour, before shadow visibility; divided by N·L of the returned `Lout` so `brdf`'s own N·L restores E for
/// the diffuse lobe) and the representative direction in `Lout`; `distOut` = distance to the disc centre.
/// 0 ⇒ the light does not reach P. `nearRings` / `rimTaps` false: the caller knows P stands 10 / 20 opening radii off, where neither has a say.
static inline float illumiSpotDiscLaw(const device SpotLight& sl, float3 P, float3 N, const device float* spotProfiles,
                                      thread float3& Lout, thread float& distOut, bool nearRings = true, bool rimTaps = true) {
    float3 ax = normalize(sl.direction);
    float  r  = sl.openingRadius;
    float3 c  = sl.position + ax * sl.openingOffset;
    float3 v  = P - c;
    float  dc = length(v);
    distOut = dc;
    Lout = -v / max(dc, 1e-4);
    if (dc > sl.radius) return 0.0;
    // Conservative early outs (exact zeros, no approximation) at the apex law's cost: every point of the disc
    // lies within angle δ = asin(r/dc) of its centre as seen from P, so if the centre is more than δ outside the
    // outer cone no tap can be inside it; and N·(o − P) ≤ N·(c − P) + |N⊥|·r, so if that bound is ≤ 0 the whole
    // disc is behind the receiver.
    {
        float sd = min(r / max(dc, 1e-4), 1.0), cd = sqrt(max(1.0 - sd * sd, 0.0));
        float so = sqrt(max(1.0 - sl.outerCone * sl.outerCone, 0.0));
        // (only while θ_outer + δ < π, where the cosine is still monotone: δ < 30° and θ_outer < 120°)
        if (dc > 2.0 * r && sl.outerCone > -0.5 && dot(ax, -Lout) < sl.outerCone * cd - so * sd) return 0.0;
        float3 Nq = N - dot(N, ax) * ax;
        if (dot(N, -v) + length(Nq) * r <= 0.0) return 0.0;
    }
    float  soft2 = sl.softRadius * sl.softRadius;
    float  bulbFloor = max(sl.bulbRadius * sl.bulbRadius, 1e-4);
    float  u  = dc / max(r, 1e-4);
    bool   tapped = rimTaps && u < kSpotDiscFeatherTapsRadii;   // past it no tap is drawn: no basis, and M is its far limit
    float  M;
    if (tapped) {
        float z = dot(v, ax);
        float s = length(v - z * ax);
        M = illumiDiscMeanInvSq(sqrt(z * z + soft2), s, r);
    } else {
        M = 1.0 / (dc * dc + soft2);   // the closed form's limit, within (r/d)² < 0.25 % here
    }
    M = min(M, 1.0 / bulbFloor);                     // + the path lane's bulb floor
    float  q4 = dc / sl.radius; q4 *= q4;
    float  window = saturate(1.0 - q4 * q4);
    float  tFar = nearRings ? saturate((u - 6.0) * 0.25) : 1.0;
    float3 Lc = Lout;

    float3 t = float3(0.0), bt = float3(0.0);
    if (tapped) {
        t  = normalize(abs(ax.y) < 0.999 ? cross(ax, float3(0.0, 1.0, 0.0)) : cross(ax, float3(1.0, 0.0, 0.0)));
        bt = cross(ax, t);
    }
    // Far: the feather × IES averaged over four taps at r/√2 (the disc's second moment, exact for a feather
    // that is quadratic across it — the pool's rim blurs by the disc as it does on the path lane), N·L its
    // exact clipped disc mean (α = a / (b r) in the unit disc).
    float Efar = 0.0;
    float3 Lfar = Lc;
    if (tFar > 0.0) {
        float g = 0.0;
        if (tapped) {
            for (uint k = 0u; k < 4u; ++k) {
                float2 o = float2(k == 0u || k == 3u ? 0.5 : -0.5, k < 2u ? 0.5 : -0.5);   // the four diagonals, r/√2 out
                float3 Lk = normalize(c + (t * o.x + bt * o.y) * r - P);
                float cc = dot(ax, -Lk);
                float gk = smoothstep(sl.outerCone, sl.innerCone, cc);
                if (gk > 0.0) g += 0.25 * gk * illumiSpotProfile(spotProfiles, sl.profileIndex, cc);
            }
        } else {
            // Past kSpotDiscFeatherTapsRadii the disc subtends < r/d ≈ 3° — far under any feather's width — so
            // the four-tap mean is the centre's value to (r/d)²: one tap, the apex law's cost.
            float cc = dot(ax, -Lc);
            g = smoothstep(sl.outerCone, sl.innerCone, cc);
            if (g > 0.0) g *= illumiSpotProfile(spotProfiles, sl.profileIndex, cc);
        }
        if (g > 0.0) {
            float  a  = dot(N, -v);                       // N·(c − P)
            float3 Np = N - dot(N, ax) * ax;              // N's part in the disc's plane
            float  br = length(Np) * r;
            float nlMean;
            if (br < 1e-6 || abs(a) >= br) {
                // The receiver's plane misses the disc: wholly in front (the clipped mean is N·(c − P) exactly)
                // or wholly behind (0). Only a plane cutting the disc — the sconce's own wall — needs the integral.
                nlMean = max(a, 0.0);
            } else {
                float al = a / br, be = clamp(-al, -1.0, 1.0), sq = sqrt(max(1.0 - be * be, 0.0));
                float I1 = 0.5 * (acos(be) - be * sq);
                float I2 = (1.0 / 3.0) * sq * sq * sq;
                float I3 = M_PI_F / 16.0 - 0.125 * (asin(be) - be * sq * (1.0 - 2.0 * be * be));
                float f  = al >= 1.0 ? al : (al <= -1.0 ? 0.0 : (2.0 / M_PI_F) * (al * I1 + I2));
                nlMean = br * f;
                // The lit part's centroid (weight a + x), so the direction handed to brdf faces P's lit side.
                if (f > 0.0) {
                    float xbar = clamp((2.0 / M_PI_F) * (al * I2 + I3) / f, -1.0, 1.0);
                    Lfar = normalize(c + Np * (xbar / length(Np)) * r - P);
                }
            }
            Efar = g * nlMean / max(dc, 1e-4);
        }
    }
    // Near: fixed rings of taps, each weighted by its own 1/(d² + soft²) — two rings (4 + 8) to 6 radii,
    // four (4 + 8 + 12 + 16) inside 2 radii, where the wall's horizon and the rim feather cut the disc hardest: on a
    // sconce's wall 4 cm past the mouth (u 1.64) two rings read +0.25 st, three +0.10, four +0.045 vs a 2 M-sample
    // Monte-Carlo of the same integral; past 2.4 radii every rule is within 0.01 st.
    float Enear = 0.0;
    float3 Lnear = Lc;
    if (tFar < 1.0) {
        float sw = 0.0, swg = 0.0;
        float3 sL = float3(0.0);
        uint nR = u < 2.0 ? 4u : 2u;
        float inv = 1.0 / float(2u * nR * (nR + 1u));                     // taps in all: equal area per tap
        uint before = 0u;
        for (uint i = 0u; i < nR; ++i) {
            uint cnt = 4u * (i + 1u);
            float rho = r * sqrt((float(before) + 0.5 * float(cnt)) * inv);   // the ring's equal-area midpoint
            float ph0 = (i & 1u) != 0u ? M_PI_F / float(cnt) : 0.0;         // odd rings turned half a step
            for (uint k = 0u; k < cnt; ++k) {
                float ph  = ph0 + float(k) * (2.0 * M_PI_F / float(cnt));
                float3 o  = c + t * (rho * cos(ph)) + bt * (rho * sin(ph));
                float3 toL = o - P;
                float d2  = max(dot(toL, toL), 1e-8);
                float3 L  = toL * rsqrt(d2);
                float w   = 1.0 / max(d2 + soft2, bulbFloor);
                float cc  = dot(ax, -L);
                float g   = smoothstep(sl.outerCone, sl.innerCone, cc);
                if (g > 0.0) g *= illumiSpotProfile(spotProfiles, sl.profileIndex, cc) * saturate(dot(N, L));
                sw += w; swg += w * g; sL += (w * g) * L;
            }
            before += cnt;
        }
        if (swg > 0.0) { Lnear = normalize(sL); Enear = swg / sw; }
    }
    float E = mix(Enear, Efar, tFar);
    float3 L = tFar <= 0.0 ? Lnear : (tFar >= 1.0 ? Lfar : normalize(mix(Lnear, Lfar, tFar)));
    float nlL = saturate(dot(N, L));
    Lout = L;
    if (E <= 0.0 || nlL <= 1e-4) return 0.0;
    return M * window * window * E / nlL;
}

static inline float rtSunSoftVisibility(
    instance_acceleration_structure accel,
    constant FrameUniforms&         frame,
    float3 worldPos,
    float3 N,
    float3 Ld,
    uint2  gid
) {
    // DH-0856 — raised 8 -> 32 alongside the host-side clamp (IlluminatoramaRenderer.swift)
    // so a caller asking for more rays isn't silently re-clamped back down here.
    uint rays = clamp(frame.rtSunShadowRayCount, 1u, 32u);
    // Same seeding shape as the glass pass (pixel-decorrelated, frame-walked by
    // `rtSunShadowSeed` — which the host freezes at 0 when nothing accumulates).
    uint seed = pcgHash(gid.x + gid.y * 9781u + frame.rtSunShadowSeed * 6151u);
    // Normal-offset the origin toward the SUN-FACING side of the surface: for a
    // front-lit receiver that is +N (the usual acne guard); for a back-lit one
    // (a leaf whose transmission term still consumes this visibility) +N would
    // bury the origin in its own card, so flip.
    float  ndl  = dot(N, Ld);
    float3 offN = (ndl >= 0.0) ? N : -N;
    float3 origin = worldPos + offN * 2e-3;

    // Same intersector idiom as the glass fragment path (triangle/instancing; the
    // deferred TLAS's curve instances, where a scene has them, are not traced by
    // this estimate — matching `illumi_glass_rt_fs`).
    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);   // shadow ray: any hit ends it

    // Daydream DH-0887 — PROGRESSIVE: ray `s` of frame `rtSunShadowSeed` is point
    // `seed·rays + s` of this pixel's own Owen-scrambled Sobol sequence, so an accumulated still
    // averages one stratified set across all its frames (a frozen seed of 0 repeats one
    // stratified set). It was a white-noise draw per ray, re-randomised each frame: an average
    // over N frames converged only as 1/√N, and needed 4 rays a frame to do it.
    uint sobolSeed = illumiPixelSeed(gid, 0x53554Eu);
    (void)seed;
    uint hits = 0u;
    for (uint s = 0u; s < rays; ++s) {
        float2 q = illumiSobolOwen2DShuffled(frame.rtSunShadowSeed * rays + s, sobolSeed);
        ray sr;
        sr.origin = origin;
        sr.direction = coneSample(Ld, frame.rtSunShadowAngle, q.x, q.y);
        sr.min_distance = 2e-3;
        sr.max_distance = 1e4;
        if (isect.intersect(sr, accel, kRTSunShadowRayMask).type != intersection_type::none) {
            hits++;
        }
    }
    return 1.0 - float(hits) / float(rays);
}

/// Daydream DH-2068 — what the panes between `o` and the sun let through; the law of `pathPanesCrossed`.
static inline float illumiSunThroughPanes(const device AreaLight* lights, uint n, float3 o, float3 d) {
    float through = 1.0;
    for (uint i = 0u; i < n; ++i) {
        const device AreaLight& al = lights[i];
        if (al.isAperture <= 0.5 || al.apertureOpacity <= 0.0) continue;
        float3 ex = al.ex, ey = al.ey, nL = cross(ex, ey);
        float len = length(nL), denom = dot(d, nL);
        if (len < 1e-8 || abs(denom) < 1e-6 * len) continue;
        float t = dot(nL, al.center - o) / denom;
        if (t <= 1e-4) continue;
        float3 q = o + d * t - al.center;
        if (abs(dot(q, ex)) > dot(ex, ex) || abs(dot(q, ey)) > dot(ey, ey)) continue;
        float m = 1.0 - saturate(abs(denom) / len), m2 = m * m, pass = 0.96 * (1.0 - m2 * m2 * m);
        through *= min((1.0 - saturate(al.apertureOpacity)) * pass * pass * (1.0 / 0.8478), 1.0);
    }
    return through;
}

// ── S4.3 — ray-traced PORTAL visibility (same variant, same TLAS) ─────────────
//
// A window portal's PCF map is one 150° perspective from the portal centre: a
// receiver outside that frustum — a niche beside the window, the wall the
// portal sits in — reads fully lit, and a 512² page over 150° blurs a shelf's
// shadow to nothing. This traces `rtAreaShadowRayCount` rays toward jittered
// points on the emitting rectangle instead: exact in every direction, and the
// penumbra is the portal's real angular size. Same ray mask as the sun (opaque
// + invisible occluder; glass excluded), same per-pixel/per-frame seeding, so a
// still's accumulator converges it exactly as it converges the sun's cone.
static inline float rtAreaVisibility(
    instance_acceleration_structure accel,
    constant FrameUniforms&         frame,
    AreaLight                       al,
    float3 worldPos,
    float3 N,
    uint2  gid,
    uint   lightIndex
) {
    uint rays = clamp(frame.rtAreaShadowRayCount, 1u, 8u);
    uint seed = pcgHash(gid.x + gid.y * 9781u + frame.rtSunShadowSeed * 6151u
                        + (lightIndex + 1u) * 7919u);
    float3 toCenter = al.center - worldPos;
    float  ndl  = dot(N, toCenter);
    float3 offN = (ndl >= 0.0) ? N : -N;
    float3 origin = worldPos + offN * 2e-3;

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);

    // DH-0887 — progressive, as the sun above: one Owen-scrambled Sobol stream per portal.
    uint sobolSeed = illumiPixelSeed(gid, 0x504F52u + lightIndex * 7919u);
    (void)seed;
    uint hits = 0u;
    for (uint s = 0u; s < rays; ++s) {
        float2 q = illumiSobolOwen2DShuffled(frame.rtSunShadowSeed * rays + s, sobolSeed);
        float u = q.x * 2.0 - 1.0;
        float v = q.y * 2.0 - 1.0;
        float3 target = al.center + al.ex * u + al.ey * v;
        float3 d = target - origin;
        float  len = length(d);
        if (len < 1e-4) continue;
        ray sr;
        sr.origin = origin;
        sr.direction = d / len;
        sr.min_distance = 2e-3;
        // Stop just short of the portal plane so the pane and its own casing never
        // count as occluders of the light they carry.
        sr.max_distance = max(2e-3, len - 0.02);
        if (isect.intersect(sr, accel, kRTSunShadowRayMask).type != intersection_type::none) {
            hits++;
        }
    }
    return 1.0 - float(hits) / float(rays);
}

// ── Cloth sheen (Phase 7b, re-sited 2026-08-09) ──────────────────────────────────
//
// A woven fabric is not a rough dielectric with a GGX highlight. Its surface is a forest of
// near-vertical fibres, so the light it sends back is concentrated at GRAZING angles — the
// velvety bloom along the rim of a cushion, and the reason velvet reads as velvet. GGX has no
// such lobe; without a sheen term upholstery renders as painted plaster.
//
// The lobe — `clothSheenD` (Charlie) and `clothSheenV` (Neubelt) — and the fibre-tip colour
// `clothSheenColor` live in IlluminatoramaBSDF.h (DH-1014), so the DFG bake integrates the SAME
// functions into the sheen albedo LUT that every light evaluates here.

/// The DEFAULT sheen roughness (band 0). Per-material nap width now arrives folded into the
/// negative `emission.alpha` alongside strength (DH-0081 — see `clothSheenRoughnessForBand`), so a
/// material that keeps this default decodes 0.30 and is byte-identical to when this was the single
/// library-wide constant. It remains the fallback for the `brdf` default argument and for the
/// non-cloth unpack path. 0.30 is a soft, broad nap — a sensible neutral for a plain-weave cloth.
constant float kClothSheenRoughness = 0.30;

/// Directional albedo of the Charlie/Neubelt lobe, for the environment (IBL/ambient) arm —
/// the LEGACY path. With `kFrameFlagLayeredSheen` the arm reads the fitted LUT instead
/// (`LayeredEnergy.sheenAlbedo`, DH-0597 / DH-1014); this curve stays only so an opted-out host
/// is byte-identical.
///
/// **A declared approximation**, in the same spirit as the area light's most-representative-
/// point specular above: the correct term is a fitted sheen DFG LUT (Estevez & Kulla §4), and
/// baking a second LUT is out of scope for this landing. What has to be right is the SHAPE —
/// the lobe returns very little at normal incidence and rises steeply toward grazing — and that
/// is what this reproduces. Replacing it with a LUT read later changes magnitude, not
/// behaviour.
// (`clothSheenEnvAlbedo` itself lives in IlluminatoramaBSDF.h: the traced kernel weighs the bounce with it too.)

/// `sheenStrength` — the material's cloth-sheen scalar (velvet 0.85 / linen 0.30), unpacked
/// from the NEGATIVE `emission.alpha` the G-buffer writes. **0 is an exact early-out**: the
/// function returns the identical expression it always returned, so every non-fabric surface —
/// and every Visualizer scene, none of which set `sheen` — is byte-for-byte unchanged.
///
/// `sheenOut`, when non-null, receives ONLY the sheen part of this call's contribution. That is
/// what keeps `DebugTerm.clothSheen` an honest instrument now that the lobe is no longer a
/// separable bolt-on: the term can still be isolated without evaluating the light loops twice.
///
/// `le` (DH-1014) is the pixel's layered-BSDF energy terms: with multiscatter on, the specular
/// lobe takes its multiple-scattering factor and the diffuse base the share the specular layer
/// did not reflect; with sheen on, everything under the sheen layer its albedo scaling. The
/// default `layeredOff()` is the historical expression, bit for bit (× 1.0 is exact).
/// ── SPHERE LIGHTS (opt-in: `IlluminatoramaRenderer.sphereLightsEnabled`, `kFrameFlagSphereLights`) ──
/// A point light with `bulbRadius > 0` is a luminous SPHERE of that radius whose far-field intensity
/// is still the light's `color` (I). Radiance L = I / (π r²), so at distance d >> r the result is
/// EXACTLY the point law I·cosθ/d². Diffuse is the analytic, horizon-clipped sphere irradiance
/// (Frostbite "Moving Frostbite to PBR", illuminanceSphereOrDisk), expressed as a RATIO to the point
/// law so `brdf`'s own NdotL stays. Specular is Karis's representative-point (Real Shading in UE4):
/// the point on the sphere nearest the mirror ray replaces the centre direction in the GGX half
/// vector, and (α/α')² renormalises the widened lobe's energy. Approximations: light a sphere
/// partly above the horizon would wrap onto cosθ <= 0 is NOT added (brdf early-outs); anisotropic
/// base lobes and cloth sheen keep point behaviour; the SSS diffuse peel uses the point law.
/// `sphereR == 0` (the default, and every host with the frame flag clear) never enters these paths.
static inline float illumiSphereDiffuseRatio(float cosTheta, float sphereR, float dist) {
    float sinSigma2 = min((sphereR * sphereR) / max(dist * dist, 1e-8), 1.0 / 1.002);
    float c = clamp(cosTheta, -0.999, 0.999);
    float illum;
    if (c * c > sinSigma2) {
        illum = M_PI_F * sinSigma2 * saturate(c);
    } else {
        float sinTheta = sqrt(1.0 - c * c);
        float x = sqrt(1.0 / sinSigma2 - 1.0);
        float y = -x * (c / sinTheta);
        float sinThetaSqrtY = sinTheta * sqrt(max(1.0 - y * y, 0.0));
        illum = (c * acos(clamp(y, -1.0, 1.0)) - x * sinThetaSqrtY) * sinSigma2 + atan(sinThetaSqrtY / x);
    }
    return illum / (M_PI_F * sinSigma2 * max(cosTheta, 1e-3));
}

/// Representative-point half vector for a sphere light + the (α/α')² lobe-energy normalisation.
/// `L` is the unit centre direction, `dist` the centre distance.
static inline float3 illumiSphereRepresentativeH(float3 N, float3 V, float3 L, float roughness,
                                                 float sphereR, float dist, thread float *norm) {
    float3 Lvec = L * dist;
    float3 R = reflect(-V, N);
    float3 centerToRay = dot(Lvec, R) * R - Lvec;
    float3 closest = Lvec + centerToRay * saturate(sphereR / max(length(centerToRay), 1e-5));
    float3 Ls = normalize(closest);
    float a  = roughness * roughness;
    float ap = saturate(a + sphereR / (2.0 * max(dist, 1e-3)));
    *norm = (a * a) / max(ap * ap, 1e-8);
    return normalize(V + Ls);
}

/// The fuzz lobe toward one light: the microfibre layer (DH-2080), or Charlie × Neubelt.
static inline float clothSheenLobe(LayeredEnergy le, float3 N, float3 V, float3 L, float NdotH, float NdotV, float NdotL, float r) {
    if (le.microfibre) return microfibreAlbedo(NdotV, r) * microfibreOverMean(r, N, V, L) / M_PI_F;
    return clothSheenD(r, NdotH) * clothSheenV(NdotV, NdotL);
}

static inline float3 brdf(
    float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness, float3 lightColor,
    float anisotropy = 0.0, float3 grainT = float3(0.0),
    float sheenStrength = 0.0, thread float3 *sheenOut = nullptr,
    float sheenRoughness = kClothSheenRoughness,
    LayeredEnergy le = layeredOff(),
    float sourceTan = 0.0,
    float sphereR = 0.0, float sphereDist = 0.0,  // sphere light (see illumiSphereDiffuseRatio); 0 ⇒ a point
    float specScale = 1.0                         // per-light specular scale (PointLight.specularScale); 1 ⇒ exact no-op, 0 ⇒ diffuse only
) {
    float3 H = normalize(V + L);
    float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0) return float3(0);
    float NdotV = saturate(dot(N, V));
    float NdotH = saturate(dot(N, H));
    float HdotV = saturate(dot(H, V));
    // Sphere light: representative-point H for the BASE specular lobe only (sheen keeps the centre H).
    float NdotHs = NdotH, HdotVs = HdotV, sphereNorm = 1.0;
    if (sphereR > 0.0 && !(anisotropy > 0.001 && dot(grainT, grainT) > 0.25)) {
        float3 Hs = illumiSphereRepresentativeH(N, V, L, roughness, sphereR, sphereDist, &sphereNorm);
        NdotHs = saturate(dot(N, Hs));
        HdotVs = saturate(dot(Hs, V));
    }

    float3 F0 = layeredBaseF0(le, albedo, metallic);   // DH-1300
    float3 F  = layeredFresnel(le, HdotVs, F0, metallic);   // DH-2052
    float  G  = geometrySmith(NdotV, NdotL, roughness);
    float  D;
    if (anisotropy > 0.001 && dot(grainT, grainT) > 0.25) {
        // Anisotropic GGX (Burley): stretch the lobe along the in-plane grain tangent, compress
        // across it — a wood floor / brushed steel reads as a streaked highlight, not a round one.
        float3 B  = normalize(cross(N, grainT));
        float3 T  = normalize(cross(B, N));                 // re-orthogonalize into the plane
        float  a  = max(roughness * roughness, 1e-3);
        float  at = max(a * (1.0 + anisotropy), 1e-3);      // along grain (stretched)
        float  ab = max(a * (1.0 - 0.7 * anisotropy), 1e-3); // across grain (tight)
        float  ToH = dot(T, H), BoH = dot(B, H);
        float  d  = ToH * ToH / (at * at) + BoH * BoH / (ab * ab) + NdotH * NdotH;
        D = 1.0 / (M_PI_F * at * ab * d * d);
    } else {
        D = distributionGGXSource(NdotHs, roughness, sourceTan, le.ggxRelative) * sphereNorm;   // DH-1306
    }

    float3 spec = le.exactSmith ? D * F * smithVisibilityExact(NdotV, NdotL, roughness)   // DH-2061
                                : (D * G * F) / (4.0 * NdotV * NdotL + 1e-7);
    // The diffuse's Fresnel share uses the CENTRE half vector (the rep-point H is a specular-lobe device only).
    float3 kd = (1.0 - (sphereR > 0.0 ? layeredFresnel(le, HdotV, F0, metallic) : F)) * (1.0 - metallic);
    // DH-1014 — the layered base: multiple scattering puts back what the single-scatter lobe
    // dropped, and the diffuse gets what the specular layer (now including that energy) did
    // not reflect. A white surface under a uniform light then returns exactly 1.
    if (le.multiscatter) {
        spec *= float3(le.specDirectMS);
        kd = float3(le.diffuseDirect);
    }
    spec *= specScale;   // × 1.0 is exact; × 0 leaves the diffuse-only result
    // DH-1301 — diffuse roughness: the EON lobe as a factor on Lambert (IlluminatoramaDiffuseRoughness.h);
    // `le.diffuseRoughness` 0 ⇒ the literal 1.0, i.e. exactly the Lambert term.
    float3 diff = kd * albedo / M_PI_F * illumiEONLambertRatio(albedo, le.diffuseRoughness, NdotL, NdotV, dot(L, V));
    if (sphereR > 0.0) diff *= illumiSphereDiffuseRatio(dot(N, L), sphereR, sphereDist);   // horizon-clipped sphere irradiance
    // DH-1309 — the COAT layer over the base (IlluminatoramaBSDF.h `layeredWithCoat`): the base takes
    // what the coat's own lobe did not reflect (× the coat tint, its diffuse × the darkening), and
    // the coat lobe answers this light too — a lamp shows in a lacquered floor.
    if (le.coatOn) {
        float3 coated = (diff * float3(le.coatDarken) + spec) * float3(le.underCoatDirect)
                      + float3(layeredCoatDirect(N, V, L, le, sourceTan)) * specScale;   // the coat lobe is specular too
        if (!(sheenStrength > 0.0)) return coated * lightColor * NdotL;
        float3 sheenC = clothSheenTint(albedo, le.dyedSheen) * (sheenStrength * clothSheenLobe(le, N, V, L, NdotH, NdotV, NdotL, sheenRoughness));
        if (sheenOut != nullptr) *sheenOut += sheenC * lightColor * NdotL;
        // DH-1299 — fuzz over coat over base: the sheen sits on top of the coated stack.
        return (coated * le.baseUnderSheen + sheenC) * lightColor * NdotL;
    }
    // THE EXACT EARLY-OUT. Everything above this line is untouched, and this is the expression
    // `brdf` has always returned; a surface with no cloth sheen therefore cannot move by a bit.
    if (!(sheenStrength > 0.0)) return (diff + spec) * lightColor * NdotL;

    float3 sheen = clothSheenTint(albedo, le.dyedSheen) * (sheenStrength * clothSheenLobe(le, N, V, L, NdotH, NdotV, NdotL, sheenRoughness));   // DH-1316
    if (sheenOut != nullptr) *sheenOut += sheen * lightColor * NdotL;
    // DH-1014 — the sheen layer sits ON TOP: what it reflects never reaches the base.
    return ((diff + spec) * le.baseUnderSheen + sheen) * lightColor * NdotL;
}

// Issue #65 — the DIFFUSE-ONLY half of `brdf`, byte-for-byte the same diffuse
// term `brdf` adds to the composite (same Fresnel kd = (1-F)(1-metallic), same
// Lambert albedo/π · NdotL). The screen-space SSS pass uses it to peel the
// diffuse-lit irradiance off SSS-flagged pixels into a side buffer: because it
// reproduces `brdf`'s diffuse exactly, the composite (`hdr += s·(blur(D) − D)`)
// collapses to "replace the sharp diffuse with the blurred diffuse" at s = 1,
// leaving specular / emission / clearcoat untouched. No-op everywhere else.
static inline float3 brdfDiffuse(
    float3 N, float3 V, float3 L, float3 albedo, float metallic, float3 lightColor,
    LayeredEnergy le = layeredOff()
) {
    float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0) return float3(0);
    float3 H = normalize(V + L);
    float  HdotV = saturate(dot(H, V));
    float3 F0 = layeredBaseF0(le, albedo, metallic);   // DH-1300
    float3 F  = layeredFresnel(le, HdotV, F0, metallic);
    float3 kd = (1.0 - F) * (1.0 - metallic);
    // DH-1014 — must stay `brdf`'s diffuse exactly (the SSS composite subtracts it).
    if (le.multiscatter) kd = float3(le.diffuseDirect);
    if (le.coatOn) kd *= float3(le.underCoatDirect) * float3(le.coatDarken);   // DH-1309 — under the coat
    kd *= le.baseUnderSheen;
    return kd * albedo / M_PI_F * illumiEONLambertRatio(albedo, le.diffuseRoughness, NdotL, saturate(dot(N, V)), dot(L, V))
         * lightColor * NdotL;
}

// ── Rectangular area light (#60 task 5) ─────────────────────────────────────
// Replaces the 4.24 five-spot `.area` approximation. The DIFFUSE term is the
// EXACT closed-form polygon clamped-cosine integral — Linearly-Transformed-
// Cosines with M = identity (Heitz et al. 2016), i.e. a verifiable Lambert
// form-factor, not an approximation. The SPECULAR term is a most-representative-
// point sample (the rect point closest to the reflection ray) — a declared
// approximation pending the fitted GGX LTC specular LUT (increment 2).

// `ltcIntegrateEdge` / `ltcPolygonForm` — the diffuse polygon form factor — live in
// IlluminatoramaSecondary.h (DH-0718): the secondary path lights reflected and GI-bounce
// hits with window portals by the SAME form factor, so there is one copy.

// The area light's radiometric SCALE (VZ-0141). `ltcIntegrateEdge` is Hill & Heitz's rational
// fit, and that fit returns θ/(2π·sin θ) — the polygon formula's 1/(2π) is already folded in
// (at x = 1 it gives 1.3653/8.5793 = 0.1592 = 1/2π where θ/sin θ → 1). `ltcPolygonForm` and
// the LTC branch below divide by 2π AGAIN, so `ff` and `ltcSpec` are the true clamped-cosine
// integrals × 1/(2π) (measured on the GPU: 0.15913), i.e. an area light of colour L lights a
// surface like an emitter of radiance L/(2π). Every shipped area-light level was set against
// that. The MRP specular measures TRUE solid angles, so it rides this same scale to stay on
// the diffuse's and the LTC lane's footing. Correcting the scale is VZ-0143: this constant
// (→ 1), `ltcPolygonForm`'s 1/(2π) and the LTC line's move together, and hosts recalibrate.
// IlluminatoramaAreaLightSpecularTests measures the scale from `ltcPolygonForm` and holds the
// specular to it, so a partial fix fails the test.
constant float kAreaLightFormScale = 1.0 / (2.0 * M_PI_F);

// Solid angle (sr) the light rectangle subtends at the shaded point: Van Oosterom &
// Strackee's closed form summed over the triangles (p0,p1,p2) + (p0,p2,p3). Unit vectors are
// length-guarded as in `ltcPolygonForm` (a jamb fragment hands in p ≈ 0). The numerator floor
// keeps atan2 off (0, 0) — a fragment ON a light edge, where two corners are antipodal, gives
// exactly that — and settles it on π/2 per triangle, the edge-on limit; atan2 keeps a
// receiver right against a large light (past π/2 per triangle) exact.
static inline float areaRectSolidAngle(float3 p0, float3 p1, float3 p2, float3 p3) {
    float3 a = p0 * rsqrt(max(dot(p0, p0), 1e-8));
    float3 b = p1 * rsqrt(max(dot(p1, p1), 1e-8));
    float3 c = p2 * rsqrt(max(dot(p2, p2), 1e-8));
    float3 d = p3 * rsqrt(max(dot(p3, p3), 1e-8));
    float t0 = atan2(max(abs(dot(a, cross(b, c))), 1e-12), 1.0 + dot(a, b) + dot(b, c) + dot(c, a));
    float t1 = atan2(max(abs(dot(a, cross(c, d))), 1e-12), 1.0 + dot(a, c) + dot(c, d) + dot(d, a));
    return 2.0 * (t0 + t1);
}

// Clip the LTC-space quad to z ≥ 0 — the shading horizon in clamped-cosine space —
// before edge integration (Heitz et al. 2016, the reference implementation's 16-case
// table; cases 5 and 10 are the impossible alternating configurations). Operates on
// UNNORMALISED vertices: each below-horizon vertex is replaced by the z = 0 intercept
// of its edge, which is a linear combination that only means "the intercept" before
// normalisation. Returns the clipped vertex count (0, 3, 4 or 5) and pads L[3]/L[4]
// with L[0] so the caller can integrate a fixed edge list.
//
// WHY: without this, the below-horizon part of the transformed polygon feeds the edge
// integral — the grazing-incidence divergence the firefly clamp below was amputating.
// Measured on the portal harness (a wall-coplanar area light drives every flanking
// floor/ceiling fragment through exactly this geometry): the unclipped integral
// scattered 73 817 sparkle px across the isolated area term where the MRP fallback
// shows 4 010. The DIFFUSE polygon form above keeps its clipless `max(0, z)`
// deliberately — it never diverges, and every shipped interior level was calibrated
// against it.
static inline int ltcClipQuadToHorizon(thread float3* L) {
    int config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;
    int n = 0;
    switch (config) {
    case 0: break;
    case 1: n = 3; L[1] = -L[1].z * L[0] + L[0].z * L[1]; L[2] = -L[3].z * L[0] + L[0].z * L[3]; break;
    case 2: n = 3; L[0] = -L[0].z * L[1] + L[1].z * L[0]; L[2] = -L[2].z * L[1] + L[1].z * L[2]; break;
    case 3: n = 4; L[2] = -L[2].z * L[1] + L[1].z * L[2]; L[3] = -L[3].z * L[0] + L[0].z * L[3]; break;
    case 4: n = 3; L[0] = -L[3].z * L[2] + L[2].z * L[3]; L[1] = -L[1].z * L[2] + L[2].z * L[1]; break;
    case 5: break;
    case 6: n = 4; L[0] = -L[0].z * L[1] + L[1].z * L[0]; L[3] = -L[3].z * L[2] + L[2].z * L[3]; break;
    case 7: n = 5; L[4] = -L[3].z * L[0] + L[0].z * L[3]; L[3] = -L[3].z * L[2] + L[2].z * L[3]; break;
    case 8: n = 3; L[0] = -L[0].z * L[3] + L[3].z * L[0]; L[1] = -L[2].z * L[3] + L[3].z * L[2]; L[2] = L[3]; break;
    case 9: n = 4; L[1] = -L[1].z * L[0] + L[0].z * L[1]; L[2] = -L[2].z * L[3] + L[3].z * L[2]; break;
    case 10: break;
    case 11: n = 5; L[4] = L[3]; L[3] = -L[2].z * L[3] + L[3].z * L[2]; L[2] = -L[2].z * L[1] + L[1].z * L[2]; break;
    case 12: n = 4; L[1] = -L[1].z * L[2] + L[2].z * L[1]; L[0] = -L[0].z * L[3] + L[3].z * L[0]; break;
    case 13: n = 5; L[4] = L[3]; L[3] = L[2]; L[2] = -L[2].z * L[1] + L[1].z * L[2]; L[1] = -L[1].z * L[0] + L[0].z * L[1]; break;
    case 14: n = 5; L[4] = -L[0].z * L[3] + L[3].z * L[0]; L[0] = -L[0].z * L[1] + L[1].z * L[0]; break;
    case 15: n = 4; break;
    }
    if (n == 3) L[3] = L[0];
    if (n == 4) L[4] = L[0];
    return n;
}

// DH-1309 — the specular half of `evalAreaLight` for one GGX lobe (F0, roughness): the LTC polygon
// integral, or the most-representative-point fallback. The base calls it with its own lobe and the
// coat with its own, so a window portal reflects in a lacquered top through the same code.
static inline float3 areaLightSpecular(AreaLight al, float3 worldPos, float3 N, float3 V,
                                       float3 F0, float roughness,
                                       texture2d<float> ltcMat, texture2d<float> ltcMag, bool ltcEnabled,
                                       float3 nL, float3 p0, float3 p1, float3 p2, float3 p3, float ff,
                                       bool ggxRelative = false) {
    float3 spec = float3(0.0);
    if (ltcEnabled) {
        // LTC specular — transform the light polygon by the per-(roughness, NdotV)
        // inverse matrix, then run the SAME clamped-cosine polygon integral. The
        // soft area light becomes a physically-shaped glossy reflection.
        constexpr sampler lutSamp(filter::linear, address::clamp_to_edge);
        float NoV = clamp(dot(N, V), 0.0, 1.0);
        float2 uv = float2(NoV, roughness);                  // (NdotV, roughness)
        float4 t1 = ltcMat.sample(lutSamp, uv);              // Minv (a,b,c,d)
        float2 t2 = ltcMag.sample(lutSamp, uv).xy;           // (scale, bias)
        // Tangent frame: T1 in the view-incidence plane (matches the fit's frame).
        // Guarded for V ∥ N — a fragment viewed dead-on (the wall straight ahead of a
        // walkthrough eye) makes V − N(V·N) a zero vector, and normalize(0) is the other
        // NaN this pass can seed. At normal incidence the LTC frame's azimuth is
        // irrelevant (the fit is isotropic there), so any tangent perpendicular to N is
        // exact, not approximate.
        float3 Tv = V - N * dot(V, N);
        float  TvLen = length(Tv);
        float3 T1 = (TvLen > 1e-5) ? Tv / TvLen
                  : normalize(cross(N, (fabs(N.y) < 0.99) ? float3(0, 1, 0) : float3(1, 0, 0)));
        float3 T2 = cross(N, T1);
        float3x3 worldToTan = transpose(float3x3(T1, T2, N)); // rows = T1,T2,N
        float3x3 Minv = float3x3(float3(t1.x, 0.0, t1.y),
                                 float3(0.0,  1.0, 0.0),
                                 float3(t1.z, 0.0, t1.w));
        // Transform UNNORMALISED, clip to the shading horizon, then normalise the clipped
        // polygon and integrate its edges — the reference LTC pipeline. Clipping must
        // precede normalisation (the z = 0 intercepts are linear combinations of the
        // unnormalised vertices); the rsqrt length guard is the same corner-fragment
        // guard as ltcPolygonForm — p ≈ 0 at a jamb pixel.
        float3 P[5] = { Minv * (worldToTan * p0), Minv * (worldToTan * p1),
                        Minv * (worldToTan * p2), Minv * (worldToTan * p3), float3(0.0) };
        float ltcSpec = 0.0;
        int nClip = ltcClipQuadToHorizon(P);
        if (nClip > 0) {
            for (int k = 0; k < 5; ++k) P[k] = P[k] * rsqrt(max(dot(P[k], P[k]), 1e-8));
            float3 vsum = ltcIntegrateEdge(P[0], P[1]) + ltcIntegrateEdge(P[1], P[2])
                        + ltcIntegrateEdge(P[2], P[3]);
            if (nClip >= 4) vsum += ltcIntegrateEdge(P[3], P[4]);
            if (nClip == 5) vsum += ltcIntegrateEdge(P[4], P[0]);
            ltcSpec = max(0.0, vsum.z / (2.0 * M_PI_F));
            // Horizon FADE, and it must be the smooth clipless form factor `ff` doing the
            // windowing: where the light polygon sits essentially in the receiver's own
            // horizon plane (a portal seen from its far floor or flanking wall), normal-map
            // jitter tilts the shading normal enough to flip the WHOLE polygon above/below
            // the horizon per pixel — a binary on/off of a small integral times an HDR-bright
            // colour, i.e. residual speckle no LUT smoothing can touch (a NoV row clamp and a
            // roughness floor were both built and measured INERT: 1 627 → 1 624 spikes).
            // `ff` is jitter-stable by construction (a z-projection, no clip discontinuity),
            // so scaling by its onset turns the flip into a fade. Above the onset band the
            // multiplier is exactly 1 — the highlight in front of the window is untouched.
            ltcSpec *= smoothstep(0.0, 0.02, ff);
        }
        // Firefly guard, kept as belt-and-braces behind the horizon clip. Before the clip
        // this pair was load-bearing: the unclipped integral diverged at grazing incidence
        // into white sparkle clusters on any wall flanking a window PORTAL (measured:
        // 73 817 sparkle px on the isolated area term vs the MRP fallback's 4 010), and
        // the worst spikes went non-finite — one NaN pixel poisons the neighbourhood
        // through bloom. With the polygon clipped the integral is bounded by construction;
        // these now bind only on pathological LUT texels.
        if (!isfinite(ltcSpec)) ltcSpec = 0.0;
        ltcSpec = min(ltcSpec, 2.0);
        spec = ltcSpec * (F0 * t2.x + (1.0 - F0) * t2.y);
    } else {
        // Fallback — most-representative-point: the rect point closest to the
        // reflection ray, as a GGX sample there × the projected solid angle the lobe
        // actually collects from the light (the energy normalisation below).
        float3 R = reflect(-V, N);
        float  denom = dot(R, nL);
        float  t = (abs(denom) > 1e-4) ? dot(al.center - worldPos, nL) / denom : 0.0;
        float3 hit = worldPos + R * max(t, 0.0);
        float3 d   = hit - al.center;
        float  ux  = length(al.ex), uy = length(al.ey);
        float3 exN = al.ex / max(ux, 1e-6), eyN = al.ey / max(uy, 1e-6);
        float3 rep = al.center + exN * clamp(dot(d, exN), -ux, ux)
                               + eyN * clamp(dot(d, eyN), -uy, uy);
        float3 Ls  = normalize(rep - worldPos);
        float  NdotLs = saturate(dot(N, Ls));
        if (NdotLs > 0.0) {
            float3 H     = normalize(V + Ls);
            float  NdotV = saturate(dot(N, V));
            float  NdotH = saturate(dot(N, H));
            float  HdotV = saturate(dot(H, V));
            float3 F     = fresnelSchlick(HdotV, F0);
            // DH-1306 — `ggxRelative`: the unclipped peak. The normalisation below reads its
            // D₁ from the SAME function, so peak × footprint stays one lobe's energy either way.
            float  D     = distributionGGXSource(NdotH, roughness, 0.0, ggxRelative);
            float  G     = geometrySmith(NdotV, NdotLs, roughness);
            // ENERGY NORMALISATION (VZ-0141; the rect-light form of Karis 2013's
            // representative-point normalisation). This used to be `… * NdotLs * ff`: the
            // lobe's PEAK value times the light's whole form factor. That is exact only for a
            // light much smaller than the lobe. Once the light covers the lobe, the true
            // integral is the lobe's energy (≈ G·F), not peak × light size, and the error
            // grows as the light gets larger, the lobe tighter and the view more grazing.
            // Measured on Digital Clock's bezel lip (roughness 0.08) under its 1.0 × 1.2 m
            // portal: 3.55 × colour where the integral is 0.022 × colour. That is 158 × too
            // bright, and 22 × the kAreaLightFormScale × colour that no passive reflector can
            // exceed. The highlight was ≈ 1 px wide, so it aliased into a dashed white line and
            // halation spread it into a dot grid. On rough lobes under small lights the old form
            // was also 2.5–5 × too DIM (an extra cosine and a missing π).
            //
            // The lobe's footprint: a unit-energy GGX lobe of peak D₁ spans
            // Ω_lobe = 4·VoH / D₁ steradians of L-space (4·VoH is the H → L Jacobian). D₁ is
            // taken from this kernel's own D (`distributionGGXSource`: the legacy +1e-7 guard, or
            // the DH-1306 relative one), so peak × footprint is exactly one lobe's energy whatever
            // the guard does to low roughness — nothing here was calibrated against the clip. The solid angle the lobe collects from a light of solid angle Ω is
            // Ω·Ω_lobe / (Ω + Ω_lobe). That is exact for a centred cap under small-α GGX, whose
            // cumulative distribution is t²/(α² + t²), and it is Karis's widened
            // α'² = α² + Ω/(4π·VoH) in solid-angle form. It tends to Ω for a small light and to
            // Ω_lobe for a covering one. Its projection takes the cosine at the representative
            // point, capped by the exact projected solid angle π·ff (horizon-correct, and the
            // exact small-light limit). ×kAreaLightFormScale keeps it on the diffuse's scale.
            // Checked against a Monte-Carlo integral of this BRDF over the rect (GPU test
            // IlluminatoramaAreaLightSpecularTests): within 1 % across the bezel's reflection
            // band, never above the passive-reflector ceiling (max 0.14 of it), and within 4 %
            // of the LTC lane where the light covers the lobe.
            float  omega     = areaRectSolidAngle(p0, p1, p2, p3);
            float  Dpeak     = distributionGGXSource(1.0, roughness, 0.0, ggxRelative);
            float  collected = omega / (1.0 + omega * Dpeak / (4.0 * max(HdotV, 1e-4)));
            float  projSA    = min(M_PI_F * ff, NdotLs * collected * kAreaLightFormScale);
            spec = (D * G * F) / (4.0 * NdotV * NdotLs + 1e-7) * projSA;
        }
    }
    return spec;
}

// Full rectangular area-light contribution at a shaded point.
//
// `le` (DH-1014): with multiscatter on, the specular takes the direct lobe's multiple-scattering
// factor and the diffuse the share the specular layer passed down — the same bookkeeping as
// `brdf`. (Area lights carry no sheen lobe — DH-0597 #2 — so no sheen albedo scaling either.)
static inline float3 evalAreaLight(AreaLight al, float3 worldPos, float3 N, float3 V,
                                   float3 albedo, float metallic, float roughness,
                                   texture2d<float> ltcMat, texture2d<float> ltcMag,
                                   bool ltcEnabled,
                                   LayeredEnergy le = layeredOff()) {
    float3 nL = cross(al.ex, al.ey);
    float  nLlen = length(nL);
    if (nLlen < 1e-8) return float3(0.0);
    nL /= nLlen;
    bool twoSided = al.twoSided > 0.5;

    // One-sided: the receiver must be on the emitting (+nL) face.
    float facing = dot(nL, worldPos - al.center);
    if (!twoSided && facing <= 0.0) return float3(0.0);

    // Distance falloff (centre distance) with a smooth radius window — keeps the
    // light local like the point/spot path rather than lighting the whole scene.
    float dist = length(al.center - worldPos);
    if (dist > al.radius) return float3(0.0);
    real window = saturate(1.0 - pow(dist / al.radius, 4.0));
    window *= window;
    if (window <= 0.0) return float3(0.0);

    // Quad corners relative to the shaded point — wound CLOCKWISE as seen from +nL,
    // which is COUNTER-clockwise as seen from a receiver ON the +nL side, the
    // orientation the edge integral's sign convention wants. The previous (CCW-from-
    // +nL) order made `z` NEGATIVE at every legitimately-lit receiver: two-sided
    // lights take |z| and never noticed (every Visualizer softbox is two-sided), but
    // the first ONE-sided light — a window portal — rendered `max(0, z)` = zero
    // diffuse everywhere, with normal-map jitter flickering individual pixels across
    // the clamp as salt-and-pepper speckle. Measured: a ×6 intensity change moved the
    // near-window floor probe 0.3 luma before this flip.
    float3 p0 = al.center - al.ex - al.ey - worldPos;
    float3 p1 = al.center - al.ex + al.ey - worldPos;
    float3 p2 = al.center + al.ex + al.ey - worldPos;
    float3 p3 = al.center + al.ex - al.ey - worldPos;

    // Diffuse — exact polygon clamped-cosine (LTC, M = identity). DH-1686: a horizon-split
    // light (a window portal) integrates the parts above and below the receiver's horizon with
    // their own radiances — sky above, ground below (`areaLightHorizonForm`). The specular takes
    // the same blend: its lobe is not split (the floor, whose reflection of a window is all sky,
    // and a ceiling, all ground, are exact; a wall's sheen is a mix either way).
    float  ff;
    real3 lightColor = real3(al.color);
    if (al.horizonSplit > 0.5) {
        float2 hf = areaLightHorizonForm(N, worldPos, al.center, al.ex, al.ey, twoSided);
        ff = hf.x;
        lightColor = real3(mix(al.belowColor, al.color, hf.y));
    } else {
        ff = ltcPolygonForm(N, p0, p1, p2, p3, twoSided);
    }
    // Exact early-out (Daydream DH-1003): `ff` multiplies the diffuse, windows the LTC specular
    // (`smoothstep(0, 0.02, ff)`) and caps the MRP one (`min(π·ff, …)`), for the base lobe and the coat's
    // alike — so a receiver whose form factor is 0 (the wall the portal sits in, anything facing away)
    // gets exactly 0 from this light and need not run either specular integral.
    if (ff <= 0.0) return float3(0.0);
    real3 diffuse = real3((1.0 - metallic) * albedo * ff);

    real3 F0 = real3(layeredBaseF0(le, albedo, metallic));
    real3 spec = real3(areaLightSpecular(al, worldPos, N, V, float3(F0), roughness, ltcMat, ltcMag, ltcEnabled,
                                    nL, p0, p1, p2, p3, ff, le.ggxRelative));
    if (le.multiscatter) {
        spec *= real3(le.specDirectMS);
        diffuse = real3(float3(le.diffuseDirect) * albedo * ff);
    }
    // DH-1301 — an area light is an INTEGRATED source: the rough diffuse lobe's directional albedo
    // (exactly 1 at diffuse roughness 0). See IlluminatoramaDiffuseRoughness.h for why not the lobe.
    diffuse *= real3(le.eonAlbedoRatio);
    if (le.coatOn) {   // DH-1309 — the base under the coat, and the coat's own lobe of this light
        diffuse *= real3(le.underCoatDirect) * real3(le.coatDarken);
        spec = spec * real3(le.underCoatDirect)
             + real3((le.coatWeight * le.coatSpecMS)
               * areaLightSpecular(al, worldPos, dot(float3(le.coatN), float3(le.coatN)) > 0.25 ? float3(le.coatN) : N, V, float3(le.coatF0), le.coatRoughness,
                                   ltcMat, ltcMag, ltcEnabled, nL, p0, p1, p2, p3, ff, le.ggxRelative));
    }

    return float3((diffuse + spec) * lightColor * window);
}

/// DH-2099 — the sky a surface facing `N` gets through the windows of its own room, per unit albedo and on the irradiance
/// cube's scale: for each opening, how much of it the surface sees times the mean sky and ground that opening looks out on,
/// through its pane. What stands behind a curtain is this, not the open sky: all of it over the glass, next to none over the
/// wall beside it. (Not `AreaLight.color`: a window's carries a stand-in for the room's own bounce, several times its sky.)
static float3 windowSkyOnFace(const device AreaLight* areaLights, uint count, uint fragLayer, float3 worldPos, float3 N,
                              texturecube<half> irradianceCube) {
    constexpr sampler s(filter::linear, mip_filter::linear);
    float3 sum = float3(0.0);
    for (uint i = 0; i < count; ++i) {
        AreaLight al = areaLights[i];
        if (al.isAperture <= 0.5 || (al.layerMask & fragLayer) == 0u) continue;
        float3 inward = cross(al.ex, al.ey);
        if (dot(inward, worldPos - al.center) <= 0.0) continue;
        float ff = ltcPolygonForm(N, al.center - al.ex - al.ey - worldPos, al.center - al.ex + al.ey - worldPos,
                                  al.center + al.ex + al.ey - worldPos, al.center + al.ex - al.ey - worldPos, false);
        if (ff <= 0.0) continue;
        sum += float3(irradianceCube.sample(s, -normalize(inward)).rgb)
             * (min(ff / kAreaLightFormScale, 1.0) * (1.0 - saturate(al.apertureOpacity)));
    }
    return sum;
}

// Pull a fill colour toward its own luminance, ramped IN by how saturated it
// already is, scaled by `amount` (0 = no-op). Used to tame the monochromatic
// colour of indirect fill from a saturated environment (Phase 4.32).
static inline float3 desaturateFill(float3 c, float amount) {
    if (amount <= 0.0) return c;
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    float cmax = max(c.r, max(c.g, c.b));
    float sat = (cmax > 1e-4) ? saturate((cmax - lum) / cmax) : 0.0;
    float k = amount * smoothstep(0.35, 0.75, sat);
    return mix(c, float3(lum), k);
}

// ── Screen-space contact shadows (issue #65) ─────────────────────────────────
//
// A SHORT screen-space ray march toward the sun that catches the fine contact
// occlusion the cascaded shadow maps + RT soft shadows miss at object-base
// scale (a chip resting on felt, an egg on a floor, a prop on a table). We
// march a handful of steps in VIEW space from the shaded fragment toward the
// light, project each step back to screen space, and read the G-buffer depth
// there: if the scene surface sits in FRONT of the ray sample by more than a
// small self-shadow bias but less than `thickness` (a real thin occluder, not
// the far background), the sun is occluded at that step. Returns an occlusion
// fraction in [0,1] (0 = unoccluded) that the caller scales by
// `contactShadowStrength`; a hit nearer the fragment returns a stronger value
// so the darkening is densest right at the contact and fades along the ray
// (this also softens the discrete ray-step boundary). The caller skips this
// entirely when strength == 0, so it's an exact no-op by default.
//
// ── The SCREEN-EXTENT guard (added 2026-08-16) ───────────────────────────────
//
// The march reach is a fixed WORLD length, but every occluder test reads the
// depth buffer at INTEGER PIXEL granularity (`uint2(uv * dims)`, a point read)
// and accepts a hit inside a fixed WORLD window (`bias` … `bias + thickness`).
// Nothing tied those two together. Past the distance where the WHOLE march
// projects to less than a pixel this function stops measuring contact at all:
// every step lands in the fragment's own texel or its immediate neighbour, so
// the test degenerates into "is the depth STEP between adjacent pixels of a
// receding surface inside the window?" — and on ground seen at a grazing angle
// that is a PERIODIC function of screen position.
//
// It shipped as a quilt. Daydream Home's exterior hero (21 mm lens ⇒ fovY 59.5°
// over 960 px ⇒ ~925 px/rad; reach 5 cm ⇒ 46.2/d px, sub-pixel past ~46 m) grew
// a screen-locked 5.1 × 6.1 px lattice across its whole far lawn, plus ~3.3 % of
// darkening from occluders that do not exist. It reads as a texture tile repeat
// and is not one: the period stayed pinned while the ground under it receded
// 3.7×, which no world-space repeat can do.
//
// So: measure the march's PROJECTED extent and fade the result out below it. A
// reach that cannot cross a texel carries no occlusion information, and the
// honest answer there is zero — this removes darkening that was never earned,
// it does not trade one artefact for another. The threshold is in PIXELS and
// not in metres on purpose: the failure is a sampling-rate failure, so a
// distance cutoff would have to be re-derived for every FOV, resolution and
// reach, and would silently rot the first time any of the three moved.
//
// Near-field contact shadows — the whole point of the feature, and every case
// Visualizer uses it for (a chip on felt, an egg on a floor, a prop on a table)
// — sit at tens of pixels of march and are untouched.
//
// Established as a PREDICTION rather than a reading: sweeping the reach moves
// the artefact's inner edge exactly where `marchPx == 1` moves it. Daydream
// Home's `HouseRenderBridgeGPUTests+LawnStripe` measures this function's
// far-field ripple against a contact-shadows-off floor and is the regression
// gate for it.

/// Below this projected march length (PIXELS) the march cannot reach a
/// neighbouring texel, so its depth comparison is noise — fade to zero.
constant float kContactShadowMinPixels  = 1.0;
/// …and at/above this it is trusted at full strength. The ramp between the two
/// keeps the transition from drawing a visible ring across open ground.
constant float kContactShadowFullPixels = 2.0;

/// View-space point → pixel coordinates. Returns false when the point is at or
/// behind the eye, where the projection has no meaningful screen position.
static inline bool illumiViewToPixels(constant FrameUniforms& frame,
                                      float3 viewPos, uint2 dims,
                                      thread float2& outPx) {
    float4 clip = frame.projection * float4(viewPos, 1.0);
    if (clip.w <= 1e-5) return false;
    float2 ndc = clip.xy / clip.w;
    outPx = (ndc * float2(0.5, -0.5) + 0.5) * float2(dims);
    return true;
}

// The view-space normal of the TRIANGLE under `px`, from its depth neighbours. On each axis the
// neighbour nearer in depth is used, so a silhouette beside the pixel does not tilt the result.
static inline float3 illumiDepthNormal(
    depth2d<float, access::read> gDepth,
    constant FrameUniforms&      frame,
    float3                       viewPos,
    uint2                        px,
    uint2                        dims
) {
    float3 along[2];
    for (int axis = 0; axis < 2; ++axis) {
        float3 best = float3(0.0);
        float  bestJump = INFINITY;
        for (int side = -1; side <= 1; side += 2) {
            int2 q = int2(px);
            q[axis] += side;
            if (q[axis] < 0 || q[axis] >= int(dims[axis])) continue;
            float depth = gDepth.read(uint2(q));
            if (depth >= 0.99999) continue;
            float2 uv = (float2(q) + 0.5) / float2(dims);
            float4 v  = frame.invProjection * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
            float3 d  = v.xyz / v.w - viewPos;
            if (abs(d.z) < bestJump) { bestJump = abs(d.z); best = d * float(side); }
        }
        along[axis] = best;
    }
    float3 n = cross(along[0], along[1]);
    float  len = length(n);
    if (len <= 1e-12) return normalize(-viewPos);
    n /= len;
    return dot(n, viewPos) > 0.0 ? -n : n;      // face the eye
}

// DH-1977 — NOT inlined: 1.3 % of an interior's pixels march, yet inlined into the lighting kernel the block cost
// every pixel ~3 ms a frame (csteps 1/4/24 all the same). Out of line, only the pixels that call it pay.
static inline __attribute__((always_inline)) float illumiContactShadowInline(
    depth2d<float, access::read> gDepth,
    constant FrameUniforms&      frame,
    float3                       viewPos,    // fragment position, view space
    float3                       LviewN,     // normalized view-space dir TOWARD the light
    uint2                        dims,       // depth-buffer (width, height)
    uint2                        originPx,   // THIS fragment's own pixel (the kernel's gid)
    float                        lengthWS,   // march reach, world units
    uint                         steps,
    float                        thickness,  // occluder depth window, world units
    float                        ndotl       // surface NdotL toward the sun
) {
    if (steps == 0u || lengthWS <= 0.0) return 0.0;

    // ── The ray has to climb clear of the window it is tested against ────────────────
    //
    // Marching toward the light lifts the ray off its own receiver at a rate of `ndotl`
    // (the sine of the angle between the light and the surface), so over the whole reach it
    // gains `lengthWS * ndotl` of height — and it is accepted as "occluded" by anything
    // sitting within `thickness` of it. When that climb is SMALLER than the window, the ray
    // never leaves its own receiver's acceptance band: the surface it was launched from
    // qualifies as its own occluder for the entire march, and every fragment reports a hit.
    //
    // This is not a tuning threshold; it is the condition under which the test can return an
    // answer at all. At the shipping 5 cm / 20 mm the ray clears the window once the light is
    // ~24° off the surface, and below ~12° there is nothing to read. That regime is not one
    // the feature was ever serving: a contact shadow at grazing light is a long CAST shadow,
    // which the cascades draw, and what the march produced there instead was a full-strength
    // false positive across open ground (Daydream Home's default document — an empty flat
    // plane at golden hour — lost 70 % of its direct sun to it, DH-0611).
    //
    // The old guard here was `ndotl <= 0.02`, which is the same intent at an unprincipled
    // constant: 1.1° off the surface, two orders of magnitude below where the march actually
    // stops meaning anything. Fading rather than stepping keeps the sun's passage through the
    // threshold over a day from drawing an edge of its own.
    float climbFade = smoothstep(0.5, 1.0, (lengthWS * ndotl) / max(thickness, 1e-5));
    if (climbFade <= 0.0) return 0.0;

    // Screen-extent guard — see the block comment above. Project the march's two
    // endpoints and fade out when the whole reach is sub-texel, where the depth
    // comparison below can only read this fragment's own neighbourhood.
    float2 pxStart, pxEnd;
    if (!illumiViewToPixels(frame, viewPos, dims, pxStart) ||
        !illumiViewToPixels(frame, viewPos + LviewN * lengthWS, dims, pxEnd)) {
        return 0.0;                     // march crosses the eye plane — no screen extent
    }
    float extentFade = smoothstep(kContactShadowMinPixels, kContactShadowFullPixels,
                                  length(pxEnd - pxStart));
    if (extentFade <= 0.0) return 0.0;  // and skip the march entirely: it can only be noise

    // The same climb test against the triangle itself. `ndotl` above is the SHADING normal's, and
    // on smooth-shaded relief a facet can sit much closer to the light's plane than its smoothed
    // normal says: the ray then skims the facet it left and reports it as an occluder, drawing
    // hard-edged dark triangles across a sunlit mound.
    float3 Ng = illumiDepthNormal(gDepth, frame, viewPos, originPx, dims);
    climbFade = min(climbFade, smoothstep(0.5, 1.0, (lengthWS * dot(Ng, LviewN)) / max(thickness, 1e-5)));
    if (climbFade <= 0.0) return 0.0;

    float  stepLen = lengthWS / float(steps);
    // Self-shadow guard: lift the ray off the originating surface and require
    // an occluder to be at least this far in front before it counts.
    float  bias    = max(lengthWS * 0.05, 1e-4);
    // The ray is a line, so its clip-space position is one too: a projection for its start and one for a step, not one a
    // step. And a short march crosses few pixels, so steps in a row land in the same one: what is read there is kept.
    float3 start   = viewPos + LviewN * bias;
    float4 clip0   = frame.projection * float4(start, 1.0);
    float4 clipD   = frame.projection * float4(LviewN * stepLen, 0.0);
    uint2  seenPx  = originPx;      // the origin's own pixel: never an occluder (below)
    bool   stands  = false;         // …whether the surface seen in `seenPx` can occlude, and how far off it is
    float  sceneViewZ = 0.0;

    for (uint i = 0u; i < steps; ++i) {
        float  t    = float(i + 1u);
        float4 clip = clip0 + clipD * t;
        if (clip.w <= 1e-5) break;
        float3 ndc = clip.xyz / clip.w;
        float2 uv  = ndc.xy * float2(0.5, -0.5) + 0.5;
        if (any(uv < float2(0.0)) || any(uv > float2(1.0))) break;  // ray left the screen
        uint2  px  = min(uint2(uv * float2(dims)), dims - 1u);
        // ── The step has to LEAVE this fragment's own pixel to mean anything ─────────
        //
        // The depth read below is a POINT read at integer pixel granularity, so while the
        // ray is still inside the pixel it started in, `gDepth.read(px)` returns THIS
        // fragment's own depth — the ray is being compared against the very surface it was
        // launched from. `diff` is then just how far the ray has travelled into the scene
        // along the light direction, which for the first step is `bias + lengthWS/steps`
        // (6.7 mm at the shipping 5 cm / 12 steps) and lands squarely inside the acceptance
        // window `(bias, bias + thickness)` = (2.5 mm, 22.5 mm). Every such fragment reports
        // a first-step hit at full weight, i.e. `occ == 1`.
        //
        // The `extentFade` guard above does NOT cover this: it validates the extent of the
        // WHOLE march, and a march can span 2+ pixels — passing that test at full strength —
        // while each of its 12 steps advances only ~0.2 px and never leaves the origin texel.
        // Total extent and per-step extent are different quantities, and the comparison that
        // has to be resolvable is the per-step one.
        //
        // Measured on Daydream Home's default document (an EMPTY flat dirt plane at golden
        // hour, sun 6.8° above the horizon and near the view axis — the geometry that
        // foreshortens the march hardest): the ground lost 70 % of its direct sun beyond
        // ~9 m, as a hard-edged dark band whose edge sat at a constant ~2.5 px of march
        // extent across an 8× reach sweep. There is nothing in that scene to cast a shadow.
        //
        // Skipping costs no real occlusion: a fragment IS the visible surface at its own
        // pixel, so the depth stored there can only ever be its own. When every step is
        // skipped the march returns 0 — which is the honest answer for a march that cannot
        // resolve anything, and the same contract the extent guard already established.
        if (any(px != seenPx)) {
            seenPx = px;
            stands = false;
            float  sceneDepth = all(px == originPx) ? 1.0 : gDepth.read(px);
            if (sceneDepth < 0.99999) {                                 // sky — no occluder
                // An occluder stands ABOVE the receiver's triangle. The depth read is the surface at the
                // pixel CENTRE, not under the ray, so on ground seen edge-on a neighbouring pixel of the
                // same ground (or of a facet falling away from it) otherwise passes for something in front.
                float2 centre = (float2(px) + 0.5) / float2(dims);
                float4 cView  = frame.invProjection * float4(centre.x * 2.0 - 1.0, 1.0 - centre.y * 2.0, sceneDepth, 1.0);
                float3 seen   = cView.xyz / cView.w;
                stands = dot(seen - viewPos, Ng) >= lengthWS * 0.1;
                sceneViewZ = seen.z;                                    // (a depth's view z is the same across the pixel)
            }
        }
        if (!stands) continue;

        // Compare distances-into-scene (camera looks down -Z, so distance == -z).
        float  diff = sceneViewZ - (start.z + LviewN.z * stepLen * t);  // >0: ray is BEHIND the surface
        if (diff > bias && diff < bias + thickness) {
            // Densest at the contact, and scaled by how much of a pixel the march
            // actually spans — a hit found by a barely-resolved march is worth
            // proportionally less than one found by a fully-resolved one.
            return (1.0 - float(i) / float(steps)) * extentFade * climbFade;
        }
    }
    return 0.0;
}

__attribute__((noinline)) static float illumiContactShadow(
    depth2d<float, access::read> gDepth,
    constant FrameUniforms&      frame,
    float3                       viewPos,    // fragment position, view space
    float3                       LviewN,     // normalized view-space dir TOWARD the light
    uint2                        dims,       // depth-buffer (width, height)
    uint2                        originPx,   // THIS fragment's own pixel (the kernel's gid)
    float                        lengthWS,   // march reach, world units
    uint                         steps,
    float                        thickness,  // occluder depth window, world units
    float                        ndotl       // surface NdotL toward the sun
) {
    return illumiContactShadowInline(gDepth, frame, viewPos, LviewN, dims, originPx, lengthWS, steps, thickness, ndotl);
}

/// Daydream DH-2138 — what of the way from `P` to a window at `P + R · reach` something ON SCREEN stands in, 0…1: a tub
/// between a floor and the window behind it. Ten depth reads, closer together near the surface; no memory, no noise.
__attribute__((noinline)) static float reflectionBlocked(depth2d<float, access::read> gDepth, constant FrameUniforms& frame,
                                                         float3 P, float3 N, float3 R, float reach, uint2 dims, uint2 originPx) {
    const float kDeep = 0.9;        // how deep a thing is taken to be behind the face seen, metres
    const uint steps = 10u;
    float3 v0 = (frame.view * float4(P, 1.0)).xyz, d = (frame.view * float4(R, 0.0)).xyz, n = (frame.view * float4(N, 0.0)).xyz;
    float blocked = 0.0;
    for (uint i = 1u; i <= steps; ++i) {
        float u = float(i) / float(steps + 1u), s = reach * u * u;
        float3 v = v0 + d * s;
        float4 clip = frame.projection * float4(v, 1.0);
        if (clip.w <= 1e-4) break;
        float2 uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
        if (any(uv < 0.0) || any(uv >= 1.0)) break;
        uint2 px = min(uint2(uv * float2(dims)), dims - 1u);
        if (all(px == originPx)) continue;
        float z = gDepth.read(px);
        if (z >= 0.99999) continue;
        float2 c = (float2(px) + 0.5) / float2(dims);
        float4 q = frame.invProjection * float4(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, z, 1.0);
        float3 seen = q.xyz / q.w;
        float behind = seen.z - v.z, above = dot(seen - v0, n);
        blocked = max(blocked, smoothstep(0.02, 0.08, behind) * (1.0 - smoothstep(kDeep * 0.7, kDeep, behind)) * smoothstep(0.01, 0.05, above));
    }
    return blocked;
}

/// The share of a lobe of half width `s` round `x` that falls within ±`h` (one axis, a box lobe): 1 well inside, and
/// h / s where the lobe is the wider of the two.
static inline float lobeWithin(float x, float h, float s) {
    return saturate((x + h) / (2.0 * s) + 0.5) - saturate((x - h) / (2.0 * s) + 0.5);
}

/// Daydream DH-2138 — the WINDOWS of a surface's own room in its reflection, which the live view's light grid only holds
/// as a blur: the sky and the yard along `R`, through each opening's rectangle. rgb = their radiance by the share of the
/// lobe they fill, a = the share left for the room. No ray is cast: what stands in front of a window is not seen.
__attribute__((noinline)) static float4 windowReflection(const device AreaLight* areaLights, uint count, uint fragLayer, float3 P, float3 N, float3 R,
                               float roughness, float lod, constant float4* crowns, constant FrameUniforms& frame,
                               depth2d<float, access::read> gDepth, uint2 gid,
                               float3 sunColor, float3 Ld, const device LiveGIProbe* probes, LiveGIGrid grid,
                               texturecube<half> prefilteredCube, texturecube<half> irradianceCube) {
    constexpr sampler s(filter::linear, mip_filter::linear);
    const float spread = 0.01 + 1.3 * roughness * roughness;
    float filled = 0.0, through = 0.0;
    float3 Pw = P;
    for (uint i = 0; i < count; ++i) {
        const device AreaLight& al = areaLights[i];
        if (al.isAperture <= 0.5 || (al.layerMask & fragLayer) == 0u) continue;
        float3 ex = al.ex, ey = al.ey, n = cross(ex, ey), d = float3(al.center) - P;
        float toward = dot(R, n), off = dot(d, n);
        if (toward >= 0.0 || off >= 0.0) continue;     // the reflection leaves by it, from the room's side
        float t = off / toward;
        float3 at = R * t - d;
        float hx = length(ex), hy = length(ey), soft = max(t * spread, 0.004);
        float c = lobeWithin(dot(at, ex) / hx, hx, soft) * lobeWithin(dot(at, ey) / hy, hy, soft);
        if (c <= 0.0) continue;
        if (c > filled) Pw = P + R * t;
        filled += c;
        through += c * (1.0 - saturate(al.apertureOpacity));
    }
    if (filled <= 0.002) return float4(0.0, 0.0, 0.0, 1.0);
    if (filled > 1.0) { through /= filled; filled = 1.0; }
    const float clear = 1.0 - reflectionBlocked(gDepth, frame, P, N, R, distance(P, Pw), uint2(gDepth.get_width(), gDepth.get_height()), gid);
    if (clear <= 0.0) return float4(0.0, 0.0, 0.0, 1.0);
    filled *= clear; through *= clear;
    const float iblIntensity = frame.iblIntensity;
    // The sky from the cube, kept clear of its lawn; the ground from the grid's open-air points outside that window, which
    // hold the deck or the paving that lies there. (The cube's ground is grass whatever the yard is made of.)
    const float below = saturate(0.5 - R.y / (2.0 * spread + 0.1));
    float3 up = normalize(float3(R.x, max(R.y, 0.05 + spread), R.z));
    float3 out = float3(prefilteredCube.sample(s, up, level(lod)).rgb) * iblIntensity;
    if (below > 0.0) {
        float4 ground, unused = liveGISampleOutdoorPair(probes, grid, Pw + R * 0.5, float3(0.0, 1.0, 0.0), R, R, &ground);
        float3 fallback = float3(prefilteredCube.sample(s, R, level(lod)).rgb) * iblIntensity;
        out = mix(out, mix(fallback, ground.rgb, unused.a), below);
    }
    if (crowns[1].x + crowns[0].x > 0.0) {
        float4 yard = yardReflection(crowns, Pw, R, spread);
        float3 facing = normalize(float3(-R.x, 0.15, -R.z));
        // Leaves send back a little plain sky from their gloss beside their own colour.
        out = out * yard.a + (yard.rgb * 0.8 + 0.02 * (1.0 - yard.a)) * (float3(irradianceCube.sample(s, facing).rgb) * iblIntensity
                                         + sunColor * (0.3183 * 0.5 * saturate(dot(facing, Ld))));
    }
    return float4(out * through, 1.0 - filled);
}

// ── DEFOCUS-AWARE SHADING RATE (opt-in, `lightingDefocusShadingMinCoC`, VZ-0197) ─────────────
//
// Where the lens will spread every pixel over a disc ≥ `frame.lightingCoarseMinCoC` px in radius
// (a 16×16 tile whose geometry is ALL that far out of focus — the renderer's `illumi_dof_shading_tiles`
// map), a 2×2 quad of ONE surface (four geometry pixels whose view depths agree within 2 %) is shaded
// once, at its top-left pixel, and that radiance is written to all four: the depth-of-field gather
// then averages it over > 100 px, so the 2×2 replication (a 2-px box, σ 0.5 px) widens the blur
// against the disc's σ (≥ gate/2) by < 1.5 % at a 6-px gate and shifts it ½ px. A quad must also be
// ONE orientation (its four normals within ~8°): an edge or a bevel carries thin highlights, whose
// defocused image is a bokeh rim, not a smooth average. Every other pixel — in focus, a silhouette or sky
// in the quad, a partial tile at the frame edge — is shaded exactly as before.
//
// Two variants, one dispatch each: COARSE (a thread per quad: shades the coarse quads, returns on the
// rest) and SKIP (a thread per pixel: returns on exactly those quads, shades the rest). The two tests
// are the same function of the same inputs, so every pixel is written by exactly one of them. Neither
// constant defined (every other host, and this one while off) ⇒ the kernel is the one it always was.
constant bool kLightingCoarseFC     [[function_constant(6)]];
constant bool kLightingCoarseSkipFC [[function_constant(7)]];
constant bool kLightingCoarse     = is_function_constant_defined(kLightingCoarseFC) && kLightingCoarseFC;
constant bool kLightingCoarseSkip = is_function_constant_defined(kLightingCoarseSkipFC) && kLightingCoarseSkipFC;
constant bool kLightingShadingRate = kLightingCoarse || kLightingCoarseSkip;
// The shading-rate tile edge (px) — `illumi_dof_shading_tiles` reduces tiles of this size.
constant uint kLightingRateTile = 16u;

/// Is the 2×2 quad whose top-left pixel is `q` shaded once (the defocus shading rate)? The single
/// test BOTH variants evaluate, so their pixel sets partition the frame.
static inline bool lightingQuadIsCoarse(uint2 q, uint w, uint h,
                                        depth2d<float, access::read> gDepth,
                                        texture2d<half, access::read> gNormalRgh,
                                        texture2d<float, access::read> rateTiles,
                                        constant FrameUniforms& frame) {
    if (!(frame.lightingCoarseMinCoC > 0.0)) return false;
    if (q.x + 1u >= w || q.y + 1u >= h) return false;                  // a ragged edge: per pixel
    uint2 t = min(q / kLightingRateTile, uint2(rateTiles.get_width() - 1u, rateTiles.get_height() - 1u));
    if (rateTiles.read(t).r < frame.lightingCoarseMinCoC) return false; // not defocused throughout
    float d0 = gDepth.read(q), d1 = gDepth.read(q + uint2(1u, 0u));
    float d2 = gDepth.read(q + uint2(0u, 1u)), d3 = gDepth.read(q + uint2(1u, 1u));
    if (max(max(d0, d1), max(d2, d3)) >= 0.99999) return false;        // sky in the quad: per pixel
    // One surface: the four VIEW depths within 2 % (a perspective projection's z/w does not depend
    // on the pixel's x, y — jitter included — so the axis unprojection is exact for all four).
    float4 z;
    for (uint k = 0u; k < 4u; ++k) {
        float d = (k == 0u) ? d0 : (k == 1u) ? d1 : (k == 2u) ? d2 : d3;
        float4 v = frame.invProjection * float4(0.0, 0.0, d, 1.0);
        z[k] = abs(v.z / max(abs(v.w), 1e-8));
    }
    float zmin = min(min(z.x, z.y), min(z.z, z.w)), zmax = max(max(z.x, z.y), max(z.z, z.w));
    if (zmax - zmin > 0.02 * zmin) return false;
    // …and ONE orientation: the four shading normals within ~8° of the leader's. A bevel, a crease or
    // a moulding's edge is where a thin specular highlight lives (the Digital Clock's moonlit sill at
    // 23:47): lit once per quad it would alias along its length, a bright line's bokeh beading.
    float3 n0 = octDecode(float2(gNormalRgh.read(q).rg));
    for (uint k = 1u; k < 4u; ++k) {
        uint2 p = q + uint2(k & 1u, k >> 1u);
        if (dot(n0, octDecode(float2(gNormalRgh.read(p).rg))) < 0.99) return false;
    }
    return true;
}

/// Write one lighting output: this pixel, or — in the coarse variant — the whole 2×2 quad it leads.
template <typename T>
static inline void lightingStore(texture2d<T, access::write> tex, vec<T, 4> v, uint2 gid) {
    tex.write(v, gid);
    if (kLightingCoarse) {
        tex.write(v, gid + uint2(1u, 0u));
        tex.write(v, gid + uint2(0u, 1u));
        tex.write(v, gid + uint2(1u, 1u));
    }
}

/// Daydream DH-1304 — one AOV slice's running mean: this pixel, or — in the coarse variant — the
/// whole 2×2 quad it leads (each quad pixel keeps its own history). `w` is the frame's 1/N.
static inline void aovStore(texture2d_array<float, access::read_write> aov, uint slice,
                            float3 v, float w, uint2 gid) {
    aov.write(float4(mix(aov.read(gid, slice).rgb, v, w), 1.0), gid, slice);
    if (kLightingCoarse) {
        uint2 p1 = gid + uint2(1u, 0u), p2 = gid + uint2(0u, 1u), p3 = gid + uint2(1u, 1u);
        aov.write(float4(mix(aov.read(p1, slice).rgb, v, w), 1.0), p1, slice);
        aov.write(float4(mix(aov.read(p2, slice).rgb, v, w), 1.0), p2, slice);
        aov.write(float4(mix(aov.read(p3, slice).rgb, v, w), 1.0), p3, slice);
    }
}

// ── Lean specialisation (Munimyni iPhone, 2026-11) ──────────────────────────────────────────────
// Two uint function constants the host sets to what this frame can actually reach: `kLightingFlagMask`
// is ANDed into `frame.frameFlags`, and `kLightingFeat` gates every scene feature (light loops, the
// interior rooms, the tag-banded materials, …). A cleared bit means "the runtime test below is false
// for every pixel this frame", so the compiler deletes that code and the pixels are unchanged — the
// uber kernel's cost on a tile GPU is mostly the REGISTERS its dead branches hold, not the branches.
// Undefined (every host that does not opt in) ⇒ all bits set ⇒ the kernel it always was.
constant uint kLightingFlagMaskFC [[function_constant(11)]];
constant uint kLightingFeatureMaskFC [[function_constant(12)]];
constant uint kLightingFlagMask = is_function_constant_defined(kLightingFlagMaskFC) ? kLightingFlagMaskFC : 0xFFFFFFFFu;
constant uint kLightingFeat = is_function_constant_defined(kLightingFeatureMaskFC) ? kLightingFeatureMaskFC : 0xFFFFFFFFu;
// Scene bits (the host derives them from the frame uniforms):
#define kLFPoint        (1u << 0)    // pointLightCount > 0
#define kLFSpot         (1u << 1)    // spotLightCount > 0
#define kLFArea         (1u << 2)    // areaLightCount > 0
#define kLFDirs         (1u << 3)    // directionalLightCount > 0 (the fill directionals)
#define kLFContact      (1u << 4)    // contactShadowStrength > 0
#define kLFInterior     (1u << 5)    // interiorMask != 0
#define kLFSSS          (1u << 6)    // sssStrength > 0 (or the debug force)
#define kLFAerial       (1u << 7)    // aerialPerspectiveDensity > 0
#define kLFExtGBuffer   (1u << 8)    // extendedGBuffer != 0
#define kLFMultiBounce  (1u << 9)    // filmMedium.z > 0.5
#define kLFLeafScene    (1u << 10)   // leafTransmittanceRatio > 0 || leafTransmission > 0
#define kLFPlushScene   (1u << 11)   // plushTransmission > 0 || plushSheen > 0
#define kLFShadeScene   (1u << 12)   // shadeTransmission > 0
#define kLFLiveGI       (1u << 13)   // the live GI probe grid is on (DH-1567)
// Tile bits (always set for a frame; a tile list without such pixels clears them):
#define kLFOpenAir      (1u << 14)   // a surface outside every room
#define kLFLampRings    (1u << 21)   // a surface within 10 opening radii of a spot
#define kLFLampRim      (1u << 22)   // …within 20
#define kLFSkyDiffuse   (1u << 15)   // a surface the environment lights diffusely (none in a room whose fill the grid brings)
// Material bits (the host declares which G-buffer material classes its scene draws):
#define kLFHair         (1u << 16)   // hair-tagged fibres
#define kLFAniso        (1u << 17)   // brushed / grained anisotropy (normalRoughness.a > 1)
#define kLFCasing       (1u << 18)   // the sausage-casing glaze band (0.66, 0.9)
#define kLFSheen        (1u << 19)   // cloth sheen (negative emission alpha)
#define kLFCoat         (1u << 20)   // clearcoat (positive emission alpha)
static inline bool lf(uint bit) { return (kLightingFeat & bit) != 0u; }

// ── Split lighting (Daydream DH-1985) ────────────────────────────────────────────────────────────
// The same kernel compiled as TWO small ones, run back to back: `locals` (1) shades only the tiled
// point / spot / area lights and stores their sum; `base` (2) has those loops compiled out and reads
// the sum back where the loops stood. Term for term the monolithic answer (the sum passes through one
// half-float store). Why: a tile GPU sizes every thread for the kernel's widest path, so the loops and
// the sun + sky + bounce code each slow the other down by merely being compiled together. Undefined
// (every host that does not opt in) ⇒ 0 ⇒ the one kernel it always was.
constant uint kLightingSplitFC [[function_constant(15)]];
constant uint kLightingSplit = is_function_constant_defined(kLightingSplitFC) ? kLightingSplitFC : 0u;
constant bool kLightingSplitLocals = kLightingSplit == 1u;
constant bool kLightingSplitBase   = kLightingSplit == 2u || kLightingSplit == 3u;
// Daydream DH-2010 — the sun's visibility (shadow, contact, cloud) from a kernel of its own, `illumi_sun_light`; the base pass reads it.
constant bool kLightingSunPassFC [[function_constant(17)]];
constant bool kLightingSunPass = is_function_constant_defined(kLightingSunPassFC) && kLightingSunPassFC;
// Daydream DH-2016 — the kernel runs on a list of 16 px tiles (`illumi_light_tile_lists`), a threadgroup each; and the
// form of it for tiles with no sky in them.
constant bool kLightingTiledFC [[function_constant(18)]];
constant bool kLightingNoSkyFC [[function_constant(19)]];
constant bool kLightingTiled = is_function_constant_defined(kLightingTiledFC) && kLightingTiledFC;
constant bool kLightingNoSky = is_function_constant_defined(kLightingNoSkyFC) && kLightingNoSkyFC;
/// On tile lists nothing reads a term by itself: the host lists tiles only for a frame with no debug view, no hand-off to a
/// traced pass, no capture and no skin. A term kept to the end for one of those is registers every pixel pays for (DH-2065).
constant bool kLightingWhole = kLightingTiled;
constant bool kLightingApertureGrid = kLightingSplit == 3u;   // DH-1992: the base pass, window proximity read from its volume

/// The mean of 3 × 3 bilinear depth compares a texel apart, in four. Those nine cover 4 × 4 texels with weights
/// (1 − f, 1, 1, f) on each axis, and one compare placed between two texels returns any weighted pair of them, so two
/// a side say the same thing (to the sampler's own 1/256 of a texel). Daydream DH-2032.
static inline float illumiAtlasPCF3(depth2d_array<float, access::sample> atlas, sampler s, float2 uv, uint slice, float ref, float texel) {
    float2 p = uv / texel - 0.5, i = floor(p), f = p - i;
    float2 wa = 2.0 - f, wb = 1.0 + f;                                     // the pairs (i − 1, i) and (i + 1, i + 2)
    float2 a = (i - 0.5 + 1.0 / wa) * texel, b = (i + 1.5 + f / wb) * texel;
    return (atlas.sample_compare(s, a, slice, ref) * wa.x * wa.y
          + atlas.sample_compare(s, float2(b.x, a.y), slice, ref) * wb.x * wa.y
          + atlas.sample_compare(s, float2(a.x, b.y), slice, ref) * wa.x * wb.y
          + atlas.sample_compare(s, b, slice, ref) * wb.x * wb.y) * (1.0 / 9.0);
}

/// The normal the sun is asked about, where it only grazes. Down a quilt's stitched seam or along a cushion's edge the surface turns from
/// the sun and back inside a pixel: each pixel answered for the one slope at its centre, and the seam came out as a row of dark dots. So
/// where the slopes round the pixel reach either side of the sun's edge, it answers for their mean: that of max(0, x) over [c - w, c + w].
/// `facing` is the slope beside it that faces the sun most, for the shadow to be looked up by: a grazing slope's lookup is pushed so far off
/// the surface that it leaves the shadow the surface stands in (a shaded wall's tile edges shone).
static inline float3 sunGrazingNormal(texture2d<half, access::read> gNormalRgh, uint2 gid, uint2 dims, float3 N, float3 Ld, thread float3& facing) {
    facing = N;
    float c = dot(N, Ld);
    if (abs(c) > 0.2) return N;
    int2 last = int2(dims) - 1;
    float w = 0.0, most = c;
    for (int axis = 0; axis < 2; ++axis) {
        float least = 2.0;
        for (int side = -1; side <= 1; side += 2) {
            int2 q = int2(gid);
            q[axis] += side;
            float3 n = octDecode(float2(gNormalRgh.read(uint2(clamp(q, int2(0), last))).rg));
            float  s = dot(n, Ld);
            least = min(least, abs(s - c));          // the nearer in slope of the two: at an outline the other is something else
            if (s > most) { most = s; facing = n; }
        }
        w += 0.5 * least;
    }
    if (abs(c) >= w) { facing = N; return N; }
    return normalize(N + Ld * ((c + w) * (c + w) / (4.0 * w) - c));
}

kernel void illumi_lighting(
    texture2d<half,  access::read>          gAlbedoMet      [[texture(0)]],
    texture2d<half,  access::read>          gNormalRgh      [[texture(1)]],
    texture2d<half,  access::read>          gEmission       [[texture(2)]],
    // DH-0140 — the photo-lane sixth G-buffer target (see `GBufferOut.material`). Read ONLY
    // when `frame.extendedGBuffer != 0`; the host binds any texture otherwise.
    texture2d<half,  access::read>          gMaterial       [[texture(21)]],
    depth2d<float,   access::read>          gDepth          [[texture(3)]],
    texture2d<half,  access::write>         outHDR          [[texture(4)]],
    texture2d<half,  access::read>          aoTex           [[texture(5)]],
    texture2d<float, access::sample>        skyEquirect     [[texture(6)]],
    texturecube<half, access::sample>       irradianceCube  [[texture(7)]],
    texturecube<half, access::sample>       prefilteredCube [[texture(8)]],
    depth2d_array<float, access::sample>    shadowMap       [[texture(9)]],
    // Phase 3.2 — split-sum DFG LUT. RG channels: (scale, bias) such that
    // specular = prefilteredEnv * (F0 * scale + bias). Baked once on init;
    // `frame.dfgLUTEnabled == 0` falls back to Lagarde's roughness-Schlick.
    texture2d<half,  access::sample>        dfgLUT          [[texture(10)]],
    // Phase 4.10 — per-spot shadow depth atlas.
    depth2d_array<float, access::sample>    spotShadowAtlas [[texture(13)]],
    // #60 task 5 increment 2 — LTC area-light specular LUTs (Minv + magnitude).
    texture2d<float, access::sample>        ltcMat          [[texture(16)]],
    texture2d<float, access::sample>        ltcMag          [[texture(17)]],
    // Light-layer G-buffer target (R32Uint). Cleared to 0xFFFFFFFF for sky pixels;
    // each instance writes its `layer` bitfield here. A light contributes only when
    // (light.layerMask & fragLayer) != 0. When the host leaves every instance and
    // light at the default 0xFFFFFFFF the mask is always non-zero ⇒ no change.
    texture2d<uint,  access::read>          gLayer          [[texture(18)]],
    // Point-light cube depth atlas: 6 slices per shadowed light (slice = cube*6 + face).
    // Bound to a same-type placeholder when point shadows are off; never sampled then.
    depth2d_array<float, access::sample>    pointShadowAtlas [[texture(19)]],
    // Issue #65 — screen-space SSS diffuse side buffer. rgb = the diffuse-lit
    // irradiance of an SSS-flagged pixel; a = the SSS mask (1 = blur this pixel,
    // 0 = leave it). Written ONLY when frame.sssStrength > 0 (else the binding is
    // an unread dummy and the write is skipped, so non-SSS scenes pay nothing).
    // (texture(20): 18/19 were taken by gLayer/pointShadowAtlas in the merge.)
    texture2d<half,  access::write>         sssOut          [[texture(20)]],
    // DH-0896 — the EXACT specular-IBL term this pixel's composite carries (the sky
    // reflection, after specular occlusion, the interior split, clearcoat attenuation and
    // aerial perspective), handed to the RT reflection pass so a reflection ray that HITS
    // the scene can REPLACE the sky it saw instead of being added on top of it. Written
    // only when the host binds a full-size target (RT reflections on); otherwise the
    // binding is a 1×1 dummy and the write is skipped, so every other frame pays nothing.
    texture2d<half,  access::write>         specIBLOut      [[texture(22)]],
    // The diffuse SKY share of the final composite, handed to the traced GI pass — the
    // diffuse sibling of `specIBLOut`. A traced GI estimate integrates the whole hemisphere
    // (its misses ARE the sky), so where it runs it REPLACES this share instead of adding a
    // second sky on top of it. Written only when the host binds a full-size target.
    texture2d<half,  access::write>         diffSkyOut      [[texture(23)]],
    // Daydream DH-1300 — the material-layer target (`GBufferOut.materialLayer`: the instance slot,
    // or kMaterialLayerNone) and the frame's instance buffer it indexes, viewed as float4s
    // (IlluminatoramaMaterialLayers.h). Read only under kFrameFlagLayeredSpecular.
    texture2d<uint,  access::read>          gMaterialLayer  [[texture(26)]],
    const device float4*                    layerInstances  [[buffer(2)]],
    constant FrameUniforms&                 frame           [[buffer(0)]],
    const device PointLight*                pointLights     [[buffer(1)]],
    const device SpotLight*                 spotLights      [[buffer(3)]],
    const device AreaLight*                 areaLights      [[buffer(4)]],
    const device DirectionalLight*          extraDirectionals [[buffer(5)]],
    // Per-face view-projection matrices for shadowed point lights (6 per cube).
    const device float4x4*                  pointShadowFaces [[buffer(6)]],
    // Interior daylight apertures (S3.5 Stage D) — gates on the count/strength in
    // frame.interiorIrrDown.w / interiorIrrSide.w, both 0 unless the host opts in.
    const device InteriorAperture*          interiorApertures [[buffer(7)]],
    // Daydream DH-1699 — each room's own bands (diffuse irradiance up/side/down + grade weight, specular
    // radiance up/side/down), 6 float4 per light-layer bit; enable word at kInteriorRoomBandsEnable.
    const device float4*                    interiorRoomBands [[buffer(13)]],
    // S4.1 — the TLAS for ray-traced soft sun shadows. The argument EXISTS only
    // in the kLightingRTSunShadow pipeline variant (function-constant-gated), and
    // the host binds it exactly when it selects that variant (the bit requires a
    // live TLAS, so there is always a real accel to bind).
    instance_acceleration_structure         rtSunAccel      [[buffer(8), function_constant(kLightingRTSunShadow)]],
    texture2d<float, access::read>          stillSun        [[texture(31), function_constant(kLightingRTSunShadow)]],   // DH-2169
    // Daydream DH-0540 — the host's spot-profile rows (`illumiSpotProfile`); a 1-float dummy when no spot names one.
    const device float*                     spotProfiles    [[buffer(9)]],
    // Daydream DH-1625 — the tiled light masks (`illumi_light_tiles`, IlluminatoramaLightTiles.h): one bit per
    // light per 16 px tile, set where the light can reach a surface in the tile. A clear bit means this kernel
    // would compute exactly 0 for that light everywhere in the tile — so the loops below skip it unread.
    const device uint*                      tileMasks       [[buffer(12)]],
    // Daydream DH-1462 — the cloud deck's sun transmittance (IlluminatoramaCloudShadow.h); the
    // disabled 8-float dummy when off, so every lookup is 1.
    const device float*                     cloudShadow     [[buffer(11)]],
    // Daydream DH-1567 — the live GI probe grid (IlluminatoramaLiveGI.h): interreflected light for interior
    // fragments. `liveGI.dimsEnabled.w` 0 ⇒ never read (the host binds a one-probe stand-in).
    constant LiveGIGrid&                    liveGI          [[buffer(14)]],
    const device LiveGIProbe*               liveGIProbes    [[buffer(15)]],
    constant float4*                        leafCrowns      [[buffer(20)]],   // DH-2134 — `leafCrownOpenness`; [0].x 0 ⇒ none
    // The defocus shading-rate tile map (least |CoC| of each 16×16 tile's geometry) — exists only in
    // the coarse / skip variants (`kLightingShadingRate`), which the host binds it for.
    texture2d<float, access::read>          rateTiles       [[texture(24), function_constant(kLightingShadingRate)]],
    // Daydream DH-1304 — the per-term AOV capture (running means, one slice per term — see
    // IlluminatoramaAOV.h) and its frame parameters. Exist only in the `kLightingAOVEnabled`
    // variants, which the host builds and binds for only while capturing.
    texture2d_array<float, access::read_write> aovOut       [[texture(25), function_constant(kLightingAOVEnabled)]],
    constant AOVUniforms&                   aovU            [[buffer(10), function_constant(kLightingAOVEnabled)]],
    // DH-1985 — the `locals` pass's sum of the tiled lights, read by the `base` pass (split lighting).
    texture2d<half,  access::read>          localLightsIn   [[texture(27), function_constant(kLightingSplitBase)]],
    texture2d<half,  access::read>          windowsIn       [[texture(11), function_constant(kLightingTiled)]],   // DH-2138
    texture3d<half,  access::sample>        apertureGrid    [[texture(28), function_constant(kLightingApertureGrid)]],
    texture2d<float, access::read>          sunLightIn      [[texture(30), function_constant(kLightingSunPass)]],
    constant ApertureGridParams&            apertureGridP   [[buffer(16), function_constant(kLightingApertureGrid)]],
    const device uint*                      tileList        [[buffer(17), function_constant(kLightingTiled)]],   // DH-2016
    uint2                                   tileSlot        [[threadgroup_position_in_grid]],
    uint2                                   inTile          [[thread_position_in_threadgroup]],
    uint2                                   gidIn           [[thread_position_in_grid]]
) {
    uint w = outHDR.get_width();
    uint h = outHDR.get_height();
    // Defocus shading rate (opt-in): the coarse variant runs a thread per 2×2 quad and shades its
    // top-left pixel; the skip variant leaves exactly those quads to it. Off ⇒ gid = gidIn.
    uint2 gid = kLightingCoarse ? gidIn * 2u : gidIn;
    if (kLightingTiled) { uint t = tileList[tileSlot.x]; gid = uint2(t & 0xFFFFu, t >> 16u) * kLightTileSize + inTile; }
    if (gid.x >= w || gid.y >= h) return;
    const uint frameFlags = frame.frameFlags & kLightingFlagMask;   // the lean variant's constant bits
    if (kLightingShadingRate) {
        bool coarse = lightingQuadIsCoarse(gid & ~uint2(1u), w, h, gDepth, gNormalRgh, rateTiles, frame);
        if (coarse != kLightingCoarse) return;
    }

    float depth = gDepth.read(gid);
    half4 emH = gEmission.read(gid);

    // Sky pixels (depth still cleared at 1.0). Reconstruct a world-space ray
    // through this pixel and sample the equirect HDR sky.
    float2 ndc = (float2(gid) + 0.5) / float2(w, h) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    if (kLightingSplitLocals && depth >= 0.99999) return;   // DH-1985 — sky: the base pass never reads this pixel's sum
    if (!kLightingNoSky && depth >= 0.99999) {
        // Unproject a far-plane point and subtract the camera to get the
        // world-space view ray. (Cheaper than running invViewProj twice.)
        float4 farClip = float4(ndc, 1.0, 1.0);
        float4 farWorld = frame.invViewProjection * farClip;
        float3 dir = normalize(farWorld.xyz / farWorld.w - frame.cameraWorldPos);
        // Physical model: behind the dome's clouds (its alpha = cloud transmittance).
        NightSkyParams night = frameNightSky(frame);
        // A host that draws its stars and moon analytically (the physical model) has nothing
        // point-sharp baked into the dome, so its background takes the smooth cubic
        // reconstruction (no texel staircase on cloud silhouettes, DH-0578); a dome that bakes
        // its own celestials keeps the bilinear sample those were tuned for.
        float4 skySample = (night.model > 0.5f) ? sampleSkyEquirectCubic(skyEquirect, dir)
                                                : sampleSkyEquirect4(skyEquirect, dir);
        float3 sky = skySample.rgb;
        // Analytic night sky (opt-in): pixel-sharp stars + a phase-correct moon
        // composited over the (celestial-free) dome. Zero params ⇒ exact no-op.
        // TAA's jittered projection supersamples the sub-pixel star cores.
        // Angular size of one pixel from the projection: tan(fovY/2) = 1/P[1][1].
        float pixAngle = (2.0f / frame.projection[1][1]) / float(h);
        float3 celestials;
        if (night.model > 1.5f) {
            // Model 2, the toy diorama's sky: an orthographic view sees a sliver of sky, so lay the whole dome across the
            // screen instead (about 110° wide), turning with the camera's heading, and size a pixel to match.
            float4 cxw = frame.invViewProjection * float4(1.0, 0.0, 1.0, 1.0);
            float3 cx = cxw.xyz / cxw.w;
            float4 c0w = frame.invViewProjection * float4(0.0, 0.0, 1.0, 1.0);
            float3 c0 = c0w.xyz / c0w.w;
            float3 R = normalize(cx - c0); R.y = 0.0f; R = normalize(R);
            float3 U = float3(-R.z, 0.0f, R.x);                 // horizontal, across the screen's vertical
            float K = 1.4f, aspect = float(w) / float(h);
            float3 d = R * (ndc.x * K * aspect * 0.5f) + U * (ndc.y * K * 0.5f * 2.0f) + float3(0.0f, 1.0f, 0.0f);
            float3 dd = normalize(d);
            pixAngle = 2.0f * K / float(h);
            celestials = nightCelestials(dd, night, pixAngle, sky);
        } else {
            celestials = nightCelestials(dir, night, pixAngle, sky);
        }
        if (night.model > 0.5f) celestials *= saturate(skySample.a);
        sky += celestials;
        lightingStore(outHDR, half4(half3(sky), 1.0h), gid);
        // Issue #65 — sky is never SSS; clear its mask so the composite skips it.
        if (lf(kLFSSS) && frame.sssStrength > 0.0) lightingStore(sssOut, half4(0.0h), gid);
        if (kLightingAOVEnabled) {   // DH-1304 — the background is `environment`; every other term 0
            float w = aovU.blend;
            for (uint s = 0u; s < kAOVCount; ++s) {
                aovStore(aovOut, s, (s == kAOVEnvironment || s == kAOVBeauty) ? sky : float3(0.0), w, gid);
            }
        }
        return;
    }

    half4 amH = gAlbedoMet.read(gid);
    half4 nrH = gNormalRgh.read(gid);

    real3 albedo    = real3(amH.rgb);
    // DH-1301 — `albedoMetallic.a` carries metalness, or (negative) a pure dielectric's diffuse roughness.
    real  metallic  = illumiUnpackMetallic(amH.a);
    float3 N         = octDecode(float2(nrH.rg));
    real  roughness = max(0.045, float(nrH.b));
    real3 emission  = real3(emH.rgb);
    // Phase 7b — the material's cloth-sheen strength, unpacked from the NEGATIVE emission
    // alpha the G-buffer writes (a surface is polished OR cloth, never both, so one channel
    // carries either). Declared HERE, above every light path, because that is the whole point
    // of the 2026-08-09 re-siting: it used to be read at the very bottom of this kernel, after
    // the point and spot loops had already closed, so a lamp-lit sofa received no sheen at all.
    // 0 for every non-cloth surface, and `brdf` early-outs exactly on 0.
    // DH-0081 — the negative alpha carries BOTH the strength (fraction) and the roughness BAND
    // (integer part): `-(band + strength)`. Band 0 is the historical 0.30 nap, so a default-nap
    // material decodes strength = -a and roughness = 0.30, exactly as before the band existed.
    real  sheenStrength  = 0.0;
    real  sheenRoughness = kClothSheenRoughness;
    if (lf(kLFSheen) && emH.a < -0.001h) {
        float m    = float(-emH.a);
        int   band = int(floor(m + 1e-3f));
        sheenStrength  = m - float(band);
        sheenRoughness = clothSheenRoughnessForBand(band);
    }
    // Sheen-only accumulator for `DebugTerm.clothSheen` (17). Every `brdf` call below is handed
    // `&clothSheen`, so the term can still be isolated even though it is no longer a separable
    // bolt-on. Untouched (and dead-stripped) when nothing in the scene is cloth.
    float3 clothSheen = float3(0.0);
    const bool sheenTraced = (frameFlags & kFrameFlagSheenTraced) != 0u;   // DH-2007
    // Light-layer bitfield for this fragment. Default (host never set a layer)
    // reads 0xFFFFFFFF, so (light.layerMask & fragLayer) is always non-zero below
    // ⇒ every light contributes exactly as before.
    uint   fragLayer = gLayer.read(gid).r;

    float3 worldPos = worldPosFromDepth(ndc, depth, frame.invViewProjection);
    // Traced rays leave from the surface the camera SEES, not from a depth-rebuilt point that
    // a substrate bias (or range) buried behind it — see `illumiSnapToVisibleSurface`.
    float3 rtPos = worldPos;
    if (kLightingRTSunShadow && kLightingShadowEnabled) {
        rtPos = illumiSnapToVisibleSurface(rtSunAccel, worldPos, frame.cameraWorldPos, ndc, depth,
                                           frame.invViewProjection, frame.rtSurfaceSnap.x,
                                           N, frame.rtSurfaceSnap.y, frame.rtSurfaceSnap.z);   // DH-0952 gate
    }
    // Surface → eye. Under a PARALLEL projection the eye is not a point: every
    // pixel is viewed along the same direction, so `cameraWorldPos − worldPos`
    // (which fans out from a finite eye) would put a fake radial gradient in
    // every view-dependent term — specular highlights sliding across a flat wall
    // as if lit by a nearby lamp. The camera's forward is the constant view axis;
    // `invView`'s third column is −forward in this right-handed convention.
    float3 V = (frame.diagramParams.w > 0.5)
             ? normalize(frame.invView[2].xyz)
             : normalize(frame.cameraWorldPos - worldPos);
    if ((frameFlags & kFrameFlagLeafFacesViewer) != 0u) {   // DH-2050
        N = leafNormalToViewer(N, float(nrH.a), V);
        roughness = leafGlossRoughness(roughness, float(nrH.a));
    }

    // Hair fibre (FurStrandField): the G-buffer normal slot carries the strand TANGENT. Everything that
    // follows shades with the fibre's FACING normal (the view vector minus its tangent component — the
    // cylinder normal at the strand's visible centre-line), and the sun swaps to the hair BSDF below.
    const bool isHair = lf(kLFHair) && (nrH.a > kHairTagLo && nrH.a < kHairTagHi);
    float3 hairT = float3(0.0);
    if (isHair) {
        hairT = N;
        float3 vp = V - hairT * dot(V, hairT);
        N = (length(vp) > 1e-3) ? normalize(vp) : N;
    }

    // Daydream DH-1984 — not foliage (a leaf's neighbours are other leaves) and not a fibre (its normal is the view's).
    real envNdotV = saturate(dot(N, V));
    if ((frameFlags & kFrameFlagNormalFootprint) != 0u && nrH.a > 0.5h && !isHair)
        envNdotV = footprintReflectionNdotV(gNormalRgh, gDepth, gid, w, h, depth, N, V);

    // ── DH-1014 — the layered BSDF's per-pixel energy terms (IlluminatoramaBSDF.h) ──────────
    // One DFG LUT read at (N·V, roughness) buys every light's multiple-scattering factor and the
    // diffuse base's share; cloth reads its sheen albedo at (N·V, sheenRoughness). Host-gated:
    // with neither flag set (or the LUT off) `le` stays `layeredOff()` and every lobe below is
    // the historical expression, so an opted-out host is byte-identical.
    bool layeredMS    = kLightingDFGLUTEnabled && (frameFlags & kFrameFlagLayeredMultiscatter) != 0u;
    bool layeredSheen = kLightingDFGLUTEnabled && (frameFlags & kFrameFlagLayeredSheen) != 0u;
    // DH-1300 — the instance's layer parameters (IlluminatoramaMaterialLayers.h): the per-material
    // specular F0 every lobe below mixes from. A pixel whose instance carries none reads the
    // legacy literal 0.04, so the flag costs one texel read and changes nothing else.
    MaterialLayers ml = illumiMaterialLayersNone();
    bool layeredCoat = kLightingDFGLUTEnabled && (frameFlags & kFrameFlagLayeredCoat) != 0u;
    bool filmOn = (frameFlags & kFrameFlagThinFilm) != 0u;   // DH-1014 thin film
    bool transOn = (frameFlags & kFrameFlagTranslucency) != 0u;   // DH-1302 per-material translucency
    if ((frameFlags & kFrameFlagLayeredSpecular) != 0u || layeredCoat || filmOn || transOn)
        ml = illumiMaterialLayersAt(layerInstances, illumiMaterialLayerSlot(gMaterialLayer.read(gid).r), 0xFFFFFFFFu);
    if ((frameFlags & kFrameFlagLayeredSpecular) == 0u) ml.spec = false;
    // DH-1309 / DH-1298 — the coat's weight and roughness first: the base's F0 depends on what it is
    // under (OpenPBR's relative IOR), and the coat terms are built from them below.
    real ccW = 0.0, ccR = 0.08;
    if (layeredCoat) {
        ccW = (emH.a > 0.001h) ? float(emH.a) : ml.coat;
        ccR = ml.any ? ml.coatRoughness : 0.08;
        if (!ml.any && frame.extendedGBuffer != 0.0) { float r = float(gMaterial.read(gid).a); if (r > 0.0) ccR = r; }
        ccR = max(ccR, real(0.02));
    }
    real3 dielF0 = real3((ccW > 0.001) ? illumiDielectricF0UnderCoat(ml, ccW) : illumiDielectricF0(ml));
    // DH-1014 — the thin film's tint at this pixel's view angle (float3(1) with no film on the instance).
    real3 filmTint = real3(filmOn ? illumiThinFilmTint(ml, saturate(dot(N, V)), metallic) : float3(1.0));
    filmOn = filmOn && ml.film;
    const bool exactSmith = (frameFlags & kFrameFlagExactSmith) != 0u;   // DH-2061 — its albedo is the LUT's A + B
    LayeredEnergy le = layeredOff();
    le.dielectricF0 = dielF0;
    le.filmOn = filmOn; le.filmTint = filmTint;
    if (layeredMS || layeredSheen) {
        constexpr sampler leSampler(filter::linear, address::clamp_to_edge);
        float leNdotV = envNdotV;
        float4 leLUT = float4(dfgLUT.sample(leSampler, float2(leNdotV, roughness)));
        if (exactSmith) leLUT.z = leLUT.x + leLUT.y;
        float  leSheenA = (layeredSheen && sheenStrength > 0.0)
                        ? float(dfgLUT.sample(leSampler, float2(leNdotV, sheenRoughness)).a) : 0.0;
        le = layeredEnergy(float3(albedo), metallic, leLUT, leSheenA, sheenStrength, layeredMS, layeredSheen, float3(dielF0),
                           (frameFlags & kFrameFlagDyedSheen) != 0u,   // DH-1316
                           filmOn, float3(filmTint));                                // DH-1014 thin film
    }
    // DH-1316 — the dyed sheen colour applies to the bolted-on sheen too (the layered BSDF is a host
    // opt-in of its own); `layeredOff()` leaves it false, so a host that sets neither is bit-identical.
    le.dyedSheen = (frameFlags & kFrameFlagDyedSheen) != 0u;
    le.microfibre = (frameFlags & kFrameFlagMicrofibreSheen) != 0u && sheenStrength > 0.0;   // DH-2080
    if (le.microfibre) {   // the cloth under the fuzz gets what the fuzz did not reflect
        float3 c = clothSheenTint(float3(albedo), le.dyedSheen);
        le.baseUnderSheen = saturate(1.0 - sheenStrength * max(c.r, max(c.g, c.b)) * microfibreAlbedo(envNdotV, sheenRoughness));
    }
    // DH-1306 — the unclipped GGX peak (IlluminatoramaBSDF.h `kFrameFlagGGXRelativeGuard`).
    le.ggxRelative = (frameFlags & kFrameFlagGGXRelativeGuard) != 0u;
    le.exactSmith = exactSmith;
    // DH-2052 — the exact Fresnel, and under the layered rule the matte gives up what the taller lobe now takes.
    le.exactFresnel = (frameFlags & kFrameFlagExactFresnel) != 0u;
    if (le.exactFresnel && le.multiscatter && metallic < 0.999) {
        float3 taken = 1.0 - float3(le.diffuseDirect) / (1.0 - metallic);
        taken *= mix(illumiExactFresnelRatio(envNdotV, roughness), 1.0, float(saturate(metallic)));
        le.diffuseDirect = real3((1.0 - metallic) * (1.0 - saturate(taken)));
    }
    // DH-1301 — diffuse roughness (EON): the lights with a direction below (sun, points, spots, fill
    // directionals, the SSS diffuse peel) evaluate the full lobe; the integrated sources (LTC area /
    // portal lights, the diffuse IBL + bands, the ambient supplement) its directional albedo.
    if ((frameFlags & kFrameFlagDiffuseRoughness) != 0u)
        le = layeredWithDiffuseRoughness(le, float3(albedo), illumiUnpackDiffuseRoughness(amH.a), saturate(dot(N, V)));
    // DH-1309 — the COAT as a layer (IlluminatoramaBSDF.h). Its strength is the G-buffer's emission.a
    // when that carries a coat (> 0), else the instance's own (a coat sharing the pixel with a sheen,
    // DH-1299); its roughness the instance's own on every lane (the Phase-7 kernel used 0.08 live).
    if (layeredCoat && ccW > 0.001) {
        constexpr sampler ccLutSampler(filter::linear, address::clamp_to_edge);
        // DH-2060 — a varnish's highlight sits on the varnish, not on the wood's bump (exports: the flag is theirs). DH-2175 — and the
        // coat takes the light its own slope takes, as the traced reflection prices it (`layeredRTWeights`).
        float coatNdotV = envNdotV; float3 coatN = float3(0.0);
        if ((frameFlags & kFrameFlagCoatTraced) != 0u && frame.extendedGBuffer != 0.0) {
            half4 mc = gMaterial.read(gid);
            if (illumiMaterialHasCoatNormal(mc)) { coatN = octDecode(float2(mc.gb)); coatNdotV = saturate(dot(coatN, V)); }
        }
        float4 lutC = float4(dfgLUT.sample(ccLutSampler, float2(coatNdotV, ccR)));
        if (exactSmith) lutC.z = lutC.x + lutC.y;
        // DH-1298 — the coat's own IOR, its colour, and the base's darkening under it.
        le = layeredWithCoat(le, ccW, ccR, illumiCoatF0(ml), lutC, illumiCoatColor(ml),
                             illumiCoatDarkening(ml, float3(albedo), ccW),
                             le.exactFresnel ? illumiExactFresnelRatio(coatNdotV, ccR) : 1.0);
        le.coatN = real3(coatN);
    }

    // Issue #65 — screen-space SSS. SSS-flagged pixels carry ≈0.95h in
    // normalRoughness.w (vertex-colour alpha ∈ [0.90,0.98]; above the foliage 0.0
    // / plush 0.55 / casing 0.75 bands, below opaque 1.0). When the scene opts in
    // (frame.sssStrength > 0) we accumulate the DIFFUSE-only lit term alongside the
    // normal composite — sun·vis + points + spots + fill-directionals + diffuse-IBL
    // + ambient — and hand it to the separable blur via `sssOut`. The whole branch
    // is dead for non-SSS scenes (sssStrength == 0) and non-SSS pixels (mask 0).
    bool   sssBand  = (nrH.a > 0.90h && nrH.a < 0.99h);
    bool   sssForce = (frame.sssDebugForceAll > 0.5) && (nrH.a > 0.5h); // headless verify
    bool   isSSS    = lf(kLFSSS) && (frame.sssStrength > 0.0) && (sssBand || sssForce);
    float3 sssDiffuse = float3(0.0);

    // Directional light, attenuated by the cascaded-shadow visibility term.
    // sample_compare returns 1.0 when `reference COMPARE_FUNC sample` holds.
    // We store front-most depths in the shadow map, so the surface is lit when
    // its light-space depth (minus bias) is ≤ the stored depth.
    constexpr sampler shadowSampler(filter::linear,
                                    compare_func::less_equal,
                                    address::clamp_to_edge);
    float3 Ld = normalize(frame.directionalLightDir);
    float3 Nsun = N;
    float3 sunFacing;
    if (kLightingSunPass && nrH.a >= 1.0h) Nsun = sunGrazingNormal(gNormalRgh, gid, uint2(w, h), N, Ld, sunFacing);   // Daydream DH-2157 (an export averages samples)
    real NdotL_sun = saturate(dot(Nsun, Ld));
    // S4.1 — the RT variant REPLACES the cascade-map visibility with traced cone
    // rays (still gated on kLightingShadowEnabled, whose "shadows off ⇒ 1.0"
    // contract `sunVisibility` owns). Both flags are function constants, so the
    // untaken branch is dead-stripped and the non-RT variant is byte-identical
    // to what it compiled to before this constant existed.
    real visibility;
    // DH-2010 — an opaque surface turned from the sun takes none of it, so nothing is looked up for it: not the shadow,
    // not the contact march, not the cloud. (Leaves, plush, shades and skin pass light through and hair wraps it; a
    // translucent sheet looks up its own far face below.)
    float sunSharp = 0.0;
    const bool sunBehind = NdotL_sun <= 0.0 && nrH.a >= 1.0h && !isHair;
    if (kLightingSunPass) {
        visibility = sunLightIn.read(gid).r;
    } else if (sunBehind) {
        visibility = 0.0;
    } else if (kLightingRTSunShadow && kLightingShadowEnabled) {
        visibility = (frameFlags & kFrameFlagStillSunShared) != 0u ? stillSun.read(gid).r : rtSunSoftVisibility(rtSunAccel, frame, rtPos, N, Ld, gid);
    } else {
        visibility = sunVisibility(shadowMap, shadowSampler, frame,
                                   worldPos, N, NdotL_sun, gDepth, SunDisc{ 0.0, 0.0, gid, uint2(w, h), 0u, nullptr }, sunSharp);
    }
    // ── Screen-space contact shadows (issue #65) ────────────────────────────
    // Fold a short screen-space ray-march occlusion into the sun visibility so
    // EVERY sun-driven term below (direct BRDF, leaf/plush transmission, the
    // casing clearcoat, plush sheen) darkens consistently at object contacts.
    // Off-by-default: `contactShadowStrength == 0` skips the march entirely.
    if (lf(kLFContact) && !kLightingSplitLocals && !kLightingSunPass && frame.contactShadowStrength > 0.0 && visibility > 0.0) {   // (the locals pass never reads the sun)
        float3 viewPos = (frame.view * float4(worldPos, 1.0)).xyz;
        float3 LviewN  = normalize((frame.view * float4(Ld, 0.0)).xyz);
        float  occ = illumiContactShadow(gDepth, frame, viewPos, LviewN,
                                         uint2(w, h), gid,
                                         frame.contactShadowLength,
                                         frame.contactShadowSteps,
                                         frame.contactShadowThickness,
                                         NdotL_sun);
        visibility *= saturate(1.0 - frame.contactShadowStrength * occ);
    }
    // The cumulus deck between this point and the sun (DH-1462) — folded into the SAME visibility, so
    // every sun-driven term below dims together under a cloud.
    if (!kLightingSunPass && !sunBehind) visibility *= illumiCloudSunTransmittance(cloudShadow, worldPos, Ld);
    // DH-2068. Lit from sun maps (a live frame) only what stands in a room asks (DH-2115): on a street every sunlit leaf asked every window. With the sun in a pass of its own that pass asks; and the locals pass, which never reads the sun, must not carry this code: it cost 0.3 ms at 4K there.
    if ((frameFlags & kFrameFlagSunThroughPanes) != 0u && !kLightingSunPass && !kLightingSplitLocals && visibility > 0.0 && (kLightingRTSunShadow || fragLayer != 0xFFFFFFFFu))
        visibility *= illumiSunThroughPanes(areaLights, frame.areaLightCount, worldPos + N * 2e-3, Ld);
    // Terms kept separate so the per-term split-render (frame.debugTerm) can
    // isolate any one of them; the normal path just sums them at the end.
    // Phase 7c — grain anisotropy, now with an AUTHORABLE grain axis. normalRoughness.w packs the
    // amount AND the orientation in two bands: (1.001,2] = HORIZONTAL grain (aniso = w-1, the
    // original encoding), (2.001,3] = VERTICAL grain (aniso = w-2). The G-buffer chose the band
    // from the SIGN of the instance's anisotropy (negative = vertical). This is why a brushed
    // fridge/dishwasher door can run its highlight up the panel while a range runs it across —
    // before, the tangent was reconstructed as `cross(N, up)` (horizontal on every vertical face)
    // and nothing could say otherwise. The reconstruction is still per-instance from a world
    // reference (not per-plank), but it's the STRETCH plus the AXIS that kill the plastic look.
    real aniso; bool grainVertical;
    if (!lf(kLFAniso) || nrH.a > 3.5h) { aniso = 0.0;       grainVertical = false; }   // [4, 5] = a cloth's hidden window (DH-2113)
    else if (nrH.a > 2.001h) { aniso = float(nrH.a - 2.0h); grainVertical = true;  }
    else if (nrH.a > 1.001h) { aniso = float(nrH.a - 1.0h); grainVertical = false; }
    else                     { aniso = 0.0;                 grainVertical = false; }
    float3 grainT = float3(0.0);
    if (aniso > 0.001) {
        // The per-instance axis (shared definition — IlluminatoramaCommon.h).
        grainT = anisoBaseTangent(N, grainVertical);
        if (frame.extendedGBuffer != 0.0) {
            // DH-0478 — the still carries the material's OWN grain direction per texel: `material.gb`
            // is (cos 2φ, sin 2φ) of the angle from the base tangent above, doubled so it is
            // sign-agnostic and wrap-free. A texel the pass never wrote (raw 0) decodes to length
            // √2, off the unit circle, and keeps the base tangent — every ungrained or legacy
            // pixel is pixel-identical to the live lane.
            float2 e = illumiMaterialGrain(gMaterial.read(gid));   // DH-2004 — either way the pixel stores it
            float l2 = dot(e, e);
            if (l2 > 0.5 && l2 < 1.5) {
                float phi = 0.5 * atan2(e.y, e.x);
                float3 baseB = normalize(cross(N, grainT));
                grainT = normalize(cos(phi) * grainT + sin(phi) * baseB);
            }
        }
    }
    // NOTE the sheen accounting: `directSun` is scaled by `visibility` AFTER the call, so the
    // sheen `brdf` pushed into `clothSheen` has to be shadowed by hand to match. Every other
    // call site folds its attenuation into `lightColor`, so this is the only one that does.
    float3 directSunSheen = float3(0.0);
    float3 directSun = brdf(Nsun, V, Ld, float3(albedo), metallic, roughness,
                            frame.directionalLightColor, aniso, grainT,
                            sheenStrength, &directSunSheen, sheenRoughness, le,
                            // DH-1306 — the unclipped lobe sees the sun's disc (its angular radius,
                            // the same number the traced penumbra cones over); 0 on the legacy path.
                            le.ggxRelative ? frame.rtSunShadowAngle : 0.0) * visibility;
    if (isHair) {
        // Stochastic across-width offset (hashed per pixel; TAA's sub-pixel jitter averages it over the
        // strand width). The sun is the one light that gets the full fibre BSDF; fills/points use the
        // facing-normal diffuse like any surface.
        uint hh = gid.x * 1973u + gid.y * 9277u + 0x68E31DA4u; hh = (hh ^ (hh >> 15)) * 2246822519u; hh ^= hh >> 13;
        float hOff = 2.0 * (float(hh & 0xFFFFu) / 65535.0) - 1.0;
        float3 fib = hairFiberBSDF(hairT, V, Ld, float3(albedo), hOff) + hairMultiScatter(hairT, Ld, float3(albedo));
        directSun = frame.directionalLightColor * fib * visibility * 4.5;
        directSunSheen = float3(0.0);
    }
    clothSheen += directSunSheen * visibility;
    if (isSSS) sssDiffuse += brdfDiffuse(N, V, Ld, float3(albedo), metallic,
                                         frame.directionalLightColor, le) * visibility;

    // ── Leaf thin-sheet transmission (issue #58 / #20 item 2) ───────────────
    // Leaves are flagged in normalRoughness.w (0 = foliage; opaque geometry is
    // 1). Opaque leaf cards in the G-buffer read "plastic" because they only
    // ever reflect; real foliage SCATTERS the sun through the thin blade, so a
    // back-lit leaf GLOWS. We add that transmitted term, driven by the actual
    // directional irradiance (`frame.directionalLightColor`) — ChatGPT's "tie
    // it to solar irradiance" — gated by the same cascade-shadow `visibility`
    // so a leaf buried in canopy shade doesn't light up. Zero for every other
    // surface (back == 0 when the sun is on the viewer's side of the leaf, and
    // the whole branch is skipped for non-foliage).
    real3 transmission = real3(0.0);
    // The share of `transmission` that is ENVIRONMENT light (sky through the far face), so the AOV
    // split can file it under `environment` instead of `direct` (the sum is unchanged).
    real3 transmissionEnv = real3(0.0);
    // Signack S5 (DH-1461 / DH-1361) — the PHYSICAL thin-leaf model (IlluminatoramaLeafOptics.h):
    // τ from the leaf's own albedo + thickness (its class tag) + the scene's τ/ρ ratio
    // (`leafTransmission`), Lambert + a mild normalised forward lobe. The sky behind the leaf is
    // added in the IBL block below. Only foliage whose tag carries a thickness (a bake that opted in)
    // and only when the host sets the ratio; grass and every legacy writer (tag 0) keep the #58
    // backlight just below, unchanged.
    real3 leafTau = real3(0.0);
    real3 leafSkyHanded = real3(0.0);   // DH-2049 — the far face's sky, where the trace replaces it
    if (lf(kLFLeafScene) && nrH.a > half(kLeafPhysicalTagMin) && nrH.a < 0.5h && frame.leafTransmittanceRatio > 0.0) {
        leafTau = real3(leafTransmittance(float3(albedo), leafThickness(float(nrH.a)), frame.leafTransmittanceRatio));
        transmission = real3(leafSunTransmission(N, V, Ld, frame.directionalLightColor, visibility, float3(leafTau)));
    } else if (lf(kLFLeafScene) && nrH.a < 0.5h && frame.leafTransmission > 0.0) {   // foliage + scene opt-in (legacy)
        float back    = saturate(dot(-N, Ld));           // sun on the FAR face
        float forward = pow(saturate(dot(V, -Ld)), 3.0); // viewing toward the sun
        // ROUND-6 POLISH #3: BACKLIT-ONLY GATE. The old `through = back·(0.40+0.60·
        // forward)` carried a 0.40 floor that fired whenever the sun touched the far
        // face — including FORWARD-LIT side-view leaves (sun on the camera's side,
        // V·(−Ld)≈0), which then bloomed pale khaki (the side-view bleach). Tie the
        // term to genuine backlight: a smoothstep on dot(V,−Ld) (== viewing toward
        // the sun) rolls the transmission to ~0 for forward-lit leaves while the
        // three-quarter rim (where V·(−Ld) is high) keeps the FULL term. Mirrored in
        // IlluminatoramaRT.metal so the deferred and RT sun paths agree.
        float backlit = smoothstep(0.02, 0.42, dot(V, -Ld));
        float through = back * backlit * (0.30 + 0.70 * forward);
        // ENERGY CLAMP: a leaf re-emits a FRACTION of the light reaching it, never
        // more. `leafTransmission` was an un-clamped (>1) gain, so under a low warm
        // BACKLIGHT the foliage blew past 1.0 and clipped to white while the bark
        // (no transmission) stayed dark — the connected canopy READ as bare sticks.
        // Clamp the transmitted radiance to the incident so backlit leaves glow but
        // never out-shine the sun. (Mirrored in IlluminatoramaRT.metal's sun pass.)
        float3 t = float3(albedo) * frame.directionalLightColor
                 * through * visibility * frame.leafTransmission;
        transmission = real3(min(t, float3(albedo) * frame.directionalLightColor * visibility));
    }

    // ── Plush backlit thin-fabric SSS (Teddy Bear Press) ────────────────────
    // Plush pixels carry ≈0.55 in normalRoughness.w. A stuffed-fabric bear is a
    // thin shell over fibrefill, so a BACKLIT bear glows warmly through the fabric
    // — the same thin-sheet transmission as a leaf but softer/warmer and with less
    // forward bias (the fill diffuses it). Reuses the energy-clamped leaf machinery,
    // driven by `frame.plushTransmission` (0 ⇒ skipped). Mirrors the leaf gate so
    // it never fires forward-lit. Zero for every non-plush surface / scene.
    if (lf(kLFPlushScene) && nrH.a > 0.5h && nrH.a < 0.6h && frame.plushTransmission > 0.0) {
        float back    = saturate(dot(-N, Ld));
        float backlit = smoothstep(0.02, 0.55, dot(V, -Ld));
        float through = back * backlit * (0.55 + 0.45 * pow(saturate(dot(V, -Ld)), 2.0));
        float3 warm   = frame.directionalLightColor * float3(1.06, 0.96, 0.82);  // warmer through fabric
        float3 t      = float3(albedo) * warm * through * visibility * frame.plushTransmission;
        transmission  = real3(min(t, float3(albedo) * frame.directionalLightColor * visibility));
    }

    // ── Lamp-shade fabric translucency (DH-0458) ────────────────────────────
    // Shade pixels carry ≈0.62 in normalRoughness.w (0.60 < w < 0.66). A paper /
    // linen drum shade is a THIN translucent sheet: light landing on its FAR face —
    // the sunset through the glazed wall, or the room behind it — scatters through
    // and lifts the near face, so the shade reads as lit fabric instead of an opaque
    // pale cone (the DH-0458 dusk complaint). Same energy-clamped thin-sheet
    // machinery as the leaf / plush terms, tuned for paper: MORE diffuse than the
    // bear (a shade is smoother-scattering, so less forward spike) and only faintly
    // warm. The internal bulb's own glow is a SEPARATE self-emission (the N5
    // `LampShadeEmissionMap`, gated by nightness) — this term is the EXTERNAL half,
    // which is why it is driven by the sun, not by a point light. Driven by
    // `frame.shadeTransmission` (0 ⇒ skipped); no Visualizer scene ships the tag OR
    // sets the scalar, so it is an exact no-op there. Mirrors the leaf gate so it
    // never fires forward-lit.
    if (lf(kLFShadeScene) && nrH.a > 0.60h && nrH.a < 0.66h && frame.shadeTransmission > 0.0) {
        float back    = saturate(dot(-N, Ld));                     // light on the FAR face
        float backlit = smoothstep(0.02, 0.45, dot(V, -Ld));       // viewing toward the light
        float through = back * backlit * (0.60 + 0.40 * saturate(dot(V, -Ld)));
        float3 warm   = frame.directionalLightColor * float3(1.03, 1.00, 0.95);  // faintly warm through paper
        float3 t      = float3(albedo) * warm * through * visibility * frame.shadeTransmission;
        transmission  = real3(min(t, float3(albedo) * frame.directionalLightColor * visibility));
    }

    real3 pointSum = real3(0.0);
    real3 spotSum  = real3(0.0);

    // Point-light cube-shadow PCF sampler — hardware depth compare, same config as
    // the spot path. Declared once outside the loop.
    // DH-1625 — this pixel's tile of light masks, read once.
    LightTileMask lightTile;
    {
        uint tilesWide = (uint(w) + kLightTileSize - 1u) / kLightTileSize;
        uint tb = ((gid.y / kLightTileSize) * tilesWide + gid.x / kLightTileSize) * kLightTileWords;
        for (uint k = 0u; k < kLightTileWords; ++k) lightTile.w[k] = tileMasks[tb + k];
    }
    constexpr sampler pointShadowSampler(filter::linear,
                                         compare_func::less_equal,
                                         address::clamp_to_edge);

    // Point lights — inverse-square with smooth radius cutoff. (Includes the
    // synthesised emissive-as-light points from the extractor, Phase 4.27.)
    const bool sphereOn = (frameFlags & kFrameFlagSphereLights) != 0u;
    for (uint i = lightTileNext(lightTile, 0u, frame.pointLightCount);   // DH-1625 — only this tile's lights
         lf(kLFPoint) && !kLightingSplitBase && i < frame.pointLightCount; i = lightTileNext(lightTile, i + 1u, frame.pointLightCount)) {
        PointLight pl = pointLights[i];
        // Light-layer mask: skip lights that don't share a bit with this fragment's
        // layer. Default 0xFFFFFFFF on both sides ⇒ always passes (no change).
        // A SHADOWED light (castsShadow) ignores the mask entirely: the depth cube
        // is the real, geometry-correct occluder (blocks walls AND passes doorways),
        // so applying the coarse position-based room mask on top would double-darken
        // and re-introduce the doorway over-block the shadow exists to fix.
        if (pl.castsShadow == 0u && (pl.layerMask & fragLayer) == 0u) continue;
        // Daydream DH-1616 — a room-only light (an unshadowed bounce fill) never reaches a fragment that
        // belongs to no room: no mask can exclude an all-bits fragment, so without this the fill on an
        // upper storey's floor lit the yard under the overhang through the slab.
        if (pl.roomOnly != 0u && fragLayer == 0xFFFFFFFFu) continue;
        // Daydream DH-1320 — `giVisible == 2`: a stand-in for light arriving at a SECONDARY hit
        // only (a lamp's first bounce, lighting the surfaces a traced GI bounce lands on); the
        // traced bounce itself delivers that light to the primary, so this pass must not.
        if (pl.giVisible == kGIVisibleSecondaryOnly) continue;
        float3 toLight = pl.position - worldPos;
        float  dist    = length(toLight);
        if (dist > pl.radius) continue;
        float3 L = toLight / max(dist, 1e-4);
        // Source-size softening: `1/(d² + r²)` caps the near field at `1/r²` instead of
        // blowing up as d→0, so a finite-size source reads as a soft halo rather than a hot
        // blob. r == 0 ⇒ exactly `1/d²` (the old path, byte-identical for scenes that never set it).
        float atten = 1.0 / max(dist * dist + pl.softRadius * pl.softRadius, 1e-4);
        float window = saturate(1.0 - pow(dist / pl.radius, 4.0));
        atten *= window * window;

        // Cubemap shadow visibility. Only when this light opted in AND was assigned
        // a cube page this frame. Pick the cube face from the dominant axis of the
        // light→fragment direction (−L, pointing away from the bulb), project the
        // fragment through that face's VP, and PCF-compare — identical machinery to
        // the spot path, just with a face select in front.
        real visibility = 1.0;
        // A surface facing away from the light gets exactly 0 from `brdf` / `brdfDiffuse` (their `NdotL <= 0`
        // return), so its nine shadow taps decide nothing and are not taken.
        if (pl.castsShadow != 0u && pl.shadowCubeIndex >= 0 && dot(N, L) > 0.0) {
            float3 d = -L;                     // bulb → fragment
            float3 ad = abs(d);
            uint face;
            if (ad.x >= ad.y && ad.x >= ad.z)      face = (d.x > 0.0) ? 0u : 1u;  // ±X
            else if (ad.y >= ad.z)                 face = (d.y > 0.0) ? 2u : 3u;  // ±Y
            else                                   face = (d.z > 0.0) ? 4u : 5u;  // ±Z
            uint slice = uint(pl.shadowCubeIndex) * 6u + face;
            float4x4 faceVP = pointShadowFaces[slice];
            float4 lsPos = faceVP * float4(worldPos, 1.0);
            if (lsPos.w > 0.0) {
                float2 lsNDC = lsPos.xy / lsPos.w;
                float  lsZ   = lsPos.z  / lsPos.w;
                float2 shadowUV = float2(lsNDC.x * 0.5 + 0.5,
                                         -lsNDC.y * 0.5 + 0.5);
                bool inFrustum = lsZ > 0.0 && lsZ < 1.0
                              && shadowUV.x >= 0.0 && shadowUV.x <= 1.0
                              && shadowUV.y >= 0.0 && shadowUV.y <= 1.0;
                if (inFrustum) {
                    float ref = lsZ - frame.pointShadowBias;
                    float texel = 1.0 / 512.0;
                    float sum = 0.0;
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int ox = -1; ox <= 1; ++ox) {
                            sum += pointShadowAtlas.sample_compare(
                                pointShadowSampler,
                                shadowUV + float2(float(ox), float(oy)) * texel,
                                slice,
                                ref);
                        }
                    }
                    visibility = sum * (1.0 / 9.0);
                }
            }
        }
        if (visibility <= 0.0) continue;
        pointSum += real3(brdf(N, V, L, float3(albedo), metallic, roughness, pl.color * atten * visibility,
                         0.0, float3(0.0), sheenStrength, &clothSheen, sheenRoughness, le,
                         max(pl.openingRadius, max(pl.bulbRadius, pl.softRadius)) / max(dist, 1e-3),   // DH-1309 — the coat sees the source's luminous size
                         sphereOn ? pl.bulbRadius : 0.0, max(dist, pl.bulbRadius * 1.001),            // sphere light: flag off ⇒ 0 ⇒ the point path
                         pl.specularScale));
        if (isSSS) sssDiffuse += brdfDiffuse(N, V, L, float3(albedo), metallic,
                                             pl.color * atten * visibility, le);
    }

    // Spot lights — same distance attenuation as point lights, multiplied
    // by a cone-attenuation term that smoothsteps between the outer and
    // inner cone cosines. Phase 4.10 adds an optional per-spot shadow
    // map: when `shadowSliceIndex >= 0`, the fragment's world position
    // is projected into the spot's light space and PCF-compared against
    // the stored depth. `visibility` modulates the contribution.
    constexpr sampler spotShadowSampler(filter::linear,
                                        compare_func::less_equal,
                                        address::clamp_to_edge);
    const uint spotBit0 = frame.pointLightCount, spotBitEnd = spotBit0 + frame.spotLightCount;
    for (uint sn = lightTileNext(lightTile, spotBit0, spotBitEnd);   // DH-1625 — only this tile's lights
         lf(kLFSpot) && !kLightingSplitBase && sn < spotBitEnd; sn = lightTileNext(lightTile, sn + 1u, spotBitEnd)) {
        const uint i = sn - spotBit0;
        const device SpotLight& sl = spotLights[i];   // DH-1977: read in place, not copied (the kernel ran 1 ms faster: measured, cause not established)
        // Light-layer mask (same rule as point lights). Default all-bits ⇒ passes.
        if ((sl.layerMask & fragLayer) == 0u) continue;
        float3 L;
        float  dist;
        float  atten;
        if (sl.openingRadius > 0.0 && sl.giVisible != 0u && (frameFlags & kFrameFlagSpotOpeningDisc) != 0u) {
            // Daydream DH-1406 — from the real opening disc (the path lane's law, deterministically). Only for a
            // light the path lane SEES (`giVisible`): a light it never samples has no disc to agree with, and a
            // night window's outward glow sits in its own pane's plane, where the disc lit the muntins beside it.
            atten = illumiSpotDiscLaw(sl, worldPos, N, spotProfiles, L, dist, lf(kLFLampRings), lf(kLFLampRim));
            if (atten <= 0.0) continue;
        } else {
        float3 toLight = sl.position - worldPos;
        dist = length(toLight);
        if (dist > sl.radius) continue;
        L = toLight / max(dist, 1e-4);
        float coneCos   = dot(normalize(sl.direction), -L);
        float coneAtten = smoothstep(sl.outerCone, sl.innerCone, coneCos);
        if (coneAtten <= 0.0) continue;
        // DH-0540 — the luminaire's measured distribution within the cone (1 for the analytic cone).
        coneAtten *= illumiSpotProfile(spotProfiles, sl.profileIndex, coneCos);
        // Source-size softening (see the point-light path): `1/(d² + r²)` flattens the
        // near field into a soft halo. r == 0 ⇒ exactly `1/d²`, byte-identical.
        atten = 1.0 / max(dist * dist + sl.softRadius * sl.softRadius, 1e-4);
        float window = saturate(1.0 - pow(dist / sl.radius, 4.0));
        atten *= window * window * coneAtten;
        }

        // Shadow visibility. Skip cheaply when the host hasn't provided a
        // shadow slice for this spot — covers `spotShadowsEnabled = false`
        // (slice forced to -1 by `updateSpotShadows`) and any spot beyond
        // the atlas capacity.
        real visibility = 1.0;
        if (sl.shadowSliceIndex >= 0 && dot(N, L) > 0.0) {   // facing away ⇒ `brdf` returns exactly 0: no taps (see the point loop)
            float4 lsPos = sl.shadowMatrix * float4(worldPos, 1.0);
            float2 lsNDC = lsPos.xy / lsPos.w;
            float  lsZ   = lsPos.z  / lsPos.w;
            // Flip Y to match texture UV convention.
            float2 shadowUV = float2(lsNDC.x * 0.5 + 0.5,
                                      -lsNDC.y * 0.5 + 0.5);
            // Out-of-frustum fragments stay fully lit — the cone attenuation
            // already drops their contribution to ~zero outside the
            // outer cone, so the shadow compare doesn't need to reject
            // them here.
            bool inFrustum = lsZ > 0.0 && lsZ < 1.0
                          && shadowUV.x >= 0.0 && shadowUV.x <= 1.0
                          && shadowUV.y >= 0.0 && shadowUV.y <= 1.0;
            if (inFrustum) {
                float ref = lsZ - frame.spotShadowBias;
                // 3×3 PCF using hardware bilinear compare. Each
                // `sample_compare` returns the linear-filtered fraction
                // of taps that pass; summing 9 gives a smooth penumbra.
                // Texel size read from the ATLAS, not assumed. The two used to be independent
                // constants; a resolution change on the Swift side would have left this PCF
                // sampling a stale footprint (3 texels of a 512 map at 2048 = a 4x-too-wide
                // blur), which is silent — the shadow just gets softer.
                float w = 1.0 / float(spotShadowAtlas.get_width());
                visibility = illumiAtlasPCF3(spotShadowAtlas, spotShadowSampler, shadowUV, uint(sl.shadowSliceIndex), ref, w);
            }
        }
        if (visibility <= 0.0) continue;
        // Daydream DH-1699 — a re-emitted first bounce lights the diffuse lobe only (`kGIVisibleDiffuseOnly`).
        if (sl.giVisible == kGIVisibleDiffuseOnly) {
            spotSum += real3(brdfDiffuse(N, V, L, float3(albedo), metallic, sl.color * atten * visibility, le));
            if (isSSS) sssDiffuse += brdfDiffuse(N, V, L, float3(albedo), metallic, sl.color * atten * visibility, le);
            continue;
        }
        spotSum += real3(brdf(N, V, L, float3(albedo), metallic, roughness,
                        sl.color * atten * visibility,
                        0.0, float3(0.0), sheenStrength, &clothSheen, sheenRoughness, le,
                        max(sl.openingRadius, max(sl.bulbRadius, sl.softRadius)) / max(dist, 1e-3)));   // DH-1309
        if (isSSS) sssDiffuse += brdfDiffuse(N, V, L, float3(albedo), metallic,
                                             sl.color * atten * visibility, le);
    }

    // Rectangular area lights (#60 task 5) — closed-form polygon diffuse + MRP
    // specular, replacing the old five-spot stand-in.
    real3 areaSum = real3(0.0);
    // DH-0989 — the window-APERTURE share of `areaSum` (`AreaLight.isAperture`), which the
    // path-traced lane takes over; emitters (strips, skylight lenses) stay in the composite.
    real3 apertureSum = real3(0.0);
    bool areaLTC = frame.areaLTCEnabled != 0u;
    // Daydream DH-0952 — a window APERTURE whose share the traced pass takes over this frame
    // (`kFrameFlagPathOwnsIndirect` / `kFrameFlagGIOwnsApertures`) is added to `color` AND to
    // `diffSkyInComposite`, and the traced pass subtracts the latter wherever its GI runs — every
    // surface pixel, the same uniforms decide both. Its LTC evaluation and its visibility rays (one
    // per lit portal per pixel) therefore cancel — up to the half-float rounding of that subtraction —
    // so with `kFrameFlagSkipHandedApertures` they are not computed: measured on 4000 Sunset's settled
    // refine (17 portals) this kernel went 141 → 48 ms, held frame unchanged. Clear ⇒ the loop as before.
    bool skipHandedApertures = (frameFlags & kFrameFlagSkipHandedApertures) != 0u
        && (frameFlags & (kFrameFlagPathOwnsIndirect | kFrameFlagGIOwnsApertures)) != 0u;
    // Daydream DH-1842 — an interior fragment the one-frame grid answers for (the test `interiorFrag` makes below).
    bool gridOwnsApertures = lf(kLFLiveGI) && liveGI.dimsEnabled.w != 0u && liveGI.params.z > 0.5
        && lf(kLFInterior) && frame.interiorMask != 0u && fragLayer != 0xFFFFFFFFu && (fragLayer & frame.interiorMask) != 0u;
    const uint areaBit0 = frame.pointLightCount + frame.spotLightCount, areaBitEnd = areaBit0 + frame.areaLightCount;
    for (uint an = lightTileNext(lightTile, areaBit0, areaBitEnd);   // DH-1625 — only this tile's lights
         lf(kLFArea) && !kLightingSplitBase && an < areaBitEnd; an = lightTileNext(lightTile, an + 1u, areaBitEnd)) {
        const uint i = an - areaBit0;
        const device AreaLight& al = areaLights[i];
        if (skipHandedApertures && al.isAperture > 0.5) continue;
        // Daydream DH-1842 — the one-frame live GI grid traces the openings itself (to the sky and the yard
        // they actually show): where it answers, a window aperture is not added here as well.
        if (gridOwnsApertures && al.isAperture > 0.5) continue;
        // Light-layer mask — same rule as point/spot. For an UNSHADOWED area light (a
        // diffuse cove/softbox, shadowSliceIndex < 0) the mask is its only containment
        // (a window portal without it lights the yard through the back of its own wall).
        if ((al.layerMask & fragLayer) == 0u) continue;
        // DH-1836 — a room-only rect: the mask cannot keep it off all-bits geometry (the yard).
        if (al.roomOnly > 0.5 && fragLayer == 0xFFFFFFFFu) continue;
        // DH-0601 — portal VISIBILITY term. A window portal by day is the room's dominant
        // source; without occlusion nothing indoors casts a shadow. When the host assigned
        // this light a slice of the SHARED spot-shadow atlas, project the fragment into the
        // portal's light space and PCF-compare — identical machinery to the spot path — and
        // modulate the whole LTC/MRP contribution by the result. shadowSliceIndex < 0 (every
        // cove strip, every Visibility softbox) skips this entirely and is byte-identical.
        real visibility = 1.0;
        // S4.3 — in the RT-sun variant with portal rays requested, the traced answer
        // REPLACES the PCF map for every light that asked for a shadow (function-constant
        // gated, so the non-RT variant is untouched; ray count 0 keeps the map path).
        //
        // COST (S4.5): the rays are the still's single most expensive term — nine portals ×
        // three rays was 27 any-hit traversals per pixel per frame (measured: 8.8 s a frame at
        // 24 MP). Two cuts, neither visible: (1) evaluate the UNSHADOWED contribution first
        // and skip the rays where it is below `rtAreaShadowSkipLuma` — a portal behind the
        // fragment or far down the hall lights it by a rounding error, and a rounding error
        // needs no visibility; (2) the host now asks for one ray per portal per frame, since
        // the still's accumulator supplies the other 30–90.
        if (kLightingRTSunShadow && kLightingShadowEnabled
            && frame.rtAreaShadowRayCount > 0u && al.shadowSliceIndex >= 0) {
            float3 unshadowed = evalAreaLight(al, worldPos, N, V, float3(albedo), metallic, roughness,
                                              ltcMat, ltcMag, areaLTC, le);
            float lum = dot(unshadowed, float3(0.2126, 0.7152, 0.0722));
            if (lum <= kRTAreaShadowSkipLuma) {
                areaSum += real3(unshadowed);
                if (al.isAperture > 0.5) apertureSum += real3(unshadowed);
                continue;
            }
            visibility = rtAreaVisibility(rtSunAccel, frame, al, rtPos, N, gid, i);
            areaSum += real3(visibility * unshadowed);
            if (al.isAperture > 0.5) apertureSum += real3(visibility * unshadowed);
            continue;
        } else if (al.shadowSliceIndex >= 0) {
            float4 lsPos = al.shadowMatrix * float4(worldPos, 1.0);
            if (lsPos.w > 0.0) {
                float2 lsNDC = lsPos.xy / lsPos.w;
                float  lsZ   = lsPos.z  / lsPos.w;
                float2 shadowUV = float2(lsNDC.x * 0.5 + 0.5, -lsNDC.y * 0.5 + 0.5);
                // Out-of-frustum fragments stay fully lit: a single perspective from the
                // portal centre cannot cover the light's whole emitting hemisphere, and the
                // LTC form factor already tapers the grazing edges the map misses.
                bool inFrustum = lsZ > 0.0 && lsZ < 1.0
                              && shadowUV.x >= 0.0 && shadowUV.x <= 1.0
                              && shadowUV.y >= 0.0 && shadowUV.y <= 1.0;
                if (inFrustum) {
                    float ref = lsZ - frame.spotShadowBias;   // shared atlas ⇒ shared bias
                    float wtx = 1.0 / float(spotShadowAtlas.get_width());   // see the spot PCF above
                    visibility = illumiAtlasPCF3(spotShadowAtlas, spotShadowSampler, shadowUV, uint(al.shadowSliceIndex), ref, wtx);
                }
            }
        }
        if (visibility <= 0.0) continue;
        float3 areaTerm = visibility * evalAreaLight(al, worldPos, N, V, float3(albedo), metallic, roughness,
                                              ltcMat, ltcMag, areaLTC, le);
        areaSum += real3(areaTerm);
        if (al.isAperture > 0.5) apertureSum += real3(areaTerm);
    }

    // Secondary directional lights (#60 task 5) — fill / back lights that a
    // SCN 3-point rig ships alongside the key. Formerly collapsed into a flat
    // hemispheric ambient term (the 4.20 fold), which threw away their direction
    // (no NdotL shading gradient) and their specular entirely. Now each shades
    // with the SAME `brdf` the sun uses — real diffuse + GGX specular — just
    // without a shadow map (SCN fill/back lights are `castsShadow = false`; the
    // primary keeps the cascade rig). `dir` is pre-normalized toward the light.
    // DH-1985 — split lighting: the locals pass ends here with the loops' sum (bound as its `outHDR`); the base
    // pass, whose loops above are compiled out, takes that sum in their place. The host splits only frames in
    // which nothing else reads the loops (no SSS, AOV, debug term or aperture hand-off).
    if (kLightingSplitLocals) {
        outHDR.write(half4(half3(float3(pointSum) + float3(spotSum) + float3(areaSum)), 1.0h), gid);
        return;
    }
    if (kLightingSplitBase) spotSum = real3(localLightsIn.read(gid).rgb);
    real3 dirFillSum = real3(0.0);
    for (uint i = 0; lf(kLFDirs) && i < frame.directionalLightCount; ++i) {
        DirectionalLight dl = extraDirectionals[i];
        dirFillSum += real3(brdf(N, V, dl.dir, float3(albedo), metallic, roughness, dl.color,
                           0.0, float3(0.0), sheenStrength, &clothSheen, sheenRoughness, le));
        if (isSSS) sssDiffuse += brdfDiffuse(N, V, dl.dir, float3(albedo), metallic, dl.color, le);
    }

    // SSAO (half-res, gid/2). Only the indirect term is modulated — direct
    // lights have their own shadowing pathway.
    uint aoW = aoTex.get_width();
    uint aoH = aoTex.get_height();
    uint2 aoCoord = min(gid / 2, uint2(aoW - 1, aoH - 1));
    real ao = float(aoTex.read(aoCoord).r);
    // Multi-bounce AO (Jimenez 2016 / Filament GTAO fit) — OPT-IN via frame.filmMedium.z (0 => this
    // block is skipped and ao is untouched, byte-identical). Evaluated on the albedo's luminance
    // (ao is a scalar through the rest of this kernel): bright surfaces get back the light the
    // occluder bounces onto them, dark ones keep their full AO.
    if (lf(kLFMultiBounce) && frame.filmMedium.z > 0.5) {
        float mbA = dot(float3(albedo), float3(0.2126, 0.7152, 0.0722));
        float a = 2.0404 * mbA - 0.3324;
        float b = -4.7951 * mbA + 0.6417;
        float c = 2.7552 * mbA + 0.6903;
        ao = max(ao, real(((ao * a + b) * ao + c) * ao));
    }

    // ── Interior day-light separation (FrameUniforms.interiorMask) ──────────
    // Both factors stay exactly 1.0 unless the host opted in AND this fragment
    // carries a stamped interior room bit, so the multiplies below are exact
    // no-ops (×1.0) for every scene that never sets `interiorMask`.
    real interiorIBLK = 1.0;
    real interiorAmbK = 1.0;
    bool interiorFrag = false;
    real4 giTowardN = real4(0.0);   // DH-1977: the grid toward N, when the specular lobe already walked it
    bool   haveGiTowardN = false;
    real  giOpenW = 0.0;             // DH-2000: how much of this outdoor pixel's sky the grid's open-air points answer for
    real3 giMetR = real3(0.0);      // DH-2009: …and the light off the house where the house stands in the reflection
    real3 giOpenR = real3(1.0);     // …and the share of the open sky they leave a reflection
    real4 giCoat = real4(0.0);      // DH-1994: the room a coat reflects (the grid toward R), a = its share of the lookup
    // Interior irradiance-band blend weight (FrameUniforms.interiorIrrUp.w). 0 for
    // every exterior fragment and every scene that never sets the bands — the diffuse
    // path below is then the exact cube sample it always was.
    real interiorBandW = 0.0;
    // ── S3.5 Stage E — the interior fill's level is per-ROOM ────────────────
    // Resolved once, here, because BOTH interior fill terms answer to it: the
    // irradiance bands below AND the warm ambient supplement. Scaling only the
    // bands leaves a room that admits no daylight at all lit by the supplement —
    // measured on a sealed room, the supplement WAS its entire light budget
    // (132.4 of 132.4 luma), so a zero-gain room stayed as bright as its
    // neighbours. Exactly 1.0 for an unstamped fragment and for every scene that
    // never fills the table, so this is a no-op multiply by default.
    real roomBandGain = 1.0;
    if (lf(kLFInterior) && frame.interiorMask != 0u && fragLayer != 0xFFFFFFFFu &&
        (fragLayer & frame.interiorMask) != 0u) {
        roomBandGain = interiorRoomBandGain(fragLayer, &frame.interiorRoomGain[0],
                                            frame.interiorRoomGainMeta.x);
        interiorIBLK = mix(frame.interiorIBLSide, frame.interiorIBLUp, saturate(N.y));
        // The supplement is a stand-in for the light bouncing round THIS room; a room
        // with nothing coming in has nothing to bounce. Weighted by the band blend so
        // night — where the bands are off and the supplement lerps back to 1.0 — stays
        // byte-identical, the same contract every other Stage C/D/E term keeps.
        interiorAmbK = frame.interiorAmbient
                     * mix(1.0, float(roomBandGain), saturate(frame.interiorIrrUp.w));
        interiorBandW = saturate(frame.interiorIrrUp.w);
        interiorFrag = true;
    }

    // ── DH-0140 slice 3 — thin-sheet TRANSLUCENCY for ordinary geometry (photo lane only) ──
    // A milky polycarbonate canopy or a woven shade is a thin diffusing sheet: a fraction of the
    // light that reaches its FAR face comes through and lights the near face — which is why a
    // real canopy GLOWS with sky under daylight instead of reading as a grey lid. The live G-buffer
    // has no channel for that fraction, so the live canvas renders the sheet opaque; the still
    // carries it in `material.r` (kExtendedGBuffer). Incident on the far face: the sun when it is
    // behind the sheet, through the same cascade visibility (a panel's underside sits in its own
    // top face's shadow, so this is mostly the SKY's job), plus the sky's hemispherical irradiance
    // from the back side — the same convolved cube the diffuse IBL reads, sampled with −N. Indoors, the
    // light of the room's own windows instead (`windowSkyOnFace`). Energy: never more than arrives (albedo ≤ 1, t ≤ 1). Only the
    // ordinary-opaque class (the leaf, plush and shade classes have their own thin-sheet terms).
    // DH-1302 — the same term from the material-layer record on EVERY lane (live and still), tinted by
    // the material's own transmission colour (the albedo when none): `max` with the photo lane's
    // `thinTransmission`, so a host that sets both loses nothing.
    if (((lf(kLFExtGBuffer) && frame.extendedGBuffer != 0.0) || (transOn && ml.trans)) && nrH.a >= 1.0h) {
        float tt = frame.extendedGBuffer != 0.0 ? saturate(float(gMaterial.read(gid).r)) : 0.0;
        float3 ttTint = float3(albedo);
        if (transOn && ml.trans) {
            tt = max(tt, ml.transWeight);
            if (ml.transColorSet) ttTint = ml.transColor;
        }
        if (tt > 0.001) {
            float back = saturate(dot(-N, Ld));
            // DH-1539 — the sun on the FAR face is the far face's own visibility, not this face's. A sheet that casts a
            // sun shadow (a closed linen curtain must, or the sun pours through it onto the floor) puts its near face in
            // its own far face's shadow, and `visibility` would black out exactly the backlit glow this term exists for.
            // So look the sun up just past the sheet, on the light's side: the sheet still glows and still shadows the
            // room behind it. Only where the sun is behind the sheet (back > 0); one extra lookup there.
            float backVis = visibility;
            if (back > 0.0) {
                float3 through = N * kThinSheetThroughMetres;
                if (kLightingRTSunShadow && kLightingShadowEnabled) {
                    backVis = rtSunSoftVisibility(rtSunAccel, frame, rtPos - through, -N, Ld, gid);
                } else {
                    // Daydream DH-2113 — pushed toward the SUN, not off the face: a push along the light clears the sheet by as
                    // much and leaves every other shadow's edge where it falls. Off the face a steep sun moved it up to 25 cm
                    // sideways, past the window head's shadow, and the cloth glowed right up to its rod.
                    backVis = sunVisibility(shadowMap, shadowSampler, frame, worldPos + Ld * kThinSheetThroughMetres, Ld, back,
                                            gDepth, SunDisc{ 0.0, 0.0, gid, uint2(w, h), 0u, nullptr }, sunSharp);
                }
                backVis *= illumiCloudSunTransmittance(cloudShadow, worldPos, Ld);
                if (kLightingRTSunShadow && (frameFlags & kFrameFlagSunThroughPanes) != 0u && backVis > 0.0)   // DH-2110 — a curtain's sun came through the glass (an export's: live, DH-2113's cloth was matched without, and the code slows every pixel)
                    backVis *= illumiSunThroughPanes(areaLights, frame.areaLightCount, worldPos - N * 2e-3, Ld);
            }
            float3 incident = frame.directionalLightColor * back * backVis;
            float3 skyBack = float3(0.0);
            if (interiorFrag) {   // DH-2099 — indoors the far face sees its room's windows, not the whole sky
                if (kLightingIBLEnabled) skyBack = windowSkyOnFace(areaLights, frame.areaLightCount, fragLayer, worldPos, -N, irradianceCube)
                                                * (frame.iblIntensity * (nrH.a > 3.5h ? saturate(5.0 - float(nrH.a)) : 1.0));   // DH-2113 — less what its other folds hide
            } else if (kLightingIBLEnabled) {
                constexpr sampler ttSampler(filter::linear, mip_filter::linear);
                skyBack = float3(irradianceCube.sample(ttSampler, -N).rgb) * frame.iblIntensity * interiorIBLK;
            }
            transmission += real3(ttTint * (incident + skyBack) * tt);
            transmissionEnv += real3(ttTint * skyBack * tt);
            // DH-2110 — the export's paths gather this light themselves: it joins the hand-off, as a leaf's does.
            if (transOn && thinSheetFarTraced(float(nrH.a), ml.trans, ml.transWeight, ml.transColorSet, float3(gEmission.read(gid).rgb),
                                              (frameFlags & kFrameFlagThinFarFaceTraced) != 0u)) leafSkyHanded = real3(ttTint * skyBack * tt);
        }
    }
    // The DIFFUSE lobe's interior factor. As the host's irradiance bands take over
    // (w → 1) it folds to exactly 1.0: the bands already carry the up/side/down
    // weighting the `interiorIBLUp/Side` scalars faked, and scaling them again would
    // double-apply it. The SPECULAR lobe keeps `interiorIBLK` — it still samples the
    // outdoor prefiltered cube (RT reflections own the structured part of that story).
    real interiorIBLKd = mix(interiorIBLK, real(1.0), interiorBandW);
    // Whole-frame lighting leaves the dropped fill out; the other lanes take it back off below, as they always did.
    const real fillK = kLightingWhole && (frameFlags & kFrameFlagNoInteriorFill) != 0u && interiorFrag ? 0.0 : 1.0;

    // ── Indirect (IBL for diffuse) ──────────────────
    real3 indirect;
    // Debug accumulators (frame.debugTerm split-render) — populated below.
    real3 dbgDiffuseIBL = real3(0.0);
    real3 dbgSpecularIBL = real3(0.0);
    // DH-0896 — the specular-IBL share of the FINAL composite (see `specIBLOut`). Starts as
    // the debug term and follows `color` through clearcoat attenuation + aerial perspective,
    // which the isolated debug view deliberately does not.
    real3 specIBLInComposite = real3(0.0);
    // …and the DIFFUSE sky share (see `diffSkyOut`): the outdoor-cube part of the diffuse
    // IBL only — an interior band is the room's own light, which no traced ray re-supplies.
    real3 diffSkyInComposite = real3(0.0);
    real3 dbgAmbient = real3(0.0);
    // DH-1304 — AOV bookkeeping (capture variants only; dead otherwise): the outdoor-cube diffuse
    // share as written before the hand-off flags rewrite `diffSkyInComposite`, and the ENVIRONMENT
    // halves of the two coat lobes, whose sun halves are `direct`.
    float3 aovEnvDiffuse = float3(0.0), aovCoatEnv = float3(0.0);
    float  baseAttenForAOV = 1.0;                                   // the clearcoat's base attenuation, if any
    float  aovAirT = 1.0; float3 aovAirlight = float3(0.0);         // aerial perspective's transmittance + airlight
    // DH-1567 — the diffuse base's weight, for the live GI below (the IBL branch refines it).
    real3 giKD = real3(1.0 - metallic);
    if (kLightingIBLEnabled) {  // function_constant(0)
        constexpr sampler cubeSampler(filter::linear, mip_filter::linear);

        float3 F0 = layeredBaseF0(le, float3(albedo), metallic);   // DH-1300
        float NdotV = envNdotV;
        float3 F  = fresnelSchlickRoughness(NdotV, F0, roughness);
        real3 kD = real3((1.0 - F) * (1.0 - metallic));
        // DH-1014 — the diffuse base gets what the specular layer (multiple scattering
        // included) did not reflect: `(1 − m)(1 − envSpec)`, Fdez-Agüera 2019 §5. The legacy
        // roughness-Schlick `kD` has no relation to the lobe's actual albedo, so a white
        // dielectric could return more than it received.
        if (layeredMS) kD = real3(le.diffuseEnv);
        // …and the sheen layer over the base reflects its own albedo first (albedo scaling,
        // Estevez & Kulla 2017 §4) — 1.0 exactly for every non-cloth pixel.
        if (layeredSheen) kD *= real3(le.baseUnderSheen);
        // DH-1301 — the rough diffuse lobe's directional albedo (1.0 exactly at diffuse roughness 0).
        // On `kD`, so the traced lanes' hand-off (`diffSkyInComposite`) carries it too.
        kD *= real3(le.eonAlbedoRatio);
        // DH-1309 — under the coat: what the coat's environment lobe did not reflect (× tint, and the
        // diffuse darkening). On `kD`, so the traced lanes' hand-off carries it too. 1 off the coat.
        if (le.coatOn) kD *= real3(float3(le.underCoatEnv) * float3(le.coatDarken));

        // Diffuse: the sky-probe irradiance cube.
        float3 irradianceSrc = lf(kLFSkyDiffuse) ? float3(irradianceCube.sample(cubeSampler, N).rgb) : float3(0.0);
        // Phase 4.15 — IBL diffuse saturation boost. Procedural-gradient
        // backdrops that the extractor reuses as the IBL probe integrate
        // down to a near-grey irradiance, and `irradiance * albedo` then
        // multiplies grey × albedo → a muted tint on every indirect-lit
        // surface. We push the IBL diffuse term's chroma outward from
        // its own luminance before composing with albedo, which keeps
        // hue but lifts saturation back toward what the SCN baseline
        // shows. 1.0 disables the boost (no-op); >1.0 boosts.
        //
        // Mathematically: this saturates THE LIGHTING (the irradiance
        // probe), not the surface. The surface's albedo still drives
        // the hue; we're just refusing to let the integration's grey
        // average wash it out.
        // Phase 4.29 — ADAPTIVE saturation. The Phase 4.15 boost amplifies
        // whatever chroma the irradiance probe carries; that rescues grey /
        // pastel procedural-gradient IBL (Forest, FloatingFlowers+), but on
        // an already-warm IBL (Pizza's red oven environment) it pushes the
        // red even further, flooding the frame. Roll the boost off toward
        // 1.0 (no-op) as the source irradiance's own saturation rises, so
        // low-chroma probes get the full lift while saturated probes are
        // left alone.
        float irrLum = dot(irradianceSrc, float3(0.2126, 0.7152, 0.0722));
        float irrMax = max(irradianceSrc.r, max(irradianceSrc.g, irradianceSrc.b));
        float srcSat = (irrMax > 1e-4) ? saturate((irrMax - irrLum) / irrMax) : 0.0;
        float satBoost = mix(frame.iblDiffuseSaturation, 1.0,
                             smoothstep(0.18, 0.5, srcSat));
        // Phase 4.32 — hue-balance DESATURATION for saturated probes. The 4.15 /
        // 4.29 boost only ever lifts chroma (≥1.0); a colored-environment scene
        // (Pizza's red broiler used as IBL) needs the opposite: pull the
        // monochromatic-red irradiance toward its luminance so a cream surface
        // isn't washed pure red. Ramps in only as the probe's own saturation
        // rises, so neutral / pastel IBL (Forest, FloatingFlowers+) is untouched.
        float desat = frame.iblDiffuseDesaturation * smoothstep(0.35, 0.75, srcSat);
        float effBoost = satBoost * (1.0 - desat);
        float3 irradianceSat = max(mix(float3(irrLum), irradianceSrc, effBoost), 0.0);
        // ── Interior irradiance bands (see FrameUniforms.interiorIrr*) ───────
        // Replace the OUTDOOR cube's irradiance with the room's own three-band
        // environment on interior fragments: a ceiling's hemisphere sees the
        // floor's bounce, not the lawn on the far side of it. Host-authored
        // values — the grey-probe saturation rescue above exists for baked
        // probes and must not distort them, so the blend happens after it.
        // The daylight-aperture gradation factor (Stage D below) — computed once here
        // because BOTH band consumers grade by it: the diffuse band on N and the
        // specular band on R. Position-dependent only, so one value serves both.
        // Stage D gives the gradient WITHIN a room; Stage E's `roomBandGain` (resolved
        // above, beside the ambient supplement that shares it) gives the step BETWEEN
        // rooms — the one no dial could produce while the bands were a frame uniform.
        real apBandFactor = 1.0;
        float3 irradianceCubeSat = irradianceSat;   // before the band takes its share
        // Daydream DH-1699 — the fragment's ROOM's own bands (`interiorRoomBands`), averaged over its
        // bits like the gain: diffuse irradiance up/side/down (w = the grade's share) and the specular
        // radiance. A room with none (all zero), or the table off, keeps the frame's bands × its gain.
        bool roomOwn = false;
        real4 roomDiff = real4(0.0);   // already weighed for N…
        real3 roomSpec = real3(0.0);   // …and for the reflection: both are linear in the bands
        const float3 Rb = reflect(-V, N);
        if (interiorBandW > 0.0 && interiorRoomBands[kInteriorRoomBandsEnable].x > 0.5 &&
            fragLayer != 0u && fragLayer != 0xFFFFFFFFu && (fragLayer & frame.interiorMask) != 0u) {
            float n = 0.0;
            uint m = fragLayer;
            while (m != 0u) {
                uint b = uint(ctz(m));
                m &= (m - 1u);
                if (b >= 32u) break;
                const device float4 *e = interiorRoomBands + b * kInteriorRoomBandsPerRoom;
                if (e[0].x + e[0].y + e[0].z + e[1].x + e[1].y + e[1].z + e[2].x + e[2].y + e[2].z <= 0.0) continue;
                roomDiff += real4(mix(e[1], N.y >= 0.0 ? e[0] : e[2], abs(N.y)));
                roomSpec += real3(mix(e[4].xyz, Rb.y >= 0.0 ? e[3].xyz : e[5].xyz, abs(Rb.y)));
                n += 1.0;
            }
            if (n > 0.0) {
                roomOwn = true;
                roomDiff /= real(n); roomSpec /= real(n);
            }
        }
        if (interiorBandW > 0.0) {
            float3 band = roomOwn
                ? float3(roomDiff.xyz)
                : mix(frame.interiorIrrSide.xyz,
                      N.y >= 0.0 ? frame.interiorIrrUp.xyz
                                 : frame.interiorIrrDown.xyz,
                      abs(N.y));
            // DH-1699 — how much of this room's band the window grade may move (1 off the table).
            float gradeShare = roomOwn ? saturate(roomDiff.w) : 1.0;
            // ── S3.5 Stage D — the bands GRADE with daylight-aperture proximity ──
            // The bands (like the scalars before them) are functions of the surface
            // NORMAL alone, so a wall point 0.5 m from its window and one 8 m away
            // read identically (R2wall ≈ 0.98, measured — the flatness no dial could
            // fix). Grade them by summed daylight PROXIMITY over the room's glazed
            // apertures:
            //     Ω_i = A / (d² + A)
            // — the finite-rect solid-angle form WITHOUT foreshortening, on purpose.
            // A cosine-weighted (sky-visibility) form cancels along a side wall: the
            // far end sees the window more squarely exactly as it sees it farther,
            // and the gradient this term exists to produce vanishes. What actually
            // brightens the wall beside a window in a photograph is the bounce glow
            // of the lit zone in front of it, which is isotropic — proximity, not
            // aspect. The aperture's inward normal is used only for CONTAINMENT
            // (nothing behind the window plane — the outdoors, the next room on the
            // far side of the same wall — may brighten). Cross-room leak through an
            // interior partition is accepted the way pre-mask point lights accepted
            // it: 1/d² bounds it, and the clamp bounds its worst case.
            //
            // Normalized so Ω_ref (a 3 m² window at ~3.5 m — mid-room) maps to 1.0,
            // then root-compressed and clamped: this is an AMBIENT gradient, not a
            // spotlight — the direct sun + window cones carry the hard directional
            // story. Count/strength ride the band clusters' spare .w lanes — both 0
            // unless the host opts in, keeping the factor exactly 1.0 (and the loop
            // unentered) for every other scene.
            uint  apCount = uint(frame.interiorIrrDown.w);
            float apStrength = saturate(frame.interiorIrrSide.w);
            if (apCount > 0u && apStrength > 0.0) {
                float omega = 0.0;
                if (kLightingApertureGrid) {   // DH-1992 — the same sum, baked (IlluminatoramaApertureGrid.metal)
                    constexpr sampler gridSampler(filter::linear, address::clamp_to_edge);
                    omega = float(apertureGrid.sample(gridSampler, (worldPos - apertureGridP.origin.xyz) * apertureGridP.invSize.xyz).r);
                } else for (uint i = 0u; i < apCount; ++i) {
                    InteriorAperture ap = interiorApertures[i];
                    float3 toP = worldPos - ap.center;
                    if (dot(ap.inward, toP) < -0.05) continue;   // outdoor side
                    float d2   = max(dot(toP, toP), 1e-3);
                    float area = ap.width * ap.height;
                    omega += area / (d2 + area);
                }
                const float omegaRef = 0.20;
                float factor = clamp(sqrt(omega / omegaRef), 0.55, 1.65);
                apBandFactor = mix(1.0, factor, apStrength * gradeShare);
            }
            // Room level × within-room gradient. Two axes, deliberately composed:
            // Stage E says how bright this ROOM is, Stage D says where in it you
            // are standing. (A room with its own bands carries its level in them.)
            band *= apBandFactor * (roomOwn ? 1.0 : roomBandGain);
            if (lf(kLFSkyDiffuse)) irradianceSat = mix(irradianceSat, band, interiorBandW);
        }
        // Daydream DH-2000 — OUT OF DOORS near the house: the sky the house leaves open and the light off its walls and
        // paving, from the grid's open-air points, in place of the whole open sky. The reflection keeps the sky's
        // picture and takes the grid's level and colour round R over the open sky's: a shaded deck seen at a low
        // angle mirrored the horizon standing BEHIND the house, and read as white paving.
        if (lf(kLFOpenAir) && lf(kLFLiveGI) && liveGI.dimsEnabled.w != 0u && liveGI.params.z > 1.5 && !interiorFrag) {
            float3 Ro = reflect(-V, N);
            float4 outR, outN = liveGISampleOutdoorPair(liveGIProbes, liveGI, worldPos, N, N, Ro, &outR);
            giOpenW = outN.a * liveGI.params.x;
            if (giOpenW > 0.0) {
                float inv = 1.0 / max(frame.iblIntensity, 1e-4);
                irradianceSat = mix(irradianceSat, outN.rgb * inv, giOpenW);
                float3 openR = max(float3(irradianceCube.sample(cubeSampler, Ro).rgb), 1e-5);
                giOpenR = real3(mix(float3(1.0), min(outR.rgb * inv / openR, 2.0), giOpenW));
                if (liveGI.params.z > 2.5) {
                    float4 met = liveGIOpenAirReflection(liveGIProbes, liveGI, worldPos, N, Ro, outR.rgb);
                    giOpenR *= real3(mix(1.0, met.a, float(giOpenW)));
                    giMetR = real3(met.rgb * giOpenW);
                }
            }
        }
        // DH-2136 — past the house, a polished floor out of doors mirrors the fence and the trees, not the horizon behind
        // them: a deck seen at a low angle was laid over with violet sky. They are lit here by the sky on the side seen.
        // A rough face scatters its light up and over the yard (paving kept the sky in the exports), so it fades out there.
        float yardSmooth = lf(kLFCoat) && emH.a > 0.001h ? 1.0 : 1.0 - smoothstep(0.4, 0.7, float(roughness));
        yardSmooth *= 1.0 - smoothstep(0.5, 0.7, dot(N, V));   // seen from above the reflection is faint
        if (yardSmooth > 0.0 && !interiorFrag && leafCrowns[1].x + leafCrowns[1].y > 0.0 && !(nrH.a < 0.5h)) {   // foliage mirrors nothing
            float3 Ry = reflect(-V, N);
            float4 yard = yardReflection(leafCrowns, worldPos, Ry, 0.05 + 0.5 * roughness * roughness);
            yard = mix(float4(0.0, 0.0, 0.0, 1.0), yard, yardSmooth);
            float3 facing = normalize(float3(-Ry.x, 0.15, -Ry.z));
            float3 lit = float3(irradianceCube.sample(cubeSampler, facing).rgb) * frame.iblIntensity
                       + frame.directionalLightColor * (0.3183 * 0.5 * saturate(dot(facing, Ld)));
            giMetR += real3(yard.rgb * lit * float3(giOpenR));
            giOpenR *= real(yard.a);
        }
        // DH-2134 — a leaf's sky past the rest of its crown, on both its faces. What the leaves in the way stop they
        // send on once, in their own colour. An export traces this, and its list of crowns is empty.
        float leafOpenN = 1.0, leafOpenB = 1.0;
        if (any(float3(leafTau) > 0.0) && leafCrowns[0].x > 0.0) {
            int own = -2;
            float3 Nl = leafNormalToViewer(N, float(nrH.a), V);
            float3 passed = 0.5 * (float3(albedo) + float3(leafTau));
            leafOpenN = leafCrownOpenness(leafCrowns, own, worldPos, Nl);
            leafOpenB = leafCrownOpenness(leafCrowns, own, worldPos, -Nl);
            if (dot(Nl, N) < 0.0) { float t = leafOpenN; leafOpenN = leafOpenB; leafOpenB = t; }
            irradianceSat *= leafOpenN + (1.0 - leafOpenN) * passed;
        }
        giKD = kD;
        real3 diffuseIBL = real3(float3(kD) * irradianceSat * float3(albedo));
        // Signack S5 — the SKY behind a leaf, through it: τ × the outdoor irradiance along −N, with
        // the same AO / interior / intensity factors as the diffuse lobe (see the LIMITS note in
        // IlluminatoramaLeafOptics.h). Not part of the traced lanes' hand-off: they trace the near
        // hemisphere only, so this is the one estimate of the far one in every lane.
        if (any(float3(leafTau) > 0.0)) {
            float3 skyBehind = float3(irradianceCube.sample(cubeSampler, -N).rgb);
            skyBehind *= leafOpenB + (1.0 - leafOpenB) * 0.5 * (float3(albedo) + float3(leafTau));
            float3 leafSky = float3(leafTau) * skyBehind * (ao * interiorIBLKd * frame.iblIntensity);
            transmission += real3(leafSky);
            transmissionEnv += real3(leafSky);
            if ((frameFlags & kFrameFlagLeafFarFaceTraced) != 0u) leafSkyHanded = real3(leafSky);
        }

        // Specular IBL: sample prefilteredCube along the world reflection
        // vector at the roughness-derived mip, then apply the split-sum DFG
        // LUT (Phase 3.2) for the F0-weighted environment BRDF integral:
        //   specular = prefilteredEnv * (F0 * dfg.x + dfg.y).
        // The LUT is baked once at startup (`illumi_dfg_bake`). When
        // `frame.dfgLUTEnabled == 0` we fall back to Lagarde's roughness-
        // Schlick (`F` above) — visually decent on dielectrics, drops energy
        // at high roughness / grazing on metals. Toggle preserved for A/B.
        float3 R = reflect(-V, N);
        float mipCount = float(max(frame.iblPrefilteredMipCount, 1u));
        float lod = roughness * (mipCount - 1.0);
        float3 specEnv = float3(prefilteredCube.sample(cubeSampler, R, level(lod)).rgb);
        // ── Interior irradiance bands, SPECULAR half (the lawn-green fridge) ─────
        // The prefiltered cube is the OUTDOOR world, and indoors it is wrong CONTENT
        // at every roughness — a rough interior lobe integrates the cube's lawn/
        // horizon ring on every wall-normal surface. Dielectrics dilute it through
        // albedo; METALS show it pure (measured at the kitchen hero: fridge face
        // (116, 120, 85) — G > R with blue collapsed, the lawn's exact signature —
        // beside warm dielectrics on every side). The diffuse half was banded on
        // 2026-08-15; this is the same replacement along the REFLECTION direction,
        // graded by the same aperture proximity. The roughness ramp exists only to
        // protect the sharp-lobe story that RT reflections own (mirror 0.02, off-TV
        // glass 0.04 stay on cube/RT); by brushed steel's 0.28 mean the band has
        // essentially taken over. interiorBandW = 0 ⇒ exact no-op, byte-identical
        // for every scene that never sets the bands.
        specEnv = specEnv * float3(giOpenR) + float3(giMetR) / max(frame.iblIntensity, 1e-4);   // DH-2000 (1 and 0 but in the open air by the house)
        real specBandW = 0.0;
        if (interiorBandW > 0.0) {
            // Daydream DH-1699 — in a room with its own bands, the RADIANCE a reflection sees there (the
            // floor's pools looking down), not the irradiance a surface facing R receives.
            float3 specBand = roomOwn
                ? float3(roomSpec) * apBandFactor
                : mix(frame.interiorIrrSide.xyz,
                      R.y >= 0.0 ? frame.interiorIrrUp.xyz : frame.interiorIrrDown.xyz,
                      abs(R.y)) * apBandFactor * roomBandGain;
            // DH-1946 — the pixel's own share when its roughness slice carried one (a minified gloss tile's
            // texels really average to it; the ramp of the averaged roughness over-weights the grout).
            specBandW = interiorBandW * illumiMaterialLayerBandShare(gMaterialLayer.read(gid).r,
                                                                     illumiSpecBandWeight(roughness));
            specEnv = mix(specEnv, specBand, specBandW);
        }
        // Daydream DH-1842 — where the solved grid lights a room, a reflection there sees THAT ROOM: the
        // grid's light from around the reflection vector (its lit walls, its windows, its pools), in
        // place of the outdoor cube and of the fitted bands. Blurred — the live view traces no
        // reflection — but at the level the room really has, which is what an export's traced
        // reflection averages to: measured on a tiled bathroom, the cube-and-bands reflection was three
        // times the export's and made the live view 0.9 stops the brighter of the two. Real radiance,
        // so it is carried past `iblIntensity` and the cube-era interior factor like the bands are.
        if (gridOwnsApertures) {
            // DH-1977 — one walk of the eight probes for both lobes: the diffuse answer (toward N) is kept for
            // the live-GI block below, which used to walk the same cell again.
            float4 giN;
            float4 giR = liveGISampleTowardPair(liveGIProbes, liveGI, worldPos, N, R, N, V, fragLayer, &giN);
            if (liveGI.dimsEnabled.w > 1u) {   // DH-2114 — the sun patches close by, which the grid leaves out
                float3 nearR, nearN = liveGINearSun(liveGIProbes, liveGI, worldPos, N, R, fragLayer, nearR);
                giN.rgb += nearN; giR.rgb += nearR;
            }
            giTowardN = real4(giN);
            haveGiTowardN = true;
            float gridSpecW = giR.a * liveGI.params.x;
            if (liveGI.params.w > 0.5) giCoat = real4(float4(giR.rgb, gridSpecW));
            specEnv = mix(specEnv, giR.rgb / max(frame.iblIntensity, 1e-4), gridSpecW);
            specBandW = max(specBandW, real(gridSpecW));
            // DH-2138 — and the windows themselves, which the grid only blurs. One lookup a pixel: a coat's where there is
            // one (the sharper), else the surface's own. A rough face keeps the blur: it IS that.
            // On tile lists a kernel of its own has looked them up (`illumi_window_mirror`): that code compiled in here cost
            // every indoor pixel, 1.9 to 2.6 ms of a 4K frame, whether it ran or not.
            if (kLightingTiled) {
                if (gridSpecW > 0.0 && !(nrH.a < 0.5h)) {
                    const real4 win = real4(windowsIn.read(gid));      // a = the share of the room they take the place of
                    if (le.coatOn && giCoat.a > 0.0) giCoat.rgb = giCoat.rgb * (1.0 - real(gridSpecW) * win.a) + win.rgb * real(gridSpecW);
                    else specEnv = specEnv * (1.0 - gridSpecW * float(win.a)) + float3(win.rgb) * (gridSpecW / max(frame.iblIntensity, 1e-4));
                }
            } else if (leafCrowns[1].z > 0.0 && gridSpecW > 0.0 && !(nrH.a < 0.5h)) {
                const bool inCoat = le.coatOn && giCoat.a > 0.0;
                const float winR = inCoat ? float(le.coatRoughness) : float(roughness);
                // What a bare dielectric seen face on sends back of a window is lost in its own colour.
                const float shine = inCoat ? float(le.coatWeight * le.coatEnvAlbedo) : max(float(F0.x), max(float(F0.y), float(F0.z))) + float(pow(1.0 - saturate(float(dot(N, V))), 5.0));
                const float winK = gridSpecW * (1.0 - smoothstep(0.4f, 0.6f, winR)) * smoothstep(0.03f, 0.045f, shine);
                if (winK > 0.0) {
                    float4 win = windowReflection(areaLights, frame.areaLightCount, fragLayer, worldPos, N, R, winR, winR * (mipCount - 1.0),
                                                  leafCrowns, frame, gDepth, gid, frame.directionalLightColor, Ld, liveGIProbes, liveGI,
                                                  prefilteredCube, irradianceCube);
                    if (inCoat) giCoat.rgb = mix(giCoat.rgb, giCoat.rgb * real(win.a) + real3(win.rgb), real(winK));
                    else specEnv = mix(specEnv, specEnv * win.a + win.rgb / max(frame.iblIntensity, 1e-4), winK);
                }
            }
        }
        float3 specularIBL;
        if (kLightingDFGLUTEnabled) {  // function_constant(2)
            constexpr sampler dfgSampler(filter::linear, address::clamp_to_edge);
            float2 dfg = float2(dfgLUT.sample(dfgSampler, float2(NdotV, roughness)).rg);
            // ── S1.3b — multi-scatter GGX energy compensation ────────────────
            // Single-scattering GGX DROPS the light that would have bounced a second time
            // between microfacets; `1 − (dfg.x + dfg.y)` is exactly the energy going missing,
            // and on a metal what is dropped is Fresnel-weighted — rough gold renders grey-
            // brown instead of gold. Fdez-Agüera 2019 puts it back with one term built from
            // the LUT already sampled — `layeredEnvSpecular` (IlluminatoramaBSDF.h, DH-1014),
            // which is also what the RT reflection is weighted by, so the two agree.
            specularIBL = specEnv * layeredEnvSpecular(F0, dfg);
        } else {
            // No LUT ⇒ no `Ems` to compensate with. Lagarde's roughness-Schlick
            // fallback has no energy budget to speak of; leaving it alone keeps this
            // toggle a clean A/B of the split sum itself.
            specularIBL = specEnv * F;
        }
        if (layeredSheen) specularIBL *= le.baseUnderSheen;   // DH-1014 — under the sheen layer
        if (le.coatOn) specularIBL *= float3(le.underCoatEnv);         // DH-1309 — under the coat

        // ── Foliage: no broad sky reflection ─────────────────────────────────
        // Foliage is flagged in normalRoughness.w < 0.5 (the same flag the thin-sheet
        // TRANSMISSION branch above and the GBuffer roughness cap consult). A matte leaf
        // (roughness ~0.82, dielectric F0 = 0.04) still returns the split-sum ENVIRONMENT
        // reflection `specEnv·(F0·dfg.x + dfg.y)`, and the `dfg.y` bias term is non-trivial
        // at high roughness — so a skyward-facing leaf card MIRRORS the blue daytime sky.
        // Leaf cards are rolled a full ±π in emitLeaves (physically-correct random
        // orientation), so ~⅓ of every crown faces skyward and the whole canopy carries a
        // uniform blue/lavender specular stipple (DH-0646 / DH-0629 signal 2). A leaf's real
        // specular is the SUN (the direct term), not a broad sky reflection — so damp the
        // environment lobe hard on foliage. Byte-identical for every non-foliage pixel.
        if (nrH.a < 0.5h) specularIBL *= 0.12 * mix(1.0, leafOpenN, leafCrowns[0].w);

        // ── S1.3a — specular occlusion ───────────────────────────────────────
        // `ao` is a DIFFUSE visibility estimate: it answers "how much of the whole
        // hemisphere can this point see?", which is the right question for a
        // Lambertian lobe and the wrong one for a specular one. A near-mirror
        // integrates a narrow cone around the reflection vector, and in a shallow
        // cavity that cone is still looking at open sky, so multiplying it by raw
        // `ao` over-darkens every glossy surface near a wall, a corner or a crease.
        //
        // Frostbite's horizon-based approximation (Lagarde & de Rousiers, *Moving
        // Frostbite to PBR*, §4.10.2) reconstructs a specular visibility from the
        // three things that decide it: how much of the hemisphere is open (`ao`),
        // how far the reflection lobe leans toward the horizon (`NdotV`), and how
        // wide the lobe is (`roughness`, through the exponent). The exponent
        // `exp2(−16·roughness − 1)` is what carries the physics: at roughness 1 it
        // is 7.6e−6, `pow(x, e) → 1`, and the whole expression collapses to exactly
        // `ao` — a matte surface is occluded exactly as much as a diffuse one, which
        // is correct and also makes this an arithmetic no-op for most of the
        // material library. It only opens up as the surface polishes.
        float specOcc = saturate(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);

        // Diffuse and the ambient supplement below keep RAW `ao`; only the specular
        // lobe takes `specOcc`. The specular interior factor folds to 1.0 exactly as
        // far as the band replaced the cube (`specBandW`) — the bands carry their own
        // level, and scaling them by the cube-era `interiorIBLK` would double-apply
        // it. At specBandW = 0 this is bit-identically the old product.
        real interiorIBLKs = mix(interiorIBLK, real(1.0), specBandW);
        indirect = real3((float3(diffuseIBL) * ao * interiorIBLKd * fillK + specularIBL * specOcc * interiorIBLKs)
                 * frame.iblIntensity);
        dbgDiffuseIBL = real3(float3(diffuseIBL) * frame.iblIntensity * ao * interiorIBLKd);
        diffSkyInComposite = real3(float3(kD) * irradianceCubeSat * float3(albedo) * (1.0 - interiorBandW)
                           * ao * interiorIBLKd * frame.iblIntensity);
        if (kLightingAOVEnabled) aovEnvDiffuse = float3(diffSkyInComposite);   // DH-1304 — the outdoor cube's share, before the hand-off flags
        dbgSpecularIBL = real3(specularIBL * frame.iblIntensity * specOcc * interiorIBLKs);
        specIBLInComposite = dbgSpecularIBL;
        // ── Cloth sheen, environment arm ─────────────────────────────────────
        // The direct arm lives in `brdf`; this is the other half. A cushion in a room the sun
        // never reaches is lit almost entirely by the environment, and the Phase-7b bolt-on
        // never consulted it — `ambSheen` read `frame.ambientColor` alone, which is 0 in every
        // Daydream Home scene, so an indoor sofa had no sheen from ANY source. Driven by the
        // SAME irradiance the diffuse lobe uses, through the same `iblIntensity × interiorIBLK`
        // and raw `ao`, so it dims with the room exactly as the diffuse does.
        float3 sheenStandIn = float3(0.0);   // DH-2007 — the fuzz's share of the stand-in fill, handed off with it
        if (sheenStrength > 0.0) {
            // DH-0597 / DH-1014 — the fitted Charlie albedo from the LUT (`.a`, keyed on the
            // material's own sheen roughness) replaces the hand-fitted curve when the host opts in.
            float sheenE = layeredSheen ? le.sheenAlbedo : clothSheenEnvAlbedo(NdotV);
            float3 sheenEnv = clothSheenTint(float3(albedo), le.dyedSheen)
                            * (sheenStrength * sheenE)
                            * irradianceSat * ao * frame.iblIntensity * interiorIBLKd;
            indirect += real3(sheenEnv * (sheenTraced ? fillK : 1.0));
            clothSheen += sheenEnv;
            sheenStandIn += sheenEnv;
        }
        // `ambientColor` is now a TRUE ambient term — only SCN `.ambient`
        // lights (uniform, no NdotL) feed it. As of #60 task 5 the secondary
        // SCN directionals (fill, back) are NO LONGER folded in here; they
        // shade with a real BRDF in `dirFillSum` above. The remaining ambient
        // supplement is upness-weighted (40% at the nadir → 100% at the
        // zenith), × albedo, AO-gated. `ambientColor == 0` is the default no-op.
        float upness = saturate(N.y * 0.5 + 0.5);
        float3 ambCol = desaturateFill(frame.ambientColor, frame.iblDiffuseDesaturation);
        real3 ambSupp = real3(mix(ambCol * 0.4, ambCol, upness) * float3(albedo) * float3(le.eonAlbedoRatio));   // DH-1301
        if (le.coatOn) ambSupp *= real3(float3(le.underCoatEnv) * float3(le.coatDarken));                            // DH-1309
        ambSupp *= real3(1.0 - giOpenW);   // DH-2000 — the grid's open-air points bring that light, traced
        if (layeredSheen) ambSupp *= real3(le.baseUnderSheen);   // DH-1014 — 1.0 off cloth
        // DH-1534 — a metal has no diffuse lobe for the flat room-bounce stand-in to light.
        if ((frameFlags & kFrameFlagMetalNoAmbient) != 0u) ambSupp *= real3((1.0 - metallic));
        indirect += real3(float3(ambSupp) * ao * interiorAmbK * fillK);
        dbgAmbient = real3(float3(ambSupp) * ao * interiorAmbK);
        // DH-0989 — the path-traced lane walks the light every one of these terms stands in
        // for, so it takes the WHOLE diffuse IBL (bands, room gains, interior scalars) and the
        // ambient supplement — not only the outdoor-cube share.
        if ((frameFlags & kFrameFlagPathOwnsIndirect) != 0u) {
            diffSkyInComposite = real3(float3(dbgDiffuseIBL) + float3(dbgAmbient));
        } else {
            // DH-1320 — the one-bounce GI's share of the same hand-off, per stand-in (see
            // `kFrameFlagGIOwns*`). Its misses are the sky through the window and its hits the lit
            // room, so a band or supplement left here would be the room's bounce counted twice.
            if ((frameFlags & kFrameFlagGIOwnsBands) != 0u) diffSkyInComposite = dbgDiffuseIBL;
            if ((frameFlags & kFrameFlagGIOwnsAmbient) != 0u) diffSkyInComposite += dbgAmbient;
        }
        // Ambient sheen — the same lobe against the flat ambient term, so a scene that lights
        // its interior with `ambientColor` rather than an IBL probe still gets fabric. Uses
        // `interiorAmbK` for the same reason the supplement above does. Exact no-op when
        // `ambientColor` is 0 (every Daydream Home scene today) or the surface is not cloth.
        if (sheenStrength > 0.0) {
            float3 ambSheen = clothSheenTint(float3(albedo), le.dyedSheen)
                            * (sheenStrength * (layeredSheen ? le.sheenAlbedo : clothSheenEnvAlbedo(NdotV)))
                            * mix(ambCol * 0.4, ambCol, upness) * ao * interiorAmbK;
            if (sheenTraced) ambSheen *= 1.0 - giOpenW;   // as the supplement above
            indirect += real3(ambSheen * (sheenTraced ? fillK : 1.0));
            clothSheen += ambSheen;
            sheenStandIn += ambSheen;
        }
        // DH-2007 — whoever brings the real indirect light takes the fuzz's stand-in too. The traced lane and the live
        // grid replaced the fill under the cloth and left the sheen on it: a rug in the shade read 2x Cycles'.
        if (sheenTraced) {
            if ((frameFlags & kFrameFlagPathOwnsIndirect) != 0u) diffSkyInComposite += real3(sheenStandIn);
            else if (!kLightingWhole && (frameFlags & kFrameFlagNoInteriorFill) != 0u && interiorFrag) {
                indirect -= real3(sheenStandIn);
                clothSheen -= sheenStandIn;
            }
        }
    } else {
        // Legacy hemispheric ambient — only the diffuse term, no spec.
        float upness = saturate(N.y * 0.5 + 0.5);
        float3 ambCol = desaturateFill(frame.ambientColor, frame.iblDiffuseDesaturation);
        float3 amb = mix(ambCol * 0.4, ambCol, upness) * float3(albedo) * float3(le.eonAlbedoRatio);   // DH-1301
        if (le.coatOn) amb *= float3(le.underCoatEnv) * float3(le.coatDarken);                            // DH-1309
        indirect = real3(amb * ao * interiorAmbK * fillK);
        dbgAmbient = real3(amb * ao * interiorAmbK);
        if ((frameFlags & (kFrameFlagPathOwnsIndirect | kFrameFlagGIOwnsAmbient)) != 0u) diffSkyInComposite = dbgAmbient;
    }

    // A host that wants a room lit by its direct light alone drops the diffuse environment
    // here, after both branches; the specular lobe stays.
    if (!kLightingWhole && (frameFlags & kFrameFlagNoInteriorFill) != 0u && interiorFrag) {
        indirect -= real3(float3(dbgDiffuseIBL) + float3(dbgAmbient));
        dbgDiffuseIBL = real3(0.0);
        dbgAmbient = real3(0.0);
    }

    // Daydream DH-1567 — LIVE GI: the room's own interreflected light, from the probe grid, where the
    // host's stand-in fill used to be. Real radiance (not × `iblIntensity`), under the same AO.
    if (lf(kLFLiveGI) && liveGI.dimsEnabled.w != 0u && interiorFrag) {
        float4 gi = haveGiTowardN ? float4(giTowardN) : liveGISample(liveGIProbes, liveGI, worldPos, N, fragLayer);
        if (!haveGiTowardN && liveGI.dimsEnabled.w > 1u) { float3 unused; gi.rgb += liveGINearSun(liveGIProbes, liveGI, worldPos, N, N, fragLayer, unused); }   // DH-2114
        float3 giDiffuse = float3(giKD) * float3(albedo) * gi.rgb * (ao * gi.a * liveGI.params.x);
        indirect += real3(giDiffuse);
        dbgDiffuseIBL += real3(giDiffuse);
        if (sheenTraced && sheenStrength > 0.0) {   // DH-2007 — the fuzz, under the same light
            float NdotVs = saturate(dot(N, V));
            float sheenE = (frameFlags & kFrameFlagLayeredSheen) != 0u ? le.sheenAlbedo : clothSheenEnvAlbedo(NdotVs);
            float3 giSheen = clothSheenTint(float3(albedo), le.dyedSheen) * (sheenStrength * sheenE)
                           * gi.rgb * (ao * gi.a * liveGI.params.x);
            indirect += real3(giSheen);
            clothSheen += giSheen;
        }
    }

    // Issue #65 — fold the indirect DIFFUSE (diffuse-IBL irradiance + ambient
    // supplement) into the SSS side buffer. `dbgSpecularIBL` is deliberately
    // excluded — specular must stay sharp under SSS. (In the no-IBL branch
    // dbgDiffuseIBL is 0 and dbgAmbient carries the hemispheric diffuse.)
    if (isSSS) sssDiffuse += float3(dbgDiffuseIBL) + float3(dbgAmbient);

    // ── Phase 7 — per-material clearcoat (terrazzo/marble/lacquered wood) ──────
    // Clearcoat strength is packed into emission.alpha in the G-buffer (default 0).
    // A second dielectric GGX lobe (F0=0.04, roughness=0.08) is added for
    // polished surfaces. Strength 0 → no cost (branch exits immediately).
    real3 clearcoat = real3(0.0);
    float houseCC = lf(kLFCoat) ? float(emH.a) : 0.0;
    if (le.coatOn) {
        // DH-1309 — the coat's ENVIRONMENT lobe: the prefiltered radiance at its own roughness × its
        // split-sum albedo `E_env(F0c, μo)` (the base below already took `1 − w·E_env`). Raw `ao` and
        // the outdoor cube's interior factor, as the Phase-7 coat had (its sharp lobe sits outside
        // the interior band's roughness ramp). Under a sheen it is under the fuzz (DH-1299).
        if (kLightingIBLEnabled) {
            constexpr sampler ccSampler(filter::linear, mip_filter::linear);
            float  mips = float(max(frame.iblPrefilteredMipCount, 1u));
            // DH-1961 — under `kFrameFlagCoatTraced` the coat reflects about its own smooth normal.
            float3 Nc = N;
            if ((frameFlags & kFrameFlagCoatTraced) != 0u && frame.extendedGBuffer != 0.0) {
                half4 mc = gMaterial.read(gid);
                if (illumiMaterialHasCoatNormal(mc)) Nc = octDecode(float2(mc.gb));
            }
            float3 env  = float3(prefilteredCube.sample(ccSampler, reflect(-V, Nc),
                                                        level(le.coatRoughness * (mips - 1.0))).rgb);
            // DH-1994 — indoors a coat reflects the ROOM, as the base under it does (DH-1842). The open sky in it
            // turned the leaves of a fig in a corner blue, and laid a blue-grey veil over every lacquered table top.
            env = mix(env * float3(giOpenR) * (frame.iblIntensity * interiorIBLK) + float3(giMetR), float3(giCoat.rgb), float(giCoat.a));
            clearcoat = real3(env * (le.coatWeight * le.coatEnvAlbedo) * ao);
            if (layeredSheen) clearcoat *= real3(le.baseUnderSheen);
            // DH-1961 — with `kFrameFlagCoatTraced` the trace supplies the WHOLE coat (room where its rays hit, the sky
            // where they leave), so the environment stays out of this pass. It must not ride the composite to be
            // subtracted back out: the outdoor cube a lamp-lit room's coat samples is ~300× the light that ends up in
            // the pixel, and a half-float HDR keeps it to 1/1024 of itself — the residual came back as sawtooth
            // contour rings across a glazed bathtub.
            if ((frameFlags & kFrameFlagCoatTraced) != 0u) clearcoat = real3(0.0);
            if (kLightingAOVEnabled) aovCoatEnv += float3(clearcoat);   // DH-1304
            // DH-0896 — the traced reflection still replaces the BASE's specular share (traced at the
            // base's roughness, weighted by the same `1 − w·E_coat` — `layeredRTWeights`): a lacquered
            // door keeps the lamp it reflects through its finish. The coat's own sharp share stays the
            // prefiltered environment, as the Phase-7 coat's did (one ray cannot be both lobes).
        }
    } else if (houseCC > 0.001f) {
        float ccRough = 0.08;          // tight polish (terrazzo/marble) — the live lane's constant
        if (frame.extendedGBuffer != 0.0) {
            // DH-0140 slice 1 — the still reads the material's OWN clearcoat roughness from the
            // sixth G-buffer target. 0 means the texel was never written (an impostor, a legacy
            // pipeline) and keeps the constant, so the default still is pixel-for-pixel the live
            // picture; only a material that asked for a different polish changes.
            float ccr = float(gMaterial.read(gid).a);
            if (ccr > 0.0) ccRough = ccr;
        }
        const float ccF0    = 0.04;    // dielectric IOR 1.5
        float ccNdotV = saturate(dot(N, V));
        if (NdotL_sun > 0.0) {
            float3 Hcc = normalize(V + Ld);
            float  Dcc = distributionGGXSource(saturate(dot(N, Hcc)), ccRough, frame.rtSunShadowAngle,
                                               (frameFlags & kFrameFlagGGXRelativeGuard) != 0u);   // DH-1306
            float  Gcc = geometrySmith(ccNdotV, NdotL_sun, ccRough);
            float  Fcc = ccF0 + (1.0 - ccF0) * pow(1.0 - saturate(dot(Hcc, V)), 5.0);
            float  spec = (Dcc * Gcc * Fcc) / max(4.0 * ccNdotV * NdotL_sun, 1e-4);
            clearcoat += real3(frame.directionalLightColor * spec * NdotL_sun * visibility);
        }
        if (kLightingIBLEnabled) {
            constexpr sampler ccSampler(filter::linear, mip_filter::linear);
            float3 Rcc  = reflect(-V, N);
            float  mips = float(max(frame.iblPrefilteredMipCount, 1u));
            float3 env  = float3(prefilteredCube.sample(ccSampler, Rcc,
                                                        level(ccRough * (mips - 1.0))).rgb);
            float  Fcc  = ccF0 + (1.0 - ccF0) * pow(1.0 - envNdotV, 5.0);
            // Interior separation: a lacquered interior floor's clearcoat environment
            // reflection is the same open-top skylight the diffuse IBL is — dim it by
            // the same factor (×1.0 no-op when the feature is off).
            // NOTE: the clearcoat lobes deliberately keep RAW `ao`, unlike the base
            // specular IBL above (S1.3a). They are specular and physically want the
            // same treatment — a 0.08-roughness coat is about as narrow a lobe as this
            // renderer has, so specular occlusion would open them up the most of
            // anything — but every clearcoated material in the library (terrazzo,
            // marble, polished concrete, lacquered wood) would shift at once, and
            // S1.3 is scoped to the specular IBL term. Left as a follow-up rather than
            // an unmeasured side effect.
            env = mix(env * float3(giOpenR) * (frame.iblIntensity * interiorIBLK) + float3(giMetR), float3(giCoat.rgb), float(giCoat.a));   // DH-1994, as above
            clearcoat += real3(env * Fcc * ao);
            if (kLightingAOVEnabled) aovCoatEnv += env * Fcc * ao * houseCC;   // DH-1304
        }
        clearcoat *= real3(houseCC);
        // Energy conservation: clearcoat layer attenuates the base for grazing V.
        float baseAtten = 1.0 - houseCC * (ccF0 + (1.0 - ccF0) * pow(1.0 - saturate(dot(N, V)), 5.0));
        if (kLightingAOVEnabled) baseAttenForAOV = baseAtten;   // DH-1304
        directSun    *= baseAtten;
        indirect     *= real3(baseAtten);
        specIBLInComposite *= real3(baseAtten);   // DH-0896
        diffSkyInComposite *= real3(baseAtten);
    }

    // ── Sausage-casing clearcoat (HotdogDropUltra) ──────────────────────────
    // Casing pixels carry 0.75 in normalRoughness.w (foliage = 0, opaque = 1).
    // HotdogDrop+'s frank is a SATIN base (roughness mottle mean ≈ 0.48) under
    // a thin wet-glaze clearcoat (SCNMaterial clearCoat 0.55, ccRoughness 0.18)
    // — the glaze is what carries the tight "just off the grill" glint. A
    // single GGX lobe can't be both satin and glinting (rounds 30↔31 oscillated
    // between silicone and foam-rubber trying), so this is a real second lobe:
    // fixed-F0 dielectric GGX on the sun + a tight prefiltered-IBL sample,
    // weighted by Drop+'s 0.55 coat strength. No-op for every other scene.
    real3 hotdogCC = real3(0.0);
    // Lower bound 0.6h → 0.66h: the (0.60, 0.66) sub-band belongs to the lamp-shade
    // fabric (DH-0458), which must not pick up the wet-glaze clearcoat. Casing still
    // carries exactly 0.75h, so this is a no-op for the frank.
    if (lf(kLFCasing) && nrH.a > 0.66h && nrH.a < 0.9h) {
        const float ccRough    = 0.18;
        const float ccF0       = 0.04;
        const float ccStrength = 0.55;
        float ccNdotV = saturate(dot(N, V));
        if (NdotL_sun > 0.0) {
            float3 Hcc = normalize(V + Ld);
            float  Dcc = distributionGGXSource(saturate(dot(N, Hcc)), ccRough, frame.rtSunShadowAngle,
                                               (frameFlags & kFrameFlagGGXRelativeGuard) != 0u);   // DH-1306
            float  Gcc = geometrySmith(ccNdotV, NdotL_sun, ccRough);
            float  Fcc = ccF0 + (1.0 - ccF0) * pow(1.0 - saturate(dot(Hcc, V)), 5.0);
            float  spec = (Dcc * Gcc * Fcc) / max(4.0 * ccNdotV * NdotL_sun, 1e-4);
            hotdogCC += real3(frame.directionalLightColor * spec * NdotL_sun * visibility);
        }
        if (kLightingIBLEnabled) {
            constexpr sampler ccSampler(filter::linear, mip_filter::linear);
            float3 Rcc  = reflect(-V, N);
            float  mips = float(max(frame.iblPrefilteredMipCount, 1u));
            float3 env  = float3(prefilteredCube.sample(ccSampler, Rcc,
                                                        level(ccRough * (mips - 1.0))).rgb);
            float  Fcc  = ccF0 + (1.0 - ccF0) * pow(1.0 - ccNdotV, 5.0);
            hotdogCC += real3(env * Fcc * frame.iblIntensity * ao);
            if (kLightingAOVEnabled) aovCoatEnv += env * Fcc * frame.iblIntensity * ao * ccStrength;   // DH-1304
        }
        hotdogCC *= real3(ccStrength);
    }

    // ── Plush fur sheen rim (Teddy Bear Press) ───────────────────────────────
    // Plush pixels carry ≈0.55 in normalRoughness.w. Short-fibre fur is retro-
    // reflective at grazing angles — the velvety bright edge a real teddy catches.
    // A cheap Fresnel-weighted, NdotL-modulated sheen on the sun + ambient, gated
    // by `frame.plushSheen` (0 ⇒ skipped). No-op for every non-plush surface.
    real3 plushSheenTerm = real3(0.0);
    if (lf(kLFPlushScene) && nrH.a > 0.5h && nrH.a < 0.6h && frame.plushSheen > 0.0) {
        float fres = pow(1.0 - saturate(dot(N, V)), 3.0);     // grazing-angle edge
        float3 sheenTint = float3(albedo) * 0.5 + float3(0.5);        // warm-white fibre tip
        // Sun-lit sheen + a soft ambient sheen so back/side fur still fuzzes.
        float3 sunSheen = frame.directionalLightColor * (NdotL_sun * visibility);
        float3 ambSheen = desaturateFill(frame.ambientColor, frame.iblDiffuseDesaturation) * ao;
        plushSheenTerm = real3(sheenTint * fres * frame.plushSheen * (sunSheen + ambSheen));
    }

    // ── Phase 7b cloth sheen — NO LONGER SUMMED HERE (2026-08-09) ─────────────
    // The lobe used to be a bolt-on at exactly this point: one grazing-Fresnel term built from
    // `frame.directionalLightColor · NdotL_sun · visibility` plus `frame.ambientColor · ao`,
    // added to `color` after the point and spot loops had closed. It could therefore see only
    // the sun — a lamp-lit sofa got nothing, and neither did one lit purely by the sky, because
    // `ambientColor` is 0 in every Daydream Home scene and the IBL was never consulted. That is
    // photorealism gap #8, "upholstery reads as plaster", measured at
    // `HouseRenderBridgeGPUTests_ClothSheen.testB0ClothSheenTermAcrossFourLightingConfigs`:
    // night-with-lamps and night-with-everything-off returned the SAME number to the last digit.
    //
    // It now lives inside `brdf` (Charlie D + Ashikhmin/Neubelt V), so every light type picks it
    // up from ONE place with no per-light-type code, plus an environment arm in the IBL block.
    // `clothSheen` above is only the DEBUG accumulator — the energy is already inside
    // `directSun` / `pointSum` / `spotSum` / `dirFillSum` / `indirect`, so adding it again here
    // would double-count it.
    float3 color = directSun + float3(transmission) + float3(dirFillSum) + float3(pointSum) + float3(spotSum) + float3(areaSum) + float3(indirect) + float3(emission) + float3(clearcoat) + float3(hotdogCC) + float3(plushSheenTerm);
    // DH-0989 — and the area lights: in this lane they are the window APERTURES the path samples
    // directly (their glossy share comes back through the traced reflections, which see the sky
    // through the same opening).
    if ((frameFlags & (kFrameFlagPathOwnsIndirect | kFrameFlagGIOwnsApertures)) != 0u) diffSkyInComposite += apertureSum;
    diffSkyInComposite += leafSkyHanded;   // DH-2049

    // Per-term split-render: isolate ONE contribution so a flooded/flat scene
    // can be decomposed. Surfaces only — sky already returned above.
    switch (kLightingWhole ? 0u : frame.debugTerm) {
        case 1u: color = directSun + float3(transmission) + float3(dirFillSum); break; // direct sun + leaf SSS + fill directionals
        case 2u: color = float3(pointSum);        break;  // point + synthesised emissive lights
        case 3u: color = float3(spotSum) + float3(areaSum); break; // spot + area lights
        case 4u: color = float3(dbgDiffuseIBL);   break;  // diffuse IBL (× iblIntensity × ao)
        case 5u: color = float3(dbgSpecularIBL);  break;  // specular IBL (× iblIntensity × ao)
        case 6u: color = float3(emission);        break;  // G-buffer emissive surface
        case 7u: color = float3(dbgAmbient);      break;  // ambient supplement
        // 17 — the per-material cloth sheen lobe on its own. NOT a G-buffer channel: the
        // tonemap's `debugTerm >= 10` branch has no case for 17, so it falls through and this
        // value is tonemapped exactly like cases 1–7. Zero on every non-cloth surface.
        case 17u: color = clothSheen;     break;  // cloth sheen (velvet/linen/wool)
        default: break;                           // 0 = full composite
    }
    // ── Aerial perspective (opt-in; frame.aerialPerspectiveDensity 0 ⇒ exact no-op) ──────
    // The far-field cue a normal frame never had (PHOTOREALISM #10 cause c): distant
    // geometry arrives at the horizon fully saturated and butts the sky's haze in one
    // pixel row. Beer–Lambert extinction toward an airlight colour sampled from the
    // prefiltered sky cube at the VIEW AZIMUTH's horizon — the inscatter the atmosphere
    // actually shows in that direction, so the tint follows time of day, sun azimuth and
    // sky state with no host plumbing, and goes dark at night by itself. Applied to the
    // FULL composite only: an isolated debug term must stay the term it names, or every
    // term-decomposition instrument in this project inherits a distance-dependent bias.
    // At the physically-plausible σ ≈ 1e-4 an interior (< 20 m) sits at T > 0.998 —
    // invisible — so this is a statement about the far field, not a fog look.
    float3 aovSpecPre = float3(0.0), aovDiffSkyPre = float3(0.0);
    if (kLightingAOVEnabled) { aovSpecPre = float3(specIBLInComposite); aovDiffSkyPre = float3(diffSkyInComposite); }   // DH-1304
    if (lf(kLFAerial) && frame.aerialPerspectiveDensity > 0.0 && (kLightingWhole || frame.debugTerm == 0u) && kLightingIBLEnabled) {
        // DH-2088 — a room has no sky-lit air between its walls: the haze may start further out.
        float viewDist = max(0.0f, length(frame.cameraWorldPos - worldPos) - frame.filmMedium.w);
        float t = exp(-frame.aerialPerspectiveDensity * viewDist);
        if (t < 0.9999) {
            float3 vd = worldPos - frame.cameraWorldPos;
            float horiz = length(vd.xz);
            // Degenerate straight-down view: no meaningful azimuth, and the ground there
            // is metres away anyway — skip rather than sample a garbage direction.
            if (horiz > 1e-4) {
                constexpr sampler apSampler(filter::linear, mip_filter::linear);
                // Just above the horizon (the below-horizon cube rows are ground fill),
                // at a coarse mip: the broad inscatter colour, not a cloud texel.
                // Host override (aerialAirlightScale): 0 ⇒ as above; > 0 ⇒ × that; < 0 ⇒ × |value|
                // AND read the horizon at the SHARPEST mip — the colour the camera actually sees
                // there (a coarse mip averages the whole sky above, e.g. a blue zenith over an
                // olive moonlit horizon, and the haze on far land shows a hue seam against it).
                float apK = frame.aerialAirlightScale;
                bool  apHorizon = apK < 0.0;
                float3 hDir = normalize(float3(vd.x / horiz, apHorizon ? 0.01 : 0.03, vd.z / horiz));
                float  mips = float(max(frame.iblPrefilteredMipCount, 1u));
                float3 airlight = float3(prefilteredCube.sample(apSampler, hDir,
                                                                level(apHorizon ? 0.0 : max(mips - 3.0, 0.0))).rgb)
                                  * frame.iblIntensity
                                  * (apK != 0.0 ? abs(apK) : 1.0);
                color = mix(airlight, color, t);
                specIBLInComposite *= real3(t);   // DH-0896 — what of it survives the extinction
                diffSkyInComposite *= real3(t);
                if (kLightingAOVEnabled) { aovAirT = t; aovAirlight = airlight; }   // DH-1304
            }
        }
    }
    // DH-1961 — `kFrameFlagDiffSkyLeftOut` (the export's path lane): the trace REPLACES this share, so it never
    // enters the frame. Written and then subtracted by the trace it cancelled in half float: on 4000 Sunset's
    // tub front the stand-in is ~250x the light the pixel ends with, and the 11-bit residue of the subtraction
    // came out as blotches the size of the rounding steps. The trace adds the share back wherever it does
    // not replace it. Only where the hand-off is written (same test as below), so nothing goes missing.
    const bool diffSkyLeftOut = !kLightingWhole && (frameFlags & kFrameFlagDiffSkyLeftOut) != 0u
                             && diffSkyOut.get_width() == outHDR.get_width() && frame.debugTerm == 0u;
    if (diffSkyLeftOut) color = max(color - float3(diffSkyInComposite), float3(0.0));
    lightingStore(outHDR, half4(half3(color), 1.0h), gid);
    if (kLightingAOVEnabled) {
        // ── DH-1304 — the per-term split of EXACTLY the `color` written above (IlluminatoramaAOV.h) ──
        // Every variable is taken as it entered `color` (clearcoat attenuation included), in the
        // PRE-aerial-perspective frame (`aovSpecPre` / `aovDiffSkyPre` were saved before the mix
        // above scaled them), so the slices sum to the composite by construction; the aerial mix is
        // then applied to every term alike, with the airlight itself as `environment`.
        // `HouseRenderBridgeGPUTests_AOV` proves the sum. `debugTerm` isolation views replace
        // `color` and are not captured (the host never pairs them with a capture).
        bool handed = aovU.handoff != 0u;
        // What of the composite the traced pass will REPLACE this frame: the whole `diffSkyInComposite`
        // (the hand-off flags decide its make-up), of which the outdoor-cube diffuse is always a part,
        // and the window apertures when the flags hand those over too.
        float3 handedAp = ((frameFlags & (kFrameFlagPathOwnsIndirect | kFrameFlagGIOwnsApertures)) != 0u)
                        ? float3(apertureSum) : float3(0.0);
        float3 envShare  = aovEnvDiffuse * baseAttenForAOV;
        float3 handoff   = (handed && !diffSkyLeftOut) ? aovDiffSkyPre : float3(0.0);   // DH-1961 — left out: never in `color`
        float3 tDirect   = directSun + (float3(transmission) - float3(transmissionEnv)) + float3(dirFillSum) + float3(pointSum) + float3(spotSum) + (float3(areaSum) - float3(apertureSum))
                         + (float3(clearcoat) + float3(hotdogCC) - aovCoatEnv) + float3(plushSheenTerm);
        float3 tSpecular = aovSpecPre + aovCoatEnv;
        float3 tEnv      = envShare + float3(transmissionEnv) + float3(apertureSum) - (handed ? envShare + handedAp + float3(leafSkyHanded) : float3(0.0));
        float3 tIndirect = float3(indirect) - aovSpecPre - envShare
                         - (handed ? aovDiffSkyPre - envShare - handedAp - float3(leafSkyHanded) : float3(0.0));
        float w = aovU.blend, t = aovAirT;
        aovStore(aovOut, kAOVDirect,       tDirect   * t, w, gid);
        aovStore(aovOut, kAOVIndirect,     tIndirect * t, w, gid);
        aovStore(aovOut, kAOVEmission,     float3(emission)  * t, w, gid);
        aovStore(aovOut, kAOVEnvironment,  tEnv * t + aovAirlight * (1.0 - t), w, gid);
        aovStore(aovOut, kAOVSpecular,     tSpecular * t, w, gid);
        aovStore(aovOut, kAOVTransmission, float3(0.0), w, gid);
        aovStore(aovOut, kAOVHandoff,      handoff * t, w, gid);
        aovStore(aovOut, kAOVBeauty,       color, w, gid);
    }
    if (!kLightingWhole && specIBLOut.get_width() == outHDR.get_width() && frame.debugTerm == 0u) {
        lightingStore(specIBLOut, half4(half3(float3(specIBLInComposite)), 0.0h), gid);
    }
    if (!kLightingWhole && diffSkyOut.get_width() == outHDR.get_width() && frame.debugTerm == 0u) {
        lightingStore(diffSkyOut, half4(half3(float3(diffSkyInComposite)), 0.0h), gid);
    }

    // Issue #65 — hand the diffuse-lit term to the separable SSS blur. rgb = the
    // diffuse irradiance peeled off above; a = the SSS mask (1 = blur, 0 = leave).
    // Skipped entirely when the scene hasn't opted in (sssStrength == 0), so the
    // binding is an unread dummy and non-SSS scenes pay nothing here.
    if (lf(kLFSSS) && frame.sssStrength > 0.0) {
        lightingStore(sssOut, half4(half3(sssDiffuse), isSSS ? 1.0h : 0.0h), gid);
    }
}

#ifndef ILLUMI_HALF   // (IlluminatoramaLightingHalf.metal compiles this file again for the kernel above alone)
// ── The sun's light, as a kernel of its own (Daydream DH-2010) ───────────────────────────────────────
// How much of the sun reaches each pixel: the shadow map with an edge as wide as its caster is far
// (IlluminatoramaSunPenumbra.h), the contact march and the clouds, term for term what `illumi_lighting` works out for
// itself without it. On its own because a tile GPU sizes every thread for the kernel's widest path: inside the lighting
// kernel the shadow code's mere presence slowed every pixel (DH-1985 found the same of the lamps).
kernel void illumi_sun_light(
    texture2d<half,  access::read>          gNormalRgh      [[texture(1)]],
    depth2d<float,   access::read>          gDepth          [[texture(3)]],
    texture2d<uint,  access::read>          gLayer          [[texture(18)]],
    depth2d_array<float, access::sample>    shadowMap       [[texture(9)]],
    texture2d<float, access::write>         out             [[texture(30)]],
    constant FrameUniforms&                 frame           [[buffer(0)]],
    const device AreaLight*                 areaLights      [[buffer(4)]],
    const device float*                     cloudShadow     [[buffer(11)]],
    const device float*                     farthest        [[buffer(17)]],   // DH-2024
    constant uint&                          farCells        [[buffer(18)]],
    uint2                                   gid             [[thread_position_in_grid]]
) {
    uint2 dims = uint2(out.get_width(), out.get_height());
    if (any(gid >= dims)) return;
    float depth = gDepth.read(gid);
    if (depth >= 0.99999) return;                                      // sky: never read
    half4  nrH = gNormalRgh.read(gid);
    float3 N = octDecode(float2(nrH.rg));
    float2 ndc = (float2(gid) + 0.5) / float2(dims) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 worldPos = worldPosFromDepth(ndc, depth, frame.invViewProjection);
    float3 Ld = normalize(frame.directionalLightDir);
    if ((frame.frameFlags & kFrameFlagLeafFacesViewer) != 0u)
        N = leafNormalToViewer(N, float(nrH.a), frame.diagramParams.w > 0.5 ? frame.invView[2].xyz : frame.cameraWorldPos - worldPos);   // DH-2050
    const bool isHair = lf(kLFHair) && (nrH.a > kHairTagLo && nrH.a < kHairTagHi);
    if (isHair) {
        float3 V = frame.diagramParams.w > 0.5 ? normalize(frame.invView[2].xyz) : normalize(frame.cameraWorldPos - worldPos);
        float3 across = V - N * dot(V, N);
        N = length(across) > 1e-3 ? normalize(across) : N;
    }
    float3 facing = N;
    if (nrH.a >= 1.0h && dot(sunGrazingNormal(gNormalRgh, gid, dims, N, Ld, facing), Ld) > 0.0) N = facing;
    float NdotL = saturate(dot(N, Ld));
    float  lit = 0.0, sharp = 0.0;
    bool   fixedFilter = false;
    if (NdotL > 0.0 || nrH.a < 1.0h || isHair) {
        constexpr sampler shadowSampler(filter::linear, compare_func::less_equal, address::clamp_to_edge);
        // Leaves and blades keep the fixed filter: they have no plane to follow.
        SunDisc disc = { NdotL > 0.0 && nrH.a >= 0.5h ? frame.cascadeSplitsView.w : 0.0, sunDiscTurn(gid), gid, dims, farCells, farthest };
        fixedFilter = disc.angle <= 0.0;
        lit = sunVisibility(shadowMap, shadowSampler, frame, worldPos, N, NdotL, gDepth, disc, sharp);
        if (lf(kLFContact) && frame.contactShadowStrength > 0.0 && lit > 0.0) {
            float3 viewPos = (frame.view * float4(worldPos, 1.0)).xyz;
            float3 LviewN  = normalize((frame.view * float4(Ld, 0.0)).xyz);
            float  occ = illumiContactShadowInline(gDepth, frame, viewPos, LviewN, dims, gid, frame.contactShadowLength,
                                             frame.contactShadowSteps, frame.contactShadowThickness, NdotL);
            lit *= saturate(1.0 - frame.contactShadowStrength * occ);
        }
        if (lit > 0.0) lit *= illumiCloudSunTransmittance(cloudShadow, worldPos, Ld);
        // DH-2115 — less what the glass keeps, for what stands in a room.
        if (lit > 0.0 && (frame.frameFlags & kFrameFlagSunThroughPanes) != 0u && gLayer.read(gid).r != 0xFFFFFFFFu)
            lit *= illumiSunThroughPanes(areaLights, frame.areaLightCount, worldPos + N * 2e-3, Ld);
    }
    // 1 = the fixed filter's own (leaves, blades), which the averaging leaves alone; an edge the disc found sharp stops short of it (DH-2144).
    out.write(float4(lit, fixedFilter ? 1.0 : min(sharp, 0.99), 0.0, 0.0), gid);
}

// ── The windows in a room's smooth surfaces, as a kernel of their own (Daydream DH-2138) ────────────
// `windowReflection` for each pixel of the tiles that hold such a surface, and how much of it that surface shows; term
// for term what `illumi_lighting` works out for itself off the tile lists. rgb = the windows' radiance, a = the share of the
// room's own reflection they take the place of; both still to be scaled by the grid's share, which only that kernel knows.
kernel void illumi_window_mirror(
    texture2d<half,  access::read>          gAlbedoMet      [[texture(0)]],
    texture2d<half,  access::read>          gNormalRgh      [[texture(1)]],
    texture2d<half,  access::read>          gEmission       [[texture(2)]],
    depth2d<float,   access::read>          gDepth          [[texture(3)]],
    texturecube<half, access::sample>       irradianceCube  [[texture(7)]],
    texturecube<half, access::sample>       prefilteredCube [[texture(8)]],
    texture2d<half,  access::sample>        dfgLUT          [[texture(10)]],
    texture2d<half,  access::write>         out             [[texture(11)]],
    texture2d<uint,  access::read>          gLayer          [[texture(18)]],
    texture2d<half,  access::read>          gMaterial       [[texture(21)]],
    texture2d<uint,  access::read>          gMaterialLayer  [[texture(26)]],
    constant FrameUniforms&                 frame           [[buffer(0)]],
    const device float4*                    layerInstances  [[buffer(2)]],
    const device AreaLight*                 areaLights      [[buffer(4)]],
    constant LiveGIGrid&                    liveGI          [[buffer(14)]],
    const device LiveGIProbe*               liveGIProbes    [[buffer(15)]],
    const device uint*                      tileList        [[buffer(17)]],
    constant float4*                        leafCrowns      [[buffer(20)]],
    uint2                                   tileSlot        [[threadgroup_position_in_grid]],
    uint2                                   inTile          [[thread_position_in_threadgroup]]
) {
    uint t = tileList[tileSlot.x], w = gNormalRgh.get_width(), h = gNormalRgh.get_height();
    uint2 gid = uint2(t & 0xFFFFu, t >> 16u) * kLightTileSize + inTile;
    if (gid.x >= w || gid.y >= h) return;
    half4 result = half4(0.0h);
    const float depth = gDepth.read(gid);
    const half4 nrH = gNormalRgh.read(gid);
    const uint layer = gLayer.read(gid).r;
    if (leafCrowns[1].z > 0.0 && depth < 0.99999 && nrH.a >= 0.5h && layer != 0xFFFFFFFFu && (layer & frame.interiorMask) != 0u) {
        const uint frameFlags = frame.frameFlags & kLightingFlagMask;
        const half4 amH = gAlbedoMet.read(gid), emH = gEmission.read(gid);
        const float roughness = max(0.045, float(nrH.b));
        const float3 N = octDecode(float2(nrH.rg));
        float2 ndc = (float2(gid) + 0.5) / float2(w, h) * 2.0 - 1.0;
        ndc.y = -ndc.y;
        const float3 P = worldPosFromDepth(ndc, depth, frame.invViewProjection);
        const float3 V = frame.diagramParams.w > 0.5 ? normalize(frame.invView[2].xyz) : normalize(frame.cameraWorldPos - P);
        // The surface's layers, as `illumi_lighting` reads them.
        MaterialLayers ml = illumiMaterialLayersNone();
        const bool layeredCoat = kLightingDFGLUTEnabled && (frameFlags & kFrameFlagLayeredCoat) != 0u;
        if ((frameFlags & (kFrameFlagLayeredSpecular | kFrameFlagThinFilm | kFrameFlagTranslucency)) != 0u || layeredCoat)
            ml = illumiMaterialLayersAt(layerInstances, illumiMaterialLayerSlot(gMaterialLayer.read(gid).r), 0xFFFFFFFFu);
        if ((frameFlags & kFrameFlagLayeredSpecular) == 0u) ml.spec = false;
        float ccW = 0.0, ccR = 0.08;
        if (layeredCoat) {
            ccW = emH.a > 0.001h ? float(emH.a) : float(ml.coat);
            ccR = ml.any ? float(ml.coatRoughness) : 0.08;
            if (!ml.any && frame.extendedGBuffer != 0.0) { float r = float(gMaterial.read(gid).a); if (r > 0.0) ccR = r; }
            ccR = max(ccR, 0.02);
        }
        const bool inCoat = ccW > 0.001 && liveGI.params.w > 0.5;
        const float winR = inCoat ? ccR : roughness;
        float shine = 0.0;
        if (winR < 0.6) {
            float NdotV = saturate(dot(N, V));
            if (inCoat) {
                if ((frameFlags & kFrameFlagNormalFootprint) != 0u) NdotV = footprintReflectionNdotV(gNormalRgh, gDepth, gid, w, h, depth, N, V);
                constexpr sampler lutSampler(filter::linear, address::clamp_to_edge);
                shine = saturate(ccW) * saturate(layeredEnvSpecular(float3(illumiCoatF0(ml)), float2(dfgLUT.sample(lutSampler, float2(NdotV, ccR)).xy)).x);
            } else {
                LayeredEnergy le = layeredOff();
                le.dielectricF0 = real3(ccW > 0.001 ? illumiDielectricF0UnderCoat(ml, ccW) : illumiDielectricF0(ml));
                const float3 F0 = layeredBaseF0(le, float3(amH.rgb), illumiUnpackMetallic(amH.a));
                shine = max(F0.x, max(F0.y, F0.z)) + pow(1.0 - NdotV, 5.0);
            }
        }
        const float k = (1.0 - smoothstep(0.4f, 0.6f, winR)) * smoothstep(0.03f, 0.045f, shine);
        if (k > 0.0) {
            const float4 win = windowReflection(areaLights, frame.areaLightCount, layer, P, N, reflect(-V, N), winR,
                                                winR * (float(max(frame.iblPrefilteredMipCount, 1u)) - 1.0), leafCrowns, frame, gDepth, gid,
                                                frame.directionalLightColor, normalize(frame.directionalLightDir), liveGIProbes, liveGI,
                                                prefilteredCube, irradianceCube);
            result = half4(half3(win.rgb * k), half((1.0 - win.a) * k));
        }
    }
    out.write(result, gid);
}

/// The farthest caster in each `kSunFarCell`² cell of one cascade (Daydream DH-2024): the greatest depth stored there.
kernel void illumi_sun_farthest(
    depth2d_array<float, access::sample>    shadowMap       [[texture(9)]],
    device float*                           farthest        [[buffer(17)]],
    constant uint&                          farCells        [[buffer(18)]],
    constant uint&                          cascade         [[buffer(19)]],
    uint2                                   cell            [[threadgroup_position_in_grid]],
    uint2                                   part            [[thread_position_in_threadgroup]],
    uint                                    index           [[thread_index_in_threadgroup]],
    threadgroup atomic_uint&                most            [[threadgroup(0)]]
) {
    // A threadgroup of 8×8 to a cell, four gathers to a thread: one thread to a cell reads its 256 one after another, and
    // three cascades of that took 2 ms.
    if (index == 0u) atomic_store_explicit(&most, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float  texel = 1.0 / float(shadowMap.get_width());
    float2 at = float2(cell * kSunFarCell + part * 4u);
    float4 d = max(max(shadowMap.gather(s, (at + float2(1.0, 1.0)) * texel, cascade), shadowMap.gather(s, (at + float2(3.0, 1.0)) * texel, cascade)),
                   max(shadowMap.gather(s, (at + float2(1.0, 3.0)) * texel, cascade), shadowMap.gather(s, (at + float2(3.0, 3.0)) * texel, cascade)));
    // Depths are 0…1, where a float's bits sort as the number does.
    atomic_fetch_max_explicit(&most, as_type<uint>(max(max(d.x, d.y), max(d.z, d.w))), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index == 0u) farthest[(cascade * farCells + cell.y) * farCells + cell.x] = as_type<float>(atomic_load_explicit(&most, memory_order_relaxed));
}

/// Averages each pixel's 4×4 neighbourhood of the sun's light, every turn of the taps once: along one surface only, and
/// leaving the sharp edges (`g`) as they are.
kernel void illumi_sun_light_smooth(
    depth2d<float,   access::read>          gDepth          [[texture(3)]],
    texture2d<float, access::sample>        in              [[texture(29)]],
    texture2d<float, access::write>         out             [[texture(30)]],
    constant FrameUniforms&                 frame           [[buffer(0)]],
    uint2                                   gid             [[thread_position_in_grid]]
) {
    int2 dims = int2(out.get_width(), out.get_height());
    if (any(int2(gid) >= dims)) return;
    float  depth = gDepth.read(gid);
    if (depth >= 0.99999) return;
    float2 here = in.read(gid).rg;
    float  own = here.r;
    // Where all sixteen hold the same light (open ground in the sun, every face turned from it) their average is that light: four reads
    // find that out, for the 36 below (Daydream DH-2142).
    constexpr sampler s4(coord::pixel, address::clamp_to_edge, filter::nearest);
    float2 at = float2(gid);
    bool even = here.g >= 1.0 || (all(in.gather(s4, at + float2(-1.0, -1.0)) == own) && all(in.gather(s4, at + float2(1.0, -1.0)) == own)
             && all(in.gather(s4, at + float2(-1.0, 1.0)) == own) && all(in.gather(s4, at + float2(1.0, 1.0)) == own));
    if (!even) {
        // Device depth is linear across the screen on a plane, so its slope is the surface's.
        int2 p = int2(gid);
        float l = gDepth.read(uint2(max(p.x - 1, 0), p.y)), r = gDepth.read(uint2(min(p.x + 1, dims.x - 1), p.y));
        float u = gDepth.read(uint2(p.x, max(p.y - 1, 0))), d = gDepth.read(uint2(p.x, min(p.y + 1, dims.y - 1)));
        float2 slope = float2(abs(r - depth) < abs(depth - l) ? r - depth : depth - l, abs(d - depth) < abs(depth - u) ? d - depth : depth - u);
        // A wall seen through a gap in leaves has only leaves beside it: the jump to them is no slope (a plane within a degree of edge-on
        // moves 3 % nearer a pixel), and taken for one it let their sunlight onto the wall as white dots (Daydream DH-2152).
        slope = select(slope, float2(0.0), abs(slope) > (1.0 - depth) * 0.03);
        float  tolerance = (1.0 - depth) * 0.004 + (abs(slope.x) + abs(slope.y)) * 0.5;
        // Whether the edge is sharp is each pixel's guess from its own few taps, and in a wide one some guess wrong: those kept their
        // own light and stood in it as rows of dots (DH-2144). So the pixels of the surface that see an edge at all vote.
        float  sum = 0.0, weight = 0.0, all16 = 0.0, count = 0.0, sharp = 0.0, votes = 0.0;
        for (int y = -2; y < 2; ++y)
            for (int x = -2; x < 2; ++x) {
                int2 q = p + int2(x, y);
                if (any(q < 0) || any(q >= dims)) continue;
                float2 s = in.read(uint2(q)).rg;
                float on = float(abs(gDepth.read(uint2(q)) - depth - dot(slope, float2(x, y))) < tolerance && s.g < 1.0);
                float k = (1.0 - s.g) * on, v = on * float(s.r > 0.0 && s.r < 1.0);
                sum += s.r * k; weight += k;
                all16 += s.r * on; count += on;
                sharp += s.g * v; votes += v;
            }
        const float wide = votes > 0.0 ? 1.0 - smoothstep(0.5, 0.8, sharp / votes) : 0.0;
        if (weight > 0.0) own = mix(sum / weight, here.r, here.g);
        if (count > 0.0) own = mix(own, all16 / count, wide);
    }
    out.write(float4(own), gid);
}
#endif

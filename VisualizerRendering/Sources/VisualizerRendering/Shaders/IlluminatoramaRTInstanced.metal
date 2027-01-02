#include <metal_stdlib>
#include <metal_raytracing>
// The ONE secondary-ray surface shader (mirror structs, RNG, scatter-cone policy,
// surface-cache read, and `shadeSecondarySurface`), shared with the AAA glass pass
// in IlluminatoramaGlassRT.metal. A GI bounce and a glossy reflection ray are
// secondary rays like any other — they shade their hits with the same body, so a
// term added for one path cannot go missing on the other. Nothing declared there
// may be re-declared here.
#include "IlluminatoramaSecondary.h"
#include "IlluminatoramaRadianceCache.h"
// DH-1014 — the layered BSDF's weights, so the traced diffuse / reflection replace the deferred
// terms by the same numbers those terms carry (`layeredRTWeights`, kPathFlagLayered*).
#include "IlluminatoramaBSDF.h"
// Daydream DH-1304 — the per-term AOV set (slice indices + the capture's frame parameters).
#include "IlluminatoramaAOV.h"
// Signack S5 (DH-1461) — the thin-sheet transmittance a path vertex crosses (`kPathFlagThinTransmission`).
#include "IlluminatoramaLeafOptics.h"
#include "IlluminatoramaPathGuide.h"
using namespace metal;
using namespace raytracing;

// ── ILLUMINATORAMA INSTANCED RAY TRACING (TLAS) ──────────────────────────────
//
// The TLAS variant of `illumi_rt_lighting`. Where the room path traces a single
// world-space triangle soup (one primitive AS, rebuilt whenever anything
// moves), this traces an INSTANCE acceleration structure: per-mesh BLAS built
// once in object space, a TLAS of per-instance transforms refit each frame.
// That removes the per-frame CPU vertex transform + geometry-AS rebuild, so RT
// generalises to ANIMATED extracted scenes cheaply.
//
// At a hit the intersector returns `instance_id` (→ per-instance albedo +
// normal matrix + the instance's slot in the concatenated object-normal
// buffer) and `primitive_id` (→ the triangle within that mesh). The world
// geometric normal is `normalize(normalMatrix · objNormal[triBase+prim])`.

struct RTInstUniforms {
    float4x4 invViewProjection;
    // 1 ⇒ `diffSky` holds the deferred composite's diffuse SKY share and the traced GI,
    // whose misses are the sky, REPLACES it (was `_pad0` — same 4 bytes, stride unchanged).
    float3 cameraWorldPos;   uint giReplacesDiffuseSky;
    float3 sunDir;           float sunSoftnessRad;
    float3 sunColor;         float giStrength;
    float3 skyAmbient;       float specStrength;
    uint  width;   uint height;
    uint  shadowRays; uint giRays;
    uint  frameSeed;  float rayTMin;  float maxGIDist;
    // DH-0896 — 1 ⇒ `specIBL` holds the deferred composite's specular-IBL share and a
    // reflection HIT replaces it (was the `_pad1` slot — same 4 bytes, stride unchanged).
    uint  reflReplacesIBL;
    float reflStrength; float reflMaxDist; float reflRoughnessCutoff;
    uint  reflRays;  uint reflEnabled;
    // Surface cache (P1c): read cached multi-bounce radiance at GI/reflection
    // hits when enabled. A TLAS hit's (instance_id, primitive_id) resolves to a
    // GLOBAL soup triangle via `soupTriBase[instance_id] + primitive_id`, which
    // indexes the same per-triangle card buffers the soup path uses.
    uint  surfCacheEnabled;
    uint  surfTileSize; uint surfTilesPerRow; uint surfAtlasW; uint surfAtlasH;
    uint  surfTriCount;   // bound for soupTriBase[iid]+prim — OOB skips the read
    // Debug isolation (DebugTerm.surfaceCacheGI). When 1, the kernel writes ONLY
    // the surface-cache-derived term (GI + reflection cache reads), REPLACING the
    // lit composite, so a moving object's stale-vs-fresh cache is pixel-obvious
    // (the cache contribution is otherwise a weak secondary term — see the
    // surface-cache-incremental-invalidation design note).
    uint  debugSurfCacheGI;
    // Curve primitives (#60 item 7): TLAS instance ids >= curveInstanceBase are
    // curve sets (id - base = index into the RTCurveSetData buffer). Unread by
    // the base (curve-free) pipeline variant.
    uint  curveInstanceBase;
    uint  curveSetCount;
    // Debug isolation (DebugTerm.surfaceCacheVariance, Phase 5 / B0). When 1,
    // REPLACES the composite with the per-texel cache variance (E[L²] − μ²)
    // sampled at GI/reflection cache hits — a heatmap of how converged the cache
    // is. Converged surfaces read dark; freshly-reset / cold cards read bright.
    // The signal B1's à-trous denoiser targets. TLAS path only (like term 8).
    uint  debugSurfCacheVar;
    // Phase 5 / A (streaming) — residency feedback. When 1, a GI/reflection cache
    // hit marks `cardRequested[hitCard] = 1` (the working-set signal A1's residency
    // pass keys off). Marks the HIT card, not the viewing pixel's surface (a
    // directly-viewed surface samples its NEIGHBOURS' caches, never its own). Plain
    // store — races are benign (every writer writes 1). Default 0 ⇒ zero cost.
    uint  surfFeedbackEnabled;
    // ── Secondary-hit shading parity with the deferred pass ──────────────────
    // A GI / reflection hit used to be shaded by a strictly poorer model than the
    // same surface one pixel away: the instance's MEAN albedo (no texture tap, so
    // a plank floor and a tiled wall each collapsed to one colour), a flat
    // exterior-strength `albedo * skyAmbient` fill, no local lights and no
    // emission at all. These feed the SHARED `SecondaryShadeParams` — see
    // IlluminatoramaSecondary.h — so this path and the AAA glass pass shade a hit
    // with one body. All default to off/neutral: a host that sets none of them
    // renders exactly as before, except for the texture tap.
    float skyIntensity;         // scales the irradiance cube (== iblIntensity)
    uint  interiorMask;         // interior day-light separation (0 = off)
    float interiorIBLUp;
    float interiorIBLSide;
    float interiorAmbient;
    uint  albedoAtlasEnabled;   // 1 ⇒ objUV (buffer 15) + albedoAtlas (texture 7) live
    uint  objUVCount;           // bound of objUV in float2 entries
    uint  pointLightCount;      // local lights at buffers 16 / 17
    uint  spotLightCount;
    // ── C1: who computes the sun's DIRECT term ───────────────────────────────
    // 0 ⇒ the DEFERRED lighting pass already shaded the sun at this pixel, so this
    // kernel must NOT shade it again. This pass is ADDITIVE on top of a complete
    // deferred frame (`outHDR.write(prev.rgb + …)` at the bottom), and the frame
    // graph does not suppress deferred lighting when RT is on — it only picks
    // WHICH RT pass runs. With this at 0 and `giStrength`/`reflStrength` also 0,
    // this kernel adds EXACTLY zero and an RT-on frame is bit-identical to an
    // RT-off one. That property is the gate; see `IlluminatoramaRenderer
    // .RTSunOwnership`.
    // 1 ⇒ the host handed the sun to RT (deferred directional + cascades forced
    // off), and the soft-disc penumbra below is the only sun in the frame.
    uint  directSunEnabled;
    // ── C3: which TLAS instances stop a TRANSPORT ray ────────────────────────
    // Mask for shadow + GI rays. 0x01 = opaque; 0x04 = "invisible occluder" — a
    // slab that is real to LIGHT but never drawn (Daydream's lighting-only
    // `ceilshadow.*` ceilings over a roofless dollhouse). Without 0x04 a GI ray
    // leaving an interior surface through the open top hits nothing and returns
    // FULL SKY, flooding the room with the exact patio light the ceiling exists
    // to stop. Camera-visible rays (glass refraction, and the glossy reflections
    // below) deliberately do NOT carry 0x04 — an undrawn slab must not appear in
    // the picture. Host default 0x05.
    uint  transportRayMask;
    // ── DH-0653 surface-cache instruments (were _padIrr0/_padIrr1 — same bytes) ──
    // `surfStatsEnabled` 1 ⇒ every GI / reflection TRIANGLE hit adds itself to
    // `surfHitStats` (buffer 19): [0..3] GI cached / fallback / noCard / reshade,
    // [4..7] the same for reflections. Set only while the stats sidecar is.
    // `debugSurfCacheCharts` 1 ⇒ DebugTerm.surfaceCacheCharts: REPLACE the composite
    // with the PRIMARY surface's card, one hashed colour per card.
    // DH-0872 — scotopic (Purkinje) night desaturation for the GI sky-MISS sample
    // only (see the miss branch below). Mirrors `FrameUniforms.scotopicDesaturation`
    // / `IlluminatoramaRenderer.scotopicDesaturation`; 0 (day, the default) ⇒ the
    // branch below never runs ⇒ byte-identical. Repurposes `_padIrr2` — same 4
    // bytes, stride unchanged; still aligns the float4 cluster below.
    uint  surfStatsEnabled; uint debugSurfCacheCharts; float scotopicDesaturation;
    // ── Interior irradiance bands (mirror of FrameUniforms.interiorIrr*) ─────
    // A GI bounce or reflection landing on an interior ceiling must see the
    // FLOOR's bounce, not the outdoor cube's lawn — same fix, same values, as
    // the deferred pass. xyz = irradiance, `interiorIrrUp.w` = blend weight
    // (0 = the exact cube sample — the default, byte-identical).
    float4 interiorIrrUp;
    float4 interiorIrrSide;
    float4 interiorIrrDown;
    // Per-room band level (S3.5 Stage E) — mirror of FrameUniforms.interiorRoomGain*.
    // Carried here so a room seen THROUGH a pane is scaled like the room beside it.
    float4 interiorRoomGain[8];
    float4 interiorRoomGainMeta;
    // Daydream DH-0887 — the GI directions' progressive index: +1 per TLAS lighting dispatch,
    // CONTIGUOUS (unlike `frameSeed`, which the glass pass also advances). Ray `g` of a dispatch is
    // point `giProgressiveIndex·giRays + g` of the pixel's own Owen-scrambled Sobol sequence.
    uint  giProgressiveIndex;
    // Daydream DH-0715 — the traced-origin snap's depth-ULP reach (`illumiSnapToVisibleSurface`;
    // 0 ⇒ off). Was `_padProg0` — same 4 bytes, stride unchanged.
    float surfaceSnapULPs;
    // Daydream DH-0989 / DH-0642 — the PATH-TRACED GI lane (see `illumiPathTraceIncoming`).
    // `pathBounces` > 0 ⇒ each GI ray is a whole path of up to that many bounces that owns the
    // pixel's ENTIRE diffuse indirect (the deferred pass hands its sky + bands + ambient + portal
    // share over in `diffSky`, `kFrameFlagPathOwnsIndirect`). 0 ⇒ the one-bounce estimator, exactly
    // as before. `pathClamp` caps one path's luminance (0 ⇒ no clamp). Were `_padProg1/_padProg2`.
    uint pathBounces; float pathClamp;
    // Daydream DH-1011 — how a path vertex samples its LIGHTS (`kPathFlag*` below). 0 ⇒ the
    // DH-0989 estimator exactly (byte-identical): apertures an exact partition with the cosine
    // continuation (a continuation through a portal is dropped), lamps an unshadowed deterministic
    // sum, every area emitter traced with `areaShadowRays` white-noise rays.
    uint pathFlags;
    // Daydream DH-1293 — the lamps' NEAR FIELD at path vertices (never the primary, whose lamps the
    // deferred pass owns). `pathLampMinDist` (m, INSTRUMENT, biased by construction): the 1/d²
    // falloff is floored at this distance; negative ⇒ no lamp light at all closer than |it|. `pathLampSourceRadius` (m): a finite source — the
    // falloff becomes 1/(d² + r²), the on-axis law of a luminous DISC of radius r (a can's aperture,
    // a shade's opening), combined with the light's own `softRadius` by max. Both 0 ⇒ the shipped
    // point-source law exactly (byte-identical). Were `_padPath0/_padPath1`.
    float pathLampMinDist; float pathLampSourceRadius;
    // Daydream DH-1344 — the path lane's RADIANCE CACHE cell size (m): > 0 ⇒ this frame BUILDS it (full paths
    // write, nothing reads), < 0 ⇒ this frame USES it (paths read from their second bounce, nothing writes);
    // 0 ⇒ off (byte-identical). Was `_padPath2`.
    float radCacheCell;
    // Daydream DH-1308 — the glossy vertices' roughness FLOOR (`kPathFlagGlossyVertices`): every GGX lobe
    // met past the primary is at least this rough (path regularisation — biased on purpose, a lever).
    // Every path vertex here is reached through the primary's DIFFUSE integral, so a glossy vertex is
    // always a caustic path (camera → diffuse → glossy → light); a near-mirror lobe aimed at a small
    // light (the sun, a bulb) is the classic firefly. 0 ⇒ the material's own roughness (the 0.045
    // G-buffer floor still applies). Three pads keep the 16-byte tail.
    float pathGlossyMinRoughness;
    // Daydream DH-1395 — the scale on a lamp's angular radius when a GLOSSY vertex evaluates its lobe toward
    // it (`pathGlossyEvalSource`): 1 ⇒ the lamp's own size (physical), 0 ⇒ a point (the DH-1308 original,
    // which fills a polished kitchen with fireflies). Was `_padGlossy0`.
    float pathGlossyLampSize;
    // Daydream DH-1395 — a roughness floor (perceptual; α = r²) applied ONLY when a glossy lobe is evaluated toward a
    // LAMP (not to lobe sampling, not to the sun or the windows, which MIS already bounds): path regularisation of the
    // caustic camera → diffuse → glossy → lamp. 0 ⇒ the material's own. Was `_padGlossy1`.
    float pathGlossyLampMinRoughness;
    uint  layerInstanceCount;   // DH-1300 — raster instances in `layerInstances` (TLAS ids below it are raster slots); was _padGlossy2
    // Daydream DH-0539 — 1 ⇒ the glossy reflection is NOT added into the HDR here: it goes (minus the sky it
    // replaces) to `rtSpecular` for the specular denoise chain (IlluminatoramaSpecDenoise.metal). 0 ⇒ the raw
    // add below, exactly as before (byte-identical).
    uint  specDenoise;
    // Daydream DH-0952 — the snap probe's gate (`illumiSnapToVisibleSurface`'s gated overload): skipped where the
    // G-buffer normal's y ≤ `surfaceSnapMinUpY` and 4 depth ULPs span less than `surfaceSnapClearance` (metres).
    // `surfaceSnapMinUpY` < −1 ⇒ always probe (byte-identical).
    float surfaceSnapMinUpY;
    float surfaceSnapClearance;
    // Daydream DH-0952 — the reflection's sampling (`rtReflSampling`): bit 0 progressive Sobol cone, bits 8–15
    // the frame stride (see the reflection block). 0 ⇒ byte-identical.
    uint  reflSampling;
    // 1 ⇒ the host has given up on this frame (`abortCommittedFrame`); written by the CPU while the GPU runs.
    uint  abortRequested;
    // Daydream DH-2049 — τ/ρ of a leaf whose FAR face this lane traces as well (0 ⇒ off, byte-identical).
    float leafFarRatio;
    // DH-1326 — log2 of a cache BUILD frame's tile stride. Was `pathFlags` bits 20–21, but DH-1961 took bit 21 for
    // `kPathFlagDiffSkyLeftOut`: every export's build read a stride of 4 and filled its cache from a quarter of the paths.
    uint  cacheBuildStrideLog;
    uint  leafFacesViewer;   // DH-2050 — bits: 1 a leaf shades with the face the viewer sees · 2 its traced reflection brings the sky · 4 its N·V is held to the blades' own · 8 widest gloss (as 1 alone)
    float reflNoiseTarget;   // DH-2072 — > 0 ⇒ noisy blocks trace up to `kReflAdaptiveMaxRays` reflection rays
    uint  pathPrimaryLobe;   // DH-2076 — 1 ⇒ a rough matte primary weighs each path by its own direction (`pathPrimaryEON`)
    uint  thinFarTraced;     // DH-2110 — 1 ⇒ a thin sheet's far face is traced as well (`thinSheetFarTraced`)
    uint  pathNetLog;        // DH-2119 — k + 1 ⇒ a still of 2^k paths a pixel shares its nets between pixels (`illumiSobolScreen2D`); 0 ⇒ off
    uint  reflSharpGathers;  // light samples at what a sharp reflection hits (`rtReflSharpGathers`)
};

/// A path's 2-D sample: the pixel's own sequence, or (DH-2119) its share of one sequence laid over the screen.
static inline float2 pathSobol2D(uint netLog, uint index, uint2 gid, uint salt) {
    return netLog == 0u ? illumiSobolOwen2DShuffled(index, illumiPixelSeed(gid, salt))
                        : illumiSobolScreen2D(index, netLog - 1u, gid, salt);
}

/// DH-1011 — `RTInstUniforms.pathFlags` bits.
/// `kPathFlagLightSampling`: (1) the aperture estimator and the cosine continuation are COMBINED
/// by multiple importance sampling (power heuristic) instead of partitioning the hemisphere — a
/// continuation that leaves through a portal is kept, weighted, rather than dropped; (2) the area
/// EMITTERS (light strips, skylight lenses) at a vertex are reduced to ONE pick ∝ their unshadowed
/// contribution and ONE Sobol shadow ray, instead of `areaShadowRays` white-noise rays each.
/// `kPathFlagLocalShadows`: the lamps / cans / sconces / pendants that cast a shadow in the
/// deferred pass (`castsShadow`) get one at a path vertex too — joined into the same single pick,
/// so a vertex traces ONE light ray however many fixtures the room holds. Unshadowed lights
/// (bounce fills, string lights) stay unshadowed, as they are in the deferred pass.
/// `kPathFlagDebugPrimaryLocal`: an INSTRUMENT — the path returns only the local-light NEE at
/// the primary (whose lamps the deferred pass normally owns), so the traced lamp visibility can be
/// checked against the shadow maps on open floor. Never set by a host.
#define kPathFlagLightSampling     1u
#define kPathFlagLocalShadows      2u
/// DH-1295 — `kPathFlagLampBulbs`: each lamp's own `bulbRadius` floors its `1/d²` at path
/// vertices (`pathLampAtten`) — a luminous sphere of that radius, exact outside the glass. A light
/// with `bulbRadius` 0 keeps the point law. Off ⇒ every lamp a point (the shipped-before law).
#define kPathFlagLampBulbs         4u
#define kPathFlagDebugPrimaryLocal 128u
/// Daydream DH-1320 — `kPathFlagOneBounceHitFill` (`IlluminatoramaRenderer.rtGIHitFill`): the
/// ONE-BOUNCE estimator only (never set with `pathBounces` > 0). An uncached GI hit takes the full
/// secondary fill estimate as its own incoming indirect — the stand-in a non-resident cache card
/// already falls back to — instead of none, because the receiving pixel no longer carries the
/// room fill that used to stand in for it.
#define kPathFlagOneBounceHitFill 1024u
/// INSTRUMENT: a continuation that hits an emissive surface adds nothing — the share of a still's
/// noise the glowing shades are, measured by its absence. Never set by a host.
#define kPathFlagDebugNoEmissionHits 64u
/// INSTRUMENTS for the noise budget by light source (never set by a host): drop one source class
/// from the path at its vertices — 32 the local lights (lamps + area emitters), 16 the sun, 8 the
/// window apertures (both the aperture sample and a continuation that leaves through a portal).
#define kPathFlagDebugNoLocal     32u
#define kPathFlagDebugNoSun       16u
#define kPathFlagDebugNoApertures 8u
/// DH-1308 INSTRUMENT: glossy vertices never pick a glossy lobe (their diffuse share alone). Never set by a host.
#define kPathFlagDebugGlossyDiffuseOnly 4096u
/// Daydream DH-2021 — the reflection's GGX lobe, its weights divided by the split-sum reflectance
/// the pixel multiplies by afterwards. Drawing rays evenly in a cone of 1.2 α put half of them within 0.85 α of the mirror
/// direction where GGX's median is near 2 α. The per-ray weight matters as much as the shape: at grazing the far rays
/// reflect several times what the near ones do (Fresnel at their own half-angle), and they are the ones that see the
/// windows; the same lobe averaged flat left floors and ceilings a quarter too dark.
static inline PathGlossyLobe reflLobe(float3 V, float3 N, float3 F0, float roughness,
                                      texture2d<half, access::sample> dfgLUT) {
    constexpr sampler ls(filter::linear, address::clamp_to_edge);
    float2 ab = float2(dfgLUT.sample(ls, float2(saturate(dot(N, V)), roughness)).rg);
    PathGlossyLobe b = pathGlossyLobe(N, V, F0, roughness, float3(1.0), float4(ab, 0.0, 0.0));
    b.scale = 1.0 / max(F0 * ab.x + ab.y, float3(1e-3));
    return b;
}

/// Daydream DH-2053 — a bump's normal, turned back towards the surface's own (`Ng`) just far enough that the view's
/// mirror direction leaves the surface. A floor's joint seen low has a far wall whose mirror ray points INTO the floor:
/// no such reflection exists, and tracing it lit the joints with whatever lay behind the boards. The rule and the
/// closed form are Cycles' (`ensure_valid_specular_reflection`).
static inline float3 reflNormalClearingSurface(float3 Ng, float3 V, float3 N) {
    const float Iz = dot(V, Ng);
    if (Iz <= 1e-4) return N;
    const float clear = min(0.9 * Iz, 0.01);
    if (dot(Ng, 2.0 * dot(N, V) * N - V) >= clear) return N;
    float3 X = N - dot(N, Ng) * Ng;
    const float xl = length(X);
    if (xl < 1e-5) return Ng;
    X /= xl;
    const float Ix = dot(V, X);
    const float a = max(Ix * Ix + Iz * Iz, 1e-8), b = 2.0 * (a + Iz * clear), c = (clear + Iz) * (clear + Iz);
    const float s = sqrt(max(b * b - 4.0 * a * c, 0.0));
    const float nz2 = saturate(0.25 * (Ix < 0.0 ? b + s : b - s) / a);
    return sqrt(1.0 - nz2) * X + sqrt(nz2) * Ng;
}

/// One ray of that lobe and its weight. The split-sum table the pixel multiplies by was baked with the Schlick-GGX image-
/// lighting shadowing (k = α/2), which loses a fifth of a satin surface's grazing reflectance against the exact Smith
/// term Cycles uses (0.071 for 0.087 on a ceiling at N·V 0.38). The ray's own weight carries the exact, height-correlated
/// term over that table, so the product is the exact reflectance.
static inline float3 reflLobeSample(PathGlossyLobe b, float2 xi, thread float3& dir) {
    float pdf = 0.0;
    float3 w = pathGlossySample(b, xi, dir, pdf);
    float NdotL = dot(b.N, dir);
    if (NdotL <= 0.0) return float3(0.0);
    float a2 = b.alpha * b.alpha;
    float lv = 0.5 * (sqrt(1.0 + a2 * (1.0 / (b.NdotV * b.NdotV) - 1.0)) - 1.0);
    float ll = 0.5 * (sqrt(1.0 + a2 * (1.0 / max(NdotL * NdotL, 1e-8) - 1.0)) - 1.0);
    return w / max(layeredSmithG_IBL(b.NdotV, NdotL, b.roughness), 1e-6) / (1.0 + lv + ll);
}

/// Daydream DH-2070 — the same ray on a GRAINED surface (wood, brushed metal; amount `A` along `grainT`): the lobe is wide
/// along the grain, α(1 + A), and tight across it, α(1 − 0.7 A), as the direct highlight (`brdf`) and Cycles have it. The
/// round lobe caught too much of the window beside a table top. Visible normals, Heitz 2018; exact correlated masking.
static inline float3 reflLobeSampleGrained(PathGlossyLobe b, float A, float3 grainT, float2 xi, thread float3& dir) {
    const float3 T = normalize(grainT - dot(grainT, b.N) * b.N), B = cross(b.N, T);
    const float at = max(b.alpha * (1.0 + A), 1e-3), ab = max(b.alpha * (1.0 - 0.7 * A), 1e-3);
    const float3 v = float3(dot(b.wo, T), dot(b.wo, B), b.NdotV);
    const float3 vh = normalize(float3(at * v.x, ab * v.y, v.z));
    const float l2 = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = l2 > 1e-12 ? float3(-vh.y, vh.x, 0.0) / sqrt(l2) : float3(1.0, 0.0, 0.0), t2 = cross(vh, t1);
    const float rad = sqrt(xi.x), phi = 2.0 * M_PI_F * xi.y, s = 0.5 * (1.0 + vh.z);
    const float p1 = rad * cos(phi), p2 = mix(sqrt(max(0.0, 1.0 - p1 * p1)), rad * sin(phi), s);
    const float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    const float3 h = normalize(float3(at * nh.x, ab * nh.y, max(1e-6, nh.z)));
    const float VdotH = dot(v, h);
    const float3 l = 2.0 * VdotH * h - v;
    dir = l.x * T + l.y * B + l.z * b.N;
    if (l.z <= 0.0 || VdotH <= 0.0) return float3(0.0);
    const float lv = 0.5 * (sqrt(1.0 + (at * at * v.x * v.x + ab * ab * v.y * v.y) / (v.z * v.z)) - 1.0);
    const float ll = 0.5 * (sqrt(1.0 + (at * at * l.x * l.x + ab * ab * l.y * l.y) / max(l.z * l.z, 1e-8)) - 1.0);
    const float m = 1.0 - saturate(VdotH), m2 = m * m;
    return b.scale * (b.F0 + (1.0 - b.F0) * (m2 * m2 * m)) * ((1.0 + lv) / (1.0 + lv + ll));
}

/// Daydream DH-2194 — what the exact, height-correlated Smith shadowing (Cycles') lets through over the quick form the lobe and its
/// table carry (k = alpha / 2). Lit or seen low, the quick form loses 15-40 % of a semi-gloss surface's mirrored light.
static inline float pathExactShadowing(PathGlossyLobe b, float3 wi) {
    const float nl = max(dot(b.N, wi), 1e-4), a2 = b.alpha * b.alpha;
    const float lv = 0.5 * (sqrt(1.0 + a2 * (1.0 / (b.NdotV * b.NdotV) - 1.0)) - 1.0);
    const float ll = 0.5 * (sqrt(1.0 + a2 * (1.0 / (nl * nl) - 1.0)) - 1.0);
    return 1.0 / (max(layeredSmithG_IBL(b.NdotV, nl, b.roughness), 1e-6) * (1.0 + lv + ll));
}

/// Daydream DH-2020 — the SUN's highlight on a surface seen in a reflection: its specular and coat lobes toward the
/// sun's disc, × the sun's irradiance, unshadowed. A reflected surface was shaded matte, so a table never showed the sun
/// glinting off the window frame it mirrors (0.41 of Cycles at that end). The lobes are the path vertices' own.
/// `minAlpha` floors them (a mirror-like hit is a dot few rays find).
/// `Ld` is the sun's middle with `rho` = half its softness, or one POINT of its disc with `rho` = 0.
static inline float3 reflHitSunGloss(SecondaryHit h, float3 wo, float3 A, constant RTInstUniforms& u, SecondaryScene sec,
                                     texture2d<half, access::sample> dfgLUT, float minAlpha, float3 Ld, float rho) {
    const float nl = dot(h.N, Ld);
    const float2 mr = secondaryMaterial(h.instanceID, sec.insts);
    if (nl <= 0.0 || mr.x < 0.0 || all(u.sunColor <= 0.0) || thinSheetRatioFromLane(sec.insts[h.instanceID].nrm2.w) > 0.0)
        return float3(0.0);
    constexpr sampler ls(filter::linear, address::clamp_to_edge);
    const float NdotV = saturate(dot(h.N, wo)), rB = max(max(0.045, u.pathGlossyMinRoughness), mr.y);
    const MaterialLayers ml = illumiMaterialLayersAt(sec.layerInsts, h.instanceID, sec.layerCount);
    const float2 cc = secondaryCoat(h.instanceID, sec.insts);
    const float3 F0 = mix(cc.x > 0.0 ? illumiDielectricF0UnderCoat(ml, cc.x) : illumiDielectricF0(ml), saturate(A), mr.x);
    float3 under = float3(1.0), f = float3(0.0); float pdf;
    if (cc.x > 0.0) {
        const float rC = max(max(0.045, u.pathGlossyMinRoughness), cc.y);
        const float4 lutC = float4(dfgLUT.sample(ls, float2(NdotV, rC)));
        const float3 cF0 = float3(illumiCoatF0(ml));
        under = (1.0 - saturate(cc.x * layeredEnvSpecular(cF0, lutC.xy).x)) * mix(float3(1.0), illumiCoatColor(ml), saturate(cc.x));
        const PathGlossyLobe lc = pathGlossyLobe(h.N, wo, cF0, rC, float3(cc.x), lutC);
        f = pathGlossyEvalSource(lc, Ld, rho, minAlpha, pdf) * pathExactShadowing(lc, Ld);
    }
    const float4 lutB = float4(dfgLUT.sample(ls, float2(NdotV, rB)));
    const PathGlossyLobe lb = pathGlossyLobe(h.N, wo, F0, rB, under, lutB);
    f += pathGlossyEvalSource(lb, Ld, rho, minAlpha, pdf) * pathExactShadowing(lb, Ld);
    return f * u.sunColor * nl;
}

/// Daydream DH-2198 — how many points of the sun a reflected glint's shadow is tested at. A varnish mirroring a polished
/// floor mirroring the sun through gaps in a tree is bright and rarely lit: one ray each made a white dot of every find.
static inline uint reflGlintShadowRays(float3 seen, float3 sun, uint rays) {
    const float3 Y = float3(0.2126, 0.7152, 0.0722);
    return rays == 0u ? 0u : max(rays, uint(clamp(dot(seen, Y) / max(0.02 * dot(sun, Y), 1e-6), 1.0, 8.0)));   // by its strength
}

/// Daydream DH-2055 — a MATTE path vertex that sends back as much light as the real surface does. Without glossy vertices
/// a bounce is Lambert × base colour, and what the varnish, the polish or the paint's own gloss reflects is lost: a dark
/// polished floor returns 0.25 of the light, not its colour's 0.20, and a room lit by its floor came out dim. Returns the
/// layered stack's total reflectance over the base colour (coat + gloss + the diffuse beneath, whose EON factor is
/// `eon`), the glossy vertex's own layer weights, scattered evenly: right in amount, not in direction, and no new noise.
#define kPathFlagMatteTotal (1u << 20)
static inline float3 pathStackOverLambert(SecondaryHit h, float3 dir, float3 A, float3 eon, SecondaryScene sec,
                                          texture2d<half, access::sample> dfgLUT, thread float3& shine) {
    const float2 mr = secondaryMaterial(h.instanceID, sec.insts);
    shine = float3(0.0);                            // how much of the sum is gloss (x A already in it)
    if (mr.x < 0.0) return eon;
    constexpr sampler ls(filter::linear, address::clamp_to_edge);
    const float NdotV = saturate(-dot(h.N, dir));
    const MaterialLayers ml = illumiMaterialLayersAt(sec.layerInsts, h.instanceID, sec.layerCount);
    const float2 cc = secondaryCoat(h.instanceID, sec.insts);
    const float ccS = max(cc.x, 0.0);
    const float3 F0 = mix(ccS > 0.0 ? illumiDielectricF0UnderCoat(ml, ccS) : illumiDielectricF0(ml), A, mr.x);
    const float3 Es = saturate(layeredEnvSpecular(F0, float2(dfgLUT.sample(ls, float2(NdotV, max(0.045, mr.y))).xy)));
    float Ec = 0.0; float3 under = float3(1.0);
    if (ccS > 0.0) {
        Ec = saturate(ccS * layeredEnvSpecular(float3(illumiCoatF0(ml)), float2(dfgLUT.sample(ls, float2(NdotV, max(0.045, cc.y))).xy)).x);
        under = (1.0 - Ec) * mix(float3(1.0), illumiCoatColor(ml), saturate(ccS));
    }
    const float3 diff = under * (1.0 - mr.x) * (1.0 - Es) * illumiCoatDarkening(ml, A, ccS) * eon * A;
    const float3 total = min(diff + under * Es + Ec, 1.0);
    shine = total - min(diff, 1.0);
    return total / max(A, 1e-3);
}

/// DH-1308 INSTRUMENT: an independent estimator of the same vertex BSDF — no lobe pick, no VNDF: a cosine
/// continuation weighted by the WHOLE stack, Wd·A + π·(f_spec + f_coat). Its window (aperture) NEE is the whole
/// stack too; its sun and lamp NEE keep only the diffuse share, so it is a valid cross-check only with those
/// off (16 | 32). Never set by a host.
#define kPathFlagDebugGlossyBrute 8192u
/// Signack S5 (Daydream DH-1461 / DH-1361) — thin-sheet transmission at path vertices (see the vertex loop).
#define kPathFlagThinTransmission 32768u
/// Daydream DH-1326 — `cacheBuildStrideLog`: log2 of a radiance-cache BUILD frame's pixel stride
/// (`rtPathRadianceCacheBuildStride`). On a build frame only one 16×16 tile in 2^n walks (a per-tile hash rotated
/// by `giProgressiveIndex`), so the cache's full walks spread over cheaper frames. 0 ⇒ every pixel (byte-identical).

// ── Curve primitives (#60 item 7) ────────────────────────────────────────────
// `kRTCurvesEnabled` specializes the kernel for a TLAS that contains curve
// BLAS instances (round Catmull-Rom). The base variant (constant undefined →
// false) keeps the original triangle-only intersector contract — curve-free
// scenes run the exact code they always did.
constant bool kRTCurvesEnabledFC [[function_constant(30)]];
constant bool kRTCurvesEnabled = is_function_constant_defined(kRTCurvesEnabledFC) && kRTCurvesEnabledFC;
// Daydream DH-1304 — the per-term AOV capture (IlluminatoramaAOV.h). Defined and true ONLY in the
// capture variants the host builds while `aovCaptureEnabled`; undefined everywhere else ⇒ every
// tagging line below is dead code and the kernel — the path tracer included — is byte-for-byte
// the one it always was. Composes with `kRTCurvesEnabled` (four variants at most).
constant bool kRTAOVEnabledFC [[function_constant(31)]];
constant bool kRTAOVEnabled = is_function_constant_defined(kRTAOVEnabledFC) && kRTAOVEnabledFC;
constant bool kRTBands = !kRTAOVEnabled;   // DH-2125 — a still's frame is lit in bands of rows (the AOV capture owns the slot)
// Daydream DH-1879 — TRACE-FIRST. On an Apple7 GPU (no RT hardware) the intersector walks the BVH in
// software, and how fast it walks is set by how many threads stay resident to hide its fetches. This
// kernel's state compiles to 384 threads per threadgroup against 768–1024 for a lean trace, and a bench
// at that occupancy traced the same rays ~2× slower (docs/research/engine-2026-12). So the path lane's
// FIRST continuation — the one ray per GI sample whose origin and direction are fixed before any shading —
// is traced by `illumi_rt_trace_first` (lean) and read back here as a hit record. Defined and true only in
// the variant the host builds for it; undefined ⇒ this kernel is the one it always was.
constant bool kRTTraceFirstFC [[function_constant(32)]];
constant bool kRTTraceFirst = is_function_constant_defined(kRTTraceFirstFC) && kRTTraceFirstFC;
// DH-1879 step 2 — the WAVEFRONT path lane: `illumi_path_wf_*` walk every GI path before this kernel runs (the
// shading in one kernel, every ray in lean ones) and this variant reads each path's radiance (buffer 29) and the
// snapped origin (buffer 30) instead of walking.
constant bool kRTPathWavefrontFC [[function_constant(33)]];
constant bool kRTPathWavefront = is_function_constant_defined(kRTPathWavefrontFC) && kRTPathWavefrontFC;
// Daydream DH-2183 — the light at what a reflection shows is left to the wavefront too: this variant writes each such path
// down (`ReflPathReq`), and `illumi_refl_wf_*` walk them and add what they find to the reflection. With no path walk left
// in it the kernel needs far less state, so more of its rays are in flight.
constant bool kRTReflPathsFC [[function_constant(34)]];
/// DH-2186 — the wavefront's shade kernel on a frame that FILLS the radiance cache: its vertices cast `glossSunAimed`. A variant,
/// because the code alone slowed every other frame by 5-18 % with hardly a ray cast.
constant bool kRTPathSunCastFC [[function_constant(48)]];
constant bool kRTPathSunCast = is_function_constant_defined(kRTPathSunCastFC) && kRTPathSunCastFC;
constant bool kRTReflPaths = is_function_constant_defined(kRTReflPathsFC) && kRTReflPathsFC;
constant bool kRTPreOrigin = kRTTraceFirst || kRTPathWavefront;

/// DH-1879 — one pre-traced ray. `t` < 0 ⇒ it met nothing; otherwise exactly the closest hit's fields.
struct RTPreHit { float t; uint inst; uint prim; float b0; float b1; };

/// DH-1879 — the fields of an intersection result the path lane reads, so a pre-traced hit and an inline
/// trace are the same value downstream.
struct PathRes {
    intersection_type type;
    float distance;
    uint instance_id;
    uint primitive_id;
    float2 triangle_barycentric_coord;
};
template <typename R>
static inline PathRes pathResOf(thread const R& r) {
    PathRes o;
    o.type = r.type; o.distance = r.distance;
    o.instance_id = r.instance_id; o.primitive_id = r.primitive_id;
    o.triangle_barycentric_coord = r.type == intersection_type::triangle ? r.triangle_barycentric_coord : float2(0.0);
    return o;
}
static inline PathRes pathResOf(RTPreHit h) {
    PathRes o;
    o.type = h.t < 0.0 ? intersection_type::none : intersection_type::triangle;
    o.distance = h.t; o.instance_id = h.inst; o.primitive_id = h.prim;
    o.triangle_barycentric_coord = float2(h.b0, h.b1);
    return o;
}

/// DH-1304 — add this frame's share of one term into its running mean (the deferred pass wrote
/// the mean's deferred share with the same weight this frame, so `+= v·w` keeps the mean exact).
static inline void aovAdd(texture2d_array<float, access::read_write> aov, uint slice, float3 v, float w, uint2 gid) {
    aov.write(float4(aov.read(gid, slice).rgb + v * w, 1.0), gid, slice);
}

// Mirror of the Swift `RTCurveSetData` (112 B). m0..m3 = the set's
// object→world matrix columns; meta.x = the set's first segment index into the
// pooled segment buffer.
struct RTCurveSetData {
    float4 m0; float4 m1; float4 m2; float4 m3;
    float4 albedoRoughness;   // xyz albedo, w roughness
    float4 emissionPad;       // xyz emission
    uint4  meta;              // x = segment base
};

// Catmull-Rom point at t for one curve segment (Metal's RT convention: the
// segment spans P1..P2; P0/P3 steer the tangents — uniform CR, tension 0.5).
static inline float3 crPoint(float3 p0, float3 p1, float3 p2, float3 p3, float t) {
    float t2 = t * t, t3 = t2 * t;
    return 0.5 * ((2.0 * p1)
                  + (-p0 + p2) * t
                  + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                  + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

// World normal of a round-curve hit: the exact radial direction from the
// curve axis at the hit parameter to the hit point (rigid set transforms —
// the registry's contract — keep this exact under the instance matrix).
static inline float3 curveHitNormal(uint setIdx, uint prim, float t,
                                    float3 hitP,             // world
                                    const device RTCurveSetData* curveSets,
                                    const device packed_float3* curvePts,
                                    const device uint* curveSegs) {
    RTCurveSetData cs = curveSets[setIdx];
    uint i0 = curveSegs[cs.meta.x + prim];
    float3 p0 = float3(curvePts[i0 + 0u]), p1 = float3(curvePts[i0 + 1u]);
    float3 p2 = float3(curvePts[i0 + 2u]), p3 = float3(curvePts[i0 + 3u]);
    float3 axisObj = crPoint(p0, p1, p2, p3, t);
    float4x4 M = float4x4(cs.m0, cs.m1, cs.m2, cs.m3);
    float3 axisW = (M * float4(axisObj, 1.0)).xyz;
    float3 n = hitP - axisW;
    float nl = length(n);
    return nl > 1e-8 ? n / nl : float3(0.0, 1.0, 0.0);
}

// `SurfCard`, `PrimUV`, `RTInstanceData` and `sampleSurfCacheIndirectRT` are the shared
// mirror structs / cache read — see IlluminatoramaSecondary.h.

// Phase 5 / B0 — variance readout for the cache-variance debug term. Same
// card/UV addressing as sampleSurfCacheIndirectRT, but returns the texel's tracked
// variance E[L²] − μ² (μ² from the stored RGB luminance, E[L²] from the atlas
// .w channel the update kernel now EMAs). Only sampled when the variance debug
// term is on, so it adds no cost to the normal composite.
static inline float sampleSurfCacheVarRT(
    texture2d<float, access::sample> atlas, uint prim, float2 bary,
    const device uint* triCard, const device float4* triUVa,
    const device float4* triUVc,
    const device void* primData,
    const device float4* cardRect, uint atlasW, uint atlasH)
{
    uint card = triCard[prim];
    float4 rect = cardRect[card];
    float2 uvA, uvB, uvC;
    if (primData != nullptr) {
        const device PrimUV* pd = (const device PrimUV*)primData;
        uvA = pd->uvA; uvB = pd->uvB; uvC = pd->uvC;
    } else {
        float4 a = triUVa[prim], c = triUVc[prim];
        uvA = a.xy; uvB = a.zw; uvC = c.xy;
    }
    float w0 = 1.0 - bary.x - bary.y;
    float2 uv = saturate(w0 * uvA + bary.x * uvB + bary.y * uvC);
    float2 inset = 0.5 / max(float2(1.0), rect.zw);
    uv = clamp(uv, inset, 1.0 - inset);
    float2 px = rect.xy + uv * rect.zw;
    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    float4 t = atlas.sample(samp, px / float2(atlasW, atlasH));
    float mu = dot(t.rgb, float3(0.2126, 0.7152, 0.0722));
    return max(0.0, t.a - mu * mu);   // E[L²] − μ²
}

// DH-0653 — hit/miss counter slots in `surfHitStats` (GI slots; reflection = +4).
// Every column is shaded by `shadeSecondarySurface`; they differ only in the indirect term (DH-0622).
#define SURF_STAT_CACHED   0u   // resident card → its atlas indirect term
#define SURF_STAT_FALLBACK 1u   // known card, not resident → the fill estimate stands in for the read
#define SURF_STAT_NOCARD   2u   // cache on, triangle has no card → shaded as uncached
#define SURF_STAT_RESHADE  3u   // cache off → shaded as uncached
static inline void surfStat(device atomic_uint* s, uint enabled, uint slot) {
    if (enabled != 0u) atomic_fetch_add_explicit(&s[slot], 1u, memory_order_relaxed);
}

// DH-0653 — chart-assignment overlay colour. One stable hashed hue per card index,
// so two neighbouring cards differ in hue AND brightness and a coplanar chart reads
// as one flat patch. A NON-resident card (budget streaming) keeps its hue but drops
// to near-black, so residency is visible on the same picture.
static inline float3 surfChartColour(uint card, bool resident) {
    uint h = pcgHash(card * 2654435761u + 0x9E3779B9u);
    float hue = float(h & 0xFFFFu) / 65535.0;
    float sat = 0.55 + 0.40 * float((h >> 16) & 0xFFu) / 255.0;
    float val = (resident ? 0.50 : 0.08) + (resident ? 0.45 : 0.04) * float((h >> 24) & 0xFFu) / 255.0;
    float3 k = saturate(abs(fract(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return val * mix(float3(1.0), k, sat);
}

// The RNG (`pcgHash`/`rnd`), the sampling bases (`onb`/`cosineSample`/`coneSample`)
// and `dirToEquirectUV` are shared — see IlluminatoramaSecondary.h. Only the two
// G-buffer decoders below are specific to this deferred kernel.
static inline float3 octDecode(float2 e) {
    e = e * 2.0 - 1.0; float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) { float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0); n.xy = (1.0 - abs(n.yx)) * s; }
    return normalize(n);
}
static inline float3 worldPosFromDepth(float2 ndcXY, float depth, float4x4 invVP) {
    float4 w = invVP * float4(ndcXY, depth, 1.0); return w.xyz / w.w;
}

// ── This kernel's two secondary-ray parameterisations ────────────────────────
//
// Both call the SAME `shadeSecondarySurface`; they differ only in which terms
// they ask for, which is the whole reason that function takes a params block.

/// FULL outgoing radiance at a hit — emission, textured albedo, sky IBL + ambient
/// with the interior split, local lights, direct sun. Used by the GLOSSY
/// REFLECTION path, because a specular reflection REPLACES what the eye would
/// otherwise see at that pixel, and by both surface-cache fallbacks, because a
/// resident card returns full radiance and a non-resident one must not be darker
/// than the card that was evicted.
static inline SecondaryShadeParams fullRadianceParams(constant RTInstUniforms& u) {
    SecondaryShadeParams p;
    p.sunDir = u.sunDir;
    // A HARD shadow ray at a secondary hit, not a cone: this kernel's own budget
    // is one reflection ray per pixel by default, and softening the sun at the
    // reflected hit on top of that would spend the sample budget on penumbra noise
    // instead of on the reflection. (`coneSample` with theta 0 returns the
    // direction unchanged, so this is exactly the single hard ray the path traced
    // before.) The PRIMARY surface still gets `u.shadowRays` soft rays above.
    p.sunSoftnessRad = 0.0;
    p.sunColor = u.sunColor;
    p.skyIntensity = u.skyIntensity;
    p.skyAmbient = u.skyAmbient;
    p.shadowRays = 1u;
    p.interiorMask = u.interiorMask;
    p.interiorIBLUp = u.interiorIBLUp; p.interiorIBLSide = u.interiorIBLSide;
    p.interiorAmbient = u.interiorAmbient;
    p.interiorRoomGains = &u.interiorRoomGain[0];
    p.interiorRoomGainEnabled = u.interiorRoomGainMeta.x;
    p.diffuseRoughnessOn = (u.pathFlags & kPathFlagDiffuseRoughness) != 0u ? 1.0 : 0.0;   // DH-1301
    p.interiorIrrUp = u.interiorIrrUp.xyz;     p.interiorIrrW = u.interiorIrrUp.w;
    p.interiorIrrSide = u.interiorIrrSide.xyz;
    p.interiorIrrDown = u.interiorIrrDown.xyz;
    p.albedoAtlasEnabled = u.albedoAtlasEnabled;
    p.objUVCount = u.objUVCount;
    p.pointLightCount = u.pointLightCount;
    p.spotLightCount = u.spotLightCount;
    // DH-0718 — the window portals (area lights), carried in the room-gain meta's spare
    // lanes (y = count, z = shadow rays per portal) so the uniform layout is unchanged.
    // 0 ⇒ none, the pre-DH-0718 behaviour.
    p.areaLightCount = uint(max(0.0, u.interiorRoomGainMeta.y));
    p.areaShadowRays = uint(max(0.0, u.interiorRoomGainMeta.z));
    // C3 — a secondary hit found by this kernel is on a TRANSPORT path, so its own
    // sun shadow ray honours invisible occluders too. Without this a GI bounce that
    // lands on a floor under a lighting-only ceiling would come back full-sunlit and
    // put the light straight back that the transport mask on the bounce ray removed.
    p.occluderMask = u.transportRayMask;
    p.sunShadowProven = 0u;            // DH-1588 — set per hit by the caller (`illumiSunCascadeProvesShadow`)
    return p;
}

/// A hit found by a GI BOUNCE. Same body, two terms suppressed by zeroing their
/// params: the sky IBL and the ambient supplement. A GI bounce supplies INCOMING
/// radiance for the receiving surface's diffuse integral, and that surface already
/// carries its own IBL + ambient from the deferred pass — folding them in again at
/// the bounce would double-count the sky. Emission, texture, local lights and the
/// sun are all kept, because none of them is represented anywhere else.
static inline SecondaryShadeParams giBounceParams(constant RTInstUniforms& u) {
    SecondaryShadeParams p = fullRadianceParams(u);
    p.skyIntensity = 0.0;               // no sky IBL at a GI bounce …
    p.skyAmbient = float3(0.0);         // … and no ambient supplement (double count)
    return p;
}

// ── THE PATH-TRACED GI LANE (DH-0989; the DH-0642 reference is the same code at a deep budget) ──
//
// Returns an estimate of (1/π)·∫ L_in cosθ dω at the primary point — the same quantity the
// one-bounce loop's cosine-sampled mean estimates, so the caller's `× albedo` is unchanged. Unlike
// that loop it is the WHOLE diffuse indirect: no interior bands, no ambient supplement, no
// "sunlit-room stand-in" in the portals — every one of those was a stand-in for light this walks.
//
// Per vertex v (T = product of the albedos met so far; T = 1 at the primary):
//   • next-event estimation, v ≥ 1 only (the deferred pass shades the primary's sun and lamps):
//     the sun through its cone (one shadow ray) and the local lights (the shared unshadowed fill);
//   • next-event estimation through ONE window aperture, every vertex including the primary:
//     the frame's area lights are, in this host, the house's window/skylight PORTALS — rectangles
//     over real openings. One is picked ∝ its unshadowed form factor × level (DH-0951 item 2: one
//     ray per vertex instead of one per portal), a point is drawn on it, and a single ray is traced
//     THROUGH it: blocked short of the portal ⇒ 0; past it ⇒ the sky, or the shaded outdoor hit,
//     along that exact direction (not the portal's fitted constant colour) × the pane;
//   • a cosine-sampled continuation. A continuation that leaves THROUGH a portal (crosses its
//     rectangle on the emitting side before any hit) is DROPPED: those directions belong to the
//     aperture estimator above. The two are a partition of the hemisphere, so nothing is counted
//     twice and nothing is lost — no MIS weights needed. Any other miss is the sky.
// Russian roulette from the third vertex; every random number is a padded, Owen-scrambled Sobol
// dimension pair (DH-0951 item 1), so a still's frames stratify every bounce, not just the first.
//
// DH-1011 (`pathFlags`, see `kPathFlag*`) — what changes when the host asks for light sampling:
//   • the aperture estimator and the continuation are no longer a partition. BOTH strategies cover
//     the portal's solid angle and each is weighted by the power heuristic against the other's
//     density there: the aperture sample by p_L² / (p_L² + p_B²), a continuation that crosses a
//     portal (first, before any hit) by p_B² / (p_B² + p_L²), where p_L = P(pick that portal at
//     this vertex) · d² / (A cosθ_L) and p_B = cosθ / π. The weights sum to one for every
//     direction, so the integrand — and therefore the converged mean — is the partition's; only
//     the variance moves: the area sample is a poor density near grazing (the wall the window is
//     cut into, a floor right under the sill) and for sky radiance that varies across the
//     opening, and the continuation covers exactly that. The crossing continuation reads the same
//     radiance the aperture sample does (the sky or the shaded outdoor hit along the ray, × the
//     pane) and ends there, as the aperture sample does.
//   • because the continuation now covers every portal direction, the aperture PICK no longer has
//     to: it is restricted to the portals of the vertex's own room (`pathPortalWeightAt`; the
//     primary's room comes from one short bracketing ray). A portal left out has p_L = 0 there and
//     its light arrives through the continuation at weight 1 — unbiased by construction. The
//     partition could not do this: a portal outside the pick was light it simply lost.
//   • the vertex's local emitters — area emitters always, and with `kPathFlagLocalShadows` every
//     point / spot light too — are ONE estimator: one light picked ∝ its own unshadowed
//     contribution at this vertex (power × distance falloff × cone × N·L for a lamp, form factor ×
//     range window for a rect — the exact quantity the deterministic sum adds), one Sobol shadow ray
//     to it. Picking ∝ the unshadowed term means an unoccluded vertex's estimate EQUALS the sum (up
//     to the lights' chroma spread), so the only variance left is visibility's — and the ray count
//     is one however many fixtures the room holds.
constant uint kPathDimsPerVertex = 4u;
// DH-1011's dimensions live under their own salt so a flag-off path draws EXACTLY the numbers it
// always did (byte-identical): .x of the first pair picks the local light, the second pair is the
// point on a picked rect.
constant uint kPathLightDimsPerVertex = 2u;
// A lamp shadow ray stops this short of the light — the FIXTURE CLEARANCE. Every cone this host
// emits sits INSIDE its own fixture: a bulb in a shade over a lamp base, a sconce's source in its
// cylinder, a can's apex 10 cm under the ceiling. The cones are authored wider than the
// housings' geometric openings (a sconce throws a 110° fan out of a short tube), and the deferred
// pass never sees the housing (most of these cones get no shadow slice; the rest store back faces
// behind a near plane). A ray that stopped 3 cm short found the housing: measured on the Debug
// Tester's many-lights bay, the traced visibility of the sconces' own wall fans was ~0 and of a
// table lamp's floor pool 0.40. 25 cm clears every shipped housing (a shade's radius, a sconce's
// half-height, a can's well) and still leaves the furniture a lamp stands on or hangs over — a
// nightstand top half a metre under its bulb, a dining table under a pendant — as the occluders.
constant float kPathLampShadowGap = 0.25;
// The one-pick's per-vertex weight cache (thread memory), in lights.
constant uint kPathLightCache = 64u;
constant uint kPathPortalCache = 32u;   // per-vertex aperture-weight cache (thread memory)

// Daydream DH-0952 INSTRUMENTS (`IlluminatoramaRenderer.rtTLASAblationFlags`, OR'd into `pathFlags`; never set by a
// host). Each removes one piece of the one-bounce pass's per-pixel work so the pass timer attributes its milliseconds:
// the sun shadow ray at every GI / reflection hit (the hit is lit as if unoccluded), the GI hit's whole shading (the
// ray is traced, the hit adds nothing), the reflection hit's shading, and GI rays cut at 4 m (what the long rays —
// out of the windows into the yard — cost). The picture is wrong under every one of them, by design.
#define kRTAblateHitSunRay     (1u << 24)
#define kRTAblateGIHitShade    (1u << 25)
#define kRTAblateReflHitShade  (1u << 26)
#define kRTAblateGIShortRays   (1u << 27)
// Daydream DH-1932 — the traced reflection keeps its full strength at an object's foot (no AO specular occlusion);
// `IlluminatoramaRenderer.rtTracedReflectionSpecularOcclusion == false`.
#define kPathFlagNoReflSpecOcclusion (1u << 28)
/// Daydream DH-1949 — weight the traced REFLECTION by the split-sum environment BRDF (`layeredEnvSpecular` of the
/// DFG LUT at the surface's roughness), the weight of the deferred specular IBL it replaces. Clear ⇒ plain Schlick
/// at the macro N·V, which ignores the masking-shadowing a rough lobe loses at grazing: on a roughness-0.9 ceiling
/// seen at N·V ≈ 0.15 it weighs the reflection ~0.47 where the lobe's true albedo is ~0.08, and the export's rough
/// surfaces read 0.3–0.5 st over Cycles. (`rtReflectionSplitSumWeight`, engine default off.)
#define kPathFlagReflSplitSum (1u << 30)
/// Daydream DH-1953 — a traced reflection ray that MISSES the scene carries the sky along its direction and replaces
/// the deferred specular stand-in there, as a hit does. Clear ⇒ a miss leaves the stand-in (indoors: the fitted
/// room-average bands), which is what a ray out through a window showed in place of the bright sky.
/// (`rtReflectionSkyOnMiss`, engine default off.)
#define kPathFlagReflSkyOnMiss (1u << 29)
/// Daydream DH-1965 — a traced reflection reads the radiance cache at its hit for EVERY lobe, a mirror's included
/// (the pre-DH-1965 picture). Clear ⇒ only a lobe at least one cell wide at the hit reads it.
/// (`rtReflectionCacheReadsSharpLobes`, A/B lever, default off.)
#define kPathFlagReflCacheAllLobes (1u << 23)
// DH-1961 — the deferred pass left the diffuse hand-off out of the frame (`kFrameFlagDiffSkyLeftOut`).
#define kPathFlagDiffSkyLeftOut (1u << 21)
static inline float3 illumiRTReflectionFresnel(uint pathFlags, float3 F0, float NdotV, float roughness,
                                               texture2d<half, access::sample> dfgLUT) {
    if ((pathFlags & kPathFlagReflSplitSum) != 0u) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        return layeredEnvSpecular(F0, float2(dfgLUT.sample(s, float2(NdotV, roughness)).rg));
    }
    return F0 + (float3(1.0) - F0) * pow(1.0 - NdotV, 5.0);
}

// ── Daydream DH-1588 — the sun cascades PROVE a hit's shadow; the TLAS answers everywhere else ─────────
// The sun shadow ray at every GI / reflection hit was ~112 ms of the ~300 ms settled refine on a software-RT
// GPU (M1 Max), and almost all of it is the fixed cost of one incoherent TLAS descent per ray: splitting the
// ray into a near and a far segment (the same boolean) cost +80 ms, and an occlusion-only intersector
// (no triangle data, triangle-only geometry) measured the same as the shared one. So the lever is fewer
// rays, not cheaper ones. Most of those hits are inside a room whose sun is stopped by a wall or the roof
// metres before it, which the sun's own shadow cascades (rendered every frame for the deferred pass) can
// state with a texture read.
//
// The cascades are only a PROOF of shadow, never the answer: a hit is skipped (sun term 0) only when
//   • it projects inside a cascade with a 3-texel border, depth inside (0, 1),
//   • its normal faces the sun by at least `minNdotL` (a grazing receiver's own slope would eat the margin),
//   • every one of the 3×3 texels around it holds a caster at least `margin` nearer the sun than the hit,
//     margin = marginMetres + slopeTexels · texel · (1 + tan θ) — the receiver's own surface, a contact
//     corner and a caster that ends inside the hit's texel all fail it.
// Anything else traces the TLAS ray exactly as before, so a lit hit, a penumbra and a hit outside the
// cascades are unchanged. The only way the proof differs from the ray is a caster the RASTER has and the
// TLAS does not (Daydream: Signack foliage, lawn tiles, tree crowns are raster-only — the TLAS carries
// proxies; lamps go the other way and only ever make the proof fail) or a gap narrower than a texel.
// `audit` 1 = the INSTRUMENT: prove, then trace anyway (the picture is the shipped one) and count
// [0] hits asked · [1] proven · [2] proven but the ray found no occluder — the proof's false-shadow rate.
struct RTSunCascadeCull {
    float4x4 vp[3];
    uint  enabled;  uint  mapSize;  float marginMetres;  float slopeTexels;
    uint  audit;    float minNdotL; uint  _pad0;         uint  _pad1;
};

static inline bool illumiSunCascadeProvesShadow(depth2d_array<float, access::read> map,
                                                constant RTSunCascadeCull& cc,
                                                float3 P, float3 N, float3 Ld)
{
    float nl = dot(N, Ld);
    if (nl < cc.minNdotL) return false;
    float tanT = sqrt(max(0.0, 1.0 - nl * nl)) / nl;
    float texNDC = 2.0 / float(cc.mapSize);
    for (uint c = 0u; c < 3u; ++c) {
        float4x4 vp = cc.vp[c];
        float3 ndc = (vp * float4(P, 1.0)).xyz;   // orthographic: w = 1
        if (any(abs(ndc.xy) > 1.0 - 3.0 * texNDC) || ndc.z <= 0.0 || ndc.z >= 1.0) continue;
        float texelWorld = 2.0 / max(length(float3(vp[0][0], vp[1][0], vp[2][0])), 1e-6) / float(cc.mapSize);
        float zPerMetre = length(float3(vp[0][2], vp[1][2], vp[2][2]));
        float margin = (cc.marginMetres + cc.slopeTexels * texelWorld * (1.0 + tanT)) * zPerMetre;
        float zr = ndc.z - margin;
        if (zr <= 0.0) return false;
        int2 t = int2(float2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5) * float(cc.mapSize));
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                if (!(map.read(uint2(t + int2(dx, dy)), c) < zr)) return false;
        return true;
    }
    return false;
}

/// The per-hit decision: 1 ⇒ `SecondaryShadeParams.sunShadowProven` (skip the sun ray). Under `audit` the
/// proof is checked against a traced ray and counted, and 0 is returned so the picture is the shipped one.
template <typename Isect>
static inline uint illumiHitSunProven(thread Isect& isect, instance_acceleration_structure accel,
                                      depth2d_array<float, access::read> map, constant RTSunCascadeCull& cc,
                                      device atomic_uint* stats, float3 P, float3 N, float3 Ld, uint mask)
{
    if (cc.enabled == 0u || dot(N, Ld) <= 0.0) return 0u;
    bool proven = illumiSunCascadeProvesShadow(map, cc, P, N, Ld);
    if (cc.audit == 0u) return proven ? 1u : 0u;
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    if (proven) {
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        isect.accept_any_intersection(true);
        ray sr; sr.origin = P + N * 2e-3; sr.direction = Ld; sr.min_distance = 2e-3; sr.max_distance = 1e4;
        if (isect.intersect(sr, accel, mask).type == intersection_type::none)
            atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);
        isect.accept_any_intersection(false);
    }
    return 0u;
}
static inline float pathLuma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// ── Daydream DH-1344 — a world-space RADIANCE CACHE for the path lane (a still's) ───────────────────
// In a pale room most of a wall's light has bounced four or more times (measured: Oak Credenza Hall's
// alcove — 34 % of its light within 3 bounces), so one path is a long random walk and the per-pixel
// estimate is spiky; filtered, that is the mottle. A hashed grid of `radCacheCell`-sized cells, kept apart
// by the surface's dominant normal axis, holds the mean light LEAVING each patch of surface.
//   BUILD frames (`radCacheCell` > 0, held out of the still's accumulation by the app): full paths, each
//   writing at its first `kRCMaxWriteVertex` hits the light it then found leaving that hit (its suffix).
//   USE frames (< 0): a path ends at the first hit whose cell holds `kRCMinCount` samples — from the second
//   bounce on, or the first when it is far (`kRCFirstMinCells`) — adding the cell's mean.
// The read sits at the hit, BEFORE its albedo and its Russian roulette, because the mean already includes
// both: read after the roulette (with the throughput from before its 1/q), every cached value came out q×
// dark — −0.17 st at 8 build frames, −1.9 st when reads fed writes. Cleared with the GI history.
// Measured on Oak Credenza Hall, Maximum: level vs a 256-path reference ±0.01 st; alcove mottle 1.78 →
// 1.26 %; 160 → 135 s (32 frames) or 97 s (16). (SHaRC — NVIDIA's hashed radiance cache — is the same idea.)
constant uint kRCMinVertex = 2u;      // first path vertex that always may read the cache
// Only the first hits write: a deep hit has spent most of the bounce budget, so its suffix is a shorter
// walk than the one a shallow reader replaces. Only those are recorded, too — three entries per thread,
// not one per bounce: the record arrays live in every path thread, cache on or off.
constant uint kRCMaxWriteVertex = 3u;
constant uint kRCMaxVerts = kRCMaxWriteVertex;   // vertices recorded per path
// The first bounce reads too when its hit is at least this many cells away, so the cell's averaging
// cannot reach back to the shaded point (a corner's darkening stays traced): raw noise 9.6 → 8.5 %.
constant float kRCFirstMinCells = 4.0;

// `rcHash` / `rcKey` / `rcFind` / `rcLeaving` and the table constants: IlluminatoramaRadianceCache.h (the
// glass pass reads the same cache).

/// Distance along (o, d) to area light `al`'s rectangle when the ray leaves its EMITTING side
/// through it (the side whose receivers it lights), or −1.
static inline float pathPortalCrossing(RTAreaLight al, float3 o, float3 d) {
    if (al.isAperture <= 0.5) return -1.0;               // an emitter, not an opening
    float3 nL = cross(al.ex, al.ey);
    float  nLlen = length(nL);
    if (nLlen < 1e-8) return -1.0;
    nL /= nLlen;
    float side = dot(nL, o - al.center);
    if (al.twoSided <= 0.5 && side <= 0.0) return -1.0;   // behind a one-sided portal
    float denom = dot(d, nL);
    if (abs(denom) < 1e-6) return -1.0;
    float t = -side / denom;
    if (t <= 1e-4) return -1.0;
    float3 q = o + d * t - al.center;
    float u = dot(q, al.ex) / max(dot(al.ex, al.ex), 1e-12);
    float v = dot(q, al.ey) / max(dot(al.ey, al.ey), 1e-12);
    return (abs(u) <= 1.0 && abs(v) <= 1.0) ? t : -1.0;
}

/// Daydream DH-2041 — what the window panes a ray crosses before `tHit` let through (`rtPathPanesDim`; the pane count rides
/// `interiorIrrSide.w`, 0 ⇒ 1). A pane is no triangle in the acceleration structure, so a traced path used to walk out through
/// a window as through a hole and bring back a fifth too much daylight. `1 − apertureOpacity` is the pane's average over the
/// hemisphere; each face loses its Fresnel reflection, so it passes more head-on and little at a graze. 0.8478 is the
/// cosine-weighted mean of (1 − F)² for F0 = 0.04. Either side: a path comes back in through the glass too.
static inline float pathPanesCrossed(constant RTInstUniforms& u, SecondaryScene sec, float3 o, float3 d, float tHit) {
    uint n = uint(max(0.0, u.interiorIrrSide.w));
    float through = 1.0;
    for (uint i = 0u; i < n; ++i) {
        RTAreaLight al = sec.areaLights[i];
        if (al.isAperture <= 0.5 || al.apertureOpacity <= 0.0) continue;
        float3 nL = cross(al.ex, al.ey);
        float len = length(nL), denom = dot(d, nL);
        if (len < 1e-8 || abs(denom) < 1e-6 * len) continue;
        float t = dot(nL, al.center - o) / denom;
        if (t <= 1e-4 || t >= tHit) continue;
        float3 q = o + d * t - al.center;
        if (abs(dot(q, al.ex)) > dot(al.ex, al.ex) || abs(dot(q, al.ey)) > dot(al.ey, al.ey)) continue;
        float m = 1.0 - saturate(abs(denom) / len), m2 = m * m;
        float pass = 1.0 - (0.04 + 0.96 * m2 * m2 * m);
        through *= min((1.0 - saturate(al.apertureOpacity)) * pass * pass * (1.0 / 0.8478), 1.0);
    }
    return through;
}

/// Daydream DH-2170 — the sun's light off LEVEL glossy surfaces (floor, deck, table top, sill), at a matte point: its mean
/// incoming radiance (cosine-weighted, over pi), as `illumiPathTraceIncoming` returns. A path finds a lacquer's narrow
/// highlight by luck, so it was left out; but off a level face the sun is mirrored in ONE direction for the whole scene, so
/// one ray is aimed there. Half vectors are drawn about straight up from three lobes (a varnish, a polish, a semi-gloss),
/// weighted by all. One POINT of the sun's disc is drawn first and serves for the mirror direction, the highlight and the
/// shadow ray (DH-2198): with the sun's middle for the first two and another point for the shadow, and a varnish held to
/// 0.03 wide, a patch thrown across a room was smeared and up to 1.5x too strong.
/// `side` 1 / 2: the same off an UPRIGHT face square to world x / z (cupboard fronts, walls) on its sunny side, which mirrors
/// a low sun down onto the floor and the rugs.
#define kLevelGlossMinAlpha 0.006
#define kLevelGlossMidAlpha 0.04
#define kLevelGlossWideAlpha 0.25
template <typename Isect>
static inline float3 levelGlossSun(thread Isect& isect, instance_acceleration_structure accel, float3 P, float3 N, float3 sunMid, uint side,
                                   constant RTInstUniforms& u, SecondaryScene sec, SecondaryShadeParams sp,
                                   texture2d_array<float, access::sample> albedoAtlas,
                                   texture2d<half, access::sample> dfgLUT, thread uint& seed) {
    const float s1 = rnd(seed), s2 = rnd(seed);
    const float3 Ld = coneSample(sunMid, u.sunSoftnessRad, s1, s2);
    if (Ld.y <= 0.02 || all(u.sunColor <= 0.0)) return float3(0.0);
    const float pick = 3.0 * rnd(seed);
    const float a = pick < 1.0 ? kLevelGlossMinAlpha : pick < 2.0 ? kLevelGlossMidAlpha : kLevelGlossWideAlpha;
    const float x = rnd(seed), phi = 2.0 * M_PI_F * rnd(seed);
    const float c2 = (1.0 - x) / (1.0 + (a * a - 1.0) * x), c = sqrt(c2), sn = sqrt(max(1.0 - c2, 0.0));
    const float sgn = side == 0u || (side == 1u ? Ld.x : Ld.z) >= 0.0 ? 1.0 : -1.0, h1 = sn * cos(phi), h2 = sn * sin(phi);
    const float3 H = side == 0u ? float3(h1, c, h2) : side == 1u ? float3(sgn * c, h1, h2) : float3(h1, h2, sgn * c);
    const float3 A = side == 0u ? float3(0.0, 1.0, 0.0) : side == 1u ? float3(sgn, 0.0, 0.0) : float3(0.0, 0.0, sgn);
    const float LdH = dot(Ld, H);
    const float3 w = Ld - 2.0 * LdH * H;                 // from here to the face
    const float nw = dot(N, w);
    if (LdH <= 1e-3 || dot(w, A) >= -1e-3 || nw <= 0.0) return float3(0.0);
    const float pdf = (pathGGXD(kLevelGlossMinAlpha, c) + pathGGXD(kLevelGlossMidAlpha, c) + pathGGXD(kLevelGlossWideAlpha, c)) * c
                    / (3.0 * 4.0 * LdH);
    ray r; r.origin = P; r.direction = w; r.min_distance = max(u.rayTMin, 1e-3); r.max_distance = 60.0;
    isect.accept_any_intersection(false);
    auto res = isect.intersect(r, accel, 0x01u);
    if (res.type != intersection_type::triangle) return float3(0.0);
    SecondaryHit h;
    h.P = P + w * res.distance;
    h.N = hitWorldNormal(res.instance_id, res.primitive_id, sec.insts, sec.objNormal);
    if (dot(h.N, w) > 0.0) h.N = -h.N;
    if (dot(h.N, A) < 0.98) return float3(0.0);
    h.bary = res.triangle_barycentric_coord;
    h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
    h.muO = saturate(-dot(h.N, w));
    const float3 L = reflHitSunGloss(h, -w, secondaryAlbedo(h, sp, sec, albedoAtlas), u, sec, dfgLUT, kLevelGlossMinAlpha, Ld, 0.0);
    sp.sunSoftnessRad = 0.0;                             // the shadow ray goes to the same point of the sun
    if (all(L <= 0.0)) return float3(0.0);
    return L * (nw / (M_PI_F * max(pdf, 1e-6))) * secondarySunVisibility(isect, accel, h.P, h.N, Ld, sp, seed)
         * illumiCloudSunTransmittance(sec.cloudShadow, h.P, Ld)
         * pathPanesCrossed(u, sec, P, w, res.distance) * pathPanesCrossed(u, sec, h.P, Ld, INFINITY);
}

/// `levelGlossSun` off a level face and off one upright one, at a matte point of the picture or of a path. One ray for the
/// two upright directions: the side the sun meets more squarely is tried more often.
template <typename Isect>
static inline float3 glossSunAimed(thread Isect& isect, instance_acceleration_structure accel, float3 P, float3 N, float3 Ld,
                                   constant RTInstUniforms& u, SecondaryScene sec, SecondaryShadeParams sp,
                                   texture2d_array<float, access::sample> albedoAtlas,
                                   texture2d<half, access::sample> dfgLUT, thread uint& seed) {
    const float3 level = levelGlossSun(isect, accel, P, N, Ld, 0u, u, sec, sp, albedoAtlas, dfgLUT, seed);
    const float px = clamp(abs(Ld.x) / max(abs(Ld.x) + abs(Ld.z), 1e-4), 0.1, 0.9);
    const bool onX = rnd(seed) < px;
    return level + levelGlossSun(isect, accel, P, N, Ld, onX ? 1u : 2u, u, sec, sp, albedoAtlas, dfgLUT, seed) / (onX ? px : 1.0 - px);
}

/// The vertex's selection weight for portal `al`: unshadowed clamped-cosine form factor × level.
/// Zero exactly where no continuation from this vertex could cross the portal (behind it, or
/// wholly below this vertex's horizon), which is what keeps the partition above exact.
static inline float pathPortalWeight(RTAreaLight al, float3 P, float3 N) {
    if (al.isAperture <= 0.5) return 0.0;                // an emitter, not an opening
    float3 nL = cross(al.ex, al.ey);
    if (length(nL) < 1e-8) return 0.0;
    bool twoSided = al.twoSided > 0.5;
    if (!twoSided && dot(normalize(nL), P - al.center) <= 0.0) return 0.0;
    float3 p0 = al.center - al.ex - al.ey - P;
    float3 p1 = al.center - al.ex + al.ey - P;
    float3 p2 = al.center + al.ex + al.ey - P;
    float3 p3 = al.center + al.ex - al.ey - P;
    float ff = ltcPolygonForm(N, p0, p1, p2, p3, twoSided);
    // A floor on the level so a portal the host emits at all is always selectable.
    return ff * max(pathLuma(al.color), 1e-4);
}

/// DH-1011 — the aperture PICK weight at a path vertex. Under MIS a portal may be left out of the
/// pick without bias (a continuation through it then carries weight 1), so the pick is restricted
/// to the portals of the vertex's own ROOM (`layerMask` — the same per-room bit the deferred pass
/// confines a portal by): the windows of the bays on the other side of a wall have a real
/// unshadowed form factor, and every sample spent on them is a ray that hits the wall. Without
/// light sampling the partition needs every portal covered, so the old weight stands.
static inline float pathPortalWeightAt(RTAreaLight al, float3 P, float3 N, uint layerBits, bool restrictToRoom) {
    if (restrictToRoom && (al.layerMask & layerBits) == 0u) return 0.0;
    return pathPortalWeight(al, P, N);
}

// ── DH-1011 — the vertex's local emitters as ONE pick ───────────────────────────────────────
//
// Each helper returns the light's UNSHADOWED contribution at (P, N) — radiance-per-albedo, the
// exact term `secondaryLocalLightFill` / `secondaryAreaLightFill` add for it — and is the light's
// selection weight (by luminance) too. Same layer mask, range window, cone and N·L tests as those
// sums, so a light the sum skips has weight 0 here and a light the sum counts can be picked.

/// DH-1293 — a lamp's distance falloff at a path vertex. `near` = (pathLampMinDist,
/// pathLampSourceRadius, bulbs on ? 1 : 0); (0, 0, 0) ⇒ `1/max(d² + softRadius², 1e-4)`, the
/// shipped point law, exactly. A NEGATIVE `pathLampMinDist` is the exclusion instrument: no light
/// at all closer than |it|. DH-1295 — `bulb` is the light's own `bulbRadius` when `near.z` is set
/// (0 otherwise): the falloff is floored at it, `1/max(d² + soft², bulb²)` — the irradiance of a
/// luminous SPHERE of radius `bulb`, which is exactly `1/d²` outside the sphere and capped at its
/// surface exitance inside, where no real surface can be. Daydream DH-1363 — `opening` is the
/// light's own `openingRadius` (the luminous disc it leaves through — a shade's rim, a can's
/// aperture, a pane), honoured with `bulb` under the same `near.z`: the falloff becomes
/// `1/(d² + r²)`, the exact on-axis irradiance of a Lambertian disc of radius r — `1/d²` far
/// away, finite at the rim. A light with `openingRadius` 0 keeps DH-1295's law exactly.
static inline float pathLampAtten(float dist, float softRadius, float bulb, float opening, float3 near) {
    if (near.x < 0.0 && dist < -near.x) return 0.0;
    float r = max(softRadius, max(near.y, near.z > 0.0 ? opening : 0.0));
    float floorD = max(max(near.x, 0.0), near.z > 0.0 ? bulb : 0.0);
    return 1.0 / max(dist * dist + r * r, max(floorD * floorD, 1e-4));
}

/// DH-1395 — a lamp's physical radius at a path vertex: the largest of its own `softRadius`, the
/// `pathLampSourceRadius` lever and (with `kPathFlagLampBulbs`) its `bulbRadius` and its
/// `openingRadius` (DH-1363) — the same sizes `pathLampAtten` shapes the falloff with. The glossy
/// lobe sees the lamp as a sphere this big.
static inline float pathLampSize(float softRadius, float bulb, float opening, float3 near) {
    return max(max(softRadius, near.y), near.z > 0.0 ? max(bulb, opening) : 0.0);
}

static inline float3 pathPointContribution(RTPointLight pl, float3 P, float3 N, uint layerBits, float3 near) {
    if (pl.giVisible == 0u || (pl.layerMask & layerBits) == 0u) return float3(0.0);
    if (pl.roomOnly != 0u && layerBits == 0xFFFFFFFFu) return float3(0.0);   // DH-1616 — room fragments only
    float3 toL = pl.position - P;
    float dist = length(toL);
    if (dist > pl.radius) return float3(0.0);
    float nl = saturate(dot(N, toL / max(dist, 1e-4)));
    if (nl <= 0.0) return float3(0.0);
    float atten = pathLampAtten(dist, pl.softRadius, pl.bulbRadius, pl.openingRadius, near);
    float window = saturate(1.0 - pow(dist / pl.radius, 4.0));
    return pl.color * (atten * window * window * nl * (1.0 / M_PI_F));
}

/// DH-1363 inc. 2 — the centre of a spot's emitting OPENING (the apex when it has none).
static inline float3 pathSpotOpeningCenter(RTSpotLight sl) {
    return sl.position + normalize(sl.direction) * (sl.openingRadius > 0.0 ? sl.openingOffset : 0.0);
}

/// A spot's unshadowed contribution at (P, N) evaluated FROM the emitting point `o` with the cone's own law — the
/// rim feather, the IES row (DH-0540) and 1/d² from `o`. `discLaw` keeps the `1/(d² + r²)` opening proxy in the
/// falloff (the pick-weight pass, which uses the opening's centre); a point SAMPLED on the opening (DH-1363 inc. 2)
/// carries the geometry itself and only the bulb floor.
static inline float3 pathSpotContributionFrom(RTSpotLight sl, float3 o, float3 P, float3 N, uint layerBits, float3 near,
                                              SecondaryScene sec, bool discLaw) {
    if (sl.giVisible == 0u || (sl.layerMask & layerBits) == 0u) return float3(0.0);
    float3 toL = o - P;
    float dist = length(toL);
    if (dist > sl.radius) return float3(0.0);
    float3 L = toL / max(dist, 1e-4);
    float coneCos = dot(normalize(sl.direction), -L);
    float coneAtten = smoothstep(sl.outerCone, sl.innerCone, coneCos);
    if (coneAtten <= 0.0) return float3(0.0);
    coneAtten *= illumiSpotProfile(sec.spotProfiles, sl.profileIndex, coneCos);   // DH-0540
    float nl = saturate(dot(N, L));
    if (nl <= 0.0) return float3(0.0);
    float atten = pathLampAtten(dist, sl.softRadius, sl.bulbRadius, discLaw ? sl.openingRadius : 0.0, near);
    float window = saturate(1.0 - pow(dist / sl.radius, 4.0));
    return sl.color * (atten * window * window * coneAtten * nl * (1.0 / M_PI_F));
}

static inline float3 pathSpotContribution(RTSpotLight sl, float3 P, float3 N, uint layerBits, float3 near, SecondaryScene sec) {
    return pathSpotContributionFrom(sl, pathSpotOpeningCenter(sl), P, N, layerBits, near, sec, true);
}

/// An area EMITTER's (not an aperture's) unshadowed term — `secondaryAreaLightFill`'s per-light
/// body before its visibility rays, including its `kSecondaryAreaSkip` cut.
static inline float3 pathEmitterContribution(RTAreaLight al, float3 P, float3 N, uint layerBits) {
    if (abs(al.isAperture) > 0.5 || (al.layerMask & layerBits) == 0u) return float3(0.0);   // −1: a skylight, whose sky the path finds itself
    if (al.roomOnly > 0.5 && layerBits == 0xFFFFFFFFu) return float3(0.0);   // DH-1836 — room fragments only
    float3 nL = cross(al.ex, al.ey);
    float  nLlen = length(nL);
    if (nLlen < 1e-8) return float3(0.0);
    nL /= nLlen;
    bool twoSided = al.twoSided > 0.5;
    if (!twoSided && dot(nL, P - al.center) <= 0.0) return float3(0.0);
    float dist = length(al.center - P);
    if (dist > al.radius) return float3(0.0);
    float window = saturate(1.0 - pow(dist / al.radius, 4.0));
    window *= window;
    float3 p0 = al.center - al.ex - al.ey - P;
    float3 p1 = al.center - al.ex + al.ey - P;
    float3 p2 = al.center + al.ex + al.ey - P;
    float3 p3 = al.center + al.ex - al.ey - P;
    float3 L = al.color * (ltcPolygonForm(N, p0, p1, p2, p3, twoSided) * window);
    return pathLuma(L) <= kSecondaryAreaSkip ? float3(0.0) : L;
}

/// Light index space for the one pick: [0, nPoint) points, then spots, then area emitters.
/// `lamps` false ⇒ points and spots are left out (the caller adds their deterministic sum).
static inline float3 pathLocalContribution(uint k, bool lamps, float3 P, float3 N, uint layerBits,
                                           SecondaryShadeParams p, SecondaryScene sec, float3 near) {
    uint nP = lamps ? p.pointLightCount : 0u;
    uint nS = lamps ? p.spotLightCount : 0u;
    if (k < nP) return pathPointContribution(sec.pointLights[k], P, N, layerBits, near);
    k -= nP;
    if (k < nS) return pathSpotContribution(sec.spotLights[k], P, N, layerBits, near, sec);
    k -= nS;
    return pathEmitterContribution(sec.areaLights[k], P, N, layerBits);
}

/// DH-1293 — the lamps' deterministic unshadowed sum at a path vertex under a near-field lever:
/// `secondaryLocalLightFill`'s exact terms (`pathLocalContribution` mirrors them) with
/// `pathLampAtten`'s falloff. Called only when a lever is on; off, the shared fill runs unchanged.
static inline float3 pathLampSum(float3 P, float3 N, uint layerBits, SecondaryShadeParams p,
                                 SecondaryScene sec, float3 near) {
    float3 s = float3(0.0);
    uint n = p.pointLightCount + p.spotLightCount;
    for (uint k = 0u; k < n; ++k) s += pathLocalContribution(k, true, P, N, layerBits, p, sec, near);
    return s;
}

/// DH-1363 inc. 2a — the pick weight of light `k` at a vertex: its unshadowed Lambert luma, and at a GLOSSY
/// vertex that luma × (0.1 + π·luma f(ω_k)) with f the vertex's lobe toward the light (a lamp as the sphere
/// of its physical size, DH-1395). Before this a glossy vertex PICKED a lamp by its Lambert weight and PAID
/// it by its lobe value, so the lamp sitting in the mirror direction of a polished counter was picked rarely
/// and landed with a huge 1/p — the firefly the GI filter spreads into a pale disc (DH-1395: 4 discs on the
/// living room, soft discs on the bedroom ceiling, with the roughness floor in). Weighting the pick by the
/// lobe bounds c/p by Σ w: the estimate stays unbiased (every light with a Lambert weight keeps a weight ≥
/// 0.1× it, so nothing the lobe could see is ever left out) and the heavy tail is gone at the source.
/// DH-1363 inc. 2b — the vertex's lobe STACK for its NEE: `WdA` the diffuse share × albedo, `lobe` the specular
/// lobe, `lobeC` the coat (scale 0 when there is none), `on` false ⇒ the plain Lambert vertex.
/// `split` (DH-1892, `pathSplitStack`) ⇒ the lobes alone, toward every light.
struct PathStack { bool on; float3 WdA; PathGlossyLobe lobe; PathGlossyLobe lobeC; bool split = false; };
/// DH-1942 — how wide (alpha) a split vertex's lobe is at least, toward a lamp and toward the sun (roughness 0.5 and 0.7). A
/// wide lobe still sends the light the right way and keeps its amount; a tighter one is a speck few paths find. Toward the sun
/// at 0.25 a plain bathroom wall had 31 specks, at 0.49 none.
#define kPathSplitLampMinAlpha 0.25
#define kPathSplitSunMinAlpha 0.49

/// DH-1879 step 2 — a NEE shadow ray the wavefront lane fires later, in a lean any-hit kernel, instead of
/// inline (`Defer`). `on` false ⇒ no ray: the contribution needs no visibility test.
struct PathShadowReq { float3 o; float3 d; float tmin; float tmax; bool on; };


/// The stack's BSDF toward a LAMP (as the sphere of its size, with the lamp roughness floor) over the Lambert
/// term's own 1/π: `c_lambert × this` is the vertex's full NEE for that lamp.
static inline float3 pathStackLamp(PathStack st, float3 wi, float rho, float minAlpha) {
    float p0, p1;
    if (st.split) minAlpha = max(minAlpha, kPathSplitLampMinAlpha);
    return (st.split ? float3(0.0) : st.WdA) + M_PI_F * (pathGlossyEvalSource(st.lobe, wi, rho, minAlpha, p0)
                              + pathGlossyEvalSource(st.lobeC, wi, rho, minAlpha, p1));
}
/// The stack's BSDF toward a direction (an area emitter's point, a window, the sky) over 1/π, and its mixture
/// density `pMix` for MIS: pD·cos/π + pS·pdf_spec + pC·pdf_coat with the continuation's pick probabilities.
static inline float3 pathStackEval(PathStack st, float3 N, float3 wi, float3 pick, thread float& pMix) {
    float ps, pc;
    float3 fs = pathGlossyEval(st.lobe, wi, ps), fc = pathGlossyEval(st.lobeC, wi, pc);
    pMix = max(pick.x, 0.0) * max(dot(N, wi), 0.0) * (1.0 / M_PI_F) + pick.y * ps + pick.z * pc;
    return (st.split ? float3(0.0) : st.WdA) + M_PI_F * (fs + fc);
}

static inline float pathPickWeight(uint k, bool lamps, float3 P, float3 N, uint layerBits,
                                   SecondaryShadeParams p, SecondaryScene sec, float3 near,
                                   bool spec, PathStack st, float lampSizeScale, float lampMinAlpha) {
    float3 c = pathLocalContribution(k, lamps, P, N, layerBits, p, sec, near);
    float w = pathLuma(c);
    if (!spec || w <= 0.0) return w;
    uint nP = lamps ? p.pointLightCount : 0u;
    uint nS = lamps ? p.spotLightCount : 0u;
    float3 target; float R = 0.0;
    if (k < nP) { target = sec.pointLights[k].position; R = pathLampSize(sec.pointLights[k].softRadius, sec.pointLights[k].bulbRadius, sec.pointLights[k].openingRadius, near); }
    else if (k < nP + nS) { target = sec.spotLights[k - nP].position; R = pathLampSize(sec.spotLights[k - nP].softRadius, sec.spotLights[k - nP].bulbRadius, sec.spotLights[k - nP].openingRadius, near); }
    else { target = sec.areaLights[k - nP - nS].center; }
    float3 toT = target - P;
    float d2 = max(dot(toT, toT), 1e-8);
    float3 wi = toT * rsqrt(d2);
    float pMix;
    float3 f = (k < nP + nS) ? pathStackLamp(st, wi, lampSizeScale * R * rsqrt(d2), lampMinAlpha)
                             : pathStackEval(st, N, wi, float3(1.0, 0.0, 0.0), pMix);
    return w * max(pathLuma(f), 0.05);
}

/// ONE light from the vertex's local emitters, picked ∝ its unshadowed contribution, with ONE
/// visibility ray when the light casts a shadow: an unbiased estimate of Σ_i c_i·V_i. The weights
/// are recomputed on the second pass rather than cached — an ALU-only pass over the room's lights
/// is noise next to one traced ray, and it keeps the cost flat in light count for thread memory.
///
/// DH-1308 — `spec`: the vertex sampled a GGX lobe (`lobe`), so the picked light is weighted by
/// that lobe instead of Lambert. The pick keeps the Lambert weights (zero exactly where the lobe's
/// term is zero too — behind the surface, out of range, outside the cone — so it stays unbiased):
/// a lamp returns `c·π·f(ωi)` (its Lambert term carries the `1/π`), an area emitter the point
/// estimate `Le·window·f·cosθ·cosθ_L·A/d²` at the point already drawn for its shadow ray (its
/// Lambert term is the LTC form factor, an integral the lobe has no closed form for).
template <bool Defer, typename Isect>
static inline float3 pathSampleLocalLights(thread Isect& isect, instance_acceleration_structure accel,
                                           float3 P, float3 N, float3 Pofs, uint layerBits,
                                           bool lamps, bool lampVisibility, uint areaCount,
                                           SecondaryShadeParams p, SecondaryScene sec,
                                           constant RTInstUniforms& u, uint sampleIndex, uint lightSalt,
                                           uint2 gid, bool spec, PathStack st,
                                           // DH-1879 step 2 — `Defer`: the shadow ray is RETURNED here (the
                                           // contribution assumes it unblocked) instead of traced.
                                           thread PathShadowReq& req)
{
    req.on = false;
    uint nP = lamps ? p.pointLightCount : 0u;
    uint nS = lamps ? p.spotLightCount : 0u;
    uint n = nP + nS + areaCount;
    // DH-1293 / DH-1295; (0,0,0) ⇒ every lamp a point, the pre-DH-1295 law.
    float3 near = float3(u.pathLampMinDist, u.pathLampSourceRadius,
                         (u.pathFlags & kPathFlagLampBulbs) != 0u ? 1.0 : 0.0);
    // Weights evaluated ONCE and reused by the pick (the first `kPathLightCache` lights; a room past
    // that re-evaluates the rest on the pick pass) — measured, the second full pass cost as much
    // as the shadow ray itself.
    float wc[kPathLightCache];
    float W = 0.0;
    float lampSizeScale = u.pathGlossyLampSize, lampMinAlpha = u.pathGlossyLampMinRoughness * u.pathGlossyLampMinRoughness;
    for (uint k = 0u; k < n; ++k) {
        float wk = pathPickWeight(k, lamps, P, N, layerBits, p, sec, near, spec, st, lampSizeScale, lampMinAlpha);
        if (k < kPathLightCache) wc[k] = wk;
        W += wk;
    }
    if (W <= 0.0) return float3(0.0);
    float2 sel = pathSobol2D(u.pathNetLog, sampleIndex, gid, lightSalt + 0u);
    float pick = sel.x * W, acc = 0.0;
    uint j = n; float wj = 0.0;
    for (uint k = 0u; k < n; ++k) {
        float wk = (k < kPathLightCache) ? wc[k]
                                          : pathPickWeight(k, lamps, P, N, layerBits, p, sec, near, spec, st, lampSizeScale, lampMinAlpha);
        acc += wk;
        if (wk > 0.0 && (pick < acc || k + 1u == n)) { j = k; wj = wk; break; }
    }
    if (j >= n || wj <= 0.0) return float3(0.0);
    float3 c = pathLocalContribution(j, lamps, P, N, layerBits, p, sec, near);
    float pj = wj / W;

    // Visibility — the same rule the deferred pass / the old sums apply per light class.
    bool castsShadow; float3 target; float gap;
    if (j < nP) {
        RTPointLight pl = sec.pointLights[j];
        castsShadow = lampVisibility && pl.castsShadow != 0u; target = pl.position; gap = kPathLampShadowGap;
    } else if (j < nP + nS) {
        RTSpotLight sl = sec.spotLights[j - nP];
        castsShadow = lampVisibility && sl.castsShadow != 0; target = pathSpotOpeningCenter(sl); gap = kPathLampShadowGap;
        if (sl.openingRadius > 0.0) {
            // DH-1363 inc. 2 — the NEE target is a point drawn uniformly on the emitting OPENING (the shade's rim,
            // the can's aperture), and the cone's law is evaluated from it: the far field is the cone's by
            // construction, the near field, the penumbra and the housing's own occlusion are the opening's.
            float2 q = pathSobol2D(u.pathNetLog, sampleIndex, gid, lightSalt + 1u);
            float3 ax = normalize(sl.direction), t, bt;
            pathBasis(ax, t, bt);
            float rr = sl.openingRadius * sqrt(q.x), ph = 2.0 * M_PI_F * q.y;
            target += t * (rr * cos(ph)) + bt * (rr * sin(ph));
            float3 cs = pathSpotContributionFrom(sl, target, P, N, layerBits, near, sec, false);
            if (all(cs <= 0.0)) return float3(0.0);
            c = cs;
        }
    } else {
        RTAreaLight al = sec.areaLights[j - nP - nS];
        castsShadow = al.castsShadow != 0 && p.areaShadowRays > 0u;
        float2 q = pathSobol2D(u.pathNetLog, sampleIndex, gid, lightSalt + 1u);
        target = al.center + al.ex * (q.x * 2.0 - 1.0) + al.ey * (q.y * 2.0 - 1.0);
        gap = 0.02;                                        // never the pane / lens itself
    }
    if (spec) {
        // DH-1363 inc. 2b — the whole STACK's term for the picked light: Lambert × Wd·A + π·(f_spec + f_coat),
        // with the throughput that arrived at the vertex (the caller's), never a lobe pick's 1/p.
        float3 toT = target - P;
        float d2 = max(dot(toT, toT), 1e-8);
        float3 wi = toT * rsqrt(d2);
        if (j < nP + nS) {
            // DH-1395 — a lamp is a SPHERE of its physical radius to a glossy lobe, not a point.
            float lampR = j < nP ? pathLampSize(sec.pointLights[j].softRadius, sec.pointLights[j].bulbRadius, sec.pointLights[j].openingRadius, near)
                                 : pathLampSize(sec.spotLights[j - nP].softRadius, sec.spotLights[j - nP].bulbRadius, sec.spotLights[j - nP].openingRadius, near);
            c *= pathStackLamp(st, wi, u.pathGlossyLampSize * lampR * rsqrt(d2), u.pathGlossyLampMinRoughness * u.pathGlossyLampMinRoughness);
        } else {
            // The diffuse share keeps the LTC form factor `c`; the glossy lobes take the point estimate at the
            // point already drawn for the shadow ray.
            float pMix;
            float3 fS = st.split ? float3(0.0) : pathStackEval(st, N, wi, float3(1.0, 0.0, 0.0), pMix) - st.WdA;   // π·(f_spec + f_coat)
            RTAreaLight al = sec.areaLights[j - nP - nS];
            float3 nL = cross(al.ex, al.ey);
            float area4 = 4.0 * length(nL);
            float cosL = dot(normalize(nL), -wi);
            if (al.twoSided > 0.5) cosL = abs(cosL);
            float dc = length(al.center - P);
            float window = saturate(1.0 - pow(dc / max(al.radius, 1e-6), 4.0));
            window *= window;
            float3 glossyPart = (cosL > 0.0 && dc <= al.radius)
                ? al.color * fS * (1.0 / M_PI_F) * (window * saturate(dot(N, wi)) * cosL * area4 / d2) : float3(0.0);
            c = c * st.WdA + glossyPart;
        }
        if (all(c <= 0.0)) return float3(0.0);
    }
    if (castsShadow) {
        // Off the surface on the light's side — the area fill's convention (a back-facing rect
        // is skipped by its weight, so this is N for every light that can be picked).
        float3 offN = (dot(N, target - P) >= 0.0) ? N : -N;
        float3 o = P + offN * 2e-3;                        // `secondaryAreaLightFill`'s origin
        float3 d = target - o;
        float len = length(d);
        if (len > gap + 1e-3) {
            if (Defer) {
                req.o = o; req.d = d / len; req.tmin = 2e-3; req.tmax = len - gap; req.on = true;
            } else {
            isect.accept_any_intersection(true);
            ray sr; sr.origin = o; sr.direction = d / len;
            sr.min_distance = 2e-3; sr.max_distance = len - gap;
            bool blocked = isect.intersect(sr, accel, p.occluderMask).type != intersection_type::none;
            isect.accept_any_intersection(false);
            if (blocked) return float3(0.0);
            }
        }
    }
    return c / pj;
}

/// DH-1308 — `pathLampSum` for a vertex that sampled a GGX lobe: each lamp's Lambert term (which
/// carries `1/π`) × `π·f(ωi)` toward the lamp. Lamps are points here, so there is nothing to MIS.
static inline float3 pathLampSumGlossy(float3 P, float3 N, uint layerBits, SecondaryShadeParams p,
                                       SecondaryScene sec, float3 near, PathStack st, float lampSizeScale, float lampMinAlpha) {
    float3 s = float3(0.0);
    uint n = p.pointLightCount + p.spotLightCount;
    for (uint k = 0u; k < n; ++k) {
        float3 c = pathLocalContribution(k, true, P, N, layerBits, p, sec, near);
        if (all(c <= 0.0)) continue;
        bool isPoint = k < p.pointLightCount;
        float3 pos = isPoint ? sec.pointLights[k].position : sec.spotLights[k - p.pointLightCount].position;
        float R = isPoint ? pathLampSize(sec.pointLights[k].softRadius, sec.pointLights[k].bulbRadius, sec.pointLights[k].openingRadius, near)
                          : pathLampSize(sec.spotLights[k - p.pointLightCount].softRadius,
                                         sec.spotLights[k - p.pointLightCount].bulbRadius,
                                         sec.spotLights[k - p.pointLightCount].openingRadius, near);
        float3 toL = pos - P;
        float dl = max(length(toL), 1e-4);
        s += c * pathStackLamp(st, toL / dl, lampSizeScale * R / dl, lampMinAlpha);   // DH-1363 inc. 2b — the whole stack
    }
    return s;
}

/// The radiance the aperture estimator reads along a ray that has crossed a portal — the sky, or
/// the shaded outdoor hit — for a ray ALREADY traced (the continuation's own `res`). Must stay the
/// body of `pathSkyOrOutdoor` below, or the two MIS strategies would estimate different integrals.
template <typename Isect, typename Res>
static inline float3 pathOutdoorFromResult(thread Isect& isect, instance_acceleration_structure accel,
                                           thread Res& res, float3 o, float3 d,
                                           constant RTInstUniforms& u, SecondaryShadeParams pOut,
                                           SecondaryScene sec,
                                           texture2d<float, access::sample> skyEquirect,
                                           texturecube<float, access::sample> irrCube,
                                           texture2d_array<float, access::sample> albedoAtlas,
                                           thread uint& seed)
{
    if (res.type == intersection_type::triangle) {
        SecondaryHit h;
        h.P = o + d * res.distance;
        h.N = hitWorldNormal(res.instance_id, res.primitive_id, sec.insts, sec.objNormal);
        if (dot(h.N, d) > 0.0) h.N = -h.N;
        h.bary = res.triangle_barycentric_coord;
        h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
        h.muO = saturate(-dot(h.N, d));
        return shadeSecondarySurface(isect, accel, h, pOut, sec, irrCube, albedoAtlas, seed);
    }
    if (res.type != intersection_type::none) return float3(0.0);
    constexpr sampler skySamp(filter::linear, address::repeat);
    float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(d)).rgb;
    if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(pathLuma(sky)), u.scotopicDesaturation);
    return sky * u.skyIntensity;
}

template <typename Isect>
static inline float3 pathSkyOrOutdoor(thread Isect& isect, instance_acceleration_structure accel,
                                      float3 o, float3 d, float tMin,
                                      constant RTInstUniforms& u, SecondaryShadeParams pOut,
                                      SecondaryScene sec,
                                      texture2d<float, access::sample> skyEquirect,
                                      texturecube<float, access::sample> irrCube,
                                      texture2d_array<float, access::sample> albedoAtlas,
                                      thread uint& seed, thread float& hitDist)
{
    constexpr sampler skySamp(filter::linear, address::repeat);
    isect.accept_any_intersection(false);
    ray r; r.origin = o; r.direction = d; r.min_distance = tMin; r.max_distance = 1e4;
    auto res = isect.intersect(r, accel, u.transportRayMask);
    if (res.type == intersection_type::triangle) {
        hitDist = res.distance;
        SecondaryHit h;
        h.P = o + d * res.distance;
        h.N = hitWorldNormal(res.instance_id, res.primitive_id, sec.insts, sec.objNormal);
        if (dot(h.N, d) > 0.0) h.N = -h.N;
        h.bary = res.triangle_barycentric_coord;
        h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
        h.muO = saturate(-dot(h.N, d));
        return shadeSecondarySurface(isect, accel, h, pOut, sec, irrCube, albedoAtlas, seed);
    }
    if (res.type != intersection_type::none) { hitDist = res.distance; return float3(0.0); }
    hitDist = INFINITY;
    float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(d)).rgb;
    if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(pathLuma(sky)), u.scotopicDesaturation);
    return sky * u.skyIntensity;
}

// ─────────────────────────────────────────────────────────────────────────────
// DH-1879 step 2 — THE PATH WALK AS A STATE MACHINE.
//
// One path vertex is two halves either side of its continuation ray:
//   `pathVertexOpen`  — the vertex's NEE (sun, local lights, one window aperture) and the continuation's
//                        direction; returns false when the path ends there (the last bounce, a glossy sample
//                        below the horizon).
//   `pathVertexClose` — what the continuation found: portal MIS, sky, emission, the hit's lobe pick, the
//                        radiance cache, roulette; returns false when the path ends.
// The megakernel (`illumiPathTraceIncoming`) runs them back to back with the ray traced inline. The WAVEFRONT
// lane (`illumi_path_wf_*`, below the megakernel) stores the state between them and traces the continuation
// and the NEE shadow rays (`Defer`) in lean kernels that run at the GPU's full occupancy. Same functions, so
// the two lanes are one estimator; the only differences are the order a vertex's terms are summed in and
// which random-number stream the outdoor hit shading draws from.
struct PathCtx {
    uint portalCount;
    uint emitterCount;      // Daydream DH-2110 — `pathEmitterCount`
    bool rcWrite, rcRead; float rcCell;
    SecondaryShadeParams pFull, pOut, pVert;
    float  tMin; float3 Ld;
    uint   maxB;
    bool   lightSampling, lampShadows, lampNear, glossy, diffRoughOn, sunOn;
    float3 nearLevers;
    float  glossyMinR, lampMinAlpha, sunOmega, sunChord;
};

/// Daydream DH-2110 — how many area lights a path vertex looks through for EMITTERS (a light strip, a skylight's lens, a
/// closed curtain's glow; an aperture among them weighs nothing). Its own count (`rtPathEmitters`, on `interiorIrrDown.w`),
/// so their light bounces without every vertex also aiming at the windows, which is what `portalCount` buys.
static inline uint pathEmitterCount(constant RTInstUniforms& u) {
    return uint(max(0.0, max(u.interiorRoomGainMeta.y, u.interiorIrrDown.w)));
}

static inline PathCtx pathCtx(constant RTInstUniforms& u, SecondaryShadeParams pFull) {
    PathCtx c;
    c.portalCount = uint(max(0.0, u.interiorRoomGainMeta.y));
    c.emitterCount = pathEmitterCount(u);
    // DH-1344 — radiance cache: per recorded vertex, its cell, the throughput arriving at it (before its
    // albedo) and the radiance gathered before it, so its own suffix estimate can be written at the end.
    c.rcWrite = u.radCacheCell > 0.0; c.rcRead = u.radCacheCell < 0.0;
    c.rcCell = abs(u.radCacheCell);
    c.pFull = pFull;
    // Outdoor radiance seen THROUGH an aperture: full radiance of whatever is out there, with
    // no area lights of its own (they are this lane's apertures, not outdoor sources).
    c.pOut = pFull;
    c.pOut.areaLightCount = 0u;
    // A path vertex's own direct terms: sun + local lights, never the fitted fills.
    c.pVert = pFull;
    c.pVert.skyIntensity = 0.0; c.pVert.skyAmbient = float3(0.0); c.pVert.areaLightCount = 0u;
    c.tMin = max(u.rayTMin, 1e-3);
    c.Ld = normalize(u.sunDir);
    c.maxB = min(u.pathBounces, 32u);
    // DH-1011 — light sampling (see the lane's header comment and `kPathFlag*`).
    c.lightSampling = (u.pathFlags & kPathFlagLightSampling) != 0u;
    c.lampShadows   = (u.pathFlags & kPathFlagLocalShadows) != 0u;
    // DH-1293 — the lamps' near-field levers (see `RTInstUniforms.pathLampMinDist`); DH-1295 —
    // `.z`: each lamp's own physical size (`kPathFlagLampBulbs`). All off ⇒ the shared fill below.
    c.nearLevers = float3(u.pathLampMinDist, u.pathLampSourceRadius,
                          (u.pathFlags & kPathFlagLampBulbs) != 0u ? 1.0 : 0.0);
    c.lampNear = c.nearLevers.x != 0.0 || c.nearLevers.y > 0.0 || c.nearLevers.z > 0.0;
    // DH-1308 — GLOSSY VERTICES (the vertex-BSDF block in IlluminatoramaBSDF.h). A vertex past the
    // primary samples ONE lobe of its layered stack (coat / specular / diffuse, picked ∝ albedo):
    // `specV` ⇒ this vertex samples `lobe` (GGX) — its NEE terms are weighted by f(ωi) and MIS'd
    // against the lobe's VNDF density, its continuation is a VNDF sample. The PRIMARY (v = 0) stays
    // the diffuse integral it always was: this lane returns the primary's diffuse incoming, and the
    // primary's specular is the RT reflection pass's. Needs light sampling (the partition would drop
    // every glossy continuation through a window) and the DFG LUT (the lobe's albedo is the LUT's);
    // the host sets the bit only with both. It does NOT need the deferred pass's layered switch
    // (`kPathFlagLayeredMultiscatter`): the vertex stack is self-contained, and the app ships with
    // that switch off (DH-1331).
    c.glossy = (u.pathFlags & kPathFlagGlossyVertices) != 0u && c.lightSampling;
    // DH-1301 — a vertex whose row carries a diffuse roughness reflects with the EON lobe's directional
    // albedo toward where the path came from (`secondaryEONRatio`; IlluminatoramaDiffuseRoughness.h).
    c.diffRoughOn = (u.pathFlags & kPathFlagDiffuseRoughness) != 0u;
    c.glossyMinR = max(0.045, u.pathGlossyMinRoughness);
    c.lampMinAlpha = u.pathGlossyLampMinRoughness * u.pathGlossyLampMinRoughness;
    // The sun as a light of finite size for the lobe's MIS: a cone of half-angle θ (the same cone the
    // NEE ray is drawn from, uniform in solid angle) of solid angle 4π·sin²(θ/2), chord 2·sin(θ/2).
    float sunHalf = sin(0.5 * u.sunSoftnessRad);
    c.sunOmega = max(4.0 * M_PI_F * sunHalf * sunHalf, 1e-12);
    c.sunChord = 2.0 * sunHalf;
    c.sunOn = any(u.sunColor > 0.0) && (u.pathFlags & kPathFlagDebugNoSun) == 0u;
    return c;
}

/// Daydream DH-2076 — the primary's rough matte lobe (EON), per path. The pixel multiplies its gathered light by the lobe's
/// AVERAGE over all directions (`illumiEONAlbedoRatio`), exact only where light arrives evenly; lit mostly from one side (a
/// chair beside a sun patch) a rough cloth came out up to 20 % too bright against Cycles. Each path's first direction
/// now carries the lobe's own value over that average. 0 ⇒ Lambert, or the lever off: exactly 1.
///
/// A cloth's FUZZ is lit by the same paths (`sheenGI`) and has a lobe of its own: the microfibre layer of Zeltner, Burley &
/// Chiang ("Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines", 2022), the one Cycles and OpenPBR use, by
/// MaterialX's rational fits to its tables. Our `clothSheenEnvAlbedo` ignores the fuzz's roughness: against Cycles at 60° from
/// the normal it was 6x too strong for upholstery (0.3) and 0.6x for a rug's pile (0.6).
/// One word — √albedo 5:6:5, roughness 6, fuzz strength 7, fuzz band 3 — so both lanes read the same numbers.
static inline uint pathPrimaryPack(constant RTInstUniforms& u, float3 albedo, float diffuseRoughness, float emissionAlpha) {
    if (u.pathPrimaryLobe == 0u || (u.pathFlags & kPathFlagDiffuseRoughness) == 0u || !(diffuseRoughness > 0.0)) return 0u;
    uint fuzz = 0u;
    if ((u.reflSampling & 4u) != 0u && emissionAlpha < -0.001) {
        float band = floor(-emissionAlpha + 1e-3f);
        fuzz = uint(round(saturate(-emissionAlpha - band) * 127.0)) | (min(uint(band), 7u) << 7u);
    }
    uint3 a = uint3(round(sqrt(saturate(albedo)) * float3(31.0, 63.0, 31.0)));
    return a.x | (a.y << 5u) | (a.z << 11u) | (max(uint(round(min(diffuseRoughness, 1.0) * 63.0)), 1u) << 16u) | (fuzz << 22u);
}
static inline float3 pathPrimaryEON(constant RTInstUniforms& u, uint packed, float3 N, float3 P, float3 wi) {
    if (packed == 0u) return float3(1.0);
    float3 A = float3(packed & 31u, (packed >> 5u) & 63u, (packed >> 11u) & 31u) / float3(31.0, 63.0, 31.0);
    A *= A;
    float r = float((packed >> 16u) & 63u) / 63.0, strength = float((packed >> 22u) & 127u) / 127.0;
    float3 V = normalize(u.cameraWorldPos - P);
    float mo = saturate(dot(N, V));
    float3 lobe = illumiEONLambertRatio(A, r, saturate(dot(N, wi)), mo, dot(wi, V)), mean = illumiEONAlbedoRatio(A, r, mo);
    if (strength <= 0.0) return lobe / max(mean, float3(1e-3));
    float rf = clothSheenRoughnessForBand(int(packed >> 29u));
    float3 f = clothSheenTint(A, (u.pathFlags & kPathFlagDyedSheen) != 0u) * (strength * microfibreAlbedo(mo, rf));
    float under = 1.0 - max(f.r, max(f.g, f.b));
    return (A * lobe * under + f * microfibreOverMean(rf, N, V, wi)) / max(A * mean * under + f, float3(1e-4));
}

/// The sun off the level face a path meets next after a matte point that cast `glossSunAimed` is that ray's: counted here too
/// it came twice. `aimed`: the picture's own point did (v = 1 in a frame that reads the cache), or the vertex before (DH-2186).
static inline bool pathLevelSunCounted(uint v, float3 N, bool rcRead, bool aimed, constant RTInstUniforms& u) {
    return (v == 1u && rcRead || aimed) && max(N.y, max(abs(N.x), abs(N.z))) >= 0.98 && (u.reflSampling & 16u) != 0u;
}

/// Daydream DH-2196 — the same for a MATTE vertex, whose total spreads its gloss evenly (`pathStackOverLambert`): the sun in that
/// gloss, at the first level face a path meets, for the caller to take back out. Its own ray to the sun, because the vertex's
/// light mostly comes from the cache, where the sun cannot be told apart.
template <typename Isect>
static inline float3 pathLevelShineSun(thread Isect& isect, instance_acceleration_structure accel, SecondaryHit h, float3 shine,
                                       uint v, bool rcRead, constant RTInstUniforms& u, SecondaryScene sec,
                                       SecondaryShadeParams sp, thread uint& seed) {
    const float3 Ld = normalize(u.sunDir);
    const float nl = dot(h.N, Ld);
    if (!pathLevelSunCounted(v + 1u, h.N, rcRead, false, u) || Ld.y <= 0.02 || nl <= 0.0 || all(u.sunColor <= 0.0) || all(shine <= 0.0))
        return float3(0.0);
    return shine * u.sunColor * (nl / M_PI_F) * secondarySunVisibility(isect, accel, h.P, h.N, Ld, sp, seed)
         * illumiCloudSunTransmittance(sec.cloudShadow, h.P, Ld) * pathPanesCrossed(u, sec, h.P, Ld, INFINITY);
}

/// Daydream DH-1892 — the vertex's NEE split by the pick, wherever a radiance cache is in use. A diffuse pick ends its path at
/// the cache, BEFORE the vertex's own NEE, so a stack NEE left the glossy share of the sun and the lamps to be stored in the
/// cell, one value for every direction. So a diffuse pick is a Lambert vertex (all a cell may hold), and a glossy pick carries
/// the gloss over its chance `wG`, every light through its lobes, widened toward the sun and the lamps
/// (`kPathSplitSunMinAlpha`): their sharp image in a polished face is a speck a path finds by luck and lands with a huge
/// weight. Spread evenly instead, they lit the wrong surfaces. `pick.x < 0` marks the split in a packed path.
static inline void pathSplitStack(bool specNext, float3 glossA, thread PathStack& st, thread float3& pick, thread float3& Tnee) {
    if (!st.on) return;
    float wG = pick.y + pick.z;
    if (specNext && wG > 0.0) {
        st.split = true; st.WdA = glossA; pick = float3(-wG, pick.y, pick.z) / wG; Tnee /= wG;
    } else {
        st.on = false; pick = float3(1.0, 0.0, 0.0);
    }
}

/// Daydream DH-2191 — the sun in a split vertex's gloss. The lobe is widened (`kPathSplitSunMinAlpha`) so its image is no speck;
/// it must still send on what the true lobe does. Widening the distribution alone lost light: a low sun on varnish or polished
/// stone came back at 0.5-0.8. So the wide lobe is a whole GGX of its own, scaled by the share of light from `wi` each reflects.
static inline float3 pathGlossyWide(PathGlossyLobe b, float3 wi, float minAlpha, texture2d<half, access::sample> dfgLUT) {
    float pdf;
    if (b.alpha >= minAlpha) return pathGlossyEval(b, wi, pdf);
    float nl = dot(b.N, wi);
    if (nl <= 0.0) return float3(0.0);
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    PathGlossyLobe w = b;
    w.roughness = sqrt(minAlpha); w.alpha = minAlpha; w.G1v = pathSmithG1(minAlpha, b.NdotV);
    float2 was = float2(dfgLUT.sample(smp, float2(nl, b.roughness)).rg), now = float2(dfgLUT.sample(smp, float2(nl, w.roughness)).rg);
    return pathGlossyEval(w, wi, pdf) * (b.F0 * was.x + was.y) / max(b.F0 * now.x + now.y, float3(1e-3));
}

/// DH-2186 — how often a vertex written to the cache casts `glossSunAimed` (a cell averages many; each cast weighs 1 / odds).
constant float kSunCastOdds = 1.0 / 3.0;

struct PathState {
    uint   prim;        // DH-2076 — `pathPrimaryPack` of the surface the camera sees
    float3 L, T, P, N;
    uint   layerBits;   // the vertex's light layers (the local-light / room mask)
    uint   v;           // the vertex being walked (0 = the primary)
    bool   specV;
    bool   sunCast;     // DH-2186 — this vertex cast `glossSunAimed`…
    bool   sunAimed;    // …and the one before it did
    bool   lobeCoat;    // `lobe` is the stack's COAT lobe (else its specular one) — the wavefront's packing reads it
    bool   bruteV; float3 bruteWdA;                 // the brute-force instrument (8192)
    PathGlossyLobe lobe, lobeC;
    // DH-1363 inc. 2b — the vertex's whole stack for its NEE (`st.on` at a vertex with material data), the
    // continuation's lobe pick probabilities (diffuse, spec, coat) for the MIS mixture density, and `Tnee`: the
    // throughput that ARRIVED at the vertex — the NEE's throughput, without the continuation's lobe weight.
    PathStack st;
    float3 pick;
    float3 Tnee;
    float3 Lenv;        // DH-1304 — the AOV variant's `environment` share
    uint   rcN;
    uint   rcSlot[kRCMaxVerts]; float3 rcT[kRCMaxVerts]; float3 rcL[kRCMaxVerts];
    // Carried from a vertex's open half to its close half: the continuation, its VNDF density (spec
    // vertices), and the vertex's summed aperture weight (the portal crossing's MIS).
    float3 dir; float pdfSpec; float wSum;
};

static inline void pathInit(thread PathState& s, float3 P0, float3 N0, uint primaryLayerBits, uint prim) {
    s.prim = prim;
    s.L = float3(0.0); s.T = float3(1.0);
    s.P = P0; s.N = N0;
    s.layerBits = primaryLayerBits;
    s.v = 0u;
    s.specV = false; s.lobeCoat = false; s.bruteV = false; s.bruteWdA = float3(0.0);
    s.lobe = pathGlossyLobe(N0, N0, float3(0.04), 1.0, float3(0.0), float4(1.0, 0.0, 1.0, 0.0));
    s.lobeC = s.lobe;
    s.st.on = false; s.st.WdA = float3(0.0); s.st.lobe = s.lobe; s.st.lobeC = s.lobe;
    s.pick = float3(1.0, 0.0, 0.0);
    s.Tnee = s.T;
    s.Lenv = float3(0.0);
    s.rcN = 0u; s.sunCast = s.sunAimed = false;
    s.dir = N0; s.pdfSpec = 0.0; s.wSum = 0.0;
}

/// The open half of vertex `s.v`: its NEE, then the continuation's direction into `s.dir`. With `Defer`, the
/// sun's and the picked local light's shadow rays come back in `sunReq` / `locReq` with their contributions
/// (`sunC` / `locC`, already × the arriving throughput) to add once the ray is proven unblocked; without, they
/// are traced here and nothing comes back.
template <bool Defer, typename Isect>
static inline bool pathVertexOpen(thread PathState& s, thread Isect& isect, instance_acceleration_structure accel,
                                  PathCtx c, uint sampleIndex, uint2 gid,
                                  constant RTInstUniforms& u, SecondaryScene sec,
                                  texture2d<float, access::sample> skyEquirect,
                                  texturecube<float, access::sample> irrCube,
                                  texture2d_array<float, access::sample> albedoAtlas,
                                  thread uint& seed,
                                  thread PathShadowReq& sunReq, thread float3& sunC,
                                  thread PathShadowReq& locReq, thread float3& locC,
                                  texture2d<half, access::sample> dfgLUT,
                                  const device float* guide = nullptr)   // DH-1884 — this pixel's aim, at the primary only
{
    uint v = s.v;
    const bool aimed = guide != nullptr && v == 0u && !s.specV && !s.st.on;
    uint dimSalt = 0x50415448u + v * kPathDimsPerVertex;   // 'PATH'
    uint lightSalt = 0x4C495445u + v * kPathLightDimsPerVertex;   // 'LITE' (DH-1011)
    float3 P = s.P, N = s.N;
    uint layerBits = s.layerBits;
    float tMin = c.tMin;
    float3 Ld = c.Ld;
    uint portalCount = c.portalCount;
    float3 Pofs = P + N * tMin;
    float3 Lv = float3(0.0);
    float3 LvBrute = float3(0.0);            // DH-1308 instrument (8192): window NEE with the whole stack
    sunReq.on = false; locReq.on = false; sunC = float3(0.0); locC = float3(0.0);
    // ── NEE: sun + local lights (secondary vertices) ──
    if (v > 0u) {
        float nl = saturate(dot(N, Ld));
        if (nl > 0.0 && any(u.sunColor > 0.0) && (u.pathFlags & kPathFlagDebugNoSun) == 0u) {
            float2 sq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 3u);
            ray sr; sr.origin = Pofs;
            sr.direction = coneSample(Ld, u.sunSoftnessRad, sq.x, sq.y);
            sr.min_distance = tMin; sr.max_distance = 1e4;
            bool blocked = false;
            if (Defer) {
                sunReq.o = sr.origin; sunReq.d = sr.direction; sunReq.tmin = tMin; sunReq.tmax = 1e4; sunReq.on = true;
            } else {
                isect.accept_any_intersection(true);
                blocked = isect.intersect(sr, accel, u.transportRayMask).type != intersection_type::none;
                isect.accept_any_intersection(false);
            }
            if (!blocked) {
                float cT = illumiCloudSunTransmittance(sec.cloudShadow, P, Ld);   // DH-1462
                float3 add;
                if (!s.st.on) {
                    add = u.sunColor * cT * nl * (1.0 / M_PI_F);
                } else {
                    // DH-1363 inc. 2b — the whole stack's sun: the diffuse share at full weight (its
                    // continuation never credits a sun hit), the glossy lobes toward the sun's DISC with
                    // the lamp roughness floor, power-heuristic against the continuation's chance of finding
                    // the cone (the mixture density, `sunHit` in the close half is the other half).
                    float ps, pc;
                    const float sunMinA = s.st.split ? max(c.lampMinAlpha, kPathSplitSunMinAlpha) : c.lampMinAlpha;
                    float3 fS = pathGlossyEvalSource(s.st.lobe, sr.direction, 0.5 * u.sunSoftnessRad, sunMinA, ps)
                              + pathGlossyEvalSource(s.st.lobeC, sr.direction, 0.5 * u.sunSoftnessRad, sunMinA, pc);
                    float3 sunMatte = s.st.WdA;
                    if (s.st.split) { sunMatte = float3(0.0); ps = pc = 0.0; fS = pathLevelSunCounted(v, N, c.rcRead, s.sunAimed, u) ? float3(0.0) : pathGlossyWide(s.st.lobe, sr.direction, sunMinA, dfgLUT) + pathGlossyWide(s.st.lobeC, sr.direction, sunMinA, dfgLUT); }
                    float rB = (s.pick.y * ps + s.pick.z * pc) * c.sunOmega;    // p_B / p_L
                    float nlS = saturate(dot(N, sr.direction));
                    add = u.sunColor * cT * nlS * (sunMatte * (1.0 / M_PI_F) + fS / (1.0 + rB * rB));
                }
                add *= pathPanesCrossed(u, sec, Pofs, sr.direction, INFINITY);   // DH-2041 — sunlight on this vertex came through the glass
                if (Defer) sunC = add; else Lv += add;
            }
        }
        if ((u.pathFlags & kPathFlagDebugNoLocal) != 0u) {
            // instrument: no local lights at path vertices
        } else if (!c.lightSampling) {
            // Unshadowed (the shared fill), so the layer mask is what keeps a lamp in its room.
            Lv += c.lampNear ? pathLampSum(P, N, layerBits, c.pVert, sec, c.nearLevers)
                             : secondaryLocalLightFill(P, N, layerBits, c.pVert, sec);
            // Area EMITTERS (light strips, skylight lenses) — the apertures are sampled below.
            if (c.emitterCount > 0u) {
                SecondaryShadeParams pA = c.pVert; pA.areaLightCount = c.emitterCount;
                Lv += secondaryAreaLightFill(isect, accel, P, N, layerBits, pA, sec, seed, true);
            }
        } else {
            // DH-1011 — the lamps stay the deterministic unshadowed sum unless they are to be
            // shadowed; the emitters (and then the lamps) are ONE pick + ONE ray.
            if (!c.lampShadows) Lv += s.st.on ? pathLampSumGlossy(P, N, layerBits, c.pVert, sec, c.nearLevers, s.st, u.pathGlossyLampSize, c.lampMinAlpha)
                                    : c.lampNear ? pathLampSum(P, N, layerBits, c.pVert, sec, c.nearLevers)
                                                 : secondaryLocalLightFill(P, N, layerBits, c.pVert, sec);
            float3 cl = pathSampleLocalLights<Defer>(isect, accel, P, N, Pofs, layerBits, c.lampShadows, true,
                                                     c.emitterCount, c.pVert, sec, u, sampleIndex, lightSalt, gid, s.st.on, s.st,
                                                     locReq);
            if (Defer && locReq.on) locC = cl; else Lv += cl;
        }
    }

    // ── NEE: one window aperture ──
    // Weights are evaluated ONCE per vertex (an LTC form factor each) and reused by the pick;
    // a scene with more apertures than the cache re-evaluates for the pick.
    float wCache[kPathPortalCache];
    float wSum = 0.0;
    float3 primNEE = float3(1.0);
    if ((u.pathFlags & kPathFlagDebugNoApertures) == 0u)
    for (uint i = 0u; i < portalCount; ++i) {
        float w = pathPortalWeightAt(sec.areaLights[i], P, N, layerBits, c.lightSampling);
        if (i < kPathPortalCache) wCache[i] = w;
        wSum += w;
    }
    s.wSum = wSum;
    if (wSum > 0.0) {
        float2 sel = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 2u);
        // `pickU` (not `pick`): DH-1891 — a scalar named `pick` here shadowed the vertex's lobe-pick
        // probabilities, so the stack MIS below weighted the window NEE against a random number.
        float pickU = sel.x * wSum, acc = 0.0, pj = 0.0;
        uint j = portalCount;
        for (uint i = 0u; i < portalCount; ++i) {
            float w = (i < kPathPortalCache) ? wCache[i] : pathPortalWeightAt(sec.areaLights[i], P, N, layerBits, c.lightSampling);
            acc += w;
            if (w > 0.0 && (pickU < acc || i + 1u == portalCount)) { j = i; pj = w / wSum; break; }
        }
        if (j < portalCount && pj > 0.0) {
            RTAreaLight al = sec.areaLights[j];
            float2 pq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 1u);
            float3 X = al.center + al.ex * (pq.x * 2.0 - 1.0) + al.ey * (pq.y * 2.0 - 1.0);
            float3 toX = X - Pofs;
            float dist = length(toX);
            float3 d = toX / max(dist, 1e-6);
            float cosR = dot(N, d);
            if (v == 0u) primNEE = pathPrimaryEON(u, s.prim, N, P, d);
            float3 nL = cross(al.ex, al.ey);
            float area4 = 4.0 * length(nL);                     // |2ex × 2ey|
            float cosL = abs(dot(normalize(nL), d));
            if (cosR > 0.0 && cosL > 1e-4 && dist > 1e-4) {
                float hitDist;
                float3 Lo = pathSkyOrOutdoor(isect, accel, Pofs, d, tMin, u, c.pOut, sec,
                                             skyEquirect, irrCube, albedoAtlas, seed, hitDist);
                if (hitDist > dist - 2e-3) {
                    // The aperture's OPACITY (1 − pane transmittance): 0 ⇒ an open hole.
                    float tPane = 1.0 - saturate(al.apertureOpacity);
                    float pdfW = dist * dist / (area4 * cosL);          // area → solid angle
                    if (s.st.on) {
                        // DH-1363 inc. 2b — the whole stack's view of the window, MIS'd against the
                        // continuation's MIXTURE density (the crossing below uses the same density).
                        float pMix;
                        float3 fT = pathStackEval(s.st, N, d, s.pick, pMix);      // π·f_total
                        float pL = pj * pdfW;
                        float misW = (pL * pL) / max(pL * pL + pMix * pMix, 1e-30);
                        Lv += Lo * tPane * cosR * misW * fT / (M_PI_F * pL);
                    } else {
                    // DH-1011 — power-heuristic weight against the continuation's density.
                    float misW = 1.0;
                    if (c.lightSampling) {
                        float pL = pj * pdfW, pB = cosR * (1.0 / M_PI_F);   // both per steradian
                        if (aimed) pB *= guide[kGuideN + pathGuideCell(pathGuidePoint(N, d))];
                        misW = (pL * pL) / max(pL * pL + pB * pB, 1e-30);
                    }
                    if (s.bruteV) {   // instrument: the whole stack against the window (pB = cosθ/π above)
                        float pd0, pd1;
                        float3 fT = s.bruteWdA + M_PI_F * (pathGlossyEval(s.lobe, d, pd0) + pathGlossyEval(s.lobeC, d, pd1));
                        LvBrute += Lo * tPane * cosR * misW * fT / (M_PI_F * pj * pdfW);
                    } else
                    Lv += Lo * tPane * cosR * misW / (M_PI_F * pj * pdfW);
                    }
                }
            }
        }
    }
    if (s.bruteV) Lv = Lv * s.bruteWdA + LvBrute;   // instrument: sun/lamps the diffuse share only
    if (v == 0u) Lv *= primNEE;                     // DH-2076 — at the primary, `Lv` is the window aperture alone
    float3 Tw = s.st.on ? s.Tnee : s.T;             // DH-1363 inc. 2b — the stack's NEE rides the arriving throughput
    s.L += Tw * Lv;
    if (Defer) {
        float3 bw = s.bruteV ? s.bruteWdA : float3(1.0);
        sunC *= Tw * bw; locC *= Tw * bw;
    }
    if (kRTAOVEnabled && v == 0u) s.Lenv += Tw * Lv;   // DH-1304 — at the primary, `Lv` is the window aperture alone
    if (v == c.maxB) return false;

    // ── Continuation (cosine) ──
    float2 bq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 0u);
    float3 dir;
    float pdfSpec = 0.0;                     // DH-1308 — the VNDF density of `dir` (spec vertices)
    if (s.bruteV) {
        dir = illumiCosineHemisphereAxisSafe(N, bq);
        float pd0, pd1;
        s.T *= s.bruteWdA + M_PI_F * (pathGlossyEval(s.lobe, dir, pd0) + pathGlossyEval(s.lobeC, dir, pd1));
    } else if (!s.specV) {
        if (aimed) { bq = pathGuideWarp(guide, bq, pdfSpec); s.T /= pdfSpec; }   // DH-1884 — `pdfSpec` carries density / cosine density
        dir = illumiCosineHemisphereAxisSafe(N, bq);
        if (v == 0u) s.T *= pathPrimaryEON(u, s.prim, N, P, dir);
    } else {
        float3 w = pathGlossySample(s.lobe, bq, dir, pdfSpec);
        if (pdfSpec <= 0.0 || all(w <= 0.0)) return false;     // reflected below the horizon: no light
        s.T *= w;                                          // f·cosθ / pdf
    }
    s.dir = dir; s.pdfSpec = pdfSpec;
    return true;
}

/// The close half of vertex `s.v`: `res` is what its continuation (`s.dir` from P + N·tMin) found.
template <typename Isect>
static inline bool pathVertexClose(thread PathState& s, PathRes res,
                                   thread Isect& isect, instance_acceleration_structure accel,
                                   PathCtx c, uint sampleIndex, uint2 gid,
                                   constant RTInstUniforms& u, SecondaryScene sec,
                                   texture2d<float, access::sample> skyEquirect,
                                   texturecube<float, access::sample> irrCube,
                                   texture2d_array<float, access::sample> albedoAtlas,
                                   thread uint& seed,
                                   device atomic_uint* rcKeys, device atomic_float* rcData,
                                   texture2d<half, access::sample> dfgLUT)
{
    uint v = s.v;
    uint dimSalt = 0x50415448u + v * kPathDimsPerVertex;   // 'PATH'
    float3 P = s.P, N = s.N;
    uint layerBits = s.layerBits;
    uint portalCount = c.portalCount;
    float3 Pofs = P + N * c.tMin;
    float3 dir = s.dir;
    float pdfSpec = s.pdfSpec;
    bool specV = s.specV;
    // DH-1308 — the sun's cone found by a GLOSSY continuation that escapes to the sky: the other
    // half of the sun's MIS (NEE above). Unshadowed by construction (the ray escaped); like the
    // NEE ray, a pane does not attenuate it.
    float3 sunHit = float3(0.0);
    if (specV && c.sunOn && length(dir - c.Ld) <= c.sunChord && dot(N, c.Ld) > 0.0) {
        float rB = pdfSpec * c.sunOmega;                   // p_B / p_L
        if (s.st.on) {                                     // DH-1363 inc. 2b — the mixture density, as the NEE's weight
            float ps, pc;
            pathGlossyEval(s.st.lobe, dir, ps); pathGlossyEval(s.st.lobeC, dir, pc);
            rB = (s.pick.y * ps + s.pick.z * pc) * c.sunOmega;
        }
        if (!s.st.split) sunHit = (u.sunColor / c.sunOmega) * (rB * rB / (1.0 + rB * rB));
    }
    float tHit = (res.type != intersection_type::none) ? res.distance : INFINITY;
    s.T *= pathPanesCrossed(u, sec, Pofs, dir, tHit);   // DH-2041
    if (c.lightSampling) {
        // DH-1011 — a continuation that leaves through a portal is the OTHER strategy for the
        // aperture integral: keep it, MIS-weighted against the aperture sample's density for
        // this direction, then end the path there exactly as the aperture sample does.
        uint kc = portalCount; float tcMin = tHit;
        for (uint i = 0u; i < portalCount; ++i) {
            float tc = pathPortalCrossing(sec.areaLights[i], Pofs, dir);
            if (tc > 0.0 && tc < tcMin) { tcMin = tc; kc = i; }
        }
        if (kc < portalCount && (u.pathFlags & kPathFlagDebugNoApertures) != 0u) return false;
        if (kc < portalCount) {
            RTAreaLight al = sec.areaLights[kc];
            // The open half's weight for this portal (the same function of the same vertex; recomputed — only
            // the crossing portal's is needed, and the open half's cache lives in its own frame).
            float wk = pathPortalWeightAt(al, P, N, layerBits, c.lightSampling);
            float wSum = s.wSum;
            float pL = 0.0;
            float3 nL = cross(al.ex, al.ey);
            float area4 = 4.0 * length(nL);
            float cosL = abs(dot(normalize(nL), dir));
            if (wSum > 0.0 && wk > 0.0 && cosL > 1e-4 && area4 > 0.0)
                pL = (wk / wSum) * (tcMin * tcMin) / (area4 * cosL);
            float pB = specV ? pdfSpec : max(dot(N, dir), 0.0) * (1.0 / M_PI_F);
            if (!specV && v == 0u && pdfSpec > 0.0) pB *= pdfSpec;   // DH-1884 — an aimed first bounce
            if (s.st.on) { float pMix; pathStackEval(s.st, N, dir, s.pick, pMix); pB = pMix; }   // DH-1363 inc. 2b
            float misW = (pB * pB) / max(pB * pB + pL * pL, 1e-30);
            float tPane = 1.0 - saturate(al.apertureOpacity);
            float3 Lo = pathOutdoorFromResult(isect, accel, res, Pofs, dir, u, c.pOut, sec,
                                              skyEquirect, irrCube, albedoAtlas, seed);
            s.L += s.T * Lo * tPane * misW;
            if (kRTAOVEnabled && v == 0u) s.Lenv += s.T * Lo * tPane * misW;   // DH-1304 — the outdoors through a window, from the primary
            if (specV && res.type == intersection_type::none) s.L += s.T * sunHit;   // DH-1308
            return false;
        }
    } else {
        bool throughPortal = false;
        for (uint i = 0u; i < portalCount && !throughPortal; ++i) {
            float tc = pathPortalCrossing(sec.areaLights[i], Pofs, dir);
            throughPortal = tc > 0.0 && tc < tHit;
        }
        if (throughPortal) return false;      // the aperture estimator owns that direction
    }
    if (res.type == intersection_type::none) {
        constexpr sampler skySamp(filter::linear, address::repeat);
        float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(dir)).rgb;
        if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(pathLuma(sky)), u.scotopicDesaturation);
        s.L += s.T * sky * u.skyIntensity;
        if (kRTAOVEnabled && v == 0u) s.Lenv += s.T * sky * u.skyIntensity;   // DH-1304 — the sky the primary's own segment found
        if (specV) s.L += s.T * sunHit;                      // DH-1308
        return false;
    }
    if (res.type != intersection_type::triangle) return false;   // curves: opaque, unlit (rare)
    SecondaryHit h;
    h.P = Pofs + dir * res.distance;
    h.N = hitWorldNormal(res.instance_id, res.primitive_id, sec.insts, sec.objNormal);
    if (dot(h.N, dir) > 0.0) h.N = -h.N;
    h.bary = res.triangle_barycentric_coord;
    h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
    h.muO = saturate(-dot(h.N, dir));
    if ((u.pathFlags & kPathFlagDebugNoEmissionHits) == 0u
        && ((specV && !s.st.split) || !secondaryGlowCounted(h.instanceID, sec.insts))) s.L += s.T * secondaryEmission(h.instanceID, sec.insts);
    // DH-1308 — the hit's LOBE, picked before the radiance cache is consulted: the cache holds the
    // light a surface sends back DIFFUSELY (view-independent), so only a diffuse pick may read or
    // write it. Picks ∝ the layer albedos (coat Ec, specular (1−Ec)·envSpec, diffuse (1−Ec)(1−m)
    // (1−envSpec)·A); the pick's weight `lobeW` divides by its probability. A row without material
    // data (glass, a curve, a host that never packs) stays the legacy Lambert vertex.
    float3 Ahit = float3(0.0);
    float3 lobeW = float3(1.0);              // diffuse: × Ahit as well; spec: 1 / its pick probability
    float3 rrAlb = float3(1.0);              // the picked lobe's albedo — the roulette's estimate
    bool specNext = false, bruteNext = false, coatNext = false;
    // Daydream DH-1942 — a METAL never makes a matte pick, so its cell stayed empty, and a reflection that found it (a pane
    // mirroring a chrome shower head) shaded it afresh as matte paint: 30x too bright beside a lamp. Its cell holds all
    // that leaves it, for those readers alone; a path that meets a metal always mirrors on.
    bool metalCell = false;
    float3 bruteWdANext = float3(0.0);
    PathGlossyLobe nextLobe = s.lobe, nextLobeC = s.lobeC;
    float3 glossA = float3(0.0);
        PathStack stNext; stNext.on = false; stNext.WdA = float3(0.0); stNext.lobe = s.lobe; stNext.lobeC = s.lobe;
    float3 pickNext = float3(1.0, 0.0, 0.0);
    if (c.glossy) {
        Ahit = saturate(secondaryAlbedo(h, c.pFull, sec, albedoAtlas));
        float2 mr = secondaryMaterial(h.instanceID, sec.insts);
        if (mr.x >= 0.0) {
            constexpr sampler lutSmp(filter::linear, address::clamp_to_edge);
            float3 wo = -dir;
            float NdotVh = saturate(dot(h.N, wo));
            float m = mr.x, rB = max(c.glossyMinR, mr.y); metalCell = m >= 0.5;
            float4 lutB = float4(dfgLUT.sample(lutSmp, float2(NdotVh, rB)));
            // DH-1300 — the hit's own dielectric F0 (its layer record, by TLAS id = raster slot); DH-1298 —
            // under its coat, the relative IOR, and the coat's own F0, colour and darkening below.
            MaterialLayers mlHit = illumiMaterialLayersAt(sec.layerInsts, h.instanceID, sec.layerCount);
            float2 ccHit = secondaryCoat(h.instanceID, sec.insts);
            float3 F0 = mix(ccHit.x > 0.0 ? illumiDielectricF0UnderCoat(mlHit, ccHit.x) : illumiDielectricF0(mlHit),
                            Ahit, m);
            float3 Es = saturate(layeredEnvSpecular(F0, lutB.xy));
            float2 cc = secondaryCoat(h.instanceID, sec.insts);
            float ccS = max(cc.x, 0.0), rC = max(c.glossyMinR, cc.y), Ec = 0.0;
            float4 lutC = lutB;
            if (ccS > 0.0) {
                lutC = float4(dfgLUT.sample(lutSmp, float2(NdotVh, rC)));
                Ec = saturate(ccS * layeredEnvSpecular(float3(illumiCoatF0(mlHit)), lutC.xy).x);
            }
            // DH-1298 — everything under the coat takes its colour; the diffuse its darkening.
            float3 under = (1.0 - Ec) * (ccS > 0.0 ? mix(float3(1.0), illumiCoatColor(mlHit), saturate(ccS)) : float3(1.0));
            float3 Wd = under * (1.0 - m) * (1.0 - Es) * illumiCoatDarkening(mlHit, Ahit, ccS);
            // DH-1301 — the diffuse share's EON factor, folded into its layer weight so the pick, the
            // stack's NEE (`WdA`), the lobe weight and the radiance cache (which keeps Lambert A·E/π)
            // all see it. Exactly 1 for a row without a diffuse roughness.
            if (c.diffRoughOn) Wd *= secondaryEONRatio(Ahit, h.instanceID, h.muO, sec.insts);
            float wD = pathLuma(Wd * Ahit), wS = pathLuma(under * Es), wC = Ec;
            // INSTRUMENT (`kPathFlagDebugGlossyDiffuseOnly`): never pick a glossy lobe — the vertex is
            // the layered model's diffuse share alone, so a frame reads (1 − Es)·A against the Lambert A.
            if ((u.pathFlags & kPathFlagDebugGlossyDiffuseOnly) != 0u) { wS = 0.0; wC = 0.0; }
            float wT = wD + wS + wC;
            if (wT <= 0.0) return false;                // a black metal: nothing leaves this hit
            // DH-1363 inc. 2b — the next vertex's NEE sees the whole stack; the pick below is the continuation's.
            stNext.on = (u.pathFlags & kPathFlagDebugGlossyBrute) == 0u;
            stNext.WdA = Wd * Ahit; glossA = under * Es + Ec;
            stNext.lobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
            stNext.lobeC = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
            pickNext = float3(wD, wS, wC) / wT;
            float xi = pathSobol2D(u.pathNetLog, sampleIndex, gid, 0x474C4F53u + v).x * wT;   // 'GLOS'
            if ((u.pathFlags & kPathFlagDebugGlossyBrute) != 0u) {
                bruteNext = true;
                nextLobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
                nextLobeC = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
                bruteWdANext = Wd * Ahit;
                lobeW = float3(1.0); rrAlb = Wd * Ahit + under * Es + Ec;
            } else if (xi < wS && wS > 0.0) {
                specNext = true;
                nextLobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
                lobeW = float3(wT / wS); rrAlb = under * Es;
            } else if (xi < wS + wC && wC > 0.0) {
                specNext = true; coatNext = true;
                nextLobe = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
                lobeW = float3(wT / wC); rrAlb = float3(Ec);
            } else {
                if (wD <= 0.0) return false;
                lobeW = Wd * (wT / wD);
            }
        }
    }
    // Signack S5 (DH-1461 / DH-1361) — a THIN SHEET (a leaf, a sheer, a paper shade): the instance's
    // transmission ratio rides `nrm2.w` (IlluminatoramaLeafOptics.h). One more lobe, picked ∝ its
    // albedo against the reflecting stack: TRANSMIT ⇒ the path crosses to the far side (the next
    // vertex's frame is −N, so its NEE sees the sun / sky / windows BEHIND the sheet and its
    // continuation leaves from there), weight τ/pT; REFLECT ⇒ the stack above, weight 1/(1 − pT).
    // τ is capped by 1 − A so a bright sheet never returns more than it receives. A sheet vertex
    // neither reads nor writes the radiance cache (its cell would mix both faces' light).
    bool thinV = false, thinT = false;
    float3 thinW = float3(1.0);
    if ((u.pathFlags & kPathFlagThinTransmission) != 0u) {
        float ratio = thinSheetRatioFromLane(sec.insts[h.instanceID].nrm2.w);
        if (ratio > 0.0) {
            thinV = true;
            float3 Ath = c.glossy ? Ahit : saturate(secondaryAlbedo(h, c.pFull, sec, albedoAtlas));
            float3 tau = min(thinSheetTransmittance(Ath, ratio), max(1.0 - Ath, 0.0));
            float pT = pathLuma(tau) / max(pathLuma(tau) + pathLuma(Ath), 1e-6);
            float xi = pathSobol2D(u.pathNetLog, sampleIndex, gid, 0x5448494Eu + v).y;   // 'THIN'
            if (pT > 0.0 && xi < pT) {
                thinT = true; thinW = tau / pT;
                specNext = false; bruteNext = false;
            } else {
                thinW = float3(1.0 / max(1.0 - pT, 1e-4));
            }
        }
    }
    // DH-1344 — the radiance cache at this vertex (vertex index v + 1), BEFORE its albedo and its Russian
    // roulette: the cached mean is the vertex's whole outgoing radiance, roulette included, so a read after
    // the roulette (with the throughput from before its 1/q) came out q× dark — 0.17 st, at any cell size.
    // DH-1308 — with glossy vertices a cell holds the LAMBERT radiance A·E/π of the diffuse picks only,
    // and a diffuse pick reads it × its own layer weight / pick probability (`lobeW`).
    // DH-1301 — the LAMBERT vertex's EON factor (a glossy vertex folds its own into `Wd` above). Applied
    // with the throughput the cache is read and recorded with, so a cell keeps the Lambert A·E/π.
    float3 Alam = float3(0.0), eonL = float3(1.0);
    if (!c.glossy && !thinT) {
        Alam = saturate(secondaryAlbedo(h, c.pFull, sec, albedoAtlas));
        if (c.diffRoughOn) eonL = secondaryEONRatio(Alam, h.instanceID, h.muO, sec.insts);
        if (!thinV && (u.pathFlags & kPathFlagMatteTotal) != 0u) {
            float3 shine;
            eonL = pathStackOverLambert(h, dir, Alam, eonL, sec, dfgLUT, shine);
            s.L -= s.T * pathLevelShineSun(isect, accel, h, shine, v, c.rcRead, u, sec, c.pFull, seed);   // DH-2196
        }
    }
    if (c.rcRead && !specNext && !metalCell && !thinV && (v + 1u >= kRCMinVertex || res.distance > kRCFirstMinCells * c.rcCell)) {
        uint sl = rcFind(rcKeys, rcKey(h.P, h.N, c.rcCell), false);
        if (sl != 0xFFFFFFFFu) {
            float cnt = atomic_load_explicit(&rcData[sl * 4u + 3u], memory_order_relaxed);
            if (cnt >= float(kRCMinCount)) {
                float3 Tr = c.glossy ? s.T * lobeW : s.T * eonL;
                s.L += Tr * float3(atomic_load_explicit(&rcData[sl * 4u + 0u], memory_order_relaxed),
                                   atomic_load_explicit(&rcData[sl * 4u + 1u], memory_order_relaxed),
                                   atomic_load_explicit(&rcData[sl * 4u + 2u], memory_order_relaxed)) / cnt;
                return false;
            }
        }
    }
    if (c.rcWrite && (!specNext || metalCell) && !thinV && s.rcN < kRCMaxVerts) {    // record it, to write its suffix at the end
        s.rcSlot[s.rcN] = rcFind(rcKeys, rcKey(h.P, h.N, c.rcCell), true);
        s.rcT[s.rcN] = metalCell ? s.T : c.glossy ? s.T * lobeW : s.T * eonL; s.rcL[s.rcN] = s.L;
        ++s.rcN;
    }
    if (thinV && !thinT) s.T *= thinW;             // Signack S5 — the reflect branch's 1/(1 − pT)
    s.Tnee = s.T;                                   // DH-1363 inc. 2b — what arrived at this vertex
    if (thinT) {
        // Signack S5 — crossed the sheet: a Lambert vertex on its far face.
        s.T *= thinW;
        s.specV = false; s.bruteV = false; s.st.on = false; s.pick = float3(1.0, 0.0, 0.0);
    } else if (c.glossy) {
        s.T *= (specNext || bruteNext) ? lobeW : lobeW * Ahit;
        s.specV = specNext; s.lobe = nextLobe; s.lobeCoat = coatNext;
        s.bruteV = bruteNext; s.lobeC = nextLobeC; s.bruteWdA = bruteWdANext;
        s.st = stNext; s.pick = pickNext;
        if (c.rcRead || c.rcWrite) pathSplitStack(specNext, glossA, s.st, s.pick, s.Tnee);   // DH-1892
    } else {
    s.T *= Alam * eonL;                             // DH-1301 — eonL is exactly 1 without a diffuse roughness
    }
    // DH-2186 — a matte vertex whose light goes into the cache finds the sun mirrored off a floor or a deck by the same
    // aimed ray as the picture's own points. Spread by the split vertex's wide lobe, a deck's hot patch on a wall lit the
    // ceiling above it no more than it lit the far end of the room.
    if (kRTPathSunCast) {
        s.sunAimed = s.sunCast;
        s.sunCast = c.glossy && c.rcWrite && v < kRCMaxVerts && !specNext && !bruteNext && !thinV && v + 1u < c.maxB && (u.reflSampling & 16u) != 0u;
        if (s.sunCast && rnd(seed) < kSunCastOdds)
            s.L += s.T / kSunCastOdds * glossSunAimed(isect, accel, h.P + h.N * c.tMin, h.N, c.Ld, u, sec, c.pFull, albedoAtlas, dfgLUT, seed);
    }
    s.P = h.P; s.N = thinT ? -h.N : h.N;
    s.layerBits = secondaryLayerBits(h.instanceID, sec.insts);
    if (v >= 1u) {
        // DH-1308 — a glossy pick's T is still 1/p (its lobe weight lands with the continuation), so
        // the roulette judges it by the lobe's albedo instead; 1 for every other vertex (unchanged).
        float3 Tq = (specNext || bruteNext) ? s.T * rrAlb : s.T;
        float q = clamp(max(Tq.r, max(Tq.g, Tq.b)), 0.05, 0.95);
        float2 rr = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 2u);
        if (rr.y >= q) return false;
        s.T /= q; s.Tnee /= q;
    }
    s.v = v + 1u;
    return true;
}

/// The path's end: every recorded vertex's radiance-cache write, then the clamp.
static inline float3 pathFinish(thread PathState& s, device atomic_float* rcData, PathCtx c,
                                constant RTInstUniforms& u, thread float3& LenvOut)
{
    float3 L = s.L;
    float3 Lenv = s.Lenv;
    // DH-1344 — write every recorded vertex's own suffix estimate (the radiance it sent back along the path).
    if (c.rcWrite) {
        for (uint k = 0u; k < s.rcN; ++k) {
            uint sl = s.rcSlot[k];
            if (sl == 0xFFFFFFFFu) continue;
            float3 t = s.rcT[k];
            if (any(t <= 1e-6)) continue;
            float3 Lo = max(float3(0.0), (L - s.rcL[k]) / t);
            atomic_fetch_add_explicit(&rcData[sl * 4u + 0u], Lo.r, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[sl * 4u + 1u], Lo.g, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[sl * 4u + 2u], Lo.b, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[sl * 4u + 3u], 1.0, memory_order_relaxed);
        }
    }
    if (u.pathClamp > 0.0) {
        float l = pathLuma(L);
        if (l > u.pathClamp) { L *= u.pathClamp / l; if (kRTAOVEnabled) Lenv *= u.pathClamp / l; }
    }
    if (kRTAOVEnabled) LenvOut = Lenv;
    return L;
}

// The MEGAKERNEL's walk — kept as its own loop (not `pathVertexOpen` / `pathVertexClose` back to back): built on
// the shared halves it measured ~5 % slower per export frame (ABAB on 4000 Sunset VIVO, DH-1879 step 2), so the
// shipped lane keeps this body and the wavefront lane runs the halves. The `PathWavefront` gate holds the two
// to one picture; a change to either walk goes into both.
template <typename Isect>
static inline float3 illumiPathTraceIncoming(thread Isect& isect, instance_acceleration_structure accel,
                                             float3 P0, float3 N0, uint primaryLayerBits,
                                             uint sampleIndex, uint2 gid,
                                             constant RTInstUniforms& u, SecondaryScene sec,
                                             SecondaryShadeParams pFull,
                                             texture2d<float, access::sample> skyEquirect,
                                             texturecube<float, access::sample> irrCube,
                                             texture2d_array<float, access::sample> albedoAtlas,
                                             thread uint& seed,
                                             device atomic_uint* rcKeys, device atomic_float* rcData,
                                             texture2d<half, access::sample> dfgLUT,
                                             // DH-1304 — OUT: the part of the returned radiance that reached the
                                             // primary WITHOUT a bounce off geometry (the sky its first segment
                                             // found, a window aperture sampled from the primary): `environment`.
                                             // The rest is `indirect`. Written only in the AOV variant.
                                             thread float3& LenvOut,
                                             // DH-1879 — the first continuation, pre-traced (trace-first variant); null ⇒ trace it here.
                                             const device RTPreHit* preHit,
                                             uint prim)   // DH-2076 — `pathPrimaryPack`
{
    uint portalCount = uint(max(0.0, u.interiorRoomGainMeta.y)), emitterCount = pathEmitterCount(u);
    float3 Lenv = float3(0.0);
    if (kRTAOVEnabled) LenvOut = float3(0.0);
    // DH-1344 — radiance cache: per recorded vertex, its cell, the throughput arriving at it (before its
    // albedo) and the radiance gathered before it, so its own suffix estimate can be written at the end.
    bool rcWrite = u.radCacheCell > 0.0, rcRead = u.radCacheCell < 0.0;
    float rcCell = abs(u.radCacheCell);
    uint rcSlot[kRCMaxVerts]; float3 rcT[kRCMaxVerts]; float3 rcL[kRCMaxVerts];
    uint rcN = 0u;
    // Outdoor radiance seen THROUGH an aperture: full radiance of whatever is out there, with
    // no area lights of its own (they are this lane's apertures, not outdoor sources).
    SecondaryShadeParams pOut = pFull;
    pOut.areaLightCount = 0u;
    // A path vertex's own direct terms: sun + local lights, never the fitted fills.
    SecondaryShadeParams pVert = pFull;
    pVert.skyIntensity = 0.0; pVert.skyAmbient = float3(0.0); pVert.areaLightCount = 0u;
    float  tMin = max(u.rayTMin, 1e-3);
    float3 Ld = normalize(u.sunDir);

    float3 L = float3(0.0);
    float3 T = float3(1.0);
    float3 P = P0, N = N0;
    uint layerBits = primaryLayerBits;   // the vertex's light layers (the local-light / room mask)
    uint maxB = min(u.pathBounces, 32u);
    // DH-1011 — light sampling (see the lane's header comment and `kPathFlag*`).
    bool lightSampling = (u.pathFlags & kPathFlagLightSampling) != 0u;
    bool lampShadows   = (u.pathFlags & kPathFlagLocalShadows) != 0u;
    // DH-1293 — the lamps' near-field levers (see `RTInstUniforms.pathLampMinDist`); DH-1295 —
    // `.z`: each lamp's own physical size (`kPathFlagLampBulbs`). All off ⇒ the shared fill below.
    float3 nearLevers = float3(u.pathLampMinDist, u.pathLampSourceRadius,
                               (u.pathFlags & kPathFlagLampBulbs) != 0u ? 1.0 : 0.0);
    bool lampNear = nearLevers.x != 0.0 || nearLevers.y > 0.0 || nearLevers.z > 0.0;
    // DH-1308 — GLOSSY VERTICES (the vertex-BSDF block in IlluminatoramaBSDF.h). A vertex past the
    // primary samples ONE lobe of its layered stack (coat / specular / diffuse, picked ∝ albedo):
    // `specV` ⇒ this vertex samples `lobe` (GGX) — its NEE terms are weighted by f(ωi) and MIS'd
    // against the lobe's VNDF density, its continuation is a VNDF sample. The PRIMARY (v = 0) stays
    // the diffuse integral it always was: this lane returns the primary's diffuse incoming, and the
    // primary's specular is the RT reflection pass's. Needs light sampling (the partition would drop
    // every glossy continuation through a window) and the DFG LUT (the lobe's albedo is the LUT's);
    // the host sets the bit only with both. It does NOT need the deferred pass's layered switch
    // (`kPathFlagLayeredMultiscatter`): the vertex stack is self-contained, and the app ships with
    // that switch off (DH-1331).
    bool glossy = (u.pathFlags & kPathFlagGlossyVertices) != 0u && lightSampling;
    // DH-1301 — a vertex whose row carries a diffuse roughness reflects with the EON lobe's directional
    // albedo toward where the path came from (`secondaryEONRatio`; IlluminatoramaDiffuseRoughness.h).
    bool diffRoughOn = (u.pathFlags & kPathFlagDiffuseRoughness) != 0u;
    float glossyMinR = max(0.045, u.pathGlossyMinRoughness);
    bool specV = false;
    bool bruteV = false; float3 bruteWdA = float3(0.0);     // the brute-force instrument (8192)
    PathGlossyLobe lobe = pathGlossyLobe(N0, N0, float3(0.04), 1.0, float3(0.0), float4(1.0, 0.0, 1.0, 0.0));
    PathGlossyLobe lobeC = lobe;
    // DH-1363 inc. 2b — the vertex's whole stack for its NEE (`st.on` at a vertex with material data), the
    // continuation's lobe pick probabilities (diffuse, spec, coat) for the MIS mixture density, and `Tnee`: the
    // throughput that ARRIVED at the vertex — the NEE's throughput, without the continuation's lobe weight.
    PathStack st; st.on = false; st.WdA = float3(0.0); st.lobe = lobe; st.lobeC = lobe;
    float3 pick = float3(1.0, 0.0, 0.0);
    float3 Tnee = T;
    float lampMinAlpha = u.pathGlossyLampMinRoughness * u.pathGlossyLampMinRoughness;
    // The sun as a light of finite size for the lobe's MIS: a cone of half-angle θ (the same cone the
    // NEE ray is drawn from, uniform in solid angle) of solid angle 4π·sin²(θ/2), chord 2·sin(θ/2).
    float sunHalf = sin(0.5 * u.sunSoftnessRad);
    float sunOmega = max(4.0 * M_PI_F * sunHalf * sunHalf, 1e-12);
    float sunChord = 2.0 * sunHalf;
    bool sunOn = any(u.sunColor > 0.0) && (u.pathFlags & kPathFlagDebugNoSun) == 0u;
    if ((u.pathFlags & kPathFlagDebugPrimaryLocal) != 0u) {
        // INSTRUMENT: the primary's own local-light NEE and nothing else — the traced lamp
        // visibility, readable against the deferred pass's shadow-mapped lamps (DH-1011).
        PathShadowReq noReq;
        return pathSampleLocalLights<false>(isect, accel, P0, N0, P0 + N0 * tMin, layerBits, true, lampShadows,
                                     0u, pVert, sec, u, sampleIndex, 0x4C495445u, gid, false, st, noReq);
    }
    PathShadowReq noReq;
    for (uint v = 0u; v <= maxB; ++v) {
        uint dimSalt = 0x50415448u + v * kPathDimsPerVertex;   // 'PATH'
        uint lightSalt = 0x4C495445u + v * kPathLightDimsPerVertex;   // 'LITE' (DH-1011)
        float3 Pofs = P + N * tMin;
        float3 Lv = float3(0.0);
        float3 LvBrute = float3(0.0);            // DH-1308 instrument (8192): window NEE with the whole stack
        // ── NEE: sun + local lights (secondary vertices) ──
        if (v > 0u) {
            float nl = saturate(dot(N, Ld));
            if (nl > 0.0 && any(u.sunColor > 0.0) && (u.pathFlags & kPathFlagDebugNoSun) == 0u) {
                float2 sq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 3u);
                isect.accept_any_intersection(true);
                ray sr; sr.origin = Pofs;
                sr.direction = coneSample(Ld, u.sunSoftnessRad, sq.x, sq.y);
                sr.min_distance = tMin; sr.max_distance = 1e4;
                bool blocked = isect.intersect(sr, accel, u.transportRayMask).type != intersection_type::none;
                isect.accept_any_intersection(false);
                if (!blocked) {
                    float cT = illumiCloudSunTransmittance(sec.cloudShadow, P, Ld);   // DH-1462
                    cT *= pathPanesCrossed(u, sec, Pofs, sr.direction, INFINITY);   // DH-2041
                    if (!st.on) {
                        Lv += u.sunColor * cT * nl * (1.0 / M_PI_F);
                    } else {
                        // DH-1363 inc. 2b — the whole stack's sun: the diffuse share at full weight (its
                        // continuation never credits a sun hit), the glossy lobes toward the sun's DISC with
                        // the lamp roughness floor, power-heuristic against the continuation's chance of finding
                        // the cone (the mixture density, `sunHit` below is the other half).
                        float ps, pc;
                        const float sunMinA = st.split ? max(lampMinAlpha, kPathSplitSunMinAlpha) : lampMinAlpha;
                        float3 fS = pathGlossyEvalSource(st.lobe, sr.direction, 0.5 * u.sunSoftnessRad, sunMinA, ps)
                                  + pathGlossyEvalSource(st.lobeC, sr.direction, 0.5 * u.sunSoftnessRad, sunMinA, pc);
                        float3 sunMatte = st.WdA;
                        if (st.split) { sunMatte = float3(0.0); ps = pc = 0.0; fS = pathLevelSunCounted(v, N, rcRead, false, u) ? float3(0.0) : pathGlossyWide(st.lobe, sr.direction, sunMinA, dfgLUT) + pathGlossyWide(st.lobeC, sr.direction, sunMinA, dfgLUT); }
                        float rB = (pick.y * ps + pick.z * pc) * sunOmega;    // p_B / p_L
                        float nlS = saturate(dot(N, sr.direction));
                        Lv += u.sunColor * cT * nlS * (sunMatte * (1.0 / M_PI_F) + fS / (1.0 + rB * rB));
                    }
                }
            }
            if ((u.pathFlags & kPathFlagDebugNoLocal) != 0u) {
                // instrument: no local lights at path vertices
            } else if (!lightSampling) {
                // Unshadowed (the shared fill), so the layer mask is what keeps a lamp in its room.
                Lv += lampNear ? pathLampSum(P, N, layerBits, pVert, sec, nearLevers)
                               : secondaryLocalLightFill(P, N, layerBits, pVert, sec);
                // Area EMITTERS (light strips, skylight lenses) — the apertures are sampled below.
                if (emitterCount > 0u) {
                    SecondaryShadeParams pA = pVert; pA.areaLightCount = emitterCount;
                    Lv += secondaryAreaLightFill(isect, accel, P, N, layerBits, pA, sec, seed, true);
                }
            } else {
                // DH-1011 — the lamps stay the deterministic unshadowed sum unless they are to be
                // shadowed; the emitters (and then the lamps) are ONE pick + ONE ray.
                if (!lampShadows) Lv += st.on ? pathLampSumGlossy(P, N, layerBits, pVert, sec, nearLevers, st, u.pathGlossyLampSize, lampMinAlpha)
                                      : lampNear ? pathLampSum(P, N, layerBits, pVert, sec, nearLevers)
                                                 : secondaryLocalLightFill(P, N, layerBits, pVert, sec);
                Lv += pathSampleLocalLights<false>(isect, accel, P, N, Pofs, layerBits, lampShadows, true,
                                            emitterCount, pVert, sec, u, sampleIndex, lightSalt, gid, st.on, st, noReq);
            }
        }

        // ── NEE: one window aperture ──
        // Weights are evaluated ONCE per vertex (an LTC form factor each) and reused by the pick;
        // a scene with more apertures than the cache re-evaluates for the pick.
        float wCache[kPathPortalCache];
        float wSum = 0.0;
        float3 primNEE = float3(1.0);
        if ((u.pathFlags & kPathFlagDebugNoApertures) == 0u)
        for (uint i = 0u; i < portalCount; ++i) {
            float w = pathPortalWeightAt(sec.areaLights[i], P, N, layerBits, lightSampling);
            if (i < kPathPortalCache) wCache[i] = w;
            wSum += w;
        }
        if (wSum > 0.0) {
            float2 sel = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 2u);
            float pickU = sel.x * wSum, acc = 0.0, pj = 0.0;   // not `pick`: DH-1891
            uint j = portalCount;
            for (uint i = 0u; i < portalCount; ++i) {
                float w = (i < kPathPortalCache) ? wCache[i] : pathPortalWeightAt(sec.areaLights[i], P, N, layerBits, lightSampling);
                acc += w;
                if (w > 0.0 && (pickU < acc || i + 1u == portalCount)) { j = i; pj = w / wSum; break; }
            }
            if (j < portalCount && pj > 0.0) {
                RTAreaLight al = sec.areaLights[j];
                float2 pq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 1u);
                float3 X = al.center + al.ex * (pq.x * 2.0 - 1.0) + al.ey * (pq.y * 2.0 - 1.0);
                float3 toX = X - Pofs;
                float dist = length(toX);
                float3 d = toX / max(dist, 1e-6);
                float cosR = dot(N, d);
                if (v == 0u) primNEE = pathPrimaryEON(u, prim, N, P, d);
                float3 nL = cross(al.ex, al.ey);
                float area4 = 4.0 * length(nL);                     // |2ex × 2ey|
                float cosL = abs(dot(normalize(nL), d));
                if (cosR > 0.0 && cosL > 1e-4 && dist > 1e-4) {
                    float hitDist;
                    float3 Lo = pathSkyOrOutdoor(isect, accel, Pofs, d, tMin, u, pOut, sec,
                                                 skyEquirect, irrCube, albedoAtlas, seed, hitDist);
                    if (hitDist > dist - 2e-3) {
                        // The aperture's OPACITY (1 − pane transmittance): 0 ⇒ an open hole.
                        float tPane = 1.0 - saturate(al.apertureOpacity);
                        float pdfW = dist * dist / (area4 * cosL);          // area → solid angle
                        if (st.on) {
                            // DH-1363 inc. 2b — the whole stack's view of the window, MIS'd against the
                            // continuation's MIXTURE density (the crossing below uses the same density).
                            float pMix;
                            float3 fT = pathStackEval(st, N, d, pick, pMix);      // π·f_total
                            float pL = pj * pdfW;
                            float misW = (pL * pL) / max(pL * pL + pMix * pMix, 1e-30);
                            Lv += Lo * tPane * cosR * misW * fT / (M_PI_F * pL);
                        } else {
                        // DH-1011 — power-heuristic weight against the continuation's density.
                        float misW = 1.0;
                        if (lightSampling) {
                            float pL = pj * pdfW, pB = cosR * (1.0 / M_PI_F);   // both per steradian
                            misW = (pL * pL) / max(pL * pL + pB * pB, 1e-30);
                        }
                        if (bruteV) {   // instrument: the whole stack against the window (pB = cosθ/π above)
                            float pd0, pd1;
                            float3 fT = bruteWdA + M_PI_F * (pathGlossyEval(lobe, d, pd0) + pathGlossyEval(lobeC, d, pd1));
                            LvBrute += Lo * tPane * cosR * misW * fT / (M_PI_F * pj * pdfW);
                        } else
                        Lv += Lo * tPane * cosR * misW / (M_PI_F * pj * pdfW);
                        }
                    }
                }
            }
        }
        if (bruteV) Lv = Lv * bruteWdA + LvBrute;   // instrument: sun/lamps the diffuse share only
        if (v == 0u) Lv *= primNEE;                 // DH-2076
        L += (st.on ? Tnee : T) * Lv;               // DH-1363 inc. 2b — the stack's NEE rides the arriving throughput
        if (kRTAOVEnabled && v == 0u) Lenv += (st.on ? Tnee : T) * Lv;   // DH-1304 — at the primary, `Lv` is the window aperture alone
        if (v == maxB) break;

        // ── Continuation (cosine) ──
        float2 bq = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 0u);
        float3 dir;
        float pdfSpec = 0.0;                     // DH-1308 — the VNDF density of `dir` (spec vertices)
        if (bruteV) {
            dir = illumiCosineHemisphereAxisSafe(N, bq);
            float pd0, pd1;
            T *= bruteWdA + M_PI_F * (pathGlossyEval(lobe, dir, pd0) + pathGlossyEval(lobeC, dir, pd1));
        } else if (!specV) {
            dir = illumiCosineHemisphereAxisSafe(N, bq);
            if (v == 0u) T *= pathPrimaryEON(u, prim, N, P, dir);
        } else {
            float3 w = pathGlossySample(lobe, bq, dir, pdfSpec);
            if (pdfSpec <= 0.0 || all(w <= 0.0)) break;     // reflected below the horizon: no light
            T *= w;                                          // f·cosθ / pdf
        }
        // DH-1308 — the sun's cone found by a GLOSSY continuation that escapes to the sky: the other
        // half of the sun's MIS (NEE above). Unshadowed by construction (the ray escaped); like the
        // NEE ray, a pane does not attenuate it.
        float3 sunHit = float3(0.0);
        if (specV && sunOn && length(dir - Ld) <= sunChord && dot(N, Ld) > 0.0) {
            float rB = pdfSpec * sunOmega;                   // p_B / p_L
            if (st.on) {                                     // DH-1363 inc. 2b — the mixture density, as the NEE's weight
                float ps, pc;
                pathGlossyEval(st.lobe, dir, ps); pathGlossyEval(st.lobeC, dir, pc);
                rB = (pick.y * ps + pick.z * pc) * sunOmega;
            }
            if (!st.split) sunHit = (u.sunColor / sunOmega) * (rB * rB / (1.0 + rB * rB));
        }
        isect.accept_any_intersection(false);
        PathRes res;
        if (kRTTraceFirst && v == 0u && preHit != nullptr) {
            res = pathResOf(*preHit);   // DH-1879 — the same ray, traced by `illumi_rt_trace_first`
        } else {
            ray r; r.origin = Pofs; r.direction = dir; r.min_distance = tMin; r.max_distance = 1e4;
            auto ir = isect.intersect(r, accel, u.transportRayMask);
            res = pathResOf(ir);
        }
        float tHit = (res.type != intersection_type::none) ? res.distance : INFINITY;
        T *= pathPanesCrossed(u, sec, Pofs, dir, tHit);   // DH-2041
        if (lightSampling) {
            // DH-1011 — a continuation that leaves through a portal is the OTHER strategy for the
            // aperture integral: keep it, MIS-weighted against the aperture sample's density for
            // this direction, then end the path there exactly as the aperture sample does.
            uint kc = portalCount; float tcMin = tHit;
            for (uint i = 0u; i < portalCount; ++i) {
                float tc = pathPortalCrossing(sec.areaLights[i], Pofs, dir);
                if (tc > 0.0 && tc < tcMin) { tcMin = tc; kc = i; }
            }
            if (kc < portalCount && (u.pathFlags & kPathFlagDebugNoApertures) != 0u) break;
            if (kc < portalCount) {
                RTAreaLight al = sec.areaLights[kc];
                float wk = (kc < kPathPortalCache) ? wCache[kc] : pathPortalWeightAt(al, P, N, layerBits, lightSampling);
                float pL = 0.0;
                float3 nL = cross(al.ex, al.ey);
                float area4 = 4.0 * length(nL);
                float cosL = abs(dot(normalize(nL), dir));
                if (wSum > 0.0 && wk > 0.0 && cosL > 1e-4 && area4 > 0.0)
                    pL = (wk / wSum) * (tcMin * tcMin) / (area4 * cosL);
                float pB = specV ? pdfSpec : max(dot(N, dir), 0.0) * (1.0 / M_PI_F);
                if (st.on) { float pMix; pathStackEval(st, N, dir, pick, pMix); pB = pMix; }   // DH-1363 inc. 2b
                float misW = (pB * pB) / max(pB * pB + pL * pL, 1e-30);
                float tPane = 1.0 - saturate(al.apertureOpacity);
                float3 Lo = pathOutdoorFromResult(isect, accel, res, Pofs, dir, u, pOut, sec,
                                                  skyEquirect, irrCube, albedoAtlas, seed);
                L += T * Lo * tPane * misW;
                if (kRTAOVEnabled && v == 0u) Lenv += T * Lo * tPane * misW;   // DH-1304 — the outdoors through a window, from the primary
                if (specV && res.type == intersection_type::none) L += T * sunHit;   // DH-1308
                break;
            }
        } else {
            bool throughPortal = false;
            for (uint i = 0u; i < portalCount && !throughPortal; ++i) {
                float tc = pathPortalCrossing(sec.areaLights[i], Pofs, dir);
                throughPortal = tc > 0.0 && tc < tHit;
            }
            if (throughPortal) break;             // the aperture estimator owns that direction
        }
        if (res.type == intersection_type::none) {
            constexpr sampler skySamp(filter::linear, address::repeat);
            float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(dir)).rgb;
            if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(pathLuma(sky)), u.scotopicDesaturation);
            L += T * sky * u.skyIntensity;
            if (kRTAOVEnabled && v == 0u) Lenv += T * sky * u.skyIntensity;   // DH-1304 — the sky the primary's own segment found
            if (specV) L += T * sunHit;                      // DH-1308
            break;
        }
        if (res.type != intersection_type::triangle) break;   // curves: opaque, unlit (rare)
        SecondaryHit h;
        h.P = Pofs + dir * res.distance;
        h.N = hitWorldNormal(res.instance_id, res.primitive_id, sec.insts, sec.objNormal);
        if (dot(h.N, dir) > 0.0) h.N = -h.N;
        h.bary = res.triangle_barycentric_coord;
        h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
        h.muO = saturate(-dot(h.N, dir));
        if ((u.pathFlags & kPathFlagDebugNoEmissionHits) == 0u
            && ((specV && !st.split) || !secondaryGlowCounted(h.instanceID, sec.insts))) L += T * secondaryEmission(h.instanceID, sec.insts);
        // DH-1308 — the hit's LOBE, picked before the radiance cache is consulted: the cache holds the
        // light a surface sends back DIFFUSELY (view-independent), so only a diffuse pick may read or
        // write it. Picks ∝ the layer albedos (coat Ec, specular (1−Ec)·envSpec, diffuse (1−Ec)(1−m)
        // (1−envSpec)·A); the pick's weight `lobeW` divides by its probability. A row without material
        // data (glass, a curve, a host that never packs) stays the legacy Lambert vertex.
        float3 Ahit = float3(0.0);
        float3 lobeW = float3(1.0);              // diffuse: × Ahit as well; spec: 1 / its pick probability
        float3 rrAlb = float3(1.0);              // the picked lobe's albedo — the roulette's estimate
        bool specNext = false, bruteNext = false, metalCell = false;   // DH-1942 — see `pathVertexClose`
        float3 bruteWdANext = float3(0.0);
        PathGlossyLobe nextLobe = lobe, nextLobeC = lobeC;
        float3 glossA = float3(0.0);
        PathStack stNext; stNext.on = false; stNext.WdA = float3(0.0); stNext.lobe = lobe; stNext.lobeC = lobe;
        float3 pickNext = float3(1.0, 0.0, 0.0);
        if (glossy) {
            Ahit = saturate(secondaryAlbedo(h, pFull, sec, albedoAtlas));
            float2 mr = secondaryMaterial(h.instanceID, sec.insts);
            if (mr.x >= 0.0) {
                constexpr sampler lutSmp(filter::linear, address::clamp_to_edge);
                float3 wo = -dir;
                float NdotVh = saturate(dot(h.N, wo));
                float m = mr.x, rB = max(glossyMinR, mr.y); metalCell = m >= 0.5;
                float4 lutB = float4(dfgLUT.sample(lutSmp, float2(NdotVh, rB)));
                // DH-1300 — the hit's own dielectric F0 (its layer record, by TLAS id = raster slot); DH-1298 —
                // under its coat, the relative IOR, and the coat's own F0, colour and darkening below.
                MaterialLayers mlHit = illumiMaterialLayersAt(sec.layerInsts, h.instanceID, sec.layerCount);
                float2 ccHit = secondaryCoat(h.instanceID, sec.insts);
                float3 F0 = mix(ccHit.x > 0.0 ? illumiDielectricF0UnderCoat(mlHit, ccHit.x) : illumiDielectricF0(mlHit),
                                Ahit, m);
                float3 Es = saturate(layeredEnvSpecular(F0, lutB.xy));
                float2 cc = secondaryCoat(h.instanceID, sec.insts);
                float ccS = max(cc.x, 0.0), rC = max(glossyMinR, cc.y), Ec = 0.0;
                float4 lutC = lutB;
                if (ccS > 0.0) {
                    lutC = float4(dfgLUT.sample(lutSmp, float2(NdotVh, rC)));
                    Ec = saturate(ccS * layeredEnvSpecular(float3(illumiCoatF0(mlHit)), lutC.xy).x);
                }
                // DH-1298 — everything under the coat takes its colour; the diffuse its darkening.
                float3 under = (1.0 - Ec) * (ccS > 0.0 ? mix(float3(1.0), illumiCoatColor(mlHit), saturate(ccS)) : float3(1.0));
                float3 Wd = under * (1.0 - m) * (1.0 - Es) * illumiCoatDarkening(mlHit, Ahit, ccS);
                // DH-1301 — the diffuse share's EON factor, folded into its layer weight so the pick, the
                // stack's NEE (`WdA`), the lobe weight and the radiance cache (which keeps Lambert A·E/π)
                // all see it. Exactly 1 for a row without a diffuse roughness.
                if (diffRoughOn) Wd *= secondaryEONRatio(Ahit, h.instanceID, h.muO, sec.insts);
                float wD = pathLuma(Wd * Ahit), wS = pathLuma(under * Es), wC = Ec;
                // INSTRUMENT (`kPathFlagDebugGlossyDiffuseOnly`): never pick a glossy lobe — the vertex is
                // the layered model's diffuse share alone, so a frame reads (1 − Es)·A against the Lambert A.
                if ((u.pathFlags & kPathFlagDebugGlossyDiffuseOnly) != 0u) { wS = 0.0; wC = 0.0; }
                float wT = wD + wS + wC;
                if (wT <= 0.0) break;                       // a black metal: nothing leaves this hit
                // DH-1363 inc. 2b — the next vertex's NEE sees the whole stack; the pick below is the continuation's.
                stNext.on = (u.pathFlags & kPathFlagDebugGlossyBrute) == 0u;
                stNext.WdA = Wd * Ahit; glossA = under * Es + Ec;
                stNext.lobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
                stNext.lobeC = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
                pickNext = float3(wD, wS, wC) / wT;
                float xi = pathSobol2D(u.pathNetLog, sampleIndex, gid, 0x474C4F53u + v).x * wT;   // 'GLOS'
                if ((u.pathFlags & kPathFlagDebugGlossyBrute) != 0u) {
                    bruteNext = true;
                    nextLobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
                    nextLobeC = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
                    bruteWdANext = Wd * Ahit;
                    lobeW = float3(1.0); rrAlb = Wd * Ahit + under * Es + Ec;
                } else if (xi < wS && wS > 0.0) {
                    specNext = true;
                    nextLobe = pathGlossyLobe(h.N, wo, F0, rB, float3(under), lutB);
                    lobeW = float3(wT / wS); rrAlb = under * Es;
                } else if (xi < wS + wC && wC > 0.0) {
                    specNext = true;
                    nextLobe = pathGlossyLobe(h.N, wo, float3(illumiCoatF0(mlHit)), rC, float3(ccS), lutC);
                    lobeW = float3(wT / wC); rrAlb = float3(Ec);
                } else {
                    if (wD <= 0.0) break;
                    lobeW = Wd * (wT / wD);
                }
            }
        }
        // Signack S5 (DH-1461 / DH-1361) — a THIN SHEET (a leaf, a sheer, a paper shade): the instance's
        // transmission ratio rides `nrm2.w` (IlluminatoramaLeafOptics.h). One more lobe, picked ∝ its
        // albedo against the reflecting stack: TRANSMIT ⇒ the path crosses to the far side (the next
        // vertex's frame is −N, so its NEE sees the sun / sky / windows BEHIND the sheet and its
        // continuation leaves from there), weight τ/pT; REFLECT ⇒ the stack above, weight 1/(1 − pT).
        // τ is capped by 1 − A so a bright sheet never returns more than it receives. A sheet vertex
        // neither reads nor writes the radiance cache (its cell would mix both faces' light).
        bool thinV = false, thinT = false;
        float3 thinW = float3(1.0);
        if ((u.pathFlags & kPathFlagThinTransmission) != 0u) {
            float ratio = thinSheetRatioFromLane(sec.insts[h.instanceID].nrm2.w);
            if (ratio > 0.0) {
                thinV = true;
                float3 Ath = glossy ? Ahit : saturate(secondaryAlbedo(h, pFull, sec, albedoAtlas));
                float3 tau = min(thinSheetTransmittance(Ath, ratio), max(1.0 - Ath, 0.0));
                float pT = pathLuma(tau) / max(pathLuma(tau) + pathLuma(Ath), 1e-6);
                float xi = pathSobol2D(u.pathNetLog, sampleIndex, gid, 0x5448494Eu + v).y;   // 'THIN'
                if (pT > 0.0 && xi < pT) {
                    thinT = true; thinW = tau / pT;
                    specNext = false; bruteNext = false;
                } else {
                    thinW = float3(1.0 / max(1.0 - pT, 1e-4));
                }
            }
        }
        // DH-1344 — the radiance cache at this vertex (vertex index v + 1), BEFORE its albedo and its Russian
        // roulette: the cached mean is the vertex's whole outgoing radiance, roulette included, so a read after
        // the roulette (with the throughput from before its 1/q) came out q× dark — 0.17 st, at any cell size.
        // DH-1308 — with glossy vertices a cell holds the LAMBERT radiance A·E/π of the diffuse picks only,
        // and a diffuse pick reads it × its own layer weight / pick probability (`lobeW`).
        // DH-1301 — the LAMBERT vertex's EON factor (a glossy vertex folds its own into `Wd` above). Applied
        // with the throughput the cache is read and recorded with, so a cell keeps the Lambert A·E/π.
        float3 Alam = float3(0.0), eonL = float3(1.0);
        if (!glossy && !thinT) {
            Alam = saturate(secondaryAlbedo(h, pFull, sec, albedoAtlas));
            if (diffRoughOn) eonL = secondaryEONRatio(Alam, h.instanceID, h.muO, sec.insts);
            if (!thinV && (u.pathFlags & kPathFlagMatteTotal) != 0u) {
                float3 shine;
                eonL = pathStackOverLambert(h, dir, Alam, eonL, sec, dfgLUT, shine);
                L -= T * pathLevelShineSun(isect, accel, h, shine, v, rcRead, u, sec, pFull, seed);   // DH-2196
            }
        }
        if (rcRead && !specNext && !metalCell && !thinV && (v + 1u >= kRCMinVertex || res.distance > kRCFirstMinCells * rcCell)) {
            uint s = rcFind(rcKeys, rcKey(h.P, h.N, rcCell), false);
            if (s != 0xFFFFFFFFu) {
                float cnt = atomic_load_explicit(&rcData[s * 4u + 3u], memory_order_relaxed);
                if (cnt >= float(kRCMinCount)) {
                    float3 Tr = glossy ? T * lobeW : T * eonL;
                    L += Tr * float3(atomic_load_explicit(&rcData[s * 4u + 0u], memory_order_relaxed),
                                     atomic_load_explicit(&rcData[s * 4u + 1u], memory_order_relaxed),
                                     atomic_load_explicit(&rcData[s * 4u + 2u], memory_order_relaxed)) / cnt;
                    break;
                }
            }
        }
        if (rcWrite && (!specNext || metalCell) && !thinV && rcN < kRCMaxVerts) {    // record it, to write its suffix at the end
            rcSlot[rcN] = rcFind(rcKeys, rcKey(h.P, h.N, rcCell), true);
            rcT[rcN] = metalCell ? T : glossy ? T * lobeW : T * eonL; rcL[rcN] = L;
            ++rcN;
        }
        if (thinV && !thinT) T *= thinW;               // Signack S5 — the reflect branch's 1/(1 − pT)
        Tnee = T;                                       // DH-1363 inc. 2b — what arrived at this vertex
        if (thinT) {
            // Signack S5 — crossed the sheet: a Lambert vertex on its far face.
            T *= thinW;
            specV = false; bruteV = false; st.on = false; pick = float3(1.0, 0.0, 0.0);
        } else if (glossy) {
            T *= (specNext || bruteNext) ? lobeW : lobeW * Ahit;
            specV = specNext; lobe = nextLobe;
            bruteV = bruteNext; lobeC = nextLobeC; bruteWdA = bruteWdANext;
            st = stNext; pick = pickNext;
            if (rcRead || rcWrite) pathSplitStack(specNext, glossA, st, pick, Tnee);   // DH-1892
        } else {
        T *= Alam * eonL;                               // DH-1301 — eonL is exactly 1 without a diffuse roughness
        }
        P = h.P; N = thinT ? -h.N : h.N;
        layerBits = secondaryLayerBits(h.instanceID, sec.insts);
        if (v >= 1u) {
            // DH-1308 — a glossy pick's T is still 1/p (its lobe weight lands with the continuation), so
            // the roulette judges it by the lobe's albedo instead; 1 for every other vertex (unchanged).
            float3 Tq = (specNext || bruteNext) ? T * rrAlb : T;
            float q = clamp(max(Tq.r, max(Tq.g, Tq.b)), 0.05, 0.95);
            float2 rr = pathSobol2D(u.pathNetLog, sampleIndex, gid, dimSalt + 2u);
            if (rr.y >= q) break;
            T /= q; Tnee /= q;
        }
    }
    // DH-1344 — write every recorded vertex's own suffix estimate (the radiance it sent back along the path).
    if (rcWrite) {
        for (uint k = 0u; k < rcN; ++k) {
            uint s = rcSlot[k];
            if (s == 0xFFFFFFFFu) continue;
            float3 t = rcT[k];
            if (any(t <= 1e-6)) continue;
            float3 Lo = max(float3(0.0), (L - rcL[k]) / t);
            atomic_fetch_add_explicit(&rcData[s * 4u + 0u], Lo.r, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[s * 4u + 1u], Lo.g, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[s * 4u + 2u], Lo.b, memory_order_relaxed);
            atomic_fetch_add_explicit(&rcData[s * 4u + 3u], 1.0, memory_order_relaxed);
        }
    }
    if (u.pathClamp > 0.0) {
        float l = pathLuma(L);
        if (l > u.pathClamp) { L *= u.pathClamp / l; if (kRTAOVEnabled) Lenv *= u.pathClamp / l; }
    }
    if (kRTAOVEnabled) LenvOut = Lenv;
    return L;
}

// ── Daydream DH-2183 — paths a reflection leaves to the wavefront ────────────────────────────────
// One buffer: 64 B of counter, a `ReflPathHead` per pixel of the piece of the frame being lit, then the requests. A
// pixel's requests are a list, so they are summed in the same order every time and a still repeats to the bit.
constant uint kReflPathNone = 0xFFFFFFFFu;
constant uint  kReflMetalRays = 4u;
constant float kReflJointCos = 0.9925;    // 7 degrees: past the grain of wood, and where the filter keeps 2 % of a neighbour
constant uint kReflPathsPerPixel = 8u;    // `IlluminatoramaRenderer.reflPathsPerPixel`
struct ReflPathHead { uint head; packed_float3 k; };   // k: what the sum is scaled by (the surface's reflectance over its rays)
struct ReflPathReq {
    packed_float3 P;
    uint gid;                          // the salted pixel its random numbers come from, x | y << 16
    uint n;                            // the normal, octahedral
    uint layerBits;
    packed_half3 w; ushort mirror;     // mirror: into the mirror picture's bounced light, unscaled
    uint sampleIndex, next;
};
static_assert(sizeof(ReflPathHead) == 16 && sizeof(ReflPathReq) == 40, "IlluminatoramaRenderer+RTReflectionPaths.swift");
static inline device ReflPathHead* reflPathHeads(device uint* b) { return (device ReflPathHead*)(b + 16); }
static inline device ReflPathReq* reflPathReqs(device uint* b, uint pixels) { return (device ReflPathReq*)(b + 16u + pixels * 4u); }
static inline float2 reflPathOct(float3 n) {   // `octDecode`'s inverse
    n /= (abs(n.x) + abs(n.y) + abs(n.z));
    const float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return e * 0.5 + 0.5;
}
static inline void reflPathAdd(device uint* b, uint4 piece, thread uint& head, float3 P, float3 N, uint layerBits,
                               float3 w, uint sampleIndex, uint2 gid, bool mirror) {
    if (!any(w > 0.0)) return;
    const uint i = atomic_fetch_add_explicit((device atomic_uint*)b, 1u, memory_order_relaxed);
    if (i >= piece.z) return;   // cannot happen: a pixel writes at most `kReflPathsPerPixel`
    device ReflPathReq& r = reflPathReqs(b, piece.y)[i];
    r.P = P; r.gid = (gid.x & 0xFFFFu) | (gid.y << 16u);
    r.n = pack_float_to_unorm2x16(reflPathOct(N)); r.layerBits = layerBits;
    r.w = half3(w); r.mirror = mirror ? 1u : 0u;
    r.sampleIndex = sampleIndex; r.next = head;
    head = i;
}

kernel void illumi_rt_lighting_tlas(
    texture2d<float, access::read>        gDepth      [[texture(0)]],
    texture2d<half,  access::read>        gNormalRgh  [[texture(1)]],
    texture2d<half,  access::read>        gAlbedoMet  [[texture(2)]],
    texture2d<half,  access::read_write>  outHDR      [[texture(3)]],
    texture2d<float, access::sample>      skyEquirect [[texture(4)]],
    texture2d<float, access::sample>      surfAtlas   [[texture(5)]],
    instance_acceleration_structure       accel       [[buffer(0)]],
    const device RTInstanceData*          insts       [[buffer(1)]],
    const device float4*                  objNormal   [[buffer(2)]],
    constant RTInstUniforms&              u           [[buffer(3)]],
    const device uint*                    triCard     [[buffer(4)]],
    const device float4*                  triUVa      [[buffer(5)]],
    const device float4*                  triUVc      [[buffer(6)]],
    const device uint*                    soupTriBase [[buffer(7)]],
    const device float4*                  surfCardRect [[buffer(8)]],   // surface-cache per-card atlas rect
    const device SurfCard*                surfCards    [[buffer(9)]],   // per-card material (albedo/emission) for L_out reconstruction
    // Curve primitives (#60 item 7) — dummies bound for the base variant
    // (kRTCurvesEnabled false ⇒ never read).
    const device RTCurveSetData*          curveSets   [[buffer(10)]],
    const device packed_float3*           curvePts    [[buffer(11)]],
    const device float*                   curveRadii  [[buffer(12), function_constant(kRTCurvesEnabled)]],
    device uint*                          reflPaths   [[buffer(12), function_constant(kRTReflPaths)]],   // DH-2183 — `ReflPathReq`
    const device uint*                    curveSegs   [[buffer(13)]],
    device uint*                          cardRequested [[buffer(14)]],  // Phase 5 / A residency feedback (gated)
    // Secondary-hit shading parity (shared with the AAA glass pass): the
    // per-triangle mesh UVs + albedo atlas so a hit samples the SAME texel the
    // G-buffer would, the local lights, and the cosine-convolved irradiance cube.
    // Dummies keep the bindings valid when a term is off (`u.albedoAtlasEnabled`
    // / the light counts gate every read).
    const device float2*                  objUV       [[buffer(15)]],
    const device float2*                  albedoUVScale [[buffer(16)]],
    const device RTPointLight*            pointLights [[buffer(17)]],
    const device RTSpotLight*             spotLights  [[buffer(18)]],
    // DH-0718 — the frame's area lights (window portals); read only when
    // `interiorRoomGainMeta.y` > 0, a dummy otherwise.
    const device RTAreaLight*             areaLights  [[buffer(20)]],
    texturecube<float, access::sample>    irrCube     [[texture(6)]],
    texture2d_array<float, access::sample> albedoAtlas [[texture(7)]],
    // C2 — the noisy diffuse (soft shadow + 1-bounce GI) goes OUT to its own
    // buffer for the temporal accumulator + SVGF/bilateral to clean, exactly as
    // the soup kernel has always done. It used to be composited inline here, and
    // that is the whole reason neither denoiser ran on this path: they consume
    // THIS texture, and nothing was writing it. With this app's TAA also off,
    // 4 GI rays reached the screen raw — the "dark noisy blotches".
    texture2d<half, access::write>        rtDiffuse   [[texture(8)]],
    device atomic_uint*                   surfHitStats [[buffer(19)]],  // DH-0653 hit/miss counters (gated)
    // DH-0896 — the deferred pass's specular-IBL share of `outHDR` (read only when
    // `u.reflReplacesIBL`; a 1×1 dummy otherwise).
    texture2d<half, access::read>         specIBL     [[texture(9)]],
    texture2d<half, access::read>         diffSky     [[texture(10)]],
    // Daydream DH-1932 — CONTACT occlusion for the traced indirect: the AO field (half-res, 1 = open), bound only
    // when the host asks (`rtTracedIndirectAO`); otherwise the neutral 1.0 texture, so the multiply below is exact.
    // The traced GI resolves a room's occlusion but not the last centimetres at an object's foot: a counter point
    // there gets as much bounce as open counter, and the export had no contact shadow at all.
    texture2d<half, access::read>         contactAO   [[texture(18)]],
    // DH-1014 — the split-sum DFG LUT + the G-buffer emission (its alpha carries the cloth
    // sheen), read only under `kPathFlagLayered*` (`layeredRTWeights`).
    texture2d<half, access::sample>       dfgLUT      [[texture(11)]],
    texture2d<half, access::read>         gEmission   [[texture(12)]],
    // DH-1344 — the path lane's radiance cache (keys, rgb+count); tiny dummies when `u.radCacheCell` is 0.
    device atomic_uint*                   rcKeys      [[buffer(21)]],
    device atomic_float*                  rcData      [[buffer(22)]],
    const device float*                   spotProfiles [[buffer(23)]],  // DH-0540 — the spot-profile rows
    const device float*                   cloudShadow [[buffer(25)]],   // DH-1462 — cloud sun transmittance (dummy when off)
    // Daydream DH-1300 — the material-layer slot target and the raster instance buffer it (and every
    // TLAS id below `u.layerInstanceCount`) indexes; read only under kPathFlagLayeredSpecular.
    texture2d<uint, access::read>         gMaterialLayer [[texture(14)]],
    texture2d<half, access::read>         gMaterialRT [[texture(19)]],   // DH-1961 — the coat's smooth normal (`illumiMaterialHasCoatNormal`)
    texture2d<float, access::read>        reflNoise   [[texture(20)]],   // DH-2072 — read only when `u.reflNoiseTarget` > 0
    const device float4*                  layerInstances [[buffer(26)]],
    // Daydream DH-1588 — the sun cascades as a shadow PROOF at GI / reflection hits (`illumiSunCascadeProvesShadow`);
    // `cascadeCull.enabled` 0 ⇒ never read (the host binds a 1-slice stand-in), and the counters only under `audit`.
    depth2d_array<float, access::read>    sunCascades [[texture(17)]],
    constant RTSunCascadeCull&            cascadeCull [[buffer(27)]],
    device atomic_uint*                   cascadeCullStats [[buffer(28)]],
    // Daydream DH-0539 — the reflection term's own target (rgb = reflection − the sky it replaces, a = mean
    // hit distance, 0 ⇒ untraced). Written only when `u.specDenoise`; the host binds a stand-in otherwise.
    texture2d<half, access::write>        rtSpecular  [[texture(15)]],
    // …and the Fresnel (× reflStrength) it was DEMODULATED by, so the chain filters the room's radiance and not
    // the surface's own F0 texture (the composite multiplies it back in). Same gating as `rtSpecular`.
    texture2d<half, access::write>        rtSpecularFres [[texture(16)]],
    // Daydream DH-1304 — the per-term AOV capture (running means the deferred pass started this
    // frame) and its frame parameters. Exist only in the `kRTAOVEnabled` variants.
    texture2d_array<float, access::read_write> aovOut   [[texture(13), function_constant(kRTAOVEnabled)]],
    constant AOVUniforms&                 aovU        [[buffer(24), function_constant(kRTAOVEnabled)]],
    // DH-1879 — the path lane's first continuations, `giRays` per pixel, from `illumi_rt_trace_first`.
    const device RTPreHit*                preHits     [[buffer(29), function_constant(kRTTraceFirst)]],
    // DH-1879 step 2 — the wavefront lane's per-path radiance (`giRays` per pixel, rgb).
    const device packed_float3*           wfPathL     [[buffer(29), function_constant(kRTPathWavefront)]],
    // …and how far every surface pixel's ray origin was snapped (`illumiSnapDistance`, DH-1890: 4 B a pixel,
    // not the point), so the snap probe runs once per pixel, in the lean kernel.
    const device float*                   preOrigin   [[buffer(30), function_constant(kRTPreOrigin)]],
    constant uint4&                       bandRow     [[buffer(24), function_constant(kRTBands)]],   // DH-2125
    uint2 bandGid [[thread_position_in_grid]])
{
    const uint2 gid = kRTBands ? uint2(bandGid.x, bandGid.y + bandRow.x) : bandGid;
    uint reflHead = kReflPathNone;   // DH-2183 — this pixel's list of written-down paths
    const uint reflPixel = bandGid.y * u.width + bandGid.x;
    if (kRTReflPaths && gid.x < u.width && gid.y < u.height) reflPathHeads(reflPaths)[reflPixel].head = kReflPathNone;
    if (u.abortRequested != 0u) return;
    if (gid.x >= u.width || gid.y >= u.height) return;
    float depth = gDepth.read(gid).r;
    if (u.specDenoise != 0u) rtSpecular.write(half4(0.0h), gid);   // DH-0539 — untraced until proven otherwise
    if (depth >= 0.99999) return;

    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    // Rays leave from the surface the camera SEES (a substrate's biased depth buries the
    // rebuilt point — see `illumiSnapToVisibleSurface`).
    half4 nrH = gNormalRgh.read(gid);
    half4 amH = gAlbedoMet.read(gid);
    float3 N = octDecode(float2(nrH.rg));
    if (u.leafFacesViewer != 0u) N = leafNormalToViewer(N, float(nrH.a), u.cameraWorldPos - worldPosFromDepth(ndc, depth, u.invViewProjection));   // DH-2050
    float3 P = kRTPreOrigin ? illumiSnapApply(worldPosFromDepth(ndc, depth, u.invViewProjection), u.cameraWorldPos,
                                              preOrigin[gid.y * u.width + gid.x])   // DH-1879 — probed by `illumi_rt_trace_first` / `illumi_path_wf_init`
             : illumiSnapToVisibleSurface(accel, worldPosFromDepth(ndc, depth, u.invViewProjection),
                                          u.cameraWorldPos, ndc, depth, u.invViewProjection,
                                          u.surfaceSnapULPs, N, u.surfaceSnapMinUpY, u.surfaceSnapClearance);
    // LOAD-BEARING FLOOR, not a cosmetic clamp: the glossy-reflection cone below is
    // `roughness² · k` gated on a threshold, and this 0.045 is what keeps that cone
    // (≥ 2.4e-3 rad) above the ~1e-3 rad at which a cone is sub-pixel and a single
    // stochastic sample of it is pure per-pixel NOISE rather than blur. The AAA glass
    // pass had no such floor and shipped visible edge jitter because of it. Lower this
    // and read `secondaryConeVisible` in IlluminatoramaSecondary.h first.
    float roughness = max(0.045, float(nrH.b));
    if (u.leafFacesViewer == 1u || (u.leafFacesViewer & 8u) != 0u) roughness = leafGlossRoughness(roughness, float(nrH.a));   // DH-2050
    float3 albedo = float3(amH.rgb);
    // DH-1301 — `albedoMetallic.a`: metalness, or (negative) a pure dielectric's diffuse roughness.
    float  metallicRT = illumiUnpackMetallic(amH.a);
    float  diffRoughRT = (u.pathFlags & kPathFlagDiffuseRoughness) != 0u ? illumiUnpackDiffuseRoughness(amH.a) : 0.0;
    float3 Pofs = P + N * max(u.rayTMin, 1e-3);
    // DH-1014 — the layered weights (diffuse: × albedo × incoming; reflection: × radiance).
    float3 Vrt = normalize(u.cameraWorldPos - P);
    float  NdotVrt = saturate(dot(N, Vrt));
    // DH-2128 — a tree leaf's normal is its clump's, so round a crown's edge whole sprays read as seen edge-on and mirrored
    // the sky like frost. The blades themselves are spread about it: their reflectance is that of the average blade.
    if ((u.leafFacesViewer & 4u) != 0u && float(nrH.a) > kLeafPhysicalTagMin && float(nrH.a) < 0.5) NdotVrt = max(NdotVrt, 0.5);
    // DH-1300 — the primary's layer parameters, by the same G-buffer slot the deferred pass reads.
    bool layeredSpecRT = (u.pathFlags & kPathFlagLayeredSpecular) != 0u;
    bool layeredCoatRT = (u.pathFlags & kPathFlagLayeredCoat) != 0u;   // DH-1309
    bool filmRT = (u.pathFlags & kPathFlagThinFilm) != 0u;   // DH-1014 thin film
    MaterialLayers mlRT = (layeredSpecRT || layeredCoatRT || filmRT || u.thinFarTraced != 0u)
                        ? illumiMaterialLayersAt(layerInstances, illumiMaterialLayerSlot(gMaterialLayer.read(gid).r), 0xFFFFFFFFu)
                        : illumiMaterialLayersNone();
    if (!layeredSpecRT) mlRT.spec = false;
    float coatWRT = layeredCoatRT ? mlRT.coat : 0.0, coatRRT = max(mlRT.coatRoughness, 0.02);
    // DH-1961 — with the coat traced, read the coat exactly as the deferred pass does (`ccW` / `ccR` in
    // IlluminatoramaLighting.metal): the G-buffer's emission.a first, the layer table only without one, the
    // material target's roughness for an instance with no layer row. The table alone gave 0 for a bathtub's
    // 0.6 instance coat, so the deferred pass handed over the coat's sky and nothing traced it back.
    if (layeredCoatRT && (u.pathFlags & kPathFlagCoatTraced) != 0u) {
        half eA = gEmission.read(gid).a;
        if (eA > 0.001h) coatWRT = float(eA);
        if (!mlRT.any) {
            float r = 0.08;
            if (gid.x < gMaterialRT.get_width() && gid.y < gMaterialRT.get_height()) {
                float m = float(gMaterialRT.read(gid).a);
                if (m > 0.0) r = m;
            }
            coatRRT = max(r, 0.02);
        }
    }
    float3 dielF0RT = coatWRT > 0.0 ? illumiDielectricF0UnderCoat(mlRT, coatWRT) : illumiDielectricF0(mlRT);
    const bool exactFresnel = (u.reflSampling & 32u) != 0u;   // DH-2052
    if (exactFresnel && coatWRT > 0.0) dielF0RT = illumiDielectricF0Covered(mlRT, coatWRT);
    float3 F0rt = mix(dielF0RT, albedo, metallicRT);
    if (filmRT && mlRT.film) {   // DH-1014 — the film's tint on the primary's reflection Fresnel
        float3 filmT = illumiThinFilmTint(mlRT, NdotVrt, metallicRT);
        F0rt = saturate(F0rt * filmT);
        dielF0RT = saturate(dielF0RT * filmT);
    }
    // DH-2175 — a coat that lies smooth over the bumps reflects as much as ITS slope asks, not the bump's. A glazed tile's edge turns
    // from the camera: priced at the edge's grazing angle while the ray left the flat glaze, it showed the window four times too bright.
    float coatNdotVrt = NdotVrt;
    if (coatWRT > 0.0 && (u.pathFlags & kPathFlagCoatTraced) != 0u && gid.x < gMaterialRT.get_width() && gid.y < gMaterialRT.get_height()) {
        const half4 mc = gMaterialRT.read(gid);
        if (illumiMaterialHasCoatNormal(mc)) coatNdotVrt = saturate(dot(octDecode(float2(mc.gb)), Vrt));
    }
    LayeredRTWeights lw = layeredRTWeights(u.pathFlags, albedo, metallicRT, roughness, NdotVrt,
                                           (u.pathFlags & (kPathFlagLayeredMultiscatter | kPathFlagLayeredSheen)) != 0u
                                               ? gEmission.read(gid).a : 0.0h,
                                           dfgLUT, illumiRTReflectionFresnel(u.pathFlags, F0rt, NdotVrt, roughness, dfgLUT),
                                           diffRoughRT, dielF0RT, coatWRT, coatRRT, illumiCoatF0(mlRT),
                                           illumiCoatColor(mlRT), illumiCoatDarkening(mlRT, albedo, coatWRT), coatNdotVrt);   // DH-1298

    // DH-2007 — the cloth's fuzz under the traced bounce: the deferred pass handed its stand-in share over.
    float3 sheenGI = float3(0.0);
    if ((u.reflSampling & 4u) != 0u) {
        half ea = gEmission.read(gid).a;
        if (ea < -0.001h) {
            float m = float(-ea);
            int band = int(floor(m + 1e-3f));
            float E = clothSheenEnvAlbedo(NdotVrt);
            if ((u.pathFlags & kPathFlagLayeredSheen) != 0u) {
                constexpr sampler ls(filter::linear, address::clamp_to_edge);
                E = float(dfgLUT.sample(ls, float2(NdotVrt, clothSheenRoughnessForBand(band))).a);
            }
            const bool microfibre = u.pathPrimaryLobe != 0u && diffRoughRT > 0.0;   // DH-2076 — `pathPrimaryEON` carries its shape
            if (microfibre) E = microfibreAlbedo(NdotVrt, clothSheenRoughnessForBand(band));
            sheenGI = clothSheenTint(albedo, (u.pathFlags & kPathFlagDyedSheen) != 0u) * ((m - float(band)) * E);
            if (microfibre) lw.diffuse *= 1.0 - max(sheenGI.r, max(sheenGI.g, sheenGI.b));   // the cloth under it gets the rest
        }
    }

    constexpr sampler skySamp(filter::linear, address::repeat);
    // The curve_data tag is compile-time; the base variant keeps the original
    // triangle-only traversal contract (assume default), the curve variant
    // widens it to match a TLAS that holds curve instances (#60 item 7).
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    if (kRTCurvesEnabled) {
        isect.assume_geometry_type(geometry_type::triangle | geometry_type::curve);
        isect.assume_curve_basis(curve_basis::catmull_rom);
        isect.assume_curve_type(curve_type::round);
        isect.assume_curve_control_point_count(4);
    }
    uint seed = pcgHash(gid.x + gid.y * u.width + u.frameSeed * 9781u);
    float3 Ld = normalize(u.sunDir);

    // The shared secondary-ray currency. Filled ONCE; the GI and reflection hit
    // shading below are the same function with two parameterisations.
    SecondaryScene sec;
    sec.insts = insts;        sec.objNormal = objNormal;
    sec.objUV = objUV;        sec.uvScale = albedoUVScale;
    sec.pointLights = pointLights; sec.spotLights = spotLights;
    sec.areaLights = areaLights;
    sec.spotProfiles = spotProfiles;   // DH-0540
    sec.cloudShadow = cloudShadow;     // DH-1462
    sec.layerInsts = layerInstances;   // DH-1300 — a hit's layer parameters by TLAS id
    sec.layerCount = layeredSpecRT ? u.layerInstanceCount : 0u;
    SecondaryShadeParams secFull   = fullRadianceParams(u);   // reflections + cache fallbacks
    SecondaryShadeParams secBounce = giBounceParams(u);       // GI bounces (no sky double-count)
    // DH-2189 — a still averages many frames, so a sunlit surface seen in a polish is lit by the sun's whole disc, one ray as
    // before: with a point sun, light through leaves fell as sharp little gaps. Nor may the cascades' centre-ray proof cut it short.
    const bool reflSunDisc = (u.specDenoise & 16u) != 0u;
    if (reflSunDisc) secFull.sunSoftnessRad = u.sunSoftnessRad;
    // Daydream DH-0952 INSTRUMENT — the pass's cost by ablation (`rtTLASAblationFlags`; never set by a host).
    const bool ablHitShade = (u.pathFlags & kRTAblateGIHitShade) != 0u;
    const bool ablReflShade = (u.pathFlags & kRTAblateReflHitShade) != 0u;
    if ((u.pathFlags & kRTAblateHitSunRay) != 0u) { secBounce.shadowRays = 0u; secFull.shadowRays = 0u; }

    // ── DH-0653: chart-assignment overlay (DebugTerm.surfaceCacheCharts) ─────
    // Terms 8/9 show what the SECONDARY rays read; this shows the PRIMARY surface's
    // own card, so the chart decomposition (`VIZ_SURFCACHE_CHARTS`) and any residual
    // seam are seen directly instead of eyeballed off the composite. The G-buffer
    // stores no triangle id, so the pixel's surface is re-found with one short ray
    // that brackets the depth-reconstructed point (5 cm either side, opaque mask —
    // the drawn surface, never an invisible occluder or glass). Near-black grey = no
    // card here (cache off / skipped for this scene, a curve, a miss).
    if (u.debugSurfCacheCharts != 0) {
        float3 chart = float3(0.02);
        if (u.surfCacheEnabled != 0) {
            float3 toP = P - u.cameraWorldPos;
            float dist = length(toP);
            float3 dir = toP / max(dist, 1e-6);
            float bracket = min(0.05, 0.5 * dist);
            isect.accept_any_intersection(false);
            ray pr; pr.origin = P - dir * bracket; pr.direction = dir;
            pr.min_distance = 0.0; pr.max_distance = 2.0 * bracket + 1e-3;
            auto pres = isect.intersect(pr, accel, 0x01u);
            if (pres.type == intersection_type::triangle) {
                uint gp = soupTriBase[pres.instance_id] + pres.primitive_id;
                uint card = (gp < u.surfTriCount) ? triCard[gp] : 0xFFFFFFFFu;
                if (card != 0xFFFFFFFFu) chart = surfChartColour(card, surfCardRect[card].z > 0.0);
            }
        }
        outHDR.write(half4(half3(chart), outHDR.read(gid).a), gid);
        rtDiffuse.write(half4(0.0h), gid);   // isolation view owns the pixel; add nothing
        return;
    }

    // ── Direct sun (soft shadows) ─────────────────────────────────
    //
    // C1: gated on `directSunEnabled`, NOT on `shadowRays > 0`. `shadowRays`
    // defaults to 4, so the old gate meant "always" — and this pass is additive
    // over a deferred frame that already shaded the sun. Two sun terms is what
    // made turning RT on look WORSE. Now exactly one of the two runs, and which
    // one is the renderer's stated `rtSunOwnership`.
    float3 direct = float3(0.0);
    float NdotL = saturate(dot(N, Ld));
    if (u.directSunEnabled != 0 && NdotL > 0.0 && u.shadowRays > 0) {
        isect.accept_any_intersection(true);
        uint hits = 0;
        for (uint s = 0; s < u.shadowRays; ++s) {
            ray r; r.origin = Pofs; r.direction = coneSample(Ld, u.sunSoftnessRad, rnd(seed), rnd(seed));
            r.min_distance = max(u.rayTMin, 1e-3); r.max_distance = 1e4;
            // Any occluder counts — triangles always; curves when enabled.
            // `transportRayMask` = 0x01 opaque + curve | 0x04 invisible occluder
            // (C3). Glass (mask 0x02, #60 AAA glass) is excluded either way so a
            // clear pane doesn't cast a solid shadow.
            if (isect.intersect(r, accel, u.transportRayMask).type != intersection_type::none) hits++;
        }
        float vis = (1.0 - float(hits) / float(u.shadowRays)) * illumiCloudSunTransmittance(sec.cloudShadow, P, Ld);
        float3 V = normalize(u.cameraWorldPos - P);
        float3 H = normalize(Ld + V);
        float spec = pow(saturate(dot(N, H)), mix(8.0, 90.0, 1.0 - roughness)) * (1.0 - roughness) * u.specStrength;
        // DH-1301 — the EON lobe on the traced sun, the twin of the deferred lane's `brdf` (same
        // function); diffuse roughness 0 (or the flag clear) ⇒ exactly the Lambert expression.
        float3 onScale = illumiEONLambertRatio(albedo, diffRoughRT, NdotL, saturate(dot(N, V)), dot(Ld, V));
        direct = u.sunColor * NdotL * vis * (albedo * (1.0 / M_PI_F) * onScale + spec);
    }

    // ── One-bounce indirect (GI) ──────────────────────────────────
    float3 indirect = float3(0.0);
    // DH-1304 — the share of `indirect` that is `environment` (sky / a window seen from the primary
    // with no bounce); AOV variant only.
    float3 indirectEnv = float3(0.0);
    // B0 — variance accumulated across cache hits when the variance debug term
    // is on (zero cost otherwise; the sample sites guard on u.debugSurfCacheVar).
    float surfVarAcc = 0.0; uint surfVarN = 0u;
    // DH-0622 — debug term 8: the cache's share of GI + reflection alone, same weights.
    float3 cacheGI = float3(0.0), cacheRefl = float3(0.0), cacheTerms = float3(0.0);
    if (u.giRays > 0 && u.giStrength > 0.0) {
        isect.accept_any_intersection(false);
        uint giSobolSeed = illumiPixelSeed(gid, 0x4749u);
        if (u.pathBounces > 0u) {
            // DH-0989 — the path-traced lane: each GI ray is a whole path owning the pixel's
            // entire diffuse indirect (see `illumiPathTraceIncoming`). The one-bounce body
            // below is skipped; its cache / curve / stats instruments belong to that estimator.
            // DH-1011 — the primary surface's ROOM (light-layer bits), which the G-buffer does not
            // carry: one short ray bracketing the depth-reconstructed point along the view ray
            // finds the drawn triangle (the chart overlay's probe). Only the aperture pick reads
            // it, and only under MIS, so a miss (all bits) costs nothing but efficiency.
            uint primaryLayer = 0xFFFFFFFFu;
            if (!kRTPathWavefront && (u.pathFlags & kPathFlagLightSampling) != 0u) {
                float3 toP = P - u.cameraWorldPos;
                float dist = length(toP);
                float3 vdir = toP / max(dist, 1e-6);
                float bracket = min(0.05, 0.5 * dist);
                ray pr; pr.origin = P - vdir * bracket; pr.direction = vdir;
                pr.min_distance = 0.0; pr.max_distance = 2.0 * bracket + 1e-3;
                auto pres = isect.intersect(pr, accel, 0x01u);
                if (pres.type == intersection_type::triangle) primaryLayer = secondaryLayerBits(pres.instance_id, insts);
            }
            // DH-1326 — a strided cache BUILD frame: the 16×16 tiles off this frame's stride walk nothing (the
            // frame is held out of every accumulator; only the grid's writes matter). Whole TILES, not pixels: a
            // SIMD group runs as long as its longest walk, so a per-pixel pick (1 in 4) still cost 1.55 s of the
            // unstrided 2.3 s. Each tile walks exactly once every 2^n frames (its hash + the frame index).
            uint rcStrideLog = u.cacheBuildStrideLog;
            bool rcStrideSkip = u.radCacheCell > 0.0 && rcStrideLog > 0u
                && ((illumiPixelSeed(gid >> 4u, 0x52434253u) + u.giProgressiveIndex) & ((1u << rcStrideLog) - 1u)) != 0u;
            // DH-2049 — a leaf is lit from both sides: its samples alternate faces, each worth two. The far face's are
            // weighted by what the blade lets through over what it reflects (the caller multiplies by the albedo).
            // DH-2110 — so is a thin sheet (a curtain): its far face counts for the share the sheet passes.
            const bool sheet2 = thinSheetFarTraced(float(nrH.a), mlRT.trans, mlRT.transWeight, mlRT.transColorSet,
                                                   float3(gEmission.read(gid).rgb), u.thinFarTraced != 0u);
            const bool leaf2 = sheet2 || leafFarFaceTraced(float(nrH.a), u.leafFarRatio);
            const float3 leafFarW = sheet2 ? float3(2.0 * mlRT.transWeight) : leaf2 ? 2.0 * leafTransmittance(albedo, leafThickness(float(nrH.a)), u.leafFarRatio)
                                                / max(albedo, 1e-4) : float3(0.0);
            if (kRTPathWavefront) {
                for (uint g = 0; g < (rcStrideSkip ? 0u : u.giRays); ++g) {
                    float3 Lg = float3(wfPathL[(gid.y * u.width + gid.x) * u.giRays + g]);
                    if (leaf2) Lg *= leafSampleIsFar(u.giProgressiveIndex * u.giRays + g, gid) ? leafFarW : float3(2.0);
                    indirect += Lg;
                }
            } else
            for (uint g = 0; g < (rcStrideSkip ? 0u : u.giRays); ++g) {
                float3 envPart = float3(0.0);
                uint sIdx = u.giProgressiveIndex * u.giRays + g;
                const bool farS = leaf2 && leafSampleIsFar(sIdx, gid);
                if (leaf2) sIdx >>= 1u;
                float3 Lg = illumiPathTraceIncoming(isect, accel, Pofs - N * (max(u.rayTMin, 1e-3) + (farS && sheet2 ? kThinSheetThroughMetres : 0.0)), farS ? -N : N, primaryLayer,
                                                    sIdx, gid, u, sec,
                                                    secFull, skyEquirect, irrCube, albedoAtlas, seed, rcKeys, rcData,
                                                    dfgLUT, envPart,
                                                    kRTTraceFirst ? preHits + ((gid.y * u.width + gid.x) * u.giRays + g) : nullptr,
                                                    leaf2 ? 0u : pathPrimaryPack(u, albedo, diffRoughRT, float(gEmission.read(gid).a)));
                if (leaf2) { Lg *= farS ? leafFarW : float3(2.0); envPart *= farS ? leafFarW : float3(2.0); }
                indirect += Lg;
                if (kRTAOVEnabled) indirectEnv += envPart;
            }
        } else
        for (uint g = 0; g < u.giRays; ++g) {
            float2 gq = illumiSobolOwen2DShuffled(u.giProgressiveIndex * u.giRays + g, giSobolSeed);
            float3 dir = illumiCosineHemisphereAxisSafe(N, gq);
            ray r; r.origin = Pofs; r.direction = dir;
            r.min_distance = max(u.rayTMin, 1e-3); r.max_distance = u.maxGIDist;
            if ((u.pathFlags & kRTAblateGIShortRays) != 0u) r.max_distance = min(r.max_distance, 4.0);
            // C3: transport mask — opaque + curve + INVISIBLE OCCLUDER. Without
            // 0x04 a GI ray leaving an interior through the roofless dollhouse's
            // open top misses everything and returns full sky.
            auto res = isect.intersect(r, accel, u.transportRayMask);
            if (res.type == intersection_type::triangle) {
                // Every opaque hit — cached or not — is shaded by the ONE secondary-ray
                // surface shader (see IlluminatoramaSecondary.h), the same body the glass
                // pass uses. `giBounceParams` suppresses the sky IBL + ambient (they would
                // double-count the receiving surface's own fill); emission, the TEXTURED
                // albedo, local lights and the sun all carry.
                SecondaryHit h;
                h.P = r.origin + dir * res.distance;
                h.N = hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal);
                if (dot(h.N, dir) > 0.0) h.N = -h.N;      // face the incoming ray
                h.bary = res.triangle_barycentric_coord;
                h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
                h.muO = saturate(-dot(h.N, dir));         // DH-1301
                // DH-0622 — a surface-cache card supplies ONLY the hit's multi-bounce
                // indirect term; it never stands in for the shading. A TLAS hit is
                // per-instance-local, so resolve the global soup triangle first.
                uint cardState = SURF_STAT_RESHADE;
                float3 cacheIrr = float3(0.0);
                if (u.surfCacheEnabled != 0) {
                    uint gp = soupTriBase[res.instance_id] + res.primitive_id;
                    uint hitCard = (gp < u.surfTriCount) ? triCard[gp] : 0xFFFFFFFFu;
                    // Phase 5 / A — feedback marks the HIT card regardless of residency (a
                    // non-resident-but-visible card must be discoverable so streaming can
                    // promote it next frame).
                    if (hitCard != 0xFFFFFFFFu && u.surfFeedbackEnabled != 0) cardRequested[hitCard] = 1u;
                    if (hitCard == 0xFFFFFFFFu) {
                        cardState = SURF_STAT_NOCARD;       // no card: shaded as uncached
                    } else if (surfCardRect[hitCard].z > 0.0) {
                        cardState = SURF_STAT_CACHED;
                        cacheIrr = sampleSurfCacheIndirectRT(surfAtlas, gp, h.bary, triCard, triUVa, triUVc,
                                                             res.primitive_data, surfCardRect,
                                                             u.surfAtlasW, u.surfAtlasH);
                        if (u.debugSurfCacheVar != 0) {
                            surfVarAcc += sampleSurfCacheVarRT(surfAtlas, gp, h.bary, triCard, triUVa, triUVc,
                                                               res.primitive_data, surfCardRect,
                                                               u.surfAtlasW, u.surfAtlasH);
                            surfVarN++;
                        }
                    } else {
                        // A0 — known card, not resident (budget streaming zeroed its rect, so
                        // the atlas holds nothing for it). The full fill estimate of the same
                        // arriving light (`secFull`, NOT `secBounce`) stands in for the read,
                        // so an evicted card is never darker than its resident neighbour.
                        cardState = SURF_STAT_FALLBACK;
                        cacheIrr = secondaryIndirectFill(h.N, secondaryLayerBits(res.instance_id, insts),
                                                         secFull, irrCube);
                    }
                }
                surfStat(surfHitStats, u.surfStatsEnabled, cardState);
                // DH-1320 — an uncached hit (no cache, or no card) lit by the room fill: the same
                // full-radiance estimate the FALLBACK above uses, through the same slot.
                bool hitFill = (u.pathFlags & kPathFlagOneBounceHitFill) != 0u
                            && (cardState == SURF_STAT_RESHADE || cardState == SURF_STAT_NOCARD);
                if (hitFill) {
                    cacheIrr = secondaryIndirectFill(h.N, secondaryLayerBits(res.instance_id, insts),
                                                     secFull, irrCube);
                }
                float3 cacheTerm = float3(0.0);
                SecondaryShadeParams pHit = secBounce;   // DH-1588 — the cascades may prove this hit's sun shadow
                pHit.sunShadowProven = pHit.shadowRays == 0u ? 0u
                    : illumiHitSunProven(isect, accel, sunCascades, cascadeCull, cascadeCullStats, h.P, h.N, Ld, pHit.occluderMask);
                if (!ablHitShade)
                indirect += shadeSecondarySurface(isect, accel, h, pHit, sec, irrCube, albedoAtlas, seed,
                                                  hitFill || cardState == SURF_STAT_CACHED || cardState == SURF_STAT_FALLBACK,
                                                  cacheIrr, cacheTerm);
                cacheGI += cacheTerm;
            } else if (kRTCurvesEnabled && res.type == intersection_type::curve) {
                // Curve hit (#60 item 7): no surface-cache card — re-shade with
                // the set's material (same sun + visibility shape as the
                // triangle re-shade above, plus the set's emission).
                uint setIdx = res.instance_id - u.curveInstanceBase;
                if (setIdx < u.curveSetCount) {
                    float3 hitP = r.origin + dir * res.distance;
                    float3 hitN = curveHitNormal(setIdx, res.primitive_id,
                                                 res.curve_parameter, hitP,
                                                 curveSets, curvePts, curveSegs);
                    RTCurveSetData cs = curveSets[setIdx];
                    float3 hitRad = cs.emissionPad.xyz;
                    float hN = saturate(dot(hitN, Ld));
                    if (hN > 0.0) {
                        isect.accept_any_intersection(true);
                        ray sr; sr.origin = hitP + hitN * 2e-3; sr.direction = Ld;
                        sr.min_distance = 2e-3; sr.max_distance = 1e4;
                        float sv = (isect.intersect(sr, accel, u.transportRayMask).type != intersection_type::none) ? 0.0 : 1.0;
                        hitRad += cs.albedoRoughness.xyz * (1.0 / M_PI_F) * u.sunColor * hN * sv;
                        isect.accept_any_intersection(false);
                    }
                    indirect += hitRad;
                }
            } else {
                // DH-0872 — a raw, un-convolved single sample of the shared environment
                // texture, unlike the CONVOLVED bake the deferred diffuse/specular IBL terms
                // read (and unlike the interior-irradiance-band substitution above, which is
                // day-only and only ever runs for geometry HITS, never for a sky miss). The
                // below-horizon band deliberately carries a saturated "moonlit lawn" green
                // tint at night (`groundFillRadiance`/N3) that the tonemap's own
                // `scotopicDesaturation` is meant to neutralise — but that global pass runs
                // on the FINAL composite, gated below its display-luma knee, and a
                // ceiling-corner normal near a window sends most of its cosine-weighted rays
                // straight out through the glass into exactly this band: undiluted, then
                // amplified by `giStrength`, landing bright enough post-composite to dodge the
                // knee entirely. Apply the same scotopic coefficient directly to the raw
                // source sample instead — this is exterior night-ambient light gathered
                // through one bounce, exactly the domain the scotopic model targets.
                float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(dir)).rgb;
                if (u.scotopicDesaturation > 0.0) {
                    float skyLum = dot(sky, float3(0.2126, 0.7152, 0.0722));
                    sky = mix(sky, float3(skyLum), u.scotopicDesaturation);
                }
                // Replacing the deferred sky: a miss carries the sky at the SAME intensity
                // the deferred diffuse term used, so the host's sky-fill dial stays live.
                indirect += (u.giReplacesDiffuseSky != 0u) ? sky * u.skyIntensity : sky;
                if (kRTAOVEnabled) indirectEnv += (u.giReplacesDiffuseSky != 0u) ? sky * u.skyIntensity : sky;   // DH-1304
            }
        }
        // Daydream DH-2170 — the sun glancing off a varnished floor, a deck or a table top onto what stands beside it.
        if (u.pathBounces > 0u && u.radCacheCell <= 0.0 && (u.reflSampling & 16u) != 0u)
        {
            const float3 mirrored = glossSunAimed(isect, accel, Pofs, N, Ld, u, sec, secFull, albedoAtlas, dfgLUT, seed);
            indirect = max(indirect + float(u.giRays) * mirrored, 0.0);
        }
        indirect = (indirect / float(u.giRays)) * (albedo * lw.diffuse + sheenGI) * u.giStrength;
        if (kRTAOVEnabled) indirectEnv = (indirectEnv / float(u.giRays)) * (albedo * lw.diffuse + sheenGI) * u.giStrength;
        cacheTerms += (cacheGI / float(u.giRays)) * albedo * u.giStrength;
        if (u.pathBounces > 0u && (u.pathFlags & kPathFlagDebugPrimaryLocal) != 0u) {
            // DH-1011 INSTRUMENT — isolation view: the primary's traced local-light estimate ALONE
            // (albedo × it), replacing the composite, so traced lamp visibility reads as a ratio
            // of two frames (shadowed ÷ unshadowed) with nothing else in the pixel.
            outHDR.write(half4(half3(indirect), outHDR.read(gid).a), gid);
            rtDiffuse.write(half4(0.0h), gid);
            return;
        }
    }

    // ── Glossy reflections (RT) ───────────────────────────────────
    float3 reflection = float3(0.0);
    // DH-0896 — how much of the deferred SKY reflection this pixel's rays proved wrong.
    // `outHDR` already carries the specular IBL — the sky cube along R — at the full
    // Fresnel of the surface. A reflection ray that MISSES leaves it (the sky is what that
    // direction sees). A ray that HITS the scene saw a wall, not the sky, so the sky that
    // direction contributed must come OUT as the room goes IN. Adding the hit on top of it
    // (as this pass did) left a mirror showing the sunset horizon with the room ghosted
    // faintly through it — the whole of the Primary Bathroom report.
    float reflHitFraction = 0.0;
    bool  reflTraced = false;       // DH-0539 — this pixel cast reflection rays
    float reflDistAcc = 0.0; float reflDistN = 0.0;
    // DH-2083 — a mirror's picture: the bounced light at what it shows, on its own (mean irradiance, that surface's albedo and
    // normal), so the specular chain can clean it as the diffuse lane cleans a directly seen wall.
    float3 mirrorE = float3(0.0), mirrorA = float3(0.0), mirrorN = float3(0.0); float mirrorHits = 0.0;
    // Bare wood reflects under 0.02 of what it sees: at that floor its own grain and joints stayed in the filtered
    // signal and were blurred (DH-2019).
    constexpr float kReflDemodFloor = 0.002;
    float3 reflFresS = float3(1.0);   // DH-0539 — fres × reflStrength, the demodulation
    float reflRough = lw.reflRoughness;
    // DH-1537 — the roughness cutoff is a FADE, not a step. A hard `<=` cut made the traced room reflection
    // (which REPLACES the sky IBL specular) appear on exactly the texels whose roughness fell under the
    // cutoff: paint centred near it (satin 0.62 ± its roughness breakup vs 0.6) rendered sharp-edged
    // camouflage patches of 'traced' vs 'IBL-only' on a plain wall. `reflFade` ramps the contribution (and
    // the sky it replaces) smoothly to 0 over the `kReflCutoffFade` below the cutoff, so a continuous
    // roughness field gives a continuous picture.
    //
    // DH-1595 — and NO fade at all when the cutoff is the top of the range (≥ 1, "trace every roughness":
    // High, Maximum, the path refine, Standard since DH-1595). There is no lane to hand off to there, yet the
    // ramp still ran over 0.88–1.0 — exactly where flat paint lives (0.94 ± its roller breakup) — so the traced
    // reflection switched on and off with the paint's roughness texture: the Sunset Gallery ceiling's mottle,
    // the same 'traced vs IBL-only' camouflage as above, one band higher.
    // DH-1961 — the lobe roughness at and under which a reflection still collects a light's own glow (see the hit
    // shading below); the glow fades out by twice this.
    constexpr float kReflGlowKeepRough = 0.1;
    constexpr float kReflThinCoat = 0.25;   // DH-2004 — see the radiance-cache read below
    constexpr float kReflThinCoatSpread = 1.0;   // cells
    constexpr uint  kReflThinCoatSamples = 16u;
    constexpr float kReflThinCoatOutlier = 3.0;
    const float reflFade = u.reflRoughnessCutoff >= 1.0 ? 1.0
        : 1.0 - smoothstep(u.reflRoughnessCutoff - kReflCutoffFade, u.reflRoughnessCutoff, reflRough);
    // Daydream DH-0952 — `reflSampling` (0 ⇒ byte-identical): bit 0 draws the cone from the pixel's progressive
    // Owen-scrambled Sobol stream instead of the per-frame PCG; bits 8–15 = S > 1 traces a pixel on one frame in S
    // (whole 32-px SIMD rows together, the row's phase hashed) at S× weight, for a frozen still whose frames are
    // AVERAGED — same mean, 1/S of the rays. The Sobol index is then the pixel's own trace count, so its S-strided
    // samples stay one contiguous low-discrepancy sequence.
    // Bits 16–23 = a roughness limit ×255 (0 ⇒ none): only a lobe at or below it is strided — a narrow cone's
    // samples barely vary frame to frame, so taking 1 in S of them costs the average almost no variance.
    // Bits 24–31 = a Fresnel limit ×255 (0 ⇒ none): only a pixel whose reflectance (luma of its Schlick F) is at
    // or below it is strided — the variance a stride adds scales with F², so a head-on dielectric pays ~nothing
    // and a grazing floor or a metal keeps every frame.
    const uint reflStrideLimit = (u.reflSampling >> 16u) & 0xFFu;
    const uint reflStrideFLimit = (u.reflSampling >> 24u) & 0xFFu;
    const float reflFLuma = dot(F0rt + (float3(1.0) - F0rt) * pow(1.0 - NdotVrt, 5.0), float3(0.2126, 0.7152, 0.0722));
    // DH-1961 — never stride a pixel whose COAT the trace replaces (`kPathFlagCoatTraced`): a strided frame writes
    // max(prev − S·sky + S·reflection, 0), and a glazed coat's sky share is large enough that the clamp bites —
    // biased up on exactly the texels the roughness/Fresnel limits admit, it drew contour rings across a bathtub.
    const bool coatOwnsReflection = (u.pathFlags & kPathFlagCoatTraced) != 0u && coatWRT > 0.0;
    const uint reflStride = !coatOwnsReflection
                         && (reflStrideLimit == 0u || reflRough * 255.0 <= float(reflStrideLimit))
                         && (reflStrideFLimit == 0u || reflFLuma * 255.0 <= float(reflStrideFLimit))
                          ? max(1u, (u.reflSampling >> 8u) & 0xFFu) : 1u;
    uint reflIndex = u.giProgressiveIndex;
    bool reflThisFrame = true;
    if (reflStride > 1u) {
        uint phase = pcgHash((gid.x >> 5u) * 0x9E3779B9u ^ gid.y * 0x85EBCA6Bu ^ 0x52464Cu) % reflStride;
        uint k = u.giProgressiveIndex + phase;
        reflThisFrame = (k % reflStride) == 0u;
        reflIndex = k / reflStride;
    }
    const float reflWeight = float(reflStride);
    bool reflSawSky = false;
    float3 reflPathK = float3(0.0);   // DH-2183
    uint reflSobolSeed = illumiPixelSeed(gid, 0x5246u);
    if (u.reflEnabled != 0 && u.reflStrength > 0.0 && reflFade > 0.0 && reflThisFrame) {
        float3 V = normalize(u.cameraWorldPos - P);
        const float3 bumpN = N;
        float3 Ng = float3(0.0);   // DH-2053 — the surface's own normal, where the G-buffer kept it (a coated pixel)
        if ((u.reflSampling & 64u) != 0u && gid.x < gMaterialRT.get_width() && gid.y < gMaterialRT.get_height()) {
            const half4 mg = gMaterialRT.read(gid);
            if (mg.r < -0.5h) Ng = octDecode(float2(mg.gb));
        }
        const bool hasNg = dot(Ng, Ng) > 0.5;
        float3 N = hasNg ? reflNormalClearingSurface(Ng, V, bumpN) : bumpN;
        float3 R = reflect(-V, N);
        float NdotV = saturate(dot(N, V));
        // Metalness-aware Fresnel. Dielectrics keep F0 ≈ 0.04 (a faint glossy
        // sheen — unchanged from before), but a metal uses its albedo as F0, so a
        // chrome surface (metalness 1) reflects the room at ~full strength and
        // tinted by its own colour. This is what turns the metal spheres into
        // mirrors instead of a 4 % gloss over the deferred specular-IBL base.
        float metalness = metallicRT;
        float3 F0 = mix(dielF0RT, albedo, metalness);   // DH-1300 — the material's own dielectric F0
        // Plain Schlick at the macro NdotV unless the host asks for the split-sum weight (DH-1949,
        // `kPathFlagReflSplitSum`). The cone sampling below spreads the reflection's DIRECTIONS by
        // roughness but not its ENERGY: a rough lobe loses most of its grazing reflectance to Smith
        // masking-shadowing, which Schlick at N·V never sees — measured against Cycles on a clay
        // kitchen, rough ceilings and walls seen at grazing reflected 4–5× their light. The split-sum
        // DFG weight is the lobe's directional albedo, the same weight the deferred specular IBL this
        // reflection replaces already carries.
        float3 fres = illumiRTReflectionFresnel(u.pathFlags, F0, NdotV, roughness, dfgLUT);   // DH-1949
        // DH-1014 — with the layered model on, the split-sum env BRDF the specular IBL this
        // reflection replaces is weighted by (`lw.reflection`); `fres` itself otherwise.
        if ((u.pathFlags & (kPathFlagLayeredMultiscatter | kPathFlagLayeredSheen)) != 0u || coatWRT > 0.0)
            fres = hasNg ? fres * lw.reflection / max(illumiRTReflectionFresnel(u.pathFlags, F0, saturate(dot(bumpN, V)), roughness, dfgLUT), float3(1e-5))
                         : lw.reflection;
        if (exactFresnel) {   // DH-2052 — a metal's Fresnel stays as it is
            fres *= mix(illumiExactFresnelRatio(NdotV, roughness), 1.0, saturate(metalness));
            lw.coatReflection *= illumiExactFresnelRatio(coatNdotVrt, coatRRT);
        }
        // DH-1961 — and the coat's environment lobe, whose sky share the deferred pass handed over with the base's.
        // Traced at the base's roughness: one ray cannot be both lobes, and a thin coat's level is what matters.
        if ((u.pathFlags & kPathFlagCoatTraced) != 0u && coatWRT > 0.0) fres += lw.coatReflection;
        // Glossy cone widens with roughness² (GGX α scales as roughness²); mirror
        // surfaces stay tight. Harmonised with the soup-path kernel in
        // IlluminatoramaRT.metal (#60 task 5) — was the linear `roughness * 0.5`,
        // which over-blurred shiny surfaces and under-blurred rough ones. The
        // width coefficient now lives next to the glass path's in
        // IlluminatoramaSecondary.h (`kReflConeK`), so the two numbers can be
        // compared instead of hunted for.
        //
        // ── The sub-pixel-cone trap, and why this path never fell into it ──────
        // The old gate here was `coneTheta > 1e-4` — an order of magnitude below
        // the ~1e-3 rad at which a cone is still sub-pixel, i.e. the exact shape
        // of the bug that made polished GLAZING jitter. This path escaped it only
        // because `roughness` is CLAMPED to ≥ 0.045 up at the G-buffer read
        // (search `max(0.045`, ~170 lines above), which floors the cone at
        // 2.4e-3 rad — always above the threshold. The glass pass was uniquely
        // exposed because it alone reads raw per-instance roughness with no floor.
        // The shared `secondaryConeVisible` therefore changes NOTHING here today —
        // but if that clamp is ever lowered, this site is protected by the same
        // rule as glass instead of quietly going live.
        const uint baseRays = max(1u, u.reflRays);
        uint rrays = baseRays;
        // DH-2072 — one ray in many finds a small sunlit patch across a room, and a satin floor showed it as blotches. The
        // count comes from EARLIER frames' noise, never this frame's samples, so each frame's mean stays unbiased.
        bool lookForSky = true;
        if (u.reflNoiseTarget > 0.0) {
            const uint2 block = gid / 8u;
            rrays = max(baseRays, illumiReflRaysForNoise(abs(reflNoise.read(block).r), u.reflNoiseTarget));
            // The sky-only rays below quiet a small bright piece of sky. Where no ray of this block or the eight around it has
            // met any (some 600 a frame), there is none to quiet. The shaded rays go on looking, with their full weight, so
            // the light is the same, and the block looks again from the frame after one finds sky. The sign is the block's note.
            lookForSky = false;
            for (int j = -1; j <= 1 && !lookForSky; ++j) for (int i = -1; i <= 1; ++i)
                lookForSky = lookForSky || reflNoise.read(uint2(clamp(int2(block) + int2(i, j), int2(0), int2(reflNoise.get_width(), reflNoise.get_height()) - 1))).r < 0.0;
        }
        // The glass path's OTHER half — "a cone worth tracing is a cone worth averaging" —
        // deliberately does NOT apply here, and the reason is the roughness floor above.
        // `secondaryConeSamples` returns 1 only when the cone is sub-pixel; the floor of 0.045
        // puts every surface above that, so wiring it in here would raise EVERY reflection to at
        // least 2 rays unconditionally — a flat 2× on this path for scenes that never asked for
        // it, with no measurement showing the second sample buys anything at a 0.14° cone. The
        // count stays the host's to choose (`reflRays`, default 1). If a Visualizer scene wants
        // resolved glossy reflections it should raise its own budget, and if that budget is ever
        // made cone-aware the place to do it is the host, where the cost is visible.
        //
        // Kept as a comment rather than deleted because the asymmetry with glass is deliberate
        // and someone will otherwise "fix" it back.
        float3 acc = float3(0.0);
        uint hits = 0u;
        float3 accSky = float3(0.0); uint skyMisses = 0u;   // DH-1953 — `kPathFlagReflSkyOnMiss`
        // Not on a leaf (`normalRoughness.a` < 0.5): the deferred pass keeps 12 % of a leaf's sky reflection, because a
        // crown of flat cards at full strength mirrors the sky and turns blue-grey. Its stand-in already carries that cut.
        // (DH-2050: tried traced, sky only where the crown is open. Still frosted the crowns; Cycles shows no such veil.)
        const bool skyOnMiss = (u.pathFlags & kPathFlagReflSkyOnMiss) != 0u
            && (nrH.a >= 0.5h || ((u.leafFacesViewer & 2u) != 0u && nrH.a > half(kLeafPhysicalTagMin)));   // DH-2091
        isect.accept_any_intersection(false);
        // DH-1961 — with the coat traced (`kPathFlagCoatTraced`) each sample traces BOTH lobes, the base and the coat,
        // each at its own roughness and carrying its own weight (as a ratio to `fres`, which multiplies the average
        // below). A heavy polished coat (a bathtub's 0.6 @ 0.08) traced at its rough base's 0.45 read the radiance
        // cache's 5 cm cells as blotches across the tub front; at its own roughness it sees the room sharp, as Cycles
        // does. Not one lobe at random: a base lobe traced on a fraction of the frames sees too few of the cache's
        // jittered cells (blotches again), and a base hit standing in for 1 / p_base of the sky subtracted more than
        // the pixel held (clamped at 0, the glazed tile went white). The coat ray takes ONE gather where a sharp lobe
        // takes `u.reflSharpGathers` — eight per coat ray on every tiled pixel tripped the GPU watchdog — and the
        // still's frames average it. Only the base's hits replace the deferred sky; the coat is not in it.
        float pCoat = 0.0; float3 rwCoat = float3(1.0), rwBase = float3(1.0);
        const float coatTraceRough = max(0.045, coatRRT);
        float3 Nc = N, Rc = R;   // the coat's normal and mirror direction (its smooth normal when the G-buffer has it)
        if ((u.pathFlags & kPathFlagCoatTraced) != 0u && coatWRT > 0.0) {
            half4 mc = (gid.x < gMaterialRT.get_width() && gid.y < gMaterialRT.get_height())
                     ? gMaterialRT.read(gid) : half4(0.0h);   // the live lane binds a 1×1 stand-in
            if (mc.r < -0.5h) { Nc = octDecode(float2(mc.gb)); Rc = reflect(-V, Nc); }
            const float3 lum = float3(0.2126, 0.7152, 0.0722);
            float3 fBase = max(fres - lw.coatReflection, float3(0.0));
            float lc = dot(lw.coatReflection, lum), lb = dot(fBase, lum);
            pCoat = lc / max(lc + lb, 1e-6);
            float3 inv = 1.0 / max(fres, float3(1e-6));
            rwCoat = lw.coatReflection * inv;
            rwBase = fBase * inv;
        }
        const uint lobes = pCoat > 0.0 ? 2u : 1u;
        // The same count every frame, so these rays walk one stream together; the noise-dealt ones each need their own.
        uint steadyRays = baseRays;
        // DH-2187 — a joint between boards faces another way than they do, so no neighbour's rays may clean it
        // (`illumi_spec_atrous`), and its lucky rays were white dots along a ceiling. It gets its own: more rays, the same mean.
        // Under a varnish only: a glazed tile's rays each start a light path, and its joints cost a tiled bathroom 15 % for nothing seen.
        if ((u.specDenoise & 4u) != 0u && hasNg && coatWRT < kReflThinCoat && dot(Ng, bumpN) < kReflJointCos) steadyRays = max(steadyRays, kReflAdaptiveMaxRays);
        // DH-2188 — a satin metal is nothing but its reflection, and its parts are thin (a mirror's frame, a pull): few neighbours
        // to share rays with, so each lucky one was a bright spot.
        else if ((u.specDenoise & 8u) != 0u && metalness > 0.5 && roughness > 0.2) steadyRays = max(steadyRays, kReflMetalRays);
        if (kRTReflPaths) steadyRays = min(steadyRays, max(baseRays, kReflPathsPerPixel / lobes));
        rrays = max(rrays, steadyRays);
        if (kRTReflPaths) rrays = min(rrays, kReflPathsPerPixel / lobes);   // DH-2183 — room for what it may write down
        uint baseHits = 0u;
        // DH-2083 — a silvered plate (raw roughness, before the 0.045 floor) is an exact mirror: no cone.
        const bool mirrorPicture = (u.specDenoise & 2u) != 0u && pCoat <= 0.0 && float(nrH.b) <= kSpecMirrorPictureRough
                                && reflStride == 1u;
        const bool reflGGX = (u.reflSampling & 8u) != 0u;   // DH-2021 — the lobe's own shape
        const PathGlossyLobe lobeBase = reflLobe(V, N, F0, reflRough, dfgLUT);
        const PathGlossyLobe lobeCoat = reflLobe(V, Nc, float3(0.04), coatTraceRough, dfgLUT);
        // DH-2070 — the grain, read as the deferred kernel reads it: amount and axis in the class tag, the per-texel angle in
        // `material`.
        float grainA = nrH.a > 3.5h ? 0.0 : nrH.a > 2.001h ? float(nrH.a) - 2.0 : (nrH.a > 1.001h ? float(nrH.a) - 1.0 : 0.0);
        float3 grainDir = float3(0.0);
        if (reflGGX && grainA > 0.001) {
            grainDir = anisoBaseTangent(N, nrH.a > 2.001h);
            float2 e2 = float2(0.0);
            if (gid.x < gMaterialRT.get_width() && gid.y < gMaterialRT.get_height()) e2 = illumiMaterialGrain(gMaterialRT.read(gid));
            if (dot(e2, e2) > 0.5 && dot(e2, e2) < 1.5) {
                const float phi = 0.5 * atan2(e2.y, e2.x);
                grainDir = normalize(cos(phi) * grainDir + sin(phi) * normalize(cross(N, grainDir)));
            }
        } else { grainA = 0.0; }
        for (uint i = 0; i < rrays * lobes; ++i) {
            float rRough = reflRough; float3 rw = float3(1.0);
            float3 Rr = R, Nr = N;
            bool pickCoat = false;
            if (pCoat > 0.0) {
                pickCoat = (i % 2u) == 1u;
                rRough = pickCoat ? coatTraceRough : reflRough;
                rw = pickCoat ? rwCoat : rwBase;
                if (pickCoat) { Rr = Rc; Nr = Nc; }
            }
            float3 dir = Rr;
            if (!mirrorPicture && secondaryConeVisible(rRough, kReflConeK)) {
                // DH-0952 — the pixel's progressive Sobol stream
                // An extra ray walks a stream of its own: the base one must stay contiguous from frame to frame.
                const uint rayN = i / lobes, extra = rayN < steadyRays ? 0u : rayN - steadyRays + 1u;
                float2 cq = (u.reflSampling & 1u) == 0u ? float2(0.0)
                    : extra == 0u ? illumiSobolOwen2DShuffled(reflIndex * steadyRays + rayN, reflSobolSeed)
                                  : illumiSobolOwen2DShuffled(reflIndex, reflSobolSeed ^ (extra * 0x9E3779B9u));
                if ((u.reflSampling & 1u) == 0u) { cq.x = rnd(seed); cq.y = rnd(seed); }
                if (reflGGX) {   // DH-2021
                    rw *= (grainA > 0.0 && !pickCoat) ? reflLobeSampleGrained(lobeBase, grainA, grainDir, cq, dir)
                                                      : reflLobeSample(pickCoat ? lobeCoat : lobeBase, cq, dir);
                    if (all(rw <= 0.0) || (hasNg && dot(dir, Ng) <= 0.0)) {
                        // Below the surface: a true zero of the lobe (the split-sum weight already counts it). The
                        // stand-in sky still leaves for it, and the filter must see the zero.
                        hits += 1u; if (!pickCoat) baseHits += 1u;
                        reflDistAcc += u.reflMaxDist; reflDistN += 1.0;
                        continue;
                    }
                } else {
                    dir = coneSample(Rr, secondaryConeRad(rRough, kReflConeK), cq.x, cq.y);
                }
            }
            // DH-1961 — a cone sample below the surface is FOLDED back above it, not dropped. A dropped sample
            // was never counted in `hits`, so its share of the deferred pass's outdoor-sky reflection stayed in
            // the pixel (`skySeenThrough` removes only `hits / rrays` of it). At roughness 0.9 the cone is wide
            // and much of it lies below a wall, so a closed, lamp-lit bathroom kept a daylit sky's reflection on
            // every wall: on 4000 Sunset's primary bath (clay, Cycles comparison) Daydream's specular read 11x
            // Cycles' glossy (0.00022 vs 0.00002) and vanished once every traced pixel removed the whole sky.
            // Folded: bath clay 1.79x -> 1.37x Cycles, specular 1.9x; the daylit kitchen is unchanged (clay
            // +0.08 -> +0.05 st, full +0.34 -> +0.34). Mirroring about the surface keeps the sample in the
            // lobe's own hemisphere: the room it would have seen.
            float dn = dot(dir, Nr);
            if (dn < 0.0) { dir = dir - 2.0 * dn * Nr; dn = -dn; }
            if (dn <= 1e-4) continue;
            ray r; r.origin = Pofs; r.direction = dir;
            r.min_distance = max(u.rayTMin, 1e-3); r.max_distance = u.reflMaxDist;
            // C3 — DELIBERATELY the opaque mask, NOT `transportRayMask`. A
            // reflection is a CAMERA-VISIBLE ray: whatever it hits is drawn into
            // the picture. An invisible occluder (0x04) is a slab that exists for
            // light and is deliberately not drawn, so showing one in a glossy floor
            // would put a ceiling in the frame that is nowhere else in it. Flagged
            // for Danny; measured in `testRTReflectionRaysDoNotShowInvisibleCeilings`.
            auto res = isect.intersect(r, accel, 0x01u);
            reflDistAcc += (res.type == intersection_type::none) ? u.reflMaxDist : res.distance;   // DH-0539
            reflDistN += 1.0;
            // DH-2070 — what a reflection shows beyond a window came through its glass, as a light path's sky does.
            rw *= pathPanesCrossed(u, sec, r.origin, dir, res.type == intersection_type::none ? INFINITY : res.distance);
            // Daydream DH-2171 — metal has no colour of its own to light: what it shows is what IT reflects. Shaded matte, a tap, a
            // brass lamp or a steel range was a dull grey shape in every mirror and polished top. The ray goes on off the
            // metal, twice at most, and what it lands on is shaded in its place.
            bool offMetal = false; float seenRough = rRough;   // the widest lobe on the way
            if ((u.pathFlags & kPathFlagReflSkyOnMiss) != 0u && u.pathBounces > 0u && u.radCacheCell <= 0.0) {
                for (uint mb = 0u; mb < 2u && res.type == intersection_type::triangle; ++mb) {
                    const float2 mrH = secondaryMaterial(res.instance_id, insts);
                    if (mrH.x < 0.5 || any(secondaryEmission(res.instance_id, insts) > 0.0)) break;
                    SecondaryHit m;
                    m.P = r.origin + dir * res.distance;
                    m.N = hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal);
                    if (dot(m.N, dir) > 0.0) m.N = -m.N;
                    m.bary = res.triangle_barycentric_coord;
                    m.instanceID = res.instance_id; m.primitiveID = res.primitive_id;
                    m.muO = saturate(-dot(m.N, dir));
                    const float3 Am = saturate(secondaryAlbedo(m, secFull, sec, albedoAtlas));
                    if (mb == 0u && (u.reflSampling & 16u) != 0u) {
                        const float3 glint = reflHitSunGloss(m, -dir, Am, u, sec, dfgLUT, rRough * rRough, Ld, 0.5 * u.sunSoftnessRad);
                        // Shade the cascades prove is skipped, as at the hit below.
                        if (any(glint > 0.0) && (reflSunDisc || illumiHitSunProven(isect, accel, sunCascades, cascadeCull, cascadeCullStats, m.P, m.N, Ld, secFull.occluderMask) == 0u))
                        {
                            SecondaryShadeParams pG = secFull;
                            pG.shadowRays = reflGlintShadowRays(rw * glint, u.sunColor, pG.shadowRays);
                            acc += rw * glint * secondarySunVisibility(isect, accel, m.P, m.N, Ld, pG, seed)
                                 * illumiCloudSunTransmittance(sec.cloudShadow, m.P, Ld);
                        }
                    }
                    float3 out;
                    const float2 xm = float2(rnd(seed), rnd(seed));
                    PathGlossyLobe lm = reflLobe(-dir, m.N, Am, max(0.045, mrH.y), dfgLUT);
                    lm.scale = float3(1.0);   // the metal's own reflectance; `reflLobe` leaves that to its caller
                    const float3 wm = reflLobeSample(lm, xm, out);
                    offMetal = true; seenRough = max(seenRough, mrH.y);
                    if (all(wm <= 0.0)) { rw = float3(0.0); break; }
                    rw *= wm; dir = out;
                    r.origin = m.P + m.N * max(1e-3, 2e-4 * res.distance); r.direction = dir;
                    isect.accept_any_intersection(false);
                    res = isect.intersect(r, accel, 0x01u);
                    rw *= pathPanesCrossed(u, sec, r.origin, dir, res.type == intersection_type::none ? INFINITY : res.distance);
                }
            }
            // DH-1961 — the deferred pass left the coat out (`kFrameFlagCoatTraced`), so a coat ray that leaves the room
            // brings the sky itself. It replaces nothing, so it is not a hit.
            if (res.type == intersection_type::none && pickCoat) {
                constexpr sampler skySampC(filter::linear, address::repeat);
                float3 sky = skyEquirect.sample(skySampC, dirToEquirectUV(dir)).rgb;
                if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(dot(sky, float3(0.2126, 0.7152, 0.0722))), u.scotopicDesaturation);
                acc += sky * u.skyIntensity * rw;
                continue;
            }
            if (res.type == intersection_type::none && skyOnMiss) {   // DH-1953
                // A ceiling left out of the picture (a dollhouse view, mask 0x04) still keeps the sky out: that ray
                // leaves the stand-in, as every miss did.
                isect.accept_any_intersection(true);
                bool roofed = isect.intersect(r, accel, 0x04u).type != intersection_type::none;
                isect.accept_any_intersection(false);
                if (roofed) continue;
                constexpr sampler skySampR(filter::linear, address::repeat);
                float3 sky = skyEquirect.sample(skySampR, dirToEquirectUV(dir)).rgb;
                if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(dot(sky, float3(0.2126, 0.7152, 0.0722))), u.scotopicDesaturation);
                accSky += sky * u.skyIntensity * rw;
                skyMisses += 1u;
                if (!pickCoat) baseHits += 1u;
                continue;
            }
            if (kRTCurvesEnabled && res.type == intersection_type::curve) {
                // Curve reflection hit (#60 item 7) — same shading shape as the
                // triangle re-shade below (ambient + sun + the set's emission).
                uint setIdx = res.instance_id - u.curveInstanceBase;
                if (setIdx < u.curveSetCount) {
                    float3 hitP = r.origin + dir * res.distance;
                    float3 hitN = curveHitNormal(setIdx, res.primitive_id,
                                                 res.curve_parameter, hitP,
                                                 curveSets, curvePts, curveSegs);
                    RTCurveSetData cs = curveSets[setIdx];
                    float3 cA = cs.albedoRoughness.xyz;
                    float3 hitRad = cs.emissionPad.xyz + cA * u.skyAmbient;
                    float hN = saturate(dot(hitN, Ld));
                    if (hN > 0.0) {
                        isect.accept_any_intersection(true);
                        ray sr; sr.origin = hitP + hitN * 2e-3; sr.direction = Ld;
                        sr.min_distance = 2e-3; sr.max_distance = 1e4;
                        float sv = (isect.intersect(sr, accel, u.transportRayMask).type != intersection_type::none) ? 0.0 : 1.0;
                        isect.accept_any_intersection(false);
                        hitRad += cA * (1.0 / M_PI_F) * u.sunColor * hN * sv;
                    }
                    acc += hitRad * rw;
                    hits += 1u;
                    if (!pickCoat) baseHits += 1u;
                }
                continue;
            }
            if (res.type != intersection_type::triangle) continue;
            hits += 1u;
            if (!pickCoat) baseHits += 1u;
            // Re-shade through the ONE secondary-ray surface shader (see
            // IlluminatoramaSecondary.h), cached or not. This is where this path used to
            // shade a reflected surface with the instance's MEAN albedo under a flat
            // exterior-strength `albedo * skyAmbient` — no texture, no local lights, no
            // emission, no interior split. Fixed once, for both paths.
            SecondaryHit h;
            h.P = r.origin + dir * res.distance;
            h.N = hitWorldNormal(res.instance_id, res.primitive_id, insts, objNormal);
            if (dot(h.N, dir) > 0.0) h.N = -h.N;          // face the incoming ray
            h.bary = res.triangle_barycentric_coord;
            h.instanceID = res.instance_id; h.primitiveID = res.primitive_id;
            h.muO = saturate(-dot(h.N, dir));             // DH-1301
            // DH-0622 — same card resolution as the GI path: the cache supplies only the
            // indirect term the shader would otherwise estimate with its fill.
            uint cardState = SURF_STAT_RESHADE;
            float3 cacheIrr = float3(0.0);
            if (u.surfCacheEnabled != 0) {
                uint gp = soupTriBase[res.instance_id] + res.primitive_id;
                uint hitCard = (gp < u.surfTriCount) ? triCard[gp] : 0xFFFFFFFFu;
                if (hitCard != 0xFFFFFFFFu && u.surfFeedbackEnabled != 0) cardRequested[hitCard] = 1u;
                if (hitCard == 0xFFFFFFFFu) {
                    cardState = SURF_STAT_NOCARD;
                } else if (surfCardRect[hitCard].z > 0.0) {
                    cardState = SURF_STAT_CACHED;
                    cacheIrr = sampleSurfCacheIndirectRT(surfAtlas, gp, h.bary, triCard, triUVa, triUVc,
                                                         res.primitive_data, surfCardRect,
                                                         u.surfAtlasW, u.surfAtlasH);
                    if (u.debugSurfCacheVar != 0) {
                        surfVarAcc += sampleSurfCacheVarRT(surfAtlas, gp, h.bary, triCard, triUVa, triUVc,
                                                           res.primitive_data, surfCardRect,
                                                           u.surfAtlasW, u.surfAtlasH);
                        surfVarN++;
                    }
                } else {
                    cardState = SURF_STAT_FALLBACK;
                    cacheIrr = secondaryIndirectFill(h.N, secondaryLayerBits(res.instance_id, insts),
                                                     secFull, irrCube);
                }
            }
            surfStat(surfHitStats, u.surfStatsEnabled, 4u + cardState);
            float3 cacheTerm = float3(0.0);
            SecondaryShadeParams pHit = secFull;   // DH-1588 — the cascades may prove this hit's sun shadow
            pHit.sunShadowProven = pHit.shadowRays == 0u || reflSunDisc ? 0u
                : illumiHitSunProven(isect, accel, sunCascades, cascadeCull, cascadeCullStats, h.P, h.N, Ld, pHit.occluderMask);
            // On the PATH lane a reflected surface is lit the way a directly seen one is, by the traced
            // light, not the fitted room fill. With the fill, a mirror showed the room far brighter than
            // the room around it (Daydream, a dark-tiled bathroom). Cache BUILD frames are held out of
            // the still, so they skip this.
            const bool tracedHit = u.pathBounces > 0u && u.radCacheCell <= 0.0 && cardState == SURF_STAT_RESHADE
                                && !ablReflShade;
            // Daydream DH-2020 — the sun's own highlight on what the ray hit: neither the cache's cells (matte light only)
            // nor the matte shading below carries it.
            if (tracedHit && (u.reflSampling & 16u) != 0u && pHit.sunShadowProven == 0u) {
                // DH-2164 — never blurred past the REFLECTING lobe's own width: a glint that wide is found by its rays often
                // enough. The lamp floor (0.25) that stood here spread a painted fascia's glint 200 times too thin, and
                // the lacquered table mirroring it lost its highlight.
                const float aFloor = rRough * rRough;
                const float3 glint = reflHitSunGloss(h, -dir, secondaryAlbedo(h, secFull, sec, albedoAtlas), u, sec, dfgLUT, aFloor, Ld, 0.5 * u.sunSoftnessRad);
                if (any(glint > 0.0)) {
                    SecondaryShadeParams pG = pHit;
                    pG.shadowRays = reflGlintShadowRays(rw * glint, u.sunColor, pG.shadowRays);
                    acc += rw * glint * secondarySunVisibility(isect, accel, h.P, h.N, Ld, pG, seed)
                         * illumiCloudSunTransmittance(sec.cloudShadow, h.P, Ld);
                }
            }
            // The radiance cache already holds the light leaving this patch, averaged over many paths:
            // read it, putting the texture's own detail back over the cell's average. A fresh path per
            // reflection ray is the same light with one sample, and grains every mirror and metal.
            //
            // Daydream DH-1965 — but only where the lobe is itself at least a cell wide at the hit. A cell is
            // a box filter (5 cm, jittered across the still's frames) of EVERYTHING leaving the patch — the
            // print's colour edges, the sun's shadow lines — and the `detail` ratio restores only the
            // texture's contrast against the instance's mean, not the cell's blend: a mirror (cone ~0.3° at
            // the 0.045 floor) showed the room as soft 5 cm blocks while the tiles beside it were crisp.
            // A narrower lobe shades the hit like a directly seen surface: textured albedo, the sun and
            // lamps exact, one traced bounce that reads the cache at ITS vertex (the branch below).
            const bool lobeCoversCell = (u.pathFlags & kPathFlagReflCacheAllLobes) != 0u
                || !mirrorPicture && res.distance * 2.0 * secondaryConeRad(rRough, kReflConeK) >= -u.radCacheCell;
            // DH-1961 — never on a pixel whose coat the trace owns: once the coat's sky glare leaves the deferred pass,
            // the cells this lobe reads show through as blotches across a glazed tub front (the same at every lobe
            // split — they were always there, under +1.9 stops of reflected sky). Its hits are shaded as directly
            // seen surfaces are, with one traced bounce.
            // DH-2004 — a THIN coat (varnished wood, 0.10–0.15; a glaze is 0.55–0.6) reads them again, in both lobes. Its
            // sheen is a few percent of the pixel, far too faint to show a 5 cm cell, while one fresh gather per ray left
            // every wooden deck and ceiling sandy at the end of the still. The coat is an instance's constant, so the
            // limit draws no edge inside a surface.
            // (Only at hits out of the sun, or over a 20 cm disc: both further from a 4-ray still than this.)
            const bool thinCoat = pCoat > 0.0 && coatWRT < kReflThinCoat && ((u.reflSampling >> 1u) & 1u) == 0u;
            if (tracedHit && u.radCacheCell < 0.0 && ((lobeCoversCell || thinCoat) && (pCoat <= 0.0 || thinCoat) || (u.pathFlags & (1u << 27)) != 0u)
                && all(secondaryEmission(res.instance_id, insts) <= 0.0)) {
                float3 Lo;
                float2 jitter = float2(rnd(seed), rnd(seed));
                bool cached;
                if (thinCoat) {
                    // DH-2004 — a coat's lobe is far narrower than a cell, so one noisy cell showed as a dot in a
                    // varnished ceiling: read around the hit instead, twice, a cell's radius out. Where the two are
                    // far apart, either a freak path was averaged into one of them (nothing caps what is written) or
                    // a sun patch ends there: the ray is shaded afresh, which is right for both. (Taking the darker
                    // lost 9 % of a ceiling's level.)
                    float3 t = normalize(cross(h.N, abs(h.N.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0)));
                    float3 b = cross(h.N, t), pair[2];
                    bool got[2];
                    for (uint k = 0u; k < 2u; ++k) {
                        float rad = kReflThinCoatSpread * -u.radCacheCell * sqrt(rnd(seed)), phi = 2.0 * M_PI_F * rnd(seed);
                        got[k] = rcLeaving(rcKeys, rcData, h.P + rad * (cos(phi) * t + sin(phi) * b), h.N,
                                           -u.radCacheCell, jitter, pair[k], kReflThinCoatSamples);
                    }
                    float la = got[0] ? pathLuma(pair[0]) : 0.0, lb = got[1] ? pathLuma(pair[1]) : 0.0;
                    cached = got[0] && got[1] && max(la, lb) <= kReflThinCoatOutlier * min(la, lb);
                    if (cached) Lo = 0.5 * (pair[0] + pair[1]);
                } else {
                    cached = (u.reflSampling & 128u) != 0u   // DH-2056
                        ? rcLeavingDespeckled(rcKeys, rcData, h.P, h.N, -u.radCacheCell, jitter, Lo)
                        : rcLeaving(rcKeys, rcData, h.P, h.N, -u.radCacheCell, jitter, Lo);
                }
                if (cached) {
                    float3 mean = insts[res.instance_id].albedoTriBase.xyz * secondaryPaint(h, sec);
                    float3 detail = clamp(secondaryAlbedo(h, secFull, sec, albedoAtlas) / max(mean, 0.02), 0.25, 4.0);
                    acc += Lo * detail * rw;
                    continue;
                }
            }
            // A lamp's own surface, a cell with no samples, or no cache: trace the hit's indirect.
            // Emitting area lights are added here; the openings are the path's own.
            if (tracedHit) {
                const uint hitBits = secondaryLayerBits(res.instance_id, insts);
                float3 envPart = float3(0.0);
                // DH-1965 — a sharp lobe that skipped the cache shows this hit's light as a PICTURE, one gather per
                // pixel per frame and no filter after it: average `u.reflSharpGathers` of them (mirror pixels only).
                const uint gatherStride = (u.radCacheCell < 0.0 && !lobeCoversCell && !pickCoat) ? max(1u, u.reflSharpGathers) : 1u;
                const uint gathers = kRTReflPaths ? min(gatherStride, max(1u, kReflPathsPerPixel / (rrays * lobes))) : gatherStride;
                const uint extraRay = i / lobes < steadyRays ? 0u : i / lobes - steadyRays + 1u;   // DH-2072 — its own stream here too
                cacheIrr = float3(0.0);
                // DH-2166 — a thin sheet (leaf, petal, curtain) also passes on what falls on its FAR face; lit on the near one
                // alone, a crown with the sun behind it mirrored half as bright as it is. The gathers take the two faces
                // in turn, frame by frame: a second gather's code slowed every export by 13 %, leaves in sight or not.
                const float sheetT = (u.pathFlags & kPathFlagThinTransmission) != 0u
                    ? thinSheetRatioFromLane(sec.insts[h.instanceID].nrm2.w) : 0.0;
                float3 farIrr = float3(0.0);
                for (uint g = 0u; g < gathers; ++g) {
                    const bool farG = sheetT > 0.0 && ((u.giProgressiveIndex + g + i / lobes + pcgHash(gid.x ^ gid.y * 0x9E3779B9u)) & 1u) != 0u;
                    const float3 Ng2 = farG ? -h.N : h.N;
                    const uint pathIndex = (u.giProgressiveIndex * steadyRays * lobes + (extraRay == 0u ? i : i % lobes)) * gatherStride + g;
                    const uint2 pathGid = gid + uint2(7919u, 3571u) + extraRay * uint2(1013u, 6197u);
                    float3 Lp = float3(0.0);
                    if (kRTReflPaths) {
                        // The weight this path's light would get below: `shadeSecondarySurface`'s matte, or the sheet's far face.
                        const float share = (sheetT > 0.0 ? 2.0 : 1.0) / float(gathers);
                        float3 w = float3(share / float(rrays));
                        const bool mirror = mirrorPicture && !offMetal && !farG;
                        if (!mirror) {
                            float3 A = secondaryAlbedo(h, secFull, sec, albedoAtlas);
                            if (farG) { A = saturate(A); A = min(thinSheetTransmittance(A, sheetT), max(1.0 - A, 0.0)); }
                            else if (pHit.diffuseRoughnessOn > 0.5) A *= secondaryEONRatio(A, h.instanceID, h.muO, insts);
                            w = share * A * rw;
                        }
                        reflPathAdd(reflPaths, bandRow, reflHead, h.P, Ng2, hitBits, w, pathIndex, pathGid, mirror);
                    } else {
                        Lp = illumiPathTraceIncoming(isect, accel, h.P, Ng2, hitBits, pathIndex, pathGid, u, sec, secFull, skyEquirect,
                                                     irrCube, albedoAtlas, seed, rcKeys, rcData, dfgLUT, envPart, nullptr, 0u);
                    }
                    const float3 Lg = Lp
                              + secondaryAreaLightFill(isect, accel, h.P, Ng2, hitBits, secFull, sec, seed, true);
                    if (farG) farIrr += 2.0 * Lg; else cacheIrr += sheetT > 0.0 ? 2.0 * Lg : Lg;
                }
                cacheIrr /= float(gathers);
                if (sheetT > 0.0) {
                    isect.accept_any_intersection(false);
                    farIrr /= float(gathers);
                    const float3 As = saturate(secondaryAlbedo(h, secFull, sec, albedoAtlas));
                    const float nlf = -dot(h.N, Ld);
                    if (nlf > 0.0)
                        farIrr += (1.0 / M_PI_F) * u.sunColor * nlf * secondarySunVisibility(isect, accel, h.P, -h.N, Ld, secFull, seed)
                                * illumiCloudSunTransmittance(sec.cloudShadow, h.P, Ld);
                    acc += rw * min(thinSheetTransmittance(As, sheetT), max(1.0 - As, 0.0)) * farIrr;
                }
                if (mirrorPicture && !offMetal && !ablReflShade) {
                    float3 A = secondaryAlbedo(h, secFull, sec, albedoAtlas);
                    if (pHit.diffuseRoughnessOn > 0.5) A *= secondaryEONRatio(A, h.instanceID, h.muO, insts);
                    mirrorE += cacheIrr; mirrorA = A * rw; mirrorHits += 1.0;
                    mirrorN = h.N - 2.0 * dot(h.N, N) * N;   // as the picture shows it
                }
                isect.accept_any_intersection(false);
                pHit.areaLightCount = 0u;
            }
            if (!ablReflShade)
            acc += rw * shadeSecondarySurface(isect, accel, h, pHit, sec, irrCube, albedoAtlas, seed,
                                         tracedHit || cardState == SURF_STAT_CACHED || cardState == SURF_STAT_FALLBACK,
                                         cacheIrr, cacheTerm);
            // DH-1961 — a lamp's glowing surface whose light a LIGHT already delivers (`secondaryGlowCounted`): the
            // deferred pass drew that lamp's highlight on this surface analytically, smooth, so a glossy lobe that
            // also collects the glow counts the lamp twice — and the second copy arrives as the rare ray that
            // lands on a small, very bright bulb: the white glitter on the bath's glazed tile (85 % of the
            // speck energy, by a per-ray source census). A lobe that is near a mirror keeps it: there the
            // analytic highlight is a pinpoint and the bulb's own shape is the picture. Faded, not stepped
            // (DH-1537: a roughness texture straddling a step draws camouflage).
            if (!ablReflShade && secondaryGlowCounted(res.instance_id, insts)) {
                const float glowDrop = smoothstep(kReflGlowKeepRough, 2.0 * kReflGlowKeepRough, seenRough);
                acc -= rw * secondaryEmission(res.instance_id, insts) * glowDrop;
            }
            if (!tracedHit) cacheRefl += cacheTerm * rw;
        }
        // Daydream DH-1953 — how much of a wide lobe leaves through an opening is a coin toss per ray, and one ray a frame
        // left it as grain (a floor by a glass wall 1.1 % -> 4.7 %). These rays only ask "sky or not", which costs a
        // fraction of a shaded hit; the sky's share is the mean over them and the shaded ray, the room's share still
        // comes from the shaded ray alone, so both stay unbiased.
        reflSawSky = skyMisses > 0u;
        constexpr uint kReflSkyRays = 4u;
        if (skyOnMiss && reflRough > kReflThinCoat && lookForSky) {
            constexpr sampler skySampX(filter::linear, address::repeat);
            isect.accept_any_intersection(true);
            for (uint k = 0u; k < kReflSkyRays; ++k) {
                float2 q = illumiSobolOwen2DShuffled(reflIndex * kReflSkyRays + k, reflSobolSeed ^ 0x5bd1e995u);
                float3 dir, rwS = rwBase;
                if (reflGGX) {
                    rwS *= grainA > 0.0 ? reflLobeSampleGrained(lobeBase, grainA, grainDir, q, dir)
                                        : reflLobeSample(lobeBase, q, dir);
                    if (all(rwS <= 0.0) || (hasNg && dot(dir, Ng) <= 0.0)) continue;
                } else {
                    dir = coneSample(R, secondaryConeRad(reflRough, kReflConeK), q.x, q.y);
                }
                float dn = dot(dir, N);
                if (dn < 0.0) dir -= 2.0 * dn * N;   // folded back above the surface, as the shaded ray is
                ray sr; sr.origin = Pofs; sr.direction = dir;
                sr.min_distance = max(u.rayTMin, 1e-3); sr.max_distance = u.reflMaxDist;
                if (isect.intersect(sr, accel, 0x05u).type != intersection_type::none) continue;   // 0x04: as above
                float3 sky = skyEquirect.sample(skySampX, dirToEquirectUV(dir)).rgb;
                if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(dot(sky, float3(0.2126, 0.7152, 0.0722))), u.scotopicDesaturation);
                reflSawSky = true;
                accSky += sky * u.skyIntensity * rwS * pathPanesCrossed(u, sec, Pofs, dir, INFINITY);
            }
            isect.accept_any_intersection(false);
            accSky *= float(rrays) / float(rrays + kReflSkyRays);
        }
        acc += accSky; hits += skyMisses;
        reflection = (acc / float(rrays)) * fres * u.reflStrength * reflFade * reflWeight;
        reflPathK = fres * (u.reflStrength * reflFade * reflWeight / float(rrays));
        reflFresS = max(fres * u.reflStrength, float3(kReflDemodFloor));
        reflHitFraction = saturate(float(lobes > 1u ? baseHits : hits) / float(rrays) * u.reflStrength) * reflFade * reflWeight;
        reflTraced = reflDistN > 0.0;
        cacheTerms += (cacheRefl / float(rrays)) * fres * u.reflStrength * reflFade;
    }

    half4 prev = outHDR.read(gid);
    if (u.debugSurfCacheGI != 0) {
        // Isolation view: ONLY the surface cache's share — `albedo · cached indirect` at
        // every GI and reflection hit, carried through the same weights (DH-0622). What an
        // uncached hit also has is left out, so this is exactly what the cache adds;
        // replacing the lit composite makes the stale-pose ghost on a moved object
        // visible (it's sub-grain in the normal additive composite).
        outHDR.write(half4(half3(cacheTerms), prev.a), gid);
        rtDiffuse.write(half4(0.0h), gid);   // isolation view owns the pixel; add nothing
        return;
    }
    if (u.debugSurfCacheVar != 0) {
        // Isolation view: per-texel cache variance (E[L²] − μ²) averaged over the
        // GI + reflection cache hits this pixel made. Replaces the composite so the
        // cache's convergence state is visible — a freshly-reset / cold card lights
        // up, a long-static card is near-black. Same per-hit-of-secondary-rays
        // caveat as term 8: it shows the variance of whatever the GI/reflection rays
        // landed on, not the primary surface. This is what B1's filter will drive.
        float v = surfVarN > 0u ? surfVarAcc / float(surfVarN) : 0.0;
        outHDR.write(half4(half3(half(v)), prev.a), gid);
        rtDiffuse.write(half4(0.0h), gid);   // isolation view owns the pixel; add nothing
        return;
    }
    // C2 — split by FREQUENCY, matching `illumi_rt_lighting` (the soup kernel):
    //   • reflection is sharp and varies across a flat surface that shares
    //     depth+normal, so a depth+normal bilateral would smear it → composite
    //     straight in;
    //   • direct + indirect is the low-frequency Monte-Carlo grain → out to
    //     `rtDiffuse`, where `encodeRTGITemporalAccum` and then SVGF (or the
    //     fixed-radius bilateral) clean it before it reaches the composite.
    // Sky pixels early-out at the top, so `rtDiffuse` is left untouched there and
    // the denoise pass guards on the same depth test.
    // Daydream DH-1932 — the contact AO, read once: it occludes the traced indirect (below) and, as the
    // deferred IBL's specular occlusion does (Lagarde), the traced REFLECTION — a glossy counter otherwise
    // mirrors an object's un-occluded lower body as a bright rim right at its foot. 1.0 ⇒ both exact no-ops.
    float contactAOv;
    {
        uint2 aoDim = uint2(contactAO.get_width(), contactAO.get_height());
        uint2 outDim = uint2(rtDiffuse.get_width(), rtDiffuse.get_height());
        uint2 aoCoord = min(uint2(float2(gid) * float2(aoDim) / float2(outDim)), aoDim - 1u);
        contactAOv = float(contactAO.read(aoCoord).r);
    }
    if (contactAOv < 1.0 && (u.pathFlags & kPathFlagNoReflSpecOcclusion) == 0u) {
        float NdotVc = saturate(dot(N, normalize(u.cameraWorldPos - P)));
        const float reflOcc = saturate(pow(NdotVc + contactAOv, exp2(-16.0 * roughness - 1.0)) - 1.0 + contactAOv);
        reflection *= reflOcc; reflPathK *= reflOcc;
        // Daydream DH-2019 — the specular filter works on what the lobe SAW; how much of it the crevice lets out is
        // this pixel's own, like the Fresnel. Left in the filtered signal it was blurred out of every board joint.
        reflFresS = max(reflFresS * reflOcc, float3(kReflDemodFloor));
    }
    float3 skySeenThrough = float3(0.0);
    if (u.reflReplacesIBL != 0u && reflHitFraction > 0.0) {
        skySeenThrough = float3(specIBL.read(gid).rgb) * reflHitFraction;
    }
    // The traced GI owns the diffuse sky wherever it ran: the deferred share comes out.
    // DH-1961 — on the export's path lane the deferred pass never wrote it (`kPathFlagDiffSkyLeftOut`): nothing
    // to take out, and where the GI does not run this frame it goes back in whole.
    float3 diffSkyReplaced = float3(0.0);
    half3  diffSkyRestored = half3(0.0h);
    const bool diffSkyLeftOut = (u.pathFlags & kPathFlagDiffSkyLeftOut) != 0u && u.giReplacesDiffuseSky != 0u;
    if (u.giReplacesDiffuseSky != 0u && u.giRays > 0 && u.giStrength > 0.0) {
        if (!diffSkyLeftOut) diffSkyReplaced = float3(diffSky.read(gid).rgb);
    } else if (diffSkyLeftOut) {
        diffSkyRestored = diffSky.read(gid).rgb;
    }
    prev.rgb += diffSkyRestored;
    if (kRTReflPaths && reflHead != kReflPathNone) {
        device ReflPathHead& head = reflPathHeads(reflPaths)[reflPixel];
        head.head = reflHead;
        head.k = mirrorHits > 0.0 ? reflPathK : reflPathK / reflFresS;
    }
    if (mirrorHits > 0.0) {
        // Every ray of a mirror pixel is the same ray, so all of them hit (or none did) and the sky leaves whole. The picture
        // goes straight in; only its bounced light takes the chain. A negative distance marks it.
        const float3 mod = mirrorA * reflFresS;
        const float3 E = mirrorE / mirrorHits;
        outHDR.write(half4(max(prev.rgb - half3(skySeenThrough) - half3(diffSkyReplaced), half3(0.0h))
                           + half3(max(reflection - E * mod, float3(0.0))), prev.a), gid);
        rtSpecular.write(half4(half3(E), half(-max(reflDistAcc / reflDistN, 1e-3))), gid);
        rtSpecularFres.write(half4(half3(mod), specPackNormal(mirrorN)), gid);
    } else if (u.specDenoise != 0u && reflTraced) {
        // DH-0539 — the reflection and the sky it replaces BOTH leave the HDR here and travel together, as one
        // signed delta, through the specular chain; the composite adds the cleaned delta back. Taking only the
        // sky out here would leave its hit-fraction noise in the picture.
        // Daydream DH-2168 — an export's ray that leaves the room brings its own sky (`kPathFlagReflSkyOnMiss`), so there is no
        // such noise: the stand-in leaves here, pixel by pixel, and only the reflection is filtered. Filtered with it, the
        // stand-in came out smoothed from a picture that held it sharp: outdoor sky, tens of times a room's light, was left
        // as coloured speckle on polished stone.
        const bool standInLeavesHere = (u.pathFlags & kPathFlagReflSkyOnMiss) != 0u;
        const float3 standInHere = standInLeavesHere ? skySeenThrough : float3(0.0);
        outHDR.write(half4(max(prev.rgb - half3(standInHere) - half3(diffSkyReplaced), half3(0.0h)), prev.a), gid);
        rtSpecular.write(half4(half3((reflection - (skySeenThrough - standInHere)) / reflFresS), half(max(reflDistAcc / reflDistN, 1e-3))), gid);
        rtSpecularFres.write(half4(half3(reflFresS), reflSawSky ? 1.0h : 0.0h), gid);   // alpha: `illumi_spec_noise` reads it
    } else if (reflStride > 1u) {
        // DH-0952 — a strided frame carries S× the reflection delta (and the sky it replaces): clamp the SUM, not
        // the stand-in alone, or the S× sky would floor a dim pixel and bias the average up.
        outHDR.write(half4(half3(max(float3(prev.rgb) - skySeenThrough - diffSkyReplaced + reflection, float3(0.0))), prev.a), gid);
    } else {
        outHDR.write(half4(max(prev.rgb - half3(skySeenThrough) - half3(diffSkyReplaced), half3(0.0h)) + half3(reflection), prev.a), gid);
    }
    indirect *= contactAOv;   // DH-1932 — 1.0 unless the host bound the AO field
    rtDiffuse.write(half4(half3(direct + indirect), 1.0h), gid);
    if (kRTAOVEnabled) {
        // ── DH-1304 — this pass's share of every term, into the means the deferred pass began ──
        // Its diffuse (`direct` + `indirect`) goes out raw, its reflection replaces the sky the
        // deferred specular IBL put there, and the deferred stand-in it owns comes out of the
        // bookkeeping slice the deferred pass parked it in (`handoff` ⇒ 0 once both have run).
        float w = aovU.blend;
        float3 specDelta = reflection - skySeenThrough;
        aovAdd(aovOut, kAOVDirect,      direct, w, gid);
        aovAdd(aovOut, kAOVIndirect,    indirect - indirectEnv, w, gid);
        aovAdd(aovOut, kAOVEnvironment, indirectEnv, w, gid);
        aovAdd(aovOut, kAOVSpecular,    specDelta, w, gid);
        aovAdd(aovOut, kAOVHandoff,     float3(diffSkyRestored) - diffSkyReplaced, w, gid);   // DH-1961 — restored where left out
        aovAdd(aovOut, kAOVBeauty,      direct + indirect + specDelta + float3(diffSkyRestored) - diffSkyReplaced, w, gid);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Daydream DH-1879 — TRACE-FIRST: the path lane's first continuation, traced lean.
//
// Builds EXACTLY the ray `illumiPathTraceIncoming` builds at its primary vertex (same snapped origin,
// same offset arithmetic, same Owen-Sobol sample, same mask and range) for each of the pixel's `giRays`
// samples, and records the closest hit. Holds almost no state across the trace, so it compiles to the
// GPU's full occupancy; `illumi_rt_lighting_tlas` (the `kRTTraceFirst` variant) reads the record in place
// of tracing. Pixels the path lane never walks (sky, a strided cache-build tile, GI off) write nothing —
// the reader never looks at them. The `PathTraceFirst` gate holds the two lanes to the same picture.
kernel void illumi_rt_trace_first(
    texture2d<float, access::read>  gDepth     [[texture(0)]],
    texture2d<half,  access::read>  gNormalRgh [[texture(1)]],
    instance_acceleration_structure accel      [[buffer(0)]],
    constant RTInstUniforms&        u          [[buffer(3)]],
    device RTPreHit*                preHits    [[buffer(29)]],
    device float*                   preOrigin  [[buffer(30)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (u.abortRequested != 0u) return;
    if (gid.x >= u.width || gid.y >= u.height) return;
    float depth = gDepth.read(gid).r;
    if (depth >= 0.99999) return;

    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    half4 nrH0 = gNormalRgh.read(gid);
    float3 N = octDecode(float2(nrH0.rg));
    float3 Praw = worldPosFromDepth(ndc, depth, u.invViewProjection);
    if (u.leafFacesViewer != 0u) N = leafNormalToViewer(N, float(nrH0.a), u.cameraWorldPos - Praw);   // DH-2050
    float snapT = illumiSnapDistance(accel, Praw, u.cameraWorldPos, ndc, depth, u.invViewProjection,
                                     u.surfaceSnapULPs, N, u.surfaceSnapMinUpY, u.surfaceSnapClearance);
    float3 P = illumiSnapApply(Praw, u.cameraWorldPos, snapT);
    preOrigin[gid.y * u.width + gid.x] = snapT;   // every surface pixel: how far the path kernel's origin was snapped
    if (u.giRays == 0u || !(u.giStrength > 0.0) || u.pathBounces == 0u || u.debugSurfCacheCharts != 0) return;
    if ((u.pathFlags & kPathFlagDebugPrimaryLocal) != 0u) return;
    uint rcStrideLog = u.cacheBuildStrideLog;
    if (u.radCacheCell > 0.0 && rcStrideLog > 0u
        && ((illumiPixelSeed(gid >> 4u, 0x52434253u) + u.giProgressiveIndex) & ((1u << rcStrideLog) - 1u)) != 0u) return;
    // The kernel's `Pofs`, then the path's P0 = Pofs − N·t and its own Pofs = P0 + N·t — the same float ops.
    float tMin = max(u.rayTMin, 1e-3);
    float3 PofsK = P + N * max(u.rayTMin, 1e-3);
    float3 P0 = PofsK - N * max(u.rayTMin, 1e-3);
    const bool leaf2 = leafFarFaceTraced(float(gNormalRgh.read(gid).a), u.leafFarRatio);   // DH-2049

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(false);
    uint base = (gid.y * u.width + gid.x) * u.giRays;
    for (uint g = 0u; g < u.giRays; ++g) {
        uint sampleIndex = u.giProgressiveIndex * u.giRays + g;
        const float3 Ng = leaf2 && leafSampleIsFar(sampleIndex, gid) ? -N : N;
        if (leaf2) sampleIndex >>= 1u;
        float2 bq = pathSobol2D(u.pathNetLog, sampleIndex, gid, 0x50415448u);   // v = 0: dimSalt + 0
        ray r; r.origin = P0 + Ng * tMin; r.direction = illumiCosineHemisphereAxisSafe(Ng, bq);
        r.min_distance = tMin; r.max_distance = 1e4;
        auto h = isect.intersect(r, accel, u.transportRayMask);
        RTPreHit rec;
        if (h.type == intersection_type::triangle) {
            rec.t = h.distance; rec.inst = h.instance_id; rec.prim = h.primitive_id;
            rec.b0 = h.triangle_barycentric_coord.x; rec.b1 = h.triangle_barycentric_coord.y;
        } else {
            rec.t = -1.0; rec.inst = 0u; rec.prim = 0u; rec.b0 = 0.0; rec.b1 = 0.0;
        }
        preHits[base + g] = rec;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Daydream DH-1879 step 2 — THE WAVEFRONT PATH LANE.
//
// The export's GI paths walked as a wavefront (Laine, Karras, Aila, "Megakernels Considered Harmful", HPG
// 2013): per tile of paths,
//   init                  — one thread per pixel: the snapped origin (for the lighting kernel too), the lane's
//                           gates, the primary's room, a fresh `PathState` per GI ray;
//   then maxB + 2 rounds of
//     shade               — the heavy kernel: adds the shadow-tested NEE of the vertex it opened last round,
//                           closes that vertex on its continuation's hit (`pathVertexClose`), opens the next
//                           (`pathVertexOpen<Defer = true>`), and queues the rays; a path that ends writes its
//                           radiance (`pathFinish`) to `wfPathL`;
//     args                — one thread: the queue lengths → the two indirect dispatches;
//     trace / shadow      — lean kernels (no shading state across the intersect, so the GPU keeps far more
//                           threads in flight while the software BVH walk waits on memory): the continuations'
//                           closest hits, the NEE rays' any-hits. Only queued rays run — a dead path costs nothing.
// `illumi_rt_lighting_tlas` (the `kRTPathWavefront` variant) then reads each pixel's paths instead of walking.
// Still inline in `shade`: the window aperture's ray and the outdoor shading behind a portal (each traces).
// The state between rounds is `PathWF` (376 B per path, a tile at a time); see
// IlluminatoramaRenderer+RTPathWavefront.swift for the host side.
struct PathLobeP {
    packed_float3 N;  float roughness;
    packed_float3 wo; float alpha;
    packed_float3 F0; float NdotV;
    packed_float3 scale; float G1v;
};

static inline PathLobeP wfPackLobe(PathGlossyLobe b) {
    PathLobeP p;
    p.N = b.N; p.roughness = b.roughness;
    p.wo = b.wo; p.alpha = b.alpha;
    p.F0 = b.F0; p.NdotV = b.NdotV;
    p.scale = b.scale; p.G1v = b.G1v;
    return p;
}

static inline PathGlossyLobe wfUnpackLobe(PathLobeP p) {
    PathGlossyLobe b;
    b.N = float3(p.N); b.roughness = p.roughness;
    b.wo = float3(p.wo); b.alpha = p.alpha;
    b.F0 = float3(p.F0); b.NdotV = p.NdotV;
    b.scale = float3(p.scale); b.G1v = p.G1v;
    return b;
}

struct PathWF {
    packed_float3 L;       uint  flags;
    packed_float3 T;       uint  layerBits;
    packed_float3 Tnee;    float pdfSpec;
    packed_float3 P;       float wSum;
    packed_float3 N;       uint  seed;
    packed_float3 pick;    uint  leaf2;    // DH-2049 — a two-faced leaf pixel: this path walks point sampleIndex / 2 of its face
    packed_float3 dir;     uint  prim;     // DH-2076 — `pathPrimaryPack`
    packed_float3 stWdA;   float noteBase;  // DH-1884 — light the path already had when its first bounce left…
    packed_float3 pendSun; uint noteCell;   // …and that bounce's slot in the note, + 1 (0 = none).
                                            // the opened vertex's sun NEE, × throughput, if its ray is unblocked
    packed_float3 pendLoc; float pad4;    // …and its picked local light's
    uint          rcSlot[4];
    packed_float3 rcT[kRCMaxVerts];
    packed_float3 rcL[kRCMaxVerts];
    PathLobeP     stLobe, stLobeC;
};
static_assert(sizeof(PathWF) == 376, "PathWF layout: IlluminatoramaRenderer+RTPathWavefront.swift `pathWFStride`");

constant uint kWFAlive    = 1u;
constant uint kWFFresh    = 2u;    // init wrote it: the next round opens vertex 0
constant uint kWFTraced   = 4u;    // its continuation is queued: the next round closes the vertex on the hit
constant uint kWFSpecV    = 8u;
constant uint kWFStOn     = 16u;
constant uint kWFLobeCoat = 32u;
constant uint kWFHasSun   = 64u;
constant uint kWFHasLoc   = 128u;
constant uint kWFRcNShift = 8u;    // 2 bits
constant uint kWFSunAimed = 1024u, kWFSunCast = 2048u;
constant uint kWFVShift   = 16u;   // 6 bits

struct PathWFTile { uint pixelBase; uint pixels; uint paths; uint pad;
    uint liveIn, liveOut;    // DH-2183 — where in `live` this round's paths are listed (kWFEveryPath: all of them) and the next's go
    uint pad1, pad2; };
constant uint kWFEveryPath = 0xFFFFFFFFu;

static inline PathState wfUnpack(const device PathWF& w, uint flags) {
    PathState s;
    s.L = float3(w.L); s.T = float3(w.T); s.Tnee = float3(w.Tnee);
    s.P = float3(w.P); s.N = float3(w.N); s.pick = float3(w.pick);
    s.layerBits = w.layerBits;
    s.v = (flags >> kWFVShift) & 63u;
    s.specV = (flags & kWFSpecV) != 0u;
    s.sunAimed = (flags & kWFSunAimed) != 0u; s.sunCast = (flags & kWFSunCast) != 0u;
    s.lobeCoat = (flags & kWFLobeCoat) != 0u;
    s.bruteV = false; s.bruteWdA = float3(0.0);   // the brute-force instrument never takes this lane
    s.st.on = (flags & kWFStOn) != 0u;
    s.st.split = s.st.on && s.pick.x < 0.0;
    s.st.WdA = float3(w.stWdA);
    s.st.lobe = wfUnpackLobe(w.stLobe);
    s.st.lobeC = wfUnpackLobe(w.stLobeC);
    // A glossy vertex's sampled lobe IS one of its stack's (`pathVertexClose` builds both from the same values).
    s.lobe = s.lobeCoat ? s.st.lobeC : s.st.lobe;
    s.lobeC = s.st.lobe;
    s.Lenv = float3(0.0);
    s.rcN = (flags >> kWFRcNShift) & 3u;
    for (uint k = 0u; k < kRCMaxVerts; ++k) { s.rcSlot[k] = w.rcSlot[k]; s.rcT[k] = float3(w.rcT[k]); s.rcL[k] = float3(w.rcL[k]); }
    s.dir = float3(w.dir); s.pdfSpec = w.pdfSpec; s.wSum = w.wSum; s.prim = w.prim;
    return s;
}

static inline void wfPack(device PathWF& w, thread const PathState& s, uint flags, uint seed,
                          float3 pendSun, float3 pendLoc) {
    flags |= (s.specV ? kWFSpecV : 0u) | (s.sunAimed ? kWFSunAimed : 0u) | (s.sunCast ? kWFSunCast : 0u) | (s.st.on ? kWFStOn : 0u) | (s.lobeCoat ? kWFLobeCoat : 0u)
           | ((s.rcN & 3u) << kWFRcNShift) | ((s.v & 63u) << kWFVShift);
    w.L = s.L; w.flags = flags;
    w.T = s.T; w.layerBits = s.layerBits;
    w.Tnee = s.Tnee; w.pdfSpec = s.pdfSpec;
    w.P = s.P; w.wSum = s.wSum;
    w.N = s.N; w.seed = seed;
    w.pick = s.pick;
    w.dir = s.dir; w.prim = s.prim;
    w.stWdA = s.st.WdA;
    w.pendSun = pendSun; w.pendLoc = pendLoc;
    for (uint k = 0u; k < kRCMaxVerts; ++k) { w.rcSlot[k] = s.rcSlot[k]; w.rcT[k] = s.rcT[k]; w.rcL[k] = s.rcL[k]; }
    w.stLobe = wfPackLobe(s.st.lobe);
    w.stLobeC = wfPackLobe(s.st.lobeC);
}

/// A SIMD group's appends to one queue as ONE atomic: returns this thread's slot (meaningless where `n` is 0).
static inline uint wfAppend(device atomic_uint* counter, uint n) {
    uint total = simd_sum(n);
    uint prefix = simd_prefix_exclusive_sum(n);
    uint base = 0u;
    if (simd_is_first() && total > 0u) base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
    return simd_broadcast_first(base) + prefix;
}

kernel void illumi_path_wf_init(
    texture2d<float, access::read>  gDepth     [[texture(0)]],
    texture2d<half,  access::read>  gNormalRgh [[texture(1)]],
    texture2d<half,  access::read>  gAlbedoMet [[texture(2)]],
    texture2d<half,  access::read>  gEmission  [[texture(3)]],
    texture2d<uint,  access::read>  gMaterialLayer [[texture(14)]],   // DH-2110
    const device float4*            layerInstances [[buffer(26)]],
    instance_acceleration_structure accel      [[buffer(0)]],
    const device RTInstanceData*    insts      [[buffer(1)]],
    constant RTInstUniforms&        u          [[buffer(3)]],
    device PathWF*                  state      [[buffer(4)]],
    constant PathWFTile&            tile       [[buffer(12)]],
    device float*                   preOrigin  [[buffer(30)]],
    uint i [[thread_position_in_grid]])
{
    if (u.abortRequested != 0u) return;
    if (i >= tile.pixels) return;
    uint base = i * u.giRays;
    for (uint g = 0u; g < u.giRays; ++g) state[base + g].flags = 0u;
    uint pixel = tile.pixelBase + i;
    uint2 gid = uint2(pixel % u.width, pixel / u.width);
    if (gid.y >= u.height) return;
    float depth = gDepth.read(gid).r;
    if (depth >= 0.99999) return;

    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    half4 nrH0 = gNormalRgh.read(gid);
    float3 N = octDecode(float2(nrH0.rg));
    float3 Praw = worldPosFromDepth(ndc, depth, u.invViewProjection);
    if (u.leafFacesViewer != 0u) N = leafNormalToViewer(N, float(nrH0.a), u.cameraWorldPos - Praw);   // DH-2050
    float snapT = illumiSnapDistance(accel, Praw, u.cameraWorldPos, ndc, depth, u.invViewProjection,
                                     u.surfaceSnapULPs, N, u.surfaceSnapMinUpY, u.surfaceSnapClearance);
    float3 P = illumiSnapApply(Praw, u.cameraWorldPos, snapT);
    preOrigin[pixel] = snapT;   // every surface pixel: how far the lighting kernel's origin was snapped
    // The lighting kernel's gates for walking this pixel's paths (it reads `wfPathL` under the same ones).
    if (u.giRays == 0u || !(u.giStrength > 0.0) || u.pathBounces == 0u || u.debugSurfCacheCharts != 0) return;
    uint rcStrideLog = u.cacheBuildStrideLog;
    if (u.radCacheCell > 0.0 && rcStrideLog > 0u
        && ((illumiPixelSeed(gid >> 4u, 0x52434253u) + u.giProgressiveIndex) & ((1u << rcStrideLog) - 1u)) != 0u) return;

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(false);
    // DH-1011 — the primary surface's ROOM (light-layer bits): the lighting kernel's bracketing probe.
    uint primaryLayer = 0xFFFFFFFFu;
    if ((u.pathFlags & kPathFlagLightSampling) != 0u) {
        float3 toP = P - u.cameraWorldPos;
        float dist = length(toP);
        float3 vdir = toP / max(dist, 1e-6);
        float bracket = min(0.05, 0.5 * dist);
        ray pr; pr.origin = P - vdir * bracket; pr.direction = vdir;
        pr.min_distance = 0.0; pr.max_distance = 2.0 * bracket + 1e-3;
        auto pres = isect.intersect(pr, accel, 0x01u);
        if (pres.type == intersection_type::triangle) primaryLayer = secondaryLayerBits(pres.instance_id, insts);
    }
    // The lighting kernel's `Pofs`, then the path's P0 = Pofs − N·t — the same float ops.
    float3 PofsK = P + N * max(u.rayTMin, 1e-3);
    float3 P0 = PofsK - N * max(u.rayTMin, 1e-3);
    // DH-2110 — the same pixels as the lighting kernel's `sheet2`.
    MaterialLayers ml = u.thinFarTraced != 0u ? illumiMaterialLayersAt(layerInstances, illumiMaterialLayerSlot(gMaterialLayer.read(gid).r), 0xFFFFFFFFu)
                                              : illumiMaterialLayersNone();
    const bool sheet2 = thinSheetFarTraced(float(nrH0.a), ml.trans, ml.transWeight, ml.transColorSet,
                                           float3(gEmission.read(gid).rgb), u.thinFarTraced != 0u);
    const bool leaf2 = sheet2 || leafFarFaceTraced(float(nrH0.a), u.leafFarRatio);   // DH-2049
    uint seed0 = pcgHash((gid.x + gid.y * u.width + u.frameSeed * 9781u) ^ 0x50415448u);
    half4 am = u.pathPrimaryLobe != 0u ? gAlbedoMet.read(gid) : half4(0.0h);
    uint prim = leaf2 ? 0u : pathPrimaryPack(u, float3(am.rgb), illumiUnpackDiffuseRoughness(am.a),
                                              am.a < 0.0h ? float(gEmission.read(gid).a) : 0.0);
    for (uint g = 0u; g < u.giRays; ++g) {
        PathState s;
        const bool farS = leaf2 && leafSampleIsFar(u.giProgressiveIndex * u.giRays + g, gid);
        pathInit(s, farS && sheet2 ? P0 - N * kThinSheetThroughMetres : P0, farS ? -N : N, primaryLayer, prim);
        state[base + g].leaf2 = leaf2 ? 1u : 0u;
        wfPack(state[base + g], s, kWFAlive | kWFFresh, pcgHash(seed0 + g), float3(0.0), float3(0.0));
    }
}

kernel void illumi_path_wf_shade(
    texture2d<float, access::sample>       skyEquirect [[texture(4)]],
    texturecube<float, access::sample>     irrCube     [[texture(6)]],
    texture2d_array<float, access::sample> albedoAtlas [[texture(7)]],
    texture2d<half, access::sample>        dfgLUT      [[texture(11)]],
    instance_acceleration_structure        accel       [[buffer(0)]],
    const device RTInstanceData*           insts       [[buffer(1)]],
    const device float4*                   objNormal   [[buffer(2)]],
    constant RTInstUniforms&               u           [[buffer(3)]],
    device PathWF*                         state       [[buffer(4)]],
    device float4*                         shadowRays  [[buffer(5)]],   // 2 slots × (origin, tmin; dir, tmax) per path
    const device uint*                     vis         [[buffer(6)]],   // 2 per path: 1 ⇒ unblocked
    const device RTPreHit*                 contHit     [[buffer(7)]],
    device uint*                           contQueue   [[buffer(8)]],
    device uint*                           shadowQueue [[buffer(9)]],   // path·2 + slot
    device atomic_uint*                    counters    [[buffer(10)]],  // [0] continuations, [1] shadow rays, [2] paths still going
    device packed_float3*                  wfPathL     [[buffer(11)]],
    constant PathWFTile&                   tile        [[buffer(12)]],
    const device uint*                     wfArgs      [[buffer(13)]],
    device uint*                           live        [[buffer(19)]],   // DH-2183 — two lists of paths still going
    const device float2*                   objUV       [[buffer(15)]],
    const device uint*                     reflPaths   [[buffer(24), function_constant(kRTReflPaths)]],   // DH-2183
    const device float2*                   albedoUVScale [[buffer(16)]],
    const device RTPointLight*             pointLights [[buffer(17)]],
    const device RTSpotLight*              spotLights  [[buffer(18)]],
    const device RTAreaLight*              areaLights  [[buffer(20)]],
    device atomic_uint*                    rcKeys      [[buffer(21)]],
    device atomic_float*                   rcData      [[buffer(22)]],
    const device float*                    spotProfiles [[buffer(23)]],
    const device float*                    cloudShadow [[buffer(25)]],
    const device float4*                   layerInstances [[buffer(26)]],
    constant PathGuideParams&              guideP      [[buffer(27)]],   // DH-1884
    device atomic_float*                   guideRaw    [[buffer(28)]],
    const device float*                    guideTable  [[buffer(29)]],
    uint slot [[thread_position_in_grid]])
{
    if (u.abortRequested != 0u) return;
    if (slot >= (tile.liveIn == kWFEveryPath ? tile.paths : wfArgs[8])) return;
    const uint tid = tile.liveIn == kWFEveryPath ? slot : live[tile.liveIn + slot];
    uint flags = state[tid].flags;
    if ((flags & kWFAlive) == 0u) return;
    uint pathId = tile.pixelBase * u.giRays + tid;
    uint pixel = pathId / u.giRays, g = pathId - pixel * u.giRays;
    uint2 gid = uint2(pixel % u.width, pixel / u.width);
    uint sampleIndex = u.giProgressiveIndex * u.giRays + g;
    if (state[tid].leaf2 != 0u) sampleIndex >>= 1u;
    if (kRTReflPaths) {   // DH-2183 — the path is a written-down one: its own place in the list, its own random numbers
        pathId = tile.pixelBase + tid;
        const device ReflPathReq& r = ((const device ReflPathReq*)(reflPaths + 16u + tile.pad * 4u))[pathId];
        gid = uint2(r.gid & 0xFFFFu, r.gid >> 16u);
        sampleIndex = r.sampleIndex;
    }

    SecondaryScene sec;
    sec.insts = insts;        sec.objNormal = objNormal;
    sec.objUV = objUV;        sec.uvScale = albedoUVScale;
    sec.pointLights = pointLights; sec.spotLights = spotLights;
    sec.areaLights = areaLights;
    sec.spotProfiles = spotProfiles;
    sec.cloudShadow = cloudShadow;
    sec.layerInsts = layerInstances;
    sec.layerCount = (u.pathFlags & kPathFlagLayeredSpecular) != 0u ? u.layerInstanceCount : 0u;
    SecondaryShadeParams pFull = fullRadianceParams(u);
    if ((u.pathFlags & kRTAblateHitSunRay) != 0u) pFull.shadowRays = 0u;   // the lighting kernel's instrument, kept
    PathCtx c = pathCtx(u, pFull);

    PathState s = wfUnpack(state[tid], flags);
    uint seed = state[tid].seed;
    // The NEE of the vertex opened last round, now that its rays are in.
    if ((flags & kWFHasSun) != 0u && vis[tid * 2u + 0u] != 0u) s.L += float3(state[tid].pendSun);
    if ((flags & kWFHasLoc) != 0u && vis[tid * 2u + 1u] != 0u) s.L += float3(state[tid].pendLoc);

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(false);

    bool open = false;
    if ((flags & kWFFresh) != 0u) {
        open = true;
    } else if ((flags & kWFTraced) != 0u) {
        open = pathVertexClose(s, pathResOf(contHit[tid]), isect, accel, c, sampleIndex, gid, u, sec,
                               skyEquirect, irrCube, albedoAtlas, seed, rcKeys, rcData, dfgLUT);
    }   // else: the vertex opened last round ended the path; its shadow-tested NEE is in now.
    PathShadowReq sunReq, locReq;
    sunReq.on = false; locReq.on = false;
    float3 sunC = float3(0.0), locC = float3(0.0);
    bool cont = false;
    const bool first = (flags & kWFFresh) != 0u;
    const bool guided = guideP.mode != 0u && state[tid].leaf2 == 0u;
    const uint guideSet = first && guided ? pathGuideSet(gid, s.N, guideP.tilesX) : 0u;
    if (open) cont = pathVertexOpen<true>(s, isect, accel, c, sampleIndex, gid, u, sec, skyEquirect, irrCube,
                                          albedoAtlas, seed, sunReq, sunC, locReq, locC, dfgLUT,
                                          first && guided && guideP.mode == 2u ? guideTable + guideSet * kGuideSet : nullptr);
    if (first) {   // DH-1884 — a fill frame remembers which cell its first bounce went through
        state[tid].noteBase = pathLuma(s.L);
        state[tid].noteCell = cont && guided && guideP.mode == 1u
            ? guideSet * kGuideRaw + pathGuideCell(pathGuidePoint(s.N, s.dir)) + 1u : 0u;
    }
    bool wantSun = sunReq.on && any(sunC > 0.0);
    bool wantLoc = locReq.on && any(locC > 0.0);
    bool alive = cont || wantSun || wantLoc;
    if (!alive) {
        float3 none;
        uint note = state[tid].noteCell;
        if (note != 0u) {
            float l = max(pathLuma(s.L) - state[tid].noteBase, 0.0);
            if (isfinite(l)) atomic_fetch_add_explicit(&guideRaw[note - 1u], l * l, memory_order_relaxed);
        }
        wfPathL[pathId] = pathFinish(s, rcData, c, u, none);
        state[tid].flags = 0u;
    }
    uint qc = wfAppend(&counters[0], cont ? 1u : 0u);
    uint qs = wfAppend(&counters[1], (wantSun ? 1u : 0u) + (wantLoc ? 1u : 0u));
    uint ql = wfAppend(&counters[2], alive ? 1u : 0u);
    if (!alive) return;
    live[tile.liveOut + ql] = tid;
    if (cont) contQueue[qc] = tid;
    if (wantSun) {
        shadowRays[tid * 4u + 0u] = float4(sunReq.o, sunReq.tmin);
        shadowRays[tid * 4u + 1u] = float4(sunReq.d, sunReq.tmax);
        shadowQueue[qs] = tid * 2u + 0u;
    }
    if (wantLoc) {
        shadowRays[tid * 4u + 2u] = float4(locReq.o, locReq.tmin);
        shadowRays[tid * 4u + 3u] = float4(locReq.d, locReq.tmax);
        shadowQueue[qs + (wantSun ? 1u : 0u)] = tid * 2u + 1u;
    }
    wfPack(state[tid], s, kWFAlive | (cont ? kWFTraced : 0u) | (wantSun ? kWFHasSun : 0u) | (wantLoc ? kWFHasLoc : 0u),
           seed, sunC, locC);
}

/// The queue lengths → the next two indirect dispatches (`wfArgs` [0..2] continuations, [3..5] shadow rays, in
/// threadgroups of `tg`; [6], [7] the counts), and the counters reset for the next round.
kernel void illumi_path_wf_args(
    device atomic_uint* counters [[buffer(10)]],
    device uint*        wfArgs   [[buffer(13)]],
    constant uint&      tg       [[buffer(14)]],
    uint i [[thread_position_in_grid]])
{
    if (i != 0u) return;
    uint nc = atomic_load_explicit(&counters[0], memory_order_relaxed);
    uint ns = atomic_load_explicit(&counters[1], memory_order_relaxed);
    wfArgs[0] = (nc + tg - 1u) / tg; wfArgs[1] = 1u; wfArgs[2] = 1u;
    wfArgs[3] = (ns + tg - 1u) / tg; wfArgs[4] = 1u; wfArgs[5] = 1u;
    wfArgs[6] = nc; wfArgs[7] = ns;
    const uint nl = atomic_load_explicit(&counters[2], memory_order_relaxed);   // DH-2183 — the next round's shading
    wfArgs[8] = nl; wfArgs[9] = (nl + tg - 1u) / tg; wfArgs[10] = 1u; wfArgs[11] = 1u;
    atomic_store_explicit(&counters[2], 0u, memory_order_relaxed);
    atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
}

/// The queued continuations' closest hits — exactly the ray `illumiPathTraceIncoming` traces inline.
kernel void illumi_path_wf_trace(
    instance_acceleration_structure accel     [[buffer(0)]],
    constant RTInstUniforms&        u         [[buffer(3)]],
    const device PathWF*            state     [[buffer(4)]],
    device RTPreHit*                contHit   [[buffer(7)]],
    const device uint*              contQueue [[buffer(8)]],
    const device uint*              wfArgs    [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= wfArgs[6]) return;
    uint t = contQueue[i];
    float tMin = max(u.rayTMin, 1e-3);
    ray r; r.origin = float3(state[t].P) + float3(state[t].N) * tMin; r.direction = float3(state[t].dir);
    r.min_distance = tMin; r.max_distance = 1e4;
    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(false);
    auto h = isect.intersect(r, accel, u.transportRayMask);
    RTPreHit rec;
    if (h.type == intersection_type::triangle) {
        rec.t = h.distance; rec.inst = h.instance_id; rec.prim = h.primitive_id;
        rec.b0 = h.triangle_barycentric_coord.x; rec.b1 = h.triangle_barycentric_coord.y;
    } else {
        rec.t = -1.0; rec.inst = 0u; rec.prim = 0u; rec.b0 = 0.0; rec.b1 = 0.0;
    }
    contHit[t] = rec;
}

/// The queued NEE rays' visibility (any hit). Both kinds test the transport mask (`occluderMask` is it).
kernel void illumi_path_wf_shadow(
    instance_acceleration_structure accel       [[buffer(0)]],
    constant RTInstUniforms&        u           [[buffer(3)]],
    const device float4*            shadowRays  [[buffer(5)]],
    device uint*                    vis         [[buffer(6)]],
    const device uint*              shadowQueue [[buffer(9)]],
    const device uint*              wfArgs      [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= wfArgs[7]) return;
    uint e = shadowQueue[i];
    float4 a = shadowRays[e * 2u + 0u], b = shadowRays[e * 2u + 1u];
    ray r; r.origin = a.xyz; r.direction = b.xyz; r.min_distance = a.w; r.max_distance = b.w;
    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(true);
    vis[e] = isect.intersect(r, accel, u.transportRayMask).type == intersection_type::none ? 1u : 0u;
}

// ── Daydream DH-2183 — the reflections' written-down paths, walked by the same rounds ────────────
// args (how many, as threadgroups per chunk of `tile.paths`) → per chunk: init → the rounds above → resolve (per pixel).
kernel void illumi_refl_wf_args(
    device uint*     reflPaths [[buffer(0)]],
    device uint*     args      [[buffer(1)]],   // per chunk: threadgroups (3), paths
    constant uint4&  p         [[buffer(2)]],   // paths a chunk, chunks, capacity, threads a group
    uint i [[thread_position_in_grid]])
{
    if (i != 0u) return;
    const uint n = min(atomic_load_explicit((device atomic_uint*)reflPaths, memory_order_relaxed), p.z);
    for (uint c = 0u; c < p.y; ++c) {
        const uint m = n > c * p.x ? min(n - c * p.x, p.x) : 0u;
        args[c * 4u + 0u] = (m + p.w - 1u) / p.w; args[c * 4u + 1u] = 1u; args[c * 4u + 2u] = 1u;
        args[c * 4u + 3u] = m;
    }
    atomic_store_explicit((device atomic_uint*)reflPaths, 0u, memory_order_relaxed);
}

kernel void illumi_refl_wf_init(
    constant RTInstUniforms& u         [[buffer(3)]],
    device PathWF*           state     [[buffer(4)]],
    constant PathWFTile&     tile      [[buffer(12)]],   // pixelBase: the chunk's first path · pad: the heads' pixels
    const device uint*       args      [[buffer(13)]],   // this chunk's
    const device uint*       reflPaths [[buffer(24)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= tile.paths) return;
    state[i].flags = 0u;
    if (i >= args[3] || u.abortRequested != 0u) return;
    const device ReflPathReq& r = ((const device ReflPathReq*)(reflPaths + 16u + tile.pad * 4u))[tile.pixelBase + i];
    PathState s;
    pathInit(s, float3(r.P), octDecode(unpack_unorm2x16_to_float(r.n)), r.layerBits, 0u);
    state[i].leaf2 = 0u; state[i].noteCell = 0u; state[i].noteBase = 0.0;
    wfPack(state[i], s, kWFAlive | kWFFresh, pcgHash(r.gid * 0x9E3779B9u ^ pcgHash(r.sampleIndex ^ u.frameSeed * 9781u)), float3(0.0), float3(0.0));
}

kernel void illumi_refl_wf_resolve(
    texture2d<half, access::read_write> rtSpecular [[texture(0)]],
    texture2d<half, access::read_write> outHDR     [[texture(1)]],
    device uint*                reflPaths [[buffer(0)]],
    const device packed_float3* pathL     [[buffer(1)]],
    constant uint4&             piece     [[buffer(2)]],   // first row, pixels, capacity, width
    uint2 pos [[thread_position_in_grid]])
{
    const uint2 gid = uint2(pos.x, pos.y + piece.x);
    if (gid.x >= rtSpecular.get_width() || gid.y >= rtSpecular.get_height()) return;
    const ReflPathHead head = reflPathHeads(reflPaths)[pos.y * piece.w + pos.x];
    if (head.head == kReflPathNone) return;
    const device ReflPathReq* reqs = reflPathReqs(reflPaths, piece.y);
    float3 sum = float3(0.0), mirror = float3(0.0);
    uint n = 0u;
    for (uint i = head.head; i < piece.z && n < kReflPathsPerPixel; i = reqs[i].next, ++n) {
        const float3 L = float3(pathL[i]) * float3(half3(reqs[i].w));
        if (!all(isfinite(L))) continue;
        if (reqs[i].mirror != 0u) mirror += L; else sum += L;
    }
    half4 s = rtSpecular.read(gid);
    sum *= float3(head.k);
    if (s.a < 0.0h) {   // a mirror picture: its bounced light is filtered apart, the rest goes straight into the frame
        rtSpecular.write(half4(s.rgb + half3(mirror), s.a), gid);
        if (any(sum > 0.0)) { const half4 o = outHDR.read(gid); outHDR.write(half4(o.rgb + half3(sum), o.a), gid); }
    } else {
        rtSpecular.write(half4(s.rgb + half3(sum), s.a), gid);
    }
}

// ── RAY-TRACED AMBIENT OCCLUSION (RTAO) — photo/export lane (DH-0528) ─────────
//
// Tier 2 of DH-0440's AO research, greenlit by Danny. The screen-space GTAO march
// (`illumi_ssao`) draws a foamy crust at wall/ceiling junctions because it estimates
// occlusion from the DEPTH buffer, which only knows the front-most surface — at a
// concave junction there is no geometry behind the front face to sample, so the
// horizon integral fills a noisy, half-res, per-pixel-rotated point cloud. RTAO
// answers the same question against the REAL geometry: short cosine-weighted
// hemisphere rays cast at the TLAS the RT sun-shadow / reflection passes already
// build. The occlusion radius is a TRUE world-space distance (the ray
// `max_distance`), which is what dissolves the DH-0441 fork — one physically
// meaningful metre grounds a sofa foot AND stays tight at a drywall junction,
// where the single screen-space band width could only do one.
//
// It is a DROP-IN raw-AO producer: it writes the same half-res AO texture
// `illumi_ssao` does, in the same `1.0 = unoccluded` contract, so the existing
// bilateral + temporal denoiser and the lighting kernel's AO read consume it
// unchanged. Cosine-importance sampling makes the estimator simply the fraction of
// occluded rays (the cosine weight is folded into the sample distribution), matching
// GTAO's final `ao = 1 - occlusion·intensity`. Per-frame jitter (`frameSeed`) is the
// same contract GTAO and the RT sun-shadow pass honour, so the photo lane's 32-frame
// temporal accumulator integrates the Monte-Carlo noise out.
//
// PHOTO/EXPORT LANE ONLY. The per-frame ray budget is Monte-Carlo and only the
// still's accumulator converges it; an interactive frame would show ray banding.
// The renderer gates the dispatch on `rtaoActive` (photo lane + a live TLAS); a
// frame with no TLAS yet falls back to GTAO.
struct RTAOUniforms {
    float4x4 invViewProjection;   // depth → world position
    float     radius;             // occlusion reach, WORLD metres (ray max_distance)
    float     intensity;          // 0..1 AO strength (matches ssaoIntensity semantics)
    uint      rayCount;           // cosine-hemisphere rays per pixel per frame
    uint      frameSeed;          // per-frame jitter walk (0 = frozen)
    float     rayTMin;            // self-intersection guard, world metres
    uint      transportRayMask;   // 0x01 opaque | 0x04 invisible occluder (glass excluded)
    uint      fullWidth;          // full-res G-buffer dims (AO is half-res)
    uint      fullHeight;
};

kernel void illumi_rtao_tlas(
    depth2d<float, access::read>      gDepth   [[texture(0)]],   // full-res
    texture2d<half,  access::read>    gNormal  [[texture(1)]],   // full-res oct-normal.xy
    texture2d<half,  access::write>   outAO    [[texture(2)]],   // half-res AO out
    instance_acceleration_structure   accel    [[buffer(0)]],
    constant RTAOUniforms&            u        [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint outW = outAO.get_width();
    uint outH = outAO.get_height();
    if (gid.x >= outW || gid.y >= outH) return;

    // Disabled ⇒ neutral 1.0, so the lighting kernel reads unconditionally.
    if (u.intensity <= 0.0) { outAO.write(half4(1.0h), gid); return; }

    // Half-res gid → full-res G-buffer texel (2×2 top-left; matches illumi_ssao).
    uint fullW = u.fullWidth, fullH = u.fullHeight;
    uint2 fullGid = min(gid * 2, uint2(fullW - 1, fullH - 1));

    float depth = gDepth.read(fullGid);
    if (depth >= 0.99999) { outAO.write(half4(1.0h), gid); return; }   // sky — no surface

    float2 ndc = (float2(fullGid) + 0.5) / float2(fullW, fullH) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 P = worldPosFromDepth(ndc, depth, u.invViewProjection);
    float3 N = octDecode(float2(gNormal.read(fullGid).rg));
    float3 Pofs = P + N * max(u.rayTMin, 1e-3);

    // Triangle-only traversal against the instance AS. NO curve assume block — foliage
    // (curve geometry) is not a near-field contact occluder, and omitting it keeps this
    // kernel free of the kRTCurvesEnabled function constant (one un-specialized pipeline).
    intersector<triangle_data, instancing, curve_data> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);   // occlusion-only

    // STRATIFIED, not white: the i-th ray takes the i-th point of the R2 low-discrepancy
    // sequence, rotated per pixel (Cranley–Patterson) by a hash and walked per frame by the
    // seed. White noise at 8–12 rays left a crust the bilateral could not clean (the DH-0528
    // gate measured 1.15 in-band against GTAO's 0.47); a stratified estimator's error falls as
    // ~1/N rather than 1/√N, and the per-pixel rotation keeps neighbouring texels decorrelated
    // so the spatial filter still averages independent estimates.
    uint seed = pcgHash(gid.x + gid.y * outW + u.frameSeed * 9781u);
    float2 cp = float2(rnd(seed), rnd(seed));                 // per-pixel/per-frame rotation
    uint rays = max(1u, u.rayCount);
    float radius = max(1e-3, u.radius);
    uint hits = 0u;
    const float g = 1.32471795724474602596;                    // plastic constant (R2)
    const float a1 = 1.0 / g, a2 = 1.0 / (g * g);
    for (uint i = 0; i < rays; ++i) {
        float2 q = fract(cp + float2(a1, a2) * float(i + 1));
        ray r;
        r.origin = Pofs;
        r.direction = cosineSample(N, q.x, q.y);
        r.min_distance = max(u.rayTMin, 1e-3);
        r.max_distance = radius;   // world-space reach — beyond this is not an occluder
        if (isect.intersect(r, accel, u.transportRayMask).type != intersection_type::none) hits++;
    }
    // Cosine weighting is in the sampling, so the occlusion estimate is just the hit
    // fraction; visibility = 1 − occlusion. Same final form as illumi_ssao's `ao`.
    float occlusion = float(hits) / float(rays);
    float ao = 1.0 - occlusion * u.intensity;
    outAO.write(half4(half(clamp(ao, 0.0, 1.0))), gid);
}

// ── VOLUMETRIC LIGHT IN THE ROOM'S AIR (Daydream DH-0990, photo lane) ─────────────────────────
//
// Single scattering in a faint homogeneous haze, marched along each view ray against the REAL
// geometry — the traced sibling of `illumi_volumetric`, whose sun test is one hard-coded window
// box. At each sample of the march:
//   • the SUN: one shadow ray toward it (transport mask, so glass passes and the house's walls,
//     roof and invisible ceilings stop it) — the shafts are whatever the window openings cut, by
//     construction; Henyey–Greenstein phase about the sun;
//   • the SKY through ONE window aperture, chosen ∝ its level × solid angle from the sample, a
//     point on it, one ray through it (blocked short of it ⇒ 0; past it, the sky along that exact
//     direction × the pane; an outdoor hit beyond is left dark — a faint term on a faint term);
//   • the medium exists only in ROOFED air: a short ray straight up must meet the house (drawn or
//     lighting-only ceiling) within `roofReach`. Outdoors the far-field haze is aerial
//     perspective's job (#10c); without this an exterior view would fog over.
// Every random number is a progressive Owen-scrambled Sobol pair per march step, so a still's
// frames stratify the march. The background is attenuated by the roofed path's transmittance.
//
// SUNLIT DUST (DH-0999). The air above is molecular-faint: at a density that never greys a
// sunless room, a sunbeam crossing it barely reads. What makes a beam visible in a real room is
// DUST — large particles, strongly forward-scattering — and dust is only seen where direct sun
// lights it. So a second, sun-only scatterer rides on top, and its amount is tied to how much
// direct sun actually enters the view's air:
//   • `illumi_volumetric_rt_admittance` marches a coarse fixed grid of the SAME view rays first
//     (same roof test, same sun shadow ray) and counts roofed samples and the sunlit ones among
//     them; A = sunlit / roofed is the measured direct-sun admittance of the room's air in view.
//   • σ_dust = dustDensity · saturate(A / dustAdmittanceRef): full dust once A reaches the
//     reference fraction, proportionally less below it, and EXACTLY none when no sun gets in
//     (night, overcast-dark sun, a north room, the sun on the other façade) — no grey fog.
//   • the dust in-scatters the SUN ONLY (HG g = dustAnisotropy). Dust lit by the sky alone is a
//     low-contrast veil the faint air term already stands for; carrying it at dust density
//     would be exactly the grey fog the gate exists to prevent (a deliberate departure).
//   • it does NOT dim the view. Dust is a conservative scatterer (albedo ≈ 1), and in the room's
//     near-uniform DIFFUSE field radiance is invariant along a ray (the equilibrium result:
//     what the dust scatters out of the view ray it scatters back in from the same field), so
//     its extinction and its diffuse in-scatter cancel and are both left out. The one part of
//     the field that is NOT uniform is the collimated sunbeam — that is the shaft, and it is
//     the dust's only net term. (Measured before this: carrying the dust's extinction alone
//     darkened the sunny Primary Bedroom by −0.13 stops, −4.9 codes outside the beam.)
struct VolRTUniforms {
    float4x4 invViewProjection;
    float3 cameraWorldPos; float density;          // σ, per metre (scattering = extinction)
    float3 sunDir;         float anisotropy;       // sunDir toward the sun; HG g
    float3 sunColor;       float skyIntensity;     // irradiance units of the deferred sun; dome scale
    uint width; uint height; uint steps; uint progressiveIndex;
    float maxDist; float roofReach; uint areaLightCount; uint transportMask;
    float sunScatter; float skyScatter; float scotopicDesaturation; float rayTMin;
    float dustDensity; float dustAnisotropy; float dustAdmittanceRef; uint admittanceGrid;
    uint pixelStride;      // 1 ⇒ every pixel every frame; K ⇒ a random 1/K of them, weighted K
    uint openAir;          // 1 ⇒ every sample is in the medium (exterior god rays); sun term only
};

/// The view ray through pixel `gid` and its march end (depth-terminated, capped at maxDist).
static inline float volRTViewRay(texture2d<float, access::read> gDepth, constant VolRTUniforms& u,
                                 uint2 gid, thread float3& rd) {
    float2 ndc = (float2(gid) + 0.5) / float2(u.width, u.height) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float4 fw = u.invViewProjection * float4(ndc, 1.0, 1.0);
    rd = normalize(fw.xyz / fw.w - u.cameraWorldPos);
    float depth = gDepth.read(gid).r;
    float tEnd = u.maxDist;
    if (depth < 0.99999) {
        float4 w = u.invViewProjection * float4(ndc, depth, 1.0);
        tEnd = min(u.maxDist, length(w.xyz / w.w - u.cameraWorldPos));
    }
    return tEnd;
}

static inline bool volRTSunOn(constant VolRTUniforms& u) {
    return u.sunScatter > 0.0 && any(u.sunColor > 0.0) && normalize(u.sunDir).y > -0.05;
}

/// DH-0999 — the direct-sun ADMITTANCE of the air in view (see the block comment above): a
/// fixed `admittanceGrid` × `admittanceGrid·h/w` lattice of the view's own rays, each marched at
/// the main pass's step count with mid-step samples (deterministic: the same View measures the
/// same A every frame), counting roofed samples → counts[0] and the sun-seeing ones → counts[1].
kernel void illumi_volumetric_rt_admittance(
    texture2d<float, access::read>        gDepth      [[texture(0)]],
    instance_acceleration_structure       accel       [[buffer(0)]],
    constant VolRTUniforms&               u           [[buffer(1)]],
    device atomic_uint*                   counts      [[buffer(2)]],
    const device float*                   cloudShadow [[buffer(3)]],   // DH-1492 — cloud sun transmittance (dummy when off)
    uint2 gid [[thread_position_in_grid]])
{
    uint gx = max(u.admittanceGrid, 1u);
    uint gy = max(1u, uint(float(gx) * float(u.height) / float(max(u.width, 1u))));
    if (gid.x >= gx || gid.y >= gy) return;
    uint2 px = min(uint2((float2(gid) + 0.5) / float2(gx, gy) * float2(u.width, u.height)),
                   uint2(u.width - 1u, u.height - 1u));
    float3 rd;
    float tEnd = volRTViewRay(gDepth, u, px, rd);
    if (tEnd <= 0.01) return;
    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    isect.accept_any_intersection(true);
    float3 toSun = normalize(u.sunDir);
    bool sunOn = volRTSunOn(u);
    uint N = clamp(u.steps, 1u, 64u);
    float dt = tEnd / float(N);
    // Counted in 1/64ths of a sample, so a sample under a cloud admits only the sun the deck lets
    // through (DH-1492); with the deck off every sunlit sample counts 64 and the ratio is unchanged.
    uint roofed = 0u, sunlit = 0u;
    for (uint i = 0u; i < N; ++i) {
        float3 X = u.cameraWorldPos + rd * ((float(i) + 0.5) * dt);
        ray up; up.origin = X; up.direction = float3(0.0, 1.0, 0.0);
        up.min_distance = 0.0; up.max_distance = u.roofReach;
        if (u.openAir == 0u && isect.intersect(up, accel, u.transportMask).type == intersection_type::none) continue;
        roofed += 64u;
        if (!sunOn) continue;
        ray sr; sr.origin = X; sr.direction = toSun; sr.min_distance = max(u.rayTMin, 1e-3); sr.max_distance = 1e4;
        if (isect.intersect(sr, accel, u.transportMask).type == intersection_type::none)
            sunlit += uint(round(64.0 * illumiCloudSunTransmittance(cloudShadow, X, toSun)));
    }
    if (roofed > 0u) atomic_fetch_add_explicit(&counts[0], roofed, memory_order_relaxed);
    if (sunlit > 0u) atomic_fetch_add_explicit(&counts[1], sunlit, memory_order_relaxed);
}

static inline float volRTPhaseHG(float cosT, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * M_PI_F * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));
}

/// Aperture weight seen from a point in the AIR (no surface normal): level × the rectangle's
/// projected solid angle, softened at the near field. Zero behind a one-sided aperture.
static inline float volRTApertureWeight(RTAreaLight al, float3 X) {
    if (al.isAperture <= 0.5) return 0.0;
    float3 nL = cross(al.ex, al.ey);
    float area4 = 4.0 * length(nL);
    if (area4 < 1e-8) return 0.0;
    nL = normalize(nL);
    float3 toX = X - al.center;
    if (al.twoSided <= 0.5 && dot(nL, toX) <= 0.0) return 0.0;
    float d2 = dot(toX, toX);
    float cosL = abs(dot(nL, toX)) * rsqrt(max(d2, 1e-8));
    return max(pathLuma(al.color), 1e-4) * area4 * cosL / (d2 + area4);
}

kernel void illumi_volumetric_rt(
    texture2d<float, access::read>        gDepth      [[texture(0)]],
    texture2d<half,  access::read_write>  outHDR      [[texture(1)]],
    texture2d<float, access::sample>      skyEquirect [[texture(2)]],
    instance_acceleration_structure       accel       [[buffer(0)]],
    constant VolRTUniforms&               u           [[buffer(1)]],
    const device RTAreaLight*             areaLights  [[buffer(2)]],
    const device uint*                    admittance  [[buffer(3)]],   // counts from the pre-pass
    const device float*                   cloudShadow [[buffer(4)]],   // DH-1492 — cloud sun transmittance (dummy when off)
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= u.width || gid.y >= u.height || u.density <= 0.0) return;
    // A still accumulates its frames, so the haze can be traced on 1/K of the pixels each frame at K×
    // weight: the same expectation, a K-th of the rays (Daydream DH-1344). Chosen per 32-pixel ROW
    // SEGMENT — one SIMD group under `dispatch` (threadgroup width = execution width) — because a random
    // pixel in four left nearly every SIMD group with live threads, and it ran the whole march anyway
    // (measured −14 % for K = 4). Each segment takes every K-th frame from its own phase, so every one
    // gets exactly 1/K of the frames (no random count to print a pattern of segments).
    uint K = max(u.pixelStride, 1u);
    uint turn = u.progressiveIndex;
    if (K > 1u) {
        turn += rcHash((gid.x >> 5u) * 0x8DA6B343u ^ gid.y * 0xD8163841u) % K;
        if (turn % K != 0u) return;
    }
    // Daydream DH-2043 — the sample index is this pixel's own TRACE count. Every K-th point of a Sobol sequence lies
    // in the same K-th of the interval, so indexed by the frame a pixel marched the same quarter of every step for the
    // whole still: grain no number of frames averaged away.
    uint sampleIndex = turn / K;
    float3 ro = u.cameraWorldPos;
    float3 rd;
    float tEnd = volRTViewRay(gDepth, u, gid, rd);
    if (tEnd <= 0.01) return;

    // DH-0999 — sunlit dust, in proportion to the direct sun the pre-pass measured entering.
    float sigmaDust = 0.0;
    if (u.dustDensity > 0.0 && admittance[0] > 0u) {
        float A = float(admittance[1]) / float(admittance[0]);
        sigmaDust = u.dustDensity * saturate(A / max(u.dustAdmittanceRef, 1e-4));
    }
    float gDust = clamp(u.dustAnisotropy, -0.95, 0.95);
    float sigmaT = u.density;   // the dust's extinction cancels its diffuse in-scatter (above)

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);
    constexpr sampler skySamp(filter::linear, address::repeat);
    float3 Ls = float3(0.0);
    float3 toSun = normalize(u.sunDir);
    float  cosSun = dot(rd, toSun);
    // σ·phase of everything the sun lights: the air, plus the dust (density folded in here, so
    // the in-scatter line below multiplies the air's σ only into the sky term).
    float  sunSigmaPhase = u.density * volRTPhaseHG(cosSun, u.anisotropy)
                         + sigmaDust * volRTPhaseHG(cosSun, gDust);
    bool   sunOn = volRTSunOn(u);
    uint   N = clamp(u.steps, 1u, 64u);
    float  dt = tEnd / float(N);
    float  roofedLen = 0.0;
    float  tMin = max(u.rayTMin, 1e-3);

    for (uint i = 0u; i < N; ++i) {
        uint salt = 0x564F4C00u + i * 2u;   // 'VOL'
        float2 q0 = illumiSobolOwen2DShuffled(sampleIndex, illumiPixelSeed(gid, salt));
        float t = (float(i) + q0.x) * dt;
        float3 X = ro + rd * t;

        // Roofed air only — unless the medium is OPEN AIR (an exterior still's god rays).
        isect.accept_any_intersection(true);
        ray up; up.origin = X; up.direction = float3(0.0, 1.0, 0.0);
        up.min_distance = 0.0; up.max_distance = u.roofReach;
        if (u.openAir == 0u && isect.intersect(up, accel, u.transportMask).type == intersection_type::none) continue;
        roofedLen += dt;
        float Tcam = exp(-sigmaT * t);
        float3 Lx = float3(0.0);

        if (sunOn) {
            ray sr; sr.origin = X; sr.direction = toSun; sr.min_distance = tMin; sr.max_distance = 1e4;
            if (isect.intersect(sr, accel, u.transportMask).type == intersection_type::none) {
                Lx += u.sunColor * (sunSigmaPhase * u.sunScatter * illumiCloudSunTransmittance(cloudShadow, X, toSun));   // DH-1492
            }
        }

        if (u.openAir == 0u && u.skyScatter > 0.0 && u.areaLightCount > 0u) {
            float wSum = 0.0;
            for (uint k = 0u; k < u.areaLightCount; ++k) wSum += volRTApertureWeight(areaLights[k], X);
            if (wSum > 0.0) {
                float pick = q0.y * wSum, acc = 0.0, pj = 0.0;
                uint j = u.areaLightCount;
                for (uint k = 0u; k < u.areaLightCount; ++k) {
                    float w = volRTApertureWeight(areaLights[k], X);
                    acc += w;
                    if (w > 0.0 && (pick < acc || k + 1u == u.areaLightCount)) { j = k; pj = w / wSum; break; }
                }
                if (j < u.areaLightCount) {
                    RTAreaLight al = areaLights[j];
                    float2 pq = illumiSobolOwen2DShuffled(sampleIndex, illumiPixelSeed(gid, salt + 1u));
                    float3 P = al.center + al.ex * (pq.x * 2.0 - 1.0) + al.ey * (pq.y * 2.0 - 1.0);
                    float3 toP = P - X;
                    float dist = length(toP);
                    float3 d = toP / max(dist, 1e-6);
                    float3 nL = cross(al.ex, al.ey);
                    float area4 = 4.0 * length(nL);
                    float cosL = abs(dot(normalize(nL), d));
                    if (cosL > 1e-4 && dist > 1e-3) {
                        // A visibility question (only `type == none` is read), so any-hit: the first
                        // blocker ends the traversal. It was closest-hit to 10 km — the same answer
                        // for the price of finding the NEAREST blocker of every occluded step.
                        isect.accept_any_intersection(true);
                        ray pr; pr.origin = X; pr.direction = d; pr.min_distance = tMin; pr.max_distance = 1e4;
                        auto h = isect.intersect(pr, accel, u.transportMask);
                        if (h.type == intersection_type::none) {
                            float3 sky = skyEquirect.sample(skySamp, dirToEquirectUV(d)).rgb * u.skyIntensity;
                            if (u.scotopicDesaturation > 0.0) sky = mix(sky, float3(pathLuma(sky)), u.scotopicDesaturation);
                            float pdfW = dist * dist / (area4 * cosL);
                            Lx += sky * (1.0 - saturate(al.apertureOpacity))
                                * (u.density * volRTPhaseHG(dot(rd, d), u.anisotropy)) * u.skyScatter / (pj * pdfW);
                        }
                    }
                }
            }
        }
        Ls += Lx * (Tcam * dt);   // σ is inside Lx (air on both terms, dust on the sun's)
    }
    if (roofedLen <= 0.0) return;
    half4 prev = outHDR.read(gid);
    float Tbg = exp(-sigmaT * roofedLen);
    // K× the change the air makes: prev·(1 − K(1 − T)) + K·Ls (exact in expectation; T near 1 indoors).
    float kf = float(K);
    outHDR.write(half4(half3(float3(prev.rgb) * max(0.0, 1.0 - kf * (1.0 - Tbg)) + Ls * kf), prev.a), gid);
}

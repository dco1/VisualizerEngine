#include <metal_stdlib>
#include <metal_raytracing>
// The ONE secondary-ray surface shader (mirror structs, RNG, scatter-cone policy,
// surface-cache read, and `shadeSecondarySurface`), shared with the deferred TLAS
// kernel in IlluminatoramaRTInstanced.metal. Nothing declared there may be
// re-declared here — that is the point.
#include "IlluminatoramaSecondary.h"
using namespace metal;
using namespace raytracing;
#include "IlluminatoramaRadianceCache.h"

// ── ILLUMINATORAMA AAA RAY-TRACED GLASS (#60) ────────────────────────────────
//
// True ray-traced dielectric glass, traced against the SAME instance
// acceleration structure (TLAS) the deferred RT lighting pass uses. This is the
// "Approach B" the old screen-space `illumi_glass_fs` documented as a TODO:
// instead of sampling the sky/background along a single refracted ray, this
// rasterises the glass FRONT surface (so depth-test + occlusion are free) and
// then, per fragment, fires real rays into the scene:
//
//   • REFRACTION — refract at the entry surface (Snell, η = 1/IOR), march the ray
//     through the glass to the BACK surface, refract again on exit (or total-
//     internal-reflect past the critical angle), and keep bouncing through any
//     further dielectric boundaries (lens-through-lens) until the ray escapes to
//     an opaque surface or the sky. Beer–Lambert absorption attenuates the ray
//     over the path length INSIDE glass, so thick/coloured glass tints and
//     darkens correctly.
//   • REFLECTION — reflect at the entry surface and trace that ray against the
//     TLAS too, so glass reflects REAL scene geometry (not just the sky).
//   • FRESNEL — Schlick blend of refraction vs reflection from the per-material
//     IOR (F0 = ((ior−1)/(ior+1))²).
//   • ROUGHNESS — frosted glass jitters the refraction/reflection rays in a cone
//     whose width grows with roughness²; one sample per frame, denoised by the
//     renderer's existing TAA accumulation (the glass pass runs before TAA).
//   • DISPERSION — optional per-wavelength IOR: the refraction path is traced
//     three times (R/G/B) with split IORs, giving prism rainbows. Gated per
//     instance (dispersion == 0 ⇒ single trace, no cost).
//
// Hit shading is surface-cache-when-available, else re-shade: an opaque hit that
// resolves to a resident surface-cache card returns its full multi-bounce
// radiance (one atlas read); otherwise the hit is re-shaded with direct sun
// (shadow ray) + sky ambient — exactly the contract the TLAS reflection path in
// IlluminatoramaRTInstanced.metal uses, so glass and the rest of the RT pipeline
// agree.
//
// Glass instances are appended to the TLAS after the opaque (and curve)
// instances; `u.glassInstanceBase` is the first glass instance_id. Opaque
// instances carry mask bit 0x01, glass carries 0x02; the deferred RT lighting
// pass traces with mask 0x01 (so it never sees glass), while this pass traces
// with 0x03 (opaque + glass) so refraction/reflection see everything. A hit with
// instance_id >= base is glass: its IOR/tint/roughness come from `glassData`.

// ── Shared mirror structs (Metal has no cross-file linkage — keep in lockstep
// with the Swift side and the sibling RT kernels) ────────────────────────────

// Per-instance glass currency for the raster pass (transform + material).
// Field-for-field mirror of Swift `IlluminatoramaGlassInstance` (stride 176).
struct GlassInstance {
    float4x4 modelMatrix;
    float4x4 normalMatrix;
    float4   tintIor;        // xyz = Beer–Lambert tint (1 = clear), w = IOR
    float4   rdrf;           // x = roughness, y = density (absorption/m),
                             // z = reflectivity, w = fresnelPower (unused; reserved)
    float4   dispersionPad;  // x = dispersion (0 = off), yzw reserved
};

// Per-glass-TLAS-instance material the bounce loop reads at a glass hit.
// Mirror of Swift `IlluminatoramaRTGlassData` (stride 48).
struct RTGlassData {
    float4 tintIor;
    float4 rdrf;
    float4 dispersionPad;
};

// `RTInstanceData`, `SurfCard` and `PrimUV` are the shared mirror structs — see
// IlluminatoramaSecondary.h.

struct GlassRTUniforms {
    float3 cameraWorldPos;  float rayTMin;
    float3 sunDir;          float sunSoftnessRad;
    float3 sunColor;        float reflStrength;
    float3 skyAmbient;      float skyIntensity;
    uint   glassInstanceBase;   // first glass instance_id in the TLAS
    uint   maxBounces;          // dielectric bounce cap (entry+exit ≈ 2)
    uint   shadowRays;          // sun shadow rays at re-shaded opaque hits
    uint   frameSeed;
    uint   surfCacheEnabled;
    uint   surfTriCount;        // bound for soupTriBase[iid]+prim
    uint   surfAtlasW;          uint surfAtlasH;
    uint   dispersionEnabled;   // global gate; per-instance value still required
    uint   cheapGlassMode;      // 0 = plain fallback, 1 = synthetic, 2 = screen-space
    float  viewW; float viewH;  // viewport px (mode 2 + SS parity: clipPos.xy → backdrop UV)
    // ── Screen-space transmission parity (RT path) ───────────────────────────
    // 0 = OFF ⇒ exactly the previous behaviour. When on, the RT pane's TRANSMITTED
    // lobe is taken from the pre-glass composite at near-normal incidence instead of
    // being re-derived, so the world seen through a pane is the same pixels as the
    // world beside it rather than a second, poorer shading of it.
    uint   ssTransmissionEnabled;
    // ── Thin-film iridescence (soap bubbles — Bubble Lab) ────────────────────
    float  time;                // swirl-animation clock (seconds)
    float  thinFilmStrength;    // 0 = OFF (exact no-op for every other scene)
    float  filmThicknessNm;     // base film thickness (nm) at the equator
    float  filmIOR;             // soap-film refractive index (~1.33)
    // ── Oscillation-mode surface undulation (soap bubbles) ───────────────────
    float  wobbleAmp;           // 0 = OFF (no vertex displacement); radial mode amplitude
    float  wobbleFreq;          // global rate multiplier for the beating modes
    // ── Through-glass parity with the deferred pass ──────────────────────────
    // All zero/1 by default ⇒ exactly the previous behaviour.
    uint   pointLightCount;     // local lights at fragment buffers 14 / 15
    uint   spotLightCount;
    uint   interiorMask;        // interior day-light separation (0 = off)
    float  interiorIBLUp;
    float  interiorIBLSide;
    float  interiorAmbient;
    uint   albedoAtlasEnabled;  // 1 ⇒ objUV (buffer 12) + albedoAtlas (texture 4) live
    uint   objUVCount;          // bound of objUV in float2 entries
    // ── Analytic night sky through the glass ─────────────────────────────────
    // Mirrors FrameUniforms' nightSkyParams / nightMoonDir / nightSunDir. The sky
    // dome is baked WITHOUT celestials, so without these a night window renders a
    // flat black pane while the sky beside it is full of stars. All-zero ⇒ exact
    // no-op (see `sampleSky` / `nightCelestials`).
    float4 nightSkyParams;      // x = starBrightness, y = moonIntensity, z = moonAngRadius
    float4 nightMoonDir;        // xyz = unit direction toward the moon
    float4 nightSunDir;         // xyz = unit direction toward the (below-horizon) sun
    float  nightPixAngle;       // angular size of one output pixel (radians)
    // Daydream DH-1837 — the path lane's radiance cache at this pass's opaque hits: its cell size (m)
    // on a frame the cache may be read, else 0 (⇒ the fitted room fill, exactly as before).
    float  radCacheCell;
    // Daydream DH-1837 — > 0.5: an opaque hit that is the surface already visible at some pixel takes that
    // pixel of the pre-glass composite (`viewProjection` / `invViewProjection` + the scene depth find it).
    float  hitFromScreen;
    // Daydream DH-2056 — > 0.5: those cache reads go through `rcLeavingDespeckled`.
    float  radCacheDespeckle;
    // ── Interior irradiance bands (mirror of FrameUniforms.interiorIrr*) ─────
    // The room seen THROUGH a pane must agree with the room beside it: without
    // these, the deferred pass fixes the lawn-green ceiling and the same ceiling
    // through glass keeps it. xyz = irradiance, `interiorIrrUp.w` = blend weight
    // (0 = the exact cube sample — the default, byte-identical).
    float4 interiorIrrUp;
    float4 interiorIrrSide;
    float4 interiorIrrDown;
    // Per-room band level (S3.5 Stage E) — mirror of FrameUniforms.interiorRoomGain*.
    // Carried here so a room seen THROUGH a pane is scaled like the room beside it.
    float4 interiorRoomGain[8];
    float4 interiorRoomGainMeta;
    // Physical night sky — mirror of FrameUniforms.nightSkyExtra / nightSkyExtra2 /
    // nightCelestial (IlluminatoramaNightSky.h). All-zero ⇒ the legacy model.
    float4 nightSkyExtra;
    float4 nightSkyExtra2;
    float4 nightCelestial;
    // ── Defocus trace (opt-in `rtGlassDefocusTraceFactor`, VZ-0197) ──────────
    // x = mode: 0 = OFF (every fragment traces — exactly the previous behaviour), 1 = the
    //     reduced-resolution trace pass, 2 = the full-resolution pass that takes that result
    //     wherever the lens blurs the pane anyway; y = the factor k (low-res pixel = k × k);
    // z = the |CoC| radius (px) from which a full-res fragment takes the low-res result;
    // w = the same threshold for the low-res pass (lower, so the full-res gate's edge has
    //     valid low-res neighbours).
    float4 defocus;
    // x = focus distance (m, along the view axis), y = CoC DIAMETER coefficient (px per unit of
    // |z − z_f| / z), z = max CoC radius (px), w = diffraction floor (px) — the DOF's own lens.
    float4 defocusLens;
    // xyz = the camera's unit view axis (the DOF measures depth along it).
    float4 cameraForward;
    // DH-1837 — this frame's (jittered) view-projection and its inverse, as the G-buffer was drawn with.
    float4x4 viewProjection;
    float4x4 invViewProjection;
    // x > 0.5: a pane met beyond the first one reflects too (Daydream DH-2089); yzw reserved.
    float4 paneExtras;
};

// ── Defocus trace: shade the pane at the resolution the lens resolves ─────────
//
// A pane BEHIND the focus plane reaches the frame through the depth-of-field gather, which
// spreads every pixel over a disc |CoC| px in radius — the Digital Clock's window sits at the
// 32–48 px clamp. Everything the RT trace resolves finer than that disc is integrated away by
// the lens: tracing it once per pixel pays ~7 ray traversals a pixel for detail no frame shows.
// Mode 1 traces the pane once per k × k pixels into a small target; mode 2 (the ordinary
// full-resolution glass pass) takes that result, reconstructed bilinearly, wherever the pane is
// defocused by ≥ `defocus.z` px — a k-px reconstruction under a ≥ 4k-px disc (the default gate)
// widens the blur by ~2 % — and traces in full everywhere else (in focus, or in FRONT of the
// focus plane, where the DOF follows the opaque surface behind the glass and may keep it sharp).

/// |CoC| radius (px) of a pane point, when it lies BEHIND the focus plane — else 0. Behind focus
/// the circle of confusion grows with depth, so whatever the DOF sees through the pane (the
/// opaque depth behind it) blurs at least this much: the gate is conservative by construction.
static inline float glassDefocusCoC(float3 worldPos, constant GlassRTUniforms& u) {
    float z = dot(worldPos - u.cameraWorldPos, u.cameraForward.xyz);
    float zf = u.defocusLens.x;
    if (!(z > zf) || zf <= 0.0) return 0.0;
    float c = 0.5 * u.defocusLens.y * (z - zf) / max(z, 1e-4);
    return min(max(c, u.defocusLens.w), u.defocusLens.z);
}

/// The reduced-resolution trace at full-resolution pixel `fragPx` (`clipPos.xy`, a pixel
/// centre): the bilinear blend of the four nearest low-res texels, each weighted by its own
/// coverage (alpha 1 where the low-res pass traced glass, 0 where it wrote nothing — past the
/// pane's edge, or where its own gate declined). `.a` is the summed coverage weight: 0 ⇒ no
/// low-res texel covers this pixel, and the caller traces it in full.
static inline float4 glassDefocusUpsample(texture2d<float, access::read> lo, float2 fragPx, float k) {
    int2 size = int2(lo.get_width(), lo.get_height());
    if (size.x < 1 || size.y < 1 || k < 1.0) return float4(0.0);
    float2 uv = fragPx / k - 0.5;                 // low-res texel centres sit on integers
    float2 b = floor(uv);
    float2 f = uv - b;
    int2 i0 = int2(b);
    float3 acc = float3(0.0);
    float wsum = 0.0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            int2 q = i0 + int2(i, j);
            if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) continue;
            float w = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
            float4 t = lo.read(uint2(q));
            float wv = w * saturate(t.a);
            acc += t.rgb * wv;
            wsum += wv;
        }
    }
    return wsum > 1e-3 ? float4(acc / wsum, wsum) : float4(0.0);
}

/// This pass's view of the shared night-sky currency — the mirror of
/// `frameNightSky` in Illuminatorama.metal, reading the same packing order.
static inline NightSkyParams glassNightSky(constant GlassRTUniforms& u) {
    NightSkyParams p;
    p.starBrightness = u.nightSkyParams.x;
    p.moonIntensity  = u.nightSkyParams.y;
    p.moonAngRadius  = u.nightSkyParams.z;
    p.allSky         = u.nightSkyParams.w;
    p.moonDir        = u.nightMoonDir.xyz;
    p.toSun          = u.nightSunDir.xyz;
    p.model          = u.nightSkyExtra.x;
    p.moonHalo       = u.nightSkyExtra.y;
    p.earthshine     = u.nightSkyExtra.z;
    p.milkyWay       = u.nightSkyExtra.w;
    p.twinkle        = u.nightSkyExtra2.x;
    p.radiance       = u.nightSkyExtra2.y;
    p.clock          = u.nightSkyExtra2.z;
    p.celestial      = u.nightCelestial;
    p.limitMag       = u.nightSkyExtra2.w;
    return p;
}

// The local-light currency (`RTPointLight` / `RTSpotLight`) is shared — see
// IlluminatoramaSecondary.h.

// Mirror of FrameUniforms' leading fields the glass VS needs (viewProjection is
// first). Only viewProjection is read; the rest pad to the right offset is
// unnecessary because we bind the same FrameUniforms buffer and read .x of the
// first matrix. We declare just the matrix we use.
struct GlassFrameUniforms {
    float4x4 viewProjection;
};

// RNG (`pcgHash`/`rnd`), `onb`/`coneSample`, the sky sample and the scatter-cone
// policy (`secondaryConeRad`/`secondaryConeVisible`/`secondaryConeSamples`, with
// `kGlassConeK` as this path's width coefficient) are all shared — see
// IlluminatoramaSecondary.h.

// ── THIN-FILM INTERFERENCE (soap-bubble iridescence) ─────────────────────────
// Reflected colour from a single thin dielectric film over a higher-index
// boundary. The reflected spectrum is modulated by the optical path difference
//   OPD = 2·n·d·cosθt        (θt = refraction angle INSIDE the film)
// with a half-wave (π) shift added for the "hard" reflection off the denser
// film. We sample the interference comb at R/G/B reference wavelengths and build
// an RGB approximation — the same realtime trick Belcour & Barla (2017) and the
// Filament / Standard-Surface thin-film coats use. This is REAL interference
// math, not a scrolled rainbow texture.
static inline float3 thinFilmIridescence(float thicknessNm, float cosI, float filmIOR) {
    float sin2 = (1.0 - cosI * cosI) / (filmIOR * filmIOR);     // Snell
    float cosT = sqrt(max(0.0, 1.0 - sin2));                    // cosθ inside film
    float opd  = 2.0 * filmIOR * thicknessNm * cosT;           // nm
    const float3 lambda = float3(680.0, 550.0, 440.0);         // R, G, B (nm)
    float3 phase = (2.0 * M_PI_F) * (opd / lambda) + M_PI_F;   // + half-wave shift
    float3 c = 0.5 + 0.5 * cos(phase);                         // two-beam intensity
    // Soften toward the pastel magenta-gold-cyan-green of a real DRAINING film:
    // ease the band contrast (no c² over-sharpening → less "oil-slick") and pull
    // ~15% toward luminance so the rings read pastel, not full-primary.
    c = c * (0.6 + 0.4 * c);                                    // gentle contrast
    float lum = dot(c, float3(0.299, 0.587, 0.114));
    return mix(float3(lum), c, 0.85);
}

// Cheap smooth value noise (3D) + 2-octave fbm for the swirling drainage /
// turbulence of the film thickness. Animation comes from advecting the sample
// point by `time` (NOT reseeding), so it stays stable under TAA.
static inline float vnHash3(float3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
static inline float valueNoise3(float3 x) {
    float3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = vnHash3(i + float3(0,0,0)), n100 = vnHash3(i + float3(1,0,0));
    float n010 = vnHash3(i + float3(0,1,0)), n110 = vnHash3(i + float3(1,1,0));
    float n001 = vnHash3(i + float3(0,0,1)), n101 = vnHash3(i + float3(1,0,1));
    float n011 = vnHash3(i + float3(0,1,1)), n111 = vnHash3(i + float3(1,1,1));
    float nx00 = mix(n000, n100, f.x), nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x), nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}
static inline float filmFbm(float3 p) {
    return 0.65 * valueNoise3(p) + 0.35 * valueNoise3(p * 2.7 + 11.3);
}

// `hitWorldNormal`, `secondaryLayerBits`, the textured-albedo tap
// (`secondaryAlbedo` + `secondaryAtlasSample`) and `sampleSurfCacheIndirectRT` are shared —
// see IlluminatoramaSecondary.h. The albedo tap in particular is the term that
// stopped the world behind a pane reading as flat slabs, and it is now the SAME
// code the deferred reflection path runs.

/// This pass's uniforms → the shared `SecondaryShadeParams`. ONE place where the
/// glass block is translated into the secondary-shading contract; every field of
/// the glass block that participates in hit shading is listed here, so a term
/// added to one side cannot be silently dropped on the other.
static inline SecondaryShadeParams glassSecondaryParams(constant GlassRTUniforms& u) {
    SecondaryShadeParams p;
    p.sunDir = u.sunDir;               p.sunSoftnessRad = u.sunSoftnessRad;
    p.sunColor = u.sunColor;           p.skyIntensity = u.skyIntensity;
    p.skyAmbient = u.skyAmbient;       p.shadowRays = u.shadowRays;
    p.interiorMask = u.interiorMask;
    p.interiorIBLUp = u.interiorIBLUp; p.interiorIBLSide = u.interiorIBLSide;
    p.interiorAmbient = u.interiorAmbient;
    p.interiorRoomGains = &u.interiorRoomGain[0];
    p.interiorRoomGainEnabled = u.interiorRoomGainMeta.x;
    p.diffuseRoughnessOn = u.interiorRoomGainMeta.w;   // DH-1301 — the meta's spare lane (Glass.swift)
    p.interiorIrrUp = u.interiorIrrUp.xyz;     p.interiorIrrW = u.interiorIrrUp.w;
    p.interiorIrrSide = u.interiorIrrSide.xyz;
    p.interiorIrrDown = u.interiorIrrDown.xyz;
    p.albedoAtlasEnabled = u.albedoAtlasEnabled;
    p.objUVCount = u.objUVCount;
    p.pointLightCount = u.pointLightCount;
    p.spotLightCount = u.spotLightCount;
    // DH-0718 — window portals, in the room-gain meta's spare lanes (see the RT kernel).
    p.areaLightCount = uint(max(0.0, u.interiorRoomGainMeta.y));
    p.areaShadowRays = uint(max(0.0, u.interiorRoomGainMeta.z));
    // C3 — the glass pass keeps the PLAIN opaque mask on purpose. Its rays are
    // camera-visible (a refraction ray is what the eye sees through the pane), and
    // the lighting-only ceiling slabs were excluded from RT precisely because this
    // path refracted into one and re-shaded it as a flat slab. The invisible-
    // occluder bit is for TRANSPORT rays only.
    p.occluderMask = 0x01u;
    p.sunShadowProven = 0u;   // DH-1588 — the glass pass always traces its hit's sun ray
    return p;
}

// ── Vertex stage ─────────────────────────────────────────────────────────────

// Interleaved vertex the renderer's mesh buffers use (IlluminatoramaVertex,
// stride 72, DH-1789). Only position + normal are read here. Mirror of `Vertex` in
// IlluminatoramaCommon.h.
struct GlassVertex {
    packed_float3 position;
    packed_float3 normal;
    packed_float2 uv;
    packed_float2 cardUV;
    packed_float4 tangent;
    packed_float4 color;
};

struct GlassVSOut {
    float4 clipPos [[position]];
    float3 worldPos;
    float3 worldNormal;
    uint   instanceID [[flat]];
};

// ── OSCILLATION-MODE SURFACE UNDULATION (wobbling soap bubble / droplet) ──────
// Radial displacement of a unit-sphere surface point `d` (|d|=1) by a sum of
// angular modes that beat against each other at different rates — the normal
// modes of an oscillating liquid drop (Rayleigh drop oscillations): low orders
// stretch the bubble prolate/oblate, higher orders push triangular and star
// lobes. This is the per-VERTEX deformation an affine model-matrix transform
// physically cannot produce (a linear map only makes ellipsoids). Returns a
// roughly [-1,1] radial offset; the host scales it by `wobbleAmp`.
static inline float bubbleWobbleField(float3 d, float t, float ph, float freq) {
    // Real Rayleigh drop oscillation is dominated by LOW-order modes — big, smooth
    // lobes that beat against each other — with only a whisper of finer ripple.
    // Heavy high-order content reads as lumpy cauliflower, not a wobbling bubble.
    float s = 0.0;
    // l≈2 — the bubble breathes between prolate and oblate (the dominant motion).
    s += 0.85 * sin(M_PI_F * d.y + t * 1.30 * freq + ph);
    s += 0.70 * sin(M_PI_F * d.x - t * 1.10 * freq + ph * 1.7);
    s += 0.60 * sin(M_PI_F * d.z + t * 0.95 * freq + ph * 2.3);
    // l≈3 — gentle triangular lobes.
    s += 0.34 * sin(1.5 * M_PI_F * (d.x + d.y) + t * 1.55 * freq + ph * 0.7);
    s += 0.30 * sin(1.5 * M_PI_F * (d.z - d.y) - t * 1.40 * freq + ph * 1.9);
    // l≈4 — just a hint of finer ripple.
    s += 0.12 * sin(2.5 * M_PI_F * d.x + 2.0 * M_PI_F * d.z + t * 1.80 * freq + ph);
    return s * 0.39;
}

vertex GlassVSOut illumi_glass_rt_vs(
    uint                         vid       [[vertex_id]],
    uint                         iid       [[instance_id]],
    const device GlassVertex*    verts     [[buffer(0)]],
    constant GlassFrameUniforms& frame     [[buffer(1)]],
    const device GlassInstance*  instances [[buffer(2)]],
    constant GlassRTUniforms&    gu        [[buffer(3)]])
{
    GlassVertex v = verts[vid];
    GlassInstance inst = instances[iid];

    float3 objPos = v.position;
    float3 objNrm = v.normal;
    // Oscillation-mode undulation (soap bubbles). OFF (exact passthrough) unless
    // the host sets wobbleAmp > 0 — every other glass scene is unaffected.
    if (gu.wobbleAmp > 0.0) {
        float3 d  = normalize(v.position);          // unit-sphere surface dir
        float  ph = inst.dispersionPad.z;           // per-bubble phase
        float  fr = gu.wobbleFreq * max(0.2, inst.dispersionPad.w);  // per-bubble rate
        float  amp = gu.wobbleAmp;
        // Displaced radius at d and at two tangent neighbours → finite-difference
        // the perturbed normal so shading/Fresnel follow the lobes.
        float3 t1, t2; onb(d, t1, t2);
        float  e  = 0.06;
        float3 dA = normalize(d + t1 * e);
        float3 dB = normalize(d + t2 * e);
        float  r0 = 1.0 + amp * bubbleWobbleField(d,  gu.time, ph, fr);
        float  rA = 1.0 + amp * bubbleWobbleField(dA, gu.time, ph, fr);
        float  rB = 1.0 + amp * bubbleWobbleField(dB, gu.time, ph, fr);
        float3 p0 = d  * r0;
        float3 pA = dA * rA;
        float3 pB = dB * rB;
        objPos = p0;
        float3 n = normalize(cross(pA - p0, pB - p0));
        objNrm = (dot(n, d) < 0.0) ? -n : n;
    }

    float4 worldP = inst.modelMatrix * float4(objPos, 1.0);
    GlassVSOut o;
    o.clipPos     = frame.viewProjection * worldP;
    o.worldPos    = worldP.xyz;
    o.worldNormal = (inst.normalMatrix * float4(objNrm, 0.0)).xyz;
    o.instanceID  = iid;
    return o;
}

// ── Fragment stage ───────────────────────────────────────────────────────────
//
// Buffer indices (fragment):
//   0  acceleration structure (setFragmentAccelerationStructure index 0)
//   1  GlassRTUniforms
//   2  GlassInstance[]            (this fragment's material via instanceID)
//   3  RTInstanceData[]           (opaque+glass instance data: hit normals/albedo)
//   4  objNormal float4[]         (concatenated per-mesh object normals)
//   5  RTGlassData[]              (glass material per glass TLAS instance)
//   6  triCard uint[]             (surface cache)
//   7  triUVa float4[]
//   8  triUVc float4[]
//   9  soupTriBase uint[]
//   10 surfCardRect float4[]
//   11 surfCards SurfCard[]
// Fragment textures: 0 = sky equirect, 1 = surface-cache atlas.

/// Buffers this pass reads. Everything the SHARED secondary shading needs lives in
/// `sec` (one `SecondaryScene`, filled identically by every RT path); the rest is
/// genuinely glass-specific (the dielectric material table) or surface-cache
/// plumbing this pass addresses itself.
struct GlassRTState {
    SecondaryScene               sec;
    const device RTGlassData*    glassData;
    const device uint*           triCard;
    const device float4*         triUVa;
    const device float4*         triUVc;
    const device uint*           soupTriBase;
    const device float4*         surfCardRect;
    const device SurfCard*       surfCards;
    /// Per-corner SHADING normals of the glass meshes (3 per triangle); a glass instance's
    /// slice starts at `insts[iid].emissionPad.w − 1`, and 0 there means "none — use the face
    /// normal". See `glassHitShadingNormal`.
    const device float4*         cornerN;
    /// Per-frame work census (Daydream DH-1625), `GlassStat` slots. Written only by the `kGlassStats`
    /// variant (the host's `glassStatsEnabled`); a bound dummy otherwise, never touched.
    device atomic_uint*          stats;
    /// The path lane's radiance cache (IlluminatoramaRadianceCache.h); dummies unless `u.radCacheCell` > 0.
    device atomic_uint*          rcKeys;
    device atomic_float*         rcData;
    /// The pixel this pane fragment is drawn at (pixel centres), for `u.hitFromScreen`.
    float2                       panePixel;
    /// The camera's distance to this pane fragment on a path THROUGH the pane; 0 on a reflected one.
    float                        paneDist;
};

/// The census variant (`IlluminatoramaRenderer.glassStatsFunctionConstantIndex`). Undefined or false ⇒ every
/// `glassStat` compiles away: the shipped shader carries none of it — an inert load per fragment cost the
/// pass ~50 % (24 → 37 ms on 4000 Sunset) when this was a runtime flag, because this shader is
/// occupancy-bound.
constant bool kGlassStatsFC [[function_constant(40)]];
constant bool kGlassStats = is_function_constant_defined(kGlassStatsFC) && kGlassStatsFC;

/// Slots of the glass work census — what one frame's RT glass fragments actually did.
enum GlassStat : uint {
    kGlassStatFragments = 1u,      // fragments that reached the trace (after the defocus branch)
    kGlassStatFrontDiscard = 2u,   // …of which the front-surface any-hit ray discarded
    kGlassStatRefrPaths = 3u,      // refraction paths started (1 per fragment, more for frosted/dispersive)
    kGlassStatRefrSteps = 4u,      // closest-hit rays inside traceRefractionPath
    kGlassStatRefrGlassHits = 5u,  // …that landed on a glass boundary (exit / next pane)
    kGlassStatRefrTIR = 6u,        // …of which totally internally reflected
    kGlassStatRefrShaded = 7u,     // paths that ended on an opaque hit and shaded it
    kGlassStatRefrSky = 8u,        // paths that escaped to the sky
    kGlassStatRefrBudget = 9u,     // paths that ran out of bounces
    kGlassStatReflRays = 10u,      // reflection rays
    kGlassStatReflShaded = 11u,    // …that shaded an opaque hit
    kGlassStatHitFromScreen = 13u, // opaque hits (either lobe) taken from the pre-glass composite (DH-1837)
    kGlassStatHitFromCache = 14u,  // …and from the path lane's radiance cache
    kGlassStatSSReplaced = 12u,    // fragments whose traced refraction screen space replaced in full (w = 1)
    kGlassStatCount = 16u
};

static inline void glassStat(GlassRTState st, uint slot) {
    if (kGlassStats) atomic_fetch_add_explicit(&st.stats[slot], 1u, memory_order_relaxed);
}

/// The SMOOTH normal at a glass hit — the barycentric blend of the triangle's three vertex
/// normals, the same normal the rasteriser interpolates for the entry surface — or `hn` (the
/// face normal) when this glass mesh supplied none.
///
/// A dielectric boundary's normal IS its refraction. Traced against face normals, a moulded
/// pane (a glass block's pillow, a ripple) refracts as a set of flat prisms, and every facet
/// prints its own sharp, displaced copy of the scene behind it — a mosaic, where a real block
/// warps the view smoothly. Returned on the SAME side as `hn`, so the caller's
/// entering/exiting test (which stays geometric) is untouched.
static float3 glassHitShadingNormal(uint iid, uint prim, float2 bary, GlassRTState st, float3 hn) {
    float base1 = st.sec.insts[iid].emissionPad.w;
    if (base1 < 0.5) return hn;
    uint o = uint(base1 - 0.5) + prim * 3u;     // (base1 − 1) + prim·3, rounded
    float3 n0 = st.cornerN[o].xyz, n1 = st.cornerN[o + 1u].xyz, n2 = st.cornerN[o + 2u].xyz;
    float w0 = 1.0 - bary.x - bary.y;
    float3 nObj = w0 * n0 + bary.x * n1 + bary.y * n2;
    RTInstanceData d = st.sec.insts[iid];
    float3 n = float3x3(d.nrm0.xyz, d.nrm1.xyz, d.nrm2.xyz) * nObj;
    float len = length(n);
    if (len < 1e-6) return hn;
    n /= len;
    return dot(n, hn) < 0.0 ? -n : n;
}

// Re-shade or cache-read an OPAQUE triangle hit's outgoing radiance.
//
// The re-shade itself is `shadeSecondarySurface` — the ONE secondary-ray surface
// shader (IlluminatoramaSecondary.h), shared with the deferred TLAS reflection
// path. What is left here is only what is genuinely glass-pass-specific: this
// pass's own surface-cache addressing (no residency feedback, no variance readout)
// and facing the hit normal against the ray that found it.
static float3 shadeOpaqueHit(thread intersector<triangle_data, instancing>& isect,
                             instance_acceleration_structure accel,
                             uint iid, uint prim, float2 bary, float3 hitP, float3 rd,
                             constant GlassRTUniforms& u,
                             GlassRTState st,
                             texture2d<float, access::sample> surfAtlas,
                             texturecube<float, access::sample> irrCube,
                             texture2d_array<float, access::sample> albedoAtlas,
                             texture2d<float, access::sample> backdrop,
                             texture2d<float, access::sample> sceneDepth,
                             thread uint& seed,
                             intersection_result<triangle_data, instancing> res)
{
    SecondaryShadeParams p = glassSecondaryParams(u);
    float3 hitN = hitWorldNormal(iid, prim, st.sec.insts, st.sec.objNormal);
    if (dot(hitN, rd) > 0.0) hitN = -hitN;             // face the incoming ray
    SecondaryHit h;
    h.P = hitP; h.N = hitN; h.bary = bary;
    h.instanceID = iid; h.primitiveID = prim;
    h.muO = saturate(-dot(hitN, rd));                  // DH-1301
    // Daydream DH-1837 — THE SURFACE IS ALREADY ON SCREEN. A flat pane moves the view by a fraction of a
    // pixel, so what a ray through it lands on is, nearly always, the surface the frame already shows at
    // some pixel — lit there by the full pipeline (on the path lane: traced, filtered, textured, with its
    // contact shadows and the air in front of it). Find that pixel, and when the scene's depth there IS
    // this point, take it. That is the same picture as the wall beside the pane by construction, at any
    // angle of view, where a re-shade is a second, poorer account of it. A hit that is off screen or
    // hidden behind something (most of what a pane REFLECTS) carries on below.
    //   Where to look: the hit's own projection; then the pane's own pixel (the pixel straight behind
    //   the glass shows the same surface a few millimetres along); then the four pixels around the
    //   projection. A hit past the frame's far clip is the sky the frame shows there (a far lawn's last
    //   rows, which the frame does not draw, made a second horizon line).
    //   How close is close: 3 % of the distance (+ 3 cm), plus two pixels' own length along a surface
    //   seen at a slant — never more than a quarter of the distance, so never a different wall.
    if (u.hitFromScreen > 0.5) {
        float2 size = float2(sceneDepth.get_width(), sceneDepth.get_height());
        float3 toHit = hitP - u.cameraWorldPos;
        float dist = length(toHit);
        float slant = max(abs(dot(hitN, toHit / max(dist, 1e-4))), 0.02);
        float tol = min(0.03 + 0.03 * dist + 2.0 * dist * u.nightPixAngle / slant, 0.03 + 0.25 * dist);
        float4 clip = u.viewProjection * float4(hitP, 1.0);
        float2 uv0 = clip.w > 1e-4 ? float2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) : float2(-1.0);
        for (uint k = 0u; k < 6u; ++k) {
            float2 uv = uv0;
            if (k == 1u) uv = st.panePixel / size;
            else if (k >= 2u) uv = uv0 + (float2(k == 2u ? 1.5 : (k == 3u ? -1.5 : 0.0), k == 4u ? 1.5 : (k == 5u ? -1.5 : 0.0)) / size);
            if (any(uv <= 0.002) || any(uv >= 0.998)) continue;
            float d = sceneDepth.read(uint2(uv * size)).r;
            float4 w = u.invViewProjection * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
            float3 seen = w.xyz / w.w;
            float seenDist = distance(seen, u.cameraWorldPos);
            // …or the frame draws nothing that far (the hit is past its far clip, and it shows sky there)…
            bool pastFar = k != 1u && d >= 0.99999 && dist >= 0.9 * seenDist;
            if (distance(seen, hitP) < tol || pastFar) {
                constexpr sampler scrSmp(filter::linear, address::clamp_to_edge);
                glassStat(st, kGlassStatHitFromScreen);
                return backdrop.sample(scrSmp, uv, level(0.0)).rgb;
            }
        }
        // THROUGH the pane only: a thick pane seen at a slant shifts the view by its own 2–3 mm, so beside
        // a window frame the ray clears the frame and lands on ground the frame HIDES from the camera — a
        // rim, a few pixels wide, that was re-shaded without the air in front of it (a green line down the
        // pane's edge). The same surface shows a few pixels along; take the nearest pixel that is it.
        if (st.paneDist > 0.0 && all(uv0 > 0.002) && all(uv0 < 0.998)) {
            for (uint ring = 1u; ring <= 3u; ++ring) {
                for (uint a = 0u; a < 8u; ++a) {
                    float ang = float(a) * 0.7853982;
                    float2 uv = uv0 + float2(cos(ang), sin(ang)) * (3.0 * float(ring)) / size;
                    if (any(uv <= 0.002) || any(uv >= 0.998)) continue;
                    float d = sceneDepth.read(uint2(uv * size)).r;
                    float4 w = u.invViewProjection * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
                    if (distance(w.xyz / w.w, hitP) < tol) {
                        constexpr sampler scrSmp(filter::linear, address::clamp_to_edge);
                        glassStat(st, kGlassStatHitFromScreen);
                        return backdrop.sample(scrSmp, uv, level(0.0)).rgb;
                    }
                }
            }
        }
    }
    // Daydream DH-1837 — on the PATH lane a surface seen in or through a pane is lit the way a directly
    // seen one is: by the traced light — for a hit the screen could not answer (above). The radiance cache holds the light leaving this patch, averaged
    // over many paths; read it and put the texture's own detail back over the cell's mean — what the
    // path kernel's reflection does at its hits. With the fitted room fill instead, a room in a pane's
    // reflection came out several times brighter than the room itself (measured: a far wall +0.29 st
    // through a head-on pane, all of it the reflected near room; +1.6 st where the view was traced).
    // A lamp's own surface, or a cell with no samples yet, keeps the re-shade below.
    if (u.radCacheCell > 0.0 && all(secondaryEmission(iid, st.sec.insts) <= 0.0)) {
        float3 Lo;
        float2 jitter = float2(rnd(seed), rnd(seed));
        if (u.radCacheDespeckle > 0.5
                ? rcLeavingDespeckled(st.rcKeys, st.rcData, hitP, hitN, u.radCacheCell, jitter, Lo)
                : rcLeaving(st.rcKeys, st.rcData, hitP, hitN, u.radCacheCell, jitter, Lo)) {
            float3 mean = st.sec.insts[iid].albedoTriBase.xyz * secondaryPaint(h, st.sec);
            float3 detail = clamp(secondaryAlbedo(h, p, st.sec, albedoAtlas) / max(mean, 0.02), 0.25, 4.0);
            glassStat(st, kGlassStatHitFromCache);
            return Lo * detail;
        }
    }
    // DH-0622 — a surface-cache card supplies only the hit's multi-bounce indirect term; the
    // hit is shaded by the one secondary shader either way. A non-resident card (budget
    // streaming zeroed its rect) takes the fill estimate of the same light instead.
    if (u.surfCacheEnabled != 0) {
        uint gp = st.soupTriBase[iid] + prim;
        uint hitCard = (gp < u.surfTriCount) ? st.triCard[gp] : 0xFFFFFFFFu;
        if (hitCard != 0xFFFFFFFFu) {
            float3 irr = (st.surfCardRect[hitCard].z > 0.0)
                ? sampleSurfCacheIndirectRT(surfAtlas, gp, bary, st.triCard, st.triUVa, st.triUVc,
                                            res.primitive_data, st.surfCardRect, u.surfAtlasW, u.surfAtlasH)
                : secondaryIndirectFill(hitN, secondaryLayerBits(iid, st.sec.insts), p, irrCube);
            float3 cacheTerm;
            return shadeSecondarySurface(isect, accel, h, p, st.sec, irrCube, albedoAtlas, seed,
                                         true, irr, cacheTerm);
        }
    }
    return shadeSecondarySurface(isect, accel, h, p, st.sec, irrCube, albedoAtlas, seed);
}

// Beer–Lambert attenuation over a path of length L inside glass of tint `tint`
// and density `density` (per-metre absorption). Clear glass (tint = 1) ⇒ no
// absorption; a coloured/dense glass absorbs the complementary channels.
static inline float3 beerLambert(float3 tint, float density, float L) {
    float3 sigma = density * (float3(1.0) - clamp(tint, 0.0, 1.0));
    return exp(-sigma * max(0.0, L));
}

/// The first pane a see-through path meets AFTER it left the one the eye looks at (Daydream DH-2089): a neighbour's
/// window through one's own. The path itself only refracts, so that pane's reflection of what faces it was missing.
struct GlassNextPane {
    float3 P = float3(0.0);
    float3 N = float3(0.0);    // against the ray
    float3 dir = float3(0.0);
    float3 T = float3(1.0);    // what the glass in front of it let through
    float  F = 0.0;            // slab Fresnel; 0 = no such pane
};

/// Two-surface (slab) reflectance from one interface's Schlick — see `glassShadePixel`.
static inline float glassSlabFresnel(float ior, float cosI) {
    float f0s = (ior - 1.0) / (ior + 1.0);
    float F0 = f0s * f0s;
    float Fs = F0 + (1.0 - F0) * pow(1.0 - cosI, 5.0);
    return saturate(2.0 * Fs / (1.0 + Fs));
}

// Trace one refraction path from the entry surface and return the radiance that
// reaches the eye through the glass. `iorEntry` is the wavelength-specific IOR
// (for dispersion the caller calls this 3× with split IORs).
/// `outAbsorb` receives the Beer–Lambert throughput this path accumulated — the absorption
/// alone, over the TRUE geometric path length inside the glass, with no shading in it. The
/// screen-space transmission parity in `illumi_glass_rt_fs` needs exactly that: it replaces the
/// re-shaded radiance with the composite's, and must then tint it by the same amount of glass
/// the ray actually travelled through. Guessing a nominal thickness instead is wrong by more
/// than an order of magnitude — a 6 mm pane against an 80 mm guess turned bronze glazing from
/// 0.80 transmission to 0.31 and tripped `testSettledPaneTransmitsTheViewBehindIt`.
static float3 traceRefractionPath(
    thread intersector<triangle_data, instancing>& isect,
    instance_acceleration_structure accel,
    float3 P, float3 V, float3 Ng, float iorEntry, float3 tint, float density,
    float roughness, constant GlassRTUniforms& u, GlassRTState st,
    texture2d<float, access::sample> sky,
    texture2d<float, access::sample> surfAtlas,
    texturecube<float, access::sample> irrCube,
    texture2d_array<float, access::sample> albedoAtlas,
    texture2d<float, access::sample> backdrop,
    texture2d<float, access::sample> sceneDepth,
    thread uint& seed,
    thread float3& outAbsorb,
    thread float3& outExitDir,
    thread GlassNextPane& nextPane,
    float2 entryStratum = float2(-1.0))
{
    outAbsorb = float3(1.0);
    outExitDir = -V;
    // Boundary offset for the DIELECTRIC walk, deliberately NOT `u.rayTMin`. That value (4 mm) is
    // sized for opaque room geometry, and the walk applies it twice per boundary — once as the
    // normal nudge, once as `min_distance` — so it stepped ~8 mm past every surface it crossed.
    // A glass-block shell is 9 mm: the ray jumped straight over the near shell's moulded inside
    // face and only the far shell's pattern ever rendered (a fluted or prism block, moulded on
    // one shell, came out looking like clear glass). 0.1 mm is ~50 float ulps at house scale —
    // clear of self-intersection, and far below any real glass thickness.
    float eps = 1e-4;
    glassStat(st, kGlassStatRefrPaths);
    // Refract into the glass at the entry surface.
    float3 rd = refract(-V, Ng, 1.0 / max(1.0, iorEntry));
    if (dot(rd, rd) < 1e-8) rd = reflect(-V, Ng);      // grazing guard
    // Frosted: jitter the transmitted ray in a cone ∝ roughness². A sub-pixel cone is
    // skipped outright — see `secondaryConeVisible`; on a polished pane it was pure noise.
    if (secondaryConeVisible(roughness, kGlassConeK))
        // `entryStratum` (when the caller averages several paths) places this path's entry
        // scatter in its own slice of the cone instead of at random — the first scatter carries
        // most of a rough pane's variance, and stratifying it is what lets a frosted pane read
        // as a glow on the live canvas, where one frozen frame is all there is.
        rd = entryStratum.x >= 0.0
            ? coneSample(normalize(rd), secondaryConeRad(roughness, kGlassConeK), entryStratum.x, entryStratum.y)
            : coneSample(normalize(rd), secondaryConeRad(roughness, kGlassConeK), rnd(seed), rnd(seed));
    float3 ro = P - Ng * eps;                           // start just inside
    float3 throughput = float3(1.0);
    bool inside = true;                                 // inside the entry medium
    float curIOR = iorEntry;

    isect.accept_any_intersection(false);
    uint maxB = min(u.maxBounces, 10u);
    for (uint b = 0u; b < maxB; ++b) {
        ray r; r.origin = ro; r.direction = normalize(rd);
        r.min_distance = eps; r.max_distance = 1e4;
        // Opaque + glass; the LAST step sees opaque only, so a path that runs out of bounces inside a tumbler's
        // rim ends on the room behind it, not on the outdoor sky (Daydream DH-2047).
        auto res = isect.intersect(r, accel, b + 1u < maxB ? 0x03u : 0x01u);
        glassStat(st, kGlassStatRefrSteps);
        if (res.type != intersection_type::triangle) {
            // Escaped to the sky.
            glassStat(st, kGlassStatRefrSky);
            outAbsorb = throughput;
            outExitDir = normalize(rd);
            return throughput * sampleSky(sky, rd, u.skyIntensity, glassNightSky(u), u.nightPixAngle);
        }
        uint iid = res.instance_id;
        float t = res.distance;
        float3 hitP = r.origin + r.direction * t;
        if (inside) throughput *= beerLambert(tint, density, t);

        if (iid >= u.glassInstanceBase) {
            // Dielectric boundary (exit, or enter a nested/adjacent glass).
            glassStat(st, kGlassStatRefrGlassHits);
            uint gi = iid - u.glassInstanceBase;
            RTGlassData gd = st.glassData[gi];
            float hitIOR = max(1.0, gd.tintIor.w);
            float3 hn = hitWorldNormal(iid, res.primitive_id, st.sec.insts, st.sec.objNormal);
            bool exiting = dot(r.direction, hn) > 0.0;  // leaving the medium we're in — GEOMETRIC
            float3 ng = exiting ? -hn : hn;             // face normal against the ray
            // The refraction uses the SMOOTH normal (see `glassHitShadingNormal`); the medium
            // bookkeeping and the nudges stay on the face normal, which is the real boundary.
            float3 hs = glassHitShadingNormal(iid, res.primitive_id,
                                              res.triangle_barycentric_coord, st, hn);
            if (u.paneExtras.x > 0.5 && !exiting && !inside && nextPane.F <= 0.0) {
                nextPane.P = hitP; nextPane.N = ng; nextPane.dir = r.direction; nextPane.T = throughput;
                nextPane.F = glassSlabFresnel(hitIOR, saturate(-dot(r.direction, ng)));
            }
            float3 n = exiting ? -hs : hs;
            if (dot(r.direction, n) >= 0.0) n = ng;     // shading normal faces away: no lobe
            float n1 = curIOR;
            float n2 = exiting ? 1.0 : hitIOR;
            float gr = gd.rdrf.x;
            float3 t2 = refract(r.direction, n, n1 / n2);
            if (dot(t2, t2) < 1e-8) {
                // Total internal reflection — bounce inside, same medium.
                glassStat(st, kGlassStatRefrTIR);
                rd = reflect(r.direction, n);
                // A shading normal can tip a reflection through the real surface; keep it on
                // the incoming side of the GEOMETRIC boundary it reflected from.
                if (dot(rd, ng) <= 0.0) rd = reflect(r.direction, ng);
                ro = hitP + ng * eps;                   // nudge to the incoming side
                continue;
            }
            // Likewise a refraction must actually CROSS the geometric boundary.
            if (dot(t2, ng) >= 0.0) {
                float3 tg = refract(r.direction, ng, n1 / n2);
                if (dot(tg, tg) < 1e-8) {
                    rd = reflect(r.direction, ng);
                    ro = hitP + ng * eps;
                    continue;
                }
                t2 = tg;
            }
            if (secondaryConeVisible(gr, kGlassConeK))
                t2 = coneSample(normalize(t2), secondaryConeRad(gr, kGlassConeK), rnd(seed), rnd(seed));
            rd = t2;
            ro = hitP - ng * eps;                       // cross the boundary
            // Update medium state. Exiting ⇒ now in air; entering ⇒ in the new glass.
            if (exiting) { inside = false; curIOR = 1.0; tint = float3(1.0); density = 0.0; }
            else         { inside = true;  curIOR = hitIOR; tint = gd.tintIor.xyz; density = gd.rdrf.y; }
            continue;
        }
        // Opaque surface: shade it and stop.
        glassStat(st, kGlassStatRefrShaded);
        float3 rad = shadeOpaqueHit(isect, accel, iid, res.primitive_id,
                                    res.triangle_barycentric_coord, hitP, r.direction,
                                    u, st, surfAtlas, irrCube, albedoAtlas, backdrop, sceneDepth, seed, res);
        outAbsorb = throughput;
        outExitDir = normalize(r.direction);
        return throughput * rad;
    }
    // Bounce budget exhausted — return the accumulated sky as a fallback.
    glassStat(st, kGlassStatRefrBudget);
    outAbsorb = throughput;
    outExitDir = normalize(rd);
    return throughput * sampleSky(sky, rd, u.skyIntensity, glassNightSky(u), u.nightPixAngle);
}

// Trace one reflection ray off the entry surface (single bounce; other glass in the way is passed
// straight through rather than recursed into).
static float3 traceReflection(
    thread intersector<triangle_data, instancing>& isect,
    instance_acceleration_structure accel,
    float3 P, float3 Ng, float3 R, float roughness,
    constant GlassRTUniforms& u, GlassRTState st,
    texture2d<float, access::sample> sky,
    texture2d<float, access::sample> surfAtlas,
    texturecube<float, access::sample> irrCube,
    texture2d_array<float, access::sample> albedoAtlas,
    texture2d<float, access::sample> backdrop,
    texture2d<float, access::sample> sceneDepth,
    thread uint& seed)
{
    float eps = max(u.rayTMin, 1e-3);
    float3 dir = R;
    if (secondaryConeVisible(roughness, kGlassConeK))
        dir = coneSample(normalize(R), secondaryConeRad(roughness, kGlassConeK), rnd(seed), rnd(seed));
    if (dot(dir, Ng) <= 0.0) dir = R;                   // keep it above the surface
    ray r; r.origin = P + Ng * eps; r.direction = normalize(dir);
    r.min_distance = eps; r.max_distance = 1e4;
    isect.accept_any_intersection(false);
    auto res = isect.intersect(r, accel, 0x03u);
    glassStat(st, kGlassStatReflRays);
    // A reflection landing on more glass goes straight on through it, tinted, to what stands behind (Daydream
    // DH-2047). It used to return the outdoor sky, indoors too: a drinking glass on a table wore a cream outline
    // and a grey veil across its mouth, wherever its inner wall reflected its own far side.
    float3 through = float3(1.0);
    if (res.type == intersection_type::triangle && res.instance_id >= u.glassInstanceBase) {
        through = st.glassData[res.instance_id - u.glassInstanceBase].tintIor.xyz;
        r.origin += r.direction * res.distance;
        res = isect.intersect(r, accel, 0x01u);
        glassStat(st, kGlassStatReflRays);
    }
    if (res.type != intersection_type::triangle) {
        return through * sampleSky(sky, dir, u.skyIntensity, glassNightSky(u), u.nightPixAngle);
    }
    float3 hitP = r.origin + r.direction * res.distance;
    glassStat(st, kGlassStatReflShaded);
    return through * shadeOpaqueHit(isect, accel, res.instance_id, res.primitive_id,
                          res.triangle_barycentric_coord, hitP, r.direction,
                          u, st, surfAtlas, irrCube, albedoAtlas, backdrop, sceneDepth, seed, res);
}

/// What one glass pixel needs from the raster: the nearest pane's surface point (DH-1625). The fragment
/// path fills it from its stage input, the compute path from the glass surface targets.
struct GlassPixelIn {
    float3 worldPos;
    float3 worldNormal;
    uint   instanceID;   // index into `instances` (the glass instance buffer the caller bound)
    float2 pixel;        // pixel centre in the HDR composite (x + 0.5, y + 0.5)
};

/// The RT glass shade of one pixel — refraction path(s), reflection, slab Fresnel. ONE body, called by the
/// fragment pass and the compute pass, so the two cannot drift. `frontTest` runs the any-hit "is a nearer
/// glass surface in front of me" ray: the fragment path needs it; the compute path's raster already kept
/// only the nearest surface. Alpha −1 ⇒ the caller discards.
static float4 glassShadePixel(GlassPixelIn in, bool frontTest,
    constant GlassRTUniforms&        u,
    const device GlassInstance*      instances,
    instance_acceleration_structure  accel,
    const device RTInstanceData*     insts,
    const device float4*             objNormal,
    const device RTGlassData*        glassData,
    const device uint*               triCard,
    const device float4*             triUVa,
    const device float4*             triUVc,
    const device uint*               soupTriBase,
    const device float4*             surfCardRect,
    const device SurfCard*           surfCards,
    const device float2*             objUV,
    const device float2*             albedoUVScale,
    const device RTPointLight*       pointLights,
    const device RTSpotLight*        spotLights,
    const device float4*             cornerN,
    const device RTAreaLight*        areaLights,   // DH-0718; gated by meta.y
    const device float*              spotProfiles,  // DH-0540 — the spot-profile rows
    const device float*              cloudShadow,   // DH-1462 — cloud sun transmittance (dummy when off)
    device atomic_uint*              glassStats,   // DH-1625 — work census (kGlassStats variant only)
    device atomic_uint*              rcKeys,       // DH-1837 — the path lane's radiance cache (dummies when off)
    device atomic_float*             rcData,
    texture2d<float, access::sample> sky,
    texture2d<float, access::sample> surfAtlas,
    texture2d<float, access::sample> backdrop,
    texturecube<float, access::sample> irrCube,
    texture2d_array<float, access::sample> albedoAtlas,
    texture2d<float, access::sample> sceneDepth)   // DH-1837 — the scene's depth (compute path; `backdrop` again where `u.hitFromScreen` is 0)
{
    GlassInstance gi = instances[in.instanceID];
    float ior        = max(1.0, gi.tintIor.w);
    float3 tint      = gi.tintIor.xyz;
    float roughness  = saturate(gi.rdrf.x);
    float density    = max(0.0, gi.rdrf.y);
    float reflMul    = gi.rdrf.z;
    float dispersion = gi.dispersionPad.x;

    float3 N = normalize(in.worldNormal);
    float3 V = normalize(u.cameraWorldPos - in.worldPos);
    if (dot(N, V) < 0.0) N = -N;                        // face the viewer (front surface)

    GlassRTState st;
    st.sec.insts = insts;        st.sec.objNormal = objNormal;
    st.sec.layerInsts = nullptr; st.sec.layerCount = 0u;   // DH-1300 — no layer parameters at glass-pass hits
    st.sec.objUV = objUV;        st.sec.uvScale = albedoUVScale;
    st.sec.pointLights = pointLights; st.sec.spotLights = spotLights;
    st.sec.areaLights = areaLights;
    st.sec.spotProfiles = spotProfiles;   // DH-0540
    st.sec.cloudShadow = cloudShadow;     // DH-1462
    st.glassData = glassData;
    st.triCard = triCard; st.triUVa = triUVa; st.triUVc = triUVc;
    st.soupTriBase = soupTriBase; st.surfCardRect = surfCardRect; st.surfCards = surfCards;
    st.cornerN = cornerN;
    st.stats = glassStats;
    st.rcKeys = rcKeys; st.rcData = rcData;
    st.panePixel = in.pixel;
    st.paneDist = length(u.cameraWorldPos - in.worldPos);
    GlassRTState reflSt = st;                  // a reflected path is not behind the pane's own pixel
    reflSt.panePixel = float2(-1.0); reflSt.paneDist = 0.0;
    glassStat(st, kGlassStatFragments);

    intersector<triangle_data, instancing> isect;
    isect.set_triangle_cull_mode(triangle_cull_mode::none);

    // ── Only the NEAREST glass surface shades ────────────────────────────────
    // The trace below walks the whole glass volume from the entry surface, so a pixel must be
    // shaded once, from the first glass the eye meets. The pass cannot guarantee that with
    // raster state alone: it depth-tests against the opaque scene but never writes depth, and
    // back-face culling only removes surfaces facing AWAY. A hollow or nested body has a second
    // camera-facing surface behind the first — a glass block's far shell faces its cavity, i.e.
    // the camera — and that fragment, drawn later, overwrote the near one, so the trace started
    // on the far shell and the near shell's moulding never rendered (a fluted or prism block
    // looked like clear glass). One any-hit glass ray from the eye decides it, order-free and
    // without touching the scene depth the later passes read. Skipped under the soap-bubble
    // undulation, whose raster surface is displaced away from the one in the TLAS.
    if (frontTest && u.wobbleAmp <= 0.0) {
        float d = length(u.cameraWorldPos - in.worldPos);
        if (d > 2e-3) {
            ray eye; eye.origin = u.cameraWorldPos; eye.direction = -V;
            eye.min_distance = 0.0; eye.max_distance = d - 1e-3;
            isect.accept_any_intersection(true);
            auto front = isect.intersect(eye, accel, 0x02u);   // glass only
            isect.accept_any_intersection(false);
            // Alpha −1 tells the caller to discard. (`discard_fragment` does not end the invocation —
            // the lane can live on as a helper — and a discarded lane that went on to run the full RT
            // walk below faulted the GPU, so this always leaves explicitly.)
            if (front.type == intersection_type::triangle) {
                glassStat(st, kGlassStatFrontDiscard);
                return float4(0.0, 0.0, 0.0, -1.0);
            }
        }
    }

    // Per-fragment seed for the stochastic cones; varies per frame so TAA averages.
    uint seed = pcgHash(uint(in.pixel.x) + uint(in.pixel.y) * 9781u + u.frameSeed * 6151u);

    // ── Fresnel: a pane is a SLAB, not one interface ─────────────────────────
    // `Fs` is Schlick for ONE air–glass surface. A window has TWO of them, and the
    // light that gets past the front surface meets the back one on its way out —
    // some of it reflects there, comes back, partially exits toward the eye, and so
    // on. Summing that geometric series (incoherent, non-absorbing) is the standard
    // slab result:
    //
    //     R_slab = 2·Fs / (1 + Fs)
    //
    // At normal incidence on float glass that is 0.0769 rather than 0.0400 — the
    // sheen a real window carries is very nearly TWICE what a single interface
    // gives. It still goes to 1 at grazing, so the silhouette is unchanged; what
    // changes is the head-on read, which is exactly where a pane was disappearing
    // and the window was reading as an open hole.
    //
    // The complement matters just as much. The transmitted lobe below is weighted
    // `1 − R_slab` = 0.923 head-on; before this it was `1 − Fs` = 0.960, because the
    // entry surface's Fresnel was charged and the EXIT surface's never was
    // (`traceRefractionPath` refracts across the exit boundary without a
    // transmission factor). The pane was passing more light than two surfaces can.
    //
    // ASSUMPTION, stated: the series is summed with no absorption between the
    // surfaces (a = 1). Exact for clear glass; for a deeply body-tinted pane the
    // internal bounce is attenuated, so the true R_slab sits between Fs and this
    // value and we slightly over-state the sheen. Beer–Lambert still attenuates the
    // transmitted path itself inside `traceRefractionPath`, so only the second-order
    // internal bounce is idealised.
    float cosI = saturate(dot(N, V));
    float F = glassSlabFresnel(ior, cosI);

    float3 P = in.worldPos;

    // ── Refraction (with optional chromatic dispersion) ──────────────────────
    // `refrAbsorb` is the Beer–Lambert throughput of the traced path — absorption only, over
    // the TRUE path length inside the glass. Screen-space transmission parity below tints the
    // composite by exactly this, so a bronze pane absorbs like 6 mm of bronze glass and not
    // like a guessed slab. `ssAbsorbValid` is false for the paths where a single scalar
    // absorption is not meaningful (dispersion splits it three ways) or where screen space
    // cannot represent the result anyway (a frosted cone blurs what it samples).
    float3 refrAbsorb = float3(1.0);
    float3 refrExit = -V;
    GlassNextPane nextPane;
    bool ssAbsorbValid = false;
    // ONE call site for every refraction path (DH-1625). `traceRefractionPath` carries a whole shaded
    // opaque hit, and this shader is occupancy-bound: written as three call sites (dispersion R/G/B, one
    // polished path, the frosted cone loop) it was inlined five times. The paths below are exactly the
    // ones those branches traced — same IORs, same seeds, same strata, same weights.
    //  · Normal dispersion: blue bends more (higher IOR) than red. Split the IOR and trace once per
    //    primary; recombine as RGB. Three full paths — gated, so only dispersive glass pays it.
    //  · Frosted glass jitters the refraction in a cone, so a single sample is noisy (TAA cleans it
    //    when static but it shimmers under motion). Average a few stochastic paths — the count scales
    //    with roughness, so polished glass pays for exactly one. Up to 12 for a truly rough (etched)
    //    pane: a hollow glass block scatters at four boundaries in a row, and at the old cap of 4 the
    //    settled live frame — one frozen sample set, no accumulation — showed chroma speckle across the
    //    whole pane (DH-0898). Stratified entry scatter: azimuth in even slices under one per-pixel
    //    rotation, radius on a golden-ratio sequence under another — the samples tile the cone.
    bool dispersive = u.dispersionEnabled != 0u && dispersion > 1e-4;
    float spread = dispersion * 0.04 * ior;             // ±IOR offset (dispersive only)
    uint nRefr = dispersive ? 3u : secondaryConeSamples(roughness, kGlassConeK, 24.0, 12u);
    bool cone = !dispersive && nRefr > 1u;
    uint s0 = seed;
    float rotA = 0.0, rotR = 0.0;
    if (cone) { rotA = rnd(seed); rotR = rnd(seed); }
    float3 acc = float3(0.0);
    for (uint s = 0u; s < nRefr; ++s) {
        float iorS = ior;
        float2 stratum = float2(-1.0);
        if (dispersive) {
            iorS = ior + spread * (float(s) - 1.0);
            if (s == 1u) seed = s0 ^ 0x1234u;
            if (s == 2u) seed = s0 ^ 0x9abcu;
        } else if (cone) {
            stratum = float2(fract(rotR + float(s) * 0.6180340),
                             fract(rotA + (float(s) + 0.5) / float(nRefr)));
        }
        float3 pathAbsorb, pathExit;
        float3 c = traceRefractionPath(isect, accel, P, V, N, iorS, tint, density,
                                       roughness, u, st, sky, surfAtlas, irrCube, albedoAtlas, backdrop, sceneDepth, seed,
                                       pathAbsorb, pathExit, nextPane, stratum);
        if (dispersive) acc[s] = c[s];
        else acc += c;
        if (nRefr == 1u) { refrAbsorb = pathAbsorb; refrExit = pathExit; }
    }
    float3 refr = dispersive ? acc : acc / float(nRefr);
    ssAbsorbValid = !dispersive && nRefr == 1u;

    // ── Screen-space transmission parity ─────────────────────────────────────
    //
    // THE PROBLEM THIS SOLVES. `traceRefractionPath` re-derives the world behind the
    // pane with `shadeSecondarySurface`, which is a strictly poorer model than the
    // deferred kernel that shaded the SAME surfaces one pixel to the side: mean
    // albedo where there is no atlas slice, one texture tap with no anti-tiling
    // blend, no normal/roughness maps, Lambert-only local lights, no AO, and no `kd`
    // energy split. Measured on a real document, the transmitted world came out
    // **1.20× the same view with the glazing removed** — a pane brighter than the
    // hole it sits in, which is why a settled window read as a bright gap in the wall
    // instead of as glass. Real float glass transmits ~0.92.
    //
    // THE FIX. At near-normal incidence we do not have to re-derive anything. A 6 mm
    // pane displaces the transmitted ray by thickness·(1 − 1/n)·tanθ, which is far
    // under one pixel there — so the radiance arriving through the pane IS the
    // radiance already computed for the pixel behind it, sitting in the pre-glass
    // composite. Sampling it is exact, it is parity with the neighbouring deferred
    // pixels BY CONSTRUCTION rather than by matching constants, and it costs one
    // texture tap instead of a ray cast plus a full re-shade.
    //
    // WHERE IT STOPS. The displacement grows with the angle and screen space cannot
    // answer for anything off-screen or occluded, so this hands back to the ray-traced
    // path over 0.95 → 0.80 cosθ (≈18°→37° off normal). That is also where Fresnel
    // starts handing the pixel to the reflection lobe, so the seam falls where the
    // transmitted term matters least. Strongly-refracting geometry — a jewel, a
    // bubble, anything curved — spends almost none of its silhouette inside that cone,
    // so it keeps the RT path throughout and is unaffected.
    //
    // Absorption still applies: the composite is the radiance ENTERING the glass, so
    // it is attenuated by the same Beer–Lambert coefficient the traced path uses,
    // with the low head-on / rising-at-grazing path length cheap mode 2 established.
    //
    // RESTRICTED TO GLAZING THAT DOES NOT ABSORB, and that restriction is load-bearing.
    // Screen space knows the radiance arriving at the pane but not the path length through
    // it, so it cannot apply Beer–Lambert. For clear glazing that is not an approximation at
    // all — `tint = 1` makes the absorption term identically 1 — but for a body-tinted pane it
    // is the whole character of the glass. Measured, with this gate absent: bronze glazing
    // (density 80/m over a ~20 mm pane, so ≈0.55/0.42/0.34 transmission) rendered at
    // **0.99999988 of an open aperture**, and fluted at **exactly 1.0** — the pane had stopped
    // contributing anything. The transmission ladder went green on those numbers, which is
    // what an exact tie is always worth: proof the thing under test dropped out, not proof it
    // passed. Tinted, fluted and block glazing therefore keep the traced path.
    bool absorbs = density > 1e-3 && any(clamp(tint, 0.0, 1.0) < 0.999);
    if (u.ssTransmissionEnabled != 0u && ssAbsorbValid && !absorbs
        && u.viewW > 0.5 && u.viewH > 0.5) {
        // …and ONLY where the traced ray came out UNBENT. The composite is the pixel straight
        // behind the pane, which is the transmitted radiance only for a flat parallel slab (its
        // exit ray is parallel to its entry ray). Moulded glass bends the view by design: fluted
        // glazing has no body tint, so the `absorbs` gate never excluded it, and near head-on the
        // reeds' refraction was thrown away for the unbent backdrop — fluted read as clear glass.
        // 0.9990 → 0.9999 is ~2.6° → ~0.8° of deviation.
        float w = smoothstep(0.80, 0.95, cosI) * smoothstep(0.9990, 0.9999, dot(refrExit, -V));
        if (w >= 1.0) glassStat(st, kGlassStatSSReplaced);
        if (w > 0.0) {
            constexpr sampler bdSmp(filter::linear, address::clamp_to_edge);
            float2 uv = in.pixel / float2(u.viewW, u.viewH);
            // `refrAbsorb` is the traced path's own Beer–Lambert throughput over the real
            // geometric path inside this pane, so the composite is tinted by exactly the glass
            // the ray went through. A nominal thickness must NOT be substituted here: an 80 mm
            // guess against a 6 mm pane took bronze glazing from 0.80 transmission to 0.31 and
            // tripped `testSettledPaneTransmitsTheViewBehindIt` — a window you cannot see
            // through is not a window.
            refr = mix(refr, backdrop.sample(bdSmp, uv).rgb * refrAbsorb, w);
        }
    }

    // ── Reflection ───────────────────────────────────────────────────────────
    // Same roughness-scaled averaging for glossy/frosted reflection.
    float3 R = reflect(-V, N);
    float3 refl;
    {
        uint nRefl = secondaryConeSamples(roughness, kGlassConeK, 2.0, 3u);
        float3 acc = float3(0.0);
        // One path only: a frosted or dispersive pane sees no single pane behind it. ONE call site, as above.
        const bool nextOn = nRefr == 1u && nextPane.F > 0.0;
        for (uint s = 0u; s < nRefl + (nextOn ? 1u : 0u); ++s) {
            const bool nx = s >= nRefl;
            float3 one = traceReflection(isect, accel, nx ? nextPane.P : P, nx ? nextPane.N : N,
                                         nx ? reflect(nextPane.dir, nextPane.N) : R, nx ? 0.0 : roughness, u, reflSt, sky, surfAtlas, irrCube, albedoAtlas, backdrop, sceneDepth, seed);
            if (nx) refr = refr * (1.0 - nextPane.F) + nextPane.T * nextPane.F * one;
            else acc += one;
        }
        refl = acc / float(nRefl);
    }
    refl *= max(0.0, reflMul) * max(0.0001, u.reflStrength);

    // ── Fresnel blend. Refraction folds the whole background in, so the glass is
    // opaque (alpha = 1) — same contract as the old screen-space refraction
    // branch (blending the background again would double-count it). ────────────
    float3 color = mix(refr, refl, F);
    return float4(color, 1.0);
}

fragment float4 illumi_glass_rt_fs(
    GlassVSOut                       in          [[stage_in]],
    constant GlassRTUniforms&        u           [[buffer(1)]],
    const device GlassInstance*      instances   [[buffer(2)]],
    instance_acceleration_structure  accel       [[buffer(0)]],
    const device RTInstanceData*     insts       [[buffer(3)]],
    const device float4*             objNormal   [[buffer(4)]],
    const device RTGlassData*        glassData   [[buffer(5)]],
    const device uint*               triCard     [[buffer(6)]],
    const device float4*             triUVa      [[buffer(7)]],
    const device float4*             triUVc      [[buffer(8)]],
    const device uint*               soupTriBase [[buffer(9)]],
    const device float4*             surfCardRect[[buffer(10)]],
    const device SurfCard*           surfCards   [[buffer(11)]],
    const device float2*             objUV       [[buffer(12)]],
    const device float2*             albedoUVScale [[buffer(13)]],
    const device RTPointLight*       pointLights [[buffer(14)]],
    const device RTSpotLight*        spotLights  [[buffer(15)]],
    const device float4*             cornerN     [[buffer(16)]],
    const device RTAreaLight*        areaLights  [[buffer(17)]],   // DH-0718; gated by meta.y
    const device float*              spotProfiles [[buffer(18)]],  // DH-0540 — the spot-profile rows
    const device float*              cloudShadow [[buffer(19)]],   // DH-1462 — cloud sun transmittance (dummy when off)
    device atomic_uint*              glassStats  [[buffer(21)]],   // DH-1625 — work census (kGlassStats variant only)
    device atomic_uint*              rcKeys      [[buffer(22)]],   // DH-1837 — radiance cache keys (dummy when off)
    device atomic_float*             rcData      [[buffer(23)]],   //           … and rgb + count
    texture2d<float, access::sample> sky         [[texture(0)]],
    texture2d<float, access::sample> surfAtlas   [[texture(1)]],
    texture2d<float, access::sample> backdrop    [[texture(2)]],
    texturecube<float, access::sample> irrCube   [[texture(3)]],
    texture2d_array<float, access::sample> albedoAtlas [[texture(4)]],
    // The reduced-resolution trace (defocus mode 2 only; any texture otherwise, unread).
    texture2d<float, access::read>   defocusLo   [[texture(5)]])
{
    // ── Defocus trace (opt-in; mode 0 skips both branches) ───────────────────
    uint defocusMode = uint(u.defocus.x + 0.5);
    if (defocusMode == 2u && glassDefocusCoC(in.worldPos, u) >= u.defocus.z) {
        // Every glass fragment covering this pixel reads the SAME low-res texels, so the result
        // does not depend on which surface of a nested body is drawn last — no front-surface
        // ray is needed on this path.
        float4 lo = glassDefocusUpsample(defocusLo, in.clipPos.xy, u.defocus.y);
        if (lo.a > 0.0) return float4(lo.rgb, 1.0);
    } else if (defocusMode == 1u && glassDefocusCoC(in.worldPos, u) < u.defocus.w) {
        // Low-res pass: this pane point is sharp enough that the full-res pass will trace it
        // itself — write nothing (coverage 0).
        discard_fragment();
        return float4(0.0);
    }

    GlassPixelIn pin;
    pin.worldPos = in.worldPos; pin.worldNormal = in.worldNormal;
    pin.instanceID = in.instanceID; pin.pixel = in.clipPos.xy;
    float4 c = glassShadePixel(pin, true, u, instances, accel, insts, objNormal, glassData, triCard, triUVa, triUVc, soupTriBase, surfCardRect, surfCards, objUV, albedoUVScale, pointLights, spotLights, cornerN, areaLights, spotProfiles, cloudShadow, glassStats, rcKeys, rcData, sky, surfAtlas, backdrop, irrCube, albedoAtlas, backdrop);
    if (c.a < 0.0) { discard_fragment(); return float4(0.0); }
    return c;
}

// ── The compute path (DH-1625) ───────────────────────────────────────────────
// Measured on 4000 Sunset (M1, software ray traversal): the fragment pass above spent ~25 ms on ~27 k
// glass fragments — ~350 ns a reflection ray, against a few ns a ray in the compute TLAS lighting pass.
// So the raster now only finds the nearest pane per pixel (`illumi_glass_surface_fs`, depth-written into
// a copy of the scene depth: nearest wins, no any-hit ray) and `illumi_glass_rt_cs` traces it.

struct GlassSurfaceOut {
    float4 posInst [[color(0)]];   // xyz world position, w = glass instance index + 1 (0 = no glass)
    float4 normal  [[color(1)]];   // xyz interpolated world normal
};

[[early_fragment_tests]]
fragment GlassSurfaceOut illumi_glass_surface_fs(
    GlassVSOut     in        [[stage_in]],
    constant uint& groupBase [[buffer(4)]])   // this draw's first instance in the flat instance buffer
{
    GlassSurfaceOut o;
    o.posInst = float4(in.worldPos, float(groupBase + in.instanceID + 1u));
    o.normal = float4(in.worldNormal, 0.0);
    return o;
}

kernel void illumi_glass_rt_cs(
    uint2                            gid         [[thread_position_in_grid]],
    constant GlassRTUniforms&        u           [[buffer(1)]],
    const device GlassInstance*      instances   [[buffer(2)]],
    instance_acceleration_structure  accel       [[buffer(0)]],
    const device RTInstanceData*     insts       [[buffer(3)]],
    const device float4*             objNormal   [[buffer(4)]],
    const device RTGlassData*        glassData   [[buffer(5)]],
    const device uint*               triCard     [[buffer(6)]],
    const device float4*             triUVa      [[buffer(7)]],
    const device float4*             triUVc      [[buffer(8)]],
    const device uint*               soupTriBase [[buffer(9)]],
    const device float4*             surfCardRect[[buffer(10)]],
    const device SurfCard*           surfCards   [[buffer(11)]],
    const device float2*             objUV       [[buffer(12)]],
    const device float2*             albedoUVScale [[buffer(13)]],
    const device RTPointLight*       pointLights [[buffer(14)]],
    const device RTSpotLight*        spotLights  [[buffer(15)]],
    const device float4*             cornerN     [[buffer(16)]],
    const device RTAreaLight*        areaLights  [[buffer(17)]],   // DH-0718; gated by meta.y
    const device float*              spotProfiles [[buffer(18)]],  // DH-0540 — the spot-profile rows
    const device float*              cloudShadow [[buffer(19)]],   // DH-1462 — cloud sun transmittance (dummy when off)
    device atomic_uint*              glassStats  [[buffer(21)]],   // DH-1625 — work census (kGlassStats variant only)
    device atomic_uint*              rcKeys      [[buffer(22)]],   // DH-1837 — radiance cache keys (dummy when off)
    device atomic_float*             rcData      [[buffer(23)]],   //           … and rgb + count
    texture2d<float, access::sample> sky         [[texture(0)]],
    texture2d<float, access::sample> surfAtlas   [[texture(1)]],
    texture2d<float, access::sample> backdrop    [[texture(2)]],
    texturecube<float, access::sample> irrCube   [[texture(3)]],
    texture2d_array<float, access::sample> albedoAtlas [[texture(4)]],
    texture2d<float, access::read>   surfPos     [[texture(6)]],
    texture2d<float, access::read>   surfNormal  [[texture(7)]],
    texture2d<float, access::write>  hdrOut      [[texture(8)]],
    texture2d<float, access::sample> sceneDepth  [[texture(9)]])   // DH-1837 — the opaque scene's depth
{
    if (gid.x >= hdrOut.get_width() || gid.y >= hdrOut.get_height()) return;
    float4 pi = surfPos.read(gid);
    if (pi.w < 0.5) return;                              // no glass at this pixel
    GlassPixelIn pin;
    pin.worldPos = pi.xyz;
    pin.worldNormal = surfNormal.read(gid).xyz;
    pin.instanceID = uint(pi.w + 0.5) - 1u;
    pin.pixel = float2(gid) + 0.5;
    float4 c = glassShadePixel(pin, false, u, instances, accel, insts, objNormal, glassData, triCard, triUVa, triUVc, soupTriBase, surfCardRect, surfCards, objUV, albedoUVScale, pointLights, spotLights, cornerN, areaLights, spotProfiles, cloudShadow, glassStats, rcKeys, rcData, sky, surfAtlas, backdrop, irrCube, albedoAtlas, sceneDepth);
    if (c.a < 0.0) return;
    hdrOut.write(float4(c.rgb, 1.0), gid);   // the RT path returns alpha 1: it replaces what was there
}


// ── Non-RT fallback ──────────────────────────────────────────────────────────
//
// When the device has no ray-tracing hardware (or `rtGlassEnabled` is off / the
// TLAS isn't live this frame), glass falls back to single-surface Fresnel + sky
// reflection + a tinted sky refraction — the same class of look the original
// screen-space pass gave, reading the SAME `GlassInstance` currency so there is
// only one glass system. Alpha-blends (src-alpha) so the lit scene shows through
// head-on. (The RT path returns alpha 1, so the same blended pipeline renders
// both: RT replaces, fallback blends.)
fragment float4 illumi_glass_fallback_fs(
    GlassVSOut                       in        [[stage_in]],
    constant GlassRTUniforms&        u         [[buffer(1)]],
    const device GlassInstance*      instances [[buffer(2)]],
    texture2d<float, access::sample> sky       [[texture(0)]],
    texture2d<float, access::sample> backdrop  [[texture(2)]])
{
    GlassInstance gi = instances[in.instanceID];
    float ior     = max(1.0, gi.tintIor.w);
    float3 tint   = gi.tintIor.xyz;
    float reflMul = max(0.0, gi.rdrf.z);
    float3 N = normalize(in.worldNormal);
    float3 V = normalize(u.cameraWorldPos - in.worldPos);
    if (dot(N, V) < 0.0) N = -N;
    float cosI = saturate(dot(N, V));
    float f0s = (ior - 1.0) / (ior + 1.0);
    float F0 = f0s * f0s;
    float F = F0 + (1.0 - F0) * pow(1.0 - cosI, 5.0);
    float3 R = reflect(-V, N);

    // ── Cheap semi-transparent glass (no ray tracing) ────────────────────────
    // A host (Hot Dog Press #64) opts in via `cheapGlassMode` when it wants
    // "semi-transparent glass" without paying a BLAS-per-deforming-body TLAS.
    if (u.cheapGlassMode != 0u) {
        // A sharp specular glint where the eye-reflected key sun aligns — the
        // single strongest "this surface is glass" cue against a dark void. Shared
        // by both cheap modes. `reflStrength` keeps it consistent with the RT path.
        float specA = pow(saturate(dot(R, normalize(u.sunDir))), 220.0);
        float3 glint = u.sunColor * (specA * 1.6 * max(0.05, u.reflStrength));
        // Sky reflection (usually a dark void here) scaled by reflectivity, plus a
        // faint tinted Fresnel rim so the silhouette/edges read even with no sky.
        float3 refl = sampleSky(sky, R, u.skyIntensity, glassNightSky(u), u.nightPixAngle) * reflMul;
        float3 rim  = tint * (F * 0.5 + 0.04);

        if (u.cheapGlassMode == 2u && u.viewW > 0.5) {
            // SCREEN-SPACE refraction: sample the pre-glass scene behind the pane,
            // offset along the screen-projected surface normal (grows toward
            // grazing). The contents must pass through CLEAR — a frank seen through
            // the wall should keep the orange it has above the rim (the reviewer's
            // "smoked amber" failure was over-absorption). So absorption is near-
            // neutral head-on and only lightly tints toward grazing.
            float2 uv = in.clipPos.xy / float2(u.viewW, u.viewH);
            float refrPx = gi.rdrf.w;                       // per-pane px strength
            float2 dir = N.xy;                              // view-space-ish screen push
            float dl = length(dir);
            if (dl > 1e-4) dir /= dl;
            float graze = 1.0 - cosI;                       // 0 head-on … 1 grazing
            float2 off = dir * (refrPx * graze) / float2(u.viewW, u.viewH);
            float3 behind = backdrop.sample(
                sampler(filter::linear, address::clamp_to_edge), uv + off).rgb;
            // Beer–Lambert, but a LOW coefficient + short head-on path so the
            // contents read essentially clear; the tint only bites near grazing
            // (thick edge) where it reads as a cool glass rim, not a brown wash.
            float L = (0.08 + graze * 0.9) * max(0.0, gi.rdrf.y);
            float3 absorb = exp(-(1.0 - clamp(tint, 0.0, 1.0)) * L);
            float3 transmitted = behind * absorb;
            // Bright glass edges — the legibility the Fresnel mode gets for free.
            // A broad grazing specular BAR (the cylinder's bright highlight) + a
            // tinted Fresnel rim, both gated BY FRESNEL (`* Fp`) so they brighten
            // ONLY the grazing edges and never wash the contents in the body of the
            // pane (the reviewer's interior-desaturation tell). The sharp sun glint
            // is a narrow lobe, so it can stay additive without washing anything.
            float bar = pow(saturate(dot(R, normalize(u.sunDir))), 40.0);
            float3 edge = tint * (F * 0.7) + u.sunColor * (bar * 0.8 * max(0.05, u.reflStrength));
            // Keep transmission-dominant on the body (contents stay clear) but let
            // the Fresnel edge fold in strongly at grazing so the silhouette pops.
            float Fp = saturate(F * 1.3 + 0.02);
            float3 color = mix(transmitted, refl, Fp) + edge * Fp + glint;

            // ── SOAP-BUBBLE thin-film shell ─────────────────────────────────
            // OFF unless a host opts in (`thinFilmStrength > 0`) → the opaque
            // fold-in path below is the EXACT prior behaviour for every other
            // cheap-glass scene (Hot Dog Press, …). When on, the shell is a
            // TRANSMISSIVE film: the body returns a low alpha so the scene AND
            // bubbles behind it show through (real bubble centres are windows),
            // and the iridescence is SILHOUETTE-WEIGHTED so it concentrates at
            // the rim and fades to a whisper through the centre. Composited via
            // straight alpha over the back-to-front-sorted framebuffer.
            if (u.thinFilmStrength > 0.0) {
                // Film thickness over the shell: gravity DRAINAGE thins the top
                // (high N.y → thinner) + a fine swirling turbulence advected by
                // time (NOT reseeded → TAA-stable). Per-bubble scale in dispPad.y.
                float drain = mix(1.30, 0.40, saturate(N.y * 0.5 + 0.5));
                float perBubble = max(0.2, gi.dispersionPad.y);
                float3 sp = in.worldPos * 15.0
                          + float3(0.0, -u.time * 0.5, u.time * 0.18);
                float swirl = filmFbm(sp);
                float thick = u.filmThicknessNm * perBubble * drain
                            * (0.6 + 0.8 * swirl);
                float3 irid = thinFilmIridescence(thick, cosI, max(1.05, u.filmIOR));

                float coatW = pow(graze, 2.2);              // silhouette weight
                // Bright, thin, near-white Fresnel rim — a HOT LIP that brightens
                // steeply only in the last few degrees toward the silhouette (high
                // exponent), the "film catching light" cue against the dark tank.
                float rimW = pow(graze, 9.0);
                // The shell's own contribution: a faint refracted scene that bites
                // toward the rim (the lensing), the interference film (whisper in
                // the centre, strong at the rim), a sky reflection, the rim, glint.
                float3 srcRGB = behind * (F * 0.9)
                              + irid * (u.thinFilmStrength * (0.04 + coatW))
                              + refl * (0.10 + 0.5 * F)
                              + float3(1.0) * (rimW * 1.15)
                              + glint;
                float iridLum = dot(irid, float3(0.299, 0.587, 0.114));
                // Mostly TRANSPARENT in the centre (~0.05), opaque toward the rim.
                float a = saturate(0.05 + coatW * 1.25 + rimW * 1.0
                                   + specA * 0.7
                                   + iridLum * u.thinFilmStrength * 0.04);
                return float4(srcRGB, a);
            }
            return float4(color, 1.0);                       // opaque (folds scene in)
        }

        // mode 1 — SYNTHETIC: no scene read. A tinted translucent sheet (alpha-
        // blended so the bodies behind still show) + Fresnel rim + key glint. The
        // tint pushes the bodies behind toward the glass colour; the rim/glint
        // give the pane a legible surface and silhouette.
        float3 sheet = mix(tint * 0.10, refl + rim, F) + glint;
        float alpha = clamp(0.14 + F * 0.78, 0.0, 1.0) + specA * 0.6;
        return float4(sheet, clamp(alpha, 0.0, 1.0));
    }

    // ── Plain Fresnel + sky fallback (unchanged; non-RT hardware) ─────────────
    float3 refl = sampleSky(sky, R, u.skyIntensity, glassNightSky(u), u.nightPixAngle) * reflMul;
    float3 T = refract(-V, N, 1.0 / ior);
    if (dot(T, T) < 1e-8) T = R;
    float3 refr = sampleSky(sky, T, u.skyIntensity, glassNightSky(u), u.nightPixAngle) * tint;
    float3 color = mix(refr, refl, F);
    float alpha = clamp(0.22 + F * 0.72, 0.0, 1.0);   // see-through head-on, opaque at grazing
    return float4(color, alpha);
}

#include <metal_stdlib>
#include "IlluminatoramaNightSky.h"
using namespace metal;

// ── VolumetricSky.metal ──────────────────────────────────────────────────────
//
// Single equirect-projection compute kernel that renders the entire sky for a
// scene: a Rayleigh + Mie atmosphere gradient with a soft sun disk, and a
// volumetric cumulus deck raymarched through a finite altitude slab. Output is
// an RGBA16F texture in latitude–longitude layout (u = azimuth 0..2π, v =
// elevation +π/2..-π/2) that callers bind to `SCNScene.background.contents`
// and `SCNScene.lightingEnvironment.contents`.
//
// What it gives the scene
// ───────────────────────
//   • Sky:  three-band Rayleigh-ish gradient (zenith → mid-sky → horizon haze)
//           plus a Mie-like forward-scatter halo around the sun direction.
//   • Sun:  soft disk with a brighter inner core and an HDR clamp so SceneKit's
//           exposure-adaptation can drive the eye-bloom on it.
//   • Clouds: cumulus deck living between [cloudBaseY, cloudTopY] world units.
//             Density is FBM(Perlin) shaped by a Worley erosion mask and remapped
//             against a "coverage" weather field. Lit per-step by a short
//             4-sample light-march toward the sun, weighted by a dual-lobe
//             Henyey–Greenstein phase plus a "powder" term that darkens the
//             insides of clouds so the silhouette pops against the sky.
//
// Performance notes
// ─────────────────
//   • Aimed at ~1024×512 RGBA16F, ~60 cloud-march steps × 4 light steps per
//     pixel (skipped entirely when ray exits the slab without entering it, or
//     when the elevation is below the horizon — the kernel returns the
//     atmosphere only). No 3D textures: all noise is procedural hash-noise so
//     we don't ship a baked volume in the package bundle.
//   • Temporal reprojection is *not* implemented in V1. The cloud silhouette
//     is stable as long as `params.time` is the only thing changing, but
//     turning coverage / wind drives a re-march; that's expected.
//
// Coordinate conventions
// ──────────────────────
//   • World: right-handed, +Y up. Sun direction is "from the sun TO the scene"
//     (i.e. the direction sunlight travels), matching SceneKit's directional
//     light convention.
//   • Equirect uv: u = (x + 0.5) / W, v = (y + 0.5) / H. We map u → azimuth in
//     [0, 2π) and v → elevation in [+π/2, -π/2] (top of texture = looking up).
//   • Cloud world is in *the same scale as the host scene*. cloudBaseY/cloudTopY
//     are absolute world Y; horizontalScale stretches noise in XZ so a single
//     fbm period covers a believable cumulus-mass diameter.
//
// Swift mirror
// ────────────
// The `SkyUniforms` struct below must match the Swift mirror in
// VolumetricCloudRenderer.swift byte-for-byte. Pure float4 / float2 groupings
// keep the std-buffer alignment trivial; see the alignment-rule doc in
// PBDSolver.swift.

struct SkyUniforms {
    // ── Camera / framing ─────────────────────────────────────────────
    // World-space position of the viewer used as the ray origin. For an
    // at-infinity sky this barely matters, but it lets clouds drift relative
    // to a moving camera without re-binding the texture every frame.
    float4 cameraPos;            // xyz = position, w = unused

    // ── Sun ─────────────────────────────────────────────────────────
    float4 sunDir;               // xyz = direction sunlight TRAVELS (unit), w = unused
    float4 sunColor;             // xyz = HDR colour, w = disk intensity scalar

    // ── Sky gradient ────────────────────────────────────────────────
    float4 skyZenith;            // xyz = colour at the zenith, w = cloudAmbientGrey
                                 //   (0 = cloud underside lit by blue sky-ambient,
                                 //    1 = neutral overcast grey — DH-0585)
    float4 skyHorizon;           // xyz = colour at the horizon, w = haze power (1..8)
    float4 groundColor;          // xyz = colour for rays pointing down, w = horizon blend

    // ── Cloud slab geometry ─────────────────────────────────────────
    // cloudBaseY / cloudTopY define the altitude band the raymarch walks
    // through. The slab is treated as infinite in XZ.
    float4 cloudSlab;            // x = baseY, y = topY, z = horizontalScale, w = anvil

    // ── Cloud field shaping ─────────────────────────────────────────
    // x = coverage  (0 clear sky .. 1 overcast)
    // y = density   (mass multiplier on the raw FBM)
    // z = erosion   (Worley-Perlin mix, 0..1)
    // w = ambientTerm (sky-light fill on the unlit side of the cloud)
    float4 cloudShape;

    // ── Wind ─────────────────────────────────────────────────────────
    // x,y = unit direction in XZ; z = speed (units/sec); w = time (sec).
    float4 windTime;

    // ── Lighting tuning ─────────────────────────────────────────────
    // x = phase g_forward (HG, +0.2..+0.8)
    // y = phase g_back    (HG, -0.6..-0.1, summed at half weight)
    // z = light absorption (1..6 — bigger = darker cloud interiors)
    // w = powder strength (0..1)
    float4 lighting;

    // ── March budgets / burst lights ────────────────────────────────
    // x = cloudSteps (1..96), y = lightSteps (1..8). Stored as floats so the
    // Swift side can write to the same float4 with no alignment surprises.
    // z = burstLightCount — number of live entries in the BurstLight buffer
    //     bound at buffer(1) (0 = feature off; the renderer always binds at
    //     least a zeroed fallback so the pointer is never dangling).
    // w = burstLightGain — scalar on the burst in-scatter term so hosts can
    //     balance "fireworks glow in the clouds" against sun/ambient.
    float4 marchBudgets;

    // ── Night sky ────────────────────────────────────────────────────
    // moonParams: xyz = unit direction TO the moon (from scene), w = phase
    //   (0 = new moon dark, 0.5 = half, 1 = full moon).
    // nightParams: x = starBrightness (0..1), y = moonIntensity (0..1+),
    //   z = unused, w = nightBlend (0 = full day, 1 = full night — caller
    //   derives this from sunDir.y so the transition happens automatically
    //   as the sun crosses the horizon).
    float4 moonParams;
    float4 nightParams;

    // ── Atmosphere model ─────────────────────────────────────────────
    // x = mode (0 = faked three-band gradient, 1 = Nishita physical scatter)
    // y = Nishita sun-scatter intensity (unitless gain on the integral)
    // z = debug-neon background flag (>0.5 = on)
    // w = directional-moonlight gain (cloud form at night)
    float4 atmosphereParams;

    // ── Cloud detail ─────────────────────────────────────────────────
    // x = weatherScale — frequency multiplier on the large-scale weather map
    //     that decides WHERE cloud clusters form vs clear sky. 0 falls back to
    //     the legacy 0.125. Higher = smaller, more-separated cloud cells (the
    //     lever for "scattered individual clouds" vs "one continuous bed").
    // y = weatherSharp — extra contrast on the weather field so clusters have
    //     crisp edges with clear gaps between (0 = legacy linear).
    // z = fadeNear — clouds within this many metres of the camera fade out
    //     (clears foreground clutter right overhead). 0 = off.
    // w = fadeFar — clouds beyond this many metres fade out (kills the
    //     horizon pile-up an infinite slab makes at grazing angles). 0 = off.
    float4 cloudDetail;

    // ── Cloud field (world-anchored finite region) ───────────────────
    // xy = world XZ centre of the cloud region; z = inner radius (full
    // density); w = outer radius (faded to 0). Bounds the otherwise-infinite
    // slab to a finite disc around a fixed world point, so the deck reads the
    // SAME finite scattered field from every camera (a camera-relative fade
    // faded the deck out from far cameras). w = 0 disables (infinite slab).
    float4 cloudField;

    // ── Curl-noise domain warp ───────────────────────────────────────
    // Wispy distortion of the cloud field (issue #18 priority 2). Before the
    // body/erosion noise is sampled, the world position is displaced by a
    // divergence-free 2D curl-noise vector in XZ, so straight FBM mounds get
    // sheared into the swirled, torn-edged silhouette real cumulus has
    // (instead of round cotton balls). Divergence-free so it warps without
    // pumping density up/down.
    // x = curlStrength — displacement amplitude in WORLD units (0 = off).
    // y = curlScale    — frequency of the curl field (cycles per world unit;
    //                    0 falls back to a scale derived from horizontalScale).
    // z = moundMix     — weight (0..1) of a second, lower-frequency body sample
    //                    that supplies large coherent mound SHAPE over the detail
    //                    sample (0 = single-scale body, legacy/other scenes).
    // w = moundRatio   — frequency ratio of that low-freq sample (0 → 0.35).
    float4 cloudExtra;

    // ── Multiple-scattering approximation ────────────────────────────
    // x = multiScatter — strength (0..1+) of the multi-octave multiple-scatter
    //     approximation on the directional + burst lighting. 0 = single-scatter
    //     only (byte-identical to the legacy path; every non-fireworks scene).
    //     >0 adds 2 softer octaves (less extinction, flatter phase) so thick
    //     banks self-glow from a bright internal/behind source instead of
    //     reading as flat-lit shells.
    // y = celestialsInDome (>0.5 = stars/moon are baked into this equirect —
    //     the default). A host whose lighting pass evaluates the analytic
    //     night sky at SCREEN resolution (Illuminatorama's nightStarField /
    //     nightMoonDisk) sets this to 0 so the dome doesn't double-draw a
    //     blurry low-res copy underneath the crisp one. z,w reserved.
    float4 cloudExtra2;

    // ── Flat studio background (opt-in) ──────────────────────────────
    // Bypasses the ENTIRE dome (atmosphere, sun, clouds, stars/moon) with a flat,
    // direction-independent colour when enabled — see `volSkyRender`'s first branch.
    // xyz = colour (linear HDR), w = enable flag (>0.5 = on).
    float4 studioParams;

    // ── Sky grade ────────────────────────────────────────────────────
    // x = skySaturation: chroma of the physical sky about its own luma, 1 = the
    //     nishita march untouched, 0 = grey, >1 = deeper. The one lever a host has
    //     over the sky's COLOUR without re-grading the scene under it: a global
    //     saturation dial reaches the sky only through everything else (measured
    //     on Daydream's street render: the wall's blue channel collapsed to 4 before
    //     the sky got anywhere near a photograph's).
    // y = skyBlueLift: the blue channel scaled by this and the luma restored — a HUE pull toward
    //     blue. Saturation alone could not reach a photograph's sky: about its own luma the
    //     march goes cyan (red falls, blue barely rises). 1 = untouched.
    // z = cloudLightingFromAtmosphere flag (> 0.5 = the cloud march reads cloudLitSun /
    //     cloudLitAmbient, written on the GPU by `volSkyCloudLight`; skyHorizon.xyz then carries
    //     the ground ALBEDO for the bounce). w = groundFromAtmosphere flag (> 0.5 = the dome's
    //     below-horizon radiance is cloudLitGround + groundColor, not groundColor alone).
    float4 skyGrade;
    // ── Cirrus veil (Params.cirrus*) — host-owned ───────────────────────────────────────────
    // cirrusA: x = coverage (0 = off, byte-identical), y = zenith optical depth of a full fibre,
    //          z = altitude (m), w = feature frequency (noise texels per metre)
    // cirrusB: xy = streak direction (xz, unit), z = along-streak stretch, w = drift multiplier
    float4 cirrusA;
    float4 cirrusB;
    // cirrusC: x = THREADS mode (>0.5), y = flow speed, z = frequency multiplier, w = unused
    // cirrusTint: rgb multiplies the veil's radiance (white = physical), w = striation softness (0 = stock)
    float4 cirrusC;
    float4 cirrusTint;
    // ── Lava-lamp sky (Params.lavaLamp*) — host-owned ───────────────────────────────────────
    // lavaA: x = on (>0.5), y = time (s, the dome's clock), z = blob scale, w = glow (radiance)
    // lavaBG / lavaBlobA / lavaBlobB: rgb palette; lavaBG.w = speed multiplier (0 → treated as 1)
    float4 lavaA;
    float4 lavaBG;
    float4 lavaBlobA;
    float4 lavaBlobB;
    // ── Night sky (Params.nightSkyModel / moon* / star* / nightRadiance…) — host-owned ──────
    // nightSkyA: x = model (0 legacy, 1 physical), y = moon angular radius (rad),
    //            z = aureole gain, w = earthshine gain
    // nightSkyB: x = Milky Way gain, y = scintillation gain, z = night radiance (scene radiance
    //            of a magnitude-0 flux per sr), w = airglow gain
    // nightSkyC: xyz = direction the moon is lit FROM (true sun, or the effective sun that
    //            gives `moonPhase`), w = zodiacal-light gain
    // nightSkyD: world → J2000-equatorial quaternion (xyz imaginary, w real)
    float4 nightSkyA;
    float4 nightSkyB;
    float4 nightSkyC;
    float4 nightSkyD;
    // ── Multiple scattering (Params.atmosphereMultipleScattering, VZ-0159) — host-owned ─────
    // x = on (> 0.5; the kernels also need the LUT's ready flag, see `nishitaMSReady`),
    // y = ground albedo the LUT is built for, z = spectral bake (Params.atmosphereSpectral, > 0.5),
// w = unused.
    float4 msParams;
    // ── Artificial skyglow + limiting magnitude (Params.artificialSkyglow…, physical night) ──
    // x = zenith radiance of the skyglow in F0/sr (0 = off — every existing host), y = its
    // horizon-gradient exponent p, z = its colour temperature (K), w = star limiting magnitude
    // (0 = no limit).
    float4 nightSkyE;
    // ── Aerosols (Params.atmosphereAerosol) — host-owned ────────────────────────────────────
    // All zero (the default, `NishitaAerosol.builtin`) = the built-in Mie constants below
    // (kBetaM, kMieH, kMieG): the unchanged kernels read neither. The `…Aerosol` kernel variants
    // read them as the Mie medium (`NishitaMieAerosol`), in atmospheric science's own terms so any
    // sampling of the spectrum can evaluate them:
    // aerosolA: x = τ550 (vertical aerosol optical depth at 550 nm, sea level → space),
    //           y = Ångström exponent α (τ(λ) = τ550·(λ/550 nm)^−α), z = single-scattering albedo
    //           ω₀, w = Cornette–Shanks g.
    // aerosolB: w = scale height H_M (m) of the exponential profile — > 0 marks the aerosol on;
    //           xyz reserved (0).
    float4 aerosolA;
    float4 aerosolB;
    // ── Cloud lighting from the atmosphere — GPU-WRITTEN, never by the host ─────────────────
    // `volSkyCloudLight` fills these from the nishita march itself (the SAME `nishitaScatter`
    // the sky pixels use), so the deck is lit in the sky's own units. The host packs only the
    // struct PREFIX before these two, so its per-frame write never clobbers them.
    float4 cloudLitSun;      // xyz = solar irradiance at the deck base (intensity × T); the three w lanes carry the UPPER sky's mean radiance, r g b (zenith + the 43° ring - Daydream DH-1871)
    float4 cloudLitAmbient;  // xyz = mean sky + ground-bounce radiance around the deck, w = 1
    float4 cloudLitGround;   // xyz = the SKY-lit ground (albedo × mean sky radiance), w = 1
};

// The cloud kernel reads the noise volume's tile size from its own width
// (it's a cube — width == height == depth). Cheap, keeps the uniforms
// mirror simple, no new Swift-side field.

// ── Hash + noise primitives ─────────────────────────────────────────────────
//
// All inline / procedural. We avoid texture lookups so the renderer stays a
// single-kernel, single-texture-output thing without per-frame upload of a
// 3D Perlin/Worley volume.

inline uint hash3(int3 p) {
    uint h = uint(p.x * 374761393 + p.y * 668265263 + p.z * 1274126177);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

inline float hashFloat(int3 p) {
    return float(hash3(p) & 0x00FFFFFFu) / float(0x01000000u);
}

inline float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// Trilinear value noise on a unit lattice. Good enough as the low-frequency
// shaping field; we layer it into FBM below.
inline float valueNoise3(float3 p) {
    int3 i = int3(floor(p));
    float3 f = p - float3(i);
    float3 u = float3(fade(f.x), fade(f.y), fade(f.z));

    float n000 = hashFloat(i + int3(0,0,0));
    float n100 = hashFloat(i + int3(1,0,0));
    float n010 = hashFloat(i + int3(0,1,0));
    float n110 = hashFloat(i + int3(1,1,0));
    float n001 = hashFloat(i + int3(0,0,1));
    float n101 = hashFloat(i + int3(1,0,1));
    float n011 = hashFloat(i + int3(0,1,1));
    float n111 = hashFloat(i + int3(1,1,1));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// 3D Worley noise — minimum distance to a Poisson-disk-ish point set on a
// jittered lattice. Returns ~0 at cell centres, ~1 at the cell boundary. We
// use 1 - worley as an erosion mask: it punches "gaps" out of the FBM body
// where cells meet, which is what shreds dense FBM into believable cumulus
// silhouettes (Schneider/Vos style).
inline float worley3(float3 p) {
    int3 ip = int3(floor(p));
    float3 fp = p - float3(ip);
    float minD2 = 1e9f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int3 cell = ip + int3(dx, dy, dz);
                uint h = hash3(cell);
                float3 jitter = float3(
                    float((h      ) & 0xFFu),
                    float((h >> 8u) & 0xFFu),
                    float((h >> 16u) & 0xFFu)
                ) * (1.0f / 255.0f);
                float3 pt = float3(dx, dy, dz) + jitter;
                float3 d = pt - fp;
                float d2 = dot(d, d);
                minD2 = min(minD2, d2);
            }
        }
    }
    return clamp(sqrt(minD2), 0.0f, 1.0f);
}

// 4-octave FBM over valueNoise3. Returns ~[0..1].
inline float fbm4(float3 p) {
    float a = 0.5f;
    float sum = 0.0f;
    float norm = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum  += a * valueNoise3(p);
        norm += a;
        p = p * 2.02f + float3(17.0f, 13.0f, 7.0f);
        a *= 0.5f;
    }
    return sum / max(norm, 1e-5f);
}

// ── Cloud field ─────────────────────────────────────────────────────────────

// Per-altitude shaping. cumulus base is dense and flat, the top tapers into a
// rounded crown. We bias the density curve toward "fat middle, sparse top
// and bottom" with an anvil parameter that lifts the upper portion outward
// (mimicking the anvil shelf of a congestus / cumulonimbus).
inline float heightShaping(float h, float anvil) {
    // h is 0 at the base of the slab, 1 at the top.
    float bottom = smoothstep(0.0f, 0.10f, h);
    float top    = 1.0f - smoothstep(0.55f, 1.0f, h);
    float core   = bottom * top;
    // Anvil — re-add a soft shoulder near h ≈ 0.85 weighted by `anvil`.
    float shelf  = smoothstep(0.75f, 0.92f, h) * (1.0f - smoothstep(0.92f, 1.0f, h));
    return clamp(core + anvil * shelf * 0.6f, 0.0f, 1.0f);
}

// Sampler for the baked 3D noise volume bound at [[texture(1)]] in the
// main kernel. Trilinear interpolation + repeat-wrap turns the tileable
// volume into a continuous noise field in world space.
constexpr sampler volSampler(filter::linear,
                              address::repeat,
                              coord::normalized);

// "Weather map" — large-scale 2D field driving local coverage. Drives where
// clouds form vs. clear sky. A second slow FBM in XZ is the simplest version
// that still feels like rolling weather. Runs at ~1/8 the fundamental cloud
// scale so the weather field changes only over many cloud diameters.
//
// Reads from the same baked 3D noise volume the cloud body uses — sampling
// the R channel (fbm) at a slow-moving uvw acts as a 2D-ish fbm in XZ.
inline float weatherCoverage(float2 xz,
                              float hScl,
                              float baseCoverage,
                              float t,
                              float tileSize,
                              float weatherScale,
                              float weatherSharp,
                              texture3d<float, access::sample> noiseVol) {
    // weatherScale multiplies the weather-map frequency. The legacy 0.125 is
    // tuned for far-away decks (large world pos); a close, small-scale deck
    // needs a much higher value or the weather field is spatially constant
    // across the whole scene → one continuous cloud bed. 0 → legacy.
    float wScl = (weatherScale > 0.0f) ? weatherScale : 0.125f;
    float2 q = xz * hScl * wScl + float2(0.13f, 0.27f) * t * 0.020f;
    float3 uvw = float3(q.x, 0.4f, q.y) / max(tileSize, 1.0f);
    float w = noiseVol.sample(volSampler, uvw).r;
    // Decorrelated second octave (only when weatherSharp > 0 — i.e. scenes that
    // opt into the crisp broken-cumulus weather; far decks at sharp 0 are
    // unchanged). A single fbm slice has long crossing RIDGES, which from above
    // read as axis-aligned channels / an "X", not scattered cumulus. Sampling a
    // SECOND octave at a rotated + offset coord and taking the PRODUCT keeps only
    // where BOTH peak → distributed blob maxima, killing the single-ridge
    // structure. Re-normalised (×2) so the product's range still spans ~0..1.
    if (weatherSharp > 0.0f) {
        float2 qr = float2(q.x * 0.80f - q.y * 0.60f,
                           q.x * 0.60f + q.y * 0.80f) * 1.7f + float2(5.2f, 1.3f);
        float3 uvw2 = float3(qr.x, 0.72f, qr.y) / max(tileSize, 1.0f);
        float w2 = noiseVol.sample(volSampler, uvw2).r;
        w = clamp(w * w2 * 2.0f, 0.0f, 1.0f);
    }
    float cov = clamp(w + (baseCoverage - 0.5f) * 1.8f, 0.0f, 1.0f);
    // weatherSharp pushes the field toward 0/1 so cloud CLUSTERS have crisp
    // boundaries with clear sky between, instead of a soft everywhere-haze.
    if (weatherSharp > 0.0f) {
        float c = smoothstep(0.0f, 1.0f, cov);
        c = c * c * (3.0f - 2.0f * c);              // extra S-curve
        cov = mix(cov, c, saturate(weatherSharp));
    }
    return cov;
}

// Divergence-free 2D curl-noise domain warp in the XZ plane. The curl of a
// scalar potential (here a value-noise field) is perpendicular to its
// gradient, so advecting the sample position along it shears the cloud body
// into swirled, torn billows WITHOUT inflating or deflating density (curl is
// divergence-free). This is the "curl distortion" element of issue #18's
// "good clouds use low-freq shape + high-freq erosion + curl" recipe — it
// turns straight FBM mounds into the wispy, non-spherical silhouette real
// cumulus has. Returns a world-space XZ displacement (caller scales by
// strength). Cheap: 4 inline value-noise taps; only called when curl is on.
inline float2 curlWarpXZ(float3 p, float scale) {
    float3 q = float3(p.x * scale, p.y * scale * 0.5f, p.z * scale);
    const float e = 0.35f;
    // ∂/∂x and ∂/∂z of a value-noise potential (central differences).
    float nx1 = valueNoise3(q + float3(e, 0.0f, 0.0f));
    float nx0 = valueNoise3(q - float3(e, 0.0f, 0.0f));
    float nz1 = valueNoise3(q + float3(0.0f, 0.0f, e));
    float nz0 = valueNoise3(q - float3(0.0f, 0.0f, e));
    float2 grad = float2(nx1 - nx0, nz1 - nz0) / (2.0f * e);
    // Perpendicular to the gradient → divergence-free flow field.
    return float2(grad.y, -grad.x);
}

// ── Cumulus model (Params.cloudModel == .cumulus → the volSkyRenderCumulus… kernels) ─────────
//
// A real-scale cumulus deck (Schneider/Hillaire structure) over the BAND-LIMITED channels of
// the noise volume (B = Perlin-Worley body, A = Worley-fbm detail — see NoiseBake.metal). The
// legacy field above samples R/G, which are white noise at one texel per lattice cell, so the
// trilinear filter turns every threshold into axis-aligned boxes (DH-0578). Here:
//   • a WEATHER field (two rotated, non-commensurate taps of B) decides where clouds form and
//     how tall they grow, so the deck is separate clouds with blue between, not a sheet;
//   • a height PROFILE (flat-ish base, rounded crown whose height follows the weather) gives
//     each cloud a cumulus silhouette;
//   • the body is thresholded by local coverage, then its edges are eroded by the detail
//     channel — wispy near the base, billowy (inverted Worley) higher up.
// Units: cloudSlab.z = body tiles per METRE (1 / body period), cloudShape.y = extinction per
// metre at density 1 (× lighting.z × 0.4, the legacy step formula), cloudShape.z = edge
// erosion strength, cloudDetail.x = weather period relative to the body (0 → 0.37),
// cloudSlab.w = how much the weather lifts cloud tops (0 = all tops at mid-slab, 1 = towers).
inline float cumulusWeather(float2 xz, constant SkyUniforms &u,
                            texture3d<float, access::sample> noiseVol) {
    float sc = u.cloudSlab.z;
    float ws = sc * ((u.cloudDetail.x > 0.0f) ? u.cloudDetail.x : 0.37f);
    float2 w0 = xz * ws;
    float2 w1 = float2(w0.x * 0.80f - w0.y * 0.60f, w0.x * 0.60f + w0.y * 0.80f) * 1.73f
              + float2(0.37f, 0.71f);
    float a = noiseVol.sample(volSampler, float3(w0.x, 0.23f, w0.y)).b;
    float b = noiseVol.sample(volSampler, float3(w1.x, 0.61f, w1.y)).b;
    // The blend of two taps spans only ~0.57–0.78 (measured over the dome); stretch it to 0–1.
    return saturate((a * 0.6f + b * 0.4f - 0.58f) * 5.0f);
}

// `hd` (0…2) = how much screen-resolution DETAIL to carve on top (the in-view pass only — the
// dome passes 0, which the compiler folds away, so the dome kernels are unchanged): two more
// octaves of the Worley-fbm detail channel at ~4.3× and ~12.7× the billow frequency (≈ 4 m and
// ≈ 1.5 m per texel on the default 9 km body), rotated off the lattice so the tiles never line up.
// They erode by REMAP (Schneider): a cloud's thin rim is eaten into wisps and curls, its dense
// core keeps its mass. `hd` above 1 fades the finest octave in (a footprint the pixel resolves).
// DOMAIN WARP (Daydream DH-1871): two low-frequency taps of the body channel push the sample
// sideways by up to ~an eighth of the body period before anything else reads it. Unwarped, the
// weather field and the body share one lattice, and a ground camera saw it as straight smears
// and rows of similar puffs marching to the horizon; warped, outlines curl and no two clouds
// share an axis. Height-independent, so a cloud's flat base stays flat.
// Its own function (DH-1876) so a light march can take it ONCE: the offset varies over
// kilometres, the part of a march that it takes itself spans far less, and it was two of the
// six texture reads of every one of its taps.
// The warp at a WIND-FRAME point (the sculpted deck's bake evaluates there directly, DH-1893).
inline float2 cumulusWarpAt(float2 xzWind, constant SkyUniforms &u, texture3d<float, access::sample> noiseVol) {
    float sc = u.cloudSlab.z;
    // A quarter of the body frequency: the channel's finest octave is then ~500 m, so the
    // offset varies slowly and bends an outline without shearing it (at the body's own
    // frequency the fine octaves sheared every cloud into taffy streaks).
    float2 wq = xzWind * (sc * 0.23f);
    float wa = noiseVol.sample(volSampler, float3(wq.x + 0.13f, 0.37f, wq.y + 0.71f)).b;
    float wb = noiseVol.sample(volSampler, float3(wq.y + 0.59f, 0.83f, 0.29f - wq.x)).b;
    return (float2(wa, wb) - 0.62f) * (0.5f / sc);
}
inline float2 cumulusWarp(float3 pos, constant SkyUniforms &u, texture3d<float, access::sample> noiseVol) {
    float2 wind = u.windTime.xy * u.windTime.z * u.windTime.w;
    return cumulusWarpAt(pos.xz - wind, u, noiseVol);
}
inline float cumulusDensityW(float3 pos, float2 warp, constant SkyUniforms &u,
                             texture3d<float, access::sample> noiseVol, float hd);
inline float cumulusDensityHD(float3 pos, constant SkyUniforms &u,
                              texture3d<float, access::sample> noiseVol, float hd) {
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    float h = (pos.y - baseY) / max(topY - baseY, 1e-3f);
    if (h <= 0.0f || h >= 1.0f) return 0.0f;   // outside the slab: no warp taps either
    return cumulusDensityW(pos, cumulusWarp(pos, u, noiseVol), u, noiseVol, hd);
}

// ── SUN OPTICAL-DEPTH CACHE (Daydream DH-1876) ──────────────────────────────────────────────
// How much cloud lies between a point and the sun, for every point of a camera-centred box of
// the slab, computed ONCE per dome bake. A lit sample then marches only its first ~95 m itself
// (the part that shapes the surface it sits on) and reads the rest - most of its density taps
// - as one trilinear tap. Trilinear, so it is continuous in the sample position.
// The box is 48 km square (125 m voxels) by the slab's height in 32 layers; it is swept from
// the top layer down, each voxel adding one slab of cone-field density to what the voxel
// up-sun of it already holds (`volSkyCumulusSunOD`, one dispatch per layer). What it holds
// FADES with distance (e-fold kSunODReach), standing in for the march's finite reach: the
// look was tuned on a march that stopped ~1.8 km out, and at a low sun the true path to the
// slab's top is many times that.
constant float kSunODHalf = 24000.0f;   // half the box's side, metres
constant float kSunODVoxel = 125.0f;    // = 2 * kSunODHalf / 384
constant float kSunODReach = 1700.0f;
constexpr sampler sunODSampler(filter::linear, address::clamp_to_edge, coord::normalized);
inline float2 cumulusSunODCentre(constant SkyUniforms &u) {
    return floor(u.cameraPos.xz / kSunODVoxel + 0.5f) * kSunODVoxel;   // snapped: the box does not crawl
}
// Used when the sun is high enough for a top-down sweep to be a march toward it.
inline bool cumulusSunODUsable(constant SkyUniforms &u) { return -u.sunDir.y > 0.07f; }
// Optical depth (unscaled, as the light marches hold it before their final scale) from `q`
// toward the sun. `edge` = 0 inside the box … 1 at its rim (there the caller marches).
inline float cumulusSunODSample(float3 q, constant SkyUniforms &u,
                                texture3d<float, access::sample> odVol, thread float &edge) {
    float baseY = u.cloudSlab.x, thick = max(u.cloudSlab.y - u.cloudSlab.x, 1e-3f);
    float2 d = (q.xz - cumulusSunODCentre(u)) / kSunODHalf;
    edge = smoothstep(0.80f, 0.94f, max(abs(d.x), abs(d.y)));
    float h = (q.y - baseY) / thick;
    if (h >= 1.0f) return 0.0f;
    return odVol.sample(sunODSampler, float3(d * 0.5f + 0.5f, h)).r;
}
inline float cumulusDensity(float3 pos, constant SkyUniforms &u,
                            texture3d<float, access::sample> noiseVol) {
    return cumulusDensityHD(pos, u, noiseVol, 0.0f);
}
// The fields of a density sample that depend on its COLUMN only (x, z - not height): the weather
// map and the convective cell (DH-1876). With the warp they are five of a sample's texture
// reads, and a stack of samples in one column - the sky-fill probes above and below a lit
// sample - shares them.
// The weather and convective cell at a WIND-FRAME point.
inline float2 cumulusColumnAt(float2 xzWind, float2 warp, constant SkyUniforms &u,
                              texture3d<float, access::sample> noiseVol) {
    float2 pxz = xzWind + warp;
    float sc = u.cloudSlab.z;
    float weather = cumulusWeather(pxz, u, noiseVol);
    float2 cq = float2(pxz.x * 0.80f + pxz.y * 0.60f, pxz.y * 0.80f - pxz.x * 0.60f) * (sc * 0.36f)
              + float2(0.17f, 0.53f);
    float cell = saturate((noiseVol.sample(volSampler, float3(cq.x, 0.41f, cq.y)).a - 0.2f) * 1.8f);
    return float2(weather, cell);
}
inline float2 cumulusColumn(float3 pos, float2 warp, constant SkyUniforms &u,
                            texture3d<float, access::sample> noiseVol) {
    float2 wind = u.windTime.xy * u.windTime.z * u.windTime.w;
    return cumulusColumnAt(pos.xz - wind, warp, u, noiseVol);
}
inline float cumulusDensityC(float3 pos, float2 warp, float2 column, constant SkyUniforms &u,
                             texture3d<float, access::sample> noiseVol, float hd);
inline float cumulusDensityW(float3 pos, float2 warp, constant SkyUniforms &u,
                             texture3d<float, access::sample> noiseVol, float hd) {
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    float h = (pos.y - baseY) / max(topY - baseY, 1e-3f);
    if (h <= 0.0f || h >= 1.0f) return 0.0f;
    return cumulusDensityC(pos, warp, cumulusColumn(pos, warp, u, noiseVol), u, noiseVol, hd);
}
inline float cumulusDensityC(float3 pos, float2 warp, float2 column, constant SkyUniforms &u,
                             texture3d<float, access::sample> noiseVol, float hd) {
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    float h = (pos.y - baseY) / max(topY - baseY, 1e-3f);
    if (h <= 0.0f || h >= 1.0f) return 0.0f;

    float t = u.windTime.w;
    float2 wind = u.windTime.xy * u.windTime.z * t;
    float3 p = float3(pos.x - wind.x, pos.y, pos.z - wind.y);
    float sc = u.cloudSlab.z;

    p.xz += warp;

    float weather = column.x, cell = column.y;
    float cov = saturate(u.cloudShape.x);
    float lc = saturate(cov + ((weather - 0.55f) * 1.0f + (cell - 0.58f) * 1.4f)
                              * (1.0f - cov * cov) * smoothstep(0.0f, 0.15f, cov));

    if (lc <= 0.0f) return 0.0f;   // clear column: nothing below can pass the threshold (saves the billow and body reads - DH-1876)

    // Cumulus profile: a fast rise off a flat base, a rounded crown whose height grows with
    // the weather (and the tower lever), so neighbouring clouds have different tops.
    float towers = saturate(u.cloudSlab.w);
    float topH = mix(0.62f, 1.0f, saturate((weather - 0.35f) * 2.2f) * mix(0.4f, 1.0f, towers));
    topH *= mix(0.6f, 1.0f, smoothstep(0.35f, 0.85f, cell));   // each cell domes toward its centre
    topH = max(topH, mix(0.5f, 1.0f, cov * cov));    // a heavy deck fills the slab
    // MID-SCALE BILLOWS (DH-1871): the Worley fbm at ~1.5x the body frequency (cells of
    // ~300 / 150 / 75 m on the default body), inverted: high in the creases between puffs. Read
    // BEFORE the height profile because it also lifts and drops the crown (below). The lite and
    // cone fields take its mean.
    float mid = 0.42f;
    if (hd >= 0.0f && h < topH * 1.25f) {
        float3 mq = float3(p.x * 0.94f + p.z * 0.34f, p.y * 1.1f, p.z * 0.94f - p.x * 0.34f)
                  * (sc * 1.55f) + float3(0.21f, 0.47f, 0.66f);
        mid = 1.0f - saturate((noiseVol.sample(volSampler, mq).a - 0.2f) * 1.8f);
    }
    // The crown's height follows the billows: where the body is broad, the level set of the
    // profile alone is a plane, and every distant cloud was a flat-topped lens. Each puff now
    // tops out at its own height (up to ~±15 % of the slab), so a crown is a pile of domes.
    float hT = h + (mid - 0.42f) * 0.38f * smoothstep(0.10f, 0.35f, h);
    // DOME PROFILE (Daydream DH-1871): the profile falls CONTINUOUSLY from the base to the crown
    // (1 - (h/top)^2), so the threshold cuts a narrower footprint at every height: a cloud is
    // widest at its base and tallest at its centre. It was a plateau to 60 % of the crown and a
    // short cap - straight-sided slabs, and a field of them seen from the side was stacked plates.
    // A deck that fills the sky keeps the plateau (it is a sheet, not a field of domes).
    float pr = saturate(hT / max(topH, 1e-3f));
    float dome = 1.0f - pr * pr;
    float slab = 1.0f - smoothstep(topH * 0.6f, topH, hT);
    float grad = smoothstep(0.0f, 0.06f, h) * mix(dome, slab, cov * cov * cov);
    // (DH-1876) The body is at most 1, so nothing survives the threshold below unless the profile
    // alone clears it (the cone field reaches 0.28 below it): skip the body read in the clear
    // air between clouds and above their crowns - most of what a ray or a light tap crosses.
    if (grad <= 1.0f - 1.28f * lc) return 0.0f;

    // Vertical stretch 1.25 (was 2.0): at 2.0 every lobe was half as tall as it was wide — a
    // deck of pancakes whose sides, seen from the ground, were smeared ledges, not domes.
    float body = noiseVol.sample(volSampler, float3(p.x, p.y * 1.25f, p.z) * sc).b;
    body = saturate((body - 0.45f) * 2.9f);   // measured span ~0.45–0.80 → 0–1
    float base = (body * grad - (1.0f - lc)) / max(lc, 1e-3f);
    // hd ≤ −2: the CONE field — what a far light-march sample should see. A light march's long
    // tail segments (hundreds of metres) each take ONE point sample, and a point sample of a
    // thresholded field is a step: the cloud between a sample and the sun was "all there or not
    // there", so its shadow landed as a hard-edged flat tone — posterization, and the dark "eye"
    // holes. The cone field is the band-limited version a cone trace would read at that range:
    // the threshold softened into a wide ramp, no billows, no core ramp.
    if (hd <= -2.0f) return smoothstep(-0.28f, 0.55f, base) * mix(0.28f, 1.3f, smoothstep(0.0f, 0.75f, h));
    if (base <= 0.0f) return 0.0f;

    // Billows: the detail channel (Worley fbm — wispy near the base, inverted into round
    // cauliflower lobes higher up) is SUBTRACTED from the thresholded body before the core
    // ramp, so it carves the silhouette itself rather than only thinning a soft rim.
    float3 dq = float3(p.x + 13.7f, p.y * 1.5f, p.z - 7.3f) * (sc * 3.7f);
    // hd < 0: the LITE field for light-march / sky-probe taps that only need optical depth — the
    // billow tap is replaced by its mean (one texture read fewer per sample).
    float det = hd < 0.0f ? 0.45f
              : saturate((noiseVol.sample(volSampler, dq).a - 0.2f) * 1.8f);   // span ~0.2–0.75
    float detMod = mix(det, 1.0f - det, saturate(h * 4.0f));
    float eros = saturate(u.cloudShape.z);
    // The mid billows DISPLACE the surface both ways about their mean (0.42): creases cut in AND
    // turrets push out, so a cloud is a pile of distinct domes, each with its own lit and shaded
    // side, instead of one smooth blob with ripples (subtract-only at a third of this strength).
    float carved = base - (detMod - 0.2f) * eros * 0.55f - (mid - 0.42f) * eros * 0.9f * smoothstep(0.08f, 0.35f, h);
    if (carved <= 0.0f) return 0.0f;
    if (hd > 0.0f) {
        // Rotated about Y (and tilted) so neither octave shares the body's lattice axes.
        float3 q1 = float3(p.x * 0.866f - p.z * 0.5f, p.y * 1.3f, p.x * 0.5f + p.z * 0.866f)
                  * (sc * 15.9f) + float3(0.31f, 0.17f, 0.73f);
        float h1 = saturate((noiseVol.sample(volSampler, q1).a - 0.2f) * 1.8f);
        float hf = h1;
        if (hd > 1.0f) {
            float3 q2 = float3(p.x * 0.34f + p.z * 0.94f, p.y * 1.1f, -p.x * 0.94f + p.z * 0.34f)
                      * (sc * 47.0f) + float3(0.57f, 0.43f, 0.11f);
            float h2 = saturate((noiseVol.sample(volSampler, q2).a - 0.2f) * 1.8f);
            hf = mix(h1, h1 * 0.62f + h2 * 0.38f, saturate(hd - 1.0f));
        }
        // Wispy (Worley cells → threads) near the base, billowy (inverted → round lobes) above.
        hf = mix(hf, 1.0f - hf, saturate(h * 3.0f));
        float k = hf * 0.46f * saturate(hd) * mix(0.6f, 1.0f, eros);
        carved = (carved - k) / max(1.0f - k, 1e-3f);
        if (carved <= 0.0f) return 0.0f;
    }
    // The body only just clears the threshold at a cloud's rim and by ~0.2–0.4 in its core;
    // ramp that to a SOLID core over a soft rim, or every cloud is a thin veil.
    // A heavy deck keeps a wide ramp so its body still varies (thick and thin patches,
    // darker where the light march sees more cloud) instead of one uniform opaque sheet.
    // (DH-1871) The ramp is WIDE at the base and NARROW at the crown: a cumulus base is thin and
    // ragged-soft (air only just saturated), its top a hard cauliflower edge.
    float rampW = mix(mix(0.16f, 0.045f, smoothstep(0.05f, 0.55f, h)), 0.8f, cov * cov * cov);   // half the old width: a cloud edge was ~100 m of thinning haze, 50 px of blur overhead (DH-1871)
    // The LITE field (hd < 0: light-march taps past the first two, and sky probes) keeps the old
    // wide ramp. Those taps stand in for tens to hundreds of metres; against the sharp edge above
    // a single tap is "in cloud or not", and the live dome (one light sample a texel) printed
    // every cloud's shade as flat patches with hard borders - posterization (Daydream DH-1871).
    if (hd < 0.0f) rampW = max(rampW, mix(0.34f, 0.16f, smoothstep(0.05f, 0.55f, h)));
    float d = smoothstep(0.0f, rampW, carved);
    // Liquid water grows with height above the base (near-adiabatic): the base holds about a
    // quarter of what the crown does. It was a 0.55 → 1 step done by 40 % of the way up, so a
    // cloud was one density top to bottom — flat tone, no dense bright head over a thin grey foot.
    return saturate(d) * mix(0.28f, 1.3f, smoothstep(0.0f, 0.75f, h));
}

// Sample cloud density at `pos` in world space. Returns post-shaped density in
// [0..1] (further scaled by `cloudShape.y` at call sites).
inline float cloudDensity(float3 pos,
                           constant SkyUniforms &u,
                           texture3d<float, access::sample> noiseVol) {
    float baseY = u.cloudSlab.x;
    float topY  = u.cloudSlab.y;
    float hScl  = u.cloudSlab.z;
    float anvil = u.cloudSlab.w;

    float h = clamp((pos.y - baseY) / max(topY - baseY, 1e-3f), 0.0f, 1.0f);
    float heightW = heightShaping(h, anvil);
    if (heightW <= 0.0f) return 0.0f;

    // Wind advection — drift the noise lookup along the wind vector so the
    // cloud field translates over time without re-baking. `hScl` maps
    // world units → noise-space; q is the noise-space position.
    float t = u.windTime.w;
    float2 wind = u.windTime.xy * u.windTime.z * t;
    float3 posW = float3(pos.x - wind.x, pos.y, pos.z - wind.y);

    // Curl-noise domain warp (issue #18). Shear the sample position along a
    // divergence-free flow field so the FBM body reads as wispy, torn cumulus
    // rather than round mounds. Gated by curlStrength so non-fireworks scenes
    // (curl off) are byte-identical to the pre-curl field.
    float curlStrength = u.cloudExtra.x;
    if (curlStrength > 0.0f) {
        float curlScale = (u.cloudExtra.y > 0.0f) ? u.cloudExtra.y : (hScl * 0.5f);
        float2 warp = curlWarpXZ(posW, curlScale);
        posW.x += warp.x * curlStrength;
        posW.z += warp.y * curlStrength;
    }

    float3 q = posW * hScl;

    // One trilinear sample fetches both fields:
    //   R = fbm4(q)         — low-frequency cloud body
    //   G = 1 - worley(q*4) — high-frequency erosion (4× density baked in)
    float tileSize = float(noiseVol.get_width());
    float4 noise = noiseVol.sample(volSampler, q / tileSize);
    float body    = noise.r;
    float erosion = noise.g;

    // Two-scale body (issue #18 "low-freq SHAPE + high-freq erosion"): the
    // baked volume only resolves ~1/hScl m per texel, so a single sample at the
    // detail frequency reads as high-frequency SPECKLE from above rather than
    // coherent cauliflower mounds (scene-reviewer round-3). Mixing in a SECOND
    // sample at a lower frequency (cloudExtra.w × q) supplies the large mound
    // SHAPE the detail sample lacks; `moundMix` weights it mound-dominant so the
    // turrets are big and carry fine erosion, not uniform noise. Gated (mix 0 =
    // single-sample, byte-identical for every other scene).
    float moundMix = u.cloudExtra.z;
    if (moundMix > 0.0f) {
        float moundRatio = (u.cloudExtra.w > 0.0f) ? u.cloudExtra.w : 0.35f;
        float moundBody = noiseVol.sample(volSampler, (q * moundRatio) / tileSize).r;
        body = mix(body, moundBody, moundMix);
    }

    // Mix body × erosion. erosionAmt controls how aggressively the cells
    // chew through the FBM body.
    float erosionAmt = u.cloudShape.z;
    float shaped = body * mix(1.0f, erosion, erosionAmt);

    // Weather-map coverage threshold: where the large-scale weather field is
    // high, clouds form; where it's low, clear sky. This (NOT hand-placed
    // shapes) is what gives a broken cumulus deck distinct banks with gaps.
    float cov = weatherCoverage(pos.xz, hScl, u.cloudShape.x, t,
                                tileSize, u.cloudDetail.x, u.cloudDetail.y, noiseVol);
    float thresh = 1.0f - cov;
    float d = max(0.0f, shaped - thresh) / max(1.0f - thresh, 1e-3f);

    // Density-contrast curve (nightParams.z; 1 = legacy linear). γ > 1
    // crushes the mid-density fringe toward sky while leaving cores near 1 —
    // the "either dense turret or empty gap" distribution real cumulus has.
    // Without it the linear ramp yields a wide mid-gray sheet whose optical
    // depth integrates to a structureless fog wash (FireworksUltra cloud
    // review). Stored in nightParams for layout-compat: the slot was unused.
    float gamma = u.nightParams.z;
    if (gamma > 1.001f) {
        d = pow(d, gamma);
    }

    return d * heightW;
}

// ── Phase + atmosphere ──────────────────────────────────────────────────────

// Henyey–Greenstein phase function. Forward-scatter for the bright fringe
// around the sun; we sum a dual-lobe (forward + faint back) so the cloud
// doesn't go pitch-black on the shadow side.
inline float hg(float cosT, float g) {
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cosT;
    return (1.0f - g2) / (4.0f * 3.14159265f * pow(max(denom, 1e-4f), 1.5f));
}

// Multiple-scattering approximation (Wrenninge / Hillaire multi-octave). A
// single-scatter `exp(-od·absK)·phase` term makes a thick cloud read as a
// flat-lit shell: all the light terminates at the surface and the interior is
// dark. Real cumulus glows because light bounces many times inside it. We
// approximate that by summing extra octaves whose extinction FALLS (light
// reaches deeper), contribution falls, and phase FLATTENS toward isotropic —
// so deep/back-lit regions pick up a soft self-glow without a second full
// multiple-scatter solve. Octave 0 is the exact single-scatter term, so
// `strength == 0` reproduces the legacy result; `strength > 0` adds the glow.
inline float msLight(float od, float cosT, float gF, float gB,
                     float absK, float strength) {
    float lum = exp(-od * absK) * (hg(cosT, gF) + 0.5f * hg(cosT, gB));
    float att = 0.5f, scat = 0.5f * strength, ph = 0.5f;
    for (int o = 1; o < 3; ++o) {
        float phase = hg(cosT, gF * ph) + 0.5f * hg(cosT, gB * ph);
        lum += scat * exp(-od * absK * att) * phase;
        att *= 0.5f; scat *= 0.5f; ph *= 0.5f;
    }
    return lum;
}

inline float3 atmosphereColor(float3 rayDir, constant SkyUniforms &u) {
    // Three-band gradient as a function of elevation = rayDir.y in [-1, +1].
    float t = clamp(rayDir.y, -1.0f, 1.0f);
    float skyBlend = smoothstep(-0.05f, 0.85f, t);
    float3 sky = mix(u.skyHorizon.xyz, u.skyZenith.xyz, pow(skyBlend, max(0.3f, u.skyHorizon.w)));

    // Below-horizon rays fade through the ground colour. Soft transition so
    // we don't get a hard horizon line.
    float groundBlend = smoothstep(-0.30f, 0.0f, t);
    sky = mix(u.groundColor.xyz, sky, groundBlend);

    // Mie-like forward scatter — brightens the sky toward the sun.
    float cosT = clamp(dot(rayDir, -u.sunDir.xyz), -1.0f, 1.0f);
    float mie = pow(max(0.0f, cosT) , 4.0f) * 0.6f;
    sky += u.sunColor.xyz * mie * 0.25f;

    return sky;
}

// ── Nishita physical atmosphere ──────────────────────────────────────────────
//
// A *real* single-scattering atmosphere (Nishita et al. 1993, "Display of the
// Earth Taking into account Atmospheric Scattering") replacing the faked
// three-band gradient above. Ported from BenSimonds/NishitaSky's OSL shader,
// which is itself the canonical scratchapixel formulation:
//
//   - Two nested ray-marches: a PRIMARY march of the view ray through the
//     atmosphere shell, and at each primary sample a SECONDARY march toward the
//     sun to measure how much sunlight survives the trip in (transmittance).
//   - Density falls off exponentially with altitude, with separate scale
//     heights for Rayleigh (air molecules, λ⁻⁴ blue scatter) and Mie (aerosols,
//     forward-biased haze). Multiplying by the per-channel β coefficients and
//     the angular phase functions and integrating gives the sky colour.
//
// This is "option 1" from the porting plan: BAKE the whole equirect once per
// sun move. The host throttles dome re-bakes (VolumetricCloudRenderer's
// minRenderInterval), and the cost is amortised because the result is reused
// as both the visible dome and the IBL environment. Sample budgets are kept
// modest (kPrimary × kLight) since we're filling a 2048×1024 (or 4K) target.
//
// Two heavier variants were deliberately NOT taken; sketches for later.
// (Both evaluated 2026-06-07; decision = ship the baked brute-force
// march above and keep these as notes, not code.)
//
//   • OPTION 2 — evaluate scattering PER-RAY, PER-FRAME inside volSkyRender
//     instead of baking. More accurate near a moving horizon / fast sun, and
//     removes the bake-staleness entirely, but it reruns the full nested march
//     for every cloud ray every frame. At 2048×1024 × (kPrimary·kLight) exp()
//     evals that blows the per-frame budget this kernel is tuned for — only
//     worth it if the sun is animated continuously and the dome cache visibly
//     lags. Implementation: drop the bake/throttle, call nishitaScatter()
//     directly where atmosphereColor() is called in the live cloud pass.
//
//     The way to make Option 2 actually affordable is Sean O'Neil's
//     "Accurate Atmospheric Scattering" (GPU Gems 2, ch. 16):
//     https://developer.nvidia.com/gpugems/gpugems2/part-ii-shading-lighting-and-shadows/chapter-16-accurate-atmospheric-scattering
//     It's the SAME single-scatter physics as nishitaScatter() but DELETES the
//     inner sun-ray loop. O'Neil observed the normalised optical-depth-vs-
//     altitude curves all collapse onto ~exp(-4x), so the whole inner integral
//     fits one polynomial — the `scale()` function:
//         scale(c) = 0.25 * exp(-0.00287 + c*(0.459 + c*(3.83 + c*(-6.80 + c*5.25))))
//     That takes it from ~3000 ops/sample to ~60 and just 5 OUTER samples, i.e.
//     it runs live in a vtx/frag skydome shader. Caveats that kept it out:
//     `scale()` is HARDCODED to scaleHeight=0.25 and atmosphere=2.5% of planet
//     radius (change those and the fit is wrong); O'Neil DISABLES the Rayleigh
//     phase (sky too dark near 90° without multi-scatter); and it needs split
//     camera-in-atmosphere vs in-space variants for precision. It is an
//     APPROXIMATION of the march above, not more accurate than it — the title's
//     "accurate" means "vs. the old faked gradient." To adopt: add a third
//     AtmosphereModel that swaps the inner loop here for scale(), then drop the
//     bake throttle so the dome updates every frame.
//
//   • OPTION 3 — PRECOMPUTED LUTs (Bruneton 2008 / Hillaire 2020, the modern
//     SOTA; Elek is the simple variant): bake a 2D transmittance table
//     (altitude × view-zenith), a multiple-scattering table, and a per-frame
//     sky-view LUT, then the per-pixel sky is a couple of texture fetches + the
//     phase function. Faster per-pixel than O'Neil AND more accurate (it adds
//     multiple scattering, which the single-scatter march above lacks; ozone
//     absorption is already in the march). The catch: it's a whole subsystem (extra kernels, LUT
//     textures, parameterisation) for what is currently one baked dome. This is
//     the right answer if many scenes want a live, cheap, physically-correct
//     sky — revisit if Nishita becomes the default across scenes.
//
//     2026-09-27 (VZ-0159): the MULTIPLE-SCATTERING half of this now exists as an
//     OPT-IN path — `Params.atmosphereMultipleScattering`, "Nishita multiple
//     scattering" below: a transmittance LUT + an iterated multiple-scattering LUT
//     built once on the GPU, read by the same per-pixel march. This single-scatter
//     march is untouched (byte-identical) when the flag is off.
//
// Constants are SI metres. The viewer sits ~1 m above the planet surface at the
// pole so world +Y == planet "up", matching the scene's up axis.

constant float  kEarthRadius = 6360e3;   // m
constant float  kAtmosRadius = 6420e3;   // m (60 km shell)
constant float  kRayleighH   = 7994.0;   // Rayleigh scale height (m)
constant float  kMieH        = 1200.0;   // Mie scale height (m)
constant float3 kBetaR       = float3(5.8e-6, 13.5e-6, 33.1e-6); // Rayleigh β (m⁻¹)
constant float3 kChannelWavelengths = float3(680.0f, 550.0f, 440.0f);   // nm — the channels kBetaR is quoted at
constant float3 kBetaM       = float3(21e-6);                    // Mie β (m⁻¹)
constant float  kMieExtRatio = 1.1f;     // Mie extinction / scattering (single-scattering albedo 1/1.1)
constant float  kMieG        = 0.76;     // Mie anisotropy (forward bias)
// Ozone absorption β (m⁻¹), Chappuis band — pure absorption, no scattering. The
// green/red-heavy cross-section (Hillaire 2020) is what gives a real twilight its
// BLUE zenith: over the long grazing sun-ray path at sunset ozone eats the green
// and red, leaving blue. Without it a single-scatter march reads greenish/olive
// at the twilight zenith.
constant float3 kBetaO       = float3(0.650e-6, 1.881e-6, 0.085e-6);
constant float  kOzoneCenter = 25000.0;  // m — ozone layer peak altitude
constant float  kOzoneWidth  = 15000.0;  // m — tent half-width (density → 0 by ~10/40 km)
constant int    kPrimary     = 16;       // view-ray samples
constant int    kLight       = 8;        // sun-ray samples per view sample

// Ozone number-density profile, normalised 0…1 — a linear tent peaking at
// kOzoneCenter. Coarse vs. a measured profile but the right shape for the
// Chappuis-band twilight tint, and free relative to the exp() calls beside it.
inline float ozoneDensity(float h) {
    return max(0.0f, 1.0f - fabs(h - kOzoneCenter) / kOzoneWidth);
}

// Smallest positive root of |orig + t·dir|² = radius² (dir is unit), or -1 if
// the ray misses the sphere. Used for both the atmosphere shell and the planet.
inline float raySphereExit(float3 orig, float3 dir, float radius) {
    float b = dot(orig, dir);               // a == 1 (dir is unit)
    float c = dot(orig, orig) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    return -b + sqrt(disc);                  // far root (we start inside the shell)
}

// Distance to the nearest planet intersection ahead of the ray, or -1 if the
// ray clears the planet (points at or above the horizon).
inline float rayGroundHit(float3 orig, float3 dir, float radius) {
    float b = dot(orig, dir);
    float c = dot(orig, orig) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float t = -b - sqrt(disc);               // near root
    return (t > 0.0f) ? t : -1.0f;
}

// ── The aerosol (Mie) medium: built-in constants or Params.atmosphereAerosol ─────────────────
//
// Every nishita function below that touches the Mie term takes a medium `M`, so the aerosol
// control reaches the single-scatter march, both LUTs, the per-pixel multiple-scattering march,
// the cloud-lighting prepass (sun through the air, sky fill), the moonlit sky and the in-view
// pass from ONE set of numbers.
//
//   • `NishitaMieBuiltin` IS the constants above (kBetaM grey, ×1.1 extinction, kMieH, kMieG).
//     Each accessor returns exactly the expression its call site always computed, so a kernel
//     instantiated with it compiles to the same code as before the control existed — every
//     existing kernel keeps this medium and stays bit-identical (NishitaAerosolTests pins it).
//     In the parameters of `NishitaAerosol` it is τ550 = 21e-6·1.1·1200 = 0.0277, Ångström
//     α = 0 (grey), H_M = 1200 m, single-scattering albedo ω₀ = 1/1.1, g = 0.76.
//   • `NishitaMieAerosol` carries the host's aerosol from `SkyUniforms.aerosolA/B` (τ550, α, ω₀,
//     g, H_M): extinction τ550·(λ/550)^−α / H_M at sea level on an exponential profile, evaluated
//     at the channel wavelengths kBetaR is quoted at (kChannelWavelengths), scattering ω₀ × that.
//     Only the `…Aerosol` kernel variants instantiate it (a runtime switch in the shared body was
//     measured to perturb the compiled default kernel's last bits — see volSkyRenderImpl).
struct NishitaMieBuiltin {
    typedef float Coef;                                                     // grey: one β
    float  density(float h) const             { return exp(-h / kMieH); }
    Coef   scattering(float d) const          { return kBetaM.x * d; }       // σs at density d
    float3 extinction(float d) const          { return kBetaM * (kMieExtRatio * d); }  // σt at density d
    float3 extinctionOfColumn(float c) const  { return kBetaM * kMieExtRatio * c; }  // τ of a density column
    float3 scatteringOfColumn(float3 s) const { return s * kBetaM; }        // Σ (T·density) → σs units
    float  g() const                          { return kMieG; }
    // Order-2 phase renormalisation (the aerosol medium's; the built-in LUT keeps its quadrature).
    float  order2Phase(float p, float norm) const { return p; }
    bool   renormalisesOrder2() const         { return false; }
    // The aerosol medium's Mie shape tables (`msMieShape`); the built-in sky keeps its isotropic
    // Mie last bounce and re-scatter (VZ-0159).
    bool   buildsMieTable() const             { return false; }
};

struct NishitaMieAerosol {
    typedef float3 Coef;                                                    // per channel (Ångström)
    float3 betaS;   // sea-level scattering, m⁻¹
    float3 betaE;   // sea-level extinction, m⁻¹
    float  invH;    // 1 / scale height, m⁻¹
    float  gCS;     // Cornette–Shanks g
    float4 pa, pb;  // the host's parameters (SkyUniforms.aerosolA/B), to re-evaluate at other λ
    NishitaMieAerosol(float4 a, float4 b)
        : betaS(0.0f), betaE(0.0f), invH(1.0f / max(b.w, 1.0f)), gCS(clamp(a.w, -0.95f, 0.95f)), pa(a), pb(b) {
        // Ångström: τ(λ) = τ550 (λ/550)^−α; sea-level extinction τ(λ)/H on the exponential profile.
        betaE = max(a.x, 0.0f) * invH * pow(kChannelWavelengths / 550.0f, float3(-a.y));
        betaS = saturate(a.z) * betaE;
    }
    /// The same aerosol at three other wavelengths `lambda` (nm): a spectral bake's triple
    /// (`msBandMedium`). Ångström's law carries the aerosol's whole spectral dependence — ω₀ and g
    /// are grey, as `NishitaAerosol` defines them.
    NishitaMieAerosol(float4 a, float4 b, float3 lambda)
        : betaS(0.0f), betaE(0.0f), invH(1.0f / max(b.w, 1.0f)), gCS(clamp(a.w, -0.95f, 0.95f)), pa(a), pb(b) {
        betaE = max(a.x, 0.0f) * invH * pow(lambda / 550.0f, float3(-a.y));
        betaS = saturate(a.z) * betaE;
    }
    float  density(float h) const             { return exp(-h * invH); }
    Coef   scattering(float d) const          { return betaS * d; }
    float3 extinction(float d) const          { return betaE * d; }
    float3 extinctionOfColumn(float c) const  { return betaE * c; }
    float3 scatteringOfColumn(float3 s) const { return s * betaS; }
    float  g() const                          { return gCS; }
    float  order2Phase(float p, float norm) const { return p * norm; }
    bool   renormalisesOrder2() const         { return true; }
    bool   buildsMieTable() const             { return true; }
};

/// The aerosol medium's uniforms are on (the host packs zeros for the built-in aerosol).
inline bool nishitaAerosolOn(constant SkyUniforms &u) { return u.aerosolB.w > 0.0f; }

/// The single-scatter march. Its Mie terms come from the medium `m` — every expression is the
/// one the march always computed, with the medium's accessor where a Mie constant was.
template <typename M>
inline float3 nishitaScatter(float3 rayDir, float3 sunDir, float intensity, M m) {
    float3 orig = float3(0.0f, kEarthRadius + 1.0f, 0.0f); // viewer at the pole
    float3 toSun = -sunDir.xyz;                            // sunDir = travel dir

    // March only as far as the atmosphere shell, and stop early at the ground
    // so rays below the horizon don't integrate through the planet.
    float tShell = raySphereExit(orig, rayDir, kAtmosRadius);
    if (tShell <= 0.0f) return float3(0.0f);
    float tGround = rayGroundHit(orig, rayDir, kEarthRadius);
    float tMax = (tGround > 0.0f) ? min(tShell, tGround) : tShell;

    float segLen = tMax / float(kPrimary);
    float t = 0.0f;

    float3 sumR = float3(0.0f);
    float3 sumM = float3(0.0f);
    float odR = 0.0f;   // accumulated view-ray optical depth (Rayleigh)
    float odM = 0.0f;   // …(Mie)
    float odO = 0.0f;   // …(Ozone — absorption only)

    // Angular (phase) terms depend only on the view–sun angle, not position.
    float mu = dot(rayDir, toSun);
    float phaseR = 3.0f / (16.0f * 3.14159265f) * (1.0f + mu * mu);
    float gM = m.g();
    float g2 = gM * gM;
    float phaseM = 3.0f / (8.0f * 3.14159265f)
                 * ((1.0f - g2) * (1.0f + mu * mu))
                 / ((2.0f + g2) * pow(max(1.0f + g2 - 2.0f * gM * mu, 1e-4f), 1.5f));

    for (int i = 0; i < kPrimary; ++i) {
        float3 sp = orig + rayDir * (t + segLen * 0.5f);
        float h = length(sp) - kEarthRadius;
        float hr = exp(-h / kRayleighH) * segLen;
        float hm = m.density(h) * segLen;
        odR += hr;
        odM += hm;
        odO += ozoneDensity(h) * segLen;

        // Secondary march toward the sun: how much air is between this sample
        // and space. If the sun ray dives into the planet we're in shadow and
        // this sample contributes nothing.
        float tLight = raySphereExit(sp, toSun, kAtmosRadius);
        float segLenL = tLight / float(kLight);
        float tl = 0.0f;
        float odLR = 0.0f;
        float odLM = 0.0f;
        float odLO = 0.0f;
        int j = 0;
        for (; j < kLight; ++j) {
            float3 spl = sp + toSun * (tl + segLenL * 0.5f);
            float hl = length(spl) - kEarthRadius;
            if (hl < 0.0f) break;          // sun ray is occluded by the planet
            odLR += exp(-hl / kRayleighH) * segLenL;
            odLM += m.density(hl) * segLenL;
            odLO += ozoneDensity(hl) * segLenL;
            tl += segLenL;
        }

        if (j == kLight) {
            // Combined extinction along view-in + sun-out paths. Mie extinction is the medium's
            // (built-in: ×1.1 its scattering — the source's single-scattering albedo 1/1.1); ozone
            // adds pure absorption (no scattering term, so it only attenuates).
            float3 tau = kBetaR * (odR + odLR) + m.extinctionOfColumn(odM + odLM)
                       + kBetaO * (odO + odLO);
            float3 atten = exp(-tau);
            sumR += atten * hr;
            sumM += atten * hm;
        }
        t += segLen;
    }

    return intensity * (sumR * kBetaR * phaseR + m.scatteringOfColumn(sumM) * phaseM);
}

/// The single-scatter march for the AEROSOL medium (every `…Aerosol` kernel's single scatter: the
/// dome and in-view sky without multiple scattering, the moonlit sky, the deck's sky fill). Same
/// integrand and the same kPrimary × kLight samples as the built-in march above (which keeps its
/// discretisation — bit-identical), but placed so a haze layer is resolved:
///   • view and sun samples crowd toward their start (t ∝ u²) — a grazing view ray is ~900 km
///     long but its aerosol sits in the first ~30 km, where 16 uniform ~55 km segments put ONE
///     sample;
///   • each sample is attenuated by the optical depth to its midpoint (the uniform march adds the
///     whole segment first — with a dense haze in a 55 km segment that alone is several stops);
///   • the Earth's shadow is the exact sun-below-local-horizon test, not a sample dipping under.
/// Against a converged double-precision single scatter (NishitaAerosolTests), the uniform march
/// put the hazy-suburban horizon 1.5–3 stops dark and 2–3.4 stops too red at noon (urban haze:
/// −14 stops); this one is within 0.12 stop (hazy, rural; maritime 0.2 with the sun 1° up; sun
/// +40° … −3°) at the same cost. Urban haze (τ550 0.64) with a low sun stays ~0.5 stop off.
inline float3 nishitaScatter(float3 rayDir, float3 sunDir, float intensity, NishitaMieAerosol m) {
    float3 orig = float3(0.0f, kEarthRadius + 1.0f, 0.0f); // viewer at the pole
    float3 toSun = -sunDir.xyz;                            // sunDir = travel dir
    float tShell = raySphereExit(orig, rayDir, kAtmosRadius);
    if (tShell <= 0.0f) return float3(0.0f);
    float tGround = rayGroundHit(orig, rayDir, kEarthRadius);
    float tMax = (tGround > 0.0f) ? min(tShell, tGround) : tShell;

    float mu = dot(rayDir, toSun);
    float phaseR = 3.0f / (16.0f * 3.14159265f) * (1.0f + mu * mu);
    float gM = m.g();
    float g2 = gM * gM;
    float phaseM = 3.0f / (8.0f * 3.14159265f)
                 * ((1.0f - g2) * (1.0f + mu * mu))
                 / ((2.0f + g2) * pow(max(1.0f + g2 - 2.0f * gM * mu, 1e-4f), 1.5f));

    float3 od = float3(0.0f);          // view-ray columns: Rayleigh, aerosol, ozone density × m
    float3 sumR = float3(0.0f), sumM = float3(0.0f);
    float tPrev = 0.0f;
    for (int i = 0; i < kPrimary; ++i) {
        float u = float(i + 1) / float(kPrimary);
        float t = tMax * u * u;
        float seg = t - tPrev;
        float3 sp = orig + rayDir * (0.5f * (tPrev + t));
        tPrev = t;
        float r = length(sp);
        float h = r - kEarthRadius;
        float3 dens = float3(exp(-h / kRayleighH), m.density(h), ozoneDensity(h));
        float3 odAt = od + dens * (0.5f * seg);
        od += dens * seg;
        // The planet's shadow: the sun below this sample's geometric horizon.
        if (dot(sp, toSun) / r < -sqrt(max(h * (2.0f * kEarthRadius + h), 0.0f)) / r) continue;
        float tLight = raySphereExit(sp, toSun, kAtmosRadius);
        float3 odL = float3(0.0f);
        float lPrev = 0.0f;
        for (int j = 0; j < kLight; ++j) {
            float v = float(j + 1) / float(kLight);
            float tl = tLight * v * v;
            float hl = max(length(sp + toSun * (0.5f * (lPrev + tl))) - kEarthRadius, 0.0f);
            odL += float3(exp(-hl / kRayleighH), m.density(hl), ozoneDensity(hl)) * (tl - lPrev);
            lPrev = tl;
        }
        float3 tau = kBetaR * (odAt.x + odL.x) + m.extinctionOfColumn(odAt.y + odL.y)
                   + kBetaO * (odAt.z + odL.z);
        float3 atten = exp(-tau);
        sumR += atten * (dens.x * seg);
        sumM += atten * (dens.y * seg);
    }
    return intensity * (sumR * kBetaR * phaseR + m.scatteringOfColumn(sumM) * phaseM);
}

// Wrapper matching atmosphereColor()'s role: physical sky above the horizon,
// horizon haze + art-directed ground colour below it.
//
// HORIZON CONTINUITY: a ray just below the horizon ends on distant ground
// seen through hundreds of km of grazing atmosphere — to the eye that is the
// SAME haze as the horizon band above it. The raw march stops at the planet
// and returns only a thin dark in-scatter, so the old groundColor mix left a
// near-BLACK stripe in the first degrees of depression — visible as a black
// band between any finite scene floor's far edge and the sky (a 400 m floor
// from a 3 m camera leaves ~1° of sky-below-horizon exposed). Sample the
// scattering at a grazing direction instead and fade to groundColor as the
// ray steepens; the band under the horizon now continues the horizon haze.
//
// 2026-08-11 — that fix corrected the VALUE and left the band FLAT, and the
// flatness is what the exterior hero has been showing ever since: a dead level
// warm plateau, +/-1 code value over 24 px, butting the lawn with a 25-code
// one-row step (PHOTOREALISM #10). Two things were wrong and both are here.
//
//  1. The haze was read 0.004 rad ABOVE the horizon, which is a measurably
//     BRIGHTER sample than the last above-horizon pixel: the band stepped UP
//     ~5 code values crossing the horizon and then held. It is read at the
//     true horizon now. A horizontal ray never meets the planet from a viewer
//     above it (`rayGroundHit`: b = 0, c = 2R + 1 > 0, disc < 0), so elevation
//     0 still gets the full-length march the clamp was protecting — and it is
//     continuous with the pixel above it by construction.
//
//  2. Below the horizon NO atmosphere sample can continue the gradient: the
//     march hits the planet, which is precisely what produced the near-black
//     stripe. The continuation that is physical is AIRLIGHT. A ray depressed
//     by theta ends on ground at distance ~ h/theta, and what comes back is
//     the ground's own colour attenuated by exp(-d/D) with scattered air
//     making up the rest — written in the one variable a sky shader has:
//
//         groundWeight = exp(-k / theta)
//
//     Pure haze at the horizon (theta -> 0), the ground's own colour a
//     fraction of a degree down. The `smoothstep(0, 0.35)` this replaces
//     spread that transition over 20 degrees, so the first degree — the ONLY
//     part a finite ground plane ever leaves visible — was 99.6 % haze, i.e.
//     one constant. `groundColor.w` (`Params.groundBlend`) scales k: it has
//     always been DOCUMENTED as exactly this control ("how fast rays below the
//     horizon fade to ground colour") and was read by neither atmosphere.
//
// Same march, same dome bake, no extra tap: zero per-frame cost.
//
// NOT a mirror of the ray. Mirroring is the other obvious way to "un-flatten"
// the band, and on this sky it is backwards: nishita DARKENS toward the
// horizon here (the exterior hero falls 182 -> 164 over the 13 px above it),
// so a mirrored band climbs back to ~197 and meets the 125 lawn with a
// ~72-code step — three times the seam it set out to remove.
/// The sky grade: chroma about luma, then a blue lift with the luma put back. Both preserve
/// the sky's exposure, so the grade never re-meters the scene under it.
inline float3 skyGraded(float3 s, float sat, float blueLift) {
    const float3 kLuma = float3(0.2126f, 0.7152f, 0.0722f);
    float l = dot(s, kLuma);
    float3 g = max(mix(float3(l), s, sat), 0.0f);
    g.z *= max(blueLift, 0.0f);
    float l2 = dot(g, kLuma);
    return (l2 > 1e-6f) ? g * (l / l2) : g;
}

// Night SKY GLOW (physical model) — the atmosphere's own light after dark, added to the
// nishita sky: (1) the MOONLIT SKY — the same single-scatter march with the moon as the
// light, normalised so a full moon's zenith is kFullMoonSkyF0 (≈18 mag/arcsec²) in the
// night's radiance unit and scaled by the lunar phase law; (2) AIRGLOW — the ~90 km
// emission layer, brighter toward the horizon by the van Rhijn path-length factor, dimmed
// by extinction; (3) ZODIACAL LIGHT — sunlight off interplanetary dust, a cone along the
// ecliptic that fades with elongation from the (below-horizon) sun.
constant float kNishitaZenithRef = 0.010f;   // nishitaScatter zenith luminance, sun at ~50°, intensity 1

/// The night glow's NON-lunar light — AIRGLOW and ZODIACAL LIGHT (`nightSkyGlow`'s (2) and (3)),
/// shared with the multiple-scattering path, which marches the moon itself. Accumulates onto
/// `g` in the original order (moon, airglow, zodiacal) so the legacy sum is bit-for-bit the
/// same. The caller has already checked the physical model is on and `rad` / nightBlend > 0.
inline float3 nightAirglowAndZodiacal(float3 g, float3 rayDir, constant SkyUniforms &u, float rad, float sinEl) {
    float3 ext = nightExtinction(sinEl);
    float ag = u.nightSkyB.w;
    if (ag > 0.0f) {
        float cos2 = 1.0f - sinEl * sinEl;
        float vanRhijn = rsqrt(max(1.0f - 0.9723f * cos2, 1e-4f));
        g += float3(0.78f, 1.0f, 0.80f) * (ag * rad * kDarkSkyF0 * vanRhijn) * ext;
    }
    float zl = u.nightSkyC.w;
    if (zl > 0.0f) {
        float3 toSun = -normalize(u.sunDir.xyz);
        float3 pole = nightQuatRotateInverse(u.nightSkyD, float3(0.0f, -0.39777f, 0.91748f));
        float elong = acos(clamp(dot(rayDir, toSun), -1.0f, 1.0f));
        float beta = asin(clamp(dot(rayDir, pole), -1.0f, 1.0f));
        float w = 0.17f + 0.2f * elong;
        float z = 2.5f * pow(max(elong, 0.35f) / 0.7f, -2.2f) * exp(-(beta * beta) / (w * w));
        g += float3(1.0f, 0.95f, 0.85f) * (zl * rad * kDarkSkyF0 * z) * ext;
    }
    // (4) ARTIFICIAL SKYGLOW — a city's upward light scattered back down by the lower
    // atmosphere (Params.artificialSkyglow; 0 ⇒ skipped ⇒ bit-identical). Its zenith radiance is
    // the host's (an SQM reading: San Francisco ≈ 18 mag/arcsec² ≈ 2700 F0/sr, ~30× the natural
    // dark sky); toward the horizon it brightens along the longer, lower path through the lit
    // air — an empirical gradient ((1 + a)/(sin el + a))^p with a = 0.15, the host setting p from
    // its horizon/zenith ratio (all-sky surveys from inside a city: ~1–2 mag brighter at the
    // horizon). No extinction factor: the gradient is the OBSERVED one, extinction included.
    float sg = u.nightSkyE.x;
    if (sg > 0.0f) {
        const float a = 0.15f;
        float grad = pow((1.0f + a) / (max(sinEl, 0.0f) + a), max(u.nightSkyE.y, 0.0f));
        g += nightBlackbody(max(u.nightSkyE.z, 1667.0f)) * (sg * rad * grad);
    }
    return g;
}

template <typename M>
inline float3 nightSkyGlow(float3 rayDir, constant SkyUniforms &u, M m) {
    float rad = u.nightSkyB.z;
    if (u.nightSkyA.x < 0.5f || rad <= 0.0f || u.nightParams.w <= 0.0f) return float3(0.0f);
    float sinEl = max(rayDir.y, 0.0f);
    float3 g = float3(0.0f);
    if (u.nightParams.y > 0.0f) {
        float3 moonD = normalize(u.moonParams.xyz);
        float flux = nightMoonPhaseFlux(dot(normalize(u.nightSkyC.xyz), -moonD));
        // Under civil/nautical twilight the sun's own scatter is thousands of times brighter
        // than the moon's, so its march is skipped until the sun is ~6° down and cross-faded
        // in by ~10° (then the sun's march itself is skipped past 18°: never two at full cost).
        // VZ-0159: with the single-scatter sun sky already black by −7.8°, this fixed window
        // leaves the sky DIMMER than the moonlit sky between −6° and −8°; the opt-in
        // multiple-scattering path (`nishitaScatterMS`) sums the two lights instead.
        float w = smoothstep(0.10f, 0.17f, u.sunDir.y);
        if (moonD.y > -0.3f && w > 0.0f)
            g += nishitaScatter(rayDir, -moonD, 1.0f, m) * (w * kFullMoonSkyF0 * rad * flux / kNishitaZenithRef);
    }
    return nightAirglowAndZodiacal(g, rayDir, u, rad, sinEl);
}

// ── Nishita multiple scattering (opt-in: Params.atmosphereMultipleScattering, VZ-0159) ────────
//
// The single-scatter march above leaves out the light the air scatters more than once. By day
// that is ~30 % of the blue zenith; in twilight it is the whole story: away from the sun the
// sky is lit by sunlight scattered first in the still-sunlit upper air, which is what keeps
// blue hour BLUE and luminous through nautical twilight. Single scatter alone reddens and then
// goes exactly black once the shell above the viewer is in the Earth's shadow (−7.8° for a
// 60 km shell), and prints the anti-solar sky a flat black under the Belt of Venus.
//
// Production approach (Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique", EGSR), built from the SAME constants as the march above — kBetaR/M/O,
// the scale heights, the ozone tent, the planet radius — with three measured corrections:
//
//   • TRANSMITTANCE LUT τ(r, μ) (256 × 64, Bruneton's mapping), the per-sample sun-ray march
//     replaced by one lookup + an ANALYTIC planet-shadow test.
//   • MULTIPLE-SCATTERING LUT Ψ(h, μs) (64 cos-sun-zenith × 32 altitudes): the mean radiance of
//     every order ≥ 2 arriving at a point, per unit solar irradiance. Hillaire's LUT is order 2
//     × a LOCAL geometric series 1/(1 − f_ms). Against a brute-force path-traced reference
//     (NishitaMultipleScatteringTests) that local series is what fails in deep twilight: the
//     order-2 field grows by decades with altitude there, so the 3rd order at the ground comes
//     from the sunlit air ABOVE it, not from its own neighbourhood (at −12° the anti-solar
//     horizon's orders ≥ 3 are 8× its 2nd order in blue; Hillaire's LUT was 1.6–3.6 stops dark
//     and red there). So orders 2…5 are iterated NON-LOCALLY — order n+1 integrates Ψₙ looked
//     up at every point along every direction — with the local geometric tail only past 5.
//   • The first scatter (order 2) uses the true Rayleigh + Mie phase, not isotropic; and the
//     field's QUADRUPOLE is stored beside Ψ so the last scatter toward the camera uses the exact
//     Rayleigh phase (P0 + ½P2: forward/back-scatter 1.5×, 90° 0.75× — isotropic was the rest of
//     Hillaire's error). The built-in medium's Mie last scatter stays isotropic (a lobe cannot
//     hold the bimodal twilight field; measured best). The aerosol medium (NishitaMieAerosol,
//     where haze makes Mie matter) instead reads the field's Mie SHAPE from tables built from the
//     field's own directions — for the last scatter and for the re-scatter of orders ≥ 3
//     (msMieShape): within 0.15 stop of the reference at τ550 0.2–0.4, sun +79° … −6°.
//   • The atmosphere top is 100 km on this path (kMSAtmosRadius): the 60 km shell's shadow
//     height passes its top at −7.8°, a 100 km top at −10.1° — twilight that the real mesosphere
//     does produce. The 60–100 km air is 0.06 % of the column: the day sky does not see it.
//
// Result vs the double-precision reference (orders 1…6, same atmosphere, sun +10° … −15°):
// zenith within ±0.06 stops, the VZ-0159 window (30° up, 90° from the sun) within 0.09, the
// anti-solar horizon within 0.41 — see docs/illuminatorama/nishita-multiple-scattering.md.
//
// The LUTs live in the SkyUniforms BUFFER, after the struct (`VolumetricCloudRenderer`
// allocates it; offsets below): every kernel that binds the uniforms — the dome, the IBL,
// `volSkyCloudLight`, Illuminatorama's in-view pass — reaches them without new host wiring,
// and they are built once, on the GPU, in the first command buffer after the flag turns on
// (and again only if the ground albedo changes). The build writes the header's ready flag
// last; a kernel that sees the flag on but no ready LUT (a frame in flight across the switch)
// falls back to the single-scatter sky.

constant constexpr float kMSAtmosRadius   = 6460e3f;  // m — 100 km top on this path
constant constexpr int   kMSTransW        = 256;      // transmittance LUT: x_μ …
constant constexpr int   kMSTransH        = 64;       // … × x_r (Bruneton), node-aligned
constant constexpr int   kMSTransSteps    = 40;
constant constexpr int   kMSLutW          = 64;       // Ψ LUT: cos(sun zenith) −1…1 …
constant constexpr int   kMSLutH          = 32;       // … × altitude kMSHeightOffset…100 km
constant constexpr float kMSHeightOffset  = 1.0f;     // m — the viewer's altitude
constant constexpr int   kMSLastOrder     = 5;        // orders 2…5 non-local, then the tail
constant constexpr int   kMSDirAz         = 8;        // directions per texel: 8 azimuths over the
constant constexpr int   kMSDirEl         = 16;       //   mirror half-circle × 16 bands in sin(el)
constant constexpr float kMSDirWarp       = 2.0f;     //   packed toward the horizon (z = u|u|)
constant constexpr int   kMSDirThreads    = 64;       // threads per texel in the order kernel
constant constexpr int   kMSStepsOrder2   = 40;
constant constexpr int   kMSStepsHigher   = 32;
constant constexpr int   kMSViewSteps     = 32;       // per-pixel march (quadratic spacing)

// LUT region, in float4s from its base (mirrored by `VolumetricCloudRenderer.atmosphereLUT*`).
constant constexpr int kMSLutTexels = kMSLutW * kMSLutH;
constant constexpr int kLUTHeader   = 0;   // x = ready, y = albedo, z = zenith ref (sun 50°, E 1), w = length
constant constexpr int kLUTTrans    = 1;                                    // xyz = optical depth
constant constexpr int kLUTMS       = kLUTTrans + kMSTransW * kMSTransH;    // 2 per texel: (ln Ψ.rgb, Q_uu), (Q_ss, Q_us, 0, 0)
constant constexpr int kLUTLnPsiA   = kLUTMS + 2 * kMSLutTexels;            // build scratch: ln Ψₙ (ping) …
constant constexpr int kLUTLnPsiB   = kLUTLnPsiA + kMSLutTexels;            // … (pong)
constant constexpr int kLUTAccA     = kLUTLnPsiB + kMSLutTexels;            // Σ Ψₙ.rgb, Σ Q_uu
constant constexpr int kLUTAccB     = kLUTAccA + kMSLutTexels;              // Σ Q_ss, Σ Q_us
constant constexpr int kLUTAccF     = kLUTAccB + kMSLutTexels;              // f_ms.rgb of the last order
constant constexpr int kLUTLength   = kLUTAccF + kMSLutTexels;
// The aerosol medium's Mie shape tables (`msMieShape`), after the built-in region: per Ψ column
// (64 cos-sun-zenith) × every other Ψ row (16 altitudes), the field's Mie-weighted radiance over
// its mean, ĵ(v) = ∫p(v·ω)L(ω)dω / Ψ, toward kJEl × kJAz view directions — rgb as half4 (ĵ is a
// ratio, O(0.01…100)), two per float4 — 1.15 MB each. Two tables, ping-ponged by the order
// passes (each reads the running shape of the orders before it for its own re-scatter while it
// writes its own); the last order leaves the final one in A.
constant constexpr int kJH          = kMSLutH / 2;
constant constexpr int kJEl         = 14;     // view elevation: sin(el) = u|u|, u node-aligned −1…1
constant constexpr int kJAz         = 10;     // view azimuth from the sun's: 0…180°, node-aligned
constant constexpr int kJViews      = kJEl * kJAz;
constant constexpr int kJSize       = kMSLutW * kJH * kJViews / 2;   // float4s per table
constant constexpr int kLUTJ        = kLUTLength;          // A: odd orders, then the final table
constant constexpr int kLUTJB       = kLUTJ + kJSize;      // B: even orders
constant constexpr int kLUTLengthAerosol = kLUTJB + kJSize;
static_assert((kMSLastOrder & 1) == 1, "the last order must write the Mie shape to table A");
static_assert((kJViews & 1) == 0, "two half4 views per float4");

inline device const half4* msJTable(device const float4* lut, int base) {
    return reinterpret_cast<device const half4*>(lut + base);
}
inline device half4* msJTableW(device float4* lut, int base) {
    return reinterpret_cast<device half4*>(lut + base);
}
inline half4 msJPack(float3 j) { return half4(half3(clamp(j, float3(0.0f), float3(65504.0f))), 0.0h); }

// ── Spectral bake (opt-in: Params.atmosphereSpectral → msParams.z; fix for the magenta twilight) ──
//
// The march above evaluates β at ONE wavelength per channel (680 / 550 / 440 nm) and writes the
// result straight to linear sRGB. That is exact only while the spectrum is smooth across each
// primary's band — and at twilight it is not: the sun's light has crossed ~40 air masses of the
// ozone layer, whose Chappuis band peaks near 600 nm, INSIDE the sRGB red primary's response,
// where the 680 nm sample sees a third of its absorption (β_O red/green = 0.35 at the samples,
// ≥ 1 averaged over the red primary). Green is then over-absorbed relative to red and the
// twilight sky prints mauve. Measured against an offline spectral reference (same atmosphere,
// single scatter, 380–720 nm at 10 nm, CIE 1931 → sRGB, sun white-balanced; scratchpad
// sky/r3/spectral.py): sun −4.2°, 90° from it, 30° up — 3 wavelengths (1.00, 0.55, 0.93)
// magenta, spectral (0.47, 0.60, 1.00) blue; sun 48°: within 4 % per channel.
//
// With the flag the SAME march runs at 12 wavelengths (380–720 nm in 28.3 nm bins, four triples:
// the LUTs the render reads exist once per triple) and each triple's radiance is converted to
// linear sRGB by a 3×3 of its bins' ∫ CIE 1931 CMF × solar spectrum (Bruneton's table),
// white-balanced so the sun above the atmosphere is (1, 1, 1) — the 3-wavelength path's
// convention, so `atmosphereIntensity` keeps its meaning. β_R = 1.24062e-6 · λ[µm]⁻⁴ (the kBetaR
// fit), β_O = Bruneton's ozone cross section (bin mean) × 300 DU in the same 15 km tent. 12
// samples match the 35-sample reference within 1–4 % in channel ratios from sun +48° to −7°.
//
// The aerosol takes part at the same wavelengths: the built-in Mie medium is grey (the same β at
// every λ); the host's aerosol (`NishitaMieAerosol`) is re-evaluated per triple at the bin
// centres through its Ångström law (`msBandMedium`) — so its extinction and scattering, its
// transmittance and multiple-scattering LUTs and its Mie shape table are all per wavelength,
// exactly as the 3-wavelength path evaluates it at 680 / 550 / 440 nm.
constant constexpr int kSpecBands = 4;
constant float3 kSpecLambda[kSpecBands] = {                        // nm — the bins' centres
    float3(394.1667f, 422.5f, 450.8333f), float3(479.1667f, 507.5f, 535.8333f),
    float3(564.1667f, 592.5f, 620.8333f), float3(649.1667f, 677.5f, 705.8333f) };
constant float3 kSpecBetaR[kSpecBands] = {
    float3(5.1395e-05, 3.8934e-05, 3.0031e-05),   // 394, 422, 451 nm
    float3(2.3534e-05, 1.8702e-05, 1.5049e-05),   // 479, 507, 536
    float3(1.2246e-05, 1.0067e-05, 8.3510e-06),   // 564, 592, 621
    float3(6.9858e-06, 5.8885e-06, 4.9984e-06) }; // 649, 677, 706
constant float3 kSpecBetaO[kSpecBands] = {
    float3(6.1616e-09, 3.5641e-08, 1.3872e-07),
    float3(3.8442e-07, 8.7885e-07, 1.5668e-06),
    float3(2.2978e-06, 2.5305e-06, 2.0039e-06),
    float3(1.2356e-06, 6.8961e-07, 3.7334e-07) };
// Column i = the linear-sRGB contribution of the band's i-th wavelength per unit (white-balanced)
// spectral radiance; the 12 columns sum to (1, 1, 1).
constant float3x3 kSpecToRGB[kSpecBands] = {
    float3x3(float3(0.001131, -0.001320, 0.012759), float3(0.030220, -0.031001, 0.236923), float3(0.035871, -0.051016, 0.548737)),
    float3x3(float3(-0.077427, 0.056624, 0.286298), float3(-0.183751, 0.237692, 0.032761), float3(-0.160448, 0.405376, -0.038132)),
    float3x3(float3(0.170906, 0.326844, -0.044765), float3(0.506805, 0.100838, -0.024563), float3(0.468394, -0.025277, -0.007598)),
    float3x3(float3(0.179585, -0.018066, -0.001843), float3(0.027025, -0.001122, -0.000481), float3(0.001689, 0.000429, -0.000094)) };
// Band 0 lives in the region above, at the legacy offsets. Bands 1…3 each add only the tables the
// render reads — transmittance, Ψ (+ quadrupole) and the aerosol's final Mie shape (A) — after
// it; the build's scratch (ln Ψₙ ping-pong, the accumulators, Mie shape B) is shared, the bands
// being built one after another (each stage is its own encoder on one command buffer).
constant constexpr int kLUTSpecTrans    = 0;                                    // within a band
constant constexpr int kLUTSpecMS       = kLUTSpecTrans + kMSTransW * kMSTransH;
constant constexpr int kLUTSpecJ        = kLUTSpecMS + 2 * kMSLutTexels;
constant constexpr int kLUTSpecBandSize = kLUTSpecJ + kJSize;
constant constexpr int kLUTSpecExtra    = kLUTLengthAerosol;                    // band 1's base
constant constexpr int kLUTRegionLength = kLUTSpecExtra + (kSpecBands - 1) * kLUTSpecBandSize;

/// The scattering coefficients, wavelengths and per-band table offsets a march or build uses: the
/// legacy 3-wavelength set (a non-spectral build: exactly the original constants and offsets) or
/// spectral triple `b`.
struct MSBand {
    float3 bR, bO;    // Rayleigh scattering, ozone absorption (m⁻¹)
    float3 lambda;    // nm
    int trans, ms, j; // table offsets: transmittance, Ψ, Mie shape A
    bool spectral;
};
inline MSBand msBand(int b, bool spectral) {
    MSBand m;
    if (spectral) { m.bR = kSpecBetaR[b]; m.bO = kSpecBetaO[b]; m.lambda = kSpecLambda[b]; }
    else          { m.bR = kBetaR;        m.bO = kBetaO;        m.lambda = kChannelWavelengths; }
    m.spectral = spectral;
    if (spectral && b > 0) {
        int o = kLUTSpecExtra + (b - 1) * kLUTSpecBandSize;
        m.trans = o + kLUTSpecTrans; m.ms = o + kLUTSpecMS; m.j = o + kLUTSpecJ;
    } else {
        m.trans = kLUTTrans; m.ms = kLUTMS; m.j = kLUTJ;
    }
    return m;
}
inline bool msSpectral(constant SkyUniforms &u) { return u.msParams.z > 0.5f; }
/// The Mie medium at a band's wavelengths: the built-in aerosol is grey; the host's is re-evaluated
/// through its Ångström law — and returned untouched off the spectral path (bit-identical).
inline NishitaMieBuiltin msBandMedium(NishitaMieBuiltin m, MSBand bd) { return m; }
inline NishitaMieAerosol msBandMedium(NishitaMieAerosol m, MSBand bd) {
    return bd.spectral ? NishitaMieAerosol(m.pa, m.pb, bd.lambda) : m;
}

inline float msRayleighPhase(float mu) { return 3.0f / (16.0f * M_PI_F) * (1.0f + mu * mu); }
template <typename M>
inline float msMiePhase(M m, float mu) {
    float gM = m.g();
    float g2 = gM * gM;
    return 3.0f / (8.0f * M_PI_F) * ((1.0f - g2) * (1.0f + mu * mu))
         / ((2.0f + g2) * pow(max(1.0f + g2 - 2.0f * gM * mu, 1e-4f), 1.5f));
}

/// ∫₀^dt e^(−σt·s) ds per channel — (1 − e^(−x))/σt, with its series where x is too small for
/// float (at 60–100 km, where deep twilight's light is scattered, x ~ 1e-6 per segment).
inline float3 msSegmentIntegral(float3 sT, float dt, float3 Tseg) {
    float3 x = sT * dt;
    return select((1.0f - Tseg) / max(sT, float3(1e-30f)), dt * (1.0f - 0.5f * x), x < 1e-3f);
}

/// Distance from radius r along zenith-cosine μ to the 100 km top, cancellation-free.
inline float msDistToTop(float r, float mu) {
    float rmu = r * mu;
    float c = (kMSAtmosRadius - r) * (kMSAtmosRadius + r);
    float sq = sqrt(max(rmu * rmu + c, 0.0f));
    return (rmu > 0.0f) ? c / (rmu + sq) : sq - rmu;
}

/// Optical depth to the top from (r, μ) — bilinear in the transmittance LUT (rays that clear
/// the planet only; `msSunTransmittance` tests the shadow first).
inline float3 msOpticalDepth(device const float4* lut, float r, float mu, int trans) {
    const float Hh = sqrt((kMSAtmosRadius - kEarthRadius) * (kMSAtmosRadius + kEarthRadius));
    float h = max(r - kEarthRadius, 0.0f);
    float rho = sqrt(h * (r + kEarthRadius));
    float d = msDistToTop(r, mu);
    float dmin = kMSAtmosRadius - r, dmax = rho + Hh;
    float fx = ((dmax > dmin) ? saturate((d - dmin) / (dmax - dmin)) : 0.0f) * float(kMSTransW - 1);
    float fy = saturate(rho / Hh) * float(kMSTransH - 1);
    int ix = min(int(fx), kMSTransW - 2), iy = min(int(fy), kMSTransH - 2);
    float ax = fx - float(ix), ay = fy - float(iy);
    device const float4* t = lut + trans + iy * kMSTransW + ix;
    return mix(mix(t[0].xyz, t[1].xyz, ax), mix(t[kMSTransW].xyz, t[kMSTransW + 1].xyz, ax), ay);
}

/// Direct light (sun or moon) reaching radius r where the light's zenith cosine is μ: 0 when
/// the ray toward it meets the planet (the Earth's shadow), else exp(−τ).
inline float3 msSunTransmittance(device const float4* lut, float r, float mu, int trans = kLUTTrans) {
    if (mu < 0.0f && r * sqrt(max(1.0f - mu * mu, 0.0f)) < kEarthRadius) return float3(0.0f);
    return exp(-msOpticalDepth(lut, min(r, kMSAtmosRadius), mu, trans));
}

/// The Ψ LUT's altitude axis, per medium. Built in: linear from 1 m to 100 km (3.2 km a row —
/// the built-in 1.2 km aerosol is a small part of the field). Aerosol: quadratic (row n at
/// 100 km·(n/31)²: 0.1, 0.4, 0.9, 1.7, 2.6 km …), so a hazy boundary layer — where the field
/// changes most, lit from above and dimmed by the haze itself — spans five rows instead of none.
inline float msLutAltitudeFraction(NishitaMieBuiltin m, float h) {
    return saturate((h - kMSHeightOffset) / (kMSAtmosRadius - kEarthRadius - kMSHeightOffset));
}
inline float msLutAltitudeFraction(NishitaMieAerosol m, float h) {
    return sqrt(saturate((h - kMSHeightOffset) / (kMSAtmosRadius - kEarthRadius - kMSHeightOffset)));
}
/// The transmittance LUT's march, per medium: the built-in 40 steps, and 4× that for an aerosol —
/// a 1.5 km haze layer on a 6° sun path is crossed in the first ~15 km of ~600, where 40 midpoint
/// steps miss 5 % of its optical depth (τ ≈ 3.8 at τ550 0.4: +0.27 stops of direct sun); 160 keep
/// it under 0.5 %.
inline int msTransmittanceSteps(NishitaMieBuiltin m) { return kMSTransSteps; }
inline int msTransmittanceSteps(NishitaMieAerosol m) { return 4 * kMSTransSteps; }

inline float msLutRowAltitude(NishitaMieBuiltin m, uint row) {
    return kMSHeightOffset + (kMSAtmosRadius - kEarthRadius - kMSHeightOffset) * float(row) / float(kMSLutH - 1);
}
inline float msLutRowAltitude(NishitaMieAerosol m, uint row) {
    float y = float(row) / float(kMSLutH - 1);
    return kMSHeightOffset + (kMSAtmosRadius - kEarthRadius - kMSHeightOffset) * (y * y);
}

template <typename M>
inline float2 msLutCoord(M m, float h, float mus) {
    return float2((clamp(mus, -1.0f, 1.0f) + 1.0f) * 0.5f * float(kMSLutW - 1),
                  msLutAltitudeFraction(m, h)
                  * float(kMSLutH - 1));
}

/// ln Ψ from one of the build's scratch tables (log-bilinear: Ψ falls by decades per texel near
/// the terminator, which linear interpolation would overshoot).
template <typename M>
inline float3 msScratchPsi(M m, device const float4* lut, int base, float h, float mus) {
    float2 f = msLutCoord(m, h, mus);
    int ix = min(int(f.x), kMSLutW - 2), iy = min(int(f.y), kMSLutH - 2);
    float ax = f.x - float(ix), ay = f.y - float(iy);
    device const float4* t = lut + base + iy * kMSLutW + ix;
    return exp(mix(mix(t[0].xyz, t[1].xyz, ax), mix(t[kMSLutW].xyz, t[kMSLutW + 1].xyz, ax), ay));
}

struct MSField {
    float3 psi;   // mean incoming radiance of orders ≥ 2 per unit irradiance
    float3 q;     // its quadrupole (Q_uu, Q_ss, Q_us) in the local (up, sun-horizontal) frame
};
template <typename M>
inline MSField msField(M m, device const float4* lut, float h, float mus, int msBase = kLUTMS) {
    float2 f = msLutCoord(m, h, mus);
    int ix = min(int(f.x), kMSLutW - 2), iy = min(int(f.y), kMSLutH - 2);
    float ax = f.x - float(ix), ay = f.y - float(iy);
    device const float4* t = lut + msBase + 2 * (iy * kMSLutW + ix);
    const int row = 2 * kMSLutW;
    float4 a = mix(mix(t[0], t[2], ax), mix(t[row], t[row + 2], ax), ay);
    float4 b = mix(mix(t[1], t[3], ax), mix(t[row + 1], t[row + 3], ax), ay);
    MSField field;
    field.psi = exp(a.xyz);
    field.q = float3(a.w, b.x, b.y);
    return field;
}

/// The LUTs are usable: the host turned the path on AND the build has run (header ready).
inline bool nishitaMSReady(constant SkyUniforms &u, device const float4* lut, bool lutBound) {
    return u.msParams.x > 0.5f && lutBound && lut[kLUTHeader].x > 0.5f;
}

/// The Mie table's view direction (j, k) in a texel's local frame: x = toward the sun's azimuth,
/// y = up, z = across (the field is mirror-symmetric in z).
inline float3 msJView(int j, int k) {
    float u = -1.0f + 2.0f * float(j) / float(kJEl - 1);
    float z = u * abs(u);
    float phi = M_PI_F * float(k) / float(kJAz - 1);
    float r = sqrt(max(1.0f - z * z, 0.0f));
    return float3(r * cos(phi), z, r * sin(phi));
}

/// The Mie LAST bounce of the multiply-scattered field toward a viewer looking along v (local
/// components vu = up, vs = toward the sun's azimuth, vb² = across): σM·Ψ·ĵ(v), ĵ = the field's
/// Mie-weighted radiance over its mean — read from the shape table the aerosol medium builds from
/// the field's own 256 directions per texel (4-D bilinear: sun zenith, altitude, view elevation
/// and azimuth — `msMieShape`). The built-in sky keeps its isotropic Mie bounce (ĵ ≡ 1).
///
/// Why a table: with haze the field near the ground is concentrated toward the bright sunward sky
/// (the aureole by day, the twilight arch after sunset), and aerosol scatters it FORWARD — into a
/// viewer looking at that sky, 5–20× the isotropic share. Against the path-traced reference
/// (NishitaAerosolTests), an isotropic bounce left the sunward sky 0.5–0.9 stops dark; the
/// field's dipole + quadrupole (l ≤ 2) still 0.3–0.7 at twilight, the arch being narrower than
/// l ≤ 2 can hold; the table on the last bounce alone 0.2–0.4 — the rest was the orders ≥ 3
/// re-scattering isotropically (`msMieRescatter` now reads the same tables). Both: within 0.15.
inline float msMieFieldScatter(NishitaMieBuiltin m, float sM, device const float4* lut, float h, float mus,
                               float vu, float vs, float vb2, int jBase) {
    return sM;
}
inline float3 msMieShape(NishitaMieAerosol m, device const float4* lut, int base, float h, float mus,
                         float vu, float vs, float vb2) {
    float fm = clamp((clamp(mus, -1.0f, 1.0f) + 1.0f) * 0.5f * float(kMSLutW - 1), 0.0f, float(kMSLutW - 1));
    float fh = clamp(msLutAltitudeFraction(m, h) * float(kMSLutH - 1) * 0.5f, 0.0f, float(kJH - 1));
    float uj = sign(vu) * sqrt(abs(vu));
    float fj = clamp((uj + 1.0f) * 0.5f * float(kJEl - 1), 0.0f, float(kJEl - 1));
    float fk = clamp(atan2(sqrt(max(vb2, 0.0f)), vs) / M_PI_F * float(kJAz - 1), 0.0f, float(kJAz - 1));
    int im = min(int(fm), kMSLutW - 2), ih = min(int(fh), kJH - 2), ij = min(int(fj), kJEl - 2), ik = min(int(fk), kJAz - 2);
    float am = fm - float(im), ah = fh - float(ih), aj = fj - float(ij), ak = fk - float(ik);
    float3 j = float3(0.0f);
    for (int c = 0; c < 4; ++c) {
        int dm = c & 1, dh = c >> 1;
        float wc = (dm ? am : 1.0f - am) * (dh ? ah : 1.0f - ah);
        device const half4* t = msJTable(lut, base) + ((ih + dh) * kMSLutW + (im + dm)) * kJViews + ij * kJAz + ik;
        float3 v = mix(mix(float3(t[0].xyz), float3(t[1].xyz), ak),
                       mix(float3(t[kJAz].xyz), float3(t[kJAz + 1].xyz), ak), aj);
        j += wc * v;
    }
    return max(j, float3(0.0f));
}
inline float3 msMieFieldScatter(NishitaMieAerosol m, float3 sM, device const float4* lut, float h, float mus,
                                float vu, float vs, float vb2, int jBase) {
    // Only where the aerosol is: above ~5 scale heights (density < 1 %: under 1 % of the column,
    // whose field is the lit air below it) the isotropic bounce, blended over a factor of 2 in
    // density — half the per-pixel lookups, no measurable change against the reference.
    float wj = smoothstep(0.005f, 0.01f, m.density(h));
    if (wj <= 0.0f) return sM;
    return sM * mix(float3(1.0f), msMieShape(m, lut, jBase, h, mus, vu, vs, vb2), wj);
}

/// Orders ≥ 3, the re-scatter at a point p (up p/r, sun cosine μs) of an order ray looking along
/// w: the built-in medium scatters Ψₙ₋₁ isotropically (σM); the aerosol medium through the Mie
/// shape of the orders before (table `base`) — the forward lobe that carries the bright sunward
/// field on toward a viewer looking into it, which an isotropic re-scatter spreads over the sphere.
/// (Order 3 reads order 2's own shape; orders 4–5 the running shape of 2…n−1 — the exact
/// per-order shapes, in a third table, measured no closer to the reference.)
inline float msMieRescatter(NishitaMieBuiltin m, float sM, device const float4* lut, int base, float3 p,
                            float r, float h, float mus, float3 w, float3 s) {
    return sM;
}
inline float3 msMieRescatter(NishitaMieAerosol m, float3 sM, device const float4* lut, int base, float3 p,
                             float r, float h, float mus, float3 w, float3 s) {
    float3 up = p / r;
    float3 sh = s - up * mus;
    float shl = length(sh);
    sh = (shl > 1e-6f) ? sh / shl : float3(0.0f);
    float vu = dot(w, up), vs = dot(w, sh);
    return sM * msMieShape(m, lut, base, h, mus, vu, vs, max(1.0f - vu * vu - vs * vs, 0.0f));
}

/// In-scattered radiance toward the camera (per unit irradiance of the light toward `toL`) at a
/// march sample: the single scatter with the true phase, planet-shadowed; plus orders ≥ 2 —
/// Rayleigh through its exact P0 + ½P2 phase against the field's quadrupole, Mie isotropic
/// (built-in medium) or through the field's Mie shape (aerosol medium).
/// `M` = the Mie medium (grey `float` coefficients built in; per-channel `float3` aerosol, whose Mie
/// last bounce reads the field's own angular distribution: `msMieFieldScatter`). `bd` = the band
/// whose tables it reads.
template <typename M>
inline float3 msInscatter(device const float4* lut, float3 p, float r, float h, float3 v, float3 toL,
                          float3 sR, typename M::Coef sM, float pR, float pM, M m, MSBand bd) {
    float3 up = p / r;
    float mus = dot(up, toL);
    float3 Tl = msSunTransmittance(lut, r, mus, bd.trans);
    MSField f = msField(m, lut, h, mus, bd.ms);
    float3 sh = toL - up * mus;
    float shl = length(sh);
    sh = (shl > 1e-6f) ? sh / shl : float3(0.0f);
    float vu = dot(v, up), vs = dot(v, sh);
    float vb2 = max(1.0f - vu * vu - vs * vs, 0.0f);
    float vqv = f.q.x * vu * vu + f.q.y * vs * vs - (f.q.x + f.q.y) * vb2 + 2.0f * f.q.z * vu * vs;
    float jr = max(1.0f + 0.5f * vqv, 0.0f);
    return (sR * pR + sM * pM) * Tl + f.psi * (sR * jr + msMieFieldScatter(m, sM, lut, h, mus, vu, vs, vb2, bd.j));
}

/// The multiply-scattered sky along `rayDir` from the viewer (1 m up at the pole): ONE march for
/// the sun AND the moon — each light's single scatter + orders ≥ 2 — so the two sum as light
/// does (no cross-fade window, no dip at the hand-off). `moonI` = 0 skips the moon's lookups.
/// `m` = the Mie medium the LUTs were built with, at `bd`'s wavelengths (`msBandMedium`).
template <typename M>
inline float3 nishitaScatterMSBand(float3 rayDir, float3 toSun, float sunI, float3 toMoon, float moonI,
                                   device const float4* lut, M m, MSBand bd) {
    float3 orig = float3(0.0f, kEarthRadius + kMSHeightOffset, 0.0f);
    float tTop = raySphereExit(orig, rayDir, kMSAtmosRadius);
    if (tTop <= 0.0f) return float3(0.0f);
    float tGround = rayGroundHit(orig, rayDir, kEarthRadius);
    float tMax = (tGround > 0.0f) ? min(tTop, tGround) : tTop;
    float muS = dot(rayDir, toSun), muM = dot(rayDir, toMoon);
    float pRS = msRayleighPhase(muS), pMS = msMiePhase(m, muS);
    float pRM = msRayleighPhase(muM), pMM = msMiePhase(m, muM);
    float3 T = float3(1.0f);
    float3 L = float3(0.0f);
    float tPrev = 0.0f;
    for (int i = 0; i < kMSViewSteps; ++i) {
        // Quadratic spacing: fine near the viewer, where the air (and the Mie haze) is densest.
        float a = float(i + 1) / float(kMSViewSteps);
        float t = tMax * a * a;
        float dt = t - tPrev;
        float3 p = orig + rayDir * (tPrev + 0.5f * dt);
        float r = length(p);
        float h = r - kEarthRadius;
        float dM = m.density(h);
        float3 sR = bd.bR * exp(-h / kRayleighH);
        typename M::Coef sM = m.scattering(dM);
        float3 sT = sR + m.extinction(dM) + bd.bO * ozoneDensity(h);
        float3 Tseg = exp(-sT * dt);
        float3 w = T * msSegmentIntegral(sT, dt, Tseg);
        float3 S = sunI * msInscatter(lut, p, r, h, rayDir, toSun, sR, sM, pRS, pMS, m, bd);
        if (moonI > 0.0f) S += moonI * msInscatter(lut, p, r, h, rayDir, toMoon, sR, sM, pRM, pMM, m, bd);
        L += w * S;
        T *= Tseg;
        tPrev = t;
    }
    return L;
}

/// `nishitaScatterMSBand` in linear sRGB: the legacy 3-wavelength march, or (spectral) the four
/// triples — each with the medium at its own wavelengths — converted through their CMF matrices.
template <typename M>
inline float3 nishitaScatterMS(float3 rayDir, float3 toSun, float sunI, float3 toMoon, float moonI,
                               device const float4* lut, M m, bool spectral = false) {
    if (!spectral) return nishitaScatterMSBand(rayDir, toSun, sunI, toMoon, moonI, lut, m, msBand(0, false));
    float3 s = float3(0.0f);
    for (int b = 0; b < kSpecBands; ++b) {
        MSBand bd = msBand(b, true);
        s += kSpecToRGB[b] * nishitaScatterMSBand(rayDir, toSun, sunI, toMoon, moonI, lut, msBandMedium(m, bd), bd);
    }
    return max(s, 0.0f);
}
/// Direct light's transmittance in linear sRGB (the sun's colour through the air).
inline float3 msSunTransmittanceRGB(device const float4* lut, float r, float mu, bool spectral) {
    if (!spectral) return msSunTransmittance(lut, r, mu);
    float3 t = float3(0.0f);
    for (int b = 0; b < kSpecBands; ++b) t += kSpecToRGB[b] * msSunTransmittance(lut, r, mu, msBand(b, true).trans);
    return max(t, 0.0f);
}
/// Luma of the multiply-scattered field Ψ at (h, μs), in linear sRGB.
template <typename M>
inline float msFieldPsiLuma(M m, device const float4* lut, float h, float mus, bool spectral) {
    const float3 kLuma = float3(0.2126f, 0.7152f, 0.0722f);
    if (!spectral) return dot(msField(m, lut, h, mus).psi, kLuma);
    float3 p = float3(0.0f);
    for (int b = 0; b < kSpecBands; ++b) p += kSpecToRGB[b] * msField(m, lut, h, mus, msBand(b, true).ms).psi;
    return dot(p, kLuma);
}

/// The moonlit sky's irradiance in the sky's units: calibrated like `nightSkyGlow` (a full moon
/// ~50° up gives kFullMoonSkyF0 at the zenith), against THIS sky's zenith reference. 0 when the
/// moon is down, the physical night model is off — or where the moonlit sky is below 1e-4 of
/// the sunlit one (its mean multiply-scattered radiance at the ground as the yardstick for both
/// lights), so daytime pays nothing for it and its entry is an unmeasurable 0.01 %.
template <typename M>
inline float nishitaMSMoonIntensity(constant SkyUniforms &u, device const float4* lut, float sunI,
                                    thread float3 &toMoon, M m) {
    toMoon = normalize(u.moonParams.xyz);
    float rad = u.nightSkyB.z;
    if (u.nightSkyA.x < 0.5f || rad <= 0.0f || u.nightParams.y <= 0.0f || toMoon.y <= -0.3f) return 0.0f;
    float flux = nightMoonPhaseFlux(dot(normalize(u.nightSkyC.xyz), -toMoon));
    float moonI = kFullMoonSkyF0 * rad * flux / max(lut[kLUTHeader].z, 1e-30f);
    const bool spectral = msSpectral(u);
    float gS = msFieldPsiLuma(m, lut, kMSHeightOffset, -u.sunDir.y, spectral) * sunI;
    float gM = msFieldPsiLuma(m, lut, kMSHeightOffset, toMoon.y, spectral) * moonI;
    return (gM > 1e-4f * gS) ? moonI : 0.0f;
}

/// `nishitaAtmosphereColor` with multiple scattering: the same structure (sky above the
/// horizon; horizon haze + airlight handover to the ground below it; the same grade), the
/// march replaced by `nishitaScatterMS` with the moon summed in and the night glow's
/// non-lunar light (airglow, zodiacal) added as before.
template <typename M>
inline float3 nishitaAtmosphereColorMS(float3 rayDir, constant SkyUniforms &u, device const float4* lut, M m) {
    float intensity = max(0.0f, u.atmosphereParams.y);
    float3 toSun = -u.sunDir.xyz;
    float3 toMoon;
    float moonI = nishitaMSMoonIntensity(u, lut, intensity, toMoon, m);
    float rad = u.nightSkyB.z;
    bool glow = u.nightSkyA.x > 0.5f && rad > 0.0f && u.nightParams.w > 0.0f;
    float3 d = rayDir;
    if (rayDir.y < 0.0f) {
        float2 hxz = float2(rayDir.x, rayDir.z);
        float hlen = length(hxz);
        d = (hlen > 1e-5f) ? float3(hxz.x / hlen, 0.0f, hxz.y / hlen) : float3(1.0f, 0.0f, 0.0f);
    }
    float3 s = nishitaScatterMS(d, toSun, intensity, toMoon, moonI, lut, m, msSpectral(u));
    if (glow) s = nightAirglowAndZodiacal(s, d, u, rad, max(d.y, 0.0f));
    s = skyGraded(s, u.skyGrade.x, u.skyGrade.y);
    if (rayDir.y >= 0.0f) return s;
    const float kAirlightTheta = 0.0035f;
    float theta = max(-rayDir.y, 1e-6f);
    float ground = exp(-(kAirlightTheta / max(u.groundColor.w, 0.05f)) / theta);
    float3 groundRad = u.groundColor.xyz
                     + ((u.skyGrade.w > 0.5f) ? u.cloudLitGround.xyz : float3(0.0f));
    return mix(s, groundRad, ground);
}

// ── LUT build (once per renderer; again only when the ground albedo or the aerosol changes) ─
// Encoded by `VolumetricCloudRenderer` into the first command buffer that needs it, in order:
// volSkyTransmittanceLUT → volSkyMultiScatterOrder (orders 2…kMSLastOrder) →
// volSkyMultiScatterFinalize → volSkyMultiScatterReady. `lut` is the region's base. With an
// aerosol (`Params.atmosphereAerosol` ≠ built-in) the `…Aerosol` twins build the same tables
// through that medium; its two float4s (SkyUniforms.aerosolA/B) arrive at buffer(2). Every stage
// takes `bp` at buffer(1): x = order, y = ground albedo, z = band, w = spectral — a spectral build
// runs transmittance → orders → finalize once per band (`msBand`), then one ready pass.

template <typename M>
inline void volSkyTransmittanceLUTImpl(device float4* lut, uint2 gid, M m, MSBand bd) {
    if (gid.x >= uint(kMSTransW) || gid.y >= uint(kMSTransH)) return;
    const float Hh = sqrt((kMSAtmosRadius - kEarthRadius) * (kMSAtmosRadius + kEarthRadius));
    float rho = Hh * float(gid.y) / float(kMSTransH - 1);
    float r = sqrt(rho * rho + kEarthRadius * kEarthRadius);
    float dmin = kMSAtmosRadius - r, dmax = rho + Hh;
    float d = dmin + float(gid.x) / float(kMSTransW - 1) * (dmax - dmin);
    float mu = (d <= 0.0f) ? 1.0f : clamp((Hh * Hh - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f);
    float3 o = float3(0.0f, r, 0.0f);
    float3 dir = float3(sqrt(max(1.0f - mu * mu, 0.0f)), mu, 0.0f);
    float dt = d / float(msTransmittanceSteps(m));
    float3 od = float3(0.0f);
    for (int i = 0; i < msTransmittanceSteps(m); ++i) {
        float h = length(o + dir * ((float(i) + 0.5f) * dt)) - kEarthRadius;
        od += bd.bR * exp(-h / kRayleighH) + m.extinction(m.density(h)) + bd.bO * ozoneDensity(h);
    }
    lut[bd.trans + int(gid.y) * kMSTransW + int(gid.x)] = float4(od * dt, 0.0f);
}

kernel void volSkyTransmittanceLUT(device float4* lut [[buffer(0)]],
                                   constant float4 &bp [[buffer(1)]],   // z = band, w = spectral
                                   uint2 gid [[thread_position_in_grid]]) {
    const MSBand bd = msBand(int(bp.z + 0.5f), bp.w > 0.5f);
    volSkyTransmittanceLUTImpl(lut, gid, NishitaMieBuiltin(), bd);
}

kernel void volSkyTransmittanceLUTAerosol(device float4* lut [[buffer(0)]],
                                          constant float4 &bp [[buffer(1)]],   // z = band, w = spectral
                                          constant float4* aerosol [[buffer(2)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    const MSBand bd = msBand(int(bp.z + 0.5f), bp.w > 0.5f);
    // Two instantiations, not a runtime-selected medium: a selected λ would turn the constant
    // kChannelWavelengths / 550 into runtime arithmetic and move the non-spectral LUT's last bits.
    if (bd.spectral) volSkyTransmittanceLUTImpl(lut, gid, NishitaMieAerosol(aerosol[0], aerosol[1], bd.lambda), bd);
    else             volSkyTransmittanceLUTImpl(lut, gid, NishitaMieAerosol(aerosol[0], aerosol[1]), bd);
}

/// One direction of an order pass from x: order 2 = the TRUE-phase single scatter of the light
/// toward `s` arriving at x (planet-shadowed at every sample) + its direct reflection off the
/// ground; order n > 2 = ∫ T σs Ψₙ₋₁ (isotropic re-scatter; the aerosol medium's Mie part through
/// the field's Mie shape, table `jReadBase` — msMieRescatter) + the ground under Ψₙ₋₁. `F` = the
/// local transfer ∫ T σs (Hillaire's f_ms), for the tail. `mieNorm` renormalises the order-2 Mie
/// phase over the direction set (aerosol medium only — see volSkyMultiScatterOrderImpl). `m` is
/// at `bd`'s wavelengths.
template <typename M>
inline void msOrderRay(device const float4* lut, float3 x, float3 w, float3 s, int order, float albedo,
                       int readBase, thread float3 &L, thread float3 &F, M m, float mieNorm, int jReadBase,
                       MSBand bd) {
    L = float3(0.0f);
    F = float3(0.0f);
    float tTop = raySphereExit(x, w, kMSAtmosRadius);
    float tG = rayGroundHit(x, w, kEarthRadius);
    bool hit = tG > 0.0f;
    float tEnd = hit ? tG : max(tTop, 0.0f);
    int steps = (order == 2) ? kMSStepsOrder2 : kMSStepsHigher;
    float cy = dot(s, w);   // sunlight (travelling −s) turned toward x (travelling −w)
    float pR = msRayleighPhase(cy), pM = m.order2Phase(msMiePhase(m, cy), mieNorm);
    float3 T = float3(1.0f);
    float tPrev = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float a = float(i + 1) / float(steps);
        float t = tEnd * a * a;
        float dt = t - tPrev;
        float3 p = x + w * (tPrev + 0.5f * dt);
        float r = length(p);
        float h = r - kEarthRadius;
        float dM = m.density(h);
        float3 sR = bd.bR * exp(-h / kRayleighH);
        typename M::Coef sM = m.scattering(dM);
        float3 sT = sR + m.extinction(dM) + bd.bO * ozoneDensity(h);
        float3 Tseg = exp(-sT * dt);
        float3 wgt = T * msSegmentIntegral(sT, dt, Tseg);
        float mus = dot(p, s) / r;
        if (order == 2) L += wgt * (sR * pR + sM * pM) * msSunTransmittance(lut, r, mus, bd.trans);
        else            L += wgt * (sR + msMieRescatter(m, sM, lut, jReadBase, p, r, h, mus, w, s))
                              * msScratchPsi(m, lut, readBase, h, mus);
        F += wgt * (sR + sM);
        T *= Tseg;
        tPrev = t;
    }
    if (hit && albedo > 0.0f) {
        float3 n = normalize(x + w * tEnd);
        float cs = dot(n, s);
        if (order == 2) {
            if (cs > 0.0f) L += T * (albedo / M_PI_F) * cs
                              * msSunTransmittance(lut, kEarthRadius + kMSHeightOffset, cs, bd.trans);
        } else {
            L += T * albedo * msScratchPsi(m, lut, readBase, kMSHeightOffset, cs);   // E = πΨ, L = aE/π
        }
    }
}

/// One scattering order for every Ψ texel: one threadgroup per texel, kMSDirThreads threads
/// over the kMSDirAz × kMSDirEl directions (the field is mirror-symmetric about the plane of
/// the local up and the sun, so φ covers half a turn at double weight). Writes ln Ψₙ to the
/// scratch the next order reads, and accumulates Ψₙ and its quadrupole into the totals.
/// `bp.x` = order, `bp.y` = ground albedo, `bp.z` = band, `bp.w` = spectral (a band's own tables
/// — transmittance, Ψ, Mie shape A — are per band; ln Ψₙ, the sums and Mie shape B are shared).
///
/// Aerosol medium: the order-2 Mie phase is renormalised so that its sum over the direction set
/// is exactly 1. The 8 × 16 set samples no direction above 61.5° elevation and none closer than
/// 11.25° in azimuth to the sun's plane, so a forward-peaked phase sums to 0.73 (g 0.76) with the
/// sun 79° up, 0.63 at the zenith, ~0.97 near the horizon — negligible for the built-in 0.028
/// aerosol, a real deficit in the noon sky once aerosol scattering dominates the second order.
/// Renormalising puts the missed forward-scattered energy back into the field (whose mean is what
/// Ψ stores), on the directions nearest the sun.
///
/// Aerosol medium, every other altitude row: the order's field is also convolved with the Mie
/// phase toward the shape table's kJViews view directions (a phase-weighted mean over the 256
/// directions, normalised by the phase's own quadrature: Jₙ(v)), and folded into the running
/// shape ĵ = Σ Jₙ / Σ Ψₙ in the table this order writes (A for odd orders, B for even — the next
/// order's re-scatter reads it while this one's is being written). After the last order the
/// finalize folds in the tail and `msMieFieldScatter` reads A.
template <typename M>
inline void volSkyMultiScatterOrderImpl(device float4* lut, constant float4 &bp, uint2 tg, uint tid,
                                        threadgroup float4* sumA, threadgroup float4* sumB,
                                        threadgroup float4* sumF, threadgroup float4* dirL,
                                        threadgroup float4* dirW, M m) {
    int order = int(bp.x + 0.5f);
    float albedo = bp.y;
    const MSBand bd = msBand(int(bp.z + 0.5f), bp.w > 0.5f);   // `m` is already at its wavelengths
    int texel = int(tg.y) * kMSLutW + int(tg.x);
    float mus = -1.0f + 2.0f * float(tg.x) / float(kMSLutW - 1);
    float h = msLutRowAltitude(m, tg.y);
    float3 x = float3(0.0f, kEarthRadius + h, 0.0f);
    float3 s = float3(sqrt(max(1.0f - mus * mus, 0.0f)), mus, 0.0f);
    bool odd = (order & 1) != 0;
    int readBase = odd ? kLUTLnPsiA : kLUTLnPsiB;     // order n reads what n − 1 wrote
    int writeBase = odd ? kLUTLnPsiB : kLUTLnPsiA;
    int jReadBase = odd ? kLUTJB : bd.j;              // the Mie shape tables ping-pong the same way
    int jWriteBase = odd ? bd.j : kLUTJB;
    // Σ Ψ of the orders before this one, read before this pass adds its own (tid 0, at the end).
    float3 accPrev = (m.buildsMieTable() && order > 2) ? lut[kLUTAccA + texel].xyz : float3(0.0f);
    float mieNorm = 1.0f;
    if (m.renormalisesOrder2() && order == 2) {
        float sumP = 0.0f;
        for (int k = 0; k < kMSDirAz * kMSDirEl; ++k) {
            int j = k / kMSDirAz, i = k - j * kMSDirAz;
            float uu = -1.0f + 2.0f * (float(j) + 0.5f) / float(kMSDirEl);
            float z = sign(uu) * pow(abs(uu), kMSDirWarp);
            float wt = kMSDirWarp * pow(abs(uu), kMSDirWarp - 1.0f) * (2.0f / float(kMSDirEl))
                     * (2.0f * M_PI_F / float(kMSDirAz));
            float phi = M_PI_F * (float(i) + 0.5f) / float(kMSDirAz);
            float rxy = sqrt(max(1.0f - z * z, 0.0f));
            sumP += msMiePhase(m, dot(s, float3(rxy * cos(phi), z, rxy * sin(phi)))) * wt;
        }
        mieNorm = 1.0f / max(sumP, 1e-3f);
    }
    float4 A = float4(0.0f), B = float4(0.0f), Fs = float4(0.0f);
    for (int k = int(tid); k < kMSDirAz * kMSDirEl; k += kMSDirThreads) {
        int j = k / kMSDirAz, i = k - j * kMSDirAz;
        float uu = -1.0f + 2.0f * (float(j) + 0.5f) / float(kMSDirEl);
        float z = sign(uu) * pow(abs(uu), kMSDirWarp);
        float wt = kMSDirWarp * pow(abs(uu), kMSDirWarp - 1.0f) * (2.0f / float(kMSDirEl))
                 * (2.0f * M_PI_F / float(kMSDirAz));
        float phi = M_PI_F * (float(i) + 0.5f) / float(kMSDirAz);
        float rxy = sqrt(max(1.0f - z * z, 0.0f));
        float3 w = float3(rxy * cos(phi), z, rxy * sin(phi));   // x = sun-horizontal, y = up
        float3 L, F;
        msOrderRay(lut, x, w, s, order, albedo, readBase, L, F, m, mieNorm, jReadBase, bd);
        if (m.buildsMieTable()) { dirL[k] = float4(L, wt); dirW[k] = float4(w, 0.0f); }
        float lg = L.y * wt;
        A += float4(L * wt, lg * (1.5f * w.y * w.y - 0.5f));
        B += float4(lg * (1.5f * w.x * w.x - 0.5f), lg * (1.5f * w.x * w.y), 0.0f, 0.0f);
        Fs += float4(F * wt, 0.0f);
    }
    sumA[tid] = A; sumB[tid] = B; sumF[tid] = Fs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = uint(kMSDirThreads) / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sumA[tid] += sumA[tid + stride];
            sumB[tid] += sumB[tid + stride];
            sumF[tid] += sumF[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv4pi = 1.0f / (4.0f * M_PI_F);
    if (m.buildsMieTable() && (tg.y & 1u) == 0u) {
        // This order's shape ĵₙ = Jₙ/Ψₙ folded into the running one: ĵ = (Σ Ψ·ĵ) / Σ Ψ.
        float3 psiN = sumA[0].xyz * inv4pi;
        float3 accNew = accPrev + psiN;
        float3 invAcc = select(float3(0.0f), 1.0f / accNew, accNew > float3(1e-37f));
        int jOff = (int(tg.y) / 2 * kMSLutW + int(tg.x)) * kJViews;
        for (int vi = int(tid); vi < kJViews; vi += kMSDirThreads) {
            int vj = vi / kJAz;
            float3 v = msJView(vj, vi - vj * kJAz);
            float3 acc = float3(0.0f);
            float nrm = 0.0f;
            for (int k = 0; k < kMSDirAz * kMSDirEl; ++k) {
                float4 d = dirL[k];
                float3 w = dirW[k].xyz;
                // The direction and its mirror across the up–sun plane (the same radiance).
                float p = msMiePhase(m, dot(v, w)) + msMiePhase(m, dot(v, float3(w.x, w.y, -w.z)));
                acc += (p * d.w) * d.xyz;
                nrm += p * d.w;
            }
            float3 jn = acc / max(nrm, 1e-30f);
            float3 prev = (order > 2) ? float3(msJTable(lut, jReadBase)[jOff + vi].xyz) : float3(0.0f);
            msJTableW(lut, jWriteBase)[jOff + vi] = msJPack((accPrev * prev + jn) * invAcc);
        }
        // accPrev is a device load the compiler may sink to its first use above: every thread's
        // must be done before tid 0 adds this order's Ψ to the same texel. (Uniform per
        // threadgroup — tg.y — so every thread reaches it.)
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (tid != 0u) return;
    float4 a = sumA[0] * inv4pi, b = sumB[0] * inv4pi;
    lut[writeBase + texel] = float4(log(max(a.xyz, float3(1e-37f))), 0.0f);
    if (order == 2) { lut[kLUTAccA + texel] = a; lut[kLUTAccB + texel] = b; }
    else            { lut[kLUTAccA + texel] += a; lut[kLUTAccB + texel] += b; }
    if (order == kMSLastOrder) lut[kLUTAccF + texel] = sumF[0] * inv4pi;
}

kernel void volSkyMultiScatterOrder(device float4* lut [[buffer(0)]],
                                    constant float4 &bp [[buffer(1)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 sumA[kMSDirThreads];   // Σ L·w (rgb), Σ Lg·w·q_uu
    threadgroup float4 sumB[kMSDirThreads];   // Σ Lg·w·q_ss, Σ Lg·w·q_us
    threadgroup float4 sumF[kMSDirThreads];   // Σ F·w
    // (No Mie table: the direction scratch is never touched — any threadgroup pointer stands in.)
    volSkyMultiScatterOrderImpl(lut, bp, tg, tid, sumA, sumB, sumF, sumF, sumF, NishitaMieBuiltin());
}

kernel void volSkyMultiScatterOrderAerosol(device float4* lut [[buffer(0)]],
                                           constant float4 &bp [[buffer(1)]],
                                           constant float4* aerosol [[buffer(2)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 sumA[kMSDirThreads];
    threadgroup float4 sumB[kMSDirThreads];
    threadgroup float4 sumF[kMSDirThreads];
    threadgroup float4 dirL[kMSDirAz * kMSDirEl];   // L (rgb), quadrature weight — per direction
    threadgroup float4 dirW[kMSDirAz * kMSDirEl];   // the direction
    // The medium at the band's wavelengths — two instantiations (see volSkyTransmittanceLUTAerosol).
    if (bp.w > 0.5f)
        volSkyMultiScatterOrderImpl(lut, bp, tg, tid, sumA, sumB, sumF, dirL, dirW,
                                    NishitaMieAerosol(aerosol[0], aerosol[1], kSpecLambda[int(bp.z + 0.5f)]));
    else
        volSkyMultiScatterOrderImpl(lut, bp, tg, tid, sumA, sumB, sumF, dirL, dirW, NishitaMieAerosol(aerosol[0], aerosol[1]));
}

/// Ψ = Σ Ψₙ + the local geometric tail Ψ_N·f/(1 − f) past the last order (isotropic), and the
/// quadrupole normalised by Ψ (green): the table the per-pixel march reads. The aerosol twin also
/// finishes the Mie shape table: ĵ(v) = (Σ Ψₙ·ĵₙ(v) + the tail, which is isotropic) / Ψ.
template <bool kMieTable>
inline void volSkyMultiScatterFinalizeImpl(device float4* lut, uint2 gid, MSBand bd) {
    if (gid.x >= uint(kMSLutW) || gid.y >= uint(kMSLutH)) return;
    int texel = int(gid.y) * kMSLutW + int(gid.x);
    int lastBase = ((kMSLastOrder & 1) != 0) ? kLUTLnPsiB : kLUTLnPsiA;
    float4 a = lut[kLUTAccA + texel], b = lut[kLUTAccB + texel];
    float3 f = min(lut[kLUTAccF + texel].xyz, float3(0.999f));
    float3 psi = a.xyz + exp(lut[lastBase + texel].xyz) * f / (1.0f - f);
    float inv = (psi.y > 1e-37f) ? 1.0f / psi.y : 0.0f;
    lut[bd.ms + 2 * texel]     = float4(log(max(psi, float3(1e-37f))), a.w * inv);
    lut[bd.ms + 2 * texel + 1] = float4(b.x * inv, b.y * inv, 0.0f, 0.0f);
    if (kMieTable && (gid.y & 1u) == 0u) {
        // The last order (odd) left the running shape in A: fold in the (isotropic) tail.
        float3 tail = exp(lut[lastBase + texel].xyz) * f / (1.0f - f);
        float3 invPsi = select(float3(0.0f), 1.0f / psi, psi > float3(1e-37f));
        device half4* jt = msJTableW(lut, bd.j) + (int(gid.y) / 2 * kMSLutW + int(gid.x)) * kJViews;
        for (int vi = 0; vi < kJViews; ++vi) jt[vi] = msJPack((a.xyz * float3(jt[vi].xyz) + tail) * invPsi);
    }
}

kernel void volSkyMultiScatterFinalize(device float4* lut [[buffer(0)]],
                                       constant float4 &bp [[buffer(1)]],   // z = band, w = spectral
                                       uint2 gid [[thread_position_in_grid]]) {
    volSkyMultiScatterFinalizeImpl<false>(lut, gid, msBand(int(bp.z + 0.5f), bp.w > 0.5f));
}

kernel void volSkyMultiScatterFinalizeAerosol(device float4* lut [[buffer(0)]],
                                              constant float4 &bp [[buffer(1)]],   // z = band, w = spectral
                                              uint2 gid [[thread_position_in_grid]]) {
    volSkyMultiScatterFinalizeImpl<true>(lut, gid, msBand(int(bp.z + 0.5f), bp.w > 0.5f));
}

/// Last step: this sky's zenith luminance with the sun 50° up at unit irradiance (the moonlit
/// sky's calibration reference, as kNishitaZenithRef is the single-scatter march's), then the
/// ready flag. One thread.
template <typename M>
inline void volSkyMultiScatterReadyImpl(device float4* lut, constant float4 &bp, uint tid, M m) {
    if (tid != 0u) return;
    float3 toSun = float3(cos(50.0f * M_PI_F / 180.0f), sin(50.0f * M_PI_F / 180.0f), 0.0f);
    float3 z = nishitaScatterMS(float3(0.0f, 1.0f, 0.0f), toSun, 1.0f, float3(0.0f, 1.0f, 0.0f), 0.0f, lut, m,
                                bp.w > 0.5f);
    float ref = dot(z, float3(0.2126f, 0.7152f, 0.0722f));
    lut[kLUTHeader] = float4(1.0f, bp.y, ref, float(kLUTLength));
}

kernel void volSkyMultiScatterReady(device float4* lut [[buffer(0)]],
                                    constant float4 &bp [[buffer(1)]],
                                    uint tid [[thread_position_in_grid]]) {
    volSkyMultiScatterReadyImpl(lut, bp, tid, NishitaMieBuiltin());
}

kernel void volSkyMultiScatterReadyAerosol(device float4* lut [[buffer(0)]],
                                           constant float4 &bp [[buffer(1)]],
                                           constant float4* aerosol [[buffer(2)]],
                                           uint tid [[thread_position_in_grid]]) {
    volSkyMultiScatterReadyImpl(lut, bp, tid, NishitaMieAerosol(aerosol[0], aerosol[1]));
}

/// The layout constants, for the Swift mirror's test.
kernel void volSkyAtmosphereLUTLayout(device int4* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    out[0] = int4(kLUTLength, kLUTTrans, kLUTMS, kLUTLnPsiA);
    out[1] = int4(kMSTransW, kMSTransH, kMSLutW, kMSLutH);
    out[2] = int4(kLUTJ, kLUTLengthAerosol, kJEl, kJAz);
    out[3] = int4(kLUTJB, kJSize, 0, 0);
    out[4] = int4(kSpecBands, kLUTSpecExtra, kLUTSpecBandSize, kLUTRegionLength);
    out[5] = int4(kLUTSpecTrans, kLUTSpecMS, kLUTSpecJ, 0);
}

/// The atmosphere's constants, for the Swift mirror's test (`NishitaAtmosphere`, which the CPU sun
/// transmittance and `NishitaAerosol.builtin` are built from — one source of truth, pinned).
kernel void volSkyAtmosphereConstants(device float4* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    out[0] = float4(kBetaR, kRayleighH);
    out[1] = float4(kBetaM, kMieH);
    out[2] = float4(kBetaO, kMieG);
    out[3] = float4(kEarthRadius, kAtmosRadius, kMSAtmosRadius, kOzoneCenter);
    out[4] = float4(kOzoneWidth, kMieExtRatio, 0.0f, 0.0f);
}

template <typename M>
inline float3 nishitaAtmosphereColor(float3 rayDir, constant SkyUniforms &u,
                                     device const float4* skyLUT, bool lutBound, M m) {
    // Opt-in multiple scattering (VZ-0159): the LUT path, once its LUTs are built.
    if (nishitaMSReady(u, skyLUT, lutBound)) return nishitaAtmosphereColorMS(rayDir, u, skyLUT, m);
    float intensity = max(0.0f, u.atmosphereParams.y);
    float sat = u.skyGrade.x;
    // Physical night sky: once the sun is 18° down (astronomical night) its single-scatter
    // march is exactly black — the whole 60 km shell is in the Earth's shadow — so skip it
    // and spend the budget on the moon's march instead (`nightSkyGlow`).
    bool sunMarch = !(u.nightSkyA.x > 0.5f && u.sunDir.y > 0.309f);
    if (rayDir.y >= 0.0f) {
        float3 s = (sunMarch ? nishitaScatter(rayDir, u.sunDir.xyz, intensity, m) : float3(0.0f))
                 + nightSkyGlow(rayDir, u, m);
        // Chroma about luma, luma preserved — the sky's exposure does not move with it.
        return skyGraded(s, sat, u.skyGrade.y);
    }
    // The horizontal component, guarded: at the NADIR (0, -1, 0) — which the full-sphere
    // dome bake does sample — x and z are both zero and `normalize` of a zero vector is NaN.
    // The old clamp could not hit this (its y was 0.004, never a zero vector); a NaN here
    // would poison the dome texel and, through it, the IBL convolution. The fallback
    // direction is arbitrary because at the nadir the ground weight is ~1 anyway.
    float2 hxz = float2(rayDir.x, rayDir.z);
    float hlen = length(hxz);
    float3 grazing = (hlen > 1e-5f) ? float3(hxz.x / hlen, 0.0f, hxz.y / hlen)
                                    : float3(1.0f, 0.0f, 0.0f);
    float3 horizonHaze = (sunMarch ? nishitaScatter(grazing, u.sunDir.xyz, intensity, m) : float3(0.0f))
                       + nightSkyGlow(grazing, u, m);
    horizonHaze = skyGraded(horizonHaze, sat, u.skyGrade.y);
    // Airlight scale in radians of depression: the 1/e point of the haze->ground
    // handover. 0.0035 rad (~0.2 deg) is one eye-height in ~3 km of haze, which is
    // where a real horizon hands over.
    const float kAirlightTheta = 0.0035f;
    float theta = max(-rayDir.y, 1e-6f);
    float ground = exp(-(kAirlightTheta / max(u.groundColor.w, 0.05f)) / theta);
    float3 groundRad = u.groundColor.xyz
                     + ((u.skyGrade.w > 0.5f) ? u.cloudLitGround.xyz : float3(0.0f));
    return mix(horizonHaze, groundRad, ground);
}

/// The sky as the renderer's kernels draw it for these uniforms, choosing the Mie medium at RUN
/// time — for probes and tests that evaluate single directions. The production kernels never call
/// this: each is instantiated with its medium at compile time (see volSkyRenderImpl).
inline float3 nishitaAtmosphereColor(float3 rayDir, constant SkyUniforms &u,
                                     device const float4* skyLUT, bool lutBound) {
    if (nishitaAerosolOn(u))
        return nishitaAtmosphereColor(rayDir, u, skyLUT, lutBound, NishitaMieAerosol(u.aerosolA, u.aerosolB));
    return nishitaAtmosphereColor(rayDir, u, skyLUT, lutBound, NishitaMieBuiltin());
}

// ── Lava-lamp sky (Params.lavaLamp) ──────────────────────────────────────────────────────
// Metaball "wax" on the sky dome: blobs rise slowly up the sphere, wander sideways, swell and
// shrink, and merge where their fields overlap (Σ r²/d² over chord distance on the unit sphere),
// over a glowing vertical gradient — a lamp's warm base fading to a darker top. Emissive HDR, so
// it lights whatever the dome feeds (IBL) as well as filling the view.
inline float3 lavaLampSky(float3 rd, float tIn, constant SkyUniforms &u) {
    float t = tIn * (u.lavaBG.w > 0.0f ? u.lavaBG.w : 1.0f);
    float scale = max(u.lavaA.z, 0.2f);
    float field = 0.0f, wA = 0.0f;
    // Enough wax that any view of the sky holds several blobs: they live in the band a camera
    // actually sees (from just below the horizon to ~75°), rise through it and wrap around.
    // The wax lives where a camera looks: from just below the horizon to ~37° up (a flight or
    // eye-level camera sees 0–25°); spreading it to the zenith left ~1 blob per view.
    constexpr int N = 48;
    for (int i = 0; i < N; ++i) {
        float fi = float(i);
        float speed = 0.018f + 0.02f * fract(fi * 0.618f);
        float el = -0.10f + fract(fi * 0.371f + t * speed) * 0.75f;
        float az = fi * 2.3999f + 0.5f * sin(t * 0.05f + fi * 1.7f);
        float3 c = float3(cos(az) * cos(el), sin(el), sin(az) * cos(el));
        float R = scale * (0.21f + 0.07f * sin(t * 0.17f + fi * 2.1f)) * (0.6f + 0.4f * fract(fi * 0.83f));
        float3 d = rd - c;
        // COMPACT metaball kernel (Wyvill, zero beyond R): blobs stay distinct until they touch,
        // then merge. The 1/d² kernel's long tails summed over every blob flooded the whole
        // sky above threshold — one wax, no blobs (tuned against a CPU preview of this exact
        // field over 40 random headings × times: never an empty view — 36 blobs over 0–47° left
        // a 4 % minimum; 48 over −6…37° keeps the minimum near 15 %, the median near 40 %).
        float k = max(0.0f, 1.0f - dot(d, d) / (R * R));
        k *= k;
        field += k;
        wA += k * step(0.5f, fract(fi * 0.5f + 0.25f));   // alternate blobs take colour B
    }
    float blob = smoothstep(0.30f, 0.45f, field);
    float3 wax = mix(u.lavaBlobA.rgb, u.lavaBlobB.rgb, saturate(wA / max(field, 1e-4f)));
    // Hot core where the wax is thick or two blobs pile up.
    wax *= 1.0f + 0.5f * smoothstep(0.6f, 1.4f, field);
    float base = 1.0f - smoothstep(-0.2f, 0.9f, rd.y);
    // The fluid behind the wax: darker than the wax so the blobs read, glowing at the lamp's base.
    float3 bg = u.lavaBG.rgb * (0.12f + 0.55f * base);
    return mix(bg, wax, blob) * max(u.lavaA.w, 0.0f);
}

// ── Cirrus: a thin, high ice veil (Params.cirrusCoverage) ────────────────────────────────
// The cumulus march is a slab of rounded volumes; the fibrous "mares' tails" that streak a
// clear California sky are a different object — ice at 7–10 km, optically THIN (τ ≈ 0.05–0.5),
// sheared by the jet into long fibres. Thin means single scattering is exact enough and no march
// is needed: intersect the layer plane once, read wind-stretched fibre noise from the same baked
// volume the deck uses, and composite L = (E_sun·phase + fill)·(1 − e^−τ) over the sky with the
// path length through the layer growing toward the horizon (τ ∝ 1/sinθ). Ice's phase is sharply
// forward (g ≈ 0.75) with an isotropic share, and its fill is WHITE: the veil is lit by the whole
// bright hemisphere under it (haze, cloud, ground), not by the blue above.
inline float3 cloudSunIrradiance(constant SkyUniforms &u) {
    return (u.skyGrade.z > 0.5f) ? u.cloudLitSun.xyz : u.sunColor.xyz * u.sunColor.w;
}
inline float3 cloudAmbientBase(constant SkyUniforms &u) {
    return (u.skyGrade.z > 0.5f) ? u.cloudLitAmbient.xyz : u.skyZenith.xyz;
}

// The veil's fibre modulation with its floor raised by `soft` (0…1): see Params.cirrusSoftness.
__attribute__((noinline)) static float cirrusSoftened(float d, float fib, float soft) {
    return d * mix(mix(0.35f, 0.9f, saturate(soft)), 1.0f, smoothstep(0.25f, 0.85f, fib));
}

// One cirrus layer — the wind-streaked VEIL, or (threads) the dense curled filaments that flow.
inline float3 cirrusLayer(float3 sky, float3 ro, float3 rayDir, float time, constant SkyUniforms &u,
                          texture3d<float, access::sample> noiseVol, bool threads, float zenithRef) {
    // cirrusC.w: the threads' coverage gain over the veil (0 = legacy: same coverage).
    float cov = threads ? min(1.0f, u.cirrusA.x * (u.cirrusC.w > 0.0f ? u.cirrusC.w : 1.0f)) : u.cirrusA.x;
    if (cov <= 0.0f || rayDir.y <= 0.004f) return sky;
    float t = (u.cirrusA.z - ro.y) / rayDir.y;
    if (t <= 0.0f) return sky;
    float2 p = ro.xz + rayDir.xz * t;
    // Same advection as the deck (the host folds any floating-origin shift into it), faster aloft.
    p -= u.windTime.xy * u.windTime.z * u.windTime.w * u.cirrusB.w;
    float2 along = normalize(u.cirrusB.xy + float2(1e-6f, 0.0f));
    float2 across = float2(-along.y, along.x);
    float tile = float(noiseVol.get_width());
    float stretch = max(u.cirrusB.z, 1.0f);
    // P: noise-texel space, x along the jet, y across it.
    // THREADS mode: denser, more strongly curled filaments that FLOW — the fibres stream along the
    // jet and the curl field itself drifts and morphs, so the threads undulate as if blown.
    float freq = threads ? max(u.cirrusC.z, 0.05f) : 1.0f;
    float2 P = float2(dot(p, along), dot(p, across)) * (u.cirrusA.w * freq);
    float flow = threads ? time * u.cirrusC.y : 0.0f;
    P.x -= flow * 1.6f;                                   // stream along the jet
    float2 warpShift = float2(flow * 0.45f, flow * 0.08f); // the curl field drifts slower …
    float morph = threads ? flow * 0.004f : 0.0f;          // … and slowly changes shape
    // Hooks and curls: a two-level warp ACROSS the streaks, slow then finer.
    float warpA = threads ? 6.0f : 4.0f, warpB = threads ? 1.8f : 1.0f;
    P.y += (noiseVol.sample(volSampler, float3((P + warpShift) * 0.18f, 0.37f + morph) / tile).r - 0.5f) * warpA;
    P.y += (noiseVol.sample(volSampler, float3((P + warpShift * 1.7f) * float2(0.35f, 0.9f), 0.91f + morph) / tile).r - 0.5f) * warpB;
    // BANDS: broad, very elongated sheets — the veils that sweep across a whole sky.
    float bands = noiseVol.sample(volSampler, float3(P.x / (stretch * 2.2f), P.y * 0.30f, 0.53f) / tile).r;
    bands = 0.7f * bands + 0.3f * noiseVol.sample(volSampler, float3(P.x / (stretch * 1.1f), P.y * 0.62f, 0.61f) / tile).r;
    // FIBRES within them: stretched mid-scale streaks, three octaves, finer = more stretched.
    float n = 0.0f, amp = 0.55f, sumA = 0.0f;
    float2 qq = float2(P.x / stretch, P.y);
    for (int o = 0; o < 3; ++o) {
        n += amp * noiseVol.sample(volSampler, float3(qq, 0.13f + 0.29f * float(o)) / tile).r;
        sumA += amp; amp *= 0.5f;
        qq = float2(qq.x * 1.7f, qq.y * 3.1f) + float2(17.3f, 5.1f);
    }
    n /= sumA;
    // Coverage over a WIDE soft band, so a sheet feathers out rather than ending on a line.
    float body = bands * 0.62f + n * 0.38f;
    float d = smoothstep(1.0f - cov, 1.0f - cov + 0.42f, body);
    // Striations: fine, hard-stretched texture along the jet, carving the sheet into fibres.
    float fib = noiseVol.sample(volSampler, float3(P.x * 0.9f, P.y * 9.0f, 0.71f) / tile).g;
    float dStriated = d;
    d *= mix(0.35f, 1.0f, smoothstep(0.25f, 0.85f, fib));
    // cirrusTint.w = Params.cirrusSoftness (Daydream DH-1871). The stock line above is untouched
    // and the softened one lives in a noinline function: written as one expression, or as an
    // if/else of two, the compiler folded both into a shared form and every legacy host's veil
    // moved in the last bit (NishitaMultipleScatteringTests' bit-identity gate).
    if (u.cirrusTint.w > 0.0f) d = cirrusSoftened(dStriated, fib, u.cirrusTint.w);   // cirrusTint.w = Params.cirrusSoftness (0 = stock)
    // Thickness: slow variation — dense bright cores, thin translucent edges.
    float thick = noiseVol.sample(volSampler, float3(P * float2(0.06f, 0.4f) + 13.0f, 0.44f) / tile).r;
    d *= 0.35f + 1.3f * thick * thick;
    // Toward the horizon the plane's texels foreshorten to less than a pixel and the fibres alias
    // into dashes; the veil also sinks into the haze there. Fade it out over the last ~6°.
    d *= smoothstep(0.02f, 0.11f, rayDir.y);
    if (d <= 1e-4f) return sky;
    float tau = u.cirrusA.y * d / max(rayDir.y, 0.07f);
    float cosT = clamp(dot(rayDir, -u.sunDir.xyz), -1.0f, 1.0f);
    float phase = 0.6f * hg(cosT, 0.75f) + 0.4f * (1.0f / (4.0f * M_PI_F));
    float3 amb = cloudAmbientBase(u);
    float  ambL = dot(amb, float3(0.2126f, 0.7152f, 0.0722f));
    float3 L = (cloudSunIrradiance(u) * phase + float3(ambL) * 1.6f) * u.cirrusTint.rgb;
    // Physical night sky: the veil scatters MOONLIGHT too — in the moonlit sky's own units
    // (the irradiance whose Rayleigh single-scatter is `nightSkyGlow`'s moonlit zenith), with
    // the moonlit sky as its fill. Without it the ice after dark was lit by nothing and
    // printed as dark bands across the moonlit blue; with it the fibres glow silver around
    // the moon — the real aureole-through-cirrus.
    if (u.nightSkyA.x > 0.5f && u.nightParams.y > 0.0f && u.nightParams.w > 0.0f && u.nightSkyB.z > 0.0f) {
        float3 moonD = normalize(u.moonParams.xyz);
        if (moonD.y > -0.05f) {
            float E = kFullMoonSkyF0 * u.nightSkyB.z * nightMoonPhaseFlux(dot(normalize(u.nightSkyC.xyz), -moonD));
            float cosM = clamp(dot(rayDir, moonD), -1.0f, 1.0f);
            float phaseM = 0.6f * hg(cosM, 0.75f) + 0.4f * (1.0f / (4.0f * M_PI_F));
            L += (E / zenithRef * phaseM * nightExtinction(moonD.y) + float3(1.6f * 1.5f * E))
               * u.cirrusTint.rgb;
        }
    }
    float a = 1.0f - exp(-tau);
    return sky * (1.0f - a) + L * a;
}

// The cirrus as the host asked for it: cirrusC.x (or the in-view per-frame override `threadsW`)
// is how much of it is THREADS. 0 or 1 draws one layer (byte-identical to the old switch);
// between, both are drawn and blended — only for the length of a fade.
inline float3 applyCirrus(float3 sky, float3 ro, float3 rayDir, float time, constant SkyUniforms &u,
                          texture3d<float, access::sample> noiseVol, float threadsW,
                          device const float4* skyLUT, bool lutBound) {
    float w = saturate(threadsW);
    if (nishitaMSReady(u, skyLUT, lutBound)) {
        // Multiple-scattering sky: the moon's irradiance in sky units is normalised by THIS sky's
        // zenith reference (`volSkyMultiScatterReady`), as the moonlit sky around the veil is.
        // A separate branch, so the legacy one below keeps its compile-time constant divisor.
        float zref = skyLUT[kLUTHeader].z;
        if (w <= 0.0f) return cirrusLayer(sky, ro, rayDir, time, u, noiseVol, false, zref);
        if (w >= 1.0f) return cirrusLayer(sky, ro, rayDir, time, u, noiseVol, true, zref);
        return mix(cirrusLayer(sky, ro, rayDir, time, u, noiseVol, false, zref),
                   cirrusLayer(sky, ro, rayDir, time, u, noiseVol, true, zref), w);
    }
    if (w <= 0.0f) return cirrusLayer(sky, ro, rayDir, time, u, noiseVol, false, kNishitaZenithRef);
    if (w >= 1.0f) return cirrusLayer(sky, ro, rayDir, time, u, noiseVol, true, kNishitaZenithRef);
    return mix(cirrusLayer(sky, ro, rayDir, time, u, noiseVol, false, kNishitaZenithRef),
               cirrusLayer(sky, ro, rayDir, time, u, noiseVol, true, kNishitaZenithRef), w);
}

// ── Cloud lighting from the atmosphere (Params.cloudLightingFromAtmosphere) ─────────────
// The cloud march's legacy sun (`sunColor·sunIntensity`) and fill (`skyZenith·ambient`) are
// hand-set numbers in units unrelated to the nishita sky's `intensity·∫β·phase·T` — under a
// physical sky that left every cloud several times DARKER than the blue behind it. This pass
// lights the deck in the sky's own units, on the GPU, from the same march the sky pixels use:
// the solar irradiance reaching the deck base through the air, and the mean radiance of the
// graded sky above + the sun- and sky-lit ground below. One 16-thread threadgroup per sky
// update; results land in `SkyUniforms.cloudLitSun/cloudLitAmbient`, which every later cloud
// dispatch on the queue reads.

template <typename M>
inline float3 nishitaTransmittanceToSun(float altitude, float3 toSun, M m) {
    float3 o = float3(0.0f, kEarthRadius + max(altitude, 1.0f), 0.0f);
    float tl = raySphereExit(o, toSun, kAtmosRadius);
    if (tl <= 0.0f) return float3(1.0f);
    constexpr int N = 16;
    float seg = tl / float(N);
    float3 od = float3(0.0f);
    for (int j = 0; j < N; ++j) {
        float3 p = o + toSun * ((float(j) + 0.5f) * seg);
        float h = length(p) - kEarthRadius;
        if (h < 0.0f) return float3(0.0f);          // the planet shades the deck
        od += float3(exp(-h / kRayleighH), m.density(h), ozoneDensity(h)) * seg;
    }
    return exp(-(kBetaR * od.x + m.extinctionOfColumn(od.y) + kBetaO * od.z));
}

/// The aerosol medium's sun path for the deck: 64 steps crowded toward the observer (t ∝ u², where
/// the haze is) instead of 16 uniform ones, which miss most of a 2 km haze layer on a low sun's
/// ~600 km path (+30 % sunlight at 6° through τ550 0.25). Matches `NishitaAtmosphere.transmittance`
/// — the sun hosts give their disc and directional light — within ~1 %.
inline float3 nishitaTransmittanceToSun(float altitude, float3 toSun, NishitaMieAerosol m) {
    float3 o = float3(0.0f, kEarthRadius + max(altitude, 1.0f), 0.0f);
    float tl = raySphereExit(o, toSun, kAtmosRadius);
    if (tl <= 0.0f) return float3(1.0f);
    if (rayGroundHit(o, toSun, kEarthRadius) > 0.0f) return float3(0.0f);   // the planet shades the deck
    constexpr int N = 64;
    float3 od = float3(0.0f);
    float tPrev = 0.0f;
    for (int j = 1; j <= N; ++j) {
        float u = float(j) / float(N);
        float t = tl * u * u;
        float h = length(o + toSun * (0.5f * (tPrev + t))) - kEarthRadius;
        od += float3(exp(-h / kRayleighH), m.density(h), ozoneDensity(h)) * (t - tPrev);
        tPrev = t;
    }
    return exp(-(kBetaR * od.x + m.extinctionOfColumn(od.y) + kBetaO * od.z));
}

// Compiled per variant, like `volSkyRenderImpl` (no MS code in `volSkyCloudLight`, the built-in
// Mie medium in every kernel without `Aerosol` in its name).
template <bool kMS, typename M>
inline void volSkyCloudLightImpl(device SkyUniforms &u, device const float4* skyLUT, uint tid,
                                 threadgroup float3* radiance, threadgroup float* weight, M m) {
    float intensity = max(0.0f, u.atmosphereParams.y);
    // Multiple scattering (opt-in): the deck is lit by the same multiply-scattered sky the dome
    // shows, and the sun through the same transmittance LUT (100 km top, analytic shadow).
    bool ms = kMS && u.msParams.x > 0.5f && skyLUT[kLUTHeader].x > 0.5f;
    float3 s = float3(0.0f);
    float  w = 0.0f;
    // Thread 1 = zenith; 2…13 = two rings of six (low ring weighted up — it is most of
    // the solid angle a deck's flank sees). Threads 0, 14, 15 contribute nothing.
    if (tid >= 1u && tid <= 13u) {
        float3 d = float3(0.0f, 1.0f, 0.0f);
        w = 1.0f;
        if (tid >= 2u) {
            uint  k  = tid - 2u;
            float a  = float(k % 6u) / 6.0f * 2.0f * M_PI_F;
            float el = (k < 6u) ? 0.20f : 0.75f;
            d = normalize(float3(cos(a) * cos(el), sin(el), sin(a) * cos(el)));
            w = (k < 6u) ? 1.2f : 1.0f;
        }
        float3 sky = ms ? nishitaScatterMS(d, -u.sunDir.xyz, intensity, float3(0.0f, 1.0f, 0.0f), 0.0f, skyLUT, m,
                                           u.msParams.z > 0.5f)
                        : nishitaScatter(d, u.sunDir.xyz, intensity, m);
        s = skyGraded(sky, u.skyGrade.x, u.skyGrade.y) * w;
    }
    radiance[tid] = s;
    weight[tid] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    float3 sum = float3(0.0f);
    float  wsum = 0.0f;
    for (uint i = 0u; i < 16u; ++i) { sum += radiance[i]; wsum += weight[i]; }
    float3 skyMean = sum / max(wsum, 1e-6f);
    // The upper sky alone (zenith + the high ring, threads 1 and 8…13): what a cloud's crown and
    // its shaded flank see. At a low sun the whole-sky mean is dominated by the orange horizon
    // band, and a cloud lit by it shaded to the same cream as its lit side (Daydream DH-1871).
    float3 upSum = radiance[1];
    float  upW = weight[1];
    for (uint i = 8u; i <= 13u; ++i) { upSum += radiance[i]; upW += weight[i]; }
    float3 toSun = -u.sunDir.xyz;
    float3 sun = intensity * (ms ? msSunTransmittanceRGB(skyLUT, kEarthRadius + max(u.cloudSlab.x, 1.0f), toSun.y,
                                                         u.msParams.z > 0.5f)
                                 : nishitaTransmittanceToSun(u.cloudSlab.x, toSun, m));
    // Lambertian ground under the deck (albedo in skyHorizon.xyz in this mode).
    float3 groundRad = u.skyHorizon.xyz * (sun * max(toSun.y, 0.0f) + M_PI_F * skyMean) / M_PI_F;
    float3 skyUp = upSum / max(upW, 1e-6f);
    u.cloudLitSun     = float4(sun, skyUp.r);
    u.cloudLitAmbient = float4(0.5f * (skyMean + groundRad), skyUp.g);
    // The dome's ground (Params.groundFromAtmosphere): the sky's share only. The direct share
    // (sun or moon) arrives from the host in `groundColor`, in the units it lights with.
    u.cloudLitGround  = float4(u.skyHorizon.xyz * skyMean, skyUp.b);
}

kernel void volSkyCloudLight(device SkyUniforms &u [[buffer(0)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 radiance[16];
    threadgroup float  weight[16];
    volSkyCloudLightImpl<false>(u, reinterpret_cast<device const float4*>(&u), tid, radiance, weight,
                                NishitaMieBuiltin());
}

kernel void volSkyCloudLightMS(device SkyUniforms &u [[buffer(0)]],
                               device const float4* skyLUT [[buffer(1)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 radiance[16];
    threadgroup float  weight[16];
    volSkyCloudLightImpl<true>(u, skyLUT, tid, radiance, weight, NishitaMieBuiltin());
}

kernel void volSkyCloudLightAerosol(device SkyUniforms &u [[buffer(0)]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 radiance[16];
    threadgroup float  weight[16];
    volSkyCloudLightImpl<false>(u, reinterpret_cast<device const float4*>(&u), tid, radiance, weight,
                                NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void volSkyCloudLightMSAerosol(device SkyUniforms &u [[buffer(0)]],
                                      device const float4* skyLUT [[buffer(1)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 radiance[16];
    threadgroup float  weight[16];
    volSkyCloudLightImpl<true>(u, skyLUT, tid, radiance, weight, NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

// Sun disk — a soft circular hotspot anchored to the sun's 3D direction.
//
// History note: an earlier revision drew this in equirect uv-space to dodge
// a "twin suns at opposite screen edges" bug. That bug was caused by
// SceneKit flat-mapping the equirect when bound as
// `scene.background.contents` — content near the u = 0 / u = 1 seam appeared
// at *both* left & right of the rendered viewport simultaneously. The fix
// is in the Swift side now: `VolumetricCloudRenderer.makeSkyDome()` wraps
// the texture onto an inside-facing SCNSphere instead, which is a true
// panoramic projection (u = 0 and u = 1 are physically the same point on
// the sphere). With the dome, dot-product 3D disks behave correctly across
// the seam, and we can shade the sun by ray direction directly.
inline float3 sunDisk(float3 rayDir, constant SkyUniforms &u) {
    float3 sp = -u.sunDir.xyz;               // direction TO the sun
    if (sp.y < -0.02f) return float3(0.0f);  // sun below horizon

    float cosT = clamp(dot(rayDir, sp), -1.0f, 1.0f);
    // Angular radii (cos thresholds):
    //   core ~3.6° wide  → cos(3.6°)  ≈ 0.998
    //   core inner ~1.5° → cos(1.5°)  ≈ 0.99966
    //   halo ~11° wide   → cos(11°)   ≈ 0.9816
    //   halo inner = core outer
    float core = smoothstep(0.998f,  0.99966f, cosT) * 8.0f;
    float halo = smoothstep(0.9816f, 0.998f,   cosT) * 0.6f;
    return u.sunColor.xyz * (core + halo) * u.sunColor.w;
}

// ── Night sky ────────────────────────────────────────────────────────────────

// Procedural star field. Each cell on a latitude–longitude grid has a small
// chance of containing a star; within the cell the star is placed at a
// random sub-cell offset so they read as a Poisson disk, not a lattice.
// `brightness` is nightParams.x — 0 for day, 1 for a clear dark sky.
inline float3 starField(float3 rayDir, float brightness) {
    if (brightness <= 0.0f) return float3(0.0f);

    // Map ray direction to latitude/longitude in degrees so one cell ≈ 0.4°.
    float az = atan2(rayDir.z, rayDir.x);
    float el = asin(clamp(rayDir.y, -1.0f, 1.0f));
    float2 uv = float2((az + M_PI_F) * (450.0f / (2.0f * M_PI_F)),
                        (el + M_PI_F * 0.5f) * (225.0f / M_PI_F));
    int2 ip = int2(floor(uv));
    float2 fp = uv - float2(ip);

    float3 result = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = ip + int2(dx, dy);
            uint h = hash3(int3(cell.x, cell.y, 17));
            // ~4% chance of a star per cell (10/256 ≈ 3.9%).
            if ((h & 0xFFu) < 10u) {
                float2 starPos = float2(
                    float((h >> 8u)  & 0xFFu) / 255.0f,
                    float((h >> 16u) & 0xFFu) / 255.0f
                );
                float2 d   = fp - (float2(dx, dy) + starPos);
                float  d2  = dot(d, d);
                // Two-lobe profile: tight bright core + soft halo. Without
                // the halo, a sub-texel star either hits or misses a texel
                // and the equirect bilinear filter smears it into a chunky
                // square. The halo guarantees the star always footprints
                // several texels and reads as a sparkle, especially after
                // the camera's bloom pass hits it.
                float  core = exp(-d2 * 160.0f);
                float  halo = exp(-d2 * 6.0f) * 0.18f;
                float  lum  = core + halo;
                // Magnitude: 4 bits (h>>28) → 0..15 → 0..1; brighter is rarer.
                float  mag = 1.0f - float((h >> 28u) & 0xFu) / 15.0f;
                // Subtle colour temperature: faint blue tint to cooler stars.
                float3 col = mix(float3(1.0f, 0.92f, 0.72f),
                                 float3(0.78f, 0.87f, 1.0f), mag * mag);
                result += col * lum * (0.25f + 0.75f * mag);
            }
        }
    }
    return result * brightness * 2.2f;
}

// The dome's moon — the SHARED sphere-lit disk (IlluminatoramaNightSky.h `nightMoonDisk`),
// replacing a private copy whose phase shading used the ANGLE around the disc centre
// instead of position across it (a pie-slice "Pac-Man" terminator with a flat dot where
// the angle was undefined). Lit from nightSkyC.xyz: the effective sun that shows the
// host's `moonPhase` — so legacy hosts keep their phase and size, on a real sphere.
inline float3 moonDisk(float3 rayDir, constant SkyUniforms &u, float pixAngle) {
    float intensity = u.nightParams.y;
    if (intensity <= 0.0f) return float3(0.0f);
    return nightMoonDisk(rayDir, normalize(u.moonParams.xyz), u.nightSkyC.xyz,
                         u.nightSkyA.y, intensity, pixAngle);
}

/// This renderer's view of the shared night-sky currency — the ONE place that knows
/// SkyUniforms' packing (the twin of `frameNightSky` / `glassNightSky`).
inline NightSkyParams skyNightParams(constant SkyUniforms &u, float clock) {
    NightSkyParams p;
    p.moonDir        = normalize(u.moonParams.xyz);
    p.toSun          = u.nightSkyC.xyz;
    p.starBrightness = u.nightParams.x;
    p.moonIntensity  = u.nightParams.y;
    p.moonAngRadius  = u.nightSkyA.y;
    p.model          = u.nightSkyA.x;
    p.moonHalo       = u.nightSkyA.z;
    p.earthshine     = u.nightSkyA.w;
    p.milkyWay       = u.nightSkyB.x;
    p.twinkle        = u.nightSkyB.y;
    p.radiance       = u.nightSkyB.z;
    p.clock          = clock;
    p.celestial      = u.nightSkyD;
    p.limitMag       = u.nightSkyE.w;
    return p;
}

/// Stars + moon for one sky ray, for every kernel in this file. Legacy: the dome's star
/// grid (or the screen-res grid when `sharpStars`) and the moon, faded by nightBlend.
/// Physical: the shared physical celestials — stars and the Milky Way only once the sun is
/// down (they wash out against the twilight on their own, so they are NOT scaled by
/// nightBlend), the moon always (a daytime moon is a pale disk, as it is outdoors).
/// `background` = the sky radiance behind the celestials (the washout reference).
inline float3 skyCelestials(float3 rayDir, constant SkyUniforms &u, float pixAngle,
                            float3 background, float clock, bool sharpStars) {
    float nightBlend = u.nightParams.w;
    if (u.nightSkyA.x < 0.5f) {
        if (nightBlend <= 0.0f || rayDir.y <= -0.05f) return float3(0.0f);
        float3 stars = sharpStars ? nightStarField(rayDir, u.nightParams.x, pixAngle)
                                  : starField(rayDir, u.nightParams.x);
        return (stars + moonDisk(rayDir, u, pixAngle)) * nightBlend;
    }
    NightSkyParams p = skyNightParams(u, clock);
    if (nightBlend <= 0.0f) { p.starBrightness = 0.0f; p.milkyWay = 0.0f; }
    return nightCelestials(rayDir, p, pixAngle, background);
}

// ── Light march ─────────────────────────────────────────────────────────────
//
// At each cloud step we shoot 4 short rays toward the sun and accumulate
// optical depth so we can shade the step by how much sunlight survives the
// trip through the cloud body. Distances grow geometrically so the kernel
// captures both fine detail near the sample and bulk extinction further in.

inline float lightMarch(float3 pos,
                         float3 L,              // unit vector TOWARD the light
                         float lightSteps,
                         constant SkyUniforms &u,
                         texture3d<float, access::sample> noiseVol) {
    float thickness = (u.cloudSlab.y - u.cloudSlab.x);
    int steps = max(1, int(lightSteps));
    float stride = thickness / float(steps) * 0.40f;

    float od = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float t = stride * (float(i) + 0.5f) * (1.0f + 0.6f * float(i));
        float3 sp = pos + L * t;
        if (sp.y > u.cloudSlab.y || sp.y < u.cloudSlab.x) break;
        float d = cloudDensity(sp, u, noiseVol);
        od += d * stride;
    }
    return od;
}

// The cumulus deck's light march (`volSkyRender…Cumulus` kernels only — the legacy `lightMarch`
// above is untouched so the legacy kernels compile bit-identically).
inline float cumulusLightMarch(float3 pos, float3 L, float lightSteps,
                               constant SkyUniforms &u,
                               texture3d<float, access::sample> noiseVol) {
    float thickness = (u.cloudSlab.y - u.cloudSlab.x);
    int steps = max(1, int(lightSteps));
    // Real-scale deck: geometric segments (each sample weighted by ITS OWN length — the
    // legacy loop weights growing gaps with one fixed stride) reaching ~2.5 slab
    // thicknesses toward the light, and the optical depth returned in the camera march's
    // units (density × cloudShape.y × 0.4; the caller multiplies by absK).
    float seg = thickness * 0.05f, t0 = 0.0f, od = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float3 sp = pos + L * (t0 + seg * 0.5f);
        if (sp.y > u.cloudSlab.y) break;
        od += cumulusDensityHD(sp, u, noiseVol, i < 2 ? 0.0f : -2.0f) * seg;   // cone field for the tail
        t0 += seg; seg *= 1.85f;
    }
    return od * u.cloudShape.y * 0.4f;
}

// The in-view pass's light march: a SHORT first segment (metres, not 5 % of the slab) so the
// lit/unlit terminator and the crevices between billows resolve at pixel scale — the dome's
// 45 m first step sampled nothing inside the outer ~20 m of a cloud, so every surface within
// that skin got the same light and a cloud read as broad flat tonal plateaus. The first two
// samples see the same high-frequency detail the camera ray does (`hd`), so a wisp shades
// like a wisp.
inline float cumulusLightMarchFine(float3 pos, float3 L, int steps, float firstSeg, float growth,
                                   float hd, float jit, constant SkyUniforms &u,
                                   texture3d<float, access::sample> noiseVol,
                                   bool useOD, texture3d<float, access::sample> odVol, float2 warp, float2 column) {
    // `warp` = cumulusWarp(pos): ONE for the whole march (DH-1876).
    float seg = firstSeg, t0 = 0.0f, od = 0.0f;
    float odCache = 0.0f, odAtCache = 0.0f, cacheW = 0.0f;
    for (int i = 0; i < steps; ++i) {
        // From the fifth segment on (~95 m out) the rest of the way to the sun comes from the
        // cache. Near the box's rim the march carries on and the two are blended.
        if (useOD && i == 4) {
            float edge;
            odCache = cumulusSunODSample(pos + L * t0, u, odVol, edge);
            cacheW = 1.0f - edge;
            if (cacheW >= 1.0f) { od += odCache; break; }
            odAtCache = od;
        }
        // Jittered within its segment (a fresh offset per sample and per accumulated frame): with
        // the samples at FIXED distances, the geometric steps crossed a cloud boundary all at once
        // as the camera sample moved, and the shadow terminator became a hard step between two
        // flat tones — posterization. Jittered and accumulated, the steps integrate to a gradient.
        // (Daydream DH-1871) The long tail segments are SUBDIVIDED: one tap standing in for
        // 100-900 m of cloud made the optical depth a handful of discrete values that jumped
        // wherever a tap entered or left a cloud — the shaded side of every cloud printed as flat
        // tonal patches with hard borders (posterization; measured: jittering the tail alone
        // dissolved them). Two taps per segment past 60 m, four past 300 m, each jittered inside
        // its own slice, so the accumulated export integrates the segment and a single-sample
        // bake still reads it at a quarter of the old quantum.
        // The dome's far slices read the cone field, band-limited to ~300 m, on overlap-weighted
        // world planes - continuous at any count - so three there do what six did (DH-1876).
        int sub = (jit == 0.5f) ? (seg > 300.0f ? 3 : (seg > 20.0f ? 2 : 1))
                                : (seg > 300.0f ? 6 : (seg > 90.0f ? 3 : (seg > 20.0f ? 2 : 1)));   // two taps from the 25 m segment on (was 60 m)
        float slice = seg / float(sub);
        float fhd = i < 2 ? hd : (i < 4 ? -1.0f : -2.0f);   // third tap on the soft lite field too (was the sharp full field)
        bool above = false;
        // UNJITTERED callers (the dome: jit == 0.5) take their subdivided taps on WORLD-FIXED
        // planes across the light direction, each weighted by its overlap with this segment
        // (Daydream DH-1871). Taps at fixed distances from the sample crossed a shadowing cloud's
        // edge one at a time as the sample moved across the dome, and the shadow one cloud cast on
        // another printed as stripes; on shared planes neighbouring texels read the same slices
        // of that cloud and the sum is continuous in the sample position.
        if (sub > 1 && jit == 0.5f) {
            float along = dot(pos, L);
            float n0 = floor((along + t0) / slice);
            for (int k = 0; k <= sub; ++k) {
                float lo = (n0 + float(k)) * slice - along;
                float w = min(lo + slice, t0 + seg) - max(lo, t0);
                if (w <= 0.0f) continue;
                float3 sp = pos + L * (lo + 0.5f * slice);
                if (sp.y > u.cloudSlab.y) { above = true; break; }
                od += (useOD ? cumulusDensityC(sp, warp, column, u, noiseVol, fhd) : cumulusDensityW(sp, warp, u, noiseVol, fhd)) * w;
            }
            if (above) break;
            t0 += seg; seg *= growth;
            continue;
        }
        for (int k = 0; k < sub; ++k) {
            float3 sp = pos + L * (t0 + slice * (float(k) + fract(jit + float(i * 6 + k) * 0.6180339f)));
            if (sp.y > u.cloudSlab.y) { above = true; break; }
            od += (useOD ? cumulusDensityC(sp, warp, column, u, noiseVol, fhd) : cumulusDensityW(sp, warp, u, noiseVol, fhd)) * slice;
        }
        if (above) break;
        t0 += seg; seg *= growth;
    }
    if (cacheW > 0.0f && cacheW < 1.0f) od = odAtCache + mix(od - odAtCache, odCache, cacheW);
    return od * u.cloudShape.y * 0.4f;
}

// Multiple scattering for the cumulus deck (Wrenninge's octaves, as Hillaire uses them): each
// octave sees the optical depth thinned by `a`, contributes `b` of the last and scatters more
// isotropically (`c`). Four octaves with a = 0.3 let light reach well into the body — the
// shadowed flank of a cumulus is a luminous grey with structure, not one flat value — and a
// narrow forward lobe on the single-scattered term draws the SILVER LINING: the thin rim of a
// cloud near the sun glows brighter than its body.
inline float cumulusMS(float od, float cosT, float gF, float gB, float absK, float strength) {
    float a = 1.0f, b = 1.0f, c = 1.0f, lum = 0.0f;
    for (int o = 0; o < 4; ++o) {
        float ph = hg(cosT, gF * c) + 0.5f * hg(cosT, gB * c);
        lum += b * exp(-od * absK * a) * ph;
        a *= 0.36f; b *= 0.46f * strength; c *= 0.45f;   // b 0.6 -> 0.46: each octave may not scatter more than it lets through (Hillaire 2016 p41) - the excess was sunlight leaking into shade, so a low sun's shade was as cream as its lit face;   // 0.25 let the deep octaves through almost unshadowed: at a low sun the shaded side came out as warm as the lit one (DH-1871)
    }
    return lum + 0.1f * exp(-od * absK) * hg(cosT, 0.88f);
}

// Everything that lights one cumulus sample (sun + moon + sky fill), shared by the dome and the
// in-view pass so the two agree. `fine` = the in-view pass's short-step light march (with `hd`
// detail); the dome keeps the coarse one its texels can resolve.
struct CumulusLightIn {
    float3 sunIrr; float3 sunL; float cosT; bool sunActive;
    float3 moonL; float cosM; float phaseM; float moonGain; bool moonActive;
    float3 ambCol; float ambient;
    float gF, gB, absK, msStrength;
};
// The two-hemisphere sky fill of a cumulus sample, shared by the procedural and the sculpted deck
// (DH-1893). `vis` = open sky above (0…1), `fillFloor` = the shade's floor from the open air below.
inline float3 cumulusFill(float3 pos, thread const CumulusLightIn &L, float vis, float fillFloor,
                          constant SkyUniforms &u) {
    float hh = saturate((pos.y - u.cloudSlab.x) / max(u.cloudSlab.y - u.cloudSlab.x, 1e-3f));
    // TWO-HEMISPHERE FILL (Hillaire 2016 p35-36; Bouthors 2008 p7): a crown and an exposed flank
    // are lit by the sky ABOVE (blue), a base by the whole surround (sky mean + ground). The
    // fill keeps its luminance and takes the upper sky's HUE with height and exposure, so a
    // low sun gives warm lit faces and blue-grey shade instead of one cream.
    float3 ambCol = L.ambCol;
    if (u.skyGrade.z > 0.5f) {
        float3 up = float3(u.cloudLitSun.w, u.cloudLitAmbient.w, u.cloudLitGround.w);
        float  lumA = dot(ambCol, float3(0.2126f, 0.7152f, 0.0722f));
        float  lumU = max(dot(up, float3(0.2126f, 0.7152f, 0.0722f)), 1e-6f);
        // Under a deck that covers the sky, what surrounds a cloud is other cloud, not blue sky:
        // the fill goes neutral with coverage cubed (0.42 -> 7 %, 0.96 -> 88 %). Without it an
        // overcast deck read slate-blue unless the host's grey lever was on (DH-1873).
        float  cv = saturate(u.cloudShape.x);
        float  grey = max(clamp(u.skyZenith.w, 0.0f, 1.0f), cv * cv * cv);
        ambCol = mix(ambCol, up * (lumA / lumU), mix(0.45f, 1.0f, hh) * (1.0f - grey));
        ambCol = mix(ambCol, float3(lumA), cv * cv * cv);
    }
    return ambCol * L.ambient * mix(0.42f, 1.25f, hh * hh * (3.0f - 2.0f * hh)) * mix(fillFloor, 1.0f, vis);   // base 0.45 -> 0.62: bases measured 0.45x clear sky at 3 pm, real ones 0.6x+ (DH-1871)
}

inline float3 cumulusSampleLight(float3 pos, thread const CumulusLightIn &L, float lightSteps,
                                 bool fine, bool fineProbe, float hd, float jit, constant SkyUniforms &u,
                                 texture3d<float, access::sample> noiseVol,
                                 bool useOD, texture3d<float, access::sample> odVol) {
    float thickness = max(u.cloudSlab.y - u.cloudSlab.x, 1e-3f);
    float3 c = float3(0.0f);
    // This sample's column, once: the light marches' warp, and the whole of the five probes'.
    float2 warp = cumulusWarp(pos, u, noiseVol);
    float2 column = cumulusColumn(pos, warp, u, noiseVol);
    if (L.sunActive) {
        float od = fine ? cumulusLightMarchFine(pos, L.sunL, int(lightSteps), 6.0f, 2.05f, hd, jit, u, noiseVol, useOD, odVol, warp, column)
                        : cumulusLightMarch(pos, L.sunL, lightSteps, u, noiseVol);
        float lit = cumulusMS(od, L.cosT, L.gF, L.gB, L.absK, max(L.msStrength, 0.0f));
        c += L.sunIrr * lit;
        // The diffusely transmitted share (two-stream: T ≈ 1 / (1 + 0.75·τ·(1 − g))) — why a
        // cumulus base is luminous grey rather than black; only the part above the direct term.
        float tau = od * L.absK;
        float tdiff = max(1.0f / (1.0f + 0.11f * tau) - exp(-tau), 0.0f);
        float covD = saturate(u.cloudShape.x);
        // 0.12 -> 0.40 at low coverage (Daydream DH-1871): this is the one term that falls off
        // SLOWLY with the cloud above a sample (1/(1+k tau), against the direct term's exp), so it
        // is what grades a belly from its thin edge to its thick core. At 0.12 it was invisible
        // under the flat sky fill and every underside was one grey behind a bright rim.
        c += L.sunIrr * (tdiff * max(-u.sunDir.y, 0.0f) * 0.30f * mix(0.30f, 1.0f, covD * covD * covD));
    }
    if (L.moonActive) {
        float odM = fine ? cumulusLightMarchFine(pos, L.moonL, int(lightSteps), 6.0f, 2.05f, 0.0f, jit, u, noiseVol, false, odVol, warp, column)
                         : cumulusLightMarch(pos, L.moonL, lightSteps, u, noiseVol);
        float lit = (L.msStrength > 0.0f) ? cumulusMS(odM, L.cosM, L.gF, L.gB, L.absK, L.msStrength)
                                          : exp(-odM * L.absK) * L.phaseM;
        c += float3(0.62f, 0.70f, 0.92f) * L.moonGain * lit;
    }
    // Sky fill: reaches a cloud's crown and barely its base, AND is shadowed by the cloud above
    // the sample — a two-tap probe straight up. The height ramp alone lit every flank of a
    // cloud with one value (the flat grey interiors); the probe puts the folds between billows
    // in their own shade and leaves the exposed crowns bright.
    // `fineProbe`: the in-view pass's single lite tap; the dome keeps its two full-field taps even
    // when it runs the fine light march (DH-1871) — the probe sets how grey an overcast underside
    // reads, and the dome's is the calibrated one.
    float up = fineProbe
        ? cumulusDensityC(pos + float3(0.0f, 0.06f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.14f * thickness)
        // Three taps of the SOFT lite field (was two of the sharp full field): against the sharp
        // edge, "is there cloud 45 m / 180 m above me" flipped across a hard line, and the fill
        // it gates printed each underside as a flat dark patch with a crisp border - the live
        // dome's posterization (Daydream DH-1871; the export's jittered probe never showed it).
        : cumulusDensityC(pos + float3(0.0f, 0.025f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.04f * thickness)
          + cumulusDensityC(pos + float3(0.0f, 0.08f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.05f * thickness)
          + cumulusDensityC(pos + float3(0.0f, 0.16f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.05f * thickness);
    float vis = exp(-up * u.cloudShape.y * 0.4f * L.absK * 0.35f);
    // RELIEF IN THE SHADE (Daydream DH-1871): the probe above only looks up, and under a belly
    // the answer is "cloud" everywhere, so a whole underside took one fill value - a flat grey
    // plateau below a bright top (two-tone, posterized). A second probe looks DOWN: a bulge with
    // open air under it takes the light from below and the sides (ground, horizon sky), a fold
    // between bulges does not. The fill's floor follows it, so the shade carries the relief.
    float dn = fineProbe
        ? cumulusDensityC(pos - float3(0.0f, 0.05f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.10f * thickness)
        : cumulusDensityC(pos - float3(0.0f, 0.02f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.04f * thickness)
          + cumulusDensityC(pos - float3(0.0f, 0.07f * thickness, 0.0f), warp, column, u, noiseVol, -1.0f) * (0.06f * thickness);
    float visDn = exp(-dn * u.cloudShape.y * 0.4f * L.absK * 0.6f);
    float fillFloor = 0.12f + 0.40f * visDn;
    return c + cumulusFill(pos, L, vis, fillFloor, u);
}

// ── Sculpted cumulus (DH-1893): baked puff field + light volumes ──────────────────────────
#include "CloudSculpt.h"
#include "CloudSculptBake.h"

// A legacy dome kernel's stand-in (never read: the legacy body never touches the deck's sculpt).
inline CloudSculpt sculptNone(texture3d<float, access::sample> t, constant SkyUniforms &u) {
    CloudSculpt c; c.field0 = t; c.field1 = t; c.field2 = t; c.light0 = t; c.light1 = t; c.light2 = t;
    c.p = reinterpret_cast<constant CloudSculptParams*>(&u);
    return c;
}
inline float cumulusDensityS(float3 pos, constant SkyUniforms &u, texture3d<float, access::sample> noiseVol,
                             float hd, thread const CloudSculpt &cs) {
    return sculptOn(cs) ? sculptDensity(pos, hd, u, noiseVol, cs) : cumulusDensityHD(pos, u, noiseVol, hd);
}
#define SCULPT_DOME_ARGS \
    texture3d<float, access::sample> sf0 [[texture(3)]], texture3d<float, access::sample> sf1 [[texture(4)]], \
    texture3d<float, access::sample> sf2 [[texture(5)]], texture3d<float, access::sample> sl0 [[texture(6)]], \
    texture3d<float, access::sample> sl1 [[texture(7)]], texture3d<float, access::sample> sl2 [[texture(8)]], \
    constant CloudSculptParams &sculptP [[buffer(4)]],
#define SCULPT_INVIEW_ARGS \
    texture3d<float, access::sample> sf0 [[texture(4)]], texture3d<float, access::sample> sf1 [[texture(5)]], \
    texture3d<float, access::sample> sf2 [[texture(6)]], texture3d<float, access::sample> sl0 [[texture(7)]], \
    texture3d<float, access::sample> sl1 [[texture(8)]], texture3d<float, access::sample> sl2 [[texture(9)]], \
    constant CloudSculptParams &sculptP [[buffer(4)]],
#define SCULPT_MAKE CloudSculpt{sf0, sf1, sf2, sl0, sl1, sl2, &sculptP, u.windTime.xy * u.windTime.z * u.windTime.w}

// Optical depth from a march position TOWARD a finite point light (a burst /
// shell head), so the burst's in-scatter can be occluded by the cloud between
// the sample and the light. This is what turns a flat "glow added everywhere"
// into REAL volumetric lighting from within: a burst inside a bank lights the
// near interior bright and leaves its far side / the crevices shadowed (the
// backlit silver-lining rim + shafts), and a burst behind a thick bank is
// blocked instead of glowing through it. Distance-aware (unlike the directional
// `lightMarch`): marches toward the actual world position, capped at a couple
// of slab thicknesses so a distant burst's march stays local and cheap. Returns
// optical depth in the same UNSCALED units as `lightMarch` (caller applies absK).
inline float burstLightMarch(float3 pos, float3 lightPos, int steps,
                             constant SkyUniforms &u,
                             texture3d<float, access::sample> noiseVol) {
    float3 toL = lightPos - pos;
    float dist = length(toL);
    if (dist < 1e-3f) return 0.0f;
    float3 dir = toL / dist;
    float marchDist = min(dist, (u.cloudSlab.y - u.cloudSlab.x) * 2.0f);
    float stride = marchDist / float(max(1, steps));
    float od = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float t = stride * (float(i) + 0.5f);
        od += cloudDensity(pos + dir * t, u, noiseVol) * stride;
    }
    return od;
}

// ── Burst-light in-scatter ──────────────────────────────────────────────────
//
// Point lights INSIDE / BELOW the cloud volume (fireworks bursts, rising
// shells). At each march step we sum single-scattered radiance from every
// live light: quadratic radial falloff inside the light's influence radius ×
// the burst's age-decay envelope. Isotropic phase — with many coloured
// lights at arbitrary positions a directional HG lobe per light costs more
// than it reads; isotropic single scattering is the honest cheap model and
// is what makes a burst below the deck glow the cloud BASE while a shell
// inside the slab lights the interior around itself.
//
// `VSBurstLight` is a byte-for-byte mirror of the shared 48-byte BurstLight
// struct in BurstLightField.metal / BurstLightField.swift (structs don't
// link across Metal translation units, so the mirror is local; the layout
// is the contract). Falloff math mirrors `sampleBurstField` there.

struct VSBurstLight {
    float4 positionIntensity;  // xyz = world position (m), w = peak intensity
    float4 colorAge;           // rgb = base colour, a = age (s) since detonate
    float4 radiusLifePad;      // x = max influence radius (m), y = lifespan (s)
};

// Equirect debug background — a tiled neon checker keyed on direction, painted
// BEHIND the clouds when atmosphereParams.z > 0.5. Cloud transmittance
// modulates how much shows through, so sky GAPS glow neon and cloud BODIES
// occlude it: a direct read of the deck's silhouette + density independent of
// the fireworks. (debug-containment-neon technique.)
inline float3 neonDebugBackground(float3 dir) {
    // ~18 cells around the azimuth, ~9 up the elevation.
    float az = atan2(dir.z, dir.x);                 // (-π, π]
    float el = asin(clamp(dir.y, -1.0f, 1.0f));     // (-π/2, π/2)
    float u = (az + 3.14159265f) / (2.0f * 3.14159265f);
    float v = (el + 1.5707963f) / 3.14159265f;
    int cx = int(floor(u * 18.0f));
    int cy = int(floor(v * 9.0f));
    int parity = (cx + cy) & 1;
    // Two saturated neons per parity, varied by cell so adjacent cells differ.
    float3 a = (parity == 0) ? float3(1.0f, 0.0f, 1.0f)   // magenta
                             : float3(0.0f, 1.0f, 0.4f);  // green
    float3 b = (parity == 0) ? float3(0.0f, 0.8f, 1.0f)   // cyan
                             : float3(1.0f, 0.55f, 0.0f); // orange
    float pick = float((cx * 7 + cy * 13) & 1);
    return mix(a, b, pick) * 0.6f;
}

// Per-RAY cap on simultaneously-marched lights. The cull below keeps only
// lights whose influence sphere intersects this ray's slab segment — for a
// typical fireworks frame that's 0–3 of the buffer's ≤24, so the per-step
// cost is near-zero instead of count×steps (the naive per-step loop over a
// 64-light buffer was ~8 billion light evaluations per 2 k dome render — the
// GPU-saturating mistake this cull exists to prevent).
constant constexpr uint kVSMaxRayLights = 8u;

// Evaluate one light's single-scatter contribution at a march position.
// Falloff mirrors `sampleBurstField` in BurstLightField.metal: quadratic
// radial inside maxR × the burst's flash-then-decay age envelope.
inline float3 burstLightEval(float3 worldPos, VSBurstLight L) {
    float intensity = L.positionIntensity.w;
    float maxR      = L.radiusLifePad.x;
    float life      = L.radiusLifePad.y;

    float3 d = worldPos - L.positionIntensity.xyz;
    float dist = length(d);
    if (dist >= maxR) return float3(0.0f);

    // Bounded ~inverse-square falloff. A quartic (rT⁴) collapsed to near-zero by
    // mid-radius, so a burst detonating in a clear GAP barely reached the cumulus
    // banks a few tens of metres away (scene-reviewer: burst colour not reaching
    // the deck). Quadratic (rT²) is broader and closer to a real 1/d² emitter, so
    // the burst lights the banks around it — and the burst-occlusion light-march
    // now shapes that reach realistically (near side bright, far side / crevices
    // shadowed), so the broad form no longer reads as a flat even wash.
    float rT = 1.0f - dist / maxR;
    float rFall = rT * rT;

    float ageT = L.colorAge.a / life;
    float ageScale;
    if (ageT < 0.08f) {
        ageScale = 1.0f;
    } else {
        float k = (ageT - 0.08f) / 0.92f;
        ageScale = (1.0f - k);
        ageScale = ageScale * ageScale;
    }

    return L.colorAge.rgb * (intensity * rFall * ageScale);
}

// ── Main kernel ─────────────────────────────────────────────────────────────

// The dome / IBL kernel body, compiled twice (`kMS`): `volSkyRender` is the single-scatter sky
// with NO multiple-scattering code in it at all — measured: a runtime branch to the MS path, even
// one never taken, changes how the compiler schedules the rest of this kernel under fast-math
// (last-bit differences in the cloud march), so only separate instantiations keep the flag-off
// output bit-identical. `volSkyRenderMS` adds the LUT sky (`Params.atmosphereMultipleScattering`).
// The same holds for the Mie medium `M`: `volSkyRender` / `volSkyRenderMS` are instantiated with
// the built-in constants, `volSkyRenderAerosol` / `volSkyRenderMSAerosol` with the host's aerosol
// (`Params.atmosphereAerosol`) — four kernels, one body.
// Write `c` to the run of n texels starting at `gid` along its row (n = 1: the texel itself).
inline void skyWriteRun(texture2d<float, access::write> t, float4 c, uint2 gid, uint n, uint W) {
    for (uint x = 0u; x < n; ++x) {
        uint2 q = gid + uint2(x, 0u);
        if (q.x < W) t.write(c, q);
    }
}

template <bool kMS, typename M, bool kCumulus = false>
inline void volSkyRenderImpl(texture2d<float, access::write>  outTex,
                             texture3d<float, access::sample> noiseVol,
                             texture3d<float, access::sample> sunOD,   // cumulus kernels: the sun optical-depth cache; the others pass noiseVol and never read it
                             thread const CloudSculpt &cs,             // cumulus kernels: the sculpted deck (DH-1893); the others pass sculptNone
                             constant SkyUniforms &u,
                             device const VSBurstLight* burstLights,
                             device const float4* skyLUT,
                             uint2 gid, M m) {
    uint W = outTex.get_width();
    uint H = outTex.get_height();
    if (gid.x >= W || gid.y >= H) return;
    const bool sunODOK = kCumulus && cumulusSunODUsable(u);

    // Flat studio background — bypass atmosphere/sun/clouds/stars entirely and write one
    // constant colour to every texel. Feeds BOTH the visible dome and the small IBL bake
    // (same kernel, two dispatch resolutions — see `VolumetricCloudRenderer.render(params:)`),
    // so this flattens ambient lighting too, not just what the camera sees behind the scene.
    if (u.studioParams.w > 0.5f) {
        outTex.write(float4(u.studioParams.xyz, 1.0f), gid);
        return;
    }

    // FEWER COLUMNS TOWARD THE ZENITH (Daydream DH-1876). An equirect row at elevation e spans
    // cos(e) of the equator's arc with the same texel count, so above 60 degrees every texel is
    // under half the angular width of one at the horizon, and above 75.5 under a quarter: a
    // third of a 4096-wide dome's sky texels were redundant. There the first W/n threads of a
    // row each take a run of n texels and the rest return (COMPACTED: the GPU runs a row's
    // threads in lockstep groups, so only whole idle groups are free). Angular resolution never
    // drops below the horizon's own. Small domes (the IBL bake) are untouched.
    uint runN = 1u;
    if (kCumulus && W > 2048u && u.atmosphereParams.z <= 0.5f) {
        float ce0 = cos((0.5f - (float(gid.y) + 0.5f) / float(H)) * 3.14159265f);
        runN = ce0 < 0.25f ? 4u : (ce0 < 0.5f ? 2u : 1u);
        if (gid.x >= W / runN) return;
        gid.x *= runN;
    }

    // Equirect: u in [0, 2π), v in [+π/2, -π/2] so the texture's top row maps
    // to looking straight up. SceneKit wraps an equirect background such that
    // the +X direction in world space lines up with the texture's seam (u=0).
    float2 uv = (float2(gid) + float2(0.5f * float(runN), 0.5f)) / float2(W, H);   // the centre of this texel's run
    float az = uv.x * (2.0f * 3.14159265f);
    float el = (0.5f - uv.y) * 3.14159265f;          // +π/2 at top, -π/2 at bottom

    float ce = cos(el);
    float3 rayDir = float3(ce * cos(az), sin(el), ce * sin(az));

    // ── Atmosphere + sun ─────────────────────────────────────────────
    bool debugBG = u.atmosphereParams.z > 0.5f;
    float3 sky;
    float lavaW = 0.0f;
    float3 lavaCol = float3(0.0f);
    if (debugBG) {
        // Neon tiled background BEHIND the clouds — isolates the deck
        // silhouette + density (sky gaps glow, cloud bodies occlude).
        sky = neonDebugBackground(rayDir);
    } else {
        // Mode selects the faked gradient (0) or the physical Nishita march (1).
        // lavaA.x = the lamp's weight: 1 = the lamp alone (the atmosphere is skipped); between 0
        // and 1 the full sky is rendered and cross-faded to the lamp at every write below.
        lavaW = saturate(u.lavaA.x);
        if (lavaW > 0.0f) lavaCol = lavaLampSky(rayDir, u.lavaA.y, u);
        if (lavaW >= 1.0f) {
            sky = lavaCol;   // the lamp replaces the atmosphere: skip it
        } else {
            sky = (u.atmosphereParams.x > 0.5f)
                ? nishitaAtmosphereColor(rayDir, u, skyLUT, kMS, m)
                : atmosphereColor(rayDir, u) + (rayDir.y >= 0.0f ? nightSkyGlow(rayDir, u, m) : float3(0.0f));
            sky += sunDisk(rayDir, u);
        }

        // ── Night sky: stars + moon (additive, gated by nightBlend) ──
        // Skipped when the host renders the analytic screen-res night sky
        // instead (cloudExtra2.y = 0) — the dome-baked copies would only be
        // magnified into blobs behind the crisp ones.
        // One dome texel's angular size sets the star point-spread / moon limb AA.
        if (u.cloudExtra2.y > 0.5f)
            sky += skyCelestials(rayDir, u, 2.0f * M_PI_F / float(W), sky, u.windTime.w, false);
        sky = applyCirrus(sky, u.cameraPos.xyz, rayDir, u.lavaA.y, u, noiseVol, u.cirrusC.x, skyLUT, kMS);
    }

    // Compute ray–slab entry and exit (slab is infinite in XZ). Rays
    // pointing down don't intersect the slab from below, so they short-
    // circuit to "no cloud" — but we don't apply a hard horizon cutoff:
    // a smoothstep on (yCos) blends the cloud contribution into the
    // atmosphere as the ray approaches grazing, which kills the hard
    // horizon-band artifact that an `if (yCos < eps)` early-out creates.
    float yCos = rayDir.y;
    float3 ro = u.cameraPos.xyz;
    float baseY = u.cloudSlab.x;
    float topY  = u.cloudSlab.y;

    // Slab intersection for all three camera altitudes. The original code
    // early-returned for any camera above the slab (`ro.y > topY`), which
    // made the deck vanish entirely from elevated / top-down cameras — the
    // documented "camera above slab" failure. Downward rays now march the
    // slab top→base; rays inside the slab march toward whichever boundary
    // they exit.
    float tEnter, tExit;
    if (ro.y < baseY) {
        // Below the deck: only upward rays can reach it.
        if (yCos < 0.01f) {
            skyWriteRun(outTex, float4(mix(sky, lavaCol, lavaW), 1.0f), gid, runN, W);
            return;
        }
        tEnter = (baseY - ro.y) / yCos;
        tExit  = (topY  - ro.y) / yCos;
    } else if (ro.y <= topY) {
        // Inside the slab — march from the camera to the exit boundary.
        tEnter = 0.0f;
        if (yCos > 0.001f) {
            tExit = (topY - ro.y) / yCos;
        } else if (yCos < -0.001f) {
            tExit = (baseY - ro.y) / yCos;
        } else {
            // Horizontal ray inside the slab — capped by marchLen below.
            tExit = (topY - baseY) * 4.0f;
        }
    } else {
        // Above the deck: only downward rays can reach it.
        if (yCos > -0.01f) {
            skyWriteRun(outTex, float4(mix(sky, lavaCol, lavaW), 1.0f), gid, runN, W);
            return;
        }
        tEnter = (topY  - ro.y) / yCos;
        tExit  = (baseY - ro.y) / yCos;
    }
    tEnter = max(tEnter, 0.0f);
    if (tExit <= tEnter) {
        skyWriteRun(outTex, float4(mix(sky, lavaCol, lavaW), 1.0f), gid, runN, W);
        return;
    }

    // ── Cloud march ──────────────────────────────────────────────────
    int   steps   = max(1, int(u.marchBudgets.x));
    // Cap on march length so grazing-horizon rays don't traverse the
    // entire slab — long horizon paths over-integrate density and
    // produce a hard rectangular-tower band on the equator. Capping at
    // a few × the slab thickness lets clouds fade into the haze near
    // the horizon, matching real aerial perspective.
    float thickness = topY - baseY;
    // (Daydream DH-1871) Cumulus marches up to 14 thicknesses: capped at 4, a ray 5 degrees above
    // the horizon (11 km through a 1 km slab) stopped a third of the way up, so every distant
    // cloud showed only its bottom slice - a stack of flat shelves. The longer rays take up to
    // twice the steps, so their step length grows at most 1.75x.
    float marchCap  = kCumulus ? thickness * 14.0f : thickness * 4.0f;
    float marchLen  = min(tExit - tEnter, marchCap);
    if (kCumulus) steps = int(float(steps) * clamp(marchLen / (thickness * 4.0f), 1.0f, 2.0f));
    float dt        = marchLen / float(steps);
    float3 step   = rayDir * dt;
    float3 pos    = ro + rayDir * tEnter;

    // Per-pixel jitter to break up step banding without true temporal accum.
    float jitter = fract(sin(dot(float2(gid), float2(12.9898f, 78.233f))) * 43758.5453f);
    // Cumulus: no per-texel jitter — neighbouring dome texels sampling different depths turned
    // every silhouette into a ragged, texel-sized fringe once magnified onto a hero frame. Its
    // 96-step march does not band.
    if (!kCumulus) pos += step * (jitter * 0.6f - 0.3f);

    float3 lum = float3(0.0f);
    float trans = 1.0f;
    const bool cumulus = kCumulus;   // a compile-time variant (see the kernels below)
    float hitDist = 0.0f, hitW = 0.0f;   // opacity-weighted distance (cumulus aerial perspective)

    float gF   = u.lighting.x;
    float gB   = u.lighting.y;
    float absK = max(0.05f, u.lighting.z);
    float powd = u.lighting.w;
    float lightSteps = u.marchBudgets.y;
    float densityScale = u.cloudShape.y;
    float ambient = u.cloudShape.w;
    float msStrength = u.cloudExtra2.x;   // 0 = single-scatter (legacy)

    float cosT = clamp(dot(rayDir, -u.sunDir.xyz), -1.0f, 1.0f);
    float phase = hg(cosT, gF) + 0.5f * hg(cosT, gB);

    // Sun is "active" only if it has colour — night decks (sunColor ≈ 0) skip
    // the sun light-march entirely (it would contribute nothing but cost a
    // full secondary march per dense step).
    // Atmosphere-lit deck (`cloudLightingFromAtmosphere`): the irradiance + fill the GPU
    // derived from the nishita march; otherwise the host's hand-set sun and zenith.
    bool   physLit = u.skyGrade.z > 0.5f;
    float3 sunIrr  = physLit ? u.cloudLitSun.xyz : u.sunColor.xyz * u.sunColor.w;
    float3 ambBase = physLit ? u.cloudLitAmbient.xyz : u.skyZenith.xyz;
    bool sunActive = (sunIrr.x + sunIrr.y + sunIrr.z) > 1e-3f;

    // Moon as the deck's DIRECTIONAL light at night: a real lit near-face /
    // shadowed far-face is what makes a cloud read as cumulus rather than a
    // flat ambient blob. moonParams.xyz points TOWARD the moon; the directional
    // light-march reuses the same geometry as the sun. Gain in atmosphereParams.w.
    float  moonGain = u.atmosphereParams.w;
    bool   moonActive = moonGain > 1e-3f;
    float3 moonL = normalize(u.moonParams.xyz);
    float  cosM = clamp(dot(rayDir, moonL), -1.0f, 1.0f);
    float  phaseM = hg(cosM, gF) + 0.5f * hg(cosM, gB);
    // Mild multiple-scattering floor: enough that deep back-scatter angles
    // aren't pitch black, but LOW so the directional self-shadow contrast (lit
    // crowns vs dark crevices/undersides) survives — that contrast is what
    // makes a cloud read as a real volume rather than a flat-lit balloon. (A
    // strong floor flattened them into fake-looking blobs.)
    phaseM = mix(phaseM, 0.5f, 0.25f);
    constexpr float3 kMoonTint = float3(0.62f, 0.70f, 0.92f);  // cool moonlight

    // ── Per-ray burst-light cull ─────────────────────────────────────
    // One ray–sphere test per light per PIXEL (not per step): keep only
    // lights whose influence sphere intersects this ray's slab segment.
    // Dead / expired entries are dropped here too, so the march loop's
    // inner evaluation does no liveness checks at all.
    uint  burstCount = uint(max(0.0f, u.marchBudgets.z));
    float burstGain  = u.marchBudgets.w;
    VSBurstLight rayLights[kVSMaxRayLights];
    uint rayLightCount = 0u;
    {
        float3 segStart = ro + rayDir * tEnter;
        for (uint i = 0u; i < burstCount && rayLightCount < kVSMaxRayLights; ++i) {
            VSBurstLight L = burstLights[i];
            if (L.positionIntensity.w <= 0.0f || L.radiusLifePad.x <= 0.0f) continue;
            if (L.colorAge.a >= L.radiusLifePad.y) continue;
            float3 toL  = L.positionIntensity.xyz - segStart;
            float tProj = clamp(dot(toL, rayDir), 0.0f, marchLen);
            float3 off  = toL - rayDir * tProj;
            float  r    = L.radiusLifePad.x;
            if (dot(off, off) < r * r) {
                rayLights[rayLightCount++] = L;
            }
        }
    }

    bool wasEmpty = true;
    for (int i = 0; i < steps; ++i) {
        if (trans < 0.01f) break;

        // (DH-1871) Near clouds take the first fine-detail octave in the dome too: a dome texel
        // is ~0.18°, 6–16 m at 2–5 km, and the octave's cells are tens of metres — resolvable up
        // close, pure aliasing far away, so it fades out with range.
        float domeHD = 1.0f - smoothstep(2500.0f, 8000.0f, length(pos - ro));
        float dRaw = kCumulus ? cumulusDensityS(pos, u, noiseVol, domeHD, cs) : cloudDensity(pos, u, noiseVol);
        if (kCumulus) {
            // ENTRY REFINEMENT (Daydream DH-1871): the dome takes one unjittered sample train per
            // texel, so where a ray first met a cloud was quantized to the step (20-150 m) and the
            // count of samples inside it changed across hard lines - contour bands and ribs printed
            // through every cloud. On the first sample inside a cloud, bisect back to its surface
            // (3 taps) and restart the train half a step in: samples are then placed relative to
            // the cloud, not to the ray's grid, and neighbouring texels agree.
            if (dRaw > 0.0f && wasEmpty && i > 0) {
                float3 lo = pos - step, hi = pos;
                for (int b = 0; b < 3; ++b) {
                    float3 mid = 0.5f * (lo + hi);
                    if (cumulusDensityS(mid, u, noiseVol, domeHD, cs) > 0.0f) hi = mid; else lo = mid;
                }
                pos = hi + step * 0.5f;
                dRaw = cumulusDensityS(pos, u, noiseVol, domeHD, cs);
            }
            wasEmpty = dRaw <= 0.0f;
        }
        float density = dRaw * densityScale;

        // World-anchored radial fade: bound the infinite slab to a finite disc
        // around a fixed world point (the burst zone), so the deck is the same
        // finite scattered field from every camera and never piles up at the
        // horizon. (Preferred over the camera-distance fade below, which faded
        // the deck out from far cameras like the top-down.)
        if (u.cloudField.w > 0.0f) {
            float dC = length(pos.xz - u.cloudField.xy);
            density *= 1.0f - smoothstep(u.cloudField.z, u.cloudField.w, dC);
        }
        // Camera-distance fade (legacy / optional; both gated, 0 = off).
        {
            float fadeNear = u.cloudDetail.z;
            float fadeFar  = u.cloudDetail.w;
            if (fadeNear > 0.0f || fadeFar > 0.0f) {
                float distCam = length(pos - ro);
                if (fadeNear > 0.0f) density *= smoothstep(0.0f, fadeNear, distCam);
                if (fadeFar  > 0.0f) density *= 1.0f - smoothstep(fadeFar, fadeFar * 1.8f, distCam);
            }
        }

        if (density > (cumulus ? 1e-6f : 0.001f)) {
            float3 sunContrib = float3(0.0f), moonContrib = float3(0.0f), ambientContrib = float3(0.0f);
            if (kCumulus) {
                // Shared with the in-view pass (`cumulusSampleLight`) so the two agree.
                CumulusLightIn li;
                li.sunIrr = sunIrr; li.sunL = -u.sunDir.xyz; li.cosT = cosT; li.sunActive = sunActive;
                li.moonL = moonL; li.cosM = cosM; li.phaseM = phaseM; li.moonGain = moonGain;
                li.moonActive = moonActive;
                float  ambGreyC = clamp(u.skyZenith.w, 0.0f, 1.0f);
                float  ambLumC  = dot(ambBase, float3(0.2126f, 0.7152f, 0.0722f));
                li.ambCol = mix(ambBase, float3(ambLumC), ambGreyC); li.ambient = ambient;
                li.gF = gF; li.gB = gB; li.absK = absK; li.msStrength = msStrength;
                // The FINE light march in the dome too (DH-1871): the coarse one's first sample sat
                // 5 % of the slab (tens of metres) in, so every surface inside that skin got one
                // light value. The dome is baked only when the sky changes, so it can afford the
                // short first segments and the subdivided tail. No jitter: a dome texel is one
                // sample, and a hashed offset printed as grain (measured).
                sunContrib = sculptOn(cs) ? sculptSampleLight(pos, li, domeHD, 0.5f, u, noiseVol, cs)
                                          : cumulusSampleLight(pos, li, lightSteps, true, false, domeHD, 0.5f, u, noiseVol, sunODOK, sunOD);
            } else {
                // Powder — darken the lit side of dense regions so the cumulus
                // silhouette pops against the sky (Schneider).
                float powder = 1.0f - exp(-density * 2.0f * (1.0f + powd * 4.0f));
                // Cumulus: `density` is an extinction per METRE there, so the legacy formula would
                // darken every sample by ~70 %. And no powder at all: on a sky backdrop it darkens
                // exactly the thin rim, which then reads as a dark OUTLINE against the blue. The
                // light march already shades the body.
                if (cumulus) powder = 1.0f;

                // Sun directional (daytime decks only).
                if (sunActive) {
                    float od = (kCumulus ? cumulusLightMarch(pos, -u.sunDir.xyz, lightSteps, u, noiseVol)
                                         : lightMarch(pos, -u.sunDir.xyz, lightSteps, u, noiseVol));
                    float lit = (msStrength > 0.0f)
                        ? msLight(od, cosT, gF, gB, absK, msStrength)
                        : exp(-od * absK) * phase;
                    sunContrib = sunIrr * lit * powder;
                    // Cumulus: the DIFFUSELY transmitted share. Deep in a thick cloud the
                    // directly-attenuated sun is ~0, but light that has scattered many times still
                    // arrives — and falls off as a power law, not exponentially (two-stream:
                    // T ≈ 1 / (1 + 0.75·τ·(1 − g))). It is why a cumulus base is luminous grey
                    // rather than black and why an overcast deck is bright. Only the part ABOVE
                    // the direct term, so thin cloud is not counted twice.
                    if (cumulus) {
                        float tau = od * absK;
                        float tdiff = max(1.0f / (1.0f + 0.11f * tau) - exp(-tau), 0.0f);
                        // A lone cumulus leaks its diffuse light out of its sides; only a deck that
                        // covers the sky keeps it (and only then is the base this bright).
                        float covD = saturate(u.cloudShape.x);
                        sunContrib += sunIrr * (tdiff * max(-u.sunDir.y, 0.0f) * 0.30f
                                                * mix(0.12f, 1.0f, covD * covD * covD));
                    }
                }

                // Moon directional (night decks) — gives the deck its form.
                if (moonActive) {
                    float odM = (kCumulus ? cumulusLightMarch(pos, moonL, lightSteps, u, noiseVol)
                                          : lightMarch(pos, moonL, lightSteps, u, noiseVol));
                    // Multi-scatter lets the moonlit crowns bleed a soft glow down
                    // into the bank instead of terminating at the lit surface.
                    float lit = (msStrength > 0.0f)
                        ? msLight(odM, cosM, gF, gB, absK, msStrength)
                        : exp(-odM * absK) * phaseM;
                    moonContrib = kMoonTint * moonGain * lit * powder;
                }

                // Cloud underside ambient fill. skyZenith is a saturated daytime
                // BLUE, so a thick opaque deck lit only by this reads as "deeper
                // blue sky" from below, not overcast. skyZenith.w (cloudAmbientGrey)
                // desaturates the fill toward a luminance-preserving neutral grey so
                // an overcast deck reads grey (DH-0585); 0 = the legacy blue fill.
                float  ambGrey = clamp(u.skyZenith.w, 0.0f, 1.0f);
                float  ambLum  = dot(ambBase, float3(0.2126f, 0.7152f, 0.0722f));
                float3 ambCol  = mix(ambBase, float3(ambLum), ambGrey);
                ambientContrib = ambCol * ambient;
                // Cumulus: sky light reaches a cloud's crown and barely its base — darker,
                // greyer undersides and bright tops are most of what reads as VOLUME. Scaled by
                // how deep the sample sits below the top of the slab.
                if (cumulus) {
                    float hh = saturate((pos.y - baseY) / max(thickness, 1e-3f));
                    ambientContrib *= mix(0.35f, 1.25f, hh * hh * (3.0f - 2.0f * hh));
                }
            }

            // Fireworks: single-scattered radiance from the ray's culled
            // light list. Bursts below the slab glow the cloud base from
            // underneath ("reflection" read); bursts or shell heads inside
            // the slab light the interior around themselves. Isotropic
            // phase; radial+age falloff in burstLightEval.
            // Each burst is shaded by the SAME dual-lobe HG phase as the moon,
            // using the direction from this sample toward the burst: a thin
            // cloud edge between the camera and a bright burst lights up with a
            // forward-scatter silver lining (issue #18 priority 1), while the
            // isotropic floor keeps a burst below the deck pooling broadly on
            // the base. (cosB convention matches the sun/moon: view-march dir ·
            // toward-light dir, forward peak when looking toward the burst.)
            float3 burstContrib = float3(0.0f);
            for (uint li = 0u; li < rayLightCount; ++li) {
                float3 toL  = rayLights[li].positionIntensity.xyz - pos;
                float  toLn = length(toL);
                float3 Ldir = (toLn > 1e-4f) ? toL / toLn : rayDir;
                float  cosB = clamp(dot(rayDir, Ldir), -1.0f, 1.0f);
                float  phaseB = hg(cosB, gF) + 0.5f * hg(cosB, gB);
                phaseB = mix(phaseB, 0.5f, 0.45f);   // isotropic floor for the base pool
                // Occlude the burst by the cloud BETWEEN this sample and the
                // burst — the "light up from within" core. Without it the glow is
                // added everywhere a burst is in range (flat); with it a burst
                // inside a bank lights the near interior and shadows the far side
                // / crevices (backlit rim + shafts), and a burst behind a thick
                // bank is blocked. 3 steps is enough for the local occlusion that
                // carries the read; absK matches the moon/sun self-shadow scale.
                float odB = burstLightMarch(pos, rayLights[li].positionIntensity.xyz,
                                            3, u, noiseVol);
                // Multi-scatter so a burst INSIDE a bank glows the interior
                // (light bleeds past the first extinction) rather than only
                // lighting the thin near shell; falls back to single-scatter ×
                // the floored phase when MS is off.
                float litB = (msStrength > 0.0f)
                    ? msLight(odB, cosB, gF, gB, absK, msStrength)
                    : exp(-odB * absK) * phaseB;
                burstContrib += burstLightEval(pos, rayLights[li]) * litB;
            }
            burstContrib *= burstGain;

            // Beer-Lambert step extinction along the camera ray.
            float stepTrans = exp(-density * dt * absK * 0.4f);
            float3 stepLum  = (sunContrib + moonContrib + ambientContrib + burstContrib)
                            * (1.0f - stepTrans);

            if (cumulus) {
                float wgt = trans * (1.0f - stepTrans);
                hitDist += wgt * length(pos - ro);
                hitW += wgt;
            }
            lum += trans * stepLum;
            trans *= stepTrans;
        }

        pos += step;
        if (pos.y > topY + 0.5f || pos.y < baseY - 0.5f) break;
    }
    // Cumulus: aerial perspective. A real-scale deck spans tens of kilometres, and a cloud
    // 30 km away is seen through that much air — it fades toward the sky's own colour rather
    // than standing as crisp as the one overhead. Visibility ∝ deck altitude (≈ 14 km at a
    // 1.2 km base — the far field fades into the horizon haze) so the look is scale-free.
    if (cumulus && hitW > 1e-4f) {
        float dist = hitDist / hitW;
        float haze = 1.0f - exp(-dist / max(baseY * 12.0f, 1.0f));
        // Under an overcast deck (skyZenith.w = cloudAmbientGrey) the air in front of the
        // cloud is lit by the cloud, not a clear blue sky: haze toward the sky's grey.
        float3 hazeCol = mix(sky, float3(dot(sky, float3(0.2126f, 0.7152f, 0.0722f))),
                             kCumulus ? max(clamp(u.skyZenith.w, 0.0f, 1.0f), pow(saturate(u.cloudShape.x), 3.0f)) : clamp(u.skyZenith.w, 0.0f, 1.0f));   // a full deck greys the air under it without the lever too (DH-1873)
        lum = mix(lum, hazeCol * (1.0f - trans), haze);
    }

    // Composite: cloud luminance over sky, weighted by transmittance.
    // Fade cloud contribution toward zero as the ray approaches the
    // horizon — kills the hard cloud-edge band that otherwise reads as
    // a row of distant buildings on the equator. |yCos| so the fade is
    // symmetric: downward rays from an above-deck camera get the same
    // grazing-angle treatment as upward rays from below.
    // Fade window host-tunable via cloudExtra2.zw (0 = the legacy 0.02/0.22).
    // A ground-level architectural camera sees sky ONLY near the horizon —
    // the legacy window (full clouds above ~13°) erased the whole deck there.
    float fadeLo = u.cloudExtra2.z > 0.0f ? u.cloudExtra2.z : 0.02f;
    float fadeHi = u.cloudExtra2.w > 0.0f ? u.cloudExtra2.w : 0.22f;
    float horizonFade = smoothstep(fadeLo, fadeHi, abs(yCos));
    float blend = mix(0.0f, 1.0f, horizonFade);
    float effTrans = mix(1.0f, trans, blend);
    float3 col = mix(sky * effTrans + lum * blend, lavaCol, lavaW);

    // Mild filmic-ish tone (just a soft Reinhard) so the HDR sun disk doesn't
    // bloom past representable float16 when bound as an environment map.
    col = col / (1.0f + col * 0.10f);

    // Physical night sky drawn ANALYTICALLY by the host (celestialsInDome = false): alpha
    // carries how much of what lies BEYOND the deck shows through this texel (the cloud
    // transmittance, and none under the lava lamp), so the per-pixel stars / moon are hidden
    // behind the clouds baked into this dome. Everyone else keeps alpha 1 (byte-identical).
    float alpha = (u.nightSkyA.x > 0.5f && u.cloudExtra2.y <= 0.5f) ? effTrans * (1.0f - lavaW) : 1.0f;
    skyWriteRun(outTex, float4(col, alpha), gid, runN, W);
}

// One layer of the sun optical-depth cache (see cumulusSunODSample), top layer first: a voxel
// holds the cone-field density between it and the slab's top toward the sun = what the voxel
// one layer up, displaced toward the sun, holds (faded) + the slab between them.
kernel void volSkyCumulusSunOD(
    texture3d<float, access::read_write> od      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    constant uint &layer                         [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    uint N = od.get_width(), D = od.get_depth();
    if (gid.x >= N || gid.y >= N || layer >= D) return;
    float baseY = u.cloudSlab.x, thick = max(u.cloudSlab.y - u.cloudSlab.x, 1e-3f);
    float dy = thick / float(D);
    float3 L = normalize(-u.sunDir.xyz);
    L /= max(L.y, 0.07f);   // per metre of height
    float2 c = cumulusSunODCentre(u);
    float3 p = float3(c.x + ((float(gid.x) + 0.5f) / float(N) * 2.0f - 1.0f) * kSunODHalf,
                      baseY + (float(layer) + 0.5f) * dy,
                      c.y + ((float(gid.y) + 0.5f) / float(N) * 2.0f - 1.0f) * kSunODHalf);
    float rise = (layer + 1u < D) ? dy : 0.5f * dy;   // the top layer: from its centre to the slab's top
    float slant = rise * length(L);
    float above = 0.0f;
    if (layer + 1u < D) {
        // Bilinear read of the layer above at the point up-sun (clamped at the box's rim).
        float3 q = p + L * rise;
        float2 t = ((q.xz - c) / kSunODHalf * 0.5f + 0.5f) * float(N) - 0.5f;
        float2 t0 = floor(t), fr = t - t0;
        int2 i0 = int2(t0), hi = int2(int(N) - 1);
        uint2 a = uint2(clamp(i0, int2(0), hi)), b = uint2(clamp(i0 + 1, int2(0), hi));
        float v00 = od.read(uint3(a.x, a.y, layer + 1u)).r, v10 = od.read(uint3(b.x, a.y, layer + 1u)).r;
        float v01 = od.read(uint3(a.x, b.y, layer + 1u)).r, v11 = od.read(uint3(b.x, b.y, layer + 1u)).r;
        above = mix(mix(v00, v10, fr.x), mix(v01, v11, fr.x), fr.y) * exp(-slant / kSunODReach);
    }
    // A low sun makes the slab between two layers long: one tap per ~250 m of it.
    int n = clamp(int(ceil(slant / 250.0f)), 1, 4);
    float dens = 0.0f;
    for (int k = 0; k < n; ++k)
        dens += cumulusDensityHD(p + L * (rise * (float(k) + 0.5f) / float(n)), u, noiseVol, -2.0f);
    od.write(float4(above + dens * slant / float(n), 0.0f, 0.0f, 0.0f), uint3(gid.x, gid.y, layer));
}

kernel void volSkyRender(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    // Never dereferenced when kMS is false: any valid pointer stands in for the LUT.
    volSkyRenderImpl<false>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights,
                            reinterpret_cast<device const float4*>(burstLights), gid, NishitaMieBuiltin());
}

kernel void volSkyRenderMS(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    // The atmosphere LUT region of the SAME uniforms buffer (`VolumetricCloudRenderer`).
    device const float4* skyLUT                  [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<true>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights, skyLUT, gid, NishitaMieBuiltin());
}

// The same two with the host's aerosol as the Mie medium (`Params.atmosphereAerosol`; the renderer
// picks these whenever it is not `.builtin`).
kernel void volSkyRenderAerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<false>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights,
                            reinterpret_cast<device const float4*>(burstLights), gid,
                            NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void volSkyRenderMSAerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<true>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights, skyLUT, gid,
                           NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

// ── The cumulus deck (Params.cloudModel = .cumulus, DH-0578) — the same four, compiled with the
// real-scale cumulus field and its lighting. Separate instantiations rather than a runtime branch
// in the shared body, for the reason above: the legacy kernels must stay bit-identical.
kernel void volSkyRenderCumulus(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<false, NishitaMieBuiltin, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights,
        reinterpret_cast<device const float4*>(burstLights), gid, NishitaMieBuiltin());
}
kernel void volSkyRenderCumulusMS(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<true, NishitaMieBuiltin, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights, skyLUT, gid,
                                                    NishitaMieBuiltin());
}
kernel void volSkyRenderCumulusAerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<false, NishitaMieAerosol, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights,
        reinterpret_cast<device const float4*>(burstLights), gid, NishitaMieAerosol(u.aerosolA, u.aerosolB));
}
kernel void volSkyRenderCumulusMSAerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    volSkyRenderImpl<true, NishitaMieAerosol, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights, skyLUT, gid,
                                                    NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

// ── Row-tiled twins (DH-1708) ────────────────────────────────────────────────────────────────
// The same eight kernels with the dispatch's first row passed in (`buffer(3)`), so a host can bake the
// dome in horizontal strips over several frames instead of one 25–45 ms stall. The originals above are
// untouched (their compiled code and every test that dispatches them stay byte-identical).
kernel void volSkyRenderTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    // Never dereferenced when kMS is false: any valid pointer stands in for the LUT.
    volSkyRenderImpl<false>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights,
                            reinterpret_cast<device const float4*>(burstLights), tgid, NishitaMieBuiltin());
}

kernel void volSkyRenderMSTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    // The atmosphere LUT region of the SAME uniforms buffer (`VolumetricCloudRenderer`).
    device const float4* skyLUT                  [[buffer(2)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<true>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights, skyLUT, tgid, NishitaMieBuiltin());
}

kernel void volSkyRenderAerosolTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<false>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights,
                            reinterpret_cast<device const float4*>(burstLights), tgid,
                            NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void volSkyRenderMSAerosolTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<true>(outTex, noiseVol, noiseVol, sculptNone(noiseVol, u), u, burstLights, skyLUT, tgid,
                           NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void volSkyRenderCumulusTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<false, NishitaMieBuiltin, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights,
        reinterpret_cast<device const float4*>(burstLights), tgid, NishitaMieBuiltin());
}

kernel void volSkyRenderCumulusMSTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<true, NishitaMieBuiltin, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights, skyLUT, tgid,
                                                    NishitaMieBuiltin());
}

kernel void volSkyRenderCumulusAerosolTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<false, NishitaMieAerosol, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights,
        reinterpret_cast<device const float4*>(burstLights), tgid, NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void volSkyRenderCumulusMSAerosolTile(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    texture3d<float, access::sample> sunOD       [[texture(2)]],
    SCULPT_DOME_ARGS
    constant SkyUniforms &u                      [[buffer(0)]],
    device const VSBurstLight* burstLights       [[buffer(1)]],
    device const float4* skyLUT                  [[buffer(2)]],
    constant uint &rowOffset                     [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    const uint2 tgid = uint2(gid.x, gid.y + rowOffset);
    volSkyRenderImpl<true, NishitaMieAerosol, true>(outTex, noiseVol, sunOD, SCULPT_MAKE, u, burstLights, skyLUT, tgid,
                                                    NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

// ── In-view (perspective) cloud kernel ───────────────────────────────────────
//
// Same atmosphere + volumetric cumulus + burst-lit march as volSkyRender, but
// rays are reconstructed PER OUTPUT PIXEL from the host camera's inverse
// view-projection — so the deck renders crisp at the renderer's output
// resolution instead of being an upscaled crop of a 360° equirect (the
// fundamental blur of the dome path). Output is composited straight into the
// host's HDR scene-colour target (linear, NO Reinhard — the host tonemaps once
// downstream), behind the additive firework particles which draw later.
//
// This is gated/opt-in at the host (IlluminatoramaRenderer): the dome path
// (volSkyRender, above) is UNTOUCHED and still drives every other scene + the
// IBL environment. See issue #61.
//
// v2 — DEPTH-CLIPPED. This kernel overwrites the pixel it runs on (`outTex` is
// write-only, so it cannot blend), and every one of its early-outs writes the
// atmosphere colour. v1 dispatched over the WHOLE frame on the strength of its
// one opt-in scene (FireworksUltra) having no opaque G-buffer geometry — so in
// any scene that DOES have geometry it painted sky straight over the building.
// A house scene hid that fact well enough to be missed twice: below the horizon
// the kernel returns the host's `groundColor` fill, which an architectural host
// calibrates against its own lawn, so the lawn survived the overwrite looking
// almost right and only the building was destroyed.
//
// So the pass now takes the scene depth and writes ONLY where there is no
// geometry (cleared depth), leaving every opaque pixel exactly as the deferred
// pass shaded it. `depth >= 0.99999 ⇒ sky` is the same test the RT composite
// uses (IlluminatoramaRT.metal), against the same 1.0 clear.

struct CloudInViewUniforms {
    float4x4 invViewProjection;  // host clip → world (jittered VP inverse)
    float4   cameraWorldPos;     // xyz = ray origin, w = downsample factor (≤1 = full res)
    float4   extra;              // x = the renderer's frame time (s) — animates the lava lamp per frame
                                 // y = per-frame lava weight override (≥ 0), −1 = SkyUniforms.lavaA.x
                                 // z = cirrus clock override (≥ 0), −1 = x
                                 // w = cirrus threads weight override (≥ 0), −1 = SkyUniforms.cirrusC.x
    float4   night;              // x = the renderer's frame clock (s) — stellar scintillation;
                                 // y = the atmosphere LUT is bound at buffer(3) (> 0.5); zw reserved
};

/// Angular size (radians) of one output pixel of the camera the in-view pass reconstructs
/// rays for — the vertical neighbour's ray, unprojected the same way. Sets the star
/// point-spread and the moon's limb AA, as the deferred sky branch's `pixAngle` does.
inline float inViewPixelAngle(constant CloudInViewUniforms &cv, float2 uv, float2 size, float3 rd) {
    float2 uv1 = uv + float2(0.0f, 1.0f / size.y);
    float4 wp1 = cv.invViewProjection * float4(uv1.x * 2.0f - 1.0f, 1.0f - uv1.y * 2.0f, 1.0f, 1.0f);
    float3 rd1 = normalize(wp1.xyz / wp1.w - cv.cameraWorldPos.xyz);
    // Chord form, NOT acos(dot): two rays a telephoto pixel apart (~6e-5 rad at 6° FOV) have
    // a dot product within float32's last ulp of 1, so acos returned 0 or ~6× the true angle
    // pixel by pixel — a jagged moon limb and mis-sized stars. 2·asin(|a−b|/2) is exact.
    return 2.0f * asin(min(0.5f * length(rd - rd1), 1.0f));
}

// Compiled per variant, like `volSkyRenderImpl`: `illumi_cloud_inview` has no multiple-scattering
// code; `illumi_cloud_inview_ms` reads the LUTs at buffer(3) when cv.night.y says they are bound;
// the `_aerosol` twins carry the host's aerosol as the Mie medium.
template <bool kMS, typename M>
inline void illumiCloudInViewImpl(texture2d<float, access::write>  outTex,
                                  texture3d<float, access::sample> noiseVol,
                                  depth2d<float,   access::read>   gDepth,
                                  constant SkyUniforms &u,
                                  constant CloudInViewUniforms &cv,
                                  device const VSBurstLight* burstLights,
                                  device const float4* skyLUT,
                                  uint2 gid, M m) {
    uint W = outTex.get_width();
    uint H = outTex.get_height();
    if (gid.x >= W || gid.y >= H) return;
    // Downsampled march (`inViewCloudsResolutionScale` < 1): this texel covers an f×f block
    // of the depth buffer and marches if ANY of it is sky; an all-geometry block writes alpha 0
    // so the upsample never blends it in. At f = 1 this is the original full-res clip.
    uint f = max(1u, uint(cv.cameraWorldPos.w + 0.5f));
    if (f <= 1u) {
        // Opaque geometry owns this pixel — leave the deferred composite alone.
        if (gDepth.read(gid) < 0.99999f) return;
    } else {
        uint2 dmax = uint2(gDepth.get_width() - 1, gDepth.get_height() - 1);
        bool anySky = false;
        for (uint dy = 0u; dy < f && !anySky; ++dy)
            for (uint dx = 0u; dx < f && !anySky; ++dx)
                anySky = gDepth.read(min(gid * f + uint2(dx, dy), dmax)) >= 0.99999f;
        if (!anySky) { outTex.write(float4(0.0f), gid); return; }
    }

    // ── Reconstruct the world-space camera ray (the ONLY difference vs the
    // equirect kernel). NDC: x,y ∈ [-1,1] with +Y up (texture row 0 = top), z = 1
    // at the far plane (Metal clip z ∈ [0,1]). Unproject the far point, subtract
    // the eye, normalise.
    float2 uv = (float2(gid) + 0.5f) / float2(W, H);
    float4 ndc = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 1.0f, 1.0f);
    float4 wp  = cv.invViewProjection * ndc;
    float3 ro  = cv.cameraWorldPos.xyz;
    float3 rayDir = normalize(wp.xyz / wp.w - ro);

    // ── Atmosphere + sun (identical to volSkyRender) ─────────────────
    bool debugBG = u.atmosphereParams.z > 0.5f;
    float3 sky;
    float lavaW = 0.0f;
    float3 lavaCol = float3(0.0f);
    if (debugBG) {
        sky = neonDebugBackground(rayDir);
    } else {
        // The lava lamp animates on the RENDERER's frame clock here (every frame), not the
        // dome's (host-throttled) — its blobs would otherwise step visibly. It replaces the
        // atmosphere, so the nishita march is skipped rather than computed and discarded.
        // lavaA.x = the lamp's weight (see volSkyRender): < 1 renders both and cross-fades.
        // extra.y ≥ 0 = the host's per-frame weight (a fade must not step at the sky's rate).
        lavaW = cv.extra.y >= 0.0f ? saturate(cv.extra.y) : saturate(u.lavaA.x);
        if (lavaW > 0.0f) lavaCol = lavaLampSky(rayDir, cv.extra.x, u);
        if (lavaW >= 1.0f) {
            sky = lavaCol;
        } else {
            sky = (u.atmosphereParams.x > 0.5f)
                ? nishitaAtmosphereColor(rayDir, u, skyLUT, kMS && cv.night.y > 0.5f, m)
                : atmosphereColor(rayDir, u) + (rayDir.y >= 0.0f ? nightSkyGlow(rayDir, u, m) : float3(0.0f));
            sky += sunDisk(rayDir, u);
        }
        // Same analytic-night-sky skip as volSkyRender (cloudExtra2.y).
        if (u.cloudExtra2.y > 0.5f)
            sky += skyCelestials(rayDir, u, inViewPixelAngle(cv, uv, float2(W, H), rayDir),
                                 sky, cv.night.x, false);
        sky = applyCirrus(sky, ro, rayDir, cv.extra.z >= 0.0f ? cv.extra.z : cv.extra.x, u, noiseVol,
                          cv.extra.w >= 0.0f ? cv.extra.w : u.cirrusC.x,   // w ≥ 0: per-frame threads weight
                          skyLUT, kMS && cv.night.y > 0.5f);
    }
    // Alpha for a texel with no deck in the way: fully transmissive (see the tail write).
    float clearA = f > 1u ? 2.0f : 1.0f;

    float yCos = rayDir.y;
    float baseY = u.cloudSlab.x;
    float topY  = u.cloudSlab.y;

    float tEnter, tExit;
    if (ro.y < baseY) {
        if (yCos < 0.01f) { outTex.write(float4(mix(sky, lavaCol, lavaW), clearA), gid); return; }
        tEnter = (baseY - ro.y) / yCos;
        tExit  = (topY  - ro.y) / yCos;
    } else if (ro.y <= topY) {
        tEnter = 0.0f;
        if (yCos > 0.001f)       tExit = (topY - ro.y) / yCos;
        else if (yCos < -0.001f) tExit = (baseY - ro.y) / yCos;
        else                     tExit = (topY - baseY) * 4.0f;
    } else {
        if (yCos > -0.01f) { outTex.write(float4(mix(sky, lavaCol, lavaW), clearA), gid); return; }
        tEnter = (topY  - ro.y) / yCos;
        tExit  = (baseY - ro.y) / yCos;
    }
    tEnter = max(tEnter, 0.0f);
    if (tExit <= tEnter) { outTex.write(float4(mix(sky, lavaCol, lavaW), clearA), gid); return; }

    // ── Cloud march (identical math to volSkyRender) ─────────────────
    int   steps     = max(1, int(u.marchBudgets.x));
    float thickness = topY - baseY;
    float marchLen  = min(tExit - tEnter, thickness * 4.0f);
    float dt        = marchLen / float(steps);
    float3 step     = rayDir * dt;
    float3 pos      = ro + rayDir * tEnter;
    float jitter = fract(sin(dot(float2(gid), float2(12.9898f, 78.233f))) * 43758.5453f);
    pos += step * (jitter * 0.6f - 0.3f);

    float3 lum = float3(0.0f);
    float trans = 1.0f;

    float gF   = u.lighting.x;
    float gB   = u.lighting.y;
    float absK = max(0.05f, u.lighting.z);
    float powd = u.lighting.w;
    float lightSteps = u.marchBudgets.y;
    float densityScale = u.cloudShape.y;
    float ambient = u.cloudShape.w;
    float msStrength = u.cloudExtra2.x;

    float cosT = clamp(dot(rayDir, -u.sunDir.xyz), -1.0f, 1.0f);
    float phase = hg(cosT, gF) + 0.5f * hg(cosT, gB);
    // Atmosphere-lit deck (`cloudLightingFromAtmosphere`): the irradiance + fill the GPU
    // derived from the nishita march; otherwise the host's hand-set sun and zenith.
    bool   physLit = u.skyGrade.z > 0.5f;
    float3 sunIrr  = physLit ? u.cloudLitSun.xyz : u.sunColor.xyz * u.sunColor.w;
    float3 ambBase = physLit ? u.cloudLitAmbient.xyz : u.skyZenith.xyz;
    bool sunActive = (sunIrr.x + sunIrr.y + sunIrr.z) > 1e-3f;

    float  moonGain = u.atmosphereParams.w;
    bool   moonActive = moonGain > 1e-3f;
    float3 moonL = normalize(u.moonParams.xyz);
    float  cosM = clamp(dot(rayDir, moonL), -1.0f, 1.0f);
    float  phaseM = hg(cosM, gF) + 0.5f * hg(cosM, gB);
    phaseM = mix(phaseM, 0.5f, 0.25f);
    constexpr float3 kMoonTint = float3(0.62f, 0.70f, 0.92f);

    uint  burstCount = uint(max(0.0f, u.marchBudgets.z));
    float burstGain  = u.marchBudgets.w;
    VSBurstLight rayLights[kVSMaxRayLights];
    uint rayLightCount = 0u;
    {
        float3 segStart = ro + rayDir * tEnter;
        for (uint i = 0u; i < burstCount && rayLightCount < kVSMaxRayLights; ++i) {
            VSBurstLight L = burstLights[i];
            if (L.positionIntensity.w <= 0.0f || L.radiusLifePad.x <= 0.0f) continue;
            if (L.colorAge.a >= L.radiusLifePad.y) continue;
            float3 toL  = L.positionIntensity.xyz - segStart;
            float tProj = clamp(dot(toL, rayDir), 0.0f, marchLen);
            float3 off  = toL - rayDir * tProj;
            float  r    = L.radiusLifePad.x;
            if (dot(off, off) < r * r) rayLights[rayLightCount++] = L;
        }
    }

    for (int i = 0; i < steps; ++i) {
        if (trans < 0.01f) break;
        float dRaw = cloudDensity(pos, u, noiseVol);
        float density = dRaw * densityScale;
        if (u.cloudField.w > 0.0f) {
            float dC = length(pos.xz - u.cloudField.xy);
            density *= 1.0f - smoothstep(u.cloudField.z, u.cloudField.w, dC);
        }
        {
            float fadeNear = u.cloudDetail.z;
            float fadeFar  = u.cloudDetail.w;
            if (fadeNear > 0.0f || fadeFar > 0.0f) {
                float distCam = length(pos - ro);
                if (fadeNear > 0.0f) density *= smoothstep(0.0f, fadeNear, distCam);
                if (fadeFar  > 0.0f) density *= 1.0f - smoothstep(fadeFar, fadeFar * 1.8f, distCam);
            }
        }
        if (density > 0.001f) {
            float powder = 1.0f - exp(-density * 2.0f * (1.0f + powd * 4.0f));
            float3 sunContrib = float3(0.0f);
            if (sunActive) {
                float od = lightMarch(pos, -u.sunDir.xyz, lightSteps, u, noiseVol);
                float lit = (msStrength > 0.0f)
                    ? msLight(od, cosT, gF, gB, absK, msStrength)
                    : exp(-od * absK) * phase;
                sunContrib = sunIrr * lit * powder;
            }
            float3 moonContrib = float3(0.0f);
            if (moonActive) {
                float odM = lightMarch(pos, moonL, lightSteps, u, noiseVol);
                float lit = (msStrength > 0.0f)
                    ? msLight(odM, cosM, gF, gB, absK, msStrength)
                    : exp(-odM * absK) * phaseM;
                moonContrib = kMoonTint * moonGain * lit * powder;
            }
            // Cloud underside ambient fill. skyZenith is a saturated daytime
            // BLUE, so a thick opaque deck lit only by this reads as "deeper
            // blue sky" from below, not overcast. skyZenith.w (cloudAmbientGrey)
            // desaturates the fill toward a luminance-preserving neutral grey so
            // an overcast deck reads grey (DH-0585); 0 = the legacy blue fill.
            float  ambGrey = clamp(u.skyZenith.w, 0.0f, 1.0f);
            float  ambLum  = dot(ambBase, float3(0.2126f, 0.7152f, 0.0722f));
            float3 ambCol  = mix(ambBase, float3(ambLum), ambGrey);
            float3 ambientContrib = ambCol * ambient;
            float3 burstContrib = float3(0.0f);
            for (uint li = 0u; li < rayLightCount; ++li) {
                float3 toL  = rayLights[li].positionIntensity.xyz - pos;
                float  toLn = length(toL);
                float3 Ldir = (toLn > 1e-4f) ? toL / toLn : rayDir;
                float  cosB = clamp(dot(rayDir, Ldir), -1.0f, 1.0f);
                float  phaseB = hg(cosB, gF) + 0.5f * hg(cosB, gB);
                phaseB = mix(phaseB, 0.5f, 0.45f);
                float odB = burstLightMarch(pos, rayLights[li].positionIntensity.xyz,
                                            3, u, noiseVol);
                float litB = (msStrength > 0.0f)
                    ? msLight(odB, cosB, gF, gB, absK, msStrength)
                    : exp(-odB * absK) * phaseB;
                burstContrib += burstLightEval(pos, rayLights[li]) * litB;
            }
            burstContrib *= burstGain;
            float stepTrans = exp(-density * dt * absK * 0.4f);
            float3 stepLum  = (sunContrib + moonContrib + ambientContrib + burstContrib)
                            * (1.0f - stepTrans);
            lum += trans * stepLum;
            trans *= stepTrans;
        }
        pos += step;
        if (pos.y > topY + 0.5f || pos.y < baseY - 0.5f) break;
    }

    // Fade window host-tunable via cloudExtra2.zw (0 = the legacy 0.02/0.22).
    // A ground-level architectural camera sees sky ONLY near the horizon —
    // the legacy window (full clouds above ~13°) erased the whole deck there.
    float fadeLo = u.cloudExtra2.z > 0.0f ? u.cloudExtra2.z : 0.02f;
    float fadeHi = u.cloudExtra2.w > 0.0f ? u.cloudExtra2.w : 0.22f;
    float horizonFade = smoothstep(fadeLo, fadeHi, abs(yCos));
    float blend = mix(0.0f, 1.0f, horizonFade);
    float effTrans = mix(1.0f, trans, blend);
    float3 col = mix(sky * effTrans + lum * blend, lavaCol, lavaW);
    // Full-res march + the PHYSICAL night sky drawn analytically (celestialsInDome = false):
    // this pass REPLACES the sky pixel, so it must draw the celestials itself — behind the
    // deck (× its transmittance), as the downsampled path's upsample does.
    if (f <= 1u && u.nightSkyA.x > 0.5f && u.cloudExtra2.y <= 0.5f && !debugBG && rayDir.y > -0.05f) {
        col += skyCelestials(rayDir, u, inViewPixelAngle(cv, uv, float2(W, H), rayDir), col, cv.night.x, true)
             * effTrans * (1.0f - lavaW);
    }
    // NO Reinhard here — the host tonemaps the HDR scene-colour once downstream.
    // Downsampled: alpha = 1 + transmittance, so the full-res upsample can put pixel-sharp
    // stars BEHIND the clouds (alpha ≥ 1 still marks "marched"). Full-res: alpha 1, as before.
    outTex.write(float4(col, f > 1u ? 1.0f + effTrans : 1.0f), gid);
}

kernel void illumi_cloud_inview(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    // Scene depth — the v2 clip. Cleared to 1.0, so anything below that is
    // opaque geometry this pass must not touch.
    depth2d<float,   access::read>   gDepth      [[texture(2)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    constant CloudInViewUniforms &cv             [[buffer(1)]],
    device const VSBurstLight* burstLights       [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    illumiCloudInViewImpl<false>(outTex, noiseVol, gDepth, u, cv, burstLights,
                                 reinterpret_cast<device const float4*>(burstLights), gid, NishitaMieBuiltin());
}

kernel void illumi_cloud_inview_ms(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    depth2d<float,   access::read>   gDepth      [[texture(2)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    constant CloudInViewUniforms &cv             [[buffer(1)]],
    device const VSBurstLight* burstLights       [[buffer(2)]],
    // The atmosphere LUT region of the sky-uniforms buffer (cv.night.y > 0.5 = bound).
    device const float4* skyLUT                  [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    illumiCloudInViewImpl<true>(outTex, noiseVol, gDepth, u, cv, burstLights, skyLUT, gid, NishitaMieBuiltin());
}

// The same two with the host's aerosol as the Mie medium (IlluminatoramaRenderer picks these
// when the sky uniforms it is given carry one — `VolumetricCloudRenderer.aerosolRequested(in:)`).
kernel void illumi_cloud_inview_aerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    depth2d<float,   access::read>   gDepth      [[texture(2)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    constant CloudInViewUniforms &cv             [[buffer(1)]],
    device const VSBurstLight* burstLights       [[buffer(2)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    illumiCloudInViewImpl<false>(outTex, noiseVol, gDepth, u, cv, burstLights,
                                 reinterpret_cast<device const float4*>(burstLights), gid,
                                 NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

kernel void illumi_cloud_inview_ms_aerosol(
    texture2d<float, access::write>  outTex      [[texture(0)]],
    texture3d<float, access::sample> noiseVol    [[texture(1)]],
    depth2d<float,   access::read>   gDepth      [[texture(2)]],
    constant SkyUniforms &u                      [[buffer(0)]],
    constant CloudInViewUniforms &cv             [[buffer(1)]],
    device const VSBurstLight* burstLights       [[buffer(2)]],
    device const float4* skyLUT                  [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    illumiCloudInViewImpl<true>(outTex, noiseVol, gDepth, u, cv, burstLights, skyLUT, gid,
                                NishitaMieAerosol(u.aerosolA, u.aerosolB));
}

// Depth-aware upsample of a downsampled in-view cloud march into the HDR composite. Sky pixels
// only; a manual bilinear over the four surrounding low-res texels weighted by their alpha
// (1 = marched, 0 = an all-geometry block), so a silhouette never pulls in unmarched texels.
// Clouds and the atmosphere are smooth at this scale — a quarter of the rays for the same sky.
kernel void illumi_cloud_upsample(
    texture2d<float, access::write> outTex [[texture(0)]],
    texture2d<float, access::read>  lowRes [[texture(1)]],
    depth2d<float,   access::read>  gDepth [[texture(2)]],
    constant CloudInViewUniforms &cv       [[buffer(0)]],
    constant SkyUniforms &u                [[buffer(1)]],
    uint2 gid                              [[thread_position_in_grid]]
) {
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
    if (gDepth.read(gid) < 0.99999f) return;
    float f = max(1.0f, cv.cameraWorldPos.w);
    int2 lmax = int2(lowRes.get_width() - 1, lowRes.get_height() - 1);
    float2 p = (float2(gid) + 0.5f) / f - 0.5f;
    int2 p0 = int2(floor(p));
    float2 t = p - float2(p0);
    float3 acc = float3(0.0f);
    float wsum = 0.0f, tr = 0.0f;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            int2 q = clamp(p0 + int2(i, j), int2(0), lmax);
            float4 s = lowRes.read(uint2(q));
            float marched = step(0.5f, s.a);
            float w = (i == 0 ? 1.0f - t.x : t.x) * (j == 0 ? 1.0f - t.y : t.y) * marched;
            acc += s.rgb * w;
            tr += max(s.a - 1.0f, 0.0f) * w;
            wsum += w;
        }
    }
    if (wsum <= 1e-5f) {
        // Every neighbour was geometry-only (a sky pixel inside a thin gap): the texel that
        // contains this pixel marched it (its block had sky), so read that one.
        float4 s = lowRes.read(uint2(clamp(int2(float2(gid) / f), int2(0), lmax)));
        acc = s.rgb; tr = max(s.a - 1.0f, 0.0f); wsum = 1.0f;
    }
    float3 col = acc / wsum;
    // Night sky at FULL resolution, behind the clouds (when the host keeps celestials out of the
    // dome): pixel-sharp stars and the moon disc, attenuated by the deck's transmittance.
    // (The physical model draws the moon by day too — a pale daytime moon — so it runs
    // whenever that model is on; the legacy one only after sunset, as before.)
    bool physicalNight = u.nightSkyA.x > 0.5f;
    if ((u.nightParams.w > 0.0f || physicalNight) && u.cloudExtra2.y <= 0.5f && u.atmosphereParams.z <= 0.5f) {
        uint W = outTex.get_width(), H = outTex.get_height();
        float2 uv = (float2(gid) + 0.5f) / float2(W, H);
        float4 wp = cv.invViewProjection * float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 1.0f, 1.0f);
        float3 rd = normalize(wp.xyz / wp.w - cv.cameraWorldPos.xyz);
        float pixelAngle = inViewPixelAngle(cv, uv, float2(W, H), rd);
        if (rd.y > -0.05f) {
            float trans = tr / wsum;
            // … and under the lava lamp's weight (the night sky fades out as the lamp fades in).
            // The washout background is the sky as marched (atmosphere + moonlit glow + deck).
            col += skyCelestials(rd, u, pixelAngle, col, cv.night.x, true) * trans
                 * (1.0f - (cv.extra.y >= 0.0f ? saturate(cv.extra.y) : saturate(u.lavaA.x)));
        }
    }
    outTex.write(float4(col, 1.0f), gid);
}

// ── Cumulus in-view pass — screen-resolution clouds, ACCUMULATED (DH-0578) ──────────────────────
//
// The dome bakes the cumulus deck into a 2048×1024 equirect: one texel is ~0.18°, five or six
// pixels of a hero frame, so a close cloud is a magnified, blurred texture with no detail finer
// than ~40 m and a light march too coarse to shade its folds. This pass marches the SAME deck
// along each pixel's own ray, with high-frequency detail erosion (`cumulusDensityHD`) and the
// fine light march — but amortised, because a full-screen 128-step march every orbit frame is
// far over budget:
//
//   • it runs only while the camera AND the sky are still (the host-side key; any change resets);
//   • it marches into an accumulator at 1/s of the canvas resolution (s = 1 or 2), and each frame
//     only ONE cell of an n×n interleave of it (1/16 at n = 4), with a fresh sub-texel + step
//     jitter, adding into a float sum;
//   • after `maxSamples` per texel it stops marching altogether — a converged sky costs one cheap
//     resolve per frame (`illumi_cumulus_inview_resolve`).
//
// What it accumulates is a DELTA: (the marched twin of the dome texel — atmosphere × T + cloud,
// the dome's soft Reinhard, horizon fade and aerial perspective) − (the dome's own cubic sample
// along the same ray). The resolve ADDS the mean delta to the sky pixel the lighting pass shaded
// from the dome, so every other term on that pixel (analytic stars and moon, god rays) stays put,
// and the resolve never samples the dome itself.

struct CumulusInViewUniforms {
    float4x4 invViewProjection;  // this frame's clip → world
    float4   cameraWorldPos;     // xyz = eye; w = one CANVAS pixel's angle (rad) — detail LOD
    uint4    grid;               // x = interleave n, y/z = this frame's cell offset, w = sample index
    uint4    canvas;             // x = accumulator scale s, y = dome sampled cubic (1) / bilinear (0),
                                 // zw = canvas size (px)
    float4   quality;            // x = detail (0…2), y = march steps, z = light steps, w = MS LUT bound
    uint4    samples;            // x = samples per texel the host will accumulate (the strata count)
};

inline float cumulusHash(uint2 p, uint s) {
    uint h = p.x * 1973u + p.y * 9277u + s * 26699u;
    h = (h ^ (h >> 13u)) * 0x5bd1e995u;
    h ^= h >> 15u;
    return float(h & 0x00ffffffu) / 16777216.0f;
}

// The deferred lighting pass's dome sample, reproduced (VolumetricSky.metal can't include
// IlluminatoramaCommon.h): the same equirect convention as `dirToEquirectUV`, and the cubic
// B-spline `sampleSkyEquirectCubic` / the bilinear `sampleSkyEquirect4`.
inline float3 cumulusDomeSample(texture2d<float, access::sample> sky, float3 dir, bool cubic) {
    constexpr sampler s(filter::linear, s_address::repeat, t_address::clamp_to_edge);
    float uu = atan2(dir.z, dir.x) * (0.5f / M_PI_F);
    if (uu < 0.0f) uu += 1.0f;
    float2 uv = float2(uu, 0.5f - asin(clamp(dir.y, -1.0f, 1.0f)) / M_PI_F);
    if (!cubic) return sky.sample(s, uv).rgb;
    float2 size = float2(sky.get_width(), sky.get_height());
    float2 p = uv * size - 0.5f;
    float2 i = floor(p), f = p - i, g = 1.0f - f;
    float2 w0 = g * g * g / 6.0f;
    float2 w1 = (4.0f - 6.0f * f * f + 3.0f * f * f * f) / 6.0f;
    float2 w2 = (1.0f + 3.0f * f + 3.0f * f * f - 3.0f * f * f * f) / 6.0f;
    float2 w3 = f * f * f / 6.0f;
    float2 w12 = w1 + w2;
    float2 t0 = (i - 0.5f) / size, t3 = (i + 2.5f) / size, t12 = (i + 0.5f + w2 / w12) / size;
    float3 r = float3(0.0f);
    r += sky.sample(s, float2(t0.x,  t0.y)).rgb  * (w0.x  * w0.y);
    r += sky.sample(s, float2(t12.x, t0.y)).rgb  * (w12.x * w0.y);
    r += sky.sample(s, float2(t3.x,  t0.y)).rgb  * (w3.x  * w0.y);
    r += sky.sample(s, float2(t0.x,  t12.y)).rgb * (w0.x  * w12.y);
    r += sky.sample(s, float2(t12.x, t12.y)).rgb * (w12.x * w12.y);
    r += sky.sample(s, float2(t3.x,  t12.y)).rgb * (w3.x  * w12.y);
    r += sky.sample(s, float2(t0.x,  t3.y)).rgb  * (w0.x  * w3.y);
    r += sky.sample(s, float2(t12.x, t3.y)).rgb  * (w12.x * w3.y);
    r += sky.sample(s, float2(t3.x,  t3.y)).rgb  * (w3.x  * w3.y);
    return r;
}

template <bool kMS, typename M>
inline void illumiCumulusInViewImpl(texture2d<float, access::read_write> accum,
                                    texture3d<float, access::sample>     noiseVol,
                                    depth2d<float,   access::read>       gDepth,
                                    texture2d<float, access::sample>     dome,
                                    thread const CloudSculpt &cs,
                                    constant SkyUniforms &u,
                                    constant CumulusInViewUniforms &cv,
                                    device const float4* skyLUT,
                                    uint2 gid, M m) {
    uint AW = accum.get_width(), AH = accum.get_height();
    uint n = max(1u, cv.grid.x);
    uint2 t = gid * n + uint2(cv.grid.y, cv.grid.z);
    if (t.x >= AW || t.y >= AH) return;
    uint sc = max(1u, cv.canvas.x);
    uint2 dmax = uint2(gDepth.get_width() - 1, gDepth.get_height() - 1);
    // An s×s block of the canvas marches if ANY of it is sky (the resolve only ever adds the
    // delta to sky pixels, so a mixed block just feeds its sky pixels).
    bool anySky = false;
    for (uint dy = 0u; dy < sc && !anySky; ++dy)
        for (uint dx = 0u; dx < sc && !anySky; ++dx)
            anySky = gDepth.read(min(t * sc + uint2(dx, dy), dmax)) >= 0.99999f;
    if (!anySky) return;

    uint sIdx = cv.grid.w;
    // Sub-texel jitter (R2 sequence, scrambled per texel) — the accumulator anti-aliases.
    float2 j = fract(float2(0.7548777f, 0.5698403f) * float(sIdx + 1u)
                     + float2(cumulusHash(t, 7u), cumulusHash(t, 11u))) - 0.5f;
    float2 canvas = float2(cv.canvas.zw);
    float2 uv = (float2(t) + 0.5f + j) * float(sc) / canvas;
    float4 wp = cv.invViewProjection * float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 1.0f, 1.0f);
    float3 ro = cv.cameraWorldPos.xyz;
    float3 rayDir = normalize(wp.xyz / wp.w - ro);
    bool lut = kMS && cv.quality.w > 0.5f;

    float3 sky = (u.atmosphereParams.x > 0.5f)
        ? nishitaAtmosphereColor(rayDir, u, skyLUT, lut, m)
        : atmosphereColor(rayDir, u) + (rayDir.y >= 0.0f ? nightSkyGlow(rayDir, u, m) : float3(0.0f));
    sky += sunDisk(rayDir, u);
    sky = applyCirrus(sky, u.cameraPos.xyz, rayDir, u.lavaA.y, u, noiseVol, u.cirrusC.x, skyLUT, lut);

    float yCos = rayDir.y;
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    float3 col = sky;
    float tEnter = 0.0f, tExit = -1.0f;
    if (ro.y < baseY) {
        if (yCos >= 0.01f) { tEnter = (baseY - ro.y) / yCos; tExit = (topY - ro.y) / yCos; }
    } else if (ro.y <= topY) {
        tEnter = 0.0f;
        tExit = yCos > 0.001f ? (topY - ro.y) / yCos
              : (yCos < -0.001f ? (baseY - ro.y) / yCos : (topY - baseY) * 4.0f);
    } else if (yCos <= -0.01f) {
        tEnter = (topY - ro.y) / yCos; tExit = (baseY - ro.y) / yCos;
    }
    tEnter = max(tEnter, 0.0f);
    if (tExit > tEnter) {
        float thickness = topY - baseY;
        int   steps = max(8, int(cv.quality.y));
        float marchLen = min(tExit - tEnter, thickness * 14.0f);   // as the dome (DH-1871)
        steps = int(float(steps) * clamp(marchLen / (thickness * 4.0f), 1.0f, 2.0f));
        float dt = marchLen / float(steps);
        float tEnd = tEnter + marchLen;
        // A fresh step offset every sample: the accumulator integrates away the step banding the
        // dome avoids only by not jittering at all.
        // The step offset and the light-march offset are STRATIFIED across the accumulated samples
        // (sample k of N lands at random inside stratum k, per texel) rather than white noise per
        // texel: N white-noise samples leave grain an 8-sample still can't average away, while N
        // strata turn a hard shading step into an N-level gradient with almost no grain.
        float strata = float(max(1u, cv.samples.x));
        float tc = tEnter + dt * fract((float(sIdx) + cumulusHash(t, 5u + sIdx * 13u)) / strata);

        float gF = u.lighting.x, gB = u.lighting.y;
        float absK = max(0.05f, u.lighting.z);
        float densityScale = u.cloudShape.y;
        bool   physLit = u.skyGrade.z > 0.5f;
        float3 sunIrr  = physLit ? u.cloudLitSun.xyz : u.sunColor.xyz * u.sunColor.w;
        float3 ambBase = physLit ? u.cloudLitAmbient.xyz : u.skyZenith.xyz;
        CumulusLightIn li;
        li.sunIrr = sunIrr; li.sunL = -u.sunDir.xyz;
        li.cosT = clamp(dot(rayDir, -u.sunDir.xyz), -1.0f, 1.0f);
        li.sunActive = (sunIrr.x + sunIrr.y + sunIrr.z) > 1e-3f;
        li.moonL = normalize(u.moonParams.xyz);
        li.cosM = clamp(dot(rayDir, li.moonL), -1.0f, 1.0f);
        li.phaseM = mix(hg(li.cosM, gF) + 0.5f * hg(li.cosM, gB), 0.5f, 0.25f);
        li.moonGain = u.atmosphereParams.w; li.moonActive = li.moonGain > 1e-3f;
        float ambGrey = clamp(u.skyZenith.w, 0.0f, 1.0f);
        li.ambCol = mix(ambBase, float3(dot(ambBase, float3(0.2126f, 0.7152f, 0.0722f))), ambGrey);
        li.ambient = u.cloudShape.w;
        li.gF = gF; li.gB = gB; li.absK = absK; li.msStrength = u.cloudExtra2.x;
        float lightSteps = cv.quality.z;
        float detail = cv.quality.x;
        float pixAng = max(cv.cameraWorldPos.w, 1e-6f) * float(sc);

        float3 lum = float3(0.0f);
        float trans = 1.0f, hitDist = 0.0f, hitW = 0.0f;
        // Empty-space skipping: stride 3·dt through clear air; on the first hit step back and
        // walk the cloud at dt, returning to the long stride after 6 empty samples.
        int empty = 6;
        float lj = fract((float(sIdx) + cumulusHash(t, 3u + sIdx * 17u)) / strata + 0.37f);
        for (int i = 0; i < steps * 2 && tc < tEnd; ++i) {
            if (trans < 0.03f) break;
            float3 pos = ro + rayDir * tc;
            float foot = tc * pixAng;
            // Detail LOD by footprint: the ~4 m octave while a texel spans < ~6 m, the ~1.5 m one
            // while it spans < ~2 m — finer than the texel only aliases.
            float hd = detail * (saturate(2.0f - foot / 6.0f) + saturate(2.0f - foot / 2.0f)) * 0.5f;
            float density = cumulusDensityS(pos, u, noiseVol, hd, cs) * densityScale;
            if (u.cloudField.w > 0.0f)
                density *= 1.0f - smoothstep(u.cloudField.z, u.cloudField.w, length(pos.xz - u.cloudField.xy));
            if (density > 1e-6f) {
                if (empty >= 6 && i > 0) {       // entered from a long stride: back up, walk fine
                    tc = max(tEnter, tc - 2.0f * dt);
                    empty = 0;
                    continue;
                }
                empty = 0;
                float jl = fract(lj + float(i) * 0.7548777f);
                float3 L = sculptOn(cs) ? sculptSampleLight(pos, li, min(hd, 1.0f), jl, u, noiseVol, cs)
                                        : cumulusSampleLight(pos, li, lightSteps, true, true, min(hd, 1.0f), jl, u, noiseVol, false, noiseVol);
                float stepTrans = exp(-density * dt * absK * 0.4f);
                float wgt = trans * (1.0f - stepTrans);
                hitDist += wgt * tc; hitW += wgt;
                lum += trans * L * (1.0f - stepTrans);
                trans *= stepTrans;
            } else {
                empty = min(empty + 1, 6);
            }
            tc += (empty >= 6) ? 3.0f * dt : dt;
        }
        if (hitW > 1e-4f) {
            float haze = 1.0f - exp(-(hitDist / hitW) / max(baseY * 12.0f, 1.0f));
            float3 hazeCol = mix(sky, float3(dot(sky, float3(0.2126f, 0.7152f, 0.0722f))),
                                 max(clamp(u.skyZenith.w, 0.0f, 1.0f), pow(saturate(u.cloudShape.x), 3.0f)));   // a full deck greys the air under it without the lever too (DH-1873)
            lum = mix(lum, hazeCol * (1.0f - trans), haze);
        }
        float fadeLo = u.cloudExtra2.z > 0.0f ? u.cloudExtra2.z : 0.02f;
        float fadeHi = u.cloudExtra2.w > 0.0f ? u.cloudExtra2.w : 0.22f;
        float blend = smoothstep(fadeLo, fadeHi, abs(yCos));
        col = sky * mix(1.0f, trans, blend) + lum * blend;
    }
    col = col / (1.0f + col * 0.10f);   // the dome's soft Reinhard, so the two are twins
    float3 delta = col - cumulusDomeSample(dome, rayDir, cv.canvas.y > 0u);
    accum.write(accum.read(t) + float4(delta, 1.0f), t);
}

#define CUMULUS_INVIEW_KERNEL(NAME, MS, MEDIUM)                                                  \
kernel void NAME(texture2d<float, access::read_write> accum   [[texture(0)]],                  \
                 texture3d<float, access::sample> noiseVol    [[texture(1)]],                  \
                 depth2d<float,   access::read>   gDepth      [[texture(2)]],                  \
                 texture2d<float, access::sample> dome        [[texture(3)]],                  \
                 constant SkyUniforms &u                      [[buffer(0)]],                   \
                 constant CumulusInViewUniforms &cv           [[buffer(1)]],                   \
                 device const float4* skyLUT                  [[buffer(2)]],                   \
                 SCULPT_INVIEW_ARGS                                                            \
                 uint2 gid                                    [[thread_position_in_grid]]) {   \
    illumiCumulusInViewImpl<MS>(accum, noiseVol, gDepth, dome, SCULPT_MAKE, u, cv, skyLUT, gid, MEDIUM);      \
}
CUMULUS_INVIEW_KERNEL(illumi_cumulus_inview, false, NishitaMieBuiltin())
CUMULUS_INVIEW_KERNEL(illumi_cumulus_inview_ms, true, NishitaMieBuiltin())
CUMULUS_INVIEW_KERNEL(illumi_cumulus_inview_aerosol, false, NishitaMieAerosol(u.aerosolA, u.aerosolB))
CUMULUS_INVIEW_KERNEL(illumi_cumulus_inview_ms_aerosol, true, NishitaMieAerosol(u.aerosolA, u.aerosolB))

// The resolve: ADD the accumulated mean delta to every sky pixel, bilinear over the accumulator
// (texels with no samples carry no weight, so a silhouette never pulls in unmarched texels; a
// pixel with none at all keeps the dome). Runs only once every texel has a sample (the host
// waits a full interleave cycle), so the canvas switches from the dome to the march at once
// rather than through a half-filled sparkle.
kernel void illumi_cumulus_inview_resolve(
    texture2d<float, access::read_write> hdr     [[texture(0)]],
    texture2d<float, access::read>       accum   [[texture(1)]],
    depth2d<float,   access::read>       gDepth  [[texture(2)]],
    constant uint4 &cfg                          [[buffer(0)]],   // x = accumulator scale s
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= hdr.get_width() || gid.y >= hdr.get_height()) return;
    if (gDepth.read(gid) < 0.99999f) return;
    float sc = float(max(1u, cfg.x));
    int2 amax = int2(accum.get_width() - 1, accum.get_height() - 1);
    float2 p = (float2(gid) + 0.5f) / sc - 0.5f;
    int2 p0 = int2(floor(p));
    float2 f = p - float2(p0);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int jy = 0; jy < 2; ++jy) {
        for (int jx = 0; jx < 2; ++jx) {
            float4 a = accum.read(uint2(clamp(p0 + int2(jx, jy), int2(0), amax)));
            if (a.w < 0.5f) continue;
            float w = (jx == 0 ? 1.0f - f.x : f.x) * (jy == 0 ? 1.0f - f.y : f.y);
            acc += (a.rgb / a.w) * w;
            wsum += w;
        }
    }
    if (wsum <= 1e-5f) return;
    float4 c = hdr.read(gid);
    hdr.write(float4(max(c.rgb + acc / wsum, float3(0.0f)), c.a), gid);
}

// ── Cumulus in-view: the REPROJECTING resolve (`cumulusInViewReprojection`, DH-0578) ─────────────
//
// The last converged accumulator (the HISTORY) was built from another camera. A pixel's cloud is
// found in it by projecting the point where the pixel's ray meets the middle of the slab through the
// history's (unjittered) view-projection: a pure rotation is exact (that point is as good as any on
// the ray), and a translation is corrected by the deck's own parallax. The history fades out at its
// frame's edges (rotation reveals sky it never marched — that shows the dome) and with distance from
// where it was built. The new accumulator blends in by α once it has a full cycle.

struct CumulusReprojectUniforms {
    float4x4 invViewProjection;  // this frame's clip → world
    float4x4 historyViewProj;    // the history's world → clip (unjittered)
    float4   cameraWorldPos;     // xyz = eye; w = α (0 = history only, 1 = the new accumulator)
    float4   historyCam;         // xyz = the history's eye; w = edge fade width (history uv)
    float4   parallax;           // x = mid-slab Y, y/z = translation fade start/end (m), w = far t
    uint4    cfg;                // x = accumulator scale s, y = history valid, zw = canvas size
};

// Mean delta over the 2×2 accumulator texels around `p` (texel coords), skipping unsampled texels.
inline float3 cumulusAccumMean(texture2d<float, access::read> a, float2 p, thread float &wsum) {
    int2 amax = int2(a.get_width() - 1, a.get_height() - 1);
    int2 p0 = int2(floor(p));
    float2 f = p - float2(p0);
    float3 acc = float3(0.0f);
    wsum = 0.0f;
    for (int jy = 0; jy < 2; ++jy) {
        for (int jx = 0; jx < 2; ++jx) {
            int2 q = p0 + int2(jx, jy);
            if (any(q < int2(0)) || any(q > amax)) continue;
            float4 s = a.read(uint2(q));
            if (s.w < 0.5f) continue;
            float w = (jx == 0 ? 1.0f - f.x : f.x) * (jy == 0 ? 1.0f - f.y : f.y);
            acc += (s.rgb / s.w) * w;
            wsum += w;
        }
    }
    return wsum > 1e-5f ? acc / wsum : float3(0.0f);
}

kernel void illumi_cumulus_inview_resolve_reproject(
    texture2d<float, access::read_write> hdr     [[texture(0)]],
    texture2d<float, access::read>       accum   [[texture(1)]],
    depth2d<float,   access::read>       gDepth  [[texture(2)]],
    texture2d<float, access::read>       history [[texture(3)]],
    constant CumulusReprojectUniforms &r         [[buffer(0)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= hdr.get_width() || gid.y >= hdr.get_height()) return;
    if (gDepth.read(gid) < 0.99999f) return;
    float sc = float(max(1u, r.cfg.x));
    float alpha = saturate(r.cameraWorldPos.w);
    float2 canvas = float2(r.cfg.zw);

    float wA = 0.0f;
    float3 dA = alpha > 0.0f ? cumulusAccumMean(accum, (float2(gid) + 0.5f) / sc - 0.5f, wA) : float3(0.0f);

    float3 dB = float3(0.0f);
    float wB = 0.0f;
    if (r.cfg.y != 0u && alpha < 1.0f) {
        float2 uv = (float2(gid) + 0.5f) / canvas;
        float4 wp = r.invViewProjection * float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 1.0f, 1.0f);
        float3 ro = r.cameraWorldPos.xyz;
        float3 d = normalize(wp.xyz / wp.w - ro);
        float t = r.parallax.w;
        if (d.y > 1e-3f) t = min(t, max(r.parallax.x - ro.y, 1.0f) / d.y);
        float4 c = r.historyViewProj * float4(ro + d * t, 1.0f);
        if (c.w > 1e-4f) {
            float2 ndc = c.xy / c.w;
            float2 huv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            float e = min(min(huv.x, 1.0f - huv.x), min(huv.y, 1.0f - huv.y));
            // The fade band grows with how far the history has slid: at a near-identity reprojection
            // (the first moving frame) it is ~0 wide, so the frame border does not step back toward
            // the dome; after a real turn the revealed edge is a soft ramp, not a seam.
            float band = clamp(2.0f * length(huv - uv), 1e-4f, max(r.historyCam.w, 1e-4f));
            float wEdge = smoothstep(0.0f, band, e);
            float wT = 1.0f - smoothstep(r.parallax.y, r.parallax.z, length(ro - r.historyCam.xyz));
            if (wEdge * wT > 0.0f) {
                float ws = 0.0f;
                float3 v = cumulusAccumMean(history, huv * canvas / sc - 0.5f, ws);
                if (ws > 1e-5f) { dB = v; wB = wEdge * wT; }
            }
        }
    }
    if (wA <= 0.0f && wB <= 0.0f) return;
    float3 add = mix(dB * wB, dA, alpha);
    float4 c = hdr.read(gid);
    hdr.write(float4(max(c.rgb + add, float3(0.0f)), c.a), gid);
}

// ── Cloud shadow map (Daydream DH-1462) — the deck's transmittance toward the sun over world XZ ────
//
// One texel per thread: march the sun ray from the shadow plane (`groundY`) through the slab with the
// SAME density (`cumulusDensityHD` at the dome's detail, the cloud-field fade) and the SAME extinction
// the sky's own march uses (exp(−ρ·dt·absK·0.4)), so a cloud's shadow is that cloud. No jitter: the
// fixed sample positions slide continuously with the texel, so the result is smooth (low variance)
// and the bilinear reader softens it further. Header (centre, extent, resolution, groundY) is the
// host's; see IlluminatoramaCloudShadow.h for the layout.
kernel void volSkyCloudShadowMap(device float* cs                       [[buffer(0)]],
                                 constant SkyUniforms &u                [[buffer(1)]],
                                 constant uint4 &cfg                    [[buffer(2)]],   // x = march steps
                                 texture3d<float, access::sample> noiseVol [[texture(0)]],
                                 texture3d<float, access::sample> sf0 [[texture(1)]], texture3d<float, access::sample> sf1 [[texture(2)]],
                                 texture3d<float, access::sample> sf2 [[texture(3)]], texture3d<float, access::sample> sl0 [[texture(4)]],
                                 texture3d<float, access::sample> sl1 [[texture(5)]], texture3d<float, access::sample> sl2 [[texture(6)]],
                                 constant CloudSculptParams &sculptP    [[buffer(3)]],   // the sculpted deck (DH-1893); grid.w 0 = procedural
                                 uint2 gid                              [[thread_position_in_grid]]) {
    const CloudSculpt deck = SCULPT_MAKE;
    uint res = uint(cs[4]);
    if (gid.x >= res || gid.y >= res) return;
    uint idx = 8u + gid.y * res + gid.x;
    float3 L = normalize(-u.sunDir.xyz);
    if (L.y <= 0.02f) { cs[idx] = 1.0f; return; }
    float ext = cs[2], gy = cs[5];
    float2 g = float2(cs[0], cs[1]) + ((float2(gid) + 0.5f) / float(res) - 0.5f) * ext;
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    float thickness = max(topY - baseY, 1.0f);
    float t0 = max(baseY - gy, 0.0f) / L.y;
    float t1 = max(topY - gy, 0.0f) / L.y;
    t1 = min(t1, t0 + thickness * 6.0f);          // a grazing sun: the first six thicknesses decide it
    int steps = max(8, int(cfg.x));
    float dt = (t1 - t0) / float(steps);
    float densityScale = u.cloudShape.y;
    float absK = max(0.05f, u.lighting.z);
    float3 o = float3(g.x, gy, g.y);
    float od = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float3 pos = o + L * (t0 + (float(i) + 0.5f) * dt);
        float d = cumulusDensityS(pos, u, noiseVol, 0.0f, deck) * densityScale;
        if (u.cloudField.w > 0.0f)
            d *= 1.0f - smoothstep(u.cloudField.z, u.cloudField.w, length(pos.xz - u.cloudField.xy));
        od += d * dt;
    }
    cs[idx] = exp(-od * absK * 0.4f);
}

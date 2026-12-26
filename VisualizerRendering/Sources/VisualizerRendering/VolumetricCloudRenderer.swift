import Foundation
import Metal
import OSLog
import SceneKit
import simd
import VisualizerCore

// ── VOLUMETRIC CLOUD RENDERER ────────────────────────────────────────────────
//
// Renders a Rayleigh-ish atmosphere + a volumetric cumulus deck into TWO
// equirect HDR `MTLTexture`s that SceneKit consumes separately:
//
//   • `lightingEnvironmentTexture` (default 256×128) ← bind to
//     `scene.lightingEnvironment.contents`. Tiny, ~1 ms to render, dispatched
//     EVERY `render(params:)` call. PBR lighting tracks the sun smoothly
//     even when the dome is throttled, so cinematic time-of-day scenes
//     (UFO dawn/dusk, NapaValley balloon traversal) don't feel sluggish.
//
//   • `outputTexture` (default 2048×1024, opt-in 4K) ← visible sky dome.
//     Wrap it via `makeSkyDome(followingCamera:)`. Expensive (~30–50 ms
//     with the baked noise volume), throttled by `minRenderInterval`. Do
//     NOT bind it to `scene.background.contents`: that path flat-maps the
//     equirect across the camera viewport so yawing the camera drags the
//     sky with it. The dome wraps the texture onto an inside-facing
//     SCNSphere whose position follows the camera, giving the equirect a
//     true panoramic projection.
//
// Two compute dispatches per `render(params:)`:
//   1. IBL pass into `lightingEnvironmentTexture` — every call, gated by a
//      separate 2-slot semaphore (back-pressure safety, never expected to
//      trip in practice — kernel is ~1 ms here).
//   2. Dome pass into `outputTexture` — gated by `minRenderInterval` and
//      a 2-slot in-flight semaphore. This is the one that protects against
//      the Metal command-queue saturation freeze documented in commit
//      history; it stays in even with the baked-noise speedup.
//
// Both dispatches use the same `volSkyRender` kernel + same uniforms; only
// the destination texture differs. The kernel reads the baked 3D noise
// volume (see `NoiseVolume`) bound at `[[texture(1)]]` — one trilinear
// sample per march step replaces ~60 hash ops, the dominant speedup over
// the inline-noise V1.
//
// USAGE
// ─────
//
//     let cloud = VolumetricCloudRenderer(engine: .shared)
//     scene.lightingEnvironment.contents = cloud.lightingEnvironmentTexture
//     scene.rootNode.addChildNode(cloud.makeSkyDome(followingCamera: cameraNode))
//     // every tick:
//     cloud.render(params: .init(time: now, coverage: 0.55, ...))
//
// Textures are reference-stable across calls — bind once.

@MainActor
public final class VolumetricCloudRenderer {

    static let log = Logger(subsystem: AppLog.subsystem, category: "VolumetricCloudRenderer")

    // ── Public API ──────────────────────────────────────────────────

    /// High-resolution equirect HDR texture used by the visible sky dome
    /// (see `makeSkyDome(followingCamera:)`). Updated on the
    /// `minRenderInterval` throttle — this is the expensive dispatch.
    /// Reference-stable across `render(params:)` calls — bind once.
    public private(set) var outputTexture: MTLTexture

    /// Low-resolution equirect HDR texture for SceneKit IBL. Bind to
    /// `scene.lightingEnvironment.contents`. Updated EVERY
    /// `render(params:)` call (kernel is ~1 ms at the default 256×128),
    /// so PBR lighting tracks the sun smoothly regardless of the dome
    /// throttle. Reference-stable — bind once.
    ///
    /// Drawn only once a host has asked for it (Daydream DH-2035). A host that lights from the dome never reads it,
    /// and under a cumulus deck the draw is not ~1 ms: it was 4.4 ms of GPU beside every frame of Daydream's, in a
    /// command buffer of its own that no frame timing counted.
    public var lightingEnvironmentTexture: MTLTexture { lightingEnvironmentWanted = true; return iblTexture }
    private let iblTexture: MTLTexture
    private var lightingEnvironmentWanted = VolumetricCloudRenderer.alwaysDrawsLightingEnvironment
    /// A/B lever (`VIZ_SKY_IBL_ALWAYS=1`): new renderers draw it from the start, asked or not.
    nonisolated(unsafe) public static var alwaysDrawsLightingEnvironment = getenv("VIZ_SKY_IBL_ALWAYS") != nil

    public let device: MTLDevice
    public let resolution: SIMD2<Int>
    public let iblResolution: SIMD2<Int>

    // ── Burst lights (fireworks in the clouds) ──────────────────────
    //
    // Optional point-light list marched as single-scattered in-scatter inside
    // the cloud volume — a burst below the deck glows the cloud base from
    // underneath; a light inside the slab illuminates the interior around
    // itself. The buffer holds `BurstLight` entries (the shared 48-byte
    // struct from BurstLightField); hosts typically pass either
    // `BurstLightField.buffer.buffer` directly or a per-tick packed copy
    // (bursts + rising shell heads). When `burstLights` is nil or count is
    // 0 the kernel skips the loop — zero cost for non-fireworks scenes.

    /// Light list consumed by the next `render(params:)`. Layout-locked to
    /// the shared `BurstLight` struct. Reference is held, not copied — the
    /// host may rewrite contents between renders.
    public var burstLights: MTLBuffer?
    /// Number of live entries at the head of `burstLights`.
    public var burstLightCount: Int = 0
    /// Scalar on the in-scatter term so hosts balance the fireworks glow
    /// against sun/ambient. ~0.2–0.5 for typical burst intensities (≈8).
    public var burstLightGain: Float = 0.3

    /// Renderer parameters. Marked `Sendable` so callers can compute it off
    /// the main actor and pass it in; the renderer itself is `@MainActor`.
    public struct Params: Sendable {
        // ── Camera + time ─────────────────────────────────────
        public var time: Float = 0
        public var cameraPos: SIMD3<Float> = .zero

        // ── Sun ───────────────────────────────────────────────
        /// Direction sunlight TRAVELS (i.e. *from* the sun *to* the scene).
        /// Matches SceneKit's directional-light convention. Will be normalised.
        /// Default corresponds to a sun at azimuth 0.82 rad, elevation
        /// 0.72 rad — upper-right of the frame at typical Flying Cats
        /// FOVs, lining up with the SCN directional fill.
        public var sunDir: SIMD3<Float> = normalize(SIMD3<Float>(-0.513, -0.659, -0.550))
        /// HDR colour of direct sunlight. >1 components are fine — the kernel
        /// applies a soft Reinhard before writing.
        public var sunColor: SIMD3<Float> = SIMD3<Float>(1.30, 1.20, 1.00)
        /// Sun disk intensity scalar (relative to `sunColor`). 1 = normal,
        /// 5+ = bright HDR disk that drives SceneKit's exposure adaptation.
        /// 10.3 = 6 × 1.72 (Cloud Test's "1.72" slider × the 6× host scale).
        public var sunIntensity: Float = 10.3

        // ── Sky gradient ──────────────────────────────────────
        public var skyZenith:   SIMD3<Float> = SIMD3<Float>(0.18, 0.36, 0.78)
        public var skyHorizon:  SIMD3<Float> = SIMD3<Float>(0.74, 0.82, 0.95)
        public var groundColor: SIMD3<Float> = SIMD3<Float>(0.22, 0.20, 0.18)
        /// Power applied to the elevation curve. 1 = linear; >1 = horizon
        /// band sits lower (sky stays deep blue across more of the dome).
        public var hazePower: Float = 1.6
        /// How fast rays below the horizon fade to ground colour. 1 (the default) is the
        /// physical rate; **smaller is softer** — the haze band under the horizon gets
        /// proportionally wider — and larger hands over to `groundColor` sooner.
        ///
        /// Live in `.nishita` since 2026-08-11, where it scales the airlight handover
        /// `exp(-k/theta)` (`nishitaAtmosphereColor`). It had been documented as exactly
        /// this control since it was added and read by NEITHER atmosphere; the
        /// `.proceduralGradient` path still ignores it (its own fade is a fixed
        /// `smoothstep(-0.30, 0)` on elevation).
        public var groundBlend: Float = 1.0

        // ── Cloud slab + shape ────────────────────────────────
        // Defaults are tuned for "scene-scale" Visualizer scenes where the
        // camera sits ~5 units up and the visible world extends ~30–50
        // units in front of it (Flying Cats, etc.). Real-world cloud
        // altitudes (cumulus base 600–1500 m) would put the deck so far
        // overhead that the slab would barely move under any noise period
        // the kernel could sample — the deck would read as a featureless
        // grey wash. Treat these as artistic numbers, not metres.
        // These defaults are the values we settled on in Cloud Test as the
        // baseline "good cumulus" recipe — a thin slab at altitude 28..37,
        // mid-coverage with low erosion and a strong anvil weight, lit
        // with a bright sun + full powder. Going further than ±10–20% on
        // any single one should still read as recognisable cumulus; if a
        // scene wants something different (storm clouds, overcast, etc.)
        // it should pass overrides rather than redefine the baseline here.
        /// Altitude (world Y) the cloud bases sit at.
        public var cloudBaseY: Float = 28
        /// Altitude (world Y) the cloud tops reach.
        public var cloudTopY: Float = 37
        /// Multiplier on world XZ when looking up cloud noise. Larger =
        /// smaller-looking clouds. 0.039 puts roughly four-to-six discrete
        /// cumulus mounds across the visible sky at Flying Cats's camera
        /// scale (cats ~1–4 units, camera ~22 units back).
        public var horizontalScale: Float = 0.039
        /// 0 = no anvil shoulder, 1 = pronounced anvil-shelf cumulonimbus.
        /// 0.94 sounds like cumulonimbus but combined with the thin slab
        /// (9-unit-thick band) actually just gives cumulus a flat, wide
        /// crown — the anvil shoulder doesn't have headroom to flare.
        public var anvil: Float = 0.94

        // ── Cloud field ──────────────────────────────────────
        /// Sky fraction covered. 0 = clear, 1 = overcast.
        public var coverage: Float = 0.51
        /// Mass multiplier on raw FBM density. 1 is normal; 2 = pillowy
        /// dense cumulus, 0.5 = thin haze.
        public var density: Float = 1.0
        /// Worley erosion weight (0..1). Higher chews more gaps into the
        /// dense FBM body — broken cumulus. Low (0.23) keeps each cumulus
        /// mound coherent rather than shredding it into wispy fragments,
        /// which was the "Spanish surrealist blobs" failure mode.
        public var erosion: Float = 0.23
        /// Sky-light fill on the unlit side. 0..1; 0.95 reads as a bright
        /// daytime cumulus where even the shadow side is well-lit by sky
        /// bounce. Drop to ~0.55 for moody / pre-storm clouds.
        public var ambient: Float = 0.95
        /// Desaturates the cloud underside's sky-ambient fill toward a neutral,
        /// luminance-preserving grey. 0 = the physical blue sky-ambient (a thin
        /// deck reads correctly; a thick opaque deck reads as "deeper blue sky"
        /// from below). 1 = grey — an overcast deck reads as overcast (DH-0585).
        /// Only the overcast preset drives this up; other decks stay at 0.
        public var cloudAmbientGrey: Float = 0

        // ── Wind ─────────────────────────────────────────────
        /// XZ unit direction the wind blows from -> to. Will be normalised.
        public var windDirection: SIMD2<Float> = SIMD2<Float>(cos(0.2), sin(0.2))
        public var windSpeed: Float = 0.7

        // ── Lighting tuning ──────────────────────────────────
        /// HG forward-scatter lobe. ~0.44 gives a believable silver-lining
        /// brightness around the sun without the inner cloud going opaque.
        public var phaseForward: Float = 0.44
        /// HG back-scatter lobe (negative). Near-zero (-0.05) keeps the
        /// dark side of the cloud from being too dim relative to ambient.
        public var phaseBack: Float = -0.05
        /// Light absorption coefficient. 1..6. Bigger = darker interiors.
        public var absorption: Float = 2.0
        /// Powder term — darkens the lit side of dense regions so the
        /// silhouette pops. Full powder (1.0) crisps the edges nicely
        /// at low coverage; back off toward 0.4 for overcast skies where
        /// you don't want the dense-side dimming.
        public var powder: Float = 1.0

        // ── March budgets ────────────────────────────────────
        public var cloudSteps: Int = 64
        /// 5 light samples (vs. earlier 4) tightens self-shadow tone at
        /// the silhouette edge without measurable cost.
        public var lightSteps: Int = 5

        // ── Night sky ─────────────────────────────────────────────────
        /// Unit vector pointing FROM the scene TOWARD the moon. Ignored when
        /// `moonIntensity == 0`. Default is an arbitrary position; callers
        /// should set this from a time-of-day orbit (e.g. sun's antipodal
        /// position offset by the moon's current orbital phase).
        public var moonDir: SIMD3<Float> = SIMD3<Float>(0.4, 0.6, -0.7)
        /// Moon phase: 0 = new moon (dark side facing us), 0.5 = half,
        /// 1 = full moon. Drives the terminator shading on the disk.
        public var moonPhase: Float = 0.75
        /// Moon disk brightness. 0 = no moon rendered (daytime default).
        /// 0.8–1.2 = clearly visible moon. The kernel multiplies this by
        /// `nightBlend`, so it still fades out if the sun is above the horizon.
        public var moonIntensity: Float = 0.0
        /// Star-field brightness ceiling. 0 = off (daytime default).
        /// 1 = clear dark-sky star field. The kernel multiplies by `nightBlend`
        /// so stars always fade in as the sun sets regardless of this value.
        public var starBrightness: Float = 0.0
        /// Horizon fade window for the cloud composite, in |rayDir.y| units. The
        /// deck fades to nothing below `cloudHorizonFadeStart` and reaches full
        /// strength above `cloudHorizonFadeEnd` — the guard against grazing-ray
        /// over-integration reading as a building band on the equator. 0/0 (the
        /// defaults) keep the legacy 0.02/0.22 window, byte-identical for every
        /// non-opting scene. A ground-level architectural camera (house scenes)
        /// sees sky ONLY near the horizon, so it needs a much tighter window
        /// (e.g. 0.005/0.06) or the whole deck is invisible in typical frames.
        public var cloudHorizonFadeStart: Float = 0
        public var cloudHorizonFadeEnd: Float = 0
        /// Whether the star field + moon disk are baked INTO this equirect dome
        /// (the default — right for SceneKit-dome hosts). A host whose lighting
        /// pass composites the analytic screen-resolution night sky instead
        /// (IlluminatoramaRenderer's `nightSky*` properties) sets this false so
        /// the dome doesn't double-draw a blurry low-res copy underneath: at
        /// 2048×1024 one dome texel spans several screen pixels, which is
        /// exactly the "stars are gaussian blobs" artifact.
        public var celestialsInDome: Bool = true

        // ── Physical night sky (opt-in; IlluminatoramaNightSky.h) ─────
        /// `.legacy` (default) keeps the original dome night sky byte-for-byte — the
        /// lat-long star grid and a ~3° moon (whose Pac-Man wedge terminator IS fixed for
        /// every host: the dome moon now lights a real sphere, phase from `moonPhase`).
        /// `.physical` switches every night-sky path this renderer feeds to the shared
        /// physical model: an equal-area, magnitude-distributed, extinguished, twinkling
        /// star field with the Milky Way; the moon at its true size with the near side's
        /// maria, a real terminator from `sunDir`, earthshine and an aureole; and the SKY
        /// GLOW — the atmosphere lit by the moon (the nishita march with the moon as its
        /// light), airglow and zodiacal light — so a moonlit sky is deep blue, not black.
        /// The physical model reads the moon's phase from the GEOMETRY (`moonDir` vs the
        /// true `sunDir`) unless `moonPhaseOverride` is set.
        public enum NightSkyModel: Int, Sendable {
            case legacy = 0
            case physical = 1
        }
        public var nightSkyModel: NightSkyModel = .legacy
        /// Moon angular RADIUS (radians). 0 = the model's default: ≈3.2° for `.legacy` (its
        /// historical dome size), the real 0.00452 (0.26°) for `.physical`.
        public var moonAngularRadius: Float = 0
        /// `.physical` only: nil = phase from the true sun/moon geometry (the default);
        /// a value (0 new … 1 full, illuminated fraction) lights the moon as if at that
        /// phase — the fixed-phase behaviour of `.legacy`, for a host that places the moon
        /// by hand.
        public var moonPhaseOverride: Float? = nil
        /// `.physical` only — gains, 1 = physical: the lunar aureole (raise it for haze /
        /// thin cirrus), earthshine, the Milky Way, stellar scintillation, airglow and
        /// zodiacal light.
        public var moonHalo: Float = 1
        public var earthshine: Float = 1
        public var milkyWay: Float = 1
        public var starTwinkle: Float = 1
        public var airglow: Float = 1
        public var zodiacalLight: Float = 1
        /// `.physical` only — the ONE radiance scale of the night: scene radiance of a
        /// magnitude-0 flux spread over one steradian. Stars, Milky Way, airglow, zodiacal
        /// light, the aureole AND the moonlit sky (full moon ≈ 2690 of these at the zenith)
        /// all derive from it, so they stay in their real proportions to each other. The
        /// moon DISK keeps `moonIntensity` (its true contrast can't be displayed).
        public var nightRadiance: Float = 1.5e-5
        /// `.physical` only — ARTIFICIAL SKYGLOW (light pollution): a city's upward light
        /// scattered back down by the lower atmosphere, which in a town is the night sky's
        /// dominant light — 10–50× the natural airglow at the zenith, more toward the horizon.
        /// Zenith radiance in the night's radiance unit (magnitude-0 flux per sr — the same unit
        /// as `nightRadiance`'s), e.g. `NightSkyEphemeris.skyRadiance(magnitudesPerSquareArcsecond:
        /// 18)` ≈ 2690 for a big city. It is part of the dome, so it lights the IBL, the
        /// radiance probes and the star / Milky Way washout like the rest of the night glow.
        /// 0 (default) ⇒ off, byte-identical.
        public var artificialSkyglow: Float = 0
        /// Horizon ÷ zenith brightness of the skyglow (all-sky surveys from inside a city: ~2.5–6;
        /// 1 = flat). Ignored while `artificialSkyglow` is 0.
        public var artificialSkyglowHorizonRatio: Float = 4
        /// Colour temperature (K) of the skyglow — a city's mix of sodium and LED street light
        /// after Rayleigh scattering; ~3500 K reads as the familiar amber-grey.
        public var artificialSkyglowTemperature: Float = 3500
        /// `.physical` only — the faintest star (visual magnitude) drawn; 0 (default) = no limit
        /// beyond the model's per-pixel washout. A city host passes the naked-eye limit its
        /// skyglow implies (`NightSkyEphemeris.nakedEyeLimitingMagnitude`, ≈ 4 at 18 mag/arcsec²).
        public var starLimitingMagnitude: Float = 0
        /// `.physical` only — world → J2000-equatorial rotation (quaternion ix, iy, iz, r),
        /// from `NightSkyEphemeris`. Turns the stars about the pole with the hour, orients
        /// the Milky Way and the moon's face. Identity by default.
        public var celestialOrientation: SIMD4<Float> = SIMD4(0, 0, 0, 1)

        // ── Atmosphere model ───────────────────────────────────────────
        /// Which atmosphere to bake under the clouds.
        ///
        /// `.nishita` (DEFAULT as of 2026-06-12) is a physically-based single-scattering
        /// atmosphere (Nishita 1993) marched in the kernel: correct λ⁻⁴
        /// horizon reddening, real twilight as the sun crosses the horizon,
        /// and consistent aerial perspective, all derived from the sun
        /// position rather than dialed in per scene. `skyZenith`/`skyHorizon`
        /// are ignored in this mode (but `skyZenith` still feeds cloud
        /// ambient, and `groundColor` still fills the lower hemisphere).
        /// Ozone (Chappuis-band) absorption is included; multiple scattering is the
        /// opt-in `atmosphereMultipleScattering` (off = single scatter, as always).
        ///
        /// `.proceduralGradient` is the original art-directed three-band
        /// gradient driven by `skyZenith` / `skyHorizon` / `hazePower` —
        /// cheap, fully tunable, but a fake. Scenes whose look was tuned
        /// around the gradient can opt back in explicitly.
        public enum AtmosphereModel: Int, Sendable {
            case proceduralGradient = 0
            case nishita = 1
        }
        public var atmosphere: AtmosphereModel = .nishita

        // ── Multiple scattering (opt-in, `.nishita` only — VZ-0159) ─────
        /// **Physically based MULTIPLE SCATTERING for the Nishita sky.** Off (the default) =
        /// the single-scatter march, byte-identical for every existing host.
        ///
        /// Single scattering alone is a daytime approximation: it leaves out ~30 % of the blue
        /// zenith by day, and in twilight — where the sky away from the sun is lit ENTIRELY by
        /// light scattered more than once — it reddens to magenta past −4° and goes exactly
        /// black at −7.8° (its 60 km shell is then in the Earth's shadow), a whole nautical
        /// twilight before the real sky does. On, the sky is Hillaire's LUT method (EGSR 2020)
        /// built from the same atmosphere constants, extended where a brute-force reference
        /// showed it fails in deep twilight (orders 2…5 iterated non-locally, the true phase at
        /// the first bounce, the Rayleigh phase's quadrupole at the last) and with a 100 km
        /// atmosphere top; the moonlit sky is summed with the sunlit one in the same march (no
        /// fixed cross-fade window, so the sky never dips below the moonlit sky at the
        /// hand-off). Measured against a double-precision path-traced reference of the same
        /// atmosphere: zenith within ±0.06 stops, a 30°-up sky 90° from the sun within 0.14,
        /// the anti-solar horizon within 0.4, sun +10° … −15° — and within ~1 stop of Koomen
        /// et al. (1952)'s measured zenith through −9°. See
        /// docs/illuminatorama/nishita-multiple-scattering.md.
        ///
        /// Reaches every consumer at once — the dome, the IBL, `cloudLightingFromAtmosphere`,
        /// the cirrus, and Illuminatorama's in-view sky — because the LUTs live in the same
        /// uniforms buffer they all bind. Cost (M1 Max): the LUTs are built ONCE on the GPU
        /// (≈2–3 ms, in the first command buffer after the flag turns on; rebuilt only if
        /// `atmosphereGroundAlbedo` changes); the per-pixel atmosphere march costs ≈1.8× the
        /// single-scatter one (2048 × 1024: +3.4 ms by day, +5.3 ms in twilight with the moon) —
        /// nothing for a throttled dome, measurable for a full-resolution in-view sky.
        ///
        /// Look change when a host opts in (sun 50°): the day sky is ~+0.5 stops brighter at
        /// the zenith (+0.36 of it multiple scattering, which is bluer — saturation rises
        /// slightly), the midday horizon +2.5 stops and blue-white instead of yellow (the old
        /// 16-sample march under-integrates the horizon by 1.4 stops). Re-tune
        /// `atmosphereIntensity` (≈ ×0.7) to keep a tuned day exposure.
        public var atmosphereMultipleScattering: Bool = false
        /// Lambertian albedo of the planet's surface under the multiply-scattered sky (read only
        /// with `atmosphereMultipleScattering`): the ground's reflection of sun and sky feeds the
        /// multiple scattering. 0.1 ≈ Earth's mean clear-sky surface albedo. Changing it rebuilds
        /// the LUTs (a GPU-only, ≈2–3 ms step), so don't animate it.
        public var atmosphereGroundAlbedo: Float = 0.1
        /// **Spectral bake** (opt-in, with `atmosphereMultipleScattering`). Off (the default) =
        /// the atmosphere is marched at ONE wavelength per channel (680 / 550 / 440 nm) written
        /// straight to linear sRGB — exact for a smooth spectrum, wrong at twilight: ozone's
        /// Chappuis band peaks near 600 nm, inside the sRGB red primary, which the 680 nm sample
        /// barely sees, so over the long grazing sun path green is over-absorbed relative to red
        /// and the civil-twilight sky prints mauve (measured: sun −4°, 30° up, 90° from the sun —
        /// 1 : 0.55 : 0.93 against a spectral reference's 0.47 : 0.60 : 1). On = the same march,
        /// LUTs and multiple scattering at 12 wavelengths (380–720 nm), each converted through
        /// ∫ CIE 1931 CMF × solar spectrum to linear sRGB, white-balanced so the sun above the
        /// atmosphere is white (the 3-wavelength convention — `atmosphereIntensity` keeps its
        /// meaning). The day sky moves a few % (sun 48°, 10° up: R/B 0.38 → 0.43); twilight turns
        /// blue. With `atmosphereAerosol` the aerosol is evaluated at the same 12 wavelengths (its
        /// Ångström law), its Mie shape table built per wavelength triple. Cost: 4× the LUT build
        /// (once) and 4× the per-pixel MS march (dome bake / IBL / in-view sky). Bake-time only —
        /// no per-frame work for a throttled dome. Memory: `skyUniformsBuffer` always holds the
        /// three extra bands' tables (≈4.4 MB; the region is ≈7.2 MB in all).
        public var atmosphereSpectral: Bool = false

        // ── Aerosols (opt-in, `.nishita` only) ─────────────────────────────────────────
        /// **The air's aerosol — the haze that makes a low sun golden** (`NishitaAerosol`:
        /// optical depth at 550 nm, Ångström exponent, scale height, single-scattering albedo,
        /// Cornette–Shanks g). `.builtin` (the default) is the sky's historical aerosol exactly —
        /// τ550 0.0277, grey, H 1.2 km, ω₀ 0.909, g 0.76 — and every kernel stays bit-identical.
        ///
        /// Anything else switches every consumer of the sky to that aerosol at once, from these
        /// numbers alone: the single-scatter march, the multiple-scattering transmittance and
        /// scattering LUTs (rebuilt once when it changes — never per frame; don't animate it),
        /// the per-pixel march, the moonlit sky, `cloudLightingFromAtmosphere` (the sun reaching
        /// the deck and its sky fill), the cirrus lit by those, the IBL and radiance probes (the
        /// dome) and Illuminatorama's in-view sky. The sun DISC and a host's directional light
        /// are the host's colours: give them `sunTransmittance()` (this sky's own direct-beam
        /// transmittance) so they redden with it.
        ///
        /// For a golden low sun and a twilight arch use `.hazySuburban` (τ550 0.25, Preetham
        /// turbidity ≈ 3.5) with `atmosphereMultipleScattering`. More aerosol makes the day sky
        /// whiter and brighter near the horizon and adds diffuse light: re-measure the exposure
        /// (the noon up-hemisphere E/π rises 2.4× for `.hazySuburban` — see
        /// docs/illuminatorama/nishita-multiple-scattering.md, "Aerosols").
        ///
        /// With multiple scattering the aerosol medium also carries the field's Mie SHAPE (the
        /// forward-scattered light of the bright sunward sky — the aureole, the twilight arch)
        /// through the last bounce and the higher orders: within 0.15 stop of a path-traced
        /// reference at τ550 0.2–0.4, sun +79° … −6°. Cost (M1 Max): a ≈6 ms GPU rebuild once per
        /// change; the per-pixel march ≈1.4× the built-in air's (a 4-D table lookup per sample
        /// where the aerosol is); the tables add 2.3 MB to `skyUniformsBuffer`.
        public var atmosphereAerosol: NishitaAerosol = .builtin

        // ── Night directional moonlight (cloud form) ───────────────────
        /// Strength of the moon as the cloud deck's DIRECTIONAL light. 0 =
        /// clouds lit only by flat sky-ambient (no lit/shadow face → reads as
        /// a flat blob); ~0.5–1.5 gives a real lit near-face / shadowed
        /// far-face so a night deck reads as cumulus. Uses `moonDir`; cheap
        /// when `sunColor` is zero (the sun light-march is skipped). Tinted
        /// cool inside the kernel.
        public var moonLightGain: Float = 0.0

        // ── Density-contrast curve ─────────────────────────────────────
        /// γ applied to post-threshold cloud density (`d → pow(d, γ)`). 1 =
        /// legacy linear ramp — a wide mid-gray density that integrates to a
        /// fog/gradient wash. >1 (try 2–4) crushes the fringe toward sky while
        /// leaving cores near 1, the "dense turret OR empty gap" distribution
        /// that gives cumulus its broken silhouette and a surface for light to
        /// terminate on.
        public var densityContrast: Float = 1.0

        // ── Cloud model ────────────────────────────────────────────────
        /// Which density field the deck marches.
        ///
        /// `.legacy` (the default — every existing scene is byte-identical) reads the noise
        /// volume's R/G channels, which are evaluated at one sample per lattice cell: white
        /// noise that the trilinear filter turns into axis-aligned boxes, so a thresholded
        /// cloud has rectangular edges (Daydream DH-0578). Visualizer scenes are tuned against
        /// it, so it stays.
        ///
        /// `.cumulus` is a REAL-SCALE cumulus deck over the volume's band-limited B/A
        /// channels (Perlin-Worley body + Worley-fbm detail): a weather field that places
        /// separate clouds, a cumulus height profile whose crowns follow the weather, edge
        /// erosion, darker undersides and aerial perspective. Its parameters are in metres:
        /// `cloudBaseY`/`cloudTopY` a real deck (≈ 1200 / 2100), `horizontalScale` =
        /// 1 / body period (≈ 1/9000 — one 128³ tile spans 9 km), `density` = extinction per
        /// metre at full density (≈ 0.03), `erosion` = edge erosion (0…1), `weatherScale` =
        /// the weather period relative to the body (0 → 0.37), `anvil` = how much the weather
        /// lifts the crowns into towers. The march length and light march scale with the slab.
        public enum CloudModel: Int, Sendable { case legacy = 0, cumulus = 1 }
        public var cloudModel: CloudModel = .legacy

        // ── Debug ──────────────────────────────────────────────────────
        /// Paint a tiled NEON background behind the clouds instead of the sky,
        /// so the deck's silhouette + density read directly (sky gaps glow
        /// neon, cloud bodies occlude it). For dialing in cloud shape in
        /// isolation — never ship enabled.
        public var debugNeonBackground: Bool = false

        // ── Weather map (where clusters form) ──────────────────────────
        /// Frequency multiplier on the large-scale weather field that decides
        /// WHERE cloud clusters form vs clear sky. The legacy value (used when
        /// this is left at its 0.125 default) suits far-away decks; a close,
        /// small-scale deck (clouds a few tens of metres away) needs a much
        /// higher value (try 3–10) or the weather field is constant across the
        /// scene → one continuous bed instead of scattered clouds.
        public var weatherScale: Float = 0.125
        /// Extra contrast on the weather field (0..1) so cloud clusters have
        /// crisp edges with clear sky between, rather than a soft everywhere
        /// haze. 0 = legacy linear.
        public var weatherSharpness: Float = 0.0

        // ── Curl-noise domain warp ──────────────────────────────────────
        /// Amplitude (WORLD units) of a divergence-free curl-noise warp applied
        /// to the cloud-field sample position before the body/erosion lookup.
        /// Shears straight FBM mounds into the wispy, torn-edged silhouette real
        /// cumulus has (issue #18's "curl distortion"). 0 = off (field is
        /// byte-identical to the pre-curl path — the default for every existing
        /// scene). Try a few world units; too high smears the deck into streaks.
        public var curlStrength: Float = 0.0
        /// Frequency of the curl flow field (cycles per world unit). 0 derives
        /// a scale from `horizontalScale` (half the body frequency — a swirl
        /// larger than the cumulus detail it distorts). Higher = tighter curls.
        public var curlScale: Float = 0.0

        // ── Two-scale body (large mound shape + fine detail) ────────────
        /// Weight (0..1) of a second, lower-frequency body noise sample blended
        /// over the detail sample. The baked volume only resolves ~1/hScl m per
        /// texel, so a single detail-frequency sample reads as high-frequency
        /// SPECKLE from above; mixing in a low-frequency sample restores the
        /// large coherent cauliflower MOUND shape (issue #18 "low-freq shape").
        /// 0 = single-scale body (byte-identical to the legacy path). ~0.5–0.6
        /// reads as big turrets carrying fine erosion.
        public var moundMix: Float = 0.0
        /// Frequency ratio of the low-frequency mound sample relative to the
        /// detail sample (`< 1` = larger features). 0 → 0.35.
        public var moundRatio: Float = 0.0

        // ── Multiple scattering ─────────────────────────────────────────
        /// Strength of the multi-octave multiple-scattering approximation on the
        /// directional + burst lighting. 0 = single-scatter only (byte-identical
        /// to the legacy path — the default for every scene). >0 (try ~1) makes
        /// thick banks self-glow from a bright internal/behind source (moonlit
        /// crowns bleeding into the bank, a burst lighting a bank's interior)
        /// instead of reading as flat-lit shells.
        public var multiScatter: Float = 0.0

        // ── Camera-distance fade ───────────────────────────────────────
        /// Clouds within this many metres of the camera fade out (clears the
        /// foreground clutter an infinite slab puts right overhead). 0 = off.
        public var fadeNear: Float = 0.0
        /// Clouds beyond this many metres fade out (kills the horizon pile-up
        /// a flat infinite slab makes at grazing camera angles, leaving only
        /// the mid-distance distinct clouds). 0 = off.
        public var fadeFar: Float = 0.0

        // ── Cloud field (world-anchored finite region) ─────────────────
        /// World XZ centre of a finite cloud region. With `fieldOuter > 0` the
        /// otherwise-infinite slab is bounded to a disc around this point, so
        /// the scattered deck reads the SAME from every camera (unlike the
        /// camera-distance fade, which thins the deck from far cameras).
        public var fieldCenter: SIMD2<Float> = .zero
        /// Inner radius (full density) of the cloud region.
        public var fieldInner: Float = 0.0
        /// Outer radius (density faded to 0) of the cloud region. 0 = off
        /// (infinite slab).
        public var fieldOuter: Float = 0.0
        /// Gain on the Nishita scattering integral. Tuned so a clear midday
        /// sky lands in roughly the same display range as the procedural
        /// gradient before the kernel's tonemap. Ignored for
        /// `.proceduralGradient`. Raise for a punchier sky, lower if the
        /// zenith clips.
        public var atmosphereIntensity: Float = 20.0
        /// Chroma of the physical sky about its own luma: 1 = the nishita march as computed,
        /// 0 = grey, 2 = twice the colour. Luma-preserving, so it never re-exposes the scene;
        /// applied only to the atmosphere (`.nishita`), never to clouds, sun disc or ground.
        public var skySaturation: Float = 1.0
        /// A hue pull toward blue: the sky's blue channel scaled by this with the luma restored.
        /// 1 = untouched. What a deep-blue photographic sky needs that saturation cannot give.
        public var skyBlueLift: Float = 1.0
        /// **Light the cloud deck in the atmosphere's own units** (`.nishita` only). The cloud
        /// march's sun term is `sunColor · sunIntensity · phase` and its fill is `skyZenith ·
        /// ambient` — hand-set numbers in units unrelated to the physical sky's `intensity ·
        /// ∫β·phase·T`. Under a nishita sky that left every cloud several times DARKER than the
        /// blue behind it: slate blobs instead of white volumes (Superbloom Hills, 2026-09-22).
        /// On, the renderer derives both from the atmosphere (`NishitaAtmosphere.cloudLighting`):
        /// the solar irradiance reaching `cloudBaseY` through the air, and the mean sky + ground
        /// radiance around the deck (graded like the dome). `sunColor` / `sunIntensity` /
        /// `skyZenith` are then ignored for clouds and the sun disc; `ambient` still scales the
        /// fill (1 = physical). Off (the default) = byte-identical for every existing host.
        public var cloudLightingFromAtmosphere: Bool = false
        /// The ground's mean ALBEDO under the deck, for the sun + sky bounce that fills a cloud's
        /// underside (read only with `cloudLightingFromAtmosphere`). Not `groundColor`, which is
        /// the dome's below-horizon RADIANCE.
        public var cloudGroundAlbedo: SIMD3<Float> = SIMD3<Float>(0.15, 0.16, 0.10)
        /// **Light the dome's GROUND from the sky as well** (needs `cloudLightingFromAtmosphere`
        /// under `.nishita`). `groundColor` is one constant RADIANCE for every below-horizon ray —
        /// right for the time of day it was tuned at and wrong for every other: a daylight value
        /// left under a night sky mirrors a daylight-bright desert in every metal surface whose
        /// reflection leaves the screen (Vintage Diner Ultra's stainless read as white fibreglass
        /// at dusk, 2026-09-24), and fills every down-facing surface through the IBL. On, the
        /// ground is `cloudGroundAlbedo` × the sky's own mean radiance — the sky-lit Lambertian
        /// ground, from the same `volSkyCloudLight` march that lights the deck — so it dims through
        /// twilight with the sky above it, and `groundColor` is ADDED on top as the share the sky
        /// march does not carry: the host's DIRECT light on its ground (albedo / π × the key's
        /// irradiance — the sun by day, the moon by night — in the host's lighting units), plus
        /// anything else it lights the ground with. Off (the default) = byte-identical.
        public var groundFromAtmosphere: Bool = false
        // ── Cirrus veil (opt-in) ─────────────────────────────────────────
        /// A thin, high ice veil ABOVE the cumulus deck — the fibrous, wind-streaked "mares'
        /// tails" a slab of rounded volumes cannot make. Single-scatter, one plane intersection
        /// per sky pixel (no march), lit by the same sun/fill as the deck. 0 = off: byte-identical.
        public var cirrusCoverage: Float = 0
        /// Zenith optical depth of a fully covered fibre (the veil is thicker toward the horizon).
        public var cirrusOpacity: Float = 0.35
        /// Altitude of the veil, m.
        public var cirrusAltitude: Float = 8500
        /// Feature frequency in noise texels per metre (0.004 ≈ 2 km patches).
        public var cirrusScale: Float = 0.004
        /// Streak direction in the ground plane (x, z).
        public var cirrusDirection: SIMD2<Float> = SIMD2<Float>(1, 0.35)
        /// How much longer than wide a fibre is.
        public var cirrusStretch: Float = 6
        /// Drift speed relative to the deck's wind (the jet is faster aloft).
        public var cirrusDrift: Float = 2
        /// THREADS mode: denser, strongly curled filaments that flow — they stream along the jet
        /// while the curl field drifts and morphs, as if blown. Off = the plain veil.
        public var cirrusThreads: Bool = false
        /// How much of the cirrus is THREADS while `cirrusThreads` is on, 0…1: between, the kernels
        /// render the veil AND the threads and blend them, so a host can fade one into the other.
        /// 1 (the default) = threads alone, byte-identical to before.
        public var cirrusThreadsWeight: Float = 1
        /// Coverage multiplier the THREADS layer applies to `cirrusCoverage` (clamped to 1) — so a
        /// host that wants denser threads than veil does not have to step the coverage uniform
        /// mid-fade. 1 (the default) = the same coverage, as before.
        public var cirrusThreadsCoverageGain: Float = 1
        /// Threads: flow speed (1 ≈ a gentle stream).
        public var cirrusFlow: Float = 1
        /// Threads: spatial frequency multiplier (higher = finer, more numerous threads).
        public var cirrusFrequency: Float = 1
        /// Tint multiplied into the veil's radiance (white = the physical colour).
        public var cirrusTint: SIMD3<Float> = SIMD3<Float>(1, 1, 1)
        /// How much the veil's fine striations are SOFTENED, 0…1 (0 = the stock hard fibres). At 1
        /// the hairline texture is gone and the veil is broad feathered sheets — what thin cirrus
        /// looks like from the ground at a normal lens, where single fibres do not resolve.
        public var cirrusSoftness: Float = 0
        /// SCULPTED CUMULUS (Daydream DH-1893): with `cloudModel == .cumulus`, build the deck from
        /// authored puff hierarchies baked into camera-centred distance + light volumes (Cloud Lab's
        /// architecture) instead of thresholding noise at every sample. Off = the procedural deck.
        public var cumulusSculpted = false
        /// The world cell one cumulus may occupy (m); 0 = 0.36 / horizontalScale (~1.3 km for Scattered).
        public var sculptCellMeters: Float = 0
        /// Density envelope: band outside the surface (m), depth to full density inside (m); erosion
        /// strength (0…1, × Erosion); macro-billow amplitude baked into the field (m).
        public var sculptShape = SIMD4<Float>(40, 180, 0.85, 90)
        /// The sculpted deck's extinction as a multiple of `density` (which is tuned for the
        /// procedural deck's soft threshold ramp).
        public var sculptExtinction: Float = 2.5
        /// Cloud size scale, lit-neighbour (indirect) gain, open-sky exponent, open-air-below exponent.
        public var sculptTune = SIMD4<Float>(1, 0.2, 2.2, 1.8)

        // ── Lava-lamp sky (opt-in) ───────────────────────────────────────
        /// Replace the atmosphere with a lava lamp: metaball wax rising over a glowing gradient,
        /// emissive HDR (it lights the scene through the IBL like any sky). Off = byte-identical.
        public var lavaLamp: Bool = false
        /// How much of the sky the lamp is, 0…1, while `lavaLamp` is on: below 1 the kernels
        /// render the full atmosphere + deck + night sky AND the lamp and cross-fade the final
        /// colour, so a host can fade the lamp in and out. 1 (the default) is the lamp alone —
        /// byte-identical to before; the host keeps the deck/cirrus/night params live until 1.
        public var lavaFade: Float = 1
        /// Blob size multiplier (1 = a handful of big blobs across the dome).
        public var lavaScale: Float = 1
        /// Radiance of the lamp (HDR scale).
        public var lavaGlow: Float = 6
        public var lavaBackground: SIMD3<Float> = SIMD3<Float>(0.35, 0.04, 0.10)
        /// Speed multiplier on the wax's rise and wander (1 = a slow, lava-lamp pace).
        public var lavaSpeed: Float = 1
        public var lavaBlobA: SIMD3<Float> = SIMD3<Float>(1.0, 0.35, 0.05)
        public var lavaBlobB: SIMD3<Float> = SIMD3<Float>(1.0, 0.12, 0.25)

        /// The flag as the kernels honour it: atmosphere-lit clouds need the nishita sky.
        var physicalCloudLighting: Bool { cloudLightingFromAtmosphere && atmosphere == .nishita }
        /// The flag as the kernels honour it: multiple scattering is a property of the nishita sky.
        var physicalMultipleScattering: Bool { atmosphereMultipleScattering && atmosphere == .nishita }
        /// The aerosol as the kernels honour it: a property of the nishita sky; `.builtin` keeps
        /// the unchanged kernels.
        var physicalAerosol: Bool { atmosphere == .nishita && atmosphereAerosol != .builtin }

        // ── Flat studio background (opt-in) ─────────────────────────────
        /// Replace the ENTIRE dome — atmosphere, sun disk, clouds, stars/moon — with a flat,
        /// direction-independent colour: a true seamless backdrop, unlike suppressing only the
        /// ground/horizon fill. Because the dome feeds BOTH the visible background and the
        /// diffuse/specular IBL (`VolumetricCloudRenderer.render(params:)` bakes both from the
        /// same kernel), this also flattens ambient lighting to a neutral fill — the studio-photo
        /// look a material/colour study wants, with the sun's direct light untouched. A host that
        /// hides its walls/ground for a "swatch" preview still let the REAL sky show through at a
        /// low orbit pitch (Danny, 2026-09-10, on the Tile Pattern Designer); this is the fix.
        public var flatBackground: Bool = false
        /// The flat colour (linear HDR), used only when `flatBackground` is true.
        public var flatBackgroundColor: SIMD3<Float> = SIMD3<Float>(repeating: 0.5)

        public init() {}
    }

    /// Build a renderer.
    ///
    /// `resolution` is the visible dome equirect (2048×1024 default). Pass
    /// `SIMD2<Int>(4096, 2048)` explicitly for **night scenes** where
    /// sub-pixel point features (stars, distant lights) would otherwise
    /// smear into blobs — see the equirect-stars memory note. UFO and
    /// NapaValley do this.
    ///
    /// `iblResolution` is the small equirect bound to
    /// `scene.lightingEnvironment.contents`. 256×128 is plenty — SceneKit
    /// convolves this internally for diffuse / specular IBL, and visually
    /// indistinguishable past about 128×64. Bumping to 512×256 is the
    /// next sensible step if PBR specular highlights start to look chunky.
    ///
    /// `minRenderInterval` throttles ONLY the dome dispatch. The IBL pass
    /// runs every `render(params:)` call regardless, so lighting tracks
    /// the sun smoothly even at a low dome cadence.
    ///
    /// Default 0.25 s = 4 Hz dome refresh — adequate for cumulus drift at
    /// typical wind speeds, and the baked noise volume (`NoiseVolume`)
    /// makes the kernel cheap enough that 4 Hz no longer pins the GPU.
    /// Pass a larger value (e.g. 1.0) for 4K scenes where the dome
    /// dispatch is ~4× more expensive — UFO and NapaValley do this.
    public init(engine: SimEngine = .shared,
                resolution: SIMD2<Int> = SIMD2<Int>(2048, 1024),
                iblResolution: SIMD2<Int> = SIMD2<Int>(256, 128),
                minRenderInterval: CFTimeInterval = 0.25) {
        precondition(resolution.x > 0 && resolution.y > 0, "Bad sky resolution")
        precondition(iblResolution.x > 0 && iblResolution.y > 0, "Bad IBL resolution")
        self.device = engine.device
        self.resolution = resolution
        self.iblResolution = iblResolution
        self.minRenderInterval = minRenderInterval
        self.commandQueue = engine.commandQueue
        self.outputTexture = Self.makeTexture(device: engine.device,
                                              width: resolution.x,
                                              height: resolution.y,
                                              label: "VolumetricCloudRenderer.dome")
        self.iblTexture = Self.makeTexture(
            device: engine.device,
            width: iblResolution.x,
            height: iblResolution.y,
            label: "VolumetricCloudRenderer.ibl"
        )
        self.noiseVolume = NoiseVolume(engine: engine)
        self.pipelineCache = engine.pipelineCache
        self.pipeline = engine.pipelineCache.pipelineState(
            name: "volSkyRender",
            device: engine.device
        )
        self.cloudLightPipeline = engine.pipelineCache.pipelineState(
            name: "volSkyCloudLight",
            device: engine.device
        )
        // The uniforms AND, after them, the atmosphere LUT region (multiple scattering): one
        // buffer, so every kernel that binds the uniforms — including Illuminatorama's in-view
        // pass, which only ever gets `skyUniformsBuffer` — can reach the LUTs.
        guard let buf = engine.device.makeBuffer(length: Self.skyUniformsBufferLength,
                                                 options: .storageModeShared) else {
            preconditionFailure("VolumetricCloudRenderer: failed to allocate uniforms buffer")
        }
        // The GPU-owned tail starts unlit and the LUT header "not built" — not garbage.
        memset(buf.contents(), 0, buf.length)
        buf.label = "VolumetricCloudRenderer.uniforms"
        self.uniformsBuffer = buf
        // Zeroed single-entry fallback so buffer(1) is always bound even for
        // scenes that never set `burstLights` (count 0 → kernel skips the loop,
        // but Metal still requires a valid binding).
        guard let fallback = engine.device.makeBuffer(
            length: MemoryLayout<BurstLight>.stride,
            options: .storageModeShared
        ) else {
            preconditionFailure("VolumetricCloudRenderer: failed to allocate fallback light buffer")
        }
        fallback.label = "VolumetricCloudRenderer.noLights"
        memset(fallback.contents(), 0, MemoryLayout<BurstLight>.stride)
        self.fallbackLightBuffer = fallback
        if pipeline == nil {
            Self.log.error("volSkyRender pipeline missing — check Shaders/VolumetricSky.metal compiles")
        }
    }

    /// The night-sky fade the kernel applies to stars/moon, derived from the sun
    /// direction (`Params.sunDir` — the direction sunlight TRAVELS, so `.y > 0`
    /// means the sun is below the horizon). Ramps 0 at the horizon → 1 at ~15°
    /// below. Exposed so a host driving the ANALYTIC screen-resolution night sky
    /// (IlluminatoramaRenderer's `nightSky*` properties) fades its stars/moon on
    /// the exact same ramp the dome uses — single source, no drift.
    public nonisolated static func nightBlend(sunDir: SIMD3<Float>) -> Float {
        let sun = sunDir == .zero ? SIMD3<Float>(0, -1, 0) : simd_normalize(sunDir)
        return min(max(sun.y * 4.0, 0.0), 1.0)
    }

    /// Encode one render. Two dispatches:
    ///   1. IBL into `lightingEnvironmentTexture` — small, always runs.
    ///   2. Dome into `outputTexture` — throttled by `minRenderInterval`
    ///      and gated by a 2-slot semaphore. The throttle prevents
    ///      saturating the GPU; the semaphore prevents main-thread
    ///      blocking on `makeCommandBuffer()` if back-pressure ever
    ///      builds anyway.
    ///
    /// Both dispatches use the same uniforms — they're packed once.
    /// Upload the host-owned uniforms and, for atmosphere-lit clouds, queue the GPU pass that
    /// derives the deck's sun + fill from the nishita march into the uniforms' GPU-owned tail —
    /// ahead of every cloud dispatch on this queue (the IBL + dome, and the Illuminatorama
    /// in-view pass, which shares the queue). Only the host PREFIX is copied, so the prepass's
    /// results are never clobbered by the next frame's upload.
    private func upload(_ uniforms: SkyUniforms, params: Params) {
        configureSculpt(params)
        sculpt.frame = uniforms
        var u = uniforms
        withUnsafeBytes(of: &u) { raw in
            uniformsBuffer.contents().copyMemory(from: raw.baseAddress!, byteCount: SkyUniforms.hostPrefixLength)
        }
        guard params.physicalCloudLighting else { lastCloudLightInputs = nil; return }
        // The prepass is a pure function of these; its results persist in the GPU-owned tail,
        // so a sky whose sun, atmosphere and deck base hold still needs no re-dispatch.
        let inputs: [Float] = [u.sunDir.x, u.sunDir.y, u.sunDir.z, u.atmosphereParams.y,
                               u.skyGrade.x, u.skyGrade.y, u.cloudSlab.x,
                               u.skyHorizon.x, u.skyHorizon.y, u.skyHorizon.z,
                               u.msParams.x, u.msParams.y, u.msParams.z,
                               u.aerosolA.x, u.aerosolA.y, u.aerosolA.z, u.aerosolA.w,
                               u.aerosolB.x, u.aerosolB.y, u.aerosolB.z, u.aerosolB.w]
        let ms = u.msParams.x > 0.5
        // The built-in aerosol keeps the unchanged kernels; any other takes the `…Aerosol` twin.
        let aerosol = u.aerosolB.w > 0
        let lightPipeline = aerosol
            ? pipelineCache.pipelineState(name: ms ? "volSkyCloudLightMSAerosol" : "volSkyCloudLightAerosol", device: device)
            : (ms ? pipelineCache.pipelineState(name: "volSkyCloudLightMS", device: device) : cloudLightPipeline)
        guard inputs != lastCloudLightInputs,
              let lightPipeline,
              let cmd = commandQueue.makeCommandBuffer() else { return }
        // A pending atmosphere-LUT build goes FIRST: the prepass reads the LUTs when on.
        encodePendingAtmosphereLUT(into: cmd)
        guard let enc = cmd.makeComputeCommandEncoder() else { cmd.commit(); return }
        lastCloudLightInputs = inputs
        cmd.label = "volSkyCloudLight"
        enc.setComputePipelineState(lightPipeline)
        enc.setBuffer(uniformsBuffer, offset: 0, index: 0)
        if ms { enc.setBuffer(uniformsBuffer, offset: Self.atmosphereLUTOffset, index: 1) }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
    }

    public func render(params: Params) {
        guard let pipeline = domePipeline(for: params) else { return }

        // Pack uniforms once; both dispatches read the same buffer. Burst-light
        // count + gain ride in marchBudgets.zw (they're renderer properties, not
        // Params, because the light BUFFER can't be Sendable).
        var uniforms = SkyUniforms(params: params, time: params.time)
        let liveLightCount = burstLights == nil ? 0 : max(0, burstLightCount)
        uniforms.marchBudgets.z = Float(liveLightCount)
        uniforms.marchBudgets.w = burstLightGain
        scheduleAtmosphereLUT(uniforms)
        upload(uniforms, params: params)
        // Nothing else below may run this call (a busy IBL slot, the dome throttle), yet the
        // in-view pass on this queue reads the flag this upload set — so a build no dispatch
        // took is flushed on its own at the end (once; it is not a per-frame cost).
        defer { flushPendingAtmosphereLUT() }

        // ── IBL pass: every call, for a host that reads it ─────────────────────────────
        // It reads the sculpted deck's LAST bake (DH-1893): the bake (~60 ms of GPU) rides with the
        // throttled, keyed dome bake, not with this every-call pass — re-baking here cost every
        // frame ~60-70 ms of GPU (perf-profile hero: settled 15 → 85 ms).
        if lightingEnvironmentWanted, iblSem.wait(timeout: .now()) == .success {
            if !dispatchKernel(target: iblTexture,
                               resolution: iblResolution,
                               label: "volSkyRender.ibl",
                               pipeline: pipeline,
                               sem: iblSem,
                               bakesSculpt: false) {
                iblSem.signal()
            }
        }

        // ── Dome pass: expensive, throttled ────────────────────────
        //
        // The throttle is a WALL CLOCK, and a wall clock cannot see a changed sky. A host that
        // alters the dome's own inputs — `groundColor`, the sun, the sky ladder — gets the
        // PREVIOUS dome for up to `minRenderInterval`, and in a headless capture (a whole A/B
        // inside 200 ms) that means it may never bake the params under test at all: the arms
        // silently share one dome, and which one they share depends on what ran before in the
        // process. Daydream's yard A/B (lawn frame vs ground-hidden frame) hit exactly this and
        // failed as "the void is as green as the lawn" — the same family as the post-FX easing
        // trap. `markDomeDirty()` is the escape hatch: opt-in, so hosts that never call it are
        // byte-identical, and it costs one extra bake per call.
        // An in-progress tiled bake (DH-1708) takes one strip per call. A forced bake abandons it.
        if domeBakeActive {
            if domeDirty { domeBakeActive = false }
            else { continueTiledDomeBake(params: params); return }
        }
        let now = CACurrentMediaTime()
        // `skipUnchangedDome`: a throttle tick whose sky is bit-identical to the last bake's is
        // not a bake — the dome would come out the same (see `domeKey`).
        let key = skipUnchangedDome ? domeKey(uniforms) : nil
        var askedOutright = domeDirty                 // `markDomeDirty()`: the host says the sky's inputs moved
        if domeDirtyIfChanged {
            domeDirtyIfChanged = false
            if key == nil || key != lastBakedDomeKey { domeDirty = true }
        }
        if !domeDirty && now - lastDomeRenderTime < minRenderInterval { return }
        if !domeDirty, let key, key == lastBakedDomeKey { return }
        guard domeSem.wait(timeout: .now()) == .success else { return }
        let forced = domeDirty
        domeDirty = false
        lastDomeRenderTime = now
        lastBakedDomeKey = key
        // Is this bake a different SKY, or the same sky seen from where the camera now stands?
        let content = domeContentKey(uniforms)
        if content != lastDomeContentKey { askedOutright = true; lastDomeContentKey = content }
        if askedOutright { domeContentOwed = true }
        // A THROTTLED bake may be spread over several calls (`domeBakeStrips`); a forced one never is.
        if domeBakeStrips > 1, !forced, let tile = tilePipeline(for: params) {
            // The same sky from a new camera cell is in no hurry (`domeParallaxStripScale`).
            let strips = domeBakeStrips * (askedOutright ? 1 : max(1, domeParallaxStripScale))
            domeStripRows = max(1, (resolution.y + strips - 1) / strips)
            domeNextRow = 0
            domeBakeActive = true
            bakeDomeStrip(tile, params: params)   // releases `domeSem` via its completion handler
            return
        }
        domeWholeBakes.append(forced ? "asked for" : domeBakeStrips <= 1 ? "no strips" : "strip kernel not ready")
        domeGeneration &+= 1
        noteDomeWhole()
        if !dispatchKernel(target: outputTexture,
                           resolution: resolution,
                           label: "volSkyRender.dome",
                           pipeline: pipeline,
                           sem: domeSem) {
            domeSem.signal()
        }
    }

    /// Why each bake that was NOT spread out was not (diagnostic: each is one long stall).
    public private(set) var domeWholeBakes: [String] = []
    /// Counts every dispatch that writes the dome (`outputTexture`), whatever it wrote.
    public private(set) var domeGeneration = 0

    /// Counts the dome's changes of SKY (Daydream DH-1977): it moves when a bake whose inputs differ from
    /// the last bake's in anything but the camera's position has been written WHOLE (the last strip of a
    /// spread-out bake), and on a bake the host asked for outright (`markDomeDirty()`, `renderNow`). A
    /// host that keeps something derived from the sky's light — Daydream's live bounce solve, DH-1842 —
    /// compares this one. `domeGeneration` is not that number: the dome is also re-drawn, strip by strip,
    /// every time the camera moves `domeCameraQuantum` (the clouds' parallax), and a room is lit the same
    /// from wherever it is looked at — following it re-solved the bounce all through an orbit.
    public private(set) var domeContentGeneration = 0
    /// A spread-out bake that only follows the CAMERA into a new cell (the same sky; the clouds' parallax,
    /// 1.4° for a 25 m cell under a 1 km deck) is spread over this many times `domeBakeStrips`. 1 = as any
    /// other bake. Daydream DH-1977: at 4096×2048 a strip of 32 is ~25 ms of GPU beside the frame, and an
    /// orbit of a lot crosses a cell every second or two — every picture carried one (orbit GPU p95 65 ms
    /// against 28 ms at a quarter the strip). A change of SKY keeps `domeBakeStrips`: it has to be seen.
    public var domeParallaxStripScale = 1
    private var lastDomeContentKey: [UInt8]?
    private var domeContentOwed = false
    /// The dome now holds one whole bake.
    private func noteDomeWhole() {
        if domeContentOwed { domeContentOwed = false; domeContentGeneration &+= 1 }
    }
    /// `domeKey` with the camera's position left out.
    private func domeContentKey(_ uniforms: SkyUniforms) -> [UInt8] {
        var u = uniforms
        u.cameraPos = .zero
        var key = withUnsafeBytes(of: &u) { Array($0.prefix(SkyUniforms.hostPrefixLength)) }
        var h = sculpt.enabled ? sculpt.host : CloudSculptParamsHost()
        withUnsafeBytes(of: &h) { key.append(contentsOf: $0) }
        return key
    }

    /// Encode and commit one volSkyRender dispatch into `target`. Returns
    /// `true` if the buffer was committed (caller does NOT signal `sem` —
    /// the completion handler will), or `false` if we bailed before
    /// commit (caller MUST signal `sem` to release the slot it acquired).
    private func dispatchKernel(target: MTLTexture,
                                 resolution: SIMD2<Int>,
                                 label: String,
                                 pipeline: MTLComputePipelineState,
                                 sem: DispatchSemaphore,
                                 rows: Range<Int>? = nil,
                                 bakesSculpt: Bool = true) -> Bool {
        guard let cmd = commandQueue.makeCommandBuffer() else { return false }
        cmd.label = label
        encodePendingAtmosphereLUT(into: cmd)
        // A tiled bake sweeps the sun optical-depth cache with its FIRST strip only.
        let od = sunODCache(for: pipeline, into: cmd, sweep: rows == nil || rows!.lowerBound == 0,
                            bakesSculpt: bakesSculpt)
        guard let enc = cmd.makeComputeCommandEncoder() else { cmd.commit(); return false }
        enc.label = label
        enc.setComputePipelineState(pipeline)
        enc.setTexture(target, index: 0)
        enc.setTexture(noiseVolume.texture, index: 1)
        if let od { enc.setTexture(od, index: 2) }
        if od != nil { bindSculptForDome(enc) }
        enc.setBuffer(uniformsBuffer, offset: 0, index: 0)
        // Burst lights — fallback zero buffer when the host set none, so the
        // binding is always valid (count 0 → kernel never reads it).
        enc.setBuffer(burstLights ?? fallbackLightBuffer, offset: 0, index: 1)
        if readsAtmosphereLUT(pipeline) { enc.setBuffer(uniformsBuffer, offset: Self.atmosphereLUTOffset, index: 2) }
        if let rows { var first = UInt32(rows.lowerBound); enc.setBytes(&first, length: 4, index: 3) }

        let tgw = min(pipeline.threadExecutionWidth, resolution.x)
        let tgh = max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, tgw))
        let tgSize = MTLSize(width: tgw, height: min(tgh, resolution.y), depth: 1)
        let grid = MTLSize(width: resolution.x, height: rows?.count ?? resolution.y, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        enc.endEncoding()
        // The probes measure the finished dome: a tiled bake runs them with its LAST strip only.
        if target === outputTexture, rows == nil || rows!.upperBound >= resolution.y { encodeRadianceProbes(into: cmd) }

        // Capture the semaphore (not self) so the completion handler can
        // run on any thread without crossing the @MainActor boundary.
        let capturedSem = sem
        cmd.addCompletedHandler { _ in capturedSem.signal() }
        cmd.commit()
        return true
    }

    // ── Sky dome ────────────────────────────────────────────────────

    /// Build an inside-facing SCNSphere whose material samples
    /// `outputTexture` as a true equirect panorama, and follow `cameraNode`'s
    /// world position each frame via an `SCNReplicatorConstraint`. The dome
    /// stays world-aligned in rotation, so panning the camera reveals a
    /// stationary sky (the bug that motivated this helper: binding the
    /// equirect to `scene.background.contents` flat-maps it across the
    /// camera viewport, so the entire 360° image follows the camera as a
    /// backdrop).
    ///
    /// Caller wires it in like this:
    ///
    ///     scene.lightingEnvironment.contents = cloud.lightingEnvironmentTexture
    ///     scene.rootNode.addChildNode(cloud.makeSkyDome(followingCamera: camera))
    ///     // do NOT set scene.background.contents = cloud.outputTexture
    ///
    /// `radius` defaults to 50 world units — comfortably inside any scene's
    /// zFar while still being well outside the typical scene's geometry.
    /// The material disables depth read/write and sets renderingOrder to
    /// `-1_000` so the dome paints first and everything else draws over it.
    public func makeSkyDome(followingCamera cameraNode: SCNNode,
                            radius: CGFloat = 50) -> SCNNode {
        let sphere = SCNSphere(radius: radius)
        // Higher tessellation than the default 24 so the equirect's polar
        // pinching doesn't show as triangulation when looking near zenith.
        sphere.segmentCount = 96
        sphere.isGeodesic = false
        sphere.firstMaterial = Self.makeDomeMaterial(texture: outputTexture)

        let node = SCNNode(geometry: sphere)
        node.name = "VolumetricCloudRenderer.skyDome"
        node.castsShadow = false
        node.renderingOrder = -1_000

        // Follow the camera's world position (so the dome is always centred
        // on the viewer and we never run into a far-clip) but leave
        // orientation alone — pan/yaw of the camera reveals a stationary sky.
        let follow = SCNReplicatorConstraint(target: cameraNode)
        follow.replicatesPosition = true
        follow.replicatesOrientation = false
        follow.replicatesScale = false
        node.constraints = [follow]
        return node
    }

    private static func makeDomeMaterial(texture: MTLTexture) -> SCNMaterial {
        let mat = SCNMaterial()
        mat.lightingModel = .constant      // the sky IS the light source; no shading
        mat.diffuse.contents = texture
        mat.diffuse.wrapS = .repeat        // u wraps around the equator
        mat.diffuse.wrapT = .clamp         // v clamps at the poles
        mat.diffuse.minificationFilter = .linear
        mat.diffuse.magnificationFilter = .linear
        mat.diffuse.mipFilter = .none
        // SCNSphere's default UV layout puts the u = 0 / u = 1 seam along
        // the -X equator. The kernel writes u = 0 along the +X direction
        // (see VolumetricSky.metal). Translate by +0.5 in U to bring the
        // texture's +X column under the sphere's +X facet so sun position
        // and wind direction line up with the slider conventions.
        mat.diffuse.contentsTransform = SCNMatrix4MakeTranslation(0.5, 0, 0)
        mat.cullMode = .front              // viewer is inside the sphere
        mat.writesToDepthBuffer = false
        mat.readsFromDepthBuffer = false
        return mat
    }

    /// Synchronous, throttle-bypassing dome render for HEADLESS CAPTURE paths
    /// only — re-renders `outputTexture` with the current params + burst
    /// lights and (optionally) blocks until the GPU finishes, so a staged
    /// review frame samples a sky that reflects the staged lights rather than
    /// a stale throttled one. Never call per-frame in a live tick: the
    /// blocking wait defeats the semaphore/throttle machinery that exists to
    /// keep the live path off the CPU.
    public func renderNow(params: Params, blocking: Bool) {
        guard let pipeline = domePipeline(for: params) else { return }
        var uniforms = SkyUniforms(params: params, time: params.time)
        let liveLightCount = burstLights == nil ? 0 : max(0, burstLightCount)
        uniforms.marchBudgets.z = Float(liveLightCount)
        uniforms.marchBudgets.w = burstLightGain
        scheduleAtmosphereLUT(uniforms)
        upload(uniforms, params: params)

        guard let cmd = commandQueue.makeCommandBuffer() else { return }
        encodePendingAtmosphereLUT(into: cmd)
        let od = sunODCache(for: pipeline, into: cmd, sweep: true)
        guard let enc = cmd.makeComputeCommandEncoder() else { cmd.commit(); return }
        cmd.label = "volSkyRender.captureNow"
        enc.label = "volSkyRender.captureNow"
        enc.setComputePipelineState(pipeline)
        enc.setTexture(outputTexture, index: 0)
        enc.setTexture(noiseVolume.texture, index: 1)
        if let od { enc.setTexture(od, index: 2) }
        if od != nil { bindSculptForDome(enc) }
        enc.setBuffer(uniformsBuffer, offset: 0, index: 0)
        enc.setBuffer(burstLights ?? fallbackLightBuffer, offset: 0, index: 1)
        if readsAtmosphereLUT(pipeline) { enc.setBuffer(uniformsBuffer, offset: Self.atmosphereLUTOffset, index: 2) }
        let tgw = min(pipeline.threadExecutionWidth, resolution.x)
        let tgh = max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, tgw))
        enc.dispatchThreads(
            MTLSize(width: resolution.x, height: resolution.y, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgw, height: min(tgh, resolution.y), depth: 1)
        )
        enc.endEncoding()
        encodeRadianceProbes(into: cmd)
        cmd.commit()
        if blocking {
            cmd.waitUntilCompleted()  // gpu-ok: one-shot off-tick capture path; not per-frame
        }
        lastDomeRenderTime = CACurrentMediaTime()
        lastBakedDomeKey = nil   // a capture bake: the next throttled tick compares afresh
        domeGeneration &+= 1
        domeContentOwed = true; noteDomeWhole()
    }

    // ── Reuse surface for an in-view (perspective) cloud pass ────────
    //
    // A host renderer (IlluminatoramaRenderer) can raymarch the SAME cloud
    // volume per output pixel along camera rays — crisp at output resolution,
    // vs the equirect dome's upscaled-crop blur. It reuses these three already-
    // populated GPU resources rather than re-packing anything: the baked noise
    // volume, the per-`render(params:)`-packed SkyUniforms, and the burst-light
    // buffer (or the zeroed fallback). Read-only handles; the cloud renderer
    // still owns their lifetime and writes them on its own `render` cadence.

    /// Baked 3D noise volume the kernel samples (R=fbm, G=erosion).
    public var noiseTexture: MTLTexture { noiseVolume.texture }
    /// The `SkyUniforms` buffer packed by the most recent `render(params:)` /
    /// `renderNow(params:)` — slab, sun, moon, shaping, lighting, burst gain.
    public var skyUniformsBuffer: MTLBuffer { uniformsBuffer }
    /// Bind when `burstLights` is nil so the host's buffer(burst) is valid.
    public var fallbackBurstLightBuffer: MTLBuffer { fallbackLightBuffer }

    // ── Atmosphere LUT region (multiple scattering, `Params.atmosphereMultipleScattering`) ──
    //
    // Mirrors VolumetricSky.metal's layout constants (`kLUT*`, `kMS*`);
    // `NishitaMultipleScatteringTests` reads them back from the GPU so the two cannot drift.
    enum AtmosphereLUT {
        nonisolated static let transW = 256, transH = 64   // transmittance LUT (Bruneton mapping)
        nonisolated static let msW = 64, msH = 32          // Ψ LUT: cos(sun zenith) × altitude
        nonisolated static let lastOrder = 5               // orders 2…5 iterated, then the tail
        nonisolated static let dirThreads = 64             // threads per Ψ texel in the order kernel
        nonisolated static let mieTableEl = 14, mieTableAz = 10   // the aerosol Mie table's view directions
        /// Float4s the built-in medium uses (`kLUTLength`): header + transmittance + Ψ (2 per
        /// texel) + 5 scratch tables.
        nonisolated static let builtinFloat4Count = 1 + transW * transH + 2 * msW * msH + 5 * msW * msH
        /// Float4s of one of the aerosol medium's Mie shape tables (`kJSize`): every Ψ column ×
        /// every other Ψ row × the view directions, a half4 each (two per float4).
        nonisolated static let mieTableSize = msW * (msH / 2) * mieTableEl * mieTableAz / 2
        /// Both of them, after the built-in region (`kLUTJ`, the final one, then `kLUTJB`, the
        /// build's ping-pong partner) — written only by the `…Aerosol` build (zeros otherwise).
        nonisolated static let mieTableFloat4Count = 2 * mieTableSize
        /// Float4s of the legacy / band-0 region (`kLUTLengthAerosol`).
        nonisolated static let float4Count = builtinFloat4Count + mieTableFloat4Count
        /// Wavelength triples of the spectral bake (`atmosphereSpectral`; the shader's `kSpecBands`).
        nonisolated static let spectralBands = 4
        /// Float4s each spectral band after the first adds (`kLUTSpecBandSize`): only the tables
        /// the render reads — transmittance, Ψ (2 per texel), the aerosol's final Mie shape. The
        /// build's scratch is shared: bands are built one after another.
        nonisolated static let spectralBandFloat4Count = transW * transH + 2 * msW * msH + mieTableSize
        /// Float4s the region is allocated with (`kLUTRegionLength`): band 0 (the legacy layout),
        /// then bands 1…3 from `float4Count` on.
        nonisolated static let regionFloat4Count = float4Count + (spectralBands - 1) * spectralBandFloat4Count
    }
    /// Byte offset of the atmosphere LUT region in `skyUniformsBuffer` (after the uniforms).
    nonisolated static var atmosphereLUTOffset: Int { (MemoryLayout<SkyUniforms>.stride + 255) & ~255 }
    /// Length of `skyUniformsBuffer`: the uniforms, then the atmosphere LUT region. A buffer this
    /// long is what `illumi_cloud_inview` needs to read the LUTs (Illuminatorama checks it).
    nonisolated static var skyUniformsBufferLength: Int {
        atmosphereLUTOffset + AtmosphereLUT.regionFloat4Count * MemoryLayout<SIMD4<Float>>.stride
    }

    /// The dome / IBL kernel for these params: `volSkyRender` has no multiple-scattering code in
    /// it at all (so the flag-off output is bit-identical to before — a never-taken branch still
    /// changed the compiled cloud march); `volSkyRenderMS` is the same body with the LUT sky; the
    /// `…Aerosol` twins are those two with the host's aerosol as the Mie medium
    /// (`Params.atmosphereAerosol` ≠ `.builtin`).
    ///
    /// `Params.cloudModel == .cumulus` selects the `volSkyRenderCumulus…` twin of each (the
    /// same body compiled with the real-scale cumulus field — a compile-time variant, so the
    /// legacy kernels stay bit-identical).
    private func domePipeline(for params: Params) -> MTLComputePipelineState? {
        let ms = params.physicalMultipleScattering, aerosol = params.physicalAerosol
        let cumulus = params.cloudModel == .cumulus
        guard ms || aerosol || cumulus else { return pipeline }
        let name = "volSkyRender" + (cumulus ? "Cumulus" : "") + (ms ? "MS" : "") + (aerosol ? "Aerosol" : "")
        if let p = variantPipelines[name] { return p }
        guard let p = pipelineCache.pipelineState(name: name, device: device) else { return pipeline }
        variantPipelines[name] = p
        if ms { lutPipelines.append(ObjectIdentifier(p)) }
        if cumulus { cumulusPipelines.append(ObjectIdentifier(p)) }
        return p
    }
    /// The row-tiled twin (`…Tile`, first row at buffer(3)) of `domePipeline(for:)`.
    private func tilePipeline(for params: Params) -> MTLComputePipelineState? {
        let ms = params.physicalMultipleScattering, aerosol = params.physicalAerosol
        let cumulus = params.cloudModel == .cumulus
        let name = "volSkyRender" + (cumulus ? "Cumulus" : "") + (ms ? "MS" : "") + (aerosol ? "Aerosol" : "") + "Tile"
        if let p = variantPipelines[name] { return p }
        // Compiled in the BACKGROUND (a serial compile is a 0.4–0.5 s stall on first use): nil until
        // ready, and a nil sends the caller to the one-dispatch bake.
        guard let p = pipelineCache.pipelineStateAsync(name: name, device: device,
                                                       constants: MTLFunctionConstantValues(), variantKey: "tile") else { return nil }
        variantPipelines[name] = p
        if ms { lutPipelines.append(ObjectIdentifier(p)) }
        if cumulus { cumulusPipelines.append(ObjectIdentifier(p)) }
        return p
    }

    /// Start compiling the tiled-bake kernel for `params` in the background, so the first tiled
    /// bake finds it ready. Cheap once built (a dictionary lookup): safe to call every frame.
    public func prewarmTiledBake(params: Params) { _ = tilePipeline(for: params) }
    /// Whether the strip kernel for `params` has finished compiling (a tiled bake only happens once it has).
    public func tiledBakeReady(for params: Params) -> Bool { tilePipeline(for: params) != nil }

    /// **Spread a throttled dome bake over several frames (DH-1708).** 1 = off (one dispatch, as
    /// always). N > 1: a bake due by the throttle is done in N horizontal strips, ONE per `render`
    /// call, so a moving sun costs ~1/N of a 25–45 ms bake in each of N frames instead of one
    /// stall every `minRenderInterval`. Forced bakes (`markDomeDirty`) are never tiled, so a
    /// headless capture still gets a whole dome from one call. Strips are baked from the uniforms of
    /// their own frame: the sun/clouds drift a hair between a bake's first and last strip.
    public var domeBakeStrips = 1
    private var domeBakeActive = false
    private var domeNextRow = 0
    private var domeStripRows = 1

    private func continueTiledDomeBake(params: Params) {
        guard let tile = tilePipeline(for: params) else { domeBakeActive = false; return }
        guard domeSem.wait(timeout: .now()) == .success else { return }
        // Tiling switched off mid-bake: finish the rest at once.
        if domeBakeStrips <= 1 { domeStripRows = resolution.y }
        bakeDomeStrip(tile, params: params)
    }

    /// Bake the next strip (caller holds `domeSem`).
    private func bakeDomeStrip(_ tile: MTLComputePipelineState, params: Params) {
        domeGeneration &+= 1
        let from = domeNextRow, to = min(resolution.y, from + domeStripRows)
        if dispatchKernel(target: outputTexture, resolution: resolution, label: "volSkyRender.dome.strip",
                          pipeline: tile, sem: domeSem, rows: from..<to) {
            domeNextRow = to
            if to >= resolution.y { domeBakeActive = false; noteDomeWhole() }
        } else {
            domeSem.signal()
            domeBakeActive = false
        }
    }

    /// The dome kernel variants built so far, by name, and which of them read the LUT at buffer(2).
    private var variantPipelines: [String: MTLComputePipelineState] = [:]
    private var lutPipelines: [ObjectIdentifier] = []
    private func readsAtmosphereLUT(_ p: MTLComputePipelineState) -> Bool { lutPipelines.contains(ObjectIdentifier(p)) }

    // ── Sun optical-depth cache (Daydream DH-1876) ──────────────────────────────────────────
    // The cumulus dome kernels read, at texture(2), how much cloud lies between a point and the
    // sun (`cumulusSunODSample` in VolumetricSky.metal) instead of marching the far part of the
    // way for every lit sample. `volSkyCumulusSunOD` fills it, one dispatch per layer from the
    // top down, in the command buffer of the bake that reads it.
    private var cumulusPipelines: [ObjectIdentifier] = []
    private var sunODTexture: MTLTexture?
    private var sunODPipeline: MTLComputePipelineState?
    static let sunODSize = (side: 384, layers: 32)   // kSunODHalf / kSunODVoxel in the shader follow `side`

    static func makeSunODTexture(device: MTLDevice) -> MTLTexture? {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .r32Float
        d.width = sunODSize.side; d.height = sunODSize.side; d.depth = sunODSize.layers
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        let t = device.makeTexture(descriptor: d)
        t?.label = "volSky.sunOD"
        return t
    }

    /// Encode the sweep that fills `texture` for the uniforms in `uniforms`.
    static func encodeSunODSweep(into cmd: MTLCommandBuffer, pipeline: MTLComputePipelineState,
                                 texture: MTLTexture, noise: MTLTexture, uniforms: MTLBuffer) {
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "volSky.sunOD"
        enc.setComputePipelineState(pipeline)
        enc.setTexture(texture, index: 0)
        enc.setTexture(noise, index: 1)
        enc.setBuffer(uniforms, offset: 0, index: 0)
        let tgw = min(pipeline.threadExecutionWidth, texture.width)
        let tgh = max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, tgw))
        for layer in stride(from: texture.depth - 1, through: 0, by: -1) {
            var l = UInt32(layer)
            enc.setBytes(&l, length: 4, index: 1)
            enc.dispatchThreads(MTLSize(width: texture.width, height: texture.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: tgw, height: min(tgh, texture.height), depth: 1))
        }
        enc.endEncoding()
    }

    /// The texture a cumulus dome kernel binds at texture(2) (nil for the other kernels), swept
    /// into `cmd` first when `sweep`. A cumulus kernel always gets a texture: without the sweep
    /// kernel it is the noise volume, whose red channel then stands in for the far optical depth.
    private func sunODCache(for pipeline: MTLComputePipelineState, into cmd: MTLCommandBuffer, sweep: Bool,
                            bakesSculpt: Bool = true) -> MTLTexture? {
        guard cumulusPipelines.contains(ObjectIdentifier(pipeline)) else { return nil }
        if sunODTexture == nil { sunODTexture = Self.makeSunODTexture(device: device) }
        if sunODPipeline == nil { sunODPipeline = pipelineCache.pipelineState(name: "volSkyCumulusSunOD", device: device) }
        guard let tex = sunODTexture, let p = sunODPipeline else {
            Self.log.error("volSkyCumulusSunOD unavailable — cumulus sun shadows are wrong")
            return noiseVolume.texture
        }
        // The sculpted deck reads its own light volume, baked here instead of the sweep (DH-1893).
        if sweep { if sculpt.enabled { if bakesSculpt || !sculpt.baked { encodeSculptBake(into: cmd, force: false) } } else { Self.encodeSunODSweep(into: cmd, pipeline: p, texture: tex, noise: noiseVolume.texture, uniforms: uniformsBuffer) } }
        return tex
    }

    /// Whether the uniforms in `buffer` (a `skyUniformsBuffer`) ask for multiple scattering — how
    /// Illuminatorama's in-view pass, which only ever gets the buffer, picks its kernel variant.
    /// The flag is host-written (never by the GPU), so reading it on the CPU is race-free.
    nonisolated static func multipleScatteringRequested(in buffer: MTLBuffer) -> Bool {
        guard buffer.length >= skyUniformsBufferLength else { return false }
        let off = MemoryLayout<SkyUniforms>.offset(of: \SkyUniforms.msParams)!
        return buffer.contents().load(fromByteOffset: off, as: Float.self) > 0.5
    }

    /// Whether the uniforms in `buffer` (a `skyUniformsBuffer`) carry an aerosol other than the
    /// built-in one (`Params.atmosphereAerosol`) — how Illuminatorama's in-view pass picks its
    /// `_aerosol` kernel. Host-written (the scale height, `aerosolB.w`), so a CPU read is race-free.
    nonisolated static func aerosolRequested(in buffer: MTLBuffer) -> Bool {
        guard buffer.length >= MemoryLayout<SkyUniforms>.stride else { return false }
        let off = MemoryLayout<SkyUniforms>.offset(of: \SkyUniforms.aerosolB)! + 3 * MemoryLayout<Float>.stride
        return buffer.contents().load(fromByteOffset: off, as: Float.self) > 0
    }

    /// What the LUTs depend on besides compile-time constants: the ground albedo, the aerosol
    /// (its two uniform float4s; zeros = the built-in aerosol, built by the unchanged kernels) and
    /// the spectral flag.
    struct AtmosphereLUTKey: Equatable {
        var albedo: Float
        var aerosolA: SIMD4<Float> = .zero
        var aerosolB: SIMD4<Float> = .zero
        var spectral: Bool = false
        var hasAerosol: Bool { aerosolB.w > 0 }
    }
    /// What the atmosphere LUTs were last built for (nil = never built).
    private var atmosphereLUTKey: AtmosphereLUTKey?
    /// A build this update still has to encode, or nil.
    private var pendingAtmosphereLUT: AtmosphereLUTKey?

    /// Queue a (re)build when the flag is on and the LUTs are missing or stale (albedo, aerosol or
    /// spectral flag changed). Never per frame: the LUTs depend only on compile-time constants and
    /// these.
    private func scheduleAtmosphereLUT(_ uniforms: SkyUniforms) {
        guard uniforms.msParams.x > 0.5 else { return }
        let key = AtmosphereLUTKey(albedo: uniforms.msParams.y, aerosolA: uniforms.aerosolA, aerosolB: uniforms.aerosolB,
                                   spectral: uniforms.msParams.z > 0.5)
        guard atmosphereLUTKey != key else { return }
        pendingAtmosphereLUT = key
    }

    /// Encode a pending build at the head of `cmd` — the first command buffer of this update, so
    /// every later dispatch on the queue (this update's prepass, IBL and dome, and the in-view
    /// pass after it) reads complete LUTs. GPU-only: no wait, no readback.
    private func encodePendingAtmosphereLUT(into cmd: MTLCommandBuffer) {
        guard let key = pendingAtmosphereLUT else { return }
        pendingAtmosphereLUT = nil
        let aerosol = key.hasAerosol ? (key.aerosolA, key.aerosolB) : nil
        if encodeAtmosphereLUTBuild(into: cmd, albedo: key.albedo, aerosol: aerosol, spectral: key.spectral) {
            atmosphereLUTKey = key
        }
    }

    /// Encode the whole LUT build (transmittance → orders 2…N → finalize → ready flag) into
    /// `cmd`. Internal so a test can time it on a command buffer of its own. `aerosol` = the two
    /// `SkyUniforms.aerosolA/B` float4s of a non-built-in aerosol (the `…Aerosol` kernels build
    /// through it), nil = the built-in aerosol (the unchanged kernels). `spectral` = build every
    /// wavelength triple of the spectral bake (`Params.atmosphereSpectral`).
    func encodeAtmosphereLUTBuild(into cmd: MTLCommandBuffer, albedo: Float,
                                  aerosol: (SIMD4<Float>, SIMD4<Float>)? = nil, spectral: Bool = false) -> Bool {
        let suffix = aerosol == nil ? "" : "Aerosol"
        guard let trans = pipelineCache.pipelineState(name: "volSkyTransmittanceLUT" + suffix, device: device),
              let order = pipelineCache.pipelineState(name: "volSkyMultiScatterOrder" + suffix, device: device),
              let finalize = pipelineCache.pipelineState(name: "volSkyMultiScatterFinalize" + suffix, device: device),
              let ready = pipelineCache.pipelineState(name: "volSkyMultiScatterReady" + suffix, device: device) else {
            Self.log.error("atmosphere LUT pipelines missing — multiple scattering stays single-scatter")
            return false
        }
        let offset = Self.atmosphereLUTOffset
        let L = AtmosphereLUT.self
        var bp = SIMD4<Float>(0, albedo, 0, 0)
        var medium = [aerosol?.0 ?? .zero, aerosol?.1 ?? .zero]
        // One encoder per stage: each reads what the previous one wrote. The aerosol medium goes to
        // buffer(2) of the three `…Aerosol` stages that declare it (finalize's twin only finishes
        // the Mie table the order stages accumulated — it takes no medium).
        func stage(_ label: String, _ pso: MTLComputePipelineState, medium readsMedium: Bool = true,
                   _ body: (MTLComputeCommandEncoder) -> Void) {
            guard let enc = cmd.makeComputeCommandEncoder() else { return }
            enc.label = label
            enc.setComputePipelineState(pso)
            enc.setBuffer(uniformsBuffer, offset: offset, index: 0)
            if aerosol != nil && readsMedium {
                medium.withUnsafeMutableBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 2) }
            }
            body(enc)
            enc.endEncoding()
        }
        // bp: x = order, y = albedo, z = band, w = spectral. One pass over the tables per band
        // (the bands share the build's scratch, so they run one after another — each stage is its
        // own encoder on this one command buffer).
        bp.w = spectral ? 1 : 0
        for band in 0..<(spectral ? L.spectralBands : 1) {
            bp.z = Float(band)
            bp.x = 0
            stage("volSkyTransmittanceLUT", trans) { enc in
                enc.setBytes(&bp, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                enc.dispatchThreads(MTLSize(width: L.transW, height: L.transH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
            }
            for n in 2...L.lastOrder {
                bp.x = Float(n)
                stage("volSkyMultiScatterOrder\(n)", order) { enc in
                    enc.setBytes(&bp, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    enc.dispatchThreadgroups(MTLSize(width: L.msW, height: L.msH, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: L.dirThreads, height: 1, depth: 1))
                }
            }
            stage("volSkyMultiScatterFinalize", finalize, medium: false) { enc in
                enc.setBytes(&bp, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                enc.dispatchThreads(MTLSize(width: L.msW, height: L.msH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
            }
        }
        stage("volSkyMultiScatterReady", ready) { enc in
            enc.setBytes(&bp, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
            enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        }
        return true
    }

    /// A build none of this update's command buffers took (all skipped): commit it on its own.
    private func flushPendingAtmosphereLUT() {
        guard pendingAtmosphereLUT != nil, let cmd = commandQueue.makeCommandBuffer() else { return }
        cmd.label = "volSkyAtmosphereLUT"
        encodePendingAtmosphereLUT(into: cmd)
        cmd.commit()
    }

    // ── Internals ───────────────────────────────────────────────────

    private let commandQueue: MTLCommandQueue
    let pipelineCache: SimPipelineCache
    private let pipeline: MTLComputePipelineState?
    let uniformsBuffer: MTLBuffer
    private let cloudLightPipeline: MTLComputePipelineState?
    /// Inputs of the last `volSkyCloudLight` dispatch (nil = never / flag off).
    private var lastCloudLightInputs: [Float]?

    /// Zeroed single-entry BurstLight buffer bound at index 1 whenever the
    /// host hasn't supplied `burstLights` — keeps the binding valid for the
    /// (majority) scenes that don't use fireworks cloud lighting.
    private let fallbackLightBuffer: MTLBuffer

    /// Baked 3D noise volume sampled by the kernel at every march step.
    /// Replaces the inline fbm4 + worley3 calls of the V1 kernel — the
    /// dominant speedup over the original implementation.
    let noiseVolume: NoiseVolume
    /// The sculpted cumulus deck's volumes and bake (DH-1893, `VolumetricCloudRenderer+Sculpt.swift`).
    let sculpt = CloudSculptState()

    /// In-flight cap for the dome dispatch. Without this, a saturated
    /// MTLCommandQueue blocks the main thread on `makeCommandBuffer()`
    /// (Metal's internal slot semaphore = a multi-second freeze). With
    /// a 2-slot non-blocking wait, the dome dispatch organically skips
    /// any tick where two are already in flight. Stays as a belt even
    /// though the baked-noise kernel + throttle make over-saturation
    /// unlikely.
    private let domeSem = DispatchSemaphore(value: 2)

    /// Same idea for the IBL dispatch. The IBL kernel is ~1 ms, so this
    /// effectively never trips — it exists so a runtime change (e.g.
    /// bumping `iblResolution` 4×) can't introduce the same freeze
    /// failure mode.
    private let iblSem = DispatchSemaphore(value: 2)

    /// Time-based throttle for the DOME dispatch only. IBL is dispatched
    /// every `render(params:)` call. Mutable so a host can adapt the dome
    /// cadence live (e.g. drop to 0 for deterministic offscreen captures —
    /// a wall-clock throttle otherwise leaves a STALE dome under a fast
    /// warm re-render, the classic suite-position flake in GPU tests).
    public var minRenderInterval: CFTimeInterval
    private var lastDomeRenderTime: CFTimeInterval = 0
    private var domeDirty = false

    /// **Skip a throttled dome bake that would reproduce the dome already baked** (opt-in, off =
    /// every `minRenderInterval` tick re-bakes, as always). The dome is a pure function of the
    /// uploaded uniforms (+ the baked noise volume and the burst lights, whose count/gain ride in
    /// them), so a tick whose uniforms are bit-identical to the last bake's is skipped. The camera
    /// position is quantised to `domeCameraQuantum` m first: the deck is a kilometre up, so an
    /// orbit's few metres do not move it, and without the quantum every orbit frame would differ.
    /// A static sky then bakes ONCE instead of 4×/s — measured in Daydream (DH-0957) on the
    /// multiply-scattered dome, whose bake is ~22 ms at 2048×1024: orbit GPU p95 28 → 51 ms with
    /// every tick baking. `markDomeDirty()` still forces a bake; a drifting deck (wind → `time`)
    /// or a moving sun changes the uniforms and bakes at the throttle's cadence.
    public var skipUnchangedDome = false
    /// Camera-position quantum (m) for `skipUnchangedDome`'s comparison.
    public var domeCameraQuantum: Float = 25
    private var lastBakedDomeKey: [UInt8]?
    private var domeAnchor: SIMD3<Float>?

    /// The bytes `skipUnchangedDome` compares: the host-uploaded uniforms, camera quantised.
    private func domeKey(_ uniforms: SkyUniforms) -> [UInt8] {
        var u = uniforms
        // DH-2036 — the last place the key moved to, kept until the camera is `domeCameraQuantum` away from it. A grid
        // of cells re-baked every time a line was crossed: an orbit of a house crosses one every second or so.
        let eye = SIMD3<Float>(u.cameraPos.x, u.cameraPos.y, u.cameraPos.z)
        if domeAnchor.map({ simd_distance($0, eye) > max(domeCameraQuantum, 1e-3) }) ?? true { domeAnchor = eye }
        u.cameraPos = SIMD4<Float>(domeAnchor ?? eye, 0)
        var key = withUnsafeBytes(of: &u) { Array($0.prefix(SkyUniforms.hostPrefixLength)) }
        // The sculpted deck's own settings re-bake the dome too (DH-1893).
        var h = sculpt.enabled ? sculpt.host : CloudSculptParamsHost()
        withUnsafeBytes(of: &h) { key.append(contentsOf: $0) }
        return key
    }

    // ── Sky radiance probes (opt-in; VolumetricCloudRenderer+RadianceProbe.swift) ──
    /// The planes whose sky radiance the next dome bakes measure (empty = never dispatched).
    public var radianceProbes: [RadianceProbe] = [] {
        didSet { precondition(radianceProbes.count <= Self.maxRadianceProbes, "at most \(Self.maxRadianceProbes) radiance probes") }
    }
    /// Ring of small shared output buffers (created on first use), one per dome bake in flight.
    var radianceProbeRing: [MTLBuffer] = []
    var radianceProbeRingIndex = 0
    var radianceProbeGeneration: UInt64 = 0
    /// Written by the dome command buffer's completion handler, read on the main actor.
    let radianceProbeStore = RadianceProbeStore()

    /// Bake the dome on the NEXT `render(params:)`, ignoring `minRenderInterval` once.
    ///
    /// Call it whenever the dome's own inputs change — sun direction, the sky/ground colours,
    /// the cloud shape — rather than relying on the wall-clock throttle to come round: the
    /// throttle cannot see a param change, so a fast sequence of frames (a scrub, or any
    /// headless capture) can render an entirely stale dome. Purely additive: a host that never
    /// calls it behaves exactly as before.
    public func markDomeDirty() { domeDirty = true }

    /// `markDomeDirty()` only if the next render's sky differs from the last baked dome's (with
    /// `skipUnchangedDome` on; off, it is `markDomeDirty()`). For a host that re-asserts "the dome's
    /// inputs may have changed" on every structural edit: an edit that did not change the sky —
    /// a wall drag rebuilding every frame — then costs no bake.
    public func markDomeDirtyIfChanged() { domeDirtyIfChanged = true }
    private var domeDirtyIfChanged = false

    private static func makeTexture(device: MTLDevice,
                                    width: Int,
                                    height: Int,
                                    label: String) -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.pixelFormat = .rgba16Float
        d.width = width
        d.height = height
        d.usage = [.shaderWrite, .shaderRead]
        // SceneKit reads this on its own renderer thread. `.private` would
        // require a blit; `.shared` is fine and avoids the extra blit.
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d) else {
            preconditionFailure("VolumetricCloudRenderer: makeTexture failed")
        }
        t.label = label
        return t
    }
}

// ── Uniforms mirror ──────────────────────────────────────────────────────────
//
// Byte-for-byte mirror of `SkyUniforms` in VolumetricSky.metal. Each field is
// a float4 / float2 (no bare float3 — keeps alignment trivial on both sides).
// See the ALIGNMENT RULE in PBDSolver.swift.

// Internal (not private) so VolumetricSkyEquirectConventionTests can pack the
// SAME uniforms the renderer does and dispatch volSkyRender from source — the
// test that pins the writer's equirect convention (+X at u = 0) as a number.
struct SkyUniforms {
    var cameraPos: SIMD4<Float>
    var sunDir: SIMD4<Float>
    var sunColor: SIMD4<Float>
    var skyZenith: SIMD4<Float>
    var skyHorizon: SIMD4<Float>
    var groundColor: SIMD4<Float>
    var cloudSlab: SIMD4<Float>
    var cloudShape: SIMD4<Float>
    var windTime: SIMD4<Float>
    var lighting: SIMD4<Float>
    var marchBudgets: SIMD4<Float>
    var moonParams: SIMD4<Float>
    var nightParams: SIMD4<Float>
    var atmosphereParams: SIMD4<Float>
    var cloudDetail: SIMD4<Float>
    var cloudField: SIMD4<Float>
    var cloudExtra: SIMD4<Float>
    var cloudExtra2: SIMD4<Float>
    var studioParams: SIMD4<Float>
    /// x = `Params.skySaturation`, y = `skyBlueLift`, z = atmosphere-lit clouds flag — see the
    /// Metal mirror.
    var skyGrade: SIMD4<Float>
    /// Cirrus veil — see the Metal mirror.
    var cirrusA: SIMD4<Float>
    var cirrusB: SIMD4<Float>
    var cirrusC: SIMD4<Float>
    var cirrusTint: SIMD4<Float>
    /// Lava-lamp sky — see the Metal mirror.
    var lavaA: SIMD4<Float>
    var lavaBG: SIMD4<Float>
    var lavaBlobA: SIMD4<Float>
    var lavaBlobB: SIMD4<Float>
    /// Night sky — see the Metal mirror (`nightSkyA…D`).
    var nightSkyA: SIMD4<Float>
    var nightSkyB: SIMD4<Float>
    var nightSkyC: SIMD4<Float>
    var nightSkyD: SIMD4<Float>
    /// Multiple scattering: x = on, y = ground albedo, z = spectral bake — see the Metal mirror.
    var msParams: SIMD4<Float>
    /// Artificial skyglow (x zenith F0/sr, y gradient exponent, z CCT) + star limiting
    /// magnitude (w) — see the Metal mirror.
    var nightSkyE: SIMD4<Float>
    /// Aerosol medium (`Params.atmosphereAerosol`): (τ550, Ångström α, ω₀, Cornette–Shanks g) and
    /// (0, 0, 0, H_M m); zeros for the built-in aerosol — see the Metal mirror and
    /// `NishitaAerosol.uniforms`.
    var aerosolA: SIMD4<Float>
    var aerosolB: SIMD4<Float>
    /// GPU-WRITTEN by `volSkyCloudLight` (never by the host upload — see `hostPrefixLength`).
    var cloudLitSun: SIMD4<Float>
    var cloudLitAmbient: SIMD4<Float>
    var cloudLitGround: SIMD4<Float>

    init(params: VolumetricCloudRenderer.Params, time: Float) {
        let sun = normalize(params.sunDir)
        let wind = simd_normalize(params.windDirection.x == 0 && params.windDirection.y == 0
                                  ? SIMD2<Float>(1, 0)
                                  : params.windDirection)

        self.cameraPos   = SIMD4<Float>(params.cameraPos, 0)
        self.sunDir      = SIMD4<Float>(sun, 0)
        self.sunColor    = SIMD4<Float>(params.sunColor, params.sunIntensity)
        self.skyZenith   = SIMD4<Float>(params.skyZenith, params.cloudAmbientGrey)
        // In atmosphere-lit mode the (nishita-unused) horizon colour carries the ground albedo
        // `volSkyCloudLight` bounces the sun and sky off.
        self.skyHorizon  = SIMD4<Float>(params.physicalCloudLighting ? params.cloudGroundAlbedo : params.skyHorizon,
                                        params.hazePower)
        self.groundColor = SIMD4<Float>(params.groundColor, params.groundBlend)
        self.cloudSlab   = SIMD4<Float>(params.cloudBaseY,
                                        params.cloudTopY,
                                        params.horizontalScale,
                                        params.anvil)
        // The sculpted deck's surfaces are real edges, not a threshold ramp: it takes real
        // cumulus extinction (DH-1893), `sculptExtinction` × the procedural deck's density.
        let sculpted = params.cumulusSculpted && params.cloudModel == .cumulus
        self.cloudShape  = SIMD4<Float>(params.coverage,
                                        params.density * (sculpted ? params.sculptExtinction : 1),
                                        params.erosion,
                                        params.ambient)
        self.windTime    = SIMD4<Float>(wind.x, wind.y, params.windSpeed, time)
        self.lighting    = SIMD4<Float>(params.phaseForward,
                                        params.phaseBack,
                                        params.absorption,
                                        params.powder)
        self.marchBudgets = SIMD4<Float>(Float(params.cloudSteps),
                                         Float(params.lightSteps),
                                         0, 0)

        // Night sky: auto-derive nightBlend from sun elevation so stars
        // and moon always fade in as the sun crosses the horizon without
        // requiring callers to compute it explicitly (single source:
        // `VolumetricCloudRenderer.nightBlend(sunDir:)` — hosts that drive the
        // analytic screen-res night sky use the same ramp).
        let nightBlend = VolumetricCloudRenderer.nightBlend(sunDir: sun)
        let moonN = params.moonDir == .zero
                    ? SIMD3<Float>(0.4, 0.6, -0.7)
                    : simd_normalize(params.moonDir)
        self.moonParams  = SIMD4<Float>(moonN, params.moonPhase)
        // nightParams.z carries the density-contrast γ (was unused pad).
        self.nightParams = SIMD4<Float>(params.starBrightness,
                                        params.moonIntensity,
                                        params.densityContrast, nightBlend)
        // atmosphereParams.z = debug-neon flag, .w = directional moonlight gain
        // (both were unused pad).
        self.atmosphereParams = SIMD4<Float>(Float(params.atmosphere.rawValue),
                                             params.atmosphereIntensity,
                                             params.debugNeonBackground ? 1 : 0,
                                             params.moonLightGain)
        self.cloudDetail = SIMD4<Float>(params.weatherScale,
                                        params.weatherSharpness,
                                        params.fadeNear,
                                        params.fadeFar)
        self.cloudField = SIMD4<Float>(params.fieldCenter.x,
                                       params.fieldCenter.y,
                                       params.fieldInner,
                                       params.fieldOuter)
        // cloudExtra: curl warp (x = strength, y = scale) + two-scale body
        // (z = mound mix, w = mound frequency ratio).
        self.cloudExtra = SIMD4<Float>(max(0, params.curlStrength),
                                       max(0, params.curlScale),
                                       max(0, min(1, params.moundMix)),
                                       max(0, params.moundRatio))
        // cloudExtra2.x = multiple-scattering strength; .y = celestials-in-dome
        // flag (0 = the host composites the analytic screen-res night sky, so
        // the dome must not bake its own blurry stars/moon); .zw = horizon fade
        // window (0 = legacy 0.02/0.22).
        self.cloudExtra2 = SIMD4<Float>(max(0, params.multiScatter),
                                        params.celestialsInDome ? 1 : 0,
                                        max(0, params.cloudHorizonFadeStart),
                                        max(0, params.cloudHorizonFadeEnd))
        // studioParams: xyz = flat background colour, w = enable flag (>0.5 = on).
        self.studioParams = SIMD4<Float>(params.flatBackgroundColor,
                                         params.flatBackground ? 1 : 0)
        self.skyGrade = SIMD4<Float>(max(0, params.skySaturation), max(0, params.skyBlueLift),
                                     params.physicalCloudLighting ? 1 : 0,
                                     params.physicalCloudLighting && params.groundFromAtmosphere ? 1 : 0)
        let cd = params.cirrusDirection == .zero ? SIMD2<Float>(1, 0) : simd_normalize(params.cirrusDirection)
        self.cirrusA = SIMD4<Float>(max(0, min(1, params.cirrusCoverage)), max(0, params.cirrusOpacity),
                                    params.cirrusAltitude, max(1e-6, params.cirrusScale))
        self.cirrusB = SIMD4<Float>(cd.x, cd.y, max(1, params.cirrusStretch), params.cirrusDrift)
        self.cirrusC = SIMD4<Float>(params.cirrusThreads ? min(max(params.cirrusThreadsWeight, 0), 1) : 0,
                                    params.cirrusFlow, max(0.05, params.cirrusFrequency),
                                    max(0, params.cirrusThreadsCoverageGain))
        self.cirrusTint = SIMD4<Float>(simd_max(params.cirrusTint, .zero), min(max(params.cirrusSoftness, 0), 1))
        self.lavaA = SIMD4<Float>(params.lavaLamp ? min(max(params.lavaFade, 0), 1) : 0, time, max(0.2, params.lavaScale), max(0, params.lavaGlow))
        self.lavaBG = SIMD4<Float>(params.lavaBackground, max(0.001, params.lavaSpeed))
        self.lavaBlobA = SIMD4<Float>(params.lavaBlobA, 0)
        self.lavaBlobB = SIMD4<Float>(params.lavaBlobB, 0)
        // Night sky. nightSkyC.xyz is the direction the MOON is lit from: the true sun
        // (physical, geometric phase) or an effective sun placed to give `moonPhase`'s
        // illuminated fraction (legacy, and a physical host's `moonPhaseOverride`).
        let physical = params.nightSkyModel == .physical
        let trueToSun = -sun
        let phase: Float? = physical ? params.moonPhaseOverride : params.moonPhase
        let moonLight = phase.map { NightSkyEphemeris.effectiveSun(moonDir: moonN, trueToSun: trueToSun, illuminatedFraction: $0) }
            ?? trueToSun
        let angR = params.moonAngularRadius > 0 ? params.moonAngularRadius
            : (physical ? NightSkyEphemeris.moonAngularRadius : NightSkyEphemeris.legacyDomeMoonAngularRadius)
        self.nightSkyA = SIMD4<Float>(physical ? 1 : 0, angR, max(0, params.moonHalo), max(0, params.earthshine))
        self.nightSkyB = SIMD4<Float>(max(0, params.milkyWay), max(0, params.starTwinkle),
                                      max(0, params.nightRadiance), max(0, params.airglow))
        self.nightSkyC = SIMD4<Float>(moonLight, max(0, params.zodiacalLight))
        let q = params.celestialOrientation
        self.nightSkyD = simd_length(q) > 1e-6 ? q / simd_length(q) : SIMD4<Float>(0, 0, 0, 1)
        self.msParams = SIMD4<Float>(params.physicalMultipleScattering ? 1 : 0,
                                     min(max(params.atmosphereGroundAlbedo, 0), 1),
                                     params.physicalMultipleScattering && params.atmosphereSpectral ? 1 : 0, 0)
        let skyglow = physical && params.artificialSkyglow.isFinite ? max(0, params.artificialSkyglow) : 0
        self.nightSkyE = SIMD4<Float>(skyglow,
                                      NightSkyEphemeris.skyglowGradientExponent(horizonToZenith: params.artificialSkyglowHorizonRatio),
                                      min(max(params.artificialSkyglowTemperature, 1667), 25000),
                                      physical ? max(0, params.starLimitingMagnitude) : 0)
        let aerosol = params.physicalAerosol ? params.atmosphereAerosol.uniforms : (a: SIMD4<Float>.zero, b: SIMD4<Float>.zero)
        self.aerosolA = aerosol.a
        self.aerosolB = aerosol.b
        self.cloudLitSun = .zero
        self.cloudLitAmbient = .zero
        self.cloudLitGround = .zero
    }

    /// Bytes the HOST owns — everything before the GPU-written cloud-lighting tail. The
    /// per-frame upload copies only these, so `volSkyCloudLight`'s results survive it.
    static var hostPrefixLength: Int { MemoryLayout<SkyUniforms>.offset(of: \SkyUniforms.cloudLitSun)! }
}

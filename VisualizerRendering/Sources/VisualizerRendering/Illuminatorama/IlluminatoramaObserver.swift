// plausibility: real — the eye's finishing chain is built from published vision models (local
// adaptation after Durand & Dorsey 2002, von Kries chromatic adaptation at CIECAM02's degree,
// Jensen et al. 2000 mesopic blue shift, the CIE 146:2002 glare spread function); it re-reads the
// rendered light and adds none.
import Foundation
import simd

/// **Who is looking at the rendered light: a camera or a person** (Daydream DH-1852).
///
/// The renderer makes ONE scene-referred frame — geometry, lights, bounce and every traced lane
/// are the same whoever looks. The observer is everything after that frame:
///
/// - `.photograph` is the camera, and the host's own settings as they stand: a thin lens with a
///   focal plane, one exposure and one white balance for the whole frame, the lens's glare and
///   the film's halation, a film stock's rendering, grain, vignette and fringing.
/// - `.eye` is a person standing in the scene (`IlluminatoramaEye`): each part of the view is
///   adapted to on its own, the colour of the light is discounted, dim parts lose their colour
///   and shift blue, and there is no lens, no film and no shutter — nothing is out of focus,
///   nothing has grain.
///
/// **One frame in, one frame out.** Every stage of the eye is worked out from the frame it is
/// applied to. It keeps no history, so a live view shows it on the first frame and nothing
/// arrives afterwards; an eye's adaptation LAG is deliberately not modelled.
///
/// The host's settings are not changed: the eye replaces them for the frames it looks at
/// (`applyObserver`) and they read back as the host left them.
public enum IlluminatoramaObserver: Equatable, Sendable {
    case photograph
    case eye(IlluminatoramaEye)

    public var isEye: Bool {
        if case .eye = self { return true }
        return false
    }
}

/// The eye's finishing chain. `standard(nitsPerUnit:)` is the shipped one.
public struct IlluminatoramaEye: Equatable, Sendable {
    /// Local adaptation, the mesopic shift and the chromatic adaptation — one pass over the frame
    /// (`IlluminatoramaLocalToneMapping`).
    public var adaptation: IlluminatoramaLocalToneMapping
    /// The eye's own scatter around bright sources (`nil` = none, the standard). The lens's glare
    /// and the film's halation are off either way.
    ///
    /// Off in the standard eye, measured (Daydream DH-1852): the CIE 146 function scatters ~30 %
    /// of EVERY pixel's light, and the person looking at the screen has an eye that does that
    /// again to the picture — a lamp-lit room printed with it read as a room seen through haze
    /// (a black television at mid grey). It is right only for the light a screen cannot show:
    /// what a source far over display white would have scattered in the eye, had the screen
    /// been able to reach it. Until the pyramid can scatter that excess alone, this stays a lever.
    public var glare: IlluminatoramaGlareSpread.Model?
    /// Sharp where you look, softer and paler toward the edge of the view (`nil` = sharp
    /// everywhere, which is how a scene is REMEMBERED: the eye moves and the brain stitches).
    public var foveation: IlluminatoramaFoveation?

    public init(adaptation: IlluminatoramaLocalToneMapping,
                glare: IlluminatoramaGlareSpread.Model? = nil,
                foveation: IlluminatoramaFoveation? = nil) {
        self.adaptation = adaptation
        self.glare = glare
        self.foveation = foveation
    }

    /// The degree of chromatic adaptation D (CIECAM02, average surround, ~20–200 cd/m²): the
    /// eye discounts most of the light's colour, not all of it — a lamp-lit room still reads a
    /// little warm.
    public static let standardChromaticAdaptation: Float = 0.8

    /// The standard observer. `nitsPerUnit` is the host's calibration — cd/m² per unit of the
    /// lit frame — and is what tells a dim part of the view (rods) from a lit one (cones).
    public static func standard(nitsPerUnit: Float) -> IlluminatoramaEye {
        // Shade more than a stop under the key is compressed to 30 % of its depth, by at most
        // 3 stops; the detail layer is kept as rendered, so texture and contact shadows keep
        // their contrast — a room as an adapted eye reads it, not the "HDR look".
        var a = IlluminatoramaLocalToneMapping(strength: 0.7, radius: 0.04, edgeStops: 1,
                                               anchor: 0.18, knee: 1, maxLift: 3)
        a.chromaticAdaptation = standardChromaticAdaptation
        if nitsPerUnit > 0, nitsPerUnit.isFinite {
            // Jensen et al. (2000): colour fades with log luminance across the mesopic range
            // toward rod vision's desaturated blue. The surround sets the weight (the eye adapts
            // to its surround, not to each pixel) and a pixel's own level floors it, so a lit
            // patch in a dark field keeps its colour.
            a.mesopic = 1
            a.mesopicNitsPerUnit = nitsPerUnit
            a.mesopicModel = .blueShift
            a.mesopicTint = IlluminatoramaLocalToneMapping.jensenBlueShiftTint
            a.mesopicRodModel = .additive
            a.mesopicPixelFloor = true
            a.mesopicConeFloor = true
            a.mesopicSpatialAdaptation = true
        }
        return IlluminatoramaEye(adaptation: a)
    }
}

/// **Foveation** — acuity, colour and contrast fall away from where the eye is looking.
/// Opt-in: a remembered scene is sharp everywhere, so the standard eye leaves this off.
public struct IlluminatoramaFoveation: Equatable, Sendable {
    /// Where the eye is looking, in frame UV (0…1, origin top-left).
    public var gaze: SIMD2<Float> = SIMD2(0.5, 0.5)
    /// Radius, as a fraction of the frame's half-diagonal, inside which the view is untouched.
    public var clearRadius: Float = 0.45
    /// Blur at the frame's corner, as a fraction of the frame height.
    public var edgeBlur: Float = 0.006
    /// Colour lost at the frame's corner (0…1).
    public var edgeDesaturation: Float = 0.35
    public init() {}
}

extension IlluminatoramaRenderer {

    /// Put the observer's finishing chain in place for ONE frame; the returned closure puts the
    /// host's settings back. `.photograph` changes nothing (and returns a no-op).
    ///
    /// The eye replaces, it does not layer: the lens (defocus, aberrations, flare, light loss),
    /// the film (stock, grain, halation, the photographic finish) and the shutter (motion blur)
    /// are the camera's, so they are off; white balance is neutral because the eye's own
    /// chromatic adaptation does that job from the frame; the glare is the eye's own, when it has one.
    func applyObserver() -> () -> Void {
        guard case let .eye(eye) = observer else {
            pfx.foveation = nil
            if pfx.lastObserverWasEye {
                // Back to the camera: its eased dials are where the host has them, on this frame.
                pfx.easedHalationIntensity = max(0, halationIntensity)
                pfx.easedChromaticAberration = max(0, chromaticAberration)
                pfx.easedFringe = max(0, fringe)
                pfx.easedSphericalAberration = max(0, sphericalAberration)
                pfx.easedBloomIntensity = bloomIntensity
                pfx.lastObserverWasEye = false
            }
            return {}
        }
        let f = kFilm, p = kPost, l = kLens
        let saved = (
            ltm: p.localToneMapping,
            wb: p.whiteBalanceK, tint: p.tint, shadowK: p.shadowTemperatureK, highK: p.highlightTemperatureK,
            rolloff: p.highlightChromaRolloff, lut: p.colorLUTAmount,
            stock: f.filmLUTStrength, grain: f.filmGrainStrength, sensor: f.sensorNoiseStrength,
            density: f.filmDensityGrain, halation: f.halationIntensity, vignette: f.vignetteStrength,
            natural: f.naturalVignetteK, ca: f.chromaticAberration, fringe: f.fringe,
            spherical: f.sphericalAberration, flare: f.lensFlareIntensity, blur: f.motionBlurStrength,
            physical: f.bloomPhysicalGlare, model: f.bloomGlareModel, bloom: f.bloomIntensity,
            dof: l.dofEnabled)

        p.localToneMapping = eye.adaptation
        p.whiteBalanceK = 6500; p.tint = 0; p.shadowTemperatureK = 6500; p.highlightTemperatureK = 6500
        p.highlightChromaRolloff = 0; p.colorLUTAmount = 0
        f.filmLUTStrength = 0; f.filmGrainStrength = 0; f.sensorNoiseStrength = 0; f.filmDensityGrain = 0
        f.halationIntensity = 0; f.vignetteStrength = 0; f.naturalVignetteK = 0
        f.chromaticAberration = 0; f.fringe = 0; f.sphericalAberration = 0
        f.lensFlareIntensity = 0; f.motionBlurStrength = 0
        if let glare = eye.glare {
            f.bloomPhysicalGlare = true
            f.bloomGlareModel = glare
        } else {
            f.bloomPhysicalGlare = false
            f.bloomIntensity = 0
        }
        l.dofEnabled = false
        pfx.foveation = eye.foveation
        // The camera's eased dials glide when a slider moves; a change of observer is not a
        // slider. Snap them, so the first frame the eye looks at is already the eye's.
        if !pfx.lastObserverWasEye {
            pfx.easedHalationIntensity = 0
            pfx.easedChromaticAberration = 0
            pfx.easedFringe = 0
            pfx.easedSphericalAberration = 0
            if eye.glare == nil { pfx.easedBloomIntensity = 0 }
        }
        pfx.lastObserverWasEye = true

        return {
            p.localToneMapping = saved.ltm
            p.whiteBalanceK = saved.wb; p.tint = saved.tint
            p.shadowTemperatureK = saved.shadowK; p.highlightTemperatureK = saved.highK
            p.highlightChromaRolloff = saved.rolloff; p.colorLUTAmount = saved.lut
            f.filmLUTStrength = saved.stock; f.filmGrainStrength = saved.grain
            f.sensorNoiseStrength = saved.sensor; f.filmDensityGrain = saved.density
            f.halationIntensity = saved.halation; f.vignetteStrength = saved.vignette
            f.naturalVignetteK = saved.natural; f.chromaticAberration = saved.ca; f.fringe = saved.fringe
            f.sphericalAberration = saved.spherical; f.lensFlareIntensity = saved.flare
            f.motionBlurStrength = saved.blur
            f.bloomPhysicalGlare = saved.physical; f.bloomGlareModel = saved.model; f.bloomIntensity = saved.bloom
            l.dofEnabled = saved.dof
        }
    }
}

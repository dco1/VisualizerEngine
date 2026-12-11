import XCTest
import Metal
import simd
@testable import VisualizerRendering

/// The eye's own stages in the adaptation pass (`IlluminatoramaObserver`, Daydream DH-1852), on
/// synthetic frames through the real kernels: chromatic adaptation and foveation. Each is opt-in,
/// and off is exact.
extension IlluminatoramaLocalToneMapTests {

    /// A room of greys (reflectance 0.05 … 0.9, in bands) under `light`, exposed so its mean is
    /// near the key; `sofa` paints a block of the frame another reflectance.
    private func litRoom(_ h: Harness, light: SIMD3<Float>, sofa: SIMD3<Float>? = nil) -> MTLTexture {
        makeImage(h, width: 384, height: 256) { x, y in
            if let sofa, x > 250, y > 150 { return sofa * light * 0.4 }
            let reflectance = 0.05 + 0.85 * Float(x / 48) / 7
            return SIMD3(repeating: reflectance) * light * 0.4
        }
    }

    private var eyeSettings: IlluminatoramaLocalToneMapping {
        IlluminatoramaLocalToneMapping(strength: 0.7, radius: 0.1, edgeStops: 1, anchor: 0.18, knee: 1, maxLift: 3)
    }

    private func cast(_ c: SIMD3<Float>) -> SIMD2<Float> { SIMD2(c.x / c.y, c.z / c.y) }

    // ── chromatic adaptation ───────────────────────────────────────────

    func testChromaticAdaptationOffIsExact() throws {
        let h = try makeHarness()
        let warm = SIMD3<Float>(1.0, 0.75, 0.45)
        let src = litRoom(h, light: warm)
        let out = try XCTUnwrap(run(h, src, eyeSettings))
        for x in stride(from: 24, to: 384, by: 48) {
            let c = cast(out[128 * 384 + x])
            XCTAssertEqual(c.x, warm.x / warm.y, accuracy: 0.004, "off: the light's colour is kept as rendered")
            XCTAssertEqual(c.y, warm.z / warm.y, accuracy: 0.004)
        }
    }

    func testChromaticAdaptationDiscountsTheLightsColour() throws {
        let h = try makeHarness()
        let warm = SIMD3<Float>(1.0, 0.75, 0.45)       // a 2700 K lamp, roughly
        let src = litRoom(h, light: warm)
        var s = eyeSettings
        let plain = try XCTUnwrap(run(h, src, s))

        s.chromaticAdaptation = 1
        let full = try XCTUnwrap(run(h, src, s))
        s.chromaticAdaptation = 0.8
        let part = try XCTUnwrap(run(h, src, s))
        for x in stride(from: 24, to: 384, by: 48) {
            let i = 128 * 384 + x
            let f = cast(full[i]), p = cast(part[i])
            XCTAssertEqual(f.x, 1, accuracy: 0.03, "D = 1: a grey under the lamp reads grey")
            XCTAssertEqual(f.y, 1, accuracy: 0.03)
            // D = 0.8 leaves a fifth of the cast: warmer than neutral, far less than rendered.
            XCTAssertGreaterThan(p.x, 1.02); XCTAssertLessThan(p.x, 1.12)
            XCTAssertLessThan(p.y, 0.98); XCTAssertGreaterThan(p.y, 0.80)
            // …and the surface keeps its luminance: colour constancy is not a change of exposure.
            let lum = { (c: SIMD3<Float>) in 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z }
            XCTAssertEqual(lum(full[i]) / lum(plain[i]), 1, accuracy: 0.03)
        }
    }

    func testChromaticAdaptationLeavesNeutralLightAlone() throws {
        let h = try makeHarness()
        let src = litRoom(h, light: SIMD3(1, 1, 1))
        var s = eyeSettings
        s.chromaticAdaptation = 1
        let out = try XCTUnwrap(run(h, src, s))
        for x in stride(from: 24, to: 384, by: 48) {
            let c = cast(out[128 * 384 + x])
            XCTAssertEqual(c.x, 1, accuracy: 0.004)
            XCTAssertEqual(c.y, 1, accuracy: 0.004)
        }
    }

    /// A coloured object is not the light. Grey-world would read a red sofa as red light and turn
    /// the walls cyan; the shades-of-grey estimate is carried by the bright lit surfaces.
    func testAColouredObjectDoesNotPassForTheLight() throws {
        let h = try makeHarness()
        let src = litRoom(h, light: SIMD3(1, 1, 1), sofa: SIMD3(0.55, 0.08, 0.06))
        var s = eyeSettings
        s.chromaticAdaptation = 1
        let out = try XCTUnwrap(run(h, src, s))
        let wall = cast(out[40 * 384 + 360])     // the brightest grey band, away from the sofa
        XCTAssertEqual(wall.x, 1, accuracy: 0.03, "a red sofa must not tint the walls")
        XCTAssertEqual(wall.y, 1, accuracy: 0.03)
    }

    // ── foveation ──────────────────────────────────────────────────────

    func testFoveationLeavesTheCentreAndSoftensTheEdge() throws {
        let h = try makeHarness()
        // Two-pixel stripes of a saturated orange, half a stop apart: detail and colour everywhere.
        let src = makeImage(h, width: 384, height: 256) { x, _ in
            SIMD3<Float>(0.30, 0.15, 0.05) * ((x / 2) % 2 == 0 ? 1.0 : 0.6)
        }
        let s = eyeSettings
        let sharp = try XCTUnwrap(run(h, src, s))
        var fv = IlluminatoramaFoveation()
        fv.edgeBlur = 0.03                       // ~8 px at the corner of this small frame
        let soft = try XCTUnwrap(run(h, src, s, foveation: fv))

        func swing(_ img: [SIMD3<Float>], x0: Int, y: Int) -> Float {
            let a = img[y * 384 + x0].y, b = img[y * 384 + x0 + 2].y
            return abs(a - b) / max(a, b)
        }
        func saturation(_ c: SIMD3<Float>) -> Float { (c.x - c.z) / max(c.x, 1e-9) }
        // Centre: inside the clear radius, the same frame to the bit.
        for dx in -8...8 {
            let i = 128 * 384 + 192 + dx
            XCTAssertEqual(soft[i].x, sharp[i].x); XCTAssertEqual(soft[i].y, sharp[i].y); XCTAssertEqual(soft[i].z, sharp[i].z)
        }
        // Corner: the stripes have run together and the colour has paled, at the same mean level.
        XCTAssertGreaterThan(swing(sharp, x0: 8, y: 8), 0.3)
        XCTAssertLessThan(swing(soft, x0: 8, y: 8), 0.12, "the periphery is not sharp")
        XCTAssertLessThan(saturation(soft[8 * 384 + 8]), saturation(sharp[8 * 384 + 8]) * 0.85, "the periphery is paler")
        let mean = { (img: [SIMD3<Float>]) -> Float in
            var m: Float = 0
            for y in 4..<20 { for x in 4..<20 { let c = img[y * 384 + x]; m += 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z } }
            return m / 256
        }
        XCTAssertEqual(mean(soft) / mean(sharp), 1, accuracy: 0.04, "softening is not a change of brightness")
    }
}

/// The observer on the renderer: the eye replaces the camera's finishing chain for the frames it
/// looks at, shows on its first frame, and leaves the host's settings as the host set them.
@MainActor
final class IlluminatoramaObserverTests: XCTestCase {

    private func renderer() throws -> IlluminatoramaRenderer {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        let rig = IlluminatoramaStudio.productShot
        rig.apply(to: r)
        r.setMesh(.box, IlluminatoramaMesh.unitBox(device: r.device))
        r.instances = rig.instances()
        r.pointLights = [IlluminatoramaPointLight(position: SIMD3(0.6, 0.9, 0.9), radius: 6, color: SIMD3(8, 5, 2.5))]   // a warm lamp
        r.taaJitterPixels = 0
        r.blockingLightingCompile = true
        r.appliesSharedLensFX = false                   // this host owns its lens and film dials (as Daydream does)
        // A camera with a look: everything the eye does without.
        r.whiteBalanceK = 5200
        r.vignetteStrength = 0.6
        r.filmGrainStrength = 0.4
        r.halationIntensity = 0.5
        r.chromaticAberration = 0.5
        return r
    }

    private func differing(_ a: IlluminatoramaFrame, _ b: IlluminatoramaFrame) -> Double {
        var n = 0
        for i in 0..<min(a.bytes.count, b.bytes.count) where abs(Int(a.bytes[i]) - Int(b.bytes[i])) > 2 { n += 1 }
        return Double(n) / Double(max(1, min(a.bytes.count, b.bytes.count)))
    }

    func testTheEyeIsADifferentPictureAndTheHostsSettingsComeBack() throws {
        let r = try renderer()
        let photo = try XCTUnwrap(r.renderHeadless(frames: 3))
        r.observer = .eye(.standard(nitsPerUnit: 500))
        let eye = try XCTUnwrap(r.renderHeadless(frames: 3))
        XCTAssertGreaterThan(differing(photo, eye), 0.25, "the eye must not print the photograph")
        // The host's camera is untouched by having been looked through by an eye.
        XCTAssertEqual(r.whiteBalanceK, 5200)
        XCTAssertEqual(r.vignetteStrength, 0.6)
        XCTAssertEqual(r.filmGrainStrength, 0.4)
        XCTAssertEqual(r.halationIntensity, 0.5)
        XCTAssertEqual(r.chromaticAberration, 0.5)
        XCTAssertFalse(r.localToneMapping.isEnabled)
        XCTAssertFalse(r.bloomPhysicalGlare)
        // …and back to the camera is the photograph again (grain is per frame, so not to the bit).
        r.observer = .photograph
        let again = try XCTUnwrap(r.renderHeadless(frames: 3))
        XCTAssertLessThan(differing(photo, again), differing(photo, eye) * 0.5)
    }

    /// One frame in, one frame out: the first frame the eye looks at is the eye's picture, and
    /// the frames after it add nothing.
    func testTheEyeShowsOnItsFirstFrame() throws {
        let r = try renderer()
        r.filmGrainStrength = 0                         // per-frame grain would hide the comparison (photograph frames only)
        r.autoExposureEnabled = false
        _ = try XCTUnwrap(r.renderHeadless(frames: 3))
        r.observer = .eye(.standard(nitsPerUnit: 500))
        let first = try XCTUnwrap(r.renderHeadless(frames: 1))
        let later = try XCTUnwrap(r.renderHeadless(frames: 6))
        XCTAssertLessThan(differing(first, later), 0.01, "nothing arrives after the eye's first frame")
    }
}

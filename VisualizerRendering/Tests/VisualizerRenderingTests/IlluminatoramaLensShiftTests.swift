import XCTest
import simd
import CoreGraphics
@testable import VisualizerRendering

/// `IlluminatoramaCamera.lensShift` — the off-axis frustum a view camera's rise/fall makes. Pure
/// matrix checks, plus the renderer's pick ray, which must invert the same projection.
final class IlluminatoramaLensShiftTests: XCTestCase {

    private func camera(shift: SIMD2<Float>) -> IlluminatoramaCamera {
        IlluminatoramaCamera(position: SIMD3(0, 1.6, 6), target: SIMD3(0, 1.6, 0), up: SIMD3(0, 1, 0),
                             fovYRadians: 1.0, aspect: 1.5, zNear: 0.05, zFar: 100, lensShift: shift)
    }

    private func ndc(_ cam: IlluminatoramaCamera, _ p: SIMD3<Float>) -> SIMD2<Float> {
        let c = cam.projectionMatrix * cam.viewMatrix * SIMD4(p, 1)
        return SIMD2(c.x, c.y) / c.w
    }

    /// Zero shift is the symmetric matrix the camera always had.
    func testZeroShiftIsTheOnAxisMatrix() {
        let a = camera(shift: .zero).projectionMatrix
        var b = IlluminatoramaCamera(position: SIMD3(0, 1.6, 6), target: SIMD3(0, 1.6, 0),
                                     fovYRadians: 1.0, aspect: 1.5, zNear: 0.05, zFar: 100)
        XCTAssertEqual(a, b.projectionMatrix)
        b.lensShift = SIMD2(0, -0.4)
        XCTAssertNotEqual(a, b.projectionMatrix)
    }

    /// A shift slides every point by the shift in NDC — at any depth — and leaves depth alone.
    func testShiftSlidesThePictureByTheShiftAtEveryDepth() {
        let s = SIMD2<Float>(0.1, -0.6)
        let on = camera(shift: .zero), off = camera(shift: s)
        for p in [SIMD3<Float>(0.3, 2.5, 2), SIMD3(-1, 0.2, -10), SIMD3(4, 6, -60)] {
            let d = ndc(off, p) - ndc(on, p)
            XCTAssertEqual(d.x, s.x, accuracy: 1e-5)
            XCTAssertEqual(d.y, s.y, accuracy: 1e-5)
        }
    }

    /// The frustum's off-axis centre is the shift times the half extents.
    func testFrustumCenterFollowsTheShift() {
        let cam = camera(shift: SIMD2(0.2, 0.5))
        let e = cam.halfExtents(atViewDistance: 4)
        let c = cam.frustumCenter(atViewDistance: 4)
        XCTAssertEqual(c.up, -0.5 * e.height, accuracy: 1e-6)
        XCTAssertEqual(c.right, -0.2 * e.width, accuracy: 1e-6)
        // The shifted frustum's top and right edges project to NDC +1, its bottom to −1.
        for (corner, want) in [(SIMD4<Float>(c.right + e.width, c.up + e.height, -4, 1), SIMD2<Float>(1, 1)),
                               (SIMD4<Float>(c.right - e.width, c.up - e.height, -4, 1), SIMD2<Float>(-1, -1))] {
            let clip = cam.projectionMatrix * corner
            XCTAssertEqual(clip.x / clip.w, want.x, accuracy: 1e-5)
            XCTAssertEqual(clip.y / clip.w, want.y, accuracy: 1e-5)
        }
    }

    /// The renderer's pick ray inverts the shifted projection: a world point projected to a view
    /// point is back on the ray through that view point.
    @MainActor
    func testPickRayRoundTripsAShiftedProjection() throws {
        let cam = camera(shift: SIMD2(0, -0.7))
        let r = try IlluminatoramaRenderer(engine: .shared, width: 150, height: 100, camera: cam,
                                           internalRenderScale: 1)
        r.camera = cam
        let viewport = CGSize(width: 150, height: 100)
        for p in [SIMD3<Float>(0.4, 0.3, 1), SIMD3(-1.2, 2.9, -3)] {
            let n = ndc(cam, p)
            let vp = CGPoint(x: CGFloat((n.x + 1) * 0.5) * viewport.width,
                             y: CGFloat((1 - n.y) * 0.5) * viewport.height)
            let ray = r.pickRay(viewPoint: vp, viewport: viewport)
            let toP = simd_normalize(p - ray.origin)
            XCTAssertGreaterThan(simd_dot(toP, ray.dir), 0.99999, "pick ray misses \(p)")
        }
    }
}

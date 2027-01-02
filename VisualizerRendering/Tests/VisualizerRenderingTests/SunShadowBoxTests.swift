import XCTest
import simd
@testable import VisualizerRendering

/// One sun map for a flat world seen from above (`sunShadowBox`): it covers all the view can see in the box, draws the same
/// shadows as the cascades with a third of the passes, and any other camera gets the cascades back.
@MainActor
final class SunShadowBoxTests: XCTestCase {
    private let box = IlluminatoramaSunShadowBox(lo: SIMD3(-20, -0.5, -20), hi: SIMD3(20, 2, 20))

    private func above(yaw: Float = 0.6, target: SIMD3<Float> = .zero, half: Float = 2, pitch: Float = 34) -> IlluminatoramaCamera {
        let p = pitch * .pi / 180
        let back = SIMD3(sinf(yaw) * cosf(p), sinf(p), cosf(yaw) * cosf(p))
        return IlluminatoramaCamera(position: target + back * 40, target: target, up: SIMD3(0, 1, 0), fovYRadians: 0.5, aspect: 1,
                                    zNear: 20, zFar: 60, projection: .orthographic(halfHeight: half))
    }

    private func stage(_ camera: IlluminatoramaCamera) throws -> IlluminatoramaRenderer {
        let r = try IlluminatoramaRenderer(engine: .shared, width: 240, height: 240, camera: camera, internalRenderScale: 1)
        r.setMesh(.box, IlluminatoramaMesh.unitBox(device: r.device))
        var list = [IlluminatoramaRenderer.InstanceRef(meshKind: .box, data: .init(modelMatrix: simd_float4x4(diagonal: SIMD4(40, 0.02, 40, 1))))]
        for i in -3...3 {
            var m = simd_float4x4(diagonal: SIMD4(0.5, 1, 0.5, 1))
            m.columns.3 = SIMD4(Float(i) * 1.3, 0.51, Float(i % 2) * 1.2, 1)
            list.append(.init(meshKind: .box, data: .init(modelMatrix: m)))
        }
        r.instances = list
        r.directionalLightDirection = simd_normalize(SIMD3(-0.45, 0.85, 0.35))
        r.directionalLightColor = SIMD3(repeating: 3)
        r.shadowsEnabled = true
        r.sharedTAAOverride = false
        r.autoExposureEnabled = false
        r.exposure = 0.5
        r.shadowMaxDistance = 60
        return r
    }

    private func difference(_ a: IlluminatoramaFrame, _ b: IlluminatoramaFrame) -> Double {
        var s = 0.0
        for i in 0..<min(a.bytes.count, b.bytes.count) { s += abs(Double(a.bytes[i]) - Double(b.bytes[i])) }
        return s / Double(a.bytes.count)
    }

    func testTheBallHoldsEverythingInViewAndKeepsItsSize() throws {
        var sizes = Set<Float>()
        for k in 0..<12 {
            let cam = above(yaw: Float(k) * 0.5, target: SIMD3(Float(k) * 0.4, 0, 1))
            let ball = try XCTUnwrap(box.ball(for: cam))
            sizes.insert(ball.radius)
            let invView = cam.viewMatrix.inverse
            for (x, y) in [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0)] as [(Float, Float)] { for h in [box.lo.y, 0, box.hi.y] {
                let from = invView * SIMD4(x * 2, y * 2, 0, 1), dir = invView * SIMD4(0, 0, -1, 0)
                let p = SIMD3(from.x, from.y, from.z) + SIMD3(dir.x, dir.y, dir.z) * ((h - from.y) / dir.y)
                XCTAssertLessThanOrEqual(simd_distance(p, ball.center), ball.radius + 1e-3)
            } }
        }
        XCTAssertLessThanOrEqual((sizes.max() ?? 0) - (sizes.min() ?? 0), 1.0 / 16 + 1e-4, "the texels keep their size as the camera pans and turns")
        XCTAssertEqual(try XCTUnwrap(box.ball(for: above(half: 80))).center, (box.lo + box.hi) / 2, "the whole world in view: its own ball")
    }

    /// As the cascades do (IlluminatoramaCascadeSnapTests): a slow turn and pan must not slide the map's texels over the world.
    func testTheTexelsHoldStillWhileTheCameraMoves() throws {
        let r = try stage(above())
        r.taaEnabled = false                       // no sub-texel jitter: measure the fit alone
        r.sunShadowBox = box
        _ = try XCTUnwrap(r.renderHeadless(frames: 1))
        let res = Float(r.shd.shadowMap.width)
        func texel(_ p: SIMD3<Float>) -> SIMD2<Float> {
            let q = r.shd.cascadeVPs[0] * SIMD4(p, 1)
            return (SIMD2(q.x, q.y) / q.w * 0.5 + 0.5) * res
        }
        var first: SIMD2<Float>?, worst: Float = 0, sizes = Set<Int>()
        for k in 0..<240 {
            r.camera = above(yaw: .pi / 4 + Float(k) * 0.0065, target: SIMD3(Float(k) * 0.011, 0, 0.35))
            r.updateCascades()
            sizes.insert(Int((simd_distance(texel(SIMD3(1, 0, 0)), texel(.zero)) * 1000).rounded()))
            let t = texel(SIMD3(0.3, 0.05, -0.2)), frac = t - t.rounded(.down)
            guard let f0 = first else { first = frac; continue }
            let d = abs(frac - f0)
            worst = max(worst, min(d.x, 1 - d.x), min(d.y, 1 - d.y))
        }
        print("sun box: texel drift \(worst), sizes \(sizes)")
        XCTAssertEqual(sizes.count, 1, "the map's scale never changes at one zoom")
        XCTAssertLessThan(worst, 0.05)
    }

    func testOtherCamerasTakeTheCascades() {
        XCTAssertNil(box.ball(for: above(pitch: 2)), "along the ground")
        var perspective = above(); perspective.projection = .perspective
        XCTAssertNil(box.ball(for: perspective))
    }

    func testOneMapDrawsTheCascadesShadowsAndGivesThemBack() throws {
        let r = try stage(above())
        let cascades = try XCTUnwrap(r.renderHeadless(frames: 4))
        XCTAssertFalse(r.sunShadowBoxInUse)
        r.shadowsEnabled = false
        let unshadowed = try XCTUnwrap(r.renderHeadless(frames: 4))
        r.shadowsEnabled = true
        r.sunShadowBox = box
        let one = try XCTUnwrap(r.renderHeadless(frames: 4))
        XCTAssertTrue(r.sunShadowBoxInUse)
        XCTAssertEqual(r.shd.shadowMap.arrayLength, 1)
        XCTAssertEqual(r.shd.shadowMap.width, r.sunShadowBoxResolution)
        let shadow = difference(cascades, unshadowed), off = difference(cascades, one)
        print("sun box: shadows change \(shadow), one map against the cascades \(off)")
        XCTAssertGreaterThan(shadow, 1)
        XCTAssertLessThan(off, shadow / 10, "the same shadows")

        r.camera.projection = .perspective                       // a shot along the board: three maps again
        _ = try XCTUnwrap(r.renderHeadless(frames: 2))
        XCTAssertFalse(r.sunShadowBoxInUse)
        XCTAssertEqual(r.shd.shadowMap.arrayLength, IlluminatoramaRenderer.cascadeCount)
        r.camera.projection = .orthographic(halfHeight: 2)
        r.sunShadowBox = nil
        let again = try XCTUnwrap(r.renderHeadless(frames: 4))
        XCTAssertLessThan(difference(cascades, again), 0.05, "the cascades came back")
    }
}

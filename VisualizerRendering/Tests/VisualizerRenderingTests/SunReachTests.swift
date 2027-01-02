import XCTest
import simd
@testable import VisualizerRendering

/// Casters the one sun map leaves out (`IlluminatoramaSunReach`): only those whose shadow cannot come into the picture, so the picture
/// is the same to the byte; the kernel and its CPU twin agree; a map is not kept for a camera it was not drawn for.
@MainActor
final class SunReachTests: XCTestCase {
    private let box = IlluminatoramaSunShadowBox(lo: SIMD3(-20, -0.5, -20), hi: SIMD3(20, 3, 20))
    private let sun = simd_normalize(SIMD3<Float>(-0.45, 0.6, 0.35))

    private func above(yaw: Float = 0.6, target: SIMD3<Float> = .zero, half: Float = 2) -> IlluminatoramaCamera {
        let p = Float(34) * .pi / 180
        let back = SIMD3(sinf(yaw) * cosf(p), sinf(p), cosf(yaw) * cosf(p))
        return IlluminatoramaCamera(position: target + back * 40, target: target, up: SIMD3(0, 1, 0), fovYRadians: 0.5, aspect: 1,
                                    zNear: 10, zFar: 70, projection: .orthographic(halfHeight: half))
    }

    /// A 40 x 40 field of posts of many heights, in rows that share a mesh (so groups are long runs), on a floor.
    private func stage(_ camera: IlluminatoramaCamera) throws -> IlluminatoramaRenderer {
        let r = try IlluminatoramaRenderer(engine: .shared, width: 320, height: 320, camera: camera, internalRenderScale: 1)
        let kinds = (0..<8).map { IlluminatoramaRenderer.MeshKind.custom("post\($0)") }
        for k in kinds + [.box] { r.setMesh(k, IlluminatoramaMesh.unitBox(device: r.device)) }
        var list = [IlluminatoramaRenderer.InstanceRef(meshKind: .box, data: .init(modelMatrix: simd_float4x4(diagonal: SIMD4(40, 0.02, 40, 1))))]
        for z in 0..<40 { for x in 0..<40 {
            let h = 0.3 + Float((x * 7 + z * 13) % 9) * 0.3
            var m = simd_float4x4(diagonal: SIMD4(0.35, h, 0.35, 1))
            m.columns.3 = SIMD4(Float(x) - 19.5, h / 2, Float(z) - 19.5, 1)
            list.append(.init(meshKind: kinds[z % 8], data: .init(modelMatrix: m)))
        } }
        r.instances = list
        r.directionalLightDirection = sun
        r.directionalLightColor = SIMD3(repeating: 3)
        r.shadowsEnabled = true
        r.sharedTAAOverride = false
        r.autoExposureEnabled = false
        r.exposure = 0.5
        r.shadowMaxDistance = 70
        r.sunShadowBox = box
        return r
    }

    func testThePictureIsTheSameToTheByteWithFarFewerCasters() throws {
        let r = try stage(above())
        try XCTSkipUnless(r.gpuShadowDrawsEnabled, "no indirect command buffers")
        for (yaw, half, target) in [(0.6, 2, SIMD3<Float>(0, 0, 0)), (2.4, 3, SIMD3(6, 0, -4)), (4.1, 5, SIMD3(-8, 0, 9)), (5.5, 1, SIMD3(15, 0, 15))] as [(Float, Float, SIMD3<Float>)] {
            r.camera = above(yaw: yaw, target: target, half: half)
            r.sunReachCullEnabled = false
            let all = try XCTUnwrap(r.renderHeadless(frames: 3))
            r.sunReachCullEnabled = true
            let few = try XCTUnwrap(r.renderHeadless(frames: 3))
            XCTAssertTrue(all.bytes == few.bytes, "yaw \(yaw), half \(half)")
            let c = try XCTUnwrap(r.sunReachCensus())
            print("sun reach: half \(half): triangles \(c.triangles) -> \(c.trianglesDrawn)")
            XCTAssertLessThan(c.trianglesDrawn, c.triangles * 2 / 3)
            r.shadowsEnabled = false
            let none = try XCTUnwrap(r.renderHeadless(frames: 3))
            r.shadowsEnabled = true
            XCTAssertFalse(none.bytes == few.bytes, "there are shadows to lose")
        }
    }

    func testTheKernelDrawsWhatItsTwinSays() throws {
        let r = try stage(above())
        try XCTSkipUnless(r.gpuShadowDrawsEnabled, "no indirect command buffers")
        r.taaEnabled = false
        for k in 0..<6 {
            r.camera = above(yaw: Float(k), target: SIMD3(Float(k) * 2 - 5, 0, 3 - Float(k)), half: 1 + Float(k))
            let before = r.visibilityCullStats
            _ = try XCTUnwrap(r.renderHeadless(frames: 1))
            r.foldGPUShadowStats()
            let c = try XCTUnwrap(r.sunReachCensus())
            XCTAssertEqual(r.visibilityCullStats.cascadeDrawn - before.cascadeDrawn, c.groupsDrawn)
            XCTAssertEqual(r.visibilityCullStats.cascadeCulled - before.cascadeCulled, c.groups - c.groupsDrawn)
        }
    }

    /// An eye among the posts, looking along a row: the sun's cascades, each with its own casters.
    private func among(yaw: Float, at: SIMD3<Float>) -> IlluminatoramaCamera {
        IlluminatoramaCamera(position: at, target: at + SIMD3(sinf(yaw), -0.05, cosf(yaw)), up: SIMD3(0, 1, 0), fovYRadians: 0.9, aspect: 1, zNear: 0.05, zFar: 60)
    }

    func testTheCascadesDrawFarFewerCastersForTheSamePicture() throws {
        let r = try stage(among(yaw: 0, at: .zero))
        try XCTSkipUnless(r.gpuShadowDrawsEnabled, "no indirect command buffers")
        for (yaw, at) in [(0.1, SIMD3<Float>(0, 0.6, -15)), (1.9, SIMD3(-12, 1.5, 3)), (3.3, SIMD3(7, 0.4, 12)), (4.8, SIMD3(0, 2.5, 0))] as [(Float, SIMD3<Float>)] {
            r.camera = among(yaw: yaw, at: at)
            r.taaEnabled = false
            r.sunReachCullEnabled = false
            let all = try XCTUnwrap(r.renderHeadless(frames: 3))
            r.sunReachCullEnabled = true
            _ = try XCTUnwrap(r.renderHeadless(frames: 1))
            let before = r.visibilityCullStats
            r.camera = among(yaw: yaw + 0.01, at: at); _ = r.renderHeadless(frames: 1)          // every map is drawn again
            r.foldGPUShadowStats()
            let sums = try (0..<r.sunShadowCascadeCount).map { try XCTUnwrap(r.sunReachCensus(map: $0)) }
            XCTAssertEqual(r.visibilityCullStats.cascadeDrawn - before.cascadeDrawn, sums.reduce(0) { $0 + $1.groupsDrawn }, "the kernel and its twin")
            r.camera = among(yaw: yaw, at: at)
            let few = try XCTUnwrap(r.renderHeadless(frames: 3))
            XCTAssertFalse(r.sunShadowBoxInUse)
            XCTAssertTrue(all.bytes == few.bytes, "yaw \(yaw)")
            print("sun reach, cascades, yaw \(yaw): " + sums.map { "\($0.triangles) -> \($0.trianglesDrawn)" }.joined(separator: ", "))
            XCTAssertLessThan(sums.reduce(0) { $0 + $1.trianglesDrawn }, sums.reduce(0) { $0 + $1.triangles } * 2 / 3)
            r.shadowsEnabled = false
            let none = try XCTUnwrap(r.renderHeadless(frames: 3))
            r.shadowsEnabled = true
            XCTAssertFalse(none.bytes == few.bytes, "there are shadows to lose")
        }
    }

    /// With the temporal jitter off, a map whose matrix held is kept. Zoomed or turned a little, the matrix may hold while other casters matter.
    func testAMapIsNotKeptForAnotherPicture() throws {
        let r = try stage(above())
        r.taaEnabled = false
        for k in 0..<8 {
            r.camera = above(yaw: 0.6 + Float(k) * 0.7, half: 2 + Float(k % 2) * 0.01)
            let kept = try XCTUnwrap(r.renderHeadless(frames: 1))
            let fresh = try stage(r.camera)
            fresh.taaEnabled = false
            fresh.sunReachCullEnabled = false
            XCTAssertTrue(try XCTUnwrap(fresh.renderHeadless(frames: 1)).bytes == kept.bytes, "turn \(k)")
        }
    }

    func testEveryCasterOfAPointInViewReaches() throws {
        let cam = above(half: 3), reach = try XCTUnwrap(IlluminatoramaSunReach(viewProjection: cam.projectionMatrix * cam.viewMatrix, toSun: sun, floor: -0.5, margin: 0))
        let inverse = (cam.projectionMatrix * cam.viewMatrix).inverse
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<20_000 {
            let a = inverse * SIMD4(Float.random(in: -1...1, using: &rng), Float.random(in: -1...1, using: &rng), 0, 1)
            let dir = simd_normalize(cam.target - cam.position), from = SIMD3(a.x, a.y, a.z) / a.w
            let p = from + dir * ((Float.random(in: -0.5...3, using: &rng) - from.y) / dir.y)        // a point the camera sees
            let radius = Float.random(in: 0.01...2, using: &rng), caster = p + sun * Float.random(in: 0...12, using: &rng)
            XCTAssertTrue(reach.reaches(SIMD4(caster + SIMD3(0, radius * 0.99, 0), radius)), "a caster on that point's way to the sun")
        }
        XCTAssertNil(IlluminatoramaSunReach(viewProjection: cam.projectionMatrix * cam.viewMatrix, toSun: SIMD3(1, 0.01, 0), floor: 0, margin: 0), "a setting sun")
    }
}

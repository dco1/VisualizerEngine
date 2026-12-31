import XCTest
import Metal
import simd
@testable import VisualizerRendering

/// Daydream DH-2039 — a kept sun map must cover every place the lighting reads it from, for as long as it is kept, and is kept
/// for much longer while the camera turns on the spot, now that the view's own shape is asked and not the ball round it.
@MainActor
final class SunMapHoldTests: XCTestCase {
    private struct Move { var name: String; var camera: (Int) -> IlluminatoramaCamera }

    private static func look(from p: SIMD3<Float>, at t: SIMD3<Float>, fov: Float = 0.65, shift: SIMD2<Float> = .zero) -> IlluminatoramaCamera {
        var c = IlluminatoramaCamera(position: p, target: t, up: SIMD3(0, 1, 0), fovYRadians: fov, aspect: 16.0 / 9, zNear: 0.05, zFar: 2000)
        c.lensShift = shift
        return c
    }

    private static let moves: [Move] = [
        Move(name: "circling the street") { k in
            let a = Float(k) * 0.01; return look(from: SIMD3(37 * cos(a), 8.3, 37 * sin(a)), at: .zero)
        },
        Move(name: "a quick drag close by") { k in
            let a = Float(k) * 0.024; return look(from: SIMD3(12 * cos(a), 5, 12 * sin(a)), at: SIMD3(0, 1, 0), shift: SIMD2(0.1, -0.2))
        },
        Move(name: "looking round a room") { k in
            let a = Float(k) * 0.01; return look(from: SIMD3(1, 1.6, 2), at: SIMD3(1 + cos(a), 1.5, 2 + sin(a)))
        },
        Move(name: "walking") { k in look(from: SIMD3(Float(k) * 0.05, 1.6, 0), at: SIMD3(Float(k) * 0.05 + 3, 1.5, 1)) },
        Move(name: "turning back") { k in
            let a = 0.6 * sin(Float(k) * 0.05); return look(from: SIMD3(30 * cos(a), 9, 30 * sin(a)), at: .zero)
        },
    ]
    private static let suns = [SIMD3<Float>(0.4, 0.8, 0.3), SIMD3(0.9, 0.15, -0.3), SIMD3(0.05, 1, 0.02), SIMD3(-0.5, 0.45, 0.6)].map(simd_normalize)

    /// Maps drawn in 240 frames, and the furthest any place read stood outside its map (in map halves; negative = inside).
    private func run(_ move: Move, sun: SIMD3<Float>, wholeView: Bool) throws -> (drawn: Int, outside: Float, coarse: Float) {
        let r = try IlluminatoramaRenderer(engine: .shared, width: 160, height: 90, camera: move.camera(0), internalRenderScale: 1)
        r.sharedTAAOverride = false; r.taaEnabled = false
        r.shadowMaxDistance = 200; r.directionalLightDirection = sun
        r.sunCascadeTurnFrames = 48; r.sunNearCascadeTurnMargin = 1.0 / 32; r.sunCascadeTurnLeads = true
        r.sunCascadeHoldsWholeView = wholeView
        var drawn = 0, outside = -Float.infinity, coarse: Float = 0, texels: [Float] = [0, 0, 0]
        var rng = SystemRandomNumberGenerator()
        for k in 0..<240 {
            let cam = move.camera(k); r.camera = cam
            let before = r.shd.cascadeVPs
            r.updateCascades()
            for c in 0..<3 where r.shd.cascadeVPs[c] != before[c] { drawn += 1 }
            for c in 0..<3 {
                let t = 1 / simd_length(SIMD3(r.shd.cascadeVPs[c].columns.0.x, r.shd.cascadeVPs[c].columns.1.x, r.shd.cascadeVPs[c].columns.2.x))
                if k == 0 { texels[c] = t } else { coarse = max(coarse, t / texels[c]) }
            }
            // Places all over the picture, at every depth, read as the lighting reads them: their own map, and the next in the fade.
            let splits = r.shd.cascadeSplitsView, inv = cam.viewMatrix.inverse
            for i in 0..<240 {
                let x: Float = i < 80 ? (i & 1 == 0 ? -1 : 1) : .random(in: -1...1, using: &rng), y: Float = i < 80 ? (i & 2 == 0 ? -1 : 1) : .random(in: -1...1, using: &rng)
                let d = pow(Float.random(in: 0...1, using: &rng), 2) * splits.z
                let c = d < splits.x ? 0 : (d < splits.y ? 1 : 2)
                let h = cam.halfExtents(atViewDistance: d), m = cam.frustumCenter(atViewDistance: d)
                let p = inv * SIMD4(m.right + x * h.width, m.up + y * h.height, -d, 1)
                var read = [c]
                if c < 2 {
                    let near: Float = c == 0 ? 0 : splits.x, far = splits[c]
                    if d > far - (far - near) * 0.30 { read.append(c + 1) }
                }
                for q in read {
                    let n = r.shd.cascadeVPs[q] * p
                    outside = max(outside, abs(n.x) - 1, abs(n.y) - 1, -n.z, n.z - 1)
                }
            }
        }
        return (drawn, outside, coarse)
    }

    func testAKeptMapCoversEverythingReadFromItAndIsKeptLonger() throws {
        var was = 0, now = 0
        for m in Self.moves { for sun in Self.suns {
            let old = try run(m, sun: sun, wholeView: false), new = try run(m, sun: sun, wholeView: true)
            print("\(m.name), sun \(sun): maps drawn in 240 frames \(old.drawn) -> \(new.drawn) · furthest place read, map halves outside: \(old.outside) -> \(new.outside)")
            XCTAssertLessThanOrEqual(new.outside, 1e-4, "\(m.name), sun \(sun): read outside its map")
            XCTAssertLessThanOrEqual(new.drawn, old.drawn + 1, "\(m.name), sun \(sun): drawn more often")
            XCTAssertLessThanOrEqual(new.coarse, 1.01, "\(m.name): a map's texels grew")
            was += old.drawn; now += new.drawn
            if m.name == "looking round a room" { XCTAssertLessThan(new.drawn, old.drawn / 3, "turning on the spot keeps a map its whole turn") }
            else { XCTAssertGreaterThanOrEqual(new.drawn, old.drawn - 3, "\(m.name): a moving camera's maps are as fresh as ever") }
        } }
        print("ALL: \(was) -> \(now)")
    }

    func testASliceIsGivenTheMostWayToGo() throws {
        var box = SunSliceBox(); box.add(SIMD3(-2, -1, 0)); box.add(SIMD3(2, 1, 1))
        // Half sizes 2, 1, 0.5 in a map of 4: 2, 3 and 3.5 to spare on a side, nine tenths of it used.
        let l = try XCTUnwrap(box.lead(SIMD3(0.1, 0, 0), radius: 4, guardTexels: 0, mapWidth: 4096))
        XCTAssertEqual(l.travel, 3.6, accuracy: 1e-4)
        XCTAssertEqual(l.center.x, 1.8, accuracy: 1e-4); XCTAssertEqual(l.center.y, 0, accuracy: 1e-4)
        XCTAssertEqual(box.room(at: l.center, radius: 4, guardTexels: 0, mapWidth: 4096), 0.2, accuracy: 1e-4)
        XCTAssertNil(box.lead(SIMD3(0.1, 0, 0), radius: 2, guardTexels: 0, mapWidth: 4096), "no room, no lead")
    }

    /// A tree that changes level of detail redraws its part of the maps that hold it, and nothing else does.
    func testATreeThatChangesDetailRedrawsItsPartOfAKeptMap() throws {
        let r = try IlluminatoramaRenderer(engine: .shared, width: 160, height: 90,
                                           camera: Self.look(from: SIMD3(30, 9, 0), at: .zero), internalRenderScale: 1)
        r.sharedTAAOverride = false; r.taaEnabled = false
        r.shadowMaxDistance = 200; r.directionalLightDirection = Self.suns[0]
        r.sunCascadeTurnFrames = 48; r.sunNearCascadeTurnMargin = 1.0 / 32
        r.updateCascades(); _ = r.sunCascadePlans()
        for c in 0..<3 { r.shd.lastCascadeVPs[c] = r.shd.cascadeVPs[c] }      // as an encoded frame leaves them
        func plans() -> [IlluminatoramaRenderer.CascadePlan] { r.updateCascades(); return r.sunCascadePlans() }
        XCTAssertEqual(plans(), [.reuse, .reuse, .reuse])

        r.noteSunCasterDetailChange(center: .zero, radius: 3)
        XCTAssertFalse(r.shd.cascadeDetailChange[1].bounds.isEmpty && r.shd.cascadeDetailChange[2].bounds.isEmpty)
        XCTAssertTrue(r.shd.cascadeDetailChange[0].bounds.isEmpty || r.shd.cascadeSplitsView.x > 20, "30 m off is not the near map's")
        XCTAssertTrue(plans().contains { $0 != .reuse }, "a tree in view")
        XCTAssertEqual(plans(), [.reuse, .reuse, .reuse], "told once, redrawn once")

        // The host culls to the part, and the pass draws that same part.
        r.noteSunCasterDetailChange(center: .zero, radius: 3); r.updateCascades()
        let views = r.shadowViewsThisFrame(), taken = r.takeSunCascadePlans()
        XCTAssertTrue(taken.contains { if case .region = $0 { return true }; return false }, "a tree 3 m round is a part of a map: \(r.sunCascadeLastVerdicts)")
        for c in 0..<3 {
            let listed = views.first { $0.view == .cascade(c) }?.viewProjection
            if taken[c] == .reuse { XCTAssertNil(listed, "map \(c) is kept: nothing is cut for it (DH-2139)"); continue }
            guard case .region = taken[c] else { XCTAssertEqual(listed, r.shd.cascadeVPs[c]); continue }
            let v = try XCTUnwrap(listed, "map \(c) is drawn again in part"), clip = IlluminatoramaClipVolume(v)
            var tree = IlluminatoramaCullBounds.empty, other = IlluminatoramaCullBounds.empty
            tree.formUnion(center: .zero, radius: 3); other.formUnion(center: SIMD3(0, 0, 14), radius: 3)
            XCTAssertFalse(clip.excludes(tree)); XCTAssertTrue(clip.excludes(other), "map \(c): its neighbour is left out")
        }
        XCTAssertEqual(r.shadowViewsThisFrame()[1].viewProjection, r.shd.cascadeVPs[1], "asked outside a frame, nothing is decided")
    }
}

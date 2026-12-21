import XCTest
import simd
@testable import VisualizerRendering

/// DH-1973 — the octahedral impostor's grid and card fit (CPU; the GPU bake + draw are proven in the
/// host's GPU tests, where the metallib exists).
final class OctahedralImpostorTests: XCTestCase {
    typealias OI = IlluminatoramaOctahedralImpostor

    func testHemiOctahedralRoundTrip() {
        for k in 0 ..< 500 {
            let a = Float(k) * 2.399963, y = Float(k % 50) / 49
            let d = simd_normalize(SIMD3(cos(a) * (1 - y * y).squareRoot(), y, sin(a) * (1 - y * y).squareRoot()))
            let back = OI.hemiDecode(OI.hemiEncode(d))
            XCTAssertLessThan(simd_distance(back, d), 1e-4, "direction \(d)")
        }
        // Straight down the middle is straight up; a corner is the horizon.
        XCTAssertEqual(OI.hemiDecode(SIMD2(0.5, 0.5)).y, 1, accuracy: 1e-6)
        XCTAssertEqual(OI.hemiDecode(SIMD2(0, 0)).y, 0, accuracy: 1e-6)
    }

    func testBlendPicksThreeFramesDominantFirst() {
        let grid = 8
        for k in 0 ..< 300 {
            let a = Float(k) * 0.731, y = Float(k % 30) / 29
            let d = simd_normalize(SIMD3(cos(a), y * 2, sin(a)))
            let (ids, w) = OI.blend(d, grid: grid)
            XCTAssertEqual(w.reduce(0, +), 1, accuracy: 1e-5)
            XCTAssertTrue(w.allSatisfy { $0 >= -1e-6 })
            XCTAssertGreaterThanOrEqual(w[0], w[1]); XCTAssertGreaterThanOrEqual(w[0], w[2])
            XCTAssertTrue(ids.allSatisfy { (0 ..< grid * grid).contains($0) })
            // The dominant frame is the nearest of the three.
            let dots = ids.map { simd_dot(OI.frameDirection(i: $0 % grid, j: $0 / grid, grid: grid), d) }
            XCTAssertGreaterThanOrEqual(dots[0] + 0.12, dots.max()!, "dominant frame is near the view")
        }
        // Looking from exactly a frame's direction gives that frame alone.
        let f = OI.frameDirection(i: 3, j: 5, grid: grid)
        let (ids, w) = OI.blend(f, grid: grid)
        XCTAssertEqual(ids[0], 5 * grid + 3); XCTAssertEqual(w[0], 1, accuracy: 1e-4)
    }

    func testFrameBasisIsOrthonormalAndFacesTheCamera() {
        for j in 0 ..< 8 { for i in 0 ..< 8 {
            let b = OI.basis(OI.frameDirection(i: i, j: j, grid: 8))
            XCTAssertEqual(simd_dot(b.right, b.up), 0, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(b.right, b.d), 0, accuracy: 1e-5)
            XCTAssertEqual(simd_length(b.up), 1, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(simd_cross(b.right, b.up), b.d), 1, accuracy: 1e-4, "right-handed, d toward the camera")
        } }
    }

    /// The fitted card (K = 5: three triangles) encloses the silhouette it was fitted to, and is not
    /// much larger than it.
    func testEnclosingPentagonContainsTheHullAndStaysTight() {
        var pts: [SIMD2<Float>] = []
        for k in 0 ..< 400 {   // a crown: a squashed disc on a trunk
            let a = Float(k) * 0.1
            pts.append(SIMD2(cos(a) * 0.8, 0.25 + sin(a) * 0.6))
        }
        pts += [SIMD2(-0.05, -0.9), SIMD2(0.05, -0.9)]
        let hull = OI.Chain.convexHull(pts)
        let card = OI.Chain.enclose(hull, k: 5)
        XCTAssertEqual(card.count, 5)
        func inside(_ p: SIMD2<Float>, _ poly: [SIMD2<Float>]) -> Bool {
            (0 ..< poly.count).allSatisfy { i in
                let a = poly[i], b = poly[(i + 1) % poly.count]
                return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) >= -1e-4
            }
        }
        XCTAssertTrue(pts.allSatisfy { inside($0, card) }, "every silhouette point inside the card")
        func area(_ p: [SIMD2<Float>]) -> Float {
            abs((0 ..< p.count).reduce(Float(0)) { $0 + p[$1].x * p[($1 + 1) % p.count].y - p[($1 + 1) % p.count].x * p[$1].y }) / 2
        }
        let ratio = area(card) / area(hull)
        XCTAssertLessThan(ratio, 1.35, "card area / silhouette hull area = \(ratio)")
        let grown = OI.Chain.offset(card, by: 0.05)
        XCTAssertTrue(card.allSatisfy { inside($0, grown) })
    }

    func testParamsMatchTheShaderLayout() {
        XCTAssertEqual(MemoryLayout<OI.Params>.stride, 64)
        XCTAssertEqual(MemoryLayout<OI.Params>.offset(of: \.grid), 32)
        XCTAssertEqual(MemoryLayout<OI.Params>.offset(of: \.cutoff), 48)
    }
}

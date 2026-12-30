import XCTest
import simd
@testable import VisualizerRendering

/// Daydream DH-2134 — the ellipsoid a crown's leaves are read as.
final class LeafCrownTests: XCTestCase {
    /// Small triangles spread evenly through a known ellipsoid give back its centre, radii and density.
    func testCrownFitsTheLeavesItWasMadeOf() throws {
        let centre = SIMD3<Float>(1, 5, -2), across: Float = 3, up: Float = 2, e: Float = 0.1
        var p: [SIMD3<Float>] = [], idx: [UInt32] = []
        var seed: UInt64 = 7
        func u() -> Float { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return Float(seed >> 40) / Float(1 << 24) * 2 - 1 }
        while idx.count < 3 * 20_000 {
            let q = SIMD3(u(), u(), u())
            guard simd_length_squared(q) < 1 else { continue }
            let c = centre + q * SIMD3(across, up, across)
            for d in [SIMD3<Float>(0, 0, 0), SIMD3(e, 0, 0), SIMD3(0, 0, e)] { idx.append(UInt32(p.count)); p.append(c + d) }
        }
        let crown = try XCTUnwrap(IlluminatoramaLeafCrown(positions: p, indices: idx))
        XCTAssertLessThan(simd_distance(crown.center, centre), 0.1)
        XCTAssertEqual(crown.radii.x, across, accuracy: 0.06)
        XCTAssertEqual(crown.radii.y, up, accuracy: 0.05)
        let area = Float(20_000) * 0.5 * e * e
        XCTAssertEqual(crown.density, 0.5 * area / (4 / 3 * .pi * across * across * up), accuracy: 0.05 * crown.density)
        XCTAssertNil(IlluminatoramaLeafCrown(positions: [], indices: []))
    }
}

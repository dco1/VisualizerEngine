import XCTest
import simd
@testable import Signack

/// A card's simpler form (Daydream DH-2093): the first step down swaps it in and drops no card; later steps thin those.
final class SignackFlatFormTests: XCTestCase {
    func testTheFirstStepSwapsFormsAndKeepsEveryCard() {
        var p: [SIMD3<Float>] = [], idx: [UInt32] = [], atoms: [UInt32] = [], cards: [SignackCard] = [], flat: [UInt32: [SIMD3<UInt32>]] = [:]
        let n = 1200
        for c in 0..<n {
            let o = SIMD3(Float(c % 12), Float(c / 12 % 10), Float(c / 120)) * 0.3, b = UInt32(p.count)
            // A 0.1 m square as a fan of four about its middle.
            p += [SIMD3(0.05, 0.05, 0), SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0.1, 0.1, 0), SIMD3(0, 0.1, 0)].map { $0 + o }
            for k in 0..<4 { idx += [b, b + 1 + UInt32(k), b + 1 + UInt32((k + 1) % 4)]; atoms.append(UInt32(c)) }
            cards.append(SignackCard(firstTriangle: 4 * c, triangleCount: 4, centroid: o + SIMD3(0.05, 0.05, 0), normal: SIMD3(0, 0, 1), area: 0.01))
            flat[UInt32(c)] = [SIMD3(b + 1, b + 2, b + 3), SIMD3(b + 1, b + 3, b + 4)]
        }
        let h = SignackHierarchyBuilder().build(positions: p, indices: idx, atoms: atoms,
                                                simplifier: SignackCardSimplifier(cards: cards, seed: 3, flat: flat, flatError: 0.02))
        XCTAssertEqual(h.triangleCount(level: 0), 4 * n)
        XCTAssertEqual(h.triangleCount(level: 1), 2 * n, "every card is still there, in two triangles")
        let one = h.flatten(SignackSelection.cut(h, tolerance: 0.0201))
        XCTAssertEqual(Set(one.map { $0 / 5 }).count, n)
        XCTAssertEqual(h.triangleCount(SignackSelection.cut(h, tolerance: 0.0199)), 4 * n)
        XCTAssertGreaterThan(h.levelCount, 2)
        XCTAssertLessThan(h.triangleCount(level: 2), 2 * n, "the next step thins them")
    }
}

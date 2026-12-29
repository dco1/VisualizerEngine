import XCTest
@testable import VisualizerRendering

/// Daydream DH-2116 — which leaf groups are drawn once instead of twice.
final class LeafPassChoiceTests: XCTestCase {
    func testAHiddenCrownIsDrawnOnceAndAVisibleOneKeepsItsPrepass() {
        XCTAssertTrue(IlluminatoramaRenderer.drawsLeavesOnce(was: false, pixels: 0, triangles: 365_000, limit: 0.1))
        XCTAssertFalse(IlluminatoramaRenderer.drawsLeavesOnce(was: true, pixels: 6_600_000, triangles: 1_464_000, limit: 0.1))
    }
    func testAGroupOnTheLineStaysWhereItIs() {
        for was in [true, false] {
            XCTAssertEqual(IlluminatoramaRenderer.drawsLeavesOnce(was: was, pixels: 1_000, triangles: 10_000, limit: 0.1), was)
        }
    }
    func testZeroTurnsItOff() {
        XCTAssertFalse(IlluminatoramaRenderer.drawsLeavesOnce(was: true, pixels: 0, triangles: 1_000, limit: 0))
    }
}

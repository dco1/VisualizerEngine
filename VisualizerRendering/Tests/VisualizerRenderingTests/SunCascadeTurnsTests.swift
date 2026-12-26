import XCTest
@testable import VisualizerRendering

/// Daydream DH-2039 — kept sun maps that run out of room together are redrawn on frames of their own.
final class SunCascadeTurnsTests: XCTestCase {
    private func pick(_ d: [Int?]) -> Int? { IlluminatoramaRenderer.cascadeToRedrawEarly(d) }

    func testWaitsWhileTheDeadlinesLeaveRoom() {
        XCTAssertNil(pick([nil, nil, nil]))
        XCTAssertNil(pick([0, nil, nil]), "one map alone is redrawn when it runs out, not before")
        XCTAssertNil(pick([5, 5, 40]))
        XCTAssertNil(pick([0, 9, 9]))
    }

    /// Whatever the deadlines, no frame draws two maps, and no map is drawn after its deadline.
    func testNeverTwoOnAFrame() {
        for a in 3...12 { for b in 3...12 { for c in 3...12 {
            var left: [Int?] = [a, b, c], early: Int?
            for frame in 0..<20 {
                let drawn = left.indices.filter { left[$0] == 0 || $0 == early }
                XCTAssertLessThanOrEqual(drawn.count, 1, "deadlines \(a) \(b) \(c), frame \(frame)")
                for i in drawn { left[i] = nil }
                left = left.map { $0.map { max(0, $0 - 1) } }
                early = pick(left)
            }
        } } }
    }
}

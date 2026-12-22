import Dispatch
import XCTest
@testable import VisualizerRendering

/// The latency guard (`IlluminatoramaPresentSync.frameCompletedAdaptive`) must judge a frame by the GPU time
/// it does not share with its predecessor. Driven by the raw span, two overlapping 31 ms frames read 38 ms,
/// tripped the 36 ms exit and never came back (Daydream DH-1977 / DH-1982).
final class IlluminatoramaLatencyGuardTests: XCTestCase {
    /// `own` ms of work per frame, each frame's clock starting `overlap` ms before its predecessor ends.
    private func run(_ sync: IlluminatoramaPresentSync, frames: Int, own: Double, overlap: Double,
                     from start: Double = 100) -> Double {
        let sem = DispatchSemaphore(value: 0)
        var end = start
        for i in 0..<frames {
            // The first frame has no predecessor to overlap.
            let s = end - (i == 0 && start == 100 ? 0 : overlap) / 1000, e = end + own / 1000
            sync.frameCompletedAdaptive(gpuMs: (e - s) * 1000, gpuStart: s, gpuEnd: e, semaphore: sem)
            end = e
        }
        for _ in 0..<sync.heldPermits { sem.signal() }
        return end
    }

    func testOverlappingFramesAreJudgedByTheirOwnWork() {
        let sync = IlluminatoramaPresentSync()
        _ = run(sync, frames: 200, own: 31, overlap: 17)          // raw span 48 ms, own work 31 ms
        XCTAssertEqual(sync.lastExclusiveGpuMs, 31, accuracy: 0.01)
        XCTAssertEqual(sync.lastGpuMs, 48, accuracy: 0.01, "hosts still read the raw span")
        XCTAssertEqual(sync.currentDepth, IlluminatoramaRenderer.maxFramesInFlight,
                       "a 31 ms frame is under the 36 ms exit whatever its clock overlapped")
    }

    func testHeavyFramesStillDropToOneInFlightAndComeBack() {
        let sync = IlluminatoramaPresentSync()
        var t = run(sync, frames: 200, own: 200, overlap: 150)
        XCTAssertEqual(sync.currentDepth, 1, "a 200 ms frame must not have a second one queued behind it")
        t = run(sync, frames: 200, own: 20, overlap: 0, from: t)
        XCTAssertEqual(sync.currentDepth, IlluminatoramaRenderer.maxFramesInFlight)
    }

    func testAFrameWithNoClockFallsBackToTheRawSpan() {
        let sync = IlluminatoramaPresentSync()
        let sem = DispatchSemaphore(value: 0)
        sync.frameCompletedAdaptive(gpuMs: 12, semaphore: sem)
        XCTAssertEqual(sync.lastExclusiveGpuMs, 12, accuracy: 0.001)
    }
}

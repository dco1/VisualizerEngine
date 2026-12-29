import XCTest
import simd
import Metal
import VisualizerStill
import AVFoundation
@testable import VisualizerRendering


/// A scene with something in it — an EMPTY scene takes the blank-sky early-out and never produces a real frame.
@MainActor private func stageScene(_ r: IlluminatoramaRenderer) {
    let rig = IlluminatoramaStudio.productShot
    rig.apply(to: r)
    r.setMesh(.box, IlluminatoramaMesh.unitBox(device: r.device))
    r.instances = rig.instances()
}

/// The built-in headless path: no window, render → read back → PNG.
@MainActor
final class IlluminatoramaHeadlessTests: XCTestCase {

    func testHeadlessFrameReadsBackAndWritesPNG() throws {
        let engine = SimEngine.shared
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: engine, width: 128, height: 96, camera: cam)
        stageScene(r)
        let frame = try XCTUnwrap(r.renderHeadless(frames: 2), "headless readback returned nil")
        XCTAssertEqual(frame.width, r.outputTexture.width)
        XCTAssertEqual(frame.height, r.outputTexture.height)
        XCTAssertEqual(frame.bytes.count, frame.width * frame.height * 4)

        let path = NSTemporaryDirectory() + "illuminatorama-headless-\(UUID().uuidString).png"
        defer { try? FileManager.default.removeItem(atPath: path) }
        XCTAssertNotNil(r.renderHeadlessPNG(to: path))
        XCTAssertGreaterThan((try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0, 0)
    }
}

/// `renderStill`: one call, settle + readback, and the renderer is left exactly as found.
@MainActor
final class IlluminatoramaStillTests: XCTestCase {

    /// **Daydream DH-1291 — a frame the GPU aborts is never averaged into a still.** The GPU cannot be made to abort on
    /// demand, so `debugFailNextFrames` reports one frame failed exactly as a `.error` command buffer would. The still
    /// must start over (warm-up / build / accumulation, fresh accumulators) rather than average it, and the picture it
    /// then settles to must be the clean one — up to the jitter phase, which the restart does not rewind.
    func testAFailedFrameRestartsTheStillInsteadOfAveragingIt() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        let opts = IlluminatoramaStillOptions(frames: 6, jitterPixels: 1, outputSize: (160, 120), lockExposure: true)
        let clean = try XCTUnwrap(r.renderStill(opts))
        var rendered = 0
        let restartedStill = try XCTUnwrap(r.renderStill(opts, step: { _ in
            rendered += 1
            if rendered == 3 { r.debugFailNextFrames = 1 }
            return r.render(blocking: true)
        }))
        XCTAssertEqual(rendered, 3 + 6, "the failed third frame must restart the sequence: 3 frames, then all 6 again")
        XCTAssertEqual(r.debugFailNextFrames, 0)
        XCTAssertFalse(r.lastFrameFailed, "the frame the still ended on was a good one")
        XCTAssertGreaterThanOrEqual(r.failedFrameCount, 1)
        let a = clean.frame.bytes, b = restartedStill.frame.bytes
        XCTAssertEqual(a.count, b.count)
        var sum = 0.0
        for i in a.indices { sum += Double(abs(Int(a[i]) - Int(b[i]))) }
        XCTAssertLessThan(sum / Double(max(a.count, 1)), 1.0, "the restarted still settles to the clean picture (mean |Δ| in codes)")

        // The budget: a still that keeps failing finishes on what it has rather than never.
        var n = 0
        let stubborn = r.renderStill(opts, step: { _ in n += 1; r.debugFailNextFrames = 1; return r.render(blocking: true) })
        XCTAssertNotNil(stubborn)
        XCTAssertEqual(n, IlluminatoramaStillSession.maxFailedFrameRestarts + 6,
                       "each restart costs one failed frame, then the last pass runs to the end")
        r.debugFailNextFrames = 0
    }

    func testStillDoesNotPathTraceItsWarmupFrames() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        r.rtPathTracedGI = true
        r.rtSunSoftShadowsEnabled = true
        let session = IlluminatoramaStillSession(r, .init(frames: 2, sunWarmupFrames: 2, cacheBuildFrames: 1))
        var seen: [Bool] = []
        while session.next() != nil { seen.append(r.rtPathTracedGI) }
        XCTAssertEqual(seen, [false, false, true, true, true])
        session.restartAccumulation()
        _ = session.next()
        XCTAssertTrue(r.rtPathTracedGI)
        let bands = r.rtPathFrameBands
        _ = session.restartAfterFailedFrame()
        XCTAssertEqual(r.rtPathFrameBands, IlluminatoramaStillSession.pathBandsAfterFailure,
                       "after an aborted frame the still goes on in short GPU jobs (Daydream DH-2125)")
        _ = session.next()
        session.finish()   // mid warm-up: the dial still comes back
        XCTAssertTrue(r.rtPathTracedGI)
        XCTAssertEqual(r.rtPathFrameBands, bands)
    }

    func testStillSettlesReadsBackAndRestoresTheRenderer() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        let before = (r.outputWidth, r.outputHeight, r.internalRenderScale, r.taaJitterPixels,
                      r.taaHistoryBlend, r.ssaoTemporalBlend, r.autoExposureEnabled)

        var kinds: [IlluminatoramaStillFrame] = []
        let still = try XCTUnwrap(r.renderStill(
            .init(frames: 4, jitterPixels: 1, outputSize: (160, 120), internalScale: 1.5, lockExposure: true),
            step: { kind in kinds.append(kind); return r.render(blocking: true) }))

        XCTAssertEqual(still.frame.width, 160)
        XCTAssertEqual(still.frame.height, 120)
        XCTAssertGreaterThan(Set(stride(from: 0, to: still.frame.bytes.count, by: 4).map { still.frame.bytes[$0] }).count, 2,
                             "the still is a flat colour — nothing was rendered")
        XCTAssertEqual(still.accumulatedFrames, 4)
        XCTAssertEqual(kinds.filter(\.accumulates).count, 4)
        XCTAssertEqual(kinds.last, .accumulate(4))
        XCTAssertEqual(still.internalScale, 1.5)

        let after = (r.outputWidth, r.outputHeight, r.internalRenderScale, r.taaJitterPixels,
                     r.taaHistoryBlend, r.ssaoTemporalBlend, r.autoExposureEnabled)
        XCTAssertEqual("\(before)", "\(after)", "renderStill left the renderer changed: ")
    }
}

/// `renderVideo`: one call writes a playable file with the requested frames, and the host's pose ran per frame.
@MainActor
final class IlluminatoramaVideoTests: XCTestCase {

    func testRenderVideoWritesAPlayableMovWithEveryFrame() async throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        let url = URL(fileURLWithPath: NSTemporaryDirectory() + "illuminatorama-video-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }

        var poses: [Double] = []
        let result = try r.renderVideo(.init(url: url, size: (129, 97), fps: 10, frameCount: 5, still: .init(frames: 2))) { _, t in
            poses.append(t)
        }
        XCTAssertEqual(poses, [0, 0.1, 0.2, 0.3, 0.4])
        XCTAssertEqual(result.width, 128, "odd sizes round down to even")
        XCTAssertEqual(result.height, 96)

        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let size = try await track.load(.naturalSize)
        XCTAssertEqual(Int(size.width), 128)
        let seconds = try await asset.load(.duration).seconds
        XCTAssertEqual(seconds, 0.5, accuracy: 0.05)
        XCTAssertEqual(r.outputWidth, 128, "the renderer is restored to its own size")
    }
}

@MainActor
final class IlluminatoramaStillStreamingTests: XCTestCase {

    func testStreamingStillReportsProgressAndMatchesTheBlockingSequence() async throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        var seen: [Double] = []
        let result = await r.renderStillStreaming(.init(frames: 3, jitterPixels: 1, outputSize: (160, 120)),
                                                  progress: { seen.append($0) })
        let still = try XCTUnwrap(result)
        XCTAssertEqual(still.frame.width, 160)
        XCTAssertEqual(seen.count, 3)
        XCTAssertEqual(seen.last ?? 0, 1, accuracy: 1e-9)
        XCTAssertEqual(seen, seen.sorted())
        XCTAssertEqual(r.outputWidth, 128, "restored")
    }
}

@MainActor
final class IlluminatoramaSweepTests: XCTestCase {

    func testSweepPosesEachShotAndRestoresTheRenderer() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        let halfLife = r.autoExposureHalfLife
        var posed: [Int] = []
        var accumulate: [Int] = []
        let shots = r.renderStillSweep(shots: 3, .init(frames: 2, outputSize: (160, 120)), leadInFrames: 2,
                                       autoExposureHalfLife: 0.02,
                                       step: { kind in if case .accumulate(let k) = kind { accumulate.append(k) }
                                                       return r.render(blocking: true) },
                                       pose: { posed.append($0) })
        XCTAssertEqual(posed, [0, 1, 2])
        XCTAssertEqual(shots.count, 3)
        XCTAssertTrue(shots.allSatisfy { $0.width == 160 && $0.height == 120 })
        // lead-in (2 frames) then 3 shots × accumulate 1,2 — each shot restarts at 1
        XCTAssertEqual(Array(accumulate.suffix(6)), [1, 2, 1, 2, 1, 2])
        XCTAssertEqual(r.autoExposureHalfLife, halfLife)
        XCTAssertEqual(r.outputWidth, 128)
    }
}

final class IlluminatoramaPhotoQualityOptionsTests: XCTestCase {
    func testPhotoQualityOptionsAreTheMeasuredTable() {
        let o = IlluminatoramaStillOptions.photoQuality(canvas: (1280, 720))
        XCTAssertEqual(o.frames, PhotoQuality.settleFrames)
        XCTAssertEqual(o.outputSize?.width, PhotoQuality.targetLongEdge)
        XCTAssertEqual(o.internalScale, PhotoQuality.scale(outputPixels: 3840 * 2160), "scale follows the OUTPUT size")
        XCTAssertEqual(StillAccumulation.blend(frame: 4, floor: 0.01), 0.25)
        XCTAssertEqual(StillAccumulation.blend(frame: 1000, floor: 0.01), 0.01)
    }
}

@MainActor
final class IlluminatoramaAccumulationStepTests: XCTestCase {
    func testStepsWriteTheTemporalKnobs() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 64, height: 48, camera: cam)
        r.applyAccumulation(.average(jitter: 1, frame: 4, floor: 0.01, aoDial: 0.5))
        XCTAssertEqual(r.taaJitterPixels, 1); XCTAssertEqual(r.taaHistoryBlend, 0.25)
        XCTAssertEqual(r.ssaoTemporalBlend, 0.99, accuracy: 1e-6, "AO opens to 1 - floor")
        r.applyAccumulation(.hold(jitter: 1)); XCTAssertEqual(r.taaHistoryBlend, 0)
        r.applyAccumulation(.heldOut); XCTAssertEqual(r.taaJitterPixels, 0); XCTAssertEqual(r.taaHistoryBlend, 1)
        r.applyAccumulation(.fixed(jitter: 0.5, blend: 1.0 / 32)); XCTAssertEqual(r.taaHistoryBlend, 1.0 / 32)
        r.applyAccumulation(.off); XCTAssertEqual(r.taaJitterPixels, 0)
    }
}

@MainActor
final class IlluminatoramaAdaptiveStillDriverTests: XCTestCase {
    func testDriverRunsBatchesPrintsAndReportsAndRestoresTheRenderer() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        let r = try IlluminatoramaRenderer(engine: SimEngine.shared, width: 128, height: 96, camera: cam)
        stageScene(r)
        _ = r.render(blocking: true)
        var budget = AdaptiveStill.Budget()
        budget.framesPerBatch = 2; budget.minBatches = 2; budget.maxBatches = 3; budget.maxSeconds = 60
        var hold: [Bool] = [], restarts = 0, folded: [Int] = [], finished = false
        var hooks = IlluminatoramaAdaptiveStillDriver.Hooks()
        hooks.holdHistory = { hold.append($0) }
        hooks.restartColourAccumulator = { restarts += 1 }
        hooks.batchFolded = { folded.append($0) }
        hooks.finished = { _ in finished = true }
        let scramble = r.aoAccumulationScramble
        let driver = try XCTUnwrap(IlluminatoramaAdaptiveStillDriver(renderer: r, budget: budget, buildFrames: 0, hooks: hooks),
                                   "batch passes unavailable")
        var steps: [IlluminatoramaAdaptiveStillDriver.Step] = []
        while let step = driver.next() { steps.append(step); _ = r.render(blocking: true); driver.rendered(step) }

        XCTAssertTrue(finished)
        XCTAssertNotNil(driver.report)
        XCTAssertEqual(steps.last, .print, "the held mean is printed last")
        XCTAssertEqual(steps.filter { $0 == .accumulate }.count, 2 * driver.run.batches)
        XCTAssertEqual(restarts, driver.run.batches, "the colour accumulator restarts once per batch")
        XCTAssertEqual(folded, Array(0..<driver.run.batches))
        XCTAssertEqual(hold, [true, false], "history held for the print frame only")
        XCTAssertEqual(r.aoAccumulationScramble, scramble, "AO sample stream restored")
    }
}

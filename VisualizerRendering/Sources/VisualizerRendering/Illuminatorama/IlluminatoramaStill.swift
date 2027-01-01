import Foundation
import Metal
import VisualizerCore
import VisualizerStill

// One call to take a STILL: settle the scene to a converged picture and hand back the pixels.
//
//     let still = renderer.renderStill(.init(frames: 32, jitterPixels: 1, outputSize: (3840, 2400),
//                                            internalScale: 2))
//
// The mechanism lives here so every host (Daydream Home's export, Visualizer, a script) gets the
// same sequence; the NUMBERS are the host's — what a still is worth for a given product is a
// measured table (Daydream's `PhotoQuality`), passed in as options. The engine never decides them.
//
// The sequence, and why each step is shaped the way it is:
//   1. enter the still scope — output size, internal (supersample) scale, SVGF, reconstruction
//      filter, optional exposure lock — remembering every value so the scope restores them on
//      EVERY exit path;
//   2. warm-up frames (RT-sun TLAS build) and radiance-cache build frames, run with accumulation
//      OFF (jitter 0, blend 1) so they are held out of every running mean;
//   3. `frames` accumulated frames: sub-pixel jitter, and a CUMULATIVE AVERAGE `1/k` TAA blend
//      (not a fixed EMA — all k frames weigh equally), AO opened to the same floor;
//   4. read the output back.

/// What kind of frame the still is about to render. A host whose own frame step maintains
/// per-frame state (a scene bridge syncing sky and lights) reads this to hold build frames out.
public enum IlluminatoramaStillFrame: Sendable, Equatable {
    /// RT-sun soft-shadow TLAS warm-up — shaded against a structure still being built.
    case warmup
    /// Radiance-cache build frame — a full-walk build that must not be averaged into the picture.
    case cacheBuild
    /// The k-th (1-based) accumulated frame.
    case accumulate(Int)

    public var accumulates: Bool { if case .accumulate = self { return true } else { return false } }
}

public struct IlluminatoramaStillOptions {
    /// Accumulated frames (≥ 1).
    public var frames: Int
    /// Sub-pixel jitter width in internal pixels. 0 ⇒ accumulate identical frames (no supersampling gain).
    public var jitterPixels: Float
    /// Smallest per-frame TAA / AO weight — the resolve kernel's own floor (`clamp(alpha, 0.01, 1)`).
    public var accumulationFloor: Float
    /// Output size to resize to for the still; nil ⇒ keep the renderer's current size.
    public var outputSize: (width: Int, height: Int)?
    /// Internal render scale (supersample); nil ⇒ keep the renderer's.
    public var internalScale: Float?
    /// SVGF à-trous levels for the RT-GI denoise; nil ⇒ leave the denoiser alone.
    public var svgfLevels: Int?
    /// Reconstruction filter for the still; nil ⇒ leave as is.
    public var reconstructionFilter: IlluminatoramaReconstructionFilter?
    /// Pin auto-exposure for the still (a grade with a fixed exposure).
    public var lockExposure: Bool
    /// Frames to warm the RT-sun TLAS with when soft sun shadows are on.
    public var sunWarmupFrames: Int
    /// Cache build frames; nil ⇒ the renderer's own (`rtPathRadianceCacheBuildFrames` when the
    /// path-traced radiance cache is live, else 0).
    public var cacheBuildFrames: Int?

    public init(frames: Int = 32, jitterPixels: Float = 1, accumulationFloor: Float = 0.01,
                outputSize: (width: Int, height: Int)? = nil, internalScale: Float? = nil,
                svgfLevels: Int? = nil, reconstructionFilter: IlluminatoramaReconstructionFilter? = nil,
                lockExposure: Bool = false, sunWarmupFrames: Int = 3, cacheBuildFrames: Int? = nil) {
        self.frames = frames; self.jitterPixels = jitterPixels; self.accumulationFloor = accumulationFloor
        self.outputSize = outputSize; self.internalScale = internalScale; self.svgfLevels = svgfLevels
        self.reconstructionFilter = reconstructionFilter; self.lockExposure = lockExposure
        self.sunWarmupFrames = sunWarmupFrames; self.cacheBuildFrames = cacheBuildFrames
    }
}

/// What a settle did (no pixels). `IlluminatoramaStillResult` adds the readback.
public struct IlluminatoramaStillReport {
    public let warmupFrames: Int
    public let cacheBuildFrames: Int
    public let accumulatedFrames: Int
    public let internalScale: Float
    public let milliseconds: Double
    /// Daydream DH-1291 — how many times the sequence restarted because the GPU aborted one of its frames.
    public var failedFrameRestarts: Int = 0
}

public extension IlluminatoramaStillOptions {
    /// Daydream's measured photo lane (`PhotoQuality`) as options, for any host: 2× supersample capped by the
    /// megapixel budget, 32 jittered frames averaged 1/k, and the 4K long-edge output (`outputSize` nil ⇒
    /// the renderer's current size is used as the canvas). Pass `outputSize` to pin it exactly.
    static func photoQuality(canvas: (width: Int, height: Int),
                             outputSize: (width: Int, height: Int)? = nil) -> IlluminatoramaStillOptions {
        let size = outputSize ?? PhotoQuality.outputSize(canvasWidth: canvas.width, canvasHeight: canvas.height)
        var o = IlluminatoramaStillOptions(
            frames: PhotoQuality.settleFrames, jitterPixels: PhotoQuality.jitterPixels,
            accumulationFloor: PhotoQuality.accumulationFloor,
            outputSize: size,
            internalScale: PhotoQuality.scale(outputPixels: Double(size.width * size.height)))
        o.svgfLevels = 2
        return o
    }
}

public struct IlluminatoramaStillResult {
    public let frame: IlluminatoramaFrame
    public let warmupFrames: Int
    public let cacheBuildFrames: Int
    public let accumulatedFrames: Int
    public let internalScale: Float
    public let milliseconds: Double
}

/// A still in progress. The sequence lives HERE once; `renderStill` (blocking), `renderStillStreaming`
/// (one suspension per frame, with progress) and any host that must interleave its own work between
/// frames (a thumbnail batch, an adaptive driver) are all a three-line loop over `next()`:
///
///     let s = IlluminatoramaStillSession(renderer, options); defer { s.finish() }
///     while let kind = s.next() { /* render ONE frame */ }
///
/// `init` enters the still scope (size, scale, SVGF, filter, exposure lock) and `finish()` restores
/// every value it changed. `next()` applies the per-frame knobs for the frame the caller is about to
/// render and returns what kind it is, or nil when the sequence is complete.
@MainActor
public final class IlluminatoramaStillSession {
    private let r: IlluminatoramaRenderer
    private let o: IlluminatoramaStillOptions
    private let kinds: [IlluminatoramaStillFrame]
    private var index = 0
    private var seeded = false
    /// DH-1291 — restarts taken after a failed frame, and the most a still may take before it settles for what it has.
    public private(set) var failedFrameRestarts = 0
    public static let maxFailedFrameRestarts = 3
    /// DH-2125 — after a failed frame the still is lit in this many short GPU jobs instead of one of a second or two:
    /// about a fifth slower, so only once the GPU has shown that somebody else needs it.
    public static let pathBandsAfterFailure = 8
    private let savedPathBands: Int
    private let t0 = DispatchTime.now().uptimeNanoseconds
    private var finished = false

    private let savedSize: (width: Int, height: Int)
    private let savedScale: Float
    private let savedJitter: Float, savedBlend: Float, savedAO: Float
    private let savedExposure: Bool
    private let savedPathGI: Bool
    private let savedSVGF: (shared: Bool, levels: Int)
    private let savedFilter: IlluminatoramaReconstructionFilter

    public let warmupFrames: Int
    public let cacheBuildFrames: Int
    public let accumulatedFrames: Int
    /// Frames the sequence will render in all — for a progress fraction.
    public var totalFrames: Int { kinds.count }
    /// Frames rendered so far.
    public var framesDone: Int { index }

    public init(_ renderer: IlluminatoramaRenderer, _ options: IlluminatoramaStillOptions) {
        r = renderer; o = options
        savedSize = (renderer.outputWidth, renderer.outputHeight)
        savedScale = renderer.internalRenderScale
        savedJitter = renderer.taaJitterPixels; savedBlend = renderer.taaHistoryBlend
        savedAO = renderer.ssaoTemporalBlend
        savedExposure = renderer.autoExposureEnabled
        savedSVGF = (IlluminatoramaSharedSettings.shared.svgfEnabled, renderer.svgfLevels)
        savedFilter = renderer.reconstructionFilter
        savedPathGI = renderer.rtPathTracedGI
        savedPathBands = renderer.rtPathFrameBands

        if let s = o.outputSize, s.width != r.outputWidth || s.height != r.outputHeight {
            r.resize(width: s.width, height: s.height)
        }
        if let scale = o.internalScale, scale != r.internalRenderScale { r.internalRenderScale = scale }
        r.resetAOAccumulation()
        if o.lockExposure { r.autoExposureEnabled = false }
        if let levels = o.svgfLevels {
            IlluminatoramaSharedSettings.shared.svgfEnabled = true
            r.svgfLevels = levels
        }
        if let f = o.reconstructionFilter { r.reconstructionFilter = f }

        warmupFrames = r.rtSunSoftShadowsEnabled ? max(0, o.sunWarmupFrames) : 0
        cacheBuildFrames = o.cacheBuildFrames
            ?? (r.rtPathTracedGI && r.rtPathRadianceCacheCell > 0 ? max(0, r.rtPathRadianceCacheBuildFrames) : 0)
        accumulatedFrames = max(o.frames, 1)
        kinds = Array(repeating: .warmup, count: warmupFrames)
            + Array(repeating: .cacheBuild, count: cacheBuildFrames)
            + (1...accumulatedFrames).map { .accumulate($0) }
    }

    /// Prepare the renderer for the next frame and say what it is; nil once the sequence is done.
    public func next() -> IlluminatoramaStillFrame? {
        guard index < kinds.count else { return nil }
        let kind = kinds[index]
        let previous = index > 0 ? kinds[index - 1] : nil
        if index == 0 { r.ssu.first = true }   // DH-2169 — the nearest thing that casts a shadow is this view's own
        // A warm-up frame only readies the sun's shadows and its light is thrown away, so it is not path traced
        // (Daydream High export at 1280×657: warm-up 9.4 → 3.0 s, pictures within run-to-run difference).
        r.rtPathTracedGI = kind == .warmup ? false : savedPathGI
        // Daydream DH-2019 — every still draws the SAME random numbers. The sequences ran on from whatever was rendered
        // before, so one view exported twice came out as two pictures: the few cache-build frames' own error sits in
        // every pixel that reads the cache (2 % on a plain wall). The average starts on a multiple of 32, where a
        // Sobol run of 32 frames covers its square evenly. Once per session: a sweep's shots keep their own noise.
        if kind != .warmup, !seeded {
            seeded = true
            r.rts.rtGIProgressiveIndex = 0; r.rts.rtInstFrameSeed = 0; r.pfx.taaFrameIndex = 0
        }
        if case .accumulate(1) = kind, previous == .cacheBuild { r.rts.rtGIProgressiveIndex = (r.rts.rtGIProgressiveIndex + 31) / 32 * 32 }
        switch kind {   // DH-2119
        case .accumulate: r.rts.stillPathFrames = accumulatedFrames
        case .cacheBuild: r.rts.stillPathFrames = r.rtPathScreenNetsInCacheBuild ? cacheBuildFrames : 0
        case .warmup: r.rts.stillPathFrames = 0
        }
        switch kind {
        case .warmup, .cacheBuild:
            // Held out of every accumulator: no jitter, and a blend of 1 so the history is
            // REPLACED by them rather than averaged with them.
            if kind == .cacheBuild, previous != .cacheBuild {
                if previous == .warmup { r.resetRTGIAccumulation() }   // out of the GI running mean
                r.resetRTGIAccumulation()                              // a FRESH cache: never the last still's
            }
            r.applyAccumulation(.heldOut)
        case .accumulate(let k):
            if k == 1 {
                if previous == .cacheBuild { r.resetRTGIAccumulation(keepingRadianceCache: true) }
                else if previous == .warmup { r.resetRTGIAccumulation() }
            }
            // 1/N governs, not the dial's EMA: the AO accumulator opens to the same floor.
            r.applyAccumulation(.average(jitter: o.jitterPixels, frame: k, floor: o.accumulationFloor, aoDial: savedAO))
        }
        index += 1
        return kind
    }

    /// Begin another accumulation run on the SAME scope — a new shot after the host moved the camera. The
    /// next `next()` is accumulate-frame 1 (blend 1, so the new view replaces the history rather than
    /// averaging with the last shot's); warm-up and cache build are not repeated.
    public func restartAccumulation() {
        index = kinds.count - accumulatedFrames
        // The previous frame is now an accumulate frame, so frame 1 takes no build→accumulate transition.
    }

    /// **Daydream DH-1291 — a frame the GPU ABORTED is not averaged in.** Under contention macOS aborts a
    /// command buffer ("Impacting Interactivity"); its targets are partly written, and a still that averaged it
    /// read darker and noisier, not just late (DH-1011's many-lights twins, 2026-10-04). The failed frame may have
    /// corrupted the radiance cache or a running mean as well as the colour, so the WHOLE sequence starts over —
    /// warm-up, cache build, accumulation — with fresh GI and AO accumulators. Returns false once the budget
    /// (`maxFailedFrameRestarts`) is spent, and the still then finishes on what it has rather than never.
    @discardableResult
    public func restartAfterFailedFrame() -> Bool {
        guard failedFrameRestarts < Self.maxFailedFrameRestarts else { return false }
        failedFrameRestarts += 1
        r.rtPathFrameBands = max(r.rtPathFrameBands, Self.pathBandsAfterFailure)
        index = 0
        seeded = false
        r.resetAOAccumulation()
        r.resetRTGIAccumulation()
        return true
    }

    /// Restore everything the still changed. Safe to call twice.
    @discardableResult
    public func finish() -> IlluminatoramaStillReport {
        let report = IlluminatoramaStillReport(
            warmupFrames: warmupFrames, cacheBuildFrames: cacheBuildFrames, accumulatedFrames: accumulatedFrames,
            internalScale: r.internalRenderScale,
            milliseconds: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000,
            failedFrameRestarts: failedFrameRestarts)
        guard !finished else { return report }
        finished = true
        r.taaJitterPixels = savedJitter; r.taaHistoryBlend = savedBlend; r.ssaoTemporalBlend = savedAO
        r.autoExposureEnabled = savedExposure
        r.rtPathTracedGI = savedPathGI
        r.rtPathFrameBands = savedPathBands
        r.rts.stillPathFrames = 0
        IlluminatoramaSharedSettings.shared.svgfEnabled = savedSVGF.shared
        r.svgfLevels = savedSVGF.levels
        r.reconstructionFilter = savedFilter
        if r.internalRenderScale != savedScale { r.internalRenderScale = savedScale }
        if r.outputWidth != savedSize.width || r.outputHeight != savedSize.height {
            r.resize(width: savedSize.width, height: savedSize.height)
        }
        return report
    }
}

public extension IlluminatoramaRenderer {

    /// Write the renderer's temporal knobs for one frame (`StillAccumulation.Step`). The one place jitter,
    /// the TAA blend and the AO accumulator floor are set for accumulation, so a still, a settled canvas
    /// and an export cannot disagree about what "frame k" means.
    func applyAccumulation(_ step: StillAccumulation.Step) {
        switch step {
        case .off:
            taaJitterPixels = 0
        case .fixed(let jitter, let blend):
            taaJitterPixels = jitter; taaHistoryBlend = blend
        case .average(let jitter, let frame, let floor, let aoDial):
            taaJitterPixels = jitter
            taaHistoryBlend = StillAccumulation.blend(frame: frame, floor: floor)
            if let dial = aoDial { ssaoTemporalBlend = max(dial, 1 - floor) }
        case .hold(let jitter):
            taaJitterPixels = jitter; taaHistoryBlend = 0
        case .heldOut:
            taaJitterPixels = 0; taaHistoryBlend = 1
        }
    }

    /// Take a still. `step` renders ONE frame and returns whether it was committed; the default
    /// drives the renderer directly (`render(blocking: true)`), a host with per-frame scene
    /// state passes its own (and reads the `IlluminatoramaStillFrame` to hold build frames out of
    /// its accumulators). Everything the still changes on the renderer is restored on return.
    @MainActor
    func renderStill(_ o: IlluminatoramaStillOptions,
                     step: ((IlluminatoramaStillFrame) -> Bool)? = nil) -> IlluminatoramaStillResult? {
        var frame: IlluminatoramaFrame?
        let report = settleStill(o, step: step) { frame = $0.readFrame() }
        guard let frame else { return nil }
        return IlluminatoramaStillResult(
            frame: frame, warmupFrames: report.warmupFrames, cacheBuildFrames: report.cacheBuildFrames,
            accumulatedFrames: report.accumulatedFrames, internalScale: report.internalScale,
            milliseconds: report.milliseconds)
    }

    /// The settle without the readback, for a host that reads the output itself (it may want a
    /// `CGImage`, or to keep the renderer's own texture). `atEnd` runs INSIDE the still scope,
    /// after the last frame and before anything is restored — the only moment `outputTexture` is
    /// the still's size, so a readback taken after return would be of the restored (canvas) size.
    @MainActor
    @discardableResult
    func settleStill(_ o: IlluminatoramaStillOptions,
                     step: ((IlluminatoramaStillFrame) -> Bool)? = nil,
                     atEnd: (IlluminatoramaRenderer) -> Void = { _ in }) -> IlluminatoramaStillReport {
        let step = step ?? { [unowned self] _ in self.render(blocking: true) }
        let s = IlluminatoramaStillSession(self, o)
        defer { s.finish() }
        while let kind = s.next() {
            _ = step(kind)
            if lastFrameFailed { s.restartAfterFailedFrame() }   // DH-1291
        }
        atEnd(self)
        return s.finish()
    }

    /// `renderStill` for an app that must stay responsive: ONE awaited frame per suspension (the
    /// run loop turns between frames, so a progress ring repaints and the cursor moves), and
    /// `progress` is called with 0…1 after each. The host MUST stop its own draw loop for the
    /// duration — an interactive frame rendered mid-still would be folded into the accumulator.
    /// `step` defaults to the renderer's own awaited frame; a host with per-frame scene state passes
    /// its own and awaits whatever it must (`renderAwaited()` + `awaitCommittedFrame()`).
    @MainActor
    func renderStillStreaming(_ o: IlluminatoramaStillOptions,
                              step: ((IlluminatoramaStillFrame) async -> Bool)? = nil,
                              progress: (Double) -> Void = { _ in }) async -> IlluminatoramaStillResult? {
        let step = step ?? { [unowned self] _ in
            let ok = self.renderAwaited()
            await self.awaitCommittedFrame()
            return ok
        }
        let s = IlluminatoramaStillSession(self, o)
        defer { s.finish() }
        while let kind = s.next() {
            _ = await step(kind)
            if lastFrameFailed { s.restartAfterFailedFrame() }   // DH-1291
            progress(Double(s.framesDone) / Double(max(s.totalFrames, 1)))
            try? await Task.sleep(nanoseconds: 1_000_000)   // a run-loop turn between frames
        }
        guard let frame = readFrame() else { return nil }
        let report = s.finish()
        return IlluminatoramaStillResult(
            frame: frame, warmupFrames: report.warmupFrames, cacheBuildFrames: report.cacheBuildFrames,
            accumulatedFrames: report.accumulatedFrames, internalScale: report.internalScale,
            milliseconds: report.milliseconds)
    }

    /// A sweep: several stills of one scene from different poses, with the still scope entered ONCE
    /// (not per shot — the output/scale resize is what costs, and destroys the temporal histories).
    /// `pose(i)` moves the camera for shot `i`; `leadInFrames` accumulate frames run first at the
    /// current pose to warm the pools. `autoExposureHalfLife` (seconds) is held for the sweep: a batch
    /// nobody watches has no use for the live meter's smoothing, and snapping it makes every shot land
    /// on the exposure its OWN view meters to — which also makes the sheet independent of shot order.
    @MainActor
    func renderStillSweep(shots: Int, _ o: IlluminatoramaStillOptions,
                          leadInFrames: Int = 0, autoExposureHalfLife: Float? = nil,
                          step: ((IlluminatoramaStillFrame) -> Bool)? = nil,
                          pose: (Int) -> Void) -> [IlluminatoramaFrame] {
        let step = step ?? { [unowned self] _ in self.render(blocking: true) }
        let savedHalfLife = self.autoExposureHalfLife
        if let h = autoExposureHalfLife { self.autoExposureHalfLife = h }
        let s = IlluminatoramaStillSession(self, o)
        defer { s.finish(); self.autoExposureHalfLife = savedHalfLife }

        // Warm-up/cache-build frames are consumed once, then every shot accumulates from 1.
        var kind = s.next()
        while let k = kind, !k.accumulates { _ = step(k); kind = s.next() }
        var pending = kind          // the first accumulate frame, already prepared
        for _ in 0..<max(leadInFrames, 0) {
            if let k = pending ?? s.next() { _ = step(k) }
            pending = nil
            if s.framesDone >= s.totalFrames { s.restartAccumulation() }
        }
        s.restartAccumulation()
        pending = nil

        var out: [IlluminatoramaFrame] = []
        for i in 0..<max(shots, 0) {
            pose(i)
            s.restartAccumulation()
            while let k = s.next() { _ = step(k) }
            if let f = readFrame() { out.append(f) }
        }
        return out
    }
}

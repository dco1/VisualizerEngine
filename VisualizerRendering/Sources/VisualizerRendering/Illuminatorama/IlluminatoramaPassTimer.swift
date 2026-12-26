import Foundation
import Metal
import OSLog
import VisualizerCore

// ── ILLUMINATORAMA PER-PASS GPU TIMER (#60 task 4 / #6) ──────────────────────
//
// True per-compute-pass GPU time via `MTLCounterSampleBuffer` (timestamp counter
// set, stage-boundary sampling). This is the granularity the occupancy tuning
// (`maxTotalThreadsPerThreadgroup` per kernel) needs — "which kernel costs what",
// measured not guessed.
//
// Why this ISN'T blocked on #6. #6 is hard because SceneKit hides its command
// buffer, so you can't attach a counter sample buffer to ITS passes. But
// Illuminatorama is a custom Metal renderer that owns its own `MTLCommandQueue`
// and command buffers — so for OUR passes we just create the compute encoder with
// a `MTLComputePassDescriptor` carrying a sample-buffer attachment. No SceneKit
// obstruction. (Per-FRAME total GPU time already exists via the command buffer's
// `gpuStartTime`/`gpuEndTime`; this adds the per-pass breakdown.)
//
// SELF-VALIDATION (no reference data to trust by eye). GPU timestamps come back
// in opaque ticks; converting to ms needs a CPU/GPU correlation, and a wrong
// scale would silently report bogus numbers. So `resolve()` cross-checks the SUM
// of the per-pass ms against the command buffer's own `gpuEndTime − gpuStartTime`
// (which is in SECONDS and needs no conversion). If they disagree by more than a
// tolerance the report is flagged UNVERIFIED — the same "certify against ground
// truth, don't self-certify" discipline used for the LTC fit.
//
// Off by default; gated on `VIZ_ILLUMI_PASS_PROFILE` (also the sidecar path, since
// os_log is eaten under the sandbox). Hardware without stage-boundary counter
// sampling silently no-ops (the encoders fall back to untimed creation).
final class IlluminatoramaPassTimer: @unchecked Sendable {

    private static let log = Logger(subsystem: AppLog.subsystem, category: "illuminatoramaPassTimer")

    /// Max stage-boundary samples per frame (2 per timed pass → 48 passes).
    /// Raised from 32 when RENDER passes joined the census: with only the compute
    /// passes timed, ~80 % of a frame's GPU time landed in the untimed remainder
    /// and the breakdown couldn't answer "which pass owns the frame".
    private static let capacity = 96
    private static let reportGaps = getenv("VIZ_ILLUMI_PASS_GAPS") != nil
    /// With the timeline on (`VIZ_ILLUMI_PASS_TIMELINE`), render passes also sample their vertex stage.
    private static let timelineCapacity = 512
    private let capacity: Int
    /// Timeline sidecar: every pass's start and length on one clock, the gaps between them, and what the
    /// union of all intervals leaves of the frame (`writeTimeline`). Diagnostic; off by default.
    private let timelinePath: String?
    /// Per timed pass this frame: its label, first sample slot, and the vertex-stage slot when sampled.
    private var entries: [(label: String, slot: Int, vertexSlot: Int?)] = []
    private var dropped = 0

    let enabled: Bool
    private let sidecarPath: String?
    /// Stall attributor (#65): when a frame's GPU time exceeds the deadline, append
    /// "which pass held the GPU" here. Independent of the steady-state sidecar —
    /// either path (or both) enables the timestamp sample buffer.
    private let stallPath: String?
    private let stallDeadlineMs: Double
    private let sampleBuffer: MTLCounterSampleBuffer?
    /// GPU-tick → nanosecond scale from a CPU/GPU correlation anchor pair.
    private let nsPerTick: Double

    // Per-frame state (render() is @MainActor, single-threaded encode, so plain
    // vars are safe to mutate during a frame; the completion handler reads a
    // snapshot passed into resolve()).
    private(set) var labels: [String] = []
    private var _lastTimes: [String: Double] = [:]
    /// The last resolved frame's per-pass GPU ms (empty unless profiling is on).
    var lastTimes: [String: Double] { lock.lock(); defer { lock.unlock() }; return _lastTimes }
    private var nextIndex = 0

    // Frame counter (mutated in resolve(), on the completion thread; guarded by a
    // lock since multiple frames' handlers can overlap).
    private let lock = NSLock()
    private var frameCount = 0
    private var stallCount = 0   // # deadline-missing frames seen (stall attributor)

    init(device: MTLDevice) {
        let env = ProcessInfo.processInfo.environment
        let path = env["VIZ_ILLUMI_PASS_PROFILE"]
        let stall = env["VIZ_ILLUMI_STALL_PROFILE"]
        sidecarPath = path
        stallPath = stall
        stallDeadlineMs = Double(env["VIZ_ILLUMI_STALL_DEADLINE_MS"] ?? "") ?? 16.6
        // Either profiling path (or both) wants the per-pass timestamps.
        let timeline = env["VIZ_ILLUMI_PASS_TIMELINE"]
        timelinePath = (timeline?.isEmpty == false) ? timeline : nil
        capacity = timelinePath != nil ? Self.timelineCapacity : Self.capacity
        let wantTiming = (path?.isEmpty == false) || (stall?.isEmpty == false) || timelinePath != nil
        // Capability + counter set.
        let supported = device.supportsCounterSampling(.atStageBoundary)
        let tsSet = device.counterSets?.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }
        if wantTiming, supported, let tsSet {
            let desc = MTLCounterSampleBufferDescriptor()
            desc.counterSet = tsSet
            desc.storageMode = .shared
            desc.sampleCount = capacity
            sampleBuffer = try? device.makeCounterSampleBuffer(descriptor: desc)
        } else {
            sampleBuffer = nil
        }
        enabled = (sampleBuffer != nil)

        // CPU/GPU correlation: two anchors give the linear tick→ns scale. The CPU
        // MTLTimestamp is nanoseconds on Apple Silicon; the cross-check in
        // resolve() validates this empirically regardless.
        if enabled {
            var cpu0: MTLTimestamp = 0, gpu0: MTLTimestamp = 0
            var cpu1: MTLTimestamp = 0, gpu1: MTLTimestamp = 0
            device.__sampleTimestamps(&cpu0, gpuTimestamp: &gpu0)
            // a little CPU work so the anchors differ
            var spin = 0.0; for i in 0..<200_000 { spin += Double(i) * 1.0000001 }
            device.__sampleTimestamps(&cpu1, gpuTimestamp: &gpu1)
            let dCpu = Double(cpu1 &- cpu0), dGpu = Double(gpu1 &- gpu0)
            nsPerTick = (dGpu > 0 && dCpu > 0 && abs(spin) >= 0) ? dCpu / dGpu : 1.0
        } else {
            nsPerTick = 1.0
        }
        if !enabled {
            let msg = "pass-profile UNAVAILABLE (counter sampling unsupported or buffer alloc failed)\n"
            if let path, !path.isEmpty { try? msg.write(toFile: path, atomically: true, encoding: .utf8) }
            if let stall, !stall.isEmpty { try? msg.write(toFile: stall, atomically: true, encoding: .utf8) }
        }
    }

    /// Reset per-frame sample assignment. Call at the start of each frame's encode.
    func beginFrame() {
        guard enabled else { return }
        labels.removeAll(keepingCapacity: true)
        entries.removeAll(keepingCapacity: true)
        dropped = 0
        nextIndex = 0
    }

    /// A compute-pass descriptor that samples the GPU timestamp at this encoder's
    /// start + end boundaries, or nil when timing is off / out of sample slots
    /// (caller then makes a plain, untimed encoder).
    func descriptor(label: String) -> MTLComputePassDescriptor? {
        guard enabled, let sampleBuffer else { return nil }
        guard nextIndex + 2 <= capacity else { dropped += 1; return nil }
        let pd = MTLComputePassDescriptor()
        guard let att = pd.sampleBufferAttachments[0] else { return nil }
        att.sampleBuffer = sampleBuffer
        att.startOfEncoderSampleIndex = nextIndex
        att.endOfEncoderSampleIndex = nextIndex + 1
        entries.append((label, nextIndex, nil))
        labels.append(label)
        nextIndex += 2
        return pd
    }

    /// Attach start/end GPU timestamp sampling to an EXISTING render pass
    /// descriptor, so the raster passes (G-buffer, sun cascades, spot/point
    /// shadow slices, glass, tonemap) join the same per-pass census the compute
    /// passes are in. Returns the descriptor unchanged when timing is off or the
    /// per-frame sample budget is spent — the caller always gets a usable
    /// descriptor, so this is safe to wrap around every raster pass.
    ///
    /// Render encoders sample at FRAGMENT-start / FRAGMENT-end, NOT vertex-start.
    /// Measured: bracketing vertex-start→fragment-end made the timed passes sum to
    /// **2.5× the command buffer's own GPU time** — on a TBDR GPU a fullscreen
    /// pass's trivial vertex stage is scheduled almost immediately, so that span
    /// stretches across the whole frame and overlaps every other pass. The
    /// fragment stage is where a fill-bound pass actually spends its time and the
    /// fragment intervals are far closer to disjoint, so the sum cross-checks
    /// against `gpuEndTime − gpuStartTime` instead of exceeding it. Raster passes
    /// still pipeline somewhat — treat the sum as an upper bound and read the
    /// `timedFraction` line before trusting any single number.
    ///
    /// NOTE the descriptor may be a CACHED one (the shadow-slice descriptors are
    /// built once and reused every frame), so the attachment is REWRITTEN each
    /// call with this frame's sample indices — never appended to.
    @discardableResult
    func attach(to pass: MTLRenderPassDescriptor, label: String) -> MTLRenderPassDescriptor {
        guard enabled, let att = pass.sampleBufferAttachments[0] else { return pass }
        let need = timelinePath != nil ? 4 : 2
        guard let sampleBuffer, nextIndex + need <= capacity else {
            dropped += 1
            // Out of budget this frame. A cached descriptor would otherwise keep
            // LAST frame's indices and double-write those slots — clear it.
            att.sampleBuffer = nil
            return pass
        }
        att.sampleBuffer = sampleBuffer
        att.startOfVertexSampleIndex = MTLCounterDontSample
        att.endOfVertexSampleIndex = MTLCounterDontSample
        att.startOfFragmentSampleIndex = nextIndex
        att.endOfFragmentSampleIndex = nextIndex + 1
        if timelinePath != nil {
            att.startOfVertexSampleIndex = nextIndex + 2
            att.endOfVertexSampleIndex = nextIndex + 3
        }
        entries.append((label, nextIndex, timelinePath != nil ? nextIndex + 2 : nil))
        labels.append(label)
        nextIndex += need
        return pass
    }

    /// Resolve the frame's per-pass timestamps (call from the command buffer's
    /// completion handler). `frameGpuMs` is the buffer's own gpu time, used as the
    /// ground-truth cross-check.
    func resolve(frameGpuMs: Double) {
        guard enabled, let sampleBuffer, sidecarPath != nil || stallPath != nil || timelinePath != nil else { return }
        let usedEntries = entries               // snapshot from the encode pass
        let used = nextIndex, droppedNow = dropped
        guard used > 0, !usedEntries.isEmpty else { return }
        guard let data = try? sampleBuffer.resolveCounterRange(0..<used) else { return }
        var times: [String: Double] = [:]
        var sum = 0.0
        data.withUnsafeBytes { raw in
            let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            for (label, slot, _) in usedEntries {
                let start = ts[slot].timestamp
                let end = ts[slot + 1].timestamp
                guard end > start else { continue }
                let ms = Double(end - start) * nsPerTick / 1_000_000.0
                times[label, default: 0] += ms
                sum += ms
            }
            // DH-1977 — where the UNTIMED time sits: the gaps between one timed pass ending and the next one
            // starting, named by the passes either side (`VIZ_ILLUMI_PASS_GAPS=1`; not added to `sum`).
            if Self.reportGaps {
                // ENCODE order, not timestamp order: frames overlap and share this sample buffer, so a slot can
                // hold a neighbouring frame's stamp. A gap longer than the frame is such a mix-up and is dropped.
                let limit = UInt64(max(frameGpuMs, 0) * 1_000_000.0 / nsPerTick)
                var prev: (label: String, end: UInt64)?
                var first: UInt64?, last: UInt64 = 0
                for e in usedEntries {
                    let a = ts[e.slot].timestamp, b = ts[e.slot + 1].timestamp
                    guard b > a else { continue }
                    if let p = prev, a > p.end, a - p.end < limit {
                        times["gap · \(p.label) → \(e.label)", default: 0] += Double(a - p.end) * nsPerTick / 1_000_000.0
                    }
                    if first == nil { first = a }
                    last = max(last, b); prev = (e.label, b)
                }
                if let first, last > first, last - first < limit {
                    times["gap · before the first pass + after the last", default: 0] +=
                        frameGpuMs - Double(last - first) * nsPerTick / 1_000_000.0
                }
            }
        }
        // Cross-check the tick→ms conversion against the command buffer's own
        // gpu seconds. They won't match exactly (gaps between passes, encoder
        // overhead) but should be the same order; a wild mismatch ⇒ bad scale.
        if let timelinePath {
            data.withUnsafeBytes { raw in
                let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
                Self.writeTimeline(timelinePath, entries: usedEntries, dropped: droppedNow, frameGpuMs: frameGpuMs) {
                    Double(ts[$0].timestamp) * self.nsPerTick / 1_000_000.0
                }
            }
        }
        let ratio = frameGpuMs > 0 ? sum / frameGpuMs : 0
        let verified = ratio >= 0.4 && ratio <= 1.2

        // Report the CURRENT frame's breakdown (the sidecar is rewritten every
        // frame, so a late read shows a steady-state frame). A cumulative average
        // would be skewed by expensive cold-start frames — misleading enough that
        // an early-frame average can exceed a steady-state frame's total.
        lock.lock()
        frameCount += 1
        let n = frameCount
        _lastTimes = times
        lock.unlock()
        let perPass = times.sorted { $0.value > $1.value }

        // ── Steady-state per-pass breakdown (rewritten every frame) ──
        if let sidecarPath {
            var out = "frame #\(n)  frameGpuMs=\(String(format: "%.3f", frameGpuMs))"
                + "  sumTimedPassMs=\(String(format: "%.3f", sum))"
                + "  timedFraction=\(String(format: "%.2f", ratio)) "
                + (verified ? "VERIFIED (tick→ms scale cross-checks vs frame gpu time)"
                            : "UNVERIFIED — tick scale suspect or many passes untimed") + "\n"
            for (l, ms) in perPass { out += String(format: "  %-22@ %.3f ms\n", l as NSString, ms) }
            try? out.write(toFile: sidecarPath, atomically: true, encoding: .utf8)
        }

        // ── Stall attributor (#65): on a deadline miss, APPEND which pass held the
        // GPU. Answers "when a frame misses, which pass caused it?" — the long-tail
        // attribution the swap-count jitter probe (frame delivery) can't give.
        if let stallPath, frameGpuMs > stallDeadlineMs {
            lock.lock(); stallCount += 1; let sc = stallCount; lock.unlock()
            let topN = perPass.prefix(3)
            let culprit = topN.map { (l, ms) -> String in
                let pctOfFrame = frameGpuMs > 0 ? ms / frameGpuMs * 100 : 0
                return String(format: "%@ %.2fms(%.0f%%)", l, ms, pctOfFrame)
            }.joined(separator: ", ")
            let flag = verified ? "" : " [UNVERIFIED scale]"
            let line = String(format: "STALL #%d frame#%d frameGpuMs=%.2f (deadline %.1f) top: %@%@\n",
                              sc, n, frameGpuMs, stallDeadlineMs, culprit, flag)
            if let d = line.data(using: .utf8) {
                if let h = FileHandle(forWritingAtPath: stallPath) {
                    h.seekToEndOfFile(); h.write(d); try? h.close()
                } else { try? d.write(to: URL(fileURLWithPath: stallPath)) }
            }
        }
    }

    /// The frame on one clock. Per pass: when its timed stage started (ms after the first sample) and how long
    /// it ran, and the same for a render pass's vertex stage. Then what the intervals leave uncovered:
    /// `union` is the time at least one timed stage was running; `gaps` are the stretches none was, each
    /// named by the pass that ended before it and the pass that started after it.
    private static func writeTimeline(_ path: String, entries: [(label: String, slot: Int, vertexSlot: Int?)],
                                      dropped: Int, frameGpuMs: Double, ms: (Int) -> Double) {
        struct Span { let label: String; let a: Double; let b: Double }
        var main: [Span] = [], vertex: [Span] = []
        for e in entries {
            let a = ms(e.slot), b = ms(e.slot + 1)
            if b > a { main.append(Span(label: e.label, a: a, b: b)) }
            if let v = e.vertexSlot {
                let va = ms(v), vb = ms(v + 1)
                if vb > va { vertex.append(Span(label: e.label + ".vertex", a: va, b: vb)) }
            }
        }
        let all = (main + vertex).sorted { $0.a < $1.a }
        guard let t0 = all.map(\.a).min(), let t1 = all.map(\.b).max() else { return }
        func union(_ spans: [Span]) -> (Double, [(Double, Double, String, String)]) {
            var covered = 0.0, end = -Double.infinity, last = "", gaps: [(Double, Double, String, String)] = []
            for s in spans.sorted(by: { $0.a < $1.a }) {
                if s.a > end {
                    if end > -Double.infinity { gaps.append((end - t0, s.a - end, last, s.label)) }
                    covered += s.b - s.a; end = s.b; last = s.label
                } else if s.b > end { covered += s.b - end; end = s.b; last = s.label }
            }
            return (covered, gaps)
        }
        let (uMain, _) = union(main), (uAll, gaps) = union(all)
        var out = String(format: "timeline frameGpuMs=%.3f span=%.3f unionTimedStages=%.3f unionWithVertex=%.3f sumVertex=%.3f passes=%d dropped=%d\n",
                         frameGpuMs, t1 - t0, uMain, uAll, vertex.reduce(0) { $0 + $1.b - $1.a }, entries.count, dropped)
        for s in all { out += String(format: "  at %7.3f  %7.3f ms  %@\n", s.a - t0, s.b - s.a, s.label) }
        for g in gaps.sorted(by: { $0.1 > $1.1 }).prefix(12) {
            out += String(format: "  gap at %7.3f  %7.3f ms  after %@ before %@\n", g.0, g.1, g.2, g.3)
        }
        // `VIZ_ILLUMI_PASS_TIMELINE_ALL=1`: every frame, one after another (a frame's cost can turn on which maps it draws).
        if getenv("VIZ_ILLUMI_PASS_TIMELINE_ALL") != nil, let d = out.data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: path) {
            fh.seekToEndOfFile(); fh.write(d); try? fh.close(); return
        }
        try? out.write(toFile: path, atomically: true, encoding: .utf8)
    }
}

import Foundation
import Metal
import simd

// ─── Sun probes: how much of a rectangle the sun reaches (Daydream DH-1915) ──────────────────────────────────────────
//
// The host names rectangles (`sunProbes`, each with its own key) and reads back, a frame or two later, the fraction of
// each the sun reaches (`sunProbeFraction(_:)`): a 16 × 16 lattice of hard rays toward `rtSunDirection` against the TLAS,
// with the sun-shadow mask, × the cloud deck's transmittance (`IlluminatoramaSunProbe.metal`). The same samples say what the rectangle looks out on
// (`windowOutlook(_:)`). Nothing is traced without a live TLAS; a key with no answer yet reads nil, and the host decides what that means.

/// A rectangle to probe: centre ± ex ± ey (world metres). `key` is the host's own handle for it.
public struct IlluminatoramaSunProbe: Equatable, Sendable {
    public var key: UInt64
    public var center: SIMD3<Float>
    public var ex: SIMD3<Float>
    public var ey: SIMD3<Float>
    public init(key: UInt64, center: SIMD3<Float>, ex: SIMD3<Float>, ey: SIMD3<Float>) {
        self.key = key; self.center = center; self.ex = ex; self.ey = ey
    }
}

/// What a probed rectangle looks out on (Daydream DH-2112): shares of the cosine-weighted hemisphere on its far side from
/// `ex × ey`. An open window has `sky` = `ground` = ½; what is missing from their sum is taken by something standing there.
public struct IlluminatoramaWindowOutlook: Equatable, Sendable {
    /// The share that reaches the sky, and the share that lands on the ground (or below the horizon).
    public var sky: Float, ground: Float
    /// What stands in the way: the sun it gets (cosine × visible) and the share of it that sees the sky, both × its own share.
    public var sunOnObstacle: Float, skyOnObstacle: Float
}

struct IlluminatoramaSunProbeRect { var center: SIMD4<Float>; var ex: SIMD4<Float>; var ey: SIMD4<Float> }
struct IlluminatoramaSunProbeUniforms { var sunDir: SIMD4<Float> = .zero; var counts: SIMD4<UInt32> = .zero }

final class SunProbeState: @unchecked Sendable {
    var probes: [IlluminatoramaSunProbe] = []
    var pipeline: MTLComputePipelineState?
    private let lock = NSLock()
    private var landed: [UInt64: Float] = [:]
    func fraction(_ key: UInt64) -> Float? { lock.lock(); defer { lock.unlock() }; return landed[key] }
    private var looks: [UInt64: IlluminatoramaWindowOutlook] = [:]
    func outlook(_ key: UInt64) -> IlluminatoramaWindowOutlook? { lock.lock(); defer { lock.unlock() }; return looks[key] }
    func land(_ values: [UInt64: Float], _ out: [UInt64: IlluminatoramaWindowOutlook]) {
        lock.lock(); landed = values; looks = out; lock.unlock()
    }
    /// What the newest trace (or sun-down answer) was asked: the rectangles, the sun, the scene and the cloud deck.
    /// A frame that would ask the same thing traces nothing and keeps the answer (a traced dispatch has a fixed cost
    /// to start, and this one used to run, with two fresh buffers, on every frame of a still scene).
    private var askedKey: Int?
    var asked: Int? {
        get { lock.lock(); defer { lock.unlock() }; return askedKey }
        set { lock.lock(); askedKey = newValue; lock.unlock() }
    }
    /// Forget the question if `key` is still the newest one (its frame failed, so its answer never landed).
    func forget(_ key: Int) { lock.lock(); if askedKey == key { askedKey = nil }; lock.unlock() }
    /// Frames that kept the last answer instead of tracing (a gate reads it to prove a still scene traces once).
    var tracesSkipped = 0
    var traces = 0
    /// Samples per side of a rectangle's lattice.
    static let side = 16
}

extension IlluminatoramaRenderer {
    /// The rectangles to probe this frame (replaces last frame's).
    public var sunProbes: [IlluminatoramaSunProbe] {
        get { sps.probes }
        set { sps.probes = newValue }
    }

    /// The fraction (0…1) of probe `key`'s rectangle the sun reached at the newest landed answer; nil before one lands.
    public func sunProbeFraction(_ key: UInt64) -> Float? { sps.fraction(key) }

    /// What probe `key`'s rectangle looks out on, at the newest landed answer; nil before one lands.
    public func windowOutlook(_ key: UInt64) -> IlluminatoramaWindowOutlook? { sps.outlook(key) }

    func encodeSunProbes(_ cb: MTLCommandBuffer) {
        let probes = sps.probes
        guard !probes.isEmpty, rts.rtTLASActive, let tlas = rts.rtTLAS,
              let instData = rts.rtInstanceDataBuffer, let objN = rts.rtObjNormalBuffer else { return }
        let sun = simd_normalize(rtSunDirection)
        let sunUp = sun.y > 0 && simd_reduce_add(rtSunColor) > 0
        var hasher = Hasher()
        for p in probes { hasher.combine(p.key); hasher.combine(p.center); hasher.combine(p.ex); hasher.combine(p.ey) }
        hasher.combine(sunUp)
        hasher.combine(ObjectIdentifier(tlas)); hasher.combine(rts.rtTLASContentSerial)
        if sunUp {
            hasher.combine(sun)
            // The cloud deck's map as the kernel will read it: which buffer, and which bake is in it.
            let clouds = cloudShadowBinding
            hasher.combine(clouds.map { ObjectIdentifier($0) }); hasher.combine(cloudShadow.key)
        }
        let asking = hasher.finalize()
        if sps.asked == asking { sps.tracesSkipped += 1; return }
        if sps.pipeline == nil { sps.pipeline = engine.pipelineCache.pipelineState(name: "illumi_sun_probe", device: device) }
        guard let pipe = sps.pipeline else { return }
        let n = SunProbeState.side, nn = n * n
        let rects = probes.map { IlluminatoramaSunProbeRect(center: SIMD4($0.center, 0), ex: SIMD4($0.ex, 0), ey: SIMD4($0.ey, 0)) }
        guard let rectBuf = device.makeBuffer(bytes: rects, length: rects.count * MemoryLayout<IlluminatoramaSunProbeRect>.stride,
                                              options: .storageModeShared),
              let outBuf = device.makeBuffer(length: rects.count * nn * MemoryLayout<Float>.stride, options: .storageModeShared),
              let lookBuf = device.makeBuffer(length: rects.count * nn * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared),
              let enc = timedComputeEncoder(cb, "sunProbe") else { return }
        enc.label = "Illuminatorama.sunProbe"
        var u = IlluminatoramaSunProbeUniforms(sunDir: SIMD4(sun, sunUp ? 1 : 0), counts: SIMD4(UInt32(rects.count), UInt32(n), 0, 0))
        enc.setComputePipelineState(pipe)
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBytes(&u, length: MemoryLayout<IlluminatoramaSunProbeUniforms>.stride, index: 1)
        enc.setBuffer(rectBuf, offset: 0, index: 2)
        enc.setBuffer(cloudShadowBinding, offset: 0, index: 3)
        enc.setBuffer(outBuf, offset: 0, index: 4)
        enc.setBuffer(lookBuf, offset: 0, index: 5)
        enc.setBuffer(instData, offset: 0, index: 6)
        enc.setBuffer(objN, offset: 0, index: 7)
        rts.declareTraceResources(enc, curves: true)
        let threads = rects.count * nn
        let w = min(pipe.maxTotalThreadsPerThreadgroup, 64)
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
        let keys = probes.map(\.key), state = sps
        sps.asked = asking
        sps.traces += 1
        cb.addCompletedHandler { done in
            guard done.status == .completed else { state.forget(asking); return }
            let p = outBuf.contents().bindMemory(to: Float.self, capacity: threads)
            let q = lookBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: threads)
            var values: [UInt64: Float] = [:], looks: [UInt64: IlluminatoramaWindowOutlook] = [:]
            for (i, key) in keys.enumerated() {
                var s: Float = 0
                var l = SIMD4<Float>.zero
                for k in 0..<nn { s += p[i * nn + k]; l += q[i * nn + k] }
                values[key] = s / Float(nn)
                l /= Float(nn)
                looks[key] = IlluminatoramaWindowOutlook(sky: l.x, ground: l.y, sunOnObstacle: l.z, skyOnObstacle: l.w)
            }
            state.land(values, looks)
        }
    }
}

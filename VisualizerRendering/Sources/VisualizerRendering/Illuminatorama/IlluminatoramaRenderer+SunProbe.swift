import Foundation
import Metal
import simd

// ─── Sun probes: how much of a rectangle the sun reaches (Daydream DH-1915) ──────────────────────────────────────────
//
// The host names rectangles (`sunProbes`, each with its own key) and reads back, a frame or two later, the fraction of
// each the sun reaches (`sunProbeFraction(_:)`): an 8 × 8 lattice of hard rays toward `rtSunDirection` against the TLAS,
// with the sun-shadow mask, × the cloud deck's transmittance (`IlluminatoramaSunProbe.metal`). Nothing is traced without
// a live TLAS or a sun above the horizon; a key with no answer yet reads nil, and the host decides what that means.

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

struct IlluminatoramaSunProbeRect { var center: SIMD4<Float>; var ex: SIMD4<Float>; var ey: SIMD4<Float> }
struct IlluminatoramaSunProbeUniforms { var sunDir: SIMD4<Float> = .zero; var counts: SIMD4<UInt32> = .zero }

final class SunProbeState: @unchecked Sendable {
    var probes: [IlluminatoramaSunProbe] = []
    var pipeline: MTLComputePipelineState?
    private let lock = NSLock()
    private var landed: [UInt64: Float] = [:]
    func fraction(_ key: UInt64) -> Float? { lock.lock(); defer { lock.unlock() }; return landed[key] }
    func land(_ values: [UInt64: Float]) { lock.lock(); landed = values; lock.unlock() }
    /// Samples per side of a rectangle's lattice.
    static let side = 8
}

extension IlluminatoramaRenderer {
    /// The rectangles to probe this frame (replaces last frame's).
    public var sunProbes: [IlluminatoramaSunProbe] {
        get { sps.probes }
        set { sps.probes = newValue }
    }

    /// The fraction (0…1) of probe `key`'s rectangle the sun reached at the newest landed answer; nil before one lands.
    public func sunProbeFraction(_ key: UInt64) -> Float? { sps.fraction(key) }

    func encodeSunProbes(_ cb: MTLCommandBuffer) {
        let probes = sps.probes
        guard !probes.isEmpty, rts.rtTLASActive, let tlas = rts.rtTLAS else { return }
        let sun = simd_normalize(rtSunDirection)
        guard sun.y > 0, simd_reduce_add(rtSunColor) > 0 else { sps.land(Dictionary(probes.map { ($0.key, 0) }, uniquingKeysWith: { a, _ in a })); return }
        if sps.pipeline == nil { sps.pipeline = engine.pipelineCache.pipelineState(name: "illumi_sun_probe", device: device) }
        guard let pipe = sps.pipeline else { return }
        let n = SunProbeState.side, nn = n * n
        let rects = probes.map { IlluminatoramaSunProbeRect(center: SIMD4($0.center, 0), ex: SIMD4($0.ex, 0), ey: SIMD4($0.ey, 0)) }
        guard let rectBuf = device.makeBuffer(bytes: rects, length: rects.count * MemoryLayout<IlluminatoramaSunProbeRect>.stride,
                                              options: .storageModeShared),
              let outBuf = device.makeBuffer(length: rects.count * nn * MemoryLayout<Float>.stride, options: .storageModeShared),
              let enc = timedComputeEncoder(cb, "sunProbe") else { return }
        enc.label = "Illuminatorama.sunProbe"
        var u = IlluminatoramaSunProbeUniforms(sunDir: SIMD4(sun, 0), counts: SIMD4(UInt32(rects.count), UInt32(n), 0, 0))
        enc.setComputePipelineState(pipe)
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBytes(&u, length: MemoryLayout<IlluminatoramaSunProbeUniforms>.stride, index: 1)
        enc.setBuffer(rectBuf, offset: 0, index: 2)
        enc.setBuffer(cloudShadowBinding, offset: 0, index: 3)
        enc.setBuffer(outBuf, offset: 0, index: 4)
        for blas in rts.rtBLASList { enc.useResource(blas, usage: .read) }
        for blas in rts.rtCurveBLASList { enc.useResource(blas, usage: .read) }
        for buf in rts.rtResidentBuffers { enc.useResource(buf, usage: .read) }
        let threads = rects.count * nn
        let w = min(pipe.maxTotalThreadsPerThreadgroup, 64)
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
        let keys = probes.map(\.key), state = sps
        cb.addCompletedHandler { _ in
            let p = outBuf.contents().bindMemory(to: Float.self, capacity: threads)
            var values: [UInt64: Float] = [:]
            for (i, key) in keys.enumerated() {
                var s: Float = 0
                for k in 0..<nn { s += p[i * nn + k] }
                values[key] = s / Float(nn)
            }
            state.land(values)
        }
    }
}

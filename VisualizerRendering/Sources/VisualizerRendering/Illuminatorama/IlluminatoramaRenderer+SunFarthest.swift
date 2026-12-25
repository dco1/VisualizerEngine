import Foundation
import Metal

/// The farthest-caster map's buffer and which cascades it is behind on (`IlluminatoramaRenderer+SunFarthest.swift`).
struct IlluminatoramaSunFarthest {
    var buffer: MTLBuffer?
    var cells = 0
    var map: ObjectIdentifier?
    /// Bit n: cascade n's shadow map has been drawn into since its cells were last read.
    var stale: UInt32 = .max
}

/// **The farthest caster under each 32 x 32 texels of the sun's shadow maps** (Daydream DH-2024). A pixel whose whole filter
/// lies over casters nearer the sun than itself is in full shadow, and `sampleCascadeDisc` stops there instead of searching.
/// Exact: a cell holds the greatest depth stored in it, so it only ever says "dark" where every tap would.
extension IlluminatoramaRenderer {

    /// A/B lever.
    nonisolated(unsafe) public static var sunFullShadowSkip = true


    /// Keep in step with `kSunFarCell` (IlluminatoramaSunPenumbra.h).
    private static let farCell = 32

    /// Bring the cells of every redrawn cascade up to date and bind them for `illumi_sun_light` (buffers 17 and 18).
    func encodeSunFarthest(_ enc: MTLComputeCommandEncoder) {
        let side = shd.shadowMap.width / Self.farCell, float = MemoryLayout<Float>.stride
        var cells = UInt32(side)
        if gbs.sunFarthest.map != ObjectIdentifier(shd.shadowMap) || gbs.sunFarthest.buffer == nil {
            gbs.sunFarthest.buffer = device.makeBuffer(length: max(1, side * side * Self.cascadeCount) * float, options: .storageModePrivate)
            gbs.sunFarthest.buffer?.label = "Illuminatorama.shadow.sunFarthest"
            gbs.sunFarthest.map = ObjectIdentifier(shd.shadowMap)
            gbs.sunFarthest.stale = .max
        }
        let usable = Self.sunFullShadowSkip && side > 0 && side * Self.farCell == shd.shadowMap.width
        guard usable, let buffer = gbs.sunFarthest.buffer,
              let pipe = engine.pipelineCache.pipelineState(name: "illumi_sun_farthest", device: device) else {
            cells = 0
            enc.setBuffer(gbs.sunFarthest.buffer ?? frameUniformBuffer, offset: 0, index: 17)
            enc.setBytes(&cells, length: 4, index: 18)
            return
        }
        enc.setBuffer(buffer, offset: 0, index: 17)
        enc.setBytes(&cells, length: 4, index: 18)
        for cascade in 0..<Self.cascadeCount where gbs.sunFarthest.stale & (1 << UInt32(cascade)) != 0 {
            var c = UInt32(cascade)
            enc.setComputePipelineState(pipe)
            enc.setBytes(&c, length: 4, index: 19)
            enc.setThreadgroupMemoryLength(16, index: 0)
            enc.dispatchThreadgroups(MTLSize(width: side, height: side, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }
        gbs.sunFarthest.stale = 0
    }
}

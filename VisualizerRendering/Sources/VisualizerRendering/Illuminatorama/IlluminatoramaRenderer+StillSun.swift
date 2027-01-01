import Foundation
import Metal
import simd

// ─── A still's soft sun shadow, its samples shared between neighbours (Daydream DH-2169) ─────────────────────────────
//
// With `rtSunStillShare` > 0 the traced sun of a still leaves the lighting kernel for two small passes ahead of it: trace, then
// share between pixels the sun's own disc blurs together anyway (IlluminatoramaStillSun.metal). The lighting kernel reads the
// result (texture 31, `kFrameFlagStillSunShared`). 0, the default, or no live TLAS: nothing here runs.

/// Mirror of `StillSunUniforms` in IlluminatoramaStillSun.metal.
struct StillSunUniforms { var first: UInt32; var share: Float; var width: UInt32; var height: UInt32 }

@MainActor
final class StillSunState {
    var trace: MTLComputePipelineState?, share: MTLComputePipelineState?
    /// This frame's visibility as traced, the nearest occluder the still has met, and the shared visibility.
    var raw: MTLTexture?, nearest: MTLTexture?, shared: MTLTexture?
    /// The next frame starts a new still.
    var first = true
}

extension IlluminatoramaRenderer {
    /// This frame's sun visibility comes from the two passes here, not from the lighting kernel's own rays.
    var stillSunShared: Bool { rtSunStillShare > 0 && taaStillAccumulation && rtSunShadowLightingActive && shadowsEnabled && stillSunReady }

    private var stillSunReady: Bool {
        if ssu.trace == nil { ssu.trace = engine.pipelineCache.pipelineState(name: "illumi_still_sun_trace", device: device) }
        if ssu.share == nil { ssu.share = engine.pipelineCache.pipelineState(name: "illumi_still_sun_share", device: device) }
        guard ssu.trace != nil, ssu.share != nil else { return false }
        if ssu.raw?.width != width || ssu.raw?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: width, height: height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
            ssu.raw = device.makeTexture(descriptor: d); ssu.nearest = device.makeTexture(descriptor: d); ssu.shared = device.makeTexture(descriptor: d)
            ssu.raw?.label = "Illuminatorama.stillSun.raw"; ssu.nearest?.label = "Illuminatorama.stillSun.nearest"
            ssu.shared?.label = "Illuminatorama.stillSun.shared"
            ssu.first = true
        }
        return ssu.raw != nil && ssu.nearest != nil && ssu.shared != nil
    }

    /// Ahead of the lighting pass. Gives the textures back on the first frame that does not use them.
    func encodeStillSun(_ cb: MTLCommandBuffer) {
        guard stillSunShared, let tlas = rts.rtTLAS, let trace = ssu.trace, let share = ssu.share else {
            if ssu.raw != nil { ssu.raw = nil; ssu.nearest = nil; ssu.shared = nil }
            return
        }
        var u = StillSunUniforms(first: ssu.first ? 1 : 0, share: rtSunStillShare, width: UInt32(width), height: UInt32(height))
        ssu.first = false
        guard let enc = timedComputeEncoder(cb, "stillSun") else { return }
        enc.label = "Illuminatorama.stillSun"
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        enc.setBytes(&u, length: MemoryLayout<StillSunUniforms>.stride, index: 1)
        enc.setAccelerationStructure(tlas, bufferIndex: 2)
        rts.declareTraceResources(enc, curves: true)
        enc.setComputePipelineState(trace)
        enc.setTexture(gbs.depthTexture, index: 0); enc.setTexture(gbs.gbufferNormalRgh, index: 1)
        enc.setTexture(ssu.raw, index: 2); enc.setTexture(ssu.nearest, index: 3)
        dispatch(enc, pipeline: trace, width: width, height: height)
        enc.setComputePipelineState(share)
        enc.setTexture(ssu.raw, index: 1); enc.setTexture(ssu.nearest, index: 2); enc.setTexture(ssu.shared, index: 3)
        dispatch(enc, pipeline: share, width: width, height: height)
        enc.endEncoding()
    }
}

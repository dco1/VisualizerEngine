import Foundation
import Metal

/// What the lean tonemap and the shipped tonemap wrote for ONE frame's inputs (`tonemapTwinCompare`).
public struct IlluminatoramaTonemapTwinResult: Sendable {
    /// Channel values compared (pixels × 4, 8-bit display codes).
    public let values: Int
    /// Values whose codes differ.
    public let differing: Int
    /// Largest difference, in 8-bit codes.
    public let maxCodes: Int
    /// The lean tonemap mask of the variant that ran.
    public let leanMask: UInt32
    public var identical: Bool { differing == 0 }
}

/// The probe's textures: the shipped tonemap's frame and a copy of what the lean variant wrote.
final class IlluminatoramaTonemapTwin {
    var shipped: MTLTexture?
    var lean: MTLTexture?
    var capturedMask: UInt32?
}

/// **Tonemap twin probe** — the lighting twin probe's sibling. With the probe on, a frame whose tonemap is a
/// lean variant ALSO draws the shipped tonemap from the same bound inputs and uniforms into a copy, and keeps
/// a copy of the lean frame. The frame's own picture is untouched.
extension IlluminatoramaRenderer {

    public var tonemapTwinProbeEnabled: Bool {
        get { gbs.tonemapTwin != nil }
        set { gbs.tonemapTwin = newValue ? (gbs.tonemapTwin ?? IlluminatoramaTonemapTwin()) : nil }
    }

    /// After the frame's own tonemap pass: the shipped pipeline into the copy, and the lean frame kept.
    func tonemapTwinEncode(_ cb: MTLCommandBuffer) {
        guard let twin = gbs.tonemapTwin else { return }
        twin.capturedMask = nil
        guard leanTonemapPipeline() != nil, let real = pfx.tonemapWriteTarget else { return }
        if twin.shipped?.width != real.width || twin.shipped?.height != real.height
            || twin.shipped?.pixelFormat != real.pixelFormat {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: real.pixelFormat, width: real.width,
                                                             height: real.height, mipmapped: false)
            d.usage = [.renderTarget, .shaderRead]; d.storageMode = .private
            twin.shipped = device.makeTexture(descriptor: d); twin.lean = device.makeTexture(descriptor: d)
            twin.shipped?.label = "Illuminatorama.tonemapTwin.shipped"; twin.lean?.label = "Illuminatorama.tonemapTwin.lean"
        }
        guard let shipped = twin.shipped, let lean = twin.lean else { return }
        encodeTonemapPass(cb, pipeline: pfx.tonemapPipeline, target: shipped)
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        blit.label = "Illuminatorama.tonemapTwin.keep"
        blit.copy(from: real, to: lean)
        blit.endEncoding()
        twin.capturedMask = Self.leanTonemapMask(frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self))
    }

    /// Compare the last probed frame's two pictures, code by code. Nil when no frame drew both (probe off, or
    /// the lean tonemap not in use). Blocks on a readback; tests only.
    public func tonemapTwinCompare() -> IlluminatoramaTonemapTwinResult? {
        guard let twin = gbs.tonemapTwin, let mask = twin.capturedMask, let s = twin.shipped, let l = twin.lean,
              let cb = commandQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return nil }
        let row = s.width * 4, bytes = row * s.height
        guard let a = device.makeBuffer(length: bytes, options: .storageModeShared),
              let b = device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
        let size = MTLSize(width: s.width, height: s.height, depth: 1)
        for (t, buf) in [(s, a), (l, b)] {
            blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: size,
                      to: buf, destinationOffset: 0, destinationBytesPerRow: row, destinationBytesPerImage: bytes)
        }
        blit.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let x = a.contents().bindMemory(to: UInt8.self, capacity: bytes)
        let y = b.contents().bindMemory(to: UInt8.self, capacity: bytes)
        var differing = 0, maxCodes = 0
        for i in 0..<bytes where x[i] != y[i] {
            differing += 1
            maxCodes = max(maxCodes, abs(Int(x[i]) - Int(y[i])))
        }
        return IlluminatoramaTonemapTwinResult(values: bytes, differing: differing, maxCodes: maxCodes, leanMask: mask)
    }
}

import Foundation
import Metal
import QuartzCore
import simd

/// **A short cross fade over a scene change** (Daydream, 2026-12-04): the picture on screen is
/// frozen and blended out over the next frames, so an object that appears or disappears eases in
/// instead of popping. It works on the finished, tonemapped output, so it needs no temporal
/// history and covers whatever the change touched (the object, its shadow, its light).
///
/// A camera move or an output resize ends it at once: the frozen picture would ghost.
@MainActor
final class IlluminatoramaOutputCrossfade {
    /// Seconds a fade takes when the host doesn't say.
    static let defaultDuration = 0.22
    /// A long hitch (a scene rebuild) must not swallow the whole fade in one step.
    private static let longestStep = 1.0 / 30

    private var requested: Double?
    private var duration = 0.0
    private var elapsed = 0.0
    private var lastFrame: CFTimeInterval?
    private var camera: simd_float4x4?
    private var frozen: MTLTexture?
    private var pipeline: MTLRenderPipelineState?

    var isActive: Bool { requested != nil || frozen != nil && elapsed < duration }
    /// The frozen picture's weight in the frame last encoded (0 when not fading).
    private(set) var weight: Float = 0

    func begin(duration: Double) { requested = max(duration, 0) }

    func cancel() {
        requested = nil
        frozen = nil
        lastFrame = nil
        weight = 0
    }

    /// Before this frame's tonemap: freeze `shown`, the picture still on screen.
    func capture(_ cb: MTLCommandBuffer, shown: MTLTexture, camera: simd_float4x4) {
        guard let seconds = requested else { return }
        requested = nil
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: shown.pixelFormat, width: shown.width,
                                                         height: shown.height, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .private
        guard seconds > 0, let copy = cb.device.makeTexture(descriptor: d),
              let blit = cb.makeBlitCommandEncoder() else { cancel(); return }
        copy.label = "Illuminatorama.outputCrossfade.frozen"
        blit.label = "Illuminatorama.outputCrossfade.capture"
        blit.copy(from: shown, to: copy)
        blit.endEncoding()
        frozen = copy
        duration = seconds
        elapsed = 0
        lastFrame = nil
        self.camera = camera
    }

    /// After the tonemap: blend the frozen picture over `target` at this frame's weight.
    func composite(_ cb: MTLCommandBuffer, target: MTLTexture, camera now: simd_float4x4,
                   fixedDelta: Double?, library: MTLLibrary?) {
        guard let frozen else { weight = 0; return }
        let time = CACurrentMediaTime()
        let step = fixedDelta ?? lastFrame.map { min(time - $0, Self.longestStep) } ?? 1.0 / 60
        lastFrame = time
        elapsed += step
        guard elapsed < duration, camera == now,
              frozen.width == target.width, frozen.height == target.height,
              let pipeline = pipeline(for: target, library: library) else { cancel(); return }
        let t = Float(elapsed / duration)
        weight = 1 - t * t * (3 - 2 * t)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        guard let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.label = "Illuminatorama.outputCrossfade"
        enc.setRenderPipelineState(pipeline)
        enc.setBlendColor(red: 0, green: 0, blue: 0, alpha: weight)
        var wholeTexture = SIMD4<Float>(1, 1, 0, 0)   // scale, offset
        enc.setFragmentTexture(frozen, index: 0)
        enc.setFragmentBytes(&wholeTexture, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    /// The cover blit, with a constant-alpha blend.
    private func pipeline(for target: MTLTexture, library: MTLLibrary?) -> MTLRenderPipelineState? {
        if let pipeline { return pipeline }
        guard let vs = library?.makeFunction(name: "illumi_coverblit_vs"),
              let fs = library?.makeFunction(name: "illumi_coverblit_fs") else { return nil }
        let d = MTLRenderPipelineDescriptor()
        d.label = "Illuminatorama.outputCrossfade"
        d.vertexFunction = vs
        d.fragmentFunction = fs
        let color = d.colorAttachments[0]!
        color.pixelFormat = target.pixelFormat
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .blendAlpha
        color.destinationRGBBlendFactor = .oneMinusBlendAlpha
        color.sourceAlphaBlendFactor = .zero
        color.destinationAlphaBlendFactor = .one
        pipeline = try? target.device.makeRenderPipelineState(descriptor: d)
        return pipeline
    }
}

extension IlluminatoramaRenderer {
    /// Cross fade from the picture on screen to the frames that follow. Call before the `render()`
    /// that first shows the change.
    public func beginOutputCrossfade(duration: Double? = nil) {
        pfx.outputCrossfade.begin(duration: duration ?? IlluminatoramaOutputCrossfade.defaultDuration)
    }

    /// True while a fade has frames left to draw; a host that holds still frames must keep rendering.
    public var isOutputCrossfading: Bool { pfx.outputCrossfade.isActive }

    /// The previous picture's weight in the last rendered frame, 0…1.
    public var outputCrossfadeWeight: Float { pfx.outputCrossfade.weight }

    public func cancelOutputCrossfade() { pfx.outputCrossfade.cancel() }
}

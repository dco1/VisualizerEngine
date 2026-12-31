import Foundation
import Metal
import simd

/// **Spatial anti-aliasing for a frame with no temporal history** (Daydream, 2026-11-16).
///
/// The live canvas draws one picture — the same while the user drags as when they stop — so it runs
/// with TAA off and no jittered accumulation: any history is something that can ghost, and the
/// ghost on settle is exactly what the canvas gave up. Without a history, and at a working rung
/// below the screen's resolution (0.55×), every edge prints as a staircase. This pass is FXAA 3.11's
/// quality path (`IlluminatoramaSpatialAA.metal`) on the scene-referred HDR at INTERNAL resolution,
/// after the post-resolve overlay and before exposure, DOF, bloom and the tonemap's upscale — the
/// stage where the steps exist. It reads only the current frame, so it cannot smear.
///
/// Off unless the host asks (`IlluminatoramaRenderer.spatialAntiAliasing`); skipped automatically
/// while TAA runs (TAA already anti-aliases, and the export lane's jittered accumulation is a true
/// supersample).
@MainActor
final class IlluminatoramaSpatialAA {
    struct Params {
        var edgeThreshold: Float; var edgeThresholdMin: Float; var subpix: Float
        /// 1 = a face thinner than a pixel is drawn at the share of its line that was hit (Daydream DH-2001).
        var strays: Float = 0
        /// 1 = `thin` holds the share of each pixel a slatted thing covers (Daydream DH-2151).
        var thin: Float = 0
        /// The picture's exposure, and whether the meter's own is on top of it: edges are smoothed on the scale they are seen on (DH-2154).
        var exposure: Float = 1
        var metered: Float = 0
        /// 1 = the thin gaps of upright faces are averaged along their line (Daydream DH-2155).
        var gaps: Float = 0
    }

    static let kernelName = "illumiSpatialAA"
    /// FXAA's "quality" defaults, sub-pixel term at ½: the 0.75 default visibly softens fine texture
    /// (terrazzo, wood grain) on a frame that is already rendered below the screen's resolution.
    static let defaultParams = Params(edgeThreshold: 0.125, edgeThresholdMin: 0.0312, subpix: 0.5)

    var enabled = false
    var params = defaultParams
    /// This frame's anti-aliased frame, or nil when the pass did not run. Reset at the top of `encode`.
    private(set) var appliedOutput: MTLTexture?

    private let device: MTLDevice
    private let pipeline: MTLComputePipelineState?
    private var output: MTLTexture?

    convenience init(engine: SimEngine) {
        self.init(device: engine.device, pipeline: { engine.pipeline($0) })
    }

    init(device: MTLDevice, pipeline: (String) -> MTLComputePipelineState?) {
        self.device = device
        self.pipeline = pipeline(Self.kernelName)
    }

    /// Anti-alias `source` (rgba16Float HDR) into this pass's own target and return it, or nil (nothing
    /// encoded) when off. `appliedOutput` mirrors the return value for the rest of the frame.
    @discardableResult
    func encode(_ cb: MTLCommandBuffer, source: MTLTexture, normals: MTLTexture, depth: MTLTexture, thin: MTLTexture? = nil,
                exposure: Float = 1, meter: MTLBuffer? = nil, frame: MTLBuffer? = nil, active: Bool,
                makeEncoder: (String) -> MTLComputeCommandEncoder?) -> MTLTexture? {
        appliedOutput = nil
        guard enabled, active, let pipeline, let out = target(like: source),
              let enc = makeEncoder("spatialAA") else { return nil }
        enc.label = "Illuminatorama.spatialAA"
        enc.setComputePipelineState(pipeline)
        enc.setTexture(source, index: 0)
        enc.setTexture(out, index: 1)
        enc.setTexture(normals, index: 2)
        enc.setTexture(depth, index: 3)
        enc.setTexture(thin ?? normals, index: 4)
        var p = params
        p.strays = IlluminatoramaRenderer.strayHitsFaded ? 1 : 0
        p.thin = thin == nil ? 0 : 1
        p.exposure = exposure
        p.metered = meter == nil ? 0 : 1
        p.gaps = frame != nil && IlluminatoramaRenderer.strayHitsFaded ? 1 : 0
        enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        if let meter { enc.setBuffer(meter, offset: 4, index: 1) }   // ExposureState.smoothedExposure
        else { var one: Float = 1; enc.setBytes(&one, length: 4, index: 1) }
        if let frame { enc.setBuffer(frame, offset: 0, index: 2) }
        else { var none = matrix_identity_float4x4; enc.setBytes(&none, length: 64, index: 2) }
        let tw = pipeline.threadExecutionWidth, th = max(1, pipeline.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: out.width, height: out.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
        appliedOutput = out
        return out
    }

    private func target(like src: MTLTexture) -> MTLTexture? {
        if let o = output, o.width == src.width, o.height == src.height, o.pixelFormat == src.pixelFormat { return o }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: src.pixelFormat, width: src.width,
                                                         height: src.height, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        output = device.makeTexture(descriptor: d)
        output?.label = "Illuminatorama.spatialAA.out"
        return output
    }
}

extension IlluminatoramaRenderer {
    /// Fade the stray hits of faces thinner than a pixel, with `spatialAntiAliasing` (Daydream DH-2001). Off: `VIZ_ILLUMI_NO_STRAY_FADE=1`.
    nonisolated(unsafe) public static var strayHitsFaded = getenv("VIZ_ILLUMI_NO_STRAY_FADE") == nil

    /// **Spatial (FXAA-class) anti-aliasing of the internal-resolution HDR** for hosts that render
    /// without a temporal history. Ignored while TAA is on. Default off — byte-identical frames.
    public var spatialAntiAliasing: Bool {
        get { spatialAAPass.enabled }
        set { spatialAAPass.enabled = newValue }
    }

    /// Encoded right after the post-resolve overlay; `displaySource` then hands its output to the
    /// exposure meter, DOF, the selection outline, bloom and the tonemap.
    func encodeSpatialAA(_ cb: MTLCommandBuffer) {
        let thin = encodeThinCoverage(cb)
        spatialAAPass.encode(cb, source: displaySourceBeforeAA, normals: gbs.gbufferNormalRgh, depth: gbs.depthTexture, thin: thin,
                             exposure: exposure, meter: autoExposureEnabled ? pfx.exposureBuffer : nil, frame: frameUniformBuffer, active: !taaEnabled,
                             makeEncoder: { self.timedComputeEncoder(cb, $0) })
    }
}

import Metal
import os

/// **Automatic white balance** — a camera's AWB, measured rather than guessed: the colour of the
/// light reaching the frame's surfaces is radiance ÷ the G-buffer albedo (see
/// `IlluminatoramaAutoWhiteBalance.metal`), and the frame is re-balanced toward neutral by
/// `degree`. Every frame, no history. Runs before local tone mapping, bloom and the tonemap, so
/// the tonemap's own `whiteBalanceK` / `tint` still lean the balanced frame.
///
/// Not the eye's chromatic adaptation (`IlluminatoramaLocalToneMapping.chromaticAdaptation`):
/// that one estimates from the frame alone and counts bright sources, as an eye does. This is the
/// photographer's camera (Daydream DH-1872, the Realtor look: a white wall prints white under warm
/// evening sun, tungsten cans or a bounce off the yard).
public struct IlluminatoramaAutoWhiteBalance: Equatable, Sendable {
    /// 0 = off (the pass is not encoded — frames byte-identical); 1 = the light prints neutral.
    public var degree: Float = 0
    /// Exposed level at which a pixel counts as clipped and is left out of the estimate.
    public var clipLevel: Float = 0.95
    public init(degree: Float = 0) { self.degree = degree }
    public var isEnabled: Bool { degree.isFinite && degree > 0 }
}

@MainActor
final class IlluminatoramaAutoWhiteBalancePass {
    private static let log = Logger(subsystem: "VisualizerRendering", category: "AutoWhiteBalance")

    /// The kernels' names in `IlluminatoramaAutoWhiteBalance.metal`.
    static let kernelNames = ["illumiAWBGather", "illumiAWBEstimate", "illumiAWBApply"]
    /// Block edge (full-resolution px) the gather sums over.
    static let block = 16

    struct Params {
        var expo: SIMD4<Float>
        var sizes: SIMD4<UInt32>
        var block: SIMD4<UInt32>
    }

    let device: MTLDevice
    private let gatherPipeline: MTLComputePipelineState?
    private let estimatePipeline: MTLComputePipelineState?
    private let applyPipeline: MTLComputePipelineState?
    /// gain rgb, light colour rgb (unit luminance), pixels counted. Shared: a host or a test reads
    /// the latest completed estimate with a plain load, never a wait.
    private(set) var gainBuffer: MTLBuffer?
    private var lowRad: MTLTexture?
    private var lowAlb: MTLTexture?
    private(set) var output: MTLTexture?
    private var sizeCache: SIMD4<Int>?

    convenience init(engine: SimEngine) {
        self.init(device: engine.device, pipeline: { engine.pipeline($0) })
    }

    /// `pipeline` resolves a kernel name — the cache in the app; a runtime-compiled library in
    /// the unit tests (SwiftPM's `swift test` builds no metallib).
    init(device: MTLDevice, pipeline: (String) -> MTLComputePipelineState?) {
        self.device = device
        gatherPipeline = pipeline(Self.kernelNames[0])
        estimatePipeline = pipeline(Self.kernelNames[1])
        applyPipeline = pipeline(Self.kernelNames[2])
        gainBuffer = device.makeBuffer(length: 8 * MemoryLayout<Float>.stride, options: .storageModeShared)
        gainBuffer?.label = "Illuminatorama.awb.gain"
    }

    var isAvailable: Bool {
        gatherPipeline != nil && estimatePipeline != nil && applyPipeline != nil && gainBuffer != nil
    }

    /// The light's colour (unit luminance) the latest completed frame measured, or nil.
    var lastLightColour: SIMD3<Float>? {
        guard let b = gainBuffer else { return nil }
        let f = b.contents().assumingMemoryBound(to: Float.self)
        return f[6] > 0 ? SIMD3(f[3], f[4], f[5]) : nil
    }

    /// Encode on `source` (scene-referred HDR) and return the balanced frame — nil (nothing
    /// encoded) when off or a pipeline is missing. `albedo` is the G-buffer's albedo + metalness
    /// (any resolution); nil falls back to grey world over the unclipped pixels.
    func encode(_ cb: MTLCommandBuffer, source: MTLTexture, albedo: MTLTexture?, exposureBuffer: MTLBuffer,
                hostExposure: Float, autoExposure: Bool, settings s: IlluminatoramaAutoWhiteBalance,
                makeEncoder: (String) -> MTLComputeCommandEncoder?) -> MTLTexture? {
        guard s.isEnabled, let gatherP = gatherPipeline, let estP = estimatePipeline,
              let applyP = applyPipeline, let gain = gainBuffer else { return nil }
        let w = source.width, h = source.height
        let lowW = (w + Self.block - 1) / Self.block, lowH = (h + Self.block - 1) / Self.block
        guard ensureTextures(w, h, lowW, lowH), let lowRad, let lowAlb, let output else { return nil }

        var p = Params(
            expo: SIMD4(hostExposure, autoExposure ? 1 : 0, max(0, min(1, s.degree)), max(0.05, s.clipLevel)),
            sizes: SIMD4(UInt32(w), UInt32(h), UInt32(lowW), UInt32(lowH)),
            block: SIMD4(UInt32(Self.block), albedo != nil ? 1 : 0,
                         UInt32(albedo?.width ?? 1), UInt32(albedo?.height ?? 1)))

        guard let enc = makeEncoder("autoWhiteBalance") else { return nil }
        enc.label = "Illuminatorama.autoWhiteBalance"
        enc.setComputePipelineState(gatherP)
        enc.setTexture(source, index: 0)
        enc.setTexture(albedo ?? source, index: 1)        // unread when absent (`block.y` 0)
        enc.setTexture(lowRad, index: 2)
        enc.setTexture(lowAlb, index: 3)
        enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        enc.setBuffer(exposureBuffer, offset: 0, index: 1)
        Self.dispatch2D(enc, gatherP, lowW, lowH)

        enc.setComputePipelineState(estP)
        enc.setBuffer(gain, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: min(64, estP.maxTotalThreadsPerThreadgroup),
                                                                height: 1, depth: 1))

        enc.setComputePipelineState(applyP)
        enc.setTexture(output, index: 4)
        Self.dispatch2D(enc, applyP, w, h)
        enc.endEncoding()
        return output
    }

    private func ensureTextures(_ w: Int, _ h: Int, _ lowW: Int, _ lowH: Int) -> Bool {
        let key = SIMD4(w, h, lowW, lowH)
        if sizeCache == key, lowRad != nil, lowAlb != nil, output != nil { return true }
        func tex(_ tw: Int, _ th: Int, _ fmt: MTLPixelFormat, _ label: String) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: max(1, tw),
                                                             height: max(1, th), mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            let t = device.makeTexture(descriptor: d)
            t?.label = label
            return t
        }
        lowRad = tex(lowW, lowH, .rgba32Float, "Illuminatorama.awb.lowRad")
        lowAlb = tex(lowW, lowH, .rgba32Float, "Illuminatorama.awb.lowAlb")
        output = tex(w, h, .rgba16Float, "Illuminatorama.awb.out")
        sizeCache = key
        let ok = lowRad != nil && lowAlb != nil && output != nil
        if !ok { Self.log.error("auto white balance: texture allocation failed") }
        return ok
    }

    private static func dispatch2D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ w: Int, _ h: Int) {
        let tw = p.threadExecutionWidth
        let th = max(1, p.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }
}

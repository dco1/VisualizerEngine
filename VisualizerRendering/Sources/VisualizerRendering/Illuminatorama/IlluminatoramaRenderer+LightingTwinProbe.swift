import Foundation
import Metal

/// What the lean lighting kernel and the uber kernel wrote for ONE frame's inputs (`lightingTwinCompare`).
public struct IlluminatoramaLightingTwinResult: Sendable {
    public struct Output: Sendable {
        public let name: String
        /// Channel values compared (texels × 4).
        public let values: Int
        /// Channel values whose 16-bit float patterns differ.
        public let differing: Int
        /// Largest |lean − uber| over the finite values.
        public let maxAbs: Float
        /// Largest |lean − uber| / max(|uber|, 1e-3).
        public let maxRelative: Float
        /// Largest distance in representable 16-bit floats (1 = adjacent values: one rounding step).
        public let maxSteps: Int
        /// Values where exactly one of the two is NaN or infinite.
        public let nonFiniteMismatch: Int
    }
    public let outputs: [Output]
    /// The lean masks of the variant that ran beside the uber kernel.
    public let leanMasks: SIMD2<UInt32>
    public var identical: Bool { outputs.allSatisfy { $0.differing == 0 } }
}

/// The probe's textures: per kernel output, the uber kernel's copy and a copy of what the lean kernel wrote.
final class IlluminatoramaLightingTwin {
    struct Pair { let name: String; let index: Int; let real: MTLTexture; let uber: MTLTexture; let lean: MTLTexture }
    var pairs: [Pair] = []
    var capturedMasks: SIMD2<UInt32>?
}

/// **Lighting twin probe** — a test instrument for lean lighting. A live frame never repeats (wind, jitter,
/// temporal history), so two frames cannot show that the specialised kernel draws the uber kernel's pixels.
/// With the probe on, a frame that runs a lean variant ALSO runs the uber variant of the same flags on the
/// same bound inputs, into copies of the kernel's outputs (HDR, the SSS side buffer, and the specular / sky
/// hand-offs when the frame writes them). The copies start as the outputs' prior contents, so a texel
/// neither kernel writes compares equal. The frame's own picture is untouched: the lean kernel still writes
/// the real targets, after the uber kernel wrote the copies.
extension IlluminatoramaRenderer {

    public var lightingTwinProbeEnabled: Bool {
        get { kLighting.lightingTwinProbeEnabled }
        set { kLighting.lightingTwinProbeEnabled = newValue; if !newValue { gbs.lightingTwin = nil } }
    }

    /// Before the lighting encoder: the copies, seeded with the outputs' current contents. Nil unless the
    /// probe is on and this frame's lighting is a lean variant.
    func lightingTwinBegin(_ cb: MTLCommandBuffer, shadingRate: Bool) -> IlluminatoramaLightingTwin? {
        guard lightingTwinProbeEnabled, leanLightingEnabled, gbs.leanMasks != nil, !shadingRate,
              !aovs.aovActiveThisFrame else { return nil }
        var outs: [(String, Int, MTLTexture)] = [("hdr", 4, gbs.hdrTexture)]
        if let t = ssrs.sssDiffuseTexture { outs.append(("sssDiffuse", 20, t)) }
        if let t = specIBLHandoffTarget() { outs.append(("specIBL", 22, t)) }
        if let t = diffSkyHandoffTarget() { outs.append(("diffSky", 23, t)) }
        let twin = gbs.lightingTwin ?? IlluminatoramaLightingTwin()
        let stale = twin.pairs.count != outs.count || zip(twin.pairs, outs).contains {
            $0.real !== $1.2 || $0.uber.width != $1.2.width || $0.uber.height != $1.2.height
        }
        if stale {
            twin.pairs = outs.compactMap { name, index, real in
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: real.pixelFormat, width: real.width,
                                                                 height: real.height, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
                guard let u = device.makeTexture(descriptor: d), let l = device.makeTexture(descriptor: d) else { return nil }
                u.label = "Illuminatorama.lightingTwin.uber.\(name)"; l.label = "Illuminatorama.lightingTwin.lean.\(name)"
                return .init(name: name, index: index, real: real, uber: u, lean: l)
            }
            guard twin.pairs.count == outs.count else { return nil }
        }
        twin.capturedMasks = nil
        gbs.lightingTwin = twin
        guard let blit = cb.makeBlitCommandEncoder() else { return nil }
        blit.label = "Illuminatorama.lightingTwin.seed"
        for p in twin.pairs { blit.copy(from: p.real, to: p.uber) }
        blit.endEncoding()
        return twin
    }

    /// Inside the lighting encoder, bindings set, before the frame's own dispatch: run the uber variant of the
    /// same flags into the copies, then put the real outputs and `pipe` back. False = the frame is not running
    /// a lean variant (still compiling), so there is nothing to compare.
    func lightingTwinDispatchUber(_ enc: MTLComputeCommandEncoder, _ twin: IlluminatoramaLightingTwin,
                                  lean pipe: MTLComputePipelineState, rtSun: Bool) -> Bool {
        guard let masks = gbs.lastLightingLean, pipe === gbs.lastLightingPipeline, masks == gbs.leanMasks else { return false }
        let (key, cv) = Self.lightingFeatureConstants(ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled,
                                                      rtSunShadow: rtSun, aov: false, lean: nil)
        guard let uber = engine.pipelineCache.pipelineState(name: "illumi_lighting", device: device,
                                                            constants: cv, variantKey: key) else { return false }
        for p in twin.pairs { enc.setTexture(p.uber, index: p.index) }
        enc.setComputePipelineState(uber)
        dispatch(enc, pipeline: uber, width: width, height: height)
        for p in twin.pairs { enc.setTexture(p.real, index: p.index) }
        enc.setComputePipelineState(pipe)
        twin.capturedMasks = masks
        return true
    }

    /// After the lighting encoder: keep what the lean kernel wrote, before later passes draw over it.
    func lightingTwinEnd(_ cb: MTLCommandBuffer, _ twin: IlluminatoramaLightingTwin) {
        guard twin.capturedMasks != nil, let blit = cb.makeBlitCommandEncoder() else { return }
        blit.label = "Illuminatorama.lightingTwin.keep"
        for p in twin.pairs { blit.copy(from: p.real, to: p.lean) }
        blit.endEncoding()
    }

    /// Compare the last probed frame's two sets of outputs, value by value. Nil when no frame ran both kernels
    /// (probe off, lean lighting off, or its variant still compiling). Blocks on a readback; tests only.
    public func lightingTwinCompare() -> IlluminatoramaLightingTwinResult? {
        guard let twin = gbs.lightingTwin, let masks = twin.capturedMasks, !twin.pairs.isEmpty,
              let cb = commandQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return nil }
        var buffers: [(IlluminatoramaLightingTwin.Pair, MTLBuffer, MTLBuffer, Int)] = []
        for p in twin.pairs {
            guard p.real.pixelFormat == .rgba16Float else { continue }
            let row = p.uber.width * 8, bytes = row * p.uber.height
            guard let a = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let b = device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
            let size = MTLSize(width: p.uber.width, height: p.uber.height, depth: 1)
            for (t, buf) in [(p.uber, a), (p.lean, b)] {
                blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: size,
                          to: buf, destinationOffset: 0, destinationBytesPerRow: row, destinationBytesPerImage: bytes)
            }
            buffers.append((p, a, b, bytes / 2))
        }
        blit.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let outputs = buffers.map { p, a, b, n -> IlluminatoramaLightingTwinResult.Output in
            let u = a.contents().bindMemory(to: UInt16.self, capacity: n)
            let l = b.contents().bindMemory(to: UInt16.self, capacity: n)
            var differing = 0, nonFinite = 0
            var maxAbs: Float = 0, maxRel: Float = 0
            var maxSteps = 0
            // A half's bit pattern orders like its magnitude; the sign bit folds it onto one number line.
            func line(_ h: UInt16) -> Int { h & 0x8000 != 0 ? -Int(h & 0x7fff) : Int(h) }
            for i in 0..<n where u[i] != l[i] {
                let x = Float(Float16(bitPattern: u[i])), y = Float(Float16(bitPattern: l[i]))
                if x == y { continue }                      // +0 / −0
                differing += 1
                guard x.isFinite, y.isFinite else { if !(x.isNaN && y.isNaN) { nonFinite += 1 }; continue }
                let d = abs(x - y)
                maxAbs = max(maxAbs, d); maxRel = max(maxRel, d / max(abs(x), 1e-3))
                maxSteps = max(maxSteps, abs(line(u[i]) - line(l[i])))
            }
            return .init(name: p.name, values: n, differing: differing, maxAbs: maxAbs, maxRelative: maxRel,
                         maxSteps: maxSteps, nonFiniteMismatch: nonFinite)
        }
        return IlluminatoramaLightingTwinResult(outputs: outputs, leanMasks: masks)
    }
}

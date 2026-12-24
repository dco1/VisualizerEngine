import Foundation
import Metal

/// **Split lighting** (Daydream DH-1985). `illumi_lighting` compiled as two small kernels run back to back: the
/// tiled point / spot / area lights alone (`locals`, which stores their sum), then everything else (`base`, which
/// reads the sum where its loops stood). Term for term the one kernel's answer; the sum passes through one
/// half-float store. Why it is faster: a tile GPU sizes each thread for the kernel's widest path, so in one kernel
/// the light loops and the sun + sky + bounce code each cost the other occupancy just by being compiled together
/// (measured on an M1 Max: 4.6 ms of a 14.4 ms pass was the loops' PRESENCE, with no light reaching any tile).
extension IlluminatoramaRenderer {

    /// Off by default: a host opts in. `VIZ_ILLUMI_SPLIT_LIGHTING=0/1` overrides for A/B runs.
    nonisolated(unsafe) public static var splitLightingEnabled: Bool = {
        if let v = getenv("VIZ_ILLUMI_SPLIT_LIGHTING") { return atoi(v) != 0 }
        return false
    }()

    /// Diagnostic: 0 = both kernels (the feature), 1 = the locals kernel alone, 2 = the base kernel alone (wrong pictures: timing only).
    nonisolated(unsafe) public static var splitLightingDiagnosticPart = 0

    /// Whether the last lighting pass ran split (for tests and benches).
    public var splitLightingActive: Bool { gbs.splitLightingPair != nil && Self.splitLightingEnabled }

    /// The pair of kernels for this frame, or nil: the feature is off, lean lighting is off (a host's stills keep
    /// the one full kernel), the frame has no tiled light, something else reads the loops this frame (SSS, an AOV
    /// capture, a debug term), or a kernel is still compiling (the one kernel runs meanwhile, drawing the same pixels).
    func splitLightingPipelines(rtSun: Bool, apertureGrid: Bool = false) -> (locals: MTLComputePipelineState, base: MTLComputePipelineState)? {
        guard Self.splitLightingEnabled, gbs.leanMasks != nil, !aovs.aovActiveThisFrame, debugTerm == .normal else {
            gbs.splitLightingPair = nil; gbs.splitLightingKey = nil
            return nil
        }
        let u = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
        guard u.pointLightCount + u.spotLightCount + u.areaLightCount > 0, u.sssStrength <= 0 else {
            gbs.splitLightingPair = nil; gbs.splitLightingKey = nil
            return nil
        }
        let lean = gbs.leanMasks
        let (key, cv) = Self.lightingFeatureConstants(
            ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled, rtSunShadow: rtSun, aov: false, lean: lean)
        let fullKey = apertureGrid ? key + "-apGrid" : key
        if fullKey == gbs.splitLightingKey, let pair = gbs.splitLightingPair { return pair }
        func variant(_ part: UInt32, _ suffix: String) -> MTLComputePipelineState? {
            var p = part
            // `cv` is shared: constant 15 is overwritten per part, and the cache copies what it compiles.
            cv.setConstantValue(&p, type: .uint, index: 15)
            if blockingLightingCompile || rtSun {
                return engine.pipelineCache.pipelineState(name: "illumi_lighting", device: device,
                                                          constants: cv, variantKey: key + suffix)
            }
            return engine.pipelineCache.pipelineStateAsync(name: "illumi_lighting", device: device,
                                                           constants: cv, variantKey: key + suffix)
        }
        let locals = variant(1, "-splitLocals"), base = apertureGrid ? variant(3, "-splitBaseApGrid") : variant(2, "-splitBase")
        guard let locals, let base else { gbs.splitLightingPair = nil; gbs.splitLightingKey = nil; return nil }
        gbs.splitLightingKey = fullKey
        gbs.splitLightingPair = (locals, base)
        return (locals, base)
    }

    /// The locals pass's output, sized to the HDR target.
    func splitLocalTexture() -> MTLTexture? {
        let w = gbs.hdrTexture.width, h = gbs.hdrTexture.height
        if let t = gbs.splitLocalTexture, t.width == w, t.height == h { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        gbs.splitLocalTexture = device.makeTexture(descriptor: d)
        gbs.splitLocalTexture?.label = "Illuminatorama.lighting.locals"
        return gbs.splitLocalTexture
    }
}

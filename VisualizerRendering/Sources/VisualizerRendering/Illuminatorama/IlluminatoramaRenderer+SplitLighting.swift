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
    func splitLightingPipelines(rtSun: Bool, apertureGrid: Bool = false) -> (locals: MTLComputePipelineState, base: MTLComputePipelineState, sun: MTLComputePipelineState?, sunSmooth: MTLComputePipelineState?)? {
        guard Self.splitLightingEnabled, gbs.leanMasks != nil, !aovs.aovActiveThisFrame, debugTerm == .normal else {
            gbs.splitLightingPair = nil; gbs.splitLightingKey = nil
            return nil
        }
        let u = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
        // DH-2010 — the sun in a kernel of its own, with an edge as wide as its caster is far.
        let sunPass = sunPenumbraRadians > 0 && shadowsEnabled && !rtSun
        guard sunPass || u.pointLightCount + u.spotLightCount + u.areaLightCount > 0, u.sssStrength <= 0 else {
            gbs.splitLightingPair = nil; gbs.splitLightingKey = nil
            return nil
        }
        let lean = gbs.leanMasks
        let (key, cv) = Self.lightingFeatureConstants(
            ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled, rtSunShadow: rtSun, aov: false, lean: lean)
        let fullKey = key + (apertureGrid ? "-apGrid" : "") + (sunPass ? "-sun" : "")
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
        var sun: MTLComputePipelineState?
        var sunBase: MTLComputePipelineState?, sunSmooth: MTLComputePipelineState?
        if sunPass {
            func kernel(_ name: String) -> MTLComputePipelineState? {
                blockingLightingCompile
                    ? engine.pipelineCache.pipelineState(name: name, device: device, constants: cv, variantKey: key)
                    : engine.pipelineCache.pipelineStateAsync(name: name, device: device, constants: cv, variantKey: key)
            }
            sun = kernel("illumi_sun_light"); sunSmooth = kernel("illumi_sun_light_smooth")
            var on = true
            cv.setConstantValue(&on, type: .bool, index: 17)
            sunBase = apertureGrid ? variant(3, "-splitBaseApGridSun") : variant(2, "-splitBaseSun")
            guard sun != nil, sunSmooth != nil, sunBase != nil else { gbs.splitLightingPair = nil; gbs.splitLightingKey = nil; return nil }
        }
        guard let locals, let base = sunBase ?? base else { gbs.splitLightingPair = nil; gbs.splitLightingKey = nil; return nil }
        gbs.splitLightingKey = fullKey
        gbs.splitLightingPair = (locals, base, sun, sunSmooth)
        return (locals, base, sun, sunSmooth)
    }

    /// The sun pass's outputs, sized to the HDR target: as found (r the light, g how sharp its edge is) and smoothed.
    func sunLightTextures() -> (raw: MTLTexture, smooth: MTLTexture)? {
        let w = gbs.hdrTexture.width, h = gbs.hdrTexture.height
        if let t = gbs.sunLightTextures, t.raw.width == w, t.raw.height == h { return t }
        func make(_ format: MTLPixelFormat, _ label: String) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
            let t = device.makeTexture(descriptor: d)
            t?.label = label
            return t
        }
        guard let raw = make(.rg8Unorm, "Illuminatorama.lighting.sun.raw"), let smooth = make(.r8Unorm, "Illuminatorama.lighting.sun") else { return nil }
        gbs.sunLightTextures = (raw, smooth)
        return gbs.sunLightTextures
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

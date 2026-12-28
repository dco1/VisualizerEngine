import Foundation
import Metal
import simd

// MARK: - Froxel fog (Daydream DH-1568)
//
// Light shafts in the air for a lane with no TLAS and no frame accumulation — the raster sibling of
// the traced haze (`volumetricRTEnabled`). See IlluminatoramaFroxelFog.metal for the model.

/// Where the fog's medium is: a top-down coverage map per height band (a house's rooms, one band per
/// storey). World XZ rectangle `originXZ … originXZ + sizeXZ`, `resolution` texels each way, row = Z.
public struct IlluminatoramaFogMedium: Equatable, Sendable {
    public struct Band: Equatable, Sendable {
        public var yMin: Float
        public var yMax: Float
        /// `resolution.x × resolution.y` coverage values, row-major (row = Z, column = X), 0…255.
        public var coverage: [UInt8]
        public init(yMin: Float, yMax: Float, coverage: [UInt8]) {
            self.yMin = yMin; self.yMax = yMax; self.coverage = coverage
        }
    }
    public var originXZ: SIMD2<Float>
    public var sizeXZ: SIMD2<Float>
    public var resolution: SIMD2<Int>
    public var bands: [Band]
    public static let maxBands = 8
    public init(originXZ: SIMD2<Float>, sizeXZ: SIMD2<Float>, resolution: SIMD2<Int>, bands: [Band]) {
        self.originXZ = originXZ; self.sizeXZ = sizeXZ; self.resolution = resolution; self.bands = bands
    }
}

/// Froxel-fog knobs and GPU state, owned by the renderer as `fog`.
@MainActor
final class FroxelFogState {
    var enabled = false
    var sunEnabled = true
    var dustDensity: Float = 0
    var dustAnisotropy: Float = 0.6
    var dustAdmittanceRef: Float = 0.1
    var lampDensity: Float = 0
    var lampAnisotropy: Float = 0.5
    var lampSpotLimit = 32
    var maxDistance: Float = 40
    var nearDistance: Float = 0.2
    var tilePixels = 8
    var slices = 64
    var debugSunVisibility = false
    var maxColumns = 240
    /// The last encoded frame ran the sun term (so `counts` are that frame's).
    var sunRanLastFrame = false

    var medium: IlluminatoramaFogMedium?
    var mediumTexture: MTLTexture?
    var dummyMask: MTLTexture?
    var grid: MTLTexture?
    var counts: MTLBuffer?
    var marchPipeline: MTLComputePipelineState?
    var lampPipeline: MTLComputePipelineState?
    /// Half-resolution lamp beams (rgb) + the distance each was integrated to (a).
    var lampTexture: MTLTexture?
    var applyPipeline: MTLComputePipelineState?
    var pipelinesBuilt = false
}

extension IlluminatoramaRenderer {
    /// Mirror of the Metal `FroxelFogUniforms`.
    struct FroxelFogUniforms {
        var dust: SIMD4<Float>
        var lamp: SIMD4<Float>
        var range: SIMD4<Float>
        var maskRect: SIMD4<Float>
        var bands: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
                    SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
            = (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
        var gridW: UInt32; var gridH: UInt32; var slices: UInt32; var bandCount: UInt32
        var width: UInt32; var height: UInt32; var tile: UInt32; var debug: UInt32 = 0
    }

    /// DH-2106 — the march samples only where the mask can hold any medium. `VIZ_FROXEL_CLIP=0` = the whole ray, as before.
    public static var froxelClipsToMedium = getenv("VIZ_FROXEL_CLIP").map { String(cString: $0) != "0" } ?? true

    // ── Knobs ────────────────────────────────────────────────────────────────────────────────
    /// Froxel fog: sun shafts (from the shadow cascades) and lamp beams (from the spot shadow atlas)
    /// in the air, marched once per frame on a low-resolution view grid. No ray trace, no history.
    /// Off ⇒ no pass, byte-identical.
    public var froxelFogEnabled: Bool { get { fog.enabled } set { fog.enabled = newValue } }
    /// The grid carries the SUN term. Turn off where another pass owns the sun's shafts (the traced
    /// haze on a still) and only the lamp beams are wanted from this one.
    public var froxelFogSunEnabled: Bool { get { fog.sunEnabled } set { fog.sunEnabled = newValue } }
    /// Sunlit dust, per metre at full strength — the same quantity as `volRTDustDensity`, scaled by
    /// the same measured admittance (`froxelFogDustAdmittanceRef`).
    public var froxelFogDustDensity: Float { get { fog.dustDensity } set { fog.dustDensity = newValue } }
    public var froxelFogDustAnisotropy: Float { get { fog.dustAnisotropy } set { fog.dustAnisotropy = newValue } }
    public var froxelFogDustAdmittanceRef: Float { get { fog.dustAdmittanceRef } set { fog.dustAdmittanceRef = newValue } }
    /// Scattering coefficient the SHADOWED spot lights' beams are seen in, per metre. 0 ⇒ no lamp term.
    public var froxelFogLampDensity: Float { get { fog.lampDensity } set { fog.lampDensity = newValue } }
    public var froxelFogLampAnisotropy: Float { get { fog.lampAnisotropy } set { fog.lampAnisotropy = newValue } }
    public var froxelFogLampSpotLimit: Int { get { fog.lampSpotLimit } set { fog.lampSpotLimit = newValue } }
    /// The grid's reach along a view ray (metres); also capped by the sun cascades' reach.
    public var froxelFogMaxDistance: Float { get { fog.maxDistance } set { fog.maxDistance = newValue } }
    /// One grid column per this many pixels each way (4…32).
    public var froxelFogTilePixels: Int { get { fog.tilePixels } set { fog.tilePixels = newValue } }
    /// The grid never has more columns than this: a wider target gets a wider tile.
    public var froxelFogMaxColumns: Int { get { fog.maxColumns } set { fog.maxColumns = newValue } }
    /// Depth cells per column (16…128), exponentially spaced.
    public var froxelFogSlices: Int { get { fog.slices } set { fog.slices = newValue } }

    /// Instrument: paint each pixel with what the cascades say about its surface (green lit, red
    /// shadowed, blue uncovered) instead of adding the fog.
    public var froxelFogDebugSunVisibility: Bool { get { fog.debugSunVisibility } set { fog.debugSunVisibility = newValue } }

    /// Where the medium is. nil ⇒ open air (every cell). Uploads the coverage once per change.
    public var froxelFogMedium: IlluminatoramaFogMedium? {
        get { fog.medium }
        set {
            guard newValue != fog.medium else { return }
            fog.medium = newValue
            fog.mediumTexture = newValue.flatMap { makeFogMediumTexture($0) }
        }
    }

    /// The direct-sun admittance the last fog frame measured (sunlit / total medium in view), 0…1.
    /// Read after a blocking render.
    public var froxelFogMeasuredAdmittance: Float {
        guard fog.sunRanLastFrame, let b = fog.counts else { return 0 }
        let c = b.contents().bindMemory(to: UInt32.self, capacity: 2)
        return c[0] > 0 ? Float(c[1]) / Float(c[0]) : 0
    }

    /// Why the last fog frame did or did not run — one line, for a harness to print.
    public var froxelFogStatus: String {
        let fu = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
        let c = fog.counts.map { b -> (UInt32, UInt32) in
            let p = b.contents().bindMemory(to: UInt32.self, capacity: 2); return (p[0], p[1]) } ?? (0, 0)
        return "enabled \(fog.enabled) sun \(fog.sunEnabled) dust \(fog.dustDensity) lamp \(fog.lampDensity) "
            + "spots \(spotLights.count) (shadowed \(spotLights.filter { $0.shadowSliceIndex >= 0 }.count), frame \(fu.spotLightCount)) spotShadows \(spotShadowsEnabled) atlas \(shd.spotShadowAtlas != nil) "
            + "shadows \(shadowsEnabled) map \(shd.shadowMap != nil) sunColour \(fu.directionalLightColor) sunDir \(fu.directionalLightDir) "
            + "splits \(shd.cascadeSplitsView) medium \(fog.mediumTexture.map { "\($0.width)x\($0.height)x\($0.arrayLength)" } ?? "none") "
            + "pipelines \(fog.marchPipeline != nil)/\(fog.applyPipeline != nil) grid \(fog.grid.map { "\($0.width)x\($0.height)x\($0.depth)" } ?? "none") "
            + "counts \(c.0)/\(c.1)"
    }

    // ── Resources ────────────────────────────────────────────────────────────────────────────
    private func makeFogMediumTexture(_ m: IlluminatoramaFogMedium) -> MTLTexture? {
        let w = m.resolution.x, h = m.resolution.y
        let bands = m.bands.prefix(IlluminatoramaFogMedium.maxBands).filter { $0.coverage.count == w * h }
        guard w > 0, h > 0, !bands.isEmpty else { return nil }
        let d = MTLTextureDescriptor()
        d.textureType = .type2DArray
        d.pixelFormat = .r8Unorm
        d.width = w; d.height = h; d.arrayLength = bands.count
        d.usage = .shaderRead
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        t.label = "Illuminatorama.froxelFog.medium"
        for (i, b) in bands.enumerated() {
            b.coverage.withUnsafeBytes {
                t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, slice: i,
                          withBytes: $0.baseAddress!, bytesPerRow: w, bytesPerImage: w * h)
            }
        }
        return t
    }

    private func ensureFroxelFogResources(gridW: Int, gridH: Int, slices: Int) -> Bool {
        if !fog.pipelinesBuilt {
            fog.pipelinesBuilt = true
            if let f = engine.library?.makeFunction(name: "illumi_froxel_fog_march") {
                fog.marchPipeline = try? device.makeComputePipelineState(function: f) // gpu-ok: lazy one-time build, opt-in pass
            }
            if let f = engine.library?.makeFunction(name: "illumi_froxel_fog_lamps") {
                fog.lampPipeline = try? device.makeComputePipelineState(function: f) // gpu-ok: lazy one-time build, opt-in pass
            }
            if let f = engine.library?.makeFunction(name: "illumi_froxel_fog_apply") {
                fog.applyPipeline = try? device.makeComputePipelineState(function: f) // gpu-ok: lazy one-time build, opt-in pass
            }
            fog.counts = device.makeBuffer(length: 2 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            fog.counts?.label = "Illuminatorama.froxelFog.counts"
            let d = MTLTextureDescriptor()
            d.textureType = .type2DArray
            d.pixelFormat = .r8Unorm
            d.width = 1; d.height = 1; d.arrayLength = 1
            d.usage = .shaderRead
            d.storageMode = .shared
            fog.dummyMask = device.makeTexture(descriptor: d)
            fog.dummyMask?.label = "Illuminatorama.froxelFog.dummyMask"
        }
        if fog.grid?.width != gridW || fog.grid?.height != gridH || fog.grid?.depth != slices {
            let d = MTLTextureDescriptor()
            d.textureType = .type3D
            d.pixelFormat = .r16Float   // one number a cell: the sunlit length so far
            d.width = gridW; d.height = gridH; d.depth = slices
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            fog.grid = device.makeTexture(descriptor: d)
            fog.grid?.label = "Illuminatorama.froxelFog.grid"
        }
        let lw = max(1, (width + 1) / 2), lh = max(1, (height + 1) / 2)
        if fog.lampTexture?.width != lw || fog.lampTexture?.height != lh {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: lw, height: lh, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            fog.lampTexture = device.makeTexture(descriptor: d)
            fog.lampTexture?.label = "Illuminatorama.froxelFog.lamps"
        }
        return fog.marchPipeline != nil && fog.lampPipeline != nil && fog.applyPipeline != nil && fog.grid != nil
            && fog.lampTexture != nil
            && fog.counts != nil && fog.dummyMask != nil
    }

    // ── The pass ─────────────────────────────────────────────────────────────────────────────
    /// After the lighting has composited (and beside the other volumetric passes), before glass
    /// and TAA. No-op unless enabled AND something would light the air.
    func encodeFroxelFogPass(_ cb: MTLCommandBuffer) {
        fog.sunRanLastFrame = false
        guard fog.enabled else { return }
        let fu = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
        let sunLit = simd_reduce_max(fu.directionalLightColor) > 0 && simd_normalize(fu.directionalLightDir).y > -0.05
        let sunOn = fog.sunEnabled && fog.dustDensity > 0 && shadowsEnabled && shd.shadowMap != nil && sunLit
        let lampOn = fog.lampDensity > 0 && spotShadowsEnabled && !spotLights.isEmpty && shd.spotShadowAtlas != nil
        guard sunOn || lampOn, width > 0, height > 0 else { return }

        // Shafts are low-frequency: past `maxColumns` columns a finer grid buys nothing, so a large
        // internal target widens the tile instead of growing the grid.
        let tile = max(4, min(32, max(fog.tilePixels, (width + max(1, fog.maxColumns) - 1) / max(1, fog.maxColumns))))
        let slices = max(16, min(128, fog.slices))
        let gridW = (width + tile - 1) / tile, gridH = (height + tile - 1) / tile
        guard ensureFroxelFogResources(gridW: gridW, gridH: gridH, slices: slices),
              let march = fog.marchPipeline, let apply = fog.applyPipeline,
              let grid = fog.grid, let counts = fog.counts, let lampTex = fog.lampTexture else { return }

        // The sun term is only as deep as the cascades that prove it.
        let near = max(0.02, fog.nearDistance)
        var far = max(near * 2, fog.maxDistance)
        if sunOn {
            let reach = simd_reduce_max(SIMD3(shd.cascadeSplitsView.x, shd.cascadeSplitsView.y, shd.cascadeSplitsView.z))
            if reach > near * 2 { far = min(far, reach) }
        }
        // The lamps that can draw a beam: the spots holding a shadow slice this frame.
        var lampIndices: [UInt32] = lampOn
            ? Array(spotLights.indices.filter { spotLights[$0].shadowSliceIndex >= 0 }
                .prefix(max(0, fog.lampSpotLimit)).map(UInt32.init)) : []
        let lampCount = lampIndices.count
        if lampIndices.isEmpty { lampIndices = [0] }
        var u = FroxelFogUniforms(
            dust: SIMD4(max(0, fog.dustDensity), fog.dustAnisotropy, max(1e-4, fog.dustAdmittanceRef), sunOn ? 1 : 0),
            lamp: SIMD4(lampOn ? max(0, fog.lampDensity) : 0, fog.lampAnisotropy,
                        Float(lampCount), 0),
            range: SIMD4(near, far, Foundation.log(far / near), 0),
            maskRect: .zero,
            gridW: UInt32(gridW), gridH: UInt32(gridH), slices: UInt32(slices), bandCount: 0,
            width: UInt32(width), height: UInt32(height), tile: UInt32(tile))
        u.debug = fog.debugSunVisibility ? 1 : 0
        var maskTexture = fog.dummyMask
        if let m = fog.medium, let t = fog.mediumTexture, m.sizeXZ.x > 0, m.sizeXZ.y > 0 {
            maskTexture = t
            u.range.w = Self.froxelClipsToMedium ? 2 : 1
            u.maskRect = SIMD4(m.originXZ.x, m.originXZ.y, 1 / m.sizeXZ.x, 1 / m.sizeXZ.y)
            u.bandCount = UInt32(t.arrayLength)
            withUnsafeMutableBytes(of: &u.bands) { raw in
                let p = raw.bindMemory(to: SIMD4<Float>.self)
                for i in 0..<t.arrayLength { p[i] = SIMD4(m.bands[i].yMin, m.bands[i].yMax, 0, 0) }
            }
        }

        fog.sunRanLastFrame = sunOn
        // Cleared every fog frame: the admittance is this frame's alone.
        if let blit = cb.makeBlitCommandEncoder() {
            blit.label = "Illuminatorama.froxelFog.countsClear"
            blit.fill(buffer: counts, range: 0..<counts.length, value: 0)
            blit.endEncoding()
        }
        let uStride = MemoryLayout<FroxelFogUniforms>.stride
        // The grid carries the sun alone (lamp beams are per pixel in the apply kernel).
        if sunOn, let enc = timedComputeEncoder(cb, "froxelFog.march") {
            enc.label = "Illuminatorama.froxelFog.march"
            enc.setComputePipelineState(march)
            enc.setTexture(gbs.depthTexture, index: 0)
            enc.setTexture(grid, index: 1)
            enc.setTexture(shd.shadowMap, index: 2)
            enc.setTexture(shd.spotShadowAtlas, index: 3)
            enc.setTexture(maskTexture, index: 4)
            enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
            enc.setBytes(&u, length: uStride, index: 1)
            enc.setBuffer(spotLightBuffer, offset: 0, index: 2)
            enc.setBuffer(shd.spotProfileBuffer, offset: 0, index: 3)
            enc.setBuffer(cloudShadowBinding, offset: 0, index: 4)
            enc.setBuffer(counts, offset: 0, index: 5)
            dispatch(enc, pipeline: march, width: gridW, height: gridH)
            enc.endEncoding()
        }
        if lampCount > 0, let lamps = fog.lampPipeline, let enc = timedComputeEncoder(cb, "froxelFog.lamps") {
            enc.label = "Illuminatorama.froxelFog.lamps"
            enc.setComputePipelineState(lamps)
            enc.setTexture(gbs.depthTexture, index: 0)
            enc.setTexture(lampTex, index: 1)
            enc.setTexture(shd.spotShadowAtlas, index: 2)
            enc.setTexture(maskTexture, index: 3)
            enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
            enc.setBytes(&u, length: uStride, index: 1)
            enc.setBuffer(spotLightBuffer, offset: 0, index: 2)
            enc.setBuffer(shd.spotProfileBuffer, offset: 0, index: 3)
            enc.setBytes(&lampIndices, length: lampIndices.count * MemoryLayout<UInt32>.stride, index: 4)
            dispatch(enc, pipeline: lamps, width: lampTex.width, height: lampTex.height)
            enc.endEncoding()
        }
        if let enc = timedComputeEncoder(cb, "froxelFog.apply") {
            enc.label = "Illuminatorama.froxelFog.apply"
            enc.setComputePipelineState(apply)
            enc.setTexture(gbs.depthTexture, index: 0)
            enc.setTexture(pfx.hdrCompositeTexture, index: 1)
            enc.setTexture(grid, index: 2)
            enc.setTexture(shd.shadowMap, index: 3)
            enc.setTexture(lampTex, index: 4)
            enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
            enc.setBytes(&u, length: uStride, index: 1)
            enc.setBuffer(counts, offset: 0, index: 2)
            dispatch(enc, pipeline: apply, width: width, height: height)
            enc.endEncoding()
        }
    }
}

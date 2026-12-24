import Foundation
import Metal
import simd

/// **Window proximity, baked** (Daydream DH-1992). The interior bands' daylight grade walks every glazed opening
/// at every pixel (18 on 4000 Sunset, 1.3 ms of a 4K Draft picture) for a sum that depends on position alone.
/// The split lighting's base kernel — live canvases only — reads it from a small volume instead, re-baked only
/// when an opening changes. Every other variant keeps the exact loop.
extension IlluminatoramaRenderer {

    /// A/B lever, on by default; `VIZ_ILLUMI_APERTURE_GRID=0` starts it off.
    nonisolated(unsafe) public static var apertureGridEnabled: Bool = {
        guard let v = getenv("VIZ_ILLUMI_APERTURE_GRID") else { return true }
        return atoi(v) != 0
    }()

    /// Volumes baked since launch (tests: a camera move must bake none).
    public var apertureGridBakes: Int { lts.apertureGridBakes }

    /// Mirror of `ApertureGridParams` in IlluminatoramaApertureGrid.h.
    struct ApertureGridParams {
        var origin: SIMD4<Float> = .zero
        var invSize: SIMD4<Float> = .zero
        var count: UInt32 = 0
        var pad0: UInt32 = 0, pad1: UInt32 = 0, pad2: UInt32 = 0
    }

    /// Cells aim at 25 cm, over the openings' box plus a margin past which an opening adds next to nothing.
    static let apertureGridCell: Float = 0.25
    static let apertureGridMargin = SIMD3<Float>(8, 4, 8)
    static let apertureGridMaxDim = 128

    /// Whether the base kernel may read the volume this frame, baking it first when an opening changed.
    func prepareApertureGrid(_ cb: MTLCommandBuffer) -> Bool {
        guard Self.apertureGridEnabled, interiorApertureGradation > 0, !interiorApertures.isEmpty else { return false }
        var key: [SIMD4<Float>] = []
        key.reserveCapacity(interiorApertures.count * 2)
        for a in interiorApertures { key.append(SIMD4(a.center, a.width)); key.append(SIMD4(a.inward, a.height)) }
        if key == lts.apertureGridKey, lts.apertureGridTexture != nil { return true }
        guard let pipe = engine.pipelineCache.pipelineState(name: "illumi_aperture_grid_bake", device: device) else { return false }
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
        for a in interiorApertures { lo = simd_min(lo, a.center); hi = simd_max(hi, a.center) }
        lo -= Self.apertureGridMargin; hi += Self.apertureGridMargin
        let size = hi - lo
        func dim(_ m: Float) -> Int { min(Self.apertureGridMaxDim, max(8, Int((m / Self.apertureGridCell).rounded(.up)))) }
        let (w, h, d) = (dim(size.x), dim(size.y), dim(size.z))
        if lts.apertureGridTexture.map({ $0.width != w || $0.height != h || $0.depth != d }) ?? true {
            let t = MTLTextureDescriptor()
            t.textureType = .type3D; t.pixelFormat = .r16Float
            t.width = w; t.height = h; t.depth = d
            t.usage = [.shaderRead, .shaderWrite]; t.storageMode = .private
            lts.apertureGridTexture = device.makeTexture(descriptor: t)
            lts.apertureGridTexture?.label = "Illuminatorama.apertureGrid"
        }
        guard let tex = lts.apertureGridTexture, let enc = timedComputeEncoder(cb, "lighting.apertureGrid") else { return false }
        var g = ApertureGridParams(origin: SIMD4(lo, 0), invSize: SIMD4(1 / size, 0), count: UInt32(interiorApertures.count))
        enc.setComputePipelineState(pipe)
        enc.setBytes(&g, length: MemoryLayout<ApertureGridParams>.stride, index: 0)
        enc.setBuffer(interiorApertureBuffer, offset: 0, index: 1)
        enc.setTexture(tex, index: 0)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: d), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        enc.endEncoding()
        lts.apertureGridParams = g
        lts.apertureGridKey = key
        lts.apertureGridBakes += 1
        return true
    }

    func bindApertureGrid(_ enc: MTLComputeCommandEncoder) {
        var g = lts.apertureGridParams
        enc.setBytes(&g, length: MemoryLayout<ApertureGridParams>.stride, index: 16)
        enc.setTexture(lts.apertureGridTexture, index: 28)
    }
}

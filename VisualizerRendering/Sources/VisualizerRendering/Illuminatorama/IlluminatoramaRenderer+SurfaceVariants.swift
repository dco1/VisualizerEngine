import Foundation
import Metal
import os
import simd

/// The optional parts of the G-buffer fragment a draw needs (`kGBufferKeep`, IlluminatoramaGBufferDeform.h).
///
/// **Why (Daydream DH-2015).** One fragment carried every material the engine knows, and every solid pixel paid for its
/// size, not for what it used: on a 4K street view the maps cost 1.4 ms on their own, each other part 0.3–0.8, and all
/// of them in one function 5.2. A draw now runs the smallest variant that has every part its instances and vertices
/// use, so the pixels are the full fragment's.
public struct IlluminatoramaSurfaceFeatures: OptionSet, Hashable, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }
    /// Colour, normal (and its detail), metallic, roughness slices.
    public static let maps = Self(rawValue: 1)
    /// The maps read over three projections.
    public static let triplanar = Self(rawValue: 2)
    /// What a vertex tag switches on: soil, casing, plush, rind, leaf veins, hue cycling, glow.
    public static let tags = Self(rawValue: 4)
    /// Wood knots, pattern panels, UV warp, wear, carpet, an emission slice.
    public static let extras = Self(rawValue: 8)
    /// Bark, and the detail slice's occlusion and roughness.
    public static let relief = Self(rawValue: 16)
    public static let all = Self(rawValue: 31)
}

/// What a mesh's vertices carry for the G-buffer fragment to act on.
struct IlluminatoramaVertexTags: OptionSet {
    let rawValue: UInt8
    static let skin = Self(rawValue: 1)   // alpha 0.5–0.9 or 0.982–0.988
    static let soil = Self(rawValue: 2)   // uv.x < 0: soil, on an instance with no maps
    static let bark = Self(rawValue: 4)   // tangent.w > 1.5: bark, on an instance with no normal map

    static func scan(_ buffer: MTLBuffer, _ count: Int) -> Self {
        var skin = false, soil = false, bark = false
        let v = UnsafeRawPointer(buffer.contents()).bindMemory(to: IlluminatoramaVertex.self, capacity: count)
        for i in 0..<count {
            let a = v[i].color.w
            skin = skin || (a >= 0.5 && a < 0.9) || (a > 0.98 && a < 0.99)
            soil = soil || v[i].uv.x < -0.005
            bark = bark || v[i].tangent.w > 1.5
        }
        return Self(rawValue: (skin ? 1 : 0) | (soil ? 2 : 0) | (bark ? 4 : 0))
    }
}

/// One vertex buffer's tags, shared by the meshes over it and filled from the variant queue.
final class VertexFacts: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock()
    private var known: IlluminatoramaVertexTags?
    private var asked = false
    var tags: IlluminatoramaVertexTags? {
        get { lock.withLockUnchecked { known } }
        set { lock.withLockUnchecked { known = newValue } }
    }
    /// True for the first caller only.
    func claim() -> Bool { lock.withLockUnchecked { defer { asked = true }; return !asked } }
}

extension IlluminatoramaInstance {
    /// The parts of the fragment this instance uses on vertices tagged `tags`. Each line mirrors a condition in the
    /// shader; `SurfaceVariantTests` holds the two together by drawing both.
    func surfaceFeatures(_ tags: IlluminatoramaVertexTags) -> IlluminatoramaSurfaceFeatures {
        var f: IlluminatoramaSurfaceFeatures = []
        let mapped = albedoTextureSlice >= 0 || normalTextureSlice >= 0 || roughnessTextureSlice >= 0 || metallicTextureSlice >= 0
        if mapped { f.insert(.maps) }
        if mapped && triplanarScale > 0 { f.insert(.triplanar) }
        if tags.contains(.skin) || leafVenation != 0 || hueCycle.x > 0 || tagGlow.x > 0
            || (tags.contains(.soil) && albedoTextureSlice < 0 && roughnessTextureSlice < 0 && normalTextureSlice < 0) {
            f.insert(.tags)
        }
        if woodKnots != .zero || (antiTilingScale < 0 && patternJitter != 0 && patternCells.x >= 1) || uvWarp.w >= 0.5
            || surfaceWear > 0 || carpetMacro != .zero || emissionTextureSlice >= 0 { f.insert(.extras) }
        if detailOcclusionStrength > 0 || detailRoughnessStrength > 0
            || (tags.contains(.bark) && normalTextureSlice < 0) { f.insert(.relief) }
        return f
    }
}

/// The variants built so far, filled from a background queue.
final class IlluminatoramaSurfaceVariantCache: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock()
    private var built: [UInt32: MTLRenderPipelineState] = [:]
    private var asked: Set<UInt32> = []
    private var waiting = 0
    let queue = DispatchQueue(label: "Illuminatorama.surfaceVariants", qos: .utility)

    var pending: Int { lock.withLockUnchecked { waiting } }
    var ready: [UInt32] { lock.withLockUnchecked { built.keys.sorted() } }
    /// The variant, or nil and whether the caller is the first to ask for it.
    func find(_ key: UInt32) -> (pipeline: MTLRenderPipelineState?, first: Bool) {
        lock.withLockUnchecked {
            if let p = built[key] { return (p, false) }
            guard asked.insert(key).inserted else { return (nil, false) }
            waiting += 1
            return (nil, true)
        }
    }
    /// `mesh`'s vertex tags if they are known. A small mesh is read here; a large one in the background, and until it
    /// is done the answer is nil (the full fragment, and the same picture): a dragged wall makes a new mesh a frame.
    @MainActor func tags(of mesh: IlluminatoramaMesh) -> IlluminatoramaVertexTags? {
        let facts = mesh.vertexFacts
        if let t = facts.tags { return t }
        guard mesh.canScanVertices else { return nil }
        if mesh.vertexCount <= 4_000 { return mesh.vertexTags }
        guard facts.claim() else { return nil }
        lock.withLockUnchecked { waiting += 1 }
        nonisolated(unsafe) let buffer = mesh.vertexBuffer
        let count = mesh.vertexCount
        queue.async { [self] in
            facts.tags = .scan(buffer, count)
            lock.withLockUnchecked { waiting -= 1 }
            DispatchQueue.main.async { _ = mesh }   // held to here: a freed mesh hands its pooled buffer on
        }
        return nil
    }
    func finish(_ key: UInt32, _ p: MTLRenderPipelineState?) { lock.withLockUnchecked { built[key] = p; waiting -= 1 } }
}

extension IlluminatoramaRenderer {
    /// Host lever (Daydream DH-2015). Env `ILLUMINATORAMA_SURFACE_VARIANTS=0` turns it off.
    nonisolated(unsafe) public static var surfaceVariantsEnabled =
        getenv("ILLUMINATORAMA_SURFACE_VARIANTS").map { String(cString: $0) != "0" } ?? true

    /// Variants still compiling, and meshes still being read (their draws run the full fragment meanwhile, and look the same).
    public var surfaceVariantsPending: Int { gbs.surfaceVariants.pending }

    /// The variants built so far.
    public var surfaceVariantsReady: [IlluminatoramaSurfaceFeatures] { gbs.surfaceVariants.ready.map(IlluminatoramaSurfaceFeatures.init) }

    /// The parts of the fragment `group` needs: the union over its records in the grouped ring.
    func surfaceFeatures(of group: MeshDrawGroup, _ mesh: IlluminatoramaMesh) -> IlluminatoramaSurfaceFeatures {
        guard mesh.gpuInstanceBuffer == nil, let tags = gbs.surfaceVariants.tags(of: mesh) else { return .all }
        let p = (UnsafeRawPointer(currentInstanceBuffer.contents()) + MemoryLayout<IlluminatoramaInstance>.stride * group.start)
            .assumingMemoryBound(to: IlluminatoramaInstance.self)
        var f: IlluminatoramaSurfaceFeatures = []
        for i in 0..<group.count {
            f.formUnion(p[i].surfaceFeatures(tags))
            if f == .all { break }
        }
        return f
    }

    /// The ordinary pipeline with only `features` compiled in; nil while it builds, or if it cannot be.
    func surfaceVariant(_ features: IlluminatoramaSurfaceFeatures) -> MTLRenderPipelineState? {
        guard features != .all else { return nil }
        let cache = gbs.surfaceVariants, key = features.rawValue
        let hit = cache.find(key)
        guard hit.first else { return hit.pipeline }
        guard let library = engine.library else { cache.finish(key, nil); return nil }
        let d = MTLRenderPipelineDescriptor()
        d.label = "Illuminatorama.gbuffer.variant\(key)"
        d.colorAttachments[0].pixelFormat = .rgba16Float
        d.colorAttachments[1].pixelFormat = .rgba16Float
        d.colorAttachments[2].pixelFormat = gbufferEmissionFormat
        d.colorAttachments[3].pixelFormat = .rg16Float
        d.colorAttachments[4].pixelFormat = gbufferBitfieldFormat
        d.colorAttachments[7].pixelFormat = gbufferBitfieldFormat
        d.depthAttachmentPixelFormat = .depth32Float
        Self.declareVisBufferAttachment(d, device: device)
        nonisolated(unsafe) let desc = d
        let device = self.device
        cache.queue.async {
            let v = MTLFunctionConstantValues(), c = MTLFunctionConstantValues()
            var off = false, on = true, keep = key
            v.setConstantValue(&off, type: .bool, index: 10)
            for i in 11...13 { c.setConstantValue(&off, type: .bool, index: i) }
            c.setConstantValue(&on, type: .bool, index: 14)
            c.setConstantValue(&keep, type: .uint, index: 15)
            do {
                desc.vertexFunction = try library.makeFunction(name: "illumi_vs", constantValues: v)
                desc.fragmentFunction = try library.makeFunction(name: "illumi_fs", constantValues: c)
                cache.finish(key, try device.makeRenderPipelineState(descriptor: desc))
            } catch {
                Logger(subsystem: "Illuminatorama", category: "gbuffer").error("surface variant \(key): \(error.localizedDescription)")
                cache.finish(key, nil)
            }
        }
        return nil
    }
}

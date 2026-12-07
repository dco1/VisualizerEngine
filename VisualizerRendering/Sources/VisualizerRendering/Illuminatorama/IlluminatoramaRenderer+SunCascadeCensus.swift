import Metal
import simd

extension IlluminatoramaRenderer {
    /// One draw group's share of a sun cascade: what the cascade's own cull lets through.
    public struct SunCascadeCaster: Sendable {
        public let kind: String
        /// Index triangles × instances. For a GPU-cut mesh (`indirect`) it is the GPU's own count for
        /// this cascade from the last completed frame (capacity if its argument buffer is private).
        public let triangles: Int
        public let instances: Int
        public let indirect: Bool
        /// Signack scatter batch (many plants in one record), leaf-cutout mesh, vertex-buffer label.
        public let batched: Bool, leafCutout: Bool, label: String?
        /// Diagonal (m) of the group's cull bounds; nil = unbounded (never culled).
        public let boundsDiagonal: Float?
        /// World-space cull bounds of the group (camera census only; nil = unbounded or not recorded).
        public var boundsMin: SIMD3<Float>? = nil, boundsMax: SIMD3<Float>? = nil
    }

    /// Diagnostic (DH-1625): the draw groups each sun cascade rasterises this frame, largest first —
    /// the same kind exclusions and bounds test the cascade pass applies. Answers "what is the
    /// cascade's vertex stage processing".
    public func sunCascadeCasterCensus(top: Int = 12) -> [(triangles: Int, groups: Int, casters: [SunCascadeCaster])] {
        var out: [(triangles: Int, groups: Int, casters: [SunCascadeCaster])] = []
        for cascade in 0..<min(sunShadowCascadeCount, shd.cascadeVPs.count) {
            let clip = cullVolume(shd.cascadeVPs[cascade])
            var casters: [SunCascadeCaster] = []
            var total = 0
            for (gi, group) in gbs.meshGroups.enumerated() {
                if directionalShadowExcludedKinds.contains(group.kind) || cameraHiddenKinds.contains(group.kind) { continue }
                guard let mesh = groupMesh(gi, group), !mesh.tracedOnly else { continue }
                if let clip, gi < gbs.meshGroupCullBounds.count, clip.excludes(gbs.meshGroupCullBounds[gi]) { continue }
                let indirect = mesh.indirectDrawBuffer != nil
                let tris = indirect ? mesh.shadowTriangleEstimate(view: .cascade(cascade)) : (mesh.indexCount / 3) * group.count
                total += tris
                casters.append(SunCascadeCaster(kind: { if case .custom(let n) = group.kind { return n }; return String(describing: group.kind) }(), triangles: tris, instances: group.count, indirect: indirect,
                                                batched: mesh.gpuInstanceBuffer != nil, leafCutout: mesh.leafCutout,
                                                label: mesh.vertexBuffer.label,
                                                boundsDiagonal: { let b = gi < gbs.meshGroupCullBounds.count ? gbs.meshGroupCullBounds[gi] : .unbounded
                                                                  return b.isBounded ? simd_length(b.hi - b.lo) : nil }()))
            }
            casters.sort { $0.triangles > $1.triangles }
            out.append((total, casters.count, Array(casters.prefix(top))))
        }
        return out
    }

    /// Diagnostic (DH-1625): the draw groups the CAMERA pass rasterises this frame — the G-buffer's own
    /// frustum cull, GPU-cut meshes at the GPU's own count. Answers "whose triangles is the G-buffer's
    /// vertex stage processing".
    public func cameraDrawCensus() -> (triangles: Int, culledTriangles: Int, casters: [SunCascadeCaster]) {
        let clip = cullVolume(gbs.gbufferCullVP)
        var casters: [SunCascadeCaster] = []
        var total = 0, culled = 0
        for (gi, group) in gbs.meshGroups.enumerated() {
            if cameraHiddenKinds.contains(group.kind) { continue }
            guard let mesh = groupMesh(gi, group), !mesh.tracedOnly else { continue }
            let indirect = mesh.indirectDrawBuffer != nil
            let tris = group.count * mesh.drawnTriangleEstimate
            if let clip, gi < gbs.meshGroupCullBounds.count, clip.excludes(gbs.meshGroupCullBounds[gi]) { culled += tris; continue }
            total += tris
            casters.append(SunCascadeCaster(kind: { if case .custom(let n) = group.kind { return n }; return String(describing: group.kind) }(), triangles: tris, instances: group.count, indirect: indirect,
                                            batched: mesh.gpuInstanceBuffer != nil, leafCutout: mesh.leafCutout,
                                            label: mesh.vertexBuffer.label,
                                            boundsDiagonal: { let b = gi < gbs.meshGroupCullBounds.count ? gbs.meshGroupCullBounds[gi] : .unbounded
                                                              return b.isBounded ? simd_length(b.hi - b.lo) : nil }()))
            if gi < gbs.meshGroupCullBounds.count, gbs.meshGroupCullBounds[gi].isBounded {
                casters[casters.count - 1].boundsMin = gbs.meshGroupCullBounds[gi].lo
                casters[casters.count - 1].boundsMax = gbs.meshGroupCullBounds[gi].hi
            }
        }
        casters.sort { $0.triangles > $1.triangles }
        return (total, culled, casters)
    }
}

extension IlluminatoramaMesh {
    /// Triangles this indirect mesh draws in shadow view `view` — the records `drawMesh(pass: .shadow)`
    /// executes, read from shared memory without waiting (see `drawnTriangleEstimate`).
    func shadowTriangleEstimate(view: IlluminatoramaShadowView) -> Int {
        guard let args = indirectDrawBuffer, args.storageMode != .private else { return indexCount / 3 }
        func record(_ o: Int) -> Int {
            guard args.length >= o + 8 else { return 0 }
            var n = Int(args.contents().load(fromByteOffset: o, as: UInt32.self))
            if gpuInstanceBuffer != nil { n *= Int(args.contents().load(fromByteOffset: o + 4, as: UInt32.self)) }
            return n
        }
        let perView = shadowViewDrawOffsets.isEmpty ? nil : shadowViewDrawOffsets[view]
        var n = record(perView ?? shadowIndirectDrawOffset ?? indirectDrawOffset)
        for rec in additionalIndirectRecords { n += record(rec.offset(pass: .shadow, view: view)) }
        if let soft = softRasterDrawOffset { n += record(soft) }
        return n / 3
    }
}

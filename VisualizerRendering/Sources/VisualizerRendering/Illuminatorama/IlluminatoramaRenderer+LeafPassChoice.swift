import Metal

/// Which leaves the depth prepass is worth it for (Daydream DH-2116).
///
/// The prepass (+LeafPrepass) draws a crown twice so only its winning layer is shaded. That pays by the leaf
/// PIXELS it saves and costs by the crown's TRIANGLES: the same trees save 5 to 9 ms seen from the street and cost
/// 1 ms seen through a living-room window, where the walls hide most of them. So each leaf group's surviving pixels
/// are counted as it is drawn (the tile's own visibility counter), and a group with few of them for its triangles is
/// drawn once from the next frames on. In a dense crown the two ways settle a few leaves differently, so the line is
/// low: only a crown that is all but hidden changes lanes, and a choice a frame or two old shows nowhere.
extension IlluminatoramaRenderer {
    /// Leaf pixels per triangle below which a group is drawn once; 0 = every group keeps the prepass.
    nonisolated(unsafe) public static var leafPrepassMinPixelsPerTriangle: Float =
        getenv("ILLUMINATORAMA_LEAF_PREPASS_MIN").flatMap { Float(String(cString: $0)) } ?? 0.01

    struct LeafPassChoice {
        struct Counted { var kind: MeshKind; var triangles: Int }
        static let capacity = 1024
        var buffers: [MTLBuffer?] = [], counted: [[Counted]] = []
        var onceDepth: MTLDepthStencilState?
        var once: Set<MeshKind> = []
        /// The last counts read back, for benches and tests.
        var last: [MeshKind: (pixels: Int, triangles: Int)] = [:]
    }

    /// Leaf groups drawn without the prepass as of the last counts, and those counts.
    public var leafPassCensus: (once: Set<MeshKind>, counts: [MeshKind: (pixels: Int, triangles: Int)]) {
        (gbs.leafPassChoice.once, gbs.leafPassChoice.last)
    }

    /// A leaf drawn once: where two faces share a depth the LAST wins, as it does under a prepassed leaf's `equal`.
    func leafOnceDepthState() -> MTLDepthStencilState? {
        if let s = gbs.leafPassChoice.onceDepth { return s }
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = .lessEqual
        d.isDepthWriteEnabled = true
        gbs.leafPassChoice.onceDepth = device.makeDepthStencilState(descriptor: d)
        return gbs.leafPassChoice.onceDepth
    }

    /// The rule. A quarter of slack either way, so a group on the line does not change lanes every frame.
    nonisolated static func drawsLeavesOnce(was: Bool, pixels: Int, triangles: Int, limit: Float) -> Bool {
        Float(pixels) < Float(triangles) * limit * (was ? 1.25 : 0.8)
    }

    /// Before the pass: read what this ring slot counted when it last ran (that frame has finished: the slot is
    /// about to be written again), choose, and hand the pass its counter.
    func beginLeafPassCounts(_ pass: MTLRenderPassDescriptor) {
        let limit = Self.leafPrepassMinPixelsPerTriangle
        guard Self.leafDepthPrepassEnabled, limit > 0 else {
            if !gbs.leafPassChoice.once.isEmpty { gbs.leafPassChoice.once = [] }
            return
        }
        let slot = lts.frameRingIndex
        while gbs.leafPassChoice.buffers.count <= slot {
            gbs.leafPassChoice.buffers.append(device.makeBuffer(length: LeafPassChoice.capacity * 8, options: .storageModeShared))
            gbs.leafPassChoice.counted.append([])
        }
        guard let buffer = gbs.leafPassChoice.buffers[slot] else { return }
        let counts = buffer.contents().bindMemory(to: UInt64.self, capacity: LeafPassChoice.capacity)
        for (i, c) in gbs.leafPassChoice.counted[slot].enumerated() where c.triangles > 0 {
            let pixels = Int(clamping: counts[i])
            gbs.leafPassChoice.last[c.kind] = (pixels, c.triangles)
            if Self.drawsLeavesOnce(was: gbs.leafPassChoice.once.contains(c.kind), pixels: pixels, triangles: c.triangles, limit: limit) {
                gbs.leafPassChoice.once.insert(c.kind)
            } else { gbs.leafPassChoice.once.remove(c.kind) }
        }
        gbs.leafPassChoice.counted[slot].removeAll(keepingCapacity: true)
        pass.visibilityResultBuffer = buffer
    }

    /// Count the leaf pixels of the draws that follow, until `endLeafCount`.
    func countLeaves(_ enc: MTLRenderCommandEncoder, _ pass: MTLRenderPassDescriptor, _ kind: MeshKind, _ mesh: IlluminatoramaMesh, instances: Int) {
        guard pass.visibilityResultBuffer != nil else { return }
        let slot = lts.frameRingIndex, i = gbs.leafPassChoice.counted[slot].count
        guard i < LeafPassChoice.capacity else { return enc.setVisibilityResultMode(.disabled, offset: 0) }
        let triangles = mesh.drawnTriangleEstimate * (mesh.indirectDrawBuffer == nil ? instances : 1)
        gbs.leafPassChoice.counted[slot].append(.init(kind: kind, triangles: triangles))
        enc.setVisibilityResultMode(.counting, offset: i * 8)
    }

    func endLeafCount(_ enc: MTLRenderCommandEncoder, _ pass: MTLRenderPassDescriptor) {
        if pass.visibilityResultBuffer != nil { enc.setVisibilityResultMode(.disabled, offset: 0) }
    }
}

import simd

/// **Which mesh groups the camera pass draws, and how many triangles each feeds the vertex stage.**
///
/// A diagnostic for hosts on small GPUs: `frameDrawCensus` gives one total, which cannot say which
/// geometry owns a heavy G-buffer vertex stage (measured on an iPad mini, A20 Pro: 12 of a 30 ms
/// frame). Read after a frame; the frustum test is the camera pass's own (`shouldCull`'s clip).
extension IlluminatoramaRenderer {
    public struct DrawGroupCensusRow: Sendable {
        public let name: String
        /// Instances the camera pass draws (per-instance culling applied), or the group's count when skipped.
        public let instances: Int
        /// Triangles the vertex stage is fed for the whole group (indirect draws: the estimate).
        public let triangles: Int
        /// False when the camera pass skips the group (outside the frustum, or camera-hidden).
        public let drawn: Bool
        public let tracedOnly: Bool
    }

    public func cameraDrawGroupCensus() -> [DrawGroupCensusRow] {
        let clip = cullVolume(gbs.gbufferCullVP)
        var rows: [DrawGroupCensusRow] = []
        for (gi, g) in gbs.meshGroups.enumerated() {
            guard let m = meshes[g.kind] else { continue }
            let name: String
            switch g.kind {
            case .box: name = "box"
            case .sphere: name = "sphere"
            case .ground: name = "ground"
            case .custom(let s): name = s
            }
            var drawn = !m.tracedOnly && !cameraHiddenKinds.contains(g.kind)
            if drawn, let clip, gi < gbs.meshGroupCullBounds.count, clip.excludes(gbs.meshGroupCullBounds[gi]) { drawn = false }
            let shown = drawn ? (visibleInstanceRuns(g, m, clip, countStats: false)?.reduce(0) { $0 + $1.count } ?? g.count) : g.count
            if shown == 0 { drawn = false }
            rows.append(DrawGroupCensusRow(name: name, instances: shown, triangles: shown * m.drawnTriangleEstimate,
                                           drawn: drawn, tracedOnly: m.tracedOnly))
        }
        return rows
    }
}

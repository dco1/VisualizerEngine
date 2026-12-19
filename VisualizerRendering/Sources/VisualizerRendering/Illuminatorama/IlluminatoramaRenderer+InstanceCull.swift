import simd

// ── PER-INSTANCE CULLING IN THE CAMERA PASS ──────────────────────────────────────────────────
//
// DH-0534 culls a draw GROUP against each pass's clip volume — one box round every instance of a
// mesh. A group whose instances are spread through the house (57 recessed cans over two storeys of
// 4000 Sunset, ~9 k triangles each) never falls outside it, so the camera pass fed every can to the
// vertex stage from a kitchen that sees eight: measured on an iPad mini (A20 Pro), the G-buffer's
// vertex stage was 12 of a 30 ms frame and the cans 42 % of its triangles.
//
// Here the camera pass splits such a group into RUNS of consecutive instances whose own world
// spheres can reach the frustum, and draws each run with the instance ring bound at its first
// record. The same pure-skip argument as the group cull: a sphere grown by everything the vertex
// stage does to a position (`IlluminatoramaCullBounds.worldSphere`), wholly outside one clip
// plane, cannot produce a fragment. Shaders index instances relative to the bound offset, and the
// material-layer slot is offset by the run's first record (`layerSlotBase`), so nothing reads a
// different record than before.
extension IlluminatoramaRenderer {

    /// Groups smaller than this are drawn whole (one sphere test per draw would buy nothing).
    static let instanceCullMinCount = 2

    /// The lever (default ON). Off = every group draws all its instances, exactly DH-0534.
    public var instanceCullingEnabled: Bool {
        get { kGI.instanceCullingEnabled } set { kGI.instanceCullingEnabled = newValue }
    }

    func fillInstanceCullSpheres(_ records: UnsafePointer<IlluminatoramaInstance>, _ group: MeshDrawGroup,
                                 local: (center: SIMD3<Float>, radius: Float), wind: Float, mesh: IlluminatoramaMesh) {
        for i in 0 ..< group.count {
            let slot = group.start + i
            guard slot < gbs.instanceCullSpheres.count else { return }
            if let s = IlluminatoramaCullBounds.worldSphere(local: local, instance: records[slot], treeWindStrength: wind,
                                                           windMax: { mesh.windAttributeMax }) {
                gbs.instanceCullSpheres[slot] = SIMD4(s.center, s.radius)
            }
        }
    }

    /// Runs (first instance within the group, count) of group `gi` the camera can see, or nil to draw
    /// the whole group as one call (culling off, too small, GPU-fed instances, or every instance in view).
    func visibleInstanceRuns(_ group: MeshDrawGroup, _ mesh: IlluminatoramaMesh,
                             _ clip: IlluminatoramaClipVolume?, countStats: Bool = true) -> [(first: Int, count: Int)]? {
        guard instanceCullingEnabled, let clip, group.count >= Self.instanceCullMinCount,
              mesh.indirectDrawBuffer == nil, mesh.gpuInstanceBuffer == nil,
              group.start + group.count <= gbs.instanceCullSpheres.count else { return nil }
        var runs: [(first: Int, count: Int)] = []
        var runStart = -1, culledTris = 0
        let trisEach = mesh.indexCount / 3
        for i in 0 ..< group.count {
            let s = gbs.instanceCullSpheres[group.start + i]
            var visible = true
            if s.w >= 0 {
                var b = IlluminatoramaCullBounds.empty
                b.formUnion(center: SIMD3(s.x, s.y, s.z), radius: s.w)
                visible = !clip.excludes(b)
            }
            if visible {
                if runStart < 0 { runStart = i }
            } else {
                culledTris += trisEach
                if runStart >= 0 { runs.append((runStart, i - runStart)); runStart = -1 }
            }
        }
        if runStart == 0 { return nil }   // every instance in view: one draw, as before
        if runStart > 0 { runs.append((runStart, group.count - runStart)) }
        if countStats { visibilityCullStats.trianglesCulled += culledTris }
        return runs
    }
}

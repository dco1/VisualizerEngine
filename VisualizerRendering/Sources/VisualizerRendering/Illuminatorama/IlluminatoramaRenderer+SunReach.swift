import Metal
import simd

// WHICH CASTERS THE SUN'S MAPS NEED (Munimyni)
// ============================================
//
// The map of `sunShadowBox` covers a ball round all the view can see, and a ball is far wider than the view: on a packed
// city board most of what was drawn into it stood outside the picture and threw its shadow outside it too. A caster matters
// only if it, or the shadow it throws on the way down to the box's floor, can come between the camera's four sides. Nothing
// else is ever read: the lighting looks the map up for points the camera sees, within the filter's few texels.
//
// A caster is its world sphere (`instanceCullSpheres`, which already allows for wind and sway), its shadow that sphere moved
// along the light until all of it is under the floor. Outside one side at both ends = outside it all the way.
//
// The cascades of a host that has said what box its world stands in are the same: a ball round each slice of the view, most of it
// outside the picture where the camera looks along a street. Each map has its own margin, and its own band of distances from the
// camera, for the lighting looks each up for that band alone. A host without a box keeps every caster.
//
// The test runs in the kernel that writes the shadow draws (IlluminatoramaGPUDraws.metal), per instance: a group draws from
// its first caster that matters to its last. The CPU twin here is its oracle (`sunReachCensus`, SunReachTests). Groups the
// CPU loop encodes (GPU-cut meshes, or no indirect command buffers) are drawn as before, whole.

struct IlluminatoramaSunReach: Equatable {
    /// The camera's four sides, then the nearest and the farthest the map is looked up: unit normals pointing in, moved out by the
    /// filter's width. One that limits nothing is (0, 0, 0, 1).
    var planes: [SIMD4<Float>]
    var toSun: SIMD3<Float>
    var floor: Float

    /// A sun lower than this throws shadows too long to be worth following.
    static let lowestSun: Float = 0.05

    /// nil where the sun is too low, or a side of the view has no direction.
    /// `depths`: the distances along `view` the map answers for; nil = all of them.
    init?(viewProjection m: simd_float4x4, view: simd_float4x4 = matrix_identity_float4x4, depths: (from: Float?, to: Float?) = (nil, nil),
          toSun: SIMD3<Float>, floor: Float, margin: Float) {
        guard toSun.y >= Self.lowestSun else { return nil }
        func row(_ i: Int) -> SIMD4<Float> { SIMD4(m.columns.0[i], m.columns.1[i], m.columns.2[i], m.columns.3[i]) }
        planes = []
        for p in [row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1)] {
            let n = simd_length(SIMD3(p.x, p.y, p.z))
            guard n > 1e-9, n.isFinite, p.w.isFinite else { return nil }
            planes.append(p / n + SIMD4(0, 0, 0, margin))
        }
        let back = SIMD4(view.columns.0.z, view.columns.1.z, view.columns.2.z, view.columns.3.z)        // a point's view z: minus its distance
        planes.append(depths.from.map { -back + SIMD4(0, 0, 0, margin - $0) } ?? SIMD4(0, 0, 0, 1))
        planes.append(depths.to.map { back + SIMD4(0, 0, 0, margin + $0) } ?? SIMD4(0, 0, 0, 1))
        self.toSun = toSun; self.floor = floor
    }

    /// `gpuShadowReaches` in IlluminatoramaGPUDraws.metal: change one, change both.
    func reaches(_ s: SIMD4<Float>) -> Bool {
        if s.w < 0 { return true }
        let c = SIMD3(s.x, s.y, s.z), end = c - toSun * max(0, (c.y + s.w - floor) / toSun.y)
        return planes.allSatisfy { p in
            let n = SIMD3(p.x, p.y, p.z)
            return max(simd_dot(n, c), simd_dot(n, end)) + p.w + s.w >= 0
        }
    }
}

extension IlluminatoramaRenderer {
    /// How far from a point in view the lighting may look it up: pushed along the normal to keep a surface from shading itself (at
    /// most 12 texels for each of the filter's 3, and never over 0.25: `biasedPos` in IlluminatoramaLighting.metal), then the
    /// filter's own 3 texels, the snap's one and the temporal jitter's; a thin sheet's far side is looked up 0.03 further on.
    static func sunReachMargin(texel: Float) -> Float { min(36 * texel, 0.25) + 6 * texel + 0.03 }

    /// A/B lever (default on): where the host gives a `sunShadowBox`, each sun map draws only casters whose shadow can come into the picture.
    public var sunReachCullEnabled: Bool { get { kShadow.sunReachCullEnabled } set { kShadow.sunReachCullEnabled = newValue } }

    /// Once this frame's maps are fitted. Not where a map is kept while the camera moves (`sunCascadeTurnFrames`), nor under a
    /// penumbra, which looks further than the filter.
    func fitSunReach(maps: Int) {
        shd.sunReach = []
        guard sunReachCullEnabled, sunCascadeTurnFrames <= 1, sunPenumbraRadians <= 0, projectionShiftNDC == .zero, let box = sunShadowBox else { return }
        func texel(_ map: Int) -> Float {
            let m = shd.cascadeVPs[map], across = simd_length(SIMD3(m.columns.0.x, m.columns.1.x, m.columns.2.x))      // 2 over the map's width
            return 2 / (max(across, 1e-9) * Float(max(1, shd.shadowMap.width)))
        }
        let view = camera.viewMatrix, whole = camera.projectionMatrix * view, splits = shd.cascadeSplitsView, blend = Self.cascadeBlendFraction
        /// The view depths the lighting looks a map up for: its own slice, and where the one before fades into it (`sunVisibility`).
        /// The last answers for everything past it too.
        func depths(_ map: Int) -> (from: Float?, to: Float?) {
            guard maps > 1 else { return (nil, nil) }
            let from = map == 0 ? nil : splits[map - 1] - blend * (splits[map - 1] - (map > 1 ? splits[map - 2] : 0))
            return (from, map == maps - 1 ? nil : splits[map])
        }
        let toSun = simd_normalize(directionalLightDirection)
        let all = (0..<maps).compactMap { map in
            // Where a map fades into the next, the push along the normal grows to the next one's texels.
            IlluminatoramaSunReach(viewProjection: whole, view: view, depths: depths(map), toSun: toSun, floor: box.lo.y,
                                   margin: Self.sunReachMargin(texel: max(texel(map), texel(min(map + 1, maps - 1)))))
        }
        if all.count == maps { shd.sunReach = all }
    }

    /// This frame's instance spheres where the kernel can read them; nil (every caster draws) if there are none.
    func uploadInstanceSpheres(_ slot: GPUShadowFrameSlot) -> MTLBuffer? {
        let count = gbs.instanceCullSpheres.count, bytes = count * MemoryLayout<SIMD4<Float>>.stride
        guard count > 0, count == gbs.meshGroups.last.map({ $0.start + $0.count }) else { return nil }
        if (slot.spheres?.length ?? 0) < bytes {
            slot.spheres = device.makeBuffer(length: max(bytes + bytes / 2, 4096), options: .storageModeShared)
            slot.spheres?.label = "Illuminatorama.shadow.instanceSpheres"
        }
        guard let b = slot.spheres else { return nil }
        gbs.instanceCullSpheres.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: bytes) }
        return b
    }

    /// Diagnostic, and the kernel's oracle: the last frame's groups and triangles in one of the sun's maps, all of them and those drawn.
    public func sunReachCensus(map: Int = 0) -> (groups: Int, groupsDrawn: Int, triangles: Int, trianglesDrawn: Int)? {
        guard map < shd.sunReach.count, let clip = cullVolume(shd.cascadeVPs[map]) else { return nil }
        let reach = shd.sunReach[map]
        var out = (groups: 0, groupsDrawn: 0, triangles: 0, trianglesDrawn: 0)
        for (gi, group) in gbs.meshGroups.enumerated() {
            guard let mesh = groupMesh(gi, group), !mesh.tracedOnly, !cameraHiddenKinds.contains(group.kind),
                  !directionalShadowExcludedKinds.contains(group.kind) else { continue }
            let each = mesh.indexCount / 3, spheres = gbs.instanceCullSpheres[group.start ..< group.start + group.count]
            out.groups += 1; out.triangles += each * group.count
            guard !clip.excludes(gbs.meshGroupCullBounds[gi]), let a = spheres.firstIndex(where: reach.reaches),
                  let b = spheres.lastIndex(where: reach.reaches) else { continue }
            out.groupsDrawn += 1; out.trianglesDrawn += each * (b - a + 1)
        }
        return out
    }
}

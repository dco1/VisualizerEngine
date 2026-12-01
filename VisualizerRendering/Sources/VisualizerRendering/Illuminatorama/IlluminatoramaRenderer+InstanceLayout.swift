import Foundation

// ── The draw list's make-up, kept between frames ────────────────────────────
//
// `uploadInstances` groups the host's draws by mesh kind. Before this it did that from scratch every frame the list
// changed at all: two dictionary probes a draw (each hashing the kind's string — a `.custom` name is often 40+
// bytes), a slot key a draw for the motion-vector history (retaining the string again), the keys compared with last
// frame's, and `meshes[kind]` hashed again by every pass that draws a group. About 4 µs a draw on an iPhone 15 Pro
// for a list that had only MOVED: same kinds, same identities, same order (a turning gallery, a swinging rope).
//
// Now the make-up is kept (`InstanceLayout`): each draw's kind and identity, the grouping derived from them, the slot
// keys, and each group's mesh. A frame whose list holds that make-up (a string compare and an integer compare a draw,
// the string compare usually a pointer compare) reuses all of it and only copies the records. A frame whose make-up
// changed regroups, hashing each kind once (and not at all down a run of one kind, `MeshKind.fastHash`) and finding
// its group through a `KindIndexTable` on that hash (IlluminatoramaKindHash.swift).

extension IlluminatoramaRenderer {
    /// A mesh kind with its hash worked out once: a dictionary keyed by it hashes one integer, not the kind's string.
    struct HashedKind: Hashable {
        let kind: MeshKind
        let hash: Int
        init(_ kind: MeshKind, hash: Int) { self.kind = kind; self.hash = hash }
        static func == (a: HashedKind, b: HashedKind) -> Bool { a.hash == b.hash && a.kind == b.kind }
        func hash(into hasher: inout Hasher) { hasher.combine(hash) }
    }

    /// What `uploadInstances` derives from the draw list's make-up (each draw's kind and `persistentID`, in order).
    struct InstanceLayout {
        /// Each source draw's kind, identity and kind hash, in the host's order.
        var kinds: [MeshKind] = []
        var ids: [UInt64] = []
        var kindHashes: [Int] = []
        /// Grouped slot → source index.
        var order: [Int] = []
        var groups: [MeshDrawGroup] = []
        /// Each group's kind hash (`MeshKind.fastHash`), index-parallel to `groups`.
        var groupHashes: [Int] = []
        var groupRange: [MeshKind: Range<Int>] = [:]
        /// Who sits in each grouped slot (`alignPreviousInstances`).
        var slotKeys: [InstanceSlotKey] = []
        /// Bumped on every rebuild, so what's cached against a layout (`meshGroupMeshes`) knows when it's stale.
        var serial = 0

        /// True when `instances` has this make-up: same count, and draw by draw the same kind and identity.
        func holds(_ instances: [InstanceRef]) -> Bool {
            guard instances.count == ids.count else { return false }
            return instances.withUnsafeBufferPointer { b in
                kinds.withUnsafeBufferPointer { k in
                    ids.withUnsafeBufferPointer { d in
                        for i in 0..<b.count where b[i].persistentID != d[i] || b[i].meshKind != k[i] { return false }
                        return true
                    }
                }
            }
        }
    }

    /// The layout of `instances`, grouped by kind in first-seen order (so a stable list gives a stable buffer layout).
    /// A kind's hash (`MeshKind.fastHash`) is taken from `old` where the same source slot held the same kind, else
    /// worked out once per run of draws of one kind. Groups are found through a `KindIndexTable` (no SipHash) and the
    /// grouped order is a counting sort (no array per group).
    static func layout(of instances: [InstanceRef], reusing old: InstanceLayout) -> InstanceLayout {
        var l = InstanceLayout()
        l.serial = old.serial &+ 1
        let n = instances.count
        l.kinds.reserveCapacity(n); l.ids.reserveCapacity(n); l.kindHashes.reserveCapacity(n)
        var table = KindIndexTable(expected: max(8, old.groups.count))
        var groupOfDraw = [Int32](repeating: 0, count: n)
        var groupKinds: [MeshKind] = [], groupHashes: [Int] = [], groupCounts: [Int] = []
        var run: (kind: MeshKind, hash: Int, group: Int)?
        instances.withUnsafeBufferPointer { src in   // read in place: an `InstanceRef` copy is ~300 bytes and a retain
            guard let base = src.baseAddress else { return }
            for i in 0..<n {
                let kind = base[i].meshKind
                let hash: Int, group: Int
                if let r = run, r.kind == kind {
                    (hash, group) = (r.hash, r.group)
                } else {
                    hash = i < old.kinds.count && old.kinds[i] == kind ? old.kindHashes[i] : kind.fastHash
                    if let g = table.find(kind, hash: hash, kinds: groupKinds, hashes: groupHashes) {
                        group = g
                    } else {
                        group = groupKinds.count
                        groupKinds.append(kind); groupHashes.append(hash); groupCounts.append(0)
                        table.insert(hash: hash, index: group, hashes: groupHashes)
                    }
                    run = (kind, hash, group)
                }
                l.kinds.append(kind); l.ids.append(base[i].persistentID); l.kindHashes.append(hash)
                groupOfDraw[i] = Int32(group)
                groupCounts[group] += 1
            }
        }
        l.groups.reserveCapacity(groupKinds.count)
        l.groupRange.reserveCapacity(groupKinds.count)
        var next: [Int] = []
        next.reserveCapacity(groupKinds.count)
        var start = 0
        for g in 0..<groupKinds.count {
            l.groups.append(MeshDrawGroup(kind: groupKinds[g], start: start, count: groupCounts[g]))
            l.groupRange[groupKinds[g]] = start ..< start + groupCounts[g]
            next.append(start)
            start += groupCounts[g]
        }
        l.groupHashes = groupHashes
        l.order = [Int](repeating: 0, count: n)
        l.order.withUnsafeMutableBufferPointer { order in
            for i in 0..<n {
                let g = Int(groupOfDraw[i])
                order[next[g]] = i
                next[g] += 1
            }
        }
        l.slotKeys = groupedSlotKeys(instances, groups: l.groups, order: l.order, kindHashes: l.kindHashes)
        return l
    }

    /// Each of this frame's groups' kind hash (`MeshKind.fastHash`), index-parallel to `gbs.meshGroups`: the layout's
    /// own, else worked out (a grouping not made by `layout(of:reusing:)`). Fetch once per pass, not per group.
    func meshGroupKindHashes() -> [Int] {
        let hashes = gbs.instanceLayout.groupHashes
        if hashes.count == gbs.meshGroups.count { return hashes }
        return gbs.meshGroups.map(\.kind.fastHash)
    }

    /// `gbs.meshGroupMeshes` for this frame's groups: each group's registered mesh, looked up once per regroup or per
    /// change to the mesh table (`setMesh`, `registerMesh`, …), not once per group per pass.
    func refreshMeshGroupMeshes() {
        let key = (gbs.instanceLayout.serial, kMisc.meshesVersion)
        guard gbs.meshGroupMeshesKey != key || gbs.meshGroupMeshes.count != gbs.meshGroups.count else { return }
        // While the mesh table held, a kind that was in last frame's groups has the mesh it had: found through a
        // `KindIndexTable` over those groups (no SipHash); only a kind new to the groups reads the table.
        let tableHeld = gbs.meshGroupMeshesKey.1 == kMisc.meshesVersion
        let oldKinds = gbs.meshGroupMeshKinds, oldHashes = gbs.meshGroupMeshHashes, oldMeshes = gbs.meshGroupMeshes
        var index = KindIndexTable(expected: tableHeld ? oldKinds.count : 0)
        if tableHeld, oldMeshes.count == oldKinds.count {
            for i in 0..<oldKinds.count { index.insert(hash: oldHashes[i], index: i, hashes: oldHashes) }
        }
        let hashes = meshGroupKindHashes()
        var out: [IlluminatoramaMesh?] = [], kinds: [MeshKind] = []
        out.reserveCapacity(gbs.meshGroups.count); kinds.reserveCapacity(gbs.meshGroups.count)
        for (gi, group) in gbs.meshGroups.enumerated() {
            if index.count > 0, let i = index.find(group.kind, hash: hashes[gi], kinds: oldKinds, hashes: oldHashes) {
                out.append(oldMeshes[i])
            } else {
                out.append(meshes[group.kind])
            }
            kinds.append(group.kind)
        }
        gbs.meshGroupMeshesKey = key
        gbs.meshGroupMeshes = out
        gbs.meshGroupMeshKinds = kinds
        gbs.meshGroupMeshHashes = hashes
    }

    /// Group `gi`'s mesh: the cached one (`refreshMeshGroupMeshes`), else the table's.
    @inline(__always)
    func groupMesh(_ gi: Int, _ group: MeshDrawGroup) -> IlluminatoramaMesh? {
        gi < gbs.meshGroupMeshes.count ? gbs.meshGroupMeshes[gi] : meshes[group.kind]
    }

    /// `a == b` for two draw lists, cheaper: storage identity first (the host kept its array), then per draw the
    /// identity, kind and CPU-only fields, and the 400-odd-byte GPU record by its bytes, falling back to its ~50
    /// field-by-field compares only when the bytes differ. Bitwise-equal records are equal (a NaN field that held still
    /// counts as unchanged, as it should); bytes that differ in padding alone still compare equal through `==`.
    static func sameInstances(_ a: [InstanceRef], _ b: [InstanceRef]) -> Bool {
        guard a.count == b.count else { return false }
        let dataOffset = MemoryLayout<InstanceRef>.offset(of: \InstanceRef.data)!
        let size = MemoryLayout<IlluminatoramaInstance>.size
        return a.withUnsafeBufferPointer { pa in
            b.withUnsafeBufferPointer { pb in
                guard pa.count > 0, let ba = pa.baseAddress, let bb = pb.baseAddress else { return true }
                if ba == bb { return true }
                for i in 0..<pa.count {
                    let x = ba + i, y = bb + i
                    guard x.pointee.persistentID == y.pointee.persistentID,
                          x.pointee.lightEmission == y.pointee.lightEmission,
                          x.pointee.superquadricShape == y.pointee.superquadricShape,
                          x.pointee.meshKind == y.pointee.meshKind else { return false }
                    if memcmp(UnsafeRawPointer(x) + dataOffset, UnsafeRawPointer(y) + dataOffset, size) != 0,
                       x.pointee.data != y.pointee.data { return false }
                }
                return true
            }
        }
    }

    /// Do two draws rasterise identical shadow depth? The fields the shadow depth pass reads (the
    /// same set as `ShadowShapeKey`): mesh kind, model matrix, sway mode/lean/jostle and the field
    /// sink's tagGlow.y/.z. Read in place (no `InstanceRef` copies, which retain the mesh kind's
    /// string), cheap float fields first, the mesh kind last.
    @inline(__always)
    nonisolated static func sameShadowShape(_ x: UnsafePointer<InstanceRef>, _ y: UnsafePointer<InstanceRef>) -> Bool {
        x.pointee.data.modelMatrix == y.pointee.data.modelMatrix
            && x.pointee.data.swayMode == y.pointee.data.swayMode
            && x.pointee.data.swayLean == y.pointee.data.swayLean
            && x.pointee.data.swayJostle == y.pointee.data.swayJostle
            && x.pointee.data.tagGlow.y == y.pointee.data.tagGlow.y
            && x.pointee.data.tagGlow.z == y.pointee.data.tagGlow.z
            && x.pointee.meshKind == y.pointee.meshKind
    }

    /// Same length and every pair `sameShadowShape`.
    nonisolated static func sameShadowShapes(_ a: [InstanceRef], _ b: [InstanceRef]) -> Bool {
        a.count == b.count && firstShadowShapeDifference(a, b) == nil
    }

    /// For two lists of one length: the first index whose pair is not `sameShadowShape`, nil when every pair is.
    nonisolated static func firstShadowShapeDifference(_ a: [InstanceRef], _ b: [InstanceRef]) -> Int? {
        precondition(a.count == b.count)
        return a.withUnsafeBufferPointer { pa in
            b.withUnsafeBufferPointer { pb in
                guard let ba = pa.baseAddress, let bb = pb.baseAddress else { return nil }
                if ba == bb { return nil }
                for i in 0..<pa.count where !sameShadowShape(ba + i, bb + i) { return i }
                return nil
            }
        }
    }
}

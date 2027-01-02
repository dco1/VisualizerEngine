import simd

// ── Per-draw loops, written so they cost what their arithmetic costs ─────────────────────────────
//
// On a board of tens of thousands of draws (Munimyni's packed 96×16, iPhone 15 Pro) these ran every
// frame the list moved, and their overhead was not their work:
//   • a closure handed to `filter` / `contains(where:)` from this `@MainActor` class checks, on EVERY
//     call, that it runs on the main actor (`swift_task_isCurrentExecutor`): ~9% of the main thread;
//   • `for ref in instances` copies each ~300-byte `InstanceRef` and retains its mesh kind's string;
//   • `Set<MeshKind>.contains` hashes the kind's string (40-odd bytes of SipHash) per group per frame
//     (now `KindProbe`, IlluminatoramaKindHash.swift).
// So these walk the arrays in place, in plain loops.

extension IlluminatoramaRenderer {
    /// Does any draw set `windScale > 0`? (`instances.contains { $0.data.windScale > 0 }`.)
    nonisolated static func anyWindScaled(_ instances: [InstanceRef]) -> Bool {
        instances.withUnsafeBufferPointer { b in
            for i in 0..<b.count where b[i].data.windScale > 0 { return true }
            return false
        }
    }

    /// Does any draw sway on the shader clock, `swayMode >= 2`? (`instances.contains { $0.data.swayMode >= 2 }`.)
    nonisolated static func anySwaying(_ instances: [InstanceRef]) -> Bool {
        instances.withUnsafeBufferPointer { b in
            for i in 0..<b.count where b[i].data.swayMode >= 2 { return true }
            return false
        }
    }

    /// Indices of the pairs of `old` and `new` (same length) that rasterise different shadow depth
    /// (`!sameShadowShape`), ascending, scanning from `from` (pairs before it are known to match).
    nonisolated static func shadowShapeDifferences(_ old: [InstanceRef], _ new: [InstanceRef], from: Int = 0) -> [Int] {
        precondition(old.count == new.count)
        return old.withUnsafeBufferPointer { po in
            new.withUnsafeBufferPointer { pn in
                guard let bo = po.baseAddress, let bn = pn.baseAddress else { return [] }
                var out: [Int] = []
                for i in min(max(from, 0), pn.count) ..< pn.count where !sameShadowShape(bo + i, bn + i) { out.append(i) }
                return out
            }
        }
    }

    /// One group's cull bound (DH-0534): the union of each record's `IlluminatoramaCullBounds.worldSphere`, or
    /// `.unbounded` when one cannot be bounded. Reads the records in place. `spheres`: where each record's own sphere goes
    /// (w < 0, as it was, in a group that cannot be bounded).
    static func groupCullBounds(_ records: UnsafePointer<IlluminatoramaInstance>, count: Int,
                                local: (center: SIMD3<Float>, radius: Float), treeWindStrength: Float,
                                mesh: IlluminatoramaMesh, spheres: UnsafeMutablePointer<SIMD4<Float>>? = nil) -> IlluminatoramaCullBounds {
        var bounds = IlluminatoramaCullBounds.empty
        for i in 0..<count {
            guard let sphere = IlluminatoramaCullBounds.worldSphere(
                local: local, instance: records[i], treeWindStrength: treeWindStrength,
                windMax: { mesh.windAttributeMax }) else {
                spheres?.update(repeating: SIMD4(0, 0, 0, -1), count: i)
                return .unbounded
            }
            bounds.formUnion(center: sphere.center, radius: sphere.radius)
            spheres?[i] = SIMD4(sphere.center, sphere.radius)
        }
        return bounds
    }
}

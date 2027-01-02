import Foundation
import Metal
import XCTest
import simd
@testable import VisualizerRendering

/// The per-draw fast paths (+HotLoops.swift, `groupedSlotKeys`, the open-addressing `previousSlots`, the in-place
/// upload) must give exactly what the plain code they replaced gave: same slot keys, same pairing (repeated keys
/// included), same differing indices, same cull bounds, same uploaded bytes.
@MainActor
final class IlluminatoramaHotPathParityTests: XCTestCase {
    typealias R = IlluminatoramaRenderer

    /// A deterministic generator (no randomness between runs).
    private struct LCG {
        var s: UInt64
        mutating func next() -> UInt64 { s = s &* 6364136223846793005 &+ 1442695040888963407; return s >> 33 }
        mutating func int(_ n: Int) -> Int { Int(next() % UInt64(n)) }
        mutating func float(_ lo: Float, _ hi: Float) -> Float { lo + (hi - lo) * Float(next() % 10_000) / 10_000 }
    }

    private static let kinds: [R.MeshKind] = [.box, .sphere,
        .custom("board/piece/house-affordable-wear2-joins5"), .custom("board/piece/tower-luxury-wear0-joins0"),
        .custom("walker"), .custom("car/sedan"), .custom("lamp")]

    /// A draw list with runs of one kind, scattered kinds, named, unnamed and REPEATED identities, sway and wind.
    private func list(_ g: inout LCG, count: Int) -> [R.InstanceRef] {
        var out: [R.InstanceRef] = []
        while out.count < count {
            let kind = Self.kinds[g.int(Self.kinds.count)]
            for _ in 0 ..< 1 + g.int(6) where out.count < count {
                var m = matrix_identity_float4x4
                m.columns.0.x = g.float(0.5, 2)
                m.columns.3 = SIMD4(g.float(-20, 20), g.float(0, 3), g.float(-20, 20), 1)
                var d = IlluminatoramaInstance(modelMatrix: m)
                d.swayMode = Int32(g.int(10) == 0 ? 1 + g.int(3) : 0)
                d.swayLean = g.float(0, 0.3)
                d.windScale = g.int(8) == 0 ? 1 : 0
                let id: UInt64 = [0, 0, UInt64(1 + g.int(4)), UInt64(100 + out.count)][g.int(4)]   // 1…4 repeat
                let sq: SIMD2<Float>? = g.int(12) == 0 ? SIMD2(g.float(0.3, 2), g.float(0.3, 2)) : nil
                out.append(R.InstanceRef(meshKind: kind, data: d,
                                         superquadricShape: sq, persistentID: id))
            }
        }
        return out
    }

    func testGroupedSlotKeysMatchTheGeneralOnes() {
        var g = LCG(s: 7)
        for n in [0, 1, 5, 64, 500] {
            let l = list(&g, count: n)
            let layout = R.layout(of: l, reusing: R.InstanceLayout())
            XCTAssertEqual(layout.slotKeys, R.slotKeys(l, order: layout.order), "n=\(n)")
        }
    }

    func testPreviousSlotsMatchTheDictionaryPairing() {
        var g = LCG(s: 11)
        for (nb, nn) in [(0, 0), (0, 5), (5, 0), (1, 1), (40, 37), (300, 320), (2000, 1990)] {
            let before = list(&g, count: nb), now = list(&g, count: nn)
            let kb = R.layout(of: before, reusing: R.InstanceLayout()).slotKeys
            let kn = R.layout(of: now, reusing: R.InstanceLayout()).slotKeys
            XCTAssertEqual(R.previousSlots(now: kn, before: kb), R.previousSlotsReference(now: kn, before: kb), "\(nb)/\(nn)")
            // A list against itself and against a shifted copy of itself (a kind coming in at the front).
            XCTAssertEqual(R.previousSlots(now: kb, before: kb), R.previousSlotsReference(now: kb, before: kb))
            let shifted = R.layout(of: Array(now.prefix(3)) + before, reusing: R.InstanceLayout()).slotKeys
            XCTAssertEqual(R.previousSlots(now: shifted, before: kb), R.previousSlotsReference(now: shifted, before: kb))
        }
    }

    func testShadowShapeDifferencesMatchTheFilter() {
        var g = LCG(s: 3)
        let old = list(&g, count: 400)
        var new = old
        for _ in 0..<30 {
            let i = g.int(new.count)
            switch g.int(4) {
            case 0: new[i].data.modelMatrix.columns.3.x += 0.5
            case 1: new[i].meshKind = Self.kinds[g.int(Self.kinds.count)]
            case 2: new[i].data.swayLean += 0.1
            default: new[i].data.albedo.x += 0.1    // not a shadow-shape field
            }
        }
        let reference = (0..<old.count).filter { i in
            old.withUnsafeBufferPointer { po in new.withUnsafeBufferPointer { pn in
                !R.sameShadowShape(po.baseAddress! + i, pn.baseAddress! + i) } }
        }
        XCTAssertEqual(R.shadowShapeDifferences(old, new), reference)
        let first = R.firstShadowShapeDifference(old, new)
        XCTAssertEqual(first, reference.first)
        XCTAssertEqual(R.shadowShapeDifferences(old, new, from: first ?? 0), reference, "starting at the first difference")
        XCTAssertNil(R.firstShadowShapeDifference(old, old))
        XCTAssertEqual(R.sameShadowShapes(old, new), reference.isEmpty)
    }

    func testAnySwayingAndWindScaledMatchContains() {
        var g = LCG(s: 5)
        for n in [0, 1, 50, 300] {
            let l = list(&g, count: n)
            XCTAssertEqual(R.anySwaying(l), l.contains { $0.data.swayMode >= 2 })
            XCTAssertEqual(R.anyWindScaled(l), l.contains { $0.data.windScale > 0 })
        }
    }

    func testFastKindHashAndProbes() {
        // Equal kinds hash equal whatever their storage (native, small, bridged); a probe agrees with a set.
        let long = "board/piece/house-affordable-wear2-joins5"
        let bridged = String(NSString(string: long))
        XCTAssertEqual(R.MeshKind.custom(long).fastHash, R.MeshKind.custom(bridged).fastHash)
        XCTAssertEqual(R.MeshKind.custom("lamp").fastHash, R.MeshKind.custom(String("xlamp".dropFirst())).fastHash)
        var g = LCG(s: 13)
        var names = Set<String>()
        while names.count < 200 { names.insert("k/\(g.int(1000))/\(String(repeating: "x", count: g.int(40)))") }
        let all = names.map { R.MeshKind.custom($0) } + [.box, .sphere, .ground]
        XCTAssertGreaterThan(Set(all.map(\.fastHash)).count, all.count - 2, "hashes spread")
        for size in [0, 3, KindProbe.linearLimit, KindProbe.linearLimit + 5] {
            let members = Array(all.prefix(size))
            let probe = KindProbe(members), set = Set(members)
            XCTAssertEqual(probe.isEmpty, set.isEmpty)
            for k in all { XCTAssertEqual(probe.contains(k, hash: k.fastHash), set.contains(k)) }
        }
        // The table finds every kind it was given and nothing else.
        var table = KindIndexTable()
        var kinds: [R.MeshKind] = [], hashes: [Int] = []
        for k in all.prefix(150) {
            XCTAssertNil(table.find(k, hash: k.fastHash, kinds: kinds, hashes: hashes))
            kinds.append(k); hashes.append(k.fastHash)
            table.insert(hash: k.fastHash, index: kinds.count - 1, hashes: hashes)
        }
        for (i, k) in all.enumerated() {
            XCTAssertEqual(table.find(k, hash: k.fastHash, kinds: kinds, hashes: hashes), i < 150 ? i : nil)
        }
    }

    /// The caster diff's tally equals the dictionary one: same changed shapes, same counts, and each
    /// representative is the first draw (old list first) that showed its shape.
    func testShadowShapeTallyMatchesTheDictionary() {
        var g = LCG(s: 17)
        for round in 0..<60 {
            let old = list(&g, count: g.int(120))
            var new = old
            for _ in 0..<g.int(12) {
                switch g.int(4) {
                case 0: new.insert(list(&g, count: 1)[0], at: g.int(new.count + 1))
                case 1: if !new.isEmpty { new.remove(at: g.int(new.count)) }
                case 2: if !new.isEmpty { new[g.int(new.count)].data.modelMatrix.columns.3.y += 1 }
                default: if !new.isEmpty { new[g.int(new.count)].data.modelMatrix.columns.3.x = round % 2 == 0 ? -0.0 : .nan }
                }
            }
            let (front, back) = R.sharedShadowEnds(old, new)
            let fast = R.shadowShapeTally(old, new, front: front, back: back)
            let reference = R.shadowShapeTallyReference(old, new, front: front, back: back)
            func ref(_ c: R.ShadowShapeChange) -> R.InstanceRef { c.fromOld ? old[c.index] : new[c.index] }
            // NaN keys never equal themselves: compare those by count of entries, the rest key by key.
            let nanFree = fast.filter { R.ShadowShapeKey(ref($0)) == R.ShadowShapeKey(ref($0)) }
            XCTAssertEqual(fast.count, reference.count, "round \(round)")
            XCTAssertEqual(nanFree.count, reference.keys.filter { $0 == $0 }.count)
            for c in nanFree {
                let key = R.ShadowShapeKey(ref(c))
                XCTAssertEqual(reference[key], c.count, "round \(round)")
                // First to show it: nothing earlier in old (then new) has this shape.
                let earlier = c.fromOld ? old[front..<c.index].contains { R.ShadowShapeKey($0) == key }
                                        : old[front..<(old.count - back)].contains { R.ShadowShapeKey($0) == key }
                                          || new[front..<c.index].contains { R.ShadowShapeKey($0) == key }
                XCTAssertFalse(earlier, "round \(round)")
            }
        }
    }

    func testGroupCullBoundsMatchThePerDrawUnion() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let mesh = IlluminatoramaMesh.unitBox(device: device)
        let local = try XCTUnwrap(mesh.boundingSphere)
        var g = LCG(s: 9)
        let records = list(&g, count: 257).map(\.data)
        for wind: Float in [0, 0.8] {
            var reference = IlluminatoramaCullBounds.empty
            var bounded = true
            for r in records {
                guard let s = IlluminatoramaCullBounds.worldSphere(local: local, instance: r, treeWindStrength: wind,
                                                                   windMax: { mesh.windAttributeMax }) else { bounded = false; break }
                reference.formUnion(center: s.center, radius: s.radius)
            }
            let fast = records.withUnsafeBufferPointer {
                R.groupCullBounds($0.baseAddress!, count: $0.count, local: local, treeWindStrength: wind, mesh: mesh)
            }
            XCTAssertEqual(fast, bounded ? reference : .unbounded, "wind \(wind)")
        }
    }

    /// Through a real renderer: the grouped records and superquadric params the upload writes are the ones the
    /// copy-per-draw loop wrote, and the cull bounds are the per-draw union.
    func testUploadWritesTheSameRecordsAndParams() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1.2, 4), target: SIMD3(0, 0.2, 0), up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 4, aspect: 1, zNear: 0.05, zFar: 50)
        let r = try R(engine: .shared, width: 64, height: 64, camera: cam)
        for k in Self.kinds { r.setMesh(k, IlluminatoramaMesh.unitBox(device: r.device)) }
        var g = LCG(s: 21)
        for frame in 0..<3 {
            let l = list(&g, count: 300 + frame * 7)
            r.instances = l
            if frame == 2 { r.gbs.impostorMeshKinds = [Self.kinds[0]] }        // without one, nothing reads a draw's shape record
            _ = r.render(blocking: true)
            let order = r.gbs.instanceLayout.order
            let cur = r.currentInstanceBuffer.contents().bindMemory(to: IlluminatoramaInstance.self, capacity: l.count)
            let sq = r.superquadricParamBuffer.contents()
                .bindMemory(to: IlluminatoramaInstance.SuperquadricParam.self, capacity: l.count)
            for (slot, src) in order.enumerated() {
                XCTAssertEqual(cur[slot], l[src].data, "slot \(slot)")
                if let s = l[src].superquadricShape {
                    let e: Float = (abs(s.x - 1) < 1e-3 && abs(s.y - 1) < 1e-3) ? 1 : 0
                    XCTAssertEqual(sq[slot].invModel, simd_inverse(l[src].data.modelMatrix))
                    XCTAssertEqual(sq[slot].shape, SIMD4(s.x, s.y, e, 0))
                } else if frame == 2 {
                    XCTAssertEqual(sq[slot].invModel, matrix_identity_float4x4)
                    XCTAssertEqual(sq[slot].shape, .zero)
                }
            }
            for (gi, group) in r.gbs.meshGroups.enumerated() {
                let mesh = try XCTUnwrap(r.registeredMesh(group.kind))
                let local = try XCTUnwrap(mesh.boundingSphere)
                var b = IlluminatoramaCullBounds.empty
                var bounded = true
                for i in group.start ..< group.start + group.count {
                    guard let s = IlluminatoramaCullBounds.worldSphere(local: local, instance: cur[i],
                                                                       treeWindStrength: r.treeWindStrength,
                                                                       windMax: { mesh.windAttributeMax }) else { bounded = false; break }
                    b.formUnion(center: s.center, radius: s.radius)
                }
                XCTAssertEqual(r.gbs.meshGroupCullBounds[gi], bounded ? b : .unbounded, "group \(gi)")
                for i in group.start ..< group.start + group.count {
                    let s = bounded ? IlluminatoramaCullBounds.worldSphere(local: local, instance: cur[i], treeWindStrength: r.treeWindStrength,
                                                                           windMax: { mesh.windAttributeMax }) : nil
                    XCTAssertEqual(r.gbs.instanceCullSpheres[i], s.map { SIMD4($0.center, $0.radius) } ?? SIMD4(0, 0, 0, -1), "draw \(i)")
                }
            }
        }
    }

    /// The GPU shadow table is rebuilt every frame the draws move, now into pooled record buffers: frame by frame
    /// (boxes moving, one coming and going) the picture must match the CPU-encoded shadow draws exactly.
    func testRebuiltGPUShadowTablesDrawWhatTheCPULoopDraws() throws {
        let cam = IlluminatoramaCamera(position: SIMD3(0, 1, 4), target: .zero, up: SIMD3(0, 1, 0),
                                       fovYRadians: .pi / 3, aspect: 4.0 / 3.0, zNear: 0.05, zFar: 100)
        func make(gpu: Bool) throws -> R {
            let r = try R(engine: .shared, width: 96, height: 72, camera: cam)
            let rig = IlluminatoramaStudio.productShot
            rig.apply(to: r)
            r.setMesh(.box, IlluminatoramaMesh.unitBox(device: r.device))
            r.setMesh(.custom("mover"), IlluminatoramaMesh.unitBox(device: r.device))
            r.gpuShadowDrawsEnabled = gpu
            return r
        }
        let gpu = try make(gpu: true), cpu = try make(gpu: false)
        let base = IlluminatoramaStudio.productShot.instances()
        for frame in 0..<6 {
            var list = base
            for k in 0..<(frame % 2 == 0 ? 3 : 2) {
                var m = matrix_identity_float4x4
                m.columns.0.x = 0.3; m.columns.1.y = 0.3; m.columns.2.z = 0.3
                m.columns.3 = SIMD4(Float(k) * 0.5 - 0.5 + Float(frame) * 0.05, 0.4, 0.3, 1)
                list.insert(R.InstanceRef(meshKind: .custom("mover"), data: IlluminatoramaInstance(modelMatrix: m)),
                            at: min(1, list.count))
            }
            gpu.instances = list; cpu.instances = list
            let a = try XCTUnwrap(gpu.renderHeadless(frames: 1)), b = try XCTUnwrap(cpu.renderHeadless(frames: 1))
            XCTAssertEqual(a.bytes, b.bytes, "frame \(frame): GPU-written shadow draws differ from the CPU loop")
        }
        XCTAssertGreaterThan(gpu.gpuShadowDrawCensus.views, 0, "the GPU path must have drawn")
        XCTAssertGreaterThanOrEqual(gpu.gpuShadowDrawCensus.tables, 3, "the table must have been rebuilt as the draws moved")
        XCTAssertLessThanOrEqual(gpu.gds.recordPool.count, R.gpuShadowRecordPoolSize)
    }
}


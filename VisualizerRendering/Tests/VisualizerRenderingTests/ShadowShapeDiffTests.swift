import XCTest
import simd
@testable import VisualizerRendering

/// The caster diff (`recordShadowCasterChange`) compares draws in place and, on a length change,
/// tallies only the stretch between the shared front and back. These check that the trimmed tally
/// is the full multiset difference, and that `sameShadowShape` reads exactly the shadow fields.
@MainActor
final class ShadowShapeDiffTests: XCTestCase {
    typealias R = IlluminatoramaRenderer

    private static func ref(_ kind: String, _ x: Float, lean: Float = 0) -> R.InstanceRef {
        var d = IlluminatoramaInstance(modelMatrix: simd_float4x4(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0),
                                                                            SIMD4(0, 0, 1, 0), SIMD4(x, 0, 0, 1))))
        d.swayLean = lean
        return R.InstanceRef(meshKind: .custom(kind), data: d)
    }

    private struct Key: Hashable { let kind: R.MeshKind; let x: Float; let lean: Float }
    private static func key(_ r: R.InstanceRef) -> Key { Key(kind: r.meshKind, x: r.data.modelMatrix.columns.3.x, lean: r.data.swayLean) }

    /// old − new as a multiset, from whole lists or from slices.
    private static func diff<C: Collection>(_ old: C, _ new: C) -> [Key: Int] where C.Element == R.InstanceRef {
        var t: [Key: Int] = [:]
        for r in old { t[key(r), default: 0] += 1 }
        for r in new { t[key(r), default: 0] -= 1 }
        return t.filter { $0.value != 0 }
    }

    func testTrimmedTallyIsTheFullMultisetDifference() {
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<400 {
            // A board-like list: statics, then movers whose count changes, then accessories.
            let statics = (0..<Int.random(in: 0...40, using: &rng)).map { Self.ref("s\($0 % 5)", Float($0)) }
            let tail = (0..<Int.random(in: 0...20, using: &rng)).map { Self.ref("a\($0 % 3)", Float($0) + 0.5) }
            let moversOld = (0..<Int.random(in: 0...12, using: &rng)).map { _ in Self.ref("w", Float(Int.random(in: 0...6, using: &rng))) }
            var moversNew = moversOld
            for _ in 0..<Int.random(in: 0...4, using: &rng) {
                switch Int.random(in: 0...2, using: &rng) {
                case 0: moversNew.insert(Self.ref("w", Float(Int.random(in: 0...6, using: &rng))), at: Int.random(in: 0...moversNew.count, using: &rng))
                case 1: if !moversNew.isEmpty { moversNew.remove(at: Int.random(in: 0..<moversNew.count, using: &rng)) }
                default: if !moversNew.isEmpty { moversNew[Int.random(in: 0..<moversNew.count, using: &rng)].data.swayLean = 0.25 }
                }
            }
            let old = statics + moversOld + tail, new = statics + moversNew + tail
            let (front, back) = R.sharedShadowEnds(old, new)
            XCTAssertLessThanOrEqual(front + back, min(old.count, new.count))
            for i in 0..<front { XCTAssertEqual(Self.key(old[i]), Self.key(new[i])) }
            for j in 0..<back { XCTAssertEqual(Self.key(old[old.count - 1 - j]), Self.key(new[new.count - 1 - j])) }
            XCTAssertEqual(Self.diff(old[front..<(old.count - back)], new[front..<(new.count - back)]), Self.diff(old[...], new[...]))
        }
    }

    func testSameShadowShapeReadsTheShadowFieldsOnly() {
        let a = Self.ref("k", 1)
        var b = a
        b.data.emission = SIMD3(1, 0, 0)          // not a shadow field
        b.lightEmission = SIMD3(1, 1, 1)
        b.persistentID = 9
        XCTAssertTrue(R.sameShadowShapes([a], [b]))
        var c = a; c.data.swayLean = 0.1
        XCTAssertFalse(R.sameShadowShapes([a], [c]))
        var d = a; d.data.tagGlow.z = 2
        XCTAssertFalse(R.sameShadowShapes([a], [d]))
        XCTAssertFalse(R.sameShadowShapes([a], [Self.ref("other", 1)]))
        XCTAssertFalse(R.sameShadowShapes([a], [Self.ref("k", 2)]))
        XCTAssertFalse(R.sameShadowShapes([a], [a, a]))
    }
}

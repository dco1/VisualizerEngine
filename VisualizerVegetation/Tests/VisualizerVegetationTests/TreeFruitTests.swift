import simd
import XCTest
@testable import VisualizerVegetation

/// DH-1825 — fruit on a tree: each one its own, hung from a real twig, where it can be seen.
final class TreeFruitTests: XCTestCase {
    typealias G = ForestTreeGeometry

    /// One yard tree, baked the way the app bakes it (full detail, near-camera fill).
    static func bake(_ sp: G.Species, height: Float, seed: UInt64, age: Float = 0.55) -> (soup: G.Soup, site: G.TreeSite) {
        var s = G.Soup()
        s.skipClearingCull = true
        var rng = ForestRNG(seed: seed)
        var site = G.makeSite(p: .zero, sp: sp, h: height, detail: 1, rng: &rng)
        site.age = age
        site.foliageScale = 0.55
        site.nearCamera = true
        G.addTree(&s, site)
        return (s, site)
    }
    nonisolated(unsafe) static let orange = bake(.orange, height: 5, seed: 4)
    nonisolated(unsafe) static let lemon = bake(.lemon, height: 4.5, seed: 9)

    func testTheSameTreeBearsTheSameCropAndAnotherTreeADifferentOne() {
        let again = Self.bake(.orange, height: 5, seed: 4).soup.fruit
        let a = Self.orange.soup.fruit
        XCTAssertEqual(a.count, again.count)
        for (x, y) in zip(a, again) {
            XCTAssertEqual(x.center, y.center); XCTAssertEqual(x.radius, y.radius); XCTAssertEqual(x.seed, y.seed)
        }
        let other = Self.bake(.orange, height: 5, seed: 5).soup.fruit
        XCTAssertNotEqual(a.map(\.center), other.map(\.center), "two trees hung the same crop")
        XCTAssertEqual(Set(a.map(\.seed)).count, a.count, "two fruit share a seed")
    }

    func testEveryFruitIsItsOwn() {
        var report: [String] = []
        for (name, tree) in [("orange", Self.orange), ("lemon", Self.lemon)] {
            let f = tree.soup.fruit
            XCTAssertGreaterThan(f.count, 20, "\(name): hardly any fruit")
            let r = f.map(\.radius), mean = r.reduce(0, +) / Float(r.count)
            let sd = (r.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Float(r.count)).squareRoot()
            XCTAssertGreaterThan(sd / mean, 0.05, "\(name): the fruit are all one size")
            XCTAssertLessThan(r.max()! / r.min()!, 1.9, "\(name): a fruit twice the size of another")
            let e = f.map(\.elongate)
            XCTAssertGreaterThan(e.max()! - e.min()!, 0.06, "\(name): the fruit are all one shape")
            let ripe = f.filter { $0.ripeness > 0.95 }.count, green = f.filter { $0.ripeness < 0.25 }.count
            XCTAssertGreaterThan(Float(ripe) / Float(f.count), 0.6, "\(name): most of the crop should be ripe")
            XCTAssertLessThan(ripe, f.count, "\(name): every fruit is at the same stage")
            let tilt = f.map { acos(min(1, max(-1, -$0.axis.y))) * 180 / .pi }
            XCTAssertGreaterThan(tilt.max()! - tilt.min()!, 8, "\(name): the fruit all hang at one angle")
            let clusters = Dictionary(grouping: f, by: \.cluster).values.map(\.count)
            XCTAssertTrue(clusters.contains(1) && clusters.contains { $0 > 1 }, "\(name): want singles and clusters")
            report.append(String(format: "%@: %d fruit in %d clusters (%d of 2, %d of 3) · radius %.1f–%.1f mm (cv %.0f%%) · "
                                 + "elongate %.2f–%.2f · ripe %d / breaking %d / green %d · tilt %.0f–%.0f°",
                                 name, f.count, clusters.count, clusters.filter { $0 == 2 }.count,
                                 clusters.filter { $0 == 3 }.count, r.min()! * 1000, r.max()! * 1000, 100 * sd / mean,
                                 e.min()!, e.max()!, ripe, f.count - ripe - green, green, tilt.min()!, tilt.max()!))
        }
        print("[tree-fruit] " + report.joined(separator: "\n[tree-fruit] "))
    }

    func testFruitHangsFromATwigAtTheLeafSurfaceAndNeverThroughAnother() {
        for (name, tree) in [("orange", Self.orange), ("lemon", Self.lemon)] {
            let s = tree.soup, f = s.fruit
            let grid = G.FoliageGrid(positions: s.positions, foliage: s.foliage, from: 0)!
            let c = f.map(\.center).reduce(.zero, +) / Float(f.count)
            var shown = 0
            for x in f {
                XCTAssertTrue(s.bearingSites.indices.contains(x.site), "\(name): a fruit on no twig")
                XCTAssertEqual(x.attach, s.bearingSites[x.site].tip, "\(name): a fruit not on its twig's tip")
                XCTAssertLessThan(simd_distance(x.attach, x.node), G.FruitLook.maxShoot * 1.4 + x.radius,
                                  "\(name): a shoot longer than a shoot grows")
                XCTAssertLessThan(x.center.y, x.node.y, "\(name): a fruit standing above what it hangs from")
                XCTAssertLessThan(simd_distance(x.center, x.node), x.radius * x.elongate * 2.2 + x.radius,
                                  "\(name): a fruit far from its pedicel")
                XCTAssertGreaterThan(x.center.y - x.radius * x.elongate, tree.site.pos.y + 0.2, "\(name): fruit on the ground")
                // Seen from outside: little leaf between the fruit and open air, going outward.
                var out = x.center - c; out.y = 0
                if grid.surfaceDistance(from: x.center, along: simd_normalize(out)) < 0.15 { shown += 1 }
            }
            for i in f.indices { for j in f.indices where j > i {
                let d = simd_distance(f[i].center, f[j].center)
                XCTAssertGreaterThanOrEqual(d, (f[i].radius + f[j].radius) * 0.98,
                                            "\(name): fruit \(i) and \(j) run through each other")
            } }
            let share = Float(shown) / Float(f.count)
            print(String(format: "[tree-fruit] %@: %d of %d fruit within 15 cm of open air (%.0f%%); %d twig tips to choose from",
                         name, shown, f.count, 100 * share, s.bearingSites.count))
            XCTAssertGreaterThan(share, 0.5, "\(name): most fruit is buried in the leaves")
        }
    }

    func testMoreFruitAddsFruitWithoutMovingWhatHangs() {
        let t = Self.orange
        var look = G.look(for: .orange).fruit!
        func plan(_ count: Int) -> [G.FruitInstance] {
            look.count = count
            // The crown the tree grew is not kept, so stand one in: the twigs' own bounds.
            let tips = t.soup.bearingSites.map(\.tip)
            let lo = tips.reduce(tips[0], simd_min), hi = tips.reduce(tips[0], simd_max)
            let r = (hi - lo) * 0.5 / 0.92
            return G.planFruit(sites: t.soup.bearingSites, grid: nil, crownCenter: (lo + hi) * 0.5,
                               crownRX: r.x, crownRY: r.y, crownRZ: r.z, fruit: look,
                               height: t.site.height, age: t.site.age, groundY: 0, seed: t.site.seed)
        }
        let few = plan(30), many = plan(90)
        XCTAssertGreaterThan(many.count, few.count + 20)
        let kept = Set(many.map(\.seed))
        let moved = few.filter { !kept.contains($0.seed) }.count
        XCTAssertLessThanOrEqual(moved, few.count / 10, "asking for more fruit re-dealt the fruit already hanging")
    }

    func testABiggerCrownCarriesMoreAndASaplingNone() {
        let look = G.look(for: .orange).fruit!
        let small = G.fruitCount(look, rx: 1.0, ry: 1.0, rz: 1.0, age: 0.55, seed: 4)
        let big = G.fruitCount(look, rx: 2.4, ry: 2.2, rz: 2.6, age: 0.55, seed: 4)
        XCTAssertGreaterThan(big, small * 3)
        XCTAssertEqual(G.fruitCount(look, rx: 1.6, ry: 1.6, rz: 1.6, age: 0.03, seed: 4), 0)
        let years = (0..<40).map { G.fruitCount(look, rx: 1.6, ry: 1.6, rz: 1.6, age: 0.55, seed: UInt64($0)) }
        XCTAssertGreaterThan(Float(years.max()!) / Float(years.min()!), 1.5, "every tree bears the same crop")
        // Told how full to be, the tree's own year and age step aside: 0 is bare, 0.5 the
        // reference crop on the reference crown, 1 twice that.
        let ref = (G.FruitLook.referenceCrownArea / (4 * .pi)).squareRoot()
        func told(_ f: Float) -> Int { G.fruitCount(look, rx: ref, ry: ref, rz: ref, age: 0.03, seed: 4, fullness: f) }
        XCTAssertEqual(told(0), 0); XCTAssertEqual(told(0.5), look.count); XCTAssertEqual(told(1), 2 * look.count)
    }

    func testAFruitIsAClosedBodyFacingOutwardAndNotASphere() {
        for form in [G.FruitForm.orange, .lemon] {
            var look = G.look(for: form == .orange ? .orange : .lemon).fruit!
            look.form = form
            var s = G.Soup()
            s.skipClearingCull = true
            s.foliageMark = 1
            let f = G.FruitInstance(site: -1, cluster: 0, attach: SIMD3(0, 3.1, 0), node: SIMD3(0, 3.05, 0),
                                    center: SIMD3(0, 3, 0), axis: simd_normalize(SIMD3(0.2, -1, 0.1)),
                                    radius: look.radius, elongate: look.elongate, ripeness: 0.6, seed: 77)
            let profile = G.FruitProfile(form: form, elongate: f.elongate, seed: f.seed)
            let rings = G.fruitRings(detail: 1)
            let bodyTris = 28 * 2 * (rings.count - 2)
            G.emitFruit(&s, f, look: look)
            XCTAssertGreaterThan(s.triangleCount, bodyTris)
            // The body: every edge shared by exactly two triangles, volume positive by its winding.
            var edges: [SIMD2<UInt64>: Int] = [:]
            func key(_ p: SIMD3<Float>) -> UInt64 {
                let q = SIMD3<Int64>(Int64((p.x * 1e5).rounded()), Int64((p.y * 1e5).rounded()), Int64((p.z * 1e5).rounded()))
                return UInt64(bitPattern: q.x &* 73856093 ^ q.y &* 19349663 ^ q.z &* 83492791)
            }
            var volume: Float = 0
            var outwardAgrees = 0
            for t in 0..<bodyTris {
                let p = (0..<3).map { s.positions[Int(s.indices[t * 3 + $0])] }
                let n = (0..<3).map { s.normals[Int(s.indices[t * 3 + $0])] }
                volume += simd_dot(p[0] - f.center, simd_cross(p[1] - f.center, p[2] - f.center)) / 6
                if simd_dot(simd_cross(p[1] - p[0], p[2] - p[0]), n[0] + n[1] + n[2]) > 0 { outwardAgrees += 1 }
                for k in 0..<3 {
                    let a = key(p[k]), b = key(p[(k + 1) % 3])
                    edges[SIMD2(min(a, b), max(a, b)), default: 0] += 1
                }
            }
            XCTAssertTrue(edges.values.allSatisfy { $0 == 2 }, "\(form): the body is not closed")
            XCTAssertEqual(outwardAgrees, bodyTris, "\(form): winding and normals disagree")
            // The calyx too: its faces look out of the stem end, so a single-sided draw keeps them.
            for t in bodyTris..<(bodyTris + 20) {
                let p = (0..<3).map { s.positions[Int(s.indices[t * 3 + $0])] }
                XCTAssertLessThan(simd_dot(simd_cross(p[1] - p[0], p[2] - p[0]), f.axis), 0,
                                  "\(form): sepal triangle \(t - bodyTris) faces into the fruit")
            }
            let sphere = 4 / 3 * Float.pi * pow(f.radius, 3) * f.elongate
            XCTAssertGreaterThan(volume, 0.6 * sphere); XCTAssertLessThan(volume, 1.15 * sphere)
            // Not an ellipsoid: the stem end is sunk, and a lemon's blossom end stands out.
            XCTAssertLessThan(profile.point(0).s, 0); XCTAssertGreaterThan(profile.point(0).s, -profile.polar)
            if form == .lemon { XCTAssertGreaterThan(profile.point(.pi).s, profile.polar + 0.1) }
            XCTAssertTrue(s.foliage.allSatisfy { $0 > 0.5 }, "fruit must ride the leaf class")
            XCTAssertTrue(s.colors.contains { $0.y > $0.x }, "\(form): no green on a half-ripe fruit or its calyx")
        }
    }

    func testATreeWithoutFruitRecordsNothing() {
        let oak = Self.bake(.oak, height: 6, seed: 3).soup
        XCTAssertTrue(oak.bearingSites.isEmpty); XCTAssertTrue(oak.fruit.isEmpty)
        let elder = Self.bake(.elderberry, height: 4, seed: 3).soup
        XCTAssertGreaterThan(elder.fruit.count, 40, "the elder lost its flower heads")
        XCTAssertTrue(elder.fruit.allSatisfy { $0.axis.y < -0.3 }, "a flower head should face up and out")
    }
}

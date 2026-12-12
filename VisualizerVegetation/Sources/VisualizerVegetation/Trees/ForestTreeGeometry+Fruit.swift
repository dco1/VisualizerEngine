import Foundation
import VisualizerMaterials
import simd

// Fruit borne in a crown: WHERE it hangs and how each one differs from its neighbour.
// The body itself is in `ForestTreeGeometry+FruitBody.swift`.
//
// A fruit is never dropped at a random point inside the leaves. The crown records the tip of
// every terminal twig as it grows (`Soup.bearingSites`); a fruit hangs from one of those, on a
// short drooping shoot that carries it out to where the leaves actually end (measured from the
// tree's own foliage, `FoliageGrid`), singly or in a cluster of two or three.
//
// Seeding. Every site has its own draw and every fruit its own stream, both hashed from the
// tree's seed — nothing is read off one shared sequence. So the crop is the same every bake, two
// trees of one species never match, and asking for more fruit ADDS fruit: the ones already
// hanging stay where they are.
extension ForestTreeGeometry {

    /// The tip of a terminal twig — a place fruit can hang.
    public struct BearingSite: Sendable {
        public var tip: SIMD3<Float>
        public var along: SIMD3<Float>      // unit twig direction at the tip
    }

    /// One fruit, fully decided: what `emitFruit` draws and what a test can measure.
    public struct FruitInstance: Sendable {
        public var site: Int                // index into the bearing sites; −1 = not on a twig
        public var cluster: Int             // fruit sharing a shoot share this
        public var attach: SIMD3<Float>     // where its shoot leaves the twig
        public var node: SIMD3<Float>       // end of the shoot — the pedicel hangs from here
        public var center: SIMD3<Float>
        public var axis: SIMD3<Float>       // unit, stem end → blossom end
        public var radius: Float            // equatorial, metres
        public var elongate: Float          // polar ÷ equatorial
        public var ripeness: Float          // 0 green … 1 ripe
        public var seed: UInt64
    }

    /// A fruit off its tree — in a bowl, on a counter: centred on `center`, its blossom end
    /// along `axis`, with `stalk` metres of stem still on it and no shoot.
    public static func loneFruit(center: SIMD3<Float>, axis: SIMD3<Float>, radius: Float, elongate: Float,
                                 ripeness: Float, seed: UInt64, form: FruitForm, stalk: Float) -> FruitInstance {
        let a = simd_normalize(axis)
        let profile = FruitProfile(form: form, elongate: elongate, seed: seed)
        let node = center - a * (profile.stemPole * radius + stalk)
        return FruitInstance(site: -1, cluster: 0, attach: node, node: node, center: center, axis: a,
                             radius: radius, elongate: elongate, ripeness: ripeness, seed: seed)
    }

    // MARK: - Seeding

    /// A well-mixed 64-bit hash of up to three words (SplitMix64 finaliser).
    @inline(__always)
    public static func fruitHash(_ a: UInt64, _ b: UInt64, _ c: UInt64 = 0) -> UInt64 {
        var z = a ^ (b &* 0x9E37_79B9_7F4A_7C15) ^ (c &* 0xC2B2_AE3D_27D4_EB4F)
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    @inline(__always)
    static func unit01(_ h: UInt64) -> Float { Float(h >> 40) * (1.0 / Float(1 << 24)) }

    static let fruitStream: UInt64 = 0x00F7_017F_7017_F701

    // MARK: - Where the leaves are

    /// The tree's own foliage as a coarse occupancy grid, so a fruit can be hung where the leaves
    /// END rather than where a formula says the crown should be.
    public struct FoliageGrid: Sendable {
        public let lo: SIMD3<Float>
        public let cell: Float
        public let nx: Int, ny: Int, nz: Int
        var cells: [Bool]

        /// From the foliage vertices in `positions[from...]`. Nil when there are none.
        public init?(positions: [SIMD3<Float>], foliage: [Float], from: Int, cell wanted: Float = 0.10) {
            var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
            var any = false
            for i in from..<positions.count where foliage[i] > 0.5 {
                lo = simd_min(lo, positions[i]); hi = simd_max(hi, positions[i]); any = true
            }
            guard any else { return nil }
            let span = hi - lo
            let cell = max(wanted, max(span.x, span.y, span.z) / 96)      // never more than 96 a side
            self.lo = lo; self.cell = cell
            nx = Int(span.x / cell) + 1; ny = Int(span.y / cell) + 1; nz = Int(span.z / cell) + 1
            cells = [Bool](repeating: false, count: nx * ny * nz)
            for i in from..<positions.count where foliage[i] > 0.5 {
                let q = (positions[i] - lo) / cell
                cells[(Int(q.z) * ny + Int(q.y)) * nx + Int(q.x)] = true
            }
        }

        public func occupied(_ p: SIMD3<Float>) -> Bool {
            let q = (p - lo) / cell
            guard q.x >= 0, q.y >= 0, q.z >= 0 else { return false }
            let x = Int(q.x), y = Int(q.y), z = Int(q.z)
            guard x < nx, y < ny, z < nz else { return false }
            return cells[(z * ny + y) * nx + x]
        }

        /// How many of the 27 cells round `p` hold leaf.
        public func leavesAround(_ p: SIMD3<Float>) -> Int {
            var n = 0
            for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                if occupied(p + SIMD3<Float>(Float(dx), Float(dy), Float(dz)) * cell) { n += 1 }
            } } }
            return n
        }

        /// How far from `p` along `d` the leaves run before `gap` metres of open air.
        public func surfaceDistance(from p: SIMD3<Float>, along d: SIMD3<Float>,
                                    maxDistance: Float = 1.4, gap: Float = 0.26) -> Float {
            var last: Float = 0
            var t: Float = 0
            let step = cell * 0.5
            while t <= maxDistance {
                if occupied(p + d * t) { last = t } else if t - last >= gap { return last }
                t += step
            }
            return maxDistance
        }
    }

    // MARK: - The plan

    /// The area of the crown's envelope, m² (Thomsen's ellipsoid approximation).
    static func crownEnvelopeArea(rx: Float, ry: Float, rz: Float) -> Float {
        let p: Float = 1.6075
        let s = (pow(rx * ry, p) + pow(rx * rz, p) + pow(ry * rz, p)) / 3
        return 4 * .pi * pow(s, 1 / p)
    }

    /// How many fruit this crown carries: `fruit.count` on the reference crown at an ordinary
    /// crop, more on a bigger one. `fullness` (0 none … 1 laden, 0.5 ordinary) sets the crop
    /// outright; with none given it is the tree's own year — 0.65× to 1.3× — and a sapling
    /// bears nothing.
    public static func fruitCount(_ fruit: FruitLook, rx: Float, ry: Float, rz: Float,
                                  age: Float, seed: UInt64, fullness: Float? = nil) -> Int {
        let area = crownEnvelopeArea(rx: rx, ry: ry, rz: rz)
        let size = min(3.0, max(0.2, area / FruitLook.referenceCrownArea))
        let crop: Float
        if let fullness { crop = 2 * min(1, max(0, fullness)) }
        else if fruit.placement == .hanging {
            crop = (0.65 + 0.65 * unit01(fruitHash(seed, fruitStream, 1))) * smoothstep(0.06, 0.28, age)
        } else { crop = 1 }
        return Int((Float(fruit.count) * size * crop).rounded())
    }

    /// Decide every fruit on one tree. Pure: the same inputs give the same crop.
    ///
    /// Hanging fruit goes to twig tips, weighted toward the ones nearest the outside of the leaf
    /// mass, the lower two thirds of the crown, and the tree's heavier side; each chosen tip
    /// carries one to three fruit on a shoot that droops out to the leaf surface. A tip is
    /// skipped when its fruit would touch fruit already hung or reach the ground.
    public static func planFruit(sites: [BearingSite], grid: FoliageGrid?,
                                 crownCenter c: SIMD3<Float>,
                                 crownRX rx: Float, crownRY ry: Float, crownRZ rz: Float,
                                 fruit: FruitLook, height: Float, age: Float,
                                 groundY: Float, seed: UInt64,
                                 fullness: Float? = nil) -> [FruitInstance] {
        let want = fruitCount(fruit, rx: rx, ry: ry, rz: rz, age: age, seed: seed, fullness: fullness)
        guard want > 0 else { return [] }
        guard fruit.placement == .hanging, !sites.isEmpty else {
            return planCrowning(count: want, crownCenter: c, rx: rx, ry: ry, rz: rz,
                                fruit: fruit, height: height, seed: seed)
        }
        // Life-size on anything a person can walk under; a little smaller on a tub-sized tree.
        let base = fruit.radius * min(1.0, max(0.75, height / 4.0))
        let radii = SIMD3<Float>(max(rx, 0.1), max(ry, 0.1), max(rz, 0.1))
        let up = SIMD3<Float>(0, 1, 0)
        let heavyAz = 2 * Float.pi * unit01(fruitHash(seed, fruitStream, 2))
        // The share of the crop that is fully ripe; the rest is breaking colour or still green.
        let ripeShare = 0.74 + 0.20 * unit01(fruitHash(seed, fruitStream, 3))

        struct Candidate { var site: Int; var key: Float; var out: SIMD3<Float>; var depth: Float }
        var candidates: [Candidate] = []
        candidates.reserveCapacity(sites.count)
        for (i, site) in sites.enumerated() {
            let rel = (site.tip - c) / radii
            let rn = simd_length(rel)
            guard rn > 0.15 else { continue }                      // the trunk's own tuft
            let cosT = rel.y / rn
            var flat = SIMD3<Float>(site.tip.x - c.x, 0, site.tip.z - c.z)
            flat = safeNormalize(flat, fallback: SIMD3<Float>(1, 0, 0))
            // Outward and a little down: the way a laden shoot leaves the crown.
            let out = simd_normalize(flat + up * min(0.25, max(-0.7, cosT * 0.6)))
            let depth = grid?.surfaceDistance(from: site.tip, along: out) ?? max(0, 1 - rn) * rx
            let near = exp(-depth / 0.22)                          // outside of the leaf mass
            let low = 1 - 0.92 * smoothstep(0.30, 0.80, cosT)      // little hangs from the top
            let side = 1 + 0.35 * cos(atan2(flat.z, flat.x) - heavyAz)
            let w = max(1e-5, near * low * side)
            // Weighted pick without replacement: the smallest keys win, whatever the count.
            let u = max(1e-7, unit01(fruitHash(seed, fruitStream ^ 0xA5, UInt64(i))))
            candidates.append(Candidate(site: i, key: -log(u) / w, out: out, depth: depth))
        }
        candidates.sort { $0.key != $1.key ? $0.key < $1.key : $0.site < $1.site }

        var placed: [FruitInstance] = []
        placed.reserveCapacity(want)
        var cluster = 0
        for cand in candidates where placed.count < want {
            let site = sites[cand.site]
            var rng = ForestRNG(seed: fruitHash(seed, fruitStream ^ 0x5EED, UInt64(cand.site)))
            let roll = rng.unit()
            let members = min(want - placed.count, roll < 0.62 ? 1 : (roll < 0.90 ? 2 : 3))
            // The shoot: out to the leaf surface (most fruit shows) or short of it (some hides).
            let showing = rng.unit() < 0.62
            let reach = cand.depth * (showing ? 0.70 + 0.28 * rng.unit() : 0.30 + 0.40 * rng.unit())
            var shootLen = min(FruitLook.maxShoot, reach)
            let shootDir = simd_normalize(cand.out + site.along * 0.5 - up * 0.2)
            func nodeAt(_ len: Float) -> SIMD3<Float> {
                site.tip + shootDir * len - up * (0.25 * len + 0.3 * base)
            }
            // A fruit hangs AMONG leaves: draw the shoot back until there are some round its end.
            if let grid {
                for _ in 0..<3 where grid.leavesAround(nodeAt(shootLen)) < 4 { shootLen *= 0.5 }
            }
            let node = nodeAt(shootLen)
            let spin = rng.unit() * 2 * Float.pi

            var group: [FruitInstance] = []
            for k in 0..<members {
                let fseed = fruitHash(seed, UInt64(cand.site) &+ 1, UInt64(k) &+ 0xF2)
                var fr = ForestRNG(seed: fseed)
                // Ripeness first: green fruit is still filling out, so it is the small one.
                let stage = fr.unit()
                let ripeness: Float
                if stage < ripeShare { ripeness = 1 }
                else if stage < ripeShare + (1 - ripeShare) * 0.65 { ripeness = 0.35 + 0.40 * fr.unit() }
                else { ripeness = 0.20 * fr.unit() }
                let grown = 0.74 + 0.26 * smoothstep(0.0, 0.7, ripeness)
                let size = (0.86 + 0.14 * (fr.unit() + fr.unit())) * grown * (members > 1 ? 0.94 : 1)
                let r = base * size
                let e = fruit.elongate * (0.93 + 0.14 * fr.unit())
                let pedicel = r * (0.25 + 0.35 * fr.unit())
                // Cluster-mates stand round the shoot's end; a single hangs straight under it.
                let ring: Float = members == 1 ? 0 : (members == 2 ? 1.02 : 1.18)
                let az = spin + Float(k) / Float(members) * 2 * Float.pi
                let sideways = SIMD3<Float>(cos(az), 0, sin(az))
                let lean = SIMD3<Float>(fr.unit() - 0.5, 0, fr.unit() - 0.5) * 0.5
                var axis = simd_normalize(-up + lean + sideways * (ring > 0 ? 0.22 : 0))
                let drop = pedicel + r * e
                let center = node + sideways * (ring * r) + axis * drop
                           - up * (members > 1 ? 0.35 * r * fr.unit() : 0)
                axis = simd_normalize(center - node)
                group.append(FruitInstance(site: cand.site, cluster: cluster, attach: site.tip,
                                           node: node, center: center, axis: axis, radius: r,
                                           elongate: e, ripeness: ripeness, seed: fseed))
            }
            // Refuse a cluster that would touch fruit already hung, or hang into the ground.
            let clear = group.allSatisfy { f in
                f.center.y - f.radius * f.elongate > groundY + 0.20
                    && placed.allSatisfy { simd_distance($0.center, f.center) >= ($0.radius + f.radius) * 1.35 }
            }
            guard clear else { continue }
            placed += group
            cluster += 1
        }
        return placed
    }

    /// Flower heads carried on the OUTSIDE of the upper crown, facing up and out (elderflower).
    static func planCrowning(count: Int, crownCenter c: SIMD3<Float>, rx: Float, ry: Float, rz: Float,
                             fruit: FruitLook, height: Float, seed: UInt64) -> [FruitInstance] {
        let base = fruit.radius * min(Float(1.25), max(Float(0.7), height / 6.5))
        let hanging = fruit.placement == .hanging
        return (0..<count).map { i in
            let fseed = fruitHash(seed, fruitStream ^ 0xC0, UInt64(i))
            var rng = ForestRNG(seed: fseed)
            let az = rng.unit() * 2 * Float.pi
            // A flower head: the upper dome, on the surface. Fruit with no twig to hang from
            // (a crown too coarse to have any): the outer-lower crown, a little inside it.
            let cosT = hanging ? -0.68 + rng.unit() * 0.86 : 0.05 + rng.unit() * 0.90
            let sinT = (1 - cosT * cosT).squareRoot()
            let rad = hanging ? 0.58 + rng.unit() * 0.34 : 0.90 + rng.unit() * 0.12
            let dir = SIMD3<Float>(cos(az) * sinT, cosT, sin(az) * sinT)
            let p = c + dir * SIMD3<Float>(rx, ry, rz) * rad
            let r = base * (hanging ? 0.86 + 0.28 * rng.unit() : 0.78 + 0.44 * rng.unit())
            let normal = safeNormalize(dir / SIMD3<Float>(rx, ry, rz), fallback: SIMD3<Float>(0, 1, 0))
            let axis = hanging ? SIMD3<Float>(0, -1, 0)
                               : -simd_normalize(SIMD3<Float>(0, 1, 0) * 0.8 + normal * 0.6)
            return FruitInstance(site: -1, cluster: i, attach: p, node: p, center: p, axis: axis,
                                 radius: r, elongate: fruit.elongate, ripeness: 1, seed: fseed)
        }
    }

    // MARK: - Emission

    /// Hang this tree's fruit: plan it against the twigs and leaves the tree has just grown, then
    /// draw each one. `foliageFrom` is the tree's first vertex in the soup. Fruit rides the LEAF
    /// shading class (never the bark shader) and each fruit — body, calyx, pedicel and shoot — is
    /// one card, so a coarser cut removes a whole fruit rather than tearing one. No new draw.
    public static func emitCrownFruit(_ s: inout Soup,
                                      crownCenter: SIMD3<Float>,
                                      crownRX: Float, crownRY: Float, crownRZ: Float,
                                      fruit: FruitLook, site: TreeSite, foliageFrom: Int) {
        let grid = fruit.placement == .hanging
            ? FoliageGrid(positions: s.positions, foliage: s.foliage, from: foliageFrom) : nil
        let plan = planFruit(sites: s.bearingSites, grid: grid, crownCenter: crownCenter,
                             crownRX: crownRX, crownRY: crownRY, crownRZ: crownRZ,
                             fruit: fruit, height: site.height, age: site.age,
                             groundY: site.pos.y, seed: site.seed, fullness: site.fruitFullness)
        s.fruit += plan
        let prevFoliage = s.foliageMark
        s.foliageMark = 1
        defer { s.foliageMark = prevFoliage }
        s.debugClass = 6                        // a foliage class (cosmetic — for the hero probe)
        defer { s.debugClass = 0 }
        for f in plan {
            s.nextCardID &+= 1
            let prevCard = s.cardMark
            s.cardMark = s.nextCardID
            if fruit.form != .cyme { s.fruitCards.insert(s.nextCardID) }
            emitFruit(&s, f, look: fruit, detail: site.detail)
            s.cardMark = prevCard
        }
    }
}

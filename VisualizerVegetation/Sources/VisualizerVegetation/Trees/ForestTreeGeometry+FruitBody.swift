import Foundation
import VisualizerMaterials
import simd

// One fruit's geometry: a profile of revolution about its stem axis (never a scaled sphere), a
// calyx, a pedicel and the shoot it hangs from. Every number that makes one fruit differ from the
// next is drawn from the fruit's own seed.
extension ForestTreeGeometry {

    /// What kind of body a `FruitLook` draws.
    public enum FruitForm: Sendable {
        /// Round, a touch flattened at the poles, a dimple under the calyx, a navel opposite.
        case orange
        /// Drawn out, shouldered at the stem, a nipple at the blossom end.
        case lemon
        /// A flat-topped flower head (elderflower): a squashed cushion, no stem parts.
        case cyme
    }

    /// One fruit's outline, in units of its equatorial radius. `theta` runs 0 (stem end) → π
    /// (blossom end); `r` is the distance from the axis, `s` the distance along it.
    public struct FruitProfile: Sendable {
        public var polar: Float             // polar semi-axis
        public var shoulder: Float          // < 1 squares the shoulders, 1 = an ellipse
        public var stemDimple: Float        // how far the stem end is sunk
        public var neck: Float              // how much the stem end is drawn in (lemon)
        public var nipple: Float            // how far the blossom end stands out (lemon)
        public var navel: Float             // how far the blossom end is sunk (orange)
        public var pear: Float              // ± moves the widest point toward the blossom / stem end
        public var cheek: Float             // one side fuller than the other
        public var cheekAz: Float
        public var lump: Float = 0          // how uneven the rind is
        public var lumpPhase = SIMD3<Float>.zero
        public var crease: Float = 0        // furrows gathered round the stem (orange)

        public init(form: FruitForm, elongate: Float, seed: UInt64) {
            var rng = ForestRNG(seed: fruitHash(seed, 0x5AFE_F00D))
            polar = elongate
            cheek = 0.015 + 0.035 * rng.unit()
            cheekAz = rng.unit() * 2 * .pi
            pear = (rng.unit() - 0.5) * 0.10
            lump = 0.010 + 0.014 * rng.unit()
            lumpPhase = SIMD3(rng.unit(), rng.unit(), rng.unit()) * (2 * .pi)
            switch form {
            case .orange:
                shoulder = 0.86 + 0.08 * rng.unit()
                stemDimple = 0.025 + 0.025 * rng.unit()
                neck = 0; nipple = 0
                navel = 0.02 + 0.05 * rng.unit()
                crease = 0.006 + 0.012 * rng.unit()
            case .lemon:
                shoulder = 0.96 + 0.06 * rng.unit()
                stemDimple = 0.02 + 0.03 * rng.unit()
                neck = 0.30 + 0.45 * rng.unit()
                nipple = 0.17 + 0.15 * rng.unit()
                navel = 0
                pear += 0.05
            case .cyme:
                shoulder = 1; stemDimple = 0; neck = 0; nipple = 0; navel = 0
                pear = 0; cheek = 0; lump = 0
            }
        }

        public func point(_ theta: Float) -> (r: Float, s: Float) {
            let sinT = sin(theta), cosT = cos(theta)
            let toBlossom = Float.pi - theta
            var r = pow(max(0, sinT), shoulder) * (1 - pear * cosT)
            r *= 1 - 0.35 * neck * exp(-(theta * theta) / (0.55 * 0.55))
            var s = -polar * cosT
            s += stemDimple * exp(-(theta * theta) / (0.42 * 0.42))
            s += nipple * exp(-(toBlossom * toBlossom) / (0.26 * 0.26))
            s -= navel * exp(-(toBlossom * toBlossom) / (0.22 * 0.22))
            return (r, s)
        }

        /// The rind's own unevenness at (`theta`, `phi`): a factor on the distance from the axis.
        /// No fruit is a solid of revolution — a few broad lumps, one fuller side, and on an
        /// orange the creases that gather round the stem. Fades to 1 at both poles.
        public func swell(_ theta: Float, _ phi: Float) -> Float {
            let sinT = max(0, sin(theta))
            var k = 1 + cheek * cos(phi - cheekAz) * sinT
            k += lump * sinT * sinT * cos(2 * phi + lumpPhase.x)
            k += 0.7 * lump * sinT * sinT * sinT * cos(3 * phi + lumpPhase.y)
            k += 0.8 * lump * sinT * sin(2 * theta + lumpPhase.z) * cos(phi + lumpPhase.x)
            if crease > 0 {
                let ring = exp(-pow((theta - 0.40) / 0.22, 2))
                k -= crease * ring * max(0, cos(7 * phi + lumpPhase.y))
            }
            return k
        }

        /// The stem end's distance from the centre, along the axis.
        public var stemPole: Float { polar - stemDimple }
    }

    /// The vertex alpha that asks the renderer for citrus rind on a fruit's triangles
    /// (`IlluminatoramaGBufferCitrus.h`). A host writes it for the cards in `Soup.fruitCards`.
    public static let fruitRindAlpha: Float = 0.985

    /// `emitFruit(detail:)` at or above this cuts a fruit finely enough to fill a frame: a product
    /// shot, not a tree (a yard crown carries a hundred, each a few dozen pixels across).
    public static let fruitCloseUpDetail: Float = 2

    /// The rings a fruit is cut into, stem end → blossom end: closer together at the two ends,
    /// where the dimple and the nipple are.
    static func fruitRings(detail: Float) -> [Float] {
        if detail >= fruitCloseUpDetail {           // every interval of the yard cut, halved
            let yard = fruitRings(detail: 1)
            return zip(yard, yard.dropFirst()).flatMap { [$0, ($0 + $1) / 2] } + [.pi]
        }
        return detail >= 0.85
            ? [0, 0.09, 0.19, 0.30, 0.43, 0.60, 0.82, 1.08, 1.37, 1.67,
               1.97, 2.24, 2.48, 2.68, 2.84, 2.95, 3.05, .pi]
            : [0, 0.30, 0.85, 1.57, 2.29, 2.84, .pi]
    }

    /// Draw one planned fruit into the soup: body, calyx, shoot + pedicel. Returns how many
    /// triangles the body took — they come first, and are a closed solid on their own.
    @discardableResult
    public static func emitFruit(_ s: inout Soup, _ f: FruitInstance, look: FruitLook, detail: Float = 1) -> Int {
        let firstIndex = s.indices.count
        let profile = FruitProfile(form: look.form, elongate: f.elongate, seed: f.seed)
        var rng = ForestRNG(seed: fruitHash(f.seed, 0xC010_12))
        let a = f.axis
        let helper: SIMD3<Float> = abs(a.y) < 0.95 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
        let u = simd_normalize(simd_cross(helper, a))
        let v = simd_cross(a, u)                                  // u × v = a
        let R = f.radius

        // ── Colour ───────────────────────────────────────────────────────────
        // Constant for a flower head (its cream is stated in exact 8-bit steps on purpose).
        // A fruit: its own tone, ripening from the blossom end, a deeper cheek toward the sky,
        // darker in the dimple, and a little uneven everywhere.
        let plain = look.form == .cyme
        let tone = 0.93 + 0.14 * rng.unit()
        let warm = (rng.unit() - 0.4) * 0.12            // a little toward red, or toward yellow
        var ripe = look.color * tone
        ripe.y *= 1 - warm
        func colour(theta: Float, phi: Float, normal n: SIMD3<Float>) -> SIMD3<Float> {
            guard !plain else { return look.color }
            let along = theta / .pi
            let local = smoothstep(0, 1, (f.ripeness - 0.5) * 2.2 + 0.5 + 0.35 * (along - 0.5))
            var c = look.unripe + (ripe - look.unripe) * local
            c *= 1 + 0.07 * n.y                                        // sky-side cheek
            c *= 1 - 0.30 * exp(-(theta * theta) / (0.22 * 0.22))      // under the calyx
            if profile.navel > 0 { c *= 1 - 0.22 * exp(-pow(Float.pi - theta, 2) / (0.12 * 0.12)) }
            let h = fruitHash(f.seed, UInt64(theta * 977), UInt64((phi + 7) * 613))
            return c * (0.975 + 0.05 * unit01(h))
        }

        // ── Body ─────────────────────────────────────────────────────────────
        // A flower head is a small flat cushion seen among leaves, and a crown carries hundreds:
        // it takes the coarse body, which keeps the heaviest elderberry inside its triangle budget.
        let lon = plain ? 10 : detail >= Self.fruitCloseUpDetail ? 64 : max(6, lod(28, detail))
        let rings = fruitRings(detail: plain ? 0 : detail)
        func skin(_ theta: Float, _ phi: Float) -> SIMD3<Float> {
            let (r0, s0) = profile.point(theta)
            return f.center + ((u * cos(phi) + v * sin(phi)) * (r0 * profile.swell(theta, phi)) + a * s0) * R
        }
        func vertex(_ i: Int, _ j: Int) -> (p: SIMD3<Float>, n: SIMD3<Float>, c: SIMD3<Float>) {
            let theta = rings[j]
            let phi = Float(i % lon) / Float(lon) * 2 * .pi
            let p = skin(theta, phi)
            // Normal from the skin itself: around × along.
            let n: SIMD3<Float>
            if j == 0 { n = -a } else if j == rings.count - 1 { n = a } else {
                let d: Float = 4e-3
                // Per radian and per radius, so the cross product is of order one: left in
                // metres over so small a step it is too small to normalise.
                let around = (skin(theta, phi + d) - skin(theta, phi - d)) / (2 * d * R)
                let along = (skin(theta + d, phi) - skin(theta - d, phi)) / (2 * d * R)
                n = safeNormalize(simd_cross(around, along), fallback: u * cos(phi) + v * sin(phi))
            }
            return (p, n, colour(theta: theta, phi: phi, normal: n))
        }
        for j in 0..<(rings.count - 1) {
            for i in 0..<lon {
                let p00 = vertex(i, j), p10 = vertex(i + 1, j)
                let p01 = vertex(i, j + 1), p11 = vertex(i + 1, j + 1)
                if j > 0 {                                  // at the stem pole p00 == p10: a fan
                    s.tri(p00.p, p10.p, p01.p, n0: p00.n, n1: p10.n, n2: p01.n, c0: p00.c, c1: p10.c, c2: p01.c)
                }
                if j < rings.count - 2 {                    // at the blossom pole p01 == p11: a fan
                    s.tri(p10.p, p11.p, p01.p, n0: p10.n, n1: p11.n, n2: p01.n, c0: p10.c, c1: p11.c, c2: p01.c)
                }
            }
        }
        let bodyTriangles = (s.indices.count - firstIndex) / 3
        guard !plain else { return bodyTriangles }

        // ── Calyx: a small five-pointed star on the stem end, round a woody button ──
        // Olive, drying toward tan: nothing like the glossy green of a leaf.
        let green = look.stem + (SIMD3<Float>(0.16, 0.15, 0.045) - look.stem) * 0.7
        let pale = green + (SIMD3<Float>(0.30, 0.24, 0.09) - green) * 0.6
        let stemPoint = f.center - a * (profile.stemPole * R)
        let tipAt: Float = 0.23, notchAt: Float = 0.105
        let spin = rng.unit() * 2 * .pi
        func onSkin(_ theta: Float, _ phi: Float, lift: Float) -> SIMD3<Float> {
            skin(theta, phi) - a * (lift * R)
        }
        func face(_ p0: SIMD3<Float>, _ p1: SIMD3<Float>, _ p2: SIMD3<Float>,
                  _ c0: SIMD3<Float>, _ c1: SIMD3<Float>, _ c2: SIMD3<Float>) {
            // Leaning toward the stem axis, so the sepals shade as one pad, not as cut glass.
            let flat = safeNormalize(simd_cross(p1 - p0, p2 - p0), fallback: -a)
            let n = safeNormalize(flat - a * 1.5, fallback: -a)
            s.tri(p0, p1, p2, n0: n, n1: n, n2: n, c0: c0, c1: c1, c2: c2)
        }
        let hub = stemPoint - a * (0.038 * R)
        for k in 0..<5 {
            let p0 = spin + Float(k) / 5 * 2 * .pi
            let tip = onSkin(tipAt, p0 + 0.2 * (rng.unit() - 0.5), lift: 0.012)
            let rib = onSkin((tipAt + notchAt) * 0.5, p0, lift: 0.034)
            let left = onSkin(notchAt, p0 - .pi / 5, lift: 0.018)
            let right = onSkin(notchAt, p0 + .pi / 5, lift: 0.018)
            face(hub, rib, left, green, green, green * 0.9)
            face(hub, right, rib, green, green * 0.8, green)
            face(left, rib, tip, green * 0.8, green, green * 0.7)
            face(rib, right, tip, green, green * 0.8, green * 0.7)
        }
        let button = stemPoint - a * (0.078 * R)
        for k in 0..<6 {
            let q0 = spin + Float(k) / 6 * 2 * .pi, q1 = spin + Float(k + 1) / 6 * 2 * .pi
            let r0 = u * cos(q0) + v * sin(q0), r1 = u * cos(q1) + v * sin(q1)
            let foot0 = hub + r0 * (0.078 * R) + a * (0.018 * R), foot1 = hub + r1 * (0.078 * R) + a * (0.018 * R)
            let top0 = button + r0 * (0.055 * R), top1 = button + r1 * (0.055 * R)
            face(foot0, top0, foot1, green, pale, green)
            face(foot1, top0, top1, green, pale, pale)
            face(top0, button - a * (0.008 * R), top1, pale, pale * 0.85, pale)
        }

        // ── Shoot and pedicel: twig tip → node → stem end, one thin tube ─────
        let droop = simd_distance(f.attach, f.node)
        var path: [SIMD3<Float>] = []
        if droop > 0.01 {
            path.append(f.attach)
            path.append((f.attach + f.node) * 0.5 + SIMD3<Float>(0, 0.18 * droop, 0))
        }
        path.append(f.node)
        path.append(stemPoint)
        let gauge = max(0.0011, R * 0.045)
        let woody = look.shoot
        for k in 0..<(path.count - 1) {
            let p0 = path[k], p1 = path[k + 1]
            let dir = safeNormalize(p1 - p0, fallback: a)
            let h2: SIMD3<Float> = abs(dir.y) < 0.95 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
            let e0 = simd_normalize(simd_cross(h2, dir)), e1 = simd_cross(dir, e0)
            let t0 = Float(k) / Float(path.count - 1), t1 = Float(k + 1) / Float(path.count - 1)
            let c0 = woody + (green - woody) * t0, c1 = woody + (green - woody) * t1
            let g0 = gauge * (1.25 - 0.35 * t0), g1 = gauge * (1.25 - 0.35 * t1)
            for side in 0..<3 {
                let q0 = Float(side) / 3 * 2 * .pi, q1 = Float(side + 1) / 3 * 2 * .pi
                let n0 = e0 * cos(q0) + e1 * sin(q0), n1 = e0 * cos(q1) + e1 * sin(q1)
                s.tri(p0 + n0 * g0, p0 + n1 * g0, p1 + n0 * g1, n0: n0, n1: n1, n2: n0, c0: c0, c1: c0, c2: c1)
                s.tri(p0 + n1 * g0, p1 + n1 * g1, p1 + n0 * g1, n0: n1, n1: n1, n2: n0, c0: c0, c1: c1, c2: c1)
            }
        }
        return bodyTriangles
    }
}

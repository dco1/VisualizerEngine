import Foundation
import VisualizerMaterials
import simd

// The ITALIAN CYPRESS. Not a narrow fir: it has no whorls and no needles that stick out. Its limbs
// rise almost parallel to the trunk and carry tight, upward-pointing sprays of scale foliage, so the
// tree reads as a soft column of overlapping FLAMES, clothed to the ground, drawn to a point.
// (It used to be the fir skeleton squeezed thin, which drew a spiky bottle brush on a bare pole.)
//
// Every dimension is a ratio of the tree's height.
extension ForestTreeGeometry {

    /// A cypress spray: a small narrow tuft. Many and fine, so none reads as a leaf of its own.
    public static let cypressSpraySilhouette = LeafSilhouette(name: "cypress-spray", hero: [
        (0.00, 0.00), (0.42, 1.00), (1.00, 0.00),
    ])

    /// The column's outline: half-width as a fraction of the widest, at height fraction `f`.
    /// Full almost from the ground, widest about a third up, then a long draw to the point.
    static func cypressProfile(_ f: Float) -> Float {
        if f < 0.30 { return 0.62 + 0.38 * sin(.pi / 2 * max(0, f) / 0.30) }
        let t = min(1, (f - 0.30) / 0.70)
        return pow(max(0, 1 - pow(t, 1.9)), 0.80)
    }

    static func emitCypress(_ s: inout Soup, world: simd_float4x4, look: TreeLook, site: TreeSite) {
        let H = site.height
        let R = 0.078 * H                                   // widest half-width
        let density = max(0.6, min(1.4, site.foliageScale / 0.30))
        var rng = ForestRNG(seed: site.seed &+ 0xC1F2_0001)
        let up = SIMD3<Float>(0, 1, 0)

        let prevDbg = s.debugClass, prevMark = s.foliageMark
        defer { s.debugClass = prevDbg; s.foliageMark = prevMark }

        s.debugClass = 2
        let trunk = (0 ... 6).map { SIMD3<Float>(0, H * 0.86 * Float($0) / 6, 0) }
        emitConiferTube(&s, world: world, path: trunk,
                        radii: (0 ... 6).map { site.trunkR * 0.75 * (1 - 0.85 * Float($0) / 6) },
                        sides: 10, color: look.bark)

        s.debugClass = 6; s.foliageMark = 1
        let shade = srgbToLinear(SIMD3(0.100, 0.140, 0.100))
        let lit = srgbToLinear(SIMD3(0.255, 0.320, 0.215))

        // The shadowed heart: a lumpy column well inside the sprays, so a gap between two flames
        // shows depth rather than sky.
        let segs = 16, rings = 22
        let lumpPhase = rng.unit() * 2 * .pi
        func core(_ i: Int, _ k: Int) -> (p: SIMD3<Float>, n: SIMD3<Float>) {
            let f = 0.025 + 0.925 * Float(i) / Float(rings)
            let a = 2 * Float.pi * Float(k % segs) / Float(segs)
            let lump = 1 + 0.16 * sin(3 * a + 31 * f + lumpPhase) + 0.10 * sin(5 * a - 53 * f)
            let r = 0.56 * R * cypressProfile(f) * lump
            let n = simd_normalize(SIMD3(cos(a), 0.25, sin(a)))
            return (xf(world, SIMD3(cos(a) * r, f * H, sin(a) * r)),
                    simd_normalize((world * SIMD4<Float>(n, 0)).xyzCypress))
        }
        let heart = shade * 0.85
        for i in 0 ..< rings {
            for k in 0 ..< segs {
                let a = core(i, k), b = core(i, k + 1), c = core(i + 1, k + 1), d = core(i + 1, k)
                s.tri(a.p, c.p, b.p, n0: a.n, n1: c.n, n2: b.n, c0: heart, c1: heart, c2: heart)
                s.tri(a.p, d.p, c.p, n0: a.n, n1: d.n, n2: c.n, c0: heart, c1: heart, c2: heart)
            }
        }

        func spray(base lb: SIMD3<Float>, dir ld: SIMD3<Float>, normal ln: SIMD3<Float>,
                   length: Float, tone: Float, roll: Float) {
            let base = xf(world, lb)
            let dir = simd_normalize((world * SIMD4<Float>(ld, 0)).xyzCypress)
            let soft = simd_normalize((world * SIMD4<Float>(ln, 0)).xyzCypress)
            var face = soft - dir * simd_dot(soft, dir)
            face = safeNormalize(face, fallback: SIMD3(1, 0, 0))
            face = simd_normalize(face * cos(roll) + simd_cross(dir, face) * sin(roll))
            let prevCard = s.cardMark
            s.cardMark = s.nextCardID; s.nextCardID &+= 1
            defer { s.cardMark = prevCard }
            // Shade from the card's own face, leaned toward the flame's volume. A normal free of the
            // face can turn away from a card that is in view, which then mirrors the sky: white tops.
            var stitch = TreeLeafStitch(bentNormal: simd_normalize(face + soft * 0.5),
                                        midribCol: shade * tone,
                                        marginCol: mixClamped(shade, lit, 0.6) * tone,
                                        tipCol: lit * tone)
            swap(&stitch.soup, &s)
            LeafConstructor.emitBlade(
                into: &stitch,
                placement: LeafConstructor.Placement(position: base + dir * (length * 0.46),
                                                     xAxis: simd_normalize(simd_cross(dir, face)),
                                                     yAxis: dir, bentNormal: face,
                                                     width: length * 0.36, height: length),
                silhouette: cypressSpraySilhouette, tier: .hero, subdivisions: 1,
                fold: 0.30, curl: 0.10, winding: .singleSided)
            swap(&stitch.soup, &s)
        }

        // The flames. Each is a limb that leaves the trunk and turns up, ending ON the column's
        // outline, thick in the middle and pointed at the top.
        let flames = Int((170 * density).rounded())
        let perFlame = 78
        for i in 0 ..< flames {
            let u = (Float(i) + rng.unit()) / Float(flames)
            let tipF = 0.085 + 0.915 * u
            let length = H * (0.085 + 0.045 * rng.unit()) * (1 - 0.35 * max(0, u - 0.7) / 0.3)
            let y1 = tipF * H
            let y0 = max(0.012 * H, y1 - length)
            let az = Float(i) * 2.399963 + (rng.unit() - 0.5) * 0.7
            let radial = SIMD3<Float>(cos(az), 0, sin(az))
            let side = SIMD3<Float>(-sin(az), 0, cos(az))
            let reach = R * cypressProfile(tipF - 0.04) * (0.70 + 0.34 * rng.unit())
            let girth = H * 0.019 * (0.8 + 0.4 * rng.unit()) * (0.45 + 0.55 * cypressProfile(tipF))
            let flameTone = 0.74 + 0.52 * rng.unit()
            // The limb the flame grows on: hidden in leaf, but what holds it up from below.
            s.debugClass = 2; s.foliageMark = 0
            let limb = [up * max(0, y0 - 0.25 * length)] + [Float(0), 0.35, 0.7].map {
                radial * (mix(0.25, 1.0, sin($0 * .pi / 2)) * reach) + up * mix(y0, y1, $0)
            }
            emitConiferTube(&s, world: world, path: limb,
                            radii: [0.16, 0.12, 0.08, 0.03].map { site.trunkR * $0 }, sides: 4, color: look.bark)
            s.debugClass = 6; s.foliageMark = 1
            for j in 0 ..< perFlame {
                let t = (Float(j) + rng.unit()) / Float(perFlame)
                let r = mix(0.25, 1.0, sin(t * .pi / 2)) * reach
                let axis = radial * r + up * mix(y0, y1, t)
                let around = rng.unit() * 2 * .pi
                let off = radial * cos(around) + side * sin(around)
                let w = girth * sin(.pi * (0.14 + 0.82 * t))
                let p = axis + off * (w * (0.35 + 0.65 * rng.unit()))
                let d = simd_normalize(up * 1.0 + off * (0.30 + 0.25 * rng.unit()) + radial * 0.10)
                let n = simd_normalize(radial * 1.0 + off * 0.35 + up * 0.25)
                spray(base: p, dir: d, normal: n,
                      length: H * 0.0140 * (0.75 + 0.55 * rng.unit()),
                      tone: flameTone * (0.62 + 0.52 * t) * (0.90 + 0.20 * rng.unit()),
                      roll: (rng.unit() - 0.5) * 1.4)
            }
        }

        // The leader: a last few sprays that close the column to its point.
        for j in 0 ..< 70 {
            let t = Float(j) / 69
            let around = Float(j) * 2.399963
            let off = SIMD3<Float>(cos(around), 0, sin(around))
            let p = up * (H * mix(0.91, 0.992, t)) + off * (R * 0.22 * (1 - t))
            spray(base: p, dir: simd_normalize(up + off * 0.22 * (1 - t)),
                  normal: simd_normalize(off + up * 0.4),
                  length: H * 0.016, tone: 0.9 + 0.2 * rng.unit(), roll: (rng.unit() - 0.5) * 2)
        }
    }
}

private extension SIMD4 where Scalar == Float {
    var xyzCypress: SIMD3<Float> { SIMD3(x, y, z) }
}

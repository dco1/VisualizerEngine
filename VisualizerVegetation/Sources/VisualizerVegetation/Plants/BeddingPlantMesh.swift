import Foundation
import simd
import VisualizerMaterials

/// One BEDDING plant — the cushion a planter or window box is filled with: a few hundred small
/// leaves gathered into a loose dome, each its own shade, with flat open flowers of ONE colour
/// sitting proud of them.
///
/// There is no solid body under the leaves. A green dome dressed with a few cards reads as a
/// faceted rubber ball; a real cushion is nothing but leaf surfaces facing many ways, with dark
/// gaps between them.
///
/// Leaves and petals are single-sided: register the meshes two-sided.
public enum BeddingPlantMesh {

    /// Leaf habit.
    public enum Habit: CaseIterable, Sendable {
        case fine     // alyssum / lobelia: many tiny leaves, a tight cushion
        case oval     // petunia / vinca: the everyday bedding leaf
        case broad    // geranium / begonia: fewer, rounder, larger leaves
        case upright  // grassy accent: narrow blades standing through the cushion
    }

    /// One plant in the host's local frame (Y up).
    public struct Placement: Sendable {
        public var crown: Vec3
        /// Cushion half-extents in plan, and its height above the crown.
        public var rx, rz, height: Double
        public var habit: Habit
        /// > 1 enlarges every leaf and thins the count to match (same cover, fewer triangles).
        public var leafScale: Double
        public init(crown: Vec3, rx: Double, rz: Double, height: Double, habit: Habit, leafScale: Double = 1) {
            self.crown = crown; self.rx = rx; self.rz = rz; self.height = height
            self.habit = habit; self.leafScale = leafScale
        }
    }

    /// Ovate with a drawn-out tip. Four controls: a symmetrical blunt oval reads as a hexagon up close.
    public static let leafSilhouette = LeafSilhouette(name: "beddingLeaf",
        hero: [(0.00, 0.00), (0.28, 0.96), (0.66, 0.68), (1.00, 0.00)])

    /// Leaf length (m), width ÷ length, and leaves per m² of dome surface.
    private static func leafShape(_ habit: Habit) -> (length: Double, aspect: Double, perSquareMeter: Double) {
        switch habit {
        case .fine:    return (0.030, 0.56, 1360)
        case .oval:    return (0.050, 0.62, 680)
        case .broad:   return (0.056, 0.84, 412)
        case .upright: return (0.038, 0.55, 560)
        }
    }

    /// Append the plant's leaves to `mesh`, with one colour MULTIPLIER per appended vertex in
    /// `tones` (the host's leaf material supplies the green). `confine` may move a whole leaf (to
    /// keep it out of a container wall) before it is appended.
    public static func appendLeaves(_ mesh: inout Mesh3, tones: inout [Vec3], plant p: Placement,
                                    rng: inout PottedPlantMesh.SplitMix,
                                    confine: (inout Mesh3) -> Void = { _ in }) {
        let shape = leafShape(p.habit)
        let twoPi = Double.pi * 2
        let radius = (p.rx + p.rz) / 2
        let domeArea = twoPi * radius * (radius + p.height) / 2
        let count = max(12, Int(domeArea * shape.perSquareMeter / (p.leafScale * p.leafScale)))
        // The plant's own green, so neighbours differ: value, and a lean to yellow or blue.
        let value = 0.78 + rng.unit() * 0.42
        let hue = rng.unit() - 0.5
        let plantTone = Vec3(value * (1 + 0.22 * hue), value, value * (1 - 0.42 * hue))

        func emit(at pos: Vec3, along: Vec3, face: Vec3, length: Double, aspect: Double,
                  tone: Vec3, domeNormal: Vec3, curl: Double = 0.30) {
            var leaf = Mesh3()
            let side = normalize3(cross3(along, face))
            LeafConstructor.emitBlade(into: &leaf,
                                      placement: .init(position: pos, xAxis: side, yAxis: along,
                                                       bentNormal: face, width: length * aspect, height: length),
                                      silhouette: leafSilhouette, subdivisions: 1,
                                      fold: 0.28, curl: curl, winding: .singleSided)
            var soft = leaf.smoothed()
            // Lit partly as the cushion it belongs to, partly as itself: all-own-normal reads as
            // shards, all-dome reads as a ball.
            for k in soft.normals.indices {
                soft.normals[k] = normalize3(soft.normals[k] * 0.6 + domeNormal * 0.4)
            }
            confine(&soft)
            mesh.append(soft)
            tones.append(contentsOf: repeatElement(tone, count: soft.positions.count))
        }

        for _ in 0..<count {
            let a = rng.unit() * twoPi
            let up = rng.unit()                                  // uniform on a hemisphere
            let flat = (1 - up * up).squareRoot()
            let depth = 1 - 0.55 * rng.unit() * rng.unit()       // mostly the outer skin, some inside
            let lump = 1 + 0.22 * sin(a * 3 + p.crown.x * 41) * flat
            let pos = p.crown + Vec3(cos(a) * flat * p.rx * depth * lump,
                                     0.008 + up * p.height * depth,
                                     sin(a) * flat * p.rz * depth * lump)
            let outward = normalize3(Vec3(cos(a) * flat / p.rx, (up + 0.15) / max(0.04, p.height),
                                          sin(a) * flat / p.rz))
            var face = normalize3(outward + Vec3(rng.unit() - 0.5, rng.unit() * 0.9 - 0.2, rng.unit() - 0.5) * 1.3)
            if dot3(face, outward) < 0.35 { face = normalize3(face + outward) }   // front side out
            let t = rng.unit() * twoPi
            var along = Vec3(cos(t), rng.unit() - 0.45, sin(t))
            along = normalize3(along - face * dot3(along, face))
            let len = shape.length * p.leafScale * (0.7 + rng.unit() * 0.6)
            // Deep leaves are shaded and old; skin leaves carry the new, yellower growth.
            let shade = 0.45 + 0.55 * max(0, (depth - 0.45) / 0.55)
            let young = max(0, up - 0.5) * rng.unit()
            let jitter = 0.84 + rng.unit() * 0.32
            let tone = Vec3(plantTone.x * (1 + 0.55 * young), plantTone.y * (1 + 0.30 * young), plantTone.z) * (shade * jitter)
            emit(at: pos, along: along, face: face, length: len, aspect: shape.aspect,
                 tone: tone, domeNormal: outward)
        }

        guard p.habit == .upright else { return }
        for _ in 0..<18 {
            let a = rng.unit() * twoPi, r = rng.unit().squareRoot() * 0.45
            let out = Vec3(cos(a), 0, sin(a))
            let dir = normalize3(Vec3(0, 1.0, 0) + out * (0.25 + rng.unit() * 0.75))
            let len = min(0.24, (p.height + 0.05) * (0.65 + rng.unit() * 0.7))
            let base = p.crown + Vec3(cos(a) * r * p.rx, 0.01, sin(a) * r * p.rz)
            let face = normalize3(out - dir * dot3(out, dir))
            let jitter = 0.9 + rng.unit() * 0.35
            emit(at: base + dir * (len * 0.46), along: dir, face: face, length: len, aspect: 0.055,
                 tone: plantTone * jitter, domeNormal: face, curl: 0.35 + rng.unit() * 0.5)
        }
    }

    /// Append `count` open flowers, spread over the cushion's crown and just proud of its leaves.
    /// All go into one petal mesh and one center mesh — a plant flowers in one colour.
    public static func appendFlowers(petals: inout Mesh3, centers: inout Mesh3, plant p: Placement,
                                     count: Int, diameter: Double, rng: inout PottedPlantMesh.SplitMix) {
        let twoPi = Double.pi * 2
        for i in 0..<max(0, count) {
            // Golden-angle spread so the flowers never pile on one side.
            let a = Double(i) * 2.399963 + rng.unit() * 0.9
            let up = 0.30 + 0.70 * rng.unit()
            let flat = (1 - up * up).squareRoot()
            let proud = 1.02 + rng.unit() * 0.14
            let at = p.crown + Vec3(cos(a) * flat * p.rx * proud, 0.014 + up * p.height * proud,
                                    sin(a) * flat * p.rz * proud)
            let axis = normalize3(Vec3(cos(a) * flat, up + 0.45, sin(a) * flat)
                                  + Vec3(rng.unit() - 0.5, 0, rng.unit() - 0.5) * 0.55)
            let bud = rng.unit() < 0.18
            let size = diameter * (0.78 + rng.unit() * 0.4)
            let f = GardenPlantMesh.frame(yAxis: axis)
            let phase = rng.unit() * twoPi
            var flower = Mesh3()
            for k in 0..<5 {
                let pa = phase + twoPi * Double(k) / 5
                let radial = normalize3(f.x * cos(pa) + f.z * sin(pa))
                let petal = GardenPlantMesh.petalPlacement(center: at, axis: axis, radial: radial,
                                                           pitch: bud ? 0.30 : 1.22 + (k % 2 == 0 ? 0.08 : -0.08),
                                                           length: size * 0.52, width: size * (bud ? 0.30 : 0.50))
                LeafConstructor.emitBlade(into: &flower, placement: petal,
                                          silhouette: WildflowerPlantingMesh.rayPetalSilhouette, subdivisions: 1,
                                          fold: 0.22, curl: -0.14, winding: .singleSided)
            }
            petals.append(flower.smoothed())
            if !bud {
                PlantPetalCard.emitCenter(&centers, center: at + axis * (size * 0.07), normal: axis,
                                          r: size * 0.10, segments: 6)
            }
        }
    }
}

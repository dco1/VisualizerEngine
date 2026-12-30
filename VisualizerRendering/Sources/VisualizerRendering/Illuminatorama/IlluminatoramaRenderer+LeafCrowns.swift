import Foundation
import Metal
import simd

/// Daydream DH-2134 — one tree's crown as the live lighting sees it: an ellipsoid of leaves of one density. A leaf's sky
/// is dimmed by the leaves between it and the crown's edge (`leafCrownOpenness`, IlluminatoramaLeafOptics.h); without it
/// a leaf deep in a crown was lit by the whole sky and trees glowed.
public struct IlluminatoramaLeafCrown: Equatable, Sendable {
    public var center: SIMD3<Float>
    /// Across and up (m).
    public var radii: SIMD2<Float>
    /// Leaf area met per metre of path (1/m): half the crown's one-sided leaf area over its volume.
    public var density: Float

    public init(center: SIMD3<Float>, radii: SIMD2<Float>, density: Float) {
        self.center = center; self.radii = radii; self.density = density
    }

    /// The crown that a leaf mesh fills: a solid ellipsoid has a variance of r²/5 along each axis, so its triangles'
    /// area-weighted spread gives the radii. nil for a mesh without area.
    public init?(positions: [SIMD3<Float>], indices: [UInt32]) {
        var area: Float = 0, mean = SIMD3<Float>(), square = SIMD3<Float>()
        for t in stride(from: 0, to: indices.count - 2, by: 3) {
            let a = positions[Int(indices[t])], b = positions[Int(indices[t + 1])], c = positions[Int(indices[t + 2])]
            let k = 0.5 * simd_length(simd_cross(b - a, c - a)), m = (a + b + c) / 3
            area += k; mean += k * m; square += k * m * m
        }
        guard area > 1e-4 else { return nil }
        mean /= area
        let v = simd_max(square / area - mean * mean, SIMD3(repeating: 1e-4))
        let across = (5 * 0.5 * (v.x + v.z)).squareRoot(), up = (5 * v.y).squareRoot()
        self.init(center: mean, radii: SIMD2(across, up), density: 0.5 * area / (4 / 3 * .pi * across * across * up))
    }
}

extension IlluminatoramaRenderer {
    /// The most crowns one frame carries: `setBytes`' 4 KB.
    public static var maxLeafCrowns: Int { 64 }
    /// A real crown's leaves stand in clumps with gaps between them, so light gets through more often than through the
    /// same leaves spread evenly. `VIZ_LEAF_CROWN_CLUMP` for a trial, 0 = every leaf sees the whole sky, as before.
    nonisolated(unsafe) public static var leafCrownClumping: Float =
        getenv("VIZ_LEAF_CROWN_CLUMP").flatMap { Float(String(cString: $0)) } ?? 0.6

    func bindLeafCrowns(_ enc: MTLComputeCommandEncoder) {
        var rows = [SIMD4<Float>(repeating: 0)]
        if !leafFarFaceTracedThisFrame, Self.leafCrownClumping > 0 {
            let eye = camera.position
            let near = leafCrowns.count <= Self.maxLeafCrowns ? leafCrowns : Array(leafCrowns.sorted {
                simd_distance_squared($0.center, eye) / ($0.radii.x * $0.radii.x) < simd_distance_squared($1.center, eye) / ($1.radii.x * $1.radii.x)
            }.prefix(Self.maxLeafCrowns))
            // The outermost leaves bulge past the ellipsoid of the same spread: 15 % larger, the same leaves.
            let grow: Float = 1.15, thin = 1 / (grow * grow * grow)
            // .y a leaf's own clump shades it wherever it sits (optical depth) · .z how far past the edge (squared radii) a
            // leaf still belongs · .w the share of the shade its reflection of the sky takes. With the clumping and the
            // limit below, set on Larkspur's trees beside their exports, sun on and off (DH-2134).
            rows[0] = SIMD4(Float(near.count), 0.7, 1.44, 0.5)
            for c in near {
                rows.append(SIMD4(c.center, min(c.density * thin * Self.leafCrownClumping, 1.3 / c.radii.x)))
                rows.append(SIMD4(c.radii.x * grow, c.radii.y * grow, 0, 0))
            }
        }
        enc.setBytes(rows, length: rows.count * MemoryLayout<SIMD4<Float>>.stride, index: 20)
    }
}

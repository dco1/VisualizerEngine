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
    /// Its leaves' mean colour (linear), for what a floor mirrors (DH-2136).
    public var color = SIMD3<Float>(0.06, 0.11, 0.03)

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

/// Daydream DH-2136 — an upright wall of the yard (a fence, a hedge) as a reflection out of doors meets it.
public struct IlluminatoramaYardWall: Equatable, Sendable {
    /// Its two ends in plan (x, z).
    public var from: SIMD2<Float>, to: SIMD2<Float>
    public var foot: Float, top: Float
    /// The share of its face that is solid (1 = no gaps).
    public var cover: Float
    public var color: SIMD3<Float>

    public init(from: SIMD2<Float>, to: SIMD2<Float>, foot: Float, top: Float, cover: Float, color: SIMD3<Float>) {
        self.from = from; self.to = to; self.foot = foot; self.top = top; self.cover = cover; self.color = color
    }
}

extension IlluminatoramaRenderer {
    /// `VIZ_YARD_MIRROR=0`: floors out of doors mirror the open sky past the house, as before (DH-2136).
    nonisolated(unsafe) public static var yardMirrored = getenv("VIZ_YARD_MIRROR").map { atoi($0) != 0 } ?? true
    /// `VIZ_WINDOW_MIRROR=0`: glossy surfaces indoors reflect their room as a blur, without its windows, as before (DH-2138).
    nonisolated(unsafe) public static var windowsMirrored = getenv("VIZ_WINDOW_MIRROR").map { atoi($0) != 0 } ?? true
    static var maxYardWalls: Int { 48 }
    /// The most crowns one frame carries: `setBytes`' 4 KB, with the walls.
    public static var maxLeafCrowns: Int { 64 }
    /// A real crown's leaves stand in clumps with gaps between them, so light gets through more often than through the
    /// same leaves spread evenly. `VIZ_LEAF_CROWN_CLUMP` for a trial, 0 = every leaf sees the whole sky, as before.
    nonisolated(unsafe) public static var leafCrownClumping: Float =
        getenv("VIZ_LEAF_CROWN_CLUMP").flatMap { Float(String(cString: $0)) } ?? 0.6

    func bindLeafCrowns(_ enc: MTLComputeCommandEncoder) {
        func packed(_ c: SIMD3<Float>) -> Float {
            let b = simd_clamp(c * 255 + 0.5, SIMD3(repeating: 0), SIMD3(repeating: 255))
            return Float(bitPattern: UInt32(b.x) | UInt32(b.y) << 8 | UInt32(b.z) << 16)
        }
        var rows = [SIMD4<Float>](repeating: .zero, count: 2)
        if !leafFarFaceTracedThisFrame, Self.leafCrownClumping > 0 {   // a trace meets the yard itself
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
                rows.append(SIMD4(c.radii.x * grow, c.radii.y * grow, packed(c.color), 0))
            }
            if Self.yardMirrored {
                let walls = yardWalls.prefix(Self.maxYardWalls)
                rows[1] = SIMD4(Float(walls.count), rows[0].x, 0, 0)   // .y > 0 with .x: floors mirror the yard
                for w in walls {
                    rows.append(SIMD4(w.from.x, w.from.y, w.to.x, w.to.y))
                    rows.append(SIMD4(w.foot, w.top, w.cover, packed(w.color)))
                }
            }
        }
        rows[1].z = Self.windowsMirrored ? 1 : 0   // read only where the live view's grid lights a room
        enc.setBytes(rows, length: rows.count * MemoryLayout<SIMD4<Float>>.stride, index: 20)
    }
}

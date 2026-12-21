import Metal
import simd

/// **An octahedral impostor** (Daydream DH-1973): an object photographed from N×N directions over the
/// upper hemisphere (a hemi-octahedral grid), drawn far away as a fitted card of three triangles
/// that blends the three nearest pictures, parallax-corrected by their recorded depth, and is
/// RELIT — the atlas holds albedo, coverage, normal, depth and the vertex flag, and the draw goes
/// through the same G-buffer material evaluation as the mesh (`Shaders/IlluminatoramaOctaImpostor.metal`).
///
/// Made by `bake(...)` (`IlluminatoramaOctahedralImpostor+Bake.swift`); a mesh draws as one when its
/// `octahedralImpostor` is set — its vertex buffer is then only K placeholders the vertex stage
/// replaces with the dominant frame's card, its index buffer the card's fan.
///
/// The technique is Ryan Brucks's (Fortnite, 2018); the fitted per-view card follows the community
/// reading of GTA 6's far trees (a card cut to the silhouette rather than a square of air).
public final class IlluminatoramaOctahedralImpostor: @unchecked Sendable {

    /// Mirror of `OctaImpostorParams` (IlluminatoramaOctaImpostor.h, 64 B).
    public struct Params: Sendable, Equatable {
        /// Object-space centre (xyz) + radius (w) the frames are framed on.
        public var sphere: SIMD4<Float>
        /// The albedo the drawing instance carries for this impostor: the atlas is absolute albedo,
        /// the draw multiplies it by instance ÷ this (so a per-instance tint still applies).
        public var albedoRef: SIMD4<Float>
        public var grid: UInt32
        public var frameSize: UInt32
        public var polygonVerts: UInt32
        public var mipCount: UInt32
        public var cutoff: Float
        public var extent: Float
        /// Share of the instance tint an opaque texel (bark) takes — foliage takes all of it.
        public var opaqueTintShare: Float = 1
        /// 0…1 — how far a foliage texel's normal bends toward the crown sphere's (averaged leaf
        /// normals make smooth clumps with dark undersides that the leaves themselves never show).
        public var foliageSphereNormal: Float = 0
    }

    public let params: Params
    /// rgb albedo (sRGB) + coverage, mipmapped (coverage kept per mip).
    public let albedo: MTLTexture
    /// frame-local normal xy, depth toward the frame's camera, the vertex flag.
    public let normalDepth: MTLTexture
    /// grid² × K card points per frame (frame-plane units of extent·R).
    public let polygons: MTLBuffer
    /// The cards' fitted points (CPU copy — tests, census).
    public let polygonPoints: [SIMD2<Float>]
    /// Milliseconds the bake took (GPU + CPU).
    public let bakeMilliseconds: Double

    init(params: Params, albedo: MTLTexture, normalDepth: MTLTexture, polygons: MTLBuffer,
         polygonPoints: [SIMD2<Float>], bakeMilliseconds: Double) {
        self.params = params; self.albedo = albedo; self.normalDepth = normalDepth
        self.polygons = polygons; self.polygonPoints = polygonPoints; self.bakeMilliseconds = bakeMilliseconds
    }

    /// Bytes on the graphics card.
    public var gpuBytes: Int { albedo.allocatedSize + normalDepth.allocatedSize + polygons.length }

    /// The card's triangles (K − 2).
    public var triangleCount: Int { Int(params.polygonVerts) - 2 }

    /// The placeholder geometry a mesh drawing this impostor carries: K vertices (the vertex stage
    /// overwrites them) and the fan's indices. Positions span the bounding sphere so a host's
    /// bounding-sphere cull and placeholder matrix see the object's real size.
    public var cardGeometry: (vertices: [IlluminatoramaVertex], indices: [UInt32]) {
        let k = Int(params.polygonVerts)
        let c = SIMD3(params.sphere.x, params.sphere.y, params.sphere.z), r = params.sphere.w
        // Two poles and the rest round the equator: the sphere the cull sees is the object's own.
        let verts = (0..<k).map { i -> IlluminatoramaVertex in
            let a = Float(i) / Float(max(k - 2, 1)) * 2 * .pi
            let p = i == 0 ? c + SIMD3(0, r, 0) : (i == 1 ? c - SIMD3(0, r, 0) : c + SIMD3(cos(a), 0, sin(a)) * r)
            return IlluminatoramaVertex(position: p, normal: SIMD3(0, 1, 0), uv: .zero,
                                        tangent: SIMD4(1, 0, 0, 1), color: SIMD4(1, 1, 1, 1))
        }
        var idx: [UInt32] = []
        for t in 1 ..< max(1, k - 1) { idx += [0, UInt32(t), UInt32(t + 1)] }
        return (verts, idx)
    }
}

// MARK: - The grid (CPU mirror of IlluminatoramaOctaImpostor.h)

extension IlluminatoramaOctahedralImpostor {

    /// Direction (unit, y up) → hemi-octahedral square [0, 1]²; below the horizon clamps to it.
    public static func hemiEncode(_ dir: SIMD3<Float>) -> SIMD2<Float> {
        var d = dir
        d.y = max(d.y, 0)
        d /= max(abs(d.x) + d.y + abs(d.z), 1e-6)
        return SIMD2(d.x + d.z, d.x - d.z) * 0.5 + 0.5
    }

    /// Hemi-octahedral square [0, 1]² → direction (unit, y ≥ 0).
    public static func hemiDecode(_ uv: SIMD2<Float>) -> SIMD3<Float> {
        let e = uv * 2 - 1
        let x = (e.x + e.y) * 0.5, z = (e.x - e.y) * 0.5
        return simd_normalize(SIMD3(x, max(1 - abs(x) - abs(z), 0), z))
    }

    public static func frameDirection(i: Int, j: Int, grid: Int) -> SIMD3<Float> {
        hemiDecode(SIMD2(Float(i), Float(j)) / Float(max(grid, 2) - 1))
    }

    /// A frame's picture plane: `right`, `up` span it; `d` looks back at its camera.
    public struct Basis: Sendable { public var d, right, up: SIMD3<Float> }

    public static func basis(_ d: SIMD3<Float>) -> Basis {
        let right = abs(d.y) < 0.999 ? simd_normalize(simd_cross(SIMD3(0, 1, 0), d)) : SIMD3<Float>(1, 0, 0)
        return Basis(d: d, right: right, up: simd_cross(d, right))
    }

    /// The three frames (j·N + i, dominant first) a direction blends, and their weights.
    public static func blend(_ towardCamera: SIMD3<Float>, grid: Int) -> (ids: [Int], weights: [Float]) {
        let n1 = Float(max(grid, 2) - 1)
        let g = hemiEncode(towardCamera) * n1
        let cell = simd_clamp(g.rounded(.down), SIMD2(repeating: 0), SIMD2(repeating: n1 - 1))
        let f = simd_clamp(g - cell, SIMD2(repeating: 0), SIMD2(repeating: 1))
        let c = SIMD2<Int>(Int(cell.x), Int(cell.y))
        var pts: [SIMD2<Int>], w: [Float]
        if f.x + f.y < 1 {
            pts = [c, c &+ SIMD2(1, 0), c &+ SIMD2(0, 1)]; w = [1 - f.x - f.y, f.x, f.y]
        } else {
            pts = [c &+ SIMD2(1, 1), c &+ SIMD2(1, 0), c &+ SIMD2(0, 1)]; w = [f.x + f.y - 1, 1 - f.y, 1 - f.x]
        }
        var ids = pts.map { $0.y * grid + $0.x }
        if w[1] > w[0] && w[1] >= w[2] { ids.swapAt(0, 1); w.swapAt(0, 1) }
        else if w[2] > w[0] && w[2] > w[1] { ids.swapAt(0, 2); w.swapAt(0, 2) }
        return (ids, w)
    }
}

extension IlluminatoramaMesh {
    /// Daydream DH-1973 — draw this mesh as `impostor` (see `IlluminatoramaOctahedralImpostor`): the
    /// G-buffer and every shadow pass use the impostor's own stages, the visibility buffer and the
    /// GPU-written shadow table leave it to them, and it is never a surface-cache card. Set it
    /// before `registerMesh`. The host keeps the mesh out of the TLAS (its vertices are placeholders).
    public var octahedralImpostor: IlluminatoramaOctahedralImpostor? {
        get { octaImpostorStorage }
        set {
            octaImpostorStorage = newValue
            if newValue != nil {
                surfaceCacheCards = false; visBuffer = false; leafCutout = false
                doubleSided = true; shadowCastsBothFaces = true   // a card seen (and lit) from either side
            }
        }
    }
}

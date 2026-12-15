import Metal
import simd

/// Vertex format consumed by the G-buffer vertex shader and every kernel that reads a mesh buffer.
///
/// **72 bytes, tightly packed** (DH-1789): ten attributes of 4-byte floats, no padding. It was 112 —
/// `SIMD3<Float>` occupies 16 bytes in Swift and `float3` 16 in Metal, so a position, a normal and a
/// padded uv spent 40 bytes on nothing; at ~40 M vertices on 4000 Sunset that was ~1.6 GB. The Metal
/// mirror (`Vertex`, IlluminatoramaCommon.h) uses `packed_float3` / `packed_float4`.
///
/// The stored fields are raw floats so the layout is exact; `position`, `normal`, `uv`, `cardUV`,
/// `tangent` and `color` are computed views with the same names and types the struct always had.
/// `MemoryLayout.offset(of:)` cannot see a computed property: use the `…Offset` constants below.
public struct IlluminatoramaVertex {
    // Byte offsets, in the order the Metal struct declares them.
    public static let positionOffset = 0
    public static let normalOffset   = 12
    public static let uvOffset       = 24
    public static let cardUVOffset   = 32
    public static let tangentOffset  = 40
    public static let colorOffset    = 56

    var px: Float, py: Float, pz: Float
    var nx: Float, ny: Float, nz: Float
    var u: Float, v: Float
    var cu: Float = 0, cv: Float = 0
    var tx: Float, ty: Float, tz: Float, tw: Float
    var cr: Float = 1, cg: Float = 1, cb: Float = 1, ca: Float = 1

    public var position: SIMD3<Float> {
        get { SIMD3(px, py, pz) }
        set { px = newValue.x; py = newValue.y; pz = newValue.z }
    }
    public var normal: SIMD3<Float> {
        get { SIMD3(nx, ny, nz) }
        set { nx = newValue.x; ny = newValue.y; nz = newValue.z }
    }
    public var uv: SIMD2<Float> {
        get { SIMD2(u, v) }
        set { u = newValue.x; v = newValue.y }
    }
    /// Leaf-cutout card coordinates (IlluminatoramaLeafCutout.h, Daydream DH-1487): (0, 0) = no cutout;
    /// read only when the mesh is flagged `leafCutout`.
    public var cardUV: SIMD2<Float> {
        get { SIMD2(cu, cv) }
        set { cu = newValue.x; cv = newValue.y }
    }
    /// Tangent in object space (xyz) + handedness in `w`. The fragment
    /// shader builds the bitangent as `cross(normal, tangent) * w` so a
    /// mirrored mesh's TBN frame stays consistent. Zero tangent = "no
    /// normal-map data"; the fragment shader falls through to interpolated
    /// vertex normal.
    public var tangent: SIMD4<Float> {
        get { SIMD4(tx, ty, tz, tw) }
        set { tx = newValue.x; ty = newValue.y; tz = newValue.z; tw = newValue.w }
    }
    /// Per-vertex RGBA colour, multiplied into the fragment's albedo at shading time. Default
    /// `(1, 1, 1, 1)` is a no-op — the fragment shader's `albedo *= color.rgb` then leaves the
    /// material's diffuse untouched for meshes that don't ship a colour source.
    public var color: SIMD4<Float> {
        get { SIMD4(cr, cg, cb, ca) }
        set { cr = newValue.x; cg = newValue.y; cb = newValue.z; ca = newValue.w }
    }

    /// A `float3` / `float4` field read out of a raw vertex buffer at a byte offset. The 72-byte vertex
    /// is not 16-byte aligned, so a plain `load(as: SIMD3<Float>.self)` would trap; this reads floats.
    @inline(__always) public static func vec3(_ base: UnsafeRawPointer, _ offset: Int) -> SIMD3<Float> {
        SIMD3(base.loadUnaligned(fromByteOffset: offset, as: Float.self),
              base.loadUnaligned(fromByteOffset: offset + 4, as: Float.self),
              base.loadUnaligned(fromByteOffset: offset + 8, as: Float.self))
    }
    @inline(__always) public static func vec4(_ base: UnsafeRawPointer, _ offset: Int) -> SIMD4<Float> {
        SIMD4(base.loadUnaligned(fromByteOffset: offset, as: Float.self),
              base.loadUnaligned(fromByteOffset: offset + 4, as: Float.self),
              base.loadUnaligned(fromByteOffset: offset + 8, as: Float.self),
              base.loadUnaligned(fromByteOffset: offset + 12, as: Float.self))
    }

    public init(position: SIMD3<Float>,
                normal: SIMD3<Float>,
                uv: SIMD2<Float>,
                tangent: SIMD4<Float> = .zero,
                color: SIMD4<Float> = SIMD4(1, 1, 1, 1)) {
        px = position.x; py = position.y; pz = position.z
        nx = normal.x; ny = normal.y; nz = normal.z
        u = uv.x; v = uv.y
        tx = tangent.x; ty = tangent.y; tz = tangent.z; tw = tangent.w
        cr = color.x; cg = color.y; cb = color.z; ca = color.w
    }
}

/// Camera state the host supplies each frame. Illuminatorama derives all
/// matrices from this — the host doesn't need to compute view/projection.
public struct IlluminatoramaCamera {
    /// How the camera flattens the world onto the frame.
    ///
    /// `.perspective` is the shipped default and the only mode the renderer had until
    /// the axonometric/diagram look needed a parallel projection. Under `.orthographic`
    /// there is no vanishing point: parallel world lines stay parallel on screen, which
    /// is what makes an isometric drawing read as a drawing rather than as a photograph
    /// taken from far away with a long lens.
    ///
    /// **`fovYRadians` is ignored under `.orthographic`** — the frame is sized by
    /// `halfHeight` in METRES instead of by an angle, so the framing no longer depends
    /// on how far the eye is from the subject. Anything deriving a cone half-angle from
    /// the camera must branch on this (`halfExtents(atViewDistance:)` is the one place
    /// that does; the shadow-cascade fitter reads it).
    public enum Projection: Equatable, Sendable {
        case perspective
        /// Parallel projection framing `halfHeight` metres above and below the view
        /// centre. Frame half-width follows from `aspect`, exactly as it does for the
        /// perspective case.
        case orthographic(halfHeight: Float)
    }

    public var position: SIMD3<Float>
    public var target: SIMD3<Float>
    public var up: SIMD3<Float>
    public var fovYRadians: Float
    public var aspect: Float
    public var zNear: Float
    public var zFar: Float
    /// Perspective (default) or parallel. See `Projection`.
    public var projection: Projection
    /// **Lens shift** — a view camera's rise/fall and shift, in NDC (clip.xy += shift · clip.w: a
    /// shift of 1 moves the picture by half its own height or width). The picture moves by the
    /// shift, so the frame looks the OTHER way: a NEGATIVE y is a rise (the frame takes in more
    /// above), a positive y a fall. The frustum slides OFF-AXIS under a fixed eye and
    /// a fixed view direction, so the picture is re-framed without turning the camera: hold the
    /// camera level and raise the lens, and verticals stay vertical while the frame still takes in
    /// the top of a building (Daydream "Straight verticals"). Folded into `projectionMatrix`, so
    /// every pass, cull, motion vector and pick that reads the matrix agrees with it; the
    /// cascade fitter and `pickRay` read `frustumCenter(atViewDistance:)`. Zero (default) leaves
    /// every matrix bit-identical.
    ///
    /// Distinct from the renderer's `projectionShiftNDC` (a per-frame post knob kept OUT of the
    /// motion vectors, for sub-pixel audits and the aperture-sampled reference): this one is part
    /// of the camera, so moving it is real camera motion.
    public var lensShift: SIMD2<Float> = .zero

    public init(
        position: SIMD3<Float>,
        target: SIMD3<Float> = .zero,
        up: SIMD3<Float> = SIMD3(0, 1, 0),
        fovYRadians: Float = .pi / 3,
        aspect: Float = 16.0 / 9.0,
        zNear: Float = 0.1,
        zFar: Float = 200,
        projection: Projection = .perspective,
        lensShift: SIMD2<Float> = .zero
    ) {
        self.position = position
        self.target = target
        self.up = up
        self.fovYRadians = fovYRadians
        self.aspect = aspect
        self.zNear = zNear
        self.zFar = zFar
        self.projection = projection
        self.lensShift = lensShift
    }

    /// True when this camera projects in parallel. Read it rather than pattern-matching
    /// at call sites, so a future third projection doesn't have to be found by grep.
    public var isOrthographic: Bool {
        if case .orthographic = projection { return true }
        return false
    }

    /// Half-height and half-width of the view frustum at view-space distance `d` — the
    /// ONE place the two projections' framing differs, so anything that needs frustum
    /// extents (cascade fitting, culling) gets both modes right by construction rather
    /// than by each call site remembering to branch.
    ///
    /// Perspective: extents grow linearly with distance (`d · tan(fov/2)`).
    /// Orthographic: extents are CONSTANT — that is the whole definition of parallel.
    public func halfExtents(atViewDistance d: Float) -> (height: Float, width: Float) {
        switch projection {
        case .perspective:
            let h = d * tan(fovYRadians * 0.5)
            return (h, h * aspect)
        case .orthographic(let halfHeight):
            return (halfHeight, halfHeight * aspect)
        }
    }

    /// Where the (off-axis) frustum's centre sits at view-space distance `d`, as offsets along the
    /// camera's up and right axes — minus `lensShift` times `halfExtents` (the picture slides by
    /// the shift, the frame the other way). Zero for an on-axis camera. A frustum corner is
    /// `centre ± halfExtents`.
    public func frustumCenter(atViewDistance d: Float) -> (up: Float, right: Float) {
        guard lensShift != .zero else { return (0, 0) }
        let e = halfExtents(atViewDistance: d)
        return (-lensShift.y * e.height, -lensShift.x * e.width)
    }

    public var viewMatrix: simd_float4x4 {
        let f = simd_normalize(target - position)
        let s = simd_normalize(simd_cross(f, up))
        let u = simd_cross(s, f)
        return simd_float4x4(
            SIMD4( s.x,  u.x, -f.x, 0),
            SIMD4( s.y,  u.y, -f.y, 0),
            SIMD4( s.z,  u.z, -f.z, 0),
            SIMD4(-simd_dot(s, position),
                  -simd_dot(u, position),
                   simd_dot(f, position), 1)
        )
    }

    public var projectionMatrix: simd_float4x4 {
        let zRange = zFar - zNear
        switch projection {
        case .perspective:
            // Right-handed perspective with depth range [0, 1] (Metal-conventional).
            // `lensShift` is clip.xy += shift · clip.w, and clip.w = −z_view: the third column's
            // x/y terms — the standard off-centre frustum. Zero shift is the symmetric matrix.
            let yScale = 1 / tan(fovYRadians * 0.5)
            let xScale = yScale / aspect
            return simd_float4x4(
                SIMD4(xScale, 0, 0, 0),
                SIMD4(0, yScale, 0, 0),
                SIMD4(-lensShift.x, -lensShift.y, -zFar / zRange, -1),
                SIMD4(0, 0, -(zFar * zNear) / zRange, 0)
            )
        case .orthographic(let halfHeight):
            // Right-handed parallel projection, same [0, 1] depth convention. Note the
            // w row is (0,0,0,1), not (0,0,-1,0): clip.w is a constant 1, so the
            // perspective divide is a no-op and screen size stops depending on depth.
            // Centred on the view axis, so left/right and bottom/top are symmetric and
            // the general off-centre ortho form collapses to two scales + a depth bias.
            let hH = max(halfHeight, 1e-4)
            let hW = max(hH * aspect, 1e-4)
            return simd_float4x4(
                SIMD4(1 / hW, 0, 0, 0),
                SIMD4(0, 1 / hH, 0, 0),
                SIMD4(0, 0, -1 / zRange, 0),
                SIMD4(lensShift.x, lensShift.y, -zNear / zRange, 1)   // clip.w = 1: a plain slide
            )
        }
    }
}


// plausibility: real — an analytic ray-box room behind a pane, lit by a point lamp (inverse-square
// × cosine, exact for an empty convex box) + a uniform one-bounce term. See
// `IlluminatoramaRenderer.interiorMappedMeshKinds` and IlluminatoramaGBuffer.metal
// `interiorMapRadiance`.
/// Interior mapping (van Dongen 2008) for one mesh kind: the room box behind each pane.
public struct IlluminatoramaInteriorMapping: Equatable, Sendable {
    /// Room width, height, mean depth (m).
    public var roomSize: SIMD3<Float>
    /// Floor → the pane's bottom edge (m).
    public var sillHeight: Float
    /// The pane's width × height (m) — what its UVs span.
    public var paneSize: SIMD2<Float>
    /// Subtracted from uv.x before use (a host that biases u, e.g. to keep it positive).
    public var uvBias: Float
    /// ± fraction of the depth each window's room varies by (hashed per window).
    public var depthJitter: Float
    /// Wall albedo (linear); floor and ceiling as scales of it.
    public var wallAlbedo: SIMD3<Float>
    public var floorScale: Float
    public var ceilingScale: Float
    /// The lamp: height above the floor, inset from the back wall (m).
    public var lampHeight: Float
    public var lampInset: Float
    /// Uniform one-bounce term, as a fraction of the back wall's direct light.
    public var ambient: Float

    public init(roomSize: SIMD3<Float> = SIMD3(3.6, 2.5, 4.0), sillHeight: Float = 0.8,
                paneSize: SIMD2<Float>, uvBias: Float = 0, depthJitter: Float = 0.25,
                wallAlbedo: SIMD3<Float> = SIMD3(0.55, 0.50, 0.44), floorScale: Float = 0.45,
                ceilingScale: Float = 1.3, lampHeight: Float = 1.1, lampInset: Float = 0.7,
                ambient: Float = 0.12) {
        self.roomSize = roomSize; self.sillHeight = sillHeight; self.paneSize = paneSize
        self.uvBias = uvBias; self.depthJitter = depthJitter; self.wallAlbedo = wallAlbedo
        self.floorScale = floorScale; self.ceilingScale = ceilingScale
        self.lampHeight = lampHeight; self.lampInset = lampInset; self.ambient = ambient
    }

    /// Mirror of the shader's `InteriorMapParams` (four float4s).
    struct GPU { var room: SIMD4<Float>; var pane: SIMD4<Float>; var wall: SIMD4<Float>; var lamp: SIMD4<Float> }
    var gpu: GPU {
        GPU(room: SIMD4(roomSize.x, roomSize.y, roomSize.z, sillHeight),
            pane: SIMD4(paneSize.x, paneSize.y, uvBias, depthJitter),
            wall: SIMD4(wallAlbedo, floorScale),
            lamp: SIMD4(lampHeight, lampInset, ceilingScale, ambient))
    }
}

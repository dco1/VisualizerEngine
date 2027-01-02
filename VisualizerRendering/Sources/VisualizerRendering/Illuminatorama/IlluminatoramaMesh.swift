import Foundation
import Metal
import OSLog
import SceneKit
import simd
import VisualizerCore

// ── ILLUMINATORAMA MESH ──────────────────────────────────────────────────────
//
// Phase-1 mesh storage. The three procedural primitives below (unitBox,
// unitSphere, unitGround) exercise the G-buffer + deferred lighting path with
// no host plumbing required. Phase 2.6 adds `from(scnGeometry:device:)` so the
// IlluminatoramaSceneExtractor can register any SCNGeometry as a custom mesh.

@MainActor
public final class IlluminatoramaMesh {

    static let log = Logger(subsystem: AppLog.subsystem,
                                     category: "illuminatoramaMesh")

    public let vertexBuffer: MTLBuffer
    public let indexBuffer: MTLBuffer
    public let indexCount: Int
    public let indexType: MTLIndexType
    /// Number of `IlluminatoramaVertex` records in `vertexBuffer`. Needed to
    /// size + dispatch the one-shot GPU normal/tangent synthesis pass
    /// (`IlluminatoramaRenderer.synthesiseMeshGeometry`).
    public let vertexCount: Int

    /// Phase 4.21 — set by `from(scnGeometry:)` when the source geometry
    /// shipped no normals / no tangents. The extractor hands a flagged mesh to
    /// `IlluminatoramaRenderer.synthesiseMeshGeometry`, which runs the synthesis
    /// on the GPU (one-shot) and clears the flags. Replaces the old CPU
    /// `synthesiseNormals` / `synthesiseTangents` passes that ran on the main
    /// thread inside `from` and parked the run loop on a cold-cache scene.
    public var pendingNormalSynth: Bool = false
    public var pendingTangentSynth: Bool = false

    /// Render this mesh two-sided in the G-buffer pass (cull `.none` + flip the
    /// surface normal for back-facing fragments). Default false (closed opaque
    /// meshes cull back-faces for free). Set true for open / dynamic surfaces —
    /// e.g. a marching-cubes fluid surface that, when it tilts or pours, presents
    /// its back side to the camera and would otherwise render HOLLOW.
    public var doubleSided: Bool = false

    /// When set, the mesh is drawn with an INDIRECT indexed draw whose arguments
    /// (`MTLDrawIndexedPrimitivesIndirectArguments`) a compute kernel wrote this frame — the GPU
    /// decides how many indices are drawn (view-culled, compacted geometry). Used by
    /// `GrassTileField`; `instanceCount` in the arguments must match the single instance.
    public var indirectDrawBuffer: MTLBuffer?
    /// Byte offset of the camera (G-buffer) pass's record in `indirectDrawBuffer`.
    public var indirectDrawOffset: Int = 0
    /// Byte offset of a SEPARATE record the shadow passes draw with, or nil to use the camera's.
    /// Signack (DH-1461) culls a cut to the camera frustum for the G-buffer but must keep every
    /// off-screen caster for the sun/spot/point maps — see `IlluminatoramaMesh+IndirectDraw`.
    public var shadowIndirectDrawOffset: Int?
    /// Per-light shadow culling (Daydream DH-1465): a record per SHADOW VIEW — the part of the cut
    /// that can land in that cascade slice / spot cone / point face. A shadow pass drawing a view
    /// that is not in the map falls back to `shadowIndirectDrawOffset`. Set by the host each frame
    /// (`IlluminatoramaRenderer.shadowViewsThisFrame()` names the views).
    public var shadowViewDrawOffsets: [IlluminatoramaShadowView: Int] = [:]
    /// More indirect records this mesh draws, after its own (Daydream DH-1470): a batched planting packs
    /// every LOD bucket (each rung, the impostor) into ONE mesh — one vertex buffer, one index buffer —
    /// so a species variant costs ONE mesh group instead of one per bucket (the RT guard caps a scene's
    /// groups at 512). Each record is drawn exactly as the mesh's own would be, in every raster pass.
    public var additionalIndirectRecords: [IlluminatoramaIndirectRecord] = []
    /// Signack S6 (DH-1461) — instance records a COMPUTE pass wrote this frame (a batched planting:
    /// every instance of one baked type, LOD-bucketed, culled and compacted). When set, every raster
    /// pass binds THIS buffer at offset 0 as both the current and previous instances (the records
    /// are static plants, so last frame's transform is this frame's), the indirect record's
    /// `instanceCount` / `baseInstance` say which records to draw. The group's one CPU instance is a
    /// placeholder the GPU never reads — its matrix only has to bound every record, so the CPU group
    /// cull (DH-0534) still drops the whole batch from a light that cannot see it.
    public var gpuInstanceBuffer: MTLBuffer?

    /// Cast shadows from BOTH faces (shadow passes use cull `.none` instead of the
    /// default `.front`). Opt-in, default false — an unset mesh keeps the renderer's
    /// historical behaviour byte-for-byte.
    ///
    /// **Why this is not just `doubleSided`.** The shadow passes cull FRONT faces, which
    /// stores the *second* depth (the back of the caster) and is the renderer's PRIMARY
    /// acne defence — `shadowBias` (0.0003), `shadowSlopeBias` (0.0) and the normal-offset
    /// push in `cascadeVisibility` are all deliberately set to near-nothing *because* this
    /// second-depth trick already separates a lit receiver from its own occluder. That
    /// trick is only valid for a **closed solid**, where a back face exists behind every
    /// front face. For an **open shell** — a leaf card, a grass ribbon, a zero-thickness
    /// sheet — the face that intercepts the light IS the only face, so culling it means
    /// the mesh writes no shadow depth where it should and its shadow is displaced (or
    /// absent) by the depth of whatever shell lies beyond.
    ///
    /// `doubleSided` is a *shading* property ("don't go hollow when the camera sees the
    /// back"), and closed solids legitimately set it — Daydream's whole structural shell,
    /// millwork and stairs are `doubleSided` so the cutaway shows interior faces. Driving
    /// the shadow cull off `doubleSided` would therefore hand two-sided shadow casting to
    /// every wall and floor in the scene, i.e. remove the primary acne defence from exactly
    /// the flat, sun-facing geometry it was calibrated for. Hence a separate, narrow,
    /// default-off flag that only genuinely open geometry opts into.
    public var shadowCastsBothFaces: Bool = false

    /// Whether this mesh's instances get SURFACE-CACHE cards (DH-1314). Default true — an unset
    /// mesh is carded exactly as before, so a scene that never clears it is byte-identical.
    ///
    /// The cache cards every soup triangle (~18 atlas texels each across five half-float
    /// atlases) and is skipped outright past `surfaceCacheMaxTriangles`. Dense non-planar
    /// geometry — a tree's leaf cards, draped cloth — is most of a furnished house's triangles
    /// and almost none of its bounce light, and chart merging cannot shrink it (it is not
    /// coplanar). Clearing this leaves such a mesh OUT of the cache only: it still rasterises,
    /// casts shadows, sits in the TLAS (so it occludes and is hit by every ray), and is lit by
    /// everything — including the cache's light, through the ordinary gather at its own pixels.
    /// What it loses is a card of its own: an RT GI / reflection hit on it is shaded through the
    /// uncached secondary path (as Standard shades every hit), and the cache update re-shades a
    /// bounce ray that lands on it once (its own sun + the gathering texel's indirect) instead of
    /// reading its card. It does not count against `surfaceCacheMaxTriangles`.
    ///
    /// Read when the cache bakes (a TLAS topology change); set it before `registerMesh`.
    public var surfaceCacheCards: Bool = true

    /// A RAY-TRACING PROXY (Signack, Daydream DH-1461): the mesh lives in the TLAS — rays hit it,
    /// it shadows/bounces/reflects/refracts — but NO raster pass draws it (G-buffer, sun cascades,
    /// spot atlas, point cubes all skip it in `drawMesh`). Default false.
    ///
    /// It is the other half of a raster-only (`rtExcludeFully`) instance of the same object: the
    /// raster side can then change its level of detail every few frames (a new index list, no new
    /// mesh kind) while the traced side keeps one fixed cut — so a camera-distance LOD change never
    /// touches TLAS topology (a 75–200 ms rebuild on a real house).
    public var tracedOnly: Bool = false

    /// Draw this mesh's CAMERA pass through the visibility buffer (Signack S3, Daydream DH-1461):
    /// it skips the conventional G-buffer draw, rasterises only a triangle id against the
    /// G-buffer's depth, and is shaded once per covered pixel by the resolve, which writes the same
    /// G-buffer targets (`IlluminatoramaRenderer+VisBuffer`). Shadow passes are unchanged. Needs
    /// 32-bit indices; ignored (drawn conventionally) otherwise or when the host lever is off.
    public var visBuffer: Bool = false
    /// Cut each card's species leaf out per pixel (Daydream DH-1487): the G-buffer and the shadow maps
    /// draw this mesh with the leaf-cutout variants, which discard what lies outside the leaf its
    /// vertices' `cardUV` names (IlluminatoramaLeafCutout.h). A cutout mesh never defers to the
    /// visibility buffer. The ray tracer still sees the whole card. Ignored when the renderer's
    /// `leafCutoutEnabled` is off.
    public var leafCutout: Bool = false
    /// Slats or pickets with gaps that fall under a pixel at a distance (a fence): the live edge smoothing then draws its gaps by the
    /// share of each pixel they fill (Daydream DH-2151, +ThinCoverage).
    public var thinGaps: Bool = false
    /// The host's promise that this mesh, and every instance it draws, is a plain vertex-colour surface in the sense of
    /// `IlluminatoramaRenderer.plainSurfacesOnly` (Daydream DH-2014). A prepassed leaf mesh then runs the slim
    /// fragment. The engine checks the vertices' half itself (`verticesArePlain`).
    public var plainSurface: Bool = false
    /// Daydream DH-1973 — backing store of `octahedralImpostor` (IlluminatoramaOctahedralImpostor.swift).
    var octaImpostorStorage: IlluminatoramaOctahedralImpostor?
    /// Optional per-triangle cluster id buffer parallel to `indexBuffer` (Signack's GPU cut writes
    /// it) — only the visibility buffer's cluster debug view reads it.
    public var visBufferClusterIDs: MTLBuffer?
    /// Signack S4 (Daydream DH-1461): byte offsets, in `indirectDrawBuffer`, of a SECOND
    /// indexed-indirect record over `indexBuffer` — triangles the host routed to the software
    /// rasterizer (`IlluminatoramaSoftRasterizer`) — and of its `MTLDispatchThreadgroupsIndirect-
    /// Arguments` (one thread per triangle, 64 per threadgroup). Shadow passes always draw it; a
    /// camera pass that cannot rasterise it in software draws it with the hardware, so a routed
    /// triangle is never lost. nil (the default): no second record.
    public var softRasterDrawOffset: Int?
    public var softRasterDispatchOffset: Int?

    /// Object-space AABB, computed once from the vertex buffer and cached.
    ///
    /// Diagnostic-path only (the geometry auditors) — nothing per-frame reads
    /// this, so the one-time CPU walk over shared vertex memory is not the
    /// `snapshot() → CPU array` antipattern; there is no GPU round-trip and no
    /// rebuild, it just measures memory the CPU already has mapped.
    private var cachedBounds: (min: SIMD3<Float>, max: SIMD3<Float>)??
    public func localBounds() -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        if let c = cachedBounds { return c }
        // A private-storage buffer has no CPU mapping to read; report "unknown"
        // rather than reading garbage.
        guard vertexBuffer.storageMode != .private, vertexCount > 0 else {
            cachedBounds = .some(nil); return nil
        }
        let p = vertexBuffer.contents().bindMemory(to: IlluminatoramaVertex.self,
                                                   capacity: vertexCount)
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<vertexCount {
            let v = p[i].position
            guard v.x.isFinite, v.y.isFinite, v.z.isFinite else { continue }
            lo = simd_min(lo, v); hi = simd_max(hi, v)
        }
        guard lo.x <= hi.x else { cachedBounds = .some(nil); return nil }
        let r = (min: lo, max: hi)
        cachedBounds = .some(r)
        return r
    }

    /// The bounding sphere of `vertices`, the same one `boundingSphere` finds on first ask. Free of the main actor, so a
    /// caller building a mesh off the main thread can work it out there and hand it to `init(…bounds:)`: the scan is a
    /// pass over every vertex, ~40 ms of one frame for a few hundred thousand of them (an iPhone 15 Pro, Debug).
    @inlinable public nonisolated static func boundingSphere(of vertices: [IlluminatoramaVertex]) -> (center: SIMD3<Float>, radius: Float)? {
        cullBounds(of: vertices)?.bounds
    }

    /// The wind bound `windAttributeMax` finds on first ask (floored at 1), free of the main actor like
    /// `boundingSphere(of:)`: a caller building a mesh off the main thread works it out there and hands it to
    /// `init(…wind:)`, so the first frame that culls the mesh doesn't scan every vertex on the main one.
    @inlinable public nonisolated static func windAttributeMax(of vertices: [IlluminatoramaVertex]) -> (sway: Float, flutter: Float) {
        vertices.withUnsafeBufferPointer { buf in
            var sway: Float = 1, flutter: Float = 1
            for v in buf { sway = max(sway, v.tangent.x); flutter = max(flutter, v.tangent.z) }
            return (sway: sway, flutter: flutter)
        }
    }

    /// `boundingSphere(of:)` and `windAttributeMax(of:)` in one pass over the vertices: everything visibility culling
    /// reads of a CPU-built mesh, for `init(…bounds:wind:)`. These scans are `@inlinable` so a host building the engine
    /// as a Debug package (-Onone) still runs them at its own optimisation level.
    @inlinable public nonisolated static func cullBounds(of vertices: [IlluminatoramaVertex])
        -> (bounds: (center: SIMD3<Float>, radius: Float), wind: (sway: Float, flutter: Float))? {
        guard !vertices.isEmpty else { return nil }
        return vertices.withUnsafeBufferPointer { buf in
            var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
            var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            var sway: Float = 1, flutter: Float = 1
            for v in buf {
                lo = simd_min(lo, v.position); hi = simd_max(hi, v.position)
                sway = max(sway, v.tangent.x); flutter = max(flutter, v.tangent.z)
            }
            let c = (lo + hi) * 0.5
            return (bounds: (center: c, radius: simd_length(hi - c)), wind: (sway: sway, flutter: flutter))
        }
    }

    /// Object-space bounding sphere (centre, radius), computed ONCE from the vertex buffer on first
    /// ask (DH-0637). nil when the buffer is `.private` (GPU-only vertices) — callers must then
    /// treat the mesh as unbounded. Used by the spot-shadow reuse to ask "can this swaying
    /// instance swing through that cone?", and by visibility culling (DH-0534) to bound every
    /// draw group — so a mesh whose CPU-visible positions are rewritten in place after the first
    /// ask would be culled against stale bounds. GPU-rewritten meshes are built with
    /// `init(vertexBuffer:…)` (`cpuAuthoredVertices == false`), which the culler treats as unbounded.
    public var boundingSphere: (center: SIMD3<Float>, radius: Float)? {
        if let cached = cachedBoundingSphere { return cached }
        guard vertexBuffer.storageMode != .private, vertexCount > 0 else { return nil }
        let stride = MemoryLayout<IlluminatoramaVertex>.stride
        let base = vertexBuffer.contents()
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for v in 0..<vertexCount {
            let p = IlluminatoramaVertex.vec3(base, v * stride)
            lo = simd_min(lo, p); hi = simd_max(hi, p)
        }
        let c = (lo + hi) * 0.5
        let sphere = (center: c, radius: simd_length(hi - c))
        cachedBoundingSphere = sphere
        return sphere
    }
    private var cachedBoundingSphere: (center: SIMD3<Float>, radius: Float)?

    /// The largest positive vegetation-wind weights packed in this mesh's tangents — `sway` is
    /// `tangent.x`, `flutter` is `tangent.z`, exactly what `applyTreeWind` reads — so visibility
    /// culling (DH-0534) can bound how far the gust moves a vertex. Floored at 1: a tangent the
    /// GPU synthesis pass writes later is a unit vector, and a scan taken before it lands must not
    /// under-bound it. nil for GPU-only vertices (the caller then treats the draw as unbounded). Scanned on first ask,
    /// on the main thread, unless the init was handed it (`wind:`, from `windAttributeMax(of:)` / `cullBounds(of:)`).
    public var windAttributeMax: (sway: Float, flutter: Float)? {
        if let cached = cachedWindAttributeMax { return cached }
        guard vertexBuffer.storageMode != .private, vertexCount > 0 else { return nil }
        let stride = MemoryLayout<IlluminatoramaVertex>.stride
        let offset = IlluminatoramaVertex.tangentOffset
        let base = vertexBuffer.contents()
        var sway: Float = 1, flutter: Float = 1
        for v in 0..<vertexCount {
            let t = IlluminatoramaVertex.vec4(base, v * stride + offset)
            sway = max(sway, t.x); flutter = max(flutter, t.z)
        }
        let result = (sway: sway, flutter: flutter)
        cachedWindAttributeMax = result
        return result
    }
    private var cachedWindAttributeMax: (sway: Float, flutter: Float)?

    /// True when the engine COPIED this mesh's vertices out of CPU arrays (every `vertices:` init
    /// and the primitives built on them) — the CPU-side bounds are then the truth. False for the
    /// GPU-direct `init(vertexBuffer:…)`, whose buffer a compute kernel may rewrite at any time;
    /// visibility culling (DH-0534) never trusts a bound of such a mesh. Keyed on provenance, not
    /// on `registerMesh`: Daydream Home registers its CPU-built house, furniture and trees through
    /// that API, and a registration-based rule left every one of them unculled.
    public private(set) var cpuAuthoredVertices: Bool = true

    /// The positions of `vertexBuffer` alone, packed 12 bytes a vertex, for the depth-only shadow
    /// passes (Daydream DH-1625) — they read nothing else of the 72-byte vertex. Made on first ask
    /// and shared by every mesh over the same vertices (`init(sharingVerticesOf:)`). Nil for a
    /// mesh whose vertices a kernel may rewrite (`cpuAuthoredVertices == false`): a copy of those
    /// would go stale, so they keep casting from the full vertex.
    public func shadowPositionBuffer() -> MTLBuffer? {
        if shadowPositions.made { return shadowPositions.buffer }
        shadowPositions.made = true
        guard cpuAuthoredVertices, vertexBuffer.storageMode == .shared, vertexCount > 0,
              let buf = Self.packedPositions(UnsafeRawPointer(vertexBuffer.contents()), vertexCount, device: vertexBuffer.device) else { return nil }
        shadowPositions.buffer = buf
        return buf
    }
    /// The positions (a vertex's first 12 bytes) of `count` vertices at `src`, packed in a buffer of their own.
    nonisolated static func packedPositions(_ src: UnsafeRawPointer, _ count: Int, device: MTLDevice) -> MTLBuffer? {
        guard let buf = device.makeBuffer(length: count * 12, options: .storageModeShared) else { return nil }
        let stride = MemoryLayout<IlluminatoramaVertex>.stride, dst = buf.contents().bindMemory(to: (UInt32, UInt32, UInt32).self, capacity: count)
        for i in 0..<count { dst[i] = src.load(fromByteOffset: i * stride, as: (UInt32, UInt32, UInt32).self) }
        buf.label = "Illuminatorama.shadowPositions"
        return buf
    }
    /// Cast from these positions wherever the packed copy is drawn, instead of the vertices' own (Daydream
    /// DH-2011). A cut-out leaf card is far bigger than its leaf, and a pass too coarse to cut the outline out
    /// draws it whole — ~2.8x the leaf's shade, a crown with its gaps closed. Handed cards shrunk to their leaf's
    /// area, the same pass lets the right light through for nothing. One per vertex, in the vertices' order; shared
    /// like the copy itself. False, and nothing changed, for a mesh that keeps no copy.
    @discardableResult
    public func setShadowPositions(_ positions: [SIMD3<Float>]) -> Bool {
        guard positions.count == vertexCount, let buf = shadowPositionBuffer() else { return false }
        let dst = buf.contents().bindMemory(to: Float.self, capacity: vertexCount * 3)
        for (i, p) in positions.enumerated() { dst[i * 3] = p.x; dst[i * 3 + 1] = p.y; dst[i * 3 + 2] = p.z }
        return true
    }
    final class ShadowPositions { var made = false; var buffer: MTLBuffer? }
    private var shadowPositions = ShadowPositions()

    /// What the vertices carry for the G-buffer fragment to act on (Daydream DH-2014/2015); an orange tree's fruit is why
    /// it is read and not promised. Scanned once per vertex buffer; nil for vertices a kernel may rewrite. The draw
    /// loop asks `knownVertexTags`, which never scans a large mesh on its own thread.
    var vertexTags: IlluminatoramaVertexTags? {
        if let known = vertexFacts.tags { return known }
        guard canScanVertices else { return nil }
        let tags = IlluminatoramaVertexTags.scan(vertexBuffer, vertexCount)
        vertexFacts.tags = tags
        return tags
    }
    var canScanVertices: Bool { cpuAuthoredVertices && vertexBuffer.storageMode == .shared && vertexCount > 0 }
    /// No vertex carries a tag the slim fragment leaves out.
    public var verticesArePlain: Bool { vertexTags?.isEmpty ?? false }
    var vertexFacts = VertexFacts()

    /// `bounds` / `wind`: the vertices' bounding sphere and wind bound if the caller already worked them out
    /// (`cullBounds(of:)`, off the main thread); left nil each is scanned on first ask.
    public init(device: MTLDevice, vertices: [IlluminatoramaVertex], indices: [UInt16],
                bounds: (center: SIMD3<Float>, radius: Float)? = nil,
                wind: (sway: Float, flutter: Float)? = nil) {
        self.cachedBoundingSphere = bounds
        self.cachedWindAttributeMax = wind
        guard let vb = vertices.withUnsafeBytes({ raw in   // DH-1676 — pooled when it fits
            raw.baseAddress.flatMap { IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: $0, length: raw.count) }
        }) else { preconditionFailure("MTLDevice.makeBuffer(vertices) returned nil") }
        guard let ib = indices.withUnsafeBytes({ raw in
            raw.baseAddress.flatMap { IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: $0, length: raw.count) }
        }) else { preconditionFailure("MTLDevice.makeBuffer(indices) returned nil") }
        vb.label = "Illuminatorama.vertices"
        ib.label = "Illuminatorama.indices"
        self.vertexBuffer = vb
        self.indexBuffer = ib
        self.indexCount = indices.count
        self.indexType = .uint16
        self.vertexCount = vertices.count
    }

    /// `bounds` / `wind`: the vertices' bounding sphere and wind bound if the caller already worked them out
    /// (`cullBounds(of:)`, off the main thread); left nil each is scanned on first ask.
    public init(device: MTLDevice, vertices: [IlluminatoramaVertex], indices: [UInt32],
                bounds: (center: SIMD3<Float>, radius: Float)? = nil,
                wind: (sway: Float, flutter: Float)? = nil) {
        self.cachedBoundingSphere = bounds
        self.cachedWindAttributeMax = wind
        guard let vb = vertices.withUnsafeBytes({ raw in   // DH-1676 — pooled when it fits
            raw.baseAddress.flatMap { IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: $0, length: raw.count) }
        }) else { preconditionFailure("MTLDevice.makeBuffer(vertices) returned nil") }
        guard let ib = indices.withUnsafeBytes({ raw in
            raw.baseAddress.flatMap { IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: $0, length: raw.count) }
        }) else { preconditionFailure("MTLDevice.makeBuffer(indices) returned nil") }
        vb.label = "Illuminatorama.vertices"
        ib.label = "Illuminatorama.indices"
        self.vertexBuffer = vb
        self.indexBuffer = ib
        self.indexCount = indices.count
        self.indexType = .uint32
        self.vertexCount = vertices.count
    }

    /// A mesh's buffers, filled and bounded away from the main actor: copying a large mesh's vertices (a board's ground, a
    /// terrain) costs milliseconds of a frame, and nothing about it needs the main thread. `init(_:)` then only wraps them.
    public struct Upload: @unchecked Sendable {          // the buffers are written here and only read afterwards
        public let vertexCount: Int, indexCount: Int
        let vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer
        let cull: (bounds: (center: SIMD3<Float>, radius: Float), wind: (sway: Float, flutter: Float))?
        /// The shadow passes' packed positions (`shadowPositionBuffer`): packing them on a new mesh's first frame held the main
        /// thread for 13-40 ms when a board of hundreds went up.
        let positions: MTLBuffer?

        /// Nil for an empty mesh, or when the device refuses the memory.
        public init?(device: MTLDevice, vertices: [IlluminatoramaVertex], indices: [UInt32]) {
            let pool = IlluminatoramaMeshBufferPool.shared(for: device)
            guard let vb = vertices.withUnsafeBytes({ raw in raw.baseAddress.flatMap { raw.isEmpty ? nil : pool.makeBuffer(bytes: $0, length: raw.count) } }),
                  let ib = indices.withUnsafeBytes({ raw in raw.baseAddress.flatMap { raw.isEmpty ? nil : pool.makeBuffer(bytes: $0, length: raw.count) } }) else { return nil }
            vb.label = "Illuminatorama.vertices"
            ib.label = "Illuminatorama.indices"
            vertexBuffer = vb; indexBuffer = ib
            vertexCount = vertices.count; indexCount = indices.count
            cull = IlluminatoramaMesh.cullBounds(of: vertices)
            positions = vertices.withUnsafeBytes { raw in raw.baseAddress.flatMap { IlluminatoramaMesh.packedPositions($0, vertices.count, device: device) } }
        }
    }

    /// The mesh `upload` holds; the same one `init(device:vertices:indices:)` makes of the same arrays.
    public init(_ upload: Upload) {
        cachedBoundingSphere = upload.cull?.bounds
        cachedWindAttributeMax = upload.cull?.wind
        vertexBuffer = upload.vertexBuffer
        indexBuffer = upload.indexBuffer
        indexCount = upload.indexCount
        indexType = .uint32
        vertexCount = upload.vertexCount
        if let p = upload.positions { shadowPositions.made = true; shadowPositions.buffer = p }
    }

    /// Phase 2.6 — variable-index-width init for meshes converted from
    /// `SCNGeometry`. The G-buffer pass already binds `indexType` per draw,
    /// so a 32-bit-index mesh works the same as a 16-bit-index mesh from
    /// the renderer's side. We promote 8-bit SceneKit indices to 16-bit
    /// at conversion time (8-bit doesn't have a MTLIndexType counterpart).
    public init(device: MTLDevice,
                vertices: [IlluminatoramaVertex],
                indices: Data,
                indexCount: Int,
                indexType: MTLIndexType,
                label: String = "Illuminatorama.mesh") {
        // Metal's debug-layer asserts on length==0, so reject empty inputs
        // up here with a useful message rather than at the Obj-C boundary.
        precondition(!vertices.isEmpty,
                     "IlluminatoramaMesh init given 0 vertices (\(label))")
        precondition(indices.count > 0 && indexCount > 0,
                     "IlluminatoramaMesh init given empty index data (\(label))")
        guard let vb = vertices.withUnsafeBytes({ raw in   // DH-1676 — pooled when it fits
            raw.baseAddress.flatMap { IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: $0, length: raw.count) }
        }) else { preconditionFailure("MTLDevice.makeBuffer(vertices) returned nil") }
        let ib: MTLBuffer = indices.withUnsafeBytes { raw -> MTLBuffer in
            guard let base = raw.baseAddress else {
                preconditionFailure("Empty index data passed to IlluminatoramaMesh init")
            }
            guard let buf = IlluminatoramaMeshBufferPool.shared(for: device).makeBuffer(bytes: base, length: indices.count)
            else { preconditionFailure("MTLDevice.makeBuffer(indices) returned nil") }
            return buf
        }
        vb.label = "\(label).vertices"
        ib.label = "\(label).indices"
        self.vertexBuffer = vb
        self.indexBuffer = ib
        self.indexCount = indexCount
        self.indexType = indexType
        self.vertexCount = vertices.count
    }

    /// Phase 4.8 — GPU-direct init for compute-fed geometry. The buffers
    /// are NOT copied: the caller retains ownership and is responsible for
    /// the contents being valid `IlluminatoramaVertex` (pos+normal+uv+
    /// tangent, stride 96) at draw time. Lets a compute kernel write
    /// vertices once and have Illuminatorama read them straight back —
    /// no round-trip through CPU memory.
    ///
    /// Use cases: `DynamicMesh`, `BarkRenderer`, MLS-MPM marching-cubes
    /// output, any solver whose vertices live on the GPU. The caller
    /// pairs this with `IlluminatoramaRenderer.registerMesh(...)` to land
    /// in the renderer's draw table and gets an `IlluminatoramaMeshHandle`
    /// it attaches to its `SCNGeometry` via the associated-object hook in
    /// `SCNGeometry.illuminatoramaMeshHandle`.
    public init(vertexBuffer: MTLBuffer,
                indexBuffer: MTLBuffer,
                indexCount: Int,
                indexType: MTLIndexType,
                label: String = "Illuminatorama.gpuMesh") {
        precondition(indexCount > 0,
                     "IlluminatoramaMesh GPU-direct init given indexCount=0 (\(label))")
        vertexBuffer.label = "\(label).vertices"
        indexBuffer.label  = "\(label).indices"
        self.vertexBuffer = vertexBuffer
        self.indexBuffer  = indexBuffer
        self.indexCount   = indexCount
        self.indexType    = indexType
        self.vertexCount  = vertexBuffer.length / MemoryLayout<IlluminatoramaVertex>.stride
        self.cpuAuthoredVertices = false
    }

    /// A second mesh over `source`'s vertex buffer with its OWN index buffer (Signack, DH-1461):
    /// every level of detail of an object shares one set of vertices and differs only in which
    /// triangles it indexes. The vertex buffer is not copied; provenance (and with it whether
    /// visibility culling may trust the CPU-side bounds) is inherited from `source`, so a
    /// CPU-authored object stays culled. `indexCount` may be less than the buffer holds (a
    /// capacity buffer drawn through `indirectDrawBuffer`).
    /// `bounds`: the sphere round the vertices THESE indices reach, for a part of a large mesh (a tile of terrain) to be culled
    /// by; left nil it is found on first ask round every vertex in the buffer.
    public init(sharingVerticesOf source: IlluminatoramaMesh, indexBuffer: MTLBuffer,
                indexCount: Int, indexType: MTLIndexType = .uint32,
                label: String = "Illuminatorama.sharedVertexMesh",
                bounds: (center: SIMD3<Float>, radius: Float)? = nil) {
        precondition(indexCount > 0, "IlluminatoramaMesh sharing init given indexCount=0 (\(label))")
        indexBuffer.label = "\(label).indices"
        self.vertexBuffer = source.vertexBuffer
        self.indexBuffer = indexBuffer
        self.indexCount = indexCount
        self.indexType = indexType
        self.vertexCount = source.vertexCount
        self.cpuAuthoredVertices = source.cpuAuthoredVertices
        if let bounds {
            cachedBoundingSphere = bounds
            cachedWindAttributeMax = source.windAttributeMax      // the whole's bound holds for a part, and is scanned once
        }
        self.shadowPositions = source.shadowPositions
        self.vertexFacts = source.vertexFacts
    }

    // ── Procedural primitives ────────────────────────────────────────────────

    /// Unit cube centred at the origin, side length 1.
    public static func unitBox(device: MTLDevice) -> IlluminatoramaMesh {
        let h: Float = 0.5
        // 6 faces × 4 verts. Each face has its own normals so flats stay sharp.
        let faces: [(SIMD3<Float>, [SIMD3<Float>])] = [
            (SIMD3( 1, 0, 0), [SIMD3( h,-h, h), SIMD3( h,-h,-h), SIMD3( h, h,-h), SIMD3( h, h, h)]),
            (SIMD3(-1, 0, 0), [SIMD3(-h,-h,-h), SIMD3(-h,-h, h), SIMD3(-h, h, h), SIMD3(-h, h,-h)]),
            (SIMD3( 0, 1, 0), [SIMD3(-h, h, h), SIMD3( h, h, h), SIMD3( h, h,-h), SIMD3(-h, h,-h)]),
            (SIMD3( 0,-1, 0), [SIMD3(-h,-h,-h), SIMD3( h,-h,-h), SIMD3( h,-h, h), SIMD3(-h,-h, h)]),
            (SIMD3( 0, 0, 1), [SIMD3(-h,-h, h), SIMD3( h,-h, h), SIMD3( h, h, h), SIMD3(-h, h, h)]),
            (SIMD3( 0, 0,-1), [SIMD3( h,-h,-h), SIMD3(-h,-h,-h), SIMD3(-h, h,-h), SIMD3( h, h,-h)]),
        ]
        var verts: [IlluminatoramaVertex] = []
        var indices: [UInt16] = []
        for (normal, quad) in faces {
            let base = UInt16(verts.count)
            for (i, p) in quad.enumerated() {
                let uv = SIMD2<Float>(Float(i & 1), Float((i >> 1) & 1))
                verts.append(IlluminatoramaVertex(position: p, normal: normal, uv: uv))
            }
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
        }
        return IlluminatoramaMesh(device: device, vertices: verts, indices: indices)
    }

    /// UV sphere with `meridians` longitudinal divisions and `parallels`
    /// latitudinal divisions. 32×16 gives a smooth specular highlight without
    /// being expensive.
    public static func unitSphere(
        device: MTLDevice,
        meridians: Int = 32,
        parallels: Int = 16
    ) -> IlluminatoramaMesh {
        var verts: [IlluminatoramaVertex] = []
        verts.reserveCapacity((parallels + 1) * (meridians + 1))
        for j in 0...parallels {
            let v = Float(j) / Float(parallels)
            let phi = v * .pi
            for i in 0...meridians {
                let u = Float(i) / Float(meridians)
                let theta = u * .pi * 2
                let n = SIMD3<Float>(
                    sin(phi) * cos(theta),
                    cos(phi),
                    sin(phi) * sin(theta)
                )
                verts.append(IlluminatoramaVertex(position: n, normal: n, uv: SIMD2(u, v)))
            }
        }
        var indices: [UInt16] = []
        let stride = meridians + 1
        for j in 0..<parallels {
            for i in 0..<meridians {
                let a = UInt16(j * stride + i)
                let b = UInt16(j * stride + i + 1)
                let c = UInt16((j + 1) * stride + i)
                let d = UInt16((j + 1) * stride + i + 1)
                // CCW viewed from outside: a → b (east) → c (south)
                indices.append(contentsOf: [a, b, c, b, d, c])
            }
        }
        return IlluminatoramaMesh(device: device, vertices: verts, indices: indices)
    }

    /// Ground plane in the XZ plane, side length 1, normal +Y.
    public static func unitGround(device: MTLDevice) -> IlluminatoramaMesh {
        let h: Float = 0.5
        let n = SIMD3<Float>(0, 1, 0)
        let verts: [IlluminatoramaVertex] = [
            IlluminatoramaVertex(position: SIMD3(-h, 0, -h), normal: n, uv: SIMD2(0, 0)),
            IlluminatoramaVertex(position: SIMD3( h, 0, -h), normal: n, uv: SIMD2(1, 0)),
            IlluminatoramaVertex(position: SIMD3( h, 0,  h), normal: n, uv: SIMD2(1, 1)),
            IlluminatoramaVertex(position: SIMD3(-h, 0,  h), normal: n, uv: SIMD2(0, 1)),
        ]
        let indices: [UInt16] = [0, 2, 1, 0, 3, 2]
        return IlluminatoramaMesh(device: device, vertices: verts, indices: indices)
    }
}


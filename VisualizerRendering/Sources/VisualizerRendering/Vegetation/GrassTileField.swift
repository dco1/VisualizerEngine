import Metal
import simd

/// A GPU-generated, view-dependent grass field (the Ghost of Tsushima scheme).
///
/// Where `GrassRenderSet` simulates a fixed scatter of blades with XPBD, this field has no
/// simulation and no fixed scatter: each frame a compute kernel (`grassTileGenerate`) writes a
/// camera-facing ribbon along a Bézier for every blade SLOT, and the slots are arranged in
/// rings around the camera whose tiles double in size — so the blade COUNT per tile is constant,
/// density falls 4× per ring and the surviving blades widen. That is how a field can be dense
/// under your feet and still read as grass, not hairs, at 15 m. See `GrassTiles.metal`.
///
/// Blades are a pure function of their world cell, so the lawn is stable as the camera moves.
/// The mesh registers through the same GPU-mesh path as the PBD ribbons (G-buffer, shadow pass,
/// RT BLAS refit), with a per-vertex colour buffer the kernel writes.
@MainActor
public final class GrassTileField {

    public struct Params {
        /// One ring of tiles. `window` = cells per ring side (≥ 25 so the ring's disc fits it);
        /// `bladesPerCell` = blade slots per cell. Ring r's cell is `baseCellSize · 2^r`, so a ring
        /// covers a disc of radius `0.46 · window · cell`.
        public struct Ring { public var window: Int; public var bladesPerCell: Int
            public init(window: Int, bladesPerCell: Int) { self.window = window; self.bladesPerCell = bladesPerCell } }
        /// Near rings are dense; far rings use a smaller window — their cells are metres wide, so a
        /// 40-cell window still reaches tens of metres. Reach with the defaults ≈ 59 m.
        public var rings: [Ring] = [Ring(window: 64, bladesPerCell: 24), Ring(window: 64, bladesPerCell: 26),
                                    Ring(window: 64, bladesPerCell: 30), Ring(window: 48, bladesPerCell: 44),
                                    Ring(window: 48, bladesPerCell: 48), Ring(window: 40, bladesPerCell: 48),
                                    Ring(window: 40, bladesPerCell: 48), Ring(window: 40, bladesPerCell: 48)]
        /// Ribbon segments per blade (rows = segments + 1).
        public var segments: Int = 2
        /// Ring-0 cell size (m); ring r uses `baseCellSize · 2^r`.
        public var baseCellSize: Float = 0.04
        public var baseHalfWidth: Float = 0.0026
        public var heightMin: Float = 0.035
        public var heightRange: Float = 0.035
        /// Half-width multiplier per ring — what keeps the far field's mass as density falls.
        public var widenPerRing: Float = 1.4
        /// Wind tip amplitude (m) and heading (rad).
        public var windAmp: Float = 0.012
        public var windHeading: Float = atan2(0.6, 0.8)
        public var groundY: Float = 0
        /// Root → mid → tip colour, ALREADY divided by the instance albedo the host registers.
        public var rootColor: SIMD3<Float> = SIMD3(0.4, 0.4, 0.4)
        public var midColor: SIMD3<Float> = SIMD3(0.5, 0.5, 0.5)
        public var tipColor: SIMD3<Float> = SIMD3(0.6, 0.6, 0.6)
        /// Vertex alpha: 0 = the engine's foliage thin-sheet (backlit glow) flag, 1 = opaque.
        public var foliageSSS: Bool = true
        /// How far the outer rings converge on `midColor` (0 = never, 1 = fully).
        public var farTint: Float = 0.85
        /// Distance band (m) over which blades converge on `midColor` (scaled by `farTint`).
        public var farRange: SIMD2<Float> = SIMD2(2, 40)
        /// Brightness lift reached at the far end of `liftRange` (1 = none). A dense sward shades
        /// darker than the open ground it stands on, so far blades are lifted to meet it.
        public var farLift: Float = 1.9
        public var liftRange: SIMD2<Float> = SIMD2(3, 30)
        /// Blade HEIGHT growth per ring (×(1 + this·r)), so a widened far blade keeps a blade's
        /// proportions. 0 = every ring as tall as ring 0 (a mown lawn stays mown in the distance).
        public var heightPerRing: Float = 0.28
        /// Root darkening toward the ground: the lowest third of every blade is multiplied down to
        /// this (1 = none). Reeves & Blau root occlusion — the sward's base is in its own shadow.
        public var rootOcclusion: Float = 1.0
        /// How far a distant blade's shading normal is bent toward the ground's (0.2 near → this far),
        /// over `normalUpRange` (m). Near 1 a far blade lights exactly like the turf it stands on, so a
        /// low sun cannot pick it out as a bright fleck.
        public var farNormalUp: Float = 0.60
        public var normalUpRange: SIMD2<Float> = SIMD2(1.5, 45)
        /// Steep-view thinning: blades whose cos(elevation from the camera) is below `steepCos.x` are
        /// dropped, all kept above `steepCos.y`; it comes in over `steepRange` metres (horizontal) so
        /// the blades underfoot always stay. `x ≥ y` (the default) disables it.
        public var steepCos: SIMD2<Float> = SIMD2(1, 1)
        public var steepRange: SIMD2<Float> = SIMD2(2, 6)
        /// Fraction of the slots the output buffers can hold. Only blades inside the view cone are
        /// written (compacted), so the buffers need room for the worst view, not for every slot;
        /// a blade past capacity is dropped (far rings first, as they claim space last).
        public var visibleFraction: Float = 0.6
        /// Blades within this radius (m, plan) of the camera are kept whatever the view. The densest ring
        /// lives here, so a host whose camera rarely looks at its own feet can shrink it.
        public var alwaysKeepRadius: Float = 0.7
        /// Grazing cover cap: the optical depth of blades a view needs along its line of sight (≈ 3 covers
        /// 95 % of the ground). A low camera sees a dense field stacked many times over; with a cap the
        /// kernel keeps only what reaches it. 0 = off (every blade the rings hold is drawn).
        public var grazeCover: Float = 0
        public init() {}
    }

    public let bladeCount: Int
    public let vertexCount: Int
    public private(set) var meshHandle: IlluminatoramaMeshHandle!

    private let engine: SimEngine
    private let pipeline: MTLComputePipelineState
    /// Uniforms + block list per generate, rotated: a generate still queued on the GPU must not read the
    /// next one's camera or — worse — a block list shorter than the thread count it was dispatched with.
    private let frames: [(uniforms: MTLBuffer, blocks: MTLBuffer)]
    private var frameCursor = 0
    private let groundYRange: ClosedRange<Float>
    /// What the last `step` generated for; a step that asks for the same thing again is skipped.
    private var lastStep: [Float]?
    /// Visit only the blocks the view can draw from (`GrassTileBlocks`). false visits every block of every
    /// ring — the same blades, at the whole field's cost. An A/B lever.
    public var blockCull = true
    /// Skip a `step` whose camera, view and wind are those of the step before it: the buffers already
    /// hold exactly those blades. false regenerates every step. An A/B lever.
    public var skipsUnchangedSteps = true
    /// A step whose wind and time are the last one's moved no blade: only WHICH blades are generated changed. true lets the
    /// sun's kept maps hold through such steps (Daydream DH-2093). Blades made since a map was drawn join it when it is next
    /// fitted: when the view leaves it, or after `sunCascadeTurnFrames`. Not when the camera stops: a tick refused by a busy
    /// GPU steps the lawn under a held camera too, and looks the same from here.
    nonisolated(unsafe) public static var sunMapsHoldThroughCameraSteps = getenv("VIZ_GRASS_HOLD_SUN").map { atoi($0) != 0 } ?? true
    /// Sun cascades from this one outward draw NO blades (3 = every cascade draws them, as shipped).
    /// A look lever: 1 keeps blade shadows in the nearest cascade only, 0 drops them (DH-1772).
    public var shadowCascadeLimit = 3 { didSet { if shadowCascadeLimit != oldValue { applyShadowCascadeLimit() } } }
    /// true: a `step` waits for the host to encode it into the frame that draws it (`encodePending`). In a command buffer of its own it
    /// ran as soon as the frame BEFORE was done with the blades, in the middle of that frame's lighting (Daydream DH-2146).
    public var joinsFrame = false
    /// Generates actually encoded (a skipped step does not count).
    public private(set) var generateCount = 0
    private let resetPipeline: MTLComputePipelineState
    private let finalizePipeline: MTLComputePipelineState
    /// Finished `IlluminatoramaVertex` records, written by the kernel (no engine repack).
    private let vertexBuffer: MTLBuffer
    private let counterBuffer: MTLBuffer
    private let drawArgsBuffer: MTLBuffer
    private let indexBuffer: MTLBuffer
    private let indexCount: Int
    /// Blades the vertex buffer can hold, and indices one blade draws.
    public let capacity: Int
    private let indicesPerBlade: Int
    private let maskTexture: MTLTexture
    private let groundTexture: MTLTexture
    private var params: Params
    private var maskRect: SIMD4<Float>
    private weak var renderer: IlluminatoramaRenderer?
    private var isTornDown = false
    private let timingLock = NSLock()
    private var _lastGenerateGPUMs: Double = 0
    /// GPU time (ms) of the most recent completed generate. It runs in its own command buffer, so a
    /// renderer's frame time does not include it.
    public var lastGenerateGPUMs: Double { timingLock.lock(); defer { timingLock.unlock() }; return _lastGenerateGPUMs }

    /// - Parameters:
    ///   - maskTexture: `.r8Unorm` coverage (0 = no grass) over `maskMin … maskMin + maskSize` in XZ.
    ///   - groundTexture: `.r32Float` surface height over the same rect (blade roots bed onto it).
    ///   - groundYRange: lowest and highest value in `groundTexture`. With it, blocks of ground above or
    ///     below the view are never visited; without it only the view's sides cull.
    public init?(renderer: IlluminatoramaRenderer, engine: SimEngine = .shared, params: Params,
                 maskTexture: MTLTexture, groundTexture: MTLTexture,
                 maskMin: SIMD2<Float>, maskSize: SIMD2<Float>,
                 groundYRange: ClosedRange<Float>? = nil) {
        let device = engine.device
        guard !params.rings.isEmpty, params.rings.count <= 8,
              params.rings.allSatisfy({ $0.window >= 25 && $0.bladesPerCell >= 1 }), params.segments >= 1,
              let pso = engine.pipelineCache.pipelineState(name: "grassTileGenerate", device: device)
        else { return nil }
        let maxBlocks = params.rings.reduce(0) { $0 + GrassTileBlocks.maxBlocks(window: $1.window) }
        var frames: [(uniforms: MTLBuffer, blocks: MTLBuffer)] = []
        for i in 0..<4 {
            guard let u = device.makeBuffer(length: MemoryLayout<GrassTileUniforms>.stride, options: .storageModeShared),
                  let b = device.makeBuffer(length: maxBlocks * MemoryLayout<SIMD2<Int32>>.stride,
                                            options: .storageModeShared) else { return nil }
            u.label = "GrassTiles.uniforms.\(i)"; b.label = "GrassTiles.blocks.\(i)"
            frames.append((u, b))
        }

        let blades = params.rings.reduce(0) { $0 + $1.window * $1.window * $1.bladesPerCell }
        let capacity = max(1, min(blades, Int(Float(blades) * min(max(params.visibleFraction, 0.05), 1))))
        let rows = params.segments + 1
        let verts = capacity * rows * 2
        guard let vBuf = device.makeBuffer(length: verts * MemoryLayout<IlluminatoramaVertex>.stride,
                                           options: .storageModeShared),
              let cntBuf = device.makeBuffer(length: 4, options: .storageModeShared),
              // Two indexed-indirect records: the blades, then an empty one (`shadowCascadeLimit`).
              let argBuf = device.makeBuffer(length: Self.drawRecordStride * 2, options: .storageModeShared),
              let resetPSO = engine.pipelineCache.pipelineState(name: "grassTileReset", device: device),
              let finPSO = engine.pipelineCache.pipelineState(name: "grassTileFinalize", device: device),
              // The descriptor wants position/normal streams even though a direct mesh never reads them.
              let dummy = device.makeBuffer(length: 16, options: .storageModePrivate)
        else { return nil }

        var indices = [UInt32]()
        indices.reserveCapacity(capacity * params.segments * 6)
        for b in 0..<capacity {
            let base = UInt32(b * rows * 2)
            for i in 0..<params.segments {
                let bl = base + UInt32(i * 2)
                // Counter-clockwise from the camera, which the blade's normal faces: the G-buffer flips a back
                // face's normal, and wound the other way every blade was lit upside down (Daydream DH-2030).
                indices.append(contentsOf: [bl, bl + 1, bl + 2, bl + 1, bl + 3, bl + 2])
            }
        }
        guard let iBuf = indices.withUnsafeBufferPointer({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: MemoryLayout<UInt32>.stride * indices.count,
                              options: .storageModeShared)
        }) else { return nil }

        vBuf.label = "GrassTiles.vertices"
        cntBuf.label = "GrassTiles.counter"; argBuf.label = "GrassTiles.drawArgs"; iBuf.label = "GrassTiles.indices"

        self.engine = engine
        self.pipeline = pso
        self.frames = frames
        // Outside the mask rect the kernel roots blades on `params.groundY`.
        self.groundYRange = groundYRange.map { min($0.lowerBound, params.groundY)...max($0.upperBound, params.groundY) }
            ?? -1e6...1e6
        self.resetPipeline = resetPSO
        self.finalizePipeline = finPSO
        self.vertexBuffer = vBuf
        self.counterBuffer = cntBuf
        self.drawArgsBuffer = argBuf
        self.capacity = capacity
        self.indicesPerBlade = params.segments * 6
        self.indexBuffer = iBuf
        self.indexCount = indices.count
        self.maskTexture = maskTexture
        self.groundTexture = groundTexture
        self.params = params
        self.maskRect = SIMD4(maskMin.x, maskMin.y, 1 / max(maskSize.x, 1e-3), 1 / max(maskSize.y, 1e-3))
        self.renderer = renderer
        self.bladeCount = blades
        self.vertexCount = verts

        // Fill the buffers once BEFORE registering, so the first presented frame has real blades.
        encodeGenerate(camera: renderer.camera.position, time: 0)

        let desc = IlluminatoramaGPUMeshDescriptor(
            positionBuffer: dummy, normalBuffer: dummy,
            vertexCount: verts,
            bodyIndexBuffer: iBuf, bodyIndexCount: indices.count, bodyIndexType: .uint32,
            doubleSided: true,
            shadowCastsBothFaces: true,
            directVertexBuffer: vBuf,
            indirectDrawBuffer: argBuf)
        guard let handle = renderer.registerGPUMesh(desc) else { return nil }
        self.meshHandle = handle
        memset(argBuf.contents(), 0, argBuf.length)
    }

    private static let drawRecordStride = 20

    /// Points the sun cascades past the limit at the empty draw record, and regenerates once so the
    /// shadow maps are redrawn rather than reused.
    private func applyShadowCascadeLimit() {
        guard let mesh = meshHandle?.mesh else { return }
        for c in 0..<3 { mesh.shadowViewDrawOffsets[.cascade(c)] = c >= shadowCascadeLimit ? Self.drawRecordStride : nil }
        lastStep = nil
    }

    /// Blade triangles sun cascade `cascade` draws. Diagnostics; drain the queue first (`keptBladeCount`).
    public func shadowTriangles(cascade: Int) -> Int {
        meshHandle?.mesh.shadowTriangleEstimate(view: .cascade(cascade)) ?? 0
    }

    /// The kernel writes through `encodeGenerate`; a tile field has no sim, so a "step" is one dispatch.
    ///   - windScale: multiplies `params.windAmp` — the host's gust strength / its calibration, so the
    ///     field obeys the same sway switch as the trees (0 freezes it).
    public func step(camera: SIMD3<Float>, time: Float, windScale: Float = 1) {
        guard !isTornDown else { return }
        // With no wind the blades do not depend on the time, so a parked camera asks for the same field.
        let wind = params.windAmp * windScale
        var asked = [camera.x, camera.y, camera.z, wind, wind == 0 ? 0 : time, blockCull ? 1 : 0]
        for p in viewPlanes(camera: camera) { asked += [p.x, p.y, p.z, p.w] }
        if skipsUnchangedSteps, asked == lastStep {
            // Nothing rewrote the blades, so the sun's shadow maps of them still hold.
            if let kind = meshHandle?.kind { renderer?.setGPUMeshStill(kind, true) }
            return
        }
        let onlyCamera = lastStep.map { $0.count > 6 && Array($0[3 ... 5]) == Array(asked[3 ... 5]) } ?? false
        encodeGenerate(camera: camera, time: time, windScale: windScale, joins: joinsFrame)
        if onlyCamera, Self.sunMapsHoldThroughCameraSteps, let kind = meshHandle?.kind { renderer?.setGPUMeshStill(kind, true) }
        lastStep = asked
    }

    private var alone: MTLEvent?, turns: UInt64 = 0
    /// What a `step` asked for while `joinsFrame` is on, until a frame encodes it.
    private var pending: (frame: (uniforms: MTLBuffer, blocks: MTLBuffer), list: GrassTileBlocks)?

    /// Encode the blades the last `step` asked for into the frame that draws them, ahead of its passes (`joinsFrame`).
    ///
    /// It waits for everything encoded before it, so it runs alone. Whenever this pass overlapped other GPU work, the leaf cut of its own
    /// frame or the lighting of the frame before, every later pass of the frame ran 2–8 % slower on an M1 Max: 0.7 ms of a 3840 x 2160
    /// frame, for the same picture. Not the order of the blades or of the leaves (both held fixed, no change). Passes that compute lose
    /// most and passes that read memory least, which looks like a lower clock; the chip does not report one.
    public func encodePending(_ cb: MTLCommandBuffer) {
        guard !isTornDown, let p = pending else { return }
        if alone == nil { alone = engine.device.makeEvent() }
        if let alone { turns += 1; cb.encodeSignalEvent(alone, value: turns); cb.encodeWaitForEvent(alone, value: turns) }
        let descriptor = renderer?.passTimerDescriptor("grass.generate")
        guard let enc = descriptor.flatMap({ cb.makeComputeCommandEncoder(descriptor: $0) }) ?? cb.makeComputeCommandEncoder() else { return }
        pending = nil
        encode(p.frame, p.list, enc)
    }

    private func encodeGenerate(camera: SIMD3<Float>, time: Float, windScale: Float = 1, viewCull: Bool = true, joins: Bool = false) {
        lastStep = nil          // whoever generates outside `step` leaves other blades in the buffers
        if let kind = meshHandle?.kind { renderer?.setGPUMeshStill(kind, false) }
        generateCount += 1
        let p = params
        let planes = viewCull ? viewPlanes(camera: camera) : Array(repeating: SIMD4<Float>(0, 0, 0, 1e9), count: 4)
        let frame = frames[frameCursor]
        frameCursor = (frameCursor + 1) % frames.count
        frame.uniforms.contents().bindMemory(to: GrassTileUniforms.self, capacity: 1).pointee =
            GrassTileUniforms(
                camera: SIMD4(camera, time),
                shape: SIMD4(p.groundY, p.windAmp * windScale, p.windHeading, p.widenPerRing),
                sizes: SIMD4(p.baseCellSize, p.baseHalfWidth, p.heightMin, p.heightRange),
                maskRect: maskRect,
                rootC: SIMD4(p.rootColor, 0), midC: SIMD4(p.midColor, 0), tipC: SIMD4(p.tipColor, 0),
                misc: SIMD4(p.foliageSSS ? 0 : 1, p.farTint, p.farLift, p.heightPerRing),
                ringInfo: GrassTileUniforms.RingInfo(p.rings),
                ringCount: UInt32(p.rings.count), segments: UInt32(p.segments),
                capacity: UInt32(capacity), pad1: 0,
                plane0: planes[0], plane1: planes[1], plane2: planes[2], plane3: planes[3],
                tune: SIMD4(p.farRange.x, p.farRange.y, p.liftRange.x, p.liftRange.y),
                tune2: SIMD4(p.rootOcclusion, p.farNormalUp, p.normalUpRange.x, p.normalUpRange.y),
                tune3: SIMD4(p.steepCos.x, p.steepCos.y, p.steepRange.x, p.steepRange.y),
                tune4: SIMD4(p.alwaysKeepRadius, p.grazeCover, 0, 0))
        let list = GrassTileBlocks(
            params: p,
            view: .init(camera: camera, planes: planes, alwaysKeepRadius: p.alwaysKeepRadius,
                        groundY: groundYRange, windAmp: p.windAmp * windScale),
            cull: blockCull)
        list.blocks.withUnsafeBytes { src in
            guard let base = src.baseAddress, src.count <= frame.blocks.length else { return }
            frame.blocks.contents().copyMemory(from: base, byteCount: src.count)
        }
        if joins { pending = (frame, list); return }
        pending = nil
        guard let cb = engine.commandQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        cb.label = "GrassTiles.generate"
        encode(frame, list, enc)
        cb.addCompletedHandler { [weak self] buf in
            guard let self else { return }
            self.timingLock.lock()
            self._lastGenerateGPUMs = (buf.gpuEndTime - buf.gpuStartTime) * 1000
            self.timingLock.unlock()
        }
        cb.commit()
    }

    private func encode(_ frame: (uniforms: MTLBuffer, blocks: MTLBuffer), _ list: GrassTileBlocks, _ enc: MTLComputeCommandEncoder) {
        enc.label = "GrassTiles.generate"
        enc.setComputePipelineState(resetPipeline)
        enc.setBuffer(counterBuffer, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(vertexBuffer, offset: 0, index: 0)
        enc.setBuffer(counterBuffer, offset: 0, index: 1)
        enc.setBuffer(frame.uniforms, offset: 0, index: 3)
        enc.setBuffer(frame.blocks, offset: 0, index: 5)
        enc.setTexture(maskTexture, index: 0)
        enc.setTexture(groundTexture, index: 1)
        let cells = GrassTileBlocks.cellsPerSide * GrassTileBlocks.cellsPerSide
        for (r, range) in list.ranges.enumerated() where range.count > 0 {
            var dispatch = SIMD4<UInt32>(UInt32(r), UInt32(range.offset), UInt32(range.count), 0)
            enc.setBytes(&dispatch, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 4)
            let threads = range.count * cells * params.rings[r].bladesPerCell
            enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(threads, pipeline.maxTotalThreadsPerThreadgroup),
                                                               height: 1, depth: 1))
        }
        enc.setComputePipelineState(finalizePipeline)
        var info = SIMD2<UInt32>(UInt32(indicesPerBlade), UInt32(capacity))
        enc.setBuffer(counterBuffer, offset: 0, index: 0)
        enc.setBuffer(drawArgsBuffer, offset: 0, index: 1)
        enc.setBytes(&info, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Four inward-facing planes through the camera bounding its view cone, widened ~20 % so a
    /// jittered/supersampled frame or a camera that moved since this step never exposes a missing blade.
    /// An orthographic camera gets planes that pass everything.
    private func viewPlanes(camera: SIMD3<Float>) -> [SIMD4<Float>] {
        guard let cam = renderer?.camera, !cam.isOrthographic else {
            return Array(repeating: SIMD4<Float>(0, 0, 0, 1e9), count: 4)
        }
        let f = simd_normalize(cam.target - cam.position)
        let r = simd_normalize(simd_cross(f, cam.up))
        let u = simd_cross(r, f)
        let tanY = tan(cam.fovYRadians * 0.5) * 1.2
        let tanX = tanY * max(cam.aspect, 1) * 1.1
        func plane(_ n: SIMD3<Float>) -> SIMD4<Float> {
            let nn = simd_normalize(n)
            return SIMD4(nn, -simd_dot(nn, camera))
        }
        return [plane(r + f * tanX), plane(-r + f * tanX), plane(u + f * tanY), plane(-u + f * tanY)]
    }

    /// Blades the last generate kept (drains the queue first).
    public func keptBladeCount() -> Int {
        if let cb = engine.commandQueue.makeCommandBuffer() { cb.commit(); cb.waitUntilCompleted() }
        return min(Int(counterBuffer.contents().bindMemory(to: UInt32.self, capacity: 1).pointee), capacity)
    }

    /// Every kept blade as (root midpoint, tip midpoint), sorted by root so two generations compare
    /// index-for-index (the kernel's output order is whatever the atomics produced).
    private func readKeptBlades() -> [(root: SIMD3<Float>, tip: SIMD3<Float>)] {
        let kept = keptBladeCount()
        let rows = params.segments + 1
        let verts = vertexBuffer.contents().bindMemory(to: IlluminatoramaVertex.self, capacity: capacity * rows * 2)
        var out: [(root: SIMD3<Float>, tip: SIMD3<Float>)] = []
        out.reserveCapacity(kept)
        for b in 0..<kept {
            let v = b * rows * 2
            out.append(((verts[v].position + verts[v + 1].position) * 0.5,
                        (verts[v + (rows - 1) * 2].position + verts[v + (rows - 1) * 2 + 1].position) * 0.5))
        }
        return out.sorted { a, b in
            a.root.x != b.root.x ? a.root.x < b.root.x : (a.root.z != b.root.z ? a.root.z < b.root.z : a.root.y < b.root.y)
        }
    }

    /// TEST-OBSERVABLE: world position of every KEPT blade's root (all views — no view cull applied by the
    /// caller's generate; see `bladeRoots(cameraAt:)`). Drains the sim queue first.
    public func readBladeRoots() -> [SIMD3<Float>] { readKeptBlades().map(\.root) }

    /// TEST-OBSERVABLE: tip positions (last row midpoint) of every KEPT blade, sorted by root, after
    /// regenerating at `time` with the given wind scale — lets a gate compare two times/scales.
    public func bladeTips(cameraAt camera: SIMD3<Float>, time: Float, windScale: Float) -> [SIMD3<Float>] {
        encodeGenerate(camera: camera, time: time, windScale: windScale, viewCull: false)
        return readKeptBlades().map(\.tip)
    }

    /// TEST-OBSERVABLE: the roots this field would grow with the camera at `camera` (regenerates with NO
    /// view cull, then reads). The field is view-dependent by design — it only exists around the viewer —
    /// so a test asks "what grows HERE" rather than "what grows in the yard".
    public func bladeRoots(cameraAt camera: SIMD3<Float>, viewCull: Bool = false) -> [SIMD3<Float>] {
        encodeGenerate(camera: camera, time: 0, viewCull: viewCull)
        return readBladeRoots()
    }

    /// TEST-OBSERVABLE: blades kept for the CURRENT view (view cull on) with the camera at `camera`.
    public func keptBladeCount(cameraAt camera: SIMD3<Float>) -> Int {
        encodeGenerate(camera: camera, time: 0)
        return keptBladeCount()
    }

    /// TEST-OBSERVABLE: blades the view at `camera` WANTS to draw, not clamped to the buffer — what a host
    /// sizes `visibleFraction` against (anything past `capacity` is dropped). `viewCull: false` is the
    /// uncut field: what an orthographic camera, which culls nothing, asks for.
    public func bladeDemand(cameraAt camera: SIMD3<Float>, viewCull: Bool = true) -> Int {
        encodeGenerate(camera: camera, time: 0, viewCull: viewCull)
        if let cb = engine.commandQueue.makeCommandBuffer() { cb.commit(); cb.waitUntilCompleted() }
        return Int(counterBuffer.contents().bindMemory(to: UInt32.self, capacity: 1).pointee)
    }

    public func teardown() {
        guard !isTornDown else { return }
        isTornDown = true
        renderer?.removeMesh(meshHandle.kind)
        renderer = nil
    }
}

/// Mirror of `GrassTileUniforms` in GrassTiles.metal — keep field order in lockstep.
struct GrassTileUniforms {
    var camera: SIMD4<Float>
    var shape: SIMD4<Float>
    var sizes: SIMD4<Float>
    var maskRect: SIMD4<Float>
    var rootC: SIMD4<Float>
    var midC: SIMD4<Float>
    var tipC: SIMD4<Float>
    var misc: SIMD4<Float>
    var ringInfo: RingInfo
    var ringCount: UInt32
    var segments: UInt32
    var capacity: UInt32
    var pad1: UInt32
    var plane0: SIMD4<Float>, plane1: SIMD4<Float>, plane2: SIMD4<Float>, plane3: SIMD4<Float>
    var tune: SIMD4<Float>
    var tune2: SIMD4<Float>
    var tune3: SIMD4<Float>
    var tune4: SIMD4<Float>

    /// Eight `uint4` (x = window, y = blades per cell) laid out as a Metal `uint4[8]`.
    struct RingInfo {
        var r0: SIMD4<UInt32>, r1: SIMD4<UInt32>, r2: SIMD4<UInt32>, r3: SIMD4<UInt32>
        var r4: SIMD4<UInt32>, r5: SIMD4<UInt32>, r6: SIMD4<UInt32>, r7: SIMD4<UInt32>
        init(_ rings: [GrassTileField.Params.Ring]) {
            func v(_ i: Int) -> SIMD4<UInt32> {
                i < rings.count ? SIMD4(UInt32(rings[i].window), UInt32(rings[i].bladesPerCell), 0, 0) : .zero
            }
            r0 = v(0); r1 = v(1); r2 = v(2); r3 = v(3); r4 = v(4); r5 = v(5); r6 = v(6); r7 = v(7)
        }
    }
}

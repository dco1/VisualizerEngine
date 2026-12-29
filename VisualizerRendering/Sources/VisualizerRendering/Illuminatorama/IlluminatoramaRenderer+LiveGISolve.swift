import Foundation
import Metal
import simd

// Daydream DH-1842 — the live GI grid's ONE-FRAME SOLVE (`Shaders/IlluminatoramaLiveGI.metal`, the
// second half, for what a probe holds and how each part is found without leaving anything to chance).
//
// The contract: nothing arrives. When the lights, the sky or the scene change, the whole grid is solved
// again in that frame's command buffer — first arrival, then `liveGIBouncePasses` bounces — and the next
// frame reads it; while nothing changes, nothing is encoded. The one thing that takes a frame longer is
// the CENSUS (which room each probe of the whole box stands in): it runs when the ray-tracing structure
// is REBUILT (walls, a piece added or removed), and the host hears it land before the list of probes
// worth solving is rebuilt from it; until then the previous list — still right for every room that did
// not move — is solved.

/// Set from the census command buffer's completion handler; read on the main actor.
final class LiveGICensusFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flying = false, landed = false, generation = 0
    var inFlight: Bool { lock.lock(); defer { lock.unlock() }; return flying }
    /// Finished on the GPU and not yet taken.
    var hasLanded: Bool { lock.lock(); defer { lock.unlock() }; return landed }
    /// A census has been encoded: returns its ticket.
    func launch() -> Int { lock.lock(); defer { lock.unlock() }; flying = true; landed = false; generation += 1; return generation }
    func land(_ ticket: Int) { lock.lock(); defer { lock.unlock() }; if ticket == generation { flying = false; landed = true } }
    /// True once, after the last census launched has finished on the GPU.
    func takeLanded() -> Bool { lock.lock(); defer { lock.unlock() }; let l = landed; landed = false; return l }
    func reset() { lock.lock(); defer { lock.unlock() }; flying = false; landed = false; generation += 1 }
}

/// Mirror of `LiveGISolveUniforms` (IlluminatoramaLiveGI.metal).
struct IlluminatoramaLiveGISolveUniforms {
    var grid = IlluminatoramaLiveGIGrid()
    var sunDir: SIMD4<Float> = .zero
    var sunColor: SIMD4<Float> = .zero
    var skyAmbient: SIMD4<Float> = .zero
    var counts: SIMD4<UInt32> = .zero
    var lights: SIMD4<UInt32> = .zero
    var points: SIMD4<UInt32> = .zero
    var masks: SIMD4<UInt32> = .zero
    var misc: SIMD4<Float> = .zero
    var stage: SIMD4<UInt32> = .zero
}

extension IlluminatoramaRenderer {

    /// `LiveGINear` (IlluminatoramaLiveGI.h): a 64-byte head and 16 patches of 128 bytes (DH-2114).
    static let liveGINearBytes = 64 + 16 * 128

    /// DIAGNOSTIC — the sun patches the last solve left for the surfaces beside them (DH-2114): half sides, centre, radiance, points.
    public func liveGINearPatches() -> [(center: SIMD3<Float>, ex: SIMD3<Float>, ey: SIMD3<Float>, normal: SIMD3<Float>, radiance: SIMD3<Float>, points: Int)] {
        guard let b = lgi.probes, lgi.status.nearSun else { return [] }
        let p = b.contents() + 2 * lgi.status.probeCount * MemoryLayout<IlluminatoramaLiveGIProbe>.stride
        return (0 ..< min(Int(p.load(as: UInt32.self)), 16)).map { i in
            let f = (p + 64 + i * 128).assumingMemoryBound(to: Float.self), u = (p + 64 + i * 128).assumingMemoryBound(to: UInt32.self)
            func v(_ k: Int) -> SIMD3<Float> { SIMD3(f[k], f[k + 1], f[k + 2]) }
            return (v(8), v(12), v(16), v(20), v(24), u[28].nonzeroBitCount + u[29].nonzeroBitCount)
        }
    }

    /// Solve the whole grid in the frame something changes, with no memory (DH-1842). Off ⇒ the
    /// spread-out, time-averaged update (DH-1567).
    public var liveGIInstant: Bool {
        get { lgi.instant }
        set { if newValue != lgi.instant { lgi.instant = newValue; resetLiveGI() } }
    }
    /// Sphere rays per probe (a multiple of 16, 16…64): the room's own surfaces.
    public var liveGISphereRays: Int { get { lgi.sphereRays } set { lgi.sphereRays = max(16, min(64, (newValue / 16) * 16)) } }
    /// Samples along each side of an aperture's lattice (n² rays to each of a probe's four apertures).
    public var liveGIApertureSide: Int { get { lgi.apertureSide } set { lgi.apertureSide = max(1, min(16, newValue)) } }
    /// Sun rays along each side of an aperture (n² lit points per opening the sun enters).
    public var liveGISunSide: Int { get { lgi.sunSide } set { lgi.sunSide = max(1, min(8, newValue)) } }
    /// Lit points the lamps may leave between them (their rays are shared out under this cap).
    public var liveGIMaxLampPoints: Int { get { lgi.maxLitPoints } set { lgi.maxLitPoints = max(0, min(4096, newValue)) } }
    /// Bounces after the first arrival, iterated in the frame (no rays).
    public var liveGIBouncePasses: Int { get { lgi.bouncePasses } set { lgi.bouncePasses = max(0, min(12, newValue)) } }
    /// DIAGNOSTIC — parts of the solve left out (1 sphere rays' outdoors + glow, 2 aperture samples, 4 the
    /// sun's lit points, 8 the lamps', 64 what stands close before a sunlit point: a curtain's folds, 128 the glowing
    /// rectangles' lit points, DH-2111, 256 the census's rule for a point on top of a room, 512 the sun patches asked directly
    /// by the surfaces close to them, 1024 what the panes keep of the sun, DH-2114), to read what each one brings. 0 ships.
    nonisolated(unsafe) public static var liveGISolveLeftOut = 0
    /// Indoors a clear coat reflects the solved grid's room, as its base layer does; off ⇒ the outdoor sky (Daydream DH-1994).
    nonisolated(unsafe) public static var liveGICoatReflectsRoom = true
    /// The rays a probe sends through the openings stand on Fibonacci lattices, most of them in the largest of eight openings
    /// (n = 3, 4, 5, 6 ⇒ 36, 63, 100, 144 rays; 16 the reference), instead of an n × n grid in each of four (Daydream DH-1993).
    nonisolated(unsafe) public static var liveGIApertureFibonacci = true
    /// Each probe reads its neighbours' opening samples beside its own (Daydream DH-1996). Off is the A/B control.
    nonisolated(unsafe) public static var liveGIShareOpenings = true
    /// Daydream DH-2000 — the grid lights the OPEN AIR inside its box too (a courtyard, a deck under the eaves): the sky
    /// the house leaves open, and the bounce off its walls. `false` ⇒ outdoor surfaces see the whole open sky, as before.
    nonisolated(unsafe) public static var liveGIOutdoors = true
    /// A reflection out of doors meets the house where the open air's points say it stands (Daydream DH-2009); `false` ⇒ the sky behind it.
    nonisolated(unsafe) public static var liveGIOutdoorReflections = true
    /// How far past the host's box the grid then reaches, in plan and above (metres); less where the probe cap is near.
    nonisolated(unsafe) public static var liveGIOutdoorReach: Float = 3
    /// **Every opening the house has onto the outdoors** — a window, a glazed door — as the rectangle the
    /// light comes through (`center`, `ex`, `ey`, emitting side into the room, `apertureOpacity` = 1 − the
    /// pane's transmittance, `isAperture` 1; colour unused). The one-frame solve samples the sky through
    /// these and sends the sun through them. The host's whole list, not the view's lights: a room lights
    /// the same whichever windows this frame draws as lights.
    public var liveGIOpenings: [IlluminatoramaAreaLight] {
        get { lgi.openings }
        set { lgi.openings = newValue }
    }
    /// **Every glowing rectangle in the house's rooms** — a closed curtain with daylight behind it, a light strip — so that what
    /// it sheds comes back off the walls too (Daydream DH-2111). The host's whole list, like `liveGIOpenings`, in the
    /// area lights' own units; an aperture among them is skipped. Empty ⇒ the solve is what it was.
    public var liveGIEmitters: [IlluminatoramaAreaLight] {
        get { lgi.emitters }
        set { lgi.emitters = newValue }
    }
    /// The glowing rectangles in pieces of at most `piece` metres a side: each sends its own few rays, so a wide one covers
    /// the room as evenly as a small one covers its pool.
    static func liveGIEmitterPieces(_ emitters: [IlluminatoramaAreaLight], piece: Float = 0.8) -> [IlluminatoramaAreaLight] {
        var out: [IlluminatoramaAreaLight] = []
        for e in emitters where e.isAperture == 0 && simd_reduce_max(e.color) > 0 {
            let nx = max(1, min(8, Int((2 * simd_length(e.ex) / piece).rounded(.up))))
            let ny = max(1, min(8, Int((2 * simd_length(e.ey) / piece).rounded(.up))))
            for i in 0 ..< nx {
                for j in 0 ..< ny {
                    var p = e
                    p.ex = e.ex / Float(nx); p.ey = e.ey / Float(ny)
                    p.center = e.center + p.ex * Float(2 * i + 1 - nx) + p.ey * Float(2 * j + 1 - ny)
                    out.append(p)
                }
            }
        }
        return out
    }
    /// The sky texture's content, as a number that moves when the SKY changes (the host's
    /// `VolumetricCloudRenderer.domeContentGeneration`, not its count of bakes: the dome is re-drawn as the
    /// camera moves too). The openings show that sky, so a new one is a change of light. Compared exactly.
    public var liveGISkyGeneration: Int { get { lgi.skyGeneration } set { lgi.skyGeneration = newValue } }
    /// The grid has an answer the frame may read (the one-frame mode: it has been solved at least once).
    public var liveGISolved: Bool { liveGIWanted && (!lgi.instant || lgi.status.solves > 0) }

    /// The solved grid as it stands, to carry across a re-make (nil when there is no answer to keep).
    func liveGICarriedAnswer() -> (grid: IlluminatoramaLiveGIGrid, probes: [IlluminatoramaLiveGIProbe])? {
        guard lgi.instant, lgi.status.solves > 0, let buf = lgi.probes else { return nil }
        let n = lgi.status.probeCount
        guard n > 0, buf.length >= n * MemoryLayout<IlluminatoramaLiveGIProbe>.stride else { return nil }
        let p = buf.contents().bindMemory(to: IlluminatoramaLiveGIProbe.self, capacity: n)
        return (lgi.grid, Array(UnsafeBufferPointer(start: p, count: n)))
    }

    /// Put a carried answer back where the new lattice still has its points, and keep the grid readable:
    /// a re-made grid shows the light it had until its own solve lands (one that is owed already),
    /// where an empty one would show the room by direct light alone for those frames — a dip, on
    /// every step of an outer wall's drag.
    func liveGIRestore(_ old: (grid: IlluminatoramaLiveGIGrid, probes: [IlluminatoramaLiveGIProbe])) {
        guard let buf = lgi.probes else { return }
        let s = lgi.grid.originSpacing.w
        guard abs(old.grid.originSpacing.w - s) < 1e-5 else { return }
        let shift = (SIMD3(old.grid.originSpacing.x, old.grid.originSpacing.y, old.grid.originSpacing.z)
                     - SIMD3(lgi.grid.originSpacing.x, lgi.grid.originSpacing.y, lgi.grid.originSpacing.z)) / s
        let o = SIMD3(Int(shift.x.rounded()), Int(shift.y.rounded()), Int(shift.z.rounded()))
        guard simd_length(shift - SIMD3(Float(o.x), Float(o.y), Float(o.z))) < 1e-3 else { return }   // not the same lattice
        let od = SIMD3(Int(old.grid.dimsEnabled.x), Int(old.grid.dimsEnabled.y), Int(old.grid.dimsEnabled.z))
        let nd = SIMD3(Int(lgi.grid.dimsEnabled.x), Int(lgi.grid.dimsEnabled.y), Int(lgi.grid.dimsEnabled.z))
        let dst = buf.contents().bindMemory(to: IlluminatoramaLiveGIProbe.self, capacity: nd.x * nd.y * nd.z)
        var kept = 0
        for z in 0..<od.z { for y in 0..<od.y { for x in 0..<od.x {
            let n = SIMD3(x + o.x, y + o.y, z + o.z)
            guard n.x >= 0, n.y >= 0, n.z >= 0, n.x < nd.x, n.y < nd.y, n.z < nd.z else { continue }
            dst[n.x + nd.x * (n.y + nd.y * n.z)] = old.probes[x + od.x * (y + od.y * z)]
            kept += 1
        } } }
        if kept > 0 { lgi.status.solves = 1 }                          // it has an answer: the frame may read it
    }

    /// The probes worth solving: those the last census put in a room.
    private func rebuildLiveGISolveList() {
        let count = lgi.status.probeCount
        guard count > 0, let probes = lgi.probes else { lgi.liveCount = 0; return }
        if (lgi.liveList?.length ?? 0) != count * 4 {
            lgi.liveList = device.makeBuffer(length: count * 4, options: .storageModeShared)
            lgi.liveList?.label = "Illuminatorama.liveGI.liveList"
        }
        guard let list = lgi.liveList else { lgi.liveCount = 0; return }
        let src = probes.contents().bindMemory(to: IlluminatoramaLiveGIProbe.self, capacity: count)
        let dst = list.contents().bindMemory(to: UInt32.self, capacity: count)
        var n = 0
        // Out of doors every other point (`kLiveGIOutdoorStep`), and one left out answers nothing.
        let d = lgi.status.dims
        func solvedOutdoors(_ i: Int) -> Bool { (i % d.x) % 2 == 0 && (i / d.x % d.y) % 2 == 0 && (i / (d.x * d.y)) % 2 == 0 }
        for i in 0..<count where src[i].heat != 0 || (src[i].sunUpdateCount < 0 && solvedOutdoors(i)) {
            dst[n] = UInt32(i)
            n += 1
        }
        lgi.liveCount = n
        lgi.status.liveProbes = n
        if let b = lgi.scratchProbes { memset(b.contents(), 0, b.length) }   // a probe that left the list lights nothing
    }

    private func liveGISolvePipeline(_ name: String) -> MTLComputePipelineState? {
        if let p = lgi.solvePipelines[name] { return p }
        let p = blockingLightingCompile
            ? engine.pipelineCache.pipelineState(name: name, device: device)
            : engine.pipelineCache.pipelineStateAsync(name: name, device: device,
                                                      constants: MTLFunctionConstantValues(), variantKey: "base")
        if let p { lgi.solvePipelines[name] = p }
        return p
    }

    // MARK: when the scene is a change

    /// Only what a ray can meet changes the grid's light (Daydream DH-2098). A tree out in the view steps to another level of
    /// detail as the camera turns, in raster-only draws; taken for a new house, each step cost a census and two whole-grid
    /// solves, 60 to 90 ms. `VIZ_LIVEGI_ANY_MOTION=1` starts it as it was.
    nonisolated(unsafe) public static var liveGIIgnoresUntracedMotion = ProcessInfo.processInfo.environment["VIZ_LIVEGI_ANY_MOTION"] != "1"

    /// Do the two lists hold the same draws in the same places, raster-only ones left out? Both are the same up to `from`.
    nonisolated static func sameTracedShapes(_ a: [InstanceRef], _ b: [InstanceRef], from: Int) -> Bool {
        a.withUnsafeBufferPointer { pa in
            b.withUnsafeBufferPointer { pb in
                let full = IlluminatoramaInstance.rtExcludeFully
                var i = from, j = from
                while true {
                    while i < pa.count, pa[i].data.rtExclude == full { i += 1 }
                    while j < pb.count, pb[j].data.rtExclude == full { j += 1 }
                    guard i < pa.count, j < pb.count else { return i >= pa.count && j >= pb.count }
                    guard pa[i].data.rtExclude == pb[j].data.rtExclude,
                          sameShadowShape(pa.baseAddress! + i, pb.baseAddress! + j) else { return false }
                    i += 1; j += 1
                }
            }
        }
    }

    /// Geometry moved this frame. Called once a frame from `updateRTAccel`, whoever the TLAS's clients are.
    func liveGITrackSceneMotion() {
        if lgi.instant, gbs.tracedShapeStableFrames == 0 { lgi.sceneMoved = true; lgi.tracedMovedSinceSync = true }
    }

    /// A scene that moved and has now stopped is ONE change, noted the frame it stops — not one per
    /// frame of the move (a drag would solve the house thirty times a second and still be a frame
    /// behind the piece), and not at all for what only changes its surface every frame (a television's
    /// flicker, a selection's glow). Called where the TLAS is known to hold this frame's geometry.
    func liveGINoteSettledMove() {
        guard lgi.instant, lgi.sceneMoved, gbs.tracedShapeStableFrames >= lgi.instantStableFrames else { return }
        lgi.sceneMoved = false
        liveGINoteChange()
    }

    /// The grid is the TLAS's only client: does it need the TLAS this frame? It does for its first
    /// answer (a census, then a solve), for a census or a solve it owes (a light changed, the sky was re-drawn), and for a move
    /// that has just stopped. Otherwise the TLAS is left exactly as it is — no rebuild, no refit — and
    /// the probes keep their light: while a piece is being dragged, and while nothing is happening at
    /// all. (Asking only "has the scene held still?" starved the first answer for ever in a scene
    /// where something always moves.)
    func liveGISolveLeavesTheTLASAlone() -> Bool {
        liveGINoteLightingChanges()
        // (A solve is owed only where there is a probe to solve: a house whose rooms hold none owes nothing, for ever.)
        let owes = lgi.censusOwed || lgi.censusFlag.inFlight || lgi.censusFlag.hasLanded || (lgi.solveOwed && lgi.liveCount > 0)
        let stopped = lgi.sceneMoved && gbs.tracedShapeStableFrames >= lgi.instantStableFrames
        if rts.rtTLAS == nil || owes || stopped { return false }
        if lgi.sceneMoved { lgi.status.deferredFrames += 1; lgi.syncOwed = true }
        return true
    }

    func encodeLiveGISolve(_ cb: MTLCommandBuffer) {
        lgi.status.raysLastFrame = 0
        guard liveGIAllocated, rts.rtTLASActive, let tlas = rts.rtTLAS, let probes = lgi.probes,
              let instData = rts.rtInstanceDataBuffer, let objN = rts.rtObjNormalBuffer else { return }
        guard let censusK = liveGISolvePipeline("illumi_live_gi_solve_census"),
              let pointsK = liveGISolvePipeline("illumi_live_gi_solve_points"),
              let pickK = liveGISolvePipeline("illumi_live_gi_solve_pick"),
              let traceK = liveGISolvePipeline("illumi_live_gi_solve_trace"),
              let gatherK = liveGISolvePipeline("illumi_live_gi_solve_gather"),
              let nearPatchesK = liveGISolvePipeline("illumi_live_gi_solve_near_patches"),
              let nearProbesK = liveGISolvePipeline("illumi_live_gi_solve_near_probes"),
              let cellsK = liveGISolvePipeline("illumi_live_gi_solve_cells") else { return }
        liveGINoteLightingChanges()
        if lgi.censusFlag.takeLanded() {
            rebuildLiveGISolveList()
            lgi.solveOwed = true
        }
        let census = lgi.censusOwed && !lgi.censusFlag.inFlight
        let solve = lgi.solveOwed && lgi.liveCount > 0 && lgi.liveList != nil
        guard census || solve else { return }

        let count = lgi.status.probeCount
        let probeBytes = count * MemoryLayout<IlluminatoramaLiveGIProbe>.stride
        if (lgi.scratchProbes?.length ?? 0) != probeBytes {
            lgi.scratchProbes = device.makeBuffer(length: probeBytes, options: .storageModeShared)
            lgi.scratchProbes?.label = "Illuminatorama.liveGI.scratch"
            if let b = lgi.scratchProbes { memset(b.contents(), 0, b.length) }
            lgi.baseParts = device.makeBuffer(length: probeBytes, options: .storageModePrivate)
            lgi.baseParts?.label = "Illuminatorama.liveGI.base"
        }
        let H = lgi.sphereRays, n = lgi.apertureSide, per = H + 4 * n * n
        let live = solve ? lgi.liveCount : 0
        let lampCount = glassHitLocalLightsEnabled ? pointLights.count + spotLights.count : 0
        // The OPENINGS the solve aims at and sends the sun through: the host's own list, which holds every
        // one of them whatever this frame's view registers as a light.
        let areaCount = lgi.openings.count
        let glows = Self.liveGIEmitterPieces(lgi.emitters)
        let openingBytes = max(areaCount + glows.count, 1) * MemoryLayout<IlluminatoramaAreaLight>.stride
        if (lgi.openingsBuffer?.length ?? 0) < openingBytes {
            lgi.openingsBuffer = device.makeBuffer(length: openingBytes * 2, options: .storageModeShared)
            lgi.openingsBuffer?.label = "Illuminatorama.liveGI.openings"
        }
        guard let openingsBuffer = lgi.openingsBuffer else { return }
        lgi.openings.withUnsafeBytes { src in
            if let base = src.baseAddress, src.count > 0 { memcpy(openingsBuffer.contents(), base, src.count) }
        }
        glows.withUnsafeBytes { src in                                // the glowing rectangles, after the openings
            let at = areaCount * MemoryLayout<IlluminatoramaAreaLight>.stride
            if let base = src.baseAddress, src.count > 0 { memcpy(openingsBuffer.contents() + at, base, src.count) }
        }
        let sunPer = lgi.sunSide * lgi.sunSide
        let sunRays = simd_reduce_add(rtSunColor) > 0 ? areaCount * sunPer : 0
        let raysPerLamp = lampCount > 0 ? max(1, min(32, (lgi.maxLitPoints) / lampCount)) : 0
        let lampRays = lampCount * raysPerLamp
        let raysPerGlow = glows.isEmpty ? 0 : max(1, min(32, lgi.maxLitPoints / glows.count))
        let litCount = lampRays + glows.count * raysPerGlow + sunRays
        // Never smaller than ONE of the largest entry bound here (a lit point, 48 bytes): a scene with
        // nothing lit — no lamp on, no sun through an opening — asks for zero bytes, and a kernel that
        // declares the buffer must still be handed room for an element. A release build does not care;
        // Metal's validation layer (every Xcode debug run) aborts the app on the first solve.
        func ensure(_ buf: inout MTLBuffer?, _ bytes: Int, _ label: String) -> MTLBuffer? {
            if (buf?.length ?? 0) < max(bytes, 64) {
                buf = device.makeBuffer(length: max(bytes, 64) * 5 / 4, options: .storageModePrivate)
                buf?.label = label
            }
            return buf
        }
        guard let results = ensure(&lgi.rayResults, live * per * 32, "Illuminatorama.liveGI.rays"),
              let hits = ensure(&lgi.hits, live * H * 32, "Illuminatorama.liveGI.hits"),
              let picks = ensure(&lgi.aperturePicks, live * 8 * 4, "Illuminatorama.liveGI.aperturePicks"),
              let lit = ensure(&lgi.litPoints, litCount * 48, "Illuminatorama.liveGI.litPoints"),
              let scratch = lgi.scratchProbes, let base = lgi.baseParts else { return }

        var u = IlluminatoramaLiveGISolveUniforms()
        u.grid = lgi.grid
        u.sunDir = SIMD4(simd_normalize(rtSunDirection), max(0, iblIntensity))
        u.sunColor = SIMD4(rtSunColor, max(0, scotopicDesaturation))
        u.skyAmbient = SIMD4(ambientColor, lgi.maxRayDistance)
        u.counts = SIMD4(UInt32(live), UInt32(H), UInt32(n), UInt32(areaCount))
        u.lights = SIMD4(glassHitLocalLightsEnabled ? UInt32(pointLights.count) : 0,
                         glassHitLocalLightsEnabled ? UInt32(spotLights.count) : 0,
                         UInt32(raysPerLamp), UInt32(lampRays))
        u.points = SIMD4(UInt32(litCount), UInt32(lgi.sunSide), UInt32(sunRays), 0)
        let texturing = glassHitTexturingEnabled && rts.rtObjUVBuffer != nil && rts.rtObjUVCount > 0
        u.masks = SIMD4(interiorLayerMask, Self.rtTransportRayMask, texturing ? 1 : 0, UInt32(rts.rtObjUVCount))
        u.misc = SIMD4(diffuseRoughnessEnabled ? 1 : 0, Self.liveGIApertureFibonacci ? (Self.liveGIShareOpenings ? 2 : 1) : 0, Float(count), Float(Self.liveGISolveLeftOut))

        u.stage.y = UInt32(glows.count); u.stage.z = UInt32(raysPerGlow)

        guard let enc = timedComputeEncoder(cb, "liveGI") else { return }
        enc.label = "Illuminatorama.liveGI.solve"
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBuffer(instData, offset: 0, index: 1)
        enc.setBuffer(objN, offset: 0, index: 2)
        enc.setBuffer(probes, offset: 0, index: 4)
        enc.setBuffer(rts.rtObjUVBuffer ?? instData, offset: 0, index: 5)
        enc.setBuffer(albedoAtlas.uvScaleBuffer, offset: 0, index: 6)
        enc.setBuffer(pointLightBuffer, offset: 0, index: 7)
        enc.setBuffer(spotLightBuffer, offset: 0, index: 8)
        enc.setBuffer(openingsBuffer, offset: 0, index: 9)
        enc.setBuffer(shd.spotProfileBuffer, offset: 0, index: 10)
        enc.setBuffer(cloudShadowBinding, offset: 0, index: 11)
        enc.setBuffer(lgi.liveList ?? instData, offset: 0, index: 12)
        enc.setBuffer(results, offset: 0, index: 13)
        enc.setBuffer(lit, offset: 0, index: 15)
        enc.setBuffer(picks, offset: 0, index: 16)
        enc.setBuffer(hits, offset: 0, index: 17)
        enc.setBuffer(base, offset: 0, index: 18)
        enc.setTexture(ibls.irradianceCube, index: 0)
        enc.setTexture(albedoAtlas.texture, index: 1)
        enc.setTexture(equirectSky ?? ibls.dummySkyTexture, index: 2)
        rts.declareTraceResources(enc, curves: true)
        func dispatch(_ pipeline: MTLComputePipelineState, _ threads: Int) {
            guard threads > 0 else { return }
            enc.setComputePipelineState(pipeline)
            let w = pipeline.threadExecutionWidth
            enc.dispatchThreadgroups(MTLSize(width: (threads + w - 1) / w, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        }
        func setUniforms(pass: Int, stage: UInt32 = 0) {
            u.points.w = UInt32(pass); u.stage.x = stage
            enc.setBytes(&u, length: MemoryLayout<IlluminatoramaLiveGISolveUniforms>.stride, index: 3)
        }
        setUniforms(pass: 0)
        var rays = 0
        if solve {
            dispatch(pointsK, litCount)
            dispatch(pickK, live)
            // DH-1998 — the open air first, then the rooms: the yard a room sees is lit by the sky it really has over
            // it, which is what the points out there have just worked out.
            enc.setBuffer(probes, offset: 0, index: 14)
            let staged = Self.liveGIOutdoors
            if staged {
                setUniforms(pass: 0, stage: 1)
                dispatch(traceK, live * per)
                dispatch(gatherK, live)
                for pass in 1...2 {                                    // the yard's own bounce: out to the scratch copy, and back
                    setUniforms(pass: pass, stage: 1)
                    enc.setBuffer(pass == 1 ? probes : scratch, offset: 0, index: 4)
                    enc.setBuffer(pass == 1 ? scratch : probes, offset: 0, index: 14)
                    dispatch(gatherK, live)
                }
                enc.setBuffer(probes, offset: 0, index: 4)
                setUniforms(pass: 0, stage: 2)
            }
            dispatch(traceK, live * per)
            // Pass 0 writes the grid itself; each bounce then reads one copy and writes the other. An odd
            // count would leave the answer in the scratch copy, so the last pass is repeated into the grid
            // (one more bounce, never one fewer).
            let bounces = lgi.bouncePasses + (lgi.bouncePasses % 2)
            dispatch(gatherK, live)
            for pass in 0..<bounces {
                setUniforms(pass: pass + 1)
                enc.setBuffer(pass % 2 == 0 ? probes : scratch, offset: 0, index: 4)
                enc.setBuffer(pass % 2 == 0 ? scratch : probes, offset: 0, index: 14)
                dispatch(gatherK, live)
            }
            enc.setBuffer(probes, offset: 0, index: 4)
            if staged { dispatch(cellsK, count) }                      // DH-2009
            dispatch(nearPatchesK, 1)                                   // DH-2114
            if sunRays > 0 { dispatch(nearProbesK, count) }
            lgi.status.nearSun = sunRays > 0
            rays += live * per + litCount * 2
            lgi.solveOwed = false
            lgi.status.litPoints = litCount
            lgi.status.solves += 1
            lgi.status.updates += 1
        }
        if census {
            // After the solve, so the solve above read the masks its list was built from.
            setUniforms(pass: 0)
            dispatch(censusK, count)
            rays += count * 16
            lgi.censusOwed = false
            lgi.status.censuses += 1
            let flag = lgi.censusFlag, ticket = flag.launch()
            cb.addCompletedHandler { _ in flag.land(ticket) }
        }
        enc.endEncoding()
        lgi.status.raysLastFrame = rays
        lgi.status.following = false
    }
}

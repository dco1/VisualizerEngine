import Foundation
import Metal
import QuartzCore
import simd

// Daydream DH-1567 — LIVE GI: a world-space probe grid of interreflected light for the interactive
// frame (`Shaders/IlluminatoramaLiveGI.h` for what a probe holds and how a pixel reads it,
// `IlluminatoramaLiveGI.metal` for the update).
//
// The cost contract, because this runs on a frame that traces nothing else:
//   • the pixel side is eight probe reads on interior fragments, no rays;
//   • the update is a fixed slice of the grid per frame (`liveGIProbesPerFrame` × up to
//     16 + `liveGIExtraRays` rays, each with its hit's shadow rays), whatever the output size — one GPU thread per ray, over
//     the probes that stand in a room only, and once the grid has caught up with the last change a
//     smaller slice one frame in `liveGIRestInterval`;
//   • the TLAS it traces is synced only once the scene has HELD for `liveGISyncStableFrames` frames
//     — a drag pays no rebuild, no refit and no rays, and the probes keep the light they had until
//     it ends.
// Off (the default) nothing here allocates, encodes or binds anything but a 64-byte stand-in.

/// Mirror of `LiveGIProbe` (IlluminatoramaLiveGI.h).
public struct IlluminatoramaLiveGIProbe {
    /// rgb = E/π received by a surface facing +x, −x, +y, −y, +z, −z.
    public var faces: (SIMD4<Float16>, SIMD4<Float16>, SIMD4<Float16>, SIMD4<Float16>, SIMD4<Float16>, SIMD4<Float16>)
        = (.zero, .zero, .zero, .zero, .zero, .zero)
    public var roomMask: UInt32 = 0
    /// The update: sun heat per direction cell. The one-frame solve: the census's own room mask.
    var heat: UInt32 = 0
    var updateCount: Float = 0
    var sunUpdateCount: Float = 0
    /// Direction cells (of 16) the update is aiming extra rays at.
    public var hotCells: Int { (0..<16).filter { (heat >> (2 * UInt32($0))) & 3 != 0 }.count }
    public var updates: Int { Int(updateCount) }
    public var sunUpdates: Int { Int(sunUpdateCount) }
    /// It stands in the open air, in no room (the one-frame solve, Daydream DH-2000).
    public var isOutdoors: Bool { sunUpdateCount < 0 }
    /// E/π on a surface facing `n` — the shader's evaluation (`liveGIProbeToward`).
    public func light(facing n: SIMD3<Float>) -> SIMD3<Float> {
        func rgb(_ f: SIMD4<Float16>) -> SIMD3<Float> { SIMD3(Float(f.x), Float(f.y), Float(f.z)) }
        let x: SIMD3<Float> = rgb(n.x >= 0 ? faces.0 : faces.1) * (n.x * n.x)
        let y: SIMD3<Float> = rgb(n.y >= 0 ? faces.2 : faces.3) * (n.y * n.y)
        let z: SIMD3<Float> = rgb(n.z >= 0 ? faces.4 : faces.5) * (n.z * n.z)
        return x + y + z
    }
}

/// Mirror of `LiveGIGrid` (IlluminatoramaLiveGI.h).
struct IlluminatoramaLiveGIGrid {
    var originSpacing: SIMD4<Float> = SIMD4(0, 0, 0, 1)
    var dimsEnabled: SIMD4<UInt32> = SIMD4(1, 1, 1, 0)
    var params: SIMD4<Float> = .zero
}

/// Mirror of `LiveGIUpdateUniforms` (IlluminatoramaLiveGI.metal).
struct IlluminatoramaLiveGIUpdateUniforms {
    var grid = IlluminatoramaLiveGIGrid()
    var sunDir: SIMD4<Float> = .zero
    var sunColor: SIMD4<Float> = .zero
    var counts: SIMD4<UInt32> = .zero
    var update: SIMD4<UInt32> = .zero
    var trace: SIMD4<Float> = .zero
    var masks: SIMD4<UInt32> = .zero
    var misc: SIMD4<UInt32> = .zero
    var lamps: SIMD4<UInt32> = .zero
}

/// What the grid is doing, for a host's instruments and gates.
public struct IlluminatoramaLiveGIStatus: Equatable, Sendable {
    public var probeCount = 0
    public var dims = SIMD3<Int>(0, 0, 0)
    public var spacing: Float = 0
    /// The last solve left sun patches for the surfaces close by to ask (DH-2114).
    public internal(set) var nearSun = false
    /// Whole passes over the grid since the last reset.
    public var sweeps = 0
    /// Update dispatches encoded since the last reset.
    public var updates = 0
    /// TLAS syncs (rebuild or refit) made on this feature's behalf since the last reset.
    public var tlasSyncs = 0
    /// What the last change was: the number in the lighting fingerprint that moved (Daydream DH-2098).
    public var lastChange = ""
    /// Frames an update was held back because the scene had not settled.
    public var deferredFrames = 0
    /// Probes on the update list (in a room, never traced, or this sweep's share of the rest).
    public var liveProbes = 0
    /// Times the lighting or the scene was seen to change (each shortens the probes' memory for a while).
    public var changes = 0
    /// Rays traced by the last update.
    public var raysLastFrame = 0
    /// The grid is still catching up with the last change (full budget, short memory behind it).
    public var following = false
    /// Whole-grid solves since the last reset (the one-frame mode).
    public var solves = 0
    /// Room censuses since the last reset (the one-frame mode).
    public var censuses = 0
    /// Lit points the last whole-grid solve gathered from (lamps' and the sun's first hits). 0 = nothing lit.
    public var litPoints = 0
}

@MainActor
final class LiveGIState {
    var enabled = false
    var bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?
    var spacing: Float = 0.5
    var maxProbes = 48_000
    var probesPerFrame = 448
    var restProbesPerFrame = 384
    var restInterval = 4
    var extraRays = 16
    var memory = 256
    var followMemory = 6
    var sunFollowMemory = 8
    var sceneFollowMemory = 24
    var followSweeps = 3
    var catchUpSweeps = 16
    var strength: Float = 1
    var minUpdates = 2
    var radianceClamp: Float = 0
    var areaShadowRays = 1
    var maxRayDistance: Float = 40
    var syncStableFrames = 12
    var maxSyncInterval = Int.max

    /// A lamp's first bounce (see the shader): visibility rays per probe to the points the lamps lit,
    /// and the most such points an update traces (rays per lamp = this over the lamp count, 1…16).
    var lampConnections = 8
    var maxLampPoints = 256
    /// Two sets of lit points: the one this update's lamp rays write, and the last update's, which
    /// this update's probes connect to (`lampFlip` says which is which).
    var lampPoints: [MTLBuffer] = []
    var lampFlip = 0
    var lampPointsReady = 0
    var lampPointLayout: (lamps: Int, raysPerLamp: Int) = (0, 0)
    var pickPipeline: MTLComputePipelineState?
    var picks: MTLBuffer?

    var probes: MTLBuffer?
    var standIn: MTLBuffer?
    var grid = IlluminatoramaLiveGIGrid()
    var gridKey: [Float] = []
    var cursor = 0
    var frameSeed: UInt32 = 0
    var framesSinceSync = 0
    var tracePipeline: MTLComputePipelineState?
    var resolvePipeline: MTLComputePipelineState?
    /// The probes worth a ray this sweep, rebuilt from the probes' own room masks at each wrap.
    /// The sun's share of each probe (the update's own; a probe that restarts ignores what is here).
    var sunParts: MTLBuffer?
    var liveList: MTLBuffer?
    var liveCount = 0
    /// The sweep under way (or the next to start) visits EVERY probe and decides its room again.
    var census = true
    var rayResults: MTLBuffer?
    /// What the lights were when the probes last had reason to forget (`liveGILightingFingerprint`).
    var lightingSeen: [Float] = []
    /// Sweeps since the sun, the other lights, and the scene itself last changed.
    var sweepsSinceSun = 0
    var sweepsSinceLights = 0
    var sweepsSinceScene = 0
    var sweepsSinceChange: Int { min(sweepsSinceSun, sweepsSinceLights, sweepsSinceScene) }
    /// A sync the grid is waiting on (the scene has not held still yet), and how many frames in a row
    /// the grid has had work outstanding — see `liveGIPending`.
    var syncOwed = false

    // ── The one-frame solve (DH-1842; `IlluminatoramaRenderer+LiveGISolve.swift`) ──
    /// The whole grid is solved, complete, in the frame something changed; nothing is remembered.
    var instant = false
    var sphereRays = 64
    var apertureSide = 4
    var sunSide = 4
    var bouncePasses = 4
    var instantStableFrames = 2
    /// Geometry has moved since the last solve was asked for (the one-frame mode).
    var sceneMoved = false
    /// Something a ray can meet has moved since the TLAS was last made to follow the scene.
    var tracedMovedSinceSync = true
    var maxLitPoints = 1024
    var solveOwed = true
    var censusOwed = true
    let censusFlag = LiveGICensusFlag()
    var scratchProbes: MTLBuffer?
    var baseParts: MTLBuffer?
    var hits: MTLBuffer?
    var aperturePicks: MTLBuffer?
    var litPoints: MTLBuffer?
    var solvePipelines: [String: MTLComputePipelineState] = [:]
    /// Every opening the house has onto the outdoors (`liveGIOpenings`), and its copy for the kernels.
    var openings: [IlluminatoramaAreaLight] = []
    /// The glowing rectangles whose light the grid bounces (`liveGIEmitters`).
    var emitters: [IlluminatoramaAreaLight] = []
    var skyGeneration = 0
    var skyGenerationSeen = 0
    var openingsBuffer: MTLBuffer?
    var pendingFrames = 0
    var pendingPatience = 900
    var status = IlluminatoramaLiveGIStatus()
}

extension IlluminatoramaRenderer {

    // MARK: knobs

    /// Light the interior from the probe grid. Needs `liveGIBounds` and a ray-tracing device. Default
    /// false: nothing is allocated, traced or read.
    public var liveGIEnabled: Bool {
        get { lgi.enabled }
        set { lgi.enabled = newValue }
    }
    /// The world box the grid covers (the rooms, with a margin). nil ⇒ no grid.
    public var liveGIBounds: (min: SIMD3<Float>, max: SIMD3<Float>)? {
        get { lgi.bounds }
        set { lgi.bounds = newValue }
    }
    /// Metres between probes; widened if the box would need more than `liveGIMaxProbes`.
    public var liveGISpacing: Float { get { lgi.spacing } set { lgi.spacing = max(0.1, newValue) } }
    public var liveGIMaxProbes: Int { get { lgi.maxProbes } set { lgi.maxProbes = max(8, newValue) } }
    /// Probes re-traced per frame while the grid follows a change (the whole update budget with
    /// the rays per probe), and once it has caught up.
    public var liveGIProbesPerFrame: Int { get { lgi.probesPerFrame } set { lgi.probesPerFrame = max(1, newValue) } }
    public var liveGIRestProbesPerFrame: Int { get { lgi.restProbesPerFrame } set { lgi.restProbesPerFrame = max(1, newValue) } }
    /// Once caught up the grid is updated one frame in this many (a traced pass costs ~0.4 ms to start, whatever it traces).
    public var liveGIRestInterval: Int { get { lgi.restInterval } set { lgi.restInterval = max(1, newValue) } }
    /// Rays per probe update beyond the sixteen every update fires (one per direction cell): these go
    /// to the cells that have been returning sunlit hits, where the noise is. 0…48.
    public var liveGIExtraRays: Int { get { lgi.extraRays } set { lgi.extraRays = max(0, min(48, newValue)) } }
    /// Updates a probe averages over while nothing changes…
    public var liveGIMemory: Int { get { lgi.memory } set { lgi.memory = max(1, min(4096, newValue)) } }
    /// …and for `liveGIFollowSweeps` sweeps after a change: everything but the sun's share after any
    /// change; the sun's share after the SUN changes; the sun's share after the SCENE changes (a wall,
    /// a sofa — the patch is where it was far more often than not, so it forgets less).
    public var liveGIFollowMemory: Int { get { lgi.followMemory } set { lgi.followMemory = max(1, min(4096, newValue)) } }
    public var liveGISunFollowMemory: Int { get { lgi.sunFollowMemory } set { lgi.sunFollowMemory = max(1, min(4096, newValue)) } }
    public var liveGISceneFollowMemory: Int { get { lgi.sceneFollowMemory } set { lgi.sceneFollowMemory = max(1, min(4096, newValue)) } }
    public var liveGIFollowSweeps: Int { get { lgi.followSweeps } set { lgi.followSweeps = max(0, newValue) } }
    /// Sweeps after a change that keep the full budget.
    public var liveGICatchUpSweeps: Int { get { lgi.catchUpSweeps } set { lgi.catchUpSweeps = max(0, newValue) } }
    /// 0…1 — how much of the grid's light a pixel takes.
    public var liveGIStrength: Float { get { lgi.strength } set { lgi.strength = max(0, newValue) } }
    /// Updates a probe needs before a pixel reads it.
    public var liveGIMinUpdates: Int { get { lgi.minUpdates } set { lgi.minUpdates = max(1, newValue) } }
    /// Luminance cap on one ray's radiance (0 = none): a ray into a sun patch is the grid's noise.
    public var liveGIRadianceClamp: Float { get { lgi.radianceClamp } set { lgi.radianceClamp = max(0, newValue) } }
    /// Visibility rays per probe to the points the lamps lit (0 ⇒ lamps reach the grid not at all).
    public var liveGILampConnections: Int { get { lgi.lampConnections } set { lgi.lampConnections = max(0, min(32, newValue)) } }
    /// Shadow rays per window aperture at a probe ray's hit (0 ⇒ unoccluded).
    public var liveGIAreaShadowRays: Int { get { lgi.areaShadowRays } set { lgi.areaShadowRays = max(0, min(4, newValue)) } }
    /// Frames the scene must hold before the TLAS is synced for the grid, and the longest it waits
    /// (never, by default: measured on 4000 Sunset, a sync forced in the middle of a furniture drag was a
    /// 45 ms frame, where the one made after the drop is a 1 ms refit).
    public var liveGISyncStableFrames: Int { get { lgi.syncStableFrames } set { lgi.syncStableFrames = max(1, newValue) } }
    public var liveGIMaxSyncInterval: Int { get { lgi.maxSyncInterval } set { lgi.maxSyncInterval = max(1, newValue) } }
    public var liveGIStatus: IlluminatoramaLiveGIStatus { lgi.status }

    /// Forget every probe (a new scene). The grid refills over the next sweeps.
    public func resetLiveGI() {
        if let b = lgi.probes { memset(b.contents(), 0, b.length) }
        lgi.cursor = 0
        lgi.liveCount = 0
        lgi.census = true
        lgi.lampPointsReady = 0
        lgi.sweepsSinceSun = 0; lgi.sweepsSinceLights = 0; lgi.sweepsSinceScene = 0
        lgi.status.sweeps = 0; lgi.status.updates = 0; lgi.status.tlasSyncs = 0; lgi.status.deferredFrames = 0
        lgi.status.liveProbes = 0; lgi.status.changes = 0; lgi.status.raysLastFrame = 0
        lgi.status.solves = 0; lgi.status.censuses = 0
        lgi.solveOwed = true; lgi.censusOwed = true
        lgi.censusFlag.reset()
        if let b = lgi.scratchProbes { memset(b.contents(), 0, b.length) }
    }

    /// What changed, for `liveGINoteChange`: it decides which of a probe's two memories is cut short.
    public enum LiveGIChange: Sendable { case scene, lights, sun, rebuilt }

    /// The lighting or the scene changed: the probes forget quickly for the next sweeps. The renderer
    /// calls this itself for its lights, its sun and a TLAS sync; a host calls it for anything else
    /// that changes what a room's surfaces send back (a material, a wall colour).
    public func liveGINoteChange(_ kind: LiveGIChange = .scene) {
        lgi.solveOwed = true
        if kind == .rebuilt { lgi.censusOwed = true }
        if kind == .scene || kind == .rebuilt { lgi.status.lastChange = "\(kind): \(gbs.instanceMotion)" }
        switch kind {
        case .scene, .rebuilt:
            lgi.sweepsSinceScene = 0
            // Walls may have moved: every probe's room is asked again, from the top of the list.
            if !lgi.instant { lgi.census = true; lgi.liveCount = 0; lgi.cursor = 0 }
        case .lights: lgi.sweepsSinceLights = 0
        case .sun: lgi.sweepsSinceSun = 0
        }
        lgi.status.changes += 1
    }

    /// The probes as the GPU last left them (a gate's read-back; waits for nothing — call after an awaited frame).
    public func liveGIProbeSnapshot() -> [IlluminatoramaLiveGIProbe] {
        let n = lgi.status.probeCount
        guard let b = lgi.probes, n > 0 else { return [] }
        var whole = Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: IlluminatoramaLiveGIProbe.self, capacity: n), count: n))
        guard lgi.instant else { return whole }
        // With the light of the sun patches close by, which a solve leaves beside the probes (DH-2114).
        let stride = MemoryLayout<IlluminatoramaLiveGIProbe>.stride, near = b.contents() + n * stride
        whole.withUnsafeMutableBytes { bytes in
            for i in 0..<n {
                for k in 0..<24 where k % 4 != 3 {
                    let at = i * stride + k * 2, more = near.load(fromByteOffset: at, as: Float16.self)
                    if more != 0 { bytes.storeBytes(of: bytes.load(fromByteOffset: at, as: Float16.self) + more, toByteOffset: at, as: Float16.self) }
                }
            }
        }
        return whole
    }
    /// World position of probe `index`.
    public func liveGIProbePosition(_ index: Int) -> SIMD3<Float> {
        let d = lgi.status.dims
        guard d.x > 0, d.y > 0 else { return .zero }
        let c = SIMD3<Float>(Float(index % d.x), Float((index / d.x) % d.y), Float(index / (d.x * d.y)))
        return SIMD3(lgi.grid.originSpacing.x, lgi.grid.originSpacing.y, lgi.grid.originSpacing.z) + c * lgi.grid.originSpacing.w
    }

    // MARK: frame

    /// The feature is asked for and can run on this device.
    var liveGIWanted: Bool { lgi.enabled && lgi.bounds != nil && rtTLASSupported }

    /// The grid has work outstanding that only more FRAMES will finish: a sync it is waiting for the
    /// scene to hold still for, or the sweeps that follow a change. A host that stops drawing when
    /// idle keeps drawing while this is true — otherwise the bounce arrives when the user next moves
    /// (measured on Daydream's 4000 Sunset: the scene settles for 230 frames after a load, and its
    /// canvas rests after 150). Gives up after `pendingPatience` frames in a row, so a scene that
    /// never holds still cannot keep a host awake for ever.
    public var liveGIPending: Bool {
        if lgi.instant {
            return liveGIWanted && (lgi.solveOwed || lgi.censusOwed || lgi.censusFlag.inFlight)
                && lgi.pendingFrames < lgi.pendingPatience
        }
        return liveGIWanted && lgi.pendingFrames > 0 && lgi.pendingFrames < lgi.pendingPatience
    }

    /// Pixels read the grid this frame (it exists; it may be mid-fill or holding through an edit).
    var liveGIReadable: Bool { liveGIWanted && lgi.probes != nil && lgi.grid.dimsEnabled.w != 0 }
    /// The grid exists (allocated for this frame), whether or not the frame may read it yet.
    var liveGIAllocated: Bool { liveGIWanted && lgi.probes != nil }

    /// (Re)allocate the grid for the host's box. Called once per frame before the uniforms are packed.
    func prepareLiveGIFrame() {
        guard liveGIWanted, let hostBox = lgi.bounds else {
            lgi.grid.dimsEnabled.w = 0
            lgi.pendingFrames = 0
            return
        }
        let work = lgi.instant ? (lgi.solveOwed || lgi.censusOwed || lgi.censusFlag.inFlight)
            : (lgi.syncOwed || lgi.sweepsSinceChange < lgi.catchUpSweeps)
        lgi.pendingFrames = work ? min(lgi.pendingFrames + 1, lgi.pendingPatience) : 0
        // The one-frame mode stands its lattice on the WORLD's (the box grown to whole steps), so a
        // box that moves — an outer wall dragged — keeps every probe it still covers where it was,
        // and re-makes the grid only when it crosses a step.
        var box = hostBox
        if lgi.instant {
            // In plan only (storeys do not slide), and a step's fraction off the round numbers: walls
            // are drawn on those, and a probe standing in a wall's own plane belongs to both its rooms.
            let s = lgi.spacing, off = SIMD3<Float>(0.3 * s, 0, 0.3 * s)
            let lo = ((box.min - off) / s).rounded(.down) * s + off, hi = ((box.max - off) / s).rounded(.up) * s + off
            box.min = SIMD3(lo.x, box.min.y, lo.z)
            box.max = SIMD3(hi.x, box.max.y, hi.z)
            // DH-2000 — out over the yard, on the same lattice (whole PAIRS of steps: outdoors every other point is
            // solved, and which ones may not change with a wall). The rooms come first: never at the price of their spacing.
            var reach: Float = Self.liveGIOutdoors ? Self.liveGIOutdoorReach : 0
            while reach > 0 {
                let a = ((lo - off - reach) / (2 * s)).rounded(.down) * 2 * s + off, b = ((hi - off + reach) / (2 * s)).rounded(.up) * 2 * s + off
                let top = box.max.y + min(reach, 1.5), n = (SIMD3(b.x, top, b.z) - SIMD3(a.x, box.min.y, a.z)) / s
                if (n.x.rounded(.up) + 1) * (n.y.rounded(.up) + 1) * (n.z.rounded(.up) + 1) <= Float(lgi.maxProbes) {
                    box.min = SIMD3(a.x, box.min.y, a.z); box.max = SIMD3(b.x, top, b.z)
                    break
                }
                reach -= 1
            }
        }
        let key: [Float] = [box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z,
                            lgi.spacing, Float(lgi.maxProbes), Self.liveGIOutdoors ? 1 : 0]
        if key != lgi.gridKey || lgi.probes == nil {
            let carried = liveGICarriedAnswer()
            let extent = simd_max(box.max - box.min, SIMD3<Float>(repeating: 0.01))
            var spacing = lgi.spacing
            func dims(_ s: Float) -> SIMD3<Int> {
                SIMD3(Int((extent.x / s).rounded(.up)) + 1, Int((extent.y / s).rounded(.up)) + 1, Int((extent.z / s).rounded(.up)) + 1)
            }
            var d = dims(spacing)
            while d.x * d.y * d.z > lgi.maxProbes {
                spacing *= 1.1
                d = dims(spacing)
            }
            let count = d.x * d.y * d.z
            // The probes, the part of each that came off a sun patch close by, and those patches (DH-2114).
            let length = 2 * count * MemoryLayout<IlluminatoramaLiveGIProbe>.stride + Self.liveGINearBytes
            if (lgi.probes?.length ?? 0) != length {
                lgi.probes = device.makeBuffer(length: length, options: .storageModeShared)
                lgi.probes?.label = "Illuminatorama.liveGI.probes"
                lgi.sunParts = device.makeBuffer(length: length, options: .storageModePrivate)
                lgi.sunParts?.label = "Illuminatorama.liveGI.sunParts"
            }
            lgi.gridKey = key
            lgi.grid.originSpacing = SIMD4(box.min, spacing)
            lgi.grid.dimsEnabled = SIMD4(UInt32(d.x), UInt32(d.y), UInt32(d.z), 0)
            lgi.status = IlluminatoramaLiveGIStatus(probeCount: count, dims: d, spacing: spacing)
            resetLiveGI()
            if let carried { liveGIRestore(carried) }
        }
        // The one-frame mode is read only once it has an answer: until then the frame is lit as if the grid were off.
        lgi.grid.dimsEnabled.w = lgi.probes == nil || (lgi.instant && lgi.status.solves == 0) ? 0 : (lgi.instant ? 2 : 1)   // 2: it leaves out the sun patches near a surface (DH-2114)
        lgi.grid.params = SIMD4(lgi.strength, Float(lgi.minUpdates) - 0.5, lgi.instant ? (Self.liveGIOutdoors ? (Self.liveGIOutdoorReflections ? 3 : 2) : 1) : 0, 0)
    }

    /// The lighting kernel's two live-GI bindings (buffers 14, 15) — the grid, or a dead stand-in.
    func bindLiveGI(_ enc: MTLComputeCommandEncoder) {
        if lgi.standIn == nil {
            lgi.standIn = device.makeBuffer(length: MemoryLayout<IlluminatoramaLiveGIProbe>.stride, options: .storageModeShared)
            lgi.standIn?.label = "Illuminatorama.liveGI.standIn"
            if let s = lgi.standIn { memset(s.contents(), 0, s.length) }
        }
        var g = liveGIReadable ? lgi.grid : IlluminatoramaLiveGIGrid()
        g.params.w = Self.liveGICoatReflectsRoom ? 1 : 0
        enc.setBytes(&g, length: MemoryLayout<IlluminatoramaLiveGIGrid>.stride, index: 14)
        enc.setBuffer(liveGIReadable ? lgi.probes : lgi.standIn, offset: 0, index: 15)
    }

    /// The grid is the TLAS's only client this frame and the scene is still moving: leave the TLAS as
    /// it is (no rebuild, no refit) and trace nothing. True at most `liveGIMaxSyncInterval` frames running.
    func liveGIDefersTLASSync() -> Bool {
        lgi.status.raysLastFrame = 0
        lgi.syncOwed = false
        if lgi.instant { return liveGISolveLeavesTheTLASAlone() }
        if lgi.framesSinceSync < Int.max { lgi.framesSinceSync += 1 }
        // The FIRST build is not deferred: it is the scene's one expensive sync (every mesh's BLAS —
        // 15–30 ms on a one-room house, 45 ms on Daydream's 4000 Sunset), and waiting for the scene to
        // hold still put it a dozen frames after the load, in the user's first moments with the
        // picture. On the first frame it is part of a load that is already slow.
        if rts.rtTLAS == nil { return false }
        if gbs.instanceStableFrames >= lgi.syncStableFrames || lgi.framesSinceSync >= lgi.maxSyncInterval {
            return false
        }
        lgi.status.deferredFrames += 1
        lgi.syncOwed = true
        return true
    }

    /// The lights the grid is lit by, flattened: positions and aims in metres, colours as they are.
    ///
    /// **In an order of their own, not the arrays'.** A host may re-order its lights without changing
    /// one of them — Daydream Home deals its shadow slices to the cones nearest the camera and lists the
    /// holders first, so an orbit through a room with more cones than slices permutes `spotLights`
    /// every few frames. Compared position by position that read as "the lights changed" on every
    /// re-deal: the probes' memory cut short and the grid following, for a camera move that changed no
    /// light (measured there: 8 such changes in 50 orbit frames over 14 cones). Each class is sorted
    /// by where its lights are, to the millimetre, so only a light that moved, turned or changed
    /// colour is a change.
    func liveGILightingFingerprint() -> [Float] {
        func ordered(_ rows: [[Float]]) -> [Float] {
            rows.sorted { a, b in
                for k in 0..<min(a.count, b.count) {
                    let x = (a[k] * 1000).rounded(), y = (b[k] * 1000).rounded()
                    if x != y { return x < y }
                }
                return false
            }.flatMap { $0 }
        }
        var f: [Float] = []
        f.reserveCapacity(9 + pointLights.count * 7 + spotLights.count * 11 + areaLights.count * 15)
        let sun = simd_normalize(rtSunDirection)
        f += [sun.x, sun.y, sun.z, rtSunColor.x, rtSunColor.y, rtSunColor.z,
              Float(pointLights.count), Float(spotLights.count), Float(areaLights.count)]
        if lgi.instant {                                              // the sky the openings show, and the openings
            f += [iblIntensity, ambientColor.x, ambientColor.y, ambientColor.z, Float(lgi.openings.count),
                  scotopicDesaturation]
            for o in lgi.openings { f += [o.center.x, o.center.y, o.center.z, o.ex.x, o.ex.z, o.ey.y, o.apertureOpacity] }
            f += [Float(lgi.emitters.count)]
            for e in lgi.emitters { f += [e.center.x, e.center.y, e.center.z, e.ex.x, e.ex.z, e.ey.y, e.color.x, e.color.y, e.color.z] }
        }
        f += ordered(pointLights.map { l in [l.position.x, l.position.y, l.position.z, l.radius, l.color.x, l.color.y, l.color.z] })
        f += ordered(spotLights.map { l in
            [l.position.x, l.position.y, l.position.z, l.direction.x, l.direction.y, l.direction.z, l.outerCone, l.radius,
             l.color.x, l.color.y, l.color.z]
        })
        // (The one-frame solve reads its windows from `liveGIOpenings`, above, never the frame's area lights: those are the
        // view's own, and their count and colour follow the camera. Daydream DH-2098.)
        if lgi.instant, Self.liveGIIgnoresUntracedMotion { f[8] = 0; return f }
        f += ordered(areaLights.map { l in
            [l.center.x, l.center.y, l.center.z, l.ex.x, l.ex.y, l.ex.z, l.ey.x, l.ey.y, l.ey.z,
             l.color.x, l.color.y, l.color.z, l.belowColor.x, l.belowColor.y, l.belowColor.z]
        })
        return f
    }

    /// Has the lighting moved since the probes last forgot? 2 % (or 2 cm) is a change; a flicker under
    /// that is not, and keeps accumulating against the same reference until it is. The first six
    /// numbers are the sun's.
    func liveGINoteLightingChanges() {
        let now = liveGILightingFingerprint()
        let was = lgi.lightingSeen
        var sun = false, lights = now.count != was.count
        if lights { lgi.status.lastChange = "lights: point \(pointLights.count) spot \(spotLights.count) area \(areaLights.count)" }
        // The sky's generation is a COUNTER, compared exactly and on its own (DH-1977). Among the floats
        // under the 2 % rule it was a change whenever it had grown by 2 % of itself: a solve every few
        // bakes early in a session, and none at all for a real change of sky late in one.
        if lgi.instant, lgi.skyGeneration != lgi.skyGenerationSeen { lgi.skyGenerationSeen = lgi.skyGeneration; lights = true; lgi.status.lastChange = "sky" }
        if !lights {
            for i in now.indices where abs(now[i] - was[i]) > 0.02 * max(1, abs(was[i])) {
                lgi.status.lastChange = "number \(i) of \(now.count): \(was[i]) to \(now[i])"
                if i < 6 { sun = true } else { lights = true; break }
            }
        }
        guard sun || lights else { return }
        lgi.lightingSeen = now
        if sun { liveGINoteChange(.sun) }
        if lights { liveGINoteChange(.lights) }
    }

    /// The update list for the coming sweep: every probe on a census (the sweep after the scene
    /// changes, which decides each probe's room), otherwise the probes that census found in a room —
    /// read off their own room masks.
    private func rebuildLiveGIList() {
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
        for i in 0..<count where lgi.census || src[i].updateCount < 0.5 || src[i].roomMask != 0 {
            dst[n] = UInt32(i)
            n += 1
        }
        lgi.liveCount = n
        lgi.status.liveProbes = n
    }

    /// INSTRUMENT — what the last update's lamp rays found, per lamp (point lights first, then spots):
    /// how many of its rays lit a room surface, and how far away on average. A lamp that reads 0 of n
    /// sends the grid nothing — its rays end in its own housing, or leave the house. Read after the
    /// frame has completed (a blocking render); the buffer is the GPU's own.
    public func liveGILampCensus() -> [(lamp: Int, rays: Int, lit: Int, meanDistance: Float)] {
        guard lgi.lampPoints.count == 2, lgi.lampPointLayout.lamps > 0 else { return [] }
        let buf = lgi.lampPoints[lgi.lampFlip]                        // the set the last update wrote
        let (lamps, per) = lgi.lampPointLayout
        let words = buf.contents().bindMemory(to: Float.self, capacity: lamps * per * 12)
        let bits = buf.contents().bindMemory(to: UInt32.self, capacity: lamps * per * 12)
        return (0..<lamps).map { l in
            let origin = l < pointLights.count ? pointLights[l].position
                : spotLights[min(l - pointLights.count, spotLights.count - 1)].position
            var lit = 0, sum: Float = 0
            for k in 0..<per {
                let o = (l * per + k) * 12
                guard bits[o + 3] != 0 else { continue }
                lit += 1
                sum += simd_distance(SIMD3(words[o], words[o + 1], words[o + 2]), origin)
            }
            return (l, per, lit, lit > 0 ? sum / Float(lit) : 0)
        }
    }

    /// Re-trace this frame's slice of the grid. After `updateRTAccel`; no-op without a live TLAS.
    func encodeLiveGIUpdate(_ cb: MTLCommandBuffer) {
        if lgi.instant { encodeLiveGISolve(cb); return }
        guard liveGIReadable, rts.rtTLASActive, let tlas = rts.rtTLAS, let probes = lgi.probes, let sunParts = lgi.sunParts,
              let instData = rts.rtInstanceDataBuffer, let objN = rts.rtObjNormalBuffer else { return }
        if lgi.tracePipeline == nil || lgi.resolvePipeline == nil || lgi.pickPipeline == nil {
            // Three kernels, compiled once: off the frame when a runloop can land them, blocking where none can.
            func make(_ name: String) -> MTLComputePipelineState? {
                blockingLightingCompile
                    ? engine.pipelineCache.pipelineState(name: name, device: device)
                    : engine.pipelineCache.pipelineStateAsync(name: name, device: device,
                                                              constants: MTLFunctionConstantValues(), variantKey: "base")
            }
            if lgi.tracePipeline == nil { lgi.tracePipeline = make("illumi_live_gi_trace") }
            if lgi.resolvePipeline == nil { lgi.resolvePipeline = make("illumi_live_gi_resolve") }
            if lgi.pickPipeline == nil { lgi.pickPipeline = make("illumi_live_gi_pick") }
        }
        guard let trace = lgi.tracePipeline, let resolve = lgi.resolvePipeline, let pickKernel = lgi.pickPipeline else { return }
        if lgi.liveCount == 0 { rebuildLiveGIList() }
        guard lgi.liveCount > 0, let list = lgi.liveList else { return }
        liveGINoteLightingChanges()

        let following = lgi.sweepsSinceChange < lgi.catchUpSweeps
        lgi.status.following = following
        lgi.frameSeed &+= 1
        if !following && Int(lgi.frameSeed) % lgi.restInterval != 0 { lgi.status.raysLastFrame = 0; return }
        let rays = 16 + lgi.extraRays
        let slice = min(lgi.liveCount, following ? lgi.probesPerFrame : lgi.restProbesPerFrame)
        // The lamps: a few rays each (fewer as they multiply), and every probe's connections to what they lit.
        let lampCount = glassHitLocalLightsEnabled ? min(pointLights.count + spotLights.count, lgi.maxLampPoints) : 0
        let raysPerLamp = lampCount > 0 ? max(1, min(16, lgi.maxLampPoints / lampCount)) : 0
        let lampPointCount = lampCount * raysPerLamp
        // Connections are to the points the LAST update lit (this update's are traced beside the probes).
        let connectTo = lgi.lampPointsReady
        let connections = connectTo > 0 ? lgi.lampConnections : 0
        while lgi.lampPoints.count < 2 {
            guard let b = device.makeBuffer(length: lgi.maxLampPoints * 48, options: .storageModeShared) else { return }
            b.label = "Illuminatorama.liveGI.lampPoints"
            lgi.lampPoints.append(b)
        }
        let lampsLast = lgi.lampPoints[lgi.lampFlip], lampsNow = lgi.lampPoints[1 - lgi.lampFlip]
        let pickBytes = max(8, slice * connections * 8)
        if (lgi.picks?.length ?? 0) < pickBytes {
            lgi.picks = device.makeBuffer(length: pickBytes, options: .storageModePrivate)
            lgi.picks?.label = "Illuminatorama.liveGI.picks"
        }
        guard let picks = lgi.picks else { return }
        let per = rays + connections
        let resultBytes = slice * per * 32
        if (lgi.rayResults?.length ?? 0) < resultBytes {
            lgi.rayResults = device.makeBuffer(length: resultBytes, options: .storageModePrivate)
            lgi.rayResults?.label = "Illuminatorama.liveGI.rays"
        }
        guard let results = lgi.rayResults else { return }
        var u = IlluminatoramaLiveGIUpdateUniforms()
        u.grid = lgi.grid
        u.sunDir = SIMD4(simd_normalize(rtSunDirection), 0)
        u.sunColor = SIMD4(rtSunColor, 0)
        let areaCount = secondaryAreaLightCount
        u.counts = SIMD4(glassHitLocalLightsEnabled ? UInt32(pointLights.count) : 0,
                         glassHitLocalLightsEnabled ? UInt32(spotLights.count) : 0,
                         UInt32(areaCount), UInt32(lgi.areaShadowRays))
        u.update = SIMD4(UInt32(lgi.cursor), UInt32(slice), UInt32(rays), lgi.frameSeed)
        u.trace = SIMD4(lgi.maxRayDistance, 0, lgi.radianceClamp, diffuseRoughnessEnabled ? 1 : 0)
        let texturing = glassHitTexturingEnabled && rts.rtObjUVBuffer != nil && rts.rtObjUVCount > 0
        u.masks = SIMD4(interiorLayerMask, Self.rtTransportRayMask, texturing ? 1 : 0, UInt32(rts.rtObjUVCount))
        let restMemory = lgi.sweepsSinceChange < lgi.followSweeps ? lgi.followMemory : lgi.memory
        let sunMemory = lgi.sweepsSinceSun < lgi.followSweeps ? lgi.sunFollowMemory
            : lgi.sweepsSinceScene < lgi.followSweeps ? lgi.sceneFollowMemory : lgi.memory
        u.misc = SIMD4(UInt32(lgi.liveCount), lgi.census ? 1 : 0, UInt32(restMemory), UInt32(min(sunMemory, lgi.memory)))
        u.lamps = SIMD4(UInt32(connections), UInt32(connectTo), UInt32(raysPerLamp), UInt32(lampPointCount))
        lgi.lampPointLayout = (lampCount, raysPerLamp)

        guard let enc = timedComputeEncoder(cb, "liveGI") else { return }
        enc.label = "Illuminatorama.liveGI.update"
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBuffer(instData, offset: 0, index: 1)
        enc.setBuffer(objN, offset: 0, index: 2)
        enc.setBytes(&u, length: MemoryLayout<IlluminatoramaLiveGIUpdateUniforms>.stride, index: 3)
        enc.setBuffer(probes, offset: 0, index: 4)
        enc.setBuffer(rts.rtObjUVBuffer ?? instData, offset: 0, index: 5)
        enc.setBuffer(albedoAtlas.uvScaleBuffer, offset: 0, index: 6)
        enc.setBuffer(pointLightBuffer, offset: 0, index: 7)
        enc.setBuffer(spotLightBuffer, offset: 0, index: 8)
        enc.setBuffer(areaCount > 0 ? areaLightBuffer : instData, offset: 0, index: 9)
        enc.setBuffer(shd.spotProfileBuffer, offset: 0, index: 10)
        enc.setBuffer(cloudShadowBinding, offset: 0, index: 11)
        enc.setBuffer(list, offset: 0, index: 12)
        enc.setBuffer(results, offset: 0, index: 13)
        enc.setBuffer(lampsLast, offset: 0, index: 15)
        enc.setBuffer(picks, offset: 0, index: 16)
        enc.setBuffer(lampsNow, offset: 0, index: 17)
        enc.setTexture(ibls.irradianceCube, index: 0)
        enc.setTexture(albedoAtlas.texture, index: 1)
        rts.declareTraceResources(enc, curves: true)
        func dispatch(_ pipeline: MTLComputePipelineState, _ threads: Int) {
            let w = pipeline.threadExecutionWidth
            enc.dispatchThreadgroups(MTLSize(width: (threads + w - 1) / w, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        }
        if connections > 0 {
            enc.setComputePipelineState(pickKernel)
            dispatch(pickKernel, slice)
        }
        enc.setComputePipelineState(trace)
        dispatch(trace, slice * per + lampPointCount)
        lgi.lampFlip = 1 - lgi.lampFlip
        lgi.lampPointsReady = lampPointCount
        enc.setComputePipelineState(resolve)
        enc.setBuffer(sunParts, offset: 0, index: 14)
        dispatch(resolve, slice)
        enc.endEncoding()

        lgi.cursor += slice
        if lgi.cursor >= lgi.liveCount {
            lgi.cursor = 0
            lgi.status.sweeps += 1
            lgi.sweepsSinceSun += 1; lgi.sweepsSinceLights += 1; lgi.sweepsSinceScene += 1
            lgi.census = false
            rebuildLiveGIList()
        }
        lgi.status.updates += 1
        lgi.status.raysLastFrame = slice * per + lampPointCount
    }
}

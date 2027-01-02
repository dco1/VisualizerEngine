import Foundation
import Metal

/// **Daydream DH-1879 step 2 — the wavefront path lane.** Step 1 (`+RTTraceFirst`) proved the lever: on Apple7
/// (no ray-tracing hardware, the BVH walked in software) a ray traced inside the path kernel — 384 threads per
/// threadgroup, its shading state live across every intersect — costs ~2× the same ray in a lean kernel. This
/// moves EVERY continuation and every NEE shadow ray of the export's GI paths into lean kernels:
///
///     per tile of `rtPathWavefrontTilePaths` paths:
///       init                                   one thread per pixel (origin, gates, room, fresh state)
///       × (maxBounces + 2):  shade → args → trace (indirect) → shadow (indirect), over the paths still going
///
/// `shade` runs the SAME open / close halves of a path vertex the megakernel runs (IlluminatoramaRTInstanced.metal
/// § "THE PATH WALK AS A STATE MACHINE"), so it is one estimator; the lighting kernel's `kRTPathWavefront` variant
/// then reads each pixel's path radiance instead of walking. The `PathWavefront` gate holds the picture.
extension IlluminatoramaRenderer {

    /// Function-constant index of `kRTPathWavefront` in IlluminatoramaRTInstanced.metal.
    static let pathWavefrontFunctionConstantIndex = 33
    /// `PathWF` (the shader `static_assert`s the same number).
    static let pathWFStride = 376
    /// Threads per threadgroup of the indirect trace dispatches (the args kernel divides by it).
    static let pathWFTraceGroup = 256

    final class PathWavefrontResources {
        var initPipeline: MTLComputePipelineState?
        var shadePipeline: MTLComputePipelineState?
        var fillShadePipeline: MTLComputePipelineState?   // DH-2186 — `kRTPathSunCast`
        var argsPipeline: MTLComputePipelineState?
        var tracePipeline: MTLComputePipelineState?
        var shadowPipeline: MTLComputePipelineState?
        var readerPipeline: MTLComputePipelineState?
        var state: MTLBuffer?, shadowRays: MTLBuffer?, vis: MTLBuffer?, contHit: MTLBuffer?
        var contQueue: MTLBuffer?, live: MTLBuffer?, shadowQueue: MTLBuffer?, counters: MTLBuffer?, args: MTLBuffer?
        var pathL: MTLBuffer?, origins: MTLBuffer?
        // DH-1884 — aimed bounces (IlluminatoramaPathGuide.h): the fill frames' notes, and what later frames draw from.
        var guidePipeline: MTLComputePipelineState?
        var guideRaw: MTLBuffer?, guideTable: MTLBuffer?
        var guideNoted = false, guideReady = false
        var tilePaths = 0
    }

    /// Walks this frame's GI paths as a wavefront and returns the per-path radiance, the snapped origins and the
    /// lighting-kernel variant that reads them; nil ⇒ the megakernel walks the paths as always. `bindScene` binds
    /// the scene resources the path shading reads, at the lighting kernel's indices. Must run after the frame's
    /// `RTInstUniforms` are written.
    func encodeRTPathWavefront(_ cb: MTLCommandBuffer, tlas: MTLAccelerationStructure, giRays: Int, maxBounces: Int,
                               cacheFilling: Bool, firstFill: Bool, cacheReading: Bool,
                               bindScene: (MTLComputeCommandEncoder) -> Void)
        -> (pathL: MTLBuffer, origins: MTLBuffer, reader: MTLComputePipelineState)? {
        guard rtPathWavefront, giRays > 0, maxBounces > 0 else { return nil }
        let r = rts.wf ?? PathWavefrontResources()
        rts.wf = r
        let cache = engine.pipelineCache
        if r.initPipeline == nil {
            // The shade kernel reads the path code's function constants (`kRTAOVEnabled`, …): specialise every
            // wavefront kernel with none set — a function with constants can't be made without values.
            let none = MTLFunctionConstantValues()
            func make(_ n: String) -> MTLComputePipelineState? {
                cache.pipelineState(name: n, device: device, constants: none, variantKey: "base")
            }
            r.initPipeline = make("illumi_path_wf_init")
            r.shadePipeline = make("illumi_path_wf_shade")
            let fill = MTLFunctionConstantValues()
            var cast = true
            fill.setConstantValue(&cast, type: .bool, index: 48)
            r.fillShadePipeline = cache.pipelineState(name: "illumi_path_wf_shade", device: device, constants: fill, variantKey: "sunCast")
            r.argsPipeline = make("illumi_path_wf_args")
            r.tracePipeline = make("illumi_path_wf_trace")
            r.shadowPipeline = make("illumi_path_wf_shadow")
            let cv = MTLFunctionConstantValues()
            var on = true
            cv.setConstantValue(&on, type: .bool, index: Self.pathWavefrontFunctionConstantIndex)
            r.readerPipeline = cache.pipelineState(name: "illumi_rt_lighting_tlas", device: device,
                                                   constants: cv, variantKey: "pathWavefront")
        }
        guard let initP = r.initPipeline, let shadeP = cacheFilling ? r.fillShadePipeline : r.shadePipeline, let argsP = r.argsPipeline,
              let traceP = r.tracePipeline, let shadowP = r.shadowPipeline, let reader = r.readerPipeline else { return nil }

        // A tile is whole pixels (all of a pixel's GI rays in one tile).
        let pixels = width * height
        let tilePixels = max(1, min(pixels, max(1, rtPathWavefrontTilePaths) / giRays))
        let tilePaths = tilePixels * giRays
        func ensure(_ b: inout MTLBuffer?, _ length: Int, _ label: String) {
            if (b?.length ?? 0) < length {
                b = device.makeBuffer(length: max(16, length), options: .storageModePrivate)
                b?.label = "Illuminatorama.rt.wf.\(label)"
            }
        }
        ensure(&r.state, tilePaths * Self.pathWFStride, "state")
        ensure(&r.shadowRays, tilePaths * 64, "shadowRays")
        ensure(&r.vis, tilePaths * 8, "vis")
        ensure(&r.contHit, tilePaths * Self.rtPreHitStride, "contHit")
        ensure(&r.contQueue, tilePaths * 4, "contQueue")
        ensure(&r.live, tilePaths * 8, "live")
        ensure(&r.shadowQueue, tilePaths * 8, "shadowQueue")
        ensure(&r.counters, 16, "counters")
        ensure(&r.args, 64, "args")
        ensure(&r.pathL, pixels * giRays * 12, "pathL")      // packed_float3 (DH-1890)
        ensure(&r.origins, pixels * 4, "origins")             // the snap distance, one float (DH-1890)
        guard let state = r.state, let shadowRays = r.shadowRays, let vis = r.vis, let contHit = r.contHit,
              let contQueue = r.contQueue, let shadowQueue = r.shadowQueue, let counters = r.counters,
              let args = r.args, let pathL = r.pathL, let origins = r.origins else { return nil }
        if r.tilePaths == 0, let blit = cb.makeBlitCommandEncoder() {   // counters start at zero; `args` resets them
            blit.fill(buffer: counters, range: 0..<counters.length, value: 0)
            blit.endEncoding()
        }
        r.tilePaths = tilePaths

        var guide = (mode: UInt32(0), tilesX: UInt32((width + 31) / 32), defensive: max(0.05, min(1, rtPathGuideDefensive)), sets: UInt32(0))
        guide.sets = guide.tilesX * UInt32((height + 31) / 32) * 6
        if r.guideRaw == nil || (rtPathGuide && r.guideRaw!.length < Int(guide.sets) * 256) {
            let n = rtPathGuide ? Int(guide.sets) : 1
            r.guideRaw = device.makeBuffer(length: n * 256, options: .storageModePrivate)
            r.guideTable = device.makeBuffer(length: n * 288, options: .storageModePrivate)
            r.guideNoted = false; r.guideReady = false
        }
        guard let guideRaw = r.guideRaw, let guideTable = r.guideTable else { return nil }
        if rtPathGuide, cacheFilling {
            if firstFill || !r.guideNoted, let blit = cb.makeBlitCommandEncoder() {
                blit.fill(buffer: guideRaw, range: 0..<guideRaw.length, value: 0)
                blit.endEncoding()
            }
            r.guideNoted = true; r.guideReady = false
            guide.mode = 1
        } else if rtPathGuide, cacheReading, r.guideNoted {
            if !r.guideReady {
                if r.guidePipeline == nil { r.guidePipeline = cache.pipelineState(name: "illumi_path_guide_build", device: device) }
                if let p = r.guidePipeline, let e = cb.makeComputeCommandEncoder() {
                    e.label = "Illuminatorama.rt.pathGuide"
                    e.setComputePipelineState(p)
                    e.setBuffer(guideRaw, offset: 0, index: 0)
                    e.setBuffer(guideTable, offset: 0, index: 1)
                    e.setBytes(&guide, length: 16, index: 2)
                    e.dispatchThreads(MTLSize(width: Int(guide.sets), height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: min(64, p.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
                    e.endEncoding()
                    r.guideReady = true
                }
            }
            if r.guideReady { guide.mode = 2 }
        }

        guard let enc = timedComputeEncoder(cb, "rtPathWavefront") else { return nil }
        enc.label = "Illuminatorama.rt.pathWavefront"
        bindScene(enc)
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setTexture(gbs.depthTexture, index: 0)
        enc.setTexture(gbs.gbufferNormalRgh, index: 1)
        enc.setTexture(gbs.gbufferAlbedoMet, index: 2)
        enc.setTexture(gbs.gbufferEmission, index: 3)
        enc.setTexture(gbs.gbufferMaterialLayer, index: 14)   // DH-2110
        enc.setBuffer(state, offset: 0, index: 4)
        enc.setBuffer(shadowRays, offset: 0, index: 5)
        enc.setBuffer(vis, offset: 0, index: 6)
        enc.setBuffer(contHit, offset: 0, index: 7)
        enc.setBuffer(contQueue, offset: 0, index: 8)
        enc.setBuffer(r.live, offset: 0, index: 19)
        enc.setBuffer(shadowQueue, offset: 0, index: 9)
        enc.setBuffer(counters, offset: 0, index: 10)
        enc.setBuffer(pathL, offset: 0, index: 11)
        enc.setBuffer(args, offset: 0, index: 13)
        var tg = UInt32(Self.pathWFTraceGroup)
        enc.setBytes(&tg, length: 4, index: 14)
        enc.setBuffer(origins, offset: 0, index: 30)
        enc.setBytes(&guide, length: 16, index: 27)
        enc.setBuffer(guideRaw, offset: 0, index: 28)
        enc.setBuffer(guideTable, offset: 0, index: 29)
        rts.declareTraceResources(enc, curves: false)

        func linear(_ p: MTLComputePipelineState, _ n: Int) {
            enc.setComputePipelineState(p)
            let w = min(p.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreadgroups(MTLSize(width: (n + w - 1) / w, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        }
        var base = 0
        while base < pixels {
            let count = min(tilePixels, pixels - base)
            var tile = PathWFTile(first: UInt32(base), pixels: UInt32(count), paths: UInt32(count * giRays))
            enc.setBytes(&tile, length: MemoryLayout<PathWFTile>.stride, index: 12)
            linear(initP, count)
            encodePathRounds(enc, r, tile: &tile, shade: shadeP, maxBounces: maxBounces) { linear(shadeP, count * giRays) }
            base += count
        }
        enc.endEncoding()
        return (pathL, origins, reader)
    }

    /// The shader's `PathWFTile`.
    struct PathWFTile {
        static let everyPath = UInt32.max
        var first: UInt32, pixels: UInt32, paths: UInt32, listPixels: UInt32 = 0
        var liveIn = PathWFTile.everyPath, liveOut: UInt32 = 0
        var pad: (UInt32, UInt32) = (0, 0)
    }

    /// The rounds that walk a tile's paths to their ends. The first visits every path (`firstShade` dispatches it, its
    /// pipeline set); each later one only those still going (DH-2183): most end within three of the rounds.
    func encodePathRounds(_ enc: MTLComputeCommandEncoder, _ r: PathWavefrontResources, tile: inout PathWFTile,
                          shade: MTLComputePipelineState, maxBounces: Int, firstShade: () -> Void) {
        guard let args = r.args, let argsP = r.argsPipeline, let traceP = r.tracePipeline, let shadowP = r.shadowPipeline else { return }
        let group = MTLSize(width: Self.pathWFTraceGroup, height: 1, depth: 1), one = MTLSize(width: 1, height: 1, depth: 1)
        let half = UInt32(r.tilePaths)
        enc.setBuffer(args, offset: 0, index: 13)
        for round in 0..<(maxBounces + 2) {
            tile.liveIn = round == 0 ? PathWFTile.everyPath : (round % 2 == 1 ? 0 : half)
            tile.liveOut = round % 2 == 0 ? 0 : half
            enc.setBytes(&tile, length: MemoryLayout<PathWFTile>.stride, index: 12)
            enc.setComputePipelineState(shade)
            if round == 0 { firstShade() } else {
                enc.dispatchThreadgroups(indirectBuffer: args, indirectBufferOffset: 36, threadsPerThreadgroup: group)
            }
            enc.setComputePipelineState(argsP)
            enc.dispatchThreadgroups(one, threadsPerThreadgroup: one)
            enc.setComputePipelineState(traceP)
            enc.dispatchThreadgroups(indirectBuffer: args, indirectBufferOffset: 0, threadsPerThreadgroup: group)
            enc.setComputePipelineState(shadowP)
            enc.dispatchThreadgroups(indirectBuffer: args, indirectBufferOffset: 12, threadsPerThreadgroup: group)
        }
    }

    /// DH-1879 step 2 — the wavefront kernels' occupancy (threads per threadgroup), for the census.
    var pathWavefrontOccupancy: [String: Int] {
        guard let r = rts.wf else { return [:] }
        var o: [String: Int] = [:]
        o["illumi_path_wf_shade"] = r.shadePipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_path_wf_trace"] = r.tracePipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_path_wf_shadow"] = r.shadowPipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_path_wf_init"] = r.initPipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_rt_lighting_tlas#pathWavefront"] = r.readerPipeline?.maxTotalThreadsPerThreadgroup
        return o
    }
}

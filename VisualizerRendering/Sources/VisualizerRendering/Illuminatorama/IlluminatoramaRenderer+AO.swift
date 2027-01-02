import Foundation
import Metal
import OSLog
import QuartzCore
import simd
import VisualizerCore

extension IlluminatoramaRenderer {

    /// Make (once) and clear the 1×1 neutral-white AO texture. A clear-only
    /// render pass is the cheapest portable way to put a known value into a
    /// `.private` texture — the same idiom `encodeBlankSkyPass` already uses —
    /// and it costs one encoder, one time, only on a frame where SSAO is off.
    /// Returns false if the texture could not be allocated, in which case the
    /// caller must fall back to actually running the SSAO passes.
    @discardableResult
    private func ensureNeutralAOTexture(_ cb: MTLCommandBuffer) -> Bool {
        if aos.aoNeutralTexture != nil { return true }
        let d = MTLTextureDescriptor()
        d.textureType = .type2D
        d.pixelFormat = .r16Float          // matches the AO chain's format
        d.width = 1
        d.height = 1
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        guard let tex = device.makeTexture(descriptor: d) else {
            Self.log.error("Illuminatorama: neutral AO texture allocation failed — SSAO skip disabled")
            return false
        }
        tex.label = "Illuminatorama.ao.neutral"
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = tex
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 1, blue: 1, alpha: 1)
        guard let enc = cb.makeRenderCommandEncoder(descriptor: pass) else { return false }
        enc.label = "Illuminatorama.ao.neutralClear"
        enc.endEncoding()
        aos.aoNeutralTexture = tex
        return true
    }

    func encodeSSAOPass(_ cb: MTLCommandBuffer) {
        // Skip the whole SSAO chain when it can only produce 1.0. The lighting
        // pass reads `aoNeutralTexture` instead (see `aoSourceTexture`).
        aoAccumulatorOwnsAO = false
        if !ssaoActive, ensureNeutralAOTexture(cb) { return }
        let halfW = max(1, width / 2)
        let halfH = max(1, height / 2)
        if encodeAccumulatedRTAO(cb, halfW: halfW, halfH: halfH) { return }
        // RTAO (DH-0528): with a live TLAS and the host opted in, trace the near field against
        // the real geometry into the SAME raw AO texture, so the bilateral + temporal chain and
        // the lighting kernel's read are untouched. A frame without a TLAS (frame 1, a tripped
        // guard) falls back to the screen-space march below, and says so.
        if rtaoActive, let tlas = rts.rtTLAS, let pipeline = aos.rtaoPipeline,
           let enc = timedComputeEncoder(cb, "rtao") {
            enc.label = "Illuminatorama.rtao"
            enc.setComputePipelineState(pipeline)
            enc.setTexture(gbs.depthTexture, index: 0)
            enc.setTexture(gbs.gbufferNormalRgh, index: 1)
            enc.setTexture(aos.aoTexture, index: 2)
            enc.setAccelerationStructure(tlas, bufferIndex: 0)
            rts.declareTraceResources(enc, curves: true)
            let fu = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
            var u = RTAOUniforms(invViewProjection: fu.invViewProjection,
                                 radius: max(0.02, rtaoRadius),
                                 intensity: max(0, min(1, rtaoIntensity)),
                                 // DH-0888 — the budget the caller ASKED for. This used to be
                                 // silently `min(32, …)`: a public property documented as the
                                 // ray count, quietly capped three levels down, with no
                                 // assertion and no log. Production never exceeds it
                                 // (`settleRTAORays` 4, `photoRTAORays` 8) so no shipped frame
                                 // changes, but it capped a diagnostic sweep and made a 512-ray
                                 // arm read as converged when it had traced 32. A ceiling stays
                                 // — a runaway value would hang the GPU — but at a number no
                                 // legitimate caller reaches, and the property means what it says
                                 // below it.
                                 rayCount: UInt32(max(1, min(4096, rtaoRays))),
                                 // Same seed contract as every other traced term: walk only
                                 // while an accumulator can average it, else freeze.
                                 frameSeed: aos.rtaoFrameSeed,
                                 rayTMin: 0.004,
                                 transportRayMask: 0x01 | 0x04,
                                 fullWidth: UInt32(width), fullHeight: UInt32(height))
            enc.setBytes(&u, length: MemoryLayout<RTAOUniforms>.stride, index: 1)
            dispatch(enc, pipeline: pipeline, width: halfW, height: halfH)
            enc.endEncoding()
            aos.rtaoFrameSeed &+= 1
            rtaoDidRunLastFrame = true
            return
        }
        rtaoDidRunLastFrame = false
        guard let enc = timedComputeEncoder(cb, "ssao") else { return }
        enc.label = "Illuminatorama.ssao"
        let pipeline = ssaoPipelineForQuality()
        enc.setComputePipelineState(pipeline)
        enc.setTexture(gbs.depthTexture, index: 0)
        enc.setTexture(gbs.gbufferNormalRgh, index: 1)
        enc.setTexture(aos.aoTexture, index: 2)
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        dispatch(enc, pipeline: pipeline, width: halfW, height: halfH)
        enc.endEncoding()
    }

    /// AO v2 (Daydream DH-0887): the accumulated traced AO, when the host opted in and a TLAS is
    /// live. Returns false — encoding nothing — otherwise, and the per-frame path runs as before.
    /// A frame that falls back to GTAO (no TLAS yet) is not accumulated and does not count.
    private func encodeAccumulatedRTAO(_ cb: MTLCommandBuffer, halfW: Int, halfH: Int) -> Bool {
        guard aoAccumulationEnabled, rtaoActive, let tlas = rts.rtTLAS else { return false }
        if aos.aoAccumulator == nil {
            aos.aoAccumulator = IlluminatoramaAOAccumulator(device: device, cache: engine.pipelineCache)
        }
        guard let acc = aos.aoAccumulator, acc.isAvailable else { return false }
        let fu = frameUniformBuffer.contents().load(as: IlluminatoramaFrameUniforms.self)
        let rays = max(1, min(4096, rtaoRays))
        let radius = max(0.02, rtaoRadius)
        let intensity = max(0, min(1, rtaoIntensity))
        let key = IlluminatoramaAOAccumulator.Key(
            unjitteredViewProjection: camera.projectionMatrix * camera.viewMatrix,
            halfWidth: halfW, halfHeight: halfH, radius: radius,
            sceneTopology: rts.rtTLASTopologyHash, scramble: aoAccumulationScramble)
        let u = IlluminatoramaAOAccumulator.RTAOv2Uniforms(
            invViewProjection: fu.invViewProjection,
            cameraWorldPos: SIMD4(fu.cameraWorldPos, 1),
            radius: radius, intensity: intensity, rayTMin: 0.001,
            rayCount: UInt32(rays), sampleBase: 0, scramble: aoAccumulationScramble,
            transportRayMask: 0x01 | 0x04,
            fullWidth: UInt32(width), fullHeight: UInt32(height),
            surfaceSnapULPs: effectiveRTSurfaceSnapULPs,
            surfaceSnapMinUpY: rtSurfaceSnapMinUpY, surfaceSnapClearance: rtSurfaceSnapClearance)
        let encoded = acc.encode(device: device,
                                 encoder: { [unowned self] label in self.timedComputeEncoder(cb, label) },
                                 dispatch: { [unowned self] enc, p, w, h in self.dispatch(enc, pipeline: p, width: w, height: h) },
                                 depth: gbs.depthTexture, rawAO: aos.aoTexture, tlas: tlas,
                                 declare: { [unowned self] enc in self.rts.declareTraceResources(enc, curves: true) },
                                 key: key, shapeChanged: gbs.instanceShapeStableFrames == 0,
                                 rays: rays, intensity: intensity,
                                 uniforms: u, invProjection: fu.invProjection,
                                 perFrame: aoStillPerFrame && taaStillAccumulation)
        guard encoded else { return false }
        rtaoDidRunLastFrame = true
        aoAccumulatorOwnsAO = true
        return true
    }

    func encodeSSAOSpatialFilter(_ cb: MTLCommandBuffer) {
        guard ssaoSpatialRuns, ssaoChainEncodes, !aoAccumulatorOwnsAO else { return }
        let halfW = max(1, width / 2)
        let halfH = max(1, height / 2)
        guard let enc = timedComputeEncoder(cb, "ssao.spatial") else { return }
        enc.label = "Illuminatorama.ssao.spatial"
        enc.setComputePipelineState(aos.ssaoSpatialPipeline)
        enc.setTexture(aos.aoTexture,        index: 0)   // raw AO input
        enc.setTexture(gbs.depthTexture,     index: 1)
        enc.setTexture(gbs.gbufferNormalRgh, index: 2)
        enc.setTexture(aos.aoFilteredTexture, index: 3)  // output
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        // Exactly 16x16 threads a group: the kernel's threadgroup tile (`kSpatialTile` in IlluminatoramaSSAO.metal).
        precondition(aos.ssaoSpatialPipeline.maxTotalThreadsPerThreadgroup >= 256, "SSAO spatial needs 16x16 threadgroups")
        enc.dispatchThreadgroups(MTLSize(width: (halfW + 15) / 16, height: (halfH + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    func encodeSSAOTemporalPass(_ cb: MTLCommandBuffer) {
        guard ssaoTemporalEnabled, ssaoChainEncodes, !aoAccumulatorOwnsAO else { return }
        let halfW = max(1, width / 2)
        let halfH = max(1, height / 2)
        guard let enc = timedComputeEncoder(cb, "ssao.temporal") else { return }
        enc.label = "Illuminatorama.ssao.temporal"
        enc.setComputePipelineState(aos.ssaoTemporalPipeline)
        enc.setTexture(aos.aoFilteredTexture,        index: 0)  // filtered current
        enc.setTexture(previousAOHistoryTexture,  index: 1)  // history read
        enc.setTexture(pfx.velocityTexture,           index: 2)
        enc.setTexture(currentAOHistoryTexture,   index: 3)  // history write
        enc.setTexture(aos.aoSampleCount,             index: 4)  // adaptive count (read_write)
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        dispatch(enc, pipeline: aos.ssaoTemporalPipeline, width: halfW, height: halfH)
        enc.endEncoding()
    }
}

// MARK: - AOState

/// Ambient occlusion: SSAO / RTAO targets, temporal history, pipelines.
/// Owned by the renderer as `aos`; every member keeps the name it had on the renderer.
@MainActor
final class AOState {
    var aoAccumulator: IlluminatoramaAOAccumulator?

    // Phase 2 — half-res visibility map from SSAO, fed to the lighting pass.
    var aoTexture: MTLTexture!

    // ── Phase 4.39: denoiser textures ────────────────────────────────
    // AO spatiotemporal: raw AO → spatial filter → temporal → lighting.
    var aoFilteredTexture: MTLTexture!  // half-res, after bilateral
    var aoHistoryA: MTLTexture!  // half-res, r16Float ping-pong
    var aoHistoryB: MTLTexture!
    var aoHistoryToggle: Bool = false
    var aoNeedsFirstFrame: Bool = true

    var previousSsaoEnabled: Bool = false
    var previousSSAOIntensityActive: Bool = false

    /// 1×1 white AO texture bound in place of the AO history while SSAO is
    /// skipped. Without it, the lighting kernel would keep reading whatever
    /// occlusion the AO history held when SSAO was last on — a frozen AO
    /// stencil baked into the image for as long as intensity stayed at 0. Made
    /// (and cleared to 1.0 by a clear-only render pass) the first frame it is
    /// needed, then reused; the lighting kernel derives its sample coordinate
    /// from `aoTex.get_width()/get_height()` and clamps, so a 1×1 source reads
    /// as "no occlusion anywhere" at any internal resolution.
    var aoNeutralTexture: MTLTexture?

    // ── SVGF denoiser (Phase 4.44) ───────────────────────────────────
    // Adaptive sample-count textures (r16Float) — one per temporal signal.
    // Each kernel reads the previous frame's count and writes the updated
    // count, driving adaptive alpha = max(minAlpha, 1/N) for faster
    // convergence in early frames and post-disocclusion recovery.
    var aoSampleCount: MTLTexture!  // half-res

    var ssaoPipeline: MTLComputePipelineState!
    var ssaoVariants: [String: MTLComputePipelineState] = [:]

    var ssaoSpatialPipeline: MTLComputePipelineState!
    var rtaoPipeline: MTLComputePipelineState?  // nil on non-RT hardware (never dispatched there)
    var ssaoTemporalPipeline: MTLComputePipelineState!

    /// RTAO's own per-dispatch seed. It rotates EVERY frame, TAA or not: the AO temporal
    /// accumulator (`encodeSSAOTemporalPass`) exists to converge a per-frame estimator, and a
    /// seed frozen at 0 hands it the same 32-ray realisation every frame — 42 settled frames
    /// averaged to one sample. Measured on the DH-0528 gate (raw lane, TAA off): frozen seed
    /// 0.861 in-band crust against GTAO's 0.474; the march is deterministic and spatially
    /// blurred, the rays were one unconverged draw. `rtInstFrameSeed` is not reused because it
    /// only advances when an RT lighting or glass pass encodes, which the raw lane may not.
    var rtaoFrameSeed: UInt32 = 0
}

// MARK: - Code moved out of the main renderer file

extension IlluminatoramaRenderer {
    static let rtAOVFunctionConstantIndex = 31
    static let ssaoSlicesFunctionConstantIndex = 32
    static let ssaoStepsFunctionConstantIndex = 33

    /// DIAGNOSTIC — a bench's own build of `illumi_ssao`, so two versions can take turns within one run. nil: the shipped one.
    public nonisolated(unsafe) static var ssaoDiagnosticPipeline: MTLComputePipelineState?

    /// A march at its shortest reads pixels 2.5 to 6.5 away: two steps find what three or four do there.
    static let shortMarchSteps = 2
    /// The kernel's march is at its shortest (`kGtaoMinPix + 4` in IlluminatoramaSSAO.metal) at every pixel: a parallel camera standing
    /// far off, whose reach the kernel works out as `ssaoRadius` seen from the surface's distance, at most from the near plane's.
    public var ssaoMarchIsShortest: Bool {
        guard case .orthographic(let half) = camera.projection, ssaoFarIntensity <= 0, camera.zNear > 0, half > 0 else { return false }
        return ssaoRadius / half * 0.5 * Float(height) / camera.zNear <= 6.5
    }
    /// The steps a side this frame's march takes.
    public var ssaoStepsNow: Int { ssaoShortMarchEnabled && ssaoMarchIsShortest ? min(ssaoSteps, Self.shortMarchSteps) : ssaoSteps }

    /// The SSAO pipeline for the host's `ssaoSlices` x `ssaoSteps`. The 6 x 4 default is the stock pipeline;
    /// any other pair compiles a variant once (first use) and keeps it. A failed compile falls back to stock.
    func ssaoPipelineForQuality() -> MTLComputePipelineState {
        if let p = Self.ssaoDiagnosticPipeline { return p }
        let slices = max(1, min(12, ssaoSlices)), steps = max(1, min(12, ssaoStepsNow))
        if slices == 6 && steps == 4 { return aos.ssaoPipeline }
        let key = "ssao-\(slices)x\(steps)"
        if let p = aos.ssaoVariants[key] { return p }
        let cv = MTLFunctionConstantValues()
        var sl = UInt32(slices), st = UInt32(steps)
        cv.setConstantValue(&sl, type: .uint, index: Self.ssaoSlicesFunctionConstantIndex)
        cv.setConstantValue(&st, type: .uint, index: Self.ssaoStepsFunctionConstantIndex)
        let p = engine.pipelineCache.pipelineState(name: "illumi_ssao", device: device, constants: cv, variantKey: key)
        aos.ssaoVariants[key] = p ?? aos.ssaoPipeline
        return aos.ssaoVariants[key]!
    }

    /// Restart the accumulated AO mean — for a host that changed the scene without moving the
    /// camera or the scene's topology (e.g. moved an object) and keeps accumulation on.
    public func resetAOAccumulation() { aos.aoAccumulator?.reset() }

    /// Mirror of the Metal `RTAOUniforms` (IlluminatoramaRTInstanced.metal) — field for field.
    struct RTAOUniforms {
        var invViewProjection: simd_float4x4
        var radius: Float
        var intensity: Float
        var rayCount: UInt32
        var frameSeed: UInt32
        var rayTMin: Float
        var transportRayMask: UInt32
        var fullWidth: UInt32
        var fullHeight: UInt32
    }
}

// MARK: - Pipeline / resource construction (called from `init`, in the order it lists)

extension IlluminatoramaRenderer {
    /// SSAO + RTAO compute pipelines (RTAO is nil on non-RT hardware: it is never dispatched there).
    @MainActor static func buildAOPipelines(into s: AOState, cache: SimPipelineCache, device: MTLDevice) throws {
        let stock = MTLFunctionConstantValues()      // a function with function constants can't be built bare
        var sl: UInt32 = 6, st: UInt32 = 4
        stock.setConstantValue(&sl, type: .uint, index: ssaoSlicesFunctionConstantIndex)
        stock.setConstantValue(&st, type: .uint, index: ssaoStepsFunctionConstantIndex)
        guard let ssaoPipelineBuilt = cache.pipelineState(name: "illumi_ssao", device: device,
                                                          constants: stock, variantKey: "ssao-6x4") else {
            throw IlluminatoramaError.pipelineCreationFailed("illumi_ssao")
        }
        s.ssaoPipeline = ssaoPipelineBuilt
        guard let ssaoSpatialPipelineBuilt = cache.pipelineState(name: "illumi_ssao_spatial", device: device) else {
            throw IlluminatoramaError.pipelineCreationFailed("illumi_ssao_spatial")
        }
        s.ssaoSpatialPipeline = ssaoSpatialPipelineBuilt
        guard let ssaoTemporalPipelineBuilt = cache.pipelineState(name: "illumi_ssao_temporal", device: device) else {
            throw IlluminatoramaError.pipelineCreationFailed("illumi_ssao_temporal")
        }
        s.ssaoTemporalPipeline = ssaoTemporalPipelineBuilt
        #if !targetEnvironment(simulator)   // the Simulator's shader compiler crashes on the RT AO kernels
        s.rtaoPipeline = cache.pipelineState(name: "illumi_rtao_tlas", device: device)
        #endif
    }
}

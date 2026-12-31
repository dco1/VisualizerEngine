import Foundation
import Metal
import OSLog
import QuartzCore
import simd
import VisualizerCore

extension IlluminatoramaRenderer {
    /// Phase 2.7 — TAA resolve. Reprojects last frame's accumulated HDR with
    /// the velocity buffer, neighborhood-clamps it, and blends a small
    /// contribution of the current frame in. Skipped entirely when TAA is
    /// disabled — bloom + tonemap then read directly from hdrCompositeTexture.
    func encodeTAAResolve(_ cb: MTLCommandBuffer) {
        guard taaEnabled else { return }
        prepareTAAStillCrossfade(cb)
        guard let enc = timedComputeEncoder(cb, "taa") else { return }
        enc.label = "Illuminatorama.taa"
        enc.setComputePipelineState(pfx.taaResolvePipeline)
        enc.setTexture(pfx.hdrCompositeTexture,     index: 0)
        enc.setTexture(previousHistoryTexture,  index: 1)
        enc.setTexture(pfx.velocityTexture,         index: 2)
        enc.setTexture(currentHistoryTexture,   index: 3)
        // Phase 4.44 — depth lets the resolve synthesise a camera-only motion
        // vector for sky pixels (which the G-buffer leaves at zero velocity).
        enc.setTexture(gbs.depthTexture,            index: 4)
        // Previous frame's depth — lets the resolve reject history at a
        // disocclusion (a fast mover vacated this pixel) even when the vacated
        // surface and the mover share luma, which neighbourhood clamping can't.
        enc.setTexture(gbs.previousDepthTexture,    index: 5)
        // The downstream frame, kept OUT of the accumulator at index 3 so the
        // resolve's acutance sharpen is applied once on the way out instead of
        // compounding inside the history every frame.
        enc.setTexture(pfx.taaResolvedTexture,      index: 6)
        let fade = taaStillAccumulation ? max(0, min(1, taaStillCrossfade)) : 0
        enc.setTexture(fade > 0 ? (pfx.taaCrossfadeSource ?? pfx.taaResolvedTexture) : pfx.taaResolvedTexture, index: 7)
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        var still = TAAStillParams(still: taaStillAccumulation ? 1 : 0, karis: taaStillKarisWeights ? 1 : 0,
                                   noSharpen: taaStillSharpen ? 0 : 1,
                                   fade: pfx.taaCrossfadeSource == nil ? 0 : fade,
                                   skyNoHistory: taaSkyIgnoresHistory ? 1 : 0)
        enc.setBytes(&still, length: MemoryLayout<TAAStillParams>.stride, index: 1)
        // Exactly 16x16 threads a group: the kernel's threadgroup tile (`kTAATile` in IlluminatoramaTAA.metal).
        precondition(pfx.taaResolvePipeline.maxTotalThreadsPerThreadgroup >= 256, "TAA resolve needs 16x16 threadgroups")
        enc.dispatchThreadgroups(MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
    }

    /// DH-0952 — `taaStillCrossfade`'s source: on request, a copy of the frame last handed downstream
    /// (`taaResolvedTexture` still holds it until this frame's resolve overwrites it); released once
    /// the host's fade reaches 0, so the 8 bytes/px are held only for the few frames of a dissolve.
    private func prepareTAAStillCrossfade(_ cb: MTLCommandBuffer) {
        if kPost.taaStillCrossfadeCaptureRequested, let src = pfx.taaResolvedTexture {
            kPost.taaStillCrossfadeCaptureRequested = false
            var dst = pfx.taaCrossfadeSource
            if dst == nil || dst!.width != src.width || dst!.height != src.height || dst!.pixelFormat != src.pixelFormat {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: src.pixelFormat, width: src.width,
                                                                 height: src.height, mipmapped: false)
                d.usage = [.shaderRead]
                d.storageMode = .private
                dst = device.makeTexture(descriptor: d)
                dst?.label = "Illuminatorama.taaCrossfadeSource"
                pfx.taaCrossfadeSource = dst
            }
            if let dst, let blit = cb.makeBlitCommandEncoder() {
                blit.label = "Illuminatorama.taaCrossfade.capture"
                blit.copy(from: src, to: dst)
                blit.endEncoding()
            }
        } else if kPost.taaStillCrossfade <= 0 {
            pfx.taaCrossfadeSource = nil
        }
    }

    /// What bloom + tonemap should read from this frame. With TAA on, that's
    /// the history texture we just wrote to; otherwise the SSR-composited HDR.
    private var postFXSource: MTLTexture {
        taaEnabled ? pfx.taaResolvedTexture : pfx.hdrCompositeTexture
    }

    /// The HDR colour post-FX (exposure, DOF, bloom, tonemap) should sample.
    /// After the post-resolve overlay it's the display buffer; otherwise the
    /// plain resolved source.
    var displaySource: MTLTexture {
        spatialAAPass.appliedOutput ?? displaySourceBeforeAA
    }

    /// `displaySource` before the spatial anti-aliasing pass (`IlluminatoramaSpatialAA`) — its input.
    var displaySourceBeforeAA: MTLTexture {
        pfx.overlayApplied ? gbs.hdrTexture : postFXSource
    }

    /// Phase 4.43 — composite the additive overlay FX (dust motes + emitter
    /// sparks) AFTER the TAA resolve so they never enter the temporal history.
    ///
    /// WHY HERE, NOT EARLIER: these FX are sub-pixel-bright points that move on
    /// their own (curl-noise drift, particle velocity) but write NO motion
    /// vectors into the velocity attachment. Drawn before the resolve (the old
    /// Phase 4.42 placement) the TAA kernel reprojected each mote as if it were
    /// static and blended in ~90% of the previous frame, smearing every mote
    /// into a trail along its path — most visible where the window-shadow test
    /// spikes a mote's brightness in the sunbeam. Compositing past the resolve
    /// keeps the history ping-pong trail-free.
    ///
    /// The display buffer is `hdrTexture`, which is idle once the SSR composite
    /// has consumed it — reused here instead of allocating a fresh full-res
    /// target. We seed it with the resolved opaque image (a blit), then run the
    /// existing additive draws (which already target `hdrTexture` with the
    /// G-buffer depth bound, so opaque geometry still occludes the FX).
    func encodePostResolveFX(_ cb: MTLCommandBuffer) {
        pfx.overlayApplied = false
        let hasEmitters = fxs.particleEmitters.contains { $0.enabled }
        guard !fxs.particleFields.isEmpty || hasEmitters || !fxs.particleStreaks.isEmpty || !fxs.crystalFlakeSources.isEmpty else { return }

        // Seed the display buffer with the resolved opaque image.
        let resolved = postFXSource
        // The resolve's output is the same size, format and usage as `hdrTexture` and the next resolve rewrites
        // it whole, so swap it in as the display buffer instead of copying it (a full-frame rgba16 blit). Not
        // while a still cross-fade reads last frame's resolved image.
        if resolved === pfx.taaResolvedTexture, resolved.usage.contains(.renderTarget),
           !taaStillAccumulation, pfx.taaCrossfadeSource == nil, !kPost.taaStillCrossfadeCaptureRequested {
            swap(&gbs.hdrTexture, &pfx.taaResolvedTexture)
        } else if resolved !== gbs.hdrTexture {
            guard let blit = cb.makeBlitCommandEncoder() else { return }
            blit.label = "Illuminatorama.overlay.seed"
            blit.copy(from: resolved,
                      sourceSlice: 0, sourceLevel: 0,
                      sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: width, height: height, depth: 1),
                      to: gbs.hdrTexture,
                      destinationSlice: 0, destinationLevel: 0,
                      destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
        }

        // Additive draws into the display buffer (all target `hdrTexture`).
        encodeParticleDraw(cb)
        encodeExternalPointDraw(cb)
        encodeStreakDraw(cb)           // Phase 4.44b — velocity-aligned streak quads
        encodeCrystalFlakeDraw(cb)     // near-camera ice-crystal flakes
        pfx.overlayApplied = true
    }

    /// Source for bloom + tonemap: the DOF output when DOF ran this frame,
    /// otherwise the raw post-FX source. (Exposure estimate still reads the
    /// pre-DOF source so the blur doesn't perturb auto-exposure.)
    /// `hdrPreExposure`, sanitised (non-finite / ≤ 0 ⇒ 1).
    var preExposureDivisor: Float {
        hdrPreExposure.isFinite && hdrPreExposure > 0 ? hdrPreExposure : 1
    }

    var bloomTonemapSource: MTLTexture {
        pfx.localToneMapOutput ?? pfx.autoWhiteBalanceOutput ?? (dofs.dofApplied ? dofs.dofOutputTexture : nil) ?? displaySource
    }

    // ── Automatic white balance (IlluminatoramaAutoWhiteBalance.swift) ─────
    /// The camera's AWB on the post-DOF HDR: the light's colour measured from the G-buffer albedo,
    /// the frame re-balanced by `autoWhiteBalance.degree`. No-op unless enabled.
    func encodeAutoWhiteBalance(_ cb: MTLCommandBuffer) {
        guard autoWhiteBalance.isEnabled else { return }
        pfx.autoWhiteBalanceOutput = autoWhiteBalancePass.encode(
            cb, source: bloomTonemapSource, albedo: gbs.gbufferAlbedoMet, exposureBuffer: pfx.exposureBuffer,
            hostExposure: pfx.easedExposure / preExposureDivisor, autoExposure: autoExposureEnabled,
            settings: autoWhiteBalance, makeEncoder: { self.timedComputeEncoder(cb, $0) })
    }

    // ── Local tone mapping (IlluminatoramaLocalToneMap.swift) ─────────────
    /// Local adaptation of the finished optical image (post-DOF, post-outline) — what bloom,
    /// halation and the tonemap then read. No-op unless `localToneMapping.isEnabled`; the
    /// `VIZ_ILLUMI_HDR_DUMP_PATH` diagnostic dumps the frame it would adapt either way. The
    /// exposure it anchors on is the tonemap's own (`easedExposure` × the metered exposure).
    func encodeLocalToneMap(_ cb: MTLCommandBuffer) {
        let source = bloomTonemapSource
        if IlluminatoramaHDRDump.path != nil {
            hdrDump.encode(cb, source: source, exposureBuffer: pfx.exposureBuffer,
                           hostExposure: pfx.easedExposure / preExposureDivisor, autoExposure: autoExposureEnabled)
        }
        guard localToneMapping.isEnabled else { return }
        pfx.localToneMapOutput = localToneMapPass.encode(
            cb, source: source, exposureBuffer: pfx.exposureBuffer, hostExposure: pfx.easedExposure / preExposureDivisor,
            autoExposure: autoExposureEnabled, settings: localToneMapping, foveation: pfx.foveation,
            makeEncoder: { self.timedComputeEncoder(cb, $0) })
    }

    /// `pipeline` / `target` default to the frame's own (`pfx.tonemapPipeline` → `pfx.tonemapWriteTarget`); the HDR
    /// rendition (DH-1374, `renderHDRRendition`) re-encodes this exact pass with its float-target pipeline.
    func encodeTonemapPass(_ cb: MTLCommandBuffer, pipeline: MTLRenderPipelineState? = nil, target: MTLTexture? = nil) {
        // Phase 4.28 — RENDER pass (not compute). Draws a fullscreen triangle
        // into `tonemapWriteTarget`; the end-of-pass `.store` is what makes the
        // result visible to SceneKit's cross-queue background sample without a
        // CPU completion wait (the bug that made heavy scenes show a blank /
        // white overlay frame). `.dontCare` load is fine — the fragment writes
        // every output pixel.
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target ?? pfx.tonemapWriteTarget
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = timedRenderEncoder(cb, pass, "tonemap") else { return }
        enc.label = "Illuminatorama.tonemap"
        enc.setRenderPipelineState(pipeline ?? leanTonemapPipeline() ?? pfx.tonemapPipeline)
        enc.setFragmentTexture(bloomTonemapSource, index: 0)
        enc.setFragmentTexture(bloomResultTexture, index: 1)
        // Issue #65 — 3D colour-grade LUT at texture(2). Always bound (identity by
        // default), so the shader never branches on nil; the grade is gated by
        // `colorLUTAmount` in the uniforms.
        enc.setFragmentTexture(pfx.colorLUT, index: 2)
        // Issue #65 — screen-space velocity at texture(3) for motion blur. Always
        // bound; gated by `motionBlurStrength` (0 = the tonemap skips the gather).
        enc.setFragmentTexture(pfx.velocityTexture, index: 3)
        // Issue #65 — G-buffer channels at texture(4..6): albedo / normal /
        // roughness / metalness / depth. Always bound. TWO consumers now read
        // them — the Debug-view readouts (`debugTerm >= 10`) and the diagram
        // look (`diagramParams.x > 0`), which builds its flat fills and its
        // outlines out of exactly these three. Both are gated on their own
        // uniform, so a default photoreal render still samples neither.
        enc.setFragmentTexture(gbs.gbufferAlbedoMet, index: 4)
        enc.setFragmentTexture(gbs.gbufferNormalRgh, index: 5)
        enc.setFragmentTexture(gbs.depthTexture, index: 6)
        // Phase 9 — film LUT at texture(7); 2..6 were taken by the colour-grade
        // LUT / velocity / G-buffer binds in the merge. nil = disabled (the shader
        // checks `frame.filmLUTStrength > 0` before sampling).
        enc.setFragmentTexture(filmLUTTexture, index: 7)
        // Halation halo at texture(8). Always bound (the texture is allocated
        // unconditionally); its contents are stale when halationIntensity == 0,
        // and the shader's branch is gated on the same uniform, so it isn't read then.
        enc.setFragmentTexture(pfx.halationBlurV, index: 8)
        // The AO field at texture(9) for `DebugTerm.ssao` — the same texture the
        // lighting pass multiplies its indirect terms by (post-denoise when the
        // denoiser is on), so the debug view IS the shipped multiplier, not a
        // re-derivation. Always bound; only read when `debugTerm == 16`.
        enc.setFragmentTexture(aoSourceTexture, index: 9)
        if let tile = gbs.tonemapNoiseTile { enc.setFragmentTexture(tile, index: 10) }      // DH-2149: the specialised pipeline's only
        enc.setFragmentBuffer(frameUniformBuffer, offset: 0, index: 0)
        // Phase 4.21 — exposure buffer at buffer(1). The fragment reads
        // `expoState.smoothedExposure` when `frame.autoExposureEnabled`
        // is set, falls back to `frame.exposure` otherwise.
        enc.setFragmentBuffer(pfx.exposureBuffer, offset: 0, index: 1)
        // Fullscreen triangle — 3 vertices, positions synthesised in the
        // vertex shader from `[[vertex_id]]`; no vertex buffer needed.
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        if pipeline == nil, target == nil { tonemapTwinEncode(cb) }
    }

    /// Halton low-discrepancy sequence, one dimension. Index 0 is excluded
    /// (the algorithm degenerates there) — callers pass `frameIndex + 1`.
    static func halton(_ index: UInt32, base: UInt32) -> Float {
        var f: Float = 1
        var r: Float = 0
        var i = index
        while i > 0 {
            f /= Float(base)
            r += f * Float(i % base)
            i /= base
        }
        return r
    }
}


/// **Daydream DH-1374 — the HDR rendition of the frame just rendered, for a gain-map export.**
///
/// Re-encodes the tonemap pass of the LAST frame (its uniforms, bloom, halation, exposure state and every input texture
/// are still bound to that frame) through an export-only pipeline of the same fragment — function constants 44/45 —
/// into an `rgba16Float` target: the identical SDR chain, then each finished pixel lifted by
/// `illumiHDRGain` where the display transform compressed the scene (midtones exactly the SDR picture; highlights
/// rolled off into `headroom`, never past it). Linear, extended-range values in the output's own (sRGB-primaries)
/// space: 1.0 = SDR white, up to `headroom`. A host pairs it with the normal SDR export as the gain map's base.
///
/// Call it right after a still settles, before anything else renders (the next frame rewrites the uniforms).
/// Export-only: one extra fullscreen pass and a blocking readback; nothing per frame.
public struct IlluminatoramaHDRRendition {
    public let width: Int
    public let height: Int
    /// Row-major RGBA, `Float16` bit patterns (rgba16Float), `width * height * 4` values.
    public let rgbaHalf: [UInt16]
    public let headroom: Float
}

public extension IlluminatoramaRenderer {
    @MainActor
    func renderHDRRendition(headroom: Float) -> IlluminatoramaHDRRendition? {
        let H = max(1, headroom)
        guard let library = engine.library,
              let target0 = pfx.tonemapWriteTarget else { return nil }
        let w = target0.width, h = target0.height
        let cv = MTLFunctionConstantValues()
        var on = true, room = H
        cv.setConstantValue(&on, type: .bool, index: 44)
        cv.setConstantValue(&room, type: .float, index: 45)
        let desc = MTLRenderPipelineDescriptor()
        desc.label = "Illuminatorama.tonemap.hdr"
        desc.vertexFunction = library.makeFunction(name: "illumi_tonemap_vs")
        guard let fs = try? library.makeFunction(name: "illumi_tonemap_fs", constantValues: cv) else { return nil }
        desc.fragmentFunction = fs
        desc.colorAttachments[0].pixelFormat = .rgba16Float
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: desc) else { return nil }

        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        td.usage = [.renderTarget, .shaderRead]
        td.storageMode = .private
        guard let target = device.makeTexture(descriptor: td) else { return nil }
        let rowBytes = w * 8
        guard let buf = device.makeBuffer(length: rowBytes * h, options: .storageModeShared),
              let cb = commandQueue.makeCommandBuffer() else { return nil }
        cb.label = "Illuminatorama.hdrRendition"
        encodeTonemapPass(cb, pipeline: pipeline, target: target)
        guard let blit = cb.makeBlitCommandEncoder() else { return nil }
        blit.copy(from: target, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: w, height: h, depth: 1),
                  to: buf, destinationOffset: 0, destinationBytesPerRow: rowBytes, destinationBytesPerImage: rowBytes * h)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()   // gpu-ok: export-only readback, never the per-frame lane
        guard cb.status == .completed else { return nil }
        let n = w * h * 4
        let out = [UInt16](unsafeUninitializedCapacity: n) { dst, count in
            memcpy(dst.baseAddress!, buf.contents(), n * MemoryLayout<UInt16>.stride)
            count = n
        }
        return IlluminatoramaHDRRendition(width: w, height: h, rgbaHalf: out, headroom: H)
    }
}

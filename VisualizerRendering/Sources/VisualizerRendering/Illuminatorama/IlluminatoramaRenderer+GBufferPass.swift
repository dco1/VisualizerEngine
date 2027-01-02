import Foundation
import Metal
import OSLog
import QuartzCore
import simd
import VisualizerCore

extension IlluminatoramaRenderer {
    /// Dispatch a 1-D compute grid covering `count` threads, threadgroup sized
    /// to the pipeline's execution width.
    func dispatch1D(_ enc: MTLComputeCommandEncoder,
                            pipeline: MTLComputePipelineState,
                            count: Int) {
        let tgWidth = max(1, min(pipeline.maxTotalThreadsPerThreadgroup,
                                 pipeline.threadExecutionWidth * 8))
        let groups = (count + tgWidth - 1) / tgWidth
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    /// DH-1685 — CPU ms `encodeGBufferPass` took, per frame, while `gbufferEncodeTimingEnabled`.
    public var gbufferEncodeTimingEnabled: Bool {
        get { gbs.encodeTimingEnabled }
        set { gbs.encodeTimingEnabled = newValue; if newValue { gbs.encodeMsSamples.removeAll() } }
    }
    public var gbufferEncodeMsSamples: [Double] { gbs.encodeMsSamples }

    /// The light-layer target is read only by the lighting kernel, and only where a fragment's layer can change
    /// its result: the point / spot / area light loops and the interior rooms. Without any, nothing reads it, so
    /// the G-buffer pass leaves it in tile memory instead of storing 4 bytes a pixel (TBDR bandwidth).
    var lightLayerTargetIsRead: Bool {
        !pointLights.isEmpty || !spotLights.isEmpty || !areaLights.isEmpty || interiorLayerMask != 0
    }

    /// The material-layer target is read by the lighting kernel's layered lobes, the SSR gather and the RT
    /// lighting passes — the same gates those readers use — and (DH-1946) by the interior specular band
    /// hand-off, which takes a pixel's band share from the word's top byte. Otherwise it stays in tile memory.
    var materialLayerTargetIsRead: Bool {
        layeredSpecularEnabled || (dfgLUTEnabled && layeredCoatEnabled) || thinFilmEnabled || translucencyEnabled
            || ssrIntensity > 0 || rtEnabled || (interiorLayerMask != 0 && interiorIrradianceWeight > 0)
    }

    func encodeGBufferPass(_ cb: MTLCommandBuffer) {
        if gbs.encodeTimingEnabled {
            let t0 = DispatchTime.now().uptimeNanoseconds
            defer { gbs.encodeMsSamples.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000) }
            encodeGBufferPassBody(cb)
        } else {
            encodeGBufferPassBody(cb)
        }
    }

    private func encodeGBufferPassBody(_ cb: MTLCommandBuffer) {
        // DH-0140 — the lane was decided when this frame's uniforms were written; pick the
        // matching pipelines once. The extended variants exist whenever `extendedGBufferActive`.
        let extended = extendedGBufferActive
        let plain = (!extended && plainSurfacesOnly) ? plainGBufferPipelines() : nil
        let basePipe: MTLRenderPipelineState = plain?.base ?? (extended ? gbs.gbufferPipelineExt : nil) ?? gbs.gbufferPipeline
        let prevPipe: MTLRenderPipelineState = plain?.prev ?? (extended ? gbs.gbufferPipelinePrevVertsExt : nil) ?? gbs.gbufferPipelinePrevVerts
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = gbs.gbufferAlbedoMet
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[1].texture = gbs.gbufferNormalRgh
        pass.colorAttachments[1].loadAction = .clear
        pass.colorAttachments[1].storeAction = .store
        pass.colorAttachments[1].clearColor = MTLClearColor(red: 0.5, green: 0.5, blue: 0, alpha: 0)
        pass.colorAttachments[2].texture = gbs.gbufferEmission
        pass.colorAttachments[2].loadAction = .clear
        pass.colorAttachments[2].storeAction = .store
        pass.colorAttachments[2].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        // Phase 2.7 — velocity. Sky pixels (no geometry) stay at zero, which
        // means the TAA resolve treats them as stationary — fine for static
        // skies and visibly slightly smeary for moving clouds.
        pass.colorAttachments[3].texture = pfx.velocityTexture
        pass.colorAttachments[3].loadAction = .clear
        pass.colorAttachments[3].storeAction = .store
        pass.colorAttachments[3].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        // Light-layer target. Cleared to the ALL-BITS default (0xFFFFFFFF) so every
        // sky / no-geometry pixel — and every instance that never sets a layer — is
        // lit by every light exactly as before. The R32Uint clear reads its integer
        // from clearColor.red.
        pass.colorAttachments[4].texture = gbs.gbufferLayer
        pass.colorAttachments[4].loadAction = .clear
        pass.colorAttachments[4].storeAction = lightLayerTargetIsRead ? .store : .dontCare
        pass.colorAttachments[4].clearColor = MTLClearColor(red: Double(UInt32.max), green: 0, blue: 0, alpha: 0)
        if extended, let material = gbs.gbufferMaterial {
            // Clear to 0 = "not written": impostors and any legacy pipeline that draws into this
            // pass without declaring color(5) leave the clear value, and every reader falls back.
            pass.colorAttachments[5].texture = material
            pass.colorAttachments[5].loadAction = .clear
            pass.colorAttachments[5].storeAction = .store
            pass.colorAttachments[5].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        }
        // DH-1300 — the material-layer slot. Cleared to kMaterialLayerNone (0xFFFFFFFF): sky, and every
        // instance without layer parameters, reads "none" and keeps the legacy material model.
        pass.colorAttachments[7].texture = gbs.gbufferMaterialLayer
        pass.colorAttachments[7].loadAction = .clear
        pass.colorAttachments[7].storeAction = materialLayerTargetIsRead ? .store : .dontCare
        pass.colorAttachments[7].clearColor = MTLClearColor(red: Double(UInt32.max), green: 0, blue: 0, alpha: 0)
        attachVisBufferTarget(pass)   // Signack S3: the memoryless triangle-id attachment (color 6)
        pass.depthAttachment.texture = gbs.depthTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .store
        pass.depthAttachment.clearDepth = 1.0

        // Signack S3 — opted-in meshes are drawn by the visibility buffer at the end of the pass;
        // S4 — their sub-pixel clusters are rasterised in software first, ahead of the pass.
        let cullClip = cullVolume(gbs.gbufferCullVP)   // DH-0534
        let (visDraws, deferred) = collectVisBufferDraws(extended: extended, cullClip: cullClip)
        let soft = encodeSoftRaster(cb, visDraws, extended: extended)

        beginLeafPassCounts(pass)   // DH-2116
        guard let enc = timedRenderEncoder(cb, pass, "gbuffer") else { return }
        enc.label = "Illuminatorama.gbuffer"
        enc.setRenderPipelineState(basePipe)
        enc.setDepthStencilState(gbs.depthState)
        enc.setFrontFacing(.counterClockwise)
        // Cull mode is a PER-MESH decision here (a two-sided mesh draws `.none`),
        // so it is set inside the draw loop below and deliberately NOT set
        // pass-wide: a pass-wide `.back` is immediately re-issued by the first
        // group, and re-issuing the same value per group is exactly what Metal's
        // validation layer reports as `redundant setCullMode.` /
        // `previous setCullMode was unused.`. Those are severity-2 warnings, but
        // under the debug layer's assert warning mode (Xcode's GPU frame capture
        // / break-on-validation) `_MTLMessageContextEnd…OrAbort` takes the ABORT
        // arm — so a redundant state set is a crash, not a log line. Track the
        // last value and set only on a change, exactly as the shadow passes do.
        // Metal's own default is `.none`, and every drawn group states its cull
        // explicitly, so dropping the pass-wide set changes no pixels.
        var cull: MTLCullMode? = nil

        // Phase 4.0/4.1 — bind the per-material texture atlases once for the
        // whole G-buffer pass. Per-instance slice indices select the slice
        // within each atlas (`< 0` → no sampling, fall back to the per-
        // instance scalar/colour). albedoAtlas is sRGB; nonColorAtlas is
        // linear so metallic/roughness round-trip exactly.
        enc.setFragmentTexture(albedoAtlas.texture, index: 0)
        enc.setFragmentTexture(nonColorAtlas.texture, index: 1)
        // Phase 4.25 (issue #60 item 5) — per-slice UV-scale tables that let the
        // shader tile letterboxed (aspect-preserved) non-square textures at
        // their true aspect. `float2` per slice; indexed by the instance's slice
        // id. Fragment buffer(2) is the instance buffer (set per group below),
        // (4) is unused by the fragment stage — these live at (3)/(5) to match
        // `illumi_fs`'s signature.
        enc.setFragmentBuffer(albedoAtlas.uvScaleBuffer, offset: 0, index: 3)
        enc.setFragmentBuffer(nonColorAtlas.uvScaleBuffer, offset: 0, index: 5)
        // S2.5 — per-slice mean tables (μ for the variance-preserving hex blend). Pass-wide
        // like the UV-scale tables; fragment (7)/(8) are otherwise unused by this pass, and
        // (6) is the superquadric param buffer set per-group below.
        enc.setFragmentBuffer(albedoAtlas.sliceMeanBuffer, offset: 0, index: 7)
        enc.setFragmentBuffer(nonColorAtlas.sliceMeanBuffer, offset: 0, index: 8)
        // Phase 7 — bind the per-frame uniforms to the FRAGMENT stage too (they were
        // already bound to vertex at buffer(1)) so `illumi_fs` can read
        // `antiTilingStrength`. Pass-wide (constant across the draw loop).
        enc.setFragmentBuffer(frameUniformBuffer, offset: 0, index: 1)
        // Phase 4.12 — instanced draws via the recipe built in
        // `uploadInstances`. One draw call per mesh kind, with the
        // current/previous instance buffer offsets pointed at the start
        // of that group's contiguous slice. The vertex shader's
        // `instances[iid]` indexing then walks the slice naturally.
        // Killed the prior per-instance inner loop — FloatingFlowers+
        // drops from ~1500 draw calls per frame to ~10.
        let instStride = MemoryLayout<IlluminatoramaInstance>.stride
        // Issue #65 — map each deforming GPU-mesh kind to its prev-position side
        // buffer so those groups can draw with the kUsePrevVerts pipeline. Built
        // once per pass (gpuRepackTasks is tiny — one entry per registered mesh).
        var prevPosByKind: [MeshKind: MTLBuffer] = [:]
        for task in fxs.gpuRepackTasks where !task.direct { prevPosByKind[task.kind] = task.prevPositionBuffer }
        // Track which pipeline is bound to avoid redundant state switches when the
        // groups are all ordinary meshes (the common case).
        var prevVertsBound = false
        var interiorBound = false
        var cutoutBound = false   // DH-1487
        var octaBound = false     // DH-1973
        let variants = Self.surfaceVariantsEnabled && !extended && plain == nil   // DH-2015
        var solidPipe = basePipe
        var substrateBiased = false
        // The kind sets this loop consults, probed by each group's kind hash (`KindProbe`): a set or dictionary
        // probe hashed the group's kind string, several times a group, every frame.
        let kindHashes = meshGroupKindHashes()
        let skipKinds = KindProbe(gbs.impostorMeshKinds.union(rts.rtProxyMeshKinds).union(shadowOnlyMeshKinds))
        let substrateKinds = KindProbe(substrateMeshKinds)
        let interiorMapped = interiorMappedMeshKinds
        let interiorKinds = KindProbe(interiorMapped.keys), prevPosKinds = KindProbe(prevPosByKind.keys)
        // DH-1989 — the leaf depth prepass: every cutout group this loop will draw with the cutout pipeline, drawn
        // first with the cutout test alone, so the material below runs for the winning layer only.
        var leafPrepassed = false
        let onceDrawnLeaves = KindProbe(Self.leafPrepassSkippedKinds.union(gbs.leafPassChoice.once))   // DH-2116
        var leafOnceBound = false
        func encodeLeafPrepass() {
        if Self.leafDepthPrepassEnabled, leafCutoutEnabled, leafCutoutGBufferPipeline(extended: extended) != nil,
           let pre = leafPrepassPipeline(extended: extended), leafPrepassEqualDepthState() != nil {
            for (gi, group) in gbs.meshGroups.enumerated() {
                if !deferred.isEmpty, deferred.contains(gi) { continue }
                let kindHash = kindHashes[gi]
                if !skipKinds.isEmpty, skipKinds.contains(group.kind, hash: kindHash) { continue }
                guard let mesh = groupMesh(gi, group), mesh.leafCutout, mesh.octahedralImpostor == nil, !mesh.tracedOnly else { continue }
                if !interiorKinds.isEmpty, interiorKinds.contains(group.kind, hash: kindHash) { continue }
                if !prevPosKinds.isEmpty, prevPosKinds.contains(group.kind, hash: kindHash) { continue }
                if !cameraHiddenKinds.isEmpty, cameraHiddenKinds.contains(group.kind) { continue }
                if let cullClip, gi < gbs.meshGroupCullBounds.count, cullClip.excludes(gbs.meshGroupCullBounds[gi]) { continue }
                if !onceDrawnLeaves.isEmpty, onceDrawnLeaves.contains(group.kind, hash: kindHash) { continue }
                if !leafPrepassed { enc.setRenderPipelineState(pre); leafPrepassed = true }
                let want: MTLCullMode = mesh.doubleSided ? .none : .back
                if cull != want { cull = want; enc.setCullMode(want) }
                enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
                enc.setVertexBuffer(frameUniformBuffer, offset: 0, index: 1)
                countLeaves(enc, pass, group.kind, mesh, instances: group.count)
                let off = instStride * group.start
                for run in visibleInstanceRuns(group, mesh, cullClip) ?? [(0, group.count)] {
                    let runOff = off + instStride * run.first
                    let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: runOff)
                    enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
                    let prev = mesh.instanceBinding(ring: previousInstanceBuffer, groupOffset: runOff)
                    enc.setVertexBuffer(prev.buffer, offset: prev.offset, index: 4)
                    enc.drawMesh(mesh, instanceCount: run.count, withSoft: !vbs.soft.dropForTest)
                }
            }
            endLeafCount(enc, pass)
            if leafPrepassed {   // back to the state the material loop believes is bound
                enc.setRenderPipelineState(basePipe)
                prevVertsBound = false; interiorBound = false; cutoutBound = false; octaBound = false
                solidPipe = basePipe
            }
        }
        }
        var leafDepthBound = 0   // 0 the pass's own, 1 a prepassed leaf, 2 a leaf drawn once beside prepassed ones
        let plainLeaves = leafPrepassPlain(extended: extended)   // DH-2014
        var plainLeafBound = false
        // DH-1989 — SOLID geometry first, then cutout leaves, then stand-in cards. A fragment that may discard
        // is tested only against the depth already written when it is drawn (the tile's hidden-surface removal
        // cannot defer it), so drawn before the house and the ground it shaded everything they later covered.
        let phases = Self.punchThroughDrawsLast ? 3 : 1
        var laterPhases = (leaves: false, cards: false)      // seen by the solid walk: a scene with neither is walked once
        for phase in 0..<phases {
        if phase == 1, !laterPhases.leaves { continue }      // (the prepass draws the same leaves)
        if phase == 2, !laterPhases.cards { continue }
        if phase == 1 || phases == 1 { encodeLeafPrepass() }
        for (gi, group) in gbs.meshGroups.enumerated() {
            if !deferred.isEmpty, deferred.contains(gi) { continue }   // the visibility buffer draws it (culled above)
            let kindHash = kindHashes[gi]
            // Superquadric impostor box kinds are drawn by the impostor pipeline
            // below; RT-proxy kinds exist only in the TLAS; shadow-only kinds are
            // lighting occluders that draw solely into the shadow maps. All skipped here.
            if !skipKinds.isEmpty, skipKinds.contains(group.kind, hash: kindHash) { continue }
            guard let mesh = groupMesh(gi, group) else { continue }
            if phases > 1 {
                let p = mesh.octahedralImpostor != nil ? 2 : (mesh.leafCutout && leafCutoutEnabled ? 1 : 0)
                if phase == 0, p != 0 { if p == 1 { laterPhases.leaves = true } else { laterPhases.cards = true } }
                if p != phase { continue }
            }
            if shouldCull(gi, group, mesh, cullClip, drawn: \.gbufferDrawn, culled: \.gbufferCulled) { continue }
            // Two-sided meshes (open / dynamic MC fluid surfaces) render cull
            // `.none` so they don't go hollow when their back side faces the
            // camera; the fragment shader flips the normal for back faces.
            let want: MTLCullMode = mesh.doubleSided ? .none : .back
            if cull != want { cull = want; enc.setCullMode(want) }
            // The substrate takes a depth-buffer bias so a millimetre of lift on top of it keeps
            // winning at any distance (see `substrateMeshKinds`). Tracked like `cull` — one
            // state change per run of groups, not per group.
            let wantBias = !substrateKinds.isEmpty && substrateKinds.contains(group.kind, hash: kindHash)
            if wantBias != substrateBiased {
                substrateBiased = wantBias
                enc.setDepthBias(wantBias ? substrateDepthBias : 0, slopeScale: 0, clamp: 0)
            }
            let off = instStride * group.start
            // Issue #65 — deforming GPU meshes draw with the kUsePrevVerts pipeline
            // and bind their per-vertex prev positions at buffer(5); every other
            // group uses the base pipeline (which declares no buffer(5)).
            let prevPos = !prevPosKinds.isEmpty && prevPosKinds.contains(group.kind, hash: kindHash)
                ? prevPosByKind[group.kind] : nil
            // Interior-mapped kinds (opt-in): their own pipeline + params at fragment buffer(9).
            if !interiorKinds.isEmpty, interiorKinds.contains(group.kind, hash: kindHash),
               let imap = interiorMapped[group.kind], prevPos == nil,
               let ip = interiorGBufferPipeline(extended: extended) {
                if !interiorBound || octaBound { enc.setRenderPipelineState(ip) }
                interiorBound = true
                octaBound = false
                prevVertsBound = false
                cutoutBound = false
                var gpu = imap.gpu
                enc.setFragmentBytes(&gpu, length: MemoryLayout<IlluminatoramaInteriorMapping.GPU>.stride, index: 9)
            } else if prevPos != nil {
                if !prevVertsBound || interiorBound || cutoutBound || octaBound { enc.setRenderPipelineState(prevPipe) }
                prevVertsBound = true
                octaBound = false
                interiorBound = false
                cutoutBound = false
            } else if let oi = mesh.octahedralImpostor, prevPos == nil, let op = octaGBufferPipeline(extended: extended) {
                if !octaBound { enc.setRenderPipelineState(op) }   // DH-1973
                octaBound = true
                prevVertsBound = false
                interiorBound = false
                cutoutBound = false
                Self.bindOctaImpostor(oi, enc)
            } else if mesh.leafCutout, leafCutoutEnabled, let cp = leafCutoutGBufferPipeline(extended: extended) {
                // DH-1989 — a prepassed leaf already owns its pixel's depth: it draws with the ORDINARY fragment (no
                // discard, so the tile can defer it) under `equal`, and exactly the winning layer runs the material.
                let once = !leafPrepassed || (!onceDrawnLeaves.isEmpty && onceDrawnLeaves.contains(group.kind, hash: kindHash))
                let slim = !once && plainLeaves != nil && mesh.plainSurface && gbs.surfaceVariants.tags(of: mesh)?.isEmpty == true ? plainLeaves : nil
                if !cutoutBound || octaBound || plainLeafBound != (slim != nil) || leafOnceBound != once {
                    enc.setRenderPipelineState(slim ?? (once ? cp : basePipe))   // DH-1487
                    leafOnceBound = once
                    plainLeafBound = slim != nil
                }
                cutoutBound = true
                octaBound = false
                prevVertsBound = false
                interiorBound = false
            } else {
                // DH-2015 — the smallest fragment that has every part this group uses.
                let want = (variants ? surfaceVariant(surfaceFeatures(of: group, mesh)) : nil) ?? basePipe
                if prevVertsBound || interiorBound || cutoutBound || octaBound || want !== solidPipe {
                    enc.setRenderPipelineState(want)
                    solidPipe = want
                    prevVertsBound = false
                    interiorBound = false
                    cutoutBound = false
                    octaBound = false
                }
            }
            // DH-1989 — a prepassed leaf group already owns its depth: test `equal` so only the winning layer shades.
            let leafDepth = !cutoutBound || prevPos != nil ? 0 : (!leafOnceBound ? 1 : (onceDrawnLeaves.isEmpty ? 0 : 2))
            if leafDepth != leafDepthBound {
                leafDepthBound = leafDepth
                enc.setDepthStencilState(leafDepth == 1 ? leafPrepassEqualDepthState() : leafDepth == 2 ? leafOnceDepthState() : gbs.depthState)
            }
            enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            enc.setVertexBuffer(frameUniformBuffer, offset: 0, index: 1)
            // Issue #65 — per-vertex previous positions for the deforming-mesh
            // motion vector. Only the kUsePrevVerts pipeline reads buffer(5).
            if let prevPos { enc.setVertexBuffer(prevPos, offset: 0, index: 5) }
            // Per-instance culling (+InstanceCull): the runs of this group the camera can see, each
            // drawn with the ring bound at its first record; nil = the whole group in one draw.
            let runs = visibleInstanceRuns(group, mesh, cullClip) ?? [(0, group.count)]
            let counting = cutoutBound && leafOnceBound
            if counting { countLeaves(enc, pass, group.kind, mesh, instances: group.count) }
            defer { if counting { endLeafCount(enc, pass) } }
            for run in runs {
                let runOff = off + instStride * run.first
                let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: runOff)
                enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
                enc.setFragmentBuffer(inst.buffer, offset: inst.offset, index: 2)
                // DH-1300 — the run's first record in the ring, so the material-layer slot is global (the
                // lighting / RT kernels read the ring from 0); a GPU-compacted batch is not in the ring.
                var layerSlotBase: UInt32 = inst.buffer === currentInstanceBuffer ? UInt32(inst.offset / instStride) : UInt32.max
                enc.setFragmentBytes(&layerSlotBase, length: 4, index: 10)
                // Phase 2.7 — previous-frame instances at buffer(4) for the
                // motion-vector reconstruction. Same per-group offset as
                // current — the ping-pong buffers share the grouped layout
                // because the host's `instances` order is stable across
                // frames for a static scene topology.
                let prev = mesh.instanceBinding(ring: previousInstanceBuffer, groupOffset: runOff)   // S6: same records
                enc.setVertexBuffer(prev.buffer, offset: prev.offset, index: 4)
                if octaBound { enc.setFragmentBuffer(prev.buffer, offset: prev.offset, index: 4) }   // DH-1973 velocity
                enc.drawMesh(mesh, instanceCount: run.count, withSoft: !vbs.soft.dropForTest)
            }
        }

        // ── Perfect analytic superquadric impostors ───────────────────────────
        // Drawn into the SAME G-buffer pass with the impostor pipeline: each
        // instance's [-1,1] bounding-box mesh is rasterized (BACK faces — cull
        // `.front` — so the primitive survives the camera entering the box), and
        // the fragment ray-traces the analytic surface, writing the G-buffer +
        // analytic depth + analytic motion vectors. The param buffer is bound at
        // the same per-group offset as the instance buffer (grouped-order aligned).
        }   // phase
        if leafDepthBound != 0 { enc.setDepthStencilState(gbs.depthState) }
        if substrateBiased { substrateBiased = false; enc.setDepthBias(0, slopeScale: 0, clamp: 0) }

        if let sqPipe = gbs.superquadricImpostorPipeline, !gbs.impostorMeshKinds.isEmpty {
            enc.setRenderPipelineState(sqPipe)
            if cull != .front { cull = .front; enc.setCullMode(.front) }
            let pStride = MemoryLayout<IlluminatoramaInstance.SuperquadricParam>.stride
            for group in gbs.meshGroups where gbs.impostorMeshKinds.contains(group.kind) {
                guard let mesh = meshes[group.kind] else { continue }
                let off  = instStride * group.start
                let poff = pStride * group.start
                enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
                enc.setVertexBuffer(frameUniformBuffer, offset: 0, index: 1)
                enc.setVertexBuffer(currentInstanceBuffer, offset: off, index: 2)
                enc.setFragmentBuffer(frameUniformBuffer, offset: 0, index: 1)
                enc.setFragmentBuffer(currentInstanceBuffer, offset: off, index: 2)
                enc.setFragmentBuffer(previousInstanceBuffer, offset: off, index: 4)
                enc.setFragmentBuffer(superquadricParamBuffer, offset: poff, index: 6)
                var layerSlotBase = UInt32(group.start)   // DH-1300 — the group's first ring record
                enc.setFragmentBytes(&layerSlotBase, length: 4, index: 10)
                enc.drawMesh(mesh, instanceCount: group.count)
            }
        }
        // Signack S3 — the deferred meshes, last: ids against everything above, then the resolve.
        encodeVisBuffer(enc, visDraws, extended: extended, cull: cull, soft: soft)
        enc.endEncoding()
    }

    /// The groups the visibility buffer draws this frame (Signack S3), decided BEFORE the pass so the
    /// software rasterizer (S4) can run ahead of it. Culling is decided here for them (and counted
    /// once); `deferred` holds every group index this claimed, culled or not.
    private func collectVisBufferDraws(extended: Bool, cullClip: IlluminatoramaClipVolume?)
        -> ([VisBufferDeferredDraw], Set<Int>) {
        guard visBufferActive(extended: extended) else { return ([], []) }
        var draws: [VisBufferDeferredDraw] = [], claimed = Set<Int>()
        for (gi, group) in gbs.meshGroups.enumerated() where draws.count < VisBufferState.maxDraws {
            if gbs.impostorMeshKinds.contains(group.kind) || rts.rtProxyMeshKinds.contains(group.kind)
                || shadowOnlyMeshKinds.contains(group.kind) { continue }
            guard let mesh = meshes[group.kind], defersToVisBuffer(mesh, kind: group.kind, count: group.count) else { continue }
            claimed.insert(gi)
            if shouldCull(gi, group, mesh, cullClip, drawn: \.gbufferDrawn, culled: \.gbufferCulled) { continue }
            draws.append(VisBufferDeferredDraw(group: group, mesh: mesh,
                bounds: gi < gbs.meshGroupCullBounds.count ? gbs.meshGroupCullBounds[gi] : .unbounded))
        }
        return (draws, claimed)
    }

    /// DH-1977 — a cap for every dispatch that names none (`VIZ_ILLUMI_TG_MAX`, diagnostic; nil = the pipeline's own).
    nonisolated(unsafe) public static var defaultThreadgroupMax: Int? = getenv("VIZ_ILLUMI_TG_MAX").flatMap { Int(String(cString: $0)) }

    /// The threadgroup `dispatch` runs `pipeline` in.
    func threadgroupSize(for pipeline: MTLComputePipelineState, maxThreadsOverride: Int? = nil) -> MTLSize {
        let tgw = pipeline.threadExecutionWidth
        // Default = the full threadgroup (max occupancy by thread count). For
        // register-heavy kernels (RT) a SMALLER group can run faster — more
        // threadgroups resident per core. `maxThreadsOverride` lets a specific
        // pass cap the total threads (#60 task 4 occupancy tuning).
        let cap = pipeline.maxTotalThreadsPerThreadgroup
        let total = max(tgw, min(cap, maxThreadsOverride ?? Self.defaultThreadgroupMax ?? cap))
        let tgh = max(1, total / tgw)
        return MTLSize(width: tgw, height: tgh, depth: 1)
    }

    func dispatch(_ enc: MTLComputeCommandEncoder,
                          pipeline: MTLComputePipelineState,
                          width: Int, height: Int,
                          maxThreadsOverride: Int? = nil) {
        let threadgroup = threadgroupSize(for: pipeline, maxThreadsOverride: maxThreadsOverride)
        let tgw = threadgroup.width, tgh = threadgroup.height
        let groups = MTLSize(
            width:  (width  + tgw - 1) / tgw,
            height: (height + tgh - 1) / tgh,
            depth: 1
        )
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threadgroup)
    }

    /// 3D dispatch covering (faceSize × faceSize × 6) for cubemap-baking
    /// kernels that take `[[thread_position_in_grid]]` as `uint3` and use
    /// `gid.z` as the face index. Threadgroups are 8×8×1 — depth=1 because
    /// faces don't share state and that keeps the threadgroup tile small
    /// enough to fit on every device.
    func dispatchCubeFaces(_ enc: MTLComputeCommandEncoder,
                                   pipeline: MTLComputePipelineState,
                                   faceSize: Int) {
        let tg = MTLSize(width: 8, height: 8, depth: 1)
        let groups = MTLSize(
            width:  (faceSize + tg.width - 1)  / tg.width,
            height: (faceSize + tg.height - 1) / tg.height,
            depth:  6
        )
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }
}

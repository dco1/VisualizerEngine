import Metal
import simd

// SAME-FRAME OCCLUDER DEPTH (Daydream DH-1977)
// ===========================================
//
// Hi-Z occlusion culling against LAST frame's depth (Daydream DH-1466) is only sound while the camera
// and the scene hold still, so it is off whenever anything moves — which is when a frame's cost matters.
// From inside a house that left every tree and planting in the yard drawn behind the walls: ~3 ms of a
// 27 ms interior frame on 4000 Sunset, with almost none of it in the picture.
//
// `encodeOccluderDepth` gives the host THIS frame's occluders instead: the groups of the kinds it names,
// drawn depth-only through this frame's (unjittered) camera with the shadow stage — the same vertex
// transform, the same cull rule and the same skips as the G-buffer pass — into a depth texture the size
// of the G-buffer's. The host names kinds that are opaque and do not deform (a house's walls and slabs);
// what it gets back is depth the G-buffer pass WILL write, so anything behind it cannot be in the picture,
// whatever the camera did since the last frame. Sub-pixel TAA jitter is the consumer's to cover (Signack
// dilates each tested footprint by two pixels).
//
// Skipped, so the depth is never nearer than the G-buffer's: kinds hidden from the camera, shadow-only,
// RT-proxy and impostor kinds, substrate kinds (depth-biased in the G-buffer), cutout / impostor /
// interior-mapped / GPU-deformed / indirect-drawn / visibility-buffer meshes.
extension IlluminatoramaRenderer {

    /// Encode the occluder depth for this frame (call from `onEncodeFrameCompute`). Returns the depth and the
    /// view-projection it was drawn with, or nil when there is nothing to draw it from.
    public func encodeOccluderDepth(_ cb: MTLCommandBuffer, kinds: Set<MeshKind>)
        -> (depth: MTLTexture, viewProjection: simd_float4x4)? {
        guard !kinds.isEmpty, let pipeline = shd.shadowPipeline, let size = gbs.depthTexture else { return nil }
        if kLighting.occluderDepth?.width != size.width || kLighting.occluderDepth?.height != size.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: size.width,
                                                             height: size.height, mipmapped: false)
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            kLighting.occluderDepth = device.makeTexture(descriptor: d)
            kLighting.occluderDepth?.label = "Illuminatorama.occluderDepth"
        }
        guard let target = kLighting.occluderDepth else { return nil }
        let pass = MTLRenderPassDescriptor()
        pass.depthAttachment.texture = target
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .store
        pass.depthAttachment.clearDepth = 1.0
        guard let enc = timedRenderEncoder(cb, pass, "occluderDepth") else { return nil }
        enc.label = "Illuminatorama.occluderDepth"
        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(gbs.depthState)
        enc.setFrontFacing(.counterClockwise)
        var vp = camera.projectionMatrix * camera.viewMatrix
        enc.setVertexBytes(&vp, length: MemoryLayout<simd_float4x4>.stride, index: 3)
        var clock = SIMD4<Float>(time, treeWindStrength, treeWindHeading, fieldSinkProgress)
        enc.setVertexBytes(&clock, length: MemoryLayout<SIMD4<Float>>.stride, index: 4)
        let clip = cullVolume(vp)
        let skip = gbs.impostorMeshKinds.union(rts.rtProxyMeshKinds).union(shadowOnlyMeshKinds)
            .union(substrateMeshKinds).union(cameraHiddenKinds).union(interiorMappedMeshKinds.keys)
            .union(fxs.gpuRepackTasks.map(\.kind))
        let instStride = MemoryLayout<IlluminatoramaInstance>.stride
        var cull: MTLCullMode? = nil
        var drawn = 0
        for (gi, group) in gbs.meshGroups.enumerated() where kinds.contains(group.kind) && !skip.contains(group.kind) {
            guard let mesh = groupMesh(gi, group), !mesh.tracedOnly, !mesh.leafCutout,
                  mesh.octahedralImpostor == nil, mesh.indirectDrawBuffer == nil,
                  !defersToVisBuffer(mesh, kind: group.kind, count: group.count) else { continue }
            if let clip, gi < gbs.meshGroupCullBounds.count, clip.excludes(gbs.meshGroupCullBounds[gi]) { continue }
            let want: MTLCullMode = mesh.doubleSided ? .none : .back   // the G-buffer pass's rule
            if cull != want { cull = want; enc.setCullMode(want) }
            enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: instStride * group.start)
            enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
            enc.drawMesh(mesh, instanceCount: group.count)
            drawn += 1
        }
        enc.endEncoding()
        kLighting.occluderGroupsDrawn = drawn
        return (target, vp)
    }

    /// Groups the last `encodeOccluderDepth` drew (census).
    public var occluderGroupsDrawn: Int { kLighting.occluderGroupsDrawn }
}

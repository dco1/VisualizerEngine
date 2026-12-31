import Foundation
import Metal

/// **The gaps of a slatted fence are drawn by the share of the pixel they fill** (Daydream DH-2151).
///
/// The live canvas looks once through the middle of each pixel. A 12 mm gap ten metres off is a little under one pixel tall, so the
/// look goes through it for a stretch, then misses it for a stretch: a line of light becomes a row of dashes, and no smoothing of the
/// finished picture can tell where the missed stretches ran. A mesh that says `thinGaps` is therefore drawn once more, positions
/// only, with four looks a pixel (tile memory; only their average is kept), and `illumiSpatialAA` mixes the thing and what is
/// behind it by that share.
extension IlluminatoramaRenderer {
    /// Bench lever; off: `VIZ_ILLUMI_NO_THIN_COVERAGE=1`.
    nonisolated(unsafe) public static var thinCoverageEnabled = getenv("VIZ_ILLUMI_NO_THIN_COVERAGE") == nil

    /// The coverage picture of this frame's slatted things, or nil when none is in view.
    func encodeThinCoverage(_ cb: MTLCommandBuffer) -> MTLTexture? {
        guard Self.thinCoverageEnabled, spatialAntiAliasing, !taaEnabled else { return nil }
        let clip = cullVolume(gbs.gbufferCullVP)
        var drawn: [(MeshDrawGroup, IlluminatoramaMesh)] = []
        for (gi, group) in gbs.meshGroups.enumerated() {
            guard let mesh = groupMesh(gi, group), mesh.thinGaps, !mesh.tracedOnly else { continue }
            if cameraHiddenKinds.contains(group.kind) || shadowOnlyMeshKinds.contains(group.kind) { continue }
            if let clip, gi < gbs.meshGroupCullBounds.count, clip.excludes(gbs.meshGroupCullBounds[gi]) { continue }
            drawn.append((group, mesh))
        }
        guard !drawn.isEmpty, let pipeline = thinCoverage.pipeline(engine),
              let (samples, out) = thinCoverage.targets(device, width: gbs.depthTexture.width, height: gbs.depthTexture.height) else { return nil }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = samples
        pass.colorAttachments[0].resolveTexture = out
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .multisampleResolve
        guard let enc = timedRenderEncoder(cb, pass, "thinCoverage") else { return nil }
        enc.label = "Illuminatorama.thinCoverage"
        enc.setRenderPipelineState(pipeline)
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.back)
        enc.setFragmentTexture(gbs.depthTexture, index: 0)
        enc.setVertexBuffer(frameUniformBuffer, offset: 0, index: 1)
        let stride = MemoryLayout<IlluminatoramaInstance>.stride
        for (group, mesh) in drawn {
            enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            let now = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: stride * group.start)
            enc.setVertexBuffer(now.buffer, offset: now.offset, index: 2)
            let before = mesh.instanceBinding(ring: previousInstanceBuffer, groupOffset: stride * group.start)
            enc.setVertexBuffer(before.buffer, offset: before.offset, index: 4)
            enc.drawMesh(mesh, instanceCount: group.count)
        }
        enc.endEncoding()
        return out
    }
}

/// What the coverage pass keeps: its pipeline and its two targets.
@MainActor
final class IlluminatoramaThinCoverage {
    private var built: MTLRenderPipelineState?, failed = false
    private var samples: MTLTexture?, out: MTLTexture?

    func pipeline(_ engine: SimEngine) -> MTLRenderPipelineState? {
        if let built { return built }
        guard !failed, let library = engine.library else { return nil }
        let d = MTLRenderPipelineDescriptor(), constants = MTLFunctionConstantValues()
        d.label = "Illuminatorama.thinCoverage"
        var no = false
        constants.setConstantValue(&no, type: .bool, index: 10)
        d.vertexFunction = try? library.makeFunction(name: "illumi_vs", constantValues: constants)
        d.fragmentFunction = library.makeFunction(name: "illumi_thin_coverage_fs")
        d.colorAttachments[0].pixelFormat = .rg16Float
        d.rasterSampleCount = 4
        built = d.vertexFunction == nil || d.fragmentFunction == nil ? nil : try? engine.device.makeRenderPipelineState(descriptor: d)
        failed = built == nil
        return built
    }

    func targets(_ device: MTLDevice, width: Int, height: Int) -> (MTLTexture, MTLTexture)? {
        if let samples, let out, out.width == width, out.height == height { return (samples, out) }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: width, height: height, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]; d.storageMode = .private
        out = device.makeTexture(descriptor: d)
        d.textureType = .type2DMultisample; d.sampleCount = 4; d.usage = .renderTarget; d.storageMode = .memoryless
        samples = device.makeTexture(descriptor: d)
        guard let samples, let out else { return nil }
        out.label = "Illuminatorama.thinCoverage"
        return (samples, out)
    }
}

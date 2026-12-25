import Metal

/// Daydream DH-1973 — the octahedral impostor's G-buffer pipelines and its per-draw bindings
/// (see `IlluminatoramaOctahedralImpostor`).
extension IlluminatoramaRenderer {

    /// The impostor's G-buffer pipeline for this lane (built once; nil if it fails to compile — the
    /// mesh's card then draws through the ordinary pipeline as nothing useful, so a host should not
    /// set `octahedralImpostor` without checking `octaImpostorAvailable`).
    func octaGBufferPipeline(extended: Bool) -> MTLRenderPipelineState? {
        if let p = extended ? gbs.gbufferPipelineOctaExt : gbs.gbufferPipelineOcta { return p }
        guard !gbs.gbufferPipelineOctaFailed, let library = engine.library else { return nil }
        let d = MTLRenderPipelineDescriptor()
        d.label = extended ? "Illuminatorama.gbuffer.octaImpostor.ext" : "Illuminatorama.gbuffer.octaImpostor"
        do {
            d.vertexFunction = library.makeFunction(name: "illumi_octa_vs")
            let c = MTLFunctionConstantValues()
            var ext = extended, off = false
            c.setConstantValue(&ext, type: .bool, index: 11)
            c.setConstantValue(&off, type: .bool, index: 12)
            c.setConstantValue(&off, type: .bool, index: 13)
            // DH-2014 — a stand-in has no uv, tangent or skin tag: the slim fragment draws the same pixels.
            var plain = true
            if !extended && Self.plainLeavesEnabled { c.setConstantValue(&plain, type: .bool, index: 14) }
            d.fragmentFunction = try library.makeFunction(name: "illumi_octa_fs", constantValues: c)
        } catch {
            Self.log.error("octahedral impostor G-buffer: compile failed: \(error.localizedDescription)")
            gbs.gbufferPipelineOctaFailed = true
            return nil
        }
        guard d.vertexFunction != nil else { gbs.gbufferPipelineOctaFailed = true; return nil }
        d.colorAttachments[0].pixelFormat = .rgba16Float
        d.colorAttachments[1].pixelFormat = .rgba16Float
        d.colorAttachments[2].pixelFormat = gbufferEmissionFormat
        d.colorAttachments[3].pixelFormat = .rg16Float
        d.colorAttachments[4].pixelFormat = gbufferBitfieldFormat
        d.colorAttachments[7].pixelFormat = gbufferBitfieldFormat
        if extended { d.colorAttachments[5].pixelFormat = .rgba16Float }
        d.depthAttachmentPixelFormat = .depth32Float
        Self.declareVisBufferAttachment(d, device: device)
        do {
            let p = try device.makeRenderPipelineState(descriptor: d)
            if extended { gbs.gbufferPipelineOctaExt = p } else { gbs.gbufferPipelineOcta = p }
            return p
        } catch {
            Self.log.error("octahedral impostor G-buffer: pipeline failed: \(error.localizedDescription)")
            gbs.gbufferPipelineOctaFailed = true
            return nil
        }
    }

    /// Whether this renderer can draw octahedral impostors (both lanes' G-buffer stages and the
    /// shadow stage compiled).
    public var octaImpostorAvailable: Bool {
        octaGBufferPipeline(extended: false) != nil && octaGBufferPipeline(extended: true) != nil
            && shd.shadowPipelineOcta != nil
    }

    /// Bind one impostor's parameters, cards and atlases for the stages that read them.
    static func bindOctaImpostor(_ oi: IlluminatoramaOctahedralImpostor, _ enc: MTLRenderCommandEncoder) {
        var p = oi.params
        enc.setVertexBytes(&p, length: MemoryLayout<IlluminatoramaOctahedralImpostor.Params>.stride, index: 11)
        enc.setVertexBuffer(oi.polygons, offset: 0, index: 12)
        enc.setFragmentBytes(&p, length: MemoryLayout<IlluminatoramaOctahedralImpostor.Params>.stride, index: 11)
        enc.setFragmentTexture(oi.albedo, index: 6)
        enc.setFragmentTexture(oi.normalDepth, index: 7)
    }
}

extension IlluminatoramaRenderer {
    /// DH-1989 — an octahedral impostor's SUN shadow samples the one frame nearest the sun instead of blending
    /// three (default off; a host turns it on for a live canvas). The camera's draw always blends.
    nonisolated(unsafe) public static var octaSunShadowNearestFrame = false
}

import Foundation
import Metal

/// The leaf DEPTH PREPASS (Daydream DH-1989).
///
/// A cutout leaf card defeats the tile's hidden-surface removal: the fragment must run to learn whether it
/// is leaf or hole, so the full material ran for every layer of a crown that passed the depth test at the
/// moment it was drawn. With the prepass on, the G-buffer pass first draws every leaf-cutout group with a
/// fragment that only tests the cutout (no colour written), then draws them again with the ORDINARY fragment
/// under `equal`: no discard, so the tile defers it, and only the layer that owns the pixel runs the material.
/// Measured against the alternatives: keeping the discard in the second draw (`lessEqual`) saved 1 ms where
/// this saves 2.5; one pipeline for both draws (a flag in the cutout fragment) COST 2.3 ms, its vertex stage
/// carrying every varying twice.
extension IlluminatoramaRenderer {
    /// Host lever. Env `ILLUMINATORAMA_LEAF_PREPASS=0` / `=1` overrides the default either way.
    nonisolated(unsafe) public static var leafDepthPrepassEnabled: Bool = {
        guard let v = getenv("ILLUMINATORAMA_LEAF_PREPASS") else { return false }
        return String(cString: v) != "0"
    }()

    /// Bench lever: leaves drawn once although the prepass is on, whatever +LeafPassChoice says.
    nonisolated(unsafe) public static var leafPrepassSkippedKinds: Set<MeshKind> = []

    /// Daydream DH-2014 — a prepassed leaf whose mesh is `plainSurface` runs the slim fragment. Env
    /// `ILLUMINATORAMA_PLAIN_LEAVES=0` turns it off.
    nonisolated(unsafe) public static var plainLeavesEnabled =
        getenv("ILLUMINATORAMA_PLAIN_LEAVES").map { String(cString: $0) != "0" } ?? true
    func leafPrepassPlain(extended: Bool) -> MTLRenderPipelineState? {
        Self.plainLeavesEnabled && !extended ? plainGBufferPipelines()?.base : nil
    }

    /// Draw order in the G-buffer pass: solid groups, then cutout leaves, then stand-in cards (DH-1989).
    /// Env `ILLUMINATORAMA_PUNCH_THROUGH_LAST=0` restores registration order.
    nonisolated(unsafe) public static var punchThroughDrawsLast: Bool = {
        guard let v = getenv("ILLUMINATORAMA_PUNCH_THROUGH_LAST") else { return true }
        return String(cString: v) != "0"
    }()

    /// The depth-only pipeline for this lane (built once; nil if it fails to compile: no prepass then).
    func leafPrepassPipeline(extended: Bool) -> MTLRenderPipelineState? {
        if let p = extended ? gbs.leafPrepassPipelineExt : gbs.leafPrepassPipeline { return p }
        guard !gbs.leafPrepassFailed, let library = engine.library else { return nil }
        let d = MTLRenderPipelineDescriptor()
        d.label = extended ? "Illuminatorama.gbuffer.leafPrepass.ext" : "Illuminatorama.gbuffer.leafPrepass"
        let vsC = MTLFunctionConstantValues()
        var pv = false
        vsC.setConstantValue(&pv, type: .bool, index: 10)
        do {
            d.vertexFunction = try library.makeFunction(name: "illumi_vs", constantValues: vsC)
            guard let fs = library.makeFunction(name: "illumi_leaf_prepass_fs") else {
                gbs.leafPrepassFailed = true
                return nil
            }
            d.fragmentFunction = fs
        } catch {
            Self.log.error("leaf prepass: compile failed: \(error.localizedDescription)")
            gbs.leafPrepassFailed = true
            return nil
        }
        d.colorAttachments[0].pixelFormat = .rgba16Float
        d.colorAttachments[1].pixelFormat = .rgba16Float
        d.colorAttachments[2].pixelFormat = gbufferEmissionFormat
        d.colorAttachments[3].pixelFormat = .rg16Float
        d.colorAttachments[4].pixelFormat = gbufferBitfieldFormat
        d.colorAttachments[7].pixelFormat = gbufferBitfieldFormat
        if extended { d.colorAttachments[5].pixelFormat = .rgba16Float }
        for i in [0, 1, 2, 3, 4, 5, 7] { d.colorAttachments[i].writeMask = [] }
        d.depthAttachmentPixelFormat = .depth32Float
        Self.declareVisBufferAttachment(d, device: device)
        guard let p = try? device.makeRenderPipelineState(descriptor: d) else {
            gbs.leafPrepassFailed = true
            return nil
        }
        if extended { gbs.leafPrepassPipelineExt = p } else { gbs.leafPrepassPipeline = p }
        return p
    }

    /// `equal`: what a prepassed group's material draw tests with (it draws without the cutout's discard).
    func leafPrepassEqualDepthState() -> MTLDepthStencilState? {
        if let s = gbs.leafPrepassDepthState { return s }
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = .equal
        d.isDepthWriteEnabled = true
        gbs.leafPrepassDepthState = device.makeDepthStencilState(descriptor: d)
        return gbs.leafPrepassDepthState
    }
}

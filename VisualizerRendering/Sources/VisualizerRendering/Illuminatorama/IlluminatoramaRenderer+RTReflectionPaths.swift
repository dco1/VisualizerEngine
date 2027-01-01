import Foundation
import Metal

/// **Daydream DH-2183 — a reflection's light paths in the wavefront.** In a still, what a mirror or a varnish shows is lit by
/// fresh light paths started where its ray lands. Walked inside the lighting kernel they were a third of an export: that
/// kernel holds a whole G-buffer pixel's state across every ray of every path. Here the lighting kernel writes each such
/// path down instead (`ReflPathReq`: where, and what its light will be worth to the pixel), a piece of the frame at a time:
///
///     per piece:  lighting kernel  →  args  →  per chunk: init, then the path lane's own rounds  →  resolve
///
/// The paths are the same ones with the same random numbers, run by the same shading code (`illumi_path_wf_shade`).
extension IlluminatoramaRenderer {

    /// Function-constant index of `kRTReflPaths` in IlluminatoramaRTInstanced.metal.
    static let reflPathsFunctionConstantIndex = 34
    /// `kReflPathsPerPixel`, `ReflPathHead` and `ReflPathReq` (the shader `static_assert`s the sizes).
    nonisolated static let reflPathsPerPixel = 8
    nonisolated private static let reflPathHeadStride = 16, reflPathStride = 40

    final class ReflectionPathResources {
        let lightingPipeline: MTLComputePipelineState
        let args: MTLComputePipelineState, start: MTLComputePipelineState, shade: MTLComputePipelineState
        let resolve: MTLComputePipelineState
        let list: MTLBuffer, light: MTLBuffer, chunkArgs: MTLBuffer
        let piecePixels: Int, capacity: Int, chunkPaths: Int
        var chunks: Int { (capacity + chunkPaths - 1) / chunkPaths }
        var counterCleared = false

        init?(device: MTLDevice, piecePixels: Int, chunkPaths: Int, pipeline: (String, Bool) -> MTLComputePipelineState?) {
            capacity = piecePixels * IlluminatoramaRenderer.reflPathsPerPixel
            self.piecePixels = piecePixels; self.chunkPaths = chunkPaths
            func buffer(_ n: Int, _ label: String) -> MTLBuffer? {
                let b = device.makeBuffer(length: n, options: .storageModePrivate)
                b?.label = "Illuminatorama.rt.reflPaths.\(label)"
                return b
            }
            guard let l = pipeline("illumi_rt_lighting_tlas", true), let a = pipeline("illumi_refl_wf_args", false),
                  let i = pipeline("illumi_refl_wf_init", false), let s = pipeline("illumi_path_wf_shade", false),
                  let r = pipeline("illumi_refl_wf_resolve", false),
                  let list = buffer(64 + piecePixels * IlluminatoramaRenderer.reflPathHeadStride + capacity * IlluminatoramaRenderer.reflPathStride, "list"),
                  let light = buffer(capacity * 12, "light"),
                  let chunkArgs = buffer((capacity + chunkPaths - 1) / chunkPaths * 16, "args") else { return nil }
            lightingPipeline = l; args = a; start = i; shade = s; resolve = r
            self.list = list; self.light = light; self.chunkArgs = chunkArgs
        }
    }

    /// Lets go of the path lane's buffers (some 250 MB); the next still makes them again. For a host whose still is done.
    public func releasePathBuffers() {
        rts.wf = nil
        rts.reflPaths = nil
    }

    /// The reflections' path lane for this frame, or nil ⇒ the lighting kernel walks them itself. Needs this frame's path
    /// wavefront, whose buffers it borrows.
    func prepareReflectionPaths() -> ReflectionPathResources? {
        guard rtReflPathWavefront, let wf = rts.wf, wf.tilePaths > 0 else { return nil }
        // Whole rows of 8-pixel threadgroups, about 262 thousand pixels: 113 MB in all. Half as many take a tenth longer: the kernels run dry at
        // the end of every piece.
        let rows = max(8, 262_144 / max(1, width) / 8 * 8), pixels = width * rows
        if let r = rts.reflPaths, r.piecePixels == pixels, r.chunkPaths == wf.tilePaths { return r }
        rts.reflPaths = ReflectionPathResources(device: device, piecePixels: pixels, chunkPaths: wf.tilePaths) { name, lighting in
            let c = MTLFunctionConstantValues()
            var on = true
            c.setConstantValue(&on, type: .bool, index: Self.reflPathsFunctionConstantIndex)
            if lighting { c.setConstantValue(&on, type: .bool, index: Self.pathWavefrontFunctionConstantIndex) }
            return engine.pipelineCache.pipelineState(name: name, device: device, constants: c, variantKey: "reflPaths")
        }
        return rts.reflPaths
    }

    /// Walks the paths the lighting kernel wrote down for rows `firstRow ..< firstRow + rows` and adds them to the reflection.
    func encodeReflectionPaths(_ cb: MTLCommandBuffer, _ p: ReflectionPathResources, tlas: MTLAccelerationStructure, maxBounces: Int,
                               firstRow: Int, rows: Int, bindScene: (MTLComputeCommandEncoder) -> Void) {
        guard let wf = rts.wf, let state = wf.state, let contHit = wf.contHit,
              let enc = timedComputeEncoder(cb, "rtReflPaths") else { return }
        enc.label = "Illuminatorama.rt.reflPaths"
        let one = MTLSize(width: 1, height: 1, depth: 1), group = MTLSize(width: Self.pathWFTraceGroup, height: 1, depth: 1)
        var split = SIMD4<UInt32>(UInt32(p.chunkPaths), UInt32(p.chunks), UInt32(p.capacity), UInt32(Self.pathWFTraceGroup))
        enc.setComputePipelineState(p.args)
        enc.setBuffer(p.list, offset: 0, index: 0)
        enc.setBuffer(p.chunkArgs, offset: 0, index: 1)
        enc.setBytes(&split, length: 16, index: 2)
        enc.dispatchThreadgroups(one, threadsPerThreadgroup: one)

        bindScene(enc)
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBuffer(state, offset: 0, index: 4)
        enc.setBuffer(wf.shadowRays, offset: 0, index: 5)
        enc.setBuffer(wf.vis, offset: 0, index: 6)
        enc.setBuffer(contHit, offset: 0, index: 7)
        enc.setBuffer(wf.contQueue, offset: 0, index: 8)
        enc.setBuffer(wf.live, offset: 0, index: 19)
        enc.setBuffer(wf.shadowQueue, offset: 0, index: 9)
        enc.setBuffer(wf.counters, offset: 0, index: 10)
        enc.setBuffer(p.light, offset: 0, index: 11)
        var tg = UInt32(Self.pathWFTraceGroup)
        enc.setBytes(&tg, length: 4, index: 14)
        enc.setBuffer(p.list, offset: 0, index: 24)
        var guide = (UInt32(0), UInt32(1), Float(1), UInt32(0))   // `PathGuideParams`: these paths are not aimed
        enc.setBytes(&guide, length: 16, index: 27)
        enc.setBuffer(wf.guideRaw, offset: 0, index: 28)
        enc.setBuffer(wf.guideTable, offset: 0, index: 29)
        rts.declareTraceResources(enc, curves: false)
        for chunk in 0..<p.chunks {
            var tile = PathWFTile(first: UInt32(chunk * p.chunkPaths), pixels: 0, paths: UInt32(p.chunkPaths), listPixels: UInt32(p.piecePixels))
            enc.setBytes(&tile, length: MemoryLayout<PathWFTile>.stride, index: 12)
            enc.setComputePipelineState(p.start)
            enc.setBuffer(p.chunkArgs, offset: chunk * 16, index: 13)
            enc.dispatchThreadgroups(indirectBuffer: p.chunkArgs, indirectBufferOffset: chunk * 16, threadsPerThreadgroup: group)
            encodePathRounds(enc, wf, tile: &tile, shade: p.shade, maxBounces: maxBounces) {
                enc.dispatchThreadgroups(indirectBuffer: p.chunkArgs, indirectBufferOffset: chunk * 16, threadsPerThreadgroup: group)
            }
        }
        var piece = SIMD4<UInt32>(UInt32(firstRow), UInt32(p.piecePixels), UInt32(p.capacity), UInt32(width))
        enc.setComputePipelineState(p.resolve)
        enc.setTexture(rts.spec.raw, index: 0)
        enc.setTexture(pfx.hdrCompositeTexture, index: 1)
        enc.setBuffer(p.list, offset: 0, index: 0)
        enc.setBuffer(p.light, offset: 0, index: 1)
        enc.setBytes(&piece, length: 16, index: 2)
        enc.dispatchThreads(MTLSize(width: width, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        enc.endEncoding()
    }
}

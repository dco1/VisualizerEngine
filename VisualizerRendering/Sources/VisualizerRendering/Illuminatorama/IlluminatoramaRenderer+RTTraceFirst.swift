import Foundation
import Metal

/// **Daydream DH-1879 — trace-first.** The path kernel (`illumi_rt_lighting_tlas`) holds so much shading
/// state that it compiles to 384 threads per threadgroup, and on an Apple7 GPU — whose intersector walks the
/// BVH in software — a ray traced at that occupancy measured ~2× the cost of the same ray in a lean kernel
/// (docs/research/engine-2026-12). The first continuation of every GI path is fixed before any shading
/// (origin, Owen-Sobol direction, mask, range), so `illumi_rt_trace_first` traces it lean and the
/// `kRTTraceFirst` variant of the path kernel reads the hit record instead of tracing. Same estimator, same
/// rays: the `PathTraceFirst` gate holds the two to one picture.
extension IlluminatoramaRenderer {

    /// Function-constant index for `kRTTraceFirst` in IlluminatoramaRTInstanced.metal.
    static let traceFirstFunctionConstantIndex = 32

    /// One `RTPreHit` (t, instance, primitive, barycentric u, v).
    static let rtPreHitStride = 20

    /// Encodes the lean trace for this frame's path samples and returns the records plus the path-kernel
    /// variant that reads them; nil (⇒ trace inline as always) when the lever is off or a piece is missing.
    /// Must run after the frame's `RTInstUniforms` are written — both kernels read the same uniforms.
    func encodeRTTraceFirst(_ cb: MTLCommandBuffer, tlas: MTLAccelerationStructure,
                            giRays: Int) -> (hits: MTLBuffer, origins: MTLBuffer, reader: MTLComputePipelineState)? {
        guard rtPathTraceFirst, giRays > 0 else { return nil }
        let cache = engine.pipelineCache
        if rts.rtTraceFirstPipeline == nil {
            rts.rtTraceFirstPipeline = cache.pipelineState(name: "illumi_rt_trace_first", device: device)
        }
        if rts.rtTLASTraceFirstPipeline == nil {
            let cv = MTLFunctionConstantValues()
            var on = true
            cv.setConstantValue(&on, type: .bool, index: Self.traceFirstFunctionConstantIndex)
            rts.rtTLASTraceFirstPipeline = cache.pipelineState(name: "illumi_rt_lighting_tlas", device: device,
                                                               constants: cv, variantKey: "traceFirst")
        }
        guard let tracer = rts.rtTraceFirstPipeline, let reader = rts.rtTLASTraceFirstPipeline else { return nil }
        let need = width * height * giRays * Self.rtPreHitStride
        if (rts.rtPreHitBuffer?.length ?? 0) < need {
            rts.rtPreHitBuffer = device.makeBuffer(length: need, options: .storageModePrivate)
            rts.rtPreHitBuffer?.label = "Illuminatorama.rt.preHits"
        }
        let needO = width * height * 16
        if (rts.rtPreOriginBuffer?.length ?? 0) < needO {
            rts.rtPreOriginBuffer = device.makeBuffer(length: needO, options: .storageModePrivate)
            rts.rtPreOriginBuffer?.label = "Illuminatorama.rt.preOrigins"
        }
        guard let pre = rts.rtPreHitBuffer, let origins = rts.rtPreOriginBuffer, let enc = timedComputeEncoder(cb, "rtTraceFirst") else { return nil }
        enc.label = "Illuminatorama.rt.traceFirst"
        enc.setComputePipelineState(tracer)
        enc.setTexture(gbs.depthTexture, index: 0)
        enc.setTexture(gbs.gbufferNormalRgh, index: 1)
        enc.setAccelerationStructure(tlas, bufferIndex: 0)
        enc.setBuffer(rts.rtInstUniformBuffer, offset: 0, index: 3)
        enc.setBuffer(pre, offset: 0, index: 29)
        enc.setBuffer(origins, offset: 0, index: 30)
        for blas in rts.rtBLASList { enc.useResource(blas, usage: .read) }
        for buf in rts.rtResidentBuffers { enc.useResource(buf, usage: .read) }
        dispatch(enc, pipeline: tracer, width: width, height: height)
        enc.endEncoding()
        return (pre, origins, reader)
    }

    /// DH-1879 — the threads per threadgroup each RT lighting pipeline compiled to (a lean trace
    /// is 768–1024 on Apple7; the path kernel 384). Nil entries were never built.
    public var rtKernelOccupancy: [String: Int] {
        var o: [String: Int] = [:]
        o["illumi_rt_lighting_tlas"] = rts.rtTLASPipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_rt_lighting_tlas#traceFirst"] = rts.rtTLASTraceFirstPipeline?.maxTotalThreadsPerThreadgroup
        o["illumi_rt_trace_first"] = rts.rtTraceFirstPipeline?.maxTotalThreadsPerThreadgroup
        o.merge(pathWavefrontOccupancy) { a, _ in a }
        return o
    }
}

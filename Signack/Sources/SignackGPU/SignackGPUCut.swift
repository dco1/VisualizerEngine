import Metal
import simd
import Signack

/// One placed instance's GPU-selected cut: the compacted index list a raster draw reads, and the
/// two indirect argument records that say how much of it to draw (`SignackGPUDrawArgs`).
///
/// Written every frame by `encode` on the host's render queue BEFORE the frame's raster passes, in
/// the same queue order — Metal's hazard tracking orders this frame's writes after the previous
/// frame's reads, so ONE output buffer is enough (S1 needed a 3-slot CPU ring).
public final class SignackGPUCut: @unchecked Sendable {
    public let hierarchy: SignackGPUHierarchy
    /// The index buffer the host's raster mesh draws (over the hierarchy's shared vertex buffer).
    public let outputIndices: MTLBuffer
    /// The cluster each output triangle came from (`outputIndices[3t..<3t+3]` ↔ `outputClusterIDs[t]`)
    /// — S3: a visibility-buffer triangle id names its cluster with one load (debug view, S4/S5).
    public let outputClusterIDs: MTLBuffer
    /// `SignackGPUDrawArgs` layout: primary record at 0, shadow at 32, soft at 64, soft dispatch at 96.
    public let drawArgs: MTLBuffer
    let flags: MTLBuffer
    let counters: MTLBuffer
    /// DH-1465 — per cluster, bit v set when it can land in shadow view v.
    let viewMask: MTLBuffer
    /// DH-2102 — the clusters classify put in the cut, and the write pass's threadgroup count over them.
    let chosen: MTLBuffer
    let writeArgs: MTLBuffer
    /// Send the write pass the listed clusters only. Off = a threadgroup for every cluster of the hierarchy, almost all of
    /// which read one flag and leave (the A/B lever; the picture is the same).
    public nonisolated(unsafe) static var writesListedClustersOnly = getenv("VIZ_SIGNACK_WRITE_ALL") == nil
    /// DH-1465 — indices the per-view pool (after the main output, `[C, C + pool)`) holds.
    public let shadowViewPool: Int
    /// DH-1465 — this frame's shadow views (object-space frustums; at most
    /// `SignackShadowViews.maxViews`): set by the host before `encode`, like `routing`. Empty = none
    /// (every view slot holds the whole-cut shadow record, exactly S2).
    public var shadowViews: [SignackFrustum] = []
    /// DH-2174 — no shadow pass draws this cut this frame: clusters outside the picture, or hidden in it, are not copied out. The shadow
    /// records then hold the camera's clusters alone, so set it only on a frame whose shadow maps are all kept or cannot see the cut.
    public var cameraOnly = false
    /// DH-1466 — this frame's Hi-Z occlusion source (object → the pyramid's clip), or nil = no test.
    public var occlusion: SignackGPUOcclusion?
    /// S4 — route this instance's sub-pixel on-screen triangles to the software rasterizer's range
    /// (set by the host each frame before `encode`; nil = none, exactly S2).
    public var routing: SignackGPURouting?

    /// `shadowViewPool` (indices, default one full cut) bounds what the per-view copies may use; a
    /// view that does not fit draws the whole cut instead.
    public init?(hierarchy: SignackGPUHierarchy, device: MTLDevice, label: String = "Signack.cut",
                 shadowViewPool: Int? = nil) {
        let pool = max(0, shadowViewPool ?? hierarchy.maxCutIndices)
        guard let out = device.makeBuffer(length: max(4, (hierarchy.maxCutIndices + pool) * 4), options: .storageModeShared),
              let clusterIDs = device.makeBuffer(length: max(4, hierarchy.maxCutIndices / 3 * 4), options: .storageModeShared),
              let args = device.makeBuffer(length: SignackGPUDrawArgs.bufferLength, options: .storageModeShared),
              let flags = device.makeBuffer(length: max(4, hierarchy.clusterCount), options: .storageModeShared),
              let counters = device.makeBuffer(length: 128, options: .storageModeShared),
              let mask = device.makeBuffer(length: max(4, hierarchy.clusterCount), options: .storageModeShared),
              let chosen = device.makeBuffer(length: max(4, hierarchy.clusterCount * 4), options: .storageModePrivate),
              let writeArgs = device.makeBuffer(length: 16, options: .storageModePrivate)
        else { return nil }
        chosen.label = "\(label).chosen"; writeArgs.label = "\(label).writeArgs"
        self.chosen = chosen
        self.writeArgs = writeArgs
        memset(mask.contents(), 0, mask.length)
        mask.label = "\(label).viewMask"
        viewMask = mask
        self.shadowViewPool = pool
        // Zeroed: an instance draws nothing until its first cut lands.
        memset(args.contents(), 0, args.length)
        memset(counters.contents(), 0, counters.length)
        memset(flags.contents(), 0, flags.length)
        out.label = "\(label).indices"; args.label = "\(label).args"
        flags.label = "\(label).flags"; counters.label = "\(label).counters"
        self.hierarchy = hierarchy
        outputIndices = out
        clusterIDs.label = "\(label).clusterIDs"
        outputClusterIDs = clusterIDs
        drawArgs = args
        self.flags = flags
        self.counters = counters
    }

    /// Bytes this instance holds on the GPU (its output + bookkeeping; the DAG is the type's).
    public var instanceBytes: Int {
        outputIndices.length + outputClusterIDs.length + drawArgs.length + flags.length + counters.length + viewMask.length
            + chosen.length + writeArgs.length
    }

    /// Encode this instance's select → compact → finalize for `view` into `encoder` (serial).
    public func encode(view: SignackView, pipelines: SignackGPUPipelines, encoder enc: MTLComputeCommandEncoder) {
        bind(view: view, pipelines: pipelines, encoder: enc)
        for stage in Stage.allCases { dispatch(stage, pipelines: pipelines, encoder: enc) }
    }

    /// The four kernels of one cut, in the order they must run.
    enum Stage: CaseIterable { case classify, viewsPrefix, write, finalize }

    /// Bind this cut's uniforms and buffers for `view`.
    func bind(view: SignackView, pipelines: SignackGPUPipelines, encoder enc: MTLComputeCommandEncoder) {
        var u = SignackGPUCutUniforms(view: view, clusterCount: hierarchy.clusterCount,
                                      capacity: hierarchy.maxCutIndices)
        u.listed = (Self.writesListedClustersOnly ? 1 : 0) | (cameraOnly ? 2 : 0)
        // Routing needs a threadgroup per cluster with a thread per triangle (≤ 128).
        var route = SignackGPURouteUniforms(objectToClip: matrix_identity_float4x4, viewport: .zero, maxSpan: 0, vertexStride: 0)
        if let r = routing, r.maxArea > 0, pipelines.write.maxTotalThreadsPerThreadgroup >= 128 {
            u.softArea = r.maxArea
            route = SignackGPURouteUniforms(objectToClip: r.objectToClip, viewport: r.viewport, maxSpan: r.maxSpan,
                                            vertexStride: UInt32(r.vertexStride))
            enc.setBuffer(r.vertices, offset: 0, index: 9)
        } else {
            enc.setBuffer(hierarchy.indexBuffer, offset: 0, index: 9)   // bound, never read
        }
        enc.setBytes(&route, length: MemoryLayout<SignackGPURouteUniforms>.stride, index: 8)
        enc.setBytes(&u, length: MemoryLayout<SignackGPUCutUniforms>.stride, index: 0)
        enc.setBuffer(hierarchy.clusterBuffer, offset: 0, index: 1)
        enc.setBuffer(flags, offset: 0, index: 2)
        enc.setBuffer(counters, offset: 0, index: 3)
        enc.setBuffer(hierarchy.indexBuffer, offset: 0, index: 4)
        enc.setBuffer(outputIndices, offset: 0, index: 5)
        enc.setBuffer(drawArgs, offset: 0, index: 6)
        enc.setBuffer(outputClusterIDs, offset: 0, index: 7)
        SignackGPUShadowViewUniforms(shadowViews, poolCapacity: shadowViewPool).bind(enc, index: 10)
        enc.setBuffer(viewMask, offset: 0, index: 11)
        enc.setBuffer(chosen, offset: 0, index: 13)
        enc.setBuffer(writeArgs, offset: 0, index: 14)
        SignackGPUOcclusion.bind(occlusion, enc, buffer: 12, texture: 0, fallback: pipelines.blankHiZ)
    }

    /// Dispatch one stage for the cut bound by `bind`.
    func dispatch(_ stage: Stage, pipelines: SignackGPUPipelines, encoder enc: MTLComputeCommandEncoder) {
        let n = hierarchy.clusterCount, one = MTLSize(width: 1, height: 1, depth: 1)
        switch stage {
        case .classify:
            enc.setComputePipelineState(pipelines.classify)
            let w = min(64, pipelines.classify.maxTotalThreadsPerThreadgroup)
            enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        case .viewsPrefix:   // DH-1465: each view's pool range, before any cluster is copied; DH-2102: the write pass's size
            enc.setComputePipelineState(pipelines.viewsPrefix)
            enc.dispatchThreads(one, threadsPerThreadgroup: one)
        case .write:
            enc.setComputePipelineState(pipelines.write)
            // ≤128 triangles per cluster: one thread per triangle (each copies its 3 indices' worth by stride).
            let tg = min(128, pipelines.write.maxTotalThreadsPerThreadgroup)
            let perGroup = MTLSize(width: tg, height: 1, depth: 1)
            if Self.writesListedClustersOnly {
                enc.dispatchThreadgroups(indirectBuffer: writeArgs, indirectBufferOffset: 0, threadsPerThreadgroup: perGroup)
            } else {
                enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: perGroup)
            }
        case .finalize:
            enc.setComputePipelineState(pipelines.finalize)
            enc.dispatchThreads(one, threadsPerThreadgroup: one)
        }
    }

    /// Indices the LAST COMPLETED frame drew in its primary (camera) pass — read from shared memory
    /// without waiting, so it may lag the GPU by the frames in flight. For census, not for logic.
    public var lastPrimaryIndexCount: Int {
        Int(drawArgs.contents().load(fromByteOffset: SignackGPUDrawArgs.primaryOffset, as: UInt32.self))
    }

    /// Indices the last completed frame routed to the software rasterizer (S4).
    public var lastSoftIndexCount: Int {
        Int(drawArgs.contents().load(fromByteOffset: SignackGPUDrawArgs.softOffset, as: UInt32.self))
    }

    /// Indices the last completed frame drew in its shadow passes (the whole LOD cut).
    public var lastShadowIndexCount: Int {
        Int(drawArgs.contents().load(fromByteOffset: SignackGPUDrawArgs.shadowOffset, as: UInt32.self))
    }

    /// The last completed selection, per cluster — `lodCut` (flag ≥ 1, what the shadow passes draw)
    /// and `onScreen` (flag 2, what the camera draws), as ascending cluster ids. Read it only after
    /// the command buffer that encoded it has completed (tests, diagnostics).
    public func readSelection() -> (lodCut: [UInt32], onScreen: [UInt32]) {
        let s = readSelectionWithOcclusion()
        return (s.lodCut, s.onScreen)
    }

    /// `readSelection` plus DH-1466's `occluded` (flag 3: in the camera frustum, hidden by the Hi-Z test).
    public func readSelectionWithOcclusion() -> (lodCut: [UInt32], onScreen: [UInt32], occluded: [UInt32]) {
        let f = flags.contents().bindMemory(to: UInt8.self, capacity: hierarchy.clusterCount)
        var cut: [UInt32] = [], on: [UInt32] = [], occ: [UInt32] = []
        for i in 0..<hierarchy.clusterCount where f[i] != 0 {
            cut.append(UInt32(i))
            if f[i] == 2 { on.append(UInt32(i)) } else if f[i] == 3 { occ.append(UInt32(i)) }
        }
        return (cut, on, occ)
    }

    /// Clusters the last completed frame's Hi-Z test hid (async, may lag) — census.
    public var lastOccludedClusterCount: Int {
        Int(drawArgs.contents().load(fromByteOffset: SignackGPUDrawArgs.occludedCountOffset, as: UInt32.self))
    }
}

/// Encode many instances' cuts into one compute pass.
///
/// Cuts share no writable memory (each owns its outputs; the hierarchy is read-only), so the pass runs
/// stage by stage across ALL of them in a concurrent encoder with a buffer barrier between stages —
/// see `SignackGPUInstancePass`. Same kernels, same inputs, same order within a cut.
public enum SignackGPUCutPass {
    /// Off = the old cut-by-cut serial encoding (A/B lever).
    public nonisolated(unsafe) static var concurrentStages = true

    public static func encode(_ work: [(cut: SignackGPUCut, view: SignackView)],
                              pipelines: SignackGPUPipelines, commandBuffer: MTLCommandBuffer,
                              descriptor: MTLComputePassDescriptor? = nil) {
        guard !work.isEmpty else { return }
        let concurrent = concurrentStages && work.count > 1
        let d = descriptor ?? MTLComputePassDescriptor()
        d.dispatchType = concurrent ? .concurrent : .serial
        guard let enc = commandBuffer.makeComputeCommandEncoder(descriptor: d) else { return }
        enc.label = "Signack.cut"
        if concurrent {
            for stage in SignackGPUCut.Stage.allCases {
                if stage != .classify { enc.memoryBarrier(scope: .buffers) }
                for w in work {
                    w.cut.bind(view: w.view, pipelines: pipelines, encoder: enc)
                    w.cut.dispatch(stage, pipelines: pipelines, encoder: enc)
                }
            }
        } else {
            for w in work { w.cut.encode(view: w.view, pipelines: pipelines, encoder: enc) }
        }
        enc.endEncoding()
    }
}

import Metal
import simd

// ── Sculpted cumulus (Daydream DH-1893) ─────────────────────────────────────────────────────
// The host side of Shaders/CloudSculpt.h + CloudSculptBake.h: the clipmap volumes, the bake that
// fills them (in the command buffer of the dome bake that reads them), and the bindings the dome
// kernels (textures 3–8, buffer 4) and Illuminatorama's in-view pass (textures 4–9, buffer 4) take.
// Off unless `Params.cumulusSculpted` (and the deck is `.cumulus`); the procedural deck is then
// untouched and the kernels read placeholders whose `grid.w` is 0.

/// Mirror of `CloudSculptParams` (CloudSculpt.h). Every member is 16-byte aligned.
struct CloudSculptParamsHost {
    var box0 = SIMD4<Float>.zero, box1 = SIMD4<Float>.zero, box2 = SIMD4<Float>.zero
    var lightVoxel = SIMD4<Float>.zero
    var slab = SIMD4<Float>.zero
    var grid = SIMD4<Float>.zero
    var cellBase = SIMD4<Int32>.zero
    var shape = SIMD4<Float>.zero
    var lightDir = SIMD4<Float>.zero
    var tune = SIMD4<Float>.zero
    var snap = SIMD4<Float>.zero
}

/// The GPU resources a cumulus kernel binds for the sculpted deck. A host that marches the deck
/// itself (Illuminatorama's in-view pass) takes these from `VolumetricCloudRenderer.sculptBindings`.
public final class CloudSculptBindings: @unchecked Sendable {
    public let fields: [MTLTexture]     // three levels, r16Float signed distance (m)
    public let lights: [MTLTexture]     // three levels, rgba16Float, mipmapped
    public let params: MTLBuffer        // CloudSculptParams; grid.w = 0 → the kernels ignore the rest
    init(fields: [MTLTexture], lights: [MTLTexture], params: MTLBuffer) {
        self.fields = fields; self.lights = lights; self.params = params
    }

    /// Bind for a kernel whose six sculpt textures start at `textureBase` and whose params sit at
    /// `bufferIndex`. With `bindings == nil`, `fallback` fills every texture slot and a zeroed
    /// params buffer (sculpt off) is bound.
    public static func bind(_ bindings: CloudSculptBindings?, to enc: MTLComputeCommandEncoder,
                            textureBase: Int, bufferIndex: Int, fallback: MTLTexture) {
        if let b = bindings {
            for (i, t) in (b.fields + b.lights).enumerated() { enc.setTexture(t, index: textureBase + i) }
            enc.setBuffer(b.params, offset: 0, index: bufferIndex)
        } else {
            for i in 0..<6 { enc.setTexture(fallback, index: textureBase + i) }
            var off = CloudSculptParamsHost()
            enc.setBytes(&off, length: MemoryLayout<CloudSculptParamsHost>.stride, index: bufferIndex)
        }
    }
}

/// Clipmap layout: half extent (m), field texels (x = z), field layers, light texels, light layers.
struct CloudSculptLevel { let half: Float; let field: Int; let fieldLayers: Int; let light: Int; let lightLayers: Int }

final class CloudSculptState {
    static let levels = [
        CloudSculptLevel(half: 6_000, field: 512, fieldLayers: 64, light: 256, lightLayers: 32),
        CloudSculptLevel(half: 24_000, field: 512, fieldLayers: 48, light: 256, lightLayers: 24),
        CloudSculptLevel(half: 48_000, field: 384, fieldLayers: 32, light: 192, lightLayers: 16),
    ]
    static let puffsPerCell = 40

    var enabled = false
    var host = CloudSculptParamsHost()
    var bindings: CloudSculptBindings?
    var masses: [MTLTexture] = []
    var puffs: MTLBuffer?
    var bounds: MTLBuffer?
    var cellsPerSide = 0
    /// Whether the volumes hold a bake (a reader before the first one must bake; see `sunODCache`).
    var baked = false
    /// The uniforms of the frame being uploaded: what the bake keys are taken from.
    var frame: SkyUniforms?
    /// What each part of the last bake was made from (DH-1893): a level's field + mass from the deck's
    /// shape and that level's box (centred on the camera, in the wind frame); the puffs from the shape
    /// and the outer box; the light volumes from all of it plus the light direction. A dome re-bake
    /// whose sun moved re-lights the deck without re-shaping it; a drifting deck re-bakes nothing.
    var fieldKeys: [[Float]] = [[], [], []]
    var puffKey: [Float] = []
    var lightKey: [Float] = []
    /// Bakes run, per part (tests read these).
    var fieldBakes = 0, lightBakes = 0
    var pipelines: [String: MTLComputePipelineState] = [:]
}

extension VolumetricCloudRenderer {

    /// The sculpted deck's resources while it is on (nil while off) — what an in-view pass binds.
    public var sculptBindings: CloudSculptBindings? { sculpt.enabled ? sculpt.bindings : nil }

    /// Called from `upload`: whether the sculpted deck is on, and its constant parameters.
    func configureSculpt(_ params: Params) {
        let on = params.cumulusSculpted && params.cloudModel == .cumulus
        sculpt.enabled = on
        guard on else { return }
        if sculpt.bindings == nil { allocateSculpt() }
        let L = CloudSculptState.levels
        var h = sculpt.host
        let base = params.cloudBaseY, top = max(params.cloudTopY, params.cloudBaseY + 1)
        let cell = params.sculptCellMeters > 0 ? params.sculptCellMeters : 0.36 / max(params.horizontalScale, 1e-6)
        let n = Int((2 * L[2].half / cell).rounded(.up)) + 3
        h.box0.z = L[0].half; h.box0.w = 2 * L[0].half / Float(L[0].field)
        h.box1.z = L[1].half; h.box1.w = 2 * L[1].half / Float(L[1].field)
        h.box2.z = L[2].half; h.box2.w = 2 * L[2].half / Float(L[2].field)
        h.lightVoxel = SIMD4(2 * L[0].half / Float(L[0].light), 2 * L[1].half / Float(L[1].light),
                             2 * L[2].half / Float(L[2].light), Float(L[0].lightLayers))
        h.slab = SIMD4(base - 60, top + 20, base, top)
        h.grid = SIMD4(cell, Float(n), Float(CloudSculptState.puffsPerCell), 1)
        h.cellBase.z = Int32(L[0].fieldLayers)
        h.shape = params.sculptShape
        h.tune = params.sculptTune
        sculpt.host = h
        if n != sculpt.cellsPerSide { allocateSculptCells(n) }
        writeSculptHostFields()
    }

    /// Copy the CPU-owned members into the params buffer, leaving the GPU-written ones (box
    /// centres, cell base, light direction, snap) alone: a reader may be mid-frame on them.
    private func writeSculptHostFields() {
        guard let buf = sculpt.bindings?.params else { return }
        let h = sculpt.host
        let p = buf.contents()
        // Byte offsets of CloudSculptParams' members (all 16-byte vectors, in declaration order).
        func put<T>(_ v: T, _ off: Int) {
            var v = v
            withUnsafeBytes(of: &v) { p.advanced(by: off).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        put(SIMD2(h.box0.z, h.box0.w), 0 + 8)
        put(SIMD2(h.box1.z, h.box1.w), 16 + 8)
        put(SIMD2(h.box2.z, h.box2.w), 32 + 8)
        put(h.lightVoxel, 48)
        put(h.slab, 64)
        put(h.grid.x, 80); put(h.grid.y, 84); put(h.grid.z, 88)   // grid.w (on) is the GPU bake's to set
        put(h.cellBase.z, 96 + 8)
        put(h.shape, 112)
        put(h.tune, 144)
    }

    private func allocateSculpt() {
        func tex(_ fmt: MTLPixelFormat, _ w: Int, _ d: Int, mips: Bool, _ label: String) -> MTLTexture? {
            let t = MTLTextureDescriptor()
            t.textureType = .type3D; t.pixelFormat = fmt
            t.width = w; t.height = w; t.depth = d
            t.mipmapLevelCount = mips ? Int(log2(Double(max(w, d)))) + 1 : 1
            t.usage = [.shaderRead, .shaderWrite]; t.storageMode = .private
            let x = device.makeTexture(descriptor: t); x?.label = label
            return x
        }
        var fields: [MTLTexture] = [], lights: [MTLTexture] = [], masses: [MTLTexture] = []
        for (i, l) in CloudSculptState.levels.enumerated() {
            guard let f = tex(.r16Float, l.field, l.fieldLayers, mips: false, "sculpt.field\(i)"),
                  let g = tex(.rgba16Float, l.light, l.lightLayers, mips: true, "sculpt.light\(i)"),
                  let m = tex(.r16Float, l.light, l.lightLayers, mips: true, "sculpt.mass\(i)") else {
                Self.log.error("sculpted cumulus: texture allocation failed"); return
            }
            fields.append(f); lights.append(g); masses.append(m)
        }
        guard let params = device.makeBuffer(length: MemoryLayout<CloudSculptParamsHost>.stride, options: .storageModeShared) else { return }
        params.label = "sculpt.params"
        memset(params.contents(), 0, params.length)
        sculpt.bindings = CloudSculptBindings(fields: fields, lights: lights, params: params)
        sculpt.masses = masses
        sculpt.baked = false
    }

    private func allocateSculptCells(_ n: Int) {
        let cells = n * n
        sculpt.puffs = device.makeBuffer(length: cells * CloudSculptState.puffsPerCell * 32, options: .storageModePrivate)
        sculpt.bounds = device.makeBuffer(length: cells * 32, options: .storageModePrivate)   // per cell: puff box lo (w = occupied), hi
        sculpt.puffs?.label = "sculpt.puffs"; sculpt.bounds?.label = "sculpt.bounds"
        sculpt.cellsPerSide = n
        sculpt.baked = false
    }

    private func sculptPipeline(_ name: String) -> MTLComputePipelineState? {
        if let p = sculpt.pipelines[name] { return p }
        guard let p = pipelineCache.pipelineState(name: name, device: device) else {
            Self.log.error("sculpted cumulus: \(name, privacy: .public) unavailable"); return nil
        }
        sculpt.pipelines[name] = p
        return p
    }

    /// Encode the whole sculpt bake into `cmd` (setup → puffs → fields → masses → lights + mips).
    /// The boxes' centres for this frame: the camera in the wind frame, snapped to two light voxels
    /// (so they do not crawl). The setup kernel takes them from here.
    private func sculptCentres(_ u: SkyUniforms) -> [SIMD4<Float>] {
        let wind = SIMD2(u.windTime.x, u.windTime.y) * u.windTime.z * u.windTime.w
        let cam = SIMD2(u.cameraPos.x, u.cameraPos.z) - wind
        let v = sculpt.host.lightVoxel
        return (0..<3).map { l in
            let q = 2 * v[l]
            let c = (cam / q + 0.5).rounded(.down) * q
            return SIMD4(c.x, c.y, 0, 0)
        }
    }

    /// Re-bake what changed since the last bake (`force`: all of it — the look test's timing).
    func encodeSculptBake(into cmd: MTLCommandBuffer, force: Bool = true) {
        guard sculpt.enabled, let b = sculpt.bindings, let puffs = sculpt.puffs, let bounds = sculpt.bounds,
              let setup = sculptPipeline("cloudSculptSetup"), let pp = sculptPipeline("cloudSculptPuffs"),
              let fp = sculptPipeline("cloudSculptField"), let mp = sculptPipeline("cloudSculptMass"),
              let lp = sculptPipeline("cloudSculptLight") else { return }
        guard let u = sculpt.frame else { return }
        var centres = sculptCentres(u)
        let h = sculpt.host
        let shape: [Float] = [h.shape.x, h.shape.y, h.shape.z, h.shape.w, h.tune.x, h.tune.y, h.tune.z, h.tune.w,
                              h.grid.x, h.grid.y, h.grid.z, h.slab.x, h.slab.y, h.slab.z, h.slab.w,
                              h.box0.z, h.box0.w, h.box1.z, h.box1.w, h.box2.z, h.box2.w,
                              h.lightVoxel.x, h.lightVoxel.y, h.lightVoxel.z, h.lightVoxel.w,
                              u.cloudShape.x, u.cloudShape.y, u.cloudShape.z, u.cloudShape.w,
                              u.cloudSlab.x, u.cloudSlab.y, u.cloudSlab.z, u.cloudSlab.w, u.cloudDetail.x]
        let fieldKeys = (0..<3).map { shape + [centres[$0].x, centres[$0].y] }
        let puffKey = fieldKeys[2]
        let lightKey = shape + centres.flatMap { [$0.x, $0.y] }
            + [u.sunDir.x, u.sunDir.y, u.sunDir.z, u.moonParams.x, u.moonParams.y, u.moonParams.z, u.lighting.z]
        let all = force || !sculpt.baked
        let fieldDirty = (0..<3).map { all || fieldKeys[$0] != sculpt.fieldKeys[$0] }
        let puffsDirty = all || puffKey != sculpt.puffKey
        let lightDirty = fieldDirty.contains(true) || all || lightKey != sculpt.lightKey
        guard lightDirty else { return }
        sculpt.fieldKeys = fieldKeys; sculpt.puffKey = puffKey; sculpt.lightKey = lightKey
        sculpt.fieldBakes += fieldDirty.filter { $0 }.count; sculpt.lightBakes += 1

        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        sculpt.baked = true
        enc.label = "sculpt.bake"
        enc.setComputePipelineState(setup)
        enc.setBuffer(b.params, offset: 0, index: 0)
        enc.setBuffer(uniformsBuffer, offset: 0, index: 1)
        enc.setBytes(&centres, length: MemoryLayout<SIMD4<Float>>.stride * 3, index: 2)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        let n = sculpt.cellsPerSide
        if puffsDirty {
            enc.setComputePipelineState(pp)
            enc.setBuffer(puffs, offset: 0, index: 0); enc.setBuffer(bounds, offset: 0, index: 1)
            enc.setBuffer(b.params, offset: 0, index: 2); enc.setBuffer(uniformsBuffer, offset: 0, index: 3)
            enc.setTexture(noiseVolume.texture, index: 0)
            enc.dispatchThreads(MTLSize(width: n, height: n, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }

        func dispatch3D(_ p: MTLComputePipelineState, _ t: MTLTexture) {
            enc.dispatchThreads(MTLSize(width: t.width, height: t.height, depth: t.depth),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: max(1, min(4, p.maxTotalThreadsPerThreadgroup / 64))))
        }
        enc.setComputePipelineState(fp)
        enc.setBuffer(puffs, offset: 0, index: 0); enc.setBuffer(bounds, offset: 0, index: 1)
        enc.setBuffer(b.params, offset: 0, index: 2); enc.setBuffer(uniformsBuffer, offset: 0, index: 3)
        enc.setTexture(noiseVolume.texture, index: 1)
        for (i, f) in b.fields.enumerated() where fieldDirty[i] {
            var l = Int32(i); enc.setBytes(&l, length: 4, index: 4)
            enc.setTexture(f, index: 0)
            dispatch3D(fp, f)
        }
        enc.setComputePipelineState(mp)
        enc.setBuffer(b.params, offset: 0, index: 0); enc.setBuffer(uniformsBuffer, offset: 0, index: 1)
        for (i, m) in sculpt.masses.enumerated() where fieldDirty[i] {
            var l = Int32(i); enc.setBytes(&l, length: 4, index: 2)
            enc.setTexture(m, index: 0); enc.setTexture(b.fields[i], index: 1)
            dispatch3D(mp, m)
        }
        enc.endEncoding()
        if let blit = cmd.makeBlitCommandEncoder() {
            blit.label = "sculpt.massMips"
            for (i, m) in sculpt.masses.enumerated() where fieldDirty[i] { blit.generateMipmaps(for: m) }
            blit.endEncoding()
        }
        guard let enc2 = cmd.makeComputeCommandEncoder() else { return }
        enc2.label = "sculpt.light"
        enc2.setComputePipelineState(lp)
        enc2.setBuffer(b.params, offset: 0, index: 0); enc2.setBuffer(uniformsBuffer, offset: 0, index: 1)
        for (i, m) in sculpt.masses.enumerated() { enc2.setTexture(m, index: 1 + i) }
        for (i, g) in b.lights.enumerated() {
            var l = Int32(i); enc2.setBytes(&l, length: 4, index: 2)
            enc2.setTexture(g, index: 0)
            enc2.dispatchThreads(MTLSize(width: g.width, height: g.height, depth: g.depth),
                                 threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        }
        enc2.endEncoding()
        if let blit = cmd.makeBlitCommandEncoder() {
            blit.label = "sculpt.lightMips"
            for g in b.lights { blit.generateMipmaps(for: g) }
            blit.endEncoding()
        }
    }

    /// Bind the sculpt slots of a cumulus DOME kernel (textures 3–8, buffer 4).
    func bindSculptForDome(_ enc: MTLComputeCommandEncoder) {
        CloudSculptBindings.bind(sculptBindings, to: enc, textureBase: 3, bufferIndex: 4, fallback: noiseVolume.texture)
    }
}

import Foundation
import Metal
import simd

/// **Baking an octahedral impostor** (Daydream DH-1973).
///
/// The GPU photographs every source from all grid² directions in ONE instanced draw into a
/// supersampled target (instance = frame; each frame an orthographic picture of the bounding
/// sphere, a little over it), then reduces it 2×2 at a time to the atlas's mips — coverage averaged,
/// colour / normal / depth averaged over the COVERED children only, the flag taken from the
/// most-covered child (`Shaders/IlluminatoramaOctaImpostorBake.metal`). The chain is read back once
/// and finished here:
///
/// - **Empty texels are filled from the coarser mip** (push-pull), so a bilinear read at a
///   silhouette never blends in black.
/// - **Coverage is kept per mip** (Castaño): each frame's coverage at every mip is scaled until the
///   share of texels passing the cutoff equals mip 0's — without it an alpha-tested crown thins
///   to nothing as it shrinks.
/// - **Each frame's card is fitted**: the silhouette points of the frame and its eight neighbours,
///   lifted to 3D by their recorded depth, projected onto the frame's plane along every view the
///   frame can be dominant for, their convex hull, closed in to `polygonVerts` points (an
///   enclosing K-gon: edges removed where that adds the least area), pushed out by a texel's margin.
///   Five points = three triangles.
extension IlluminatoramaOctahedralImpostor {

    public struct Settings: Sendable, Equatable {
        /// Frames per side of the hemi-octahedral grid (grid² views).
        public var grid = 8
        /// Texels per frame side at mip 0.
        public var frameSize = 128
        /// The GPU renders at this multiple of `frameSize` and reduces to mip 0.
        public var supersample = 2
        /// Card points per frame (K − 2 triangles).
        public var polygonVerts = 5
        /// Blended coverage below this is empty.
        public var cutoff: Float = 0.5
        /// A frame spans ±extent·R.
        public var extent: Float = 1.06
        /// Mips (nil = down to 16-texel frames).
        public var mipCount: Int? = nil
        /// Share of the instance's tint an opaque texel (bark) takes; foliage takes all of it.
        public var opaqueTintShare: Float = 1
        /// See `Params.foliageSphereNormal`.
        public var foliageSphereNormal: Float = 0
        /// Foliage extinction per object unit, for the shade leaves throw on what is behind them (`shadeByDepth`; 0 = none).
        public var leafShade: Float = 0
        /// How far round a texel that shade is gathered, object units.
        public var leafShadeReach: Float = 0.5
        public init() {}
    }

    /// One mesh to photograph: object-space vertices (their colour × `colorScale` is the albedo;
    /// `cardUV` cutouts are honoured) and its triangles.
    public struct Source {
        public var vertices: [IlluminatoramaVertex]
        public var indices: [UInt32]
        public var colorScale: SIMD3<Float>
        public init(vertices: [IlluminatoramaVertex], indices: [UInt32], colorScale: SIMD3<Float> = SIMD3(repeating: 1)) {
            self.vertices = vertices; self.indices = indices; self.colorScale = colorScale
        }
    }

    /// Bake `sources` (object space, sharing one origin). `albedoRef` is the albedo the drawing
    /// instance will carry (see `Params.albedoRef`). Thread-safe; bakes run one at a time on the GPU
    /// (each holds ~100 MB of supersampled targets while it runs). Nil when the shaders are missing
    /// or nothing was drawn.
    public static func bake(device: MTLDevice, library: MTLLibrary? = nil, sources: [Source],
                            albedoRef: SIMD3<Float>, settings: Settings = Settings(),
                            label: String = "octaImpostor") -> IlluminatoramaOctahedralImpostor? {
        let t0 = CFAbsoluteTimeGetCurrent()
        let used = sources.filter { !$0.indices.isEmpty && !$0.vertices.isEmpty }
        guard !used.isEmpty, settings.grid >= 2, settings.frameSize >= 8, settings.polygonVerts >= 3 else { return nil }
        // The sphere: centre of the bounds, radius to the farthest vertex.
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
        for s in used { for v in s.vertices { lo = simd_min(lo, v.position); hi = simd_max(hi, v.position) } }
        let centre = (lo + hi) * 0.5
        var r2: Float = 0
        for s in used { for v in s.vertices { r2 = max(r2, simd_length_squared(v.position - centre)) } }
        let radius = max(r2.squareRoot(), 1e-3)
        let fs = settings.frameSize, n = settings.grid
        let ssLevels = max(0, Int(log2(Double(max(settings.supersample, 1))).rounded()))
        let mips = max(1, min(settings.mipCount ?? (Int(log2(Double(fs))) - 3), Int(log2(Double(fs)))))
        var params = Params(sphere: SIMD4(centre, radius), albedoRef: SIMD4(albedoRef, 1),
                            grid: UInt32(n), frameSize: UInt32(fs), polygonVerts: UInt32(settings.polygonVerts),
                            mipCount: UInt32(mips), cutoff: settings.cutoff, extent: settings.extent)
        params.opaqueTintShare = settings.opaqueTintShare
        params.foliageSphereNormal = settings.foliageSphereNormal

        guard let levels = gpuChain(device: device, library: library, sources: used, params: &params,
                                    ssLevels: ssLevels, mips: mips, label: label) else { return nil }
        var chain = Chain(levels: levels, grid: n, frameSize: fs)
        chain.shadeByDepth(extinction: settings.leafShade, reach: settings.leafShadeReach, radius: radius, extent: settings.extent)
        chain.fill()
        chain.keepCoverage(cutoff: settings.cutoff)
        let fitLevel = min(1, mips - 1)
        let points = chain.fitCards(params: params, level: fitLevel, k: settings.polygonVerts)
        guard let (albedo, nd) = upload(chain, params: params, device: device, label: label),
              let polys = device.makeBuffer(length: max(points.count, 1) * MemoryLayout<SIMD2<Float>>.stride,
                                            options: .storageModeShared) else { return nil }
        points.withUnsafeBytes { polys.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        polys.label = "\(label).cards"
        return IlluminatoramaOctahedralImpostor(params: params, albedo: albedo, normalDepth: nd, polygons: polys,
                                                polygonPoints: points,
                                                bakeMilliseconds: (CFAbsoluteTimeGetCurrent() - t0) * 1000)
    }

    // MARK: - GPU

    private final class Pipelines: @unchecked Sendable {
        let render: MTLRenderPipelineState, reduce: MTLComputePipelineState, depth: MTLDepthStencilState
        let queue: MTLCommandQueue
        init(render: MTLRenderPipelineState, reduce: MTLComputePipelineState, depth: MTLDepthStencilState, queue: MTLCommandQueue) {
            self.render = render; self.reduce = reduce; self.depth = depth; self.queue = queue
        }
    }
    nonisolated(unsafe) private static var pipelines: [ObjectIdentifier: Pipelines] = [:]
    private static let lock = NSLock()
    /// One bake on the GPU at a time (its supersampled targets are the bulk of its memory).
    private static let gpuLock = NSLock()

    private static func pipelines(device: MTLDevice, library: MTLLibrary?) -> Pipelines? {
        lock.lock(); defer { lock.unlock() }
        if let p = pipelines[ObjectIdentifier(device)] { return p }
        guard let lib = library ?? (try? device.makeDefaultLibrary(bundle: Bundle.module)),
              let vs = lib.makeFunction(name: "illumi_octa_bake_vs"), let fs = lib.makeFunction(name: "illumi_octa_bake_fs"),
              let rk = lib.makeFunction(name: "illumi_octa_bake_reduce"), let queue = device.makeCommandQueue() else { return nil }
        let d = MTLRenderPipelineDescriptor()
        d.label = "Illuminatorama.octaImpostor.bake"
        d.vertexFunction = vs; d.fragmentFunction = fs
        d.colorAttachments[0].pixelFormat = .rgba16Float
        d.colorAttachments[1].pixelFormat = .rgba16Float
        d.colorAttachments[2].pixelFormat = .r32Float
        d.depthAttachmentPixelFormat = .depth32Float
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .less; ds.isDepthWriteEnabled = true
        guard let render = try? device.makeRenderPipelineState(descriptor: d),
              let reduce = try? device.makeComputePipelineState(function: rk),
              let depth = device.makeDepthStencilState(descriptor: ds) else { return nil }
        queue.label = "Illuminatorama.octaImpostor.bake"
        let p = Pipelines(render: render, reduce: reduce, depth: depth, queue: queue)
        pipelines[ObjectIdentifier(device)] = p
        return p
    }

    /// Render + reduce on the GPU; returns the atlas mips (mip 0 first) read back as floats.
    private static func gpuChain(device: MTLDevice, library: MTLLibrary?, sources: [Source], params: inout Params,
                                 ssLevels: Int, mips: Int, label: String) -> [Level]? {
        guard let p = pipelines(device: device, library: library) else { return nil }
        gpuLock.lock(); defer { gpuLock.unlock() }
        let atlas = Int(params.grid) * Int(params.frameSize)
        let side = atlas << ssLevels
        let levelCount = ssLevels + mips
        func target(_ f: MTLPixelFormat, _ name: String) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: side, height: side, mipmapped: true)
            d.mipmapLevelCount = levelCount
            d.usage = [.renderTarget, .shaderRead, .shaderWrite]
            d.storageMode = .private
            let t = device.makeTexture(descriptor: d)
            t?.label = "\(label).bake.\(name)"
            return t
        }
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: side, height: side, mipmapped: false)
        dd.usage = .renderTarget; dd.storageMode = .private
        guard let ta = target(.rgba16Float, "albedo"), let tn = target(.rgba16Float, "normal"),
              let td = target(.r32Float, "depth"), let tz = device.makeTexture(descriptor: dd),
              let cb = p.queue.makeFaultNamedCommandBuffer() else { return nil }
        let rp = MTLRenderPassDescriptor()
        for (i, t) in [ta, tn, td].enumerated() {
            rp.colorAttachments[i].texture = t
            rp.colorAttachments[i].loadAction = .clear
            rp.colorAttachments[i].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            rp.colorAttachments[i].storeAction = .store
        }
        rp.depthAttachment.texture = tz
        rp.depthAttachment.clearDepth = 1
        rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.storeAction = .dontCare
        guard let enc = cb.makeRenderCommandEncoder(descriptor: rp) else { return nil }
        enc.label = "\(label).bake"
        enc.setRenderPipelineState(p.render)
        enc.setDepthStencilState(p.depth)
        enc.setCullMode(.none)
        enc.setVertexBytes(&params, length: MemoryLayout<Params>.stride, index: 1)
        var keep: [MTLBuffer] = []
        let frames = Int(params.grid * params.grid)
        for s in sources {
            guard let vb = s.vertices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }),
                  let ib = s.indices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) })
            else { continue }
            keep += [vb, ib]
            var scale = SIMD4<Float>(s.colorScale, 1)
            enc.setVertexBuffer(vb, offset: 0, index: 0)
            enc.setVertexBytes(&scale, length: 16, index: 2)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: s.indices.count, indexType: .uint32,
                                      indexBuffer: ib, indexBufferOffset: 0, instanceCount: frames)
        }
        enc.endEncoding()
        // The mip chain.
        guard let ce = cb.makeComputeCommandEncoder() else { return nil }
        ce.setComputePipelineState(p.reduce)
        for l in 0 ..< levelCount - 1 {
            func view(_ t: MTLTexture, _ level: Int) -> MTLTexture? {
                t.makeTextureView(pixelFormat: t.pixelFormat, textureType: .type2D, levels: level ..< level + 1, slices: 0 ..< 1)
            }
            guard let sa = view(ta, l), let sn = view(tn, l), let sd = view(td, l),
                  let da = view(ta, l + 1), let dn = view(tn, l + 1), let dd2 = view(td, l + 1) else { return nil }
            ce.setTextures([sa, sn, sd, da, dn, dd2], range: 0 ..< 6)
            let w = side >> (l + 1)
            ce.dispatchThreads(MTLSize(width: w, height: w, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }
        ce.endEncoding()
        // Read back the atlas levels.
        guard let be = cb.makeBlitCommandEncoder() else { return nil }
        var reads: [(MTLBuffer, MTLBuffer, MTLBuffer, Int)] = []
        for m in 0 ..< mips {
            let w = atlas >> m
            guard let ba = device.makeBuffer(length: w * w * 8, options: .storageModeShared),
                  let bn = device.makeBuffer(length: w * w * 8, options: .storageModeShared),
                  let bd = device.makeBuffer(length: w * w * 4, options: .storageModeShared) else { return nil }
            for (t, b, px) in [(ta, ba, 8), (tn, bn, 8), (td, bd, 4)] {
                be.copy(from: t, sourceSlice: 0, sourceLevel: ssLevels + m, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                        sourceSize: MTLSize(width: w, height: w, depth: 1), to: b, destinationOffset: 0,
                        destinationBytesPerRow: w * px, destinationBytesPerImage: w * w * px)
            }
            reads.append((ba, bn, bd, w))
        }
        be.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        withExtendedLifetime(keep) {}
        guard cb.status == .completed else { return nil }
        return reads.map { ba, bn, bd, w in
            let a = ba.contents().bindMemory(to: Float16.self, capacity: w * w * 4)
            let nn = bn.contents().bindMemory(to: Float16.self, capacity: w * w * 4)
            let d = bd.contents().bindMemory(to: Float.self, capacity: w * w)
            var lv = Level(width: w)
            for i in 0 ..< w * w {
                lv.albedo[i] = SIMD3(Float(a[4 * i]), Float(a[4 * i + 1]), Float(a[4 * i + 2]))
                lv.coverage[i] = Float(a[4 * i + 3])
                lv.normal[i] = SIMD3(Float(nn[4 * i]), Float(nn[4 * i + 1]), Float(nn[4 * i + 2]))
                lv.flag[i] = Float(nn[4 * i + 3])
                lv.depth[i] = d[i]
            }
            return lv
        }
    }

    // MARK: - Upload

    private static func upload(_ chain: Chain, params: Params, device: MTLDevice, label: String) -> (MTLTexture, MTLTexture)? {
        let w0 = chain.levels[0].width
        func tex(_ f: MTLPixelFormat, _ name: String) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: w0, height: w0, mipmapped: true)
            d.mipmapLevelCount = chain.levels.count
            d.usage = .shaderRead
            #if os(macOS)
            d.storageMode = device.hasUnifiedMemory ? .shared : .managed   // `.managed` does not exist on iOS
            #else
            d.storageMode = .shared
            #endif
            let t = device.makeTexture(descriptor: d)
            t?.label = "\(label).\(name)"
            return t
        }
        guard let ta = tex(.rgba8Unorm_srgb, "albedo"), let tn = tex(.rgba8Unorm, "normalDepth") else { return nil }
        let n = chain.grid
        let bases = (0 ..< n * n).map { basis(frameDirection(i: $0 % n, j: $0 / n, grid: n)) }
        func u8(_ x: Float) -> UInt8 { UInt8(clamping: Int((min(max(x, 0), 1) * 255).rounded())) }
        func srgb(_ x: Float) -> Float { x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1 / 2.4) - 0.055 }
        for (m, lv) in chain.levels.enumerated() {
            let w = lv.width, tile = w / n
            var a = [UInt8](repeating: 0, count: w * w * 4), nd = [UInt8](repeating: 0, count: w * w * 4)
            for y in 0 ..< w { for x in 0 ..< w {
                let i = y * w + x, b = bases[(y / tile) * n + x / tile]
                let c = lv.albedo[i], nrm = lv.normal[i]
                a[4 * i] = u8(srgb(c.x)); a[4 * i + 1] = u8(srgb(c.y)); a[4 * i + 2] = u8(srgb(c.z)); a[4 * i + 3] = u8(lv.coverage[i])
                nd[4 * i] = u8(simd_dot(nrm, b.right) * 0.5 + 0.5)
                nd[4 * i + 1] = u8(simd_dot(nrm, b.up) * 0.5 + 0.5)
                nd[4 * i + 2] = u8(lv.depth[i] * 0.5 + 0.5)
                nd[4 * i + 3] = u8(lv.flag[i])
            } }
            let region = MTLRegionMake2D(0, 0, w, w)
            ta.replace(region: region, mipmapLevel: m, withBytes: a, bytesPerRow: w * 4)
            tn.replace(region: region, mipmapLevel: m, withBytes: nd, bytesPerRow: w * 4)
        }
        return (ta, tn)
    }
}

// MARK: - The read-back chain

extension IlluminatoramaOctahedralImpostor {

    struct Level {
        let width: Int
        var albedo: [SIMD3<Float>], normal: [SIMD3<Float>], coverage: [Float], depth: [Float], flag: [Float]
        init(width: Int) {
            self.width = width
            let c = width * width
            albedo = .init(repeating: .zero, count: c); normal = .init(repeating: SIMD3(0, 1, 0), count: c)
            coverage = .init(repeating: 0, count: c); depth = .init(repeating: 0, count: c); flag = .init(repeating: 0, count: c)
        }
    }

    struct Chain {
        var levels: [Level]
        let grid: Int, frameSize: Int
        static let empty: Float = 1.0 / 512

        /// Push-pull: the coarsest mip's empty texels take their frame's covered mean; every finer
        /// empty texel takes its parent's (already filled) values. Coverage is untouched.
        mutating func fill() {
            guard let last = levels.indices.last else { return }
            var top = levels[last]
            let tile = top.width / grid
            for f in 0 ..< grid * grid {
                let tx = (f % grid) * tile, ty = (f / grid) * tile
                var cs = SIMD3<Float>.zero, ns = SIMD3<Float>.zero, ds: Float = 0, fl: Float = 0, w: Float = 0, best: Float = 0
                for y in ty ..< ty + tile { for x in tx ..< tx + tile {
                    let i = y * top.width + x, c = top.coverage[i]
                    guard c > Self.empty else { continue }
                    cs += top.albedo[i] * c; ns += top.normal[i] * c; ds += top.depth[i] * c; w += c
                    if c > best { best = c; fl = top.flag[i] }
                } }
                guard w > 0 else { continue }
                let nn = simd_length(ns) > 1e-6 ? simd_normalize(ns) : SIMD3<Float>(0, 1, 0)
                for y in ty ..< ty + tile { for x in tx ..< tx + tile {
                    let i = y * top.width + x
                    guard top.coverage[i] <= Self.empty else { continue }
                    top.albedo[i] = cs / w; top.normal[i] = nn; top.depth[i] = ds / w; top.flag[i] = fl
                } }
            }
            levels[last] = top
            for l in stride(from: last - 1, through: 0, by: -1) {
                let parent = levels[l + 1]
                var lv = levels[l]
                for y in 0 ..< lv.width { for x in 0 ..< lv.width {
                    let i = y * lv.width + x
                    guard lv.coverage[i] <= Self.empty else { continue }
                    let p = (y / 2) * parent.width + x / 2
                    lv.albedo[i] = parent.albedo[p]; lv.normal[i] = parent.normal[p]
                    lv.depth[i] = parent.depth[p]; lv.flag[i] = parent.flag[p]
                } }
                levels[l] = lv
            }
        }

        /// Castaño's coverage-preserving mips, per frame: scale each mip's coverage until the share of
        /// its texels at or over `cutoff` matches mip 0's.
        mutating func keepCoverage(cutoff: Float) {
            guard levels.count > 1 else { return }
            let w0 = levels[0].width, tile0 = w0 / grid
            for f in 0 ..< grid * grid {
                var pass = 0
                let tx = (f % grid) * tile0, ty = (f / grid) * tile0
                for y in ty ..< ty + tile0 { for x in tx ..< tx + tile0 where levels[0].coverage[y * w0 + x] >= cutoff { pass += 1 } }
                let target = Float(pass) / Float(tile0 * tile0)
                for l in 1 ..< levels.count {
                    let w = levels[l].width, tile = w / grid
                    let ox = (f % grid) * tile, oy = (f / grid) * tile
                    var cov: [Float] = []
                    cov.reserveCapacity(tile * tile)
                    for y in oy ..< oy + tile { for x in ox ..< ox + tile { cov.append(levels[l].coverage[y * w + x]) } }
                    func share(_ s: Float) -> Float {
                        Float(cov.reduce(0) { $0 + (min($1 * s, 1) >= cutoff ? 1 : 0) }) / Float(cov.count)
                    }
                    var lo: Float = 0.25, hi: Float = 16
                    for _ in 0 ..< 18 { let mid = (lo + hi) * 0.5; if share(mid) < target { lo = mid } else { hi = mid } }
                    let s = (lo + hi) * 0.5
                    for y in oy ..< oy + tile { for x in ox ..< ox + tile {
                        let i = y * w + x
                        levels[l].coverage[i] = min(levels[l].coverage[i] * s, 1)
                    } }
                }
            }
        }

        /// Every frame's card (K points, frame-plane units of extent·R, counter-clockwise).
        func fitCards(params: Params, level: Int, k: Int) -> [SIMD2<Float>] {
            let lv = levels[level], tile = lv.width / grid
            let c = SIMD3(params.sphere.x, params.sphere.y, params.sphere.z), r = params.sphere.w, ext = params.extent
            let dirs = (0 ..< grid * grid).map { frameDirection(i: $0 % grid, j: $0 / grid, grid: grid) }
            let bases = dirs.map(basis)
            // Each frame's silhouette texels, lifted to 3D by their recorded depth.
            let edges: [[SIMD3<Float>]] = (0 ..< grid * grid).map { f in
                let b = bases[f], ox = (f % grid) * tile, oy = (f / grid) * tile
                func covered(_ x: Int, _ y: Int) -> Bool {
                    x >= 0 && y >= 0 && x < tile && y < tile && lv.coverage[(oy + y) * lv.width + ox + x] > Self.empty
                }
                var pts: [SIMD3<Float>] = []
                for y in 0 ..< tile { for x in 0 ..< tile where covered(x, y) {
                    guard !covered(x - 1, y) || !covered(x + 1, y) || !covered(x, y - 1) || !covered(x, y + 1) else { continue }
                    let a = (Float(x) + 0.5) / Float(tile) * 2 - 1, bb = 1 - (Float(y) + 0.5) / Float(tile) * 2
                    let h = lv.depth[(oy + y) * lv.width + ox + x]
                    pts.append(c + (b.right * a + b.up * bb) * (ext * r) + b.d * (h * r))
                } }
                return pts
            }
            // Margin: one fit-level texel (corner vs centre) plus a mip-0 texel, plus 1.5 %.
            let margin = 2 / Float(tile) + 2 / Float(frameSize) + 0.015
            var out: [SIMD2<Float>] = []
            out.reserveCapacity(grid * grid * k)
            for f in 0 ..< grid * grid {
                let i = f % grid, j = f / grid, b = bases[f]
                var views: [SIMD3<Float>] = []
                for si in [-0.5, 0, 0.5] as [Float] { for sj in [-0.5, 0, 0.5] as [Float] {
                    let uv = simd_clamp(SIMD2(Float(i) + si, Float(j) + sj) / Float(grid - 1), SIMD2(repeating: 0), SIMD2(repeating: 1))
                    views.append(hemiDecode(uv))
                } }
                if i == 0 || j == 0 || i == grid - 1 || j == grid - 1 {   // a horizon frame is also used from below
                    views += views.map { simd_normalize(SIMD3($0.x, -0.35, $0.z)) }
                }
                var hullPts: [SIMD2<Float>] = []
                for gj in max(0, j - 1) ... min(grid - 1, j + 1) { for gi in max(0, i - 1) ... min(grid - 1, i + 1) {
                    let src = edges[gj * grid + gi]
                    guard !src.isEmpty else { continue }
                    for v in views {
                        let vd = simd_dot(v, b.d)
                        guard vd > 0.05 else { continue }
                        var proj: [SIMD2<Float>] = []
                        proj.reserveCapacity(src.count)
                        for p in src {
                            let q = p - v * (simd_dot(p - c, b.d) / vd) - c
                            proj.append(SIMD2(simd_dot(q, b.right), simd_dot(q, b.up)) / (ext * r))
                        }
                        hullPts += Self.convexHull(proj)
                    }
                } }
                var poly = Self.enclose(Self.convexHull(hullPts), k: k)
                poly = Self.offset(poly, by: margin)
                if poly.isEmpty { poly = [.zero] }
                while poly.count < k { poly.append(poly[poly.count - 1]) }
                out += poly.prefix(k)
            }
            return out
        }

        /// Andrew's monotone chain, counter-clockwise, no collinear points.
        static func convexHull(_ pts: [SIMD2<Float>]) -> [SIMD2<Float>] {
            guard pts.count > 2 else { return pts }
            let s = pts.sorted { $0.x < $1.x || ($0.x == $1.x && $0.y < $1.y) }
            func cross(_ o: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
                (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
            }
            var lower: [SIMD2<Float>] = [], upper: [SIMD2<Float>] = []
            for p in s {
                while lower.count >= 2 && cross(lower[lower.count - 2], lower[lower.count - 1], p) <= 0 { lower.removeLast() }
                lower.append(p)
            }
            for p in s.reversed() {
                while upper.count >= 2 && cross(upper[upper.count - 2], upper[upper.count - 1], p) <= 0 { upper.removeLast() }
                upper.append(p)
            }
            return Array(lower.dropLast() + upper.dropLast())
        }

        /// Close a convex CCW polygon in to `k` points that still enclose it: repeatedly drop the edge
        /// whose two neighbours, extended, meet with the least added area.
        static func enclose(_ poly: [SIMD2<Float>], k: Int) -> [SIMD2<Float>] {
            var h = poly
            func cross(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { a.x * b.y - a.y * b.x }
            while h.count > max(k, 3) {
                let n = h.count
                var best = -1, bestArea = Float.greatestFiniteMagnitude, bestX = SIMD2<Float>.zero
                for i in 0 ..< n {
                    let a = h[(i + n - 1) % n], b = h[i], c = h[(i + 1) % n], d = h[(i + 2) % n]
                    let e1 = b - a, e2 = c - d, den = cross(e1, e2)
                    guard abs(den) > 1e-12 else { continue }
                    let rr = c - b
                    let t = cross(rr, e2) / den, u = cross(rr, e1) / den
                    guard t > 0, u > 0 else { continue }
                    let x = b + e1 * t
                    let area = abs(cross(rr, x - b)) * 0.5
                    if area < bestArea { bestArea = area; best = i; bestX = x }
                }
                guard best >= 0 else { break }
                h[best] = bestX
                h.remove(at: (best + 1) % n)
            }
            return h
        }

        /// Push a convex CCW polygon's edges out by `m`.
        static func offset(_ poly: [SIMD2<Float>], by m: Float) -> [SIMD2<Float>] {
            let n = poly.count
            guard n >= 3 else { return poly }
            func outward(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> SIMD2<Float> {
                let e = b - a, l = simd_length(e)
                return l > 1e-9 ? SIMD2(e.y, -e.x) / l : .zero
            }
            return (0 ..< n).map { i in
                let n0 = outward(poly[(i + n - 1) % n], poly[i]), n1 = outward(poly[i], poly[(i + 1) % n])
                let k = 1 + simd_dot(n0, n1)
                return poly[i] + (k > 1e-3 ? (n0 + n1) * (m / k) : (n0 + n1) * m)
            }
        }
    }
}

#if canImport(AppKit) && !targetEnvironment(macCatalyst)
import AppKit
#else
import UIKit
#endif
import CoreGraphics
import Foundation
import Metal
import OSLog
import VisualizerCore

// ── ILLUMINATORAMA TEXTURE ATLAS (Phase 4.0 — albedo only) ──────────────────
//
// The Phase 2.6 scene extractor surfaces `SCNMaterial.diffuse.contents` as
// an *average colour* whenever the contents are an `NSImage` / `CGImage` —
// it has no path to actually sample the texture in the G-buffer shader. The
// effect on real scenes (Eggs's corrugated warehouse walls, Forest's bark,
// VintageDiner's tile + tabletop) is a uniform mid-grey wash where SceneKit
// would have shown rich textured surfaces.
//
// This file plugs that gap with a tiny atlas: a single `texture2d_array`
// holding up to `capacity` slices, each rendered from an `NSImage` /
// `CGImage` via Core Graphics. The G-buffer fragment shader samples the
// atlas at `instance.albedoTextureSlice` when `>= 0`; otherwise the
// existing per-instance `albedo` colour is used (the old code path is
// fully preserved for solid-colour materials).
//
// Format choice: `.bgra8Unorm_srgb` lets the GPU's texture unit decode
// sRGB → linear at sample time, which is exactly what the BRDF wants. The
// uploaded bytes are raw sRGB BGRA from NSImage's `bitmapImageRep`; no
// per-sample math needed in the shader.
//
// Size choice: 256×256 × 32 slices = 8 MB. Conservative first cut; bump
// capacity / slice size once Eggs / Forest / VintageDiner are profiled.
// `register(image:)` returns nil when the atlas is full — caller falls
// back to `extractMaterial`'s average-colour path.
//
// Phase 4.25 (issue #60 item 5) — ASPECT-CORRECT storage. The slices are a
// uniform SQUARE `texture2d_array`, but the G-buffer sampler is
// `address::repeat` and tiled materials lean on HARDWARE repeat over the full
// square. Aspect-correctness and hardware tiling are in genuine tension on a
// uniform-slice array, so we resolve it as follows:
//   • Each source image is LETTERBOXED into its slice preserving aspect, and
//     the filled fraction is recorded per-slice in `uvScaleBuffer` (a `float2`
//     table indexed by slice). A square source ⇒ uvScale (1,1).
//   • Square slices keep the hardware-`repeat` fast path — bit-identical to the
//     pre-aspect code, no seam.
//   • Non-square slices are tiled MANUALLY in the shader as `fract(uv)*uvScale`
//     (with a half-texel inset so the bilinear footprint never bleeds into the
//     empty letterbox band). This reintroduces a thin filter seam at tile
//     boundaries — but ONLY on the aspect-corrected (formerly squished)
//     textures, which previously rendered horizontally-squished AND
//     downsampled. The seam is the declared cost of keeping one uniform-size
//     slice array; the heavier alternatives (per-aspect bucketed arrays / a
//     packed 2D atlas with per-object UV rects) preserve hardware tiling but
//     cost a real packer + per-object UV rects — deferred as a follow-on.

@MainActor
public final class IlluminatoramaTextureAtlas {

    nonisolated static let log = Logger(subsystem: AppLog.subsystem,
                                     category: "illuminatoramaTextureAtlas")

    /// Side of each slice, in pixels. Source images are downsampled (or
    /// upsampled) to this resolution at registration time.
    public let sliceSize: Int
    /// Mip levels each slice carries: the full chain down to 1×1 (512² → 10). S1.1 —
    /// before this the atlases were single-level, so the G-buffer sampler's
    /// `mip_filter::linear` was inert and every minified floor sampled bilinear-only at
    /// level 0. Measured on the real Metal path at a grazing camera: the FAR floor band
    /// carried 23 % MORE high-frequency energy than the resolved foreground (9.54 vs
    /// 7.73) — an inversion that is pure minification aliasing.
    public let mipLevels: Int

    /// `floor(log2(n)) + 1` — the standard full chain.
    nonisolated static func mipLevelCount(for sliceSize: Int) -> Int {
        max(1, Int(floor(log2(Double(max(1, sliceSize))))) + 1)
    }
    /// Current number of slices the atlas can hold. Grows on demand —
    /// reads via the public property; the underlying texture is
    /// reallocated when the cap is exceeded.
    public private(set) var capacity: Int
    /// The underlying `texture2d_array` bound into the G-buffer fragment
    /// shader. Mutable because growth re-allocates the texture and blits
    /// existing slices over. The renderer re-binds it each draw so
    /// reassignment is safe.
    public private(set) var texture: MTLTexture
    /// Phase 4.25 (issue #60 item 5) — per-slice UV scale, indexed by slice.
    /// Each entry is the fraction of the square slice the *aspect-preserved*
    /// (letterboxed) image fills: `(1, 1)` for a square source, `(1, 0.25)`
    /// for a 4:1 wide brick/tile, `(0.25, 1)` for a 1:4 tall plank. The
    /// G-buffer shader reads `uvScale[slice]` and, when it isn't `(1,1)`,
    /// tiles manually with `fract(uv) * uvScale` so a non-square texture reads
    /// at its true aspect instead of being squished into the square. Square
    /// slices keep the hardware-`repeat` fast path (no seam) — see the file
    /// header for the aspect-vs-hardware-tiling tradeoff. `SIMD2<Float>` is an
    /// 8-byte stride that matches Metal `float2` exactly (no SIMD3/float3
    /// padding trap). Mutable: `grow()` re-allocates it alongside the texture.
    public private(set) var uvScaleBuffer: MTLBuffer
    /// S2.5 — per-slice MEAN of the slice's contents **in the space the shader samples**
    /// (i.e. linear for the sRGB albedo atlas, raw for the non-colour atlas), as
    /// `float4(mean.r, mean.g, mean.b, valid)`.
    ///
    /// This is μ for the variance-preserving hex blend (`sampleAtlasHex`). A weighted
    /// average of three i.i.d. taps has variance `σ²·Σwᵢ²` — up to **3× less** than one
    /// tap at a triangle centroid — which is the mechanism by which the naive linear
    /// blend visibly flattens a floor's contrast. Restoring it needs the *distribution*
    /// mean, not the local one: `out = μ + (blend − μ)/√(Σwᵢ²)`.
    ///
    /// **Why the host and not the coarsest mip.** Mikkelsen's paper takes μ from the top
    /// mip, which is wrong here twice over: the albedo atlas is `bgra8Unorm_srgb` so the
    /// hardware returns `srgbToLinear(mean_srgb)` where we need `mean(srgbToLinear)` — a
    /// Jensen bias that is always *darker* than the true linear mean, so rescaling around
    /// it would systematically brighten every de-repeated surface — and a letterboxed
    /// slice's coarse levels average the wrap-fill padding in. Computed here from the
    /// level-0 bytes over the VALID (non-letterbox) sub-rect, in linear space, it is exact.
    ///
    /// `w == 0` means "no mean recorded" (an unwritten slot, or a live/blitted slice whose
    /// contents the host never saw) and the shader then falls back to the plain linear
    /// blend. Fail-safe by construction: the zero-filled default buffer disables the
    /// rescale rather than rescaling around black.
    public private(set) var sliceMeanBuffer: MTLBuffer

    private let device: MTLDevice
    private let blitQueue: MTLCommandQueue
    let pixelFormat: MTLPixelFormat
    var nextSlice: Int = 0
    /// Cache keyed by the SCNMaterialProperty contents' identity, so a
    /// single shared `NSImage` referenced by many materials gets uploaded
    /// once. `slice == nil` means "we tried this content and it failed to
    /// convert" — skip future attempts.
    ///
    /// The entry RETAINS the keyed object: `ObjectIdentifier` is just the
    /// object's address, so caching it for a transient image (a procedural
    /// bake's fresh `CGImage`, released right after registration) left a
    /// stale key that a LATER image could collide with when the allocator
    /// recycled the address — a false cache HIT returning the dead image's
    /// slice. Symptom: a material randomly wearing another material's
    /// texture, stable within a run but flipping across runs with allocator
    /// state (Daydream's bistable washed-white lawn / "two stable exterior
    /// regimes"). Retaining the object pins the address for the cache's
    /// lifetime, so a live key can never alias. `reset()` releases them.
    struct SliceCacheEntry { let retained: AnyObject; let slice: Int32? }
    var sliceForObject: [ObjectIdentifier: SliceCacheEntry] = [:]

    /// Pixel format passed at init. Use `.bgra8Unorm_srgb` for colour
    /// (diffuse / albedo / emission) so the GPU sampler decodes sRGB → linear
    /// automatically. Use `.bgra8Unorm` (no sRGB) for non-colour data —
    /// metallic, roughness, normal maps — where applying a gamma curve
    /// would distort the values.
    public init(device: MTLDevice,
                pixelFormat: MTLPixelFormat = .bgra8Unorm_srgb,
                sliceSize: Int = 256,
                capacity: Int = 64) throws {
        self.pixelFormat = pixelFormat
        let d = MTLTextureDescriptor()
        d.textureType = .type2DArray
        d.pixelFormat = pixelFormat
        d.width = sliceSize
        d.height = sliceSize
        d.arrayLength = capacity
        // S1.1 — the full chain. Static slices have every level filled from Core Graphics
        // in `upload`, so `.renderTarget` is here ONLY so `generateMipmaps` can regenerate
        // a LIVE slice's chain (`blitLiveSlice`), which the driver implements with render
        // passes.
        d.mipmapLevelCount = Self.mipLevelCount(for: sliceSize)
        d.usage = [.shaderRead, .renderTarget]
        // `.managed` would let us upload via blit on Intel; on Apple Silicon
        // `.shared` and `.managed` perform identically. Use `.shared` so
        // `texture.replace(region:…)` works directly without a blit encoder.
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d),
              let q = device.makeCommandQueue(), // gpu-ok: one-time setup; atlas is not a solver, no SimEngine needed
              let uv = Self.makeUVScaleBuffer(device: device, capacity: capacity),
              let mn = Self.makeSliceMeanBuffer(device: device, capacity: capacity) else {
            throw IlluminatoramaError.bufferAllocationFailed("albedoAtlas")
        }
        t.label = "Illuminatorama.albedoAtlas"
        q.label = "Illuminatorama.blitQueue"
        self.texture = t
        self.blitQueue = q
        self.uvScaleBuffer = uv
        self.sliceMeanBuffer = mn
        self.device = device
        self.sliceSize = sliceSize
        self.mipLevels = Self.mipLevelCount(for: sliceSize)
        self.capacity = capacity
    }

    /// Allocate a per-slice `float2` UV-scale buffer initialised to `(1, 1)`
    /// (square / hardware-repeat fast path) for every slot. Slots are
    /// overwritten by `upload(cgImage:to:)` as real images register; the
    /// default keeps any slot that's bound-but-never-written reading as a
    /// plain square sample.
    private static func makeUVScaleBuffer(device: MTLDevice, capacity: Int) -> MTLBuffer? {
        let stride = MemoryLayout<SIMD2<Float>>.stride   // 8 bytes == Metal float2
        guard let buf = device.makeBuffer(length: stride * capacity,
                                          options: .storageModeShared) else { return nil }
        buf.label = "Illuminatorama.atlasUVScale"
        let p = buf.contents().bindMemory(to: SIMD2<Float>.self, capacity: capacity)
        for i in 0..<capacity { p[i] = SIMD2<Float>(1, 1) }
        return buf
    }

    /// S2.5 — per-slice mean table, ZERO-filled. `w == 0` ⇒ "unknown", which the shader
    /// reads as "skip the variance-preserving rescale and blend linearly". So a slot that
    /// is bound-but-never-uploaded (or a live-blitted one) can never rescale around a
    /// bogus μ; it just gets the pre-S2.5 behaviour.
    private static func makeSliceMeanBuffer(device: MTLDevice, capacity: Int) -> MTLBuffer? {
        let stride = MemoryLayout<SIMD4<Float>>.stride   // 16 bytes == Metal float4
        guard let buf = device.makeBuffer(length: stride * capacity,
                                          options: .storageModeShared) else { return nil }
        buf.label = "Illuminatorama.atlasSliceMean"
        let p = buf.contents().bindMemory(to: SIMD4<Float>.self, capacity: capacity)
        for i in 0..<capacity { p[i] = SIMD4<Float>(0, 0, 0, 0) }
        return buf
    }

    /// sRGB → linear, per the IEC 61966-2-1 curve the GPU's `_srgb` texture view applies.
    /// 256-entry table: the mean is a sum over `sliceSize²` texels and a per-texel `pow`
    /// would dominate registration.
    nonisolated static let srgbToLinear256: [Float] = (0..<256).map { i in
        let c = Float(i) / 255.0
        return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }
    nonisolated static let identity256: [Float] = (0..<256).map { Float($0) / 255.0 }

    /// Drop the slice-allocation table. Underlying texture stays allocated
    /// for re-use; the old slices simply become "free" for future
    /// `register(image:)` calls to overwrite. Called on scene switch by
    /// the extractor.
    public func reset() {
        nextSlice = 0
        sliceForObject.removeAll(keepingCapacity: true)
        freeSlices.removeAll(keepingCapacity: true)
    }

    /// Slots explicitly RETURNED by the host — e.g. a slider-customized material whose
    /// params changed, leaving the old bake unreachable. `register` reuses these before
    /// consuming a fresh slot, so churned custom materials stop growing the atlas
    /// unboundedly (the terrazzo-slider issue). Any content-cache entry pointing at the
    /// freed slot is dropped (releasing its retained image).
    var freeSlices: [Int32] = []
    /// TEST-OBSERVABLE: how many freed slots are currently awaiting reuse.
    public var freeSliceCount: Int { freeSlices.count }

    /// **A/B ABLATION INSTRUMENT** — mark every slice's mean "unknown", which is exactly the
    /// fail-safe path `sampleAtlasHex` already has, i.e. it puts the sampler back on the
    /// pre-S2.5 plain linear blend. This exists so a GPU test can measure the linear and the
    /// variance-preserving arms **in one run, against the same bake and the same exposure
    /// history**, without a production dial that would otherwise be a permanently-shipped
    /// lever nobody moves. Undone by re-registering the material (or reloading the scene).
    public func markAllSliceMeansUnknownForAblation() {
        let p = sliceMeanBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: capacity)
        for i in 0..<capacity { p[i].w = 0 }
    }

    public func freeSlice(_ slice: Int32) {
        guard slice >= 0, Int(slice) < nextSlice, !freeSlices.contains(slice) else { return }
        sliceForObject = sliceForObject.filter { $0.value.slice != slice }
        freeSlices.append(slice)
    }

    /// Try to surface a slice index for the supplied SCNMaterialProperty
    /// contents. Returns `nil` if the contents can't be converted, if the
    /// atlas is full, or if no contents were supplied. Cached per content
    /// identity — repeat calls for the same image are O(1).
    public func register(contents: Any?, role: SliceRole = .generic) -> Int32? {
        switch resolve(contents) {
        case .none: return nil
        case .cached(let slice): return slice
        case .image(let key, let keyObject, let cg):
            guard let prepared = Self.prepare(cg, sliceSize: sliceSize, mipLevels: mipLevels,
                                              pixelFormat: pixelFormat, role: role) else {
                sliceForObject[key] = SliceCacheEntry(retained: keyObject, slice: nil)
                return nil
            }
            return place(prepared, key: key, keyObject: keyObject)
        }
    }

    /// Reserve a fresh, uninitialised slice and return its index — for a
    /// LIVE (per-frame-updated) texture binding rather than a one-shot CGImage
    /// upload. The caller owns refreshing it each frame via
    /// `blitLiveSlice(_:from:on:)`. The slot is left at the default `uvScale`
    /// (1,1) so the shader samples it as a plain square. Returns nil only if
    /// the atlas is full and can't grow.
    ///
    /// Used by the Tennis Ball Painter to bind its GPU paint-accumulation
    /// textures (the wall canvas, the floor spatter sheet, and each ball's own
    /// localized stain texture) directly into the Illuminatorama material, so
    /// the accumulating painting and the per-ball contact-patch stains are
    /// sampled by the renderer with no CPU round-trip.
    public func reserveLiveSlice() -> Int32? {
        if nextSlice >= capacity {
            guard growForOneMoreSlice() else {
                Self.log.warning("Atlas exhausted reserving live slice at capacity=\(self.capacity, privacy: .public)")
                return nil
            }
        }
        let slice = Int32(nextSlice)
        nextSlice += 1
        // S2.5 — a live slice's contents never pass through the host, so there is no μ for
        // it. Mark it unknown (w = 0) so `sampleAtlasHex` blends linearly rather than
        // rescaling around a stale predecessor's mean if this slot was recycled.
        sliceMeanBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: capacity)[Int(slice)]
            = SIMD4<Float>(0, 0, 0, 0)
        // Default this slice to mid-grey so a binding that hasn't been blitted
        // yet (the one-frame warmup) reads as a neutral surface, not garbage.
        let region = MTLRegionMake3D(0, 0, 0, sliceSize, sliceSize, 1)
        let bytesPerRow = sliceSize * 4
        let mid = [UInt8](repeating: 160, count: sliceSize * sliceSize * 4)
        mid.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            texture.replace(region: region, mipmapLevel: 0, slice: Int(slice),
                            withBytes: base, bytesPerRow: bytesPerRow,
                            bytesPerImage: bytesPerRow * sliceSize)
        }
        return slice
    }

    /// Copy a live source texture (same width/height as `sliceSize`, a
    /// blit-compatible BGRA8 format) into atlas `slice` on the supplied command
    /// buffer. `bgra8Unorm` ↔ `bgra8Unorm_srgb` are blit-compatible (identical
    /// byte layout; the sRGB-ness is a sampling-time view), so a kernel that
    /// writes encoded sRGB bytes into a `bgra8Unorm` source resolves correctly
    /// when sampled through this `bgra8Unorm_srgb` atlas. No `waitUntilCompleted`
    /// — the caller's render command buffer carries the blit.
    public func blitLiveSlice(_ slice: Int32, from src: MTLTexture,
                              on cb: MTLCommandBuffer) {
        guard slice >= 0, Int(slice) < capacity,
              src.width == sliceSize, src.height == sliceSize,
              let blit = cb.makeBlitCommandEncoder() else { return }
        blit.label = "Illuminatorama.atlas.liveBlit"
        blit.copy(from: src, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: sliceSize, height: sliceSize, depth: 1),
                  to: texture, destinationSlice: Int(slice), destinationLevel: 0,
                  destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
    }

    /// Draw `cgImage` into `slice` (every mip level, its mean, its UV scale). Returns `true` on success.
    private func upload(cgImage: CGImage, to slice: Int) -> Bool {
        guard let prepared = Self.prepare(cgImage, sliceSize: sliceSize, mipLevels: mipLevels, pixelFormat: pixelFormat) else {
            Self.log.error("CGContext init failed for slice \(slice, privacy: .public)")
            return false
        }
        commit(prepared, to: slice)
        return true
    }

    /// Most slices an atlas may hold (1.3 GB of `bgra8` 512² slices with mips).
    static let maxCapacity = 1024

    /// The capacity the next growth goes to: a QUARTER more (at least 32 slices), not double.
    /// Doubling left up to half of every atlas empty for the life of the document — on 4000 Sunset
    /// the non-colour atlas grew 256 → 512 to hold 296 slices, ~270 MB of graphics memory nothing
    /// ever wrote (Daydream DH-1784). A step of a quarter wastes at most a fifth; the price is
    /// a few more one-shot copies while a scene loads.
    static func grownCapacity(from capacity: Int) -> Int {
        min(maxCapacity, capacity + max(32, capacity / 4))
    }

    /// Grow so one more slice fits. `false` when the atlas is at `maxCapacity` or allocation failed.
    func growForOneMoreSlice() -> Bool {
        capacity < Self.maxCapacity && grow(to: Self.grownCapacity(from: capacity))
    }

    /// Reallocate the underlying texture at a larger `arrayLength`,
    /// blitting existing slices into the new texture. Returns `false` if
    /// allocation or blit setup fails (caller falls back to "atlas full"
    /// behaviour). Synchronous because in-flight command buffers retain
    /// the old texture; the new texture takes over on subsequent draws.
    func grow(to newCapacity: Int) -> Bool {
        guard newCapacity > capacity else { return false }
        let d = MTLTextureDescriptor()
        d.textureType = .type2DArray
        d.pixelFormat = pixelFormat
        d.width = sliceSize
        d.height = sliceSize
        d.arrayLength = newCapacity
        d.mipmapLevelCount = mipLevels
        d.usage = [.shaderRead, .renderTarget]
        d.storageMode = .shared
        guard let newTex = device.makeTexture(descriptor: d),
              let cb = blitQueue.makeFaultNamedCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else {
            return false
        }
        newTex.label = "Illuminatorama.albedoAtlas[grown=\(newCapacity)]"
        // Copy slice 0..nextSlice from old texture into new texture at the
        // same indices. `nextSlice` is "the next slot to write", so it's
        // also the count of in-use slices.
        //
        // EVERY MIP LEVEL, not just level 0. Before S2.5 this loop copied level 0 alone,
        // so a single atlas growth silently left every already-registered slice with an
        // UNDEFINED mip chain — i.e. it threw away exactly the chain S1.1 exists to build,
        // and only for scenes big enough to grow past the initial capacity (never a test).
        for slice in 0..<nextSlice {
            for level in 0..<mipLevels {
                let n = max(1, sliceSize >> level)
                blit.copy(from: texture,
                          sourceSlice: slice, sourceLevel: level,
                          sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                          sourceSize: MTLSize(width: n, height: n, depth: 1),
                          to: newTex,
                          destinationSlice: slice, destinationLevel: level,
                          destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            }
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted() // gpu-ok: atlas-grow is a one-shot setup, not per-frame
        // Grow the per-slice UV-scale table in lockstep with the texture:
        // carry the in-use entries (0..<nextSlice) forward, default the rest to
        // (1,1). CPU-side copy of a tiny shared buffer — no GPU blit needed.
        guard let newUV = Self.makeUVScaleBuffer(device: device, capacity: newCapacity),
              let newMean = Self.makeSliceMeanBuffer(device: device, capacity: newCapacity) else {
            return false
        }
        let oldP = uvScaleBuffer.contents().bindMemory(to: SIMD2<Float>.self, capacity: capacity)
        let newP = newUV.contents().bindMemory(to: SIMD2<Float>.self, capacity: newCapacity)
        for i in 0..<nextSlice { newP[i] = oldP[i] }
        uvScaleBuffer = newUV
        let oldM = sliceMeanBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: capacity)
        let newM = newMean.contents().bindMemory(to: SIMD4<Float>.self, capacity: newCapacity)
        for i in 0..<nextSlice { newM[i] = oldM[i] }
        sliceMeanBuffer = newMean
        Self.log.info("Atlas grew \(self.capacity, privacy: .public) → \(newCapacity, privacy: .public) slices")
        texture = newTex
        capacity = newCapacity
        return true
    }

    static func cgImage(from image: PlatformImage) -> CGImage? {
        image.platformCGImage
    }
}

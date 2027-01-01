import Foundation
import Metal

/// **Tiled light masks for the deferred lighting kernel (Daydream DH-1625)** — the host half. The work is the
/// GPU's: `illumi_light_tiles` (`Shaders/IlluminatoramaLightBounds.metal`, where the mechanism and the
/// conservativeness argument live) runs one thread per 16 px tile just before `illumi_lighting`, reads the
/// tile's depth range and the frame's light buffers, and writes one bit per light per tile into
/// `shd.lightBoundsBuffer`, which the lighting kernel reads at `buffer(12)`. `lightScreenCullEnabled = false`
/// makes it write all-ones (the A/B lever; `VIZ_PERF_AB=nolightcull`). Nothing here is computed on the CPU.
extension IlluminatoramaRenderer {
    /// Keep in step with `kLightTileSize` / `kLightTileWords` (IlluminatoramaLightTiles.h).
    static let lightTileSize = 16, lightTileWords = 4

    /// A/B lever (DH-1977): the tile masks also apply the light layers. Off ⇒ reach only, as before.
    nonisolated(unsafe) public static var lightTileLayersEnabled = true

    /// A/B lever for the above.
    nonisolated(unsafe) public static var lightTileDropsGridWindows = true

    /// Threads per threadgroup for the light-tile kernel (nil = the pipeline's maximum). A/B lever.
    nonisolated(unsafe) public static var lightTileThreadgroupMax: Int? = 256

    /// 64 threads a tile, each reading four pixels, in place of one thread reading all 256 in turn (DH-2173): 0.29 to 0.36 ms of a 4K frame. Same masks and lists. Off for a bench.
    nonisolated(unsafe) public static var lightTilesParallel = true
    /// … where the GPU combines answers across a simdgroup: Apple 7 (A14, M1) and later. Older ones keep a thread a tile.
    var lightTilesRunParallel: Bool { Self.lightTilesParallel && (device.supportsFamily(.apple7) || device.supportsFamily(.mac2)) }

    /// Run a tile kernel over the frame: a threadgroup a tile (`…_parallel`, whose threadgroup memory it sizes), or a thread a tile.
    func dispatchLightTileKernel(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState, tilesWide: Int, tilesHigh: Int, scratch: [Int]) {
        guard lightTilesRunParallel else {
            return dispatch(enc, pipeline: pipe, width: tilesWide, height: tilesHigh, maxThreadsOverride: Self.lightTileThreadgroupMax)
        }
        // (16 simdgroups at most: 64 threads, 4 wide)
        for (i, stride) in scratch.enumerated() { enc.setThreadgroupMemoryLength(max(16, 16 * stride), index: i) }
        enc.dispatchThreadgroups(MTLSize(width: tilesWide, height: tilesHigh, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: Self.lightTileSize / 2, height: Self.lightTileSize / 2, depth: 1))
    }

    /// Encode the tile kernel into `cb`, ahead of the lighting pass. Always leaves `shd.lightBoundsBuffer`
    /// holding a mask for every tile of the internal frame, so the lighting kernel binds it unconditionally.
    func encodeLightScreenBounds(_ cb: MTLCommandBuffer) {
        guard let depth = gbs.depthTexture else { return }
        let tilesWide = (depth.width + Self.lightTileSize - 1) / Self.lightTileSize
        let tilesHigh = (depth.height + Self.lightTileSize - 1) / Self.lightTileSize
        let length = max(1, tilesWide * tilesHigh) * (Self.lightTileWords + 1) * MemoryLayout<UInt32>.stride
        /// "Every light, everywhere" — the pre-DH-1625 behaviour — for a frame the kernel cannot serve.
        func allLights() {
            let ones = [UInt32](repeating: .max, count: length / MemoryLayout<UInt32>.stride)
            shd.lightBoundsBuffer = ones.withUnsafeBytes {
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }
            shd.lightBoundsBuffer?.label = "Illuminatorama.lightTiles.allLights"
        }
        guard let pipe = engine.pipelineCache.pipelineState(name: lightTilesRunParallel ? "illumi_light_tiles_parallel" : "illumi_light_tiles", device: device) else {
            return allLights()
        }
        // Resized (never rewritten by the CPU): an in-flight frame keeps the buffer it was encoded with alive.
        if shd.lightBoundsBuffer?.length != length || shd.lightBoundsBuffer?.storageMode != .private {
            shd.lightBoundsBuffer = device.makeBuffer(length: length, options: .storageModePrivate)
            shd.lightBoundsBuffer?.label = "Illuminatorama.lightTiles"
        }
        // No point, spot or area light: the lighting kernel's light loops run zero times, so the masks are
        // never read (the buffer stays bound). Skips a full-depth-buffer pass (5.5 ms on an iPhone 15 Pro board).
        if pointLights.isEmpty && spotLights.isEmpty && areaLights.isEmpty { return }
        guard let masks = shd.lightBoundsBuffer, let enc = timedComputeEncoder(cb, "lighting.tiles") else {
            return allLights()
        }
        enc.label = "Illuminatorama.lighting.tiles"
        enc.setComputePipelineState(pipe)
        enc.setBuffer(frameUniformBuffer, offset: 0, index: 0)
        enc.setBuffer(pointLightBuffer, offset: 0, index: 1)
        enc.setBuffer(spotLightBuffer, offset: 0, index: 3)
        enc.setBuffer(areaLightBuffer, offset: 0, index: 4)
        enc.setBuffer(masks, offset: 0, index: 12)
        // Bit 1: the light-layer plane is bound, and the tile refuses the lights none of its pixels share a
        // layer with (DH-1977). `lightTileLayersEnabled` is the A/B lever.
        var enabled: UInt32 = lightScreenCullEnabled ? 1 : 0
        if Self.lightTileLayersEnabled, let layer = gbs.gbufferLayer, layer.width == depth.width, layer.height == depth.height {
            enabled |= 2
            enc.setTexture(layer, index: 4)
        } else {
            enc.setTexture(gbs.gbufferLayer, index: 4)
        }
        // Bit 2: the live bounced-light grid stands in for the windows indoors (the lighting kernel's own test), so an indoor
        // tile lists none of them (Daydream DH-2027).
        if enabled & 2 != 0, Self.lightTileDropsGridWindows, liveGIReadable, lgi.grid.params.z > 0.5 { enabled |= 4 }
        enc.setBytes(&enabled, length: MemoryLayout<UInt32>.stride, index: 13)
        enc.setTexture(depth, index: 3)
        // DH-1977 — 256 threads a group, not the pipeline's maximum: 0.88 -> 0.52 ms on a 132 x 75 tile grid
        // (128 and 64 measure the same as 256; the same cap the lighting kernel takes).
        dispatchLightTileKernel(enc, pipe, tilesWide: tilesWide, tilesHigh: tilesHigh, scratch: [8, 16, 4])
        enc.endEncoding()
    }
}

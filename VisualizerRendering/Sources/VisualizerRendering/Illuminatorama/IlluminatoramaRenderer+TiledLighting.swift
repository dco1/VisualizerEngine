import Foundation
import Metal

/// Tile-listed split lighting's pipelines and buffers (`IlluminatoramaRenderer+TiledLighting.swift`).
struct IlluminatoramaTiledLighting {
    /// `locals` runs on list 0 and `bulbs` (no rectangular light in it) on lists 5, 7, 8; `base` on `baseTileLists`: 1...4 (full, room, outdoors, garden), 6 and 10 (room, yard with any material).
    typealias Pipelines = (locals: MTLComputePipelineState, bulbs: [MTLComputePipelineState], base: [MTLComputePipelineState])
    var key: String?
    var pipelines: Pipelines?
    /// The windows in a room's smooth surfaces, and what they are written to (DH-2138).
    var windows: MTLComputePipelineState?
    var windowsTexture: MTLTexture?
    /// The lists, back to back, `capacity` tiles each.
    var lists: MTLBuffer?
    var capacity = 0
    /// Each list's indirect dispatch: written 0, 1, 1 by the CPU, counted by the GPU; one buffer per frame in flight.
    var args: [MTLBuffer] = []
    var argsThisFrame: MTLBuffer?
}

/// **Split lighting on tile lists** (Daydream DH-2016). `illumi_light_tile_lists` sorts the frame's 16 px tiles by what is
/// in them, and each of split lighting's kernels runs only where it is needed: the lamps' kernel on tiles a lamp reaches,
/// the base kernel in the smallest form that draws the tile. A tile GPU sizes every thread for the widest path compiled in,
/// so a bare wall otherwise pays for cloth, grain, leaves, hair and sky. Same pixels.
extension IlluminatoramaRenderer {

    /// Off by default: a host opts in, beside `splitLightingEnabled`.
    nonisolated(unsafe) public static var tiledLightingEnabled = false

    /// The tile lists' kernels with what a pixel carries in 16 bits (`illumi_lighting_half`, Daydream DH-2065): a light value moves
    /// by at most a few parts in a thousand. Off by default: a host opts in, beside `tiledLightingEnabled`.
    nonisolated(unsafe) public static var halfLightingEnabled = false

    /// Whether the last lighting pass ran the 16-bit kernels.
    public var halfLightingActive: Bool { tiledLightingActive && gbs.tiledLighting.key?.hasPrefix(Self.halfKey) == true }
    static let halfKey = "half-"

    /// Whether the last lighting pass ran on tile lists (for tests and benches).
    public var tiledLightingActive: Bool { Self.tiledLightingEnabled && splitLightingActive && gbs.tiledLighting.pipelines != nil }

    /// Tiles in each list of the last frame the GPU finished with this ring slot (diagnostic).
    public var tiledLightingCounts: [Int] {
        guard let a = gbs.tiledLighting.argsThisFrame else { return [] }
        let p = a.contents().bindMemory(to: UInt32.self, capacity: Self.tileListCount * 3)
        return (0..<Self.tileListCount).map { Int(p[$0 * 3]) }
    }

    static let tileListCount = 11
    /// The list each `bulbs` kernel runs on, and what its tiles cannot contain: rectangular lights (`kLFArea`), a surface within
    /// 10 opening radii of a lamp (bit 21), within 20 (bit 22).
    static let bulbTileForms: [(list: Int, clear: UInt32)] = [(5, 1 << 2), (7, 1 << 2 | 1 << 21), (8, 1 << 2 | 3 << 21)]
    /// The list each entry of `baseTileForms` runs on.
    static let baseTileLists = [1, 2, 3, 4, 6, 10]
    /// The tiles `illumi_window_mirror` runs on, beside their base list (DH-2138).
    static let mirrorTileList = 9
    /// What each base list's tiles cannot contain (feature bits, IlluminatoramaLighting.metal `kLF…`), in `baseTileLists` order:
    /// full, room, outdoors, garden, room with any material, yard with any material. Bits 10, 11, 12: leaves, plush, lamp shades; bit 5: indoor surfaces;
    /// bit 14: surfaces outside every room (their grid lookup was compiled into every wall: 0.4 ms of a 4K kitchen).
    static let baseTileForms: [(clear: UInt32, noSky: Bool)] = {
        let special = IlluminatoramaLeanMaterials.all.subtracting(.coat).rawValue | 1 << 11 | 1 << 12
        let leaf: UInt32 = 1 << 10, indoor: UInt32 = 1 << 5, openAir: UInt32 = 1 << 14, coat = IlluminatoramaLeanMaterials.coat.rawValue
        return [(0, false), (special | leaf | openAir, true), (special | leaf | indoor, true), (special | coat | indoor, false), (openAir, true), (indoor, false)]
    }()

    /// The kernels, or nil: off, or one is still compiling (split lighting covers the whole frame meanwhile).
    func tiledLightingPipelines(rtSun: Bool, apertureGrid: Bool, sunPass: Bool) -> IlluminatoramaTiledLighting.Pipelines? {
        guard Self.tiledLightingEnabled, let lean = gbs.leanMasks else { return nil }
        let half = Self.halfLightingEnabled, function = half ? "illumi_lighting_half" : "illumi_lighting"
        let frameKey = (half ? Self.halfKey : "") + Self.lightingFeatureConstants(ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled,
                                                     rtSunShadow: rtSun, lean: lean).key + "-\(apertureGrid)\(sunPass)"
        if frameKey == gbs.tiledLighting.key, let p = gbs.tiledLighting.pipelines { return p }
        func variant(_ part: UInt32, clear: UInt32, noSky: Bool) -> MTLComputePipelineState? {
            let (key, cv) = Self.lightingFeatureConstants(ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled,
                                                          rtSunShadow: rtSun, lean: SIMD2(lean.x, lean.y & ~clear))
            var p = part, yes = true, sky = noSky, sun = sunPass && part != 1
            cv.setConstantValue(&p, type: .uint, index: 15)
            cv.setConstantValue(&sun, type: .bool, index: 17)
            cv.setConstantValue(&yes, type: .bool, index: 18)
            cv.setConstantValue(&sky, type: .bool, index: 19)
            let name = key + "-tiled\(part)\(sun ? "s" : "")\(noSky ? "n" : "")"
            return blockingLightingCompile || rtSun
                ? engine.pipelineCache.pipelineState(name: function, device: device, constants: cv, variantKey: name)
                : engine.pipelineCache.pipelineStateAsync(name: function, device: device, constants: cv, variantKey: name)
        }
        let basePart: UInt32 = apertureGrid ? 3 : 2
        // Every variant is asked for before any is tested, so they compile side by side.
        let locals = variant(1, clear: 0, noSky: false)
        let bulbs = Self.bulbTileForms.map { variant(1, clear: $0.clear, noSky: false) }.compactMap { $0 }
        // Rooms whose fill the grid (or nothing) brings: the kernel subtracts the environment's diffuse light again there,
        // cloth's share included, so tiles with no other surface need not work it out (`kLFSkyDiffuse`; 0.4 ms). (No traced pass wants it either: a frame that hands it over is not split.)
        let fillDropped: UInt32 = 262144 | 4194304   // kFrameFlagNoInteriorFill | kFrameFlagSheenTraced
        let roomClear: UInt32 = lean.x & fillDropped == fillDropped ? 1 << 15 : 0
        let base = Self.baseTileForms.map { variant(basePart, clear: $0.clear | ($0.clear & 1 << 14 != 0 ? roomClear : 0), noSky: $0.noSky) }.compactMap { $0 }
        let (key, cv) = Self.lightingFeatureConstants(ibl: iblEnabled, shadow: shadowsEnabled, dfg: dfgLUTEnabled, rtSunShadow: rtSun, lean: lean)
        let windows = blockingLightingCompile || rtSun
            ? engine.pipelineCache.pipelineState(name: "illumi_window_mirror", device: device, constants: cv, variantKey: key)
            : engine.pipelineCache.pipelineStateAsync(name: "illumi_window_mirror", device: device, constants: cv, variantKey: key)
        let group = Self.lightTileSize * Self.lightTileSize
        guard let locals, let windows, windows.maxTotalThreadsPerThreadgroup >= group, bulbs.count == Self.bulbTileForms.count, base.count == Self.baseTileForms.count, ([locals] + bulbs + base).allSatisfy({ $0.maxTotalThreadsPerThreadgroup >= group }) else {
            gbs.tiledLighting.key = nil; gbs.tiledLighting.pipelines = nil
            return nil
        }
        gbs.tiledLighting.key = frameKey
        gbs.tiledLighting.windows = windows
        gbs.tiledLighting.pipelines = (locals, bulbs, base)
        return gbs.tiledLighting.pipelines
    }

    /// Sort this frame's tiles into the lists, in the lighting encoder (its bindings are the ones the kernel reads),
    /// and clear the lamps' sum where no lamp reaches.
    func encodeLightingTileLists(_ enc: MTLComputeCommandEncoder, lampSum: MTLTexture) -> Bool {
        guard let pipe = engine.pipelineCache.pipelineState(name: lightTilesRunParallel ? "illumi_light_tile_lists_parallel" : "illumi_light_tile_lists", device: device), let windows = windowMirrorTexture() else { return false }
        let size = Self.lightTileSize
        let tilesWide = (gbs.hdrTexture.width + size - 1) / size, tilesHigh = (gbs.hdrTexture.height + size - 1) / size
        let tiles = tilesWide * tilesHigh, word = MemoryLayout<UInt32>.stride
        if gbs.tiledLighting.capacity != tiles || gbs.tiledLighting.lists == nil {
            gbs.tiledLighting.lists = device.makeBuffer(length: Self.tileListCount * tiles * word, options: .storageModePrivate)
            gbs.tiledLighting.lists?.label = "Illuminatorama.lighting.tileLists"
            gbs.tiledLighting.capacity = tiles
        }
        if gbs.tiledLighting.args.count != lts.frameUniformRing.count {
            gbs.tiledLighting.args = (0..<lts.frameUniformRing.count).compactMap { _ in
                device.makeBuffer(length: Self.tileListCount * 3 * word, options: .storageModeShared)
            }
        }
        guard let lists = gbs.tiledLighting.lists, gbs.tiledLighting.args.count == lts.frameUniformRing.count else { return false }
        let args = gbs.tiledLighting.args[lts.frameRingIndex]
        let p = args.contents().bindMemory(to: UInt32.self, capacity: Self.tileListCount * 3)
        for k in 0..<Self.tileListCount { p[k * 3] = 0; p[k * 3 + 1] = 1; p[k * 3 + 2] = 1 }
        gbs.tiledLighting.argsThisFrame = args
        enc.setComputePipelineState(pipe)
        enc.setTexture(lampSum, index: 4)
        enc.setTexture(windows, index: 11)   // and there it stays: `illumi_window_mirror` writes it, the base kernels read it
        enc.setBuffer(lists, offset: 0, index: 17)
        enc.setBuffer(args, offset: 0, index: 18)
        dispatchLightTileKernel(enc, pipe, tilesWide: tilesWide, tilesHigh: tilesHigh, scratch: [4])
        return true
    }

    /// `illumi_window_mirror`'s output, sized to the HDR target.
    private func windowMirrorTexture() -> MTLTexture? {
        let w = gbs.hdrTexture.width, h = gbs.hdrTexture.height
        if let t = gbs.tiledLighting.windowsTexture, t.width == w, t.height == h { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        gbs.tiledLighting.windowsTexture = device.makeTexture(descriptor: d)
        gbs.tiledLighting.windowsTexture?.label = "Illuminatorama.lighting.windowMirror"
        return gbs.tiledLighting.windowsTexture
    }

    /// Run `pipeline` over one list, a threadgroup per tile.
    func dispatchTiles(_ enc: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, list: Int) {
        guard let lists = gbs.tiledLighting.lists, let args = gbs.tiledLighting.argsThisFrame else { return }
        let word = MemoryLayout<UInt32>.stride
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(lists, offset: list * gbs.tiledLighting.capacity * word, index: 17)
        enc.dispatchThreadgroups(indirectBuffer: args, indirectBufferOffset: list * 3 * word,
                                 threadsPerThreadgroup: MTLSize(width: Self.lightTileSize, height: Self.lightTileSize, depth: 1))
    }
}

import Foundation
import Metal

/// **The live picture's grain, read from a tile (Daydream DH-2149).** The capture medium's noise (DH-0992, DH-1000) needs four normal
/// numbers a pixel. Making them there (four hashes, two logarithms, two sines and cosines) took 0.4 ms of a 4K frame. The specialised
/// tonemap reads them from a tile made once, laid down somewhere else each frame. Stills keep the shader's own numbers.
extension IlluminatoramaRenderer {

    /// Off = every pixel makes its own numbers, as before.
    nonisolated(unsafe) public static var tonemapNoiseTileEnabled = getenv("VIZ_ILLUMI_NO_NOISE_TILE") == nil

    /// Pixels a side (`kNoiseTileSide` in IlluminatoramaTonemap.metal), and the largest number an 8-bit texel holds (`kNoiseTileReach`).
    static let noiseTileSide = 512, noiseTileReach: Float = 4

    func tonemapNoiseTile() -> MTLTexture? {
        if let t = gbs.tonemapNoiseTile { return t }
        let side = Self.noiseTileSide
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Snorm, width: side, height: side, mipmapped: false)
        d.usage = .shaderRead
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        t.label = "Illuminatorama.tonemap.noiseTile"
        t.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, withBytes: Self.normalNumbers(side * side * 4), bytesPerRow: side * 4)
        gbs.tonemapNoiseTile = t
        return t
    }

    /// Standard normal numbers over ±`noiseTileReach`, the same ones every run.
    static func normalNumbers(_ count: Int) -> [Int8] {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func uniform() -> Float {                       // splitmix64
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return (Float((z ^ (z >> 31)) >> 40) + 0.5) / Float(1 << 24)
        }
        func code(_ x: Float) -> Int8 { Int8((max(-1, min(1, x / noiseTileReach)) * 127).rounded()) }
        var out = [Int8](); out.reserveCapacity(count + 1)
        while out.count < count {
            let r = sqrt(-2 * Foundation.log(uniform())), a = 2 * Float.pi * uniform()
            out.append(code(r * cos(a))); out.append(code(r * sin(a)))
        }
        return out
    }
}

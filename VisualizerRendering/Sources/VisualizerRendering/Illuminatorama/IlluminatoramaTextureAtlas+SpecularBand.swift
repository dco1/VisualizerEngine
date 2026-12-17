import CoreGraphics
import Foundation

/// The roughness ramp on which the lighting kernel hands a reflection from the outdoor cube to the
/// room's interior band (Daydream DH-1946). The Metal twin is `IlluminatoramaSpecularBand.h`
/// (`kSpecBandRoughLo/Hi`, `illumiSpecBandWeight`); `IlluminatoramaSpecularBandTests` fails when the
/// two disagree.
public enum IlluminatoramaSpecularBand {
    public static let roughLo: Float = 0.05
    public static let roughHi: Float = 0.30

    /// `c` of the DFG shape `h(r) = 1 / (1 + (r/c)²)` — Metal's `kSpecDFGShapeC`.
    public static let dfgShapeC: Float = 0.24

    /// The grazing split-sum DFG's shape in roughness; the G-buffer inverts the filtered value
    /// (`illumiRoughnessFromDFGShape`) to the roughness whose reflectance the texels really average to.
    public static func dfgShape(_ roughness: Float) -> Float {
        let q = roughness / dfgShapeC
        return 1 / (1 + q * q)
    }

    /// Inverse of `dfgShape` (Metal's `illumiRoughnessFromDFGShape`).
    public static func roughness(fromDFGShape h: Float) -> Float {
        let h = min(max(h, 1e-3), 1)
        return min(max(dfgShapeC * (1 / h - 1).squareRoot(), 0), 1)
    }

    /// Share of a reflection the band takes at `roughness` — Metal's `smoothstep(lo, hi, r)`.
    public static func weight(_ roughness: Float) -> Float {
        let t = min(max((roughness - roughLo) / (roughHi - roughLo), 0), 1)
        return t * t * (3 - 2 * t)
    }
}

extension IlluminatoramaTextureAtlas {

    /// What a registered image IS, where the atlas has to treat it differently.
    public enum SliceRole: Sendable {
        case generic
        /// A greyscale roughness map (the shader reads green). The atlas rewrites RED as the texel's DFG
        /// shape h and BLUE as its band weight × h, so the mips average those quantities themselves —
        /// linear filtering of the roughness alone mis-weights a mixed texel (a gloss tile's 0.10 body
        /// and its 0.85 grout average to a roughness whose band weight is 3× theirs and whose grazing
        /// reflectance is 0.6× theirs) — and marks the slice (mean .w = 2). The G-buffer writes the
        /// roughness whose DFG the texels average to, and hands blue / red — the band share weighted by
        /// what each texel REFLECTS (grout takes the band but reflects little) — to the lighting kernel
        /// beside it, in the material-layer word (`illumiMaterialLayerWithBand`).
        case roughness
    }

    /// Slice-mean `.w` of a roughness slice whose blue carries the band weight. Any `.w > 0.5` still
    /// means "mean known" to the hex blend.
    nonisolated static let bandWeightedMeanW: Float = 2

    /// `image` at its own size with red = the DFG shape of green, blue = band weight × that (from the
    /// rounded red byte, so a texel wholly on the band reads blue == red). Nil when a context can't be made.
    nonisolated static func bandWeighted(_ image: CGImage, space: CGColorSpace, bitmapInfo: UInt32) -> CGImage? {
        let w = image.width, h = image.height
        guard w > 0, h > 0,
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: w * 4, space: space, bitmapInfo: bitmapInfo),
              let data = ctx.data
        else { return nil }
        ctx.interpolationQuality = .none
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        // 256-entry tables: green byte → red (DFG shape) and blue (band weight × shape) bytes.
        let shape: [UInt8] = (0..<256).map {
            UInt8((IlluminatoramaSpecularBand.dfgShape(Float($0) / 255) * 255).rounded())
        }
        let band: [UInt8] = (0..<256).map {
            UInt8((IlluminatoramaSpecularBand.weight(Float($0) / 255) * Float(shape[$0])).rounded())
        }
        let p = data.bindMemory(to: UInt8.self, capacity: w * h * 4)
        for i in 0..<(w * h) {                                          // BGRA: 0 = B, 1 = G, 2 = R
            let g = Int(p[i * 4 + 1])
            p[i * 4] = band[g]
            p[i * 4 + 2] = shape[g]
        }
        return ctx.makeImage()
    }
}

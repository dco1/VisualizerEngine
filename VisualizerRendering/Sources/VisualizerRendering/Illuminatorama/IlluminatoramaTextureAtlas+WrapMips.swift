import Accelerate
import CoreGraphics
import Foundation

// DH-1305 — every atlas slice is a TILE: the shader samples it with `address::repeat` (or the
// manual `fract()` of a letterboxed axis), so texel 0 sits next to texel n−1. Core Graphics
// resamples an image as if it ended at its border — the filter footprint of an edge texel is
// CLAMPED, replicating the edge column outward instead of reading the opposite edge. On a level
// that is downsampled from the source, any feature straddling the tile edge (a grout line, a plank
// joint, a weave row) is therefore counted up to twice: measured on a 4 px grout line split 2 + 2
// across the edge of a 512² tile, the 32² level's edge texel read 108 against 189 for the same
// line in the tile interior (8²: 120 vs 208). Every UV-tile boundary then carries a dark line
// that gets WIDER with distance — the coarse moiré lattice the DH-1305 filtering audit measured on
// the tile floors (detail 1.5–2.0× a 64-spp reference, pixel error > 1, i.e. structure the
// reference does not have).
//
// The fix is to filter the tile as what it is, periodically: each level is the one above it halved
// with a fixed-kernel resampler over a pad of its own opposite edges (`periodicDownsample`, vImage),
// so every edge texel's footprint reads its real neighbours — 1.6 ms a 512² slice against the
// clamped CG chain's 2.7. A source that is not a power-of-two multiple of the slice gets its level 0
// from a 3 × 3 CG TILING resampled in one draw (`drawWrapped`; drawing nine separate copies does not do
// it — CG resamples each draw clamped at its own border, measured identical, 108 vs 189 — and CG's
// `.high` filter is not local, so a crop of the tiling cannot stand in for it). Square sources only;
// a letterboxed slice keeps the clamped path.
extension IlluminatoramaTextureAtlas {

    /// Lever (DH-1305), read at every slice registration. Ships `true` (DH-1943 stage 2): every level
    /// is periodic. Measured ON in Daydream's filtering audit: carpet far-band shimmer 2.65 → 1.06
    /// (reference 1.19), oak far mean 0.986 → 0.999 of the reference, the wall-tile UV-seam lattice
    /// gone (far detail 2.05 → 1.63× with the resolve lever). The cascade-split gate it once moved was
    /// tracking the lawn's texture, not the shadow (DH-1599: on an untextured receiver the edge does not
    /// move; `testWrappedMipsDoNotMoveTheCascadeShadowEdge` holds that). `false` = the clamp-at-the-border
    /// CG chain, kept as the A/B.
    nonisolated(unsafe) public static var wrapFilteredMips = true

    /// `image` tiled 3 × 3 at its own size — nine exact 1:1 copies, no resampling.
    nonisolated static func tiledSource(_ image: CGImage, space: CGColorSpace, bitmapInfo: UInt32) -> CGImage? {
        let w = image.width, h = image.height
        guard w > 0, h > 0, w <= 4096, h <= 4096,
              let ctx = CGContext(data: nil, width: 3 * w, height: 3 * h, bitsPerComponent: 8,
                                  bytesPerRow: 3 * w * 4, space: space, bitmapInfo: bitmapInfo)
        else { return nil }
        ctx.interpolationQuality = .none
        for j in 0..<3 { for i in 0..<3 {
            ctx.draw(image, in: CGRect(x: i * w, y: j * h, width: w, height: h))
        } }
        return ctx.makeImage()
    }

    /// One `n × n` level, resampled from the 3 × 3 `tiled` source in a single draw and cropped to
    /// the centre period. nil (⇒ the caller's clamped draw) for a level that is a 1:1 copy of the
    /// source, where no filter footprint reaches the border and the result would be identical.
    /// Now only the fallback for a level-0 source that is not a power-of-two multiple of the slice
    /// (`periodicDownsample` makes every other periodic level): CG's `.high` resampler is not a local
    /// filter — a crop of the tiling, even half a period wide, gave 9–55 codes different levels — so it
    /// can only be made periodic by resampling all nine periods, and a fresh 3 × 3 image costs CG ~9 ms
    /// of preparation a 512² slice (4× the clamped chain).
    nonisolated static func drawWrapped(tiled: CGImage, source: CGImage, n: Int,
                            space: CGColorSpace, bitmapInfo: UInt32) -> [UInt8]? {
        if source.width == n, source.height == n { return nil }
        let big = 3 * n
        guard let ctx = CGContext(data: nil, width: big, height: big, bitsPerComponent: 8,
                                  bytesPerRow: big * 4, space: space, bitmapInfo: bitmapInfo),
              let data = ctx.data
        else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(tiled, in: CGRect(x: 0, y: 0, width: big, height: big))
        let src = data.bindMemory(to: UInt8.self, capacity: big * big * 4)
        var out = [UInt8](repeating: 0, count: n * n * 4)
        out.withUnsafeMutableBytes { raw in
            guard let dst = raw.bindMemory(to: UInt8.self).baseAddress else { return }
            // The tiling is symmetric, so the centre period is rows n..<2n, cols n..<2n.
            for r in 0..<n { memcpy(dst + r * n * 4, src + ((n + r) * big + n) * 4, n * 4) }
        }
        return out
    }

    /// Destination texels of wrapped neighbours `periodicDownsample` resamples around the period. vImage's
    /// high-quality kernel (Lanczos) reaches 5 destination texels at any minification, so 6 keeps the pad's
    /// own clamped border out of the period: `IlluminatoramaAtlasWrapMipsTests` holds the result periodic.
    nonisolated static let periodicPadTexels = 6

    /// A square 8-bit, 4-channel `s × s` tile resampled PERIODICALLY to `n × n` (`s` a power-of-two multiple
    /// of `n`): the tile is padded with `periodicPadTexels × s/n` of its own opposite edges, scaled with
    /// vImage's fixed-kernel high-quality resampler, and the centre period kept. Channel order is the
    /// caller's (every channel is filtered alike). nil when `s` is not such a multiple or vImage refuses.
    nonisolated static func periodicDownsample(_ src: [UInt8], side s: Int, to n: Int) -> [UInt8]? {
        guard n >= 1, s > n, s % n == 0, (s / n) & (s / n - 1) == 0, src.count == s * s * 4 else { return nil }
        let f = s / n, t = periodicPadTexels, p = t * f
        let m = s + 2 * p, big = n + 2 * t
        var padded = [UInt8](repeating: 0, count: m * m * 4)
        src.withUnsafeBufferPointer { sp in
            padded.withUnsafeMutableBufferPointer { dp in
                guard let sb = sp.baseAddress, let db = dp.baseAddress else { return }
                for y in 0..<m {
                    let sy = ((y - p) % s + s) % s
                    let row = db + y * m * 4, srow = sb + sy * s * 4
                    // Columns: the left pad, the period, the right pad — each a contiguous run of the
                    // source row (the pad may be wider than a period on a small level: copy texel-wise).
                    for x in 0..<m {
                        let sx = ((x - p) % s + s) % s
                        (row + x * 4).update(from: srow + sx * 4, count: 4)
                    }
                }
            }
        }
        var scaled = [UInt8](repeating: 0, count: big * big * 4)
        let err: vImage_Error = padded.withUnsafeMutableBytes { pr in
            scaled.withUnsafeMutableBytes { qr in
                var a = vImage_Buffer(data: pr.baseAddress, height: vImagePixelCount(m), width: vImagePixelCount(m), rowBytes: m * 4)
                var b = vImage_Buffer(data: qr.baseAddress, height: vImagePixelCount(big), width: vImagePixelCount(big), rowBytes: big * 4)
                return vImageScale_ARGB8888(&a, &b, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard err == kvImageNoError else { return nil }
        var out = [UInt8](repeating: 0, count: n * n * 4)
        scaled.withUnsafeBytes { qr in
            out.withUnsafeMutableBytes { or in
                guard let q = qr.baseAddress, let o = or.baseAddress else { return }
                for r in 0..<n { memcpy(o + r * n * 4, q + ((t + r) * big + t) * 4, n * 4) }
            }
        }
        return out
    }
}

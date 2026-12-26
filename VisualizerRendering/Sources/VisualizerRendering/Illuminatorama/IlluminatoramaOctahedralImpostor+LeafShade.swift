import Foundation
import simd

/// **Leaves shade the leaves behind them** (Daydream DH-2038).
///
/// A crown's normals are its clumps' (smooth on purpose, on the mesh too), so what makes a real crown leafy is each
/// leaf's shadow on the ones behind it, and what keeps its branches dark is the leaf in front. A frame holds one
/// surface per texel, so an impostor drew neither: a smooth, pale lump with its branches lit through the leaves. The
/// frames do hold every texel's depth. Each texel's albedo is taken down by how far it lies behind the texels round it,
/// as light is through that much foliage: the mean over the neighbourhood of exp(−extinction · depth behind).
extension IlluminatoramaOctahedralImpostor.Chain {

    /// `extinction` per object unit; `reach` the neighbourhood's half-width in object units. Mip 0 is measured; a coarser mip
    /// takes its covered children's mean, so a far crown keeps the same brightness.
    mutating func shadeByDepth(extinction: Float, reach: Float, radius: Float, extent: Float) {
        guard extinction > 0, reach > 0, let top = levels.first else { return }
        let w = top.width, tile = w / grid
        let step = max(1, Int((reach / (2 * extent * radius) * Float(tile) / 2).rounded()))   // two samples to the reach
        var light = [Float](repeating: 1, count: w * w)
        let k = extinction * radius
        top.coverage.withUnsafeBufferPointer { cov in top.depth.withUnsafeBufferPointer { depth in
            light.withUnsafeMutableBufferPointer { out in
                nonisolated(unsafe) let o = out, c = cov, d = depth
                DispatchQueue.concurrentPerform(iterations: w) { y in
                    let ty = y / tile * tile
                    for x in 0 ..< w where c[y * w + x] > Self.empty {
                        let tx = x / tile * tile, h = d[y * w + x]
                        var sum: Float = 0, n: Float = 0
                        for j in -2 ... 2 { for i in -2 ... 2 where i != 0 || j != 0 {
                            let px = x + i * step, py = y + j * step
                            n += 1
                            guard px >= tx, py >= ty, px < tx + tile, py < ty + tile, c[py * w + px] > Self.empty else { sum += 1; continue }
                            let behind = d[py * w + px] - h
                            sum += behind > 0 ? 1 - c[py * w + px] * (1 - exp(-k * behind)) : 1
                        } }
                        o[y * w + x] = sum / n
                    }
                }
            }
        } }
        for l in levels.indices {
            if l > 0 {
                let fw = levels[l - 1].width, cw = levels[l].width
                var coarse = [Float](repeating: 1, count: cw * cw)
                for y in 0 ..< cw { for x in 0 ..< cw {
                    var s: Float = 0, n: Float = 0
                    for q in 0 ..< 4 {
                        let i = (2 * y + q / 2) * fw + 2 * x + q % 2, c = levels[l - 1].coverage[i]
                        s += light[i] * c; n += c
                    }
                    if n > 0 { coarse[y * cw + x] = s / n }
                } }
                light = coarse
            }
            for i in light.indices { levels[l].albedo[i] *= light[i] }
        }
    }
}

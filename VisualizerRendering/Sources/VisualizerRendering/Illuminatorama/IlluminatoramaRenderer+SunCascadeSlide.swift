import Metal
import simd

// A SUN MAP THAT SLIDES (Daydream DH-2143)
// ========================================
//
// Under a moving camera a kept sun map runs out of room every few frames, and the new one was drawn whole although nearly all of
// it is the old one again, a few hundred texels over: the maps are snapped to whole texels in the sun's own axes, so every texel
// they share holds the same depth, provided the depths are measured from the same plane. So that plane is kept while the slice
// stays between it and the far one (`sunMapDepthSlack` more depth than a map needs), and a map that moves is slid: what the two
// share is copied across, and the strips that came into view are cleared and drawn, exactly as a region re-render does.
//
// Trees choose their detail by distance, so what a map holds ages as the camera moves: after `sunMapWholeFrames` it is drawn whole.
// The near map never slides: a lawn makes blades only where the camera looks, and theirs are the shadows seen there; it is the cheap one.
// A map is drawn whole, too, when its size, its texels, the sun or its depth plane change, and under temporal anti-aliasing (its jitter moves
// the map by parts of a texel).

/// Where a slid map came from: `new[x, y] = old[x + dx, y - dy]`, in texels from the top left.
struct SunMapSlide: Equatable {
    var from: simd_float4x4
    var dx: Int, dy: Int

    /// What both maps hold, in the new one's texels; nil when they share nothing.
    func kept(_ n: Int) -> (x: Range<Int>, y: Range<Int>)? {
        guard abs(dx) < n, abs(dy) < n else { return nil }
        return (max(0, -dx) ..< min(n, n - dx), max(0, dy) ..< min(n, n + dy))
    }

    /// The kept rows in bands, in the order they may be moved in one texture: rows going down, the lowest first.
    func bands(_ y: Range<Int>, rows: Int) -> [Range<Int>] {
        let up = stride(from: y.lowerBound, to: y.upperBound, by: rows).map { $0 ..< min($0 + rows, y.upperBound) }
        return dy > 0 ? up.reversed() : up
    }

    /// What only the new one holds, a texel wider than that where it meets the rest; no two overlap.
    func strips(_ n: Int) -> [MTLScissorRect] {
        guard let k = kept(n) else { return [MTLScissorRect(x: 0, y: 0, width: n, height: n)] }
        let x = (k.x.lowerBound > 0 ? min(n, k.x.lowerBound + 1) : 0) ..< (k.x.upperBound < n ? max(0, k.x.upperBound - 1) : n)
        let y = (k.y.lowerBound > 0 ? min(n, k.y.lowerBound + 1) : 0) ..< (k.y.upperBound < n ? max(0, k.y.upperBound - 1) : n)
        guard !x.isEmpty, !y.isEmpty else { return [MTLScissorRect(x: 0, y: 0, width: n, height: n)] }
        var out: [MTLScissorRect] = []
        if y.lowerBound > 0 { out.append(MTLScissorRect(x: 0, y: 0, width: n, height: y.lowerBound)) }
        if y.upperBound < n { out.append(MTLScissorRect(x: 0, y: y.upperBound, width: n, height: n - y.upperBound)) }
        if x.lowerBound > 0 { out.append(MTLScissorRect(x: 0, y: y.lowerBound, width: x.lowerBound, height: y.count)) }
        if x.upperBound < n { out.append(MTLScissorRect(x: x.upperBound, y: y.lowerBound, width: n - x.upperBound, height: y.count)) }
        return out
    }
}

/// A sun map's place in the sun's own axes: whole texels across and up, and the plane its depths are measured from.
struct SunMapPlace: Equatable {
    var x: Int, y: Int
    var top: Float
    var radius: Float

    /// The map's matrix. Built from the axes and not from an eye and a target, so that two places a texel apart differ by a texel.
    func matrix(_ axes: SunLightAxes, mapWidth: Int) -> simd_float4x4 {
        let texel = 2 * radius / Float(max(1, mapWidth)), depth = radius * (4 + IlluminatoramaRenderer.sunMapDepthSlack)
        let s = axes.right / radius, u = axes.up / radius, d = -axes.toLight / depth
        return simd_float4x4(columns: (SIMD4(s.x, u.x, d.x, 0), SIMD4(s.y, u.y, d.y, 0), SIMD4(s.z, u.z, d.z, 0),
                                       SIMD4(-Float(x) * texel / radius, -Float(y) * texel / radius, top / depth, 1)))
    }
}

extension IlluminatoramaRenderer {
    /// Extra depth of a map that slides, in its radii: how far its slice can move along the light before the map is drawn whole.
    nonisolated static let sunMapDepthSlack: Float = 0.25
    /// Frames after which a map is drawn whole again.
    nonisolated static let sunMapWholeFrames = 48

    /// May a map past the nearest, being fitted anew, slide? (`turns` as `updateCascades` has it: with wind it is short, and what
    /// moves in the wind wants its map drawn, not slid.)
    func sunMapsSlide(turns: Int) -> Bool {
        sunCascadeSlides && sunCascadeTexelSnapEnabled && cascadesSpread(turns: turns) && !taaEnabled
    }

    /// The place for a map centred at `center` (`SunLightAxes`), on the depth plane of the one before where that still serves.
    func sunMapPlace(_ center: SIMD3<Float>, radius: Float, drift: SIMD3<Float>, after held: SunMapPlace?) -> SunMapPlace {
        let texel = 2 * radius / Float(max(1, shd.shadowMap.width)), slack = Self.sunMapDepthSlack * radius
        // A map reaches two radii past the slice's ball toward the sun and one the other way, whatever the plane.
        let least = center.z + 3 * radius
        var top = least + (drift.z > 0 ? 0.98 : 0.02) * slack
        if let held, held.radius == radius, held.top >= least, held.top <= least + slack { top = held.top }
        return SunMapPlace(x: Int((center.x / texel).rounded()), y: Int((center.y / texel).rounded()), top: top, radius: radius)
    }

    /// Move what the map before shares with this one to its new place, a band of rows at a time through a small scratch, from the end it
    /// moves toward, so that no band is written before it was read. Not through a second map: 64 MB more in use made every
    /// pass of every frame 8 % slower until the queue ran dry (Larkspur House from above, 3840 x 2160).
    func encodeSunMapSlide(_ cb: MTLCommandBuffer, cascade c: Int, _ slide: SunMapSlide) -> Bool {
        guard let map = shd.shadowMap, let k = slide.kept(map.width), !k.x.isEmpty, !k.y.isEmpty else { return false }
        if slide.dx == 0, slide.dy == 0 { return true }
        let rows = max(1, min(map.height, Self.sunMapSlideRows))
        if shd.slideScratch?.width != map.width || shd.slideScratch?.height != rows {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: map.pixelFormat, width: map.width, height: rows, mipmapped: false)
            d.usage = .shaderRead; d.storageMode = .private
            shd.slideScratch = device.makeTexture(descriptor: d)
            shd.slideScratch?.label = "Illuminatorama.shadowMap.slide"
        }
        guard let scratch = shd.slideScratch, let blit = cb.makeBlitCommandEncoder() else { return false }
        blit.label = "Illuminatorama.shadow.slide.c\(c)"
        for y in slide.bands(k.y, rows: rows) {
            let size = MTLSize(width: k.x.count, height: y.count, depth: 1), zero = MTLOrigin()
            blit.copy(from: map, sourceSlice: c, sourceLevel: 0, sourceOrigin: MTLOrigin(x: k.x.lowerBound + slide.dx, y: y.lowerBound - slide.dy, z: 0),
                      sourceSize: size, to: scratch, destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
            blit.copy(from: scratch, sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: size,
                      to: map, destinationSlice: c, destinationLevel: 0, destinationOrigin: MTLOrigin(x: k.x.lowerBound, y: y.lowerBound, z: 0))
        }
        blit.endEncoding()
        return true
    }
    /// Rows moved at a time.
    nonisolated static let sunMapSlideRows = 256
}

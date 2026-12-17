import XCTest
import Metal
import CoreGraphics
@testable import VisualizerRendering

/// Daydream DH-1946 — a roughness slice carries its band weight so a MINIFIED gloss tile hands the
/// right share of its reflection to the interior band.
@MainActor
final class IlluminatoramaSpecularBandTests: XCTestCase {

    /// Gloss tile: body roughness 0.10, a 2-texel grout line every 16 texels at 0.85 (≈ 23 % grout).
    private func glossTile(_ n: Int = 128) -> (CGImage, body: Float, grout: Float, groutFraction: Float) {
        let body: UInt8 = 26, grout: UInt8 = 217          // 0.102, 0.851
        var px = [UInt8](repeating: 255, count: n * n * 4)
        var groutCount = 0
        for y in 0..<n { for x in 0..<n {
            let g = (x % 16 < 2) || (y % 16 < 2)
            if g { groutCount += 1 }
            let v = g ? grout : body
            px[(y * n + x) * 4] = v; px[(y * n + x) * 4 + 1] = v; px[(y * n + x) * 4 + 2] = v
        } }
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: &px, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n * 4, space: cs,
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        return (ctx.makeImage()!, Float(body) / 255, Float(grout) / 255, Float(groutCount) / Float(n * n))
    }

    func testSwiftAndMetalRampsAgree() throws {
        let header = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources/VisualizerRendering/Shaders/IlluminatoramaSpecularBand.h")
        let src = try String(contentsOf: header, encoding: .utf8)
        func constant(_ name: String) -> Float? {
            guard let r = src.range(of: "constant float \(name) = ") else { return nil }
            return Float(src[r.upperBound...].prefix { "0123456789.".contains($0) })
        }
        XCTAssertEqual(constant("kSpecBandRoughLo"), IlluminatoramaSpecularBand.roughLo)
        XCTAssertEqual(constant("kSpecBandRoughHi"), IlluminatoramaSpecularBand.roughHi)
        XCTAssertEqual(constant("kSpecDFGShapeC"), IlluminatoramaSpecularBand.dfgShapeC)
    }

    func testRoughnessSliceCarriesItsBandWeightThroughTheMips() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        // Periodic mips, so the border grout line is not counted twice (the clamped chain's own bias).
        let wrapWas = IlluminatoramaTextureAtlas.wrapFilteredMips
        IlluminatoramaTextureAtlas.wrapFilteredMips = true
        defer { IlluminatoramaTextureAtlas.wrapFilteredMips = wrapWas }
        let atlas = try IlluminatoramaTextureAtlas(device: device, pixelFormat: .bgra8Unorm, sliceSize: 128, capacity: 4)
        let (img, body, grout, f) = glossTile()
        guard let slice = atlas.register(contents: img as AnyObject, role: .roughness),
              let plain = atlas.register(contents: glossTile().0 as AnyObject) else { return XCTFail("registration failed") }
        let means = atlas.sliceMeanBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: atlas.capacity)
        XCTAssertEqual(means[Int(slice)].w, 2, "a band-weighted roughness slice is marked for the G-buffer")
        XCTAssertEqual(means[Int(plain)].w, 1, "a generic registration is unchanged")

        let B = IlluminatoramaSpecularBand.self
        let trueW = (1 - f) * B.weight(body) + f * B.weight(grout)
        let trueWH = (1 - f) * B.weight(body) * B.dfgShape(body) + f * B.weight(grout) * B.dfgShape(grout)
        let trueG = (1 - f) * body + f * grout
        // Level 4 of a 128² slice is 8²: two whole 16-texel periods per texel.
        let level = 4, n = 128 >> level
        var bytes = [UInt8](repeating: 0, count: n * n * 4)
        atlas.texture.getBytes(&bytes, bytesPerRow: n * 4, bytesPerImage: n * n * 4,
                               from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: level, slice: Int(slice))
        var sg: Float = 0, sb: Float = 0, sr: Float = 0
        for i in 0..<(n * n) { sb += Float(bytes[i * 4]); sg += Float(bytes[i * 4 + 1]); sr += Float(bytes[i * 4 + 2]) }
        let g = sg / Float(n * n) / 255, wh = sb / Float(n * n) / 255, h = sr / Float(n * n) / 255
        XCTAssertEqual(g, trueG, accuracy: 0.02, "green still averages roughness — the lobe keeps its width")
        XCTAssertGreaterThan(IlluminatoramaSpecularBand.weight(g), trueW * 2,
                             "the averaged roughness alone over-weights the band (the defect this carries past)")
        XCTAssertEqual(wh, trueWH, accuracy: 0.01, "blue averages band weight × DFG shape")

        // Red averages the DFG shape, and the G-buffer's roughness is the one with that shape — between the
        // body and the grout, much nearer the body that reflects most of the light, and not on the band ramp.
        let trueH = (1 - f) * IlluminatoramaSpecularBand.dfgShape(body) + f * IlluminatoramaSpecularBand.dfgShape(grout)
        XCTAssertEqual(h, trueH, accuracy: 0.02, "red averages the DFG shape")
        let decoded = IlluminatoramaSpecularBand.roughness(fromDFGShape: h)
        XCTAssertEqual(IlluminatoramaSpecularBand.dfgShape(decoded), trueH, accuracy: 0.02)
        XCTAssertGreaterThan(decoded, body)
        XCTAssertLessThan(decoded, g, "the reflectance-matched roughness sits below the plain average")
        // The band share the G-buffer hands on is weighted by what each texel reflects: the grout takes the
        // band but reflects little, so the share is well under the plain mean weight.
        let share = min(max(wh / max(h, 1 / 255), 0), 1)
        XCTAssertEqual(share, trueWH / trueH, accuracy: 0.03)
        XCTAssertLessThan(share, trueW)
        // A texel wholly on the band (or off it) hands on exactly its own weight.
        for r: Float in [0.02, 0.30, 0.45, 0.85] {
            let hb = (B.dfgShape(r) * 255).rounded(), wb = (B.weight(r) * hb).rounded()
            XCTAssertEqual(wb / max(hb, 1), B.weight(r), accuracy: 0.03, "r = \(r)")
        }
        // A texel of ONE roughness round-trips through its 8-bit shape.
        for r: Float in [0.05, 0.10, 0.18, 0.30, 0.45, 0.85] {
            let q = (IlluminatoramaSpecularBand.dfgShape(r) * 255).rounded() / 255
            XCTAssertEqual(IlluminatoramaSpecularBand.roughness(fromDFGShape: q), r, accuracy: 0.02, "r = \(r)")
        }
    }
}

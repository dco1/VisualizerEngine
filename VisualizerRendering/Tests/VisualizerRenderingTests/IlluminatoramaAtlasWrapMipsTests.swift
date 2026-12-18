import XCTest
import CoreGraphics
@testable import VisualizerRendering

/// DH-1599 / DH-1943 — the wrapped (periodic) mip chain (`IlluminatoramaTextureAtlas.periodicDownsample`):
/// every level periodic, the tile's level kept, a line split across the tile edge read like an interior one.
final class IlluminatoramaAtlasWrapMipsTests: XCTestCase {

    /// A grout grid split ACROSS the tile edge (2 px each side) plus an interior line, with a gradient so
    /// every channel carries structure.
    private func groutTile(_ side: Int) -> (CGImage, CGColorSpace, UInt32) {
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        let ctx = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4,
                            space: cs, bitmapInfo: info)!
        for x in 0..<side {
            ctx.setFillColor(CGColor(red: 0.84, green: CGFloat(x) / CGFloat(side), blue: 0.5, alpha: 1))
            ctx.fill(CGRect(x: x, y: 0, width: 1, height: side))
        }
        ctx.setFillColor(CGColor(red: 0.2, green: 0.2, blue: 0.2, alpha: 1))
        for e in [CGRect(x: 0, y: 0, width: 2, height: side), CGRect(x: side - 2, y: 0, width: 2, height: side),
                  CGRect(x: 0, y: 0, width: side, height: 2), CGRect(x: 0, y: side - 2, width: side, height: 2),
                  CGRect(x: side / 2 - 2, y: 0, width: 4, height: side)] { ctx.fill(e) }
        return (ctx.makeImage()!, cs, info)
    }

    /// A periodic filter commutes with a circular shift: roll the tile by half a period and every level
    /// must roll by half its size. A clamped border breaks this at once (the split line and the interior
    /// line trade places and read differently).
    func testEveryLevelIsShiftEquivariant() throws {
        let wasWrap = IlluminatoramaTextureAtlas.wrapFilteredMips
        IlluminatoramaTextureAtlas.wrapFilteredMips = true
        defer { IlluminatoramaTextureAtlas.wrapFilteredMips = wasWrap }
        for side in [512, 1024] {
            let (img, cs, info) = groutTile(side)
            let ctx = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4,
                                space: cs, bitmapInfo: info)!
            for j in 0..<2 { for i in 0..<2 {   // the tile rolled by half a period on both axes
                ctx.draw(img, in: CGRect(x: (i * 2 - 1) * side / 2, y: (j * 2 - 1) * side / 2, width: side, height: side))
            } }
            let rolled = ctx.makeImage()!
            let a = try XCTUnwrap(IlluminatoramaTextureAtlas.prepare(img, sliceSize: 512, mipLevels: 10, pixelFormat: .bgra8Unorm))
            let b = try XCTUnwrap(IlluminatoramaTextureAtlas.prepare(rolled, sliceSize: 512, mipLevels: 10, pixelFormat: .bgra8Unorm))
            for (k, (la, lb)) in zip(a.levels, b.levels).enumerated() {
                let n = 512 >> k
                guard n >= 2 else { continue }
                var worst = 0
                for y in 0..<n { for x in 0..<n { for c in 0..<4 {
                    let ya = (y + n / 2) % n, xa = (x + n / 2) % n
                    worst = max(worst, abs(Int(la[(ya * n + xa) * 4 + c]) - Int(lb[(y * n + x) * 4 + c])))
                } } }
                XCTAssertLessThanOrEqual(worst, 1, "source \(side)², level \(n)²: not periodic (\(worst) codes)")
            }
        }
    }

    /// The chain keeps the tile's level: every level's mean within a code of level 0's.
    func testLevelsKeepTheMean() throws {
        let wasWrap = IlluminatoramaTextureAtlas.wrapFilteredMips
        IlluminatoramaTextureAtlas.wrapFilteredMips = true
        defer { IlluminatoramaTextureAtlas.wrapFilteredMips = wasWrap }
        let (img, _, _) = groutTile(1024)
        let slice = try XCTUnwrap(IlluminatoramaTextureAtlas.prepare(img, sliceSize: 512, mipLevels: 10, pixelFormat: .bgra8Unorm))
        func mean(_ l: [UInt8]) -> Double { Double(stride(from: 2, to: l.count, by: 4).reduce(0) { $0 + Int(l[$1]) }) / Double(l.count / 4) }
        let m0 = mean(slice.levels[0])
        for (k, l) in slice.levels.enumerated() {
            XCTAssertEqual(mean(l), m0, accuracy: 1.0, "level \(k) red mean")
        }
    }

    /// The point of the chain: the line split across the tile edge reads like the interior line.
    func testEdgeLineMatchesInteriorLineInACoarseLevel() throws {
        let wasWrap = IlluminatoramaTextureAtlas.wrapFilteredMips
        IlluminatoramaTextureAtlas.wrapFilteredMips = true
        defer { IlluminatoramaTextureAtlas.wrapFilteredMips = wasWrap }
        let (img, _, _) = groutTile(512)
        let n = 32
        let lvl = try XCTUnwrap(IlluminatoramaTextureAtlas.prepare(img, sliceSize: 512, mipLevels: 10, pixelFormat: .bgra8Unorm)).levels[4]
        // Red channel (BGRA little-endian → byte 2), middle row: column 0 (edge line) vs column n/2 (interior).
        let row = n / 2
        let edge = Int(lvl[(row * n + 0) * 4 + 2]), interior = Int(lvl[(row * n + n / 2) * 4 + 2])
        XCTAssertLessThanOrEqual(abs(edge - interior), 12, "edge line \(edge) vs interior line \(interior)")
    }
}

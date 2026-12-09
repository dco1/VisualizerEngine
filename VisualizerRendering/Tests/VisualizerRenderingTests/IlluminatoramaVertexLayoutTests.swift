import XCTest
import simd
@testable import VisualizerRendering

/// DH-1789 — the vertex is 72 bytes, tightly packed; the Metal `Vertex` (IlluminatoramaCommon.h)
/// is `static_assert`ed to the same size. These pin the Swift half and every field's offset.
final class IlluminatoramaVertexLayoutTests: XCTestCase {

    func testStrideAndFieldOffsets() {
        XCTAssertEqual(MemoryLayout<IlluminatoramaVertex>.stride, 72)
        XCTAssertEqual(MemoryLayout<IlluminatoramaVertex>.size, 72)
        let v = IlluminatoramaVertex(position: SIMD3(1, 2, 3), normal: SIMD3(4, 5, 6), uv: SIMD2(7, 8),
                                     tangent: SIMD4(9, 10, 11, 12), color: SIMD4(13, 14, 15, 16))
        var w = v; w.cardUV = SIMD2(17, 18)
        withUnsafeBytes(of: w) { raw in
            let base = raw.baseAddress!
            XCTAssertEqual(IlluminatoramaVertex.vec3(base, IlluminatoramaVertex.positionOffset), SIMD3(1, 2, 3))
            XCTAssertEqual(IlluminatoramaVertex.vec3(base, IlluminatoramaVertex.normalOffset), SIMD3(4, 5, 6))
            XCTAssertEqual(base.loadUnaligned(fromByteOffset: IlluminatoramaVertex.uvOffset, as: SIMD2<Float>.self), SIMD2(7, 8))
            XCTAssertEqual(base.loadUnaligned(fromByteOffset: IlluminatoramaVertex.cardUVOffset, as: SIMD2<Float>.self), SIMD2(17, 18))
            XCTAssertEqual(IlluminatoramaVertex.vec4(base, IlluminatoramaVertex.tangentOffset), SIMD4(9, 10, 11, 12))
            XCTAssertEqual(IlluminatoramaVertex.vec4(base, IlluminatoramaVertex.colorOffset), SIMD4(13, 14, 15, 16))
        }
    }

    func testDefaultsAndMutationThroughTheViews() {
        var v = IlluminatoramaVertex(position: .zero, normal: SIMD3(0, 1, 0), uv: .zero)
        XCTAssertEqual(v.color, SIMD4(1, 1, 1, 1))
        XCTAssertEqual(v.tangent, .zero)
        XCTAssertEqual(v.cardUV, .zero)
        v.position.y = 2.5; v.tangent.w = -1; v.color.x = 0.25
        XCTAssertEqual(v.position, SIMD3(0, 2.5, 0))
        XCTAssertEqual(v.tangent.w, -1)
        XCTAssertEqual(v.color, SIMD4(0.25, 1, 1, 1))
    }
}

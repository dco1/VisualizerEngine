import XCTest
import Metal
@testable import VisualizerRendering

/// Daydream DH-2046 — a ray hit sees a surface's painted (vertex) colour through the `w` of its triangle's normal.
@MainActor
final class IlluminatoramaTriangleColorTests: XCTestCase {

    /// The shader's `triangleColorFromNormalW`, in Swift.
    private func unpack(_ w: Float) -> SIMD3<Float> {
        guard w >= 0.5 else { return SIMD3(repeating: 1) }
        let q = UInt32(w) - 1
        let c = SIMD3(Float(q & 255), Float((q >> 8) & 255), Float((q >> 16) & 255)) / 255
        return 8 * c * c
    }

    func testColourSurvivesThePacking() {
        for c: SIMD3<Float> in [SIMD3(0.16, 0.29, 0.17), SIMD3(0.49, 0.48, 0.47), SIMD3(5.3, 1.1, 0.02), .zero, SIMD3(repeating: 8)] {
            let back = unpack(IlluminatoramaMesh.packTriangleColor(c))
            for k in 0..<3 { XCTAssertEqual(back[k], c[k], accuracy: max(0.03 * c[k], 0.004), "\(c) came back \(back)") }
        }
    }

    func testUnpaintedPacksToZero() {
        XCTAssertEqual(IlluminatoramaMesh.packTriangleColor(SIMD3(repeating: 1)), 0)
    }

    func testAMeshHandsEachTriangleItsOwnPaint() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let p: [SIMD3<Float>] = [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)]
        let green = SIMD4<Float>(0.16, 0.29, 0.17, 1), white = SIMD4<Float>(repeating: 1)
        let v = [green, white].flatMap { c in
            p.map { IlluminatoramaVertex(position: $0, normal: SIMD3(0, 0, 1), uv: .zero, color: c) }
        }
        let mesh = IlluminatoramaMesh(device: device, vertices: v, indices: [0, 1, 2, 3, 4, 5] as [UInt32])
        let n = mesh.objectFaceNormals()
        XCTAssertEqual(n.count, 2)
        XCTAssertEqual(n[0].z, 1, accuracy: 1e-6)
        XCTAssertEqual(unpack(n[0].w).y, 0.29, accuracy: 0.01)
        XCTAssertEqual(n[1].w, 0, "an unpainted triangle must stay byte-identical")
    }
}

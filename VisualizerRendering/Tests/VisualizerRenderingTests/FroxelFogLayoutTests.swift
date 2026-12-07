import XCTest
import simd
@testable import VisualizerRendering

/// Daydream DH-1568 — the Swift mirror of the Metal `FroxelFogUniforms` (IlluminatoramaFroxelFog.metal).
/// The kernel reads it as raw bytes: a field added on one side only shifts every field after it.
final class FroxelFogLayoutTests: XCTestCase {
    func testUniformsMatchTheMetalStruct() {
        typealias U = IlluminatoramaRenderer.FroxelFogUniforms
        // 4 float4 + float4[8] + 8 uint = 64 + 128 + 32.
        XCTAssertEqual(MemoryLayout<U>.stride, 224)
        XCTAssertEqual(MemoryLayout<U>.offset(of: \.range), 32)
        XCTAssertEqual(MemoryLayout<U>.offset(of: \.maskRect), 48)
        XCTAssertEqual(MemoryLayout<U>.offset(of: \.bands), 64)
        XCTAssertEqual(MemoryLayout<U>.offset(of: \.gridW), 192)
        XCTAssertEqual(MemoryLayout<U>.offset(of: \.tile), 216)
    }
}

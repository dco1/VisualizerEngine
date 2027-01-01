import XCTest
import Metal
@testable import VisualizerRendering

/// `illumi_spec_noise` (Daydream DH-2122): the noise a still deals its reflection rays by is relative to what the block
/// SHOWS. The frame it reads still holds the open-sky stand-in the reflection takes the place of, so a brass pull in a room
/// read ten times too bright, ten times too quiet, and was left speckled on one ray a pixel.
@MainActor
final class IlluminatoramaReflectionNoiseTests: XCTestCase {

    func testNoiseIsRelativeToTheReflectionNotItsSkyStandIn() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal") }  // gpu-ok: test harness
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/VisualizerRendering/Shaders/IlluminatoramaSpecDenoise.metal")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("no shader") }
        let lib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: url)
        let pipe = try device.makeComputePipelineState(function: XCTUnwrap(lib.makeFunction(name: "illumi_spec_noise")))  // gpu-ok: test harness

        func flat(_ v: SIMD4<Float>) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 8, height: 8, mipmapped: false)
            d.usage = .shaderRead; d.storageMode = .shared
            let t = try XCTUnwrap(device.makeTexture(descriptor: d))
            let px = [SIMD4<Float16>](repeating: SIMD4<Float16>(v), count: 64)
            px.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, 8, 8), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 64) }
            return t
        }
        /// The block's noise when the frame holds `standIn` and the traced reflection replaces it with 1.
        func noise(standIn: Float, metSky: Bool = false, lookEverywhere: Bool = false) throws -> Float {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .shared
            let out = try XCTUnwrap(device.makeTexture(descriptor: d))
            let cb = try XCTUnwrap(queue.makeCommandBuffer()), e = try XCTUnwrap(cb.makeComputeCommandEncoder())
            e.setComputePipelineState(pipe)
            let delta = 1 - standIn
            for (i, t) in [try flat(SIMD4(repeating: 4)), try flat(SIMD4(1, 1, 1, metSky ? 1 : 0)), try flat(SIMD4(delta, delta, delta, 1)),
                           try flat(SIMD4(repeating: standIn)), out].enumerated() { e.setTexture(t, index: i) }
            var u = (Float(1), UInt32(0), UInt32(1), UInt32(lookEverywhere ? 1 : 0))
            e.setBytes(&u, length: 16, index: 0)
            e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            var v: Float = 0
            out.getBytes(&v, bytesPerRow: 4, from: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0)
            return v
        }
        XCTAssertEqual(try noise(standIn: 1), 2, accuracy: 0.02, "variance 4 on a brightness of 1")
        XCTAssertEqual(try noise(standIn: 10), 2, accuracy: 0.05, "the same picture under a brighter stand-in is as noisy")
        // Daydream DH-2183: the sign says whether a ray of the block has met open sky; the size stays the noise.
        XCTAssertEqual(try noise(standIn: 1, metSky: true), -2, accuracy: 0.02, "a block that met sky is marked")
        XCTAssertEqual(try noise(standIn: 1, lookEverywhere: true), -2, accuracy: 0.02, "off: every block looks for sky")
    }
}

import XCTest
import Metal
import simd
@testable import VisualizerRendering

/// The camera's AUTOMATIC WHITE BALANCE (`IlluminatoramaAutoWhiteBalancePass`,
/// `IlluminatoramaAutoWhiteBalance.metal`) on synthetic frames + albedo, through the real kernels.
/// It measures the light (radiance ÷ albedo), so:
///  • off is free and exact (not encoded);
///  • a warm light prints neutral, at the same luminance;
///  • an ORANGE ROOM under a NEUTRAL light stays as it is — the case a frame-only camera gets
///    wrong (it reads the wood as the light and turns the room blue);
///  • a blown window does not pass for the room's light;
///  • the frame moves by one gain, nothing else.
@MainActor
final class IlluminatoramaAutoWhiteBalanceTests: XCTestCase {

    struct Harness { let device: MTLDevice; let queue: MTLCommandQueue; let pass: IlluminatoramaAutoWhiteBalancePass }

    func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal") }
        guard let queue = device.makeCommandQueue() else { throw XCTSkip("no queue") }  // gpu-ok: test harness
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/VisualizerRendering/Shaders/IlluminatoramaAutoWhiteBalance.metal")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("no shader") }
        let lib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: url)
        let pass = IlluminatoramaAutoWhiteBalancePass(device: device) { name in
            guard let fn = lib.makeFunction(name: name) else { return nil }
            return try? device.makeComputePipelineState(function: fn)  // gpu-ok: test harness
        }
        XCTAssertTrue(pass.isAvailable, "every AWB kernel must compile")
        return Harness(device: device, queue: queue, pass: pass)
    }

    func image(_ h: Harness, _ w: Int, _ ht: Int, _ f: (Int, Int) -> SIMD4<Float>) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: ht, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .shared
        let t = h.device.makeTexture(descriptor: d)!
        var px = [Float16](repeating: 0, count: w * ht * 4)
        for y in 0..<ht { for x in 0..<w {
            let c = f(x, y), i = (y * w + x) * 4
            px[i] = Float16(c.x); px[i + 1] = Float16(c.y); px[i + 2] = Float16(c.z); px[i + 3] = Float16(c.w)
        } }
        px.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, w, ht), mipmapLevel: 0,
                                       withBytes: $0.baseAddress!, bytesPerRow: w * 8) }
        return t
    }

    func run(_ h: Harness, _ src: MTLTexture, albedo: MTLTexture?, degree: Float = 1) -> [SIMD3<Float>]? {
        let expo = h.device.makeBuffer(length: 16, options: .storageModeShared)!
        expo.contents().storeBytes(of: SIMD4<Float>(0, 1, 0, 1 / 60), as: SIMD4<Float>.self)
        let cb = h.queue.makeCommandBuffer()!
        guard let out = h.pass.encode(cb, source: src, albedo: albedo, exposureBuffer: expo, hostExposure: 1,
                                      autoExposure: false, settings: IlluminatoramaAutoWhiteBalance(degree: degree),
                                      makeEncoder: { _ in cb.makeComputeCommandEncoder() }) else { cb.commit(); return nil }
        let w = out.width, ht = out.height
        let buf = h.device.makeBuffer(length: w * ht * 8, options: .storageModeShared)!
        let blit = cb.makeBlitCommandEncoder()!
        blit.copy(from: out, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: w, height: ht, depth: 1), to: buf, destinationOffset: 0,
                  destinationBytesPerRow: w * 8, destinationBytesPerImage: w * ht * 8)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()  // gpu-ok: test harness
        XCTAssertNil(cb.error)
        let p = buf.contents().bindMemory(to: Float16.self, capacity: w * ht * 4)
        return (0..<(w * ht)).map { SIMD3(Float(p[$0 * 4]), Float(p[$0 * 4 + 1]), Float(p[$0 * 4 + 2])) }
    }

    private let W = 256, H = 160
    /// Left half grey walls (bands 0.3…0.85), right half oak (0.55, 0.40, 0.23).
    private func albedoAt(_ x: Int, _ y: Int) -> SIMD3<Float> {
        x < 128 ? SIMD3(repeating: 0.3 + 0.55 * Float(x / 32) / 3) : SIMD3(0.55, 0.40, 0.23)
    }
    private func room(_ h: Harness, light: SIMD3<Float>, window: Bool = false) -> (MTLTexture, MTLTexture) {
        let alb = image(h, W, H) { x, y in SIMD4(albedoAt(x, y), 0) }
        let src = image(h, W, H) { x, y in
            if window && y < 50 && x < 100 { return SIMD4(30, 30, 30, 1) }
            return SIMD4(albedoAt(x, y) * light * 0.5, 1)
        }
        return (src, alb)
    }
    private func lum(_ c: SIMD3<Float>) -> Float { 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z }

    func testOffIsNotEncoded() throws {
        let h = try makeHarness()
        let (src, alb) = room(h, light: SIMD3(1, 0.7, 0.4))
        XCTAssertFalse(IlluminatoramaAutoWhiteBalance().isEnabled)
        XCTAssertNil(run(h, src, albedo: alb, degree: 0), "degree 0 must not encode (byte-identical frames)")
    }

    func testAWarmLightPrintsNeutral() throws {
        let h = try makeHarness()
        let warm = SIMD3<Float>(1.0, 0.72, 0.42)
        let (src, alb) = room(h, light: warm)
        let out = try XCTUnwrap(run(h, src, albedo: alb))
        for x in stride(from: 8, to: 128, by: 32) {
            let c = out[100 * W + x]
            XCTAssertEqual(c.x / c.y, 1, accuracy: 0.02, "a grey wall under a warm light prints grey")
            XCTAssertEqual(c.z / c.y, 1, accuracy: 0.02)
            XCTAssertEqual(lum(c) / lum(albedoAt(x, 100) * warm * 0.5), 1, accuracy: 0.02, "not a change of exposure")
        }
        let light = try XCTUnwrap(h.pass.lastLightColour)
        XCTAssertEqual(light.x / light.y, warm.x / warm.y, accuracy: 0.01, "the measured light is the light")
    }

    /// The wood is not the light: an orange room under a white light is left alone.
    func testAnOrangeRoomUnderAWhiteLightIsLeftAlone() throws {
        let h = try makeHarness()
        let (src, alb) = room(h, light: SIMD3(1, 1, 1))
        let out = try XCTUnwrap(run(h, src, albedo: alb))
        for x in stride(from: 8, to: W, by: 32) {
            let c = out[100 * W + x], want = albedoAt(x, 100) * 0.5
            XCTAssertEqual(c.x / want.x, 1, accuracy: 0.01, "x \(x)")
            XCTAssertEqual(c.y / want.y, 1, accuracy: 0.01, "x \(x)")
            XCTAssertEqual(c.z / want.z, 1, accuracy: 0.01, "x \(x)")
        }
    }

    func testABlownWindowDoesNotPassForTheRoomsLight() throws {
        let h = try makeHarness()
        let (src, alb) = room(h, light: SIMD3(1.0, 0.72, 0.42), window: true)
        let out = try XCTUnwrap(run(h, src, albedo: alb))
        for x in stride(from: 8, to: 128, by: 32) {
            let c = out[120 * W + x]
            XCTAssertEqual(c.x / c.y, 1, accuracy: 0.02, "x \(x)")
            XCTAssertEqual(c.z / c.y, 1, accuracy: 0.02, "x \(x)")
        }
    }

    func testTheFrameMovesByOneGain() throws {
        let h = try makeHarness()
        let (src, alb) = room(h, light: SIMD3(1.0, 0.8, 0.6))
        let out = try XCTUnwrap(run(h, src, albedo: alb, degree: 0.7))
        let g0 = out[10 * W + 4] / (albedoAt(4, 10) * SIMD3(1.0, 0.8, 0.6) * 0.5)
        for (x, y) in [(40, 30), (100, 150), (200, 80), (250, 5)] {
            let g = out[y * W + x] / (albedoAt(x, y) * SIMD3(1.0, 0.8, 0.6) * 0.5)
            XCTAssertEqual(g.x / g0.x, 1, accuracy: 0.005); XCTAssertEqual(g.y / g0.y, 1, accuracy: 0.005)
            XCTAssertEqual(g.z / g0.z, 1, accuracy: 0.005)
        }
    }
}

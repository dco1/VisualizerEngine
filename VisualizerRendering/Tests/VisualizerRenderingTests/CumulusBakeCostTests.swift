import XCTest
import Metal
import simd
@testable import VisualizerRendering
@testable import VisualizerCore

/// What one whole bake of a hero-size cumulus dome costs on the GPU (Daydream DH-1876): the
/// renderer's own blocking bake at 4096 x 2048, Daydream's "Scattered" deck, a 3 pm sun. A
/// measurement, printed; the fence is loose on purpose (a shared GPU reads high).
@MainActor
final class CumulusBakeCostTests: XCTestCase {
    static func scattered() -> VolumetricCloudRenderer.Params {
        var p = VolumetricCloudRenderer.Params()
        p.atmosphere = .nishita
        p.atmosphereMultipleScattering = true
        p.atmosphereIntensity = 1
        p.celestialsInDome = false
        let el: Float = 38 * .pi / 180, az: Float = 0.6
        p.sunDir = -SIMD3<Float>(cos(el) * cos(az), sin(el), cos(el) * sin(az))
        p.cloudModel = .cumulus
        p.cloudSteps = 96; p.lightSteps = 8
        p.multiScatter = 0.9; p.phaseForward = 0.55; p.phaseBack = -0.1; p.absorption = 3; p.powder = 0.8
        p.cloudLightingFromAtmosphere = true
        p.coverage = 0.42; p.density = 0.04; p.erosion = 0.7; p.anvil = 0.75
        p.cloudBaseY = 1200; p.cloudTopY = 2500
        p.horizontalScale = 1.0 / 3600; p.weatherScale = 0.3
        p.cirrusCoverage = 0.58; p.cirrusOpacity = 0.24; p.cirrusAltitude = 8500; p.cirrusScale = 0.00042
        p.cirrusStretch = 5; p.cirrusSoftness = 0.85
        return p
    }

    func testWholeDomeBakeCost() throws {
        let engine = SimEngine.shared
        let device = engine.device
        let W = Int(ProcessInfo.processInfo.environment["CUMULUS_BAKE_W"] ?? "") ?? 4096, H = W / 2
        // The working tree's shader, compiled here: `swift test` does not compile .metal, so the
        // engine's own pipelines under test are whatever metallib was last built.
        let lib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: NishitaMultipleScatteringTests.shadersDir.appendingPathComponent("VolumetricSky.metal"))
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let f = lib.makeFunction(name: name) else { throw XCTSkip("\(name) missing") }
            return try device.makeComputePipelineState(function: f)  // gpu-ok: test harness
        }
        let dome = try pso("volSkyRenderCumulusMS"), light = try pso("volSkyCloudLightMS")
        let sweep = try pso("volSkyCumulusSunOD")
        guard let od = VolumetricCloudRenderer.makeSunODTexture(device: device) else { throw XCTSkip("no texture") }
        // The renderer uploads the uniforms and builds the atmosphere LUT into its own buffer.
        let cloud = VolumetricCloudRenderer(engine: engine, resolution: SIMD2(64, 32), iblResolution: SIMD2(32, 16))
        let p = Self.scattered()
        for _ in 0..<2 { cloud.renderNow(params: p, blocking: true) }
        let ub = cloud.skyUniformsBuffer
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: W, height: H, mipmapped: false)
        td.usage = [.shaderWrite, .shaderRead]; td.storageMode = .private
        guard let tex = device.makeTexture(descriptor: td) else { throw XCTSkip("no texture") }
        func bake() throws -> Double {
            guard let cb = engine.commandQueue.makeCommandBuffer(), let pre = cb.makeComputeCommandEncoder() else { throw XCTSkip("no cb") }
            pre.setComputePipelineState(light)
            pre.setBuffer(ub, offset: 0, index: 0)
            pre.setBuffer(ub, offset: VolumetricCloudRenderer.atmosphereLUTOffset, index: 1)
            pre.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1))
            pre.endEncoding()
            cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test harness
            guard let cb2 = engine.commandQueue.makeCommandBuffer() else { throw XCTSkip("no cb") }
            // The sun optical-depth sweep is part of a bake: timed with it.
            VolumetricCloudRenderer.encodeSunODSweep(into: cb2, pipeline: sweep, texture: od, noise: cloud.noiseTexture, uniforms: ub)
            guard let enc = cb2.makeComputeCommandEncoder() else { throw XCTSkip("no cb") }
            enc.setComputePipelineState(dome)
            enc.setTexture(tex, index: 0); enc.setTexture(cloud.noiseTexture, index: 1); enc.setTexture(od, index: 2)
            enc.setBuffer(ub, offset: 0, index: 0); enc.setBuffer(cloud.fallbackBurstLightBuffer, offset: 0, index: 1)
            enc.setBuffer(ub, offset: VolumetricCloudRenderer.atmosphereLUTOffset, index: 2)
            let tgw = min(dome.threadExecutionWidth, W), tgh = max(1, dome.maxTotalThreadsPerThreadgroup / max(1, tgw))
            enc.dispatchThreads(MTLSize(width: W, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: tgw, height: min(tgh, H), depth: 1))
            enc.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()  // gpu-ok: test harness timing
            if let e = cb2.error { throw e }
            return (cb2.gpuEndTime - cb2.gpuStartTime) * 1000
        }
        _ = try bake()
        var ms: [Double] = []
        for _ in 0..<7 { ms.append(try bake()) }
        ms.sort()
        let u = ub.contents().bindMemory(to: SkyUniforms.self, capacity: 1).pointee
        print(String(format: "CUMULUS BAKE %dx%d: median %.1f ms (min %.1f, max %.1f) · sun irradiance %.2f", W, H, ms[3], ms[0], ms[6], u.cloudLitSun.y))
        XCTAssertGreaterThan(u.cloudLitSun.y, 0.1, "the deck is lit (the prepass ran), or the bake skipped its lighting")
        XCTAssertLessThan(ms[3], 3000)
    }
}

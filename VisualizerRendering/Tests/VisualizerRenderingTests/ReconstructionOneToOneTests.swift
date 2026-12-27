import XCTest
import Metal
import simd
@testable import VisualizerRendering

/// **A frame drawn at the output's own size takes the fixed-weight resize, and it is the same picture** (Daydream DH-2062).
///
/// `illumiReconstructGather` answers a 1:1 Mitchell resize with nine fixed weights instead of the any-size loops. This runs
/// both on the real shader functions, compiled from source, over an HDR noise field (2^-12 to 2^12), and checks that
/// everything which is NOT 1:1 on the grid still takes the general path.
///
/// The yardstick is the kernel at whole-texel distances (`exact`), not the any-size loops: those take their distances from
/// `uv`, whose rounding is worth 2e-4 of a texel at 3840, so they are the less exact of the two. Errors are in units of the
/// brightest texel within the filter's reach, because the filter is linear in it.
@MainActor
final class ReconstructionOneToOneTests: XCTestCase {
    private static let kernels = """
    kernel void reconFill(texture2d<half, access::write> o [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
        uint h = (p.x * 73856093u) ^ (p.y * 19349663u); h ^= h >> 13; h *= 1274126177u; h ^= h >> 16;
        o.write(half4(half3(exp2(float3(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u) / 255.0 * 24.0 - 12.0)), 1.0h), p);
    }
    kernel void reconPair(texture2d<half, access::sample> t [[texture(0)]], device float4* out [[buffer(0)]],
                          constant float4& f [[buffer(1)]], constant float4& g [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
        uint w = uint(g.x), i = p.y * w + p.x;           // f = kernel, radius, uv shift · g = output size
        float2 uv = (float2(p) + 0.5) / g.xy + f.zw, s = float2(t.get_width(), t.get_height()) / g.xy;
        int2 last = int2(t.get_width(), t.get_height()) - 1, c = int2(rint(uv * float2(last + 1) - 0.5));
        float3 exact = 0.0; float sum = 0.0, brightest = 0.0; int reach = int(ceil(s.x * f.y));
        for (int y = -reach; y <= reach; ++y) for (int x = -reach; x <= reach; ++x) {
            float3 v = float3(t.read(uint2(clamp(c + int2(x, y), int2(0), last))).rgb);
            float k = illumiReconWeight(uint(f.x), f.y, float(x)) * illumiReconWeight(uint(f.x), f.y, float(y));
            exact += k * v; sum += k; brightest = max(brightest, max(v.x, max(v.y, v.z)));
        }
        out[3 * i]     = float4(illumiReconstructAnySize(t, uv, s, uint(f.x), f.y), brightest);
        out[3 * i + 1] = float4(illumiReconstructGather(t, uv, s, uint(f.x), f.y), 0.0);
        out[3 * i + 2] = float4(max(exact / sum, 0.0), 0.0);
    }
    """
    private static let library = Result { () throws -> MTLLibrary in
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/VisualizerRendering/Shaders/IlluminatoramaTonemap.metal")
        return try SimEngine.shared.device.makeLibrary(source: MetalSourceLoader.source(contentsOf: url) + "\n" + kernels, options: nil)
    }

    /// `apart`: any-size loops against the path a frame takes, with how many numbers `differ` at all. `anySize`, `shipped`: each
    /// against `exact` (means something at 1:1 only). All worst cases, in units of the brightest texel within reach.
    private struct Errors { var apart: Float = 0, differ = 0, anySize: Float = 0, shipped: Float = 0 }

    private func compare(_ filter: IlluminatoramaReconstructionFilter, input: SIMD2<Int> = SIMD2(131, 77),
                         output: SIMD2<Int>? = nil, shiftUV: SIMD2<Float> = .zero) throws -> Errors {
        let device = SimEngine.shared.device, lib = try Self.library.get(), size = output ?? input, n = size.x * size.y
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: input.x, height: input.y, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        let tex = try XCTUnwrap(device.makeTexture(descriptor: d)), out = try XCTUnwrap(device.makeBuffer(length: n * 48, options: .storageModeShared))
        let cb = try XCTUnwrap(SimEngine.shared.commandQueue.makeCommandBuffer()), enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        func run(_ name: String, _ w: Int, _ h: Int) throws {
            enc.setComputePipelineState(try device.makeComputePipelineState(function: XCTUnwrap(lib.makeFunction(name: name))))  // gpu-ok: test harness
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }
        enc.setTexture(tex, index: 0); enc.setBuffer(out, offset: 0, index: 0)
        var f = SIMD4<Float>(filter.uniform.x, filter.uniform.y, shiftUV.x, shiftUV.y), g = SIMD4<Float>(Float(size.x), Float(size.y), 0, 0)
        enc.setBytes(&f, length: 16, index: 1); enc.setBytes(&g, length: 16, index: 2)
        try run("reconFill", input.x, input.y); try run("reconPair", size.x, size.y)
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test harness
        if let e = cb.error { throw e }
        let v = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: 3 * n)
        var e = Errors(), lit = 0
        for i in 0..<n { for c in 0..<3 {
            let any = v[3 * i][c], shipped = v[3 * i + 1][c], exact = v[3 * i + 2][c], unit = max(v[3 * i].w, 1e-6)
            if any > 0 { lit += 1 }
            if any != shipped { e.differ += 1 }
            e.apart = max(e.apart, abs(any - shipped) / unit)
            e.anySize = max(e.anySize, abs(any - exact) / unit); e.shipped = max(e.shipped, abs(shipped - exact) / unit)
        } }
        XCTAssertGreaterThan(lit, n, "the field is lit, so equal is not two black pictures")
        return e
    }

    func testMitchellAtOneToOneIsTheGeneralFilter() throws {
        for size in [SIMD2(131, 77), SIMD2(3840, 16), SIMD2(16, 2160)] {   // the long ones carry a 4K frame's rounding in uv
            let e = try compare(.mitchellNetravali(), input: size)
            print("DH-2062 \(size.x)x\(size.y): shipped \(e.shipped), any-size \(e.anySize) from exact; \(e.apart) apart")
            XCTAssertLessThan(e.shipped, 1e-6, "\(size): the fixed weights are the kernel")
            XCTAssertLessThan(e.anySize, 1e-3, "\(size): and so are the any-size loops, to uv's rounding")
        }
    }

    func testTheFixedWeightsAreTheKernelsOwn() {
        let f = IlluminatoramaReconstructionFilter.mitchellNetravali()
        XCTAssertEqual(f.weight(0), 8.0 / 9.0, accuracy: 1e-12)
        XCTAssertEqual(f.weight(1), 1.0 / 18.0, accuracy: 1e-12)
        XCTAssertEqual(f.weight(2), 0, accuracy: 1e-12)
    }

    /// Anything else is untouched: another size, another width, a read between texels, another kernel.
    func testEverythingElseStillTakesTheGeneralFilter() throws {
        let m = IlluminatoramaReconstructionFilter.mitchellNetravali()
        for (name, r) in [("1.5x", try compare(m, input: SIMD2(192, 96), output: SIMD2(128, 64))),
                          ("2x", try compare(m, input: SIMD2(256, 128), output: SIMD2(128, 64))),
                          ("a wider Mitchell", try compare(.mitchellNetravali(radius: 2.4))),
                          ("a shifted read", try compare(m, shiftUV: SIMD2(0.3 / 131, 0.2 / 77))),
                          ("Blackman-Harris", try compare(.blackmanHarris()))] {
            XCTAssertEqual(r.differ, 0, "\(name) is the general path, exactly")
        }
        // A frame two texels off the output's width drifts across the grid. Where it crosses within 1/500 of a texel the fixed
        // weights stand in, and each of the four side weights is out by at most the kernel's slope there, 1/2 x 1/500.
        let drift = try compare(m, input: SIMD2(3840, 16), output: SIMD2(3838, 16))
        XCTAssertGreaterThan(drift.differ, 0); XCTAssertLessThan(drift.apart, 0.004)
    }
}

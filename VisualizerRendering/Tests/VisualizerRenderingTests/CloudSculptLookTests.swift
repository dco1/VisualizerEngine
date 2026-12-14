import XCTest
import Metal
import simd
import ImageIO
import UniformTypeIdentifiers
@testable import VisualizerRendering
@testable import VisualizerCore

/// Sculpted cumulus (Daydream DH-1893) — the fast look-dev loop: compiles the working tree's
/// VolumetricSky.metal, bakes the dome for the procedural deck and the sculpted one (Daydream's
/// Scattered deck, a 3 pm or golden-hour sun), and writes a perspective view of each from the
/// ground, side by side, plus the GPU cost of the sculpt bake. A capture for the eye, not a gate:
/// the asserts only prove the bake ran and lit something. The app's
/// HouseRenderBridgeGPUTests_CloudBaseline is the real picture (tone chain, exposure, lane).
///
///   SCULPT_LOOK_DIR   where the PNGs go (default: the temp directory)
///   SCULPT_LOOK_TAG   suffix for the file names
///   SCULPT_LOOK_HOUR  "3pm" (default) or "golden"
@MainActor
final class CloudSculptLookTests: XCTestCase {

    override func tearDown() {
        SimEngine.shared.pipelineCache.removeOverrideLibrary(for: SimEngine.shared.device)
        super.tearDown()
    }

    func testSculptedDeckLook() throws {
        let env = ProcessInfo.processInfo.environment
        let engine = SimEngine.shared
        let device = engine.device
        let lib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: NishitaMultipleScatteringTests.shadersDir.appendingPathComponent("VolumetricSky.metal"))
        engine.pipelineCache.installOverrideLibrary(lib, for: device)

        let W = 4096, H = 2048
        let cloud = VolumetricCloudRenderer(engine: engine, resolution: SIMD2(W, H), iblResolution: SIMD2(64, 32))
        var p = CumulusBakeCostTests.scattered()
        let golden = env["SCULPT_LOOK_HOUR"] == "golden"
        let el: Float = (golden ? 6 : 38) * .pi / 180, az: Float = 0.6
        p.sunDir = -SIMD3<Float>(cos(el) * cos(az), sin(el), cos(el) * sin(az))
        p.cameraPos = SIMD3(0, 2, 0)
        func vec(_ k: String) -> SIMD4<Float>? {
            guard let v = env[k]?.split(separator: ",").compactMap({ Float($0) }), v.count == 4 else { return nil }
            return SIMD4(v[0], v[1], v[2], v[3])
        }
        if let t = vec("SCULPT_TUNE") { p.sculptTune = t }
        if let t = vec("SCULPT_SHAPE") { p.sculptShape = t }
        let hfov = Float(env["SCULPT_LOOK_FOV"] ?? "") ?? 1.25
        let pitchOverride = Float(env["SCULPT_LOOK_PITCH"] ?? "")

        var views: [[UInt8]] = []
        var exposure: Float = 0
        let vw = 960, vh = 600
        for sculpted in [false, true] {
            p.cumulusSculpted = sculpted
            if sculpted {
                if let v = Float(env["SCULPT_DENSITY"] ?? "") { p.density = v }
                if let v = Float(env["SCULPT_MS"] ?? "") { p.multiScatter = v }
                if let v = Float(env["SCULPT_POWDER"] ?? "") { p.powder = v }
            }
            for _ in 0..<3 { cloud.renderNow(params: p, blocking: true) }
            if sculpted {
                // The sculpt bake alone, on the GPU clock.
                var ms: [Double] = []
                for _ in 0..<5 {
                    guard let cb = engine.commandQueue.makeCommandBuffer() else { throw XCTSkip("no cb") }
                    cloud.encodeSculptBake(into: cb)
                    cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test harness timing
                    if let e = cb.error { throw e }
                    ms.append((cb.gpuEndTime - cb.gpuStartTime) * 1000)
                }
                ms.sort()
                print(String(format: "SCULPT BAKE: median %.1f ms (min %.1f, max %.1f)", ms[2], ms[0], ms[4]))
                // What a time scrub pays per dome re-bake: the sun moved, the deck did not — lights only.
                var relight: [Double] = []
                for i in 0..<5 {
                    cloud.sculpt.frame?.sunDir.y += (i % 2 == 0 ? 0.01 : -0.01)
                    guard let cb = engine.commandQueue.makeCommandBuffer() else { throw XCTSkip("no cb") }
                    cloud.encodeSculptBake(into: cb, force: false)
                    cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test harness timing
                    relight.append((cb.gpuEndTime - cb.gpuStartTime) * 1000)
                }
                relight.sort()
                print(String(format: "SCULPT RELIGHT (sun moved): median %.1f ms", relight[2]))
                try Self.printVolumeStats(cloud, device: device, queue: engine.commandQueue)
                cloud.renderNow(params: p, blocking: true)
            }
            let t0 = CACurrentMediaTime()
            cloud.renderNow(params: p, blocking: true)
            print(String(format: "DOME %@ %dx%d: %.0f ms wall (incl. its bake)", sculpted ? "sculpted" : "procedural", W, H, (CACurrentMediaTime() - t0) * 1000))
            let px = try Self.readRGBA16F(cloud.outputTexture, device: device, queue: engine.commandQueue)
            // Two views from the ground: across the sun (side light) and toward it (back light).
            var frame = [UInt8](repeating: 255, count: vw * 2 * vh * 4)
            for (vi, yaw) in [az + 1.7, az + 0.25].enumerated() {
                let lin = Self.perspective(px, W: W, H: H, yaw: yaw, pitch: pitchOverride ?? (golden ? 0.32 : 0.52), hfov: hfov, w: vw, h: vh)
                if exposure == 0 {
                    let lum = lin.indices.filter { $0 % 3 == 0 }.map { 0.2126 * lin[$0] + 0.7152 * lin[$0 + 1] + 0.0722 * lin[$0 + 2] }.sorted()
                    exposure = 0.22 / max(lum[lum.count / 2], 1e-6)
                }
                for y in 0..<vh { for x in 0..<vw {
                    for c in 0..<3 {
                        let v = lin[(y * vw + x) * 3 + c] * exposure
                        let t = v * (1 + v / 9) / (1 + v)     // Reinhard with a white point at 3
                        frame[(y * vw * 2 + vi * vw + x) * 4 + c] = UInt8(min(255, max(0, pow(t, 1 / 2.2) * 255)))
                    }
                }}
            }
            views.append(frame)
        }
        let dir = env["SCULPT_LOOK_DIR"] ?? NSTemporaryDirectory()
        let tag = (golden ? "golden" : "3pm") + (env["SCULPT_LOOK_TAG"].map { "-" + $0 } ?? "")
        var both = views[0]; both.append(contentsOf: views[1])   // procedural on top, sculpted below
        let path = "\(dir)/sculpt-look-\(tag).png"
        try Self.writePNG(both, width: vw * 2, height: vh * 2, to: path)
        try Self.writePNG(views[1], width: vw * 2, height: vh, to: "\(dir)/sculpt-only-\(tag).png")
        print("SCULPT LOOK → \(path)")
        XCTAssertNotEqual(views[0], views[1], "the sculpted deck changed the sky")
    }

    /// The procedural deck (sculpt OFF) renders bit-identically to a reference shader tree — the
    /// gate for DH-1893's refactor of `cumulusSampleLight`. Skips unless SCULPT_REFERENCE_SHADERS
    /// names a directory holding an older Shaders/ tree (e.g. `git archive HEAD` of it).
    func testProceduralDeckMatchesReferenceShaders() throws {
        guard let refDir = ProcessInfo.processInfo.environment["SCULPT_REFERENCE_SHADERS"] else {
            throw XCTSkip("set SCULPT_REFERENCE_SHADERS to an older Shaders/ directory")
        }
        let engine = SimEngine.shared, device = engine.device
        let newLib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: NishitaMultipleScatteringTests.shadersDir.appendingPathComponent("VolumetricSky.metal"))
        let oldLib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: URL(fileURLWithPath: refDir).appendingPathComponent("VolumetricSky.metal"))
        for (name, el) in [("3pm", Float(38)), ("golden", Float(6))] {
            var p = CumulusBakeCostTests.scattered()
            let e = el * .pi / 180, az: Float = 0.6
            p.sunDir = -SIMD3<Float>(cos(e) * cos(az), sin(e), cos(e) * sin(az))
            var frames: [[Float]] = []
            for lib in [oldLib, newLib] {
                engine.pipelineCache.installOverrideLibrary(lib, for: device)
                let cloud = VolumetricCloudRenderer(engine: engine, resolution: SIMD2(1024, 512), iblResolution: SIMD2(64, 32))
                for _ in 0..<2 { cloud.renderNow(params: p, blocking: true) }
                frames.append(try Self.readRGBA16F(cloud.outputTexture, device: device, queue: engine.commandQueue))
            }
            let differing = zip(frames[0], frames[1]).filter { $0 != $1 }.count
            print("SCULPT-OFF identity \(name): \(differing) of \(frames[0].count) channels differ")
            XCTAssertEqual(differing, 0, "\(name): the procedural deck changed")
        }
    }

    /// The bake is KEYED (DH-1893): a deck drifting in the wind re-bakes nothing — its volumes live in
    /// the wind frame — and still matches a full re-bake; a moved sun re-lights it without re-shaping
    /// it. Before, every dome bake re-ran the whole ~60 ms sculpt bake.
    func testDriftReusesTheBakeAndTheSunOnlyRelightsIt() throws {
        let engine = SimEngine.shared, device = engine.device
        let lib = try MetalSourceLoader.makeLibrary(device: device, contentsOf: NishitaMultipleScatteringTests.shadersDir.appendingPathComponent("VolumetricSky.metal"))
        engine.pipelineCache.installOverrideLibrary(lib, for: device)
        let cloud = VolumetricCloudRenderer(engine: engine, resolution: SIMD2(1024, 512), iblResolution: SIMD2(64, 32))
        var p = CumulusBakeCostTests.scattered()
        p.cumulusSculpted = true
        let el: Float = 38 * .pi / 180, az: Float = 0.6
        p.sunDir = -SIMD3<Float>(cos(el) * cos(az), sin(el), cos(el) * sin(az))
        p.cameraPos = SIMD3(0, 2, 0)
        p.windSpeed = 1
        p.time = 0
        for _ in 0..<2 { cloud.renderNow(params: p, blocking: true) }
        let still = try Self.readRGBA16F(cloud.outputTexture, device: device, queue: engine.commandQueue)
        let f0 = cloud.sculpt.fieldBakes, l0 = cloud.sculpt.lightBakes
        p.time = 40   // 40 m of drift: inside one level-0 box step (~94 m)
        cloud.renderNow(params: p, blocking: true)
        let drifted = try Self.readRGBA16F(cloud.outputTexture, device: device, queue: engine.commandQueue)
        XCTAssertEqual(cloud.sculpt.fieldBakes, f0, "a drifting deck re-shaped its volumes")
        XCTAssertEqual(cloud.sculpt.lightBakes, l0, "a drifting deck re-lit its volumes")
        XCTAssertNotEqual(still, drifted, "the deck did not drift")

        guard let cb = engine.commandQueue.makeCommandBuffer() else { throw XCTSkip("no cb") }
        cloud.encodeSculptBake(into: cb, force: true)
        cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test harness
        cloud.renderNow(params: p, blocking: true)
        let rebaked = try Self.readRGBA16F(cloud.outputTexture, device: device, queue: engine.commandQueue)
        let worst = zip(drifted, rebaked).map { abs($0 - $1) / max(abs($1), 0.05) }.max() ?? 0
        let nDiff = zip(drifted, rebaked).filter { abs($0 - $1) > 1e-3 * max(abs($1), 0.05) }.count
        print(String(format: "SCULPT DRIFT: reused vs re-baked, worst relative channel difference %.2e, %d of %d channels differ", worst, nDiff, drifted.count))
        XCTAssertEqual(nDiff, 0, "the reused bake differs from a full re-bake of the drifted deck (worst \(worst))")

        let fB = cloud.sculpt.fieldBakes, lB = cloud.sculpt.lightBakes
        let el2: Float = 36 * .pi / 180
        p.sunDir = -SIMD3<Float>(cos(el2) * cos(az), sin(el2), cos(el2) * sin(az))
        cloud.renderNow(params: p, blocking: true)
        XCTAssertEqual(cloud.sculpt.fieldBakes, fB, "a moved sun re-shaped the deck")
        XCTAssertEqual(cloud.sculpt.lightBakes, lB + 1, "a moved sun did not re-light the deck")
    }

    /// Stats of the level-0 field, mass and light volumes, and the params the GPU wrote.
    static func printVolumeStats(_ cloud: VolumetricCloudRenderer, device: MTLDevice, queue: MTLCommandQueue) throws {
        guard let b = cloud.sculpt.bindings else { print("SCULPT: no bindings"); return }
        func read(_ t: MTLTexture, comps: Int) throws -> [Float] {
            let bytes = t.width * t.height * t.depth * comps * 2
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared), let cb = queue.makeCommandBuffer(), let bl = cb.makeBlitCommandEncoder() else { throw XCTSkip("blit") }
            bl.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: t.width, height: t.height, depth: t.depth),
                    to: buf, destinationOffset: 0, destinationBytesPerRow: t.width * comps * 2, destinationBytesPerImage: t.width * t.height * comps * 2)
            bl.endEncoding(); cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test readback
            let ptr = buf.contents().bindMemory(to: Float16.self, capacity: bytes / 2)
            return (0..<(bytes / 2)).map { Float(ptr[$0]) }
        }
        let f = try read(b.fields[0], comps: 1)
        let inside = f.filter { $0 > 0 }.count
        print(String(format: "SCULPT field0: min %.0f max %.0f inside %.2f%%", f.min()!, f.max()!, 100 * Double(inside) / Double(f.count)))
        do {   // projected cover: the share of columns with cloud anywhere above them (level 0)
            let t = b.fields[0], W = t.width, L = t.depth
            var covered = 0
            for z in 0..<W { for x in 0..<W {
                for l in 0..<L where f[(l * W + z) * W + x] > 0 { covered += 1; break }
            }}
            print(String(format: "SCULPT projected cover: %.3f", Double(covered) / Double(W * W)))
        }
        // Slices of field0: horizontal ones at 3 heights, and a vertical one through the box centre.
        do {
            let t = b.fields[0], W = t.width, L = t.depth
            var img = [UInt8](repeating: 0, count: W * 2 * (W + L * 4) * 4)
            let IW = W * 2
            func put(_ x: Int, _ y: Int, _ d: Float) {
                let i = (y * IW + x) * 4
                let v = d > 0 ? UInt8(min(255, 120 + d)) : UInt8(max(0, min(90, 90 + d / 4)))
                img[i] = v; img[i + 1] = d > 0 ? v : v / 2; img[i + 2] = d > 0 ? v : 40; img[i + 3] = 255
            }
            for (k, layer) in [L / 6, L / 2].enumerated() {
                for z in 0..<W { for x in 0..<W { put(k * W + x, z, f[(layer * W + z) * W + x]) } }
            }
            for (k, row) in [W / 2, W / 3].enumerated() {
                for l in 0..<L { for x in 0..<W {
                    let d = f[(l * W + row) * W + x]
                    for r in 0..<4 { put(k * W + x, W + (L - 1 - l) * 4 + r, d) }
                }}
            }
            let dir = ProcessInfo.processInfo.environment["SCULPT_LOOK_DIR"] ?? NSTemporaryDirectory()
            try writePNG(img, width: IW, height: W + L * 4, to: "\(dir)/sculpt-field0.png")
            // 1:1 side slices (x–y and z–y) through the deepest voxel, 4 px per voxel, ±40 voxels.
            var best = 0, bv: Float = -1e9
            for i in 0..<f.count where f[i] > bv { bv = f[i]; best = i }
            let bx = best % W, bz = (best / W) % W
            let R = 40, S = 4, side = 2 * R * S
            var sl = [UInt8](repeating: 0, count: side * 2 * L * S * 4)
            for k in 0..<2 { for l in 0..<L { for o in -R..<R {
                let x = k == 0 ? bx + o : bx, z = k == 0 ? bz : bz + o
                guard x >= 0, x < W, z >= 0, z < W else { continue }
                let d = f[(l * W + z) * W + x]
                let v = d > 0 ? UInt8(min(255, 140 + d)) : UInt8(max(0, min(90, 90 + d / 3)))
                for yy in 0..<S { for xx in 0..<S {
                    let px = k * side + (o + R) * S + xx, py = (L - 1 - l) * S + yy
                    let i = (py * side * 2 + px) * 4
                    sl[i] = v; sl[i + 1] = d > 0 ? v : v / 2; sl[i + 2] = d > 0 ? v : 40; sl[i + 3] = 255
                }}
            }}}
            try writePNG(sl, width: side * 2, height: L * S, to: "\(dir)/sculpt-side.png")
        }
        let m = try read(cloud.sculpt.masses[0], comps: 1)
        print(String(format: "SCULPT mass0: max %.2f mean %.4f nonzero %.2f%%", m.max()!, m.reduce(0, +) / Float(m.count), 100 * Double(m.filter { $0 > 0.01 }.count) / Double(m.count)))
        let l = try read(b.lights[0], comps: 4)
        var tauIn: [Float] = [], skyIn: [Float] = [], litIn: [Float] = [], dnIn: [Float] = []
        for i in 0..<m.count where m[i] > 0.3 { tauIn.append(l[i * 4]); skyIn.append(l[i * 4 + 1]); litIn.append(l[i * 4 + 2]); dnIn.append(l[i * 4 + 3]) }
        func q(_ a: [Float]) -> String { let s = a.sorted(); return s.isEmpty ? "-" : String(format: "p10 %.2f p50 %.2f p90 %.2f", s[s.count / 10], s[s.count / 2], s[s.count * 9 / 10]) }
        print("SCULPT light0 in cloud: tau \(q(tauIn)) | sky \(q(skyIn)) | lit \(q(litIn)) | below \(q(dnIn))")
        if let pb = cloud.sculpt.puffs, let bb = cloud.sculpt.bounds {
            func readBuf(_ src: MTLBuffer) throws -> [SIMD4<Float>] {
                guard let dst = device.makeBuffer(length: src.length, options: .storageModeShared), let cb = queue.makeCommandBuffer(), let bl = cb.makeBlitCommandEncoder() else { throw XCTSkip("blit") }
                bl.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length); bl.endEncoding(); cb.commit(); cb.waitUntilCompleted()  // gpu-ok
                return Array(UnsafeBufferPointer(start: dst.contents().bindMemory(to: SIMD4<Float>.self, capacity: src.length / 16), count: src.length / 16))
            }
            let bounds = try readBuf(bb), puffs = try readBuf(pb)
            let K = CloudSculptState.puffsPerCell
            let occupied = bounds.filter { $0.w > 0 }.count
            if let (ci, bd) = bounds.enumerated().max(by: { $0.element.w < $1.element.w }).map({ ($0.offset, $0.element) }) {
                var count = 0
                var lines: [String] = []
                for k in 0..<K {
                    let c = puffs[(ci * K + k) * 2], r = puffs[(ci * K + k) * 2 + 1]
                    if r.x <= 0 { break }
                    count += 1
                    do { lines.append(String(format: "  #%d c(%.0f,%.0f,%.0f) blend %.0f r(%.0f,%.0f,%.0f)", k, c.x - bd.x, c.y, c.z - bd.z, c.w, r.x, r.y, r.z)) }
                }
                print("SCULPT puffs: \(occupied) clouds; biggest bound r \(Int(bd.w)) m with \(count) puffs")
                lines.forEach { print($0) }
            }
        }
        let p = b.params.contents().bindMemory(to: CloudSculptParamsHost.self, capacity: 1).pointee
        print("SCULPT params: box0 \(p.box0) box2 \(p.box2) lightVoxel \(p.lightVoxel) slab \(p.slab) grid \(p.grid) cellBase \(p.cellBase) lightDir \(p.lightDir)")
    }

    static func readRGBA16F(_ tex: MTLTexture, device: MTLDevice, queue: MTLCommandQueue) throws -> [Float] {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: tex.width, height: tex.height, mipmapped: false)
        d.storageMode = .shared
        guard let dst = device.makeTexture(descriptor: d), let cb = queue.makeCommandBuffer(), let b = cb.makeBlitCommandEncoder() else { throw XCTSkip("no blit") }
        b.copy(from: tex, to: dst); b.endEncoding(); cb.commit(); cb.waitUntilCompleted()  // gpu-ok: test readback
        var half = [Float16](repeating: 0, count: tex.width * tex.height * 4)
        half.withUnsafeMutableBytes { dst.getBytes($0.baseAddress!, bytesPerRow: tex.width * 8, from: MTLRegionMake2D(0, 0, tex.width, tex.height), mipmapLevel: 0) }
        return half.map { Float($0) }
    }

    /// A pinhole view of the equirect dome (the kernel's mapping: u = azimuth / 2π from +X toward +Z,
    /// v = 0.5 − elevation / π), bilinear. Linear RGB, 3 floats a pixel.
    static func perspective(_ px: [Float], W: Int, H: Int, yaw: Float, pitch: Float, hfov: Float, w: Int, h: Int) -> [Float] {
        let fwd = SIMD3<Float>(cos(pitch) * cos(yaw), sin(pitch), cos(pitch) * sin(yaw))
        let right = normalize(cross(fwd, SIMD3(0, 1, 0)))
        let up = cross(right, fwd)
        let tx = tan(hfov / 2), ty = tx * Float(h) / Float(w)
        var out = [Float](repeating: 0, count: w * h * 3)
        func tap(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let xi = (x % W + W) % W, yi = min(max(y, 0), H - 1)
            let i = (yi * W + xi) * 4
            return SIMD3(px[i], px[i + 1], px[i + 2])
        }
        for y in 0..<h { for x in 0..<w {
            let sx = (2 * (Float(x) + 0.5) / Float(w) - 1) * tx, sy = (1 - 2 * (Float(y) + 0.5) / Float(h)) * ty
            let d = normalize(fwd + right * sx + up * sy)
            var a = atan2(d.z, d.x); if a < 0 { a += 2 * .pi }
            let u = a / (2 * .pi) * Float(W) - 0.5, v = (0.5 - asin(max(-1, min(1, d.y))) / .pi) * Float(H) - 0.5
            let x0 = Int(floor(u)), y0 = Int(floor(v)), fx = u - floor(u), fy = v - floor(v)
            let c = (tap(x0, y0) * (1 - fx) + tap(x0 + 1, y0) * fx) * (1 - fy) + (tap(x0, y0 + 1) * (1 - fx) + tap(x0 + 1, y0 + 1) * fx) * fy
            out[(y * w + x) * 3] = c.x; out[(y * w + x) * 3 + 1] = c.y; out[(y * w + x) * 3 + 2] = c.z
        }}
        return out
    }

    static func writePNG(_ rgba: [UInt8], width: Int, height: Int, to path: String) throws {
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = rgba.withUnsafeBytes({ raw -> CGContext? in
            let c = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs,
                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            c?.data?.copyMemory(from: raw.baseAddress!, byteCount: rgba.count)
            return c
        }), let img = ctx.makeImage(),
              let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw XCTSkip("png")
        }
        CGImageDestinationAddImage(dst, img, nil)
        CGImageDestinationFinalize(dst)
    }
}

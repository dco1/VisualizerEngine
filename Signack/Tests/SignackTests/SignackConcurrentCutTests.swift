import XCTest
import Metal
import simd
@testable import Signack
@testable import SignackGPU

/// Many cuts in one pass: the stage-by-stage concurrent encoding (`SignackGPUCutPass.concurrentStages`)
/// selects the same clusters and compacts the same indices for EVERY cut as the cut-by-cut serial
/// encoding does — cuts of one shared hierarchy included (a row of the same tree) — and prints both costs.
final class SignackConcurrentCutTests: XCTestCase {

    func testConcurrentStagesMatchTheSerialPass() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let pipelines = SignackGPUPipelines.shared(device: device) else { throw XCTSkip("no Metal") }
        let ico = SignackTestMeshes.icosphere(subdivisions: 5)
        let (cm, atoms, cards) = SignackTestMeshes.cards(6000)
        let hierarchies = [
            SignackHierarchyBuilder().build(positions: ico.positions, indices: ico.indices, simplifier: SignackEdgeCollapse()),
            SignackHierarchyBuilder().build(positions: cm.positions, indices: cm.indices, atoms: atoms,
                                            simplifier: SignackCardSimplifier(cards: cards, seed: 7)),
        ]
        var work: [(cut: SignackGPUCut, view: SignackView)] = []
        for h in hierarchies {
            guard let gh = SignackGPUHierarchy(device: device, hierarchy: h) else { return XCTFail("hierarchy") }
            let views = SignackGPUParityTests.views(radius: h.bounds.w, center: h.bounds.center)
            for (k, view) in views.prefix(20).enumerated() {
                guard let cut = SignackGPUCut(hierarchy: gh, device: device) else { return XCTFail("cut") }
                if k % 3 != 0, let f = view.frustum { cut.shadowViews = [f] }   // some cuts carry a shadow view
                work.append((cut, view))
            }
        }
        XCTAssertGreaterThanOrEqual(work.count, 16)
        defer { SignackGPUCutPass.concurrentStages = true }

        struct Result: Equatable { var cut: [UInt32], on: [UInt32], shadow: Int, primary: Int, indices: [UInt32], primaryIndices: [UInt32] }
        func run(concurrent: Bool) -> (results: [Result], ms: Double) {
            SignackGPUCutPass.concurrentStages = concurrent
            var times: [Double] = []
            for _ in 0..<30 {
                guard let cb = queue.makeCommandBuffer() else { XCTFail("cb"); break }
                SignackGPUCutPass.encode(work, pipelines: pipelines, commandBuffer: cb)
                cb.commit(); cb.waitUntilCompleted()
                times.append((cb.gpuEndTime - cb.gpuStartTime) * 1000)
            }
            times.sort()
            let results = work.map { w -> Result in
                let s = w.cut.readSelection()
                let n = w.cut.lastShadowIndexCount, p = w.cut.lastPrimaryIndexCount
                let out = w.cut.outputIndices.contents().bindMemory(to: UInt32.self, capacity: max(n, 1))
                let drawn = Array(UnsafeBufferPointer(start: out, count: n))
                return Result(cut: s.lodCut, on: s.onScreen, shadow: n, primary: p, indices: drawn.sorted(),
                              primaryIndices: Array(drawn[(n - p)...]).sorted())
            }
            return (results, times[times.count / 2])
        }
        let serial = run(concurrent: false), concurrent = run(concurrent: true), again = run(concurrent: false)
        XCTAssertGreaterThan(serial.results.reduce(0) { $0 + $1.shadow }, 10_000, "the pass drew triangles")
        XCTAssertGreaterThan(Set(serial.results.map(\.shadow)).count, 3, "the views differ")
        for k in work.indices {
            XCTAssertEqual(concurrent.results[k], serial.results[k], "cut \(k): same selection and indices")
        }
        print(String(format: "Signack cut pass, %d cuts: serial %.4f ms · concurrent stages %.4f ms · serial %.4f ms",
                     work.count, serial.ms, concurrent.ms, again.ms))
    }
}

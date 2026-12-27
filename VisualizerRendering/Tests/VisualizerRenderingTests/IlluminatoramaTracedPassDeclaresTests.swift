import XCTest

/// Every pass that binds a top-level ray structure must declare the per-mesh ones under it. Three did not, and an export
/// could hang the GPU in one of them. Metal says nothing outside its validation layer, so the source is what is read.
final class IlluminatoramaTracedPassDeclaresTests: XCTestCase {
    func testEveryTracedPassDeclaresItsMeshStructures() throws {
        let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/VisualizerRendering/Illuminatorama")
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "swift" }
        var binds = 0
        for file in files {
            let lines = try String(contentsOf: file, encoding: .utf8).components(separatedBy: "\n")
            for (i, line) in lines.enumerated() where line.contains("setAccelerationStructure(") {
                binds += 1
                // The declaration sits after the bind and before the pass ends; the longest gap today is under 90 lines.
                let after = lines[i..<min(lines.count, i + 90)].joined(separator: "\n")
                let pass = after.components(separatedBy: "endEncoding()").first ?? after
                XCTAssertTrue(["declareTraceResources(", "declare(enc)", "useAll", "useResource"].contains { pass.contains($0) },
                              "\(file.lastPathComponent):\(i + 1) traces without declaring the mesh structures")
            }
        }
        XCTAssertGreaterThan(binds, 10, "the scan found almost no traced passes: has the code moved?")
    }
}

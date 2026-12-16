import Foundation
import Metal

/// Where the renderer's graphics memory goes, by owner (DH-1784). `device.currentAllocatedSize`
/// says how much; this says WHICH texture/buffer, by walking the renderer's stored properties.
/// Diagnostic only — it reflects, so never call it per frame.
extension IlluminatoramaRenderer {

    public struct GPUMemoryEntry: Sendable {
        public let path: String
        public let label: String
        public let kind: String        // "tex 512x512x410 bgra8 mips10" / "buf"
        public let bytes: Int
    }

    /// Every distinct Metal texture/buffer reachable from the renderer (depth ≤ 5), biggest first.
    public func gpuMemoryReport() -> [GPUMemoryEntry] {
        var seen = Set<ObjectIdentifier>()
        var out: [GPUMemoryEntry] = []

        func visit(_ value: Any, path: String, depth: Int) {
            if let tex = value as? MTLTexture {
                guard seen.insert(ObjectIdentifier(tex as AnyObject)).inserted else { return }
                out.append(GPUMemoryEntry(
                    path: path, label: tex.label ?? "",
                    kind: "tex \(tex.width)x\(tex.height)x\(max(tex.depth, tex.arrayLength)) \(tex.pixelFormat.rawValue) mips\(tex.mipmapLevelCount)",
                    bytes: tex.allocatedSize))
                return
            }
            if let buf = value as? MTLBuffer {
                guard seen.insert(ObjectIdentifier(buf as AnyObject)).inserted else { return }
                out.append(GPUMemoryEntry(path: path, label: buf.label ?? "", kind: "buf", bytes: buf.allocatedSize))
                return
            }
            if let heap = value as? MTLHeap {
                guard seen.insert(ObjectIdentifier(heap as AnyObject)).inserted else { return }
                out.append(GPUMemoryEntry(path: path, label: heap.label ?? "", kind: "heap", bytes: heap.size))
                return
            }
            guard depth < 5 else { return }
            let mirror = Mirror(reflecting: value)
            if mirror.displayStyle == .class {
                guard seen.insert(ObjectIdentifier(value as AnyObject)).inserted else { return }
                // Don't walk into system objects (queues, devices, libraries, pipelines).
                let name = String(reflecting: type(of: value))
                if name.hasPrefix("NS") || name.hasPrefix("__") || name.contains("Metal") || name.contains("OS_") { return }
            }
            for child in mirror.children {
                let key = child.label ?? "·"
                visit(child.value, path: path.isEmpty ? key : "\(path).\(key)", depth: depth + 1)
            }
        }
        visit(self, path: "", depth: 0)
        return out.sorted { $0.bytes > $1.bytes }
    }

    /// A printable summary: the total, then the largest `top` rows.
    public func gpuMemoryReportText(top: Int = 40) -> String {
        let rows = gpuMemoryReport()
        let total = rows.reduce(0) { $0 + $1.bytes }
        var s = "GPU memory by owner: \(rows.count) resources, \(total / 1_048_576) MB reachable from the renderer\n"
        // By owning group: first path component, with buffers/textures split.
        var groups: [String: (Int, Int)] = [:]
        for r in rows {
            let head = String(r.path.split(separator: ".").first ?? "·")
            let key = "\(head) [\(r.kind.hasPrefix("tex") ? "textures" : "buffers")]"
            let g = groups[key] ?? (0, 0)
            groups[key] = (g.0 + r.bytes, g.1 + 1)
        }
        for (k, v) in groups.sorted(by: { $0.value.0 > $1.value.0 }).prefix(25) {
            s += String(format: "  GROUP %7d MB  x%-5d %@\n", v.0 / 1_048_576, v.1, k)
        }
        for (name, a) in [("albedoAtlas", albedoAtlas), ("nonColorAtlas", nonColorAtlas)] {
            s += "  ATLAS \(name): \(a.nextSlice) of \(a.capacity) slices written, \(a.freeSliceCount) returned for reuse\n"
        }
        for r in rows.prefix(top) {
            s += String(format: "  %7d MB  %@  %@  %@\n", r.bytes / 1_048_576, r.path, r.kind, r.label)
        }
        return s
    }

    /// The mesh table by name: vertex + index bytes per registered mesh, grouped by the first two
    /// `_`-separated words of its name (`tree_birch`, `site_wide`, …), then the biggest meshes.
    public func gpuMeshReportText(top: Int = 25) -> String {
        var groups: [String: (bytes: Int, count: Int, verts: Int)] = [:]
        var rows: [(String, Int, Int)] = []
        for (kind, mesh) in kMisc.meshes {
            let name: String
            if case .custom(let n) = kind { name = n } else { name = "\(kind)" }
            let bytes = mesh.vertexBuffer.allocatedSize + mesh.indexBuffer.allocatedSize
            let key = name.split(separator: "_").prefix(2).joined(separator: "_")
            let g = groups[key] ?? (0, 0, 0)
            groups[key] = (g.bytes + bytes, g.count + 1, g.verts + mesh.vertexCount)
            rows.append((name, bytes, mesh.vertexCount))
        }
        var s = "Mesh table: \(rows.count) meshes, \(rows.reduce(0) { $0 + $1.1 } / 1_048_576) MB\n"
        for (k, v) in groups.sorted(by: { $0.value.bytes > $1.value.bytes }).prefix(30) {
            s += String(format: "  MESHGROUP %6d MB  x%-5d %9d verts  %@\n", v.bytes / 1_048_576, v.count, v.verts, k)
        }
        for r in rows.sorted(by: { $0.1 > $1.1 }).prefix(top) {
            s += String(format: "  MESH %6d MB  %9d verts  %@\n", r.1 / 1_048_576, r.2, r.0)
        }
        return s
    }
}

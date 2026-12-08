import simd

/// Which 8×8-cell BLOCKS of each ring a view can draw blades from. `GrassTiles.metal` runs one thread
/// per slot of a listed block and nothing for the rest, so the list is where a frame's generate cost is
/// decided: of a ring's window, only the part inside its distance band AND the view cone is visited.
///
/// The list is CONSERVATIVE — a block is dropped only when no blade rooted in it could pass the kernel's
/// own tests (ring fade, view planes with the blade's radius) — so listing more changes nothing drawn.
struct GrassTileBlocks {
    static let cellsPerSide = 8

    struct View {
        var camera: SIMD3<Float>
        /// Inward view planes (xyz = unit normal, w = offset), or nil for no view cull.
        var planes: [SIMD4<Float>]?
        /// Blades this close to the camera (m, plan) are kept whatever the planes say.
        var alwaysKeepRadius: Float
        /// Lowest and highest ground a blade can root on.
        var groundY: ClosedRange<Float>
        /// Wind amplitude as the kernel receives it (already scaled by the host's gust).
        var windAmp: Float
    }

    /// World block coordinates, ring after ring.
    private(set) var blocks: [SIMD2<Int32>] = []
    /// Each ring's slice of `blocks`.
    private(set) var ranges: [(offset: Int, count: Int)] = []

    /// The most blocks a ring of `window` cells can list: its disc's bounding square, block-aligned.
    static func maxBlocks(window: Int) -> Int {
        let side = Int((0.92 * Float(window) / Float(cellsPerSide)).rounded(.up)) + 2
        return side * side
    }

    /// - Parameter cull: false lists every block of every ring's bounding square (the whole field's cost).
    init(params: GrassTileField.Params, view: View, cull: Bool = true) {
        let cam = SIMD2(view.camera.x, view.camera.z)
        for (r, ring) in params.rings.enumerated() {
            let c = params.baseCellSize * Float(1 << r)
            let side = c * Float(Self.cellsPerSide)
            let rOut = 0.46 * Float(ring.window) * c
            let rIn = r == 0 ? Float(0) : 0.4 * 0.46 * Float(params.rings[r - 1].window) * (c * 0.5)
            // A blade's reach past its root, as the kernel bounds it for its own view test.
            let tallest = (params.heightMin + params.heightRange) * 1.25 * (1 + params.heightPerRing * Float(r))
            let reach = 1.4 * tallest + abs(view.windAmp) * 1.3 * (tallest / 0.05) + 0.05
            let slack = 0.01 * c
            let lo = SIMD2(Int32(((cam.x - rOut) / side).rounded(.down)), Int32(((cam.y - rOut) / side).rounded(.down)))
            let hi = SIMD2(Int32(((cam.x + rOut) / side).rounded(.down)), Int32(((cam.y + rOut) / side).rounded(.down)))
            let offset = blocks.count
            let limit = Self.maxBlocks(window: ring.window)
            for bz in lo.y...hi.y {
                for bx in lo.x...hi.x where blocks.count - offset < limit {
                    guard cull else { blocks.append(SIMD2(bx, bz)); continue }
                    let x0 = Float(bx) * side - slack, x1 = Float(bx + 1) * side + slack
                    let z0 = Float(bz) * side - slack, z1 = Float(bz + 1) * side + slack
                    // Nearest and farthest plan distance from the camera to the block.
                    let nx = max(x0 - cam.x, 0, cam.x - x1), nz = max(z0 - cam.y, 0, cam.y - z1)
                    let fx = max(cam.x - x0, x1 - cam.x), fz = max(cam.y - z0, z1 - cam.y)
                    let near = (nx * nx + nz * nz).squareRoot(), far = (fx * fx + fz * fz).squareRoot()
                    if near > rOut || far < rIn { continue }
                    if let planes = view.planes, near >= view.alwaysKeepRadius {
                        let y0 = view.groundY.lowerBound, y1 = view.groundY.upperBound + 0.5 * tallest
                        let outside = planes.contains { p in
                            // The box corner farthest along the plane's normal.
                            let corner = SIMD3(p.x > 0 ? x1 : x0, p.y > 0 ? y1 : y0, p.z > 0 ? z1 : z0)
                            return simd_dot(SIMD3(p.x, p.y, p.z), corner) + p.w < -reach
                        }
                        if outside { continue }
                    }
                    blocks.append(SIMD2(bx, bz))
                }
            }
            ranges.append((offset, blocks.count - offset))
        }
    }
}

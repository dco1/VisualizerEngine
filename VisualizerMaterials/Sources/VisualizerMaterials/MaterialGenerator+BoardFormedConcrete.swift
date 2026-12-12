import Foundation

extension MaterialGenerator {

    /// **Board-formed concrete** — exterior architectural concrete cast against rough-sawn timber
    /// form boards: a stack of horizontal boards running along U, `boards` of them per tile in V.
    ///
    /// The tells, in the order the eye finds them:
    ///  · **per-board tone** — each board drank a different amount of water from the mix, so each
    ///    course of the pour cures a slightly different grey (the strongest cue at a distance);
    ///  · **the joint** — where two boards met the paste squeezed into the gap and set as a thin
    ///    raised FIN with a darker line beside it;
    ///  · **the timber's imprint** — the sawn grain transferred into the surface as fine meandering
    ///    lines along the board, with the odd knot;
    ///  · bug holes (small air pockets) and a broad weathering bloom, all matte (no clearcoat).
    ///
    /// The grain is a ring pattern across each board, warped along U by tiled noise (the LVP
    /// construction, `lvp`), so the lines run the board's length and meander instead of ruling
    /// straight; every term is tile-safe in U and V. The bake declares its board lattice
    /// (`patternCells`), which makes it COHERENT for anti-tiling — the hex de-repeat would
    /// double-print the joints (DH-1496).
    ///
    /// The joints sit HALF A BOARD off the tile edge (at V = (k + ½) / boards): a joint on the
    /// wrap line would be a line the seam audit cannot tell from a tiling seam. A placeable that
    /// wants its geometric courses to meet these joints lays them on the same pitch, `1 / boards`
    /// of the tile, with a joint at V = ½ / boards.
    public static func boardFormedConcrete(size: Int = MaterialGenerator.bakeSize, boards: Int = 7,
                                           seed: UInt64 = 811) -> MaterialChannels {
        var ch = MaterialChannels(size: size, category: .ground)
        let n = max(1, boards)
        ch.patternCells = Vec2(1, Double(n))
        let base = Vec3(0.47, 0.46, 0.44)               // a light, faintly warm cement grey
        for y in 0..<size {
            for x in 0..<size {
                let u = Double(x) / Double(size), v = Double(y) / Double(size)
                let bf = v * Double(n) + 0.5                   // joints half a board off the tile edge
                let board = Int(floor(bf)) % n
                let vb = bf - floor(bf)                 // 0…1 across this board
                let bh = Noise.hash2(0, board, seed)

                // Per-board cure tone — the board-form signature.
                let boardTone = 0.92 + 0.16 * Noise.unit(bh)

                // Timber imprint: STREAKS along the board (anisotropic noise, ~30 cm long × ~1 cm
                // tall, so the lines break and restart like sawn fibre) over a few meandering ring
                // lines (the LVP construction) whose spacing varies along the board.
                let streak = Noise.fbmTiledAniso(u, v, cellsX: 3, cellsY: 14 * n, octaves: 2, seed: seed ^ 0x6C)
                let warp = Noise.fbmTiled(u, v, baseCells: 3, octaves: 3, seed: seed ^ 0x51 ^ bh) - 0.5
                let density = 5.0 + 4.0 * Noise.unit(bh ^ 0x33)
                let ring = vb * density + warp * 4.0 + Noise.unit(bh ^ 0x77) * 4
                let coarse = pow(0.5 - 0.5 * cos(2 * .pi * ring), 3)          // thin lines, wide gaps
                let grain = clamp01(0.55 * streak + 0.45 * coarse * (0.4 + streak))

                // A knot on about a third of the boards: a small dark ellipse.
                var knot = 0.0
                if Noise.unit(bh ^ 0x91) < 0.35 {
                    let ku = Noise.unit(bh ^ 0xA3), kv = 0.3 + 0.4 * Noise.unit(bh ^ 0xB5)
                    var du = abs(u - ku); du = min(du, 1 - du)
                    let d = hypot(du / 0.014, (vb - kv) / 0.11)
                    knot = 1 - smoothstep(0.75, 1.0, d)
                }

                // The joint: a fin of paste at the seam (raised) with a dark line beside it.
                let seamDist = min(vb, 1 - vb) / Double(n)          // metres of tile from the joint
                let fin = 1 - smoothstep(0.0008, 0.0030, seamDist)
                let shadow = (1 - smoothstep(0.0030, 0.0080, seamDist)) * (1 - fin)

                // Bug holes and the broad weathering bloom.
                let bug = Noise.voronoiTiled(u, v, cells: 23, jitter: 0.9, seed: seed ^ 0x3D)
                let hole = (1 - smoothstep(0.0, 0.022, bug.f1)) * (Noise.unit(Noise.mix(bug.cellId ^ seed ^ 0x4E)) < 0.45 ? 1 : 0)
                let bloom = Noise.fbmTiled(u, v, baseCells: 2, octaves: 4, seed: seed ^ 0x2A)
                let paste = Noise.fbmTiled(u, v, baseCells: 24, octaves: 2, seed: seed ^ 0x7F)

                let tone = boardTone * (0.90 + 0.18 * bloom) * (1 - 0.07 * grain) * (1 - 0.14 * knot)
                    * (1 - 0.16 * shadow) * (1 + 0.05 * fin) * (1 - 0.40 * hole) * (0.97 + 0.06 * paste)
                ch.albedo[ch.idx(x, y)] = clampBand(base * tone)
                ch.roughness[ch.idx(x, y)] = clamp01(0.74 + 0.10 * grain + 0.06 * (1 - bloom)
                    + 0.08 * shadow + 0.12 * hole + 0.05 * (paste - 0.5))
                ch.height[ch.idx(x, y)] = clamp01(0.50 + 0.20 * (grain - 0.5) - 0.10 * knot + 0.22 * fin
                    - 0.12 * shadow - 0.45 * hole + 0.06 * (paste - 0.5))
            }
        }
        ch.clearcoat = 0.0
        ch.deriveNormals(strength: 2.6)
        addMicroDetail(&ch, seed: seed ^ 0xC1, baseCells: 120, octaves: 2, strength: 0.6)   // sand tooth
        return ch
    }
}

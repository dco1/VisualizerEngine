import Foundation

/// **Where the chips go — the pour, packed the way a real one is.**
///
/// Poured terrazzo is mostly STONE: the mix is placed, extra chips are seeded over the wet
/// surface and rolled in, and the grind then cuts the whole field flat. What you see is a
/// cross-section through a densely packed, size-GRADED aggregate (coarse chips with finer grades
/// filling the gaps between them), set in a thin film of cement — not chips scattered on cement.
/// The commonly quoted target is about 70 % of the surface in aggregate.
///
/// The previous scatter could not get there by construction: chips were seated only where their
/// circumcircles were disjoint, which caps a random fill near a third of the area, and the fines
/// had no way to find the gaps. This layout packs on a RASTER instead:
///
///  * every grade is placed coarsest-first, exactly as the grading works in a real mix;
///  * a candidate is seated only where its own outline, grown by half the matrix film, misses
///    every pixel already claimed — so chips nest into each other's concavities and the fines
///    fill what the coarse grades leave, with a guaranteed cement film between any two chips;
///  * candidates are drawn from pixels a distance field says have room, so the fill keeps going
///    long after random throws would have stopped landing.
///
/// The visible size of a chip is not its sieve size: the grind cuts each chip at a random height,
/// so the section is `sieve × √(1 − h²)` — about 0.8× on average, with a tail of slivers where the
/// cut caught a tip. Sizes here are VISIBLE sections in millimetres.
extension MaterialGenerator {

    /// One seated chip. Geometry is in tile fractions (`0…1`, toroidal); `widthMM` / `areaMM2`
    /// are the measured physical size of the drawn outline.
    public struct TerrazzoChip: Sendable {
        public var x: Double, y: Double
        /// Circumradius of the unsquashed outline, tile fraction.
        public var r: Double
        /// Cross-axis squash (chips are rolled flat, so most show a broad face).
        public var aspect: Double
        public var cosA: Double, sinA: Double
        /// Outward half-planes `(nx, ny, d)` in unit-circumradius chip space; inside is `d − n·p ≥ 0`.
        public var edges: [(nx: Double, ny: Double, d: Double)]
        /// Index into `TerrazzoParams.chipColors`, or −1 for the palette's darkest (fines pepper).
        public var colorIndex: Int
        /// Which grade (0 = coarsest) seated it.
        public var grade: Int
        /// Per-chip variation seed (interior mottle, veining, value).
        public var seed: UInt64
        /// Widest extent of the drawn outline and its area, in real millimetres.
        public var widthMM: Double
        public var areaMM2: Double
    }

    /// The packed field: the chips plus what the pack achieved.
    public struct TerrazzoLayout: Sendable {
        public var chips: [TerrazzoChip]
        /// Fraction of the surface that is aggregate (measured on the packing raster).
        public var coverage: Double
        /// Coverage each grade reached, coarsest first.
        public var gradeCoverage: [Double]
        public var runMeters: Double
    }

    /// The matrix film between two chips, millimetres. A rolled, seeded pour leaves the chips
    /// almost touching; what separates them is a cement film well under a millimetre thick.
    static let terrazzoMatrixFilmMM = 0.35

    /// Pack the aggregate for `params` over a tile `runMeters` on a side, for a bake `size`
    /// texels across. Deterministic per seed; seamless (every test and stamp wraps).
    public static func terrazzoLayout(params: TerrazzoParams, runMeters: Double,
                                      size: Int) -> TerrazzoLayout {
        let runMM = Swift.max(runMeters, 1e-3) * 1000
        // The packing raster runs at twice the bake so a sub-millimetre cement film is still a
        // pixel; capped so a 2 m tile at a big bake does not allocate a gigapixel.
        let n = Swift.max(64, Swift.min(2048, size * 2))
        let mmPerPx = runMM / Double(n)
        var blocked = [Bool](repeating: false, count: n * n)
        var chipPx = 0

        var s = params.seed &+ 0x7E77_A220_51D3_9C01
        func rnd() -> Double { s = Noise.mix(s); return Noise.unit(s) }

        let palette = params.chipColors
        let cornerRound = Swift.max(params.chipRounding, 1e-4)
        let film = terrazzoMatrixFilmMM / mmPerPx                 // film, packing pixels
        // A chip under ~1.5 bake texels cannot be drawn — it aliases into noise — so the finest
        // grade is floored there, which also keeps the count finite on a coarse bake.
        let drawableMM = 1.5 * runMM / Double(Swift.max(size, 1))
        let grades = params.grading.grades
        let target = clamp01(params.coverage)

        var chips: [TerrazzoChip] = []
        var gradeCoverage: [Double] = []

        // Distance (packing px) from each pixel to the nearest blocked pixel, toroidal, 3-4
        // chamfer. ONE sweep each way: it only steers candidates (the exact pixel test decides),
        // so the rare under-read where a distance would have carried across the wrap costs a
        // wasted candidate, not a wrong chip — and a second sweep doubled the bake.
        var dist = [Float](repeating: 0, count: n * n)
        func refreshDistance() {
            let big: Float = 1e9
            for i in 0..<(n * n) { dist[i] = blocked[i] ? 0 : big }
            do {
                for y in 0..<n {
                    let ym = (y - 1 + n) % n
                    for x in 0..<n {
                        let i = y * n + x
                        let xm = (x - 1 + n) % n, xp = (x + 1) % n
                        var d = dist[i]
                        d = Swift.min(d, dist[y * n + xm] + 3)
                        d = Swift.min(d, dist[ym * n + x] + 3)
                        d = Swift.min(d, dist[ym * n + xm] + 4)
                        d = Swift.min(d, dist[ym * n + xp] + 4)
                        dist[i] = d
                    }
                }
                for y in stride(from: n - 1, through: 0, by: -1) {
                    let yp = (y + 1) % n
                    for x in stride(from: n - 1, through: 0, by: -1) {
                        let i = y * n + x
                        let xm = (x - 1 + n) % n, xp = (x + 1) % n
                        var d = dist[i]
                        d = Swift.min(d, dist[y * n + xp] + 3)
                        d = Swift.min(d, dist[yp * n + x] + 3)
                        d = Swift.min(d, dist[yp * n + xp] + 4)
                        d = Swift.min(d, dist[yp * n + xm] + 4)
                        dist[i] = d
                    }
                }
            }
            for i in 0..<(n * n) { dist[i] /= 3 }
        }

        /// A crushed-chip outline: the convex hull of 5…9 jittered corners as half-planes, pushed
        /// out by the fillet so rounding the corners does not also shrink the chip.
        func outline() -> [(nx: Double, ny: Double, d: Double)] {
            // Crushed stone breaks along flats: 4–8 faces, corners pulled in unevenly so some
            // chips come out as shards and wedges rather than near-regular polygons.
            let sides = 4 + Int(rnd() * 5.0)
            let slice = 2 * Double.pi / Double(sides)
            var hull = (0..<sides).map { k -> (x: Double, y: Double) in
                let a = (Double(k) + 0.4 * (rnd() * 2 - 1)) * slice
                let r = 0.62 + 0.38 * rnd()
                return (r * cos(a), r * sin(a))
            }
            var dropped = true
            while hull.count > 3 && dropped {
                dropped = false
                var i = 0
                while i < hull.count && hull.count > 3 {
                    let p = hull[(i + hull.count - 1) % hull.count]
                    let q = hull[i], r = hull[(i + 1) % hull.count]
                    if (q.x - p.x) * (r.y - q.y) - (q.y - p.y) * (r.x - q.x) <= 1e-12 {
                        hull.remove(at: i); dropped = true
                    } else { i += 1 }
                }
            }
            return (0..<hull.count).map { i in
                let p = hull[i], q = hull[(i + 1) % hull.count]
                let ex = q.x - p.x, ey = q.y - p.y
                let len = Swift.max((ex * ex + ey * ey).squareRoot(), 1e-9)
                let nx = ey / len, ny = -ex / len
                return (nx, ny, nx * p.x + ny * p.y + cornerRound * 0.5)
            }
        }

        /// Signed inside-distance of chip-local unit point `(lx, ly)` — the smooth minimum over
        /// the half-planes, i.e. the convex outline with every corner filleted.
        func inside(_ e: [(nx: Double, ny: Double, d: Double)], _ lx: Double, _ ly: Double) -> Double {
            var sd = Double.greatestFiniteMagnitude
            for h in e {
                let di = h.d - (h.nx * lx + h.ny * ly)
                let k = Swift.max(cornerRound - abs(sd - di), 0) / cornerRound
                sd = Swift.min(sd, di) - k * k * cornerRound * 0.25
            }
            return sd
        }

        /// Visit every packing pixel whose centre lies inside the chip grown by `grow` pixels.
        /// Returns false (and stops) as soon as `body` does.
        @discardableResult
        func forEachPixel(cx: Double, cy: Double, rPx: Double, aspect: Double, ca: Double, sa: Double,
                          edges: [(nx: Double, ny: Double, d: Double)], grow: Double,
                          _ body: (Int) -> Bool) -> Bool {
            let reach = Int((rPx + grow).rounded(.up)) + 1
            let ix = Int(cx.rounded(.down)), iy = Int(cy.rounded(.down))
            for dy in -reach...reach {
                for dx in -reach...reach {
                    let px = Double(ix + dx) + 0.5 - cx, py = Double(iy + dy) + 0.5 - cy
                    let lx = (px * ca + py * sa) / rPx
                    let ly = (-px * sa + py * ca) / (aspect * rPx)
                    // Inside-distance is in unit-circumradius space; the squash makes the minor
                    // axis shorter, so judge the growth against the minor radius (conservative).
                    guard inside(edges, lx, ly) * aspect * rPx > -grow else { continue }
                    let gx = Noise.wrap(ix + dx, n), gy = Noise.wrap(iy + dy, n)
                    if !body(gy * n + gx) { return false }
                }
            }
            return true
        }

        for (gi, grade) in grades.enumerated() {
            let lo = Swift.max(grade.minMM * params.chipScale, drawableMM)
            let hi = Swift.max(grade.maxMM * params.chipScale, lo)
            let goalPx = Int(target * grade.share * Double(n * n))
            var placedPx = 0
            var misses = 0
            refreshDistance()
            // The distance field only steers candidates (the exact pixel test decides), so it is
            // rebuilt a handful of times per grade, not per chip: each rebuild is a full-raster
            // sweep and was most of the bake when it ran every 160 chips.
            let refreshEvery = Swift.max(goalPx / 4, 1)
            var pxSinceRefresh = 0
            // The smallest chip of this grade needs a free disc at least its minor inradius.
            let minNeed = Swift.max(0.5, lo * 0.5 * 0.55 * 0.6 / mmPerPx)
            // Blocked pixels already carry the neighbour's half of the film, so a candidate
            // needs room for its own inradius plus only its OWN half.
            let halfFilm = film * 0.5
            var free = (0..<(n * n)).filter { dist[$0] >= Float(minNeed + halfFilm) }

            while placedPx < goalPx && !free.isEmpty {
                // Sieve size in the band, then the grind's section through it.
                let sieve = lo + rnd() * (hi - lo)
                let h = rnd() * 0.92
                let visible = Swift.max(sieve * (1 - h * h).squareRoot(), drawableMM)
                var rPx = visible * 0.5 / mmPerPx / 0.8        // outline averages 0.8 of circumradius
                let aspect = 0.45 + 0.55 * rnd()
                let ang = rnd() * .pi
                let ca = cos(ang), sa = sin(ang)
                let edges = outline()

                var seated: (x: Double, y: Double)? = nil
                // A chip that will not fit is cracked smaller rather than thrown away, twice —
                // the same thing that happens to it under the roller.
                for _ in 0..<3 where seated == nil {
                    let need = Float(rPx * aspect * 0.6 + halfFilm)
                    for _ in 0..<24 where seated == nil {
                        let p = free[Int(rnd() * Double(free.count)) % free.count]
                        guard dist[p] >= need else { continue }
                        let cx = Double(p % n) + rnd(), cy = Double(p / n) + rnd()
                        let clear = forEachPixel(cx: cx, cy: cy, rPx: rPx, aspect: aspect, ca: ca, sa: sa,
                                                 edges: edges, grow: film * 0.5) { !blocked[$0] }
                        if clear { seated = (cx, cy) }
                    }
                    if seated == nil { rPx *= 0.78 }
                }
                guard let at = seated, rPx * aspect * mmPerPx * 2 >= drawableMM * 0.6 else {
                    misses += 1
                    if misses >= 40 {
                        // A run of misses on a FRESH field means the grade is full; on a stale
                        // one it means the field is out of date — rebuild it and keep going.
                        if pxSinceRefresh == 0 { break }
                        refreshDistance()
                        free = free.filter { dist[$0] >= Float(minNeed + halfFilm) }
                        pxSinceRefresh = 0; misses = 0
                    }
                    continue
                }
                misses = 0

                // Claim the chip grown by half the film (so the next chip's own half makes a
                // whole film); count only the true outline as aggregate.
                var claimed = 0
                forEachPixel(cx: at.x, cy: at.y, rPx: rPx, aspect: aspect, ca: ca, sa: sa,
                             edges: edges, grow: film * 0.5) { i in
                    blocked[i] = true
                    dist[i] = 0          // so the steering field never offers this pixel again
                    return true
                }
                var minX = Double.greatestFiniteMagnitude, maxX = -minX
                var minY = minX, maxY = -minX
                forEachPixel(cx: at.x, cy: at.y, rPx: rPx, aspect: aspect, ca: ca, sa: sa,
                             edges: edges, grow: 0) { i in claimed += 1; return true }
                // Extent along the chip's own axes (its widest dimension), sampled on the outline.
                for k in 0..<32 {
                    let a = Double(k) / 32 * 2 * .pi
                    var t = 0.0, step = 0.5
                    while step > 0.004 {
                        if inside(edges, (t + step) * cos(a), (t + step) * sin(a)) > 0 { t += step }
                        step *= 0.5
                    }
                    let px = t * cos(a) * rPx, py = t * sin(a) * rPx * aspect
                    minX = Swift.min(minX, px); maxX = Swift.max(maxX, px)
                    minY = Swift.min(minY, py); maxY = Swift.max(maxY, py)
                }
                placedPx += claimed
                chipPx += claimed

                // Prominence-weighted pick, steep: a poured mix is a MAIN stone with accents.
                // `u^2.5` gives entry 0 ≈ 43 % of an 8-colour palette, the 4th ≈ 8 %, the last ≈ 3 %.
                // (The old min-of-two pick gave entry 0 only 23 %, which was fine for a few
                // chips on cement and made a packed field a dark multicolour mosaic.)
                var colorIndex = Int(pow(rnd(), 2.5) * Double(palette.count)) % palette.count
                if rnd() < grade.darkBias { colorIndex = -1 }
                chips.append(TerrazzoChip(
                    x: at.x / Double(n), y: at.y / Double(n), r: rPx / Double(n), aspect: aspect,
                    cosA: ca, sinA: sa, edges: edges, colorIndex: colorIndex, grade: gi,
                    seed: Noise.mix(s ^ UInt64(chips.count)),
                    widthMM: Swift.max(maxX - minX, maxY - minY) * mmPerPx,
                    areaMM2: Double(claimed) * mmPerPx * mmPerPx))

                pxSinceRefresh += claimed
                if pxSinceRefresh >= refreshEvery {
                    pxSinceRefresh = 0
                    refreshDistance()
                    free = free.filter { dist[$0] >= Float(minNeed + halfFilm) }
                }
            }
            gradeCoverage.append(Double(placedPx) / Double(n * n))
        }
        return TerrazzoLayout(chips: chips, coverage: Double(chipPx) / Double(n * n),
                              gradeCoverage: gradeCoverage, runMeters: runMeters)
    }
}

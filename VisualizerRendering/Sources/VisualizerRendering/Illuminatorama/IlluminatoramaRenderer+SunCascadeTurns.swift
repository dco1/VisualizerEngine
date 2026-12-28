import simd

// ONE SUN MAP A FRAME (Daydream DH-2039)
// ======================================
//
// Kept sun maps (DH-1625, DH-2026, DH-2037) are each fitted the same fraction wider than their slice, and the slices move in
// proportion to their size, so under a moving camera the maps run out of room on the SAME frame: two or three redrawn at
// once, then none for twenty frames. Nothing about the picture asks for that. Each map's deadline is known (the room it has
// left over the room it used last frame, and its age), so the earliest is redrawn a frame or two ahead whenever waiting
// would put two on one frame. A map that runs out unforeseen is still redrawn on the spot: coverage never waits.
extension IlluminatoramaRenderer {

    /// The map to redraw next frame, or nil to wait. `deadlines[c]` is how many frames map `c` can still sit out (0 = it is
    /// redrawn next frame whatever this says; nil = no end in sight).
    nonisolated static func cascadeToRedrawEarly(_ deadlines: [Int?]) -> Int? {
        let due = deadlines.enumerated().compactMap { c, d in d.map { (c: c, frames: $0) } }
            .sorted { $0.frames != $1.frames ? $0.frames < $1.frames : $0.c > $1.c }
        // The k-th to fall due needs k free frames before it; one more in hand, because the camera may speed up.
        for k in due.indices.dropFirst() where due[k].frames <= k + 1 { return due[0].c }
        return nil
    }

    /// How many frames a held map can still sit out: its room, at the rate it was used last frame, and its age.
    func cascadeDeadline(_ c: Int, turns: Int) -> Int? {
        guard let held = shd.heldCascadeFits[c] else { return nil }
        let byAge = turns - 1 - (shd.cascadeTurnClock - held.drawn)
        guard let room = shd.cascadeRoom[c], held.lastRoom > room else { return max(0, byAge) }
        return max(0, min(byAge, Int(min(room / (held.lastRoom - room), 1e6))))
    }

    /// Has the camera stayed where map `c` was drawn from? Trees and plants choose their detail by distance, so once it moves their
    /// shadows in a kept map are no longer quite theirs. Kept by the slice while circling a street, the maps were redrawn a third
    /// less often and shadow outlines came out measurably further from maps drawn every frame; so a moving camera keeps to the ball.
    func turnsOnTheSpot(_ c: Int) -> Bool {
        guard let held = shd.heldCascadeFits[c] else { return true }
        return simd_distance(held.eye, camera.position) < Self.sunMapSpotMeters
    }

    /// Do the maps choose their frames (true), or does each have its own on a fixed clock? With turns this short the clock
    /// already keeps them apart, and what it guards against (wind) wants the shortest wait.
    func cascadesSpread(turns: Int) -> Bool { sunCascadeTurnSpreads && turns > 4 }
}

// A MAP HOLDS WHILE THE VIEW IS INSIDE IT (Daydream DH-2039)
// ==========================================================
//
// A sun map is fitted to the ball round its slice of the view, so that its size never changes as the camera turns. It used to
// be kept only while that ball was inside it: with the ball filling 32 parts of 33, a moving camera left it after about ten
// frames. But nothing is drawn from the ball, only from the slice in it, and seen from the sun the slice is mostly a good deal
// narrower than the ball. So while the camera turns on the spot a map holds as long as the SLICE is inside, with room for the
// widest filter around it, and a new one is placed so that the slice has the most way to go. The map's size, and so its texels,
// are what they were. A camera that moves keeps to the ball (`turnsOnTheSpot`).

/// The sun's own axes: across and up its map, and toward it.
struct SunLightAxes {
    let right: SIMD3<Float>, up: SIMD3<Float>, toLight: SIMD3<Float>
    init(toLight: SIMD3<Float>) {
        self.toLight = toLight
        let hint: SIMD3<Float> = abs(toLight.y) < 0.95 ? SIMD3(0, 1, 0) : SIMD3(0, 0, 1)
        right = simd_normalize(simd_cross(-toLight, hint))
        up = simd_cross(right, -toLight)
    }
    func map(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(simd_dot(p, right), simd_dot(p, up), simd_dot(p, toLight)) }
    func world(_ q: SIMD3<Float>) -> SIMD3<Float> { right * q.x + up * q.y + toLight * q.z }
}

/// A slice of the view as the sun sees it: its box in `SunLightAxes`.
struct SunSliceBox {
    var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
    mutating func add(_ p: SIMD3<Float>) { lo = simd_min(lo, p); hi = simd_max(hi, p) }

    /// How far a map of `radius` reaches for its readers, per axis: inside its edges by the widest filter. Along the light there
    /// is no filter, and staying inside the ball's own depth keeps the whole reach toward casters that every map is drawn with.
    private static func reach(_ radius: Float, _ guardTexels: Float, _ mapWidth: Int) -> SIMD3<Float> {
        let edge = radius * (1 - 2 * guardTexels / Float(max(1, mapWidth)))
        return SIMD3(edge, edge, radius * 0.999)
    }

    /// The least room between the slice and the edge of a map centred at `at` (negative: it is outside).
    func room(at: SIMD3<Float>, radius: Float, guardTexels: Float, mapWidth: Int) -> Float {
        let r = Self.reach(radius, guardTexels, mapWidth)
        return simd_reduce_min(simd_min(at + r - hi, lo - (at - r)))
    }

    /// Where to centre a map for a slice moving along `drift`, and how far it can then travel; nil when it has no room at all.
    func lead(_ drift: SIMD3<Float>, radius: Float, guardTexels: Float, mapWidth: Int) -> (center: SIMD3<Float>, travel: Float)? {
        let slack = Self.reach(radius, guardTexels, mapWidth) - (hi - lo) / 2, speed = simd_length(drift)
        guard simd_reduce_min(slack) > 0, speed > 0 else { return nil }
        let way = drift / speed
        var travel = Float.greatestFiniteMagnitude      // a tenth is kept back on every side: the view turns as it goes
        for a in 0..<3 where abs(way[a]) > 1e-3 { travel = min(travel, 2 * 0.9 * slack[a] / abs(way[a])) }
        return ((lo + hi) / 2 + way * (travel / 2), travel)
    }
}

extension IlluminatoramaRenderer {
    /// The widest filter round a pixel's place in a sun map (`kSunPenumbraMaxTexels`) and the bilinear taps at its rim.
    nonisolated static let sunMapGuardTexels: Float = 44
    /// Metres from where a map was drawn within which the camera still turns on the spot (`turnsOnTheSpot`).
    nonisolated static let sunMapSpotMeters: Float = 0.25
    /// Keep in step with `kCascadeBlendFraction` (IlluminatoramaLighting.metal).
    nonisolated static let cascadeBlendFraction: Float = 0.30
}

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

    /// Do the maps choose their frames (true), or does each have its own on a fixed clock? With turns this short the clock
    /// already keeps them apart, and what it guards against (wind) wants the shortest wait.
    func cascadesSpread(turns: Int) -> Bool { sunCascadeTurnSpreads && turns > 4 }
}

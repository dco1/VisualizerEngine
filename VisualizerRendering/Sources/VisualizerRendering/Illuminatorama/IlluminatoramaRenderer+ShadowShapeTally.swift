// ── The caster diff's multiset tally, without SipHash ───────────────────────────────────────────
//
// When the draw list's length changes, `recordShadowCasterChange` takes the multiset difference of the
// stretch between the shared front and back (`sharedShadowEnds`): each distinct shadow shape counted +1 for
// last frame's list and −1 for this frame's, and every shape whose count is not zero changed. On a board whose
// movers come and go every frame that stretch is thousands of draws, and the `Dictionary` it used hashed each
// one's kind string (SipHash) and copied each draw into its values. This is the same tally in an
// open-addressing table on `ShadowShapeKey.fastHash`, holding indices: the same keys and counts, and each
// changed shape's representative is the first draw that showed it (last frame's, if it was there), as before.
// Only the order the changed shapes come out in differs (insertion order here; the dictionary's was its own,
// seeded per process), and no decision reads that order: every one is recorded, or the record goes unbounded.

extension IlluminatoramaRenderer.ShadowShapeKey {
    /// An unseeded hash consistent with `==`: the kind's `fastHash` and every float's bits, ±0 folded together
    /// (they compare equal). A NaN never equals itself, so however it hashes it is its own entry, as in a set.
    nonisolated var fastHash: Int {
        @inline(__always) func bits(_ f: Float) -> UInt64 { f == 0 ? 0 : UInt64(f.bitPattern) }
        var h = UInt64(bitPattern: Int64(kind.fastHash))
        @inline(__always) func mix(_ v: UInt64) { h = (h ^ v) &* 0x9E37_79B9_7F4A_7C15; h ^= h >> 31 }
        for i in 0..<16 { mix(bits(m[i])) }
        mix(UInt64(swayMode)); mix(bits(lean)); mix(bits(jostle)); mix(bits(sinkDepth)); mix(bits(sinkKey))
        h &*= 0xBF58_476D_1CE4_E5B9; h ^= h >> 29
        return Int(truncatingIfNeeded: h)
    }
}

extension IlluminatoramaRenderer {
    /// One shadow shape whose count differs between `old[front..<old.count-back]` and `new[front..<new.count-back]`:
    /// its count (old minus new) and its representative draw (`fromOld` ? `old[index]` : `new[index]`).
    struct ShadowShapeChange: Equatable { let count: Int; let fromOld: Bool; let index: Int }

    /// The multiset difference of the two stretches, in first-seen order.
    nonisolated static func shadowShapeTally(_ old: [InstanceRef], _ new: [InstanceRef],
                                             front: Int, back: Int) -> [ShadowShapeChange] {
        let oldRange = front ..< old.count - back, newRange = front ..< new.count - back
        let total = oldRange.count + newRange.count
        guard total > 0 else { return [] }
        var cap = 16
        while cap < total * 2 { cap <<= 1 }
        let mask = cap - 1
        var slots = [Int32](repeating: -1, count: cap)
        var keys: [ShadowShapeKey] = [], hashes: [Int] = [], counts: [Int] = [], reps: [(Bool, Int)] = []
        keys.reserveCapacity(total); hashes.reserveCapacity(total); counts.reserveCapacity(total); reps.reserveCapacity(total)
        func tally(_ list: [InstanceRef], _ range: Range<Int>, _ fromOld: Bool) {
            list.withUnsafeBufferPointer { b in
                for i in range {
                    let key = ShadowShapeKey(b[i])
                    let hash = key.fastHash
                    var h = hash & mask
                    while true {
                        let s = Int(slots[h])
                        if s < 0 {
                            slots[h] = Int32(keys.count)
                            keys.append(key); hashes.append(hash); counts.append(fromOld ? 1 : -1); reps.append((fromOld, i))
                            break
                        }
                        if hashes[s] == hash && keys[s] == key { counts[s] += fromOld ? 1 : -1; break }
                        h = (h + 1) & mask
                    }
                }
            }
        }
        tally(old, oldRange, true)
        tally(new, newRange, false)
        var out: [ShadowShapeChange] = []
        for k in 0..<keys.count where counts[k] != 0 {
            out.append(ShadowShapeChange(count: counts[k], fromOld: reps[k].0, index: reps[k].1))
        }
        return out
    }

    /// The tally as a `Dictionary` (the code it replaced): the test oracle.
    static func shadowShapeTallyReference(_ old: [InstanceRef], _ new: [InstanceRef],
                                          front: Int, back: Int) -> [ShadowShapeKey: Int] {
        var t: [ShadowShapeKey: Int] = [:]
        for r in old[front..<(old.count - back)] { t[ShadowShapeKey(r), default: 0] += 1 }
        for r in new[front..<(new.count - back)] { t[ShadowShapeKey(r), default: 0] -= 1 }
        return t.filter { $0.value != 0 }
    }
}

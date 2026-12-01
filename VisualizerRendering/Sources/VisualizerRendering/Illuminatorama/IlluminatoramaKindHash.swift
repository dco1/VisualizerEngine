// ── Mesh kinds, hashed and looked up without SipHash ──────────────────────────────────────────────
//
// A `.custom` kind is a string, often 40-odd bytes ("board/piece/house-affordable-wear2-joins5"), and the
// renderer's per-frame bookkeeping (grouping, slot keys, the caster diff) keyed dictionaries by it: SipHash over
// the bytes per probe, `Hasher` again over the result, on tens of thousands of draws a frame whenever the list's
// make-up changes (Munimyni: cars and walkers coming and going, every frame). `fastHash` is an unseeded
// word-at-a-time hash of the same bytes, and `KindIndexTable` an open-addressing table over a caller's own arrays.
// Nothing here is reachable by untrusted input, so an unseeded hash is fine. Equal kinds always hash equal: the
// bytes are the string's UTF-8, read in place when contiguous and copied out when not (a bridged string).

extension IlluminatoramaRenderer.MeshKind {
    /// An unseeded hash of the kind: stable within and across runs, equal for equal kinds.
    nonisolated var fastHash: Int {
        switch self {
        case .box: return 0x2545_F491_4F6C_DD1D
        case .sphere: return 0x1B87_3593_9E37_79B9
        case .ground: return 0x7F4A_7C15_C2B2_AE3D
        case .custom(let name):
            if let h = name.utf8.withContiguousStorageIfAvailable({ Self.bytesHash($0) }) { return h }
            return Array(name.utf8).withUnsafeBufferPointer { Self.bytesHash($0) }
        }
    }

    nonisolated private static func bytesHash(_ b: UnsafeBufferPointer<UInt8>) -> Int {
        let n = b.count
        var h: UInt64 = 0xCBF2_9CE4_8422_2325 ^ UInt64(n)
        guard let p = b.baseAddress.map(UnsafeRawPointer.init) else { return Int(truncatingIfNeeded: h) }
        var i = 0
        while i + 8 <= n {
            h = (h ^ p.loadUnaligned(fromByteOffset: i, as: UInt64.self)) &* 0x0000_0100_0000_01B3
            h ^= h >> 29
            i += 8
        }
        var tail: UInt64 = 0
        var shift: UInt64 = 0
        while i < n { tail |= UInt64(b[i]) << shift; shift += 8; i += 1 }
        h = (h ^ tail) &* 0x0000_0100_0000_01B3
        h ^= h >> 32; h &*= 0xD6E8_FEB8_6659_FD93; h ^= h >> 32
        return Int(truncatingIfNeeded: h)
    }
}

/// Kind → index into a caller's parallel `kinds` / `hashes` arrays (entries are only ever added). Linear probing
/// on the kind's `fastHash`; a hit compares the hash, then the kind.
struct KindIndexTable {
    private var slots: [Int32]
    private var mask: Int
    private(set) var count = 0

    nonisolated init(expected: Int = 8) {
        var cap = 16
        while cap < expected * 2 { cap <<= 1 }
        slots = Array(repeating: -1, count: cap)
        mask = cap - 1
    }

    /// The index of `kind` (whose `fastHash` is `hash`) among `kinds`, or nil.
    @inline(__always)
    nonisolated func find(_ kind: IlluminatoramaRenderer.MeshKind, hash: Int,
                          kinds: [IlluminatoramaRenderer.MeshKind], hashes: [Int]) -> Int? {
        var h = hash & mask
        while true {
            let s = slots[h]
            if s < 0 { return nil }
            if hashes[Int(s)] == hash && kinds[Int(s)] == kind { return Int(s) }
            h = (h + 1) & mask
        }
    }

    /// Record that `kinds[index]` (hash `hash`) is at `index`. The caller has checked it is absent.
    nonisolated mutating func insert(hash: Int, index: Int, hashes: [Int]) {
        if (count + 1) * 2 > slots.count { grow(hashes) }
        var h = hash & mask
        while slots[h] >= 0 { h = (h + 1) & mask }
        slots[h] = Int32(index)
        count += 1
    }

    nonisolated private mutating func grow(_ hashes: [Int]) {
        let old = slots
        slots = Array(repeating: -1, count: old.count * 2)
        mask = slots.count - 1
        for s in old where s >= 0 {
            var h = hashes[Int(s)] & mask
            while slots[h] >= 0 { h = (h + 1) & mask }
            slots[h] = s
        }
    }
}

/// A short list of kinds to test groups against, by hash first (`KindProbe.contains`): the sets the passes consult
/// (hidden kinds, no-sun kinds, GPU-repacked kinds) hold a handful, and every group was hashed into them a frame.
/// Past `linearLimit` kinds it keeps the set and probes it as before.
struct KindProbe {
    static let linearLimit = 16
    let kinds: [IlluminatoramaRenderer.MeshKind]
    let hashes: [Int]
    let set: Set<IlluminatoramaRenderer.MeshKind>?

    nonisolated init<S: Sequence>(_ s: S) where S.Element == IlluminatoramaRenderer.MeshKind {
        let all = Array(s)
        if all.count > Self.linearLimit {
            kinds = []; hashes = []; set = Set(all)
        } else {
            kinds = all; hashes = all.map(\.fastHash); set = nil
        }
    }

    nonisolated var isEmpty: Bool { kinds.isEmpty && (set?.isEmpty ?? true) }

    /// Is `kind` (whose `fastHash` is `hash`) in the list?
    @inline(__always)
    nonisolated func contains(_ kind: IlluminatoramaRenderer.MeshKind, hash: Int) -> Bool {
        if let set { return set.contains(kind) }
        for i in 0..<kinds.count where hashes[i] == hash && kinds[i] == kind { return true }
        return false
    }
}

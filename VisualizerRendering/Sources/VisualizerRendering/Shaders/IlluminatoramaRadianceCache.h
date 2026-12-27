#pragma once
// Daydream DH-1344 — the path lane's world-space RADIANCE CACHE: the table and its READ side.
//
// A hashed grid of cells, kept apart by the surface's dominant normal axis, each holding the mean
// light LEAVING its patch of surface. The path kernel builds and reads it (IlluminatoramaRTInstanced.metal,
// where the design notes and the write side live); the glass pass reads it at the surfaces it sees
// through and in a pane (IlluminatoramaGlassRT.metal, DH-1837) — one account of a room's bounce light,
// whichever pass is looking at the room.
//
// Include after <metal_stdlib> (and `using namespace metal`).

constant uint kRCCap = 1u << 21;      // slots (power of two)
constant uint kRCProbe = 8u;          // linear-probe length
constant uint kRCMinCount = 8u;       // samples a cell needs before it is read

static inline uint rcHash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
static inline uint2 rcKey(float3 P, float3 N, float cell) {
    int3 c = int3(floor(P / cell));
    float3 a = abs(N);
    uint ax = (a.x >= a.y && a.x >= a.z) ? 0u : (a.y >= a.z ? 1u : 2u);
    uint bin = ax * 2u + ((ax == 0u ? N.x : (ax == 1u ? N.y : N.z)) < 0.0 ? 1u : 0u);
    uint h = rcHash(uint(c.x) * 73856093u ^ rcHash(uint(c.y) * 19349663u ^ rcHash(uint(c.z) * 83492791u ^ bin)));
    uint check = rcHash(h ^ 0x9E3779B9u ^ (bin << 24)) | 1u;            // never 0 (0 = empty slot)
    return uint2(h, check);
}
/// The slot holding `key`, inserting it when asked; 0xFFFFFFFF when absent / the probe is full.
static inline uint rcFind(device atomic_uint* keys, uint2 key, bool insert) {
    for (uint i = 0u; i < kRCProbe; ++i) {
        uint slot = (key.x + i) & (kRCCap - 1u);
        uint cur = atomic_load_explicit(&keys[slot], memory_order_relaxed);
        if (cur == key.y) return slot;
        if (cur == 0u) {
            if (!insert) return 0xFFFFFFFFu;
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(&keys[slot], &expected, key.y,
                                                      memory_order_relaxed, memory_order_relaxed)) return slot;
            if (expected == key.y) return slot;
        }
    }
    return 0xFFFFFFFFu;
}

/// The mean light leaving the cached patch at `P`, if its cell holds enough samples. `jitter` (two
/// uniforms) moves the lookup within the surface plane, so a still's frames average neighbouring cells
/// into a filtered read; a jittered miss falls back to the patch itself. `minCount`: a read the camera sees all but
/// directly asks for more, or one lucky path in a cell of eight shows as a dot (Daydream DH-2004).
static inline bool rcLeaving(device atomic_uint* keys, device atomic_float* data,
                             float3 P, float3 N, float cell, float2 jitter, thread float3& Lo,
                             uint minCount = kRCMinCount)
{
    float3 t = normalize(cross(N, abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    float3 b = cross(N, t);
    float3 Pj = P + (t * (jitter.x - 0.5) + b * (jitter.y - 0.5)) * cell;
    for (uint attempt = 0u; attempt < 2u; ++attempt) {
        uint s = rcFind(keys, rcKey(attempt == 0u ? Pj : P, N, cell), false);
        if (s == 0xFFFFFFFFu) continue;
        float cnt = atomic_load_explicit(&data[s * 4u + 3u], memory_order_relaxed);
        if (cnt < float(minCount)) continue;
        Lo = float3(atomic_load_explicit(&data[s * 4u + 0u], memory_order_relaxed),
                    atomic_load_explicit(&data[s * 4u + 1u], memory_order_relaxed),
                    atomic_load_explicit(&data[s * 4u + 2u], memory_order_relaxed)) / cnt;
        return true;
    }
    return false;
}

/// Daydream DH-2056 — `rcLeaving`, but a cell may not be more than `kRCDespeckle` times as bright as the brightest of the
/// four cells around it. One path that found the sun by luck spoils one cell, and a wall mirrored 15 m away in a picture's
/// glass shows that cell as a white speck two or three pixels wide. The edge of a real sun patch always has a bright
/// neighbour, so it is untouched.
constant float kRCDespeckle = 1.5;
static inline bool rcLeavingDespeckled(device atomic_uint* keys, device atomic_float* data,
                                       float3 P, float3 N, float cell, float2 jitter, thread float3& Lo)
{
    if (!rcLeaving(keys, data, P, N, cell, jitter, Lo)) return false;
    const float3 t = normalize(cross(N, abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    const float3 b = cross(N, t);
    const float3 w = float3(0.2126, 0.7152, 0.0722);
    float top = 0.0; uint found = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        float3 n;
        const float3 off = (k < 2u ? t : b) * ((k & 1u) == 0u ? cell : -cell);
        if (rcLeaving(keys, data, P + off, N, cell, jitter, n)) { top = max(top, dot(n, w)); ++found; }
    }
    const float l = dot(Lo, w);
    if (found >= 2u && l > kRCDespeckle * top) Lo *= kRCDespeckle * top / l;
    return true;
}

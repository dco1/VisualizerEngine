// Daydream DH-1567 — LIVE GI: a world-space probe grid of INTERREFLECTED light, updated a little every
// frame, read by the deferred lighting kernel on interior fragments.
//
// What a probe holds: the light that reaches its point after at least ONE bounce off the room — never
// the sky or a lamp seen directly (the deferred pass already lights a pixel with its sun, its lamps and
// its window apertures; adding them again here would count them twice). As a function of direction it
// is kept as what SIX FACINGS receive: E/π on a surface facing +x, −x, +y, −y, +z, −z, each the whole
// cosine-weighted hemisphere, so a wall, a floor or a ceiling reads its answer exactly. A normal between axes
// takes the three it leans toward, weighted by its squared components (they sum to one: even light stays even).
//
// It was the sphere's mean and one direction (first order) until Daydream DH-1996. That form cannot say "bright
// behind, dark in front": beside a sun patch it dipped under zero, a floor of 15 % of the mean stood in, and the
// mean there is the patch itself — a wall glowed round its own sun patch with light lying in its own plane, and
// soft bands stood where the floor took over. More rays never touched it.
//
// Leaks: a grid knows nothing of walls. Two tests keep a probe's light on its own side of one —
//   • the probe's ROOM MASK (the light-layer bits of the surfaces it sees most) must meet the
//     fragment's own light-layer bits, and
//   • the probe must stand IN FRONT of the fragment's surface plane (fading out over half a cell behind
//     it, so the test draws no line down a curved surface — `kLiveGIBehindFade`).
// A probe buried in a wall or a sofa (its rays strike back faces) has mask 0 and lights nothing.
#ifndef ILLUMINATORAMA_LIVE_GI_H
#define ILLUMINATORAMA_LIVE_GI_H

#include <metal_stdlib>
using namespace metal;

/// One probe. Mirror of Swift `IlluminatoramaLiveGIProbe` (64 bytes).
struct LiveGIProbe {
    half4 face[6];      // rgb = E/π received by a surface facing +x, −x, +y, −y, +z, −z
    uint  room;         // the room mask (light-layer bits); 0 ⇒ buried, outdoors, or none: lights nothing
    uint  heat;         // the update: sun heat per direction cell; the one-frame solve: the census's own room mask
    float updates;      // updates folded in (0 ⇒ never traced)
    float sunUpdates;   // updates of the sun's share folded in; the one-frame solve: < 0 ⇒ this point stands in the OPEN AIR (`room` 0)
};

/// What `p` says a surface facing `D` receives.
static inline float3 liveGIProbeToward(const device LiveGIProbe& p, float3 D) {
    float3 d2 = D * D;
    return float3(p.face[D.x >= 0.0 ? 0 : 1].xyz) * d2.x + float3(p.face[D.y >= 0.0 ? 2 : 3].xyz) * d2.y
         + float3(p.face[D.z >= 0.0 ? 4 : 5].xyz) * d2.z;
}

/// The grid. Mirror of Swift `IlluminatoramaLiveGIGrid` (48 bytes).
struct LiveGIGrid {
    float4 originSpacing;   // xyz = world position of probe (0,0,0); w = metres between probes
    uint4  dimsEnabled;     // xyz = probes per axis; w = 1 when the grid is live (0 ⇒ never read)
    float4 params;          // x = strength (0…1); y = updates a probe needs before it is read; z ≥ 1 ⇒ the grid holds the openings' light too (the one-frame solve, DH-1842), 2 ⇒ and lights the open air round the house (DH-2000), 3 ⇒ and answers for what stands in a reflection out there (DH-2009); w = 1 ⇒ a clear coat reflects the grid too (DH-1994)
};

/// How far behind a surface's plane (in grid cells) a probe corner fades out of its lookup. The room mask,
/// not this test, keeps rooms apart; half a cell (25 cm at the shipped spacing) is wide enough that a lamp
/// shade a hand from a wall turns from its lit side to its wall side as a falloff, not an edge.
constant float kLiveGIBehindFade = 0.5;

/// A refused corner this close in front of a surface's plane (in grid cells; 2.5 cm at the shipped spacing)
/// is still the surface's own solid — a probe level with a counter top sits in its slab — so it counts as
/// behind it: not light the surface lacks. The lookup point also stands this far in front of the surface,
/// so the row in front always carries weight (DH-1969; measured: a row level with a top left it at 3 %).
constant float kLiveGILevelBand = 0.05;

/// The light arriving at `P`, on a surface facing `N`, from around the direction `D` — rgb as E/π (what
/// `albedo ×` wants when `D` is `N`; the room a reflection sees, blurred, when `D` is the reflection
/// vector), a = how much of the lookup the grid could answer (0 ⇒ no usable probe: the caller adds
/// nothing). `N` chooses the probes (those in front of the surface); `D` is where they are asked to look.
static inline float4 liveGISampleToward(const device LiveGIProbe* probes, LiveGIGrid g,
                                        float3 P, float3 N, float3 D, uint layerBits)
{
    float spacing = g.originSpacing.w;
    // The lookup stands a level band in front of the surface: on a surface exactly level with a row (a 62 cm
    // table on a ground floor: rows at 0.12 + 0.5 k) that row is its own solid, and the row in front of it
    // would otherwise carry exactly no trilinear weight — nothing left to answer (DH-1969).
    float3 q = (P - g.originSpacing.xyz) / spacing + N * kLiveGILevelBand;
    float3 f = floor(q);
    float3 t = q - f;
    int3 base = int3(f);
    int3 dims = int3(g.dimsEnabled.xyz);
    float3 sum = float3(0.0);
    float wSum = 0.0, support = 0.0;
    // Weight of the corners BEHIND the surface's plane that cannot answer (buried in the solid the surface
    // is the face of, another room's, outdoors, not traced). They are not missing light: what reaches the
    // surface comes from in front of it. Counted as missing, they faded the grid out on every counter top
    // whose carcass swallowed the probe row a few centimetres under it — that row carries ~90 % of the
    // trilinear weight there, so the bounce fell to 39 % and the outdoor cube took over 61 % of the
    // reflection: a washed-out bluish rectangle over the island (Daydream DH-1969, 4000 Sunset's kitchen,
    // top 3.8 cm over a row). A corner IN FRONT that cannot answer still fades the lookup out, as before.
    float unanswerable = 0.0;
    for (uint i = 0u; i < 8u; ++i) {
        int3 o = int3(int(i & 1u), int((i >> 1u) & 1u), int((i >> 2u) & 1u));
        int3 c = base + o;
        if (any(c < int3(0)) || any(c >= dims)) continue;
        float3 tw = mix(1.0 - t, t, float3(o));
        float w = tw.x * tw.y * tw.z;
        if (w <= 1e-5) continue;
        float ahead = dot(float3(c) - q, N);                              // in grid cells
        const device LiveGIProbe& p = probes[uint(c.x) + uint(dims.x) * (uint(c.y) + uint(dims.y) * uint(c.z))];
        if (p.updates < g.params.y                                         // not traced enough yet
            || (p.room & layerBits) == 0u) {             // another room's, or buried
            if (ahead < kLiveGILevelBand) unanswerable += w;
            continue;
        }
        // In front of this surface's plane, and counted more the more squarely it stands there: a probe
        // level with the surface sees half of what the surface cannot. Behind the plane it fades out over
        // `kLiveGIBehindFade` cells — weight AND support — rather than being cut at the plane: `ahead`
        // turns with N, so on a round surface a hard cut is a line down it, and where that corner was the
        // last one standing (a lamp shade facing the wall it stands by, whose wall-side corners are buried)
        // the bounce fell from full to nothing across one pixel — the shade read as two flat panels.
        // A probe outside the house is unroomed by the census and refused above, so the fade lets no
        // outdoor light in; a corner of another room is refused by the mask, as before.
        float accept = saturate(1.0 + ahead / kLiveGIBehindFade);
        if (accept <= 0.0) { unanswerable += w; continue; }
        float facing = ahead >= 0.0 ? 0.25 + 0.75 * saturate(ahead * 2.0) : 0.25 * accept;
        sum += liveGIProbeToward(p, D) * (w * facing);
        wSum += w * facing;
        support += w * accept;
    }
    if (wSum <= 1e-5) return float4(0.0);
    // A lookup most of whose corners were refused still answers in full (renormalised) once a fifth of
    // the weight that COULD answer is there; under that it fades out rather than extrapolate one far corner.
    return float4(sum / wSum, saturate(support / max(1.0 - unanswerable, 1e-3) * 5.0));
}

/// Daydream DH-1977 — `liveGISampleToward` for TWO directions in one walk of the eight probes: the lighting
/// kernel wants the grid toward the normal (diffuse) and toward the reflection vector (specular) at the same
/// point, and the cell, the weights and the probes read are the same for both. Returns the answer toward
/// `D1`; `*toward2` gets the one toward `D2`. Each is, term for term, what `liveGISampleToward` returns.
///
/// Where the points round `P` cannot answer in full, the same is asked a cell nearer the eye (`V`): that air is clear, or `P` would not
/// be seen. The row nearest a wall is refused where it stands in the wall or the open, and the last hand's breadth of floor and tile
/// beside it then had no answer, and shone with the open sky (Daydream DH-2156).
static inline float4 liveGISampleTowardPair(const device LiveGIProbe* probes, LiveGIGrid g,
                                            float3 P, float3 N, float3 D1, float3 D2, float3 V, uint layerBits,
                                            thread float4 *toward2)
{
    float3 q = (P - g.originSpacing.xyz) / g.originSpacing.w + N * kLiveGILevelBand;
    half3 n = half3(N);
    int3 dims = int3(g.dimsEnabled.xyz);
    // Which facings the two directions lean toward, and how much, is the same at every probe.
    uint3 k1 = select(uint3(1u, 3u, 5u), uint3(0u, 2u, 4u), D1 >= 0.0), k2 = select(uint3(1u, 3u, 5u), uint3(0u, 2u, 4u), D2 >= 0.0);
    half3 s1 = half3(D1 * D1), s2 = half3(D2 * D2);
    float4 got1 = 0.0, got2 = 0.0;
    for (uint ask = 0u; ask < 2u; ++ask) {
    float3 f = floor(q);
    half3 t = half3(q - f);
    int3 base = int3(f);
    half3 sum1 = half3(0.0h), sum2 = half3(0.0h);
    half wSum = 0.0h, support = 0.0h, unanswerable = 0.0h;
    for (uint i = 0u; i < 8u; ++i) {
        uint3 o = uint3(i, i >> 1u, i >> 2u) & 1u;
        int3 c = base + int3(o);
        if (any(c < int3(0)) || any(c >= dims)) continue;
        half3 tw = select(1.0h - t, t, bool3(o));
        half w = tw.x * tw.y * tw.z;
        if (w <= 1e-5h) continue;
        half ahead = dot(half3(o) - t, n);
        const device LiveGIProbe& p = probes[uint(c.x) + uint(dims.x) * (uint(c.y) + uint(dims.y) * uint(c.z))];
        if (p.updates < g.params.y || (p.room & layerBits) == 0u) {
            if (ahead < half(kLiveGILevelBand)) unanswerable += w;
            continue;
        }
        half accept = saturate(1.0h + ahead * half(1.0 / kLiveGIBehindFade));
        if (accept <= 0.0h) { unanswerable += w; continue; }
        half wf = w * (ahead >= 0.0h ? 0.25h + 0.75h * saturate(ahead * 2.0h) : 0.25h * accept);
        sum1 += (p.face[k1.x].xyz * s1.x + p.face[k1.y].xyz * s1.y + p.face[k1.z].xyz * s1.z) * wf;
        sum2 += (p.face[k2.x].xyz * s2.x + p.face[k2.y].xyz * s2.y + p.face[k2.z].xyz * s2.z) * wf;
        wSum += wf;
        support += w * accept;
    }
    if (wSum > 1e-5h) {
        float a = (1.0 - got1.a) * saturate(float(support) / max(1.0 - float(unanswerable), 1e-3) * 5.0);
        got1 += float4(float3(sum1) / float(wSum), 1.0) * a;
        got2 += float4(float3(sum2) / float(wSum), 1.0) * a;
    }
    if (got1.a > 0.99) break;
    q += V;
    }
    float whole = 1.0 / max(got1.a, 1e-5);
    *toward2 = float4(got2.rgb * whole, got1.a);
    return float4(got1.rgb * whole, got1.a);
}

/// Out of doors only every other point of the lattice is solved (a metre apart): the sky a house leaves open changes
/// over metres, and there is far more yard than room.
constant int kLiveGIOutdoorStep = 2;
/// How far past the grid's edge its outermost open-air points still speak for the ground (metres), fading to the open sky.
constant float kLiveGIOutdoorFade = 8.0;
/// How many of those points' steps (a metre each) a reflection out of doors is followed.
constant uint kLiveGIReflectionSteps = 6u;

/// How far the open air's points speak for a place, 1…0 (geometry only, whatever they hold).
static inline float liveGIOutdoorReach(LiveGIGrid g, float3 P, float3 N) {
    float spacing = g.originSpacing.w, coarse = float(kLiveGIOutdoorStep);
    float3 q = (P - g.originSpacing.xyz) / spacing + N * kLiveGILevelBand;
    float3 top = float3((int3(g.dimsEnabled.xyz) - 1) / kLiveGIOutdoorStep * kLiveGIOutdoorStep);   // the last solved point on each axis
    float2 past = max(max(-q.xz, q.xz - top.xz), 0.0) * spacing;
    float use = saturate(1.0 - length(past) / kLiveGIOutdoorFade)
              * saturate((top.y - q.y) / coarse + 1.0) * saturate(2.0 + 0.5 * q.y * spacing);
    return use * use * (3.0 - 2.0 * use);
}
/// Daydream DH-2000 — the same lookup OUT OF DOORS, through the points the census found in the open air: what arrives
/// at `P` from the sky the house and the trees leave open, and off the walls and paving round it — everything but the
/// direct sun. rgb as E/π toward `D1` (`*toward2`: toward `D2`), a = how much of the answer to use. Ground beyond the
/// grid reads its nearest edge, fading out; ground lower than the first row reads that row.
static inline float4 liveGISampleOutdoorPair(const device LiveGIProbe* probes, LiveGIGrid g,
                                             float3 P, float3 N, float3 D1, float3 D2, thread float4 *toward2)
{
    *toward2 = float4(0.0);
    int3 dims = int3(g.dimsEnabled.xyz);
    float spacing = g.originSpacing.w, coarse = float(kLiveGIOutdoorStep);
    float3 q = (P - g.originSpacing.xyz) / spacing + N * kLiveGILevelBand;
    float3 top = float3((dims - 1) / kLiveGIOutdoorStep * kLiveGIOutdoorStep);       // the last solved point on each axis
    float use = liveGIOutdoorReach(g, P, N);
    if (use <= 0.0) return float4(0.0);
    float3 at = clamp(q, float3(0.0), top);
    float3 f = floor(at / coarse);
    half3 t = half3(at / coarse - f), n = half3(N);
    int3 base = int3(f) * kLiveGIOutdoorStep;
    half3 first = half3((float3(base) - float3(at.x, q.y, at.z)) / coarse);   // the cell's first corner from the surface, in steps
    uint3 k1 = select(uint3(1u, 3u, 5u), uint3(0u, 2u, 4u), D1 >= 0.0), k2 = select(uint3(1u, 3u, 5u), uint3(0u, 2u, 4u), D2 >= 0.0);
    half3 s1 = half3(D1 * D1), s2 = half3(D2 * D2);
    half3 sum1 = half3(0.0h), sum2 = half3(0.0h);
    half wSum = 0.0h, support = 0.0h, unanswerable = 0.0h;
    for (uint i = 0u; i < 8u; ++i) {
        uint3 o = uint3(i, i >> 1u, i >> 2u) & 1u;
        half3 tw = select(1.0h - t, t, bool3(o));
        half w = tw.x * tw.y * tw.z;
        if (w <= 1e-5h) continue;
        int3 c = base + int3(o) * kLiveGIOutdoorStep;
        if (any(c >= dims)) continue;
        half ahead = dot(first + half3(o), n);
        const device LiveGIProbe& p = probes[uint(c.x) + uint(dims.x) * (uint(c.y) + uint(dims.y) * uint(c.z))];
        if (p.updates < g.params.y || p.sunUpdates >= 0.0) {
            if (ahead < half(kLiveGILevelBand)) unanswerable += w;
            continue;
        }
        half accept = saturate(1.0h + ahead * half(1.0 / kLiveGIBehindFade));
        if (accept <= 0.0h) { unanswerable += w; continue; }
        half wf = w * (ahead >= 0.0h ? 0.25h + 0.75h * saturate(ahead * 2.0h) : 0.25h * accept);
        sum1 += (p.face[k1.x].xyz * s1.x + p.face[k1.y].xyz * s1.y + p.face[k1.z].xyz * s1.z) * wf;
        sum2 += (p.face[k2.x].xyz * s2.x + p.face[k2.y].xyz * s2.y + p.face[k2.z].xyz * s2.z) * wf;
        wSum += wf;
        support += w * accept;
    }
    if (wSum <= 1e-5h) return float4(0.0);
    float a = saturate(float(support) / max(1.0 - float(unanswerable), 1e-3) * 5.0) * use;
    *toward2 = float4(float3(sum2) / float(wSum), a);
    return float4(float3(sum1) / float(wSum), a);
}

/// Daydream DH-2009 — WHAT A REFLECTION OUT OF DOORS MEETS, by the open air's points alone (no rays). It is followed from
/// `P` along `R`, a lattice step at a time: where the points stop being open air, the house stands, and the open ones
/// just before it have it filling their view, so their light from that side is how bright it looks. A shaded deck by a
/// glass wall mirrors the rooms; it was given the sky behind them, three to nine times too bright and blue.
/// One read a step: a lattice point keeps which of its cell's eight corners are open air (`illumi_live_gi_solve_cells`).
/// rgb = the light off what stands in the way, a = the share of the lobe that still reaches the sky.
static inline float4 liveGIOpenAirReflection(const device LiveGIProbe* probes, LiveGIGrid g,
                                             float3 P, float3 N, float3 R, float3 atP) {
    int3 dims = int3(g.dimsEnabled.xyz);
    float3 q = ((P - g.originSpacing.xyz) / g.originSpacing.w + N * kLiveGILevelBand) / float(kLiveGIOutdoorStep);
    float3 top = float3((dims - 1) / kLiveGIOutdoorStep);
    float open = 1.0, NR = dot(N, R);
    float3 before = float3(0.0), side = float3(0.0);                  // where the lobe stood when it was stopped, and on which side it was, by share
    for (uint s = 1u; s <= kLiveGIReflectionSteps; ++s) {
        // A step clear of the surface's own plane, or the corners inside the ground would count as something standing.
        float3 at = q + R * float(s) + N * max(0.0, 1.0 - NR * float(s));
        if (any(at < 0.0) || any(at > top)) break;                    // past the points: nothing known to stand there
        float3 f = min(floor(at), top - 1.0), t = at - f;
        int3 k = int3(f) * kLiveGIOutdoorStep;
        uint corners = uint(probes[uint(k.x) + uint(dims.x) * (uint(k.y) + uint(dims.y) * uint(k.z))].face[0].w);
        if (corners == 255u) continue;
        float4 yz = float4((1.0 - t.y) * (1.0 - t.z), t.y * (1.0 - t.z), (1.0 - t.y) * t.z, t.y * t.z);
        float4 even = select(float4(0.0), yz, (uint4(corners) & uint4(1u, 4u, 16u, 64u)) != 0u);
        float4 odd  = select(float4(0.0), yz, (uint4(corners) & uint4(2u, 8u, 32u, 128u)) != 0u);
        float through = dot(even, float4(1.0 - t.x)) + dot(odd, float4(t.x));
        before += (at - R) * (open * (1.0 - through));
        // Which way the closed corners lie. A wall met on the way up is read as a wall: toward `R` itself the points
        // would add the open sky over it, and the ground before a house came out brighter than under no house at all.
        uint shut = ~corners & 255u;
        float3 lies = float3(int3(popcount(shut & 0xAAu), popcount(shut & 0xCCu), popcount(shut & 0xF0u))
                           - int3(popcount(shut & 0x55u), popcount(shut & 0x33u), popcount(shut & 0x0Fu)));
        lies = select(float3(0.0), lies, lies * R > 0.0);
        side += (any(lies != 0.0) ? normalize(lies) : R) * (open * (1.0 - through));
        open *= through;
        if (open < 0.02) break;
    }
    float met = 1.0 - open;
    if (met < 1e-3) return float4(0.0, 0.0, 0.0, 1.0);
    if (open < 0.02) open = 0.0;
    side = normalize(side + R * 1e-3);
    float3 at = clamp(before / met, float3(0.0), top), f = min(floor(at), top - 1.0), t = at - f;
    float3 sum = float3(0.0);
    float w = 0.0;
    for (uint i = 0u; i < 8u; ++i) {
        float3 o = float3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        float3 tw = mix(1.0 - t, t, o);
        float c = tw.x * tw.y * tw.z;
        int3 k = int3(f + o) * kLiveGIOutdoorStep;
        const device LiveGIProbe& p = probes[uint(k.x) + uint(dims.x) * (uint(k.y) + uint(dims.y) * uint(k.z))];
        if (c < 1e-4 || p.sunUpdates >= 0.0 || p.updates < g.params.y) continue;
        w += c;
        sum += liveGIProbeToward(p, side) * c;
    }
    float known = saturate(w * 4.0);
    return float4(mix(atP, sum / max(w, 1e-4), known) * met, open);
}

/// The interreflected light arriving at `P` on a surface facing `N`.
static inline float4 liveGISample(const device LiveGIProbe* probes, LiveGIGrid g,
                                  float3 P, float3 N, uint layerBits)
{
    return liveGISampleToward(probes, g, P, N, N, layerBits);
}

// ── Daydream DH-2114: the sun patch beside a surface ─────────────────────────────────────────────────────────────
// A grid half a metre wide cannot say what a wall gets from a patch of sun at its own foot: the nearest probe stands
// out in the room, PAST the patch, and has its light coming from the wall's side. The wall under a sunny window read a
// third of an export's; with probes 0.28 m apart it read the export's. So close to a patch a surface asks the patch: the
// solve leaves its sunlit shape here, and works out of every probe the part of its light that came from them at close
// quarters (`liveGINearShare`). That part is taken out of the grid, and the surface adds the patch's own light, exactly. Beyond reach nothing changes. Kept behind the probes in their buffer: count probes, count near parts, this.

static inline void liveGIShutFrame(float3 N, thread float3& T, thread float3& B) {
    T = normalize(cross(abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), N));
    B = cross(N, T);
}
/// The hemisphere over a lit point in 32 cells that bring equal light: four rings of equal sin², eight sectors.
static inline float3 liveGIShutDirection(uint k, float3 N) {
    float3 T, B; liveGIShutFrame(N, T, B);
    float s2 = (float(k >> 3u) + 0.5) * 0.25, s = sqrt(s2), phi = 6.2831853 * (float(k & 7u) + 0.5) * 0.125;
    return normalize(T * (s * cos(phi)) + B * (s * sin(phi)) + N * sqrt(1.0 - s2));
}
/// The bit of the cell that `d` (away from the point) lies in.
static inline uint liveGIShutBit(float3 d, float3 N) {
    float3 T, B; liveGIShutFrame(N, T, B);
    float c = dot(d, N);
    uint ring = min(uint(max(1.0 - c * c, 0.0) * 4.0), 3u);
    float turn = atan2(dot(d, B), dot(d, T)) * (1.0 / 6.2831853);
    return 1u << (ring * 8u + min(uint(fract(turn) * 8.0), 7u));
}

/// A hung cloth lit on its window side (its ways out shut by its own folds, DH-2111) stays the grid's: from close by a surface could not
/// tell the fold that hides it from itself — a floor patch at the foot of a wall has its ways shut BY that wall.
static inline bool liveGIPointIsNear(uint bits, uint shut, float3 N) { return bits != 0u && (shut == 0u || abs(N.y) > 0.5); }

/// One opening's sun on ONE flat surface, as the lit parallelogram it is (128 bytes). `points` = which of the opening's lit points
/// (from `source` on) it stands for; `radiance` = what leaves it, evenly.
struct LiveGINearPatch {
    packed_float3 lo;       uint bits;       // its box; its room
    packed_float3 hi;       uint source;
    packed_float3 center;   float spare0;
    packed_float3 ex;       float spare1;    // half its sides
    packed_float3 ey;       float spare2;
    packed_float3 N;        float spare3;
    packed_float3 radiance; float spare4;
    uint2 points;           uint2 spare5;
};
constant uint kLiveGINearPatches = 16u;
struct LiveGINear { uint count; uint spare[15]; LiveGINearPatch patches[kLiveGINearPatches]; };
/// How far a patch is asked for its own light (metres), and how much of it at `d` from its box: all of it at hand, none at reach.
constant float kLiveGINearReach = 1.0;
static inline float liveGINearShare(float d) { return 1.0 - smoothstep(0.25, kLiveGINearReach, d); }
static inline float liveGIBoxDistance(packed_float3 lo, packed_float3 hi, float3 P) {
    return length(max(max(float3(lo) - P, P - float3(hi)), float3(0.0)));
}

/// What the sun patches close by send a surface at `P` facing `N` (E/π), asked directly; `*towardR`: from around `R`, for its reflection. The
/// grid's own answer leaves this share out (`illumi_live_gi_solve_near_probes`), so it is simply added. Each cell of the grid keeps
/// which patches reach into it, beside its first point: one read, and nearly every surface is done.
static inline float3 liveGINearSun(const device LiveGIProbe* probes, LiveGIGrid g, float3 P, float3 N, float3 R, uint layerBits, thread float3& towardR) {
    towardR = float3(0.0);
    int3 dims = int3(g.dimsEnabled.xyz);
    int3 cell = clamp(int3(floor((P - g.originSpacing.xyz) / g.originSpacing.w)), int3(0), dims - 1);
    uint count = uint(dims.x * dims.y * dims.z);
    uint reach = probes[count + uint(cell.x + dims.x * (cell.y + dims.y * cell.z))].room;
    float3 own = float3(0.0);
    const device LiveGINear& near = *(const device LiveGINear*)(probes + 2u * count);
    while (reach != 0u) {
        const device LiveGINearPatch& q = near.patches[ctz(reach)];
        reach &= reach - 1u;
        if ((q.bits & layerBits) == 0u) continue;
        float d = liveGIBoxDistance(q.lo, q.hi, P);
        float3 Ns = float3(q.N), c = float3(q.center) - P;
        // (A surface that faces the way the patch does: neither lights the other.)
        if (d >= kLiveGINearReach || dot(N, Ns) > 0.98 || dot(c, Ns) >= 0.0) continue;
        float3 ex = float3(q.ex), ey = float3(q.ey);
        float3 a = normalize(c - ex - ey), b = normalize(c - ex + ey), e = normalize(c + ex + ey), f = normalize(c + ex - ey);
        float3 v = ltcIntegrateEdge(a, b) + ltcIntegrateEdge(b, e) + ltcIntegrateEdge(e, f) + ltcIntegrateEdge(f, a);   // (its 1/2π is in the edge)
        if (dot(v, c) < 0.0) v = -v;
        // The form factor of a sphere that fills as much, cut by the surface's own horizon.
        float l = length(v);
        float2 k = max((l * l + float2(dot(v, N), dot(v, R))) / (l + 1.0), 0.0) * liveGINearShare(d);
        own += float3(q.radiance) * k.x;
        towardR += float3(q.radiance) * k.y;
    }
    return own;
}

#endif

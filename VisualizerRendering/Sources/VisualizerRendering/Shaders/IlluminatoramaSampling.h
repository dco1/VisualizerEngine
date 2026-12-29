// ── ILLUMINATORAMA — progressive, per-pixel stratified sampling ──────────────
//
// ONE sampler for the stochastic terms a still / settled accumulator averages: traced AO, the
// traced sun cone, window-portal visibility, one-bounce GI (Daydream DH-0887). It replaces the
// pattern all of them used — a per-pixel WHITE-noise hash re-randomised every frame
// (`pcgHash`/`rnd`), whose N-frame average converges only as 1/√N.
//
// Ray `i` of accumulated frame `k` takes point `k·rays + i` of the pixel's OWN Owen-scrambled
// Sobol sequence, so an average over the frames of a still is one stratified set that keeps
// improving at every power of two (≈N⁻¹ on a distance-weighted visibility integrand, measured
// on a crease model: 4 rays × 32 frames beats 16 white-noise rays per frame by 1.5–4×). The
// index must be CONTIGUOUS per estimator — every other Sobol index covers only half the square.
//
// Rejected, measured on the same model: a Kronecker/R2 sequence with a Hilbert-curve spatial
// dither (XeGTAO's layout) — ~2× the per-pixel error for a blue-noise advantage worth 10–25 %
// only while a filter runs every frame; and R3 with a stochastic ray length — near-linear
// relations between its dimensions (3α₁+α₃ ≈ 3) left the length a function of the direction.

#ifndef ILLUMI_SAMPLING_H
#define ILLUMI_SAMPLING_H

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;

/// Concentric (Shirley–Chiu) square → disk map: adjacent strata stay adjacent.
static inline float2 illumiConcentricDisk(float2 u) {
    float2 o = 2.0 * u - 1.0;
    if (o.x == 0.0 && o.y == 0.0) return float2(0.0);
    float r, theta;
    if (abs(o.x) > abs(o.y)) { r = o.x; theta = (M_PI_F * 0.25) * (o.y / o.x); }
    else                     { r = o.y; theta = (M_PI_F * 0.5) - (M_PI_F * 0.25) * (o.x / o.y); }
    return r * float2(cos(theta), sin(theta));
}

// ── Owen-scrambled Sobol (Burley 2020, "Practical Hash-based Owen Scrambling") ──────────────
//
// The per-pixel sequence for a term whose error is judged PER PIXEL after accumulation (traced
// AO): measured on a planar-crease model, 2-D Owen-scrambled Sobol with a distance-weighted
// estimator reaches, at 4 rays × 32 frames, 1.5–4× lower RMS than 16 white-noise rays per frame,
// and it keeps the progressive property — samples 0…N−1 of a pixel are a (0,2)-sequence prefix
// in natural index order, so ANY stopping point is stratified. Each pixel gets its own hashed
// scramble, so there is no tiling in the residual.

static inline uint illumiPCG(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/// Laine–Karras permutation — Burley's hash-based nested uniform scramble.
static inline uint illumiLKPermutation(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}
static inline uint illumiOwenScramble(uint x, uint seed) {
    return reverse_bits(illumiLKPermutation(reverse_bits(x), seed));
}

/// Point `index` of the 2-D Sobol sequence, Owen-scrambled by `seed`, in [0,1)².
static inline float2 illumiSobolOwen2D(uint index, uint seed) {
    uint s0 = reverse_bits(index);                        // dimension 0: van der Corput
    uint s1 = 0u, v = 0x80000000u;                        // dimension 1: primitive poly x + 1
    for (uint i = index; i != 0u; i >>= 1u) {
        if ((i & 1u) != 0u) s1 ^= v;
        v ^= v >> 1u;
    }
    uint a = illumiOwenScramble(s0, illumiPCG(seed));
    uint b = illumiOwenScramble(s1, illumiPCG(seed ^ 0x9e3779b9u));
    return float2(float(a >> 8), float(b >> 8)) * (1.0 / 16777216.0);
}

/// Point `index` of the pixel's sequence with the INDEX Owen-shuffled too (Burley 2020 §4). A
/// nested-uniform scramble of the index maps every aligned power-of-two block of indices onto an
/// aligned block, so every power-of-two prefix is still a (0,m,2)-net — but the ORDER inside each
/// block becomes pseudo-random per pixel. That order matters whenever the index is a frame
/// counter shared with something else base-2: the TAA jitter is Halton(k+1, 2), whose first
/// digit is the complement of vdC(k)'s, so an unshuffled index paired each pixel's left/right
/// jitter half with a FIXED half of the sample square and a still converged to a wrong value on
/// every one-pixel penumbra (DH-0887 review: RMS stalled at 0.065 by 256 frames; shuffled 0.019).
static inline float2 illumiSobolOwen2DShuffled(uint index, uint seed) {
    return illumiSobolOwen2D(illumiOwenScramble(index, illumiPCG(seed ^ 0x5BD1E995u)), seed);
}

/// Daydream DH-2072 — how many reflection rays a pixel traces this frame, from the running relative noise of its 8x8 block
/// (`illumi_spec_noise`): in proportion to the noise, which is where a ray buys most. 1 = as before.
constant uint kReflAdaptiveMaxRays = 8u;
static inline uint illumiReflRaysForNoise(float relNoise, float target) {
    return target > 0.0 ? uint(clamp(round(relNoise / target), 1.0, float(kReflAdaptiveMaxRays))) : 1u;
}

/// A per-pixel scramble seed (not a linear function of the coordinates, so no lattice shows).
static inline uint illumiPixelSeed(uint2 pixel, uint salt) {
    return illumiPCG(illumiPCG(pixel.x ^ (pixel.y << 16u)) ^ salt);
}

/// Spread the low 16 bits of `x` to the even bits (one axis of a Morton / Z-order index).
static inline uint illumiSpreadBits(uint x) {
    x &= 0xFFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    return (x | (x << 1u)) & 0x55555555u;
}

/// Daydream DH-2119 — sample `index` of a pixel that will take 2^`netLog` of them, from ONE sequence laid over the
/// whole screen along a Z-order curve (Ahmed & Wonka 2020, "Screen-space blue-noise diffusion of Monte Carlo sampling
/// error via hierarchical ordering of pixels"). Each pixel still owns an aligned power-of-two block, so its own samples
/// are stratified exactly as before; but so are the samples of every aligned 2x2, 4x4, 8x8 … block of pixels TOGETHER.
/// Independent per-pixel scrambles leave white noise, whose low frequencies no denoiser removes: it only smears them
/// into blotches. Here neighbours cover each other's gaps, so what a filter averages converges like one pixel with all
/// their samples. The Owen shuffle of the index keeps the blocks and hides the curve. Samples past the block (a longer
/// run, the 32-frame offset of a still) take a fresh randomisation.
static inline float2 illumiSobolScreen2D(uint index, uint netLog, uint2 pixel, uint salt) {
    uint z = illumiSpreadBits(pixel.x) | (illumiSpreadBits(pixel.y) << 1u);
    uint seed = illumiPCG(illumiPCG(index >> netLog) ^ salt);
    return illumiSobolOwen2DShuffled((z << netLog) | (index & ((1u << netLog) - 1u)), seed);
}

/// Orthonormal basis whose seam is OFF the axis-aligned normals. `illumiONB` (Duff) flips on the
/// sign of n.z, and a y-up interior's floors, ceilings and x-facing walls all sit at n.z ≈ ±0 —
/// a normal rebuilt from depth then flips its disk 180° per pixel at random.
static inline void illumiONBAxisSafe(float3 n, thread float3& t, thread float3& b) {
    float3 ref = abs(n.y) > 0.5 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    t = normalize(cross(ref, n));
    b = cross(n, t);
}

/// Cosine-weighted direction about `n` (Malley's method on the concentric disk), axis-safe frame.
static inline float3 illumiCosineHemisphereAxisSafe(float3 n, float2 u) {
    float2 d = illumiConcentricDisk(u);
    float z = sqrt(max(0.0, 1.0 - dot(d, d)));
    float3 t, b; illumiONBAxisSafe(n, t, b);
    return t * d.x + b * d.y + n * z;
}

// ── Traced-ray origins on the surface the camera SEES (Daydream DH-0715) ──────────
//
// Every traced pass rebuilds a pixel's world position from the depth buffer. That depth is
// not always the surface's: a SUBSTRATE draw (`IlluminatoramaRenderer.substrateMeshKinds` —
// the ground a road or a driveway is laid flush on) is written `substrateDepthBias` ULPs
// FURTHER than it is, so the thing laid on it wins the depth test at any distance, and plain
// float-depth precision loses millimetres at range besides. The rebuilt point then sits BEHIND
// its own surface — for the ground, underground: at 50 m, 32 ULPs of a `zNear` 0.05 buffer is
// ≈ 10 cm down the view ray — and every ray leaving it hits the ground from below. Measured on
// Daydream Home's default orbit at noon: the traced sun left the whole lawn in shadow (sRGB
// luma 40 against 153 with the shadow map), and the traced bounce, whose misses ARE the sky,
// saw no sky from it.
//
// The fix is exact rather than a bigger offset: the camera sees this pixel, so the segment
// from the surface back toward the camera is empty. Probe it, up to the reach `snapULPs` of
// depth error spans at this pixel; the first opaque surface met IS the one the point is buried
// under, and the ray origin moves onto it. A point already on (or in front of) its surface
// meets nothing and is returned unchanged, so only buried points move, and each lands exactly
// on the geometry. Mask 0x01 only: glass and the invisible occluders are not what the camera
// sees. `snapULPs` 0 ⇒ no probe, the input unchanged — byte-identical for every host that
// declares no substrate.
static inline float3 illumiSnapToVisibleSurface(
    metal::raytracing::instance_acceleration_structure accel,
    float3 P, float3 cameraPos, float2 ndc, float depth, float4x4 invVP, float snapULPs)
{
    if (snapULPs <= 0.0f) return P;
    // The world distance `snapULPs` depth steps span at this pixel, along its view ray.
    float step = as_type<float>(as_type<uint>(depth) + 1u) - depth;
    float4 q = invVP * float4(ndc, max(depth - snapULPs * step, 0.0f), 1.0f);
    float reach = length(q.xyz / q.w - P);
    float3 toCam = cameraPos - P;
    float d = length(toCam);
    if (!(reach > 0.0f) || !(d > 0.0f)) return P;
    metal::raytracing::ray r;
    r.origin = P;
    r.direction = toCam / d;
    r.min_distance = 0.0f;
    r.max_distance = min(reach, d);
    metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> isect;
    isect.set_triangle_cull_mode(metal::raytracing::triangle_cull_mode::none);
    auto h = isect.intersect(r, accel, 0x01u);
    return (h.type != metal::raytracing::intersection_type::none) ? P + r.direction * h.distance : P;
}

// Daydream DH-0952 — the probe only where it can move anything. A probe is a full TLAS descent (on
// an M1 it was 42 ms of a 330 ms refine-frame GI pass, and as much again in the deferred sun and the
// AO), and on a surface that is NOT a substrate it finds nothing: such a point is on its surface to
// within the depth's own rounding. So a host whose substrates all face UP (Daydream's: the yard's
// paving and ground) declares `minUpY`, and a pixel whose normal is at or below it is left alone —
// unless its depth rounding alone (4 ULPs, the probe's other job: "range") could exceed `clearance`,
// the origin offset its rays already leave with, which keeps far exterior walls probed. `minUpY` < −1
// ⇒ always probe, exactly the call above (byte-identical).
static inline float3 illumiSnapToVisibleSurface(
    metal::raytracing::instance_acceleration_structure accel,
    float3 P, float3 cameraPos, float2 ndc, float depth, float4x4 invVP, float snapULPs,
    float3 N, float minUpY, float clearance)
{
    if (snapULPs <= 0.0f) return P;
    if (minUpY >= -1.0f && N.y <= minUpY) {
        float step = as_type<float>(as_type<uint>(depth) + 1u) - depth;
        float4 q = invVP * float4(ndc, max(depth - 4.0f * step, 0.0f), 1.0f);
        if (length(q.xyz / q.w - P) < clearance) return P;
    }
    return illumiSnapToVisibleSurface(accel, P, cameraPos, ndc, depth, invVP, snapULPs);
}

// Daydream DH-1890 — the snap as ONE float, for a lane that stores every pixel's origin: the distance the probe
// moved P toward the camera (0 ⇒ not moved). `illumiSnapApply` rebuilds the snapped point with the float ops
// `illumiSnapToVisibleSurface` itself runs, so a stored distance gives the same origin, bit for bit.
static inline float illumiSnapDistance(
    metal::raytracing::instance_acceleration_structure accel,
    float3 P, float3 cameraPos, float2 ndc, float depth, float4x4 invVP, float snapULPs)
{
    if (snapULPs <= 0.0f) return 0.0f;
    float step = as_type<float>(as_type<uint>(depth) + 1u) - depth;
    float4 q = invVP * float4(ndc, max(depth - snapULPs * step, 0.0f), 1.0f);
    float reach = length(q.xyz / q.w - P);
    float3 toCam = cameraPos - P;
    float d = length(toCam);
    if (!(reach > 0.0f) || !(d > 0.0f)) return 0.0f;
    metal::raytracing::ray r;
    r.origin = P;
    r.direction = toCam / d;
    r.min_distance = 0.0f;
    r.max_distance = min(reach, d);
    metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> isect;
    isect.set_triangle_cull_mode(metal::raytracing::triangle_cull_mode::none);
    auto h = isect.intersect(r, accel, 0x01u);
    return (h.type != metal::raytracing::intersection_type::none) ? h.distance : 0.0f;
}

static inline float illumiSnapDistance(
    metal::raytracing::instance_acceleration_structure accel,
    float3 P, float3 cameraPos, float2 ndc, float depth, float4x4 invVP, float snapULPs,
    float3 N, float minUpY, float clearance)
{
    if (snapULPs <= 0.0f) return 0.0f;
    if (minUpY >= -1.0f && N.y <= minUpY) {
        float step = as_type<float>(as_type<uint>(depth) + 1u) - depth;
        float4 q = invVP * float4(ndc, max(depth - 4.0f * step, 0.0f), 1.0f);
        if (length(q.xyz / q.w - P) < clearance) return 0.0f;
    }
    return illumiSnapDistance(accel, P, cameraPos, ndc, depth, invVP, snapULPs);
}

/// The point `illumiSnapToVisibleSurface` returns, from the distance `illumiSnapDistance` stored.
static inline float3 illumiSnapApply(float3 P, float3 cameraPos, float t)
{
    if (!(t > 0.0f)) return P;
    float3 toCam = cameraPos - P;
    float d = length(toCam);
    return P + (toCam / d) * t;
}

/// Daydream DH-2083 — at or below this (raw) roughness a surface is a silvered plate, traced as an exact mirror.
#define kSpecMirrorPictureRough 0.03

/// A unit normal in one half (about 0.7 degrees), kept to the normal finite bit patterns so a half texture returns it exactly.
static inline half specPackNormal(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 246.0));
    uint k = q.y * 247u + q.x;                       // < 61 009 = 2 x 30 720 patterns
    return as_type<half>(ushort(k < 30720u ? 1024u + k : 0x8000u + 1024u + (k - 30720u)));
}
static inline float3 specUnpackNormal(half h) {
    uint b = as_type<ushort>(h);
    uint k = (b & 0x7FFFu) - 1024u + ((b & 0x8000u) != 0u ? 30720u : 0u);
    float2 e = float2(float(k % 247u), float(k / 247u)) / 246.0 * 2.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return normalize(n);
}

#endif

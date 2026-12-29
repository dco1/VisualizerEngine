// ── ILLUMINATORAMA — SSAO (GTAO horizon-integral) ────────────────────────────
//
// Ground-Truth Ambient Occlusion (Jimenez et al. 2016 / Intel XeGTAO) plus its
// spatial and temporal filters.
//
// **Why this replaced the hemisphere kernel (DH-0527, was DH-0440).** The previous
// estimator was a 16-point cosine-weighted hemisphere Monte-Carlo: it fired 16 rays
// into a hash-rotated hemisphere, projected each back to screen, and counted depth
// hits. At a concave junction — the ONLY place AO finds real occlusion — that hash ×
// point-cloud rendered as a foamy 2–4 px cellular crust hugging every wall/wall and
// wall/ceiling corner ("spongy shadows… painted with a sponge", Danny). The
// `+SpongeProbe` bench proved across seven ablations that the foam was NOT sampling
// variance (16→64 samples removed only 20% of it vs the 50% Monte-Carlo demands),
// NOT the normal basis, NOT the buffer resolution, and NOT the denoiser — the single
// lever that moved it was the kernel RADIUS, the fingerprint of "wrong method", not
// "wrong setting". A screen-space point-cloud estimator cannot be tuned out of it.
//
// GTAO estimates occlusion ANALYTICALLY instead of by point sampling. For each of a
// few screen-space slices through the pixel it marches the depth buffer to find the
// two HORIZON angles (the highest occluding angle on each side), projects the surface
// normal into the slice plane, and evaluates the CLOSED-FORM cosine-visibility
// integral over the arc between the horizons. There is no per-pixel point cloud to
// alias, so the corner foam disappears by construction while genuine contact
// darkening (the wash up a real corner) is retained. Same screen-space cost envelope,
// same draft/interactive lane, same G-buffer inputs, same half-res buffer, and the
// existing bilateral + temporal filters below are unchanged.

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
using namespace metal;

static inline float ssaoHash12(float2 p) {
    // De Vries-style cheap hash, [0,1).
    float3 p3 = fract(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Jimenez Interleaved Gradient Noise, [0,1). Unlike white noise (`ssaoHash12`) its energy
// sits at a spatial frequency the 3×3 bilateral below resolves, so a per-pixel azimuth
// rotation seeded from it reads as a smooth field after one denoise pass rather than the
// white speckle a hash leaves. It gives the live TAA + SSAO-temporal passes a structured,
// per-frame-advancing pattern to integrate (see the seed walk below), which is what converges
// the grazing-flat self-occlusion the no-guard march leaves. The headless capture lane forces
// TAA off, so a single-frame grazing flat still speckles there — verified live, not in the bench.
static inline float ssaoIGN(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}


// ── GTAO — slices, steps, falloff ────────────────────────────────────────────
//
// Six azimuthal slices × four march steps per side is 48 depth reads. That is more
// than the retired 16-sample point cloud, but it stays firmly in the cheap
// screen-space lane (half-res, no ray tracing) — the point of GTAO over RTAO — and
// the extra slices buy a low-variance single frame on concave geometry (corners), which
// is where the headline artefact lived. Grazing FLAT surfaces (a ceiling seen edge-on)
// still self-occlude in a single frame without a co-planarity guard (removed above); the
// live canvas's TAA + SSAO-temporal passes converge that residual, fed by the per-frame
// azimuth advance below. The headless bench forces TAA off (`pinGrade` →
// `sharedTAAOverride = false`) and cannot exercise that convergence.
// Quality variants (Munimyni phone budget): the host may compile fewer slices/steps through function
// constants 32/33 (`ssaoSlices` / `ssaoSteps`); undefined = the 6 x 4 default, byte-identical to before.
constant uint kGtaoSlicesFC [[function_constant(32)]];
constant uint kGtaoStepsFC  [[function_constant(33)]];
constant uint kGtaoSlices = is_function_constant_defined(kGtaoSlicesFC) ? kGtaoSlicesFC : 6;
constant uint kGtaoSteps  = is_function_constant_defined(kGtaoStepsFC)  ? kGtaoStepsFC  : 4;
constant float kHalfPi     = 1.5707963267948966;

// Minimum march offset, in FULL-RES pixels. A horizon sample must land on a DIFFERENT
// surface point than the one being shaded, and "different pixel" is not enough: at a
// grazing view two adjacent texels of the same flat plane are separated almost entirely
// ALONG the view ray, so `dot(delta/|delta|, V)` is near 1 and the march records a horizon
// at ~0° — a flat floor reporting near-total occlusion of itself. Whether step 0 lands
// inside that first-neighbour band was decided by a per-pixel WHITE-noise jitter
// (`stepJitter`) that also advances every frame, so the false horizon flickered per pixel
// and per frame: white speckle on flat walls and floors, which the temporal pass could only
// reproject into smears ("spongy trails"). The steps are now distributed over
// [kGtaoMinPix, maxPix] instead of [0, maxPix), so no sample is ever taken from the shaded
// pixel's own neighbourhood and the estimate stops depending on the jitter's coin flip.
// This is the same first-sample offset XeGTAO carries, and unlike a co-planarity bias it
// costs nothing at a real corner — the adjacent wall is still there two pixels out.
constant float kGtaoMinPix = 2.5;

// Tangent-plane bias. A sample only occludes if it rises ABOVE the shaded point's own
// surface plane; `dot(delta, Ngeo)/|delta|` is that elevation's sine. It is distance-relative
// on purpose, so it rejects the near-field self-samples a grazing floor march reads out of
// its OWN plane (depth quantisation lifts them a hair above it) without rejecting a real
// occluder further out. Kept small — the earlier attempt at this guard needed 0.045 to work
// because it was fighting the sub-pixel first sample and a bump-tilted arc normal at the same
// time, and at that size it also lifted the wash up a genuine corner.
constant float kPlaneBias = 0.002;
/// Top of the ramp: a tap is a FULL occluder once it stands this far off the shaded pixel's
/// tangent plane, relative to its distance. Between `kPlaneBias` and here it fades in.
constant float kPlaneBiasFull = 0.020;

/// **The tangent-plane guard as a RAMP, not a coin flip (DH-0599).**
///
/// The guard exists because a screen-space march on a flat surface keeps finding the surface
/// itself; DH-0527 added it as a hard test, `dot(d, Ngeo) > kPlaneBias * dist`, and it did stop
/// the grazing-flat speckle. But on a large flat plane that quantity is a knife edge — every tap
/// lies very nearly IN the plane, so `dot(d, Ngeo)` hovers around zero and what actually decides
/// it is depth quantisation and the truncation of the tap to an integer texel. Both of those are
/// functions of DEPTH, so the decision flips along lines of constant depth and the AO term prints
/// contour bands across any receding floor.
///
/// Measured on the launch document's oak floor at a 34° camera: the raw (pre-denoise) AO carried
/// a row-collapsed residual of 7.62 code values on a level of 62 — 12.3 % — and the 3×3 bilateral
/// only pulled that to 1.62, which is the visible banding. Ablating `ssaoIntensity` alone took it
/// to 0.14, so 91 % of the floor's banding was this term. It is invariant to the azimuth/step
/// jitter, to `ssaoRadius`, and to the material maps, and it gets WORSE with more march steps
/// (1.70 at 12 steps vs 1.62 at 4) — every extra tap is another coin flip. That set of
/// invariances is what identifies a hard threshold rather than under-sampling or noise.
///
/// A ramp keeps the guard's purpose — a tap lying in the plane contributes nothing — while making
/// the transition continuous, so there is no depth at which a tap pops in. Real occluders sit far
/// off the plane and reach weight 1 well inside the band, so contact darkening and room-scale AO
/// are unchanged.
static inline float gtaoPlaneWeight(float rise) {             // `rise` = dot(d / dist, Ngeo): the edges are constants, no division
    return smoothstep(kPlaneBias, kPlaneBiasFull, rise);
}

/// **Thin-step guard for the WIDE ring (DH-0963).** `gtaoPlaneWeight` is RELATIVE to distance, so a
/// 6 mm recessed-can trim lip 30 cm away already reads as a full occluder, and the wide ring
/// smeared a dark halo with streaks under every ceiling downlight in the live canvas. The ring
/// exists to ground furniture-scale objects; an occluder that stands less than ~1 cm off the
/// surface is trim, not furniture. Ramp 1 cm -> 3 cm so nothing pops.
static inline float gtaoRingHeightWeight(float height) {
    return smoothstep(0.01, 0.03, height);
}

// **Why there IS a guard, after shipping without one.** DH-0527 first shipped this march
// with no tangent-plane test at all, on the reasoning that the live canvas's TAA +
// SSAO-temporal passes would converge the grazing-flat speckle a screen-space march leaves.
// They cannot, and the live render refuted it within a day (Danny, 2026-08-31: "spongy walls
// and floors … temporal lagging too, like spongy trails"). The residual was not low-amplitude
// dither for an accumulator to average down: whether a horizon sample landed on the shaded
// pixel's own plane was decided by a per-pixel WHITE-noise jitter that also advanced every
// frame, so the field was high-amplitude and re-randomised per frame — the one input a
// temporal filter turns into smears rather than a mean.
//
// The guard is cheap now, at 0.002 rather than the 0.045 the first attempt needed, because it
// is no longer compensating for two other defects: the march started sub-pixel
// (`kGtaoMinPix`) and the arc integral read a bump normal against geometric horizons
// (`Narc`). Fixing those left the guard with only its own job, and at this size it no longer
// lifts the wash up a genuine corner — the profile still reads 1.000 → 0.982 → 0.965 → 0.930
// into a wall/floor junction.

// The closed-form inner arc integral for ONE side of a slice (Jimenez et al. 2016,
// Eq. for the visibility of an arc). `h` is the (already hemisphere-clamped) horizon
// angle, `n` the projected-normal angle, both relative to the view vector in the
// slice plane. Returns the side's contribution before the projected-normal-length
// weight is applied by the caller.
static inline float gtaoArc(float h, float n, float cosN, float sinN) {
    return 0.25 * (cosN + 2.0 * h * sinN - cos(2.0 * h - n));
}

// Distance falloff for a horizon sample: 1 inside the radius, 0 at it. Quadratic, not
// linear. Linear attenuation charges a genuine occluder at a QUARTER of the radius a 25 %
// penalty, and the near field is where contact lives — a chair leg meeting the floor is
// centimetres from the shaded pixel with a half-metre radius dial — so a linear ramp taxes
// exactly the signal AO exists to produce while leaving the far, room-scale term at full
// strength. Squaring holds the near field at ~94 % and does its rolling off near the radius,
// where the cut is meant to happen. Measured: contact localization Δ 0.12 → 0.22.
static inline float gtaoFalloff(float dist2, float invRadius2) {      // both squared: 1 − (dist / radius)²
    return 1.0 - min(dist2 * invRadius2, 1.0);
}

// The WIDE ring's falloff (DH-0441): the near kernel's complement times the ring's own
// quadratic. Zero at the shaded point (the near kernel owns that occluder in full), ~1 just
// past `nearRadius`, zero again at `farRadius`. The two weights never both claim an occluder
// in full, which is what makes the kernels disjoint — and the hand-off is continuous.
static inline float gtaoRingFalloff(float dist2, float invNear2, float invFar2) {
    return min(dist2 * invNear2, 1.0) * gtaoFalloff(dist2, invFar2);
}

/// **An occluder the picture cannot resolve grounds nothing (Daydream DH-1997).** The ring asks how high a surface
/// within `farRadius` stands. Seen edge-on from across a yard, a ceiling's nearest half metre is two or three pixels
/// tall: one pixel of it spans a good part of the radius, so whether a tap finds the ceiling near or far is decided by
/// where the joint's stair-step falls, and dark streaks hung under the joint, one per step. `footprint` is how much
/// of the tapped surface one pixel covers along the view: its width at that distance over the slope it is seen at.
/// The occluder fades as that passes a tenth of the radius, and is gone at a third. A leg or a cabinet faces the
/// camera and keeps its full weight at any distance the ring is drawn at.
/// The shaded surface is held to the same rule: a pixel of that ceiling has no one distance to the wall.
static inline float gtaoRingResolved(float slope, float z, float pixelAngle, float farRadius) {
    return 1.0 - smoothstep(0.1, 0.33, z * pixelAngle / (max(slope, 1e-3) * farRadius));
}
/// The slope a tapped surface is seen at, from the G-buffer's normal.
static inline float gtaoSlopeAt(texture2d<half, access::read> gNormalRgh, float2 p, float3 P, float4x4 view) {
    float3 N = octDecode(float2(gNormalRgh.read(uint2(p)).rg));
    return abs(dot((view * float4(N, 0.0)).xyz, normalize(P)));   // the camera only turns N
}

// The ring's march steps per side. Its taps are spread across the band beyond the near
// kernel, so the pass costs 48 more half-res depth reads while the ring is on, and none off.
constant uint kGtaoFarSteps = 4;

/// `viewPosFromDepth` for a texel, with what is the same at every tap of a pixel worked out once. A projection's inverse, perspective or
/// parallel, shifted off its axis or not, has only these terms; the general matrix cost a tap 16 multiplies for them.
struct GtaoUnproject {
    float2 scale, shift;      // view x, y times w, from a texel's index
    float4 zw;                // (z at depth 0, z per depth, w at depth 0, w per depth)
};
static inline GtaoUnproject gtaoUnproject(float4x4 invProj, float2 fdim) {
    float2 k = float2(invProj[0][0], -invProj[1][1]), step = 2.0 / fdim;
    GtaoUnproject u;
    u.scale = step * k;
    u.shift = (0.5 * step - 1.0) * k + invProj[3].xy;
    u.zw = float4(invProj[3].z, invProj[2].z, invProj[3].w, invProj[2].w);
    return u;
}
static inline float3 gtaoViewAt(GtaoUnproject u, uint2 px, float depth) {
    float2 zw = u.zw.xz + u.zw.yw * depth;
    return float3(float2(px) * u.scale + u.shift, zw.x) / zw.y;
}

// One depth tap at full-res position `p`: the way to it from the shaded point (view space, unit length), and how far, squared.
// False off screen, on sky, on the shaded point itself, or past `reach2`, where every kernel is zero.
static inline bool gtaoTap(depth2d<float, access::read> gDepth, float2 p, float2 fdim,
                           GtaoUnproject u, float3 Pview, float reach2, thread float3 &dir, thread float &dist2) {
    if (p.x < 0.0 || p.y < 0.0 || p.x >= fdim.x || p.y >= fdim.y) return false;
    uint2 sPx = uint2(p);
    float sd = gDepth.read(sPx);
    if (sd >= 0.99999) return false;
    float3 d = gtaoViewAt(u, sPx, sd) - Pview;
    dist2 = dot(d, d);
    dir = d * rsqrt(max(dist2, 1e-12));
    return dist2 > 1e-8 && dist2 < reach2;
}

// Both sides' arc integrals for one slice from the two horizon cosines, clamped to the
// hemisphere around the projected normal (before the projected-normal-length weight).
static inline float gtaoSliceVisibility(float horizonPos, float horizonNeg,
                                        float n, float cosN, float sinN) {
    float hP =  acos(clamp(horizonPos, -1.0, 1.0));
    float hN = -acos(clamp(horizonNeg, -1.0, 1.0));
    hP = n + clamp(hP - n, -kHalfPi, kHalfPi);
    hN = n + clamp(hN - n, -kHalfPi, kHalfPi);
    return gtaoArc(hP, n, cosN, sinN) + gtaoArc(hN, n, cosN, sinN);
}

// View-space position at an integer full-res pixel, clamped to the buffer. Used to
// reconstruct the GEOMETRIC surface normal from depth (below).
static inline float3 gtaoViewPos(depth2d<float, access::read> gDepth, int2 p, int2 mx,
                                 GtaoUnproject u) {
    p = clamp(p, int2(0), mx);
    return gtaoViewAt(u, uint2(p), gDepth.read(uint2(p)));
}

kernel void illumi_ssao(
    depth2d<float, access::read>   gDepth      [[texture(0)]],
    texture2d<half, access::read>  gNormalRgh  [[texture(1)]],
    texture2d<half, access::write> outAO       [[texture(2)]],
    constant FrameUniforms&        frame       [[buffer(0)]],
    uint2                          gid         [[thread_position_in_grid]]
) {
    uint outW = outAO.get_width();
    uint outH = outAO.get_height();
    if (gid.x >= outW || gid.y >= outH) return;

    // Early-out when SSAO is disabled — write 1 (no occlusion) so the
    // lighting kernel can read unconditionally without branching.
    if (frame.ssaoIntensity <= 0.0) {
        outAO.write(half4(1.0h), gid);
        return;
    }

    // Map half-res gid → full-res pixel for the G-buffer reads. Using the
    // 2×2 top-left avoids needing a sampler; we accept the small loss in
    // accuracy.
    uint fullW = gDepth.get_width();
    uint fullH = gDepth.get_height();
    uint2 fullGid = min(gid * 2, uint2(fullW - 1, fullH - 1));

    float depth = gDepth.read(fullGid);
    if (depth >= 0.99999) {
        // Sky — no surface to occlude. Treat as fully lit.
        outAO.write(half4(1.0h), gid);
        return;
    }

    // Reconstruct view-space position. GTAO works in view space so the horizon deltas are
    // true camera-space vectors and the radius is metres.
    float2 fdim = float2(fullW, fullH);
    const GtaoUnproject unp = gtaoUnproject(frame.invProjection, fdim);
    float3 Pview = gtaoViewAt(unp, fullGid, depth);
    float3 V = normalize(-Pview);                 // surface → camera (view space)

    // ONE normal, reconstructed from depth: the true surface plane. The min-|Δz| pick per
    // axis avoids straddling a silhouette, where the reconstruction blends two surfaces.
    // (The bump-mapped G-buffer normal is deliberately NOT read here — see `Narc` below.)
    int2 gpx = int2(fullGid);
    int2 gmx = int2(int(fullW) - 1, int(fullH) - 1);
    float3 Pr = gtaoViewPos(gDepth, gpx + int2( 1, 0), gmx, unp);
    float3 Pl = gtaoViewPos(gDepth, gpx + int2(-1, 0), gmx, unp);
    float3 Pu = gtaoViewPos(gDepth, gpx + int2( 0, 1), gmx, unp);
    float3 Pd = gtaoViewPos(gDepth, gpx + int2( 0,-1), gmx, unp);
    float3 ddx = (abs(Pr.z - Pview.z) < abs(Pview.z - Pl.z)) ? (Pr - Pview) : (Pview - Pl);
    float3 ddy = (abs(Pu.z - Pview.z) < abs(Pview.z - Pd.z)) ? (Pu - Pview) : (Pview - Pd);
    float3 Ngeo = cross(ddx, ddy);
    float nlen = length(Ngeo);
    if (nlen < 1e-8) { outAO.write(half4(1.0h), gid); return; }   // degenerate patch — no occlusion
    Ngeo /= nlen;
    if (dot(Ngeo, V) < 0.0) Ngeo = -Ngeo;       // face the camera

    // The normal the ARC INTEGRAL integrates against. It must be the geometric one.
    //
    // GTAO's closed form is exact only when the projected-normal angle `n` and the two
    // horizon angles describe the same surface. The horizons are marched out of the DEPTH
    // buffer — pure geometry — so feeding `n` the BUMP-mapped G-buffer normal breaks that
    // agreement per texel: on a flat, unoccluded plane the horizons say "nothing above the
    // plane" while `n` is tilted a few degrees by the material's micro-relief, and the
    // integral returns a value just under 1 that varies with the bump pattern itself. The
    // result is occlusion CORRELATED WITH THE TEXTURE — a mottled crust that follows the
    // wood grain on a floor and the roll on a plaster wall, which is precisely the "spongy"
    // read (DH-0527, Danny 2026-08-31, on the shipped no-guard build). The old point-cloud
    // estimator was immune because a small normal tilt cannot conjure a depth hit; GTAO's
    // analytic term multiplies it straight into the output.
    //
    // Bump normals belong in the lighting integral's N·L, not in a visibility arc whose
    // horizons are geometric.
    float3 Narc = Ngeo;

    float radius = max(0.001, frame.ssaoRadius);
    float radius2 = radius * radius, invRadius2 = 1.0 / radius2;

    // Screen-space march extent. A view-space offset of `radius` at this pixel's depth
    // projects to `radius · focal · 0.5 · dim / |z|` pixels; because focalX·W == focalY·H
    // for a standard perspective the count is isotropic, so one scalar covers both axes.
    float focalY = frame.projection[1][1];
    float invZ   = 1.0 / max(1e-3, -Pview.z);
    // The lower clamp must leave room for `kGtaoMinPix` plus a real march; a 2 px extent
    // would collapse every step onto the first-neighbour band the minimum offset exists to
    // skip, which is the grazing-flat speckle again at distance.
    float maxPix = clamp(radius * focalY * 0.5 * float(fullH) * invZ, kGtaoMinPix + 4.0, 220.0);

    // ── The WIDE ring (DH-0441) ──────────────────────────────────────────────────
    //
    // One world-space radius was being asked to serve two scales: a drywall crease wants
    // ~0.1 m (wider paints a half-metre band up every wall junction — DH-0440's "sponge"),
    // and a counter stool standing on a floor wants ~0.5 m (at 0.1 m the stools float;
    // `+StoolGrounding` measured grounding +2.60 at r0.10 vs +5.18 at r0.50). So there are
    // two kernels, and the second is an ANNULUS: its falloff is the near kernel's complement
    // times its own, `(1 − f_near(d)) · f_far(d)`, so an occluder the near kernel already
    // counts in full carries ~zero weight here. The two scales are disjoint by construction —
    // a crease inside `ssaoRadius` is not counted twice — and the hand-off is a smooth ramp,
    // not a hard cut at `ssaoRadius` (a hard threshold is a coin flip, DH-0599).
    //
    // Why they are composed in HORIZON space rather than as `1-(1-a)(1-b)` or `max(a, b)`:
    // within one slice side, occluders at different distances do not stack — the higher
    // horizon hides the lower one — so the exact union of the two kernels' occluders is the
    // per-side max of their horizon cosines. `1-(1-a)(1-b)` double-counts a direction both
    // kernels see; `max(a, b)` on the scalar AO under-darkens when the kernels see different
    // occluders in different directions. The union horizon has neither error. Its ratio to
    // the near-only visibility is then exactly what the ring ADDS, which is what
    // `ssaoFarIntensity` scales — at both intensities 1.0 the result is the union's
    // visibility, exactly.
    float farRadius = frame.ssaoFarRadius;
    float farRadius2 = farRadius * farRadius, invFarRadius2 = 1.0 / max(farRadius2, 1e-6);
    float pixelAngle = 2.0 / (focalY * float(fullH));      // a pixel's width a metre away
    float farStrength = farRadius > radius ? frame.ssaoFarIntensity * gtaoRingResolved(dot(Ngeo, V), -Pview.z, pixelAngle, farRadius) : 0.0;
    bool  farOn = farStrength > 0.0;
    // The ring's disjointness is in WORLD distance (its falloff), not in screen offset, so it
    // marches the WHOLE screen extent out to `farRadius`. Starting it where the near kernel's
    // march ends looks equivalent and is not: the seat of a stool standing over a floor pixel
    // is ~0.6 m away in the world but a few pixels away on screen, and a march that begins at
    // `maxPix` steps straight over it — measured, that version recovered well under half of the
    // grounding a single 0.5 m kernel gives on `+StoolGrounding`.
    float farMaxPix = farOn ? max(maxPix + 4.0, min(farRadius * focalY * 0.5 * float(fullH) * invZ, 220.0))
                            : maxPix;

    // Per-pixel azimuth rotation + a march-offset jitter, ADVANCED per frame by a
    // golden-ratio step keyed to `rtSunShadowSeed`. Three slices is too few to cover the
    // azimuth in one frame, so consecutive frames must sample DIFFERENT orientations for
    // the SSAO temporal pass to integrate them into a full sweep — otherwise a static
    // camera re-averages identical frames and denoises nothing (the grazing-ceiling
    // speckle). The seed WALKS only while a temporal accumulator is live and is frozen at
    // 0 otherwise, so a truly static frame keeps a stable per-pixel pattern rather than
    // crawling — the same contract the RT sun-shadow and glass passes already honour.
    float frameAdvance = float(frame.rtSunShadowSeed) * 0.61803398875;
    float sliceJitter = fract(ssaoIGN(float2(gid)) + frameAdvance);
    // The step jitter is INTERLEAVED-GRADIENT too, offset half a tile from the azimuth's so the
    // two are not the same number. It used to be white noise (`ssaoHash12`), which put the march
    // offset — and therefore which occluders each pixel finds — at a spatial frequency the 3×3
    // bilateral cannot resolve. The denoiser cannot remove that; it can only pool it into soft
    // blobs a few pixels across, which is the residual structure the launch look still showed on
    // a shaded wall after the march fixes (a negative autocorrelation lobe at lag 3–6). IGN's
    // energy sits where the bilateral CAN see it, which is the whole reason the azimuth already
    // used it.
    float stepJitter  = fract(ssaoIGN(float2(gid) + float2(23.5, 41.5)) + frameAdvance * 1.324717957);

    float visibility = 0.0;
    float unionVisibility = 0.0;   // near kernel ∪ ring — only accumulated while `farOn`
    for (uint s = 0; s < kGtaoSlices; ++s) {
        float phi = (float(M_PI_F) / float(kGtaoSlices)) * (float(s) + sliceJitter);
        float2 omega = float2(cos(phi), sin(phi));        // screen-space (pixel) direction

        // View-space direction of a +omega pixel step — the slice plane `n` is measured in.
        // It MUST be the plane the depth-marched horizons lie in, or the arc integral compares
        // a normal from one slice with horizons from another. A pixel step (dx, dy) — y DOWN —
        // moves view space by (2dx / (W·focalX), −2dy / (H·focalY))·|z|, and focalX·W ==
        // focalY·H for a standard perspective, so the direction is simply (omega.x, −omega.y):
        // XeGTAO's `omega = (cos φ, −sin φ)` for the same reason.
        //
        // DH-0950: this was `(omega.x / focalX, omega.y / focalY)` — mirrored vertically
        // (`signN` flipped on every non-horizontal slice, so a horizontal crease's occluder was
        // clamped away) and stretched by the aspect (an open floor integrated to ~0.91, not
        // 1.0). `focalY` still sizes the march extent above.
        float3 dirVec = normalize(float3(omega.x, -omega.y, 0.0));
        float3 orthoDir = dirVec - dot(dirVec, V) * V;
        float3 axis = cross(dirVec, V);
        float axisLen = length(axis);
        if (axisLen < 1e-5) continue;
        axis /= axisLen;

        // Project the surface normal into the slice plane. This is the GEOMETRIC normal on
        // purpose — see `Ngeo` above: the horizons are read out of the depth buffer, so the
        // arc integral is only self-consistent (flat + unoccluded ⇒ visibility exactly 1)
        // when `n` describes the SAME surface the horizons came from.
        float3 projN = Narc - axis * dot(Narc, axis);
        float projLen = length(projN);
        if (projLen < 1e-5) continue;
        float cosNorm = clamp(dot(projN, V) / projLen, -1.0, 1.0);
        float signN = sign(dot(orthoDir, projN));
        float n = signN * acos(cosNorm);
        float sinNorm = sin(n);

        // Horizon search: track the largest cos (smallest angle → most occluding) on
        // each side. Far samples are faded to -1 (no horizon) so nothing beyond `radius`
        // contributes, which is what turns the radius dial into a true world distance.
        float horizonPos = -1.0;   // +omega side
        float horizonNeg = -1.0;   // -omega side
        float3 dir; float dist2;
        for (uint k = 0; k < kGtaoSteps; ++k) {
            // Quadratic step spacing (XeGTAO's `pow` distribution). Four samples spread
            // LINEARLY over [kGtaoMinPix, maxPix] put nothing in the near field — at a
            // metre-scale radius the first sample already sits ~30 px out — and the near
            // field is exactly where an object's contact with the floor lives, so linear
            // spacing measures real room-scale ambient occlusion correctly while reporting
            // almost no LOCALIZATION at object bases (`ContactAO` Δ 0.11 → 0.04). Squaring
            // the fraction clusters the taps near the origin and still reaches the full
            // radius on the last one, so contact darkening and room-scale AO come out of
            // the same march.
            float frac = (float(k) + stepJitter) / float(kGtaoSteps);
            float t = mix(kGtaoMinPix, maxPix, frac * frac);
            float2 off = omega * t;

            if (gtaoTap(gDepth, float2(fullGid) + off, fdim, unp, Pview, radius2, dir, dist2)) {
                float fall = gtaoFalloff(dist2, invRadius2) * gtaoPlaneWeight(dot(dir, Ngeo));
                horizonPos = max(horizonPos, mix(-1.0, dot(dir, V), fall));
            }
            if (gtaoTap(gDepth, float2(fullGid) - off, fdim, unp, Pview, radius2, dir, dist2)) {
                float fall = gtaoFalloff(dist2, invRadius2) * gtaoPlaneWeight(dot(dir, Ngeo));
                horizonNeg = max(horizonNeg, mix(-1.0, dot(dir, V), fall));
            }
        }

        visibility += projLen * gtaoSliceVisibility(horizonPos, horizonNeg, n, cosNorm, sinNorm);

        if (farOn) {
            // The ring's taps join the near kernel's horizons — the per-side max IS the union
            // of the two kernels' occluders (see the ring note above `farOn`).
            float unionPos = horizonPos, unionNeg = horizonNeg;
            for (uint k = 0; k < kGtaoFarSteps; ++k) {
                // Same quadratic spacing as the near march, over the ring's own extent: the
                // taps a world-space-far occluder lands on can sit close on screen.
                float frac = (float(k) + stepJitter) / float(kGtaoFarSteps);
                float t = mix(kGtaoMinPix, farMaxPix, frac * frac);
                float2 off = omega * t;
                if (gtaoTap(gDepth, float2(fullGid) + off, fdim, unp, Pview, farRadius2, dir, dist2)) {
                    float rise = dot(dir, Ngeo), dist = sqrt(dist2);
                    float fall = gtaoRingFalloff(dist2, invRadius2, invFarRadius2) * gtaoPlaneWeight(rise) * gtaoRingHeightWeight(rise * dist);
                    // How well it is resolved only lowers it: not asked of a tap that is under the horizon already.
                    float c = dot(dir, V);
                    if (mix(-1.0, c, fall) > unionPos) {
                        float3 at = Pview + dir * dist;
                        fall *= gtaoRingResolved(gtaoSlopeAt(gNormalRgh, float2(fullGid) + off, at, frame.view), -at.z, pixelAngle, farRadius);
                        unionPos = max(unionPos, mix(-1.0, c, fall));
                    }
                }
                if (gtaoTap(gDepth, float2(fullGid) - off, fdim, unp, Pview, farRadius2, dir, dist2)) {
                    float rise = dot(dir, Ngeo), dist = sqrt(dist2);
                    float fall = gtaoRingFalloff(dist2, invRadius2, invFarRadius2) * gtaoPlaneWeight(rise) * gtaoRingHeightWeight(rise * dist);
                    // How well it is resolved only lowers it: not asked of a tap that is under the horizon already.
                    float c = dot(dir, V);
                    if (mix(-1.0, c, fall) > unionNeg) {
                        float3 at = Pview + dir * dist;
                        fall *= gtaoRingResolved(gtaoSlopeAt(gNormalRgh, float2(fullGid) - off, at, frame.view), -at.z, pixelAngle, farRadius);
                        unionNeg = max(unionNeg, mix(-1.0, c, fall));
                    }
                }
            }
            unionVisibility += projLen * gtaoSliceVisibility(unionPos, unionNeg, n, cosNorm, sinNorm);
        }
    }
    visibility = clamp(visibility / float(kGtaoSlices), 0.0, 1.0);

    // Fold intensity in the same way the old estimator did: occlusion = 1 − visibility.
    float ao = 1.0 - (1.0 - visibility) * frame.ssaoIntensity;
    if (farOn) {
        // What the ring ADDS is the union's visibility over the near kernel's alone — ≤ 1,
        // because a union horizon can only rise. Scaled by its own strength, so the ring can
        // ground furniture without the near kernel's crease getting any darker.
        float unionVis = clamp(unionVisibility / float(kGtaoSlices), 0.0, 1.0);
        float ring = visibility > 1e-4 ? clamp(unionVis / visibility, 0.0, 1.0) : 1.0;
        ao *= 1.0 - (1.0 - ring) * farStrength;
    }
    ao = clamp(ao, 0.0, 1.0);
    outAO.write(half4(half(ao)), gid);
}

// ── Phase 4.39: SSAO bilateral spatial filter ────────────────────────────────
//
// Depth + normal guided bilateral filter over the half-resolution raw AO
// texture. A 3×3 window reads each neighbor's AO value and weights it by:
//
//   exp(−|depth_diff| · kDepth) · pow(max(0, dot(n_center, n_neighbor)), kNorm)
//
// Depth weights reject samples across geometric boundaries (contact edges);
// normal weights reject samples on curved surfaces where orientation diverges.
// Output feeds the temporal pass rather than lighting directly, so the spatial
// pass only needs to be stable enough for temporal to converge cleanly.

// The bilateral reads each neighbour's view depth, normal and AO from a threadgroup tile: every 16x16 group
// computes its 18x18 apron once (unprojection and normal decode included) instead of nine times a pixel. Same
// texels, same clamping and the same arithmetic, so the same result. The host dispatches exactly 16x16 groups.
constant int kSpatialTile  = 16;
constant int kSpatialApron = kSpatialTile + 2;

kernel void illumi_ssao_spatial(
    texture2d<half, access::read>   rawAO      [[texture(0)]],  // half-res
    depth2d<float,  access::read>   gDepth     [[texture(1)]],  // full-res
    texture2d<half, access::read>   gNormalRgh [[texture(2)]],  // full-res
    texture2d<half, access::write>  outAO      [[texture(3)]],  // half-res
    constant FrameUniforms&         frame      [[buffer(0)]],
    uint2                           gid        [[thread_position_in_grid]],
    uint2                           tid        [[thread_position_in_threadgroup]],
    uint2                           tgp        [[threadgroup_position_in_grid]]
) {
    uint halfW = outAO.get_width();
    uint halfH = outAO.get_height();
    uint fullW = gDepth.get_width();
    uint fullH = gDepth.get_height();
    threadgroup float tZ[kSpatialApron * kSpatialApron];     // view z; NaN = sky (skipped)
    threadgroup float4 tNA[kSpatialApron * kSpatialApron];   // world normal .xyz (float, as decoded), AO .w
    bool filtering = frame.ssaoSpatialEnabled != 0u && frame.ssaoIntensity > 0.0;   // uniform per dispatch
    if (filtering) {
        int2 origin = int2(tgp) * kSpatialTile - 1;
        int2 hi = int2(int(halfW) - 1, int(halfH) - 1);
        for (int k = int(tid.y) * kSpatialTile + int(tid.x); k < kSpatialApron * kSpatialApron; k += kSpatialTile * kSpatialTile) {
            int2 halfN = clamp(origin + int2(k % kSpatialApron, k / kSpatialApron), int2(0), hi);
            uint2 fullN = min(uint2(halfN) * 2u, uint2(fullW - 1, fullH - 1));
            float nd = gDepth.read(fullN);
            if (nd >= 0.99999) { tZ[k] = NAN; tNA[k] = float4(0.0); continue; }
            float2 ndcN = (float2(fullN) + 0.5) / float2(fullW, fullH) * 2.0 - 1.0;
            ndcN.y = -ndcN.y;
            tZ[k]  = viewPosFromDepth(ndcN, nd, frame.invProjection).z;
            tNA[k] = float4(octDecode(float2(gNormalRgh.read(fullN).rg)), float(rawAO.read(uint2(halfN)).r));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.x >= halfW || gid.y >= halfH) return;

    if (!filtering) {
        outAO.write(rawAO.read(gid), gid);
        return;
    }

    uint2 fullGid = min(gid * 2, uint2(fullW - 1, fullH - 1));

    float centerDepth = gDepth.read(fullGid);
    if (centerDepth >= 0.99999) {
        outAO.write(half4(1.0h), gid);
        return;
    }

    // Reconstruct center view-Z for depth weighting.
    float2 ndcC = (float2(fullGid) + 0.5) / float2(fullW, fullH) * 2.0 - 1.0;
    ndcC.y = -ndcC.y;
    float3 PviewC = viewPosFromDepth(ndcC, centerDepth, frame.invProjection);
    float3 NworldC = octDecode(float2(gNormalRgh.read(fullGid).rg));

    const float kDepth = 5.0;   // depth sensitivity (larger = tighter boundary preservation)
    const float kNorm  = 16.0;  // normal exponent  (larger = more sensitive to curvature)

    float totalAO     = 0.0;
    float totalWeight = 0.0;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int t = (int(tid.y) + 1 + j) * kSpatialApron + (int(tid.x) + 1 + i);
            float zN = tZ[t];
            if (isnan(zN)) continue;                      // sky
            float3 NworldN  = tNA[t].xyz;

            float depthDiff  = abs(PviewC.z - zN);
            float wDepth     = exp(-depthDiff * kDepth);
            float wNorm      = pow(max(0.0, dot(NworldC, NworldN)), kNorm);
            float w          = wDepth * wNorm;

            totalAO     += tNA[t].w * w;
            totalWeight += w;
        }
    }

    float filtered = (totalWeight > 1e-6) ? (totalAO / totalWeight)
                                           : float(rawAO.read(gid).r);
    outAO.write(half4(half(filtered), 0.0h, 0.0h, 1.0h), gid);
}

// ── Phase 4.39: SSAO temporal accumulation ───────────────────────────────────
//
// Reprojects the previous frame's AO history using the full-res velocity
// texture, clamps the history sample into a scalar variance band, and blends
// a high-weight (≈0.9) history with the current spatially-filtered AO. This
// converts the 16-sample single-tap AO into effectively hundreds of samples
// spread over time — AO "for free" from the temporal integration.
//
// Velocity is at full-res; for a half-res pixel at `gid` we read velocity
// at `gid×2` (the matching full-res texel). UV-space velocity is resolution-
// independent so the reprojection math is identical.

kernel void illumi_ssao_temporal(
    texture2d<half, access::read>       filteredAO   [[texture(0)]],  // half-res current
    texture2d<half, access::sample>     historyAO    [[texture(1)]],  // half-res history
    texture2d<half, access::read>       velocity     [[texture(2)]],  // full-res
    texture2d<half, access::write>      outAO        [[texture(3)]],  // half-res output
    texture2d<half, access::read_write> sampleCount  [[texture(4)]],  // half-res r16Float
    constant FrameUniforms&             frame        [[buffer(0)]],
    uint2                               gid          [[thread_position_in_grid]]
) {
    uint halfW = outAO.get_width();
    uint halfH = outAO.get_height();
    if (gid.x >= halfW || gid.y >= halfH) return;

    float current = float(filteredAO.read(gid).r);

    // Reset sample count and pass through on the first frame. There is no
    // "disabled" arm any more: this kernel is only dispatched when
    // `IlluminatoramaRenderer.ssaoTemporalEnabled` is true, so the CPU gate is the
    // single authority and a second uniform would only be able to disagree with it.
    if (frame.ssaoIsFirstFrame != 0u) {
        sampleCount.write(half4(0.0h), gid);
        outAO.write(half4(half(current)), gid);
        return;
    }

    // Read accumulated sample count from previous frame.
    float N = float(sampleCount.read(gid).r);

    uint fullW = velocity.get_width();
    uint fullH = velocity.get_height();
    uint2 fullGid = min(gid * 2, uint2(fullW - 1, fullH - 1));
    float2 vel = float2(velocity.read(fullGid).rg);

    float2 halfUV = (float2(gid) + 0.5) / float2(halfW, halfH);
    float2 histUV = halfUV - vel;

    // Screen-edge disocclusion: no history available → reset count.
    if (any(histUV < float2(0.0)) || any(histUV > float2(1.0))) {
        sampleCount.write(half4(1.0h), gid);
        outAO.write(half4(half(current)), gid);
        return;
    }

    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    float hist = float(historyAO.sample(samp, histUV).r);

    // Scalar variance clamp over the 3×3 half-res neighborhood.
    float m1 = 0.0, m2 = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int2 c = clamp(int2(gid) + int2(i, j),
                           int2(0), int2(int(halfW) - 1, int(halfH) - 1));
            float s = float(filteredAO.read(uint2(c)).r);
            m1 += s; m2 += s * s;
        }
    }
    m1 /= 9.0; m2 /= 9.0;
    float sigma = max(sqrt(max(0.0, m2 - m1 * m1)), 0.03);
    hist = clamp(hist, m1 - 1.5 * sigma, m1 + 1.5 * sigma);

    float velMag = length(vel);
    float disoccBlend = smoothstep(0.004, 0.025, velMag);

    // Adaptive blend: 1/N drives fast convergence in early frames; once N is
    // large enough the steady-state floor (1 - ssaoTemporalBlend) takes over.
    // Velocity disocclusion resets N so newly-revealed surfaces reconverge quickly.
    if (disoccBlend > 0.5) N = 0.0;
    N = min(N + 1.0, 32.0);
    sampleCount.write(half4(half(N)), gid);

    float minAlpha = 1.0 - frame.ssaoTemporalBlend;
    float alpha = max(minAlpha, 1.0 / N);
    alpha = mix(alpha, min(1.0, alpha * 4.0), disoccBlend);
    alpha = clamp(alpha, 0.01, 1.0);

    float result = mix(hist, current, alpha);
    outAO.write(half4(half(result)), gid);
}

// ── ILLUMINATORAMA — THIN-LEAF OPTICS (shared) ────────────────────────────────────────────────
//
// Signack S5 (Daydream DH-1461 / DH-1361): what a thin leaf does with light that reaches its FAR
// face. A leaf is a pigmented slab a fraction of a millimetre thick; most of what enters is
// scattered by the mesophyll and leaves either face roughly diffusely. Seen from the dark side, a
// sunlit leaf therefore glows with TRANSMITTED light — the "backlit canopy" that makes a tree read
// as alive rather than as a cutout. This header is the one model of that, read by every lane:
//
//   • the deferred lighting kernel (live canvas + photo lane) — `leafSunTransmission` for the sun
//     behind the leaf, `leafTransmittance` × the irradiance cube along −N for the sky behind it;
//   • the path lane's vertices (IlluminatoramaRTInstanced.metal) — `thinSheetTransmittance`, the
//     same pigment model at the default thickness, for every instance that carries a thin
//     transmission ratio (`RTInstanceData.nrm2.w`), so light passes THROUGH a canopy in an export.
//
// Physics, in three numbers:
//   1. τ/ρ — the transmittance-to-reflectance ratio at the pigment's own peak (green for a leaf).
//      Broadleaf measurements (LOPEX / PROSPECT) put it at 0.6–1.0 in the visible; the host
//      passes it (`FrameUniforms.leafTransmittanceRatio`, a per-instance ratio on the path lane).
//   2. Colour: light that crosses the leaf travels further through the pigment than light
//      scattered back out of the near face (which also went some way in), so the transmitted
//      spectrum is the reflected one × the pigment's normalised transmittance over the EXTRA
//      path — about half the blade per unit thickness: aN^(d/2), aN the albedo over its peak. Chlorophyll absorbs red and blue, so this is why a
//      backlit leaf is a SATURATED yellow-green and not the dull green of its sunlit face.
//   3. Thickness d (1 = the reference blade): thicker → deeper and darker, thinner → paler and
//      yellower. A leaf can carry its own d through the G-buffer class tag (see `leafThickness`).
//
// Angular shape: mostly Lambertian (the mesophyll scrambles direction) plus a mild forward lobe
// about the straight-through direction, normalised so the leaf never re-emits more than τ·E.
//
// LIMITS (stated, per DH-1361): the sky term reads the outdoor irradiance cube along −N attenuated
// by the near side's ambient occlusion — no traced visibility of what is behind the leaf; inside a
// dense crown it stands in for the inner leaves' own shadowing. The path lane traces it at
// secondary vertices; at the PRIMARY every lane uses the deferred estimate, so all three agree.
#pragma once

#include <metal_stdlib>
using namespace metal;

/// Largest class-tag value a foliage pixel may carry: the tag must stay < 0.5 (every foliage test
/// in the engine is `normalRoughness.w < 0.5`). (0, kLeafThicknessCodeMax] encodes a thickness.
#define kLeafThicknessCodeMax 0.45f

/// A foliage pixel is shaded with this model when its tag carries a thickness (> this) and the
/// frame's `leafTransmittanceRatio` > 0; tag 0 (grass, legacy writers) keeps the #58 backlight.
#define kLeafPhysicalTagMin 0.004f

/// Forward-lobe share and exponent of the transmitted light (the rest is Lambertian).
constant float kLeafForwardShare = 0.35f;
constant float kLeafForwardPower = 4.0f;

/// The leaf's relative thickness from its G-buffer class tag: 0 (every legacy foliage writer —
/// grass ribbons, tile fields, plants) is the reference blade d = 1; a vertex alpha in
/// (0, kLeafThicknessCodeMax] maps linearly onto d ∈ [0.6, 1.4].
static inline float leafThickness(float tag) {
    if (tag <= 0.004f) return 1.0f;
    return mix(0.6f, 1.4f, saturate((tag - 0.05f) / (kLeafThicknessCodeMax - 0.05f)));
}

/// τ — the leaf's diffuse transmittance (the fraction of irradiance on the far face that leaves
/// the near face), from its reflectance colour `albedo`, its relative thickness `d` and the τ/ρ
/// ratio at the pigment peak. Never more than `ratio × albedo`; neutral albedo ⇒ `ratio × albedo`
/// (a white sheet has no pigment to saturate through), so this IS also the thin-sheet model.
static inline float3 leafTransmittance(float3 albedo, float d, float ratio) {
    float m = max(max(albedo.r, albedo.g), max(albedo.b, 1e-4f));
    float3 aN = saturate(albedo / m);
    return ratio * albedo * pow(aN, float3(0.5f * d)) * (2.0f / (1.0f + d));
}

/// The path lane's thin sheet: the same pigment model at the reference thickness.
static inline float3 thinSheetTransmittance(float3 albedo, float ratio) {
    return leafTransmittance(albedo, 1.0f, ratio);
}

/// Radiance leaving the near face toward `V` from a sun of irradiance-colour `sunColor` behind the
/// leaf (direction to the sun `Ld`, near-face normal `N` facing the viewer), shadowed by
/// `visibility`. Lambert + the normalised forward lobe; 0 when the sun is on the viewer's side.
static inline float3 leafSunTransmission(float3 N, float3 V, float3 Ld, float3 sunColor,
                                         float visibility, float3 tau) {
    float back = saturate(dot(-N, Ld));
    if (back <= 0.0f || visibility <= 0.0f) return float3(0.0f);
    float through = pow(saturate(dot(V, -Ld)), kLeafForwardPower);
    float shape = (1.0f - kLeafForwardShare) + kLeafForwardShare * 0.5f * (kLeafForwardPower + 1.0f) * through;
    return tau * (1.0f / M_PI_F) * sunColor * (back * visibility * shape);
}

/// Daydream DH-2134 — the share of the sky a leaf at `P` keeps over the hemisphere round `N`, past the other leaves of its
/// own crown. A crown is an ellipsoid of leaves of one density, so light over a path s through it keeps e^(-density s):
/// three directions 45 degrees off `N`, each to where it leaves the crown. `crowns[0].x` = how many (.y .z .w: `bindLeafCrowns`); crown i =
/// [2 + 2i] centre, density (1/m) and [3 + 2i] radii (across, up), colour. 1 outside every crown.
static inline float leafCrownOpenness(constant float4* crowns, thread int& own, float3 P, float3 N) {
    int n = int(crowns[0].x);
    if (own == -2) {   // the crown it hangs in: the one it is deepest inside, a little past the edge included
        own = -1; float best = crowns[0].z;
        for (int i = 0; i < n; ++i) {
            float3 q = (P - crowns[2 + 2 * i].xyz) / crowns[3 + 2 * i].xyx;
            float d = dot(q, q);
            if (d < best) { best = d; own = i; }
        }
    }
    if (own < 0) return 1.0f;
    float4 c = crowns[2 + 2 * own];
    float3 inv = 1.0f / crowns[3 + 2 * own].xyx;
    float3 q = (P - c.xyz) * inv;
    float3 up = abs(N.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 T = normalize(cross(up, N)), B = cross(N, T);
    float sum = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float a = 2.0943951f * float(k) + 1.5707963f;
        float3 w = (0.70710678f * (N + cos(a) * T + sin(a) * B)) * inv;
        float A = dot(w, w), H = dot(q, w), C = dot(q, q) - 1.0f;
        float disc = H * H - A * C;
        float s = disc > 0.0f ? max((-H + sqrt(disc)) / A, 0.0f) - (C > 0.0f ? max((-H - sqrt(disc)) / A, 0.0f) : 0.0f) : 0.0f;
        sum += exp(-c.w * s - crowns[0].y);
    }
    return sum * (1.0f / 3.0f);
}

/// Daydream DH-2136 — what a reflection out of doors meets past the house: the tree crowns above, and the yard's upright
/// walls (fences, hedges) behind them in `crowns` ([1].x = how many; wall i = ends (x, z, x, z) and foot, top, share it
/// covers, colour). rgb = their colour by the share of the lobe that meets them, a = the share that still reaches the
/// sky. `spread` = the lobe's half width (tangent). Lit evenly by the caller; nothing here casts a ray at a triangle.
static inline float4 yardReflection(constant float4* crowns, float3 P, float3 R, float spread) {
    float open = 1.0f;
    float3 met = float3(0.0f);
    int n = int(crowns[0].x), walls = int(crowns[1].x);
    constant float4* w = crowns + 2 + 2 * n;
    for (int i = 0; i < walls; ++i) {   // walls first: the low angles are theirs, and they stand before the trees' crowns
        float4 e = w[2 * i], s = w[2 * i + 1];
        float2 d = e.zw - e.xy, a = e.xy - P.xz;
        float k = R.x * d.y - R.z * d.x;
        if (abs(k) < 1e-5f) continue;
        float t = (a.x * d.y - a.y * d.x) / k, u = (a.x * R.z - a.y * R.x) / k;
        if (t <= 0.05f) continue;
        float soft = max(t * spread, 0.02f), len = length(d), along = u * len, y = P.y + t * R.y;
        float c = smoothstep(-soft, soft, along) * smoothstep(-soft, soft, len - along) * smoothstep(-soft, soft, s.y - y)
                * smoothstep(-soft, soft, y - s.x + 2.0f * soft) * s.z;
        met += unpack_unorm4x8_to_float(as_type<uint>(s.w)).rgb * (open * c);
        open *= 1.0f - c;
        if (open < 0.02f) return float4(met, 0.0f);
    }
    for (int i = 0; i < n; ++i) {
        float4 c = crowns[2 + 2 * i], r = crowns[3 + 2 * i];
        float3 inv = 1.0f / r.xyx, q = (P - c.xyz) * inv, v = R * inv;
        float A = dot(v, v), H = dot(q, v), disc = H * H - A * (dot(q, q) - 1.0f);
        if (disc <= 0.0f) continue;
        float root = sqrt(disc), s = max((-H + root) / A, 0.0f) - max((-H - root) / A, 0.0f);
        float k = 1.0f - exp(-c.w * s);
        met += unpack_unorm4x8_to_float(as_type<uint>(r.z)).rgb * (open * k);
        open *= 1.0f - k;
    }
    return float4(met, open);
}

/// Daydream DH-2050 — a leaf's shading normal, turned to the viewer: the face that is SEEN reflects, the other lets light
/// through. The G-buffer flips a normal by which way its triangle is wound, but a tree's leaves carry one leaned out of
/// the crown, free of the card's own plane, so that test turned about half of them AWAY (47 % of a courtyard's leaf
/// pixels): their two faces swapped, and their reflectance read at N·V = 0, five times too strong.
/// `toCamera` need not be unit length. Only a leaf whose tag carries a thickness; grass and legacy cards are untouched.
static inline float3 leafNormalToViewer(float3 N, float tag, float3 toCamera) {
    return tag > kLeafPhysicalTagMin && tag < 0.5f && dot(N, toCamera) < 0.0f ? -N : N;
}

/// …and the roughness of its gloss. That normal is the clump's, not the card's (their cosine averages 0.4 on a maple), so
/// the real faces are spread round it nearly evenly and a lobe of the blade's own width lit whole clumps as one shiny
/// ball. The spread IS the lobe: the widest one.
static inline float leafGlossRoughness(float roughness, float tag) {
    return tag > kLeafPhysicalTagMin && tag < 0.5f ? 1.0f : roughness;
}

/// Daydream DH-2049 — a leaf pixel whose far face the export's path lane traces: physical-leaf tag, ratio on.
static inline bool leafFarFaceTraced(float tag, float ratio) {
    return ratio > 0.0f && tag > kLeafPhysicalTagMin && tag < 0.5f;
}
/// DH-1539 — how far past a thin translucent sheet (a curtain's two-skin shell is ≤ 6 mm) its far face's light is looked up.
constant float kThinSheetThroughMetres = 0.03;
/// Daydream DH-2110 — a thin-sheet pixel (the material's own `translucency`, untinted) whose far face the export's path lane
/// traces, as a leaf's: so a curtain's folds hide the window from one another and pass its light between them. Not a sheet
/// that glows itself, nor a tinted one: a lit globe's and a lamp shade's far face is lit by the lamp inside.
static inline bool thinSheetFarTraced(float tag, bool trans, float weight, bool tinted, float3 emission, bool on) {
    return on && trans && !tinted && weight > 0.001f && tag >= 1.0f && all(emission <= float3(0.0f));
}
/// Its GI samples alternate faces (`sampleIndex` + a per-pixel offset), and each face walks its own low-discrepancy
/// sequence at `sampleIndex / 2` — every other point of ONE sequence covers half of the hemisphere.
static inline bool leafSampleIsFar(uint sampleIndex, uint2 gid) { return ((sampleIndex + gid.x + gid.y) & 1u) != 0u; }

/// The path lane's thin-transmission lane: `RTInstanceData.nrm2.w` = 1 + ratio when the row has no
/// clearcoat (a coat row is negative, an untouched row 0). Returns the τ/ρ ratio, 0 for none.
static inline float thinSheetRatioFromLane(float w) {
    return w >= 1.0f ? min(w - 1.0f, 1.0f) : 0.0f;
}

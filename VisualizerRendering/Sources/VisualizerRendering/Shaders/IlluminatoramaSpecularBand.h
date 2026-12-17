// IlluminatoramaSpecularBand.h — the roughness ramp that hands a reflection from the outdoor cube to the
// room's own light, and how a MINIFIED roughness texel keeps its real share of it (Daydream DH-1946).
//
// The lighting kernel replaces the prefiltered (outdoor) cube with the interior band along the reflection
// by `illumiSpecBandWeight(roughness)` — 0 below 0.05 (mirrors keep the cube and the traced reflection),
// 1 above 0.30. That ramp is far from linear in roughness, and a texture mip averages roughness
// LINEARLY: a gloss tile (body 0.10 → weight 0.10) with 15 % grout (0.85 → weight 1) averages to
// roughness 0.21 → weight 0.72, where its texels really average to 0.24.
//
// So a roughness slice carries the WEIGHT too (blue, written by the atlas from the roughness in green,
// `IlluminatoramaTextureAtlas.SliceRole.roughness`, slice mean .w = 2); mips average the weight exactly.
// The G-buffer passes that share to the lighting kernel SEPARATELY from the roughness, in the top byte
// of the material-layer word (IlluminatoramaMaterialLayers.h) — the roughness itself stays the plain
// average, so the lobe keeps its width. (Folding the share into one roughness was built and measured: a
// half-grout pixel then reflected like gloss over its whole footprint; wall tile read 1.5× the truth.)
//
// The SECOND non-linearity is the split-sum DFG: at a grazing view (N·V 0.06, a floor 25 m out) a 0.10
// body reflects 0.62 of the environment and 0.85 grout 0.05, so their texel mean is 0.49 — but the DFG
// of their AVERAGED roughness (0.27) is 0.30. So the slice also carries, in red, `h(r) = 1 / (1 + (r/c)²)`
// — the grazing DFG's shape in roughness (fitted to 1 % RMS at N·V 0.06–0.1) — which the mips average
// like any channel, and the G-buffer writes the roughness whose h is that average
// (`illumiRoughnessFromDFGShape`): the roughness whose reflectance the texels really have. It is NOT
// saturating (unlike the band ramp), so a half-grout pixel lands between body and grout, not on gloss.
//
// And the two are CORRELATED: the grout takes the band but reflects little, the body reflects much and
// keeps the cube. So blue carries weight × h, and the pixel's band share is blue / red — each texel's
// share weighted by what it reflects (`illumiBandShareFromSlice`). The plain mean share, multiplied by
// the reflectance of the matched roughness, put a bright band on a gloss wall tile 1.55× the truth.
//
// Keep `kSpecBandRoughLo/Hi` and `kSpecDFGShapeC` in step with `IlluminatoramaSpecularBand.roughLo/Hi` (Swift) — the atlas
// bakes with those, and `IlluminatoramaSpecularBandTests` fails when the two disagree.
#pragma once
#include <metal_stdlib>
using namespace metal;

constant float kSpecBandRoughLo = 0.05f;
constant float kSpecBandRoughHi = 0.30f;

constant float kSpecDFGShapeC = 0.24f;

/// The roughness whose DFG shape `h(r) = 1 / (1 + (r/c)²)` is `h` (the filtered red of a roughness slice).
static inline float illumiRoughnessFromDFGShape(float h) {
    h = clamp(h, 1e-3f, 1.0f);
    return saturate(kSpecDFGShapeC * sqrt(1.0f / h - 1.0f));
}

/// The reflectance-weighted band share of a filtered roughness-slice texel (red = h, blue = weight × h).
static inline float illumiBandShareFromSlice(float h, float wh) {
    return saturate(wh / max(h, 1.0f / 255.0f));
}

/// Share of a reflection the interior band takes over at `roughness`.
static inline float illumiSpecBandWeight(float roughness) {
    return smoothstep(kSpecBandRoughLo, kSpecBandRoughHi, roughness);
}

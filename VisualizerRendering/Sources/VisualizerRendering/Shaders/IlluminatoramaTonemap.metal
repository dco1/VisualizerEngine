// ── ILLUMINATORAMA — EXPOSURE AND TONEMAP ───────────────────────────────────
//
// Auto-exposure estimation and the final tonemap/grade fragment: ACES, white
// balance, tone curve, film LUT, grain and lens FX.

#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
using namespace metal;

// ── Auto-exposure (Phase 4.21) ───────────────────────────────────────────────
//
// One threadgroup of 256 threads scans the HDR target on a stride pattern
// (every ~8th pixel in each axis), accumulates log-luminance into shared
// memory, threadgroup-reduces, and EMAs the result into a tiny shared
// MTLBuffer the tonemap then reads its `exposure` from. The whole loop is
// GPU-only — no `getBytes`, no `waitUntilCompleted`, no CPU↔GPU sync. The
// EMA absorbs noise so a single bright pixel doesn't make the scene darken
// for a frame; the smoothing constant adapts to the per-frame `dt` the
// host hands in.
//
// Why log-luminance: the human visual system responds to log brightness,
// not linear, and so do every published auto-exposure paper (Reinhard 2002
// onwards). Averaging in log space then exponentiating gives the geometric
// mean, which is a much better "what brightness is this scene" signal
// than the arithmetic mean (which gets pulled to the sky's blown-out
// highlights). Result: outdoor scenes with a bright sky don't crush
// midtones; indoor scenes don't overbrighten because the ceiling lights
// average a few stops above the rest of the room.
//
// Buffer layout (4 floats, see ExposureState struct below):
//   [0] previous-frame target log-luminance (kernel writes here, kept
//       between frames so the EMA has a reference)
//   [1] previous-frame smoothed exposure (the value the tonemap reads)
//   [2] target log-luminance just-computed this frame (debug + diagnostic)
//   [3] per-frame dt the host hands in (controls EMA speed)

struct ExposureState {
    float prevTargetLogLum;
    float smoothedExposure;
    float newTargetLogLum;  // written each frame, surfaced for diagnostics
    float deltaTime;        // host-driven, in seconds
};

// Single threadgroup, 256 threads. Each thread strides across the image
// reading every Nth pixel, accumulates log-luminance into a per-thread
// local sum, then threadgroup-reduces via shared memory.
//
// Sample density: ~32 samples per thread × 256 threads = ~8K samples.
// For a 1920×1080 image that's 1 in ~250 pixels — plenty for a stable
// luminance estimate that doesn't trigger on outlier bright pixels.

// ── DH-0655 — the luminance HISTOGRAM and percentile metering ─────────────────
//
// The mean below answers "how bright is this scene", never "will anything clip", and a
// percentile needs a distribution the reduction never had. So: 64 bins over the kernel's own
// [−8, +8] log2 clamp (0.25 EV a bin), filled from the SAME cached samples the mean averages —
// mean and percentile then describe one population, so the two are directly comparable.
// Threadgroup atomics: 8 K increments over 64 bins is nothing, and it needs no 32 KB per-thread
// scratch. Built only when the instrument or percentile metering asks (a uniform, so every
// thread takes the same barriers); both default OFF, which leaves the shipped meter untouched.
constant uint  kExposureHistBins  = 64;
constant float kExposureHistMinLL = -8.0;
constant float kExposureHistBinEV = 0.25;

/// The log-luminance below which `pct` of the samples lie, linearly interpolated inside the
/// bin that crosses it. Runs on one thread over the reduced counts.
static inline float exposureHistPercentile(threadgroup atomic_uint* hist, uint total, float pct) {
    float want = clamp(pct, 0.0, 1.0) * float(total);
    float run = 0.0;
    for (uint b = 0; b < kExposureHistBins; ++b) {
        float c = float(atomic_load_explicit(&hist[b], memory_order_relaxed));
        if (run + c >= want && c > 0.0) {
            float f = (want - run) / c;
            return kExposureHistMinLL + (float(b) + f) * kExposureHistBinEV;
        }
        run += c;
    }
    return kExposureHistMinLL + float(kExposureHistBins) * kExposureHistBinEV;
}

kernel void illumi_exposure_estimate(
    texture2d<half, access::sample> inHDR     [[texture(0)]],
    device ExposureState&           state     [[buffer(0)]],
    constant uint2&                 imgSize   [[buffer(1)]],
    constant float4&                params    [[buffer(2)]],  // x=targetEV, y=halfLife, z=maxBoost, w=minBoost
    constant float4&                params2   [[buffer(3)]],  // x=highlightProtection, y=highlightEV, z=histogram instrument ON, w=HDR pre-exposure (0 ⇒ none)
    constant float4&                params3   [[buffer(4)]],  // x=metering (0 mean, 1 percentile), y=key pct, z=guard pct (0 off), w=guard EV
    device float*                   histOut   [[buffer(5)]],  // kExposureHistBins counts + total, p50, p95, p99, mean, key
    threadgroup float*              sharedAcc [[threadgroup(0)]],
    threadgroup uint*               sharedCnt [[threadgroup(1)]],
    threadgroup atomic_uint*        hist      [[threadgroup(2)]],
    uint                            tid       [[thread_position_in_threadgroup]],
    uint                            tgSize    [[threads_per_threadgroup]]
) {
    constexpr sampler s(filter::linear,
                        address::clamp_to_edge,
                        coord::normalized);

    // Each thread strides through the image. Total samples per thread
    // is bounded so big images don't slow us down quadratically. Sample
    // log-luminance only when it's finite and above a floor — very dark
    // pixels (< -8 EV ≈ 0.004 linear) get clamped to the floor so a
    // few opaque black pixels don't drag the average into deep shadow.
    float thisAcc = 0.0;
    uint  thisCnt = 0;
    // Phase S5 — the highlight pass re-walks these same samples once the mean is
    // known, so keep them rather than re-sampling the texture a second time.
    float thisLL[32];
    uint  thisKept = 0;
    const float minLogLum = -8.0;   // ~0.004 linear
    const float maxLogLum =  8.0;   // ~3000 linear (no over-bright HDR)
    const uint samplesPerThread = 32;
    // Stride pattern: tid handles a regular grid across the image. We
    // pick samples by interpreting `tid + k*tgSize` as a 1D index over
    // a coarse (W/8 × H/8) grid — 8x downsample, then 32 such samples
    // per thread covers ~half of the coarse grid every frame.
    uint coarseW = max(1u, imgSize.x / 8u);
    uint coarseH = max(1u, imgSize.y / 8u);
    uint coarseN = coarseW * coarseH;
    for (uint k = 0; k < samplesPerThread; ++k) {
        uint idx = (tid + k * tgSize) % coarseN;
        uint cx = idx % coarseW;
        uint cy = idx / coarseW;
        // Sample at the centre of the coarse cell, in normalised UV
        // so the kernel doesn't have to know whether HDR is at the
        // internal or output resolution.
        float2 uv = (float2(cx, cy) + 0.5) / float2(coarseW, coarseH);
        float3 rgb = float3(inHDR.sample(s, uv).rgb);
        // Phase 4.30 — metering brightness that accounts for the MAX channel,
        // not just Rec.709 luminance. Pure luma badly under-weights saturated
        // colours (a clipping-bright red reads as only 0.21·R of luma), so a
        // red-dominated scene (Pizza's warm oven IBL × red sauce) metered as
        // "dark" and auto-exposure pushed it brighter — driving the red
        // channel past 1 into a flat clip, and washing the whole frame. Take
        // the larger of luma and half the max channel: a saturated bright
        // channel now lifts the metered brightness (→ less boost, no clip),
        // while a genuinely dark scene (low max channel too) still boosts.
        float lum  = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        float maxc = max(rgb.r, max(rgb.g, rgb.b));
        lum = max(lum, 0.5 * maxc);
        // HDR pre-exposure (`hdrPreExposure`, VZ-0170): the host scaled the frame by K, so the
        // meter reads the UNSCALED level — its clamps, target and bounds keep their meaning.
        // 0 (the default) ⇒ the branch never runs ⇒ bit-identical.
        if (params2.w > 0.0) lum /= params2.w;
        if (isfinite(lum) && lum > 0.0) {
            float ll = log2(lum);
            ll = clamp(ll, minLogLum, maxLogLum);
            thisAcc += ll;
            thisCnt += 1u;
            thisLL[thisKept++] = ll;
        }
    }
    sharedAcc[tid] = thisAcc;
    sharedCnt[tid] = thisCnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tree reduction in shared memory.
    for (uint stride = tgSize / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sharedAcc[tid] += sharedAcc[tid + stride];
            sharedCnt[tid] += sharedCnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Highlight-protecting meter (opt-in; `params2.x` 0 ⇒ never runs) ──────
    //
    // The mean above is a GEOMETRIC mean of the whole frame, which is the right
    // "how bright is this scene" signal and the wrong "will anything clip" signal.
    // A doll's-house cutaway is half shaded interior: the mean sits low, exposure
    // pumps to lift it, and the sunlit exterior — several stops above the mean —
    // is pushed past the shoulder into flat white. Metering the mean alone cannot
    // see that, because the pixels it blows are exactly the ones it averaged away.
    //
    // So: take a second statistic — the mean log-luminance of the samples ABOVE
    // the frame mean, i.e. the upper half — and cap the exposure so THAT lands at
    // `highlightEV` rather than wherever the mean-based answer puts it. The cap is
    // a `min`, never a boost: it can only ever pull a frame back from clipping, so
    // a scene with no bright half is untouched.
    //
    // Upper-half mean rather than a true p99: the reduction is already here, one
    // more pass over the SAME 32 cached samples costs no texture reads, and a
    // percentile would need a sort or a histogram. The upper half is also the more
    // stable signal frame to frame — a p99 chases single specular pixels.
    // Every thread derives the mean from the ALREADY-REDUCED shared slots rather
    // than one thread broadcasting through a new threadgroup variable: same value,
    // no second barrier, and no uninitialised-read for the compiler to flag. The
    // whole-image-black fallback lives here so the highlight pass below and the
    // EMA at the bottom agree on what "the frame mean" was.
    float frameMean = (sharedCnt[0] > 0u)
                    ? (sharedAcc[0] / float(sharedCnt[0]))
                    : state.prevTargetLogLum;
    // The sample total, read with the mean — the highlight pass below reuses `sharedCnt`.
    const uint sharedCntTotal = sharedCnt[0];

    const bool percentileMeter = params3.x > 0.5;
    const bool histogramOn = percentileMeter || params2.z > 0.5;
    if (histogramOn) {
        for (uint b = tid; b < kExposureHistBins; b += tgSize) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < thisKept; ++k) {
            uint b = uint(clamp((thisLL[k] - kExposureHistMinLL) / kExposureHistBinEV,
                                0.0, float(kExposureHistBins - 1)));
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float hiAcc = 0.0;
    uint  hiCnt = 0u;
    if (params2.x > 0.0) {
        for (uint k = 0; k < thisKept; ++k) {
            if (thisLL[k] > frameMean) { hiAcc += thisLL[k]; hiCnt += 1u; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sharedAcc[tid] = hiAcc;
    sharedCnt[tid] = hiCnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tgSize / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sharedAcc[tid] += sharedAcc[tid + stride];
            sharedCnt[tid] += sharedCnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint  hiN    = sharedCnt[0];
        float hiMean = (hiN > 0u) ? (sharedAcc[0] / float(hiN)) : frameMean;
        // `frameMean` already carries the whole-image-black fallback (it resolves
        // to `state.prevTargetLogLum` when no sample landed in the valid range),
        // because the highlight pass has to see the same number the mean pass did.
        float target = frameMean;
        float guardLL = 0.0;
        if (histogramOn) {
            uint total = sharedCntTotal;
            float key = exposureHistPercentile(hist, total, params3.y);
            if (percentileMeter && total > 0u) {
                target = key;
                if (params3.z > 0.0) guardLL = exposureHistPercentile(hist, total, params3.z);
            }
            for (uint b = 0; b < kExposureHistBins; ++b) {
                histOut[b] = float(atomic_load_explicit(&hist[b], memory_order_relaxed));
            }
            histOut[kExposureHistBins + 0] = float(total);
            histOut[kExposureHistBins + 1] = exposureHistPercentile(hist, total, 0.50);
            histOut[kExposureHistBins + 2] = exposureHistPercentile(hist, total, 0.95);
            histOut[kExposureHistBins + 3] = exposureHistPercentile(hist, total, 0.99);
            histOut[kExposureHistBins + 4] = frameMean;
            histOut[kExposureHistBins + 5] = key;
        }
        // Auto-exposure: we want the target luminance to land at
        // `2^targetEV`. So the exposure scalar is `2^(targetEV - target)`.
        // Negative target log lum (scene is dim) → positive exposure
        // boost. Positive target (scene is bright) → exposure compression.
        float targetEV = params.x;
        float wantedExposure = exp2(targetEV - target);
        // Highlight cap. `protect` 0 ⇒ `mix(w, w, 0)` ⇒ bit-identical to the
        // mean-only answer, so this is an exact no-op for every non-opting scene.
        float protect = clamp(params2.x, 0.0, 1.0);
        if (protect > 0.0) {
            float hiWanted = exp2(params2.y - hiMean);
            wantedExposure = mix(wantedExposure, min(wantedExposure, hiWanted), protect);
        }
        // Percentile highlight GUARD: cap exposure so the guard percentile lands at `guardEV`.
        // A `min`, never a boost — like the upper-half cap above.
        if (percentileMeter && params3.z > 0.0 && sharedCntTotal > 0u) {
            wantedExposure = min(wantedExposure, exp2(params3.w - guardLL));
        }
        // EMA toward `wantedExposure` with a half-life set by
        // `params.y` seconds. Convert half-life + dt into a per-frame
        // mix factor: `alpha = 1 - 2^(-dt / halfLife)`.
        float halfLife = max(params.y, 1.0 / 60.0);
        float dt = max(state.deltaTime, 1.0 / 240.0);
        float alpha = 1.0 - exp2(-dt / halfLife);
        float prev = state.smoothedExposure;
        // Clamp via the host-provided min/max boost — for dark scenes
        // we don't want auto-exposure to fabricate light into mid-grey
        // (Eggs, FloatingFlowers+ overshoot at 4-6×), and for bright
        // scenes we don't want it to crush below a sensible floor.
        // Defaults (host-side) are ~3× max boost / 0.25× min — that
        // gives ±1.5 stops of headroom, which is the SCN feel.
        float maxBoost = max(params.z, 0.05);
        float minBoost = max(params.w, 0.01);
        wantedExposure = clamp(wantedExposure, minBoost, maxBoost);
        float next = mix(prev, wantedExposure, alpha);
        state.smoothedExposure   = next;
        state.prevTargetLogLum   = target;
        state.newTargetLogLum    = target;
    }
}

// ── Tonemap + composite ──────────────────────────────────────────────────────
//
// ACES filmic curve (Krzysztof Narkowicz's approximation). Reads HDR + bloom,
// applies exposure, ACES-tonemaps, gamma-encodes, writes final LDR.

static inline float3 aces(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// ── The display transform is a CHOICE now (DH-0881) ──────────────────────────
//
// `aces()` above is Narkowicz's fitted RRT+ODT curve applied PER CHANNEL to whatever
// primaries the render is already in — Rec.709/sRGB. There is no AP0/AP1 transform anywhere
// in this file, which makes it ACES in name only, and the consequence is not subtle: a
// per-channel curve desaturates by driving the dominant channel into its shoulder FIRST, so
// hue rotates as intensity rises. Saturated blue goes purple, a hot red goes orange, a bright
// green goes yellow. It is a large part of what makes a render read as CG rather than as a
// photograph, and three knobs downstream (`tonemapSaturation`, `highlightChromaRolloff`, the
// split tone) exist mostly to pay for it.
//
// Two alternatives, selected by `frame.displayTransform`. 0 is the shipped curve and is
// byte-identical, so nothing moves until a host asks.

// Rec.709/sRGB (D65) ⇄ ACEScg AP1. Metal's float3x3 takes COLUMNS.
constant float3x3 kSRGBtoAP1 = float3x3(float3(0.6131, 0.0702, 0.0206),
                                        float3(0.3395, 0.9164, 0.1096),
                                        float3(0.0474, 0.0134, 0.8698));
constant float3x3 kAP1toSRGB = float3x3(float3( 1.7050, -0.1302, -0.0240),
                                        float3(-0.6217,  1.1408, -0.1290),
                                        float3(-0.0832, -0.0106,  1.1529));

/// **1 — the AP1 sandwich. MEASURED, THIS DOES NOT WORK — kept as a recorded negative.**
///
/// The idea is the obvious minimal fix: evaluate the same fitted curve in ACEScg instead of
/// Rec.709, so its per-channel clipping happens in a wide gamut and a colour cannot have one
/// 709 channel slammed into the shoulder alone. On the fixture house it made the artefact
/// WORSE — hue rotation over +2 stops went 2.48° → 3.45°, with chroma down too (0.53 → 0.43).
///
/// Why, as far as the measurement shows: `aces()` ends in a `saturate`, and `kAP1toSRGB` has
/// large negative off-diagonal terms, so the round trip lands a great many pixels outside
/// [0,1] in sRGB and the final clamp is itself a per-channel clip — the very thing the
/// sandwich was supposed to avoid, just moved one step later. A real ACES pipeline avoids it
/// with a gamut compression before the inverse matrix, which this is not.
///
/// It stays in the switch, and the gate keeps printing its number, so the next person to have
/// this idea finds the result instead of re-deriving it. Use `agx` for the actual fix.
static inline float3 acesAP1(float3 x) {
    return saturate(kAP1toSRGB * aces(kSRGBtoAP1 * max(x, 0.0)));
}

// AgX (Troy Sobotka's transform, in the form Blender ships). The published inset/outset
// matrices — rows as documented, transposed here into Metal's column order.
constant float3x3 kAgXInset  = float3x3(float3(0.8424790622530940, 0.0423282422610123, 0.0423756549057051),
                                        float3(0.0784335999999992, 0.8784686364697720, 0.0784336000000000),
                                        float3(0.0792237451477643, 0.0791661274605434, 0.8791429737931040));
constant float3x3 kAgXOutset = float3x3(float3( 1.1968790051201738, -0.0528968517574562, -0.0529716355144438),
                                        float3(-0.0980208811401368,  1.1519031299041727, -0.0980434501171241),
                                        float3(-0.0990297440797205, -0.0989611768448433,  1.1510736726411610));

/// The published 6th-order polynomial fit of AgX's default contrast sigmoid.
static inline float3 agxContrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return  15.5    * x4 * x2
          - 40.14   * x4 * x
          + 31.96   * x4
          -  6.868  * x2 * x
          +  0.4298 * x2
          +  0.1191 * x
          -  0.00232;
}

/// **2 — AgX.** Two things make it hold up where a naive per-channel curve does not. An
/// INSET matrix desaturates before the curve, so no single channel is pushed into the
/// shoulder alone — that is the notorious blue-light case, where a saturated blue lamp turns
/// violet — and the matching outset restores the chroma afterwards. And the sigmoid acts on
/// log2 STOPS over a fixed latitude rather than on linear light, which is why its highlights
/// roll off like film rather than clamping. Blender moved to it for exactly these reasons.
///
/// Its sigmoid emits a display-encoded value, so the `pow(2.2)` at the end returns the chain
/// to the linear display-referred convention everything downstream here assumes.
static inline float3 agx(float3 v) {
    const float minEv = -12.47393, maxEv = 4.026069;
    v = kAgXInset * max(v, 0.0);
    v = clamp(log2(max(v, 1e-10)), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    v = agxContrast(saturate(v));
    // ── The 'punchy' look, and it is not optional ────────────────────────────────
    // The inset that buys AgX its hue stability also costs chroma: measured on the fixture
    // house, bare AgX came back at 0.317 mean saturation against the shipped curve's 0.526.
    // That is why Blender ships AgX WITH a look transform rather than bare, and its published
    // 'punchy' figures are these: slope 1, power 1.35, saturation 1.4, applied in the
    // sigmoid's own output domain (before the outset and the EOTF), so the contrast lift acts
    // on the curve's result rather than on linear light.
    {
        const float3 lw = float3(0.2126, 0.7152, 0.0722);
        v = pow(max(v, 0.0), float3(1.35));
        float luma = dot(v, lw);
        v = luma + 1.4 * (v - luma);
    }
    v = kAgXOutset * v;
    return saturate(pow(max(v, 0.0), float3(2.2)));
}

// `agx`, its curve and the look's power as one polynomial (Daydream DH-2161): two powers fewer, within 0.013 of a display code of `agx`
// everywhere. For the live view's pass alone; a still keeps the published form.
static inline float3 agxShort(float3 v) {
    const float minEv = -12.47393, maxEv = 4.026069;
    v = kAgXInset * max(v, 0.0);
    v = clamp(log2(max(v, 1e-10)), minEv, maxEv);
    float3 x = saturate((v - minEv) / (maxEv - minEv));
    v = max(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(float3(34.156967), x, float3(-195.10127)), x, float3(451.63873)), x, float3(-529.63715)), x, float3(332.68109)), x, float3(-120.39995)), x, float3(32.940887)), x, float3(-5.9100399)), x, float3(0.63798487)), x, float3(-0.009179363)), x, float3(1.1995145e-05)), 0.0);
    float luma = dot(v, float3(0.2126, 0.7152, 0.0722));
    v = kAgXOutset * (luma + 1.4 * (v - luma));
    return saturate(pow(max(v, 0.0), float3(2.2)));
}

/// AgX's sigmoid WITHOUT the 'punchy' look (Blender's bare AgX): the hue-stable toe's optional
/// level source (`displayParams.w`). Same inset, log latitude, contrast fit, outset and EOTF.
static inline float3 agxWithoutLook(float3 v) {
    const float minEv = -12.47393, maxEv = 4.026069;
    v = kAgXInset * max(v, 0.0);
    v = clamp(log2(max(v, 1e-10)), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    v = agxContrast(saturate(v));
    v = kAgXOutset * v;
    return saturate(pow(max(v, 0.0), float3(2.2)));
}

/// The exact sRGB OETF / EOTF pair — what the `.bgra8Unorm_srgb` store applies to the
/// linear value this pass writes. For a post-tonemap effect whose size must be judged in
/// the code values the viewer actually sees (the grain, the exact-sRGB dither).
static inline float3 illumiSRGBEncode(float3 lin) {
    float3 m = saturate(lin);
    return select(1.055 * pow(m, float3(1.0 / 2.4)) - 0.055, m * 12.92, m <= 0.0031308);
}
static inline float3 illumiSRGBDecode(float3 srgb) {
    return select(pow((srgb + 0.055) / 1.055, float3(2.4)), srgb / 12.92, srgb <= 0.04045);
}

/// The scene → display rendering this frame asked for. 0 keeps the shipped per-channel
/// Rec.709 curve exactly, so every existing baseline is untouched.
static inline float3 displayTransform(float3 scene, uint which) {
    switch (which) {
        case 1:  return acesAP1(scene);
        case 2:  return agx(scene);
        default: return aces(scene);
    }
}

// ── Hue-stable toe (opt-in: `IlluminatoramaRenderer.hueStableToe`, displayParams.yz) ─────────
//
// A per-channel tone curve maps each channel by its OWN level. In the shoulder that is the
// point (a hot colour rolls toward white); in the TOE it is a distortion: AgX's log-domain
// sigmoid and its 'punchy' power act like a ~2.3-power there, so a pixel several stops under
// mid-grey has every channel ratio raised to about that power — its minor channels crushed to
// 0, its hue pushed to the primary — and a post-tonemap saturation push multiplies it again.
// A night frame lifted by local adaptation lives exactly there: a lavender sky (linear 1 : 0.66
// : 1.63) printed near-pure violet (14, 2, 53).
//
// The toe below `lo` keeps the transform's result for the pixel's DOMINANT channel — its
// brightness, with AgX's own contrast, black level and look (a saturated red keeps the level
// AgX gives it, which is more than a grey of the same peak would get) — and restores the SCENE's
// linear channel ratios under it: out = x / max(x) · max(T(x)). Hue-preserving tone mapping by
// max-RGB ratio restoration; never out of gamut (every channel ≤ the peak), and a grey is the
// shipped transform exactly. Above `hi` the shipped transform; between, a smoothstep blend — the
// weight is returned so the caller fades the saturation push in with it.
static inline float hueStableToeWeight(float3 exposed, float lo, float hi) {
    float lum  = dot(exposed, float3(0.2126, 0.7152, 0.0722));
    float maxc = max(exposed.r, max(exposed.g, exposed.b));
    return smoothstep(lo, hi, max(lum, 0.5 * maxc));
}
static inline float3 hueStableDisplay(float3 exposed, float3 mapped) {
    float3 c = max(exposed, 0.0);
    float n = max(c.r, max(c.g, c.b));
    if (!(n > 0.0)) return float3(0.0);
    float t = max(mapped.r, max(mapped.g, mapped.b));
    return saturate(c * (t / n));
}

// ── Color-grade: white-balance gain from a Kelvin temperature ───────────────
// Maps a correlated colour temperature (~2000–10000 K) to a normalized linear
// RGB channel gain that, when MULTIPLIED into a neutral scene, warms it (HIGH K)
// or cools it (LOW K). 6500 K → (1,1,1) exactly (no-op default). We use a
// cheap polynomial approximation of the daylight locus' channel response
// rather than a full Planckian/CIE conversion — it only has to read tasteful
// across the slider, not be colorimetrically exact. Normalized so the green
// channel (and the luma) stays ≈1, i.e. the grade tints rather than dims.
static inline float3 whiteBalanceGain(float kelvin) {
    // Photo-tool convention (Lightroom / in-camera WB dial), NOT the physical
    // blackbody sign: HIGHER K warms the image, LOWER K cools it — the way every
    // WB-correction control a photographer knows runs (drag toward the low number
    // to cool, toward the high number to warm). 6500 K = D65 = no-op. A smooth,
    // monotonic curve in 1000s-of-K. See DH-0453.
    float t = (6500.0 - kelvin) / 6500.0;        // 0 at D65; ~+0.69 at 2000 K; ~-0.54 at 10000 K
    float r = 1.0 - 0.45 * t;                    // warmer (high K) → more red
    float b = 1.0 + 0.55 * t;                    // warmer (high K) → less blue
    float g = 1.0 - 0.04 * t * t;                // slight green dip away from D65
    float3 gain = float3(max(r, 0.0), max(g, 0.0), max(b, 0.0));
    // Renormalize to unit luma so the white-balance only shifts hue, not exposure.
    float lum = dot(gain, float3(0.2126, 0.7152, 0.0722));
    return (lum > 1e-4) ? gain / lum : float3(1.0);
}

// Green↔magenta tint on the [-1, 1] axis. tint > 0 pushes magenta (boost R+B,
// cut G); tint < 0 pushes green. Luma-preserving by construction (the green
// move is twice the magenta half-move). 0 = no-op.
static inline float3 tintGain(float tint) {
    float g = 1.0 - 0.20 * tint;                 // magenta (tint>0) cuts green
    float rb = 1.0 + 0.10 * tint;                // ...and lifts red+blue
    return float3(rb, g, rb);
}

// Tonemapped-domain tone curve. Operates on a 0..1 LDR colour:
//   • contrast pivots around mid-grey 0.18 (1.0 = no-op)
//   • shadows lifts (>1) / crushes (<1) the low-luma end (1.0 = no-op)
//   • highlights lifts/rolls the high-luma end (1.0 = no-op)
// Shadows/highlights are luma-weighted so mid-tones stay put and the two ends
// move independently. All three default to 1.0 → an exact no-op.
//
// CONTRAST IS A MID-TONE S-CURVE — slope k at the pivot, slope 1 at black and at white.
//
// It was first `(c − 0.18)·k + 0.18` then `max(·, 0)`, which sends every value below
// 0.18·(1 − 1/k) to EXACT black (k = 1.31 ⇒ ≈ sRGB 58/255): 70 % of the window-night hero went
// black under the AgX presets (DH-0890). A power law around the pivot fixed the clamp but not the
// shape: `p·(c/p)^k` stretches the EV distance below the pivot by k, so the deeper the shadow the
// harder it is pushed — 1.6 stops at display 0.01 for k = 1.39 — and dim scenes rendered two
// stops darker than the look they were matched to (DH-0891: realtor's p50 at −4 EV, 12.8 → 3.9).
//
// Now each side is the cubic Hermite g(x) = x + (k − 1)·x²·(x − 1) on its own normalised span:
// g(0) = 0, g(1) = 1, g′(1) = k (the mid-tone punch), g′(0) = 1 (the ends keep their own
// ratios — neither crushed nor lifted). Monotone for any k < 4. k = 1 is an exact no-op.
static inline float3 midtoneContrast(float3 x, float k) {
    return x + (k - 1.0) * x * x * (x - 1.0);
}
static inline float3 toneCurve(float3 c, float contrast, float shadows, float highlights) {
    const float pivot = 0.18;
    const float k = clamp(contrast, 0.0, 3.9);
    c = saturate(c);
    float3 lo = pivot * midtoneContrast(c / pivot, k);
    float3 hi = 1.0 - (1.0 - pivot) * midtoneContrast((1.0 - c) / (1.0 - pivot), k);
    c = select(hi, lo, c <= pivot);
    // Per-pixel luma drives the shadow/highlight weights.
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    // Smooth low/high masks: shadowW ≈ 1 in blacks → 0 by mid; highW the inverse.
    float shadowW = 1.0 - smoothstep(0.0, 0.5, lum);
    float highW   = smoothstep(0.5, 1.0, lum);
    // Multiplicative lift/crush — keeps hue, scales magnitude per region.
    float scale = mix(1.0, shadows, shadowW) * mix(1.0, highlights, highW);
    return max(c * scale, 0.0);
}

// SSAA downsample. The HDR + bloom textures are sized to the INTERNAL
// resolution (output × `internalRenderScale`); this kernel dispatches over
// the OUTPUT resolution and runs a 4-tap bilinear-hardware downsample per
// output pixel. Each bilinear tap is a "free" 2×2 input-texel average
// thanks to `filter::linear`; placing the 4 taps at ±0.5 input-texel
// offsets around the output pixel's centre covers a 3×3 input-texel
// footprint with a smooth, ringing-free tent kernel — exactly the shape
// you want for 1.5× downscale.
//
// ⚠ Measured on the CPU mirror (Daydream DH-1365, `ReconstructionFilterTests`), the shape is
// NOT the same at every scale: at exactly 2.0× the taps land on texel centres and the reduction
// is a 2 × 2 BOX; at 1.0× they land on texel CORNERS and the four together are a 3 × 3
// [1 2 1]⊗[1 2 1]/16 tent — a blur (MTF 0.02 at 0.45 cycles/px), not the single bilinear read
// this comment used to promise; at a fractional scale (1.5, ~1.6–1.78 on a 4K export) the taps
// walk across the texel grid and the kernel changes per output pixel (a 5–7 % fixed pattern on
// fine detail). The declared kernels below (`taaJitterDelta.z > 0`) are phase-exact at any scale.
// Phase 4.28 — the tonemap is a RENDER PASS (fullscreen triangle + fragment),
// not a compute kernel. The output texture is sampled by SceneKit as
// `background.contents` on its OWN command queue; a compute `texture.write`
// to a `.private` texture is not reliably made visible to that cross-queue
// read without a CPU completion wait (which would stall the overlay's main-
// thread tick). A render pass with `storeAction = .store` resolves/stores the
// attachment at end-of-pass, which IS visible to the subsequent SceneKit
// sample — same mechanism the (working) `blankSky` clear relies on. The
// tonemap math is unchanged; only the dispatch shape moved from grid threads
// to a fragment over the output attachment.

struct TonemapVSOut {
    float4 position [[position]];
    float2 uv;
};

vertex TonemapVSOut illumi_tonemap_vs(uint vid [[vertex_id]]) {
    // Oversized fullscreen triangle covering the viewport in one primitive:
    // verts (0,0)->(-1,-1 NDC), (2,0)->(3,-1), (0,2)->(-1,3). The UV is in
    // [0,1] across the screen (y flipped so v=0 is the top, matching the
    // texture sampling the compute path used).
    float2 p = float2(float((vid << 1) & 2), float(vid & 2));
    TonemapVSOut o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}

// ── Diagram look: flat fills + screen-space outlines ─────────────────────────
//
// Turns the G-buffer into an architectural drawing: flat albedo fills shaded only
// by orientation, with ink lines along depth and normal discontinuities. It reads
// the SAME three G-buffer textures the debug-view readouts already bind (albedo,
// oct-normal, depth), so the whole look costs one branch in this fragment — no
// extra pass, no extra attachment, no second forward path.
//
// Two deliberate choices, both about what a drawing is NOT:
//
//   • The fill ignores every light in the scene. A drawing's tone comes from which
//     way a face points, not from where a lamp is — so a fixed "paper light"
//     direction gives the three face families of an axonometric (top / left-facing
//     / right-facing) three distinct tones that hold still as the sun moves.
//
//   • Edges are found from the SECOND difference of linear view depth, not the
//     first. A first difference is large wherever a surface is merely oblique, so
//     a floor seen at a grazing angle inks over solid black; the second difference
//     is ~0 across any flat plane at ANY slope and spikes only where the surface
//     actually breaks — which is the definition of the line we want.
//
// Depth is linearised through `frame.invProjection`, so this is correct under both
// projections; nothing here assumes a perspective frustum.
struct IllumiDiagramTap { float z; float3 n; };

/// One cross-tap: linear view-space depth (positive metres from the eye plane) plus
/// the world normal, at a pixel offset from `uv`. Sky taps read back at ~zFar, which
/// is what makes the building's silhouette against open sky the strongest edge in
/// the frame — no separate sky mask needed.
static inline IllumiDiagramTap illumiDiagramTap(float2 uv, float2 offsetPx,
                                                float2 gSize, float2 dSize,
                                                constant FrameUniforms& frame,
                                                texture2d<half, access::read> gNormalRgh,
                                                depth2d<float,  access::read> gDepth)
{
    float2 tuv = clamp(uv + offsetPx / dSize, 0.0, 0.99999);
    float  d   = gDepth.read(uint2(tuv * dSize));
    float2 ndc = float2(tuv.x * 2.0 - 1.0, 1.0 - tuv.y * 2.0);
    IllumiDiagramTap t;
    t.z = abs(viewPosFromDepth(ndc, d, frame.invProjection).z);
    t.n = octDecode(float2(gNormalRgh.read(uint2(tuv * gSize)).rg));
    return t;
}

static inline float3 illumiDiagramColor(float2 uv,
                                        constant FrameUniforms& frame,
                                        texture2d<half, access::read> gAlbedoMet,
                                        texture2d<half, access::read> gNormalRgh,
                                        depth2d<float,  access::read> gDepth)
{
    float2 gSize = float2(gAlbedoMet.get_width(), gAlbedoMet.get_height());
    float2 dSize = float2(gDepth.get_width(), gDepth.get_height());

    // Sampling the depth texture at a pixel OFFSET means working in its texel grid;
    // `thickness` is specified in output pixels, which is the same grid here (the
    // G-buffer is at internal resolution and this fragment runs per output pixel).
    float thick = max(0.25, frame.diagramEdge.z);

    IllumiDiagramTap c = illumiDiagramTap(uv, float2( 0.0,   0.0),   gSize, dSize, frame, gNormalRgh, gDepth);
    IllumiDiagramTap l = illumiDiagramTap(uv, float2(-thick, 0.0),   gSize, dSize, frame, gNormalRgh, gDepth);
    IllumiDiagramTap r = illumiDiagramTap(uv, float2( thick, 0.0),   gSize, dSize, frame, gNormalRgh, gDepth);
    IllumiDiagramTap u = illumiDiagramTap(uv, float2( 0.0,  -thick), gSize, dSize, frame, gNormalRgh, gDepth);
    IllumiDiagramTap d = illumiDiagramTap(uv, float2( 0.0,   thick), gSize, dSize, frame, gNormalRgh, gDepth);

    // ── Fill ────────────────────────────────────────────────────────────────
    uint2  gp     = uint2(clamp(uv, 0.0, 0.99999) * gSize);
    float3 albedo = float3(gAlbedoMet.read(gp).rgb);
    // A fixed studio direction, well off-axis in all three components so no two
    // face families of an axonometric box land on the same tone.
    const float3 paperLight = normalize(float3(0.36, 0.86, 0.38));
    float  key   = 0.5 + 0.5 * dot(c.n, paperLight);
    float  wrap  = clamp(frame.diagramParams.y, 0.0, 1.0);
    // wrap = 0 ⇒ `shade` is exactly 1.0 ⇒ perfectly flat fills.
    float  shade = mix(1.0, mix(0.62, 1.0, key), wrap);
    float3 fill  = albedo * shade;

    // Open sky is PAPER — the drawing sits on a white page, not under a gradient.
    // Depth 1.0 is the far plane in this [0,1] convention (near = 0), so a pixel
    // nothing was rasterised into reads back at the clear value.
    float  dC    = gDepth.read(uint2(clamp(uv, 0.0, 0.99999) * dSize));
    const float3 paper = float3(1.0);
    float3 base  = (dC >= 0.99999) ? paper : fill;

    // ── Ink ─────────────────────────────────────────────────────────────────
    // Second difference of linear depth, normalised by distance so one threshold
    // works at every zoom (a 2 cm step reads as an edge up close and, correctly,
    // does not from across the yard).
    float depthSens  = max(1e-3, frame.diagramEdge.x);
    float normalSens = max(1e-3, frame.diagramEdge.y);
    float invZ       = 1.0 / max(c.z, 0.05);
    float ddx        = abs(l.z + r.z - 2.0 * c.z) * invZ;
    float ddy        = abs(u.z + d.z - 2.0 * c.z) * invZ;
    float depthEdge  = smoothstep(0.0, 0.006 / depthSens, max(ddx, ddy));

    // Normal discontinuity — the only thing that can see the crease where two
    // faces of one object meet at the same depth (a cabinet's corner, a wall
    // returning). Smooth curvature stays under the threshold and does not ink.
    float nDiff = max(max(1.0 - dot(c.n, l.n), 1.0 - dot(c.n, r.n)),
                      max(1.0 - dot(c.n, u.n), 1.0 - dot(c.n, d.n)));
    float normalEdge = smoothstep(0.06 / normalSens, 0.30 / normalSens, nDiff);

    float  edge = max(depthEdge, normalEdge) * clamp(frame.diagramParams.z, 0.0, 1.0);
    float3 ink  = frame.diagramOutline.rgb;
    return mix(base, ink, edge);
}

// ── Declared reconstruction filter (Daydream DH-1365) ────────────────────────
//
// Opt-in replacement for the 4-tap reduction below: a separable gather over every INTERNAL texel
// within `radius` OUTPUT pixels of this output pixel's centre, each weighted by the kernel at its
// centre's distance (in output pixels) and normalised by the weights' sum — a flat field is exact at
// any scale and phase, and the kernel's width is fixed on the PICTURE's grid whatever the
// supersample. It reads the scene-referred linear HDR, before exposure and the display transform:
// the sensor's place in the chain (see IlluminatoramaReconstructionFilter.swift for why there).
//
// `frame.taaJitterDelta.zw` = (kernel, radius in output px); z == 0 ⇒ the legacy 4-tap path, so
// every host that never sets `reconstructionFilter` is byte-identical.
//
// MIRROR of `IlluminatoramaReconstructionFilter.weight(_:)` / `gather1D` — keep the two in step
// (`ReconstructionFilterTests.testShaderSourceMirrorsTheSwiftKernelCoefficients` checks the constants).
constant int kReconMaxHalf = 8;   // IlluminatoramaReconstructionFilter.maxTapHalfWidth

static inline float illumiReconWeight(uint kern, float r, float x) {
    float ax = abs(x);
    if (r <= 0.0) return 0.0;
    if (kern == 1u) return ax < r ? 1.0 : (ax == r ? 0.5 : 0.0);          // box
    if (kern == 2u) return max(0.0, 1.0 - ax / r);                          // tent
    if (kern == 3u) {                                                       // Mitchell–Netravali, B = C = 1/3
        const float B = 1.0 / 3.0, C = 1.0 / 3.0;
        float t = ax * 2.0 / r;
        if (t < 1.0) return ((12.0 - 9.0 * B - 6.0 * C) * t * t * t + (-18.0 + 12.0 * B + 6.0 * C) * t * t + (6.0 - 2.0 * B)) / 6.0;
        if (t < 2.0) return ((-B - 6.0 * C) * t * t * t + (6.0 * B + 30.0 * C) * t * t + (-12.0 * B - 48.0 * C) * t + (8.0 * B + 24.0 * C)) / 6.0;
        return 0.0;
    }
    if (kern == 5u) {                                                       // Catmull–Rom (B = 0, C = ½): the UPSCALE kernel
        const float B = 0.0, C = 0.5;
        float t = ax * 2.0 / r;
        if (t < 1.0) return ((12.0 - 9.0 * B - 6.0 * C) * t * t * t + (-18.0 + 12.0 * B + 6.0 * C) * t * t + (6.0 - 2.0 * B)) / 6.0;
        if (t < 2.0) return ((-B - 6.0 * C) * t * t * t + (6.0 * B + 30.0 * C) * t * t + (-12.0 * B - 48.0 * C) * t + (8.0 * B + 24.0 * C)) / 6.0;
        return 0.0;
    }
    if (kern == 4u) {                                                       // 4-term Blackman–Harris
        if (ax > r) return 0.0;
        float p = M_PI_F * x / r;
        return 0.35875 + 0.48829 * cos(p) + 0.14128 * cos(2.0 * p) + 0.01168 * cos(3.0 * p);
    }
    return 0.0;
}

/// One output pixel's reconstruction at `uv`, at ANY scale and phase. `s` = internal texels per output pixel, per axis.
static inline float3 illumiReconstructAnySize(texture2d<half, access::sample> inHDR,
                                              float2 uv, float2 s, uint kern, float radius) {
    int W = int(inHDR.get_width()), H = int(inHDR.get_height());
    float2 inSize = float2(W, H);
    // Narrow (never truncate) a kernel that would reach past the tap budget — `effectiveRadius`.
    float2 r = min(float2(radius), float(kReconMaxHalf) / max(s, float2(1e-3)));
    float2 c = uv * inSize - 0.5;            // continuous texel coordinate; texel j's centre is j
    float2 reach = r * s;
    int2 lo = int2(ceil(c - reach)), hi = int2(floor(c + reach));

    float wx[2 * kReconMaxHalf + 2]; int ix[2 * kReconMaxHalf + 2]; int nx = 0; float sx = 0.0;
    for (int j = lo.x; j <= hi.x && nx < 2 * kReconMaxHalf + 2; ++j) {
        float w = illumiReconWeight(kern, r.x, (float(j) - c.x) / s.x);
        if (w != 0.0) { wx[nx] = w; ix[nx] = clamp(j, 0, W - 1); sx += w; ++nx; }
    }
    if (sx == 0.0) { wx[0] = 1.0; ix[0] = clamp(int(rint(c.x)), 0, W - 1); sx = 1.0; nx = 1; }

    float wy[2 * kReconMaxHalf + 2]; int iy[2 * kReconMaxHalf + 2]; int ny = 0; float sy = 0.0;
    for (int j = lo.y; j <= hi.y && ny < 2 * kReconMaxHalf + 2; ++j) {
        float w = illumiReconWeight(kern, r.y, (float(j) - c.y) / s.y);
        if (w != 0.0) { wy[ny] = w; iy[ny] = clamp(j, 0, H - 1); sy += w; ++ny; }
    }
    if (sy == 0.0) { wy[0] = 1.0; iy[0] = clamp(int(rint(c.y)), 0, H - 1); sy = 1.0; ny = 1; }

    float3 acc = float3(0.0);
    for (int b = 0; b < ny; ++b) {
        float3 row = float3(0.0);
        for (int a = 0; a < nx; ++a) {
            row += wx[a] * float3(inHDR.read(uint2(ix[a], iy[b])).rgb);
        }
        acc += wy[b] * row;
    }
    float3 outv = acc / (sx * sy);
    // A negative-lobed kernel (Mitchell) can undershoot below zero beside a bright source; light
    // cannot be negative. (This removes a negative PIXEL, not the dark halo — which is why the
    // Maximum contract asks for the non-negative Blackman–Harris.)
    return max(outv, float3(0.0));
}

/// Mitchell–Netravali at radius 2, one texel per pixel, on the texel grid: `illumiReconWeight` at 0, ±1 and ±2 pixels
/// is 8/9, 1/18 and 0, and they sum to 1.
constant float kReconMitchellCentre = 8.0 / 9.0, kReconMitchellSide = 1.0 / 18.0;

/// The filter a frame asks for: `illumiReconstructAnySize`, or the few fixed reads it works out to when the frame is
/// drawn at the output's own size. The general loops cost 6 ms at 3840 × 2160 there for these nine numbers (0.5 ms,
/// same picture; M1 Max, Daydream DH-2062).
static inline float3 illumiReconstructGather(texture2d<half, access::sample> inHDR,
                                             float2 uv, float2 s, uint kern, float radius) {
    if (all(abs(s - 1.0) < 1e-3)) {
        int2 last = int2(inHDR.get_width(), inHDR.get_height()) - 1;
        float2 c = uv * float2(last + 1) - 0.5;
        int2 t = int2(rint(c));
        // A box (r <= 1/2) or tent (r <= 1): every tap but the pixel's own texel has weight 0, so the filter is
        // the identity - the iPhone's native canvas runs exactly this case.
        if ((kern == 1u && radius <= 0.5) || (kern == 2u && radius <= 1.0)) {
            return max(float3(inHDR.read(uint2(clamp(t, int2(0), last))).rgb), float3(0.0));
        }
        // Only on the grid: a shifted read (chromatic aberration's red and blue) or a frame a few texels off the
        // output's size has other weights, and takes the general path.
        if (kern == 3u && abs(radius - 2.0) < 1e-3 && all(abs(c - float2(t)) < 2e-3)) {
            float3 acc = float3(0.0);
            for (int y = -1; y <= 1; ++y) {
                for (int x = -1; x <= 1; ++x) {
                    float w = (x == 0 ? kReconMitchellCentre : kReconMitchellSide) * (y == 0 ? kReconMitchellCentre : kReconMitchellSide);
                    acc += w * float3(inHDR.read(uint2(clamp(t + int2(x, y), int2(0), last))).rgb);
                }
            }
            return max(acc, float3(0.0));
        }
    }
    return illumiReconstructAnySize(inHDR, uv, s, kern, radius);
}

/// **The live canvas's upscale (kernel 5, Catmull–Rom), in five bilinear fetches.** The generic gather
/// above reads 4 × 4 texels per output pixel with per-tap weight evaluation (+5 ms at 1920 × 1200 with
/// the presets' chromatic aberration, measured 2026-11-16); this is the same B = 0, C = ½ cubic on the
/// TEXEL grid, folded into bilinear fetches (the middle two taps per axis merge into one; the four
/// corner taps, whose weights are ≤ 1/64, are dropped and the rest renormalised). The result is then
/// clamped to the 2 × 2 texels the pixel sits between (the anti-ringing clamp of FSR's EASU and of
/// every TAA history fetch), so Catmull–Rom's negative lobes sharpen an edge without printing a dark
/// halo beside a window 50× brighter than the wall.
///
/// The taps are mixed on the scale they are SEEN on (`gain` = the exposure; Daydream DH-2154): mixed as light, the softened pixel at a
/// window frame's edge went white beside the sky, and the edge had its steps back. The middle tap is the same four texels the clamp
/// reads, so it is mixed from those.
static inline float3 illumiCatmullRomUpscale(texture2d<half, access::sample> t, sampler sm, float2 uv, float gain) {
    float2 size = float2(t.get_width(), t.get_height());
    float2 p  = uv * size;
    float2 t1 = floor(p - 0.5) + 0.5;
    float2 f  = p - t1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 c0  = (t1 - 1.0) / size;
    float2 c3  = (t1 + 2.0) / size;
    float2 m12 = w2 / w12, c12 = (t1 + m12) / size;
    int2 i0 = clamp(int2(t1 - 0.5), int2(0), int2(size) - 1);
    int2 i1 = min(i0 + 1, int2(size) - 1);
    float3 a = float3(t.read(uint2(i0.x, i0.y)).rgb), b = float3(t.read(uint2(i1.x, i0.y)).rgb);
    float3 d = float3(t.read(uint2(i0.x, i1.y)).rgb), e = float3(t.read(uint2(i1.x, i1.y)).rgb);
    const float3 lum = float3(0.2126, 0.7152, 0.0722) * gain;
    float2 n12 = 1.0 - m12;
    float4 mid = w12.x * w12.y * float4(n12.x * n12.y, m12.x * n12.y, n12.x * m12.y, m12.x * m12.y);
    mid /= 1.0 + float4(dot(a, lum), dot(b, lum), dot(d, lum), dot(e, lum));
    float3 n = float3(t.sample(sm, float2(c12.x, c0.y)).rgb), w = float3(t.sample(sm, float2(c0.x, c12.y)).rgb);
    float3 o = float3(t.sample(sm, float2(c3.x, c12.y)).rgb), u = float3(t.sample(sm, float2(c12.x, c3.y)).rgb);
    float4 far = float4(w12.x * w0.y, w0.x * w12.y, w3.x * w12.y, w12.x * w3.y);
    far /= 1.0 + float4(dot(n, lum), dot(w, lum), dot(o, lum), dot(u, lum));
    float3 v = (a * mid.x + b * mid.y + d * mid.z + e * mid.w + n * far.x + w * far.y + o * far.z + u * far.w)
             / max(dot(mid, 1.0) + dot(far, 1.0), 1e-6);
    return max(clamp(v, min(min(a, b), min(d, e)), max(max(a, b), max(d, e))), float3(0.0));
}

// ── Daydream DH-1374 — the HDR (gain-map) rendition of the SAME picture ─────────────────────────────────────────
//
// A second, export-only pipeline of this fragment (function constants 44/45; the shipped pipeline defines neither, so
// it compiles exactly as before) renders into an rgba16Float target: the whole SDR chain runs unchanged — exposure,
// white balance, bloom, halation, the display transform, the grade, grain, dither — and the finished pixel is then
// lifted by a GAIN where the SDR display transform compressed the scene: g = 1 wherever the SDR value is below 0.6
// (midtones are the SDR picture, exactly), ramping in toward the SDR shoulder, and the level asked for is the scene's
// exposed luminance with its excess over the SDR value rolled off into the display's headroom H (asymptote H, never
// past it). The SDR image is the gain map's BASE, so a non-HDR screen shows exactly the normal export.
constant bool  kTonemapHDRFC         [[function_constant(44)]];
constant bool  kTonemapHDR           = is_function_constant_defined(kTonemapHDRFC) && kTonemapHDRFC;
constant float kTonemapHDRHeadroomFC [[function_constant(45)]];
constant float kTonemapHDRHeadroom   = is_function_constant_defined(kTonemapHDRHeadroomFC) ? kTonemapHDRHeadroomFC : 1.0;

/// The rendition's per-pixel gain over the finished SDR pixel (see above). `sceneY` = luminance of the exposed scene the
/// display transform was handed, `sdrY` = luminance of what it returned, `H` = headroom (linear, ≥ 1).
static inline float illumiHDRGain(float sceneY, float sdrY, float H) {
    float w = smoothstep(0.6, 0.95, sdrY);
    if (w <= 0.0 || H <= 1.0) return 1.0;
    float excess = max(sceneY - sdrY, 0.0);
    float room   = max(H - sdrY, 1e-3);
    float target = sdrY + excess / (1.0 + excess / room);   // → H as the scene runs away, ≈ the scene near the shoulder
    float g = target / max(sdrY, 1e-4);
    return clamp(mix(1.0, g, w), 1.0, H);
}

// ── Lean tonemap (Munimyni iPhone, 2026-11) ───────────────────────────────────────────────────────
// `kTonemapFeat` (function constant 46): bit n set ⇔ effect n's uniform can be non-zero this frame
// (IlluminatoramaRenderer+LeanTonemap.swift derives it from the frame uniforms). A cleared bit means the
// effect's runtime test is false anyway, so the code is compiled out and the pixels are unchanged.
// Undefined ⇒ every bit set ⇒ the shipped pass.
constant uint kTonemapFeatFC [[function_constant(46)]];
constant uint kTonemapFeat = is_function_constant_defined(kTonemapFeatFC) ? kTonemapFeatFC : 0xFFFFFFFFu;
// Daydream DH-2149: the medium's noise read from a tile of normal numbers (IlluminatoramaRenderer+TonemapNoiseTile.swift).
constant bool  kTonemapNoiseTileFC [[function_constant(47)]];
constant bool  kTonemapNoiseTile = is_function_constant_defined(kTonemapNoiseTileFC) && kTonemapNoiseTileFC;
constant uint  kNoiseTileSide = 512u;
constant float kNoiseTileReach = 4.0;
static inline bool tmf(uint bit) { return (kTonemapFeat & (1u << bit)) != 0u; }

// Which way the frame takes where there are several (Daydream DH-2161), above the effects in the same mask, so that the ways not taken are not
// compiled in: they cost the live view 0.2 ms at 4K without ever running. Bit 28 set (as in a pipeline without a mask): read off the frame.
constant bool kTonemapWaysKnown = (kTonemapFeat & (1u << 28)) == 0u;
static inline uint tonemapTransform(constant FrameUniforms& frame) { return kTonemapWaysKnown ? (kTonemapFeat >> 20) & 3u : frame.displayTransform; }
static inline uint tonemapKernel(constant FrameUniforms& frame) { return kTonemapWaysKnown ? (kTonemapFeat >> 22) & 7u : uint(max(frame.taaJitterDelta.z, 0.0) + 0.5); }
static inline uint tonemapDither(constant FrameUniforms& frame) { return kTonemapWaysKnown ? (kTonemapFeat >> 25) & 3u : frame.debandDitherEnabled; }
// The live view: the one pass that draws up by Catmull-Rom.
constant bool kTonemapLive = kTonemapWaysKnown && ((kTonemapFeat >> 22) & 7u) == 5u;

fragment float4 illumi_tonemap_fs(
    TonemapVSOut                    in       [[stage_in]],
    texture2d<half, access::sample> inHDR    [[texture(0)]],
    texture2d<half, access::sample> inBloom  [[texture(1)]],
    texture3d<half, access::sample> colorLUT [[texture(2)]],
    texture2d<half, access::sample> inVel    [[texture(3)]],   // screen-space velocity (UV/frame)
    // Issue #65 — G-buffer channels for the Debug-view readouts (texture 4..6).
    // Only read when `frame.debugTerm >= 10` (the G-buffer cases); a default
    // `.normal` render never touches them.
    texture2d<half,  access::read>  gAlbedoMet [[texture(4)]], // .rgb albedo, .a metalness
    texture2d<half,  access::read>  gNormalRgh [[texture(5)]], // .xy oct-normal, .z roughness
    depth2d<float,   access::read>  gDepth     [[texture(6)]],
    // Phase 9 — film-stock LUT: 16×16×16 3D texture (B slices left-to-right in
    // the 256×16 PNG strip). Bound when filmLUTStrength > 0; nil-checked below.
    // (texture(7): 2..6 were taken by colorLUT/inVel/G-buffer in the merge.)
    texture3d<float, access::sample> filmLUT  [[texture(7)]],
    // Quarter-res halation halo. Always bound (the texture exists); its contents are
    // stale when halationParams.x == 0, and the branch below never reads it then.
    texture2d<half, access::sample> inHalation [[texture(8)]],
    // Half-res AO field for `DebugTerm.ssao` (16) — the same texture the lighting
    // pass multiplies its indirect terms by. Only read when debugTerm == 16.
    texture2d<half, access::sample> inAO     [[texture(9)]],
    texture2d<half, access::read>   noiseTile [[texture(10), function_constant(kTonemapNoiseTile)]],
    constant FrameUniforms&         frame    [[buffer(0)]],
    // Phase 4.21 — auto-exposure read (see below).
    const device ExposureState&     expoState [[buffer(1)]]
) {
    constexpr sampler downSampler(filter::linear,
                                  address::clamp_to_edge,
                                  coord::normalized);

    float2 inSize  = float2(inHDR.get_width(), inHDR.get_height());
    float2 invInSize = 1.0 / inSize;

    // ── Velocity / motion-vector debug overlay (issue #65) ───────────────────────
    // Sentinel: a NEGATIVE motionBlurStrength (set by the host only when
    // VIZ_ILLUMI_MV_DEBUG=1) replaces the image with a colourised view of the
    // screen-space velocity buffer — the "per-object velocity overlay" validator.
    // Grey = no motion; red/green shift = +x/+y screen motion; darkening = speed.
    // The ONLY reliable way to confirm which objects write motion vectors (camera,
    // ping-ponged instances) and which don't (MLS-MPM/fluid surfaces) before TAA or
    // motion blur start trusting them. Costs nothing in normal (strength ≥ 0) renders.
    if (tmf(0u) && (frame.motionBlurStrength < 0.0)) {
        constexpr sampler velSampler(filter::linear, address::clamp_to_edge, coord::normalized);
        float2 v   = float2(inVel.sample(velSampler, in.uv).rg);
        float  mag = length(v);
        float2 a   = v * 40.0;                       // amplify (per-frame UV motion is tiny)
        float3 c   = float3(0.5 + a.x, 0.5 + a.y, 0.5 - 0.5 * saturate(mag * 40.0));
        return float4(saturate(c), 1.0);
    }

    // ── G-buffer debug views (issue #65) ─────────────────────────────────────────
    // `debugTerm >= 10` replaces the composite with a RAW G-buffer channel, read
    // BEFORE tonemapping so the readout is the true stored value. Cases 0–9 are the
    // deferred-lighting-term isolations handled in `illumi_lighting` (its switch
    // defaults to the full composite for >= 10), so this branch is the ONLY place
    // these draw — and an exact no-op when `debugTerm < 10` (every scene's default
    // is 0). Nearest-texel reads (no filtering) for a faithful per-pixel channel view.
    if (tmf(1u) && (frame.debugTerm >= 10u)) {
        uint2 gp = uint2(in.uv * float2(gAlbedoMet.get_width(), gAlbedoMet.get_height()));
        switch (frame.debugTerm) {
            case 10u: // Albedo — base colour (linear).
                return float4(float3(gAlbedoMet.read(gp).rgb), 1.0);
            case 11u: { // World normal, remapped from [-1,1] to [0,1].
                float3 N = octDecode(float2(gNormalRgh.read(gp).rg));
                return float4(N * 0.5 + 0.5, 1.0);
            }
            case 12u: { // Roughness (greyscale).
                float r = float(gNormalRgh.read(gp).b);
                return float4(r, r, r, 1.0);
            }
            case 13u: { // Metalness (greyscale).
                float m = illumiUnpackMetallic(gAlbedoMet.read(gp).a);   // DH-1301
                return float4(m, m, m, 1.0);
            }
            case 14u: { // Depth — non-linear NDC z, ramped so the foreground is legible.
                uint2 dp = uint2(in.uv * float2(gDepth.get_width(), gDepth.get_height()));
                float d  = saturate(gDepth.read(dp));
                // depth32 crushes most of a perspective scene near z=1; pow() spreads
                // the high range, and the invert makes near = white / far = black.
                float vis = 1.0 - pow(d, 24.0);
                return float4(vis, vis, vis, 1.0);
            }
            case 15u: { // Screen-space velocity — same colourisation as the MV overlay.
                constexpr sampler velS(filter::linear, address::clamp_to_edge, coord::normalized);
                float2 v   = float2(inVel.sample(velS, in.uv).rg);
                float  mag = length(v);
                float2 a   = v * 40.0;
                float3 c   = float3(0.5 + a.x, 0.5 + a.y, 0.5 - 0.5 * saturate(mag * 40.0));
                return float4(saturate(c), 1.0);
            }
            case 16u: { // RAW AO field — the multiplier, pre-tonemap. 1 = unoccluded.
                constexpr sampler aoS(filter::linear, address::clamp_to_edge, coord::normalized);
                float a = float(inAO.sample(aoS, in.uv).r);
                return float4(a, a, a, 1.0);
            }
            case 19u: { // Material CLASS — which branch of `illumi_lighting` a pixel takes, from normalRoughness.w.
                // The SAME bands the lighting kernel tests (Daydream DH-1237): foliage < 0.5 · plush (0.5, 0.6) ·
                // lamp shade (0.60, 0.66) · wet-glaze clearcoat (0.66, 0.9 — Visualizer's sausage CASING; nothing in Daydream) · SSS (0.90, 0.99) · opaque ≈ 1 · wood-grain
                // anisotropy (1, 2] horizontal / > 2 vertical. Each class one flat hue over the albedo's luma, so a
                // mis-tagged material is read off the frame instead of guessed from its shading; a value ON a band
                // edge (no branch takes it) is RED. Sky (depth at the far plane) is black.
                uint2 dp = uint2(in.uv * float2(gDepth.get_width(), gDepth.get_height()));
                if (gDepth.read(dp) >= 1.0) return float4(0.0, 0.0, 0.0, 1.0);
                float w = float(gNormalRgh.read(gp).a);
                float3 hue;
                if      (w < 0.5)                hue = float3(0.15, 0.95, 0.25);   // foliage
                else if (w > 0.5  && w < 0.6)    hue = float3(1.00, 0.55, 0.10);   // plush
                else if (w > 0.60 && w < 0.66)   hue = float3(1.00, 0.95, 0.55);   // lamp shade
                else if (w > 0.66 && w < 0.9)    hue = float3(0.10, 0.85, 1.00);   // wet-glaze clearcoat (sausage casing)
                else if (w > 0.90 && w < 0.99)   hue = float3(1.00, 0.20, 0.90);   // SSS
                else if (w >= 0.99 && w <= 1.001) hue = float3(0.55);              // opaque
                else if (w > 1.001 && w <= 2.001) hue = float3(0.25, 0.40, 1.00);  // grain, horizontal axis
                else if (w > 2.001)              hue = float3(0.60, 0.25, 1.00);   // grain, vertical axis
                else                             return float4(1.0, 0.0, 0.0, 1.0); // a band edge: no branch
                float3 alb = float3(gAlbedoMet.read(gp).rgb);
                float  y = dot(alb, float3(0.2126, 0.7152, 0.0722));
                return float4(hue * (0.35 + 0.65 * saturate(y * 1.6)), 1.0);
            }
            default: break;
        }
    }

    // ── Diagram look ─────────────────────────────────────────────────────────
    // At FULL strength the drawing replaces the image outright, so return here and
    // skip the entire tone chain below — exposure, ACES, grade, grain, LUT and the
    // lens FX all operate on a photograph this mode isn't making. That is the common
    // case and it makes the mode cheaper than a photoreal frame rather than dearer.
    //
    // Below full strength the drawing has to cross-fade against the finished image,
    // which does not exist yet — so that case falls through and blends at the end.
    // `mix == 0` (every scene's default) enters neither branch: exact no-op.
    if (tmf(2u) && (frame.diagramParams.x >= 0.999)) {
        return float4(illumiDiagramColor(in.uv, frame, gAlbedoMet, gNormalRgh, gDepth), 1.0);
    }

    // `in.uv` is the output pixel centre in normalised coords, equivalent to
    // the compute path's `(gid+0.5)/outSize`. The 4-tap offsets are ±0.5
    // INPUT texels, i.e. ±0.5*invInSize in normalised space.
    const float2 offsets[4] = {
        float2(-0.5, -0.5), float2( 0.5, -0.5),
        float2(-0.5,  0.5), float2( 0.5,  0.5)
    };
    // DH-1305 — the ±0.5-texel taps are a 2:1 BOX only when the input is twice the output. At 1:1
    // (the `standard` settled tier renders at internal scale 1.0) the four bilinear taps sum to a
    // [1 2 1]/4 tent on each axis: a pure blur that halves the frame's texture micro-contrast at
    // every distance (measured: 0.5–0.65 of a 64-spp box reference on every audited material). With
    // the bit set the offset is ±(s−1)/2 texels for s input texels per output pixel — 0 at 1:1 (one
    // exact tap), ±0.25 at 1.5:1, ±0.5 at 2:1 (unchanged). Computed here, in uniform control flow.
    float2 tapK = float2(1.0);
    if ((frame.textureFilterMode & kTextureFilterResolveScaled) != 0u) {
        float2 sIn = abs(float2(dfdx(in.uv.x), dfdy(in.uv.y))) * inSize;
        tapK = clamp(sIn - 1.0, 0.0, 1.0);
    }
    float3 hdr = float3(0.0);
    if (tmf(0u) && (frame.motionBlurStrength > 0.0)) {
        // ── Velocity-buffer motion blur (issue #65) ──────────────────────────────
        // Gather inHDR along the per-frame screen velocity — a camera-shutter streak.
        // `inVel` stores (currNDC − prevNDC)·(0.5, −0.5) in UV, written by the
        // G-buffer pass from the CURRENT and PREVIOUS view-projection AND the
        // ping-ponged previous-instance model matrix, so it carries per-object motion
        // (spin/translate) as well as camera motion. Symmetric N-tap centred on the
        // pixel; the streak length scales with `motionBlurStrength` (≈ shutter
        // fraction) and is clamped to `motionBlurMaxPx`. 0 strength skips this branch,
        // preserving the exact CA / 4-tap path below.
        float2 vel = float2(inVel.sample(downSampler, in.uv).rg) * frame.motionBlurStrength;
        float  maxUV = max(0.0, frame.motionBlurMaxPx) * max(invInSize.x, invInSize.y);
        float  vlen = length(vel);
        if (vlen > maxUV && vlen > 1e-6) vel *= maxUV / vlen;
        const int MB = 9;
        float3 acc = float3(0.0);
        for (int s = 0; s < MB; ++s) {
            float t = (float(s) / float(MB - 1)) - 0.5;   // [-0.5, 0.5] across the streak
            acc += float3(inHDR.sample(downSampler, in.uv + vel * t).rgb);
        }
        hdr = acc / float(MB);
    } else if (tonemapKernel(frame) != 0u) {
        // Daydream DH-1365 — the declared reconstruction filter (see `illumiReconstructGather`).
        // The scale comes from the UV's own screen derivative: on this fullscreen triangle uv is
        // affine, so d(uv)/d(output px) is exactly 1/outputSize and × inSize is texels per pixel.
        uint   kern  = tonemapKernel(frame);
        float  rad   = frame.taaJitterDelta.w;
        float2 recon = max(abs(float2(dfdx(in.uv.x), dfdy(in.uv.y))) * inSize, float2(1e-3));
        if (kern == 5u) {
            // The live upscale's fast path. Chromatic aberration is applied as the bilinear DIFFERENCE
            // its lateral shift makes to red and blue (three fetches), so all three channels keep the
            // cubic's sharpness — shifting them with plain bilinear fetches would leave red and blue
            // softer than green and fringe every edge.
            hdr = illumiCatmullRomUpscale(inHDR, downSampler, in.uv,
                                          frame.exposure * (frame.autoExposureEnabled != 0u ? expoState.smoothedExposure : 1.0));
            if (tmf(3u) && (frame.chromaticAberration > 0.0)) {
                float2 caOff = (in.uv - 0.5) * (frame.chromaticAberration * 0.03);
                float3 here = float3(inHDR.sample(downSampler, in.uv).rgb);
                hdr.r = max(0.0, hdr.r + float(inHDR.sample(downSampler, in.uv + caOff).r) - here.r);
                hdr.b = max(0.0, hdr.b + float(inHDR.sample(downSampler, in.uv - caOff).b) - here.b);
            }
        } else if (tmf(3u) && (frame.chromaticAberration > 0.0)) {
            // Same lateral split as the legacy CA branch below, one gather per channel.
            float2 caOff = (in.uv - 0.5) * (frame.chromaticAberration * 0.03);
            hdr.r = illumiReconstructGather(inHDR, in.uv + caOff, recon, kern, rad).r;
            hdr.g = illumiReconstructGather(inHDR, in.uv,         recon, kern, rad).g;
            hdr.b = illumiReconstructGather(inHDR, in.uv - caOff, recon, kern, rad).b;
        } else {
            hdr = illumiReconstructGather(inHDR, in.uv, recon, kern, rad);
        }
    } else if (tmf(3u) && (frame.chromaticAberration > 0.0)) {
        // Lens-style transverse chromatic aberration: split the red channel
        // outward and the blue channel inward along the radius from the frame
        // centre, growing toward the edges (zero in the middle, like a real
        // lens). `0.03` maps a strength of 1.0 to a ~1.5%-of-frame split at the
        // corners. Reduces to the plain 4-tap when the strength is 0 (gated
        // above so the default-off path keeps its 4 samples).
        float2 caOff = (in.uv - 0.5) * (frame.chromaticAberration * 0.03);
        for (int i = 0; i < 4; ++i) {
            float2 uv = in.uv + offsets[i] * tapK * invInSize;
            hdr.r += float(inHDR.sample(downSampler, uv + caOff).r);
            hdr.g += float(inHDR.sample(downSampler, uv).g);
            hdr.b += float(inHDR.sample(downSampler, uv - caOff).b);
        }
        hdr *= 0.25;
    } else {
        for (int i = 0; i < 4; ++i) {
            float2 uv = in.uv + offsets[i] * tapK * invInSize;
            hdr += float3(inHDR.sample(downSampler, uv).rgb);
        }
        hdr *= 0.25;
    }

    // ── Spherical aberration ───────────────────────────────────────────────────
    // A real lens's outer zones focus at a slightly different plane than the
    // paraxial rays, so off-axis detail loses sharpness while the centre stays
    // crisp — a radial defocus that grows quadratically from the optical axis
    // toward the edges. We blur all channels equally (unlike the transverse CA
    // above, which splits them) in the HDR domain so the softening wraps around
    // bright highlights before tonemapping, reading as the classic dreamy
    // soft-focus halation. 0 → branch skipped (exact no-op).
    if (tmf(4u) && (frame.sphericalAberration > 0.0)) {
        float2 d     = in.uv - 0.5;
        float  rNorm = saturate(dot(d, d) * 2.0);   // 0 at centre → 1 at corners
        // Radius (in INTERNAL-resolution texels) scales with both the off-axis
        // distance and the strength. At SA=1 the corners pull a ~14-texel disc;
        // at the SA=3 max it's ~42, a heavy soft-focus. Texel-space so the look
        // is stable across the internal render scale.
        float  blurPx = rNorm * frame.sphericalAberration * 14.0;
        if (blurPx > 0.25) {
            // Filled disc, not a ring: a centre tap plus two concentric 6-tap
            // rings (offset half a step) so the kernel covers the disc instead
            // of leaving a hard double-image. Outer ring at full radius, inner
            // at 55%, centre weighted highest → an approximately Gaussian falloff.
            float2 rOut = blurPx * invInSize;
            float2 rIn  = rOut * 0.55;
            float3 acc  = float3(inHDR.sample(downSampler, in.uv).rgb) * 3.0;
            float  wsum = 3.0;
            for (int i = 0; i < 6; ++i) {
                float aO = (float(i)        ) * (M_PI_F / 3.0);
                float aI = (float(i) + 0.5) * (M_PI_F / 3.0);
                acc += float3(inHDR.sample(downSampler, in.uv + float2(cos(aO), sin(aO)) * rOut).rgb) * 1.0;
                acc += float3(inHDR.sample(downSampler, in.uv + float2(cos(aI), sin(aI)) * rIn).rgb)  * 2.0;
            }
            wsum += 6.0 * 1.0 + 6.0 * 2.0;          // 3 + 6 + 12 = 21
            float3 blurred = acc / wsum;
            // Blend ramps with off-axis distance AND strength, so the centre is
            // always sharp and a higher slider both widens AND deepens the haze.
            float blend = saturate(rNorm * (0.55 + frame.sphericalAberration * 0.45));
            hdr = mix(hdr, blurred, blend);
        }
    }

    // Bloom is the TOP of the mip pyramid — still at half of the INTERNAL
    // resolution, still `rgba16Float`, so this binding is unchanged by S1.2.
    // The same normalised UV works directly because `filter::linear`
    // interpolates across mip0 regardless of the source's pixel count. The
    // pyramid's convex up-chain has a DC gain of 1, exactly like the normalised
    // gaussian it replaced, so `bloomIntensity` means what it always meant.
    float4 bloomSample = float4(inBloom.sample(downSampler, in.uv));
    float3 bloom = bloomSample.rgb;

    // Daydream DH-1001 — physical glare: the scattered fraction η (`bloomParams.w`) LEAVES the
    // direct image and arrives as the glare (`bloomIntensity` = η), so the PSF (1−η)·δ + η·G
    // conserves energy. DH-0998: the far-field tail's in-frame share of this pixel's light (the
    // bloom's alpha, written only on this lane) leaves it too. w == 0 ⇒ `hdr * (1.0 - 0.0)`,
    // exact — every legacy lane is byte-identical.
    float directLoss = frame.bloomParams.w > 0.0 ? frame.bloomParams.w + bloomSample.a : 0.0;
    float3 mixed = hdr * (1.0 - directLoss) + bloom * frame.bloomIntensity;

    // ── Halation (film) ────────────────────────────────────────────────────────
    // The warm halo film wears around blown highlights (see the halation kernels in
    // IlluminatoramaPost.metal). The texture arrives already TINTED — orange core, red
    // tail, sourced from the red end of the highlight — so this is a plain add in the
    // HDR domain, like bloom, so exposure and the display transform shape it.
    // Intensity 0 (the default) skips the branch.
    if (tmf(5u) && (frame.halationParams.x > 0.0)) {
        // Artistic normalisation: the halo carries only the EXCESS over the threshold,
        // spread across a kernel far larger than most highlights, so the raw add is a
        // small fraction of scene radiance. This gain makes `halationIntensity = 1.0` a
        // strong, unbacked-stock look (CineStill-like) and ~0.3 a backed negative; it is
        // a constant, not a per-scene tuning.
        constexpr float kHalationGain = 4.0;
        float3 halo = float3(inHalation.sample(downSampler, in.uv).rgb);
        if (frame.halationParams.w > 0.5) {
            // DH-1666 — the physical model: η = x of this pixel's red-weighted light LEAVES the
            // direct image (as the colour it becomes) and the blurred halo brings η of the
            // neighbourhood's back, so a flat field is unchanged and only contrast shows.
            float eta = frame.halationParams.x;
            float e = dot(max(hdr, 0.0), kHalationSourceWeight);
            mixed = max(mixed - eta * e * illumiHalationColour(frame.halationTint.rgb), 0.0) + eta * halo;
        } else {
            mixed += halo * (frame.halationParams.x * kHalationGain);
        }
    }

    // ── Lens flare (sun) ───────────────────────────────────────────────────────
    // Screen-space anamorphic streak + ghost train + halo, driven by the sun's
    // projected screen position (frame.lensFlareParams: x = strength, yz = sun uv,
    // w = on-screen weight). Occlusion is OPTICAL, not geometric: the HDR source is
    // sampled at the sun's uv — when a wall hides the sun those taps are stops
    // dimmer than open sky and the flare fades out, exactly like a real camera.
    // Added in the HDR domain so exposure/ACES/grade shape it naturally. Strength 0
    // (the default) skips the branch — non-opting scenes are byte-for-byte unchanged.
    if (tmf(6u) && (frame.lensFlareParams.x > 0.0 && frame.lensFlareParams.w > 0.0)) {
        float2 sunUV = frame.lensFlareParams.yz;
        float3 sunTap = float3(inHDR.sample(downSampler, sunUV).rgb);
        float2 tapR = 4.0 * invInSize;
        sunTap += float3(inHDR.sample(downSampler, sunUV + float2( tapR.x, 0)).rgb);
        sunTap += float3(inHDR.sample(downSampler, sunUV + float2(-tapR.x, 0)).rgb);
        sunTap += float3(inHDR.sample(downSampler, sunUV + float2(0,  tapR.y)).rgb);
        sunTap += float3(inHDR.sample(downSampler, sunUV + float2(0, -tapR.y)).rgb);
        float sunLuma = dot(sunTap * 0.2, float3(0.2126, 0.7152, 0.0722));
        float vis = smoothstep(0.35, 1.6, sunLuma) * frame.lensFlareParams.w;
        if (vis > 0.001) {
            float gain = frame.lensFlareParams.x * vis;
            float aspect = inSize.x / inSize.y;
            float2 asp = float2(aspect, 1.0);
            float2 toC = float2(0.5, 0.5) - sunUV;             // sun → frame centre
            float3 flare = float3(0.0);
            // Ghost train: tinted discs strung along the sun–centre axis (the
            // classic multi-element internal-reflection pattern).
            const float  gT[5]    = { 0.45, 0.85, 1.30, 1.70, 2.10 };
            const float  gR[5]    = { 0.020, 0.045, 0.032, 0.065, 0.028 };
            const float3 gTint[5] = { float3(1.00, 0.85, 0.60), float3(0.55, 0.75, 1.00),
                                      float3(1.00, 0.65, 0.45), float3(0.60, 0.90, 1.00),
                                      float3(0.95, 0.80, 1.00) };
            for (int g = 0; g < 5; ++g) {
                float2 pos = sunUV + toC * gT[g];
                float d = length((in.uv - pos) * asp);
                float disc = smoothstep(gR[g], gR[g] * 0.25, d);
                flare += gTint[g] * disc * (0.14 / (1.0 + gT[g]));
            }
            // Halo ring about the frame centre at the sun's mirrored radius.
            float haloR = clamp(length(toC * asp) * 0.8, 0.15, 0.45);
            float dC = length((in.uv - 0.5) * asp);
            float halo = exp(-pow((dC - haloR) * 18.0, 2.0));
            flare += float3(0.55, 0.75, 1.0) * halo * 0.065;
            // Anamorphic streak through the sun — tight vertically, long horizontally.
            float2 dS = (in.uv - sunUV) * asp;
            float streak = exp(-fabs(dS.y) * 90.0) * exp(-fabs(dS.x) * 4.5);
            flare += float3(0.65, 0.80, 1.0) * streak * 1.1;
            // Veiling glare around the sun itself.
            flare += float3(1.0, 0.92, 0.78) * exp(-length(dS) * 7.0) * 0.55;
            mixed += flare * gain;
        }
    }

    // ── DH-0715: live-lane look-match ──────────────────────────────────────────
    // Cheap approximation of the photo lane's RT bounce-GI + RTAO passes for
    // hosts that can't afford them live (Daydream Home measured +17–155% frame
    // time for live RTAO alone, scaling with the ray count needed to look
    // clean — see DH-0715/DH-0709). Applied HERE, in the HDR domain, BEFORE
    // white-balance/exposure/ACES/the post-tonemap grade below — deliberately,
    // so this reads as just more (or less) linear light and gets reshaped by
    // whatever Visuals settings a scene has (exposure, white balance, contrast,
    // shadows/highlights, saturation, split-tone) exactly the way real bounce
    // light would, instead of this term overriding or double-applying on top
    // of those controls. `liveLookMatchStrength` is 0 (default) for every
    // scene that never opts in, and the host zeroes it whenever a still is
    // being captured — the export always sees the real RT terms, never this.
    if (tmf(7u) && (frame.liveLookMatchStrength > 0.0)) {
        float lum = dot(mixed, float3(0.2126, 0.7152, 0.0722));

        // ── Two adaptive normalizers, so a FIXED calibration doesn't ship as a flat
        // constant (DH-0715, validated 2026-09-11 across 3 real Views × 4 Visuals
        // presets — a constant closed anywhere from 101% to 1668% of the measured
        // gap depending on scene and preset, including one scene/preset pair where
        // the real gap was near zero and the constant still darkened it). Both read
        // FrameUniforms fields already flowing into this exact shader — no new
        // plumbing, no new pass.
        //
        // 1. GRADE normalizer — a preset's OWN saturation already does some of this
        //    term's job, and `tonemapSaturation` re-amplifies whatever chroma this
        //    term injects (the post-ACES saturation lerp above), so a punchier
        //    preset (Cinematic 1.35, Dreamy 1.20) was compounding on top of an
        //    already-strong grade while Moody (0.80, the one preset that landed
        //    near 100% at the flat constant) barely got amplified at all. 0.80 is
        //    Moody's own saturation — the fixed point where this normalizer is a
        //    no-op, because that is the one preset the flat constant already fit.
        float gradeNorm = clamp(0.80 / max(frame.tonemapSaturation, 0.3), 0.3, 1.6);

        // 2. SCENE normalizer — how much light is actually IN this shot to bounce.
        //    The auto-exposure system already computes exactly that signal: a
        //    naturally bright room needs little gain (`smoothedExposure` low) and
        //    has plenty of light for GI to redistribute; a naturally dim room needs
        //    a big gain and has little to bounce. Reading it here (rather than
        //    deriving a new frame-mean) is why this costs nothing extra — the
        //    estimator kernel already ran this frame. Falls back to a no-op (1.0)
        //    when auto-exposure is off, matching the read used below for `exposure`.
        float sceneBrightness = (frame.autoExposureEnabled != 0u)
                                ? expoState.smoothedExposure : 1.0;
        float sceneNorm = clamp(1.0 / max(sceneBrightness, 0.15), 0.3, 2.2);

        float adapt = gradeNorm * sceneNorm;

        // GI's share. Measured (DH-0715): the still's real bounce pass reads
        // DARKER at the SAME exposure, not brighter — ACES's shoulder
        // compresses the wider dynamic range the bounce adds — and warmer,
        // across essentially the WHOLE frame (a broad tonal shift, not just the
        // deep shadows), a little more so in shadow/mid tones than in the very
        // brightest pixels (bounce fills dark corners; it adds less to what's
        // already lit). The 0.55 floor is load-bearing: a mask that fully
        // vanishes toward highlights can't reach the measured (largely uniform)
        // luma/warmth shift no matter how extreme `liveLookGIDarken` /
        // `liveLookGIWarmth` go — calibration against DH-0715's target frame
        // is what set this floor, not a physical derivation.
        //
        // `blownGuard` is a SEPARATE, much higher-range cutoff from the 0…1.5 shape above,
        // and it is load-bearing for a different reason: `HouseRenderBridgeGPUTests
        // _BloomProfile` caught the 0.55 floor applying to a directly-EMISSIVE, deliberately
        // blown lamp shade too — this term approximates INDIRECT bounce, which is a small
        // addition on top of already-intense direct/emissive light, not a discount on the
        // source itself.
        //
        // A first cut thresholded raw pre-exposure `lum` and still failed that gate — this
        // fixture blows its lamp out through EXPOSURE, not through an extreme raw HDR
        // magnitude, so "is this pixel headed for white" cannot be judged before exposure is
        // even applied. `exposedLum` estimates the value ACES will actually see (lum ×
        // whatever this frame's exposure is, auto or manual — same read `sceneNorm` already
        // uses, so no new cost), and the guard is keyed to THAT instead: ACES's shoulder
        // starts compressing meaningfully around 1.0 (the 18%-grey reference) and a source
        // pushing several stops past it is unambiguously headed for a clip regardless of
        // scene/grade, which is the scale-invariant version of "is this blown".
        float exposedLum = lum * sceneBrightness * frame.exposure;
        // Empirically re-tuned against `HouseRenderBridgeGPUTests_BloomProfile`: a
        // blownGuard(1.2, 3.0) diagnostic came back byte-identical to blownGuard=0 — the
        // deliberately-blown lamp's own `exposedLum` sits BELOW 1.2, not above 3.0, so that
        // range never engaged at all. `frame.bloomThreshold` (the actual "is this blown"
        // dial every preset ships, 0.7–1.2) is the right scale to anchor to instead of a
        // guessed multiple of the 18%-grey reference.
        float blownGuard = 1.0 - smoothstep(0.5 * frame.bloomThreshold, 1.0 * frame.bloomThreshold, exposedLum);
        float giMask = frame.liveLookMatchStrength * adapt * blownGuard
                     * mix(0.55, 1.0, 1.0 - smoothstep(0.0, 1.5, lum));
        mixed *= mix(1.0, max(frame.liveLookGIDarken, 0.0), giMask);
        // Warmth is a GAIN spread (not a blend toward a fixed tilt) so its strength scales
        // continuously with `liveLookGIWarmth` rather than saturating once fully blended —
        // calibration against DH-0715's target needed the R/B separation to go well past
        // what a fixed small tilt could reach at blend 1.0.
        float3 warmGain = float3(1.0 + 0.15 * frame.liveLookGIWarmth, 1.0,
                                 1.0 - 0.15 * frame.liveLookGIWarmth);
        mixed = mix(mixed, mixed * warmGain, giMask);
        // RTAO's share: extra darkening keyed by the EXISTING AO visibility
        // buffer (already bound below for the debug view; 1 = unoccluded) —
        // shaped by real occlusion geometry, not a flat screen-wide tint. Gets the
        // same two normalizers: less contact grounding to fake in a scene/grade
        // that already reads rich, more where it reads flat.
        constexpr sampler llmAO(filter::linear, address::clamp_to_edge, coord::normalized);
        float occ = 1.0 - float(inAO.sample(llmAO, in.uv).r);
        float aoMask = frame.liveLookMatchStrength * adapt * blownGuard * occ;
        mixed *= mix(1.0, max(frame.liveLookAODarken, 0.0), aoMask);
    }

    // Phase 4.21 — read the GPU-computed smoothed exposure from the
    // auto-exposure buffer when the host has the feature on; otherwise
    // fall back to the static scalar in FrameUniforms. The estimator
    // kernel ran earlier in the same frame's command buffer so the
    // value is fresh.
    //
    // `frame.exposure` (the "Exposure" slider) is a MULTIPLICATIVE
    // exposure-compensation applied on top of the auto-exposure result, so the
    // slider always has an effect — previously it was ignored whenever
    // auto-exposure was on (the default for every scene), which made the control
    // appear dead. In manual mode (auto off) the base is 1.0, so `base · exposure`
    // == the old `frame.exposure` behaviour (default slider 1.0 → no change).
    float autoBase = (frame.autoExposureEnabled != 0u)
                     ? expoState.smoothedExposure
                     : 1.0;
    float exposure = autoBase * frame.exposure;
    // ── Color-grade: white-balance + tint on LINEAR HDR, pre-tonemap ──────────
    // Channel-multiply gains are most physical in linear light (they model a
    // sensor/illuminant shift), so they go in before exposure + ACES. Defaults
    // (whiteBalanceK = 6500, tint = 0) make both gains exactly (1,1,1) → no-op.
    float3 graded = mixed * whiteBalanceGain(frame.whiteBalanceK) * tintGain(frame.tint);
    // The SCENE-referred exposed radiance — the last value before any display
    // transform. Held in a named local because the film stock below is a second,
    // ALTERNATIVE display transform of this same value, not a grade layered on the
    // output of the first one (DH-0878).
    float3 exposedScene = graded * exposure;

    // ── Natural (cos⁴) vignetting — the LENS losing light off-axis ─────────────
    // Illuminance falls as cos⁴ of the field angle, and tan(angle) = r/f, so
    // cos⁴ = 1/(1 + (r/f)²)². With ρ the radius as a fraction of the half-diagonal,
    // (r/f)² = K·ρ² for K = (halfDiagonalMM / f)² — one scalar the host computes from the
    // lens it is already projecting with. A 16 mm therefore darkens its corners visibly and
    // a 100 mm barely at all, which is the whole point: `vignetteStrength` further down is a
    // free artistic dial that knows nothing about the lens, and this is the physics.
    //
    // It multiplies the SCENE, before exposure's meter and before the tonemap, because that
    // is where a lens actually takes the light: the shoulder is then free to recover some of
    // it, exactly as a real negative does. A post-tonemap multiply can only crush.
    // 0 ⇒ the branch never runs ⇒ byte-identical.
    if (tmf(8u) && (frame.naturalVignetteK > 0.0)) {
        float2 d   = in.uv - 0.5;
        float  r2  = dot(d, d) * 2.0;                 // 0 at centre → 1 at the corner
        float  cos2 = 1.0 / (1.0 + frame.naturalVignetteK * r2);
        exposedScene *= cos2 * cos2;                  // cos⁴
    }

    // ── Digital SENSOR noise (Daydream DH-0992) ─────────────────────────────────
    // A sensor counts photo-electrons, so its noise is physics, not a texture: shot noise
    // (Poisson — σ = √N electrons) plus a fixed read noise, in the SCENE-referred exposed
    // signal before any display transform. Electrons per exposed unit fall as the gain rises:
    // `sensorNoise.y` is that count at the camera's ISO, and the meter's push (`autoBase`) is
    // the camera raising its gain further, so a dim room metered up comes out noisier — the
    // relative noise √(N + r²)/N grows into the shadows and with ISO, the two things that make
    // digital noise read as digital. Per pixel, per frame (like grain, after the still's
    // accumulation, so the export keeps it), Gaussian, partly shared across the channels
    // (demosaicing correlates them; `.w`). Strength 0 ⇒ the branch never runs ⇒ byte-identical.
    //
    // ── …and the capture medium's EMULSION grain rides in the same block (Daydream DH-1000) ──
    // Danny: "film grain and sensor noise would know about each other and we'd only have one
    // setting". They are the same physical thing — the exposure is a count of discrete events
    // (photo-electrons, developed silver grains) — and differ only in how the variance depends on
    // the signal:
    //   sensor   σ² = s²·(N + r²)/e²   (shot + read; the RELATIVE noise falls as the signal rises)
    //   emulsion σ² = g²·x²            (constant RELATIVE noise = constant in log exposure, which is
    //                                    what "constant in DENSITY" means for a negative)
    // so the medium's noise is ONE Gaussian with σ² = the sum, drawn ONCE, here in the scene-
    // referred exposure. The display transform then renders it with its own log-slope — the print's
    // slope — which is exactly the tonal profile the old encoded-domain mask was hand-approximating
    // (peaks across the mids, a tail into the toe, a shorter one into the shoulder: AgX's slope at
    // 0.05 / 0.09 / 0.4 / 2.0 exposed is 0.73 / 0.88 / 1.03 / 0.68 of mid-grey's, the old mask at the
    // same prints 0.57 / 0.95 / 1.0 / 0.30). One σ means the two cannot stack: a host sets ONE budget
    // and apportions it (Daydream's `RenderStyle.filmGrainMedium`). The channel correlation is the
    // variance-weighted mix of the dye layers' (`filmMedium.y`, 0.80) and the demosaic's
    // (`sensorNoise.w`), so a pushed, sensor-dominated pixel reads digital and a well-exposed one
    // reads as film. `filmMedium.x` 0 ⇒ the code below is DH-0992's, unchanged.
    if (tmf(9u) && (frame.sensorNoise.x > 0.0 || frame.filmMedium.x > 0.0)) {
        float ePerUnit = max(frame.sensorNoise.y, 1.0) / max(autoBase, 1e-3);
        float g = frame.filmMedium.x;
        // The emulsion's grain has a SIZE (the `filmGrainSize` cell grid, as the old grain did);
        // a bare sensor is per photosite.
        float2 spf = max(in.position.xy, 0.0);
        if (g > 0.0) spf = floor(spf / max(frame.filmGrainSize, 1.0));
        uint2 sp = uint2(spf);
        uint  st = as_type<uint>(frame.time) ^ 0x5E4501u;
        float4 gn;
        if (kTonemapNoiseTile) {
            uint h = st * 83492791u;
            h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
            gn = float4(noiseTile.read((sp + uint2(h, h >> 12)) & (kNoiseTileSide - 1u))) * kNoiseTileReach;
        } else {
        float u[4];
        for (uint c = 0; c < 4; ++c) {
            uint h = (sp.x * 73856093u) ^ (sp.y * 19349663u) ^ (st * 83492791u) ^ ((c + 7u) * 2654435761u);
            h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
            u[c] = (float(h) + 0.5) * (1.0 / 4294967296.0);
        }
        // Box–Muller: four uniforms → four standard normals.
        float r0 = sqrt(-2.0 * log(u[0])), r1 = sqrt(-2.0 * log(u[2]));
        gn = float4(r0 * cos(2.0 * M_PI_F * u[1]), r0 * sin(2.0 * M_PI_F * u[1]),
                    r1 * cos(2.0 * M_PI_F * u[3]), r1 * sin(2.0 * M_PI_F * u[3]));
        }
        float3 electrons = max(exposedScene, 0.0) * ePerUnit;
        float  rn2 = frame.sensorNoise.z * frame.sensorNoise.z;
        float k = saturate(frame.sensorNoise.w);
        if (g > 0.0) {
            // Per-channel variance of the medium: the sensor's (in exposed units, scaled by its
            // strength) plus the emulsion's. The correlation follows whichever dominates, judged on
            // the pixel's luminance so all three channels share one k.
            float  sN = frame.sensorNoise.x;
            float3 xs = max(exposedScene, 0.0);
            float3 var3 = (sN * sN) * (electrons + rn2) / (ePerUnit * ePerUnit) + (g * g) * xs * xs;
            float  xl = dot(xs, float3(0.2126, 0.7152, 0.0722));
            float  vs = (sN * sN) * (xl * ePerUnit + rn2) / (ePerUnit * ePerUnit);
            float  w  = vs / max(vs + (g * g) * xl * xl, 1e-20);
            k = mix(saturate(frame.filmMedium.y), k, w);
            float3 n = (k * gn.x + (1.0 - k) * gn.yzw) * rsqrt(k * k + (1.0 - k) * (1.0 - k));
            exposedScene = max(exposedScene + n * sqrt(var3), 0.0);
        } else {
            float3 n = (k * gn.x + (1.0 - k) * gn.yzw) * rsqrt(k * k + (1.0 - k) * (1.0 - k));
            float3 sigma = sqrt(electrons + rn2) / ePerUnit;
            exposedScene = max(exposedScene + n * sigma * frame.sensorNoise.x, 0.0);
        }
    }

    float3 mapped = kTonemapLive && tonemapTransform(frame) == 2u ? agxShort(exposedScene) : displayTransform(exposedScene, tonemapTransform(frame));
    // DH-1374 — what the display transform did to this pixel, for the HDR rendition's gain (export pipeline only).
    float hdrSceneY = 0.0, hdrSdrY = 0.0;
    if (kTonemapHDR) {
        hdrSceneY = dot(max(exposedScene, 0.0), float3(0.2126, 0.7152, 0.0722));
        hdrSdrY   = dot(max(mapped, 0.0),       float3(0.2126, 0.7152, 0.0722));
    }
    // Hue-stable toe (opt-in; displayParams.z = 0 ⇒ skipped ⇒ bit-identical). `chromaW` 1 =
    // the shipped transform and saturation push; 0 = the ratio-preserving toe, no push.
    float chromaW = 1.0;
    if (tmf(10u) && (frame.displayParams.z > 0.0)) {
        chromaW = hueStableToeWeight(exposedScene, frame.displayParams.y, frame.displayParams.z);
        if (chromaW < 1.0) {
            // displayParams.w (opt-in, AgX only): the toe's LEVEL from AgX's own sigmoid without
            // the 'punchy' look — the look's 1.35 power is a ~2.3-power toe that prints anything
            // 5 stops under mid-grey black, which is where a locally-adapted night room lives.
            float3 toeLevel = (frame.displayParams.w > 0.5 && frame.displayTransform == 2u)
                            ? agxWithoutLook(exposedScene) : mapped;
            mapped = mix(hueStableDisplay(exposedScene, toeLevel), mapped, chromaW);
        }
    }

    // ── Film stock — a second DISPLAY TRANSFORM, not a grade on top of one ─────
    //
    // The Resolve Film Look cubes declare their domain: input Cineon printing-
    // density log, output the stock's 'look' in Rec.709 gamma 2.4. The cube IS a
    // scene → print rendering. It used to be evaluated on `mapped` — the ACES
    // output, already `saturate`d into [0,1] — and that is wrong twice over
    // (DH-0878):
    //
    //  • Cineon reference white is code 685, i.e. axis 0.6696. A display value can
    //    never exceed 1.0, so the top 33 % of the cube's own input axis — the print
    //    stock's SHOULDER, the part that makes film look like film — was never
    //    addressed at all. The stock could only ever act as a midtone tint.
    //  • It was a double tone map: ACES rolls the shoulder, then a stock whose whole
    //    job is to BE the shoulder rolls what is left of it again.
    //
    // Evaluating it on `exposedScene` instead puts the scene's real highlight
    // headroom on the axis (scene 1.0 → 0.6696; ~3.7 stops over white reaches 1.0),
    // and makes `filmLUTStrength` a coherent blend between two display transforms of
    // ONE scene — 0 = pure ACES, 1 = pure print stock — rather than a partial second
    // pass over the first one's output. Everything downstream (saturation, tone
    // curve, split tone, the creative LUT, vignette, grain, dither) then grades the
    // chosen transform, which is the order a real DI runs in; the stock used to sit
    // after all of them, grading an image already dithered to 8 bits.
    if (tmf(11u) && (frame.filmLUTStrength > 0.001)) {
        constexpr sampler lutSampler(filter::linear, address::clamp_to_edge);
        // Cineon forward: cv = (685 + 300·log10(linear)) / 1023 — 10-bit printing
        // density, reference white at code 685, 300 code values per decade.
        float3 logc = saturate((685.0 + 300.0 * log10(max(exposedScene, float3(1e-4)))) / 1023.0);
        // Half-texel inset: coord = (logc·(N−1) + 0.5)/N. N comes from the TEXTURE
        // (`filmLUTSize`), not a constant — the stocks are authored as 33-cubes and the
        // app ships them as such (DH-0879); a hardcoded 16 here would sample a 33³ cube
        // on 16-cell coordinates and read as a grade rather than as a bug.
        float  n   = max(frame.filmLUTSize, 2.0);
        float3 uvw = (logc * (n - 1.0) + 0.5) / n;
        float3 stock = pow(saturate(float3(filmLUT.sample(lutSampler, uvw).rgb)), float3(2.4));
        mapped = saturate(mix(mapped, stock, frame.filmLUTStrength));
    }
    // Phase 4.15 — post-tonemap saturation boost. Narkowicz's fitted ACES
    // famously compresses midtone chroma harder than SCN's HDR chain, so
    // the deferred pipeline reads consistently flatter than the SCN
    // baseline. Cheap post-curve fix: lerp from luminance back to the
    // tonemapped colour with `frame.tonemapSaturation` (typ. 1.15–1.3).
    // At 1.0 this is a no-op; above 1.0 it pushes chroma outward from
    // the per-pixel luminance, which preserves the filmic shoulder while
    // restoring tint. Rec.709 luminance weights are the standard choice.
    float lum = dot(mapped, float3(0.2126, 0.7152, 0.0722));
    // `chromaW` is exactly 1 unless the hue-stable toe is on — then the push fades out with it.
    float satPush = (chromaW < 1.0) ? mix(1.0, frame.tonemapSaturation, chromaW) : frame.tonemapSaturation;
    mapped = max(mix(float3(lum), mapped, satPush), 0.0);
    // ── Scotopic (Purkinje) desaturation ──────────────────────────────────────
    // Human rods are colour-blind, so in dim light real vision loses chroma: a
    // moonlit lawn reads neutral-dark, not green — but the green ALBEDO × dim
    // near-neutral night light keeps our render green. Pull ONLY the dimmest
    // tonemapped pixels toward their own luminance, keyed to the display luma;
    // lamps/moon/stars stay bright enough (lum ≳ 0.08) to keep full colour. 0
    // (DEFAULT) ⇒ the branch never runs ⇒ day frames + every non-opting scene are
    // byte-identical. Hosts fade the strength with nightBlend themselves.
    if (tmf(12u) && (frame.scotopicDesaturation > 0.0)) {
        float scotLum = dot(mapped, float3(0.2126, 0.7152, 0.0722));
        // Knee (scotopicParams.x): the display luma by which cone vision has fully taken
        // over again — 0 keeps the legacy 0.08. Tint (yzw): the Purkinje blue shift a
        // moonlit scene reads with (rods peak at 507 nm), luminance-normalised so it only
        // moves hue; 0 keeps the legacy neutral grey.
        float knee = frame.scotopicParams.x > 0.0 ? frame.scotopicParams.x : 0.08;
        float scot = frame.scotopicDesaturation * (1.0 - smoothstep(0.0, knee, scotLum));
        float3 rod = float3(scotLum);
        if (any(frame.scotopicParams.yzw > 0.0)) {
            // Rod vision weights the spectrum differently from cones (peak 507 nm): reds go DARK,
            // blue-greens stay bright — a moonlit poppy is a dark grey, not a pale one. Scotopic
            // luminance per Larson et al. (1997), V = Y·(1.33·(1 + (Y+Z)/X) − 1.68) from linear-
            // sRGB XYZ, normalised so a neutral grey keeps its luminance (D65 white: V/Y ≈ 2.57).
            float3 c = max(mapped, 0.0);
            float X = dot(c, float3(0.4124, 0.3576, 0.1805));
            float Y = dot(c, float3(0.2126, 0.7152, 0.0722));
            float Z = dot(c, float3(0.0193, 0.1192, 0.9505));
            float V = X > 1e-5 ? Y * (1.33 * (1.0 + (Y + Z) / X) - 1.68) : Y;
            float rodLum = clamp(V / 2.57, 0.0, 4.0 * max(Y, 1e-4));
            float3 tint = max(frame.scotopicParams.yzw, 0.0);
            rod = rodLum * tint / max(dot(tint, float3(0.2126, 0.7152, 0.0722)), 1e-4);
        }
        mapped = max(mix(mapped, rod, scot), 0.0);   // 0 → exact no-op
    }
    // Clamp after the saturation push — boosting past 1.0 can take channels
    // negative on near-greys, and `pow(negative, 1/2.2)` returns NaN that
    // then propagates through any subsequent composite.
    mapped = saturate(mapped);
    // ── Color-grade: contrast / shadows / highlights tone curve ───────────────
    // Applied in the tonemapped (0..1) domain so the pivot, lift and roll-off
    // act on display-referred values. Defaults (contrast = shadows = highlights
    // = 1.0) make this an exact no-op.
    mapped = saturate(toneCurve(mapped, frame.contrast, frame.shadows, frame.highlights));

    // ── Photographic finish: highlight chroma roll-off ────────────────────────
    // A camera's brightest values lose colour on the way to white — dye layers and
    // sensor channels clip in turn, so a hot warm surface arrives as pale cream, not
    // as saturated yellow. ACES gives us that for free, and then the FLAT
    // `tonemapSaturation` multiply above takes it straight back out (it lerps away
    // from luma by the same factor at 0.95 as at 0.2). Roll the chroma back off, but
    // only at the top of the scale, so the midtone chroma that multiply exists for
    // survives. 0 (DEFAULT) ⇒ the branch never runs ⇒ byte-identical.
    if (tmf(13u) && (frame.highlightChromaRolloff > 0.0)) {
        float hl = dot(mapped, float3(0.2126, 0.7152, 0.0722));
        // Weight starts at mid-grey and reaches full at white, so a correctly-exposed
        // midtone is untouched and only the shoulder loses colour.
        float w = smoothstep(0.45, 1.0, hl) * frame.highlightChromaRolloff;
        mapped = max(mix(mapped, float3(hl), w), 0.0);
    }
    // ── Photographic finish: split tone (shadow / highlight temperature) ──────
    // Two temperatures on one image, masked by luma. Real interiors read as
    // photographs partly because their shadows are lit by a DIFFERENT illuminant
    // from their highlights (skylight in the shadow, tungsten in the pool), and a
    // renderer whose whole frame rides one white balance has no way to say that.
    // Reuses `whiteBalanceGain` — the same curve as the global control, normalized to
    // unit luma, so this shifts hue without changing exposure. 6500/6500 (DEFAULTS)
    // ⇒ both gains are exactly (1,1,1) ⇒ the branch never runs ⇒ byte-identical.
    if (tmf(14u) && (frame.shadowTemperatureK != 6500.0 || frame.highlightTemperatureK != 6500.0)) {
        float sl = dot(mapped, float3(0.2126, 0.7152, 0.0722));
        float shadowW = 1.0 - smoothstep(0.0, 0.5, sl);
        float highW   = smoothstep(0.5, 1.0, sl);
        float3 g = mix(float3(1.0), whiteBalanceGain(frame.shadowTemperatureK), shadowW)
                 * mix(float3(1.0), whiteBalanceGain(frame.highlightTemperatureK), highW);
        mapped = saturate(mapped * g);
    }

    // ── Axial chromatic aberration ("purple fringing") ────────────────────────
    // Longitudinal CA: a real lens focuses wavelengths at slightly different
    // depths, so high-contrast edges grow a coloured halo — classically violet on
    // the dark side of a bright edge and green on the bright side. Frame-uniform
    // (unlike the radial lateral CA at the top of this pass). We detect luminance
    // edges in the HDR input, compress the (unbounded HDR) gradient to 0..1, then
    // tint: a 5-tap Laplacian's sign decides dark side (tint) vs bright side
    // (complement). 0 strength → the branch never runs (exact no-op).
    if (tmf(15u) && (frame.fringe > 0.0)) {
        float2 px = invInSize;
        float lC = dot(float3(inHDR.sample(downSampler, in.uv).rgb),                       float3(0.2126, 0.7152, 0.0722));
        float lL = dot(float3(inHDR.sample(downSampler, in.uv - float2(px.x, 0.0)).rgb),   float3(0.2126, 0.7152, 0.0722));
        float lR = dot(float3(inHDR.sample(downSampler, in.uv + float2(px.x, 0.0)).rgb),   float3(0.2126, 0.7152, 0.0722));
        float lU = dot(float3(inHDR.sample(downSampler, in.uv - float2(0.0, px.y)).rgb),   float3(0.2126, 0.7152, 0.0722));
        float lD = dot(float3(inHDR.sample(downSampler, in.uv + float2(0.0, px.y)).rgb),   float3(0.2126, 0.7152, 0.0722));
        float gx = lR - lL;
        float gy = lD - lU;
        float edge = sqrt(gx * gx + gy * gy);
        edge = edge / (edge + 1.0);                       // compress HDR contrast → 0..1
        float lap = (lL + lR + lU + lD) - 4.0 * lC;       // > 0 on the dark side of a bright edge
        // Tint comes in as sRGB (picked by eye in the UI); `mapped` is linear, so
        // decode before adding (sister of the known solid-colour sRGB→linear bug).
        float3 tintSRGB = (lap >= 0.0)
            ? float3(frame.fringeTintR, frame.fringeTintG, frame.fringeTintB)
            : (1.0 - float3(frame.fringeTintR, frame.fringeTintG, frame.fringeTintB));
        float3 tintLinear = pow(tintSRGB, 2.2);
        mapped = saturate(mapped + tintLinear * (edge * frame.fringe * 0.5));
    }

    // ── Vignette ────────────────────────────────────────────────────────────
    // Optical lens falloff: brightness tapers toward the frame corners. `extent`
    // is the normalised radius (fraction of the half-diagonal) that stays fully
    // bright; beyond it the image is multiplied down by a smoothstep ramp toward
    // (1 - strength) at the very corner. 0 strength → exact no-op.
    if (tmf(16u) && (frame.vignetteStrength > 0.0)) {
        float2 d = in.uv - 0.5;
        float r = length(d) * 1.41421356;            // 0 centre → 1 corner
        float ext = clamp(frame.vignetteExtent, 0.0, 0.99);
        float v = smoothstep(ext, 1.0, r);           // 0 inside extent → 1 at corner
        float fall = 1.0 - frame.vignetteStrength * v;
        mapped *= max(fall, 0.0);
    }

    // ── Film grain ──────────────────────────────────────────────────────────
    // Per-frame film-stock grain: high-frequency noise reseeded every frame (so it
    // reads as natural grain, NOT a crawling low-frequency pattern), modulated by
    // luminance so it peaks in the mids and fades in highlights/blacks the way real
    // film does. `filmGrainSize` quantises the sampling grid into cells of that many
    // output pixels. 0 strength → exact no-op.
    if (tmf(17u) && (frame.filmGrainStrength > 0.0)) {
        float cell = max(frame.filmGrainSize, 1.0);
        float2 gpf = floor(max(in.position.xy, 0.0) / cell);
        // ── The hash is an INTEGER bit mix, not `fract(sin(...))` ────────────────
        // It used to be
        //     fract(sin(dot(gp, float2(12.9898, 78.233)) + frame.time * 91.7) * 43758.5453)
        // and that form is unconditionally broken for any host whose clock is not near
        // zero. The ONLY spatial term is `dot(gp, k)` — at most ~3.4e4 over a 480×360
        // frame, and just 13.0 (x) / 78.2 (y) between NEIGHBOURING pixels. It was added
        // to `frame.time * 91.7`, which is unbounded, and the sum was then handed to
        // `sin`, whose argument reduction has no precision left to resolve a 13-wide step
        // riding on 3e7. `n` therefore collapses to a CONSTANT, and "grain" degenerates
        // into a flat `-0.5 * strength * mask` DARKENING of the whole frame — the exact
        // opposite of grain, which is zero-mean and high-frequency by definition.
        //
        // MEASURED on the real Metal path (Daydream Home fixture house, 480×360, grain
        // dial at the top ⇒ strength 0.20), sweeping `frame.time` alone:
        //     t =      0    high-freq energy +10.19   mean luma  −0.62   ← healthy grain
        //     t =    1e4                     +10.47              −1.08
        //     t =    1e5                      +8.33              −5.60   ← degrading
        //     t = 3.4e5                       +0.21             −19.93   ← no noise at all
        // 3.4e5 s is not exotic: it is `CACurrentMediaTime()` on a Mac that has been awake
        // four days, which is what this app hands `renderer.time`. The effect died silently
        // as a function of the USER'S UPTIME.
        //
        // A bit hash has no magnitude sensitivity — every input bit is mixed, so the pixel
        // coordinate can never be swallowed by a large time term. Time enters as its own
        // mixed word rather than as an addend inside a transcendental, and it is taken as
        // RAW IEEE BITS (`as_type`), which extracts the most decorrelation the host's
        // `float` clock can carry: any two frames whose `frame.time` differ at all reseed.
        uint2 gp = uint2(gpf);
        uint  t  = as_type<uint>(frame.time);
        // FOUR draws from the same bit mix, salted per draw: one shared luminance term plus
        // an independent term per channel. A salt of 0 reproduces the original hash exactly,
        // so the shared term is the grain this used to emit.
        float n[4];
        for (uint c = 0; c < 4; ++c) {
            uint h = (gp.x * 73856093u) ^ (gp.y * 19349663u) ^ (t * 83492791u)
                   ^ (c * 2654435761u);
            h ^= h >> 16; h *= 0x7feb352du;
            h ^= h >> 15; h *= 0x846ca68bu;
            h ^= h >> 16;
            n[c] = float(h) * (1.0 / 4294967296.0) - 0.5;   // uniform ∈ [-0.5, 0.5)
        }
        // ── Grain has COLOUR (DH-0880) ───────────────────────────────────────────
        // One scalar added to all three channels is pure luminance noise, which is what
        // video noise looks like. Film grain is per-dye-layer: three emulsion layers with
        // independent silver, only partly correlated, and that faint chroma shimmer is a
        // large part of why grain reads as film. 0.80 shared leaves ~24 % of each channel's
        // amplitude independent — present, not a party trick. The `norm` keeps the total
        // per-channel variance equal to the old monochrome grain's, so the strength dial
        // means what it always meant.
        const float kShared = 0.80, kOwn = 1.0 - kShared;
        const float norm = 1.0 / sqrt(kShared * kShared + kOwn * kOwn);
        float3 nRGB = (kShared * n[0] + kOwn * float3(n[1], n[2], n[3])) * norm;
        // ── …and it is not a symmetric parabola ──────────────────────────────────
        // Negative grain is roughly constant in DENSITY, so through the print the visible
        // granularity peaks in the mid-to-LOW tones with a long tail into the shadows and a
        // short one into the highlights, where the dye is thin. Asymmetric on purpose.
        //
        // "Visible" is the operative word, so the mask AND the noise both live in the
        // ENCODED (sRGB) domain — the code values the viewer sees. Daydream DH-0958: the
        // first cut of this mask was evaluated on LINEAR luma and its noise added in linear,
        // so the store's OETF — ~1.8× steeper at a shaded wall (linear 0.09) than at a lit
        // sheet — amplified the darks a second time on top of the mask's own shadow tail.
        // Measured on a settled bedroom at dial 0.18: 6.3 code values of grain on the
        // sRGB 70–110 walls (44 % of the frame) against 2.5 under the old `4·l·(1−l)` and
        // 1.3–1.6 of ray-traced sampling noise — the grain read as a noisy render. Per
        // channel in linear it also swung a saturated surface's DARK channel hardest (the
        // blue of an orange wall), which is colour speckle, not dye-layer grain.
        //
        // Flat across the lower mids (sRGB ≈ 77–140), a long tail to black, a shorter one to
        // white. Calibration: at 18 % grey (encoded 0.461, inside the plateau) the swing
        // equals the old linear parabola's there — 4·0.18·0.82 × the OETF slope at 0.18 =
        // 0.7057 — so the strength dial means what it always did at the photographic
        // reference. Same bedroom, same dial: ~1.8 on the walls, 0.8 in highlights.
        const float kMidGreyEncodedGain = 0.7057;
        float3 enc = illumiSRGBEncode(mapped);
        float lumE = illumiSRGBEncode(float3(dot(mapped, float3(0.2126, 0.7152, 0.0722)))).x;
        float mask = smoothstep(0.0, 0.30, lumE) * (1.0 - smoothstep(0.55, 1.0, lumE));
        enc = saturate(enc + nRGB * (frame.filmGrainStrength * kMidGreyEncodedGain * mask));
        mapped = illumiSRGBDecode(enc);
    }

    // ── Colour-grade LUT (issue #65) ──────────────────────────────────────────
    // A 3D LUT applied in DISPLAY space: encode the linear `mapped` to ~sRGB, look
    // it up in the LUT cube (the standard .cube authoring space), decode back to
    // linear, and blend by `colorLUTAmount`. Half-texel correction keeps the
    // lookup inside texel centres so the trilinear filter doesn't clamp-bias the
    // extremes. 0 amount → exact no-op (and the identity-baked default LUT is a
    // no-op even at amount 1).
    if (tmf(18u) && (frame.colorLUTAmount > 0.0)) {
        constexpr sampler lutSampler(filter::linear, address::clamp_to_edge, coord::normalized);
        float  n   = max(frame.colorLUTSize, 2.0);
        float3 src = pow(saturate(mapped), float3(1.0 / 2.2));     // linear → ~sRGB
        float3 uvw = src * ((n - 1.0) / n) + (0.5 / n);           // half-texel inset
        float3 graded = float3(colorLUT.sample(lutSampler, uvw).rgb);
        graded = pow(saturate(graded), float3(2.2));               // ~sRGB → linear
        mapped = mix(mapped, graded, saturate(frame.colorLUTAmount));
    }

    // ── Phase 4.39: debanding dither ──────────────────────────────────────────
    // The output attachment is 8-bit `bgra8Unorm_srgb`. A smooth lit gradient
    // (e.g. the room's off-white walls) quantises into discrete 8-bit steps →
    // visible horizontal contour banding. The standard AAA fix is a triangular-
    // PDF (TPDF) dither of ±1 LSB applied before the store: it decorrelates the
    // quantisation error so the eye spatially averages the gradient back to
    // smooth. The dither must be in the SAME space as the quantisation — i.e.
    // applied to the sRGB-encoded value, since the GPU store quantises after
    // the sRGB OETF. We approximate the sRGB encode, dither, and decode back to
    // linear (the attachment re-encodes on store).
    //
    // TPDF = (two independent uniform randoms) differenced → triangular noise,
    // which is the optimal dither distribution (flat error, no noise modulation).
    if (tmf(19u) && (frame.debandDitherEnabled != 0u)) {
        // Interleaved-gradient-noise hashes for two decorrelated uniform samples.
        float2 px = in.position.xy;
        float n0 = fract(52.9829189 * fract(dot(px, float2(0.06711056, 0.00583715))));
        float n1 = fract(52.9829189 * fract(dot(px + 113.0, float2(0.06711056, 0.00583715))));
        float tpdf = (n0 + n1) - 1.0;                    // ∈ [-1, 1], triangular
        if (tonemapDither(frame) == 2u) {
            // Opt-in (`debandDitherExactSRGB`): dither in the store's REAL sRGB encoding. The
            // legacy pow(1/2.2) below is up to ~5× steeper than the OETF's linear toe, so its
            // ±1 LSB shrinks to ±0.2–0.5 of a real code in the lowest codes — exactly where a
            // night frame's walls live.
            float3 srgb = saturate(illumiSRGBEncode(mapped) + tpdf * (1.0 / 255.0));
            mapped = illumiSRGBDecode(srgb);
        } else if (kTonemapLive) {
            // The same step taken along the curve's slope: one power, not two.
            mapped = saturate(mapped + 2.2 * pow(mapped, float3(1.0 - 1.0 / 2.2)) * (tpdf * (1.0 / 255.0)));
        } else {
            float3 srgb = pow(mapped, float3(1.0 / 2.2));   // approx sRGB encode
            srgb += tpdf * (1.0 / 255.0);                    // ±1 LSB at 8-bit
            mapped = pow(saturate(srgb), float3(2.2));       // decode back to linear
        }
    }

    // ── Diagram cross-fade ───────────────────────────────────────────────────
    // Partial strengths only (full strength returned above, before the tone chain).
    // The blend is against the FINISHED image, so dragging the dial reads as the
    // photograph resolving into a drawing rather than as two half-graded images.
    if (tmf(2u) && (frame.diagramParams.x > 0.0)) {
        float3 diagram = illumiDiagramColor(in.uv, frame, gAlbedoMet, gNormalRgh, gDepth);
        mapped = mix(mapped, diagram, saturate(frame.diagramParams.x));
    }

    // Write LINEAR. The output attachment is `.bgra8Unorm_srgb`, so the GPU
    // store applies the sRGB OETF (with sRGB-distributed 8-bit precision in
    // the darks). SceneKit then samples that sRGB texture as `background.
    // contents`, decodes it back to linear, and applies its OWN output sRGB
    // encode for the bgra8Unorm drawable — one correct round-trip. A manual
    // `pow(1/2.2)` here used to double-encode against SceneKit's pass, which
    // washed out blacks and flattened chroma (issue: Illuminatorama colours
    // read desaturated vs the SCN-native `+` scenes).
    if (kTonemapHDR) mapped *= illumiHDRGain(hdrSceneY, hdrSdrY, kTonemapHDRHeadroom);   // DH-1374 (float target)
    return float4(mapped, 1.0);
}

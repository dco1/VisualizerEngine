#pragma once
// ── SCULPTED CUMULUS (Daydream DH-1893) ─────────────────────────────────────────────────────
//
// The cumulus deck's shape and light, BAKED instead of re-derived from noise at every sample.
// Included by VolumetricSky.metal after the cumulus helpers it builds on (`cumulusWeather`,
// `cumulusColumn`, `cumulusWarp`, `cumulusMS`, `hg`, `volSampler`, `SkyUniforms`).
//
// Why (docs/research/cloud-papers/NOTES.md (f), Cloud Lab): the procedural deck thresholds a
// noise field, so a cloud's outline is whatever level set the noise statistics allow — amoebas,
// plates, rows — and every lit sample marches toward the sun through ~20 evaluations of that
// field. Here:
//   1. SCAFFOLD — each world cell (`grid.x` metres) may hold one cumulus and a few small scraps.
//      A cumulus is BUBBLE-STACKED: a flattened base layer, medium bubbles dropped onto the pile
//      under a dome profile (each lands as a turret with a crease around it), then small lobes on
//      the turrets' upper faces. Sized so its footprint carries the local cover the procedural
//      deck's weather + convective-cell fields give (projected cover ≈ Coverage), so the
//      coverage and tower levers keep their meaning. `cloudSculptPuffs`, one thread per cell.
//   2. FIELD — a signed distance (metres, POSITIVE INSIDE) to the smooth union of the puffs, cut
//      flat at the condensation level, with the low-frequency billows added, baked into three
//      camera-centred clipmap levels. `cloudSculptField`.
//   3. LIGHT — per level, at half the field's resolution: the optical depth toward the light by a
//      cone march through the mass volume's mips (band-limited, so it cannot posterize; capped at
//      ~4 km and read narrow, because averaged mass over-shadows — Jensen), the open
//      sky above, the open air below, and the "lit mass" (density × how lit it is) whose mips
//      give the light bounced from neighbouring lobes. `cloudSculptMass` + `cloudSculptLight`.
//   4. SAMPLE — the camera march reads the field (+ fine detail only within a band of the
//      surface) and the light volume (+ a short march through the field to ~190 m, which shades
//      one lobe with the next — the volume's 47 m voxels cannot). The
//      dome kernels and the in-view pass both use these, so live and export agree.
//
// The bake writes the boxes it used into `CloudSculptParams` (`cloudSculptSetup`), and every
// reader takes them from there, so a camera that moves between bake and read cannot misalign them.

constant int kSculptLevels = 3;

struct CloudSculptParams {
    float4 box[3];      // xz centre (written by setup), half extent (m), field voxel (m)
    float4 lightVoxel;  // xyz = light voxel (m) per level, w = mass/light vertical layers
    float4 slab;        // y min, y max of the volumes (m), cloud base, cloud top
    float4 grid;        // cell size (m), cells per side, puffs per cell, enabled (1/0)
    int4   cellBase;    // world index of cell (0, 0) (written by setup); z = field layers
    float4 shape;       // edge outside (m), edge inside (m), surface detail amplitude (m), macro billow amplitude (m)
    float4 lightDir;    // xyz toward the light the volume is lit by (written by setup), w = 1 sun / 0 moon
    float4 tune;        // x = cloud size scale, y = indirect gain, z = sky-cone gain, w = ground-cone gain
    float4 snap;        // xyz camera position the boxes were centred on (written by setup), w = unused
};

struct CloudSculpt {
    texture3d<float, access::sample> field0;
    texture3d<float, access::sample> field1;
    texture3d<float, access::sample> field2;
    texture3d<float, access::sample> light0;
    texture3d<float, access::sample> light1;
    texture3d<float, access::sample> light2;
    constant CloudSculptParams* p;
    // The deck's drift now (m). The volumes are baked in the WIND FRAME (where the puffs live), so a
    // drifting deck re-reads them shifted instead of re-baking them (DH-1893).
    float2 wind;
};
// A world point in the volumes' (wind) frame.
inline float3 sculptWindFrame(float3 p, thread const CloudSculpt &cs) {
    return float3(p.x - cs.wind.x, p.y, p.z - cs.wind.y);
}

constexpr sampler sculptSampler(filter::linear, mip_filter::linear, address::clamp_to_edge, coord::normalized);

inline bool sculptOn(thread const CloudSculpt &cs) { return cs.p->grid.w > 0.5f; }

// Normalized texture coordinate of `p` in level `l` (x = world x, y = world z, z = height).
inline float3 sculptUV(float3 p, constant CloudSculptParams &sp, int l) {
    float4 b = sp.box[l];
    float2 xz = (p.xz - b.xy) / (2.0f * b.z) + 0.5f;
    return float3(xz.x, xz.y, (p.y - sp.slab.x) / max(sp.slab.y - sp.slab.x, 1e-3f));
}
// 1 well inside level `l`, falling to 0 over its outer 12 %: where a finer level hands over.
inline float sculptLevelWeight(float3 uv) {
    float2 e = abs(uv.xy - 0.5f) * 2.0f;
    return 1.0f - smoothstep(0.86f, 0.98f, max(e.x, e.y));
}

inline float sculptFieldTap(thread const CloudSculpt &cs, int l, float3 uv) {
    if (l == 0) return cs.field0.sample(sculptSampler, uv, level(0.0f)).r;
    if (l == 1) return cs.field1.sample(sculptSampler, uv, level(0.0f)).r;
    return cs.field2.sample(sculptSampler, uv, level(0.0f)).r;
}
inline float4 sculptLightTap(thread const CloudSculpt &cs, int l, float3 uv, float lod) {
    if (l == 0) return cs.light0.sample(sculptSampler, uv, level(lod));
    if (l == 1) return cs.light1.sample(sculptSampler, uv, level(lod));
    return cs.light2.sample(sculptSampler, uv, level(lod));
}

constant float kSculptFar = -400.0f;   // the field's value far from every cloud (m)

// Signed distance (m, positive inside) from the finest level that holds `p`, blended into the
// next level across the finer one's rim. Outside every level: far.
inline float sculptField(float3 pWorld, thread const CloudSculpt &cs) {
    constant CloudSculptParams &sp = *cs.p;
    float3 p = sculptWindFrame(pWorld, cs);
    float d = kSculptFar, wLeft = 1.0f, acc = 0.0f;
    for (int l = 0; l < kSculptLevels && wLeft > 1e-3f; ++l) {
        float3 uv = sculptUV(p, sp, l);
        float w = (l == kSculptLevels - 1) ? 1.0f : sculptLevelWeight(uv);
        if (any(uv.xy < 0.0f) || any(uv.xy > 1.0f)) continue;
        float t = sculptFieldTap(cs, l, uv);
        acc += wLeft * w * t;
        wLeft *= 1.0f - w;
    }
    return wLeft >= 0.999f ? d : acc + wLeft * d;
}

// The light volume (optical depth toward the light, open sky, lit mass, open air below) at `p`,
// read at `lodVox` light voxels of the finest level holding it. Outside: fully lit, open.
inline float4 sculptLight(float3 pWorld, float lod, thread const CloudSculpt &cs) {
    constant CloudSculptParams &sp = *cs.p;
    float3 p = sculptWindFrame(pWorld, cs);
    float4 acc = float4(0.0f);
    float wLeft = 1.0f;
    for (int l = 0; l < kSculptLevels && wLeft > 1e-3f; ++l) {
        float3 uv = sculptUV(p, sp, l);
        if (any(uv.xy < 0.0f) || any(uv.xy > 1.0f)) continue;
        float w = (l == kSculptLevels - 1) ? 1.0f : sculptLevelWeight(uv);
        // A coarser level's voxel is bigger: the same footprint is a lower mip there.
        float lodL = max(0.0f, lod - log2(sp.lightVoxel[l] / sp.lightVoxel.x));
        acc += wLeft * w * sculptLightTap(cs, l, uv, lodL);
        wLeft *= 1.0f - w;
    }
    return acc + wLeft * float4(0.0f, 1.0f, 0.0f, 1.0f);
}

// Liquid water grows with height above the base (near-adiabatic): the procedural deck's ramp.
inline float sculptWaterRamp(float h) { return mix(0.30f, 1.25f, smoothstep(0.0f, 0.75f, h)); }

// DENSITY = an ENVELOPE carved by EROSION, both in density space (Schneider's Nubis remap; the
// procedural deck's core ramp + billows). The first build put density on a 13 m shell —
// smoothstep(-3, 10, d) — so every cloud was a solid cotton ball with a uniformly fuzzy rim, and
// Danny judged the deck less realistic than the procedural one (2026-12-13). Now:
//   envelope: 0 at `shape.x` m outside the surface, rising over `shape.x + shape.y` m to 1 deep
//             inside — a cloud thins toward its edge, so its margin is translucent and its core dense;
//   erosion:  Worley octaves (periods 260 / 90 / 32 / 12 m) remove density where the envelope is
//             thin, so edges tear into cauliflower lobes above and threads near the base, while the
//             core only gains tone. Strength `shape.z` (0…1) × the Erosion setting.
inline float sculptEnvelope(float d, constant CloudSculptParams &sp) {
    float t = saturate((d + sp.shape.x) / (sp.shape.x + sp.shape.y));
    return t * (2.0f - t);   // ease-out: a defined margin, then a slow climb to the core
}
constant float kSculptLodPerM = 0.006f;   // band-limit footprint per metre of range (see sculptErosion)
inline float sculptErosionK(constant CloudSculptParams &sp, constant SkyUniforms &u) {
    return saturate(sp.shape.z) * saturate(u.cloudShape.z * 1.4f);
}
inline float sculptRemap(float env, float e, float k) {
    float c = e * k;
    return saturate((env - c) / max(1.0f - c, 0.05f));
}
// The density a light-march / bake reads: the envelope eroded by the octaves' MEAN.
inline float sculptMaskCoarse(float d, float k, constant CloudSculptParams &sp) {
    return sculptRemap(sculptEnvelope(d, sp), 0.45f, k);
}

// Worley, plain (threads, wisps) in the lowest fifth of the slab, inverted (round lobes, high
// in the creases) above it.
inline float sculptBillow(float n, float h) {
    float w = saturate((n - 0.2f) * 1.8f);
    return mix(w, 1.0f - w, smoothstep(0.08f, 0.25f, h));
}
// The erosion field 0…1 (mean ~0.45). `hd` 0…2 adds the two finest octaves the pixel resolves;
// a missing octave contributes its mean, so a coarse sample and a fine one agree on average.
inline float sculptErosion(float3 p, float h, float hd, constant SkyUniforms &u,
                           texture3d<float, access::sample> noiseVol) {
    // BAND LIMIT (DH-1893 r8): the dome marches an unjittered train of 20-150 m steps (~1.2 % of
    // the range along the low rays), so a 20-40 m tongue the 90 m octave leaves at a distant rim
    // is hit by one texel's train and missed by the next — crumbs along every far rim. An octave
    // fades to its mean as its period drops from 6 to 3 "steps" of 0.6 % of the range.
    float px = max(length(p - u.cameraPos.xyz) * kSculptLodPerM, 1.0f);
    float wA = saturate((260.0f / px - 3.0f) / 3.0f), wB = saturate((90.0f / px - 3.0f) / 3.0f);
    float2 wind = u.windTime.xy * u.windTime.z * u.windTime.w;
    float3 q = float3(p.x - wind.x, p.y, p.z - wind.y);
    float nb = noiseVol.sample(volSampler, q * (1.0f / 700.0f) + float3(0.61f, 0.23f, 0.47f)).b;
    float3 qa = float3(q.x, q.y * 1.2f, q.z) * (1.0f / 260.0f) + 0.6f * (nb - 0.62f) + float3(0.31f, 0.17f, 0.73f);
    float a = noiseVol.sample(volSampler, qa).a;
    float3 qb = float3(q.x * 0.866f - q.z * 0.5f, q.y * 1.3f, q.x * 0.5f + q.z * 0.866f) * (1.0f / 90.0f)
              + 0.35f * (a - 0.45f) + float3(0.57f, 0.43f, 0.11f);
    float b = noiseVol.sample(volSampler, qb).a;
    float e = 0.55f * mix(0.45f, sculptBillow(a, h), wA) + 0.34f * mix(0.45f, sculptBillow(b, h), wB);
    float fine = 0.11f * 0.45f;
    if (hd > 0.0f) {
        float3 qc = float3(q.x * 0.34f + q.z * 0.94f, q.y * 1.1f, -q.x * 0.94f + q.z * 0.34f) * (1.0f / 32.0f)
                  + 0.3f * (b - 0.45f) + float3(0.13f, 0.71f, 0.29f);
        float c = sculptBillow(noiseVol.sample(volSampler, qc).a, h);
        float fc = mix(0.45f, c, saturate(hd) * saturate((32.0f / px - 3.0f) / 3.0f));
        float fe = 0.45f;
        if (hd > 1.0f) {
            float ee = sculptBillow(noiseVol.sample(volSampler, qc * 2.67f + float3(0.41f, 0.05f, 0.83f)).a, h);
            fe = mix(0.45f, ee, saturate(hd - 1.0f));
        }
        fine = 0.08f * fc + 0.03f * fe;
    }
    return e + fine;
}

// NUB23 p118's final sharpen: pow(density, <1) lifts the thin eroded margin toward the core's
// density, so a lobe ends in an EDGE rather than a fog — the remap alone leaves a linear ramp
// that reads as a fuzzy rim. The exponent relaxes toward 1 at the base, where wisps should stay
// thin; and density itself rises with height (HZD15 pp. 37-38), so a base is translucent and
// greyer while tops are hard and bright.
inline float sculptSharpen(float dn, float h, float far, constant CloudSculptParams &sp) {
    float top = smoothstep(0.05f, 0.35f, h);
    // Relaxed with range (`far` 0 near … 1 beyond ~8 km): a hard edge seen by one unjittered ray
    // per dome texel is a staircase; far off the soft remap ramp is the edge the march can carry.
    float ex = mix(mix(0.80f, 0.45f, top), 1.0f, far);
    return pow(dn, ex) * mix(0.65f, 1.0f, smoothstep(0.0f, 0.45f, h));
}

// The sculpted deck's density at `p`, in the procedural deck's units (0 … ~1.25 before
// `cloudShape.y`). `hd` < 0: the coarse mask a light march or probe needs (no erosion taps).
inline float sculptDensity(float3 p, float hd, constant SkyUniforms &u,
                           texture3d<float, access::sample> noiseVol, thread const CloudSculpt &cs) {
    constant CloudSculptParams &sp = *cs.p;
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y;
    if (p.y < sp.slab.x || p.y > sp.slab.y) return 0.0f;
    float h = saturate((p.y - baseY) / max(topY - baseY, 1e-3f));
    float d = sculptField(p, cs);
    // The rim band widens with distance (DH-1893 r8): 40 m is far thinner than the dome march's
    // steps 10 km out, so whether a step lands in it is a coin toss per texel. At least ~0.8 % of
    // the range wide, the train integrates it.
    float ox = max(sp.shape.x, 1.4f * kSculptLodPerM * length(p - u.cameraPos.xyz));
    if (d <= -ox) return 0.0f;                              // clear air: one tap
    float k = sculptErosionK(sp, u);
    if (hd < 0.0f) return sculptMaskCoarse(d, k, sp) * sculptWaterRamp(h);
    float te = saturate((d + ox) / (ox + sp.shape.y));
    float env = te * (2.0f - te);
    float far = smoothstep(3000.0f, 8000.0f, length(p - u.cameraPos.xyz));
    return sculptSharpen(sculptRemap(env, sculptErosion(p, h, hd, u, noiseVol), k), h, far, sp)
         * sculptWaterRamp(h);
}

// Everything that lights one sculpted sample: the procedural `cumulusSampleLight`'s terms, with
// the optical depth, open sky and open air read from the light volume, plus light bounced off
// lit neighbouring lobes (the lit-mass mips). `fill` = the shared two-hemisphere sky fill.
inline float3 cumulusFill(float3 pos, thread const CumulusLightIn &L, float vis, float fillFloor,
                          constant SkyUniforms &u);
inline float3 sculptSampleLight(float3 pos, thread const CumulusLightIn &L, float hd, float jit,
                                constant SkyUniforms &u, texture3d<float, access::sample> noiseVol,
                                thread const CloudSculpt &cs) {
    constant CloudSculptParams &sp = *cs.p;
    float3 Ld = sp.lightDir.xyz;
    // The light volume's voxel holds the optical depth from its centre on; the first ~35 m —
    // what shapes the surface a sample sits on — is marched here through the full-detail field.
    // Then out to ~190 m through the distance field alone (one tap each): the light volume's
    // 47 m voxels are too coarse to shade the 60–150 m bulges that make a cumulus read, so the
    // shadow one lobe throws on the next is marched here, the field being cheap to read.
    constexpr float kNear = 30.0f, kMid = 190.0f;
    float tn = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float s = kNear * (float(k) + fract(jit + float(k) * 0.618034f)) / 3.0f;
        // The two finest octaves (32 / 12 m) shape what the eye sees, not the 10 m light steps:
        // their means here (hd 0) — six noise taps a lit sample, the same shading.
        tn += sculptDensity(pos + Ld * s, min(hd, 0.0f), u, noiseVol, cs) * (kNear / 3.0f);
    }
    float t0 = kNear;
    for (int k = 0; k < 5; ++k) {
        float t1 = kNear + (kMid - kNear) * pow(float(k + 1) / 5.0f, 1.4f);
        float s = mix(t0, t1, fract(jit + float(k) * 0.381966f));
        tn += sculptDensity(pos + Ld * s, -1.0f, u, noiseVol, cs) * (t1 - t0);
        t0 = t1;
    }
    float4 lv = sculptLight(pos + Ld * kMid, 0.0f, cs);
    float od = (tn + lv.x) * u.cloudShape.y * 0.4f;
    float3 c = float3(0.0f);
    float3 irr = sp.lightDir.w > 0.5f ? L.sunIrr : float3(0.62f, 0.70f, 0.92f) * L.moonGain;
    bool active = sp.lightDir.w > 0.5f ? L.sunActive : L.moonActive;
    float cosA = sp.lightDir.w > 0.5f ? L.cosT : L.cosM;
    if (active) {
        c += irr * cumulusMS(od, cosA, L.gF, L.gB, L.absK, max(L.msStrength, 0.0f));
        float tau = od * L.absK;
        float tdiff = max(1.0f / (1.0f + 0.11f * tau) - exp(-tau), 0.0f);
        float covD = saturate(u.cloudShape.x);
        c += irr * (tdiff * max(Ld.y, 0.0f) * 0.30f * mix(0.30f, 1.0f, covD * covD * covD));
        // Light bounced off LIT NEIGHBOURS (Bouthors 2008: a cloud is lit by its own lit
        // surfaces): the lit-mass channel at two radii (mips ~2 and ~3.5 of the light volume),
        // the wider one lifted toward the light. Why a fold between two sunlit domes glows.
        float near = sculptLight(pos, 2.0f, cs).z;
        float wide = sculptLight(pos + Ld * 120.0f, 3.5f, cs).z;
        c += irr * (near * 0.35f + wide * 0.55f) * sp.tune.y * max(L.msStrength, 0.0f);
    }
    // Open sky above and open air below from the light volume's cones (the procedural deck's
    // up / down probes, band-limited).
    float vis = pow(saturate(lv.y), sp.tune.z);
    // Sky occlusion at the LOBE scale (DH-1896): the open-sky cone above is read from 47 m light
    // voxels, so a crease between two turrets sees as much sky as their crowns and the inside of
    // a cloud reads one tone. Four field taps up and out (70-130 m): the part of the upper
    // hemisphere that lies inside a neighbouring lobe is sky this sample does not see.
    float occ = saturate(sculptField(pos + float3(0.0f, 70.0f, 0.0f), cs) / 90.0f) * 0.34f
              + saturate(sculptField(pos + float3(92.0f, 80.0f, 0.0f), cs) / 90.0f) * 0.22f
              + saturate(sculptField(pos + float3(-46.0f, 80.0f, 80.0f), cs) / 90.0f) * 0.22f
              + saturate(sculptField(pos + float3(-46.0f, 80.0f, -80.0f), cs) / 90.0f) * 0.22f;
    vis *= 1.0f - 0.6f * occ;
    float visDn = pow(saturate(lv.w), sp.tune.w);
    return c + cumulusFill(pos, L, vis, 0.12f + 0.40f * visDn, u);
}

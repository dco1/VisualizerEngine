#pragma once
// ── SCULPTED CUMULUS BAKE (Daydream DH-1893) — see CloudSculpt.h for the design ─────────────
// Encoded by VolumetricCloudRenderer+Sculpt.swift, in this order, in the bake's command buffer:
//   cloudSculptSetup (1 thread) → cloudSculptPuffs (one thread per cell) → cloudSculptField × 3
//   levels → cloudSculptMass × 3 → mips → cloudSculptLight × 3 → mips.

constant int kSculptPuffsMax = 40;

inline uint sculptHash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
struct SculptRng {
    uint s;
    float next() { s = sculptHash(s + 0x9e3779b9u); return float(s >> 8) * (1.0f / 16777216.0f); }
};


// The boxes, the cell grid and the light the volumes are lit by — from the uniforms of THIS bake,
// written where every reader takes them.
kernel void cloudSculptSetup(device CloudSculptParams &sp [[buffer(0)]],
                             constant SkyUniforms &u      [[buffer(1)]],
                             constant float4 *centres     [[buffer(2)]],
                             uint tid                     [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    // The boxes' centres in the WIND frame, snapped to two light voxels by the host — which keys
    // each level's bake on them, so a level is re-baked only when its box moves (DH-1893).
    for (int l = 0; l < kSculptLevels; ++l) sp.box[l].xy = centres[l].xy;
    float S = sp.grid.x;
    float2 lo = sp.box[kSculptLevels - 1].xy - sp.box[kSculptLevels - 1].z;
    sp.cellBase.xy = int2(floor(lo / S)) - 1;
    float3 sun = -u.sunDir.xyz;
    bool sunUp = sun.y > -0.02f;
    sp.lightDir = float4(sunUp ? normalize(sun) : normalize(u.moonParams.xyz), sunUp ? 1.0f : 0.0f);
    sp.snap = float4(u.cameraPos.xyz, 0.0f);
    // ON only once a bake has run: the volumes start as uninitialised private memory, and a pass
    // that reads the deck before the first dome bake (the shadow map, the in-view pass) must see
    // the procedural deck instead. The host never writes `grid.w`.
    sp.grid.w = 1.0f;
}

// The cell- or block-sized cumulus: bubble-stacked puffs into pc/pr (at most KM). `big` = a 2 × 2
// block's cloud (see cloudSculptPuffs).
struct SculptMain { float R; float H; float3 C; int m; };
inline SculptMain sculptMainCloud(thread SculptRng &rng, float2 c0, float lc, float weather, bool big,
                                  float S, float baseY, float thick, int KM,
                                  constant CloudSculptParams &sp, constant SkyUniforms &u,
                                  thread float4 *pc, thread float4 *pr) {
    float R = 0.0f, H = 0.0f;
    float3 C = float3(c0.x, baseY, c0.y);
    int m = 0;
    // Log-normal spread (a factor of ~3 between neighbours), so the field is not a row of twins.
    // Sized so its footprint (~0.43 π R² measured: lobes, elongation, overlap) carries the local cover:
    // the deck covers what Coverage says, and the weather decides where the big ones gather.
    // (1.12: re-measured for 0.437 projected cover once the weather was read at the cell's real
    // (x, z) — it had been read at (x, a height), so cover varied along one axis only.)
    float bigF = big ? 2.3f : 1.0f;   // > 2: the same puff count spread wider covers a little less than 4×
    R = min(S * sp.tune.x * sqrt(max(lc, 0.0f) * 1.12f) * bigF * exp2(mix(-0.55f, 0.35f, rng.next())),
            (big ? 1.5f : 0.6f) * S);
    float towers = saturate(u.cloudSlab.w);
    float topF = mix(0.45f, 1.0f, saturate((weather - 0.35f) * 2.2f) * mix(0.4f, 1.0f, towers));
    float hr = rng.next();
    H = clamp(R * mix(0.5f, 1.9f, hr * hr), 0.35f * R, thick * topF * 0.97f);   // most flat-ish, a few tall
    // Keep the whole cloud (~1.2 R with its lobes) within ~0.8 S of its cell centre: the field reads a 3 × 3 block.
    float jit = max(0.0f, 0.80f * bigF * S - 1.3f * R);
    float2 cxz = c0 + (float2(rng.next(), rng.next()) - 0.5f) * 2.0f * min(jit, 0.42f * bigF * S);
    C = float3(cxz.x, baseY, cxz.y);

    // BUBBLE STACKING (DH-1893): a cumulus is a pile of turrets of a few sizes, not one dome with
    // warts. A flattened base layer on a disc of radius R; then medium bubbles dropped onto the
    // pile's current top under a dome profile (they land where the pile is, so each one shows as
    // a turret with a crease around it); then small lobes on the turrets' upper faces.
    float2 elong = float2(1.0f, mix(0.5f, 1.0f, rng.next()));
    float ea = rng.next() * 3.14159265f;
    float2x2 rot = float2x2(float2(cos(ea), sin(ea)), float2(-sin(ea), cos(ea)));
    int nBase = R > 0.25f * S ? 6 : (R > 0.15f * S ? 4 : 3);
    for (int i = 0; i < nBase && m < KM; ++i) {
        float ang = (float(i) + rng.next() * 0.7f) * 6.2831853f / float(nBase);
        float rad = i == 0 ? 0.0f : R * mix(0.35f, 0.62f, rng.next());
        float2 o = rot * (float2(cos(ang), sin(ang)) * rad * elong);
        float r = R * mix(0.30f, 0.40f, rng.next()) * (i == 0 ? 1.15f : 1.0f);
        pc[m] = float4(C.x + o.x, baseY + r * 0.42f, C.z + o.y, 0.10f * r);
        pr[m] = float4(r, r * 0.72f, r * mix(0.9f, 1.1f, rng.next()), 0.0f);
        ++m;
    }
    int nStack = min(KM - m, int(mix(8.0f, 18.0f, saturate(H / max(R, 1.0f) - 0.4f))));
    for (int i = 0, tries = 0; i < nStack && m < KM && tries < nStack * 3; ++tries) {
        float2 dsk = float2(rng.next(), rng.next());
        float t = sqrt(dsk.x) * 0.78f;
        float2 o = rot * (float2(cos(dsk.y * 6.2831853f), sin(dsk.y * 6.2831853f)) * t * R * elong);
        float2 xz = C.xz + o;
        // The pile's top at xz.
        float top = baseY;
        for (int k = 0; k < m; ++k) {
            float2 dd = (xz - pc[k].xz) / pr[k].xz;
            float q2 = dot(dd, dd);
            if (q2 < 1.0f) top = max(top, pc[k].y + pr[k].y * sqrt(1.0f - q2));
        }
        float hf = saturate((top - baseY) / max(H, 1.0f));
        float r = R * mix(0.18f, 0.32f, rng.next()) * (1.0f - 0.35f * hf);
        float cy = top + r * mix(-0.15f, 0.25f, rng.next());
        float hMax = baseY + H * pow(max(1.0f - t * t / 0.61f, 0.0f), 0.6f);   // the dome profile
        if (cy + r * 0.6f > hMax) continue;
        pc[m] = float4(xz.x, cy, xz.y, 0.10f * r);
        pr[m] = float4(r, r * mix(0.85f, 1.0f, rng.next()), r, 0.0f);
        ++m; ++i;
    }
    int m0 = m;
    // Small lobes on the upper faces of the stack (the base layer's tops are mostly buried).
    for (int tries = 0; m < KM && tries < 3 * KM; ++tries) {
        int j = min(int(rng.next() * float(m0)), m0 - 1);
        float pcr = min(pr[j].x, pr[j].y);
        float v = mix(0.15f, 1.0f, rng.next());
        float phi = rng.next() * 6.2831853f;
        float sv = sqrt(max(0.0f, 1.0f - v * v));
        float3 dir = float3(sv * cos(phi), v, sv * sin(phi));
        float cr = pcr * mix(0.32f, 0.50f, rng.next());
        if (cr < 12.0f) continue;
        float3 sp3 = dir * pr[j].xyz;
        float3 c = pc[j].xyz + sp3 - dir * cr * (1.0f - mix(0.40f, 0.65f, rng.next()));
        // Skip a lobe buried inside another bubble: it would add cost and nothing to see.
        bool buried = false;
        for (int k = 0; k < m0 && !buried; ++k) {
            if (k == j) continue;
            buried = length((c - pc[k].xyz) / pr[k].xyz) < 1.0f - cr / max(pr[k].x, 1.0f);
        }
        if (buried) continue;
        c.y = max(c.y, baseY + cr * 0.35f);
        pc[m] = float4(c, 0.08f * cr);
        pr[m] = float4(cr, cr * mix(0.85f, 1.0f, rng.next()), cr, 0.0f);
        ++m;
    }
    SculptMain M; M.R = R; M.H = H; M.C = C; M.m = m;
    return M;
}

// Local cover and weather at a wind-frame point: the procedural deck's weather map and convective
// cell, so Coverage / towers keep their meaning and the clouds sit where they did.
inline float2 sculptLocalCover(float2 c, float cov, float baseY, float thick, constant SkyUniforms &u,
                               texture3d<float, access::sample> noiseVol) {
    // In the wind frame directly: adding the drift and taking it off again (≈ 4 mm of float error
    // at 50 km) re-shaped the deck as it drifted, and a drifting deck must not need a re-bake.
    float2 col = cumulusColumnAt(c, cumulusWarpAt(c, u, noiseVol), u, noiseVol);
    float lc = saturate(cov + ((col.x - 0.55f) * 1.0f + (col.y - 0.58f) * 1.4f)
                              * (1.0f - cov * cov) * smoothstep(0.0f, 0.15f, cov));
    return float2(lc, col.x);
}
// Whether 2 × 2 block `blk` holds one big cloud; its rng is left ready to build it.
inline bool sculptBigBlock(int2 blk, float S, float cov, float baseY, float thick, constant SkyUniforms &u,
                           texture3d<float, access::sample> noiseVol, thread SculptRng &brng,
                           thread float2 &cB, thread float2 &lw) {
    brng.s = sculptHash(uint(blk.x) * 83492791u ^ uint(blk.y) * 2654435761u ^ 0x27d4eb2fu);
    cB = (float2(blk) * 2.0f + 1.0f) * S;
    lw = sculptLocalCover(cB, cov, baseY, thick, u, noiseVol);
    return brng.next() < 0.55f * smoothstep(0.12f, 0.45f, lw.x);
}

// One cumulus per cell (or none) plus scraps, as ellipsoid puffs. Record = (centre, blend) and
// (radii, 0); unused slots have radius 0. `bounds` = the cloud's bounding sphere (radius 0: empty).
kernel void cloudSculptPuffs(device float4 *puffs                 [[buffer(0)]],
                             device float4 *bounds                [[buffer(1)]],
                             constant CloudSculptParams &sp       [[buffer(2)]],
                             constant SkyUniforms &u              [[buffer(3)]],
                             texture3d<float, access::sample> noiseVol [[texture(0)]],
                             uint2 gid                            [[thread_position_in_grid]]) {
    uint n = uint(sp.grid.y);
    if (gid.x >= n || gid.y >= n) return;
    uint idx = gid.y * n + gid.x;
    int K = min(int(sp.grid.z), kSculptPuffsMax);
    for (int k = 0; k < K; ++k) { puffs[(idx * uint(K) + uint(k)) * 2u + 1u] = float4(0.0f); }
    bounds[2u * idx] = float4(0.0f); bounds[2u * idx + 1u] = float4(0.0f);

    int2 cw = sp.cellBase.xy + int2(gid);
    float S = sp.grid.x;
    SculptRng rng; rng.s = sculptHash(uint(cw.x) * 73856093u ^ uint(cw.y) * 19349663u ^ 0x5bd1e995u);
    float cov = saturate(u.cloudShape.x);
    if (cov <= 0.001f) return;

    float2 c0 = (float2(cw) + 0.5f) * S;                       // wind frame
    float baseY = u.cloudSlab.x, thick = max(u.cloudSlab.y - u.cloudSlab.x, 1.0f);
    float2 lw0 = sculptLocalCover(c0, cov, baseY, thick, u, noiseVol);
    float lc = lw0.x;
    // A cell holds one cumulus (or none) and a few small SCRAPS — fractus, young turrets.
    // SIZE VARIETY (DH-1893): one cumulus per cell reads as a lattice in the far field — clouds of
    // one size a cell apart. A 2 × 2 block of cells may instead hold ONE big cloud (~2.3 × the
    // radius: the same area, so Coverage holds), generated from the BLOCK's seed by every cell it
    // can reach, each keeping the puffs centred inside itself. It can spill up to a cell past its
    // block, so a cell also builds the three neighbouring blocks across its own corner. Big ones
    // gather where the cover is.
    int KM = K - 6;
    float4 pc[kSculptPuffsMax], pr[kSculptPuffsMax], tc[kSculptPuffsMax], tr[kSculptPuffsMax];
    int m = 0;
    float R = 0.0f, H = 0.0f;
    float3 C = float3(c0.x, baseY, c0.y);
    bool hasMain = false;
    int2 blk = int2(floor(float2(cw) * 0.5f));
    int2 o = cw - blk * 2;
    int2 sgn = int2(o.x > 0 ? 1 : -1, o.y > 0 ? 1 : -1);
    for (int j = 0; j < 4; ++j) {
        int2 nb = blk + int2((j & 1) ? sgn.x : 0, (j & 2) ? sgn.y : 0);
        SculptRng brng; float2 cB, lw;
        if (sculptBigBlock(nb, S, cov, baseY, thick, u, noiseVol, brng, cB, lw)) {
            SculptMain M = sculptMainCloud(brng, cB, lw.x, lw.y, true, S, baseY, thick, KM, sp, u, tc, tr);
            for (int k = 0; k < M.m && m < KM; ++k) {
                int2 ck = int2(floor(tc[k].xz / S));
                if (ck.x == cw.x && ck.y == cw.y) { pc[m] = tc[k]; pr[m] = tr[k]; ++m; }
            }
            if (j == 0) { hasMain = true; R = M.R; H = M.H; C = M.C; }
        } else if (j == 0 && rng.next() <= smoothstep(0.02f, 0.25f, lc)) {
            SculptMain M = sculptMainCloud(rng, c0, lc, lw0.y, false, S, baseY, thick, KM, sp, u, pc, pr);
            m = M.m; hasMain = true; R = M.R; H = M.H; C = M.C;
        }
    }
    // Scraps: free fragments over the cell, and FRACTUS — small torn pieces hugging a cumulus'
    // flanks near its base, the detached bits that make a real field look alive (DH-1893 r9).
    // A ring piece is kept only inside this cell (+10 %), so no lobe reaches past the 3 × 3 cells
    // a field voxel reads.
    int nScrap = int(rng.next() * 5.5f * saturate(lc * 1.6f + 0.15f));
    for (int i = 0; i < nScrap && m + 2 <= K; ++i) {
        bool ring = hasMain && rng.next() < 0.55f;
        float rs = mix(45.0f, 150.0f, rng.next() * rng.next()) * sp.tune.x * (ring ? 0.7f : 1.0f);
        float2 o;
        if (ring) {
            float ang = rng.next() * 6.2831853f;
            o = C.xz + float2(cos(ang), sin(ang)) * (R * mix(0.95f, 1.30f, rng.next()) + rs) - c0;
            if (any(abs(o) > 0.6f * S)) continue;
        } else {
            o = (float2(rng.next(), rng.next()) - 0.5f) * 1.2f * S;
            if (hasMain && length(c0 + o - C.xz) < R * 1.15f + rs) continue;
        }
        float3 sc = float3(c0.x + o.x, baseY + rs * (ring ? mix(0.4f, 0.9f, rng.next()) : mix(0.5f, 1.4f, rng.next())),
                           c0.y + o.y);
        // A loose cluster of 2–4 bubbles, strung out along one axis: a fragment, not an egg.
        int nb = 2 + int(rng.next() * 2.99f);
        float a2 = rng.next() * 6.2831853f;
        float2 ax = float2(cos(a2), sin(a2));
        for (int k = 0; k < nb && m < K; ++k) {
            float rk = rs * mix(0.45f, 0.9f, rng.next()) * (k == 0 ? 1.2f : 1.0f);
            float along = (float(k) - 0.5f * float(nb - 1)) * rs * mix(0.7f, 1.0f, rng.next());
            float3 ck = sc + float3(ax.x * along, rs * mix(-0.2f, 0.5f, rng.next()), ax.y * along)
                      + float3(rng.next() - 0.5f, 0.0f, rng.next() - 0.5f) * rs * 0.6f;
            ck.y = max(ck.y, baseY + rk * 0.4f);
            pc[m] = float4(ck, 0.10f * rk);
            pr[m] = float4(rk, rk * mix(0.7f, 0.95f, rng.next()), rk, 0.0f);
            ++m;
        }
    }
    if (m == 0) return;
    // The cell's puffs' axis-aligned box (each puff's radii + its blend), w = 1: occupied. A box,
    // not a sphere: a sphere round a cell's scattered scraps covers the whole cell and every
    // layer above the tops, so nothing tested as clear air.
    float3 lo = float3(1e30f), hi = float3(-1e30f);
    for (int k = 0; k < m; ++k) {
        puffs[(idx * uint(K) + uint(k)) * 2u] = pc[k];
        puffs[(idx * uint(K) + uint(k)) * 2u + 1u] = pr[k];
        float3 ext = pr[k].xyz + pc[k].w;
        lo = min(lo, pc[k].xyz - ext); hi = max(hi, pc[k].xyz + ext);
    }
    bounds[2u * idx] = float4(lo, 1.0f); bounds[2u * idx + 1u] = float4(hi, 0.0f);
}

inline float sculptSmax(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0f);
    return max(a, b) + h * h * 0.25f / max(k, 1e-3f);
}

// One level of the signed distance field (metres, positive inside).
kernel void cloudSculptField(texture3d<float, access::write> field [[texture(0)]],
                             texture3d<float, access::sample> noiseVol [[texture(1)]],
                             device const float4 *puffs           [[buffer(0)]],
                             device const float4 *bounds          [[buffer(1)]],
                             constant CloudSculptParams &sp       [[buffer(2)]],
                             constant SkyUniforms &u              [[buffer(3)]],
                             constant int &lvl                    [[buffer(4)]],
                             uint3 gid                            [[thread_position_in_grid]]) {
    uint W = field.get_width(), D = field.get_height(), L = field.get_depth();
    if (gid.x >= W || gid.y >= D || gid.z >= L) return;
    float4 b = sp.box[lvl];
    float vox = 2.0f * b.z / float(W);
    float3 p = float3(b.x - b.z + (float(gid.x) + 0.5f) * vox,
                      sp.slab.x + (float(gid.z) + 0.5f) / float(L) * (sp.slab.y - sp.slab.x),
                      b.y - b.z + (float(gid.y) + 0.5f) * vox);
    float3 q = p;   // the volumes are in the wind frame, where the puffs live
    float S = sp.grid.x;
    int n = int(sp.grid.y), K = min(int(sp.grid.z), kSculptPuffsMax);
    // CLEAR AIR first (most voxels): the warp moves a lookup by at most ~0.38 × (700 + 300) m
    // sideways and ~0.38 × (220 + 120) m up, and a voxel further than that (plus the far band)
    // from every cell's puff box within reach is far whatever the noise says — skip the nine
    // noise taps and the puff loops. Cells within 2 of q's: the warped lookup's 3 × 3 lies
    // inside them.
    {
        int2 c0 = int2(floor(q.xz / S)) - sp.cellBase.xy;
        bool near = false;
        for (int dz = -2; dz <= 2 && !near; ++dz) {
            for (int dx = -2; dx <= 2 && !near; ++dx) {
                int2 c = c0 + int2(dx, dz);
                if (c.x < 0 || c.y < 0 || c.x >= n || c.y >= n) continue;
                uint ic = uint(c.y * n + c.x);
                float4 lo = bounds[2u * ic];
                if (lo.w <= 0.0f) continue;
                float3 hi = bounds[2u * ic + 1u].xyz;
                // Reach: the main loop's own 200 m band, plus the warp's ~380 m sideways / 130 m up.
                float3 slack = float3(580.0f, 330.0f, 580.0f);
                near = all(q >= lo.xyz - slack) && all(q <= hi + slack);
            }
        }
        if (!near) { field.write(float4(kSculptFar, 0.0f, 0.0f, 0.0f), gid); return; }
    }
    // DOMAIN WARP (periods ~1.4 km / 600 m, up to ~170 m): bends the stacked spheres so a cloud
    // leans, stretches and bulges instead of reading as a pile of balls. Applied to where the
    // puffs are looked up only — the flat base and the slab top below stay level.
    float erosW = saturate(u.cloudShape.z * 1.4f);
    float3 w1 = float3(noiseVol.sample(volSampler, q * (1.0f / 1400.0f) + float3(0.11f, 0.37f, 0.53f)).b,
                       noiseVol.sample(volSampler, q * (1.0f / 1400.0f) + float3(0.73f, 0.19f, 0.07f)).b,
                       noiseVol.sample(volSampler, q * (1.0f / 1400.0f) + float3(0.29f, 0.83f, 0.41f)).b) - 0.62f;
    float3 w2 = float3(noiseVol.sample(volSampler, q * (1.0f / 600.0f) + float3(0.47f, 0.61f, 0.13f)).b,
                       noiseVol.sample(volSampler, q * (1.0f / 600.0f) + float3(0.05f, 0.31f, 0.89f)).b,
                       noiseVol.sample(volSampler, q * (1.0f / 600.0f) + float3(0.67f, 0.97f, 0.23f)).b) - 0.62f;
    float3 qp = q + (w1 * float3(700.0f, 220.0f, 700.0f) + w2 * float3(300.0f, 120.0f, 300.0f)) * erosW;
    int2 ci = int2(floor(qp.xz / S)) - sp.cellBase.xy;
    float d = kSculptFar, dBest = kSculptFar, rDom = 0.0f;   // rDom: the lobe that owns this point
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 c = ci + int2(dx, dz);
            if (c.x < 0 || c.y < 0 || c.x >= n || c.y >= n) continue;
            uint idx = uint(c.y * n + c.x);
            float4 blo = bounds[2u * idx];
            if (blo.w <= 0.0f) continue;
            float3 bhi = bounds[2u * idx + 1u].xyz;
            float3 bo = max(max(blo.xyz - qp, qp - bhi), 0.0f);
            if (length(bo) > -kSculptFar * 0.5f) continue;   // beyond the far band of every puff here
            for (int k = 0; k < K; ++k) {
                float4 r = puffs[(idx * uint(K) + uint(k)) * 2u + 1u];
                if (r.x <= 0.0f) break;
                float4 pc = puffs[(idx * uint(K) + uint(k)) * 2u];
                float e = length((qp - pc.xyz) / r.xyz);
                float de = min(r.x, min(r.y, r.z)) * (1.0f - e);
                d = sculptSmax(d, de, pc.w);
                if (de > dBest) { dBest = de; rDom = min(r.x, min(r.y, r.z)); }
            }
        }
    }
    float baseY = u.cloudSlab.x, topY = u.cloudSlab.y, thick = max(topY - baseY, 1.0f);
    float cov = saturate(u.cloudShape.x), eros = saturate(u.cloudShape.z * 1.4f);
    // Far outside every puff (the billows move d by under ~1.2 × shape.w, the sheet below only
    // matters on a near-full deck): the value is the far band whatever they add — skip their taps.
    if (d < kSculptFar - 1.2f * sp.shape.w && cov < 0.55f) {
        field.write(float4(kSculptFar, 0.0f, 0.0f, 0.0f), gid);
        return;
    }
    // Low-frequency billows (periods ~900 / 300 m), warped; inverted Worley above the base.
    float nb = (noiseVol.sample(volSampler, q * (1.0f / 900.0f) + float3(0.21f, 0.47f, 0.66f)).b - 0.62f) / 0.17f;
    float a = noiseVol.sample(volSampler, q * (1.0f / 300.0f) + float3(0.13f, 0.59f, 0.83f) + 0.12f * nb).a;
    float h = saturate((p.y - baseY) / thick);
    float wor = saturate((a - 0.2f) * 1.8f);
    float bil = mix(wor, 1.0f - wor, smoothstep(0.08f, 0.25f, h));
    float3 q3 = float3(q.x * 0.8f - q.z * 0.6f, q.y * 1.15f, q.x * 0.6f + q.z * 0.8f) * (1.0f / 110.0f)
              + 0.25f * (a - 0.45f) + float3(0.71f, 0.29f, 0.37f);
    float wor3 = saturate((noiseVol.sample(volSampler, q3).a - 0.2f) * 1.8f);
    float bil3 = mix(wor3, 1.0f - wor3, smoothstep(0.08f, 0.25f, h));
    // Scaled to the lobe it dents: a fixed amplitude erased the small lobes that carry the shape.
    float ampB = sp.shape.w * eros * clamp(rDom / 450.0f, 0.15f, 1.0f);
    d += ampB * (0.35f * clamp(nb, -1.5f, 1.5f) + 0.6f * (bil - 0.5f) + 0.4f * (bil3 - 0.5f));
    // A deck that covers the sky is a sheet, not a field of separate domes.
    float sw = smoothstep(0.55f, 0.95f, cov);
    if (sw > 0.0f) {
        float ts = thick * mix(0.25f, 0.8f, sw), mid = baseY + ts * 0.5f;
        float sheet = ts * 0.5f - abs(p.y - mid) + 90.0f * nb + 70.0f * (bil - 0.5f) - (1.0f - sw) * ts;
        d = sculptSmax(d, sheet, 150.0f);
    }
    // Flat base at the condensation level (a little ragged), and the slab's top.
    // Ragged by tens of metres, not twelve: a real base sags under the thick cores and lifts at
    // the edges, so it reads as a lit-and-shaded underside instead of one flat grey plane.
    float cut = baseY + 22.0f * clamp(nb, -1.5f, 1.5f) + 26.0f * (bil - 0.5f)
              - 0.10f * max(d, 0.0f);
    d = min(d, (p.y - cut) * 6.0f - sp.shape.x * 0.5f);   // steep: the envelope is full ~50 m up, a crisp base
    d = min(d, topY - p.y);
    field.write(float4(max(d, kSculptFar), 0.0f, 0.0f, 0.0f), gid);
}

// One level of the mass volume (the coarse density, averaged over a light voxel) — what the light
// bake cone-traces through its mips.
kernel void cloudSculptMass(texture3d<float, access::write> mass   [[texture(0)]],
                            texture3d<float, access::sample> field [[texture(1)]],
                            constant CloudSculptParams &sp         [[buffer(0)]],
                            constant SkyUniforms &u                [[buffer(1)]],
                            constant int &lvl                      [[buffer(2)]],
                            uint3 gid                              [[thread_position_in_grid]]) {
    uint W = mass.get_width(), D = mass.get_height(), L = mass.get_depth();
    if (gid.x >= W || gid.y >= D || gid.z >= L) return;
    float3 uv = (float3(gid) + 0.5f) / float3(W, D, L);
    float3 hv = 0.25f / float3(W, D, L);
    float baseY = u.cloudSlab.x, thick = max(u.cloudSlab.y - u.cloudSlab.x, 1.0f);
    float acc = 0.0f, kE = sculptErosionK(sp, u);
    for (int k = 0; k < 8; ++k) {
        float3 o = float3((k & 1) ? hv.x : -hv.x, (k & 2) ? hv.y : -hv.y, (k & 4) ? hv.z : -hv.z);
        float3 t = uv + o;
        float d = field.sample(sculptSampler, t, level(0.0f)).r;
        float y = sp.slab.x + t.z * (sp.slab.y - sp.slab.x);
        acc += sculptMaskCoarse(d, kE, sp) * sculptWaterRamp(saturate((y - baseY) / thick));
    }
    mass.write(float4(acc * 0.125f, 0.0f, 0.0f, 0.0f), gid);
}

struct SculptMass {
    texture3d<float, access::sample> m0;
    texture3d<float, access::sample> m1;
    texture3d<float, access::sample> m2;
};
// Mass at `q` over a footprint of `foot` metres, from the finest level that holds it.
inline float sculptMassAt(float3 q, float foot, constant CloudSculptParams &sp, thread const SculptMass &sm) {
    if (q.y < sp.slab.x || q.y > sp.slab.y) return 0.0f;
    for (int l = 0; l < kSculptLevels; ++l) {
        float3 uv = sculptUV(q, sp, l);
        if (any(uv.xy < 0.01f) || any(uv.xy > 0.99f)) continue;
        float lod = max(0.0f, log2(max(foot, 1.0f) / sp.lightVoxel[l]));
        if (l == 0) return sm.m0.sample(sculptSampler, uv, level(lod)).r;
        if (l == 1) return sm.m1.sample(sculptSampler, uv, level(lod)).r;
        return sm.m2.sample(sculptSampler, uv, level(lod)).r;
    }
    return 0.0f;
}

// One level of the light volume: (optical depth toward the light in density·metres, open sky above,
// lit mass, open air below).
kernel void cloudSculptLight(texture3d<float, access::write> light [[texture(0)]],
                             texture3d<float, access::sample> m0   [[texture(1)]],
                             texture3d<float, access::sample> m1   [[texture(2)]],
                             texture3d<float, access::sample> m2   [[texture(3)]],
                             constant CloudSculptParams &sp        [[buffer(0)]],
                             constant SkyUniforms &u               [[buffer(1)]],
                             constant int &lvl                     [[buffer(2)]],
                             uint3 gid                             [[thread_position_in_grid]]) {
    uint W = light.get_width(), D = light.get_height(), L = light.get_depth();
    if (gid.x >= W || gid.y >= D || gid.z >= L) return;
    SculptMass sm; sm.m0 = m0; sm.m1 = m1; sm.m2 = m2;
    float4 b = sp.box[lvl];
    float vox = sp.lightVoxel[lvl];
    float3 p = float3(b.x - b.z + (float(gid.x) + 0.5f) * vox,
                      sp.slab.x + (float(gid.z) + 0.5f) / float(L) * (sp.slab.y - sp.slab.x),
                      b.y - b.z + (float(gid.y) + 0.5f) * vox);
    float3 Ld = sp.lightDir.xyz;
    float sig = u.cloudShape.y * 0.4f * max(0.05f, u.lighting.z);
    // Toward the light: steps growing ×1.32 that read ever wider mips — a cone, band-limited.
    // Capped at 1.2 km and read at a QUARTER of the step's footprint: a cone through mips averages the
    // deck's gaps and clouds into one even fog, and the transmittance of an average is far below
    // the average transmittance (a 28 km cone at golden hour put every cloud in shadow; 4 km still
    // greyed the sun-facing flanks at a 6° sun). A high sun leaves the slab inside ~2 km anyway.
    float tau = 0.0f, s = vox * 0.75f, t = vox * 0.5f;
    for (int i = 0; i < 22 && t < 1200.0f; ++i) {
        float3 q = p + Ld * (t + 0.5f * s);
        if (q.y > sp.slab.y || q.y < sp.slab.x - 1.0f) break;
        tau += sculptMassAt(q, 0.25f * s, sp, sm) * s;
        if (tau * sig > 30.0f) break;
        t += s; s *= 1.25f;
    }
    // The sky above: four taps at growing height and footprint.
    float cover = 0.31f * sculptMassAt(p + float3(0, 60, 0), 50.0f, sp, sm)
                + 0.30f * sculptMassAt(p + float3(0, 160, 0), 120.0f, sp, sm)
                + 0.23f * sculptMassAt(p + float3(0, 380, 0), 280.0f, sp, sm)
                + 0.16f * sculptMassAt(p + float3(0, 850, 0), 600.0f, sp, sm);
    float openSky = exp(-3.8f * cover);
    // The air below and to the light's side (ground bounce, horizon sky).
    float2 sideXZ = normalize(Ld.xz + float2(1e-4f, 0.0f));
    float3 side = float3(sideXZ.x, 0.0f, sideXZ.y);
    float lower = 0.26f * sculptMassAt(p - float3(0, 50, 0), 40.0f, sp, sm)
                + 0.28f * sculptMassAt(p - float3(0, 130, 0), 100.0f, sp, sm)
                + 0.24f * sculptMassAt(p + side * 200.0f - float3(0, 80, 0), 150.0f, sp, sm)
                + 0.22f * sculptMassAt(p + side * 480.0f - float3(0, 160, 0), 320.0f, sp, sm);
    float openBelow = exp(-4.15f * lower);
    float self = sculptMassAt(p, vox, sp, sm);
    float lit = self * (0.7f * exp(-tau * sig * 0.35f) + 0.3f * exp(-tau * sig * 0.08f));
    light.write(float4(tau, openSky, lit, openBelow), gid);
}

// ── SIGNACK S6 — BATCHED INSTANCE LOD + CULL + COMPACTION (Daydream DH-1461) ───────────────────
//
// Every placed instance of ONE baked type (a species variant of a planting) in two dispatches:
//
//   1. signack_instances_classify   one THREAD per instance: pick its bucket — the coarsest RUNG
//                                   whose object-space error projects under the threshold, or the
//                                   IMPOSTOR bucket when the whole plant is only a few pixels wide —
//                                   and test its bounding sphere against the camera frustum. Then
//                                   copy the instance's record (opaque, `instanceStride` bytes — the
//                                   host's own instance struct) into that bucket's PRIMARY list when
//                                   it is on screen, and always into its SHADOW list (a plant behind
//                                   the camera still shades the lawn in front of it).
//   1b. (DH-1493, only when the host gave SHADOW VIEWS) signack_instances_views_prefix gives each
//       (view, bucket) a range of the view region of `lists`, and signack_instances_views_write
//       copies each instance once more into every view its sphere can reach — so a sun cascade slice,
//       a spot cone or a point face draws only the plants that can land in it.
//   2. signack_instances_finalize   one thread per bucket: the two indexed-INSTANCED indirect records
//                                   (primary @ b·64, shadow @ b·64+32 — the shadow record two rungs
//                                   coarser): the rung's index range, the
//                                   bucket's instance count, and baseInstance = where its list sits.
//                                   Then zero the counters.
//
// The host draws each bucket as ONE instanced draw reading the compacted records (bound at offset
// 0; Metal's instance_id includes baseInstance), so a species costs (rungs + 1) draws per pass at
// any instance count. Self-contained: no engine header (Signack is its own package).

#include <metal_stdlib>
using namespace metal;

constant uint SIGNACK_MAX_BUCKETS = 8;
constant uint SIGNACK_INST_MAX_VIEWS = 8;

struct SignackInstanceUniforms {        // mirror of Swift SignackGPUInstanceUniforms (256 B)
    float4 planes[6];                   // world-space frustum, inside where dot(xyz, p) + w ≥ 0
    float4 camera;                      // xyz = camera (world), w = pixel scale (px per unit at d = 1)
    float4 rungError[2];                // object-space error per rung (8 slots)
    uint4  rungIndexStart[2];
    uint4  rungIndexCount[2];
    float  threshold;                   // acceptable projected error (px)
    float  impostorPixels;              // projected diameter below which → impostor (0 = none)
    uint   rungCount;                   // ≤ 7 (the impostor takes bucket rungCount)
    uint   impostorIndexCount;          // 0 = no impostor mesh
    uint   instanceCount;
    uint   instanceStride;              // bytes, a multiple of 16
    uint   isOrthographic;
    uint   cull;                        // bit 0 = frustum test (else everything is on screen) · bit 1 = spheres only (A/B)
    float  maxDistance;                 // beyond this a plant is not drawn at all (0 = no limit)
    uint   viewCount;                   // DH-1493 — shadow views (0 = none: exactly the two lists)
    uint   impostorIndexStart;          // DH-1470 — the impostor's first index (0 = its own index buffer)
    uint   emptyImpostor;               // Daydream DH-1973 — 1 = an impostor bucket that draws nothing
};
static_assert(sizeof(SignackInstanceUniforms) == 256, "mirror of Swift SignackGPUInstanceUniforms");

struct SignackInstanceBounds {          // per instance, world space (32 B)
    float4 sphere;                      // centre, radius (wind reach included)
    float  scale;                       // object → world scale (rung errors are object-space)
    packed_float3 half_;                // half a world-aligned box about the same centre round what the RUNGS draw; 0 = none (DH-2117)
};
static_assert(sizeof(SignackInstanceBounds) == 32, "mirror of Swift SignackGPUInstanceBounds");

/// Whether the batch has an impostor bucket: its own indices, or (DH-1973) an empty one — a part a
/// sibling's impostor already pictures stops drawing at the impostor's distance.
static inline bool signack_has_impostor(constant SignackInstanceUniforms& U) {
    return U.impostorIndexCount > 0 || U.emptyImpostor != 0;
}

/// DH-1493 — the shadow views, world space (mirror of Swift `SignackGPUInstanceShadowViews`, 768 B):
/// view v's planes at [6v, 6v+6), inside where dot(xyz, p) + w ≥ 0.
struct SignackInstanceShadowViews {
    float4 planes[6 * SIGNACK_INST_MAX_VIEWS];
};

/// The view region's bookkeeping (Swift allocates 3 · 64 uints): per (view, bucket) the instance
/// count, the range base inside the view's region, and the write cursor.
constant uint SIGNACK_VIEW_COUNT = 0u, SIGNACK_VIEW_BASE = 64u, SIGNACK_VIEW_CURSOR = 128u;

struct SignackInstancedArgs {           // MTLDrawIndexedPrimitivesIndirectArguments
    uint indexCount;
    uint instanceCount;
    uint indexStart;
    int  baseVertex;
    uint baseInstance;
};


/// DH-1466 — Hi-Z occlusion: the pyramid's frame (mirror of Swift `SignackGPUOcclusion.Uniforms`).
struct SignackInstOcclusionUniforms {
    float4x4 toClip;      // the instance's space → the clip space the pyramid's depth was drawn in
    float2   depthSize;   // px of that depth
    uint     mipCount;
    uint     enabled;
    float    dilate;      // px each side (TAA jitter)
    float    _pad0, _pad1, _pad2;
};
static_assert(sizeof(SignackInstOcclusionUniforms) == 96, "mirror of Swift SignackGPUOcclusion.Uniforms");

/// Is the box (c, half size r) hidden behind everything over its footprint in the pyramid? Conservative:
/// the footprint is the projected bounding CUBE (dilated), its depth the cube's nearest corner, the
/// occluder depth the pyramid's MAX over every texel the footprint touches. Anything crossing the
/// near plane is visible.
static bool signack_inst_occluded(float3 c, float3 r, constant SignackInstOcclusionUniforms& O, texture2d<float, access::read> hzb) {
    if (O.enabled == 0 || O.mipCount == 0) return false;
    float2 lo = float2(1.0e30f), hi = float2(-1.0e30f);
    float zmin = 1.0e30f;
    for (uint k = 0; k < 8; ++k) {
        float3 p = c + r * float3((k & 1u) ? 1.0f : -1.0f, (k & 2u) ? 1.0f : -1.0f, (k & 4u) ? 1.0f : -1.0f);
        float4 q = O.toClip * float4(p, 1.0f);
        if (q.w <= 1.0e-4f) return false;
        float3 n = q.xyz / q.w;
        lo = min(lo, n.xy); hi = max(hi, n.xy); zmin = min(zmin, n.z);
    }
    if (zmin <= 0.0f) return false;
    float2 pmin = float2(lo.x * 0.5f + 0.5f, 0.5f - hi.y * 0.5f) * O.depthSize - O.dilate;
    float2 pmax = float2(hi.x * 0.5f + 0.5f, 0.5f - lo.y * 0.5f) * O.depthSize + O.dilate;
    pmin = clamp(pmin, float2(0.0f), O.depthSize - 1.0f);
    pmax = clamp(pmax, float2(0.0f), O.depthSize - 1.0f);
    float ext = max(pmax.x - pmin.x, pmax.y - pmin.y);
    uint L = uint(clamp(ceil(log2(max(ext, 1.0f))) - 1.0f, 0.0f, float(O.mipCount - 1)));
    float s = exp2(float(L + 1));              // source px per level-L texel
    uint2 dim = uint2(hzb.get_width(L), hzb.get_height(L));
    uint2 t1 = min(uint2(pmax / s), dim - 1u), t0 = min(uint2(pmin / s), t1);
    float m = 0.0f;
    for (uint y = t0.y; y <= t1.y; ++y)
        for (uint x = t0.x; x <= t1.x; ++x) m = max(m, hzb.read(uint2(x, y), L).r);
    return zmin > m;
}

static float signack_rung_error(constant SignackInstanceUniforms& U, uint k) {
    return U.rungError[k / 4][k % 4];
}

kernel void signack_instances_classify(
    constant SignackInstanceUniforms& U         [[buffer(0)]],
    device const SignackInstanceBounds* bounds  [[buffer(1)]],
    device const uint4*                source   [[buffer(2)]],   // instanceCount × stride
    device uint4*                      lists    [[buffer(3)]],   // 2 · buckets · instanceCount × stride
    device atomic_uint*                counters [[buffer(4)]],   // [list · buckets + bucket]
    constant SignackInstOcclusionUniforms& O    [[buffer(6)]],   // DH-1466
    constant SignackInstanceShadowViews& V      [[buffer(7)]],   // DH-1493
    device atomic_uint*                viewBook [[buffer(8)]],   // DH-1493 — [count | base | cursor]
    device uint*                       instView [[buffer(9)]],   // DH-1493 — per instance: bucket | mask << 8
    texture2d<float, access::read>     hzb      [[texture(0)]],
    uint i                                      [[thread_position_in_grid]])
{
    if (i >= U.instanceCount) return;
    if (U.viewCount > 0) instView[i] = 0xFFu;   // "not drawn" unless classified below
    SignackInstanceBounds b = bounds[i];
    float3 c = b.sphere.xyz;
    float r = b.sphere.w;
    float dist = U.isOrthographic != 0 ? 1.0f : max(precise::sqrt(dot(U.camera.xyz - c, U.camera.xyz - c)) - r, 1.0e-3f);
    if (U.maxDistance > 0.0f && dist > U.maxDistance) return;
    float pxPerUnit = U.camera.w / dist;                     // ortho: camera.w is px per unit, dist = 1
    uint buckets = U.rungCount + (signack_has_impostor(U) ? 1u : 0u);
    uint bucket = 0;
    if (signack_has_impostor(U) && 2.0f * r * pxPerUnit < U.impostorPixels) {
        bucket = U.rungCount;
    } else {
        for (uint k = 1; k < U.rungCount; ++k) {
            if (signack_rung_error(U, k) * b.scale * pxPerUnit <= U.threshold) bucket = k;
        }
    }
    // DH-2117: the tighter of the sphere and the box round the rungs; an impostor may picture more than this part.
    float3 h = bucket < U.rungCount && b.half_[0] > 0.0f && (U.cull & 2u) == 0 ? min(float3(b.half_), r) : float3(r);
    bool onScreen = true;
    if ((U.cull & 1u) != 0) {
        for (uint p = 0; p < 6; ++p) {
            float4 pl = U.planes[p];
            if (dot(pl.xyz, c) + pl.w < -min(r, dot(abs(pl.xyz), h))) { onScreen = false; break; }
        }
    }
    // DH-1466: a plant hidden behind last frame's depth is drawn by the shadow passes only.
    if (onScreen && O.enabled != 0 && signack_inst_occluded(c, h, O, hzb)) onScreen = false;
    // DH-1493: which shadow views can this plant land in? (The same sphere the shadow list keeps.)
    if (U.viewCount > 0) {
        uint mask = 0;
        uint nv = min(U.viewCount, SIGNACK_INST_MAX_VIEWS);
        for (uint v = 0; v < nv; ++v) {
            bool in = true;
            for (uint p = 0; p < 6; ++p) {
                float4 pl = V.planes[6 * v + p];
                if (dot(pl.xyz, c) + pl.w < -r) { in = false; break; }
            }
            if (in) {
                mask |= 1u << v;
                atomic_fetch_add_explicit(&viewBook[SIGNACK_VIEW_COUNT + v * SIGNACK_MAX_BUCKETS + bucket], 1u,
                                          memory_order_relaxed);
            }
        }
        instView[i] = bucket | (mask << 8);
    }
    uint words = U.instanceStride / 16u;
    device const uint4* src = source + i * words;
    for (uint list = onScreen ? 0u : 1u; list < 2u; ++list) {
        uint slot = atomic_fetch_add_explicit(&counters[list * buckets + bucket], 1u, memory_order_relaxed);
        device uint4* dst = lists + ((list * buckets + bucket) * U.instanceCount + slot) * words;
        for (uint w = 0; w < words; ++w) dst[w] = src[w];
    }
}

/// DH-1493 — one thread: each view's region of `lists` (instanceCount records, after the two lists)
/// split into its buckets' ranges, and the write cursors set to them.
kernel void signack_instances_views_prefix(
    constant SignackInstanceUniforms& U         [[buffer(0)]],
    device uint*                       viewBook [[buffer(8)]],
    uint t                                      [[thread_position_in_grid]])
{
    if (t != 0) return;
    uint buckets = U.rungCount + (signack_has_impostor(U) ? 1u : 0u);
    uint nv = min(U.viewCount, SIGNACK_INST_MAX_VIEWS);
    for (uint v = 0; v < nv; ++v) {
        uint base = 0;
        for (uint b = 0; b < buckets; ++b) {
            uint k = v * SIGNACK_MAX_BUCKETS + b;
            viewBook[SIGNACK_VIEW_BASE + k] = base;
            viewBook[SIGNACK_VIEW_CURSOR + k] = base;
            base += viewBook[SIGNACK_VIEW_COUNT + k];
        }
    }
}

/// DH-1493 — one thread per instance: a copy of its record into every view its mask names.
kernel void signack_instances_views_write(
    constant SignackInstanceUniforms& U         [[buffer(0)]],
    device const uint4*                source   [[buffer(2)]],
    device uint4*                      lists    [[buffer(3)]],
    device atomic_uint*                viewBook [[buffer(8)]],
    device const uint*                 instView [[buffer(9)]],
    uint i                                      [[thread_position_in_grid]])
{
    if (i >= U.instanceCount) return;
    uint word = instView[i];
    uint bucket = word & 0xFFu, mask = word >> 8;
    if (bucket == 0xFFu || mask == 0) return;
    uint buckets = U.rungCount + (signack_has_impostor(U) ? 1u : 0u);
    uint words = U.instanceStride / 16u;
    device const uint4* src = source + i * words;
    for (uint v = 0; v < SIGNACK_INST_MAX_VIEWS; ++v) {
        if ((mask & (1u << v)) == 0) continue;
        uint slot = atomic_fetch_add_explicit(&viewBook[SIGNACK_VIEW_CURSOR + v * SIGNACK_MAX_BUCKETS + bucket], 1u,
                                              memory_order_relaxed);
        device uint4* dst = lists + ((2u * buckets + v) * U.instanceCount + slot) * words;
        for (uint w = 0; w < words; ++w) dst[w] = src[w];
    }
}

/// Daydream DH-2108 — up to four index runs the CAMERA draws of rung 0, for a host that knows which parts of it are in the
/// picture (mirror of Swift `cameraRuns`; an unused run has no indices). One record each, after the shadow views' records.
struct SignackCameraRuns {
    uint4 indexStart;
    uint4 indexCount;
};
constant uint SIGNACK_CAMERA_RUN_BASE = SIGNACK_MAX_BUCKETS * 64u + SIGNACK_INST_MAX_VIEWS * SIGNACK_MAX_BUCKETS * 32u;

kernel void signack_instances_finalize(
    constant SignackInstanceUniforms& U         [[buffer(0)]],
    device atomic_uint*                counters [[buffer(4)]],
    device SignackInstancedArgs*       args     [[buffer(5)]],   // [bucket · 2 + list], 32-B stride
    device uint*                       viewBook [[buffer(8)]],   // DH-1493
    constant SignackCameraRuns& C               [[buffer(10)]],  // DH-2108
    uint b                                      [[thread_position_in_grid]])
{
    uint buckets = U.rungCount + (signack_has_impostor(U) ? 1u : 0u);
    if (b >= buckets || b >= SIGNACK_MAX_BUCKETS) return;
    bool impostor = b == U.rungCount;
    for (uint list = 0; list < 2u; ++list) {
        SignackInstancedArgs a;
        // Shadow maps draw two rungs coarser (coverage-compensated cards keep a crown's shadow
        // density; a shadow texel is coarser than the camera's pixel anyway).
        uint r = (list == 1u && !impostor) ? min(b + 2u, U.rungCount - 1u) : b;
        a.indexCount = impostor ? U.impostorIndexCount : U.rungIndexCount[r / 4][r % 4];
        a.indexStart = impostor ? U.impostorIndexStart : U.rungIndexStart[r / 4][r % 4];
        a.baseVertex = 0;
        a.baseInstance = (list * buckets + b) * U.instanceCount;
        a.instanceCount = atomic_load_explicit(&counters[list * buckets + b], memory_order_relaxed);
        device SignackInstancedArgs* dst = (device SignackInstancedArgs*)((device uchar*)args + (b * 2u + list) * 32u);
        *dst = a;
        if (b == 0u && list == 0u) {
            for (uint i = 0; i < 4u; ++i) {
                a.indexStart = C.indexStart[i]; a.indexCount = C.indexCount[i];
                *(device SignackInstancedArgs*)((device uchar*)args + SIGNACK_CAMERA_RUN_BASE + i * 32u) = a;
            }
        }
        atomic_store_explicit(&counters[list * buckets + b], 0u, memory_order_relaxed);
    }
    // DH-1493: one record per shadow view, at 8·64 + (v·8 + b)·32 — the shadow list's rung (two
    // coarser), only the instances that can land in that view.
    uint nv = min(U.viewCount, SIGNACK_INST_MAX_VIEWS);
    uint r = impostor ? b : min(b + 2u, U.rungCount - 1u);
    for (uint v = 0; v < nv; ++v) {
        uint k = v * SIGNACK_MAX_BUCKETS + b;
        SignackInstancedArgs a;
        a.indexCount = impostor ? U.impostorIndexCount : U.rungIndexCount[r / 4][r % 4];
        a.indexStart = impostor ? U.impostorIndexStart : U.rungIndexStart[r / 4][r % 4];
        a.baseVertex = 0;
        a.baseInstance = (2u * buckets + v) * U.instanceCount + viewBook[SIGNACK_VIEW_BASE + k];
        a.instanceCount = viewBook[SIGNACK_VIEW_COUNT + k];
        device SignackInstancedArgs* dst = (device SignackInstancedArgs*)((device uchar*)args
            + SIGNACK_MAX_BUCKETS * 64u + k * 32u);
        *dst = a;
        viewBook[SIGNACK_VIEW_COUNT + k] = 0u;
    }
}

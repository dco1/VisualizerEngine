#include <metal_stdlib>
using namespace metal;

// ── ILLUMINATORAMA AUTOMATIC WHITE BALANCE ───────────────────────────────────────────────────
// A camera's automatic white balance, done the way only a renderer can: the colour of the light
// is MEASURED, not guessed. A camera has the frame alone, so it guesses the illuminant from the
// frame's colours (grey world, shades of grey, the brightest patch) — and a room of oak floors
// and cream cabinets drags that guess toward the wood. A renderer also holds every surface's
// own colour (the G-buffer albedo), so the light reaching the surfaces is radiance ÷ albedo, and
// its colour is read with no material bias at all:
//
//     e = Σ radiance / Σ albedo      over the lit, unclipped, non-metal surfaces of the frame
//
// i.e. the albedo-weighted mean irradiance colour. The frame is then re-balanced von Kries style
// by the degree D the host asks for (1 = the room's light prints neutral), keeping luminance.
// Every frame, no history: nothing arrives late, nothing converges.
//
// Skipped: pixels with any channel at the exposed clip (a blown window or a bare lamp says
// nothing about the room's light, and a few of them outvote every wall), metals (their colour is
// reflection, not irradiance), and pixels with no albedo (the sky, the background). With no
// G-buffer (a host that has none) the estimate falls back to grey world over the same pixels.
//
// Three kernels: GATHER (one thread per block → block sums), ESTIMATE (one threadgroup → the
// gain), APPLY (frame × gain).

struct AWBParams {
    float4 expo;   // x host exposure, y auto-exposure on (0/1), z degree D (0…1), w clip level
    uint4  sizes;  // x fullW, y fullH, z lowW, w lowH
    uint4  block;  // x block (px), y albedo available (0/1), z albedoW, w albedoH
};

constant constexpr float kAWBMinAlbedo = 0.02;   // luma: no albedo = sky / background
constant constexpr float kAWBMaxMetal  = 0.5;

static inline float awbExposure(constant AWBParams& p, device const float* expoState) {
    return ((p.expo.y > 0.5) ? expoState[1] : 1.0) * p.expo.x;
}

// 1 ── block sums: rgb = Σ exposed radiance, a = pixel count (lowRad); rgb = Σ albedo (lowAlb).
kernel void illumiAWBGather(texture2d<float, access::read>  src    [[texture(0)]],
                            texture2d<float, access::read>  albedo [[texture(1)]],
                            texture2d<float, access::write> lowRad [[texture(2)]],
                            texture2d<float, access::write> lowAlb [[texture(3)]],
                            constant AWBParams& p                  [[buffer(0)]],
                            device const float* expoState          [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.sizes.z || gid.y >= p.sizes.w) return;
    const float exposure = awbExposure(p, expoState);
    const uint f = max(p.block.x, 1u);
    const uint x0 = gid.x * f, y0 = gid.y * f;
    const uint x1 = min(x0 + f, p.sizes.x), y1 = min(y0 + f, p.sizes.y);
    const bool hasAlbedo = p.block.y > 0u;
    const float3 lumaW = float3(0.2126, 0.7152, 0.0722);
    float3 rad = float3(0.0), alb = float3(0.0);
    float n = 0.0;
    for (uint y = y0; y < y1; ++y) {
        for (uint x = x0; x < x1; ++x) {
            float3 c = src.read(uint2(x, y)).rgb * exposure;
            if (!all(isfinite(c)) || max(c.r, max(c.g, c.b)) >= p.expo.w) continue;
            float3 a = float3(1.0);
            if (hasAlbedo) {
                uint2 q = uint2(min(x * p.block.z / max(p.sizes.x, 1u), p.block.z - 1u),
                                min(y * p.block.w / max(p.sizes.y, 1u), p.block.w - 1u));
                float4 am = albedo.read(q);
                if (am.a > kAWBMaxMetal || dot(am.rgb, lumaW) < kAWBMinAlbedo) continue;
                a = am.rgb;
            }
            rad += max(c, 0.0);
            alb += a;
            n += 1.0;
        }
    }
    lowRad.write(float4(rad, n), gid);
    lowAlb.write(float4(alb, 0.0), gid);
}

// 2 ── the light's colour → the gain (one threadgroup). gain[0…2] = the rgb gain, gain[3…5] = the
// estimated light colour at unit luminance (for hosts and tests), gain[6] = pixels counted.
kernel void illumiAWBEstimate(texture2d<float, access::read> lowRad [[texture(2)]],
                              texture2d<float, access::read> lowAlb [[texture(3)]],
                              constant AWBParams& p                 [[buffer(0)]],
                              device float* gain                    [[buffer(2)]],
                              uint tid    [[thread_index_in_threadgroup]],
                              uint tgSize [[threads_per_threadgroup]]) {
    threadgroup float4 accR[64];
    threadgroup float3 accA[64];
    const uint W = p.sizes.z, H = p.sizes.w;
    const uint lanes = min(tgSize, 64u);
    if (tid < lanes) {
        float4 r = float4(0.0); float3 a = float3(0.0);
        for (uint y = tid; y < H; y += lanes) {
            for (uint x = 0u; x < W; ++x) {
                r += lowRad.read(uint2(x, y));
                a += lowAlb.read(uint2(x, y)).rgb;
            }
        }
        accR[tid] = r; accA[tid] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    float4 R = float4(0.0); float3 A = float3(0.0);
    for (uint k = 0u; k < lanes; ++k) { R += accR[k]; A += accA[k]; }
    const float3 lumaW = float3(0.2126, 0.7152, 0.0722);
    float3 g = float3(1.0), e = float3(1.0);
    if (R.w > 0.0 && all(A > 1e-6)) {
        float3 light = R.rgb / A;
        float Y = dot(light, lumaW);
        if (Y > 1e-8 && all(isfinite(light))) {
            e = light / Y;                                        // the light's colour, unit luminance
            float3 full = 1.0 / clamp(e, 0.25, 4.0);              // von Kries: that light → neutral
            g = mix(float3(1.0), full, saturate(p.expo.z));
            g /= max(dot(e * g, lumaW), 1e-4);                    // a surface in that light keeps its luminance
        }
    }
    gain[0] = g.r; gain[1] = g.g; gain[2] = g.b;
    gain[3] = e.r; gain[4] = e.g; gain[5] = e.b;
    gain[6] = R.w;
}

// 3 ── frame × gain.
kernel void illumiAWBApply(texture2d<float, access::read>  src  [[texture(0)]],
                           texture2d<float, access::write> dst  [[texture(4)]],
                           constant AWBParams& p                [[buffer(0)]],
                           device const float* gain             [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.sizes.x || gid.y >= p.sizes.y) return;
    float4 c = src.read(gid);
    if (all(isfinite(c.rgb))) c.rgb *= float3(gain[0], gain[1], gain[2]);
    dst.write(c, gid);
}

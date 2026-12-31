#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
using namespace metal;

// ── Spatial anti-aliasing (Daydream, 2026-11-16) ─────────────────────────────────────────────────
//
// Edge anti-aliasing for a frame with NO temporal accumulation — the live canvas, which draws one
// picture whether or not anything moves, so it cannot borrow AA from a history (a history is what
// ghosted). The algorithm is FXAA 3.11's quality path (Lottes 2011): find the local edge from the
// 3 × 3 luma, walk along it both ways until the luma pair it separates ends, and resample the
// pixel across the edge by how far it sits from the nearer end — a staircase becomes a ramp. The
// sub-pixel term (`subpix`) softens single-texel features in proportion to their contrast.
//
// It runs on the scene-referred HDR at the INTERNAL resolution, before exposure, bloom and the
// tonemap's upscale, so it works on the pixels that actually step. Luma is a tone-compressed
// sqrt(Y / (1 + Y)) so a window 50× the wall reads as an edge, not as the whole range; Y is the light as EXPOSED (`gain`, Daydream
// DH-2154), or a room the camera opens up for would be judged by a scale its picture is not on.
static inline float illumiAASeen(half3 c, float gain) {
    float y = max(dot(float3(c), float3(0.2126, 0.7152, 0.0722)), 0.0) * gain;
    return sqrt(y / (1.0 + y));
}
static inline float illumiAALuma(texture2d<half, access::sample> t, sampler s, float2 uv, float gain) {
    return illumiAASeen(t.sample(s, uv, level(0)).rgb, gain);
}

// What lies between two pixels, halfway (Daydream DH-2154): the mean of the two AS SEEN. One look between them reads the mean of
// their LIGHT, and beside a window frame that is the sky's, thirty times the frame's: the walk along the edge took it for the edge's
// end at the first step, and the frame's outline kept its teeth.
static inline float illumiAABetween(texture2d<half, access::sample> t, sampler s, float2 uv, float2 across, float gain) {
    return 0.5 * (illumiAALuma(t, s, uv - across, gain) + illumiAALuma(t, s, uv + across, gain));
}

struct IllumiSpatialAAParams {
    float edgeThreshold;      // relative contrast an edge needs (FXAA "quality edge threshold")
    float edgeThresholdMin;   // absolute floor, so dark noise is left alone
    float subpix;             // 0 = edges only, 1 = full sub-pixel softening
    float strays;             // 1 = faces thinner than a pixel are drawn at the share of their line that was hit (DH-2001)
    float thin;               // 1 = `thin` holds the share of each pixel a slatted thing covers (DH-2151)
    float exposure;           // the picture's exposure…
    float metered;            // …times what the meter found (`metered` = 1), DH-2154
    float gaps;               // 1 = the thin gaps of upright faces are averaged along their line (DH-2155)
};

// ── Stray hits (Daydream DH-2001, DH-2002) ──────────────────────────────────────────────────
// A face thinner than a pixel (the edge of a deck board in the gap before it, the underside of a lip) is met by the one ray of some
// pixels along its line and missed by the rest: dots and dashes at full strength, where the eye would see a faint line. Such a hit
// shows in the G-buffer: the pixels on either side of it lie in one plane, near its own depth, and it faces another way.
struct IllumiStrays {
    texture2d<half, access::read> normals;
    depth2d<float, access::sample>  depth;
    int2 dims;

    half3 normal(int2 q) const { return half3(octDecode(float2(normals.read(uint2(clamp(q, int2(0), dims - 1))).rg))); }
    /// Whether the surface on one side of `q` along `s` runs on in line on the other, and `q` lies near it: device depth is straight
    /// across the screen on a plane, so each side foretells the depth at `q`.
    bool inLine(int2 q, int2 s) const {
        if (any(q < 2) || any(q >= dims - 2)) return false;
        float a = depth.read(uint2(q - s)), b = depth.read(uint2(q + s));
        a += a - depth.read(uint2(q - 2 * s)); b += b - depth.read(uint2(q + 2 * s));
        float room = (1.0 - depth.read(uint2(q))) * 0.006;                       // 6 mm for each metre off
        return abs(a - b) < room && abs(depth.read(uint2(q)) - 0.5 * (a + b)) < room;
    }
    /// How much of the line through `q`, a hit that faces along `n`, its neighbours along it hit too, 0…1.
    float share(int2 q, int2 s, half3 n) const {
        int2 along = s.yx;
        int hit = 1;
        for (int side = -1; side <= 1; side += 2) {
            int2 at = q;
            for (int i = 0; i < 6; ++i) {
                at += along * side;
                for (int k = 0; k < 3; ++k) {
                    int2 c = at + s * (k == 0 ? 0 : k == 1 ? 1 : -1);
                    if (dot(normal(c), n) > 0.9h) { at = c; ++hit; break; }
                }
            }
        }
        return float(hit) / 13.0;
    }
    /// A cheaper look at the same: whether the line is there five pixels on, both ways.
    bool solid(int2 q, int2 s, half3 n) const {
        for (int side = -5; side <= 5; side += 10) {
            int2 c = q + s.yx * side;
            if (dot(normal(c), n) < 0.9h && dot(normal(c + s), n) < 0.9h && dot(normal(c - s), n) < 0.9h) return false;
        }
        return true;
    }
};

// ── The gaps of a slatted thing (Daydream DH-2151) ──────────────────────────────────────────
// `thin` (IlluminatoramaThinCoverage.metal) says what share of the pixel the slats cover; the picture holds one look, at a slat or
// through a gap. The other half is taken from beside it, and where the gap was missed for a stretch, from the nearest look along it.
struct IllumiThin {
    texture2d<half, access::sample> src;
    texture2d<half, access::read>   cover;
    depth2d<float, access::sample>    depth;
    int2 dims;

    int2 inside(int2 q) const { return clamp(q, int2(0), dims - 1); }
    /// Whether the look at `q` met the slats, whose nearness is `near`.
    bool met(int2 q, float near) const { return 1.0 - depth.read(uint2(inside(q))) > near * 0.985; }
    half3 colour(int2 q) const { return src.read(uint2(inside(q))).rgb; }

    /// The pixel mixed by its share; false = nothing to mix it with.
    bool mixed(int2 q, half2 c, thread half3& out) const {
        float near = float(c.g) / float(c.r);
        bool slat = met(q, near);
        const int2 beside[4] = { int2(0, 1), int2(0, -1), int2(1, 0), int2(-1, 0) };
        half3 sum = 0.0h; half n = 0.0h;
        for (int k = 0; k < 4; ++k) {
            if (met(q + beside[k], near) == slat) continue;
            sum += colour(q + beside[k]); n += 1.0h;
        }
        for (int axis = 0; axis < 2 && n == 0.0h && slat; ++axis) {
            int2 along = axis == 0 ? int2(1, 0) : int2(0, 1), across = along.yx;
            for (int side = -1; side <= 1; side += 2) {
                for (int i = 1; i <= 24; ++i) {
                    int2 at = q + along * side * i;
                    bool found = false;
                    for (int k = -1; k <= 1 && !found; ++k) {
                        int2 a = inside(at + across * k);
                        half r = cover.read(uint2(a)).r;
                        if (r > 0.0h && r < 0.99h && !met(a, near)) { half w = 1.0h / half(i); sum += colour(a) * w; n += w; found = true; }
                    }
                    if (found) break;
                }
            }
        }
        if (n == 0.0h) return false;
        half3 other = sum / n, own = colour(q);
        out = slat ? mix(other, own, c.r) : mix(own, other, c.r);
        return true;
    }
};

/// Whether one thing ends before another between this pixel and a neighbour. Device depth is straight across the screen on a plane, so
/// it bends only at a step (3 mm for each metre off) and hardly on a curve. A step of a fifth of the way and more is an outline before
/// the far wall or the sky, which stays as it was.
static inline bool illumiAADepthSteps(depth2d<float, access::sample> depth, int2 q, int2 dims) {
    if (any(q < 1) || any(q >= dims - 1)) return false;
    float d = depth.read(uint2(q)), room = (1.0 - d) * 0.003;
    float v = depth.read(uint2(q + int2(0, 1))) + depth.read(uint2(q - int2(0, 1))) - 2.0 * d;
    float h = depth.read(uint2(q + int2(1, 0))) + depth.read(uint2(q - int2(1, 0))) - 2.0 * d;
    float bend = max(abs(v), abs(h));
    return bend > room && bend < room * 70.0;
}

// ── Gaps in an upright face (Daydream DH-2155) ──────────────────────────────────────────────
// The gap between two cabinet doors is about a pixel tall and drops a row every few pixels: some meet its dark, some the rounded edge
// beside it, some a door: dashes. In an upright face such lines run level or plumb, so the camera says which way they go across the
// picture, and the mean along that way through the pixel is the share of the pixel each thing really has.
struct IllumiGaps {
    texture2d<half, access::sample> src;
    texture2d<half, access::read>   normals;
    depth2d<float, access::sample>    depth;
    int2 dims;

    half3 normal(int2 q) const { return half3(octDecode(float2(normals.read(uint2(clamp(q, int2(0), dims - 1))).rg))); }

    half3 face(int2 a, int2 b) const { return max(0.5h * (src.read(uint2(a)).rgb + src.read(uint2(b)).rgb), 1e-3h); }
    /// The depth at `q` and in the row under it.
    float2 pair(int2 q) const {
        constexpr sampler near(filter::nearest, address::clamp_to_edge, coord::normalized);
        return depth.gather(near, float2(q + 1) / float2(dims)).wx;
    }
    /// Not a leaf or a blade.
    bool hard(int2 q) const { return normals.read(uint2(q)).a >= 0.5h; }

    bool mean(int2 q, sampler smp, float4x4 viewProjection, thread half3& out) const {
        if (any(q < 4) || any(q >= dims - 4)) return false;
        const int2 s = int2(0, 1);                                              // (a plumb line runs down the pixels already)
        // One flat face above and below, and something between that is not on it. Depth first: it turns nearly all away.
        // Two rows to a look.
        float2 above = pair(q - 4 * s), below = pair(q + 3 * s);
        float a = above.y, b = below.x, room = (1.0 - a) * 0.0015;
        // Not a knob before its panel: the one side, followed on, meets the other.
        if (abs(b - a - 6.0 * (a - above.x)) > 6.0 * room && abs(a - b - 6.0 * (b - below.y)) > 6.0 * room) return false;
        float fall = (b - a) / 6.0;
        float4 off = float4(pair(q - 2 * s), pair(q)) - a - fall * float4(1, 2, 3, 4);
        bool gap = any(off > room && off < room * 100.0);
        if (!gap) { float last = depth.read(uint2(q + 2 * s)) - a - fall * 5.0; gap = last > room && last < room * 100.0; }
        if (!gap || !hard(q) || !hard(q - 3 * s) || !hard(q + 3 * s)) return false;
        half3 n = normal(q - 3 * s);
        if (abs(n.y) > 0.2h || dot(n, normal(q + 3 * s)) < 0.985h) return false;
        float2 at = float2(q) + 0.5, size = float2(dims);
        float2 ndc = at / size * float2(2, -2) + float2(-1, 1);
        float4 c = viewProjection * float4(normalize(cross(float3(0, 1, 0), float3(n))), 0.0);
        float2 along = (c.xy - ndc * c.w) * float2(size.x, -size.y);
        float slope = abs(along.y) / max(abs(along.x), 1e-6);
        if (slope > 0.5 || slope < 0.03) return false;                          // (or it runs along a row already)
        along /= abs(along.x);
        const int reach = clamp(int(ceil(1.0 / slope)), 2, 8);                  // to where it has dropped a row
        half3 sum = 0.0h; float w = 0.0;
        for (int side = -1; side <= 1; side += 2) {
            for (int i = side < 0 ? 1 : 0; i <= reach; ++i) {
                float2 p = at + along * float(side * i);
                int2 e = int2(p) + 3 * s, f = int2(p) - 3 * s;
                if (any(f < 0) || any(e >= dims) || dot(normal(e), n) < 0.985h || dot(normal(f), n) < 0.985h) break;         // the face ends
                // As a share of the face beside it there, so that a shadow's edge or the wood's grain across the gap stays put.
                sum += min(src.sample(smp, p / size, level(0)).rgb / face(e, f), 4.0h); w += 1.0;
            }
        }
        if (w <= 0.0) return false;
        out = sum / half(w) * face(q - 3 * s, q + 3 * s);
        return true;
    }
};

constant float kIllumiAAStep[12] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0 };

kernel void illumiSpatialAA(texture2d<half, access::sample> src [[texture(0)]],
                            texture2d<half, access::write>  dst [[texture(1)]],
                            texture2d<half, access::read>   normals [[texture(2)]],
                            depth2d<float, access::sample>    depth   [[texture(3)]],
                            texture2d<half, access::read>   thin    [[texture(4)]],
                            constant IllumiSpatialAAParams& p   [[buffer(0)]],
                            const device float& meter           [[buffer(1)]],
                            constant float4x4& viewProjection   [[buffer(2)]],      // (the first thing in FrameUniforms)
                            uint2 gid [[thread_position_in_grid]])
{
    uint W = dst.get_width(), H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 rcp = 1.0 / float2(W, H);
    float gain = p.exposure * (p.metered > 0.0 ? meter : 1.0);
    float2 uv = (float2(gid) + 0.5) * rcp;

    if (p.thin > 0.0) {
        half2 c = thin.read(gid).rg;
        if (c.r > 0.0h) {
            IllumiThin t = { src, thin, depth, int2(W, H) };
            half4 own = src.read(gid); half3 mixed = 0.0h;
            if (c.r < 0.99h) {
                if (t.mixed(int2(gid), c, mixed)) { own.rgb = mixed; dst.write(own, gid); return; }
            } else {
                // Beside a gap the edge is that pixel's to soften.
                const int2 beside[4] = { int2(0, 1), int2(0, -1), int2(1, 0), int2(-1, 0) };
                for (int k = 0; k < 4; ++k) {
                    half r = thin.read(uint2(t.inside(int2(gid) + beside[k]))).r;
                    if (r > 0.0h && r < 0.99h) { dst.write(own, gid); return; }
                }
            }
        }
    }

    // (At pixels' middles there is nothing to filter: read, not sampled, 0.04 ms of a 4K Draft frame.)
    const int2 here = int2(gid), last = int2(W, H) - 1;
    half4 centre = src.read(gid);
    float lM = illumiAASeen(centre.rgb, gain);
    float lD = illumiAASeen(src.read(uint2(max(here - int2(0, 1), 0))).rgb, gain);
    float lU = illumiAASeen(src.read(uint2(min(here + int2(0, 1), last))).rgb, gain);
    float lL = illumiAASeen(src.read(uint2(max(here - int2(1, 0), 0))).rgb, gain);
    float lR = illumiAASeen(src.read(uint2(min(here + int2(1, 0), last))).rgb, gain);
    float hi = max(lM, max(max(lD, lU), max(lL, lR)));
    float lo = min(lM, min(min(lD, lU), min(lL, lR)));
    float range = hi - lo;
    if (p.gaps > 0.0 && range > max(0.006, hi * 0.035)) {
        IllumiGaps gaps = { src, normals, depth, int2(W, H) };
        half3 mean = 0.0h;
        if (gaps.mean(int2(gid), s, viewProjection, mean)) { dst.write(half4(mean, centre.a), gid); return; }
    }
    if (p.strays > 0.0 && range > max(0.006, hi * 0.035)) {
        IllumiStrays strays = { normals, depth, int2(W, H) };
        int2 q = int2(gid);
        half4 own = normals.read(gid);
        if (own.a >= 0.5h) {                                                    // leaves and blades are thin by nature
            half3 n = half3(octDecode(float2(own.rg)));
            for (int axis = 0; axis < 2; ++axis) {
                int2 s = axis == 0 ? int2(0, 1) : int2(1, 0);
                half3 a = strays.normal(q - s), b = strays.normal(q + s);
                bool offA = dot(a, n) < 0.8h, offB = dot(b, n) < 0.8h;
                if (offA && offB) {
                    if (dot(a, b) < 0.95h || !strays.inLine(q, s)) continue;
                    float share = strays.share(q, s, n);
                    if (share > 0.9) break;                                     // a whole line: smoothed as any other
                    float keep = max(share * share, smoothstep(0.7, 0.95, share));
                    half3 sides = 0.5h * (src.read(uint2(q - s)).rgb + src.read(uint2(q + s)).rgb);
                    dst.write(half4(mix(sides, centre.rgb, half(keep)), centre.a), gid);
                    return;
                }
                if (offA == offB) continue;
                // Beside a stray hit there is no edge: smoothed against it, this pixel would wear its colour.
                int2 at = offA ? -s : s;
                if (abs((offA ? (axis == 0 ? lD : lL) : (axis == 0 ? lU : lR)) - lM) < hi * 0.035) continue;      // (no edge to smooth)
                if (dot(strays.normal(q + 2 * at), n) > 0.95h && strays.inLine(q + at, s) && !strays.solid(q + at, s, offA ? a : b)) {
                    dst.write(centre, gid); return;
                }
            }
        }
    }
    const float limit = max(p.edgeThresholdMin, hi * p.edgeThreshold);
    const bool faint = range < limit;
    // Too faint to walk along, but where the depth steps too it is one thing's lip before another: a rounded one, thinner than a pixel,
    // is met by some pixels and missed by the next, and reads as dashes (Daydream DH-2159). There the pixel is the mean of itself and
    // those beside it. A thin line somewhat stronger, brighter or darker than what lies on both its sides, is no staircase either.
    if (p.strays > 0.0 && range >= max(0.006, hi * 0.02)
        && (faint || (range < 2.0 * limit && ((lM - lD) * (lM - lU) > 0.0 || (lM - lL) * (lM - lR) > 0.0)))
        && normals.read(gid).a >= 0.5h && illumiAADepthSteps(depth, int2(gid), int2(W, H))) {
        half3 beside = src.sample(s, uv + float2(0.0, rcp.y), level(0)).rgb + src.sample(s, uv - float2(0.0, rcp.y), level(0)).rgb
                     + src.sample(s, uv + float2(rcp.x, 0.0), level(0)).rgb + src.sample(s, uv - float2(rcp.x, 0.0), level(0)).rgb;
        centre.rgb = 0.2h * (centre.rgb + beside);                              // (all within `range`: nothing bright gets in)
        dst.write(centre, gid); return;
    }
    if (faint) { dst.write(centre, gid); return; }

    float lDL = illumiAALuma(src, s, uv + float2(-rcp.x, -rcp.y), gain);
    float lUR = illumiAALuma(src, s, uv + float2( rcp.x,  rcp.y), gain);
    float lUL = illumiAALuma(src, s, uv + float2(-rcp.x,  rcp.y), gain);
    float lDR = illumiAALuma(src, s, uv + float2( rcp.x, -rcp.y), gain);

    float lDU = lD + lU, lLR = lL + lR;
    float lLc = lDL + lUL, lDc = lDL + lDR, lRc = lDR + lUR, lUc = lUR + lUL;
    float edgeH = abs(-2.0 * lL + lLc) + abs(-2.0 * lM + lDU) * 2.0 + abs(-2.0 * lR + lRc);
    float edgeV = abs(-2.0 * lU + lUc) + abs(-2.0 * lM + lLR) * 2.0 + abs(-2.0 * lD + lDc);
    bool horiz = edgeH >= edgeV;

    float l1 = horiz ? lD : lL, l2 = horiz ? lU : lR;
    float g1 = l1 - lM, g2 = l2 - lM;
    bool steep1 = abs(g1) >= abs(g2);
    float gScaled = 0.25 * max(abs(g1), abs(g2));
    float stepLen = horiz ? rcp.y : rcp.x;
    float lAvg;
    if (steep1) { stepLen = -stepLen; lAvg = 0.5 * (l1 + lM); } else { lAvg = 0.5 * (l2 + lM); }

    float2 cur = uv;
    if (horiz) cur.y += stepLen * 0.5; else cur.x += stepLen * 0.5;
    float2 off = horiz ? float2(rcp.x, 0.0) : float2(0.0, rcp.y);
    float2 across = horiz ? float2(0.0, 0.5 * rcp.y) : float2(0.5 * rcp.x, 0.0);
    float2 uv1 = cur - off, uv2 = cur + off;
    float e1 = illumiAABetween(src, s, uv1, across, gain) - lAvg;
    float e2 = illumiAABetween(src, s, uv2, across, gain) - lAvg;
    bool r1 = abs(e1) >= gScaled, r2 = abs(e2) >= gScaled;
    if (!r1) uv1 -= off;
    if (!r2) uv2 += off;
    if (!(r1 && r2)) {
        for (int i = 2; i < 12; ++i) {
            if (!r1) e1 = illumiAABetween(src, s, uv1, across, gain) - lAvg;
            if (!r2) e2 = illumiAABetween(src, s, uv2, across, gain) - lAvg;
            r1 = abs(e1) >= gScaled; r2 = abs(e2) >= gScaled;
            if (!r1) uv1 -= off * kIllumiAAStep[i];
            if (!r2) uv2 += off * kIllumiAAStep[i];
            if (r1 && r2) break;
        }
    }
    float d1 = horiz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float d2 = horiz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool dir1 = d1 < d2;
    float dMin = min(d1, d2);
    float thick = max(d1 + d2, 1e-6);
    float pixOff = -dMin / thick + 0.5;
    bool centreSmaller = lM < lAvg;
    bool goodSpan = ((dir1 ? e1 : e2) < 0.0) != centreSmaller;
    float finalOff = goodSpan ? pixOff : 0.0;

    float lAll = (1.0 / 12.0) * (2.0 * (lDU + lLR) + lLc + lRc);
    float sp1 = clamp(abs(lAll - lM) / max(range, 1e-6), 0.0, 1.0);
    float sp2 = (-2.0 * sp1 + 3.0) * sp1 * sp1;
    finalOff = max(finalOff, sp2 * sp2 * p.subpix);

    float2 fuv = uv;
    if (horiz) fuv.y += stepLen; else fuv.x += stepLen;
    // Mixed by what is seen, too: a tenth of the sky's light is still white.
    half3 other = src.sample(s, fuv, level(0)).rgb;
    const half3 lum = half3(0.2126h, 0.7152h, 0.0722h);
    float wOwn = (1.0 - finalOff) / (1.0 + gain * float(max(dot(centre.rgb, lum), 0.0h))), wOther = finalOff / (1.0 + gain * float(max(dot(other, lum), 0.0h)));
    dst.write(half4((centre.rgb * half(wOwn) + other * half(wOther)) / half(wOwn + wOther), centre.a), gid);
}

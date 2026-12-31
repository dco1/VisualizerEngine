#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
using namespace metal;

// How much of each pixel a slatted thing covers (Daydream DH-2151): drawn with `illumi_vs` into four samples a pixel, no lighting, and
// averaged. R = the share covered, G = that share × the thing's nearness (1 − depth). What stands before it is left out.
fragment half4 illumi_thin_coverage_fs(VSOut in [[stage_in]], depth2d<float, access::read> depth [[texture(0)]]) {
    float own = 1.0 - in.clipPos.z;
    if (1.0 - depth.read(uint2(in.clipPos.xy)) > own * 1.02) discard_fragment();
    return half4(1.0h, half(own), 0.0h, 0.0h);
}

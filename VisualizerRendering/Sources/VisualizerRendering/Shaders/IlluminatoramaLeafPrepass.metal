#include <metal_stdlib>
#include "IlluminatoramaCommon.h"
#include "IlluminatoramaLeafCutout.h"
using namespace metal;

// The leaf DEPTH PREPASS (Daydream DH-1989). A cutout leaf cannot be resolved by the tile's hidden-surface
// removal: the fragment has to run to learn whether it is leaf or hole, so the whole material ran for every
// layer of a crown that passed the depth test when it was drawn. This stage draws the same cards first with
// nothing but the cutout test, into depth only; the material stage then draws them without the discard, under `equal`, and
// shades the one layer that won. Pairs with `illumi_vs`, so the two draws produce the same positions.
fragment void illumi_leaf_prepass_fs(VSOut in [[stage_in]]) {
    if (!illumiLeafCutoutKeep(in.cardUV)) discard_fragment();
}

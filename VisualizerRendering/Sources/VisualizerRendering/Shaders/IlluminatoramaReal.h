#pragma once
#include <metal_stdlib>

// `real`: 16-bit in the live view's lighting (`IlluminatoramaLightingHalf.metal`), 32-bit everywhere else (Daydream DH-2065).
// For what a pixel carries through the kernel: colours, weights, roughness, sums of light. Positions, directions, depth and a
// highlight's peak stay `float`: a GGX peak passes a half's largest number (65504) below roughness 0.05.
#ifdef ILLUMI_HALF
typedef half real; typedef half3 real3; typedef half4 real4;
#else
typedef float real; typedef metal::float3 real3; typedef metal::float4 real4;
#endif

#ifndef ILLUMINATORAMA_APERTURE_GRID_H
#define ILLUMINATORAMA_APERTURE_GRID_H
#include <metal_stdlib>

/// Mirror of Swift `ApertureGridParams` (48 B): world position → volume coordinate is (p − origin) · invSize.
struct ApertureGridParams {
    metal::float4 origin;
    metal::float4 invSize;
    uint count;
    uint _pad0, _pad1, _pad2;
};

#endif

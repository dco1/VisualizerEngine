// IlluminatoramaLightTiles.h — the tiled light masks' layout (Daydream DH-1625), shared by the kernel that
// builds them (`illumi_light_tiles`, IlluminatoramaLightBounds.metal) and the one that reads them
// (`illumi_lighting`). One mask per `kLightTileSize`² pixel tile of the INTERNAL frame, `kLightTileWords`
// 32-bit words: bit n = light n may reach a surface in this tile, lights numbered points, then spots, then
// area lights. A light past `kLightTileBits` has no bit and is always evaluated.
#ifndef ILLUMINATORAMA_LIGHT_TILES_H
#define ILLUMINATORAMA_LIGHT_TILES_H

#define kLightTileSize  16u
#define kLightTileWords 4u
#define kLightTileBits  (kLightTileWords * 32u)
// After the masks, a word a tile: how near its surfaces come to the opening of a spot that reaches it, in opening radii
// (`illumiSpotDiscLaw`, Daydream DH-2032). 0 = 20 or more, 1 = 10 or more, 2 = nearer, or not known.
#define kLightTileLampFar  0u
#define kLightTileLampRim  1u
#define kLightTileLampNear 2u

/// The tile's mask words, by value (four register reads for the whole pixel).
struct LightTileMask { uint w[kLightTileWords]; };

/// Whether light `n` may reach this tile. `n >= kLightTileBits` ⇒ true (no bit to consult).
static inline bool lightTileHas(LightTileMask m, uint n) {
    return n >= kLightTileBits || ((m.w[n >> 5u] >> (n & 31u)) & 1u) != 0u;
}

/// The first light in `from ..< end` that may reach this tile, or `end`. Walks the mask a WORD at a time
/// (count-trailing-zeros), so a pixel visits only its own lights, in the same ascending order a
/// `lightTileHas` test of every index would — a tile no light reaches costs four compares, not one per light.
static inline uint lightTileNext(LightTileMask m, uint from, uint end) {
    uint n = from;
    while (n < end && n < kLightTileBits) {
        uint rest = m.w[n >> 5u] >> (n & 31u);
        if (rest != 0u) return min(n + ctz(rest), end);
        n = (n | 31u) + 1u;
    }
    return min(n, end);
}
#endif

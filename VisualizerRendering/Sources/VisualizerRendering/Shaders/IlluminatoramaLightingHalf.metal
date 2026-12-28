// The lighting kernel again, as `illumi_lighting_half`, with what a pixel carries through it in 16 bits (IlluminatoramaReal.h;
// Daydream DH-2065). A tile GPU runs as many threads at once as their registers leave room for, and this is the kernel that
// was short of it. The live view's tile lists run it (`IlluminatoramaRenderer.halfLightingEnabled`); every export, every
// other host and every other lane keep `illumi_lighting`, which compiles to what it did before.
#define ILLUMI_HALF 1
#define illumi_lighting illumi_lighting_half
#include "IlluminatoramaLighting.metal"

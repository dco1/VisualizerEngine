import simd

extension IlluminatoramaInstance {
    /// Uses nothing the slim G-buffer fragment leaves out (`IlluminatoramaRenderer.plainSurfacesOnly`): what a host
    /// must hold for every instance of a mesh it marks `plainSurface` (Daydream DH-2014).
    public var isPlainSurface: Bool {
        albedoTextureSlice < 0 && metallicTextureSlice < 0 && roughnessTextureSlice < 0 && normalTextureSlice < 0
            && emissionTextureSlice < 0 && detailNormalTextureSlice < 0
            && detailOcclusionStrength == 0 && detailRoughnessStrength == 0
            && woodKnots == .zero && uvWarp.w < 0.5 && leafVenation == 0 && hueCycle.x <= 0 && surfaceWear <= 0
            && carpetMacro == .zero && tagGlow.x <= 0 && triplanarScale <= 0
    }
}

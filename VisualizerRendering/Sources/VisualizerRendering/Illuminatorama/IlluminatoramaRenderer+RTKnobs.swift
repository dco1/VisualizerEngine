import Foundation
import Metal
import OSLog
import QuartzCore
import simd
import VisualizerCore

// Forwarders for `RTKnobs` — storage lives in IlluminatoramaRTKnobs.swift.
extension IlluminatoramaRenderer {
    public var tlasSwapRebuildEnabled: Bool { get { kRT.tlasSwapRebuildEnabled } set { kRT.tlasSwapRebuildEnabled = newValue } _modify { yield &kRT.tlasSwapRebuildEnabled } }
    public var tlasSwapKeepsRTLive: Bool { get { kRT.tlasSwapKeepsRTLive } set { kRT.tlasSwapKeepsRTLive = newValue } _modify { yield &kRT.tlasSwapKeepsRTLive } }
    public var rtBuildOnFrameEnabled: Bool { get { kRT.rtBuildOnFrameEnabled } set { kRT.rtBuildOnFrameEnabled = newValue } _modify { yield &kRT.rtBuildOnFrameEnabled } }
    public var rtEnabled: Bool { get { kRT.rtEnabled } set { kRT.rtEnabled = newValue } _modify { yield &kRT.rtEnabled } }
    public var rtOpaqueLightingEnabled: Bool { get { kRT.rtOpaqueLightingEnabled } set { kRT.rtOpaqueLightingEnabled = newValue } _modify { yield &kRT.rtOpaqueLightingEnabled } }
    public var rtSunDirection: SIMD3<Float> { get { kRT.rtSunDirection } set { kRT.rtSunDirection = newValue } _modify { yield &kRT.rtSunDirection } }
    public var rtSunColor: SIMD3<Float> { get { kRT.rtSunColor } set { kRT.rtSunColor = newValue } _modify { yield &kRT.rtSunColor } }
    public var rtSunSoftnessRad: Float { get { kRT.rtSunSoftnessRad } set { kRT.rtSunSoftnessRad = newValue } _modify { yield &kRT.rtSunSoftnessRad } }
    public var rtSunSoftShadowsEnabled: Bool { get { kRT.rtSunSoftShadowsEnabled } set { kRT.rtSunSoftShadowsEnabled = newValue } _modify { yield &kRT.rtSunSoftShadowsEnabled } }
    public var rtGIStrength: Float { get { kRT.rtGIStrength } set { kRT.rtGIStrength = newValue } _modify { yield &kRT.rtGIStrength } }
    public var rtGIReplacesDiffuseSky: Bool { get { kRT.rtGIReplacesDiffuseSky } set { kRT.rtGIReplacesDiffuseSky = newValue } _modify { yield &kRT.rtGIReplacesDiffuseSky } }
    public var rtGIOwnsRoomFill: GIRoomFillHandoff { get { kRT.rtGIOwnsRoomFill } set { kRT.rtGIOwnsRoomFill = newValue } _modify { yield &kRT.rtGIOwnsRoomFill } }
    public var rtGIHitFill: Bool { get { kRT.rtGIHitFill } set { kRT.rtGIHitFill = newValue } _modify { yield &kRT.rtGIHitFill } }
    public var rtPathTracedGI: Bool { get { kRT.rtPathTracedGI } set { kRT.rtPathTracedGI = newValue } _modify { yield &kRT.rtPathTracedGI } }
    public var rtPathBounces: Int { get { kRT.rtPathBounces } set { kRT.rtPathBounces = newValue } _modify { yield &kRT.rtPathBounces } }
    public var rtPathClamp: Float { get { kRT.rtPathClamp } set { kRT.rtPathClamp = newValue } _modify { yield &kRT.rtPathClamp } }
    public var rtPathLightSampling: Bool { get { kRT.rtPathLightSampling } set { kRT.rtPathLightSampling = newValue } _modify { yield &kRT.rtPathLightSampling } }
    public var rtPathLampShadows: Bool { get { kRT.rtPathLampShadows } set { kRT.rtPathLampShadows = newValue } _modify { yield &kRT.rtPathLampShadows } }
    public var rtPathDebugFlags: UInt32 { get { kRT.rtPathDebugFlags } set { kRT.rtPathDebugFlags = newValue } _modify { yield &kRT.rtPathDebugFlags } }
    public var rtTLASAblationFlags: UInt32 { get { kRT.rtTLASAblationFlags } set { kRT.rtTLASAblationFlags = newValue } _modify { yield &kRT.rtTLASAblationFlags } }
    public var rtPathTraceFirst: Bool { get { kRT.rtPathTraceFirst } set { kRT.rtPathTraceFirst = newValue } _modify { yield &kRT.rtPathTraceFirst } }
    public var rtPathScreenNets: Bool { get { kRT.rtPathScreenNets } set { kRT.rtPathScreenNets = newValue } }   // DH-2119
    public var rtPathScreenNetsInCacheBuild: Bool { get { kRT.rtPathScreenNetsInCacheBuild } set { kRT.rtPathScreenNetsInCacheBuild = newValue } }
    public var rtPathWavefront: Bool { get { kRT.rtPathWavefront } set { kRT.rtPathWavefront = newValue } _modify { yield &kRT.rtPathWavefront } }
    public var rtPathFrameBands: Int { get { kRT.rtPathFrameBands } set { kRT.rtPathFrameBands = newValue } _modify { yield &kRT.rtPathFrameBands } }
    public var rtPathWavefrontTilePaths: Int { get { kRT.rtPathWavefrontTilePaths } set { kRT.rtPathWavefrontTilePaths = newValue } _modify { yield &kRT.rtPathWavefrontTilePaths } }
    public var rtHitSunCascadeCull: Bool { get { kRT.rtHitSunCascadeCull } set { kRT.rtHitSunCascadeCull = newValue } _modify { yield &kRT.rtHitSunCascadeCull } }
    public var rtHitSunCascadeMargin: Float { get { kRT.rtHitSunCascadeMargin } set { kRT.rtHitSunCascadeMargin = newValue } _modify { yield &kRT.rtHitSunCascadeMargin } }
    public var rtHitSunCascadeSlopeTexels: Float { get { kRT.rtHitSunCascadeSlopeTexels } set { kRT.rtHitSunCascadeSlopeTexels = newValue } _modify { yield &kRT.rtHitSunCascadeSlopeTexels } }
    public var rtHitSunCascadeAudit: Bool { get { kRT.rtHitSunCascadeAudit } set { kRT.rtHitSunCascadeAudit = newValue } _modify { yield &kRT.rtHitSunCascadeAudit } }
    public var rtSurfaceSnapMinUpY: Float { get { kRT.rtSurfaceSnapMinUpY } set { kRT.rtSurfaceSnapMinUpY = newValue } _modify { yield &kRT.rtSurfaceSnapMinUpY } }
    public var rtSurfaceSnapClearance: Float { get { kRT.rtSurfaceSnapClearance } set { kRT.rtSurfaceSnapClearance = newValue } _modify { yield &kRT.rtSurfaceSnapClearance } }
    public var rtPathLampMinDistance: Float { get { kRT.rtPathLampMinDistance } set { kRT.rtPathLampMinDistance = newValue } _modify { yield &kRT.rtPathLampMinDistance } }
    public var rtPathLampSourceRadius: Float { get { kRT.rtPathLampSourceRadius } set { kRT.rtPathLampSourceRadius = newValue } _modify { yield &kRT.rtPathLampSourceRadius } }
    public var rtPathLampBulbs: Bool { get { kRT.rtPathLampBulbs } set { kRT.rtPathLampBulbs = newValue } _modify { yield &kRT.rtPathLampBulbs } }
    public var rtSunStillShare: Float { get { kRT.rtSunStillShare } set { kRT.rtSunStillShare = max(0, newValue) } }
    public var rtShadowRays: Int { get { kRT.rtShadowRays } set { kRT.rtShadowRays = newValue } _modify { yield &kRT.rtShadowRays } }
    public var rtAreaShadowRays: Int { get { kRT.rtAreaShadowRays } set { kRT.rtAreaShadowRays = newValue } _modify { yield &kRT.rtAreaShadowRays } }
    public var skipHandedApertures: Bool { get { kRT.skipHandedApertures } set { kRT.skipHandedApertures = newValue } _modify { yield &kRT.skipHandedApertures } }
    public var rtStillCapsRelaxed: Bool { get { kRT.rtStillCapsRelaxed } set { kRT.rtStillCapsRelaxed = newValue } _modify { yield &kRT.rtStillCapsRelaxed } }
    public var rtaoEnabled: Bool { get { kRT.rtaoEnabled } set { kRT.rtaoEnabled = newValue } _modify { yield &kRT.rtaoEnabled } }
    public var rtaoIntensity: Float { get { kRT.rtaoIntensity } set { kRT.rtaoIntensity = newValue } _modify { yield &kRT.rtaoIntensity } }
    public var rtaoRadius: Float { get { kRT.rtaoRadius } set { kRT.rtaoRadius = newValue } _modify { yield &kRT.rtaoRadius } }
    public var rtaoRays: Int { get { kRT.rtaoRays } set { kRT.rtaoRays = newValue } _modify { yield &kRT.rtaoRays } }
    public var rtaoDidRunLastFrame: Bool { get { kRT.rtaoDidRunLastFrame } set { kRT.rtaoDidRunLastFrame = newValue } _modify { yield &kRT.rtaoDidRunLastFrame } }
    public var rtGIRays: Int { get { kRT.rtGIRays } set { kRT.rtGIRays = newValue } _modify { yield &kRT.rtGIRays } }
    public var rtSpecStrength: Float { get { kRT.rtSpecStrength } set { kRT.rtSpecStrength = newValue } _modify { yield &kRT.rtSpecStrength } }
    public internal(set) var rtSupported: Bool { get { kRT.rtSupported } set { kRT.rtSupported = newValue } _modify { yield &kRT.rtSupported } }
    public var rtSunOwnership: RTSunOwnership { get { kRT.rtSunOwnership } set { kRT.rtSunOwnership = newValue } _modify { yield &kRT.rtSunOwnership } }
    public var rtDenoiseEnabled: Bool { get { kRT.rtDenoiseEnabled } set { kRT.rtDenoiseEnabled = newValue } _modify { yield &kRT.rtDenoiseEnabled } }
    public var rtDenoiseRadius: Int { get { kRT.rtDenoiseRadius } set { kRT.rtDenoiseRadius = newValue } _modify { yield &kRT.rtDenoiseRadius } }
    public var rtDenoiseDepthSensitivity: Float { get { kRT.rtDenoiseDepthSensitivity } set { kRT.rtDenoiseDepthSensitivity = newValue } _modify { yield &kRT.rtDenoiseDepthSensitivity } }
    public var rtDenoiseNormalSharpness: Float { get { kRT.rtDenoiseNormalSharpness } set { kRT.rtDenoiseNormalSharpness = newValue } _modify { yield &kRT.rtDenoiseNormalSharpness } }
    public var rtGITemporalEnabled: Bool { get { kRT.rtGITemporalEnabled } set { kRT.rtGITemporalEnabled = newValue } _modify { yield &kRT.rtGITemporalEnabled } }
    public var rtGITemporalBlend: Float { get { kRT.rtGITemporalBlend } set { kRT.rtGITemporalBlend = newValue } _modify { yield &kRT.rtGITemporalBlend } }
    public var rtGIStaticAccumulation: Bool { get { kRT.rtGIStaticAccumulation } set { kRT.rtGIStaticAccumulation = newValue } _modify { yield &kRT.rtGIStaticAccumulation } }
    public var rtGIStillPerFrame: Bool { get { kRT.rtGIStillPerFrame } set { kRT.rtGIStillPerFrame = newValue } _modify { yield &kRT.rtGIStillPerFrame } }
    public var rtGITemporalClamp: Float { get { kRT.rtGITemporalClamp } set { kRT.rtGITemporalClamp = newValue } _modify { yield &kRT.rtGITemporalClamp } }
    public var rtPathRadianceCacheCell: Float { get { kRT.rtPathRadianceCacheCell } set { kRT.rtPathRadianceCacheCell = newValue } _modify { yield &kRT.rtPathRadianceCacheCell } }
    public var rtPathRadianceCacheBuildFrames: Int { get { kRT.rtPathRadianceCacheBuildFrames } set { kRT.rtPathRadianceCacheBuildFrames = newValue } _modify { yield &kRT.rtPathRadianceCacheBuildFrames } }
    public var rtPathRadianceCacheBuildStride: Int { get { kRT.rtPathRadianceCacheBuildStride } set { kRT.rtPathRadianceCacheBuildStride = newValue } _modify { yield &kRT.rtPathRadianceCacheBuildStride } }
    public var rtPathGuide: Bool { get { kRT.rtPathGuide } set { kRT.rtPathGuide = newValue } }
    public var rtPathGuideDefensive: Float { get { kRT.rtPathGuideDefensive } set { kRT.rtPathGuideDefensive = newValue } }
    public var rtPathRadianceCacheBuildRays: Int { get { kRT.rtPathRadianceCacheBuildRays } set { kRT.rtPathRadianceCacheBuildRays = newValue } _modify { yield &kRT.rtPathRadianceCacheBuildRays } }
    public var svgfStillLuminanceStop: Bool { get { kRT.svgfStillLuminanceStop } set { kRT.svgfStillLuminanceStop = newValue } _modify { yield &kRT.svgfStillLuminanceStop } }
    public var svgfStillLeafDepth: Float { get { kRT.svgfStillLeafDepth } set { kRT.svgfStillLeafDepth = max(0, newValue) } }
    public var svgfStillCornerStop: Float { get { kRT.svgfStillCornerStop } set { kRT.svgfStillCornerStop = max(0, newValue) } }
    public var svgfStillGuideSigma: Float { get { kRT.svgfStillGuideSigma } set { kRT.svgfStillGuideSigma = max(0, newValue) } _modify { yield &kRT.svgfStillGuideSigma } }
    /// Daydream DH-2082.
    public var svgfStillDespeckle: Bool { get { kRT.svgfStillDespeckle } set { kRT.svgfStillDespeckle = newValue } _modify { yield &kRT.svgfStillDespeckle } }
    public var svgfStillGuideFloor: Float { get { kRT.svgfStillGuideFloor } set { kRT.svgfStillGuideFloor = max(0, newValue) } _modify { yield &kRT.svgfStillGuideFloor } }
    public var svgfStillVarianceGate: Float { get { kRT.svgfStillVarianceGate } set { kRT.svgfStillVarianceGate = newValue } _modify { yield &kRT.svgfStillVarianceGate } }
    public var rtReflectionsEnabled: Bool { get { kRT.rtReflectionsEnabled } set { kRT.rtReflectionsEnabled = newValue } _modify { yield &kRT.rtReflectionsEnabled } }
    public var rtTLASForReflections: Bool { get { kRT.rtTLASForReflections } set { kRT.rtTLASForReflections = newValue } _modify { yield &kRT.rtTLASForReflections } }
    public var rtReflStrength: Float { get { kRT.rtReflStrength } set { kRT.rtReflStrength = newValue } _modify { yield &kRT.rtReflStrength } }
    public var rtReflMaxDistance: Float { get { kRT.rtReflMaxDistance } set { kRT.rtReflMaxDistance = newValue } _modify { yield &kRT.rtReflMaxDistance } }
    public var rtReflRoughnessCutoff: Float { get { kRT.rtReflRoughnessCutoff } set { kRT.rtReflRoughnessCutoff = newValue } _modify { yield &kRT.rtReflRoughnessCutoff } }
    public var rtTracedIndirectAO: Bool { get { kRT.rtTracedIndirectAO } set { kRT.rtTracedIndirectAO = newValue } _modify { yield &kRT.rtTracedIndirectAO } }
    /// Daydream DH-1949 — see `IlluminatoramaRTKnobs.rtReflectionSplitSumWeight`.
    public var rtReflectionSplitSumWeight: Bool { get { kRT.rtReflectionSplitSumWeight } set { kRT.rtReflectionSplitSumWeight = newValue } _modify { yield &kRT.rtReflectionSplitSumWeight } }
    /// Daydream DH-1953 — see `IlluminatoramaRTKnobs.rtReflectionSkyOnMiss`.
    public var rtReflectionSkyOnMiss: Bool { get { kRT.rtReflectionSkyOnMiss } set { kRT.rtReflectionSkyOnMiss = newValue } _modify { yield &kRT.rtReflectionSkyOnMiss } }
    /// Daydream DH-1965 — see `IlluminatoramaRTKnobs.rtReflectionCacheReadsSharpLobes`.
    public var rtReflectionCacheReadsSharpLobes: Bool { get { kRT.rtReflectionCacheReadsSharpLobes } set { kRT.rtReflectionCacheReadsSharpLobes = newValue } _modify { yield &kRT.rtReflectionCacheReadsSharpLobes } }
    /// Daydream DH-2041 — see `IlluminatoramaRTKnobs.rtPathPanesDim`.
    public var rtPathPanesDim: Bool { get { kRT.rtPathPanesDim } set { kRT.rtPathPanesDim = newValue } }
    /// Daydream DH-2110 — see `IlluminatoramaRTKnobs.rtPathEmitters`.
    public var rtPathEmitters: Bool { get { kRT.rtPathEmitters } set { kRT.rtPathEmitters = newValue } }
    /// Daydream DH-1953 — see `IlluminatoramaRTKnobs.rtMetalNoDiffuseGI`.
    public var rtMetalNoDiffuseGI: Bool { get { kRT.rtMetalNoDiffuseGI } set { kRT.rtMetalNoDiffuseGI = newValue } _modify { yield &kRT.rtMetalNoDiffuseGI } }
    /// Daydream DH-1961 — see `IlluminatoramaRTKnobs.rtCoatTracedReflection`.
    public var rtCoatTracedReflection: Bool { get { kRT.rtCoatTracedReflection } set { kRT.rtCoatTracedReflection = newValue } _modify { yield &kRT.rtCoatTracedReflection } }
    /// DH-1961 — whether this frame's trace takes over the coat: only where it reflects EVERY roughness (cutoff ≥ 1,
    /// the export lanes). The deferred pass then leaves the coat's environment out entirely, so a frame whose trace
    /// would fade a rough base out (the live canvas's 0.25 cutoff) must keep the deferred coat.
    /// DH-1961 — the export's path lane: the lighting pass leaves the diffuse hand-off out of the frame and the
    /// trace adds back what it does not replace (`kFrameFlagDiffSkyLeftOut`), instead of writing a stand-in
    /// that can be ~250x the pixel's light and subtracting it in half float. `VIZ_ILLUMI_DIFFSKY_SUBTRACT=1`
    /// keeps the old subtraction for an A/B.
    var diffSkyLeftOutThisFrame: Bool {
        !Self.diffSkySubtractLever && rtPathTracedGI && diffSkyHandoffActive && taaStillAccumulation
    }
    /// Daydream DH-2049 — the export's paths light a leaf from its FAR face as well as its near one, in place of the
    /// deferred estimate (the open sky behind it, unshadowed by the crown). `VIZ_LEAF_FAR_TRACED=0` keeps the estimate.
    var leafFarFaceTracedThisFrame: Bool { Self.leafFarFaceLever && diffSkyLeftOutThisFrame && leafTransmittanceRatio > 0 }
    /// Daydream DH-2110 — the same for a thin sheet (a curtain: `translucencyWeight`): its folds hide the window
    /// from one another and pass its light between them. `VIZ_THIN_FAR_TRACED=0` keeps the deferred estimate.
    /// Not with trace-first, whose first rays are cast without the material record.
    var thinFarFaceTracedThisFrame: Bool {
        Self.thinFarFaceLever && translucencyEnabled && diffSkyLeftOutThisFrame && (rtPathWavefront || !rtPathTraceFirst)
    }
    static let thinFarFaceLever = getenv("VIZ_THIN_FAR_TRACED").map { String(cString: $0) != "0" } ?? true
    /// Daydream DH-2050 — a leaf shades with the face the viewer sees. The export's path lane by default; the live view
    /// waits on a taste call (it reads softer and paler). `VIZ_LEAF_FACES_VIEWER=1` everywhere, `=0` nowhere.
    var leafFacesViewerThisFrame: Bool { Self.leafFacesViewerLever ?? leafFarFaceTracedThisFrame }
    /// DH-2128 — a leaf's traced reflection brings the sky it sees, wide, with the reflectance of a blade seen at an average
    /// angle: shaded hedges and crowns match Cycles' greyer green. `VIZ_LEAF_SKY=0` none · `1` at the blade's own gloss
    /// and its raw angle (DH-2091; frosts a crown lit by its clumps' leaned normals) · `2` its own gloss, average angle.
    static let leafSkyBits: UInt32 = getenv("VIZ_LEAF_SKY").map { ["0": 1, "1": 3, "2": 7][String(cString: $0)] ?? 15 } ?? 15
    static let leafFacesViewerLever = getenv("VIZ_LEAF_FACES_VIEWER").map { String(cString: $0) != "0" }
    static let leafFarFaceLever = getenv("VIZ_LEAF_FAR_TRACED").map { String(cString: $0) != "0" } ?? true
    /// DH-1326 instrument: force the cache build's tile stride (4 is what every export ran at while DH-1961's flag
    /// shared the stride's bit).
    static let cacheBuildStrideLever = getenv("VIZ_RC_BUILD_STRIDE").flatMap { Int(String(cString: $0)) }
    static let diffSkySubtractLever = getenv("VIZ_ILLUMI_DIFFSKY_SUBTRACT").map { String(cString: $0) == "1" } ?? false
    var coatTracedThisFrame: Bool { rtCoatTracedReflection && rtReflectionsEnabled && rtReflRoughnessCutoff >= 1 }
    public var rtTracedReflectionSpecularOcclusion: Bool { get { kRT.rtTracedReflectionSpecularOcclusion } set { kRT.rtTracedReflectionSpecularOcclusion = newValue } _modify { yield &kRT.rtTracedReflectionSpecularOcclusion } }
    public var rtReflRays: Int { get { kRT.rtReflRays } set { kRT.rtReflRays = newValue } _modify { yield &kRT.rtReflRays } }
    public var rtSheenTracedLight: Bool { get { kRT.rtSheenTracedLight } set { kRT.rtSheenTracedLight = newValue } _modify { yield &kRT.rtSheenTracedLight } }
    public var rtReflThinCoatReadsCache: Bool { get { kRT.rtReflThinCoatReadsCache } set { kRT.rtReflThinCoatReadsCache = newValue } _modify { yield &kRT.rtReflThinCoatReadsCache } }
    /// Daydream DH-2053.
    public var rtRadianceCacheDespeckle: Bool { get { kRT.rtRadianceCacheDespeckle } set { kRT.rtRadianceCacheDespeckle = newValue } _modify { yield &kRT.rtRadianceCacheDespeckle } }
    public var rtReflClearsSurface: Bool { get { kRT.rtReflClearsSurface } set { kRT.rtReflClearsSurface = newValue } _modify { yield &kRT.rtReflClearsSurface } }
    /// Daydream DH-2076.
    public var rtPathPrimaryRoughLobe: Bool { get { kRT.rtPathPrimaryRoughLobe } set { kRT.rtPathPrimaryRoughLobe = newValue } _modify { yield &kRT.rtPathPrimaryRoughLobe } }
    /// Daydream DH-2080.
    public var rtPathMicrofibreDirect: Bool { get { kRT.rtPathMicrofibreDirect } set { kRT.rtPathMicrofibreDirect = newValue } _modify { yield &kRT.rtPathMicrofibreDirect } }
    /// Daydream DH-2052.
    public var rtReflExactFresnel: Bool { get { kRT.rtReflExactFresnel } set { kRT.rtReflExactFresnel = newValue } _modify { yield &kRT.rtReflExactFresnel } }
    public var rtReflGGXLobe: Bool { get { kRT.rtReflGGXLobe } set { kRT.rtReflGGXLobe = newValue } _modify { yield &kRT.rtReflGGXLobe } }
    /// Daydream DH-2020 — see `IlluminatoramaRTKnobs.rtReflHitSunGloss`.
    public var rtReflHitSunGloss: Bool { get { kRT.rtReflHitSunGloss } set { kRT.rtReflHitSunGloss = newValue } _modify { yield &kRT.rtReflHitSunGloss } }
    /// See `IlluminatoramaRTKnobs.rtReflPathWavefront`.
    public var rtReflPathWavefront: Bool { get { kRT.rtReflPathWavefront } set { kRT.rtReflPathWavefront = newValue } }
    /// See `IlluminatoramaRTKnobs.rtReflSharpGathers`.
    public var rtReflSharpGathers: Int { get { kRT.rtReflSharpGathers } set { kRT.rtReflSharpGathers = newValue } }
    /// See `IlluminatoramaRTKnobs.rtReflSkyRaysWhereSeen`.
    public var rtReflSkyRaysWhereSeen: Bool { get { kRT.rtReflSkyRaysWhereSeen } set { kRT.rtReflSkyRaysWhereSeen = newValue } }
    /// Daydream DH-2187 — see `IlluminatoramaRTKnobs.rtReflJointRays`.
    public var rtReflJointRays: Bool { get { kRT.rtReflJointRays } set { kRT.rtReflJointRays = newValue } }
    /// Daydream DH-2188 — see `IlluminatoramaRTKnobs.rtReflMetalRays`.
    public var rtReflMetalRays: Bool { get { kRT.rtReflMetalRays } set { kRT.rtReflMetalRays = newValue } }
    /// Daydream DH-2189 — see `IlluminatoramaRTKnobs.rtReflSunDisc`.
    public var rtReflSunDisc: Bool { get { kRT.rtReflSunDisc } set { kRT.rtReflSunDisc = newValue } }
    /// Daydream DH-2072 — see `IlluminatoramaRTKnobs.rtReflNoiseTarget`.
    public var rtReflNoiseTarget: Float { get { kRT.rtReflNoiseTarget } set { kRT.rtReflNoiseTarget = max(0, newValue) } _modify { yield &kRT.rtReflNoiseTarget } }
    public var rtReflProgressiveCone: Bool { get { kRT.rtReflProgressiveCone } set { kRT.rtReflProgressiveCone = newValue } _modify { yield &kRT.rtReflProgressiveCone } }
    public var rtReflStillStride: Int { get { kRT.rtReflStillStride } set { kRT.rtReflStillStride = newValue } _modify { yield &kRT.rtReflStillStride } }
    public var rtReflStillStrideMaxFresnel: Float { get { kRT.rtReflStillStrideMaxFresnel } set { kRT.rtReflStillStrideMaxFresnel = newValue } _modify { yield &kRT.rtReflStillStrideMaxFresnel } }
    public var rtReflStillStrideMaxRoughness: Float { get { kRT.rtReflStillStrideMaxRoughness } set { kRT.rtReflStillStrideMaxRoughness = newValue } _modify { yield &kRT.rtReflStillStrideMaxRoughness } }
    public var rtSurfaceSnapEnabled: Bool { get { kRT.rtSurfaceSnapEnabled } set { kRT.rtSurfaceSnapEnabled = newValue } _modify { yield &kRT.rtSurfaceSnapEnabled } }
    public var rtGlassEnabled: Bool { get { kRT.rtGlassEnabled } set { kRT.rtGlassEnabled = newValue } _modify { yield &kRT.rtGlassEnabled } }
    public var rtGlassMaxBounces: UInt32 { get { kRT.rtGlassMaxBounces } set { kRT.rtGlassMaxBounces = newValue } _modify { yield &kRT.rtGlassMaxBounces } }
    public var rtGlassShadowRays: UInt32 { get { kRT.rtGlassShadowRays } set { kRT.rtGlassShadowRays = newValue } _modify { yield &kRT.rtGlassShadowRays } }
    public var rtGlassDispersionEnabled: Bool { get { kRT.rtGlassDispersionEnabled } set { kRT.rtGlassDispersionEnabled = newValue } _modify { yield &kRT.rtGlassDispersionEnabled } }
    public var rtGlassScreenSpaceTransmission: Bool { get { kRT.rtGlassScreenSpaceTransmission } set { kRT.rtGlassScreenSpaceTransmission = newValue } _modify { yield &kRT.rtGlassScreenSpaceTransmission } }
    public var rtGlassDefocusTraceFactor: Int { get { kRT.rtGlassDefocusTraceFactor } set { kRT.rtGlassDefocusTraceFactor = newValue } _modify { yield &kRT.rtGlassDefocusTraceFactor } }
    public var rtGlassDefocusMinCoCTexels: Float { get { kRT.rtGlassDefocusMinCoCTexels } set { kRT.rtGlassDefocusMinCoCTexels = newValue } _modify { yield &kRT.rtGlassDefocusMinCoCTexels } }
    public var svgfEnabled: Bool { get { kRT.svgfEnabled } set { kRT.svgfEnabled = newValue } _modify { yield &kRT.svgfEnabled } }
    public var svgfStillForced: Bool { get { kRT.svgfStillForced } set { kRT.svgfStillForced = newValue } _modify { yield &kRT.svgfStillForced } }
    public var svgfStillLevels: Int { get { kRT.svgfStillLevels } set { kRT.svgfStillLevels = newValue } _modify { yield &kRT.svgfStillLevels } }
    public var svgfDemodulateAlbedo: Bool { get { kRT.svgfDemodulateAlbedo } set { kRT.svgfDemodulateAlbedo = newValue } _modify { yield &kRT.svgfDemodulateAlbedo } }
    public var svgfLevels: Int { get { kRT.svgfLevels } set { kRT.svgfLevels = newValue } _modify { yield &kRT.svgfLevels } }
    public var svgfSigmaL: Float { get { kRT.svgfSigmaL } set { kRT.svgfSigmaL = newValue } _modify { yield &kRT.svgfSigmaL } }
    public var svgfSigmaZ: Float { get { kRT.svgfSigmaZ } set { kRT.svgfSigmaZ = newValue } _modify { yield &kRT.svgfSigmaZ } }
    public var svgfStillPlaneTolerance: Float { get { kRT.svgfStillPlaneTolerance } set { kRT.svgfStillPlaneTolerance = newValue } }   // DH-2120
    public var svgfSigmaN: Float { get { kRT.svgfSigmaN } set { kRT.svgfSigmaN = newValue } _modify { yield &kRT.svgfSigmaN } }
    public var svgfLumFloor: Float { get { kRT.svgfLumFloor } set { kRT.svgfLumFloor = newValue } _modify { yield &kRT.svgfLumFloor } }
    public var emissionSliceBounceColors: [Int32: SIMD3<Float>] { get { kRT.emissionSliceBounceColors } set { kRT.emissionSliceBounceColors = newValue } _modify { yield &kRT.emissionSliceBounceColors } }
    public internal(set) var rtStaleBLASReuseCount: Int { get { kRT.rtStaleBLASReuseCount } set { kRT.rtStaleBLASReuseCount = newValue } _modify { yield &kRT.rtStaleBLASReuseCount } }
}

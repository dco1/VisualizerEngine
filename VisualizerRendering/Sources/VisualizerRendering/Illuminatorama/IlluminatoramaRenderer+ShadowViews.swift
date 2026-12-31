import Foundation
import simd

/// One shadow map a frame rasterises — the key a mesh's per-view record is filed under
/// (`IlluminatoramaMesh.shadowViewDrawOffsets`, Daydream DH-1465).
public enum IlluminatoramaShadowView: Hashable, Sendable {
    /// Sun cascade slice.
    case cascade(Int)
    /// Spot / area-light atlas slice.
    case spot(Int)
    /// Point-light cube face slice (cube × 6 + face).
    case point(Int)
    /// One of the strips a slid sun cascade draws (cascade, strip; DH-2143).
    case cascadePart(Int, Int)

    /// The view a mesh with no record for this one is asked for next: a strip is drawn as its cascade is.
    var whole: IlluminatoramaShadowView? { if case .cascadePart(let c, _) = self { return .cascade(c) }; return nil }
}

extension IlluminatoramaRenderer {
    /// A/B lever: off lists every map, kept or not.
    public nonisolated(unsafe) static var keptShadowMapsNeedNoViews = getenv("VIZ_KEPT_SHADOW_MAP_VIEWS").map { String(cString: $0) != "1" } ?? true

    /// The shadow views THIS frame will rasterise, each with the view-projection its pass draws with
    /// — sun cascades first, then spot slices, then point faces. Valid from `onEncodeFrameCompute` on
    /// (the cascade, spot and point matrices are refit before it runs). A view whose pass the frame
    /// then skips (static reuse) costs nothing; a view not listed draws a mesh's whole shadow record.
    /// A sun cascade that redraws only the rectangle a change reached is given as that rectangle's own frustum (Daydream DH-2039):
    /// a host that culls to it draws one tree again, not the whole neighbourhood.
    /// A sun or lamp map kept whole this frame is not listed (Daydream DH-2139): no pass draws it, and a host copies clusters for every view
    /// it is given. If the pass does draw one after all, it draws the whole shadow record: slower, the same picture.
    public func shadowViewsThisFrame() -> [(view: IlluminatoramaShadowView, viewProjection: simd_float4x4)] {
        var out: [(view: IlluminatoramaShadowView, viewProjection: simd_float4x4)] = []
        if shadowsEnabled {
            let plans = sunCascadePlansAhead(), size = shd.shadowMap.map(\.width) ?? 0
            for c in 0..<sunShadowCascadeCount {
                if Self.keptShadowMapsNeedNoViews, plans?[c] == .reuse { continue }
                if case .region(let r)? = plans?[c], size > 0 {
                    out.append((.cascade(c), Self.scissorFrustum(shd.cascadeVPs[c], r, size: size)))
                } else if case .slide(_, let rects)? = plans?[c], size > 0 {
                    for (i, r) in rects.enumerated() { out.append((.cascadePart(c, i), Self.scissorFrustum(shd.cascadeVPs[c], r, size: size))) }
                } else { out.append((.cascade(c), shd.cascadeVPs[c])) }
            }
        }
        if spotShadowsEnabled {
            let last = shd.lastSpotShadowMats
            for (s, caster) in shd.spotShadowCasters.enumerated()
            where !(Self.keptShadowMapsNeedNoViews && spotSliceKept(s, lastMats: last)) { out.append((.spot(s), caster.matrix)) }
        }
        if pointShadowsEnabled, let faceBuffer = pointShadowFaceBuffer {
            let faces = faceBuffer.contents().bindMemory(to: simd_float4x4.self, capacity: shd.pointShadowCubeCapacity * 6)
            for pl in pointLights where pl.shadowCubeIndex >= 0 {
                for f in 0..<6 {
                    let slice = Int(pl.shadowCubeIndex) * 6 + f
                    out.append((.point(slice), faces[slice]))
                }
            }
        }
        return out
    }
}

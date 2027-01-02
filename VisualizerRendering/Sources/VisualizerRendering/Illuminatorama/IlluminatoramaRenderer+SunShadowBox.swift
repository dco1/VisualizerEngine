import Foundation
import Metal
import OSLog
import simd

// ONE SUN MAP FOR A FLAT WORLD SEEN FROM ABOVE (Munimyni)
// =======================================================
//
// The cascades split the camera's depth range because a perspective view sees far more world far away than near by. A
// parallel view does not: every slice is as wide as the last, so three cascades are three balls of about one size strung
// along the view, overlapping, most of each in empty air, and the scene's every caster is drawn into all three.
//
// When the host says what box its whole world stands in (`sunShadowBox`), an orthographic camera looking down needs one map:
// what it can see inside the box is a slab, and the ball round that slab is what the map covers. With a larger map
// (`sunShadowBoxResolution`) its texels are as fine as the cascades' were, for a third of the draws, and the lighting never
// has two cascades to blend. A view of the whole world takes the box's own ball, where that is smaller, which also holds
// the map still while the camera pans.
//
// Any other camera (perspective, or looking up or along the ground) takes the cascades as before. nil (default) = off.

/// World-space corners of everything that stands in the scene.
public struct IlluminatoramaSunShadowBox: Equatable, Sendable {
    public var lo: SIMD3<Float>, hi: SIMD3<Float>
    public init(lo: SIMD3<Float>, hi: SIMD3<Float>) { self.lo = lo; self.hi = hi }

    /// The ball one sun map must cover for `camera`; nil where one map is the wrong tool.
    /// Everything lit that the camera sees in the box is inside it. Its radius does not change as the camera pans or turns
    /// about the vertical, so the map's texels keep their size.
    func ball(for camera: IlluminatoramaCamera) -> (center: SIMD3<Float>, radius: Float)? {
        let forward = simd_normalize(camera.target - camera.position)
        guard camera.isOrthographic, forward.y < -0.15, lo.y <= hi.y, lo.x <= hi.x, lo.z <= hi.z else { return nil }
        let right = simd_normalize(simd_cross(forward, camera.up)), up = simd_cross(right, forward)
        let half = camera.halfExtents(atViewDistance: 0), middle = camera.frustumCenter(atViewDistance: 0)
        var corners = [SIMD3<Float>](), center = SIMD3<Float>.zero
        for i in 0..<4 {
            let at = camera.position + right * (middle.right + ((i & 1) == 0 ? -half.width : half.width))
                + up * (middle.up + ((i & 2) == 0 ? -half.height : half.height))
            for y in [lo.y, hi.y] {                                    // where this edge of the view goes through the slab
                let p = at + forward * ((y - at.y) / forward.y)
                corners.append(p); center += p
            }
        }
        center /= 8
        var radius = corners.reduce(Float(0)) { max($0, simd_distance($1, center)) }
        let whole = simd_distance(lo, hi) / 2
        if whole < radius { center = (lo + hi) / 2; radius = whole }
        guard radius.isFinite, radius > 0 else { return nil }
        return (center, ceil(radius * 16) / 16)
    }
}

extension IlluminatoramaRenderer {
    /// What box the whole world stands in: see the top of this file. nil (default) = the cascades, always.
    public var sunShadowBox: IlluminatoramaSunShadowBox? { get { kShadow.sunShadowBox } set { kShadow.sunShadowBox = newValue } }
    /// Side of the one map drawn for `sunShadowBox`, in texels (a multiple of 32). It replaces the three cascades' maps while it
    /// is in use: 3072 is 38 MB against the cascades' 50 MB at 2048.
    public var sunShadowBoxResolution: Int { get { kShadow.sunShadowBoxResolution } set { kShadow.sunShadowBoxResolution = newValue } }
    /// Whether the last frame drew its one map for `sunShadowBox` (diagnostic).
    public var sunShadowBoxInUse: Bool { shd.sunBoxBall != nil }

    /// How many sun maps this frame draws.
    var activeSunCascades: Int { shd.sunBoxBall == nil ? sunShadowCascadeCount : 1 }

    /// Decide whether this frame's sun map is the box's, and make the texture it needs: one large slice, or the cascades'.
    func fitSunShadowBox() {
        shd.sunBoxBall = sunShadowBox.flatMap { $0.ball(for: camera) }
        let side = shd.sunBoxBall == nil ? shd.shadowMapResolution! : sunShadowBoxResolution
        let slices = shd.sunBoxBall == nil ? Self.cascadeCount : 1
        guard shd.shadowMap.width != side || shd.shadowMap.arrayLength != slices else { return }
        do {
            shd.shadowMap = try Self.makeShadowMap(device: device, resolution: side, slices: slices)   // frames in flight keep the old one
        } catch {
            Logger(subsystem: "VisualizerRendering", category: "sunShadowBox").error("no sun map of \(side): \(error.localizedDescription)")
            shd.sunBoxBall = nil
            sunShadowBox = nil                                         // the map there is, drawn as cascades
            guard shd.shadowMap.arrayLength != Self.cascadeCount else { return }
            shadowsEnabled = false
        }
        for c in 0..<Self.cascadeCount { noteCascadeRendered(c, nil); shd.heldCascadeFits[c] = nil }
        shd.inactiveCascadesClearedFor = nil
    }
}

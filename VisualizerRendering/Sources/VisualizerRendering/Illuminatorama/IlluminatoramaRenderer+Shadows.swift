import Foundation
import Metal
import OSLog
import QuartzCore
import simd
import VisualizerCore

extension IlluminatoramaRenderer {

    // ── Phase 2.5: Cascaded shadow maps ──────────────────────────────────────
    //
    // Per frame we fit three orthographic light frustums to camera-frustum
    // sub-slices (PSSM, λ=0.5 between log and uniform splits) and rasterise
    // scene depth into a depth2d_array. Disabled cascades still get a depth
    // pass clear, but no draws are issued — keeps the array consistent so
    // the lighting kernel can read from any slice without UB.

    func encodeShadowPasses(_ cb: MTLCommandBuffer) {
        // Even with the sun cascades OFF we still open (and therefore `.clear`) every
        // depth slice to 1.0 and issue no draws — a fully-lit map. Returning early
        // instead (`guard shadowsEnabled else { return }`) left the last ENABLED frame's
        // depths resident in the array, and the lighting kernel gates shadowing on the
        // `kLightingShadowEnabled` FUNCTION CONSTANT alone (`frame.shadowEnabled` is a
        // dead uniform). The init-time uber lighting variant — the one that runs for the
        // frames the shadow-OFF specialization is still compiling in the background — is
        // built with that constant true, so it kept sampling the stale cascade map and
        // printed the previous frame's shadows with the toggle already off. A cleared
        // slice (depth == 1.0) compares as "lit" everywhere, so no consumer can resurrect
        // a shadow regardless of which lighting variant is live. (DH-0619)
        //
        // Cascades past `sunShadowCascadeCount` are never sampled except by cascade
        // `active − 1`'s blend band at the far edge of the range (where a cleared slice reads
        // "lit", the same answer as past `shadowMaxDistance`). So they are cleared ONCE — when
        // the count drops or the map is replaced — and then skipped: a depth clear + store of
        // an empty slice still writes every tile of it.
        let active = shadowsEnabled ? activeSunCascades : Self.cascadeCount
        let inactiveKey = active < Self.cascadeCount ? ObjectIdentifier(shd.shadowMap) : nil
        let inactiveAlreadyClear = inactiveKey != nil && shd.inactiveCascadesClearedFor == inactiveKey
            && shd.inactiveCascadesClearedFrom <= active
        shd.inactiveCascadesClearedFor = inactiveKey
        shd.inactiveCascadesClearedFrom = active
        // DH-1668 — a cascade whose matrix held and that no changed caster reaches keeps its map;
        // one a change DOES reach re-rasterises only the rectangle the change projects to
        // (+SunCascadeReuse.swift). Skipping the pass skips its `.clear` too, so the slice keeps it.
        var plans = takeSunCascadePlans()
        if shadowsEnabled {   // DH-2143 — a map that cannot be copied after all is drawn whole
            for c in 0..<active { if case .slide(let s, _) = plans[c], !encodeSunMapSlide(cb, cascade: c, s) { plans[c] = .full } }
        }
        // DH-1684 — every cascade this frame rasterises gets its draws written by one GPU dispatch
        // first (+GPUShadowDraws.swift); the loop below then draws only what that path leaves it.
        var gpuView: [Int: Int] = [:]   // each cascade's first view; one a rectangle where it draws only parts
        var gpuBatch: GPUShadowBatch?
        if shadowsEnabled {
            var specs: [GPUShadowViewSpec] = []
            for cascade in 0..<active {
                if case .reuse = plans[cascade] { continue }
                let vp = shd.cascadeVPs[cascade], rects = plans[cascade].rects
                gpuView[cascade] = specs.count
                for cullVP in rects.isEmpty ? [vp] : rects.map({ Self.scissorFrustum(vp, $0, size: shd.shadowMap.width) }) {
                    specs.append(GPUShadowViewSpec(vp: vp, cullVP: visibilityCullingEnabled ? cullVP : nil, sun: true,
                                                   reach: visibilityCullingEnabled && cascade < shd.sunReach.count ? shd.sunReach[cascade] : nil))
                }
            }
            gpuBatch = encodeGPUShadowViews(cb, specs, spot: false)
        }
        for cascade in 0..<Self.cascadeCount {
            if cascade >= active && inactiveAlreadyClear { continue }
            if cascade >= shd.shadowMap.arrayLength { continue }   // the one map of `sunShadowBox` has no others to clear
            // An inactive cascade is only ever cleared whole (never reused or drawn into).
            let plan = shadowsEnabled && cascade < active ? plans[cascade] : .full
            if case .reuse = plan {
                staticSkipStats.sunCascadePassesSkipped += 1
                continue
            }
            var slid = false
            if case .slide = plan { slid = true }
            let regions: [MTLScissorRect?] = plan.rects.isEmpty ? [nil] : plan.rects
            if plan == .full { shd.cascadeDrawnWhole[cascade] = shd.cascadeTurnClock }
            noteCascadeRendered(cascade, nil)   // re-armed once it is drawn
            gbs.sunFarthest.stale |= 1 << UInt32(cascade)   // DH-2024
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = shd.shadowMap
            pass.depthAttachment.slice = cascade
            pass.depthAttachment.loadAction = regions[0] == nil ? .clear : .load
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 1.0

            guard let enc = timedRenderEncoder(cb, pass, "shadow.sunCascades") else { continue }
            enc.label = "Illuminatorama.shadow.c\(cascade)"
            // Disabled → the clear above already made this a fully-lit slice; no draws.
            guard shadowsEnabled, cascade < active else { enc.endEncoding(); continue }
            noteCascadeRendered(cascade, shd.cascadeVPs[cascade])
            if slid { staticSkipStats.sunCascadePassesSlid += 1 } else if regions[0] != nil { staticSkipStats.sunCascadePassesPartial += 1 }
            else { staticSkipStats.sunCascadePassesRendered += 1 }
            for (part, region) in regions.enumerated() {
            let view: IlluminatoramaShadowView = slid ? .cascadePart(cascade, part) : .cascade(cascade)
            if let region { encodeShadowRegionClear(enc, region) }
            enc.setRenderPipelineState(shd.shadowPipeline)
            var stage = ShadowStage.full   // DH-1487 — the fragment-less pipeline is bound
            enc.setDepthStencilState(gbs.depthState)
            // Front-face cull keeps the shadow projection biased on the
            // back faces of geometry, which combats acne on lit surfaces
            // without the peter-panning a constant bias alone would cause.
            // Set per group below (`shadowCullMode`) — an OPEN shell has no
            // back face to store, so it opts out and casts two-sided.
            var cull: MTLCullMode = shadowInitialCullMode
            enc.setCullMode(cull)
            enc.setFrontFacing(.counterClockwise)
            applyShadowRasterBias(enc)

            var lightVP = shd.cascadeVPs[cascade]
            enc.setVertexBytes(&lightVP,
                               length: MemoryLayout<simd_float4x4>.stride,
                               index: 3)
            let cascadeCullVP = region.map { Self.scissorFrustum(lightVP, $0, size: shd.shadowMap.width) } ?? lightVP
            // Shader-animated sway (swayMode 2 pendant, 3 wind flap) reads (time, wind, heading) so it casts
            // its swung shadow in phase with the visible mesh; no-op for modes 0/1.
            var shadowClock = SIMD4<Float>(time, treeWindStrength, treeWindHeading, fieldSinkProgress)   // (time, wind, heading, sink)
            enc.setVertexBytes(&shadowClock, length: MemoryLayout<SIMD4<Float>>.stride, index: 4)

            // Phase 4.12 — instanced draw per mesh kind via the recipe
            // built in `uploadInstances`. Same win as the G-buffer pass:
            // one draw call replaces N per-instance draws per cascade /
            // per spot.
            let instStride = MemoryLayout<IlluminatoramaInstance>.stride
            let cullClip = cullVolume(cascadeCullVP)   // DH-0534 (DH-1668: the region's own frustum)
            func drawGroup(_ gi: Int) {
                let group = gbs.meshGroups[gi]
                if !directionalShadowExcludedKinds.isEmpty,
                   directionalShadowExcludedKinds.contains(group.kind) { return }  // e.g. lamps — no sun shadow
                guard let mesh = groupMesh(gi, group) else { return }
                if shouldCull(gi, group, mesh, cullClip, drawn: \.cascadeDrawn, culled: \.cascadeCulled) { return }
                let want = shadowCullMode(mesh)
                if want != cull { cull = want; enc.setCullMode(cull) }
                let off = instStride * group.start
                let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: off)
                enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
                bindShadowCaster(mesh, enc, stage: &stage,   // DH-1487 — near cascades only
                                 cutoutAllowed: cascade < leafCutoutShadowCascades)
                enc.drawMesh(mesh, instanceCount: group.count, pass: .shadow, view: view)
            }
            if let gpuBatch, let vi = gpuView[cascade] {
                // Depth-only: the map is the per-texel minimum whatever the order, so the CPU-drawn
                // groups go first and the GPU-written commands after them.
                for gi in gpuBatch.fallback { drawGroup(gi) }
                executeGPUShadowView(enc, gpuBatch, view: vi + part, cull: &cull)
            } else {
                for gi in gbs.meshGroups.indices { drawGroup(gi) }
            }
            }
            enc.endEncoding()
        }
    }

    /// Refit the three cascade VPs to the current camera + sun. Result lands
    /// in `cascadeVPs` and `cascadeSplitsView`; `uploadFrameUniforms` then
    /// stuffs them into the frame uniform buffer.
    func updateCascades() {
        shd.cascadesFitted = true
        let near = max(camera.zNear, 0.05)
        let far = min(shadowMaxDistance, camera.zFar)
        fitSunShadowBox()
        let count = activeSunCascades   // the active ones share the whole range
        let lambda: Float = 0.5

        // PSSM split distances (in view-space positive distance) — log + uniform.
        // Fixed SIMD storage (count + 1 ≤ 8): this ran every frame and used to
        // heap-allocate three small arrays (splits + the two corner lists below).
        var splitsPos = SIMD8<Float>()
        splitsPos[0] = near
        for i in 1...count {
            let f = Float(i) / Float(count)
            let logSplit = near * pow(far / near, f)
            let uniSplit = near + (far - near) * f
            splitsPos[i] = lambda * logSplit + (1 - lambda) * uniSplit
        }
        // Inactive cascades (`count` < 3) end where the range does, so `pickCascade` never
        // selects them.
        for i in (count + 1)..<(Self.cascadeCount + 1) { splitsPos[i] = far }
        // Expose far-Z of each cascade to the lighting kernel.
        shd.cascadeSplitsView = SIMD4(splitsPos[1], splitsPos[2], splitsPos[3], 0)
        // The box's one map is the whole answer: its split lies so far out that no pixel is in the band that fades into the next.
        if shd.sunBoxBall != nil { shd.cascadeSplitsView = SIMD4(far * 4, far * 4, far * 4, 0) }

        let invView = camera.viewMatrix.inverse

        let toLight = simd_normalize(directionalLightDirection)

        // DH-0858 sub-texel jitter (see below): the wobble must be ONE shared physical
        // light-position shift across all cascades, not scaled per cascade — captured from
        // cascade 0 (the finest) on its iteration, reused by the coarser cascades after it.
        var jitterTexelWorld0: Float = 0
        // Trees in the wind move without any caster change being recorded, so a map kept long would hold their shadows still
        // and then jump: with wind on, never longer than every other frame (Daydream DH-2026).
        let turns = max(1, treeWindStrength > 0 ? min(2, sunCascadeTurnFrames) : sunCascadeTurnFrames)
        shd.cascadeTurnClock &+= 1
        let spreads = cascadesSpread(turns: turns)   // DH-2039
        let stood = simd_distance(shd.lastCascadeEye ?? camera.position, camera.position) < 0.01
        shd.lastCascadeEye = camera.position

        for c in 0..<count {
            let n = splitsPos[c]
            let f = splitsPos[c + 1]
            // Frustum extents at each split plane. Asking the camera keeps this correct
            // for BOTH projections: under perspective the extents open out with
            // distance, under orthographic they are constant (a box, not a pyramid), and
            // a hardcoded `d · tan(fov/2)` here would silently fit the cascades to a cone
            // the ortho camera does not have — shadows would land in the wrong places
            // rather than fail loudly.
            let (hHN, hWN) = camera.halfExtents(atViewDistance: n)
            let (hHF, hWF) = camera.halfExtents(atViewDistance: f)
            // An off-axis camera (`lensShift`) slides each slice's rectangle off the view axis.
            let cN = camera.frustumCenter(atViewDistance: n)
            let cF = camera.frustumCenter(atViewDistance: f)
            // View-space corners (Metal/right-handed: looking down -Z), generated
            // procedurally from the index bits (b0 = ±x, b1 = ±y, b2 = near/far)
            // — same 8 corners the old literal arrays held, no allocation.
            func worldCorner(_ i: Int) -> SIMD3<Float> {
                let isFar = (i & 4) != 0
                return corner(i, isFar ? f : n, isFar ? (hHF, hWF) : (hHN, hWN), isFar ? cF : cN)
            }
            func corner(_ i: Int, _ d: Float, _ h: (height: Float, width: Float), _ c: (up: Float, right: Float)) -> SIMD3<Float> {
                let hH = h.height, hW = h.width
                let v = SIMD4<Float>(c.right + ((i & 1) == 0 ? -hW : hW),
                                     c.up + ((i & 2) == 0 ? -hH : hH), -d, 1)
                let w = invView * v
                return SIMD3(w.x, w.y, w.z)
            }

            // Bounding sphere of the sub-frustum — rotation-invariant, so
            // the cascade extents don't pulse as the camera spins. Two passes
            // (centre, then radius) recompute the corners — 16 mat-vec mults,
            // cheaper than materialising two heap arrays per cascade per frame.
            var center = SIMD3<Float>.zero
            for i in 0..<8 { center += worldCorner(i) }
            center /= 8
            var radius: Float = 0
            for i in 0..<8 {
                radius = max(radius, simd_length(worldCorner(i) - center))
            }
            if let ball = shd.sunBoxBall { center = ball.center; radius = ball.radius }
            // Round the radius up slightly so PCF taps near the sphere edge
            // still find geometry.
            radius = ceil(radius * 16) / 16
            // DH-1625 — a turn-taking cascade keeps the fit it has while that still holds this frame's
            // whole slice (a sphere inside a sphere, so the sides AND the far plane are covered), and
            // re-fits on its own frame or the moment the slice leaves. Its fit is a margin wider so
            // one frame of camera motion stays inside.
            let margin = c == 0 ? sunNearCascadeTurnMargin : sunCascadeTurnMargin
            let drift = center - (shd.lastSliceCenters[c] ?? center)   // where the slice is heading
            var place: SunMapPlace?
            shd.cascadeSlides[c] = nil
            shd.lastSliceCenters[c] = center
            let takesTurns = turns > 1 && (c >= 1 || margin > 0) && !taaEnabled
            if takesTurns {
                // DH-2039 — the slice itself, in the light's own axes: a map holds while this is inside it.
                let axes = SunLightAxes(toLight: toLight)
                var slice: SunSliceBox?
                if sunCascadeHoldsWholeView, stood, turnsOnTheSpot(c) {
                    // It starts where the map before begins to fade into this one (`kCascadeBlendFraction`).
                    let from = c == 0 ? n : n - Self.cascadeBlendFraction * (n - splitsPos[c - 1])
                    let hF = camera.halfExtents(atViewDistance: from), cS = camera.frustumCenter(atViewDistance: from)
                    var box = SunSliceBox()
                    for i in 0..<4 { box.add(axes.map(corner(i, from, hF, cS))) }
                    for i in 4..<8 { box.add(axes.map(worldCorner(i))) }
                    slice = box
                }
                /// The room left in a map centred at `at`: by the ball round the slice, or by the slice itself, whichever is more.
                func room(_ at: SIMD3<Float>, _ mapRadius: Float) -> Float {
                    let ball = mapRadius - radius - simd_length(center - at)
                    guard let slice else { return ball }
                    return max(ball, slice.room(at: axes.map(at), radius: mapRadius, guardTexels: Self.sunMapGuardTexels, mapWidth: shd.shadowMap.width))
                }
                if let held = shd.heldCascadeFits[c],
                   spreads ? shd.cascadeEarly != c && shd.cascadeTurnClock - held.drawn < turns : (shd.cascadeTurnClock + c) % turns != 0,
                   held.toLight == toLight, held.mapWidth == shd.shadowMap.width,
                   room(held.center, held.radius) >= 0,
                   // …and is not much wider than this frame needs: moving in shrinks the slices, and a map fitted from
                   // further out covers them with texels too coarse (DH-2026).
                   held.radius <= radius * (1 + (c == 0 ? 1 : 2) * margin) + 1.0 / 16 {
                    shd.cascadeVPs[c] = held.vp
                    shd.cascadeFitsHeld += 1
                    shd.heldCascadeFits[c]!.lastRoom = shd.cascadeRoom[c] ?? -1
                    shd.cascadeRoom[c] = room(held.center, held.radius)
                    continue
                }
                let needed = radius
                radius = ceil(radius * (1 + margin) * 16) / 16
                let slides = c > 0 && sunMapsSlide(turns: turns)
                // A sixteenth either way is the rounding, not the view: the map keeps the texels it has.
                let before = shd.heldCascadeFits[c].flatMap { $0.toLight == toLight && $0.mapWidth == shd.shadowMap.width ? $0 : nil }
                if slides, let was = before?.radius, was >= radius, was <= radius + 2.0 / 16 { radius = was }
                // DH-2037 — fitted ahead of a moving view, with the slice at the trailing edge: the same margin lasts
                // twice as long. Never further than the margin, so the map covers this frame's slice whole.
                let speed = simd_length(drift)
                if sunCascadeTurnLeads, speed > 1e-4 {
                    // …or, where the slice is narrower than its ball, so that the slice itself has the most room ahead (DH-2039).
                    let lead = slice?.lead(axes.map(drift), radius: radius, guardTexels: Self.sunMapGuardTexels, mapWidth: shd.shadowMap.width)
                    if let lead, lead.travel > 1.9 * (radius - needed) { center = axes.world(lead.center) }
                    else { center += drift / speed * (radius - needed) * 0.9 }
                }
                if slides {
                    let axes = SunLightAxes(toLight: toLight)
                    let to = sunMapPlace(axes.map(center), radius: radius, drift: axes.map(drift), after: before?.place)
                    place = to
                    if let from = before?.place, from.radius == to.radius, from.top == to.top, let vp = before?.vp,
                       shd.cascadeTurnClock - shd.cascadeDrawnWhole[c] < Self.sunMapWholeFrames {
                        shd.cascadeSlides[c] = SunMapSlide(from: vp, dx: to.x - from.x, dy: to.y - from.y)
                    }
                }
            }

            // Build a stable light-space frame. The "up" pick avoids the
            // Y-aligned degeneracy where cross(up, forward) would collapse.
            let lightUpHint: SIMD3<Float> = abs(toLight.y) < 0.95 ? SIMD3(0, 1, 0)
                                                                  : SIMD3(0, 0, 1)
            // Stable cascades: snap the centre to whole shadow texels in the light's own
            // x/y. The sphere fit keeps the cascade's SIZE steady as the camera turns, but
            // its centre still slides with every pan or turn, so the map's texel grid slid
            // across the world by a fraction of a texel each frame and every shadow edge's
            // staircase re-rasterised differently: shadows "quivered" during camera motion
            // (Munimyni's orbiting board camera, TAA off). The light frame's rotation depends
            // only on the light direction, so moving the centre by whole texels along its s/u
            // axes keeps the grid fixed in the world. Radius steps of 1/16 (above) still
            // re-grid, but only while the camera zooms.
            if sunCascadeTexelSnapEnabled {
                let texelWorld = 2 * radius / Float(max(1, shd.shadowMap.width))
                let fwd = -toLight
                let s = simd_normalize(simd_cross(fwd, lightUpHint))
                let u = simd_cross(s, fwd)
                let cs = simd_dot(center, s), cu = simd_dot(center, u)
                center += s * ((cs / texelWorld).rounded() * texelWorld - cs)
                        + u * ((cu / texelWorld).rounded() * texelWorld - cu)
            }
            // Push the eye back beyond the sphere's near side and stretch the
            // far plane to match, so occluders sitting between the light and
            // the visible sub-frustum are still included in the shadow map.
            // A `2 * radius` slack catches buildings / trees / etc. directly
            // above the camera frustum without exploding depth precision.
            let casterSlack: Float = radius * 2
            let lightEye = center + toLight * (radius + casterSlack)
            let lightView = Self.lookAtRH(eye: lightEye, target: center, up: lightUpHint)
            let lightProj = Self.orthoRH(
                left: -radius, right: radius,
                bottom: -radius, top: radius,
                near: 0, far: 2 * radius + casterSlack
            )
            // DH-0858 — sub-texel shadow-map jitter. The window/occluder edge rasterizes into
            // this cascade at whole-texel precision (confirmed by pulling the raw depth texture:
            // texelWorld exactly halves when resolution doubles — a real rasterization limit, not
            // a filtering artifact), and no amount of downstream PCF/denoising can recover detail
            // that was never captured. Jittering the light's own ortho projection by a sub-texel
            // offset each accumulated frame — same Halton(2,3) sequence and taaFrameIndex the
            // camera's own TAA jitter already uses (`uploadFrameUniforms`, further down this file)
            // — re-rasterizes the occluder edge at a different sub-texel position every frame, so
            // the photo lane's existing 32-frame accumulation supersamples the OCCLUDER, not just
            // the receiver. Measured on the "Primary Bedroom, Facing North" repro: sub-pixel edge
            // residual std 1.67 -> 0.87, matching the ~49% gain from doubling shadow-map
            // resolution (1.66 -> 0.85) at zero extra VRAM/GPU cost, since this reuses accumulation
            // that already runs every photo-lane frame. Gated on `taaEnabled` alone (not a
            // separate flag) — harmless no-op magnitude (≤0.5 texel, ~1.6-19.6mm depending on
            // cascade) when TAA is off, and this is the same the-photo-lane-IS-real-TAA-now fact
            // DH-0858's history already re-derived once (a stale "TAA off everywhere" assumption
            // misled two earlier sessions in this same investigation — see DH-0856/0858).
            //
            // The wobble is ONE shared physical light-position shift, not scaled per cascade. A
            // first cut jittered each cascade by a fraction of ITS OWN texel (fine near, coarse
            // far), which regressed `testCascadeSplitDoesNotKinkAShadowEdgeCrossingIt`: cascades
            // 0 and 1 then wobbled by different REAL-WORLD amounts every frame, breaking the
            // agreement the cascade-split blend depends on at their shared boundary. Fix: derive
            // the jitter's world-space magnitude from cascade 0's (finest) texel once, then convert
            // that SAME world shift into each cascade's own NDC units — every cascade moves
            // together, so the blend stays seamless.
            var cascadeVP = place?.matrix(SunLightAxes(toLight: toLight), mapWidth: shd.shadowMap.width) ?? lightProj * lightView
            if taaEnabled {
                if c == 0 { jitterTexelWorld0 = 2 * radius / Float(shd.shadowMap.width) }
                let jh2 = Self.halton(pfx.taaFrameIndex &+ 1, base: 2) - 0.5
                let jh3 = Self.halton(pfx.taaFrameIndex &+ 1, base: 3) - 0.5
                let jx = jh2 * jitterTexelWorld0 / radius
                let jy = jh3 * jitterTexelWorld0 / radius
                var shadowJitter = matrix_identity_float4x4
                shadowJitter.columns.3 = SIMD4(jx, jy, 0, 1)
                cascadeVP = shadowJitter * cascadeVP
            }
            shd.cascadeVPs[c] = cascadeVP
            shd.heldCascadeFits[c] = takesTurns
                ? ShadowState.HeldCascadeFit(vp: cascadeVP, center: center, radius: radius, toLight: toLight, mapWidth: shd.shadowMap.width, drawn: shd.cascadeTurnClock, eye: camera.position, place: place)
                : nil
            shd.cascadeRoom[c] = nil
        }
        shd.cascadeEarly = spreads ? Self.cascadeToRedrawEarly((0..<count).map { cascadeDeadline($0, turns: turns) }) : nil
        fitSunReach(maps: count)
    }

    /// Phase 4.10 — per-spot shadow setup.
    ///
    /// Two things happen here, both on the CPU:
    ///   1. Assign each spot a slice index into `spotShadowAtlas` (first
    ///      `spotShadowAtlasCapacity` spots get slots 0..N-1; the rest
    ///      get -1 = no shadow data).
    ///   2. Compute each shadowed spot's light-space view-projection
    ///      matrix from `(position, direction, outerCone, radius)` and
    ///      stuff it into the spot struct so the uploaded GPU buffer
    ///      carries it through to the lighting kernel.
    ///
    /// The matrix is a standard perspective with FOV = full outer cone
    /// (so the cone fully fits into NDC), near = small fixed bias, far =
    /// the spot's `radius`. Aspect 1.0 (square shadow map).
    func updateSpotShadows() {
        let capacity = spotShadowCapacityRequest
        let enabled = spotShadowsEnabled
        // Slices go to the shadow-CASTING spots, compacted — not to array indices. A spot with
        // `castsShadow == 0` is skipped and, crucially, does not consume the slice it would
        // have sat on, so a later caster can still have one. Before this the slice WAS the
        // index, which made `castsShadow`'s host-side equivalent (sorting a cone to the back
        // of the array) a no-op in any scene under capacity: the cone landed under the cap and
        // was shadowed anyway. See `IlluminatoramaSpotLight.castsShadow`.
        //
        // Every spot starts unshadowed so a light that loses (or never wanted) a slice cannot
        // sample a stale one — the same reset `updatePointShadows` does.
        shd.spotShadowCasters.removeAll(keepingCapacity: true)
        for i in 0..<spotLights.count { spotLights[i].shadowSliceIndex = -1 }
        for i in 0..<areaLights.count { areaLights[i].shadowSliceIndex = -1 }
        guard enabled else { return }
        // DH-0601 — window portals (area lights) claim slices FIRST. Daylight is the room's
        // dominant daytime source, so it outranks a fixture cone when the atlas is tight; at
        // night there are no portals (dayFrac 0 ⇒ none emitted), so every slice still goes to
        // fixtures. `windowDaylightMode != .portals` scenes never set `castsShadow`, so this
        // loop is a no-op for them (and for Visualizer softboxes).
        for i in 0..<areaLights.count {
            guard areaLights[i].castsShadow != 0 else { continue }
            guard shd.spotShadowCasters.count < capacity else { break }
            let slice = shd.spotShadowCasters.count
            areaLights[i].shadowSliceIndex = Int32(slice)
            var m = areaShadowMatrix(areaLights[i])
            // DH-0889 — sub-texel jitter of the portal's projection, the DH-0858 cascade fix
            // applied to the portal slices. A portal map is ONE 150° perspective, so on a wall
            // its light grazes a texel smears across ~10 screen px and a thin occluder's shadow
            // edge prints as a sawtooth, one tooth per texel. Shifting the projection by a
            // Halton(2,3) sub-texel offset each accumulated frame re-rasterises the occluder at a
            // new sub-texel position, so the still's accumulation supersamples it. The SAME
            // matrix renders the slice and samples it, and a changed matrix already defeats the
            // static-slice reuse (`mats == lastSpotShadowMats`), so nothing reads a stale map.
            // Off by default: the live canvas keeps its reuse; a host enables it for stills.
            if areaShadowJitterEnabled && taaEnabled {
                let texel = 2 / Float(max(1, shd.spotShadowAtlas.width))
                var j = matrix_identity_float4x4
                j.columns.3 = SIMD4((Self.halton(pfx.taaFrameIndex &+ 1, base: 2) - 0.5) * texel,
                                    (Self.halton(pfx.taaFrameIndex &+ 1, base: 3) - 0.5) * texel, 0, 1)
                m = j * m
            }
            areaLights[i].shadowMatrix = m
            // A portal faces INTO the room and its frustum is capped at the portal range —
            // the exterior lawn (the only GPU-fed geometry) can never enter it, so the slice
            // is reusable while the CPU-visible scene holds (same argument as an interior cone,
            // DH-0631).
            shd.spotShadowCasters.append(ShadowCaster(matrix: m, reuseBit: true, owner: .area(i)))
        }
        for i in 0..<spotLights.count {
            guard spotLights[i].castsShadow != 0 else { continue }
            guard shd.spotShadowCasters.count < capacity else { break }
            let slice = shd.spotShadowCasters.count
            spotLights[i].shadowSliceIndex = Int32(slice)
            // Light view: apex at spot.position, looking down the spot's
            // direction (which already points the way light travels).
            let position = spotLights[i].position
            let dir = simd_normalize(spotLights[i].direction)
            // Pick a stable up that isn't degenerate with the cone axis.
            let upHint: SIMD3<Float> = abs(dir.y) < 0.95 ? SIMD3(0, 1, 0)
                                                          : SIMD3(0, 0, 1)
            let lightView = Self.lookAtRH(eye: position,
                                           target: position + dir,
                                           up: upHint)
            // Cone half-angle from cosine. `outerCone` is `cos(half-angle)`
            // and the perspective takes the FULL field-of-view (= 2 ×
            // half-angle). Add a small margin (10%) so the cone edge
            // doesn't graze the edge of the shadow map.
            let halfAngle = acos(min(0.9999, max(0.01, spotLights[i].outerCone)))
            let fovY = min(2.95, halfAngle * 2 * 1.1) // clamp <170° to avoid divergence
            let far  = max(0.5, spotLights[i].radius)
            // DERIVED, not fixed. A hardcoded 0.1 m near plane clips the occluder nearest the
            // bulb, and for a fixture standing against a wall that occluder IS the wall. A ray
            // from the bulb to a floor point at horizontal distance d crosses a wall face at
            // lateral offset o at view depth h·o/d, so the near plane silently stops shadowing
            // beyond d = h·o/near. With a floor lamp 43 mm off a wall face (bulb 1.19 m up,
            // 1.79 m pool) that cutoff is 0.51 m — the lamp's own foot — and its light leaks
            // across the room. It only became reachable when `shadowStoresFrontFaces` flipped
            // true (2026-08-19): storing the NEAR face moved the occluder from 157 mm off the
            // light to 43 mm, inside the clip. Measured on
            // `testWallOcclusionIsTheShadowMapNotJustConeDirection`: far-room delta 0.6 luma
            // shipped, 71.8 with the old convention.
            //
            // The atlas is 512² `.depth32Float`, so far/near ≈ 500 costs nothing in precision.
            let near = max(0.005, far * 0.002)
            let proj = Self.perspectiveRH(fovY: fovY, aspect: 1.0, near: near, far: far)
            spotLights[i].shadowMatrix = proj * lightView
            let reuse = spotLights[i].castsShadow & IlluminatoramaSpotLight.castsShadowIgnoresGPUGeometry != 0
            shd.spotShadowCasters.append(ShadowCaster(matrix: spotLights[i].shadowMatrix,
                                                  reuseBit: reuse, owner: .spot(i)))
        }
        ensureSpotShadowAtlas(casting: shd.spotShadowCasters.count)
        // If the reallocation could not happen, no slice index may point past the atlas —
        // trim the surplus back to unshadowed (the same state a caster past the cap is in).
        while shd.spotShadowCasters.count > shd.spotShadowAtlasCapacity {
            switch shd.spotShadowCasters.removeLast().owner {
            case .spot(let i): spotLights[i].shadowSliceIndex = -1
            case .area(let i): areaLights[i].shadowSliceIndex = -1
            }
        }
        stickSpotShadowSlicesToLastFrame()   // DH-1064 — +SpotShadowSlots.swift
    }

    /// DH-0601 — the light-space view-projection for a window portal's VISIBILITY shadow map.
    /// A single perspective from the portal centre looking along its inward emitting normal
    /// (`normalize(cross(ex, ey))`), wide enough to frame the room the portal lights. It cannot
    /// cover the full emitting hemisphere — the LTC eval still lights the grazing edges — but a
    /// receiver outside the frustum reads as fully visible (the same fallback the spot path
    /// takes), and the near/mid room where objects actually stand is well inside it. Near/far
    /// follow the spot convention against the same 512² depth atlas.
    private func areaShadowMatrix(_ al: IlluminatoramaAreaLight) -> simd_float4x4 {
        var nL = simd_cross(al.ex, al.ey)
        let len = simd_length(nL)
        guard len > 1e-6 else { return matrix_identity_float4x4 }
        nL /= len
        let upHint: SIMD3<Float> = abs(nL.y) < 0.95 ? SIMD3(0, 1, 0) : SIMD3(0, 0, 1)
        let lightView = Self.lookAtRH(eye: al.center, target: al.center + nL, up: upHint)
        let far  = max(0.5, al.radius)
        let near = max(0.005, far * 0.002)
        // ~150° — wide enough to reach the near-window floor and flanking walls without the
        // grazing-edge precision loss of a full 170°.
        let fovY: Float = 2.62
        let proj = Self.perspectiveRH(fovY: fovY, aspect: 1.0, near: near, far: far)
        return proj * lightView
    }

    /// DH-0134 — size the spot-shadow atlas to the host's request, lazily.
    ///
    /// Grows only when a CASTER needs a slice the atlas does not have (never on the request
    /// alone, so a host that asks for 64 and has three lamps still pays for 8), in whole
    /// 8-slice steps so a scene gaining lights one at a time does not reallocate per light,
    /// and never past the request. Shrinks back to the shipped 8-slice footprint when the
    /// request drops below the allocation — the host left its photo lane. A failed
    /// reallocation keeps the old atlas; the caller trims slice indices to what exists.
    private func ensureSpotShadowAtlas(casting: Int) {
        let request = spotShadowCapacityRequest
        let floor = Self.spotShadowCapacityDefault
        var want = shd.spotShadowAtlasCapacity
        if casting > want { want = min(request, ((casting + 7) / 8) * 8) }
        if request < want && want > floor { want = max(floor, request) }
        guard want != shd.spotShadowAtlasCapacity else { return }
        reallocateSpotShadowAtlas(resolution: spotShadowMapResolution, capacity: want)
    }

    /// Rebuild the spot/area shadow atlas at `resolution` × `capacity`, and drop every cache that
    /// points at the old texture. The ONE place the atlas is replaced, so a resolution change and
    /// a capacity change cannot forget different halves of the invalidation.
    func reallocateSpotShadowAtlas(resolution: Int, capacity: Int) {
        let fresh: MTLTexture
        do {
            fresh = try Self.makeSpotShadowAtlas(device: device,
                                                 resolution: resolution,
                                                 capacity: capacity)
        } catch {
            Self.log.error("spot-shadow atlas reallocation to \(capacity) slices at \(resolution)² failed: \(error.localizedDescription); keeping \(self.shd.spotShadowAtlasCapacity)")
            return
        }
        shd.spotShadowAtlas = fresh
        shd.spotShadowAtlasCapacity = capacity
        // The cached pass descriptors point at the OLD texture, and the static-scene skip
        // would otherwise believe the (empty) new atlas already holds this frame's maps.
        shd.spotShadowPassDescs.removeAll()
        shd.spotShadowRegionPassDescs.removeAll()
        shd.spotShadowPassLabels.removeAll()
        shd.lastSpotShadowMats.removeAll()
    }

    /// Render the depth-only pass for each shadowed spot into its slice
    /// of the spot shadow atlas. Skips when the toggle is off, when no
    /// spots are present, or when the host hasn't pushed any instances
    /// (no occluders → no shadow data needed).
    func encodeSpotShadowPasses(_ cb: MTLCommandBuffer) {
        // DH-1590 — after this encode every slice either re-rendered or was checked against the
        // pending caster changes, so they are spent whichever way the function leaves.
        defer { consumeShadowCasterChanges() }
        guard spotShadowsEnabled, !shd.spotShadowCasters.isEmpty, !instances.isEmpty else {
            // Nothing is rendered into the atlas this frame, so after it no slice can vouch for
            // the scene — without this a scene edited while spot shadows were off came back on
            // to maps of the old scene, passing the matrix test.
            shd.lastSpotShadowMats.removeAll()
            return
        }
        let count = shd.spotShadowCasters.count
        // PERF (static-scene skip): spot shadow maps are LIGHT-space — a camera
        // orbit re-rendered every slice (up to 8 full scene depth passes) into
        // byte-identical maps every frame. When the scene content held (see
        // `sceneStaticForShadows`) and every slice's light matrix is unchanged,
        // the atlas already contains exactly these maps — reuse them.
        let mats = shd.spotShadowCasters.map { $0.matrix }
        let reuseAllowed = spotShadowReuseEnabled
        let perSliceDirty = spotShadowPerSliceDirtyEnabled && !Self.staticSkipDisabled
        // DH-1590 — a change recorded on a frame this pass did not run is still owed to the atlas.
        let noPendingChange = !perSliceDirty || (shd.pendingCasterChange.isEmpty && !shd.pendingCasterChangeUnbounded)
        if reuseAllowed && sceneStaticForShadows && noPendingChange && mats == shd.lastSpotShadowMats {
            staticSkipStats.spotShadowPassesSkipped += count
            shd.lastSpotVerdicts = Array(repeating: "", count: count)
            return
        }
        // DH-1064 — reuse is decided PER SLICE against the matrix that slice was last rendered
        // with, not against the whole array: when the caster set changes (a portal or cone joins
        // the budget as the camera travels), `stickSpotShadowSlicesToLastFrame` has kept every
        // surviving caster on its old slice, so only the slices whose matrix really moved
        // re-render. Every slice is either re-rendered with `mats[slice]` or reused because it
        // already holds exactly that map, so `lastSpotShadowMats = mats` stays the atlas's truth.
        let lastMats = shd.lastSpotShadowMats
        func sliceHeld(_ slice: Int) -> Bool { slice < lastMats.count && lastMats[slice] == mats[slice] }
        // DH-0631 / DH-0637 — per-slice reuse when the only things keeping the scene from "static"
        // are live GPU-fed geometry (the lawn) and/or swaying pendants. A slice still holds a valid
        // map from the last time it was rendered with this same matrix if (a) every CPU-visible
        // instance held, (b) either no GPU geometry is live or the owner asserts none can enter its
        // cone, and (c) no swaying instance's swing-sphere intersects its cone. Slices that fail
        // (b) or (c) — exterior cones, the can above a swinging pendant — re-render as before.
        let gpuGeometryLive = !fxs.gpuRepackTasks.isEmpty || onEncodeGPUInstances != nil
        // DH-1590 — (d) a caster whose shape changed no longer invalidates the whole atlas: with
        // `perSliceDirty` a slice whose light frustum excludes every changed caster's old AND new
        // bounds still holds its map. Off = any shape change re-renders every slice (pre-DH-1590).
        let shapeBounded = perSliceDirty ? !shd.pendingCasterChangeUnbounded
                                         : gbs.instanceShapeStableFrames >= 1
        let perSliceBase = reuseAllowed && spotShadowGPUGeometryOptOutEnabled && shapeBounded
        shd.lastSpotShadowMats = mats
        // Pass descriptors + labels are cached per slice (they never change after
        // the atlas exists) — this loop used to allocate a fresh descriptor and
        // interpolate a fresh label string per slice per frame.
        while shd.spotShadowPassDescs.count < count {
            let slice = shd.spotShadowPassDescs.count
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = shd.spotShadowAtlas
            pass.depthAttachment.slice = slice
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 1.0
            shd.spotShadowPassDescs.append(pass)
            shd.spotShadowPassLabels.append("Illuminatorama.spotShadow.s\(slice)")
        }
        var verdicts = Array(repeating: "whole", count: count)
        defer { shd.lastSpotVerdicts = verdicts }
        // DH-1684 — decide every slice first (reuse / region / whole), so the slices that do render
        // can have their draws written by one GPU dispatch before their render encoders open.
        var jobs: [(slice: Int, region: MTLScissorRect?)] = []
        for slice in 0..<count {
            if spotSliceKept(slice, lastMats: lastMats) {
                staticSkipStats.spotShadowPassesSkipped += 1
                verdicts[slice] = ""
                continue
            }
            // DH-1674 — a held slice a BOUNDED change reaches re-rasterises only the rectangle the
            // change projects to (+SpotShadowRegion.swift); nil = the whole slice.
            var region: MTLScissorRect?
            if perSliceBase && sliceHeld(slice) {
                // (b) GPU geometry: none live, or the owner asserted none can enter its frustum.
                // (c) Sway (DH-0637): no swaying instance's swing-sphere intersects a spot's cone; an
                //     area-light slice has no cone to test, so it re-renders while anything sways.
                let caster = shd.spotShadowCasters[slice]
                let gpuOK = !gpuGeometryLive || caster.reuseBit
                // DH-1674 — the swing spheres that reach this slice's frustum (nil = one is unbounded).
                // An AREA slice has no cone to test; its frustum is the honest bound (it used to
                // re-render while anything anywhere swayed).
                let swayReach = swayBounds(reaching: caster.matrix)
                let swayOK: Bool
                switch caster.owner {
                case .spot(let li): swayOK = !swayingGeometryCanEnter(spotLights[li])
                case .area:         swayOK = swayReach?.isEmpty ?? false
                }
                if gpuOK && perSliceDirty, let swayReach {
                    let plan = spotSliceRegion(caster.matrix, swaying: swayOK ? [] : swayReach)
                    region = plan.rect
                    verdicts[slice] = plan.verdict
                } else {
                    verdicts[slice] = !gpuOK ? "whole: gpu" : !swayOK ? "whole: sway" : "whole: caster"
                }
            } else if !sliceHeld(slice) {
                verdicts[slice] = "whole: matrix"
            }
            jobs.append((slice, region))
        }
        let instStride = MemoryLayout<IlluminatoramaInstance>.stride
        let gpuBatch = encodeGPUShadowViews(cb, jobs.map { job in
            let vp = shd.spotShadowCasters[job.slice].matrix
            let cullVP = job.region.map { Self.scissorFrustum(vp, $0, size: shd.spotShadowAtlas.width) } ?? vp
            return GPUShadowViewSpec(vp: vp, cullVP: visibilityCullingEnabled ? cullVP : nil, sun: false)
        }, spot: true)
        for (vi, job) in jobs.enumerated() {
            let slice = job.slice, region = job.region
            guard let enc = timedRenderEncoder(cb, region == nil ? shd.spotShadowPassDescs[slice]
                                                                 : spotShadowRegionPassDesc(slice), "shadow.spot") else { continue }
            if let region { encodeShadowRegionClear(enc, region); staticSkipStats.spotShadowPassesPartial += 1 }
            else { staticSkipStats.spotShadowPassesRendered += 1 }
            enc.label = shd.spotShadowPassLabels[slice]
            enc.setRenderPipelineState(shd.shadowPipeline)
            var stage = ShadowStage.full   // DH-1487 — the fragment-less pipeline is bound
            enc.setDepthStencilState(gbs.depthState)
            // Same back-face-cast trick as the cascaded path, and the same per-group
            // opt-out for open shells (`shadowCullMode`).
            var cull: MTLCullMode = shadowInitialCullMode
            enc.setCullMode(cull)
            enc.setFrontFacing(.counterClockwise)
            applyShadowRasterBias(enc)

            var lightVP = shd.spotShadowCasters[slice].matrix
            enc.setVertexBytes(&lightVP,
                               length: MemoryLayout<simd_float4x4>.stride,
                               index: 3)
            // Shader-animated sway (swayMode 2 pendant, 3 wind flap) reads (time, wind, heading) so it casts
            // its swung shadow in phase with the visible mesh; no-op for modes 0/1.
            var shadowClock = SIMD4<Float>(time, treeWindStrength, treeWindHeading, fieldSinkProgress)   // (time, wind, heading, sink)
            enc.setVertexBytes(&shadowClock, length: MemoryLayout<SIMD4<Float>>.stride, index: 4)

            // Phase 4.12 — instanced draw per mesh kind via the recipe
            // built in `uploadInstances`. Same win as the G-buffer pass:
            // one draw call replaces N per-instance draws per cascade /
            // per spot.
            // DH-0534 (DH-1674: a region pass culls to the region's own frustum)
            let cullClip = cullVolume(region.map { Self.scissorFrustum(lightVP, $0, size: shd.spotShadowAtlas.width) } ?? lightVP)
            func drawGroup(_ gi: Int) {
                let group = gbs.meshGroups[gi]
                guard let mesh = groupMesh(gi, group) else { return }
                if shouldCull(gi, group, mesh, cullClip, drawn: \.spotDrawn, culled: \.spotCulled) { return }
                let want = shadowCullMode(mesh)
                if want != cull { cull = want; enc.setCullMode(cull) }
                let off = instStride * group.start
                let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: off)
                enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
                bindShadowCaster(mesh, enc, stage: &stage, cutoutAllowed: true)   // DH-1487
                enc.drawMesh(mesh, instanceCount: group.count, pass: .shadow, view: .spot(slice))
            }
            if let gpuBatch {   // DH-1684 — CPU-only groups first, then the GPU-written commands
                for gi in gpuBatch.fallback { drawGroup(gi) }
                executeGPUShadowView(enc, gpuBatch, view: vi, cull: &cull)
            } else {
                for gi in gbs.meshGroups.indices { drawGroup(gi) }
            }
            enc.endEncoding()
        }
    }

    // ── Point-light cubemap shadows ───────────────────────────────────────────
    //
    // The point-light analogue of `updateSpotShadows` + `encodeSpotShadowPasses`.
    // A point light is omnidirectional, so one perspective shadow map can't cover
    // it — instead we render SIX 90°-FOV depth maps, one per cube face (+X −X +Y
    // −Y +Z −Z), into 6 consecutive slices of a shared depth atlas. The lighting
    // kernel then picks the dominant-axis face from the light→fragment direction,
    // projects the fragment through that face's VP, and PCF-compares — the same
    // matrix-projection + hardware-compare the spot path uses, just with a face
    // pick in front. Result: the bulb is occluded by real geometry (walls block,
    // furniture casts shadows) yet light still POURS through an open doorway,
    // because the doorway is a genuine gap the depth map records as "far".

    /// The 6 cube-face look directions and their stable up vectors (RH). The up
    /// for ±Y avoids the look-at degeneracy where forward ∥ up.
    private static let cubeFaceDirs: [(fwd: SIMD3<Float>, up: SIMD3<Float>)] = [
        (SIMD3( 1, 0, 0), SIMD3(0, 1, 0)),   // +X
        (SIMD3(-1, 0, 0), SIMD3(0, 1, 0)),   // -X
        (SIMD3( 0, 1, 0), SIMD3(0, 0, 1)),   // +Y
        (SIMD3( 0,-1, 0), SIMD3(0, 0,-1)),   // -Y
        (SIMD3( 0, 0, 1), SIMD3(0, 1, 0)),   // +Z
        (SIMD3( 0, 0,-1), SIMD3(0, 1, 0)),   // -Z
    ]

    /// CPU step (mirrors `updateSpotShadows`): choose which point lights get a cube
    /// (the N nearest the camera, capped at `pointShadowCubeCapacity`), stamp each
    /// chosen light's `shadowCubeIndex`, and compute its 6 face view-projection
    /// matrices into `pointShadowFaceBuffer`. Lights not chosen get `shadowCubeIndex
    /// = -1` (kernel treats them as fully visible). A no-op that clears every index
    /// to -1 when the feature is off, so a stale buffer is never sampled.
    func updatePointShadows() {
        // Feature off (or no lazy resources yet) → force every light unshadowed.
        guard pointShadowsEnabled else {
            for i in pointLights.indices { pointLights[i].shadowCubeIndex = -1 }
            return
        }
        ensurePointShadowResources()
        guard let faceBuffer = pointShadowFaceBuffer else {
            for i in pointLights.indices { pointLights[i].shadowCubeIndex = -1 }
            return
        }

        // Rank the shadow-casting lights by camera distance and keep the nearest N.
        let cam = camera.position
        let casters = pointLights.indices
            .filter { pointLights[$0].castsShadow != 0 }
            .sorted { simd_distance(pointLights[$0].position, cam)
                    < simd_distance(pointLights[$1].position, cam) }
        let chosen = Array(casters.prefix(shd.pointShadowCubeCapacity))

        // Everyone starts unshadowed; chosen lights claim a cube page below.
        for i in pointLights.indices { pointLights[i].shadowCubeIndex = -1 }

        let faces = faceBuffer.contents().bindMemory(
            to: simd_float4x4.self, capacity: shd.pointShadowCubeCapacity * 6)
        let near: Float = 0.05
        for (cube, lightIdx) in chosen.enumerated() {
            pointLights[lightIdx].shadowCubeIndex = Int32(cube)
            let pos = pointLights[lightIdx].position
            let far = max(0.5, pointLights[lightIdx].radius)
            // 90° per face so the six frusta tile the full sphere with no gaps.
            let proj = Self.perspectiveRH(fovY: .pi / 2, aspect: 1.0, near: near, far: far)
            for f in 0..<6 {
                let face = Self.cubeFaceDirs[f]
                let view = Self.lookAtRH(eye: pos, target: pos + face.fwd, up: face.up)
                faces[cube * 6 + f] = proj * view
            }
        }
    }

    /// Depth-only pass: render the scene from each chosen point light into its 6
    /// cube-face slices. Reuses `shadowPipeline` + the exact instanced-draw loop
    /// the spot path uses. Skips entirely when the feature is off, when nothing
    /// claimed a cube, or when there are no occluders.
    func encodePointShadowPasses(_ cb: MTLCommandBuffer) {
        guard pointShadowsEnabled, !instances.isEmpty,
              let atlas = shd.pointShadowAtlas, let faceBuffer = pointShadowFaceBuffer
        else { return }
        let cubeCount = pointLights.reduce(0) { $0 + (($1.shadowCubeIndex >= 0) ? 1 : 0) }
        guard cubeCount > 0 else { return }

        // PERF (static-scene skip): a point cube is 6 full scene depth passes,
        // and its face matrices depend only on the light's position + radius
        // (the ranking that ASSIGNS cubes is camera-driven, so orbit can still
        // reshuffle pages — that breaks the assignment vector and re-renders).
        // With stable content, identical (pos, radius) per cube-holder, and an
        // identical page assignment, the atlas already holds these cubes.
        var sig: [SIMD4<Float>] = []
        var assigns: [Int32] = []
        for pl in pointLights where pl.shadowCubeIndex >= 0 {
            sig.append(SIMD4(pl.position, pl.radius))
            assigns.append(pl.shadowCubeIndex)
        }
        if sceneStaticForShadows && sig == shd.lastPointShadowSig && assigns == shd.lastPointCubeAssign {
            staticSkipStats.pointShadowPassesSkipped += cubeCount * 6
            return
        }
        shd.lastPointShadowSig = sig
        shd.lastPointCubeAssign = assigns

        let faces = faceBuffer.contents().bindMemory(
            to: simd_float4x4.self, capacity: shd.pointShadowCubeCapacity * 6)
        let instStride = MemoryLayout<IlluminatoramaInstance>.stride
        // Pass descriptors + labels cached per cube-face slice (fixed atlas).
        while shd.pointShadowPassDescs.count < shd.pointShadowCubeCapacity * 6 {
            let slice = shd.pointShadowPassDescs.count
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = atlas
            pass.depthAttachment.slice = slice
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 1.0
            shd.pointShadowPassDescs.append(pass)
            shd.pointShadowPassLabels.append("Illuminatorama.pointShadow.c\(slice / 6).f\(slice % 6)")
        }
        for pl in pointLights where pl.shadowCubeIndex >= 0 {
            let cube = Int(pl.shadowCubeIndex)
            for f in 0..<6 {
                let slice = cube * 6 + f
                guard let enc = timedRenderEncoder(cb, shd.pointShadowPassDescs[slice], "shadow.point") else { continue }
                enc.label = shd.pointShadowPassLabels[slice]
                enc.setRenderPipelineState(shd.shadowPipeline)
                var stage = ShadowStage.full   // DH-1487 — the fragment-less pipeline is bound
                enc.setDepthStencilState(gbs.depthState)
                // Back-face cast, same acne mitigation as the sun / spot maps, and the
                // same per-group opt-out for open shells (`shadowCullMode`).
                var cull: MTLCullMode = shadowInitialCullMode
                enc.setCullMode(cull)
                enc.setFrontFacing(.counterClockwise)
                applyShadowRasterBias(enc)

                var lightVP = faces[slice]
                enc.setVertexBytes(&lightVP, length: MemoryLayout<simd_float4x4>.stride, index: 3)
                var shadowClock = SIMD4<Float>(time, treeWindStrength, treeWindHeading, fieldSinkProgress)   // (time, wind, heading, sink)
                enc.setVertexBytes(&shadowClock, length: MemoryLayout<SIMD4<Float>>.stride, index: 4)

                let cullClip = cullVolume(lightVP)   // DH-0534
                for (gi, group) in gbs.meshGroups.enumerated() {
                    guard let mesh = groupMesh(gi, group) else { continue }
                    if shouldCull(gi, group, mesh, cullClip, drawn: \.pointDrawn, culled: \.pointCulled) { continue }
                    let want = shadowCullMode(mesh)
                    if want != cull { cull = want; enc.setCullMode(cull) }
                    let off = instStride * group.start
                    let inst = mesh.instanceBinding(ring: currentInstanceBuffer, groupOffset: off)
                    enc.setVertexBuffer(inst.buffer, offset: inst.offset, index: 2)
                    bindShadowCaster(mesh, enc, stage: &stage, cutoutAllowed: false)   // DH-1487 — whole cards
                    enc.drawMesh(mesh, instanceCount: group.count, pass: .shadow, view: .point(slice))
                }
                enc.endEncoding()
            }
        }
    }

    /// Lazily allocate the point-shadow depth atlas (6 slices per cube) + the
    /// per-face matrix buffer the first time the feature is enabled. A no-op once
    /// allocated. Never called on a Visualizer frame (feature stays off), so the
    /// memory is only paid where the app opts in.
    private func ensurePointShadowResources() {
        if shd.pointShadowAtlas == nil {
            let d = MTLTextureDescriptor()
            d.textureType = .type2DArray
            d.pixelFormat = .depth32Float
            d.width = shd.pointShadowMapResolution
            d.height = shd.pointShadowMapResolution
            d.arrayLength = shd.pointShadowCubeCapacity * 6
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            if let t = device.makeTexture(descriptor: d) {
                t.label = "Illuminatorama.pointShadowAtlas"
                shd.pointShadowAtlas = t
            }
        }
        if shd.pointShadowFaceBufferA == nil || shd.pointShadowFaceBufferB == nil {
            let len = MemoryLayout<simd_float4x4>.stride * shd.pointShadowCubeCapacity * 6
            if let a = device.makeBuffer(length: len, options: .storageModeShared),
               let b = device.makeBuffer(length: len, options: .storageModeShared) {
                a.label = "Illuminatorama.pointShadowFacesA"
                b.label = "Illuminatorama.pointShadowFacesB"
                shd.pointShadowFaceBufferA = a
                shd.pointShadowFaceBufferB = b
            }
        }
    }
}

// MARK: - ShadowState

/// Shadow maps: sun cascades, spot atlas, point cubes, static-scene reuse bookkeeping.
/// Owned by the renderer as `shd`; every member keeps the name it had on the renderer.
@MainActor
final class ShadowState {
    /// Spot-shadow skip signature: the atlas slices currently hold depth maps
    /// rendered with exactly these light matrices (and the stable content).
    var lastSpotShadowMats: [simd_float4x4] = []
    /// DH-1590 — world bounds of every caster whose shadow SHAPE changed (old pose AND new pose)
    /// since the spot atlas was last encoded; `pendingCasterChangeUnbounded` = a change could not
    /// be bounded (no CPU bounds, or too many), so every slice must re-render. Recorded by
    /// `updateSceneStability`, consumed by `encodeSpotShadowPasses` — see +SpotShadowDirty.swift.
    var pendingCasterChange: [IlluminatoramaCullBounds] = []
    var pendingCasterChangeUnbounded = false
    var lastCasterChange: [IlluminatoramaCullBounds] = []
    /// DH-1673 — the mesh kind behind each `pendingCasterChange` / `lastCasterChange` box (nil =
    /// not one kind). Diagnostic only — `spotShadowLastCasterChangeKinds`.
    var pendingCasterChangeKinds: [IlluminatoramaRenderer.MeshKind?] = []
    var lastCasterChangeKinds: [IlluminatoramaRenderer.MeshKind?] = []
    var lastCasterChangeUnbounded = false
    /// DH-1668 — the same record for the SUN CASCADES, consumed by `encodeShadowPasses` (the spot
    /// atlas and the cascades encode under different switches, so each keeps its own).
    var cascadeChange = IlluminatoramaCasterChangeLog()
    /// This frame's plan for each cascade, once something asked before the shadow pass (`sunCascadePlansAhead`).
    var cascadePlansAhead: [IlluminatoramaRenderer.CascadePlan]?
    /// The cascades are fitted and their pass is still to come: the only time a plan may be made ahead of it.
    var cascadesFitted = false
    /// Casters that changed level of detail, for the map each is lit from (`noteSunCasterDetailChange`).
    var cascadeDetailChange = Array(repeating: IlluminatoramaCasterChangeLog(), count: 3)
    /// DH-1668 — meshes removed since the last stability update, by the kind they were drawn as:
    /// last frame's instances may still name them, and their bounds are the OLD pose of a swap.
    /// Emptied at the end of every `updateSceneStability`.
    var departedMeshes: [IlluminatoramaRenderer.MeshKind: IlluminatoramaMesh] = [:]
    /// Why the caster-change record last went unbounded (diagnostic; "" = it has not).
    var casterChangeUnboundedReason = ""
    var lastShapeChangeTally: (kind: Int, matrix: Int, other: Int, sameCount: Bool) = (0, 0, 0, true)
    var lastCasterRecordMs: Double = 0
    /// DH-1668 — per cascade, the light matrix its slice was last rasterised with (nil = the slice
    /// holds nothing reusable), and the raster state it was rasterised under.
    var lastCascadeVPs: [simd_float4x4?] = Array(repeating: nil, count: 3)
    var lastCascadeRasterKey: IlluminatoramaRenderer.CascadeRasterKey?
    /// DH-1668 — why each cascade re-rendered on the last frame ("" = reused). Diagnostic.
    var lastCascadeVerdicts: [String] = []

    var spotShadowCasters: [IlluminatoramaRenderer.ShadowCaster] = []
    /// Point-shadow skip signature: (position, radius) per cube-holding light in
    /// enumeration order + the cube-page assignment vector. Any ranking change,
    /// light move, or radius change breaks equality → re-render.
    var lastPointShadowSig: [SIMD4<Float>] = []
    var lastPointCubeAssign: [Int32] = []
    /// Cached per-slice shadow pass descriptors + labels (spot atlas slices and
    /// point cube-face slices) — built once, reused every re-render; the encode
    /// loops used to allocate ~35 descriptors + label strings per frame.
    var spotShadowPassDescs: [MTLRenderPassDescriptor] = []
    /// DH-1674 — per slice, the LOAD-action twin of `spotShadowPassDescs` a region re-render opens,
    /// and what the last encode did with each slice (`spotShadowLastVerdicts`).
    var spotShadowRegionPassDescs: [MTLRenderPassDescriptor] = []
    var lastSpotVerdicts: [String] = []
    var spotShadowPassLabels: [String] = []
    var pointShadowPassDescs: [MTLRenderPassDescriptor] = []
    var pointShadowPassLabels: [String] = []

    /// World-space spheres that bound every SWAYING instance's whole swing (DH-0637): the mesh's
    /// bounding sphere under the instance's matrix, grown by the pendulum's reach (amplitude ×
    /// diameter, an upper bound on how far a top-pivot pendant's foot travels) and its jostle.
    /// Rebuilt with `contentHasSway`, i.e. only when the instance SHAPE changed — never per frame.
    /// A swaying instance whose mesh has no CPU-readable vertices contributes an unbounded entry
    /// (`radius = .infinity`), which blocks every cone, the old behaviour.
    var swayingSpheres: [(center: SIMD3<Float>, radius: Float)] = []

    // Phase 2.5 — cascaded shadow maps. One depth array (3 slices) shared
    // across cascades; per-slice views aren't required because we attach a
    // single slice at a time via `pass.depthAttachment.slice`. The cascade
    // VP matrices are recomputed per frame and stuffed into FrameUniforms.
    var shadowMap: MTLTexture!
    var cascadeVPs: [simd_float4x4] = Array(repeating: matrix_identity_float4x4, count: 3)
    /// DH-1625 — the fit each turn-taking cascade currently holds (`sunCascadeTurnFrames`).
    struct HeldCascadeFit { var vp: simd_float4x4; var center: SIMD3<Float>; var radius: Float; var toLight: SIMD3<Float>; var mapWidth: Int
        /// The clock when it was drawn, and the room it had left the frame before last (`cascadeDeadline`).
        var drawn: Int; var lastRoom: Float = -1
        /// Where the camera stood (`turnsOnTheSpot`).
        var eye = SIMD3<Float>.zero
        /// Its place on the grid the maps slide over (`sunMapsSlide`).
        var place: SunMapPlace? }
    var heldCascadeFits: [HeldCascadeFit?] = Array(repeating: nil, count: 3)
    /// DH-2143 (+SunCascadeSlide.swift): where this frame's map came from, if from the one before; the clock when each was last drawn whole.
    var cascadeSlides: [SunMapSlide?] = [nil, nil, nil], cascadeDrawnWhole = [0, 0, 0]
    var slideScratch: MTLTexture?
    var cascadeTurnClock = 0
    /// Where the camera stood last frame (`turnsOnTheSpot`).
    var lastCascadeEye: SIMD3<Float>?
    /// Each cascade slice's centre last frame (`sunCascadeTurnLeads`).
    var lastSliceCenters: [Int: SIMD3<Float>] = [:]
    var cascadeFitsHeld = 0
    /// DH-2039 — the room each held map has left (nil: drawn this frame), and the map to redraw early next frame.
    var cascadeRoom: [Float?] = [nil, nil, nil], cascadeEarly: Int?

    // Phase 4.10 — depth atlas for spot light shadow maps. One slice per
    // shadowed spot. 8 slices × 512² × 4-byte depth = 8 MB at rest. NOT fixed any more
    // (DH-0134): `ensureSpotShadowAtlas` reallocates toward the host's
    // `spotShadowCapacityRequest` when a caster needs a slice it does not have, and shrinks
    // back when the request drops. Every binding reads the var at encode time, and the
    // cached per-slice pass descriptors are dropped on reallocation.
    var spotShadowAtlas: MTLTexture!
    var spotShadowAtlasCapacity: Int = IlluminatoramaRenderer.spotShadowCapacityDefault

    var cascadeSplitsView: SIMD4<Float> = .zero
    /// What this frame's one sun map covers, where `sunShadowBox` stands in for the cascades.
    var sunBoxBall: (center: SIMD3<Float>, radius: Float)?
    /// Which casters each sun map needs: those whose shadow can come into the picture (+SunReach.swift). Empty = all of them.
    var sunReach: [IlluminatoramaSunReach] = []
    /// The shadow map whose slices from `inactiveCascadesClearedFrom` up were last cleared
    /// as inactive (`sunShadowCascadeCount` < 3); nil while every cascade is drawn.
    var inactiveCascadesClearedFor: ObjectIdentifier?
    var inactiveCascadesClearedFrom = IlluminatoramaRenderer.cascadeCount

    // ── Point-light cubemap shadows (lazy — allocated on first enable) ─────────
    // A single depth 2D-array texture holds every shadowed point light's cube as
    // 6 consecutive slices (light c, face f → slice c*6 + f). Reusing a 2D-array
    // (not a native cube) lets the depth PASS reuse the exact spot-shadow slice
    // mechanism, and the SAMPLE reuse the exact matrix-projection + PCF path
    // (per-face perspective VP, dominant-axis face select). Nil until the first
    // frame `pointShadowsEnabled` is true → Visualizer never allocates it.
    var pointShadowAtlas: MTLTexture?
    /// The 6 face view-projection matrices per shadow-casting light, uploaded to
    /// the GPU so the kernel can project a fragment into the chosen face. Layout:
    /// `[cube0.face0 … cube0.face5, cube1.face0 …]`. Grown with the atlas.
    // A/B ring pair (see the MFIF ring block) — `updatePointShadows` rewrites the
    // face matrices on the CPU every frame, so the slot must alternate with the
    // frame parity or the in-flight frame's kernel reads mid-write matrices.
    var pointShadowFaceBufferA: MTLBuffer?
    var pointShadowFaceBufferB: MTLBuffer?

    let pointShadowCubeCapacity: Int = 4      // N nearest shadow-casting lights
    let pointShadowMapResolution: Int = 512

    var shadowPipeline: MTLRenderPipelineState!
    /// DH-1487 — the leaf-cutout depth stage (a fragment that discards outside the card's leaf).
    var shadowPipelineCutout: MTLRenderPipelineState?
    /// DH-1973 — the octahedral impostor's shadow stage (a light-facing card, coverage-discarded).
    var shadowPipelineOcta: MTLRenderPipelineState?
    var shadowPipelinePositions: MTLRenderPipelineState?   // DH-1625
    var positionStreamDraws = 0
    /// DH-1668 — scissored far-plane clear for partial cascade re-renders (nil = unavailable).
    var shadowRegionClearPipeline: MTLRenderPipelineState?
    var shadowRegionClearDepth: MTLDepthStencilState?

    // ── Per-frame input buffers — ring-buffered (maxFramesInFlight) ─────────────
    // These hold the frame's uniforms + lights + impostor params. They are
    // `memcpy`'d in place at the top of every `render()` and bound (read-only)
    // by that frame's GPU passes. At `maxFramesInFlight == 1` an in-place
    // single buffer was safe. At 2 the CPU encodes frame N+1 (overwriting the
    // buffer) while the GPU still reads it for frame N → torn lighting (the
    // blocky floor-reflection band on the eggs) and uneven cadence (POV
    // jitter, because the camera matrices in the frame uniforms get half-stomped
    // mid-read). Fix: cycle one slot per accepted frame via `frameRingIndex`,
    // the same scheme the instance buffer already uses (`useBufferA`) and the
    // LDR present pool uses (`acquireWriteTarget`). Each property below resolves
    // to the current ring slot so the bind sites are unchanged.
    var pointLightRing: [MTLBuffer]!

    var pointLightCapacity: Int!
    var spotLightRing: [MTLBuffer]!

    /// Daydream DH-0540 — the host's spot-profile table: `spotLightProfileRowCount` rows of
    /// `illuminatoramaSpotProfileSampleCount` floats each, a luminaire's measured distribution over 0..90° off
    /// axis, which a spot names with `profileIndex`. Allocated as a NEW buffer on every `setSpotLightProfiles`
    /// (never mutated in place — an in-flight frame may still read the old one); a 1-float placeholder when the
    /// host never calls it, so every kernel can bind it unconditionally.
    var spotProfileBuffer: MTLBuffer!
    /// Daydream DH-1625 — the tiled light masks, written on the GPU by `illumi_light_tiles`; kernel buffer(12).
    var lightBoundsBuffer: MTLBuffer?

    var spotLightCapacity: Int!

    /// Side length (px) of each directional (sun) cascade shadow map, set once at
    /// init (see `IlluminatoramaRenderer.init`). Default 2048 — a larger value
    /// halves the outer-cascade ground texel per doubling (finer, less-aliased sun
    /// shadow edges) at 4× shadow-map memory. The lighting shader derives its PCF
    /// texel size from `shadowMap.get_width()`, so this scales safely with no
    /// shader change.
    var shadowMapResolution: Int!
}

// MARK: - Code moved out of the main renderer file

extension IlluminatoramaRenderer {
    /// Who owns each shadow-atlas slice, in slice order (DH-0601 — the atlas is shared by
    /// spot cones AND window-portal area lights). Set by `updateSpotShadows`;
    /// `encodeSpotShadowPasses` renders through it. A slice is no longer a light's array
    /// index — see `IlluminatoramaSpotLight.castsShadow`.
    enum ShadowOwner { case spot(Int); case area(Int) }

    /// One caster per atlas slice, in slice order. `matrix` is the light-space VP the depth
    /// pass rasterises with; `reuseBit` = the DH-0631 "no GPU-fed geometry can enter this
    /// frustum" assertion; `owner` maps back to the light so a trimmed slice can be reset.
    struct ShadowCaster { var matrix: simd_float4x4; var reuseBit: Bool; var owner: ShadowOwner }

    func rebuildSwayingSpheres() {
        shd.swayingSpheres.removeAll(keepingCapacity: true)
        guard gbs.contentHasSway else { return }
        for ref in instances where ref.data.swayMode >= 2 {
            let m = ref.data.modelMatrix
            guard let mesh = meshes[ref.meshKind], let local = mesh.boundingSphere else {
                shd.swayingSpheres.append((SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z), .infinity))
                continue
            }
            let c4 = m * SIMD4<Float>(local.center, 1)
            let scale = max(simd_length(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z)),
                            simd_length(SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z)),
                            simd_length(SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)))
            let r = local.radius * scale
            // Mode 3's flap scales with the frame's wind, which has no upper clamp.
            let reach = ref.data.swayMode == 3 ? max(1, treeWindStrength) : 1
            let swing = abs(ref.data.swayLean) * reach * 2 * r + abs(ref.data.swayJostle)
            shd.swayingSpheres.append((SIMD3(c4.x, c4.y, c4.z), r + swing))
        }
    }

    /// Does any swaying instance's swing-sphere intersect this spot's shadow frustum (the cone
    /// `updateSpotShadows` fits the map to: outer half-angle × 1.1, out to `radius`)? A slice whose
    /// cone none of them can enter still holds a valid map while everything CPU-visible holds.
    func swayingGeometryCanEnter(_ spot: IlluminatoramaSpotLight) -> Bool {
        guard !shd.swayingSpheres.isEmpty else { return false }
        let apex = spot.position
        let axis = simd_normalize(spot.direction)
        let half = min(1.475, acos(min(0.9999, max(0.01, spot.outerCone))) * 1.1)
        let cosT = cos(half), sinT = sin(half)
        let range = max(0.5, spot.radius)
        for s in shd.swayingSpheres {
            if s.radius == .infinity { return true }
            let v = s.center - apex
            let along = simd_dot(v, axis)
            if along > range + s.radius || along < -s.radius { continue }
            let perp = simd_length(v - axis * along)
            // Signed distance from the cone's surface (negative inside the cone).
            if perp * cosT - along * sinT <= s.radius { return true }
        }
        return false
    }

    /// Cull mode for `mesh` in a shadow pass. `.front` (second-depth casting) is the
    /// renderer's primary acne defence and the default for everything; a mesh that is an
    /// OPEN shell has no second depth to store and opts into `.none` — see
    /// `IlluminatoramaMesh.shadowCastsBothFaces`.
    func shadowCullMode(_ mesh: IlluminatoramaMesh) -> MTLCullMode {
        let bothFaces = shadowCullFollowsDoubleSidedForTest ? mesh.doubleSided
                                                            : mesh.shadowCastsBothFaces
        if bothFaces { return .none }
        return shadowStoresFrontFaces ? .back : .front
    }

    /// **Raster-time depth bias for the shadow passes — the acne defence that PAIRS with
    /// front-face storage.**
    ///
    /// Second-depth needs none: the stored depth is a whole solid behind any lit surface, so
    /// `shadowBias` is a hair of float slop and `shadowSlopeBias` is 0. Storing FRONT faces
    /// removes that margin, and a flat surface then self-shadows wherever the depth ramp ACROSS
    /// one shadow texel exceeds the bias — the ripple that reads as sand-bar banding on a plain
    /// wall (Danny, 2026-08-19: "banding all over … looks like a beach-ocean floor").
    ///
    /// This is *not* the receiver-side `shadowSlopeBias` that was tried and reverted. That one
    /// scales with `(1 - NdotL)`, so it dumps its full value onto grazing WALLS and detaches
    /// their shadows from the contact line. This scales with the occluder primitive's own depth
    /// gradient in the shadow map — dz/dtexel, exactly the quantity that produces acne — and is
    /// applied while the caster is rasterised, so a receiver's own orientation never enters into
    /// it. `clamp` caps the push so a face seen edge-on by the light (infinite slope) cannot
    /// bias itself out of shadowing altogether, which is what would re-open the wall-foot leak.
    public struct ShadowRasterBias: Equatable, Sendable {
        /// Constant offset in depth-buffer units (see `MTLRenderCommandEncoder.setDepthBias`).
        public var constant: Float
        /// Multiplier on the primitive's maximum depth slope.
        public var slopeScale: Float
        /// Upper bound on the total bias. 0 = unbounded.
        public var clamp: Float
        public init(constant: Float, slopeScale: Float, clamp: Float) {
            self.constant = constant; self.slopeScale = slopeScale; self.clamp = clamp
        }
        /// What second-depth needs: nothing. Named `off` rather than `none` on purpose — this
        /// type is nearly always handled as `ShadowRasterBias?`, where `.none` is Optional's own
        /// case and silently means "derive from the convention", i.e. the exact opposite of
        /// switching the bias off.
        public static let off = ShadowRasterBias(constant: 0, slopeScale: 0, clamp: 0)
        /// **The front-face profile, and the window it sits in the middle of.** Swept on
        /// Daydream's `4000 Sunset` (2026-08-19) against two measurements at once — wall ripple
        /// on a patch of plain wall, and sunlit pixels on a ceilinged pantry floor, the leak
        /// that front-face storage exists to close:
        ///
        /// | slopeScale | wall ripple | wall-foot leak |
        /// |---|---|---|
        /// | second-depth (reference) | 1.53 | 2 565 px |
        /// | 0 | **3.52** | 0 px |
        /// | 1 | 1.57 | — |
        /// | **2** | **1.51** | **0 px** |
        /// | 4 | 1.53 | 528 px |
        /// | 8 | 1.51 | 2 675 px |
        ///
        /// The two failure modes bound it from both sides: under ~1 the ripple survives, at 4
        /// and up the bias lifts the wall's stored depth clear of the floor and the leak comes
        /// back. 2 is the middle of that window, and it lands the wall at the second-depth
        /// reference — flat, with the contact still sealed.
        ///
        /// `constant` is 0 because it bought nothing (100 depth units read 1.50, inside the
        /// run-to-run spread), and `clamp` is 0 because 0.02 was measured NON-binding: the
        /// slopeScale-4 arm is identical to three decimal places with and without it. A guard
        /// that never fires would only suggest a safety this profile does not have — the guard
        /// here is slopeScale itself, and the gate that pins it.
        public static let frontFace = ShadowRasterBias(constant: 0, slopeScale: 2, clamp: 0)
    }

    /// Apply `effectiveShadowRasterBias` to a shadow-pass encoder.
    func applyShadowRasterBias(_ enc: MTLRenderCommandEncoder) {
        let b = effectiveShadowRasterBias
        enc.setDepthBias(b.constant, slopeScale: b.slopeScale, clamp: b.clamp)
    }

    /// The live-lane allocation every host gets without asking. Mirrored by hosts that ration
    /// slices on the CPU (Daydream Home's `ShadowSlotBudget.engineSpotShadowCapacity`).
    public static let spotShadowCapacityDefault = 8

    /// The most slices the atlas will ever hold. Metal allows 2048 array slices, but each one
    /// is a full-scene depth pass per frame (~0.5 ms) plus 1 MiB, so "no limit" still needs an
    /// implementation cap; 64 cones is far past any house's fixture count.
    public static let spotShadowCapacityHardMax = 64

    // ── Phase 2.5 cascade constants ───────────────────────────────────────────
    // Three cascades is the sweet spot — four is more "correct" but the extra
    // pass cost (one render pass per cascade) isn't visible at typical scene
    // scale. 2048² per cascade matches what UE / Frostbite use for their inner
    // cascade and gives clean PCF at 3×3.
    static let cascadeCount: Int = 3

    /// Allocate the cascaded shadow depth array. depth32Float gives us plenty
    /// of precision for the comparison test; `.shaderRead` is required so the
    /// lighting kernel can sample it, and `.renderTarget` lets us write into
    /// each slice via a render pass.
    static func makeShadowMap(device: MTLDevice, resolution: Int, slices: Int = cascadeCount) throws -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.textureType = .type2DArray
        d.pixelFormat = .depth32Float
        d.width = resolution
        d.height = resolution
        d.arrayLength = slices
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        guard let t = device.makeTexture(descriptor: d) else {
            throw IlluminatoramaError.bufferAllocationFailed("Illuminatorama.shadowMap")
        }
        t.label = "Illuminatorama.shadowMap"
        return t
    }

    /// Phase 4.10 — depth atlas for spot light shadows. Same format /
    /// usage as the cascaded shadow map; smaller per-slice resolution
    /// and N slices (one per shadowed spot).
    static func makeSpotShadowAtlas(device: MTLDevice,
                                             resolution: Int,
                                             capacity: Int) throws -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.textureType = .type2DArray
        d.pixelFormat = .depth32Float
        d.width = resolution
        d.height = resolution
        d.arrayLength = capacity
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        guard let t = device.makeTexture(descriptor: d) else {
            throw IlluminatoramaError.bufferAllocationFailed("Illuminatorama.spotShadowAtlas")
        }
        t.label = "Illuminatorama.spotShadowAtlas"
        return t
    }

    // ── Cascade math helpers ──────────────────────────────────────────────────

    /// Right-handed look-at, depth conventions matching the rest of
    /// IlluminatoramaCamera's matrices.
    static func lookAtRH(eye: SIMD3<Float>,
                                 target: SIMD3<Float>,
                                 up: SIMD3<Float>) -> simd_float4x4 {
        let f = simd_normalize(target - eye)
        let s = simd_normalize(simd_cross(f, up))
        let u = simd_cross(s, f)
        return simd_float4x4(
            SIMD4( s.x,  u.x, -f.x, 0),
            SIMD4( s.y,  u.y, -f.y, 0),
            SIMD4( s.z,  u.z, -f.z, 0),
            SIMD4(-simd_dot(s, eye),
                  -simd_dot(u, eye),
                   simd_dot(f, eye), 1)
        )
    }

    /// Right-handed orthographic projection with depth range [0, 1] —
    /// matches `IlluminatoramaCamera.projectionMatrix`'s convention.
    static func orthoRH(left l: Float, right r: Float,
                                bottom b: Float, top t: Float,
                                near n: Float, far f: Float) -> simd_float4x4 {
        let zRange = f - n
        return simd_float4x4(
            SIMD4(2 / (r - l), 0, 0, 0),
            SIMD4(0, 2 / (t - b), 0, 0),
            SIMD4(0, 0, -1 / zRange, 0),
            SIMD4(-(r + l) / (r - l),
                  -(t + b) / (t - b),
                  -n / zRange, 1)
        )
    }

    /// Right-handed perspective projection with depth range [0, 1] —
    /// matches `IlluminatoramaCamera.projectionMatrix`'s convention. Used
    /// by `updateSpotShadows` to build per-spot light-space VPs.
    static func perspectiveRH(fovY: Float, aspect: Float,
                                       near: Float, far: Float) -> simd_float4x4 {
        let yScale = 1 / tan(fovY * 0.5)
        let xScale = yScale / aspect
        let zRange = far - near
        return simd_float4x4(
            SIMD4(xScale, 0, 0, 0),
            SIMD4(0, yScale, 0, 0),
            SIMD4(0, 0, -far / zRange, -1),
            SIMD4(0, 0, -(far * near) / zRange, 0)
        )
    }
}

// MARK: - Pipeline / resource construction (called from `init`, in the order it lists)

extension IlluminatoramaRenderer {
    /// Depth-only sun/spot shadow pipeline (init order step 1).
    @MainActor static func buildShadowPipeline(into s: ShadowState, device: MTLDevice, library: MTLLibrary) throws {
        // Phase 2.5 — depth-only shadow pipeline. Same vertex layout as the
        // G-buffer pass but no fragment shader and no colour attachments;
        // depth is written into one slice of the cascade array per pass.
        let sdesc = MTLRenderPipelineDescriptor()
        sdesc.label = "Illuminatorama.shadow"
        sdesc.vertexFunction = library.makeFunction(name: "illumi_shadow_vs")
        sdesc.fragmentFunction = nil
        sdesc.depthAttachmentPixelFormat = .depth32Float
        // DH-1684 — the SAME pipeline object draws the CPU loop's casters and the GPU-written indirect
        // commands (+GPUShadowDraws.swift), so the two paths cannot differ by a compile.
        sdesc.supportIndirectCommandBuffers = true
        s.shadowPipeline = try device.makeRenderPipelineState(descriptor: sdesc)
        // DH-1625 — the same stage fed a mesh's packed positions. Optional: without it every caster
        // reads the full vertex.
        if let pvs = library.makeFunction(name: "illumi_shadow_pos_vs") {
            sdesc.label = "Illuminatorama.shadow.positions"
            sdesc.vertexFunction = pvs
            s.shadowPipelinePositions = try? device.makeRenderPipelineState(descriptor: sdesc)
        }
        // DH-1487 — the same depth for leaf-cutout meshes, with the discarding fragment. Optional: a
        // failed compile leaves those meshes casting whole cards.
        let cdesc = MTLRenderPipelineDescriptor()
        cdesc.label = "Illuminatorama.shadow.leafCutout"
        cdesc.vertexFunction = library.makeFunction(name: "illumi_shadow_cutout_vs")
        cdesc.fragmentFunction = library.makeFunction(name: "illumi_shadow_cutout_fs")
        cdesc.depthAttachmentPixelFormat = .depth32Float
        if cdesc.vertexFunction != nil, cdesc.fragmentFunction != nil {
            s.shadowPipelineCutout = try? device.makeRenderPipelineState(descriptor: cdesc)
        }
        // DH-1973 — the octahedral impostor's shadow stage. Optional: without it an impostor casts nothing.
        let odesc = MTLRenderPipelineDescriptor()
        odesc.label = "Illuminatorama.shadow.octaImpostor"
        odesc.vertexFunction = library.makeFunction(name: "illumi_octa_shadow_vs")
        odesc.fragmentFunction = library.makeFunction(name: "illumi_octa_shadow_fs")
        odesc.depthAttachmentPixelFormat = .depth32Float
        if odesc.vertexFunction != nil, odesc.fragmentFunction != nil {
            s.shadowPipelineOcta = try? device.makeRenderPipelineState(descriptor: odesc)
        }
        // DH-1668 — the scissored far-plane clear a PARTIAL cascade re-render starts with. Optional:
        // without it every touched cascade re-renders whole, the pre-DH-1668 behaviour.
        let kdesc = MTLRenderPipelineDescriptor()
        kdesc.label = "Illuminatorama.shadow.regionClear"
        kdesc.vertexFunction = library.makeFunction(name: "illumi_shadow_clear_vs")
        kdesc.depthAttachmentPixelFormat = .depth32Float
        let kds = MTLDepthStencilDescriptor()
        kds.depthCompareFunction = .always
        kds.isDepthWriteEnabled = true
        if kdesc.vertexFunction != nil, let clearDS = device.makeDepthStencilState(descriptor: kds) {
            s.shadowRegionClearPipeline = try? device.makeRenderPipelineState(descriptor: kdesc)
            s.shadowRegionClearDepth = clearDS
        }
    }

    /// DH-1487 — bind the shadow pipeline `mesh` needs (the cutout stage for a leaf-cutout mesh, where
    /// the pass is `allowed` one), switching only when it changes; `cutout` tracks what is bound.
    ///
    /// The cutout stage has a fragment, so a depth-only pass loses its fast path for every leaf draw —
    /// measured +1.3 ms of sun cascades on a close five-tree shot with all three cascades cut. Only the
    /// passes where a leaf's outline can resolve pay it: the near sun cascades
    /// (`leafCutoutShadowCascades`) and spot slices. The far cascades and point-light faces draw the
    /// cards uncut — there a leaf is a texel or two, its outline invisible, but not its AREA: a mesh with
    /// cutout cards should hand in ones shrunk to it (`setShadowPositions`, DH-2011).
    ///
    /// DH-1625 — it binds the vertices too: every other caster that keeps a packed copy of its
    /// positions draws from that with the positions stage (the cutout stage needs `cardUV`).
    func bindShadowCaster(_ mesh: IlluminatoramaMesh, _ enc: MTLRenderCommandEncoder, stage: inout ShadowStage,
                          cutoutAllowed: Bool) {
        if let oi = mesh.octahedralImpostor, let op = shd.shadowPipelineOcta {   // DH-1973
            enc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            if stage != .octa { stage = .octa; enc.setRenderPipelineState(op) }
            Self.bindOctaImpostor(oi, enc)
            var nearest: UInt32 = Self.octaSunShadowNearestFrame ? 1 : 0   // DH-1989
            enc.setVertexBytes(&nearest, length: 4, index: 13)
            return
        }
        var want = ShadowStage.full
        var verts = mesh.vertexBuffer
        if cutoutAllowed && mesh.leafCutout && leafCutoutEnabled && shd.shadowPipelineCutout != nil {
            want = .cutout
        } else if let p = shadowPositions(of: mesh) {
            want = .positions; verts = p
        }
        enc.setVertexBuffer(verts, offset: 0, index: 0)
        if want == .positions { shd.positionStreamDraws += 1 }
        guard want != stage else { return }
        stage = want
        switch want {
        case .full: enc.setRenderPipelineState(shd.shadowPipeline)
        case .cutout: enc.setRenderPipelineState(shd.shadowPipelineCutout!)
        case .positions: enc.setRenderPipelineState(shd.shadowPipelinePositions!)
        case .octa: break   // bound above
        }
    }

    /// Caster groups the shadow passes have drawn from packed positions since launch (a test's proof
    /// the stream is really in use).
    public var shadowPositionStreamDraws: Int { shd.positionStreamDraws }

    /// Which shadow vertex stage an encoder has bound.
    enum ShadowStage { case full, cutout, positions, octa }

    /// `mesh`'s packed positions when the shadow passes may draw from them (DH-1625).
    func shadowPositions(of mesh: IlluminatoramaMesh) -> MTLBuffer? {
        guard shadowPositionStreamEnabled, shd.shadowPipelinePositions != nil else { return nil }
        return mesh.shadowPositionBuffer()
    }

    /// Sun cascade shadow map array + spot shadow atlas.
    @MainActor static func buildShadowMaps(into s: ShadowState, device: MTLDevice, sunResolution: Int, spotResolution: Int) throws {
        s.shadowMap = try Self.makeShadowMap(device: device, resolution: sunResolution)
        s.spotShadowAtlas = try Self.makeSpotShadowAtlas(
            device: device,
            resolution: spotResolution,
            capacity: s.spotShadowAtlasCapacity
        )
    }
}

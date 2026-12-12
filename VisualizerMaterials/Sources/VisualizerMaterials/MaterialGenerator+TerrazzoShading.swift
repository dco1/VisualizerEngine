import Foundation

/// **Painting the ground surface of a packed terrazzo field.**
///
/// What a polished terrazzo floor shows, and what each part is here:
///
///  * **The chips are slices of stone, not flat paint.** Each chip is a piece of a marble or
///    granite, cut through by the grind, so it carries its own stone: a soft internal mottle at the
///    chip's own scale and, in many marble chips, a vein running across it. A flat colour per chip
///    is what makes procedural terrazzo read as confetti.
///  * **The matrix is not a flat colour either** — white cement with marble dust and sand in it,
///    which reads as a fine grain at the texel.
///  * **Pinholes.** Grinding opens tiny voids in the matrix; the grout pass fills them with a
///    slurry that never matches the matrix exactly, leaving sparse, slightly-off flecks.
///  * **Glass and shell.** An epoxy floor may carry recycled glass (clear, saturated colour with
///    depth, no grain, a far higher gloss, a frosted rim where the grind cut it, the odd bubble)
///    and mother-of-pearl flakes (pale, with iridescent growth bands). Which chips they are is
///    drawn from its own hash, so a marble chip is painted exactly as before whatever the shares.
///  * **The polish.** Ground flat, the chips are flush with the matrix; marble takes a higher polish
///    than cement, so the chips are the glossier part. A honed (low-polish) floor leaves the softer
///    matrix a hair lower than the chips.
extension MaterialGenerator {

    public static func terrazzoShade(_ layout: TerrazzoLayout, params: TerrazzoParams, size: Int) -> MaterialChannels {
        var ch = MaterialChannels(size: size, category: .terrazzo)
        let n = size
        let palette = params.chipColors
        let darkest = palette.min { TextureAudit.luma($0) < TextureAudit.luma($1) } ?? palette[0]
        let chipRough = mix(0.30, 0.06, params.polish)               // polished stone
        let binderRough = mix(0.42, 0.16, params.polish)             // polished cement
        let honed = 1 - params.polish

        // ── The matrix: cement + marble dust, with grouted pinholes ──────────────────────────
        let grainSeed = params.seed ^ 0x51A7_D057
        let pinSeed = params.seed ^ 0x9F1E_0C42
        for y in 0..<n {
            for x in 0..<n {
                let i = ch.idx(x, y)
                // Marble dust and sand: per-texel, so it is seamless by construction and sits at
                // the finest scale the bake has (it is far finer than a texel in reality).
                let grain = (Noise.unit(Noise.hash2(x, y, grainSeed)) - 0.5) * 0.07
                var albedo = params.matrixColor * (1 + grain)
                var rough = binderRough
                var height = 0.5 - 0.02 * honed
                if Noise.unit(Noise.hash2(x, y, pinSeed)) < 0.004 {
                    // A grouted pinhole: the grout is the matrix's colour mixed again, so it is
                    // close but never exact, and it is a slightly softer, rougher spot.
                    albedo = albedo * 0.92
                    rough += 0.05
                    height -= 0.03
                }
                ch.albedo[i] = albedo
                ch.roughness[i] = rough
                ch.height[i] = height
            }
        }

        // ── The chips: each a slice of stone ────────────────────────────────────────────────
        let cornerRound = Swift.max(params.chipRounding, 1e-4)
        for chip in layout.chips {
            var cs = chip.seed
            func r() -> Double { cs = Noise.mix(cs); return Noise.unit(cs) }
            let stone = chip.colorIndex < 0 ? darkest : palette[chip.colorIndex % palette.count]
            let base = stone * (0.94 + 0.12 * r())                    // ±6 % per chip
            let roughOffset = (r() - 0.5) * 0.05                      // stones polish differently
            // Veins: in marble, a chip big enough to show one often does. A vein is darker on a
            // pale stone (a grey seam) and lighter on a dark one (white calcite).
            let veined = chip.widthMM > 5 && r() < 0.6
            let veinAngle = r() * .pi
            let veinCos = cos(veinAngle), veinSin = sin(veinAngle)
            let veinOffset = (r() - 0.5) * 1.0
            let veinHalf = 0.04 + 0.08 * r()                           // unit-circumradius
            let veinStrength = 0.35 + 0.3 * r()
            let veinTone = TextureAudit.luma(stone) > 0.25 ? base * 0.66 : clampBand(base * 1.9 + Vec3(0.08, 0.08, 0.08))
            let mottleAmp = 0.13 + 0.10 * r()
            // Marble is crystalline: a sugary per-texel sparkle of grain sizes, strongest in the
            // coarse white marbles. Seeded per chip so neighbouring chips do not share it.
            let crystal = 0.04 + 0.05 * r()

            // What this chip is. Its own hash, after the marble draws above, so turning glass or
            // shell on never changes a stone chip.
            let kindRoll = Noise.unit(Noise.mix(chip.seed ^ 0x6A55_9E11))
            // [0, shell) is shell (a chip too big for a flake stays stone); [shell, shell+glass) glass.
            let kind: ChipKind = kindRoll < params.shellShare ? (chip.widthMM < 12 ? .shell : .stone)
                : kindRoll < params.shellShare + params.glassShare ? .glass : .stone
            var ks = chip.seed ^ 0x2F0D_44A1
            func kr() -> Double { ks = Noise.mix(ks); return Noise.unit(ks) }
            // Glass: the chip's colour, more saturated and deeper (light goes INTO it), lit a
            // little more on one side than the other as the light through it refracts.
            let gl = TextureAudit.luma(stone)
            let glassCol = clampBand((Vec3(gl, gl, gl) + (stone - Vec3(gl, gl, gl)) * 1.35) * 0.86)
            let glassFrost = clampBand(glassCol * 1.3 + Vec3(0.06, 0.06, 0.06))
            let lightAngle = kr() * 2 * .pi
            let lightCos = cos(lightAngle), lightSin = sin(lightAngle)
            // Shell: nacre, pale with iridescent growth bands across the flake.
            let bandAngle = kr() * .pi
            let bandCos = cos(bandAngle), bandSin = sin(bandAngle)
            let bandFreq = 9 + 8 * kr()
            let nacre = Vec3(0.78, 0.76, 0.74) * (0.95 + 0.08 * kr())
            let glassRough = 0.015 + 0.12 * honed
            let shellRough = 0.025 + 0.12 * honed

            let rT = chip.r * Double(n)                               // circumradius, texels
            let cx = chip.x * Double(n), cy = chip.y * Double(n)
            let reach = Int(rT.rounded(.up)) + 2
            let x0 = Int(cx.rounded(.down)) - reach, y0 = Int(cy.rounded(.down)) - reach
            let edgeScale = rT * chip.aspect.squareRoot()             // unit distance → texels
            for ty in y0...(y0 + 2 * reach) {
                for tx in x0...(x0 + 2 * reach) {
                    let dx = Double(tx) + 0.5 - cx, dy = Double(ty) + 0.5 - cy
                    let lx = (dx * chip.cosA + dy * chip.sinA) / rT
                    let ly = (-dx * chip.sinA + dy * chip.cosA) / (chip.aspect * rT)
                    guard lx * lx + ly * ly <= 1.4 else { continue }
                    var sd = Double.greatestFiniteMagnitude
                    for e in chip.edges {
                        let di = e.d - (e.nx * lx + e.ny * ly)
                        let k = Swift.max(cornerRound - abs(sd - di), 0) / cornerRound
                        sd = Swift.min(sd, di) - k * k * cornerRound * 0.25
                    }
                    let m = clamp01(sd * edgeScale + 0.5)
                    guard m > 0 else { continue }

                    let i = ch.idx(Noise.wrap(tx, n), Noise.wrap(ty, n))
                    let mu = lx * 0.3 + 0.5, mv = ly * 0.3 + 0.5
                    if kind == .glass {
                        // Depth: brighter toward the lit side; a frosted rim a texel or two wide
                        // where the grind cut the glass; the odd bubble.
                        var col = glassCol * (1 + 0.14 * (lx * lightCos + ly * lightSin))
                        let frost = 1 - smoothstep(0, 1.2, sd * edgeScale)
                        col = mix(col, glassFrost, frost * 0.55)
                        if Noise.unit(Noise.hash2(tx, ty, chip.seed ^ 0xB0B)) < 0.004 { col = clampBand(col * 1.35) }
                        ch.albedo[i] = mix(ch.albedo[i], clampBand(col), m)
                        ch.roughness[i] = mix(ch.roughness[i], glassRough + 0.12 * frost, m)
                        ch.height[i] = mix(ch.height[i], 0.5 + 0.06 * honed, m)
                        continue
                    }
                    if kind == .shell {
                        let wob = (Noise.valueTiled(mu, mv, cells: 4, seed: chip.seed ^ 0x5E11) - 0.5) * 0.8
                        let h = (lx * bandCos + ly * bandSin + wob) * bandFreq
                        let tint = Vec3(1 + 0.07 * sin(h), 1 + 0.07 * sin(h + 2.1), 1 + 0.07 * sin(h + 4.2))
                        let grain = (Noise.unit(Noise.hash2(tx, ty, chip.seed)) - 0.5) * 0.04
                        let col = clampBand(nacre * tint * (1 + grain))
                        ch.albedo[i] = mix(ch.albedo[i], col, m)
                        ch.roughness[i] = mix(ch.roughness[i], shellRough, m)
                        ch.height[i] = mix(ch.height[i], 0.5 + 0.06 * honed, m)
                        continue
                    }

                    // The stone inside the chip, in the chip's own frame (so it turns with it).
                    let mottle = (Noise.valueTiled(mu, mv, cells: 3, seed: chip.seed) - 0.5) * 2 * mottleAmp
                        + (Noise.valueTiled(mu, mv, cells: 8, seed: chip.seed ^ 0x77) - 0.5) * mottleAmp * 0.6
                    let sugar = (Noise.unit(Noise.hash2(tx, ty, chip.seed)) - 0.5) * 2 * crystal
                    var col = base * (1 + mottle + sugar)
                    if veined {
                        let wobble = (Noise.valueTiled(mu, mv, cells: 4, seed: chip.seed ^ 0x3C) - 0.5) * 0.6
                        let t = abs(lx * veinCos + ly * veinSin - veinOffset + wobble)
                        // A vein thinner than a texel still darkens its texel by its share of it,
                        // so the stroke is drawn a texel wide at proportionally lower contrast.
                        let texel = 1 / rT
                        let half = Swift.max(veinHalf, texel * 0.5)
                        let amp = Swift.min(1, veinHalf / half)
                        // Feathered, not a hard line: a marble vein is a cloud of mineral
                        // that thins out at its edges, and a crisp stroke reads as a crack.
                        let vm = amp * (1 - smoothstep(0, half, t))
                        col = mix(col, veinTone, vm * veinStrength)
                    }

                    ch.albedo[i] = mix(ch.albedo[i], col, m)
                    ch.roughness[i] = mix(ch.roughness[i], chipRough + roughOffset, m)
                    // Ground flush when polished; a honed floor leaves the harder stone proud.
                    ch.height[i] = mix(ch.height[i], 0.5 + 0.06 * honed, m)
                }
            }
        }

        // ── Whole-floor drift, pores, relief ────────────────────────────────────────────────
        for y in 0..<n {
            for x in 0..<n {
                let u = (Double(x) + 0.5) / Double(n), v = (Double(y) + 0.5) / Double(n)
                let i = ch.idx(x, y)
                // A pour is never perfectly even: a slow tonal drift across the floor (§4/§5).
                let macro = 0.95 + 0.10 * Noise.fbmTiled(u, v, baseCells: 3, octaves: 4, seed: params.seed ^ 0xA5)
                ch.albedo[i] = clampBand(ch.albedo[i] * macro)
                let pore = (Noise.fbmTiled(u, v, baseCells: 24, octaves: 3, seed: params.seed ^ 0x5C) - 0.5) * 0.03
                ch.roughness[i] = clamp01(ch.roughness[i] + pore)
                let relief = Noise.fbmTiled(u, v, baseCells: 32, octaves: 3, seed: params.seed ^ 0x3F) * 0.03
                ch.height[i] = clamp01(ch.height[i] + relief)
            }
        }
        ch.clearcoat = 0.15 + 0.35 * params.polish                   // the sealer's wet sheen
        ch.deriveNormals(strength: 6)
        // Faint sub-chip micro-relief so the polished surface isn't a dead-flat plastic sheet at
        // grazing range. Kept subtle — terrazzo IS polished.
        addMicroDetail(&ch, seed: params.seed ^ 0xB1, baseCells: 130, strength: 0.30,
                       occlusionStrength: 0.30 * glazeDetailOcclusionShare)
        return ch
    }
}

private enum ChipKind { case stone, glass, shell }

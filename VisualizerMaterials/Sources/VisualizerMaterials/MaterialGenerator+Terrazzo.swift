import simd
import Foundation

/// **Terrazzo — made the way poured terrazzo is made.**
///
/// A real floor is crushed stone chips (marble, granite, glass…) in a cement or epoxy matrix,
/// poured, seeded with extra chips and rolled dense, cured, then GROUND flat and polished. So the
/// surface is a cross-section through a packed, size-graded aggregate: mostly stone (~70 % is the
/// usual target), chips almost touching with a thin cement film between, fines filling the gaps
/// between coarse chips. Chips are sold by sieve number (NTMA #0–#8, 1.6–29 mm), and the SYSTEM
/// fixes the grading: Standard is #1–#2, Venetian is #3–#8 with smaller chips mixed in.
///
/// The pipeline is the process: `terrazzoLayout` packs the graded aggregate (the pour + roll +
/// grind) and `terrazzoShade` paints it (the stone in each chip, the matrix, grouted pinholes,
/// the polish). See `docs/MATERIALS_AND_TEXTURES.md` and DH-1878.
extension MaterialGenerator {

    /// **The aggregate grading — which sieve sizes, in what proportion.** This is how terrazzo is
    /// specified, and it is the biggest single thing that makes one floor look unlike another.
    public enum TerrazzoGrading: String, Codable, CaseIterable, Hashable, Sendable {
        /// NTMA standard: equal parts #1 and #2 (3–10 mm) with #0 fines — the fine, even
        /// "salt and pepper" of airports, schools and most mid-century floors.
        case standard
        /// Venetian: #3–#8 statement chips (10–29 mm) with smaller grades mixed in to fill.
        case venetian
        /// A sparse modern look — large chips floating in a lot of plain matrix. Not a poured
        /// system (real pours are dense); it is the look of many precast "designer" tiles.
        case modern

        public var displayName: String {
            switch self {
            case .standard: return "Standard"
            case .venetian: return "Venetian"
            case .modern:   return "Modern"
            }
        }

        /// The share of the surface this grading packs to by default.
        public var defaultCoverage: Double {
            switch self {
            case .standard: return 0.70
            case .venetian: return 0.72
            case .modern:   return 0.36
            }
        }

        /// The grades, coarsest first. Sizes are SIEVE sizes (the chip's size across before the
        /// grind cuts it), millimetres; `share` is the fraction of the aggregate area.
        public var grades: [AggregateGrade] {
            switch self {
            case .standard:
                return [.init(6.4, 9.5, share: 0.44),                  // #2
                        .init(3.2, 6.4, share: 0.40),                  // #1
                        .init(1.6, 3.2, share: 0.16, darkBias: 0.30)]  // #0 fines
            case .venetian:
                return [.init(19.1, 28.6, share: 0.38),                // #6–#8
                        .init(9.5, 19.1, share: 0.30),                 // #3–#5
                        .init(3.2, 9.5, share: 0.20),                  // #1–#2
                        .init(1.6, 3.2, share: 0.12, darkBias: 0.30)]  // #0
            case .modern:
                return [.init(24, 44, share: 0.40),
                        .init(12, 24, share: 0.36),
                        .init(6, 12, share: 0.19, darkBias: 0.25),
                        .init(2, 6, share: 0.05, darkBias: 0.55)]
            }
        }
    }

    /// One aggregate grade: a sieve-size band (mm across) and its share of the aggregate.
    public struct AggregateGrade: Equatable, Hashable, Sendable {
        public var minMM: Double
        public var maxMM: Double
        public var share: Double
        /// How strongly this grade skews to the palette's darkest colour (0 = palette weighting).
        /// Mixes routinely add a dark #0 — the "pepper" that makes a field read as stone.
        public var darkBias: Double

        public init(_ minMM: Double, _ maxMM: Double, share: Double, darkBias: Double = 0) {
            self.minMM = minMM; self.maxMM = maxMM; self.share = share; self.darkBias = darkBias
        }
    }

    /// Customizable terrazzo parameters — the MATERIALS_AND_TEXTURES §7 "customization spine"
    /// (seed + colours + grading + finish).
    public struct TerrazzoParams: Equatable, Hashable, Sendable, Codable {
        /// The aggregate palette, **ordered by prominence**: a chip picks its colour with a
        /// steeply decreasing weight over this array (`u^2.5`), so entry 0 dominates. Real mixes are a
        /// main stone with accents, and a uniform pick makes confetti instead. The customizer
        /// exposes the first three as "Chip 1…3" because they are the dominant ones.
        public var chipColors: [Vec3]
        /// The matrix (cement or epoxy) between the chips.
        public var matrixColor: Vec3
        /// Which sieve sizes, in what proportion (see `TerrazzoGrading`).
        public var grading: TerrazzoGrading
        /// Share of the surface that is aggregate. A rolled pour is ~0.7.
        public var coverage: Double
        /// Overall chip-size multiplier on the grading (0.5 = finer, 2 = coarser).
        public var chipScale: Double
        /// How blunt a chip's corners are — fillet radius as a fraction of its circumradius.
        /// 0 = fresh-crushed (sharp), 0.07 = crushed-and-ground marble (default), 0.5 = river
        /// pebble. A ground section through crushed stone keeps its corners; only tumbled
        /// aggregate is rounded, and a high default made the field read as pebbles.
        public var chipRounding: Double
        /// 0 = honed/matte … 1 = high polish (roughness, chip relief and the sealer's clearcoat).
        public var polish: Double
        /// Redraws the whole pour.
        public var seed: UInt64
        /// Share of the chips that are GLASS rather than stone (0…1). Recycled-glass terrazzo is
        /// an epoxy system: polished glass reads as a clear, saturated colour with depth — no
        /// grain, no veins, a far higher gloss — and a frosted rim where the grind cut it.
        public var glassShare: Double
        /// Share of the chips that are mother-of-pearl shell (0…0.3) — the small iridescent
        /// accent flakes of an epoxy floor. Only the smaller chips take it; shell is thin.
        public var shellShare: Double
        /// The divider strips set into the floor. Not part of the bake (`bakeParams`): they are
        /// laid out on the room, so a renderer builds them as geometry
        /// (`MaterialGenerator+TerrazzoDividers.swift`).
        public var dividers: TerrazzoDividers

        public init(chipColors: [Vec3] = TerrazzoParams.classicPalette,
                    matrixColor: Vec3 = TerrazzoParams.classicMatrix,
                    grading: TerrazzoGrading = .venetian, coverage: Double? = nil,
                    chipScale: Double = 1, chipRounding: Double = 0.07,
                    polish: Double = 0.7, seed: UInt64 = 1,
                    glassShare: Double = 0, shellShare: Double = 0,
                    dividers: TerrazzoDividers = .init()) {
            self.chipColors = chipColors.isEmpty ? TerrazzoParams.classicPalette : chipColors
            self.matrixColor = matrixColor
            self.grading = grading
            self.coverage = coverage ?? grading.defaultCoverage
            self.chipScale = chipScale
            self.chipRounding = chipRounding
            self.polish = polish; self.seed = seed
            self.glassShare = glassShare; self.shellShare = shellShare
            self.dividers = dividers
        }

        /// Tolerant decode — a document saved before a knob existed still opens, wearing that
        /// knob's default rather than failing the whole load (same contract as `DocumentMaterial`).
        public init(from decoder: Decoder) throws {
            let d = try decoder.container(keyedBy: CodingKeys.self)
            let def = TerrazzoParams()
            let grading = try d.decodeIfPresent(TerrazzoGrading.self, forKey: .grading) ?? def.grading
            self.init(chipColors: try d.decodeIfPresent([Vec3].self, forKey: .chipColors) ?? def.chipColors,
                      matrixColor: try d.decodeIfPresent(Vec3.self, forKey: .matrixColor) ?? def.matrixColor,
                      grading: grading,
                      coverage: try d.decodeIfPresent(Double.self, forKey: .coverage),
                      chipScale: try d.decodeIfPresent(Double.self, forKey: .chipScale) ?? def.chipScale,
                      chipRounding: try d.decodeIfPresent(Double.self, forKey: .chipRounding) ?? def.chipRounding,
                      polish: try d.decodeIfPresent(Double.self, forKey: .polish) ?? def.polish,
                      seed: try d.decodeIfPresent(UInt64.self, forKey: .seed) ?? def.seed,
                      glassShare: try d.decodeIfPresent(Double.self, forKey: .glassShare) ?? def.glassShare,
                      shellShare: try d.decodeIfPresent(Double.self, forKey: .shellShare) ?? def.shellShare,
                      dividers: try d.decodeIfPresent(TerrazzoDividers.self, forKey: .dividers) ?? def.dividers)
        }

        /// The default palette, prominence-ordered — a white-marble mix with grey, warm and dark
        /// accents. LINEAR albedo, all inside the dielectric band (`clampBand`); the "black" is a
        /// very dark charcoal because a true black is not a plausible stone albedo.
        public static let classicPalette: [Vec3] = [
            Vec3(0.75, 0.73, 0.68),   // warm off-white marble   #ddd9d3
            Vec3(0.49, 0.58, 0.71),   // pale slate blue         #b8c6d8
            Vec3(0.69, 0.48, 0.26),   // warm sand               #d8b78c
            Vec3(0.05, 0.05, 0.06),   // charcoal (the pepper)   #292a2c
            Vec3(0.41, 0.37, 0.24),   // olive khaki             #aaa286
            Vec3(0.81, 0.55, 0.48),   // dusty pink              #e8c2b8
            Vec3(0.34, 0.05, 0.05),   // brick red               #9c2a2a
            Vec3(0.85, 0.48, 0.06),   // amber                   #edb642
        ]

        /// A white-cement matrix, warm (sRGB ≈ #f2efe9).
        public static let classicMatrix = Vec3(0.76, 0.74, 0.70)

        /// Curated starting points — pick one, then tweak.
        public static let presets: [(name: String, params: TerrazzoParams)] = [
            ("Classic", .init()),
            ("Standard", .init(chipColors: [Vec3(0.80, 0.79, 0.76), Vec3(0.30, 0.30, 0.31),
                                            Vec3(0.58, 0.56, 0.52), Vec3(0.66, 0.52, 0.36)],
                               matrixColor: Vec3(0.62, 0.61, 0.58), grading: .standard)),
            ("Venetian", .init(chipColors: [Vec3(0.90, 0.88, 0.83), Vec3(0.78, 0.66, 0.42),
                                            Vec3(0.66, 0.40, 0.30), Vec3(0.55, 0.46, 0.38)],
                               matrixColor: Vec3(0.80, 0.76, 0.69), grading: .venetian, polish: 0.85)),
            ("Monochrome", .init(chipColors: [Vec3(0.90, 0.90, 0.90), Vec3(0.22, 0.22, 0.24),
                                              Vec3(0.55, 0.55, 0.57), Vec3(0.72, 0.72, 0.73)],
                                 matrixColor: Vec3(0.70, 0.70, 0.71), grading: .standard, polish: 0.7)),
            ("Coastal", .init(chipColors: [Vec3(0.88, 0.90, 0.90), Vec3(0.36, 0.50, 0.58),
                                           Vec3(0.50, 0.62, 0.56), Vec3(0.74, 0.78, 0.74)],
                              matrixColor: Vec3(0.82, 0.82, 0.80), grading: .venetian, polish: 0.75,
                              shellShare: 0.05)),
            ("Bold", .init(chipColors: [Vec3(0.86, 0.20, 0.24), Vec3(0.18, 0.42, 0.66),
                                        Vec3(0.92, 0.78, 0.24), Vec3(0.90, 0.90, 0.88)],
                           matrixColor: Vec3(0.16, 0.17, 0.20), grading: .venetian, polish: 0.85)),
            ("Modern", .init(grading: .modern)),
            // Recycled bottle glass in a white epoxy: clear, green, brown and blue glass with a
            // few shell flakes — the modern epoxy floor.
            // Clear glass leads: over a white epoxy it reads as a pale aqua, not a green.
            ("Recycled Glass", .init(chipColors: [Vec3(0.80, 0.85, 0.83), Vec3(0.16, 0.36, 0.20),
                                                  Vec3(0.40, 0.20, 0.08), Vec3(0.18, 0.34, 0.55)],
                                     matrixColor: Vec3(0.80, 0.80, 0.78), grading: .standard,
                                     polish: 0.9, glassShare: 0.9, shellShare: 0.06)),
        ]
    }

    /// Back-compat / convenience: terrazzo by seed (no `params` overload to disambiguate).
    public static func terrazzo(size: Int = MaterialGenerator.bakeSize, seed: UInt64) -> MaterialChannels {
        terrazzo(size: size, params: TerrazzoParams(seed: seed))
    }

    /// **World metres one terrazzo bake spans, when the surface lets the material choose it.**
    ///
    /// A resolution lever, not a taste one: the aggregate is graded in millimetres, and a 512 bake
    /// over a room floor's nominal 2 m run is 3.9 mm per texel — the whole Standard grading would
    /// be sub-texel. At 0.6 m a texel is 1.2 mm, so a #1 chip is several texels. Terrazzo is
    /// stochastic in exactly the sense the hex de-repeat blend handles best, so the short period
    /// does not read as a repeat.
    public static let terrazzoRunMeters: Double = 0.6

    /// The run a terrazzo bake gets on a given surface: our own period where the mesh takes its
    /// UVs from the material, and the mesh's period where it baked them earlier.
    public static func terrazzoRun(on tiling: SurfaceTiling) -> Double {
        tiling.isAdjustable ? Swift.min(tiling.metresPerRepeat, terrazzoRunMeters)
                            : tiling.metresPerRepeat
    }

    /// Terrazzo: pack the graded aggregate, then paint the ground surface. Seamless, deterministic
    /// per seed, sizes in real millimetres against `runMeters`.
    public static func terrazzo(size: Int = MaterialGenerator.bakeSize,
                                params: TerrazzoParams = .init(),
                                runMeters: Double = MaterialGenerator.terrazzoRunMeters) -> MaterialChannels {
        let layout = terrazzoLayout(params: params, runMeters: runMeters, size: size)
        return terrazzoShade(layout, params: params, size: size)
    }
}

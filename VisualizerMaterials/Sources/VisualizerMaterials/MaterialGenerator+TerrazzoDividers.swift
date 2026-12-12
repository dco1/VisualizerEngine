import Foundation

// MARK: - Divider strips
//
// Every poured terrazzo floor has divider strips: thin zinc, brass, aluminium or plastic set into
// the underbed before the pour and ground flush with the floor, so they read as crisp lines in
// the finished surface. A cement (sand-cushion, bonded, monolithic) system needs them for crack
// control — a grid every few feet; thin-set epoxy uses them to draw the design, most often a
// border band set in from the walls.
//
// They are GEOMETRY, not part of the bake: their layout belongs to the ROOM (centred on it, set
// in from its walls), while the bake is a 0.6 m stochastic tile that knows nothing of where it
// lies. So these settings ride on `TerrazzoParams` — they are part of choosing the floor — but
// the generator ignores them, and a renderer builds the strips from the room's outline.

extension MaterialGenerator {

    /// Where the strips run.
    public enum TerrazzoStripPattern: String, Codable, CaseIterable, Sendable, Hashable {
        /// No strips (the floor reads as one seamless pour).
        case none
        /// A square grid, centred on the room — the cement systems' crack-control layout.
        case grid
        /// One strip set in from the walls all round — the classic epoxy border band.
        case border
        /// A border band with the grid inside it.
        case borderAndGrid

        public var displayName: String {
            switch self {
            case .none: return "None"
            case .grid: return "Grid"
            case .border: return "Border"
            case .borderAndGrid: return "Border + Grid"
            }
        }
        public var hasGrid: Bool { self == .grid || self == .borderAndGrid }
        public var hasBorder: Bool { self == .border || self == .borderAndGrid }
    }

    /// What the strips are made of. Brass and zinc are the traditional metals, aluminium the
    /// common modern one, white plastic the economical strip of a cement floor.
    public enum TerrazzoStripMaterial: String, Codable, CaseIterable, Sendable, Hashable {
        case brass, zinc, aluminum, white

        public var displayName: String {
            switch self {
            case .brass: return "Brass"
            case .zinc: return "Zinc"
            case .aluminum: return "Aluminum"
            case .white: return "White"
            }
        }
    }

    public struct TerrazzoDividers: Equatable, Hashable, Sendable, Codable {
        public var pattern: TerrazzoStripPattern
        public var material: TerrazzoStripMaterial
        /// Grid pitch, metres. Cement systems keep panels to ~1.2–1.8 m.
        public var spacing: Double
        /// How far the border band sits in from the walls, metres.
        public var borderInset: Double
        /// Visible strip width, millimetres (1/16″ ≈ 1.6 mm … 1/4″ ≈ 6.4 mm; 1/8″ is usual).
        public var widthMM: Double

        public static let spacingRange: ClosedRange<Double> = 0.6...2.4
        public static let borderInsetRange: ClosedRange<Double> = 0.1...0.9
        public static let widthRange: ClosedRange<Double> = 1.5...6.5

        public init(pattern: TerrazzoStripPattern = .none, material: TerrazzoStripMaterial = .brass,
                    spacing: Double = 1.2, borderInset: Double = 0.3, widthMM: Double = 3.2) {
            self.pattern = pattern; self.material = material
            self.spacing = spacing; self.borderInset = borderInset; self.widthMM = widthMM
        }

        /// Tolerant decode, like `TerrazzoParams`.
        public init(from decoder: Decoder) throws {
            let d = try decoder.container(keyedBy: CodingKeys.self)
            let def = TerrazzoDividers()
            self.init(pattern: try d.decodeIfPresent(TerrazzoStripPattern.self, forKey: .pattern) ?? def.pattern,
                      material: try d.decodeIfPresent(TerrazzoStripMaterial.self, forKey: .material) ?? def.material,
                      spacing: try d.decodeIfPresent(Double.self, forKey: .spacing) ?? def.spacing,
                      borderInset: try d.decodeIfPresent(Double.self, forKey: .borderInset) ?? def.borderInset,
                      widthMM: try d.decodeIfPresent(Double.self, forKey: .widthMM) ?? def.widthMM)
        }
    }
}

extension MaterialGenerator.TerrazzoParams {
    /// These params with the divider strips cleared — what the BAKE depends on. A renderer keys
    /// its bake on this, so moving a strip does not re-bake (and re-cache) the whole aggregate.
    public var bakeParams: MaterialGenerator.TerrazzoParams {
        var p = self; p.dividers = .init(); return p
    }
}

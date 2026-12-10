import AppKit
import SwiftUI

/// What the window looks like, in one place: every colour by the job it does, and
/// the few sizes the panels share. A view asks for a role (`Theme.card`), never for
/// a value, so light, dark and Increase Contrast are each decided here once.
///
/// The roles and values are the ones the sibling apps (claems, cume) use, so a
/// card, a selected row or a status reads the same in all three windows.
enum Theme {

    // MARK: Surfaces (1:1 Apple Sequoia neutral graphite/ivory parity with cume)

    /// Behind the cards: the detail column's own background.
    static let canvas = role(0xF5F5F7, 0x1C1C1E)
    /// Sidebar ground.
    static let sidebar = role(0xEFEFF2, 0x222225)
    /// A card, a chart, a table.
    static let card = role(0xFFFFFF, 0x262629)
    /// Something set into a card: a code block, a chip, a well.
    static let inset = role(0xF2F2F5, 0x1E1E21)
    /// The line round a card and between its rows.
    static let hairline = role(0xE0E0E5, 0x36363A, contrast: 0x8E8E93, 0x8E8E93)
    /// What a row is washed with under the pointer.
    static let hover = role(Shade(0x000000, 0.04), Shade(0xFFFFFF, 0.055))

    static let text = role(0x1D1D1F, 0xF5F5F7)
    static let mutedText = role(0x6E6E73, 0x98989D)

    // MARK: Accent (Restrained graphite/ivory — zero blue UI chrome)

    /// Text, icons and marks. High contrast on both surfaces, in both modes.
    static let accent = role(0x2C2C2E, 0xE5E5EA, contrast: 0x1C1C1E, 0xFFFFFF)
    /// Solid primary CTA fill (graphite in light mode, ivory in dark mode).
    static let accentFill = role(0x2C2C2E, 0xE5E5EA, contrast: 0x1C1C1E, 0xFFFFFF)
    /// Foreground ink drawn on top of `accentFill`.
    static let onAction = role(0xFFFFFF, 0x1C1C1E)
    /// A selected row, and the tile an icon sits on.
    static let accentWash = role(0xE8E8ED, 0x323236, contrast: 0xDCDCE2, 0x3E3E44)

    // MARK: Status

    /// Kept for states, never for a series, and always beside an icon and a word.
    static let good = role(0x248A3D, 0x32D74B, contrast: 0x19692C, 0x62E676)
    static let warning = role(0xB25E00, 0xFF9F0A, contrast: 0x8A4800, 0xFFBC42)
    static let serious = role(0xD55E00, 0xFF9F0A, contrast: 0xA3410F, 0xFFBC42)
    static let critical = role(0xC42B1C, 0xFF6961, contrast: 0x9B1C10, 0xFF928B)

    // MARK: Charts

    /// The categorical slots, in fixed order (Okabe-Ito colorblind-safe publication palette).
    /// Validated for colour-vision deficiency on both card surfaces.
    static let series1 = role(0x0072B2, 0x3D94D6)
    static let series2 = role(0xD55E00, 0xD9751F)
    static let series3 = role(0x009E73, 0x1FA97C)
    static let series4 = role(0xE69F00, 0xF0AD2E)
    static let series5 = role(0x56B4E9, 0x6EC4F2)
    static let series6 = role(0xCC79A7, 0xD98DB8)
    /// A reference series the others are read against (observed, factual).
    static let context = role(0x8A929C, 0x7F8793)
    /// Crisp 4-side publication journal plot frame & outward ticks (matches cume / normet #262626).
    static let plotBorder = role(0x262626, 0x56565C, contrast: 0x000000, 0xAEAEB2)
    static let gridline = role(0xE5E5EA, 0x38383C, contrast: 0xAEAEB2, 0x636366)
    static let baseline = role(0xB4B7BC, 0x5A5E65, contrast: 0x5C5F64, 0xA6AAB1)
    /// The pointer's crosshair: a reading aid, so it is neither series' colour.
    static let crosshair = role(0x7B8088, 0x9A9FA8)

    /// A one-hue ramp for a magnitude, from low to high. On a dark card the low end
    /// recedes towards the surface and the high end is the bright one.
    static func ramp(_ fraction: Double) -> Color {
        let t = fraction.isFinite ? min(max(fraction, 0), 1) : 0
        return Color(
            nsColor: NSColor(name: nil) { appearance in
                let dark = Mode(appearance).isDark
                let stops: [UInt32] =
                    dark ? [0x22384E, 0x2F7FBF, 0xBFE0F8] : [0xDCEBF7, 0x4F9BCB, 0x083B6E]
                let scaled = t * Double(stops.count - 1)
                let low = min(Int(scaled), stops.count - 2)
                let part = scaled - Double(low)
                let a = Shade(stops[low]).nsColor
                let b = Shade(stops[low + 1]).nsColor
                return a.blended(withFraction: CGFloat(part), of: b) ?? a
            })
    }

    // MARK: Sizes

    /// The space between cards, and inside one.
    static let gap: CGFloat = 16
    /// The space round a page.
    static let pagePadding: CGFloat = 20
    static let cardRadius: CGFloat = 12
    static let controlRadius: CGFloat = 8
    /// Beyond this a page's lines are too long to read, so it stops growing.
    static let pageWidth: CGFloat = 1100
    /// A form's label column, so the labels of one card line up with the next's.
    static let labelWidth: CGFloat = 128

    // MARK: Making a role

    /// A colour as it is written down: `0xRRGGBB`, and how opaque it is.
    struct Shade: Sendable, ExpressibleByIntegerLiteral {
        let rgb: UInt32
        let alpha: Double

        init(_ rgb: UInt32, _ alpha: Double = 1) {
            self.rgb = rgb
            self.alpha = alpha
        }

        init(integerLiteral value: UInt32) {
            self.init(value)
        }

        var nsColor: NSColor {
            NSColor(
                srgbRed: CGFloat((rgb >> 16) & 0xFF) / 255,
                green: CGFloat((rgb >> 8) & 0xFF) / 255,
                blue: CGFloat(rgb & 0xFF) / 255,
                alpha: alpha
            )
        }
    }

    /// The four appearances a colour is chosen for.
    enum Mode: Sendable {
        case light, dark, lightContrast, darkContrast

        var isDark: Bool { self == .dark || self == .darkContrast }

        init(_ appearance: NSAppearance) {
            switch appearance.bestMatch(
                from: [
                    .aqua,
                    .darkAqua,
                    .accessibilityHighContrastAqua,
                    .accessibilityHighContrastDarkAqua,
                ]
            ) {
            case .some(.darkAqua): self = .dark
            case .some(.accessibilityHighContrastAqua): self = .lightContrast
            case .some(.accessibilityHighContrastDarkAqua): self = .darkContrast
            default: self = .light
            }
        }
    }

    private static func role(_ light: Shade, _ dark: Shade) -> Color {
        role(light, dark, contrast: light, dark)
    }

    /// `contrast` takes the pair for Increase Contrast, light then dark.
    private static func role(
        _ light: Shade,
        _ dark: Shade,
        contrast: Shade,
        _ darkContrast: Shade
    ) -> Color {
        Color(
            nsColor: NSColor(name: nil) { appearance in
                switch Mode(appearance) {
                case .light: return light.nsColor
                case .dark: return dark.nsColor
                case .lightContrast: return contrast.nsColor
                case .darkContrast: return darkContrast.nsColor
                }
            }
        )
    }
}

/// How something went. The colour is never the only thing that says so: every use
/// has the symbol and a word beside it.
enum Tone: Sendable, Equatable {
    case good, warning, serious, critical, neutral, accent

    var color: Color {
        switch self {
        case .good: Theme.good
        case .warning: Theme.warning
        case .serious: Theme.serious
        case .critical: Theme.critical
        case .neutral: .secondary
        case .accent: Theme.accent
        }
    }

    var symbol: String {
        switch self {
        case .good: "checkmark.circle.fill"
        case .warning: "exclamationmark.triangle.fill"
        case .serious: "exclamationmark.circle.fill"
        case .critical: "xmark.octagon.fill"
        case .neutral: "circle.dashed"
        case .accent: "info.circle.fill"
        }
    }

    /// A job's state as the engine words it. A word it has not used before is drawn
    /// as neutral rather than as good.
    init(jobState: String) {
        switch jobState {
        case "done": self = .good
        case "failed": self = .critical
        case "running": self = .accent
        default: self = .neutral
        }
    }
}

/// The window's light or dark: the Mac's until the analyst chooses, then their
/// choice, remembered. The three choices are the Qt window's View ▸ Appearance
/// and the sibling apps' (cume, claems), so every window reads the same.
enum AppearanceChoice: String, CaseIterable, Identifiable, Sendable {
    case system, light, dark

    var id: String { rawValue }

    func title(_ language: Language) -> String {
        switch self {
        case .system: language.text("Follow System", "跟随系统")
        case .light: language.text("Light", "浅色")
        case .dark: language.text("Dark", "深色")
        }
    }

    /// nil follows the Mac.
    var nsAppearance: NSAppearance? {
        switch self {
        case .system: nil
        case .light: NSAppearance(named: .aqua)
        case .dark: NSAppearance(named: .darkAqua)
        }
    }
}

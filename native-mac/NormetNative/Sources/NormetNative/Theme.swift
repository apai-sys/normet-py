import AppKit
import SwiftUI

/// Adaptive semantic colors for light, dark, and Increase Contrast appearances.
enum Theme {
    static let canvas = role(0xF5F6F8, 0x1B1C1F)
    static let card = role(0xFFFFFF, 0x242629)
    static let inset = role(0xF0F2F5, 0x1D1F22)
    static let hairline = role(
        Shade(0x000000, 0.09),
        Shade(0xFFFFFF, 0.09),
        contrast: Shade(0x000000, 0.45),
        Shade(0xFFFFFF, 0.45)
    )
    static let text = role(0x20252C, 0xF2F4F8)
    static let mutedText = role(0x59636E, 0xB4BDCA)

    static let accent = role(0x0072B2, 0x3D94D6, contrast: 0x005A8C, 0x6DB3E8)
    static let crosshair = role(0x7B8088, 0x9A9FA8)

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

    enum Mode: Sendable {
        case light, dark, lightContrast, darkContrast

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

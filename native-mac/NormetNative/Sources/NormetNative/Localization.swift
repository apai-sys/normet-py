import Foundation

/// The app's two languages, chosen in Settings and remembered.
enum Language: String, CaseIterable, Identifiable, Sendable {
    case english = "en"
    case chinese = "zh"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .english: "English"
        case .chinese: "中文"
        }
    }

    /// A string in this language.
    func text(_ english: String, _ chinese: String) -> String {
        self == .english ? english : chinese
    }
}

extension String {
    /// `String(localized:)` with the language the window is in, not the system's.
    func localised(_ language: Language, _ chinese: String) -> String {
        language.text(self, chinese)
    }
}

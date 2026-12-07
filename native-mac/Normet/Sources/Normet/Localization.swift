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

/// The language the window opens in and keeps: the Mac's own until the analyst
/// chooses, then their choice, remembered. `Language` stays the text language
/// the views read.
enum LanguageChoice: String, CaseIterable, Identifiable, Sendable {
    case system
    case english = "en"
    case chinese = "zh"

    var id: String { rawValue }

    func title(_ language: Language) -> String {
        switch self {
        case .system: language.text("Follow System", "跟随系统")
        case .english: "English"
        case .chinese: "中文"
        }
    }

    /// What the Mac asks for: Chinese where the first preferred language is a
    /// Chinese one, English otherwise.
    static func systemLanguage() -> Language {
        let first = Locale.preferredLanguages.first?.lowercased() ?? "en"
        return first.hasPrefix("zh") ? .chinese : .english
    }

    func resolve() -> Language {
        switch self {
        case .system: Self.systemLanguage()
        case .english: .english
        case .chinese: .chinese
        }
    }
}

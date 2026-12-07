import AppKit
import Foundation
import Testing

@testable import Normet

@Suite("appearance", .serialized)
@MainActor
struct AppearanceTests {
    /// The stored choice is applied before the window is drawn, and a new choice
    /// is applied at once and written back.
    @Test func the_remembered_appearance_is_applied_and_kept() {
        let name = "app.normet.appearance-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: name)!
        defer {
            UserDefaults.standard.removePersistentDomain(forName: name)
            NSApplication.shared.appearance = nil
        }
        defaults.set("dark", forKey: "normet.appearance")
        let model = AppModel(defaults: defaults)
        #expect(model.appearance == .dark)
        #expect(NSApplication.shared.appearance?.name == .darkAqua)
        model.appearance = .system
        #expect(model.appearance == .system)
        #expect(NSApplication.shared.appearance == nil)
        #expect(defaults.string(forKey: "normet.appearance") == "system")
    }

    /// A stored word this build does not know opens on the Mac's own appearance.
    @Test func an_unknown_appearance_falls_back_to_the_system() {
        let name = "app.normet.appearance-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: name)!
        defer { UserDefaults.standard.removePersistentDomain(forName: name) }
        defaults.set("sepia", forKey: "normet.appearance")
        #expect(AppModel(defaults: defaults).appearance == .system)
    }

    /// The language choice resolves to the text language, and a choice made in
    /// Settings is written back and takes effect at once.
    @Test func the_language_choice_resolves_and_is_kept() {
        let name = "app.normet.language-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: name)!
        defer { UserDefaults.standard.removePersistentDomain(forName: name) }
        defaults.set("zh", forKey: "normet.languageChoice")
        let model = AppModel(defaults: defaults)
        #expect(model.languageChoice == .chinese)
        #expect(model.language == .chinese)
        model.languageChoice = .english
        #expect(model.language == .english)
        #expect(defaults.string(forKey: "normet.languageChoice") == "en")
        // With no stored choice the window follows the Mac, whose first
        // preferred language decides it.
        UserDefaults.standard.removePersistentDomain(forName: name)
        let fresh = AppModel(defaults: UserDefaults(suiteName: name)!)
        #expect(fresh.languageChoice == .system)
        #expect(fresh.language == LanguageChoice.systemLanguage())
        #expect(LanguageChoice.english.resolve() == .english)
        #expect(LanguageChoice.chinese.resolve() == .chinese)
    }
}

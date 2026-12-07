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
}

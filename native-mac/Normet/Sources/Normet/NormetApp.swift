import AppKit
import SwiftUI

struct NormetApp: App {
    @State private var model = AppModel()

    /// What the launch asked for: a panel to open on, a table, or the offscreen
    /// render. Read once, before the window exists.
    private static let options = LaunchOptions()

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .frame(minWidth: model.showAssistant ? 1200 : 1040, minHeight: 700)
                .task { await launch() }
        }
        .windowToolbarStyle(.unified)
        .windowResizability(.contentMinSize)
        .defaultSize(width: 1320, height: 900)
        .commands {
            NormetCommands(model: model)
        }
        Settings {
            SettingsPanel(model: model)
                .frame(width: 600, height: 560)
                .foregroundStyle(Theme.text)
                .tint(Theme.accent)
        }
    }

    /// The launch's own work: connect, then either render the panels and quit,
    /// or open what was named. The offscreen render runs the same steps from
    /// `Snapshot.headless` when there is no WindowGroup to wait for.
    @MainActor
    private func launch() async {
        guard model.beginLaunch() else { return }
        let options = Self.options
        guard let written = await Snapshot.launch(model, options) else { return }
        print("wrote \(written) panels to \(options.snapshot ?? "")")
        exit(0)
    }
}

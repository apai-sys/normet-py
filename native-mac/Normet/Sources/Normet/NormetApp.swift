import AppKit
import SwiftUI

struct NormetApp: App {
    @State private var model = AppModel()

    /// What the launch asked for: a panel to open on, a table, or the offscreen
    /// render. Read once, before the window exists.
    private static let options = LaunchOptions()

    init() {
        // A bare SwiftPM binary starts as background-only unless promoted to `.regular`,
        // matching CumeApp so its window comes to the front and appears in the Dock.
        NSApplication.shared.setActivationPolicy(.regular)
        if let icon = Self.dockIcon() {
            NSApplication.shared.applicationIconImage = icon
        }
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    private static func dockIcon() -> NSImage? {
        guard EngineConfig.bundled == nil,
              let root = EngineConfig.checkoutAroundExecutable else { return nil }
        return NSImage(contentsOfFile: root + "/packaging/assets/normet.icns")
    }

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .frame(minWidth: model.showAssistant ? 1185 : 980, minHeight: 680)
                .task { await launch() }
        }
        .windowStyle(.titleBar)
        .windowResizability(.contentMinSize)
        .defaultSize(width: 1420, height: 900)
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

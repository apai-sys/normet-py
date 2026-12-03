import AppKit
import SwiftUI

struct NormetNativeApp: App {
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
    /// or open what was named.
    @MainActor
    private func launch() async {
        guard model.beginLaunch() else { return }
        let options = Self.options
        let log = URL(fileURLWithPath: NSHomeDirectory() + "/.normet/native-launch.log")
        func note(_ text: String) {
            let line = text + "\n"
            if let handle = try? FileHandle(forWritingTo: log) {
                handle.seekToEndOfFile()
                handle.write(Data(line.utf8))
                try? handle.close()
            } else {
                try? line.write(to: log, atomically: true, encoding: .utf8)
            }
        }
        note("launch options=\(String(describing: options))")
        if let language = options.language { model.language = language }
        if let appearance = options.appearance {
            NSApp.appearance = NSAppearance(named: appearance == "dark" ? .darkAqua : .aqua)
        }
        await model.connect()
        note("connected info=\(model.info?.version ?? "-") error=\(model.errorText ?? "-")")
        if let path = options.session {
            await model.loadSession(from: path)
            note("session loaded table=\(model.tablePath ?? "-") error=\(model.errorText ?? "-")")
        } else if let example = options.example {
            await model.load(example: example)
            note("loaded example rows=\(model.table?.rows ?? -1) error=\(model.errorText ?? "-")")
        } else if let path = options.open {
            await model.load(path: path)
        }
        if let engine = options.engine { model.normaliseEngine = engine }
        if let method = options.decomposeMethod { model.decomposeMethod = method }
        if let path = options.decomposition {
            await model.readDecomposition(path)
        }
        guard let folder = options.snapshot else {
            if let panel = options.panel { model.panel = panel }
            return
        }
        if model.table == nil, let first = model.examples.first {
            await model.load(example: first.key)
        }
        if let path = options.result {
            await model.readResult(path)
        }
        if let path = options.decomposition {
            await model.readDecomposition(path)
        }
        await model.refreshJobs()
        model.showAssistant = options.assistant
        let written = Snapshot.writeAll(
            model, to: folder, size: options.snapshotSize ?? Snapshot.size)
        print("wrote \(written) panels to \(folder)")
        exit(0)
    }
}

import AppKit
import SwiftUI

@main
struct NormetNativeApp: App {
    @State private var model = AppModel()

    /// What the launch asked for: a panel to open on, a table, or the offscreen
    /// render. Read once, before the window exists.
    private static let options = LaunchOptions()

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .frame(minWidth: 1120, minHeight: 760)
                .task { await launch() }
        }
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Table…") { openTable() }
                    .keyboardShortcut("o", modifiers: .command)
            }
            CommandMenu("Workflow") {
                Button("Show or hide the AI assistant") { model.showAssistant.toggle() }
                    .keyboardShortcut("a", modifiers: [.command, .option])
                Divider()
                Button("Train and normalise") { Task { await model.runDoAll() } }
                    .keyboardShortcut("r", modifiers: [.command])
                Button("Decompose") { Task { await model.runDecompose() } }
                Button("Find events") { Task { await model.runEvents() } }
                Divider()
                Button("Write the Methods paragraph") { Task { await model.buildMethods() } }
            }
        }
    }

    /// The launch's own work: connect, then either render the panels and quit,
    /// or open what was named.
    @MainActor
    private func launch() async {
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
        await model.connect()
        note("connected info=\(model.info?.version ?? "-") error=\(model.errorText ?? "-")")
        if let example = options.example {
            await model.load(example: example)
            note("loaded example rows=\(model.table?.rows ?? -1) error=\(model.errorText ?? "-")")
        } else if let path = options.open {
            await model.load(path: path)
        }
        guard let folder = options.snapshot else {
            if let panel = options.panel { model.panel = panel }
            return
        }
        // The panels read a table, a result and a job: fill what can be filled
        // without a long fit, then render every panel and leave.
        if model.table == nil, let first = model.examples.first {
            await model.load(example: first.key)
        }
        await model.refreshJobs()
        let written = Snapshot.writeAll(model, to: folder)
        print("wrote \(written) panels to \(folder)")
        exit(0)
    }

    private func openTable() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .spreadsheet]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.load(path: url.path) }
        }
    }
}

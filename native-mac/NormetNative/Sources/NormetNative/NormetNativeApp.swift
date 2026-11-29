import AppKit
import SwiftUI

@main
struct NormetNativeApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .frame(minWidth: 1080, minHeight: 720)
        }
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Table…") { openTable() }
                    .keyboardShortcut("o", modifiers: .command)
            }
            CommandMenu("Workflow") {
                Button("Train and normalise") { Task { await model.runDoAll() } }
                    .keyboardShortcut("r", modifiers: [.command])
                Button("Decompose") { Task { await model.runDecompose() } }
                Button("Find events") { Task { await model.runEvents() } }
                Divider()
                Button("Write the Methods paragraph") { Task { await model.buildMethods() } }
            }
        }
    }

    private func openTable() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .spreadsheet]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.load(path: url.path) }
        }
    }
}

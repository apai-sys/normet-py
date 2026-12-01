import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// File opening and drag-and-drop helpers shared by the menu bar, ⌘K palette, and RootView.
@MainActor
enum NormetFileActions {
    private nonisolated static let supportedExtensions: Set<String> = [
        "csv", "tsv", "txt", "xlsx", "xls", "parquet", "feather",
    ]

    nonisolated static func isSupportedDropURL(_ url: URL) -> Bool {
        url.isFileURL && supportedExtensions.contains(url.pathExtension.lowercased())
    }

    static func openDialog(_ model: AppModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .spreadsheet]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.load(path: url.path) }
        }
    }
}

enum NormetAppInfo {
    static var shortVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
    }

    static var buildNumber: String? {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String
    }

    static var copyright: String? {
        Bundle.main.object(forInfoDictionaryKey: "NSHumanReadableCopyright") as? String
    }
}

/// Standard macOS About window displaying both app version and connected `normet` engine version.
@MainActor
enum NormetAbout {
    static func show(_ model: AppModel) {
        let lang = model.language
        let lines: [String] = [
            lang.text(
                "Normalisation, source decomposition, synthetic control, and separable world-model diagnostics.",
                "归一化、排放因子分解、合成控制与可分离世界模型诊断工具。"
            ),
            "",
            lang.text("Engine", "引擎")
                + ": normet "
                + (model.info?.version ?? lang.text("not connected", "未连接")),
            NormetAppInfo.copyright ?? "",
        ].filter { !$0.isEmpty }
        let credits = NSAttributedString(
            string: lines.joined(separator: "\n"),
            attributes: [
                .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                .foregroundColor: NSColor.secondaryLabelColor,
            ]
        )
        var options: [NSApplication.AboutPanelOptionKey: Any] = [
            .applicationName: "Normet",
            .applicationVersion: NormetAppInfo.shortVersion,
            .credits: credits,
        ]
        if let build = NormetAppInfo.buildNumber {
            options[.version] = build
        }
        NSApp.orderFrontStandardAboutPanel(options: options)
        NSApp.activate(ignoringOtherApps: true)
    }
}

/// Print the key window directly via `NSPrintOperation`.
@MainActor
func printKeyWindow(_ title: String) {
    guard let window = NSApp.keyWindow ?? NSApp.windows.first(where: { $0.isVisible }),
        let view = window.contentView
    else { return }
    let info = (NSPrintInfo.shared.copy() as? NSPrintInfo) ?? NSPrintInfo.shared
    info.horizontalPagination = .fit
    info.verticalPagination = .automatic
    info.isHorizontallyCentered = true
    info.isVerticallyCentered = false
    let operation = NSPrintOperation(view: view, printInfo: info)
    operation.jobTitle = title
    operation.showsPrintPanel = true
    operation.showsProgressPanel = true
    operation.run()
}

/// Bounce Dock icon, beep, and notify when background work finishes while another app is active.
@MainActor
enum JobNotice {
    static func callBack(_ line: String?) {
        guard let line, !line.isEmpty, !NSApp.isActive else { return }
        NSApp.requestUserAttention(.informationalRequest)
        NSSound.beep()
        let escaped = line.prefix(200)
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", "display notification \"\(escaped)\" with title \"Normet\""]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try? process.run()
    }
}

struct ShortcutRow: Identifiable, Sendable {
    let id = UUID()
    let keys: String
    let en: String
    let zh: String

    static let all: [ShortcutRow] = [
        ShortcutRow(keys: "⌘O", en: "Open a data table", zh: "打开数据表"),
        ShortcutRow(
            keys: "⌘K",
            en: "Command palette: jump to any panel, action, or example",
            zh: "命令面板：快速搜索面板、操作或示例数据"
        ),
        ShortcutRow(keys: "⌘1 … ⌘9", en: "Jump to core panels", zh: "跳转到核心面板"),
        ShortcutRow(keys: "⌘R", en: "Train model", zh: "训练模型"),
        ShortcutRow(keys: "⇧⌘R", en: "Normalise", zh: "归一化"),
        ShortcutRow(keys: "⌥⌘A", en: "Show or hide the AI assistant", zh: "显示或隐藏 AI 助手"),
        ShortcutRow(keys: "⌘P", en: "Print the panel on screen", zh: "打印当前面板"),
        ShortcutRow(keys: "⌘0", en: "Reconnect to the engine", zh: "重新连接引擎"),
        ShortcutRow(keys: "⇧⌘/", en: "Keyboard shortcuts", zh: "快捷键列表"),
        ShortcutRow(keys: "⌘W", en: "Close window", zh: "关闭窗口"),
        ShortcutRow(keys: "⌘Q", en: "Quit Normet", zh: "退出 Normet"),
    ]
}

@MainActor
struct ShortcutListView: View {
    let model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(model.language.text("Keyboard shortcuts", "快捷键"))
                .font(.title3.weight(.semibold))
            ScrollView {
                Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 8) {
                    ForEach(ShortcutRow.all) { row in
                        GridRow {
                            Text(row.keys)
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .gridColumnAlignment(.trailing)
                            Text(model.language == .chinese ? row.zh : row.en)
                                .font(.callout)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(20)
        .frame(width: 460, height: 390)
    }
}

@MainActor
enum NormetShortcutsWindow {
    private static var window: NSWindow?

    static func show(_ model: AppModel) {
        if let window {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 460, height: 390),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = model.language.text("Keyboard shortcuts", "快捷键")
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: ShortcutListView(model: model))
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        Self.window = window
    }
}

@MainActor
struct NormetCommands: Commands {
    @Bindable var model: AppModel

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button(model.language.text("About Normet", "关于 Normet")) {
                NormetAbout.show(model)
            }
        }
        CommandGroup(replacing: .newItem) {
            Button(model.language.text("Open Table…", "打开数据表…")) {
                NormetFileActions.openDialog(model)
            }
            .keyboardShortcut("o", modifiers: .command)
        }
        CommandGroup(replacing: .printItem) {
            Button(model.language.text("Print…", "打印…")) {
                printKeyWindow("Normet")
            }
            .keyboardShortcut("p", modifiers: .command)
        }
        CommandGroup(after: .sidebar) {
            Toggle(
                model.language.text("AI assistant", "AI 助手"),
                isOn: $model.showAssistant
            )
            .keyboardShortcut("a", modifiers: [.command, .option])
        }
        CommandMenu(model.language.text("Workflow", "工作流")) {
            ForEach(Panel.allCases.filter { $0 != .assistant }) { panel in
                panelMenuItem(panel)
            }
            Divider()
            Button(model.language.text("Command Palette…", "命令面板…")) {
                model.showPalette = true
            }
            .keyboardShortcut("k", modifiers: .command)
            Divider()
            Button(model.language.text("Train model", "训练模型")) {
                endEditing()
                Task { await model.runTrain() }
            }
            .keyboardShortcut("r", modifiers: .command)
            .disabled(!model.canFit)
            Button(model.language.text("Normalise", "归一化")) {
                endEditing()
                Task { await model.runNormalise() }
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
            .disabled(!model.canNormalise)
            Button(model.language.text("Decompose", "因子分解")) {
                Task { await model.runDecompose() }
            }
            .disabled(!model.canDecompose)
            Button(model.language.text("Find events", "识别异常事件")) {
                Task { await model.runEvents() }
            }
            Button(model.language.text("Write the Methods paragraph", "生成方法学段落")) {
                Task { await model.buildMethods() }
            }
            Divider()
            Menu(model.language.text("Language", "语言")) {
                ForEach(Language.allCases) { lang in
                    Toggle(
                        lang.label,
                        isOn: Binding(
                            get: { model.language == lang },
                            set: { on in if on { model.language = lang } }
                        )
                    )
                }
            }
            Divider()
            Button(model.language.text("Reconnect to the Engine", "重新连接引擎")) {
                Task { await model.connect() }
            }
            .keyboardShortcut("0", modifiers: .command)
        }
        CommandGroup(replacing: .help) {
            Button(model.language.text("Keyboard Shortcuts…", "快捷键列表…")) {
                NormetShortcutsWindow.show(model)
            }
            .keyboardShortcut("/", modifiers: [.command, .shift])
        }
    }

    @ViewBuilder
    private func panelMenuItem(_ panel: Panel) -> some View {
        let toggle = Toggle(
            panel.title(model.language),
            isOn: Binding(
                get: { model.panel == panel },
                set: { on in if on { model.panel = panel } }
            )
        )
        if let num = panel.shortcutNumber {
            toggle.keyboardShortcut(KeyEquivalent(Character("\(num)")), modifiers: .command)
        } else {
            toggle
        }
    }
}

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

    /// Pick the meteorology table to join to the working table by timestamp.
    static func attachMetDialog(_ model: AppModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .spreadsheet]
        panel.message = model.language.text(
            "A table with a timestamp column and the met columns to add.",
            "选择带时间戳列和待添加气象列的表格。")
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.attachMet(path: url.path) }
        }
    }

    /// Open a session this app saved: the table, every step's settings, the results.
    static func openSessionDialog(_ model: AppModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.message = model.language.text(
            "A session written by Normet: the table, each step's settings and the results.",
            "Normet 保存的会话：表格、各步骤设置和结果文件。")
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.loadSession(from: url.path) }
        }
    }

    /// Write the window's state where the analyst asks.
    static func saveSessionDialog(_ model: AppModel) {
        guard model.tablePath != nil else {
            model.errorText = model.language.text(
                "Open a table first: a session says which table it analyses.",
                "请先打开表格：会话要记录分析的是哪张表。")
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "session.normet.json"
        panel.allowedContentTypes = [.json]
        panel.message = model.language.text(
            "The table's path, every step's settings and the result files on screen.",
            "表格路径、各步骤设置与当前显示的结果文件。")
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try model.saveSession(to: url.path)
            } catch {
                model.errorText = model.language.text(
                    "The session could not be written: \(error.localizedDescription)",
                    "无法写入会话：\(error.localizedDescription)")
            }
        }
    }

    /// Copy the file a save panel names, keeping its own type.
    private static func exportDialog(_ model: AppModel, source: String, suggested: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggested
        let ext = (suggested as NSString).pathExtension.lowercased()
        if ext == "csv" {
            panel.allowedContentTypes = [.commaSeparatedText]
        } else if ext == "md", let markdown = UTType(filenameExtension: "md") {
            panel.allowedContentTypes = [markdown]
        } else if ext == "html" {
            panel.allowedContentTypes = [.html]
        } else if ext == "json" {
            panel.allowedContentTypes = [.json]
        }
        panel.message = model.language.text(
            "A copy of \(suggested) is written where you choose; the original stays as it is.",
            "在所选位置写出一份 \(suggested) 的副本；原文件保持不变。")
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try model.copyFile(from: source, to: url.path)
            } catch {
                model.errorText = model.language.text(
                    "The file could not be written: \(error.localizedDescription)",
                    "无法写出文件：\(error.localizedDescription)")
            }
        }
    }

    /// Export the result the current page shows (CSV, or the report's own type).
    static func exportResultDialog(_ model: AppModel) {
        guard let source = model.currentResultPath else {
            model.errorText = model.language.text(
                "This page has no result file yet: run its step first.",
                "本页还没有结果文件：请先运行该步骤。")
            return
        }
        exportDialog(
            model, source: source, suggested: (source as NSString).lastPathComponent)
    }

    /// Export the working table (the copy the later steps read: exclusions
    /// applied, attached meteorology and added features included).
    static func exportTableDialog(_ model: AppModel) {
        guard let source = model.tablePath else {
            model.errorText = model.language.text(
                "Open a table first.", "请先打开表格。")
            return
        }
        exportDialog(model, source: source, suggested: "working_table.csv")
    }

    /// The job history as a bash script: every finished job's `normet` call.
    static func saveScriptDialog(_ model: AppModel) {
        guard !model.jobs.isEmpty else {
            model.errorText = model.language.text(
                "Nothing to save yet: open a table and run a step first.",
                "还没有可保存的命令：请先打开表格并运行一个步骤。")
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "normet_session.sh"
        panel.allowedContentTypes = [.shellScript]
        panel.message = model.language.text(
            "The normet CLI calls behind every job, in the order they ran.",
            "每个任务背后的 normet 命令行，按运行顺序排列。")
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.saveScript(to: url.path) }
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
        ShortcutRow(keys: "⌘S", en: "Save the session", zh: "保存会话"),
        ShortcutRow(
            keys: "⌘E",
            en: "Export the current page's result as a copy",
            zh: "把当前页结果另存为副本"
        ),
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
        CommandGroup(after: .newItem) {
            Button(model.language.text("Open Session…", "打开会话…")) {
                NormetFileActions.openSessionDialog(model)
            }
            Button(model.language.text("Reopen Last Session", "重新打开上次会话")) {
                Task { await model.reopenLastSession() }
            }
            .disabled(!model.hasLastSession)
        }
        CommandGroup(replacing: .saveItem) {
            Button(model.language.text("Save Session…", "保存会话…")) {
                NormetFileActions.saveSessionDialog(model)
            }
            .keyboardShortcut("s", modifiers: .command)
            Button(model.language.text("Save as Script…", "保存为脚本…")) {
                NormetFileActions.saveScriptDialog(model)
            }
            Divider()
            Button(model.language.text("Export Current Result…", "导出当前结果…")) {
                NormetFileActions.exportResultDialog(model)
            }
            .keyboardShortcut("e", modifiers: .command)
            .disabled(model.currentResultPath == nil)
            Button(model.language.text("Export the Working Table…", "导出工作表格…")) {
                NormetFileActions.exportTableDialog(model)
            }
            .disabled(model.tablePath == nil)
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
            Button(model.language.text("Ask AI about this panel", "就此面板询问 AI")) {
                model.askAssistant(model.contextualAssistantPrompt())
            }
            .keyboardShortcut("a", modifiers: [.command, .shift])
            Button(model.language.text("New AI chat", "新建 AI 对话")) {
                model.assistantChat.newChat(model)
            }
            Divider()
            // View ▸ Appearance, as the Qt window offers it: the Mac's own light
            // or dark until the analyst pins one, and the pin is remembered.
            ForEach(AppearanceChoice.allCases) { choice in
                Toggle(
                    choice.title(model.language),
                    isOn: Binding(
                        get: { model.appearance == choice },
                        set: { on in if on { model.appearance = choice } }
                    )
                )
            }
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
                ForEach(LanguageChoice.allCases) { choice in
                    Toggle(
                        choice.title(model.language),
                        isOn: Binding(
                            get: { model.languageChoice == choice },
                            set: { on in if on { model.languageChoice = choice } }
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
            Button(model.language.text("User Manual", "用户手册")) {
                model.openManual()
            }
            .keyboardShortcut("?", modifiers: .command)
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

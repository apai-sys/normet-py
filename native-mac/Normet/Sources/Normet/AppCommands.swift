import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// File opening and drag-and-drop helpers shared by the menu bar, ⌘K palette, and RootView.
@MainActor
enum NormetFileActions {
    private nonisolated static let supportedExtensions: Set<String> = ["csv", "tsv", "txt", "xlsx", "xls", "parquet", "feather"]
    private static let tableTypes: [UTType] = [.commaSeparatedText, .tabSeparatedText, .spreadsheet]

    nonisolated static func isSupportedDropURL(_ url: URL) -> Bool {
        url.isFileURL && supportedExtensions.contains(url.pathExtension.lowercased())
    }

    private static func pickOpen(types: [UTType], message: String? = nil, run: @escaping (String) -> Void) {
        let p = NSOpenPanel(); p.allowedContentTypes = types
        if let message { p.message = message }
        if p.runModal() == .OK, let url = p.url { run(url.path) }
    }

    private static func pickSave(suggested: String, types: [UTType], message: String, run: (String) -> Void) {
        let p = NSSavePanel(); p.nameFieldStringValue = suggested
        if !types.isEmpty { p.allowedContentTypes = types }
        p.message = message
        if p.runModal() == .OK, let url = p.url { run(url.path) }
    }

    static func openDialog(_ model: AppModel) {
        pickOpen(types: tableTypes) { path in Task { await model.load(path: path) } }
    }

    static func attachMetDialog(_ model: AppModel) {
        pickOpen(types: tableTypes, message: model.language.text("A table with a timestamp column and the met columns to add.", "选择带时间戳列和待添加气象列的表格。")) { path in
            Task { await model.attachMet(path: path) }
        }
    }

    static func openSessionDialog(_ model: AppModel) {
        pickOpen(types: [.json], message: model.language.text("A session written by Normet: the table, each step's settings and the results.", "Normet 保存的会话：表格、各步骤设置和结果文件。")) { path in
            Task { await model.loadSession(from: path) }
        }
    }

    static func saveSessionDialog(_ model: AppModel) {
        let L = model.language
        guard model.tablePath != nil else {
            model.errorText = L.text("Open a table first: a session says which table it analyses.", "请先打开表格：会话要记录分析的是哪张表。"); return
        }
        pickSave(suggested: "session.normet.json", types: [.json],
                 message: L.text("The table's path, every step's settings and the result files on screen.", "表格路径、各步骤设置与当前显示的结果文件。")) { path in
            do { try model.saveSession(to: path) }
            catch { model.errorText = L.text("The session could not be written: \(error.localizedDescription)", "无法写入会话：\(error.localizedDescription)") }
        }
    }

    private static func exportDialog(_ model: AppModel, source: String, suggested: String) {
        let ext = (suggested as NSString).pathExtension.lowercased(), L = model.language
        let types: [UTType] = ext == "csv" ? [.commaSeparatedText] : (ext == "html" ? [.html] : (ext == "json" ? [.json] : (ext == "md" ? [UTType(filenameExtension: "md")].compactMap { $0 } : [])))
        pickSave(suggested: suggested, types: types,
                 message: L.text("A copy of \(suggested) is written where you choose; the original stays as it is.", "在所选位置写出一份 \(suggested) 的副本；原文件保持不变。")) { path in
            do { try model.copyFile(from: source, to: path) }
            catch { model.errorText = L.text("The file could not be written: \(error.localizedDescription)", "无法写出文件：\(error.localizedDescription)") }
        }
    }

    static func exportResultDialog(_ model: AppModel) {
        guard let source = model.currentResultPath else {
            model.errorText = model.language.text("This page has no result file yet: run its step first.", "本页还没有结果文件：请先运行该步骤。"); return
        }
        exportDialog(model, source: source, suggested: (source as NSString).lastPathComponent)
    }

    static func exportTableDialog(_ model: AppModel) {
        guard let source = model.tablePath else { model.errorText = model.language.text("Open a table first.", "请先打开表格。"); return }
        exportDialog(model, source: source, suggested: "working_table.csv")
    }

    static func saveScriptDialog(_ model: AppModel) {
        let L = model.language
        guard !model.jobs.isEmpty else {
            model.errorText = L.text("Nothing to save yet: open a table and run a step first.", "还没有可保存的命令：请先打开表格并运行一个步骤。"); return
        }
        pickSave(suggested: "normet_session.sh", types: [.shellScript],
                 message: L.text("The normet CLI calls behind every job, in the order they ran.", "每个任务背后的 normet 命令行，按运行顺序排列。")) { path in
            Task { await model.saveScript(to: path) }
        }
    }
}

enum NormetAppInfo {
    static var shortVersion: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev" }
    static var buildNumber: String? { Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String }
    static var copyright: String? { Bundle.main.object(forInfoDictionaryKey: "NSHumanReadableCopyright") as? String }
}

@MainActor
enum NormetAbout {
    static func show(_ model: AppModel) {
        let lang = model.language
        let lines = [
            lang.text("Normalisation, source decomposition, synthetic control, and separable world-model diagnostics.", "归一化、排放因子分解、合成控制与可分离世界模型诊断工具。"),
            "", lang.text("Engine", "引擎") + ": normet " + (model.info?.version ?? lang.text("not connected", "未连接")), NormetAppInfo.copyright ?? "",
        ].filter { !$0.isEmpty }
        let credits = NSAttributedString(string: lines.joined(separator: "\n"),
            attributes: [.font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize), .foregroundColor: NSColor.secondaryLabelColor])
        var opts: [NSApplication.AboutPanelOptionKey: Any] = [.applicationName: "Normet", .applicationVersion: NormetAppInfo.shortVersion, .credits: credits]
        if let build = NormetAppInfo.buildNumber { opts[.version] = build }
        NSApp.orderFrontStandardAboutPanel(options: opts)
        NSApp.activate(ignoringOtherApps: true)
    }
}

@MainActor
func printKeyWindow(_ title: String) {
    guard let window = NSApp.keyWindow ?? NSApp.windows.first(where: { $0.isVisible }), let view = window.contentView else { return }
    let info = (NSPrintInfo.shared.copy() as? NSPrintInfo) ?? NSPrintInfo.shared
    info.horizontalPagination = .fit; info.verticalPagination = .automatic; info.isHorizontallyCentered = true; info.isVerticallyCentered = false
    let op = NSPrintOperation(view: view, printInfo: info)
    op.jobTitle = title; op.showsPrintPanel = true; op.showsProgressPanel = true; op.run()
}

@MainActor
enum JobNotice {
    static func callBack(_ line: String?) {
        guard let line, !line.isEmpty, !NSApp.isActive else { return }
        NSApp.requestUserAttention(.informationalRequest); NSSound.beep()
        let escaped = line.prefix(200).replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", "display notification \"\(escaped)\" with title \"Normet\""]
        p.standardOutput = FileHandle.nullDevice; p.standardError = FileHandle.nullDevice
        try? p.run()
    }
}

struct ShortcutRow: Identifiable, Sendable {
    let id = UUID(); let keys, en, zh: String
    static let all: [ShortcutRow] = [
        .init(keys: "⌘O", en: "Open a data table", zh: "打开数据表"),
        .init(keys: "⌘K", en: "Command palette: jump to any panel, action, or example", zh: "命令面板：快速搜索面板、操作或示例数据"),
        .init(keys: "⌘B", en: "Show or hide the left parameter rail", zh: "展开或收起左侧参数栏"),
        .init(keys: "⌘↩", en: "Run the active panel's primary step", zh: "运行当前面板的主操作"),
        .init(keys: "⌘[ / ⌘]", en: "Previous / next workflow step", zh: "切换上一步 / 下一步工作流"),
        .init(keys: "⌘.", en: "Cancel the running job", zh: "取消正在运行的任务"),
        .init(keys: "⌘1 … ⌘9", en: "Jump to core panels", zh: "跳转到核心面板"),
        .init(keys: "⌘R", en: "Train model", zh: "训练模型"),
        .init(keys: "⇧⌘R", en: "Normalise", zh: "归一化"),
        .init(keys: "⌥⌘A", en: "Show or hide the AI assistant", zh: "显示或隐藏 AI 助手"),
        .init(keys: "⇧⌘P", en: "Publication figure studio & export (PDF/SVG/EPS/TIFF/PNG)", zh: "出版级图件排版预览与导出（PDF/SVG/EPS/TIFF/PNG）"),
        .init(keys: "⌘P", en: "Print the panel on screen", zh: "打印当前面板"),
        .init(keys: "⌘S", en: "Save the session", zh: "保存会话"),
        .init(keys: "⌘E", en: "Export the current page's result as a copy", zh: "把当前页结果另存为副本"),
        .init(keys: "⌘0", en: "Reconnect to the engine", zh: "重新连接引擎"),
        .init(keys: "⇧⌘/", en: "Keyboard shortcuts", zh: "快捷键列表"),
        .init(keys: "⌘W", en: "Close window", zh: "关闭窗口"),
        .init(keys: "⌘Q", en: "Quit Normet", zh: "退出 Normet"),
    ]
}

@MainActor
struct ShortcutListView: View {
    let model: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(model.language.text("Keyboard shortcuts", "快捷键")).font(.title3.weight(.semibold))
            ScrollView {
                Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 8) {
                    ForEach(ShortcutRow.all) { row in
                        GridRow {
                            Text(row.keys).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                            Text(model.language == .chinese ? row.zh : row.en).font(.callout)
                        }
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
        }.padding(20).frame(width: 460, height: 390)
    }
}

@MainActor
enum NormetShortcutsWindow {
    private static var window: NSWindow?
    static func show(_ model: AppModel) {
        if let w = window { w.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true); return }
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 390), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        w.title = model.language.text("Keyboard shortcuts", "快捷键"); w.isReleasedWhenClosed = false
        w.contentView = NSHostingView(rootView: ShortcutListView(model: model))
        w.center(); w.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true); window = w
    }
}

@MainActor
struct NormetCommands: Commands {
    @Bindable var model: AppModel
    private var L: Language { model.language }

    private func radioBinding<T: Equatable>(_ value: T, get: @escaping () -> T, set: @escaping (T) -> Void) -> Binding<Bool> {
        Binding(get: { get() == value }, set: { if $0 { set(value) } })
    }

    var body: some Commands {
        CommandGroup(replacing: .appInfo) { Button(L.text("About Normet", "关于 Normet")) { NormetAbout.show(model) } }
        CommandGroup(replacing: .newItem) { Button(L.text("Open Table…", "打开数据表…")) { NormetFileActions.openDialog(model) }.keyboardShortcut("o", modifiers: .command) }
        CommandGroup(after: .newItem) {
            Button(L.text("Open Session…", "打开会话…")) { NormetFileActions.openSessionDialog(model) }
            Button(L.text("Reopen Last Session", "重新打开上次会话")) { Task { await model.reopenLastSession() } }.disabled(!model.hasLastSession)
        }
        CommandGroup(replacing: .saveItem) {
            Button(L.text("Save Session…", "保存会话…")) { NormetFileActions.saveSessionDialog(model) }.keyboardShortcut("s", modifiers: .command)
            Button(L.text("Save as Script…", "保存为脚本…")) { NormetFileActions.saveScriptDialog(model) }
            Divider()
            Button(L.text("Export Current Result…", "导出当前结果…")) { NormetFileActions.exportResultDialog(model) }.keyboardShortcut("e", modifiers: .command).disabled(model.currentResultPath == nil)
            Button(L.text("Export the Working Table…", "导出工作表格…")) { NormetFileActions.exportTableDialog(model) }.disabled(model.tablePath == nil)
        }
        CommandGroup(replacing: .printItem) {
            Button(L.text("Publication Figure…", "出版级图件排版…")) {
                model.openPrintFigure()
            }
            .keyboardShortcut("p", modifiers: [.command, .shift])
            .disabled(model.availableFigureKinds.isEmpty)
            Divider()
            Button(L.text("Print…", "打印…")) { printKeyWindow("Normet") }.keyboardShortcut("p", modifiers: .command)
        }
        CommandGroup(after: .sidebar) {
            Toggle(L.text("Parameter rail", "参数栏"), isOn: $model.showControlsRail).keyboardShortcut("b", modifiers: .command)
            Toggle(L.text("AI assistant", "AI 助手"), isOn: $model.showAssistant).keyboardShortcut("a", modifiers: [.command, .option])
            Button(L.text("Ask AI about this panel", "就此面板询问 AI")) { model.askAssistant(model.contextualAssistantPrompt()) }.keyboardShortcut("a", modifiers: [.command, .shift])
            Button(L.text("New AI chat", "新建 AI 对话")) { model.assistantChat.newChat(model) }
            Divider()
            ForEach(AppearanceChoice.allCases) { c in Toggle(c.title(L), isOn: radioBinding(c, get: { model.appearance }, set: { model.appearance = $0 })) }
        }
        CommandMenu(L.text("Workflow", "工作流")) {
            ForEach(Panel.allCases.filter { $0 != .assistant }) { panelMenuItem($0) }
            Divider()
            Button(L.text("Previous step", "上一步")) { model.stepWorkflow(by: -1) }.keyboardShortcut("[", modifiers: .command)
            Button(L.text("Next step", "下一步")) { model.stepWorkflow(by: 1) }.keyboardShortcut("]", modifiers: .command)
            Button(L.text("Command Palette…", "命令面板…")) { model.showPalette = true }.keyboardShortcut("k", modifiers: .command)
            Divider()
            Button(model.currentPanelRunInfo?.title ?? L.text("Run active step", "运行当前步骤")) {
                Task { await model.runCurrentPanel() }
            }
            .keyboardShortcut(.return, modifiers: .command)
            .disabled(!(model.currentPanelRunInfo?.enabled ?? false))
            Button(L.text("Cancel running job", "取消当前任务")) { Task { await model.cancelJob() } }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!model.busy)
            Divider()
            Button(L.text("Train model", "训练模型")) { endEditing(); Task { await model.runTrain() } }.keyboardShortcut("r", modifiers: .command).disabled(!model.canFit)
            Button(L.text("Normalise", "归一化")) { endEditing(); Task { await model.runNormalise() } }.keyboardShortcut("r", modifiers: [.command, .shift]).disabled(!model.canNormalise)
            Button(L.text("Decompose", "因子分解")) { Task { await model.runDecompose() } }.disabled(!model.canDecompose)
            Button(L.text("Find events", "识别异常事件")) { Task { await model.runEvents() } }
            Button(L.text("Write the Methods paragraph", "生成方法学段落")) { Task { await model.buildMethods() } }
            Divider()
            Menu(L.text("Language", "语言")) {
                ForEach(LanguageChoice.allCases) { c in Toggle(c.title(L), isOn: radioBinding(c, get: { model.languageChoice }, set: { model.languageChoice = $0 })) }
            }
            Divider()
            Button(L.text("Reconnect to the Engine", "重新连接引擎")) { Task { await model.connect() } }.keyboardShortcut("0", modifiers: .command)
        }
        CommandGroup(replacing: .help) {
            Button(L.text("User Manual", "用户手册")) { model.openManual() }.keyboardShortcut("?", modifiers: .command)
            Button(L.text("Keyboard Shortcuts…", "快捷键列表…")) { NormetShortcutsWindow.show(model) }.keyboardShortcut("/", modifiers: [.command, .shift])
        }
    }

    @ViewBuilder private func panelMenuItem(_ panel: Panel) -> some View {
        let toggle = Toggle(panel.title(L), isOn: radioBinding(panel, get: { model.panel }, set: { model.panel = $0 }))
        if let num = panel.shortcutNumber { toggle.keyboardShortcut(KeyEquivalent(Character("\(num)")), modifiers: .command) }
        else { toggle }
    }
}

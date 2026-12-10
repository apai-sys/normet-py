import AppKit
import Foundation
import SwiftUI

/// Launch flags: optional panel, data path/example, offscreen snapshot folder, or `--selftest`.
struct LaunchOptions: Sendable, Equatable {
    var panel: Panel?
    var open, example, snapshot, appearance: String?
    var language: Language?
    var assistant = false, assistantDemo = false, liveRoot = false
    var decomposition, result, engine, decomposeMethod, session: String?
    var snapshotSize: CGSize?
    var selftest = false
    var selftestRepo: String?

    init(arguments: [String] = CommandLine.arguments) {
        var i = 1
        while i < arguments.count {
            let f = arguments[i], v = i + 1 < arguments.count ? arguments[i + 1] : nil
            switch f {
            case "--panel": if let v { panel = Panel(rawValue: v) }; i += 2
            case "--open": open = v; i += 2
            case "--example": example = v; i += 2
            case "--snapshot": snapshot = v; i += 2
            case "--appearance": appearance = v; i += 2
            case "--language": if let v { language = Language(rawValue: v) }; i += 2
            case "--assistant": assistant = true; i += 1
            case "--assistant-demo": assistantDemo = true; assistant = true; i += 1
            case "--live-root": liveRoot = true; i += 1
            case "--decomposition": decomposition = v; i += 2
            case "--result": result = v; i += 2
            case "--engine": engine = v; i += 2
            case "--decompose-method": decomposeMethod = v; i += 2
            case "--session": session = v; i += 2
            case "--snapshot-size":
                if let p = v?.split(separator: "x").compactMap({ Double($0) }), p.count == 2 {
                    snapshotSize = CGSize(width: p[0], height: p[1])
                }
                i += 2
            case "--selftest":
                selftest = true
                if let v, !v.hasPrefix("--") { selftestRepo = v; i += 2 } else { i += 1 }
            default: i += 1
            }
        }
    }
}

/// Renders every panel offscreen via an NSWindow + `cacheDisplay`.
@MainActor
enum Snapshot {
    static let size = CGSize(width: 1180, height: 780)
    static let assistantWidth: CGFloat = 380

    @MainActor
    static func launch(_ model: AppModel, _ options: LaunchOptions) async -> Int? {
        let log = URL(fileURLWithPath: NSHomeDirectory() + "/.normet/native-launch.log")
        func note(_ text: String) {
            let line = text + "\n"
            if let h = try? FileHandle(forWritingTo: log) {
                h.seekToEndOfFile(); h.write(Data(line.utf8)); try? h.close()
            } else { try? line.write(to: log, atomically: true, encoding: .utf8) }
        }
        note("launch options=\(String(describing: options))")
        if let lang = options.language { model.languageChoice = lang == .chinese ? .chinese : .english }
        if let app = options.appearance { NSApp.appearance = NSAppearance(named: app == "dark" ? .darkAqua : .aqua) }
        await model.connect()
        note("connected info=\(model.info?.version ?? "-") error=\(model.errorText ?? "-")")
        if let path = options.session {
            await model.loadSession(from: path)
            note("session loaded table=\(model.tablePath ?? "-") error=\(model.errorText ?? "-")")
        } else if let ex = options.example {
            await model.load(example: ex)
            note("loaded example rows=\(model.table?.rows ?? -1) error=\(model.errorText ?? "-")")
        } else if options.assistantDemo, let first = model.examples.first {
            await model.load(example: first.key)
            note("demo example rows=\(model.table?.rows ?? -1) error=\(model.errorText ?? "-")")
        } else if let path = options.open {
            await model.load(path: path)
        }
        if let engine = options.engine { model.normaliseEngine = engine }
        if let method = options.decomposeMethod { model.decomposeMethod = method }
        if let path = options.decomposition { await model.readDecomposition(path) }
        guard let folder = options.snapshot else {
            if let panel = options.panel { model.panel = panel }
            return nil
        }
        if !options.liveRoot, model.table == nil, let first = model.examples.first { await model.load(example: first.key) }
        if let path = options.result { await model.readResult(path) }
        if let path = options.decomposition { await model.readDecomposition(path) }
        await model.refreshJobs()
        if options.assistantDemo { seedAssistantDemo(model) }
        model.showAssistant = options.assistant
        if options.liveRoot {
            if !options.assistantDemo { await model.assistantChat.loadProviders(model) }
            return await writeLiveRoot(model, to: folder, size: options.snapshotSize ?? CGSize(width: 1320, height: 900))
        }
        return writeAll(model, to: folder, size: options.snapshotSize ?? size, assistantDemo: options.assistantDemo)
    }

    static func seedAssistantDemo(_ model: AppModel) {
        let chat = model.assistantChat, L = model.language
        chat.newChat()
        let provider = AssistantProvider(
            id: "cli:claude-code", label: "Claude Code", kind: "cli",
            models: [AssistantModel(name: "cli:claude-code:sonnet", label: "Sonnet", efforts: ["low", "medium", "high"])],
            keySet: true)
        chat.providers = [provider]; chat.select(provider); chat.effort = "medium"; chat.arbiter = true
        if model.target.isEmpty, let table = model.table {
            model.target = table.columns.first { $0.lowercased() == "pm2.5" } ?? table.targetFields.first?.name ?? table.columns.last ?? "PM2.5"
        }
        let target = model.target.isEmpty ? "PM2.5" : model.target
        let question = L.text("Inspect the table and propose a target and predictors.", "查看表格并推荐目标与预测变量。")
        var user = ChatMessage(role: .user, text: question); user.steps = []
        var answer = ChatMessage(role: .assistant)
        answer.reasoning = L.text(
            "The table has full coverage on PM2.5, so the target is not in question. I will rank the predictors by their gain and keep those that carry the diurnal and weekly rhythm without collinearity.",
            "PM2.5 覆盖完整，因此目标变量没有疑问。接下来按增益对预测变量排序，保留能携带日变化与周节律且彼此不共线的项。")
        answer.stepItems = [
            AssistantStep(id: "demo-inspect", name: "inspect_data", args: "table",
                          output: "12,480 rows · 23 columns · 2023-01-01 → 2024-06-30\nPM2.5 · PM10 · NO2 · O3 · temperature · relative_humidity · wind_speed · weekday · hour", completed: true),
            AssistantStep(id: "demo-propose", name: "propose_setup", args: "target=\(target), predictors=5", output: "proposal accepted", completed: true),
        ]
        let tableBlock = L.text(
            "| block | predictors | share |\n|---|---|---:|\n| meteorology | temperature, RH, wind | 0.58 |\n| calendar | weekday, hour | 0.13 |",
            "| 组成 | 预测变量 | 贡献 |\n|---|---|---:|\n| 气象 | temperature、RH、wind | 0.58 |\n| 日历 | weekday、hour | 0.13 |")
        let reply = L.text(
            "`inspect_data` reads 12,480 hourly rows over 18 months; `\(target)` is the only target with full coverage. The meteorological variables carry the diurnal and seasonal signal, and the calendar terms take what is left:\n\n\(tableBlock)\n\nTogether $R^2 = 0.71$, and wind speed is the strongest single term ($\\to$ 0.24 of the gain). The set-up below keeps five predictors: three meteorological, two calendrical.",
            "`inspect_data` 读到 12,480 条小时记录，覆盖 18 个月；`\(target)` 是唯一覆盖完整的目标。气象变量携带日变化与季节信号，日历项承接其余部分：\n\n\(tableBlock)\n\n合计 $R^2 = 0.71$，风速是最强的单项（$\\to$ 贡献 0.24 的增益）。下面的设置保留五个预测变量：三个气象、两个日历。")
        answer.rawText = reply; answer.text = reply
        answer.proposals = [AssistantProposal(
            factors: 5, target: target, predictors: ["temperature", "relative_humidity", "wind_speed", "weekday", "hour"],
            confidence: L.text("high", "高"),
            reasons: L.text("Meteorology explains most of the variance; `weekday` and `hour` take the traffic rhythm. All five columns are complete.",
                            "气象解释了大部分方差；`weekday` 与 `hour` 承接交通节律。五列均完整。"),
            changeIf: L.text("wind_speed missing more than 5 % of rows, or a target gap over 10 %.",
                             "wind_speed 缺失超过 5 % 的行，或目标缺口超过 10 %。"),
            bend: nil, bendSummary: nil, carriedOut: false)]
        answer.figures = [AssistantFigure(kind: "partial_dependence", title: L.text("wind_speed partial dependence", "wind_speed 部分依赖"), dataURL: demoFigurePNG(), path: nil)]
        answer.claimAudit = AssistantClaimAudit(status: "verified", checked: 3, matched: 3, flagged: [],
                                                summary: L.text("3/3 metrics verified against inspect_data", "3/3 项指标已与 inspect_data 引擎输出核验"))
        answer.notes = [L.text("Readings are summaries; the raw tables stay on this machine.", "读数均为摘要；原始数据表保留在本机。")]
        answer.saves = [AssistantSave(items: ["report", "results", "script", "session"],
                                      reasons: L.text("Keeps the fit, its tables and the command that made it in one folder.", "把拟合、结果表与生成它的命令保存在同一个文件夹。"),
                                      results: model.normalisedPath ?? model.runArchive ?? "")]
        let ds = (model.table?.source as NSString?)?.lastPathComponent ?? "", now = Date().timeIntervalSince1970
        chat.messages = [user, answer]
        chat.savedSessions = [
            AssistantHistorySummary(id: chat.archiveID, title: question, createdAt: now - 3600, updatedAt: now,
                                    provider: "cli:claude-code", model: "cli:claude-code:sonnet", dataset: ds,
                                    results: model.normalisedPath ?? "", messageCount: 2, usageIn: 1_840, usageOut: 312),
            AssistantHistorySummary(id: "demo-earlier", title: L.text("Normalise the record with this model.", "用这个模型归一化整段记录。"),
                                    createdAt: now - 86_400, updatedAt: now - 86_400, provider: "cli:claude-code",
                                    model: "cli:claude-code:sonnet", dataset: ds, results: "", messageCount: 6, usageIn: 3_120, usageOut: 780),
        ]
        chat.usageIn = 1_840; chat.usageOut = 312
        chat.modelSuggestion = L.text("Train this set-up and read the fit.", "用这套设置训练，并解读拟合结果。")
        model.showAssistant = true
    }

    static func demoFigurePNG() -> String {
        let size = NSSize(width: 420, height: 180)
        let image = NSImage(size: size)
        image.lockFocus()
        NSColor.white.setFill(); NSRect(origin: .zero, size: size).fill()
        let grid = NSBezierPath()
        for i in 0...4 {
            let y = 20 + CGFloat(i) * 32
            grid.move(to: NSPoint(x: 28, y: y)); grid.line(to: NSPoint(x: size.width - 12, y: y))
        }
        NSColor(calibratedWhite: 0.88, alpha: 1).setStroke(); grid.lineWidth = 0.7; grid.stroke()
        let curve = NSBezierPath(); curve.move(to: NSPoint(x: 28, y: 40))
        for i in 0...60 {
            let x = 28 + CGFloat(i) / 60 * (size.width - 40)
            let y = 95 + sin(CGFloat(i) / 60 * .pi * 2.2) * 38 - CGFloat(i) * 0.25
            curve.line(to: NSPoint(x: x, y: y))
        }
        NSColor(calibratedRed: 0.0, green: 0.45, blue: 0.70, alpha: 1).setStroke()
        curve.lineWidth = 2; curve.stroke()
        image.unlockFocus()
        guard let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { return "" }
        return "data:image/png;base64," + png.base64EncodedString()
    }

    static func writeAll(
        _ model: AppModel, to folder: String, size canvasSize: CGSize = Snapshot.size,
        assistantDemo: Bool = false
    ) -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var written = 0
        func save(_ view: some View, _ size: CGSize, _ name: String) {
            if let png = renderPNG(view, size: size) { try? png.write(to: url.appendingPathComponent(name)); written += 1 }
        }
        for (index, panel) in Panel.allCases.enumerated() {
            model.panel = panel
            var canvas = canvasSize
            if model.showAssistant && panel != .assistant { canvas.width += assistantWidth }
            let view = WindowCanvas(model: model).frame(width: canvas.width, height: canvas.height)
                .background(Theme.canvas).foregroundStyle(Theme.text).tint(Theme.accent)
                .environment(\.controlActiveState, .key)
            save(view, canvas, String(format: "%02d_%@.png", index, panel.rawValue))
        }
        save(CommandPalette(model: model), CGSize(width: 560, height: 440), "97_palette.png")
        save(CommandPalette(model: model, query: "export"), CGSize(width: 560, height: 440), "96_palette_export.png")
        if assistantDemo {
            save(AssistantHistoryPopover(chat: model.assistantChat, onRestore: {}).environment(model).padding(12).background(Theme.canvas),
                 CGSize(width: 400, height: 460), "98_assistant_history.png")
            save(AssistantContextPopover(chat: model.assistantChat).environment(model).padding(12).background(Theme.canvas),
                 CGSize(width: 370, height: 380), "99_assistant_context.png")
        }
        return written
    }

    static func writeLiveRoot(_ model: AppModel, to folder: String, size: CGSize) async -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        let panels: [Panel] = [.overview, .data, .model, .normalise, .decompose, .scm, .report, .settings]
        let rect = NSRect(origin: .zero, size: size)
        let window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.appearance = NSApp.appearance
        window.toolbarStyle = .unified
        window.titleVisibility = .visible
        let root = RootView(model: model)
            .frame(width: size.width, height: size.height)
            .environment(\.controlActiveState, .key)
        let host = NSHostingView(rootView: root)
        host.frame = rect
        window.contentView = host
        window.orderBack(nil)
        var written = 0
        for (idx, panel) in panels.enumerated() {
            model.panel = panel
            window.layoutIfNeeded()
            host.layoutSubtreeIfNeeded()
            try? await Task.sleep(for: .milliseconds(450))
            window.layoutIfNeeded()
            host.layoutSubtreeIfNeeded()
            let target = window.contentView?.superview ?? host
            if let rep = target.bitmapImageRepForCachingDisplay(in: target.bounds) {
                target.cacheDisplay(in: target.bounds, to: rep)
                if let png = rep.representation(using: .png, properties: [:]) {
                    let name = String(format: "%02d_%@.png", idx, panel.rawValue)
                    try? png.write(to: url.appendingPathComponent(name))
                    written += 1
                }
            }
        }
        window.close()
        // Also capture the live PrintFigureView studio proof sheet when a figure kind is available.
        if let firstKind = model.availableFigureKinds.first {
            let pRect = NSRect(origin: .zero, size: CGSize(width: 1120, height: 760))
            let pWin = NSWindow(contentRect: pRect, styleMask: [.titled, .closable], backing: .buffered, defer: false)
            pWin.isReleasedWhenClosed = false
            pWin.appearance = NSApp.appearance
            let pView = PrintFigureView(model: model, initialKind: firstKind)
                .environment(\.controlActiveState, .key)
            let pHost = NSHostingView(rootView: pView)
            pHost.frame = pRect
            pWin.contentView = pHost
            pWin.orderBack(nil)
            // Let .task load presets and render the first matplotlib print proof via the live bridge.
            for _ in 0..<24 {
                try? await Task.sleep(for: .milliseconds(150))
                pWin.layoutIfNeeded()
                pHost.layoutSubtreeIfNeeded()
            }
            if let target = pWin.contentView,
               let rep = target.bitmapImageRepForCachingDisplay(in: target.bounds) {
                target.cacheDisplay(in: target.bounds, to: rep)
                if let png = rep.representation(using: .png, properties: [:]) {
                    try? png.write(to: url.appendingPathComponent("95_print_figure.png"))
                    written += 1
                }
            }
            pWin.close()
        }
        return written
    }

    private static func renderPNG(_ view: some View, size: CGSize) -> Data? {
        let rect = NSRect(origin: .zero, size: size)
        let window = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.appearance = NSApp.appearance
        let host = NSHostingView(rootView: view); host.frame = rect; window.contentView = host
        window.layoutIfNeeded(); host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.35))
        guard let target = window.contentView,
              let rep = target.bitmapImageRepForCachingDisplay(in: target.bounds) else { return nil }
        target.cacheDisplay(in: target.bounds, to: rep)
        return rep.representation(using: .png, properties: [:])
    }
}

@MainActor
enum SnapshotHeadless {
    private static let delegate = Delegate()
    static func run() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular); app.delegate = delegate; app.run()
    }
    private final class Delegate: NSObject, NSApplicationDelegate {
        func applicationDidFinishLaunching(_ notification: Notification) {
            Task { @MainActor in
                let model = AppModel(); _ = model.beginLaunch(); let options = LaunchOptions()
                let written = await Snapshot.launch(model, options) ?? 0
                print("wrote \(written) panels to \(options.snapshot ?? "")"); exit(0)
            }
        }
    }
}

struct WindowCanvas: View {
    @Bindable var model: AppModel
    var body: some View {
        let panel = model.panel ?? .overview
        HStack(spacing: 0) {
            Sidebar(model: model).frame(width: 208)
            Divider()
            VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(panel.title(model.language)).font(.headline)
                    if let table = model.table {
                        Text((table.source as NSString).lastPathComponent).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, Theme.pagePadding)
                .frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
                .background(Theme.sidebar)
                Rule()
                DetailColumn(model: model)
            }
            if model.showAssistant, panel != .assistant {
                Divider()
                AssistantView(model: model).frame(width: Snapshot.assistantWidth)
            }
        }
    }
}

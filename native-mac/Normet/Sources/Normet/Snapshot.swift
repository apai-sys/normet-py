import AppKit
import Foundation
import SwiftUI

/// Launch flags: optional panel, data path/example, offscreen snapshot folder, or `--selftest`.
struct LaunchOptions: Sendable, Equatable {
    var panel: Panel?
    var open: String?
    var example: String?
    var snapshot: String?
    /// `--appearance light|dark` and `--language en|zh`.
    var appearance: String?
    var language: Language?
    /// `--assistant`: draw the assistant's column in the offscreen render.
    var assistant = false
    /// `--assistant-demo`: seed a realistic transcript before the render.
    var assistantDemo = false
    /// `--decomposition PATH`: a result to draw on the Decompose page.
    var decomposition: String?
    /// `--result PATH`: a normalised result to draw on Normalise, Trend, Events and Rolling.
    var result: String?
    /// `--engine standard|mc|dml|ox|regime`: the Normalise method the render shows.
    var engine: String?
    /// `--decompose-method emission|meteorology`: the split the Decompose page shows.
    var decomposeMethod: String?
    /// `--session PATH`: open a saved session before rendering or showing the window.
    var session: String?
    /// `--snapshot-size 1180x1400`: a render tall enough for a long page.
    var snapshotSize: CGSize?
    var selftest = false
    var selftestRepo: String?

    init(arguments: [String] = CommandLine.arguments) {
        var index = 1
        while index < arguments.count {
            let flag = arguments[index]
            let value = index + 1 < arguments.count ? arguments[index + 1] : nil
            switch flag {
            case "--panel":
                if let value { panel = Panel(rawValue: value) }
                index += 2
            case "--open":
                open = value
                index += 2
            case "--example":
                example = value
                index += 2
            case "--snapshot":
                snapshot = value
                index += 2
            case "--appearance":
                appearance = value
                index += 2
            case "--language":
                if let value { language = Language(rawValue: value) }
                index += 2
            case "--assistant":
                assistant = true
                index += 1
            case "--assistant-demo":
                assistantDemo = true
                assistant = true
                index += 1
            case "--decomposition":
                decomposition = value
                index += 2
            case "--result":
                result = value
                index += 2
            case "--engine":
                engine = value
                index += 2
            case "--decompose-method":
                decomposeMethod = value
                index += 2
            case "--session":
                session = value
                index += 2
            case "--snapshot-size":
                if let parts = value?.split(separator: "x").compactMap({ Double($0) }),
                    parts.count == 2
                {
                    snapshotSize = CGSize(width: parts[0], height: parts[1])
                }
                index += 2
            case "--selftest":
                selftest = true
                if let value, !value.hasPrefix("--") {
                    selftestRepo = value
                    index += 2
                } else {
                    index += 1
                }
            default:
                index += 1
            }
        }
    }
}

/// Draws every panel offscreen via an NSWindow + `cacheDisplay` so AppKit-backed controls
/// (`Table`, `Slider`, buttons) render cleanly instead of placeholders.
@MainActor
enum Snapshot {
    static let size = CGSize(width: 1180, height: 780)
    static let assistantWidth: CGFloat = 380

    /// Connect, open what the launch named, and, where a snapshot folder was given,
    /// draw every panel and return how many were written. A live window gets nil.
    ///
    /// Both paths run this: the WindowGroup's task, and `SnapshotHeadless`, which
    /// a `--snapshot` launch takes so the render does not depend on a window that a
    /// bare `swift run` binary may never be given.
    @MainActor
    static func launch(_ model: AppModel, _ options: LaunchOptions) async -> Int? {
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
        } else if options.assistantDemo, let first = model.examples.first {
            await model.load(example: first.key)
            note("demo example rows=\(model.table?.rows ?? -1) error=\(model.errorText ?? "-")")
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
            return nil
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
        if options.assistantDemo {
            seedAssistantDemo(model)
        }
        model.showAssistant = options.assistant
        return writeAll(model, to: folder, size: options.snapshotSize ?? size)
    }

    /// A transcript a snapshot can read: the four header rows, an answer's tool
    /// steps and Markdown table with math, a recommended set-up, a save offer, the
    /// usage line and the next-prompt suggestion, in the window's language.
    static func seedAssistantDemo(_ model: AppModel) {
        let chat = model.assistantChat
        chat.newChat()
        let provider = AssistantProvider(
            id: "cli:claude-code", label: "Claude Code", kind: "cli",
            models: [AssistantModel(
                name: "cli:claude-code:sonnet", label: "Sonnet",
                efforts: ["low", "medium", "high"])],
            keySet: true)
        chat.providers = [provider]
        chat.select(provider)
        chat.effort = "medium"
        chat.arbiter = true

        if model.target.isEmpty, let table = model.table {
            model.target = table.columns.first { $0.lowercased() == "pm2.5" }
                ?? table.targetFields.first?.name
                ?? table.columns.last ?? "PM2.5"
        }
        let target = model.target.isEmpty ? "PM2.5" : model.target

        let question = model.language.text(
            "Inspect the table and propose a target and predictors.",
            "查看表格并推荐目标与预测变量。")
        var user = ChatMessage(role: .user, text: question)
        user.steps = []

        var answer = ChatMessage(role: .assistant)
        answer.stepItems = [
            AssistantStep(
                id: "demo-inspect", name: "inspect_data", args: "table",
                output: "12,480 rows · 23 columns · 2023-01-01 → 2024-06-30\n"
                    + "PM2.5 · PM10 · NO2 · O3 · temperature · relative_humidity · "
                    + "wind_speed · weekday · hour",
                completed: true),
            AssistantStep(
                id: "demo-propose", name: "propose_setup",
                args: "target=\(target), predictors=5",
                output: "proposal accepted", completed: true),
        ]

        let tableBlock = model.language.text(
            "| block | predictors | share |\n"
                + "|---|---|---:|\n"
                + "| meteorology | temperature, RH, wind | 0.58 |\n"
                + "| calendar | weekday, hour | 0.13 |",
            "| 组成 | 预测变量 | 贡献 |\n"
                + "|---|---|---:|\n"
                + "| 气象 | temperature、RH、wind | 0.58 |\n"
                + "| 日历 | weekday、hour | 0.13 |")
        let reply = model.language.text(
            "`inspect_data` reads 12,480 hourly rows over 18 months; `\(target)` is "
                + "the only target with full coverage. The meteorological variables carry "
                + "the diurnal and seasonal signal, and the calendar terms take what is left:\n\n"
                + tableBlock + "\n\nTogether $R^2 = 0.71$, and wind speed is the "
                + "strongest single term ($\\to$ 0.24 of the gain). The set-up below keeps "
                + "five predictors: three meteorological, two calendrical.",
            "`inspect_data` 读到 12,480 条小时记录，覆盖 18 个月；`\(target)` 是唯一"
                + "覆盖完整的目标。气象变量携带日变化与季节信号，日历项承接其余部分：\n\n"
                + tableBlock + "\n\n合计 $R^2 = 0.71$，风速是最强的单项（$\\to$ 贡献 0.24 的"
                + "增益）。下面的设置保留五个预测变量：三个气象、两个日历。")
        answer.rawText = reply
        answer.text = reply
        answer.proposals = [AssistantProposal(
            factors: 5,
            target: target,
            predictors: ["temperature", "relative_humidity", "wind_speed",
                         "weekday", "hour"],
            confidence: model.language.text("high", "高"),
            reasons: model.language.text(
                "Meteorology explains most of the variance; `weekday` and `hour` take "
                    + "the traffic rhythm. All five columns are complete.",
                "气象解释了大部分方差；`weekday` 与 `hour` 承接交通节律。五列均完整。"),
            changeIf: model.language.text(
                "wind_speed missing more than 5 % of rows, or a target gap over 10 %.",
                "wind_speed 缺失超过 5 % 的行，或目标缺口超过 10 %。"),
            bend: nil,
            bendSummary: nil,
            carriedOut: false)]
        answer.saves = [AssistantSave(
            items: ["report", "results", "script", "session"],
            reasons: model.language.text(
                "Keeps the fit, its tables and the command that made it in one folder.",
                "把拟合、结果表与生成它的命令保存在同一个文件夹。"),
            results: model.normalisedPath ?? model.runArchive ?? "")]

        chat.messages = [user, answer]
        chat.usageIn = 1_840
        chat.usageOut = 312
        chat.modelSuggestion = model.language.text(
            "Train this set-up and read the fit.",
            "用这套设置训练，并解读拟合结果。")
        model.showAssistant = true
    }

    static func writeAll(
        _ model: AppModel, to folder: String, size canvasSize: CGSize = Snapshot.size
    ) -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var written = 0
        for (index, panel) in Panel.allCases.enumerated() {
            model.panel = panel
            // The assistant page and the assistant column are one conversation: beside
            // the column the page would draw it twice, so the page keeps the window's
            // own width and the column is left off.
            let withColumn = model.showAssistant && panel != .assistant
            var canvas = canvasSize
            if withColumn { canvas.width += assistantWidth }
            let view = WindowCanvas(model: model)
                .frame(width: canvas.width, height: canvas.height)
                .background(Theme.canvas)
                .foregroundStyle(Theme.text)
                .tint(Theme.accent)
                // Draw controls as the key window does, not greyed out.
                .environment(\.controlActiveState, .key)
            guard let png = renderPNG(view, size: canvas) else { continue }
            let name = String(format: "%02d_%@.png", index, panel.rawValue)
            try? png.write(to: url.appendingPathComponent(name))
            written += 1
        }
        return written
    }

    private static func renderPNG(_ view: some View, size: CGSize) -> Data? {
        let rect = NSRect(origin: .zero, size: size)
        let window = NSWindow(
            contentRect: rect,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.appearance = NSApp.appearance
        let host = NSHostingView(rootView: view)
        host.frame = rect
        window.contentView = host
        window.layoutIfNeeded()
        host.layoutSubtreeIfNeeded()
        // Long enough for a `Table`, a chart and a view's own `.task` to settle.
        RunLoop.main.run(until: Date().addingTimeInterval(0.35))
        guard let targetView = window.contentView,
            let rep = targetView.bitmapImageRepForCachingDisplay(in: targetView.bounds)
        else { return nil }
        targetView.cacheDisplay(in: targetView.bounds, to: rep)
        return rep.representation(using: .png, properties: [:])
    }
}

/// The `--snapshot` launch, without a WindowGroup: AppKit's own run loop drives
/// `Snapshot.launch`, and the process exits when every panel is drawn.
@MainActor
enum SnapshotHeadless {
    private static let delegate = Delegate()

    static func run() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        app.run()
    }

    private final class Delegate: NSObject, NSApplicationDelegate {
        func applicationDidFinishLaunching(_ notification: Notification) {
            Task { @MainActor in
                let model = AppModel()
                _ = model.beginLaunch()
                let options = LaunchOptions()
                let written = await Snapshot.launch(model, options) ?? 0
                print("wrote \(written) panels to \(options.snapshot ?? "")")
                exit(0)
            }
        }
    }
}

/// The window's three columns without the window, so a snapshot reads as the app does.
struct WindowCanvas: View {
    @Bindable var model: AppModel

    var body: some View {
        let panel = model.panel ?? .overview
        HStack(spacing: 0) {
            Sidebar(model: model)
                .frame(width: 230)
            Divider()
            VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(panel.title(model.language)).font(.headline)
                    if let table = model.table {
                        Text((table.source as NSString).lastPathComponent)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, Theme.pagePadding)
                .frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
                .background(Theme.card)
                Rule()
                DetailColumn(model: model)
            }
            if model.showAssistant, panel != .assistant {
                Divider()
                AssistantView(model: model)
                    .frame(width: Snapshot.assistantWidth)
            }
        }
    }
}

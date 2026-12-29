import SwiftUI

/// One entry in the ⌘K command palette, holding English and Chinese titles for bilingual search.
struct PaletteCommand: Identifiable {
    let id, title, altTitle, detail, altDetail, shortcut, symbol: String
    let enabled: Bool
    let run: @MainActor (AppModel) -> Void

    init(id: String, title: String, altTitle: String = "", detail: String = "", altDetail: String = "",
         shortcut: String = "", symbol: String = "arrow.right", enabled: Bool = true,
         run: @escaping @MainActor (AppModel) -> Void) {
        self.id = id; self.title = title; self.altTitle = altTitle; self.detail = detail; self.altDetail = altDetail
        self.shortcut = shortcut; self.symbol = symbol; self.enabled = enabled; self.run = run
    }
}

/// View-free ranking: tier 0 = title prefix, tier 1 = all words in title, tier 2 = all words in title + detail.
enum PaletteSearch {
    static func matches(_ commands: [PaletteCommand], query: String) -> [PaletteCommand] {
        let words = query.lowercased().split(separator: " ").map(String.init)
        guard !words.isEmpty else { return commands }
        let whole = words.joined(separator: " ")
        return commands.enumerated().compactMap { order, cmd -> (Int, Int, PaletteCommand)? in
            let titles = [cmd.title.lowercased(), cmd.altTitle.lowercased()].filter { !$0.isEmpty }
            let joinedTitle = titles.joined(separator: " ")
            let joinedAll = [joinedTitle, cmd.detail.lowercased(), cmd.altDetail.lowercased()].joined(separator: " ")
            guard words.allSatisfy({ joinedAll.contains($0) }) else { return nil }
            let rank = titles.contains(where: { $0.hasPrefix(whole) }) ? 0 : (words.allSatisfy({ joinedTitle.contains($0) }) ? 1 : 2)
            return (rank, order, cmd)
        }.sorted { ($0.0, $0.1) < ($1.0, $1.1) }.map(\.2)
    }
}

/// Panels, actions, and bundled examples surfaced by ⌘K.
@MainActor
enum PaletteCatalog {
    static func commands(_ model: AppModel) -> [PaletteCommand] {
        let L = model.language
        func act(_ id: String, _ en: String, _ zh: String, detail: String? = nil, shortcut: String = "",
                 symbol: String, enabled: Bool = true, run: @escaping @MainActor (AppModel) -> Void) -> PaletteCommand {
            PaletteCommand(id: id, title: L.text(en, zh), altTitle: "\(en) \(zh)",
                           detail: detail ?? L.text("Action", "操作"), altDetail: "Action 操作",
                           shortcut: shortcut, symbol: symbol, enabled: enabled, run: run)
        }

        var all: [PaletteCommand] = Panel.allCases.map { p in
            let zh = L == .chinese
            return PaletteCommand(
                id: "panel-\(p.rawValue)", title: p.title(L), altTitle: p.title(zh ? .english : .chinese),
                detail: p.group.title(L), altDetail: p.group.title(zh ? .english : .chinese),
                shortcut: p.shortcutNumber.map { "⌘\($0)" } ?? "", symbol: p.symbol,
                run: { if p == .assistant { $0.showAssistant = true } else { $0.panel = p } })
        }

        all += [
            act("act-assistant", "Toggle AI assistant", "显示/隐藏 AI 助手", shortcut: "⌥⌘A", symbol: "sparkles") { $0.showAssistant.toggle() },
            act("act-ask-ai", "Ask AI about this panel", "就此面板询问 AI", shortcut: "⇧⌘A", symbol: "sparkles") { $0.askAssistant($0.contextualAssistantPrompt()) },
            act("act-ask-new", "New AI chat", "新建 AI 对话", symbol: "square.and.pencil") { $0.assistantChat.newChat($0) },
            act("act-open", "Open Table…", "打开数据表…", detail: "CSV / Excel / Parquet", shortcut: "⌘O", symbol: "folder") { m in
                Task { @MainActor in try? await Task.sleep(for: .milliseconds(120)); NormetFileActions.openDialog(m) }
            },
            act("act-train", "Train model", "训练模型", detail: "train", shortcut: "⌘R", symbol: "play.fill", enabled: model.canFit) { m in
                m.panel = .model; Task { await m.runTrain() }
            },
            act("act-normalise", "Normalise", "归一化", detail: "normalise", shortcut: "⇧⌘R", symbol: "play.fill", enabled: model.canNormalise) { m in
                m.panel = .normalise; Task { await m.runNormalise() }
            },
            act("act-decompose", "Decompose", "因子分解", detail: "analyse decompose", symbol: Panel.decompose.symbol, enabled: model.canDecompose) { m in
                Task { await m.runDecompose() }
            },
            act("act-world-model", "Fit separable world model", "拟合可分离世界模型", detail: "do-all --engine world_model", symbol: Panel.worldModel.symbol,
                enabled: model.tablePath != nil && !model.target.isEmpty && !model.covariateList.isEmpty && !model.busy) { m in
                Task { await m.runWorldModel() }
            },
            act("act-events", "Find events", "识别异常事件", detail: "analyse events", symbol: Panel.events.symbol,
                enabled: model.eventsRequest() != nil && !model.busy) { m in Task { await m.runEvents() } },
            act("act-screen", "Screen the target (QA/QC)", "筛查目标（QA/QC）", detail: "audit screen", symbol: "checklist",
                enabled: model.screenRequest() != nil && !model.busy) { m in m.panel = .data; Task { await m.runScreen() } },
            act("act-lag", "Diagnose the lag structure", "诊断滞后结构", detail: "audit lag", symbol: "waveform.path",
                enabled: model.lagRequest() != nil && !model.busy) { m in m.panel = .data; Task { await m.runLag() } },
            act("act-cluster", "Cluster the trajectories", "对轨迹聚类", detail: "transport cluster", symbol: "wind",
                enabled: model.canCluster) { m in m.panel = .transport; Task { await m.runClusters() } },
            act("act-figure", "Publication figure studio & export…", "出版级图件排版与导出…", detail: "Elsevier / Nature / Copernicus / ACS · PDF/SVG/EPS/TIFF", shortcut: "⇧⌘P", symbol: "printer",
                enabled: !model.availableFigureKinds.isEmpty) { $0.openPrintFigure() },
            act("act-export", "Export the current result", "导出当前结果", detail: "csv export", symbol: "square.and.arrow.down",
                enabled: model.currentResultPath != nil) { NormetFileActions.exportResultDialog($0) },
            act("act-export-table", "Export the working table", "导出工作表格", detail: "csv export", symbol: "tablecells",
                enabled: model.tablePath != nil) { NormetFileActions.exportTableDialog($0) },
            act("act-methods", "Write the Methods paragraph", "生成方法学段落", detail: "methods", symbol: Panel.methods.symbol) { m in
                Task { await m.buildMethods() }
            },
            act("act-reconnect", "Reconnect to the Engine", "重新连接引擎", detail: "bridge", shortcut: "⌘0", symbol: "arrow.clockwise") { m in
                Task { await m.connect() }
            },
        ]

        all += model.examples.map { ex in
            PaletteCommand(id: "ex-\(ex.key)", title: ex.title, altTitle: ex.key, detail: ex.about,
                           altDetail: L.text("Example", "示例数据"), symbol: "tablecells",
                           run: { m in Task { await m.load(example: ex.key) } })
        }
        return all
    }
}

/// Spotlight-like ⌘K sheet over every panel, action, and example dataset.
struct CommandPalette: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var selection = 0
    @FocusState private var focused: Bool

    init(model: AppModel, query: String = "") {
        self.model = model; _query = State(initialValue: query)
    }

    var body: some View {
        let matches = PaletteSearch.matches(PaletteCatalog.commands(model), query: query)
        let L = model.language
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "magnifyingglass").font(.title3).foregroundStyle(.secondary)
                TextField(L.text("Type a panel, action, or example…", "输入面板、操作或示例数据名…"), text: $query)
                    .textFieldStyle(.plain).font(.title3).focused($focused)
                    .onSubmit { trigger(matches) }
                    .onKeyPress(.downArrow) { if !matches.isEmpty { selection = min(selection + 1, matches.count - 1) }; return .handled }
                    .onKeyPress(.upArrow) { selection = max(0, selection - 1); return .handled }
                    .onKeyPress(.escape) { dismiss(); return .handled }
                if !query.isEmpty {
                    Button { query = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }
                        .buttonStyle(.plain).accessibilityLabel(L.text("Clear", "清除"))
                }
            }.padding(.horizontal, 16).padding(.vertical, 14)
            Rule()
            if matches.isEmpty {
                EmptyState(L.text("No matching command", "没有匹配的命令"), symbol: "magnifyingglass").frame(maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 2) {
                            ForEach(Array(matches.enumerated()), id: \.element.id) { idx, cmd in
                                PaletteRowView(command: cmd, selected: idx == selection)
                                    .id(idx).contentShape(Rectangle())
                                    .onHover { if $0 { selection = idx } }
                                    .onTapGesture { guard cmd.enabled else { return }; dismiss(); cmd.run(model) }
                            }
                        }.padding(8)
                    }.onChange(of: selection) { _, idx in proxy.scrollTo(idx) }
                }
            }
            Rule()
            HStack(spacing: 14) {
                hint("↑↓", L.text("move", "移动")); hint("⏎", L.text("run", "执行")); hint("esc", L.text("close", "关闭"))
                Spacer()
                Text(L.text("\(matches.count) commands", "\(matches.count) 条命令")).font(.caption).foregroundStyle(.secondary)
            }.padding(.horizontal, 16).padding(.vertical, 8)
        }
        .frame(width: 560, height: 440).foregroundStyle(Theme.text).tint(Theme.accent).background(Theme.card)
        .onChange(of: query) { _, _ in selection = 0 }
        .onAppear { focused = true }
    }

    private func hint(_ keys: String, _ what: String) -> some View {
        HStack(spacing: 5) { KeyCap(keys: keys); Text(what).font(.caption).foregroundStyle(.secondary) }
    }

    private func trigger(_ matches: [PaletteCommand]) {
        guard matches.indices.contains(selection), matches[selection].enabled else { return }
        dismiss(); matches[selection].run(model)
    }
}

private struct PaletteRowView: View {
    let command: PaletteCommand, selected: Bool
    var body: some View {
        HStack(spacing: 12) {
            IconTile(symbol: command.symbol, size: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(command.title).fontWeight(selected ? .semibold : .regular)
                if !command.detail.isEmpty { Text(command.detail).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
            }
            Spacer()
            if !command.shortcut.isEmpty { KeyCap(keys: command.shortcut) }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .opacity(command.enabled ? 1 : 0.45)
        .background(selected ? Theme.accentWash : Color.clear, in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

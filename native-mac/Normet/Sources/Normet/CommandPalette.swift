import SwiftUI

/// One entry in the ⌘K command palette, holding both English and Chinese titles
/// so filtering works regardless of the active UI language.
struct PaletteCommand: Identifiable {
    let id: String
    let title: String
    let altTitle: String
    let detail: String
    let altDetail: String
    let shortcut: String
    let symbol: String
    /// Whether the action can run now, from the same gates its page's button
    /// uses (`canFit`, `canNormalise`, the request builders and the state
    /// paths); a disabled row stays visible and keeps its shortcut, as a menu
    /// item would, and Enter refuses it.
    let enabled: Bool
    let run: @MainActor (AppModel) -> Void

    init(
        id: String,
        title: String,
        altTitle: String = "",
        detail: String = "",
        altDetail: String = "",
        shortcut: String = "",
        symbol: String = "arrow.right",
        enabled: Bool = true,
        run: @escaping @MainActor (AppModel) -> Void
    ) {
        self.id = id
        self.title = title
        self.altTitle = altTitle
        self.detail = detail
        self.altDetail = altDetail
        self.shortcut = shortcut
        self.symbol = symbol
        self.enabled = enabled
        self.run = run
    }
}

/// View-free ranking for the command palette:
/// tier 0 = title starts with query, tier 1 = all query words appear in title,
/// tier 2 = all query words appear across title + detail.
enum PaletteSearch {
    static func matches(_ commands: [PaletteCommand], query: String) -> [PaletteCommand] {
        let words = query.lowercased().split(separator: " ").map(String.init)
        guard !words.isEmpty else { return commands }
        let whole = words.joined(separator: " ")
        var ranked: [(rank: Int, order: Int, command: PaletteCommand)] = []
        for (order, command) in commands.enumerated() {
            let titles = [command.title.lowercased(), command.altTitle.lowercased()]
                .filter { !$0.isEmpty }
            let joinedTitle = titles.joined(separator: " ")
            let joinedAll = [
                joinedTitle,
                command.detail.lowercased(),
                command.altDetail.lowercased(),
            ].joined(separator: " ")
            guard words.allSatisfy({ joinedAll.contains($0) }) else { continue }
            let rank = titles.contains(where: { $0.hasPrefix(whole) })
                ? 0
                : (words.allSatisfy({ joinedTitle.contains($0) }) ? 1 : 2)
            ranked.append((rank, order, command))
        }
        return ranked.sorted { ($0.rank, $0.order) < ($1.rank, $1.order) }.map(\.command)
    }
}

/// Panels, actions, and bundled examples surfaced by ⌘K.
@MainActor
enum PaletteCatalog {
    static func commands(_ model: AppModel) -> [PaletteCommand] {
        var all: [PaletteCommand] = []
        for panel in Panel.allCases {
            let titleEn = panel.title(.english)
            let titleZh = panel.title(.chinese)
            let groupEn = panel.group.title(.english)
            let groupZh = panel.group.title(.chinese)
            all.append(
                PaletteCommand(
                    id: "panel-\(panel.rawValue)",
                    title: model.language == .chinese ? titleZh : titleEn,
                    altTitle: model.language == .chinese ? titleEn : titleZh,
                    detail: model.language == .chinese ? groupZh : groupEn,
                    altDetail: model.language == .chinese ? groupEn : groupZh,
                    shortcut: panel.shortcutNumber.map { "⌘\($0)" } ?? "",
                    symbol: panel.symbol,
                    run: {
                        if panel == .assistant {
                            $0.showAssistant = true
                        } else {
                            $0.panel = panel
                        }
                    }
                )
            )
        }

        all.append(
            PaletteCommand(
                id: "act-assistant",
                title: model.language.text("Toggle AI assistant", "显示/隐藏 AI 助手"),
                altTitle: "Toggle AI assistant 显示/隐藏 AI 助手",
                detail: model.language.text("Action", "操作"),
                altDetail: "Action 操作",
                shortcut: "⌥⌘A",
                symbol: "sparkles",
                run: { $0.showAssistant.toggle() }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-ask-ai",
                title: model.language.text("Ask AI about this panel", "就此面板询问 AI"),
                altTitle: "Ask AI about this panel 就此面板询问 AI",
                detail: model.language.text("Action", "操作"),
                altDetail: "Action 操作",
                shortcut: "⇧⌘A",
                symbol: "sparkles",
                run: { $0.askAssistant($0.contextualAssistantPrompt()) }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-ask-new",
                title: model.language.text("New AI chat", "新建 AI 对话"),
                altTitle: "New AI chat 新建 AI 对话",
                detail: model.language.text("Action", "操作"),
                altDetail: "Action 操作",
                symbol: "square.and.pencil",
                run: { $0.assistantChat.newChat($0) }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-open",
                title: model.language.text("Open Table…", "打开数据表…"),
                altTitle: "Open Table… 打开数据表…",
                detail: "CSV / Excel / Parquet",
                altDetail: "Action 操作",
                shortcut: "⌘O",
                symbol: "folder",
                run: { m in
                    Task { @MainActor in
                        try? await Task.sleep(for: .milliseconds(120))
                        NormetFileActions.openDialog(m)
                    }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-train",
                title: model.language.text("Train model", "训练模型"),
                altTitle: "Train model 训练模型",
                detail: "train",
                altDetail: "Action 操作",
                shortcut: "⌘R",
                symbol: "play.fill",
                enabled: model.canFit,
                run: { m in
                    m.panel = .model
                    Task { await m.runTrain() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-normalise",
                title: model.language.text("Normalise", "归一化"),
                altTitle: "Normalise 归一化",
                detail: "normalise",
                altDetail: "Action 操作",
                shortcut: "⇧⌘R",
                symbol: "play.fill",
                enabled: model.canNormalise,
                run: { m in
                    m.panel = .normalise
                    Task { await m.runNormalise() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-decompose",
                title: model.language.text("Decompose", "因子分解"),
                altTitle: "Decompose 因子分解",
                detail: "decompose",
                altDetail: "Action 操作",
                symbol: Panel.decompose.symbol,
                enabled: model.decomposeRequest() != nil && !model.busy,
                run: { m in Task { await m.runDecompose() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-world-model",
                title: model.language.text("Fit separable world model", "拟合可分离世界模型"),
                altTitle: "Fit separable world model 拟合可分离世界模型",
                detail: "world-model",
                altDetail: "Action 操作",
                symbol: Panel.worldModel.symbol,
                enabled: model.tablePath != nil && !model.target.isEmpty
                    && !model.covariateList.isEmpty && !model.busy,
                run: { m in Task { await m.runWorldModel() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-events",
                title: model.language.text("Find events", "识别异常事件"),
                altTitle: "Find events 识别异常事件",
                detail: "events",
                altDetail: "Action 操作",
                symbol: Panel.events.symbol,
                enabled: model.eventsRequest() != nil && !model.busy,
                run: { m in Task { await m.runEvents() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-screen",
                title: model.language.text("Screen the target (QA/QC)", "筛查目标（QA/QC）"),
                altTitle: "Screen the target (QA/QC) 筛查目标（QA/QC）",
                detail: "screen-aq",
                altDetail: "Action 操作",
                symbol: "checklist",
                enabled: model.screenRequest() != nil && !model.busy,
                run: { m in
                    m.panel = .data
                    Task { await m.runScreen() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-lag",
                title: model.language.text("Diagnose the lag structure", "诊断滞后结构"),
                altTitle: "Diagnose the lag structure 诊断滞后结构",
                detail: "lag",
                altDetail: "Action 操作",
                symbol: "waveform.path",
                enabled: model.lagRequest() != nil && !model.busy,
                run: { m in
                    m.panel = .data
                    Task { await m.runLag() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-cluster",
                title: model.language.text("Cluster the trajectories", "对轨迹聚类"),
                altTitle: "Cluster the trajectories 对轨迹聚类",
                detail: "cluster-trajectories",
                altDetail: "Action 操作",
                symbol: "wind",
                enabled: model.canCluster,
                run: { m in
                    m.panel = .transport
                    Task { await m.runClusters() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-figure",
                title: model.language.text("Lay out the figure for print", "排版期刊图"),
                altTitle: "Lay out the figure for print 排版期刊图",
                detail: "figure",
                altDetail: "Action 操作",
                symbol: "aspectratio",
                enabled: model.canFigure,
                run: { m in
                    m.panel = .report
                    Task { await m.runFigure() }
                }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-export",
                title: model.language.text("Export the current result", "导出当前结果"),
                altTitle: "Export the current result 导出当前结果",
                detail: "csv export",
                altDetail: "Action 操作",
                symbol: "square.and.arrow.down",
                enabled: model.currentResultPath != nil,
                run: { m in NormetFileActions.exportResultDialog(m) }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-export-table",
                title: model.language.text("Export the working table", "导出工作表格"),
                altTitle: "Export the working table 导出工作表格",
                detail: "csv export",
                altDetail: "Action 操作",
                symbol: "tablecells",
                enabled: model.tablePath != nil,
                run: { m in NormetFileActions.exportTableDialog(m) }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-methods",
                title: model.language.text("Write the Methods paragraph", "生成方法学段落"),
                altTitle: "Write the Methods paragraph 生成方法学段落",
                detail: "methods",
                altDetail: "Action 操作",
                symbol: Panel.methods.symbol,
                run: { m in Task { await m.buildMethods() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-reconnect",
                title: model.language.text("Reconnect to the Engine", "重新连接引擎"),
                altTitle: "Reconnect to the Engine 重新连接引擎",
                detail: "bridge",
                altDetail: "Action 操作",
                shortcut: "⌘0",
                symbol: "arrow.clockwise",
                run: { m in Task { await m.connect() } }
            )
        )

        for ex in model.examples {
            all.append(
                PaletteCommand(
                    id: "ex-\(ex.key)",
                    title: ex.title,
                    altTitle: ex.key,
                    detail: ex.about,
                    altDetail: model.language.text("Example", "示例数据"),
                    symbol: "tablecells",
                    run: { m in Task { await m.load(example: ex.key) } }
                )
            )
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

    /// `query` lets the offscreen snapshot draw the sheet with a filter typed
    /// in, so a still can show a greyed row beside a live one.
    init(model: AppModel, query: String = "") {
        self.model = model
        _query = State(initialValue: query)
    }

    var body: some View {
        let matches = PaletteSearch.matches(PaletteCatalog.commands(model), query: query)
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "magnifyingglass")
                    .font(.title3)
                    .foregroundStyle(.secondary)
                TextField(
                    model.language.text(
                        "Type a panel, action, or example…",
                        "输入面板、操作或示例数据名…"
                    ),
                    text: $query
                )
                .textFieldStyle(.plain)
                .font(.title3)
                .focused($focused)
                .onSubmit { trigger(matches) }
                .onKeyPress(.downArrow) {
                    if !matches.isEmpty { selection = min(selection + 1, matches.count - 1) }
                    return .handled
                }
                .onKeyPress(.upArrow) {
                    selection = max(0, selection - 1)
                    return .handled
                }
                .onKeyPress(.escape) {
                    dismiss()
                    return .handled
                }
                if !query.isEmpty {
                    Button {
                        query = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(model.language.text("Clear", "清除"))
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 14)
            Rule()
            if matches.isEmpty {
                EmptyState(
                    model.language.text("No matching command", "没有匹配的命令"),
                    symbol: "magnifyingglass"
                )
                .frame(maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 2) {
                            ForEach(Array(matches.enumerated()), id: \.element.id) { idx, cmd in
                                PaletteRowView(command: cmd, selected: idx == selection)
                                    .id(idx)
                                    .contentShape(Rectangle())
                                    .onHover { if $0 { selection = idx } }
                                    .onTapGesture {
                                        guard cmd.enabled else { return }
                                        dismiss()
                                        cmd.run(model)
                                    }
                            }
                        }
                        .padding(8)
                    }
                    .onChange(of: selection) { _, idx in
                        proxy.scrollTo(idx)
                    }
                }
            }
            Rule()
            HStack(spacing: 14) {
                hint("↑↓", model.language.text("move", "移动"))
                hint("⏎", model.language.text("run", "执行"))
                hint("esc", model.language.text("close", "关闭"))
                Spacer()
                Text(
                    model.language.text(
                        "\(matches.count) commands", "\(matches.count) 条命令")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
        }
        .frame(width: 560, height: 440)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .background(Theme.card)
        .onChange(of: query) { _, _ in selection = 0 }
        .onAppear { focused = true }
    }

    private func hint(_ keys: String, _ what: String) -> some View {
        HStack(spacing: 5) {
            KeyCap(keys: keys)
            Text(what).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func trigger(_ matches: [PaletteCommand]) {
        guard matches.indices.contains(selection) else { return }
        let chosen = matches[selection]
        guard chosen.enabled else { return }
        dismiss()
        chosen.run(model)
    }
}

private struct PaletteRowView: View {
    let command: PaletteCommand
    let selected: Bool

    var body: some View {
        HStack(spacing: 12) {
            IconTile(symbol: command.symbol, size: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(command.title).fontWeight(selected ? .semibold : .regular)
                if !command.detail.isEmpty {
                    Text(command.detail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            Spacer()
            if !command.shortcut.isEmpty {
                KeyCap(keys: command.shortcut)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        // A command whose page cannot run it yet stays listed, as a greyed menu
        // item would, so the shortcut is still discoverable; its row is dimmed
        // but its selection wash stays, so the keyboard position is visible.
        .opacity(command.enabled ? 1 : 0.45)
        .background(
            selected ? Theme.accentWash : Color.clear,
            in: RoundedRectangle(cornerRadius: Theme.controlRadius)
        )
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

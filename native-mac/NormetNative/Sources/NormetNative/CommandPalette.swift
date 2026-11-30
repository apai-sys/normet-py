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
    let run: @MainActor (AppModel) -> Void

    init(
        id: String,
        title: String,
        altTitle: String = "",
        detail: String = "",
        altDetail: String = "",
        shortcut: String = "",
        run: @escaping @MainActor (AppModel) -> Void
    ) {
        self.id = id
        self.title = title
        self.altTitle = altTitle
        self.detail = detail
        self.altDetail = altDetail
        self.shortcut = shortcut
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
                run: { $0.showAssistant.toggle() }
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
                id: "act-do-all",
                title: model.language.text("Train and normalise", "训练并去气象化"),
                altTitle: "Train and normalise 训练并去气象化",
                detail: "do-all",
                altDetail: "Action 操作",
                shortcut: "⌘R",
                run: { m in Task { await m.runDoAll() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-decompose",
                title: model.language.text("Decompose", "因子分解"),
                altTitle: "Decompose 因子分解",
                detail: "decompose",
                altDetail: "Action 操作",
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
                run: { m in Task { await m.runEvents() } }
            )
        )
        all.append(
            PaletteCommand(
                id: "act-methods",
                title: model.language.text("Write the Methods paragraph", "生成方法学段落"),
                altTitle: "Write the Methods paragraph 生成方法学段落",
                detail: "methods",
                altDetail: "Action 操作",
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
                    run: { m in Task { await m.load(example: ex.key) } }
                )
            )
        }
        return all
    }
}

/// Spotlight-like ⌘K sheet over all 21 panels, actions, and example datasets.
struct CommandPalette: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var selection = 0
    @FocusState private var focused: Bool

    var body: some View {
        let commands = PaletteCatalog.commands(model)
        let matches = PaletteSearch.matches(commands, query: query)
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass")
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
                }
            }
            .padding(14)
            Divider()
            if matches.isEmpty {
                ContentUnavailableView(
                    model.language.text("No matching command", "没有匹配的命令"),
                    systemImage: "magnifyingglass"
                )
                .frame(height: 220)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 2) {
                            ForEach(Array(matches.enumerated()), id: \.element.id) { idx, cmd in
                                PaletteRowView(command: cmd, selected: idx == selection)
                                    .id(idx)
                                    .contentShape(Rectangle())
                                    .onTapGesture {
                                        dismiss()
                                        cmd.run(model)
                                    }
                            }
                        }
                        .padding(6)
                    }
                    .frame(height: min(360, CGFloat(matches.count) * 44 + 12))
                    .onChange(of: selection) { _, idx in
                        proxy.scrollTo(idx, anchor: .center)
                    }
                }
            }
        }
        .frame(width: 540)
        .onChange(of: query) { _, _ in selection = 0 }
        .onAppear { focused = true }
    }

    private func trigger(_ matches: [PaletteCommand]) {
        guard matches.indices.contains(selection) else { return }
        let chosen = matches[selection]
        dismiss()
        chosen.run(model)
    }
}

private struct PaletteRowView: View {
    let command: PaletteCommand
    let selected: Bool

    var body: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(command.title).font(.body.weight(selected ? .semibold : .regular))
                if !command.detail.isEmpty {
                    Text(command.detail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            Spacer()
            if !command.shortcut.isEmpty {
                Text(command.shortcut)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 4))
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            selected ? Color.accentColor.opacity(0.15) : Color.clear,
            in: RoundedRectangle(cornerRadius: 6)
        )
    }
}

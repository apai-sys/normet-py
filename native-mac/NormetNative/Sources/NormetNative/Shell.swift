import SwiftUI

// MARK: - Root

/// The window: the workflow down the side, the step's own panel beside it, the
/// assistant as the right-hand inspector column, file drag-and-drop, and ⌘K.
struct RootView: View {
    @Bindable var model: AppModel
    @State private var dropTargeted = false

    var body: some View {
        NavigationSplitView {
            Sidebar(model: model)
                .navigationSplitViewColumnWidth(min: 200, ideal: 230, max: 320)
        } detail: {
            DetailColumn(model: model)
                .navigationTitle((model.panel ?? .overview).title(model.language))
                .navigationSubtitle(
                    model.table.map { ($0.source as NSString).lastPathComponent } ?? ""
                )
                .frame(minWidth: 530, minHeight: 520)
        }
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .inspector(isPresented: $model.showAssistant) {
            AssistantPanel(model: model)
                .inspectorColumnWidth(min: 320, ideal: 360, max: 560)
        }
        .onChange(of: model.showAssistant) { _, shown in
            guard shown, let window = NSApp.keyWindow ?? NSApp.mainWindow,
                window.frame.width < 1200
            else { return }
            var frame = window.frame
            frame.size.width = 1200
            window.setFrame(frame, display: true, animate: true)
        }
        .sheet(isPresented: $model.showPalette) {
            CommandPalette(model: model)
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    model.showPalette = true
                } label: {
                    Label(
                        model.language.text("Command Palette…", "命令面板…"),
                        systemImage: "magnifyingglass")
                }
                .help(model.language.text("Command Palette (⌘K)", "命令面板（⌘K）"))

                Button {
                    model.showAssistant.toggle()
                } label: {
                    Label(
                        model.language.text("AI assistant", "AI 助手"),
                        systemImage: "sidebar.right")
                }
                .help(
                    model.showAssistant
                        ? model.language.text("Hide the AI assistant (⌥⌘A)", "隐藏 AI 助手（⌥⌘A）")
                        : model.language.text("Show the AI assistant (⌥⌘A)", "显示 AI 助手（⌥⌘A）"))
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let first = urls.first(where: { NormetFileActions.isSupportedDropURL($0) }) else {
                return false
            }
            Task { await model.load(path: first.path) }
            return true
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted { DropOverlay(language: model.language) }
        }
        // The launch's own task connects (NormetNativeApp.launch), so a second
        // connect here started a second bridge and split the replies between them.
    }
}

/// The middle column: what went wrong, what is running, the panel, and the status bar.
struct DetailColumn: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            if let error = model.errorText {
                Notice(
                    model.language.text("Something went wrong", "出错了"),
                    message: error, tone: .critical,
                    closeLabel: model.language.text("Dismiss", "关闭"),
                    onClose: { model.errorText = nil }
                )
                .padding(.horizontal, Theme.pagePadding)
                .padding(.top, 12)
            }
            if let job = model.job, JobCard.shows(job, model: model) {
                JobCard(model: model, job: job)
                    .padding(.horizontal, Theme.pagePadding)
                    .padding(.top, 12)
            }
            PanelHost(model: model, panel: model.panel ?? .overview)
            StatusBar(model: model)
        }
        .background(Theme.canvas)
    }
}

/// The one place a panel is chosen by name, for the window and for `--snapshot`.
struct PanelHost: View {
    @Bindable var model: AppModel
    let panel: Panel

    var body: some View {
        switch panel {
        case .overview: OverviewPanel(model: model)
        case .data: DataPanel(model: model)
        case .model: ModelPanel(model: model)
        case .normalise: NormalisePanel(model: model)
        case .decompose: DecomposePanel(model: model)
        case .trend: TrendPanel(model: model)
        case .events: EventsPanel(model: model)
        case .worldModel: WorldModelPanel(model: model)
        case .rolling: RollingPanel(model: model)
        case .pdp: PDPPanel(model: model)
        case .uncertainty: UncertaintyPanel(model: model)
        case .scm: SCMPanel(model: model)
        case .benchmark: BenchmarkPanel(model: model)
        case .polar: PolarPanel(model: model)
        case .report: ReportPanel(model: model)
        case .network: NetworkPanel(model: model)
        case .transport: TransportPanel(model: model)
        case .dataStudio: DataStudioPanel(model: model)
        case .assistant: AssistantPanel(model: model)
        case .jobs: JobsPanel(model: model)
        case .methods: MethodsPanel(model: model)
        case .settings: SettingsPanel(model: model)
        }
    }
}

// MARK: - Sidebar

/// The panels down the side, in the order the analysis runs, then the table the
/// window is working on, and Settings at the foot. The selection is an accent wash,
/// the same one the sibling apps draw.
struct Sidebar: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            // A short window scrolls the list, so the selection is brought into view
            // however it was made (⌘K, the menu, a button in a panel).
            ScrollViewReader { proxy in
                List {
                    ForEach(PanelGroup.allCases.filter { $0 != .app }) { group in
                        if group == .home {
                            ForEach(group.panels) { row($0) }
                        } else {
                            Section {
                                ForEach(group.panels) { row($0) }
                            } header: {
                                header(group.title(model.language))
                            }
                        }
                    }
                }
                .listStyle(.sidebar)
                .environment(\.defaultMinListRowHeight, 22)
                .task(id: model.panel) { proxy.scrollTo(model.panel ?? .overview) }
            }
            footer
        }
    }

    /// The table in hand and the app's own panels, pinned under the list.
    private var footer: some View {
        VStack(alignment: .leading, spacing: 2) {
            Rule()
                .padding(.bottom, 6)
            header(model.language.text("Table", "表格"))
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10)
            tableRow
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
            ForEach(PanelGroup.app.panels) { panel in
                row(panel)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(selection((model.panel ?? .overview) == panel))
            }
        }
        .padding(.horizontal, 6)
        .padding(.bottom, 10)
    }

    private func header(_ title: String) -> some View {
        Text(title).foregroundStyle(Theme.mutedText)
    }

    private func row(_ panel: Panel) -> some View {
        let selected = (model.panel ?? .overview) == panel
        return Button {
            model.panel = panel
        } label: {
            Label {
                Text(panel.title(model.language))
            } icon: {
                Image(systemName: panel.symbol)
                    .foregroundStyle(selected ? Theme.accent : Theme.mutedText)
            }
            .fontWeight(selected ? .semibold : .regular)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(selected ? Theme.accent : Theme.text)
        .listRowBackground(selection(selected))
        .accessibilityAddTraits(selected ? .isSelected : [])
        .id(panel)
    }

    @ViewBuilder private var tableRow: some View {
        if let table = model.table {
            Button {
                model.panel = .data
            } label: {
                Label {
                    VStack(alignment: .leading, spacing: 3) {
                        Text((table.source as NSString).lastPathComponent)
                            .foregroundStyle(Theme.text)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(
                            model.language.text(
                                "\(table.rows.formatted()) rows",
                                "\(table.rows.formatted()) 行")
                                + (model.target.isEmpty ? "" : " · \(model.target)")
                        )
                        .font(.caption)
                        .foregroundStyle(Theme.mutedText)
                        .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                } icon: {
                    Image(systemName: "tablecells.fill").foregroundStyle(Theme.accent)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(table.source)
            .contextMenu {
                if let path = model.tablePath {
                    Button(model.language.text("Show in Finder", "在访达中显示")) {
                        revealInFinder(path)
                    }
                }
            }
        } else {
            Text(model.language.text("No table open", "尚未打开表格"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private func selection(_ selected: Bool) -> some View {
        RoundedRectangle(cornerRadius: Theme.controlRadius)
            .fill(selected ? Theme.accentWash : Color.clear)
            .padding(.horizontal, 5)
    }
}

// MARK: - Status

/// The bar under every panel: the engine on the left, the work in hand on the right.
struct StatusBar: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            Rule()
            HStack(spacing: 10) {
                engine
                Spacer(minLength: 8)
                activity
            }
            .font(.caption)
            .padding(.horizontal, Theme.pagePadding)
            .frame(minHeight: 30)
        }
        .background(Theme.card)
    }

    @ViewBuilder private var engine: some View {
        if model.connecting {
            ProgressView().controlSize(.mini)
            Text(model.language.text("Connecting…", "连接中…"))
        } else if let info = model.info {
            Label {
                Text(model.language.text("Engine ", "引擎 ") + "normet \(info.version)")
                    .foregroundStyle(.secondary)
            } icon: {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.good)
            }
        } else {
            Button {
                Task { await model.connect() }
            } label: {
                Label(model.language.text("Reconnect", "重新连接"), systemImage: "arrow.clockwise")
            }
            .buttonStyle(.link)
        }
    }

    @ViewBuilder private var activity: some View {
        if let job = model.job {
            if model.busy {
                ProgressView().controlSize(.mini)
                Text("\(job.label) · \(DurationText.short(job.elapsed))")
                    .monospacedDigit()
                    .lineLimit(1)
                    .help(job.command)
                Button(model.language.text("Cancel", "取消")) {
                    Task { await model.cancelJob() }
                }
                .controlSize(.small)
            } else {
                Label {
                    Text("\(job.label) · \(job.state) · \(DurationText.short(job.elapsed))")
                        .lineLimit(1)
                } icon: {
                    Image(systemName: Tone(jobState: job.state).symbol)
                        .foregroundStyle(Tone(jobState: job.state).color)
                }
                .foregroundStyle(.secondary)
                .help(job.command)
            }
        }
    }
}

/// A job's running time as a person reads it.
enum DurationText {
    static func short(_ seconds: Double?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "—" }
        let whole = Int(seconds.rounded())
        if whole < 60 { return "\(whole) s" }
        if whole < 3600 { return String(format: "%d min %02d s", whole / 60, whole % 60) }
        return String(format: "%d h %02d min", whole / 3600, (whole % 3600) / 60)
    }
}

// MARK: - The running job

/// The job in hand, under the toolbar: what runs and for how long, or why it failed,
/// with the engine's own last lines.
struct JobCard: View {
    @Bindable var model: AppModel
    let job: JobStatus

    /// Shown while a job runs, and after a failure until it is dismissed. Jobs and
    /// Settings have their own account of it.
    @MainActor static func shows(_ job: JobStatus, model: AppModel) -> Bool {
        guard (model.panel ?? .overview) != .jobs else { return false }
        if model.busy { return true }
        return job.state == "failed" && model.dismissedJobID != job.id
    }

    var body: some View {
        let failed = job.state == "failed"
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                if failed {
                    IconTile(symbol: "xmark.octagon.fill", size: 32, color: Theme.critical)
                } else {
                    ProgressView()
                        .controlSize(.small)
                        .frame(width: 32, height: 32)
                        .background(
                            Theme.accentWash,
                            in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(
                        failed
                            ? model.language.text("\(job.label) failed", "\(job.label) 失败")
                            : model.language.text("Running \(job.label)", "正在运行 \(job.label)")
                    )
                    .fontWeight(.semibold)
                    Text(job.command)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(job.command)
                }
                Spacer(minLength: 8)
                Text(DurationText.short(job.elapsed))
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
                if failed {
                    Button(model.language.text("Show folder", "打开目录")) {
                        revealInFinder(job.folder)
                    }
                    Button {
                        model.dismissedJobID = job.id
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .buttonStyle(.borderless)
                    .help(model.language.text("Dismiss", "关闭"))
                    .accessibilityLabel(model.language.text("Dismiss", "关闭"))
                } else {
                    Button(model.language.text("Cancel", "取消")) {
                        Task { await model.cancelJob() }
                    }
                }
            }
            if !failed {
                ProgressView().progressViewStyle(.linear)
            }
            let tail = job.tail.trimmingCharacters(in: .whitespacesAndNewlines)
            if failed && !tail.isEmpty {
                MonoBlock(text: tail, maxHeight: 150, wraps: true)
            } else if !tail.isEmpty, let last = tail.split(separator: "\n").last {
                Text(String(last))
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
        }
        .padding(12)
        .surface()
    }
}

// MARK: - Dropping a file

struct DropOverlay: View {
    let language: Language

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.cardRadius)
                .fill(Theme.accentWash)
            RoundedRectangle(cornerRadius: Theme.cardRadius)
                .strokeBorder(Theme.accent, style: StrokeStyle(lineWidth: 2, dash: [6]))
            VStack(spacing: 10) {
                IconTile(symbol: "arrow.down.doc", size: 56)
                Text(language.text("Drop a table to open it", "拖放表格即可打开"))
                    .font(.title3.weight(.semibold))
            }
            .padding(24)
            .surface()
        }
        .padding(8)
        .allowsHitTesting(false)
    }
}

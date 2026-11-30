import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Root

/// The window: the workflow down the side, the step's own panel beside it,
/// native inspector assistant, drag-and-drop file loading, and ⌘K command palette.
struct RootView: View {
    @Bindable var model: AppModel
    @State private var dropTargeted = false

    var body: some View {
        NavigationSplitView {
            List(selection: $model.panel) {
                ForEach(PanelGroup.allCases) { group in
                    Section(group.title(model.language)) {
                        ForEach(group.panels) { panel in
                            Label(panel.title(model.language), systemImage: panel.symbol)
                                .tag(panel)
                        }
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 170, ideal: 200, max: 240)
            .safeAreaInset(edge: .bottom) {
                if let info = model.info {
                    Text("normet \(info.version)")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                }
            }
        } detail: {
            VStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: Design.sectionGap) {
                        if let error = model.errorText {
                            ErrorBanner(text: error)
                        }
                        panel
                        if model.busy || model.job != nil {
                            JobStrip(model: model)
                        }
                    }
                    .padding(Design.padding)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                StatusBar(model: model)
            }
            .background(Theme.canvas)
            .foregroundStyle(Theme.text)
            .tint(Theme.accent)
            .navigationTitle((model.panel ?? .data).title(model.language))
            .navigationSubtitle(
                model.table.map { ($0.source as NSString).lastPathComponent } ?? ""
            )
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button {
                        model.showPalette = true
                    } label: {
                        Label(
                            model.language.text("Command Palette…", "命令面板…"),
                            systemImage: "magnifyingglass"
                        )
                    }
                    .help(model.language.text("Command Palette (⌘K)", "命令面板（⌘K）"))

                    Button {
                        model.showAssistant.toggle()
                    } label: {
                        Label(
                            model.language.text("AI assistant", "AI 助手"),
                            systemImage: "sidebar.right"
                        )
                    }
                    .help(
                        model.showAssistant
                            ? model.language.text("Hide the AI assistant (⌥⌘A)", "隐藏 AI 助手（⌥⌘A）")
                            : model.language.text("Show the AI assistant (⌥⌘A)", "显示 AI 助手（⌥⌘A）")
                    )
                }
            }
        }
        .inspector(isPresented: $model.showAssistant) {
            AssistantPanel(model: model)
                .inspectorColumnWidth(min: 320, ideal: 360, max: 520)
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
        .dropDestination(for: URL.self) { urls, _ in
            guard let first = urls.first(where: { NormetFileActions.isSupportedDropURL($0) }) else {
                return false
            }
            Task { await model.load(path: first.path) }
            return true
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Theme.accent, style: StrokeStyle(lineWidth: 2, dash: [6]))
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        // The launch's own task connects (NormetNativeApp.launch), so a second
        // connect here started a second bridge and split the replies between them.
    }

    @ViewBuilder private var panel: some View {
        switch model.panel ?? .data {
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

// MARK: - Pieces

/// The bar under every panel: the engine, the table, and the job in one line.
struct StatusBar: View {
    @Bindable var model: AppModel

    var body: some View {
        HStack(spacing: 8) {
            if let info = model.info {
                Chip(text: "normet \(info.version)", systemImage: "shippingbox",
                     tint: .secondary)
            }
            if let table = model.table {
                Chip(text: (table.source as NSString).lastPathComponent,
                     systemImage: "tablecells", tint: .blue)
            }
            if let target = model.table?.targetFields.first?.name {
                Chip(text: model.language.text("target \(target)", "目标 \(target)"),
                     systemImage: "scope", tint: .purple)
            }
            Spacer()
            if let job = model.job {
                Chip(text: "\(job.label) · \(job.state)", systemImage: job.isFinished
                     ? (job.state == "done" ? "checkmark.circle" : "xmark.octagon")
                     : "clock",
                     tint: job.state == "done" ? .green : (job.state == "failed" ? .red : .orange))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.bar)
        .overlay(alignment: .top) { Divider() }
    }
}

struct ErrorBanner: View {
    var text: String
    var body: some View {
        Label(text, systemImage: "exclamationmark.triangle.fill")
            .foregroundStyle(.orange)
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// The running (or last) job: state, its command, and a way out of it.
struct JobStrip: View {
    @Bindable var model: AppModel

    var body: some View {
        HStack(spacing: 10) {
            if model.busy {
                ProgressView().controlSize(.small)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text("\(model.job?.label ?? "job") · \(model.job?.state ?? "")")
                    .font(.callout.weight(.medium))
                Text(model.job?.command ?? "")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
            if model.busy {
                Button(model.language.text("Cancel", "取消")) { Task { await model.cancelJob() } }
                    .buttonStyle(.bordered)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
    }
}

struct ReadingView: View {
    var text: String
    var language: Language

    var body: some View {
        GroupBox(language.text("The engine's reading", "引擎的解读")) {
            Text(text.isEmpty ? "—" : text)
                .font(.callout.monospaced())
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(4)
        }
    }
}

// MARK: - Data

struct DataPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: Design.sectionGap) {
            HStack(spacing: 8) {
                Button(model.language.text("Open a table…", "打开表格…")) { open() }
                    .buttonStyle(.borderedProminent)
                Menu(model.language.text("Examples", "示例")) {
                    ForEach(model.examples) { example in
                        Button(example.title) { Task { await model.load(example: example.key) } }
                    }
                }
                .fixedSize()
                Spacer()
            }
            if let table = model.table {
                Card(title: model.language.text("Table", "表格"), systemImage: "tablecells") {
                    TableSummaryView(table: table, language: model.language)
                }
                if !model.tableReading.isEmpty {
                    Card(title: model.language.text("The engine's reading", "引擎的解读"),
                         systemImage: "text.alignleft") {
                        Text(model.tableReading)
                            .font(.callout.monospaced())
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            } else {
                EmptyState(
                    systemImage: "tablecells",
                    title: model.language.text("No table yet", "还没有表格"),
                    detail: model.language.text(
                        "Open a CSV, Excel or Parquet table, or pick one of the bundled "
                            + "examples — MY1 is a London kerbside record with its meteorology.",
                        "打开 CSV、Excel 或 Parquet 表格，或选择内置示例——MY1 是带气象的伦敦路边站记录。"),
                    action: (model.language.text("Open a table…", "打开表格…"), open))
            }
        }
    }

    private func open() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .spreadsheet, .json]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.load(path: url.path) }
        }
    }
}

struct TableSummaryView: View {
    var table: TableSummary
    var language: Language

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 14) {
                Label("\(table.rows) rows", systemImage: "tablecells")
                if let start = table.start, let end = table.end {
                    Text("\(start) → \(end)").foregroundStyle(.secondary)
                }
            }
            .font(.callout)

            Table(table.fields) {
                TableColumn(language.text("Column", "列")) { Text($0.name) }
                TableColumn(language.text("Role", "角色")) { Text($0.role) }
                TableColumn(language.text("Missing", "缺失")) { Text("\($0.missing)") }
                TableColumn(language.text("Range", "范围")) { field in
                    Text(range(field))
                }
            }
            .frame(minHeight: 180)
        }
    }

    private func range(_ field: FieldSummary) -> String {
        guard let low = field.minimum, let high = field.maximum else { return "—" }
        return String(format: "%.3g … %.3g", low, high)
    }
}

// MARK: - Model

struct ModelPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        Form {
            Picker(model.language.text("Target", "目标"), selection: $model.target) {
                ForEach(model.table?.numericFields ?? []) { field in
                    Text(field.name).tag(field.name)
                }
            }
            Section(model.language.text("Covariates", "协变量")) {
                ForEach(model.table?.numericFields ?? []) { field in
                    Toggle(field.name, isOn: Binding(
                        get: { model.covariates.contains(field.name) },
                        set: { on in
                            if on { model.covariates.insert(field.name) }
                            else { model.covariates.remove(field.name) }
                        }))
                }
            }
            Picker(model.language.text("Backend", "后端"), selection: $model.backend) {
                Text("lightgbm").tag("lightgbm")
                Text("flaml").tag("flaml")
            }
            Stepper("\(model.samples) \(model.language.text("samples", "次抽样"))",
                    value: $model.samples, in: 5...1000, step: 5)
            Picker(model.language.text("De-weathering engine", "去气象化引擎"),
                   selection: $model.decomposeMethod) {
                Text(model.language.text("standard (Monte Carlo)", "标准（蒙特卡洛）")).tag("standard")
                Text(model.language.text("DML (out-of-fold)", "DML（样本外）")).tag("dml")
            }
        }
        .formStyle(.grouped)
        HStack {
            Button(model.language.text("Train and normalise", "训练并归一化")) {
                Task { await model.runDoAll() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.tablePath == nil || model.target.isEmpty || model.busy)
            if model.busy { ProgressView().controlSize(.small) }
        }
    }
}

// MARK: - Normalise

struct NormalisePanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let series = model.series {
                HStack {
                    Text("\(series.rows) \(model.language.text("rows", "行")) · "
                         + "\(series.shown) \(model.language.text("drawn", "绘制"))")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button(model.language.text("Read the result", "读取结果")) {
                        Task { await model.readResult(series.path) }
                    }
                }
                SeriesChart(
                    payload: series,
                    names: series.drawable(["observed", "normalised", "factual"]),
                    language: model.language)
                ReadingView(text: model.reading, language: model.language)
            } else {
                Text(model.language.text(
                    "Run the model, or open a result file, to see the normalised series.",
                    "运行模型或打开结果文件后，这里显示归一化序列。"))
                    .foregroundStyle(.secondary)
                Button(model.language.text("Open a result CSV…", "打开结果 CSV…")) { openResult() }
            }
        }
    }

    private func openResult() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.readResult(url.path) }
        }
    }
}

// MARK: - Decompose

struct DecomposePanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Picker(model.language.text("Method", "方法"), selection: $model.decomposeMethod) {
                Text(model.language.text("emission", "排放")).tag("emission")
                Text(model.language.text("meteorology", "气象")).tag("meteorology")
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 320)
            Button(model.language.text("Decompose the normalised series", "分解归一化序列")) {
                Task { await model.runDecompose() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.target.isEmpty || model.busy)
            if let series = model.series {
                SeriesChart(
                    payload: series,
                    names: series.drawable(
                        ["emi_total", "emi_base", "met_total", "normalised", "observed"]),
                    language: model.language)
            }
        }
    }
}

// MARK: - Trend

struct TrendPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Picker(model.language.text("Column", "列"), selection: $model.seriesColumn) {
                    ForEach((model.series?.columns.keys.sorted()) ?? [], id: \.self) {
                        Text($0).tag($0)
                    }
                }
                .frame(maxWidth: 280)
                Button(model.language.text("Run the trend test", "运行趋势检验")) {
                    Task { await model.runTrend() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.series == nil)
            }
            if !model.trendText.isEmpty {
                GroupBox(model.language.text("Trend", "趋势")) {
                    Text(model.trendText)
                        .font(.callout.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }
}

// MARK: - Events

struct EventsPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.language.text(
                "Flag anomalous episodes in the normalised series (IQR rule), written to events.csv.",
                "在归一化序列上标记异常时段（IQR 规则），写入 events.csv。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Find events", "查找事件")) {
                Task { await model.runEvents() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.job?.isFinished != true || model.busy)
            if !model.reading.isEmpty {
                ReadingView(text: model.reading, language: model.language)
            }
        }
    }
}

// MARK: - World model

struct WorldModelPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.language.text(
                "The separable latent model: a meteorological action in latent space, de-weathering "
                    + "the target and reporting its separability certificate.",
                "可分离潜空间模型：在潜空间中拟合气象动作，对目标去气象化并给出可分离性证书。"))
                .foregroundStyle(.secondary)
            Picker(model.language.text("Action head", "气象头"), selection: $model.metHead) {
                Text("gam").tag("gam")
                Text("linear").tag("linear")
                Text("poly").tag("poly")
                Text("tree").tag("tree")
            }
            .frame(maxWidth: 260)
            Button(model.language.text("Fit the world model", "拟合世界模型")) {
                Task { await model.runWorldModel() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.tablePath == nil || model.target.isEmpty || model.busy)
            if let series = model.series {
                SeriesChart(
                    payload: series,
                    names: series.drawable(["observed", "normalised", "factual"]),
                    language: model.language)
            }
            if !model.reading.isEmpty {
                ReadingView(text: model.reading, language: model.language)
            }
        }
    }
}

// MARK: - Assistant

/// The assistant's column, designed after cume's: a header naming the agent and what
/// the answers are given, a transcript of Markdown answers in bubbles, and a composer
/// that holds its shape while a question is being answered.
struct AssistantPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            transcript
            Divider()
            composer
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        // Keyed on the connection: the column appears with the window, which is
        // before the bridge has answered, so a task that ran once stayed empty.
        .task(id: model.info?.version) {
            guard model.isConnected else { return }
            await model.loadAssistantInfo()
            await model.loadAssistantProviders()
        }
        // The agent changed: read what it serves now, as the window does.
        .task(id: model.assistantProviderId) {
            await model.loadAssistantModels()
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "bubble.left.and.text.bubble.right")
                    .foregroundStyle(.secondary)
                Text(model.language.text("AI assistant", "AI 助手")).font(.headline)
                Spacer()
                Button { model.newChat() } label: {
                    Image(systemName: "square.and.pencil")
                }
                .buttonStyle(.borderless)
                .disabled(model.messages.isEmpty)
                .help(model.language.text("New chat", "新对话"))
            }
            agents
            statusRow
            contextChip
        }
        .padding(12)
    }

    /// The agent, its model and its effort: the window's three boxes, in the app.
    @ViewBuilder
    private var agents: some View {
        if model.assistantProviders.isEmpty {
            HStack(spacing: 6) {
                TextField(model.language.text("provider:model", "provider:model"),
                          text: $model.assistantModel)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption.monospaced())
                    .onSubmit { model.assistantConfigured = !model.assistantModel.isEmpty }
                Button {
                    Task { await model.loadAssistantProviders() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
            }
        } else {
            HStack(spacing: 6) {
                Picker("", selection: Binding(
                    get: { model.assistantProviderId },
                    set: { model.selectProvider($0) })) {
                    ForEach(model.assistantProviders) { provider in
                        Text(label(for: provider)).tag(provider.id)
                    }
                }
                if !model.assistantProviderModels.isEmpty {
                    Picker("", selection: Binding(
                        get: { model.assistantModel },
                        set: { model.assistantModel = $0; model.assistantEffort = "auto" })) {
                        ForEach(model.assistantProviderModels) { entry in
                            Text(short(entry.label)).tag(entry.name)
                        }
                    }
                } else {
                    TextField(model.language.text("model", "模型"),
                              text: $model.assistantModel)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())
                }
                if model.assistantEfforts.count > 1 {
                    Picker("", selection: $model.assistantEffort) {
                        ForEach(model.assistantEfforts, id: \.self) { Text($0).tag($0) }
                    }
                    .frame(maxWidth: 96)
                    .help(model.language.text("The reasoning effort to ask the model for",
                                               "向模型请求的推理强度"))
                }
                if model.assistantReadingModels {
                    ProgressView().controlSize(.small)
                }
                Button {
                    Task {
                        await model.loadAssistantProviders()
                        await model.loadAssistantModels(refresh: true)
                    }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help(model.language.text("Read the agents and models again",
                                           "重新读取可用的智能体与模型"))
            }
            .labelsHidden()
            if !model.assistantCatalogueError.isEmpty {
                Text(model.assistantCatalogueError)
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .lineLimit(2)
                    .truncationMode(.middle)
            }
        }
    }

    /// The key and the address, for a provider whose own are not in the environment:
    /// at the top of the transcript, as cume puts them, so the header stays three
    /// pickers wide.
    @ViewBuilder
    private var credentials: some View {
        if let provider = model.assistantProviders.first(where: {
            $0.id == model.assistantProviderId
        }), provider.kind == "api" {
            HStack(spacing: 6) {
                SecureField(model.language.text("API key (for this agent)", "API 密钥（此智能体）"),
                            text: $model.assistantKey)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                if provider.kind == "api" {
                    TextField(model.language.text("Base URL (optional)", "基础地址（可选）"),
                              text: $model.assistantBaseURL)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())
                }
            }
        }
    }

    /// What will answer, and whether its key is there.
    private var statusRow: some View {
        HStack(spacing: 6) {
            if let provider = model.assistantProviders.first(where: {
                $0.id == model.assistantProviderId
            }) {
                Chip(text: provider.label,
                     systemImage: provider.kind == "hpc" ? "network" : "cpu",
                     tint: provider.kind == "hpc" ? .purple : .blue)
                if provider.kind == "api" && !provider.keySet && model.assistantKey.isEmpty {
                    Chip(text: model.language.text("no key", "无密钥"),
                         systemImage: "key.slash", tint: .orange)
                }
            } else if !model.assistantModel.isEmpty {
                Chip(text: model.assistantModel, systemImage: "cpu", tint: .blue)
            } else {
                Chip(text: model.language.text("no agent", "未选智能体"),
                     systemImage: "exclamationmark.triangle", tint: .orange)
            }
            Spacer()
            if !model.assistantModel.isEmpty {
                Text(model.assistantModel)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
    }

    /// A provider as the picker says it: a cluster is marked, and one whose key is
    /// missing says so — a local server without a key is normal, a cloud one is not
    /// configured.
    private func label(for provider: AssistantProvider) -> String {
        switch provider.kind {
        case "hpc": return provider.label + " (hpc-agent)"
        case "local": return provider.label
        case "cli": return provider.installed ? provider.label : provider.label + " — not installed"
        default: return provider.keySet ? provider.label : provider.label + " — no key"
        }
    }

    /// `bede:hf.co/unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL` reads as its last part.
    private func short(_ name: String) -> String {
        let parts = name.split(separator: ":", omittingEmptySubsequences: false)
        return parts.count > 2 ? String(parts.last ?? "") : name
    }

    /// What the next question is asked about: the table and the target, which is what
    /// the engine's tools see.
    private var contextChip: some View {
        HStack(spacing: 6) {
            Image(systemName: "paperclip")
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(contextLabel)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(.quaternary.opacity(0.4), in: Capsule())
        .help(model.language.text("The table and target the assistant is given",
                                   "助手所获知的表格与目标"))
    }

    private var contextLabel: String {
        let table = model.table.map {
            "\((($0.source) as NSString).lastPathComponent) · \($0.rows.formatted()) rows"
        }
        let target = model.target.isEmpty ? nil : "target \(model.target)"
        return (table ?? model.language.text("no table", "未载入表格"))
            + (target.map { " · " + $0 } ?? "")
    }

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    credentials
                    if model.messages.isEmpty { welcome }
                    ForEach(model.messages) { message in bubble(message) }
                    Color.clear.frame(height: 1).id("bottom")
                }
                .padding(12)
            }
            .onChange(of: model.messages.last?.text) { _, _ in
                withAnimation { proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
    }

    private var welcome: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(model.language.text(
                "Ask the assistant to work your data through the workflow.",
                "让助手带你的数据走完整个工作流。"))
                .foregroundStyle(.secondary)
            Text(model.language.text(
                "It uses the engine's tools — inspect the table, read a result, run a trend — "
                    + "and quotes the numbers they return.",
                "它会调用引擎的工具——查看表格、读取结果、跑趋势——并引用这些工具返回的数字。"))
                .font(.callout).foregroundStyle(.secondary)
            if model.table == nil {
                Text(model.language.text("Tip: open a table in the Data panel first.",
                                         "提示：先在“数据”面板打开一张表。"))
                    .font(.caption).foregroundStyle(.secondary)
            }
            if !model.assistantConfigured {
                Group {
                    if let provider = model.assistantProviders.first(where: {
                        $0.id == model.assistantProviderId
                    }), provider.models.isEmpty {
                        Text(model.language.text(
                            "This agent offers no model right now — start one (hpc-agent for a "
                                + "cluster) and press the refresh button, or name a provider:model.",
                            "此智能体当前没有可用的模型——先启动一个（集群用 hpc-agent），"
                                + "再点刷新按钮，或直接填写 provider:model。"))
                    } else {
                        Text(model.language.text(
                            "Name the model this agent serves (for an API: provider:model), "
                                + "and give it its key.",
                            "填写此智能体提供的模型（API 服务写作 provider:model），并提供对应密钥。"))
                    }
                }
                .font(.caption)
                .foregroundStyle(.orange)
            }
        }
    }

    private func bubble(_ message: ChatMessage) -> some View {
        VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 4) {
            if !message.steps.isEmpty {
                HStack(spacing: 6) {
                    ForEach(Array(message.steps.enumerated()), id: \.offset) { _, step in
                        Text(step)
                            .font(.caption2)
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(.quaternary, in: Capsule())
                    }
                }
            }
            HStack {
                if message.role == .user { Spacer(minLength: 24) }
                Group {
                    if message.role == .assistant {
                        MarkdownText(text: message.text)
                            .foregroundStyle(message.failed ? Color.red : Color.primary)
                    } else {
                        Text(message.text)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(10)
                .background(
                    message.role == .user
                        ? Color.accentColor.opacity(0.15)
                        : Color(nsColor: .windowBackgroundColor),
                    in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(.quaternary))
                if message.role == .assistant { Spacer(minLength: 24) }
            }
        }
        .frame(maxWidth: .infinity, alignment: message.role == .user ? .trailing : .leading)
    }

    private var composer: some View {
        HStack(spacing: 8) {
            TextField(model.language.text("Message the assistant…", "给助手发消息…"),
                      text: $model.draft, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .lineLimit(1...5)
                .onSubmit { Task { await model.sendMessage() } }
            if model.assistantSending {
                ProgressView().controlSize(.small)
                Button {
                    model.stopAssistant()
                } label: {
                    Image(systemName: "stop.fill")
                }
                .buttonStyle(.bordered)
                .help(model.language.text("Stop this answer", "停止本次回答"))
            } else {
                Button {
                    Task { await model.sendMessage() }
                } label: {
                    Image(systemName: "paperplane.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.draft.trimmingCharacters(in: .whitespaces).isEmpty)
                .help(model.language.text("Send", "发送"))
            }
        }
        .padding(10)
    }
}

// MARK: - Data Studio

struct DataStudioPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.language.text(
                "Hourly ERA5-derived meteorology from Open-Meteo (no key). It is written as a "
                    + "CSV and opened as the working table, so a station without its own weather "
                    + "can still be de-weathered.",
                "从 Open-Meteo 取 ERA5 逐时气象（无需 key），写成 CSV 并作为当前表格打开——"
                    + "没有自带气象的站点也能去气象化。"))
                .foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
                GridRow {
                    TextField(model.language.text("Site", "站点"), text: $model.metSite)
                    TextField("lat", text: $model.metLat).frame(width: 90)
                    TextField("lon", text: $model.metLon).frame(width: 90)
                }
                GridRow {
                    TextField(model.language.text("From", "起"), text: $model.metFrom)
                    TextField(model.language.text("To", "止"), text: $model.metTo)
                }
            }
            Button(model.language.text("Fetch the weather", "取气象")) {
                Task { await model.fetchMeteo() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.metSite.isEmpty || Double(model.metLat) == nil
                      || Double(model.metLon) == nil || model.busy)
        }
    }
}

// MARK: - Transport

struct TransportPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.language.text(
                "Joint inversion of several receptors' footprints: one source field fitted to every "
                    + "site's series. One footprint per line, as NAME=path.",
                "多受体足迹联合反演：一个源场同时拟合各站点序列。每行一个足迹，写作 NAME=path。"))
                .foregroundStyle(.secondary)
            TextEditor(text: $model.footprintSpecs)
                .font(.callout.monospaced())
                .frame(minHeight: 90)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
            HStack {
                Button(model.language.text("Open the wide series…", "打开宽表序列…")) { chooseSeries() }
                if let series = model.transportSeries {
                    Text((series as NSString).lastPathComponent)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button(model.language.text("Invert", "反演")) {
                    Task { await model.runInversion() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.transportSeries == nil || model.footprintSpecs.isEmpty || model.busy)
            }
            if !model.inversionText.isEmpty {
                GroupBox(model.language.text("The engine's reading", "引擎的解读")) {
                    Text(model.inversionText)
                        .font(.callout.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    private func chooseSeries() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        if panel.runModal() == .OK, let url = panel.url {
            model.transportSeries = url.path
        }
    }
}

// MARK: - Network

struct NetworkPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Button(model.language.text("Open a pooled table…", "打开面板表格…")) { choose() }
                if let path = model.networkPanelPath {
                    Text((path as NSString).lastPathComponent)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                }
                Stepper("\(model.networkSamples) \(model.language.text("draws", "抽样"))",
                        value: $model.networkSamples, in: 10...300, step: 10)
                Spacer()
            }
            Text(model.language.text(
                "One latent model per site, then the panel split into a shared regional plume and "
                    + "station-local residuals. The bar is each site's share of the variance the "
                    + "plume carries; the covariate ticks on Model are what each site is fitted on.",
                "每站一个潜模型，再把面板分解为共享区域羽流与站点局地残差。条形是该站方差中"
                    + "由羽流承担的比例；用 Model 页勾选的气象变量逐站拟合。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Fit the network", "拟合网络")) {
                Task { await model.runNetwork() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.networkPanelPath == nil || model.covariates.isEmpty || model.busy)
            if let payload = model.networkSites {
                Chart(payload.sites) { site in
                    BarMark(
                        x: .value("share", site.regionalShare),
                        y: .value("site", site.site)
                    )
                    .foregroundStyle(.blue)
                }
                .chartXScale(domain: 0...1)
                .chartXAxisLabel(model.language.text("regional share of variance",
                                                     "区域方差份额"))
                .frame(minHeight: 240)
                if let ratio = payload.varianceRatio {
                    Text(String(format: "regional factor 1: %.0f%% of the panel", 100 * ratio))
                        .font(.callout)
                }
            }
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        if panel.runModal() == .OK, let url = panel.url {
            model.useNetworkPanel(url.path)
        }
    }
}

// MARK: - Report

struct ReportPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Button(model.language.text("Open a run archive…", "打开运行档案…")) { choose() }
                if let run = model.reportRun {
                    Text((run as NSString).lastPathComponent)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            Text(model.language.text(
                "The engine's own HTML report of a run: the settings, the fit and the figures, "
                    + "written beside the archive.",
                "引擎为一次运行生成的 HTML 报告：设置、拟合与图，写在档案旁边。"))
                .foregroundStyle(.secondary)
            HStack {
                Button(model.language.text("Render the report", "生成报告")) {
                    Task { await model.runReport() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.reportRun == nil || model.busy)
                if let path = model.reportPath {
                    Button(model.language.text("Open in Safari", "在 Safari 中打开")) {
                        NSWorkspace.shared.open(URL(fileURLWithPath: path))
                    }
                }
            }
            if let path = model.reportPath {
                Text(path).font(.caption.monospaced()).textSelection(.enabled)
            }
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.data]
        if panel.runModal() == .OK, let url = panel.url {
            model.useReportRun(url.path)
        }
    }
}

// MARK: - Polar

struct PolarPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Picker(model.language.text("Value", "数值"), selection: $model.polarValue) {
                    ForEach(model.table?.numericFields ?? []) { Text($0.name).tag($0.name) }
                }
                Picker("wd", selection: $model.polarWindDirection) {
                    ForEach(model.table?.numericFields ?? []) { Text($0.name).tag($0.name) }
                }
                Picker("ws", selection: $model.polarWindSpeed) {
                    ForEach(model.table?.numericFields ?? []) { Text($0.name).tag($0.name) }
                }
                Button(model.language.text("Bin it", "分箱")) {
                    Task { await model.runPolar() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.tablePath == nil)
            }
            .frame(maxWidth: 720)
            Text(model.language.text(
                "Each cell is a direction sector and a speed band; the colour is the mean of "
                    + "the chosen value in it.",
                "每个格子是一个风向扇区与风速分箱；颜色是该格内所选数值的平均。"))
                .foregroundStyle(.secondary)
            if let polar = model.polar, !polar.cells.isEmpty {
                Chart(polar.cells.filter { $0.count > 0 && $0.mean != nil }) { cell in
                    RectangleMark(
                        x: .value("direction", cell.direction),
                        y: .value("speed", cell.speed)
                    )
                    .foregroundStyle(by: .value("mean", cell.mean ?? 0))
                }
                .chartXAxisLabel(model.language.text("direction (°)", "风向（°）"))
                .chartYAxisLabel(model.language.text("wind speed", "风速"))
                .frame(minHeight: 320)
            }
        }
    }
}

// MARK: - Benchmarks

struct BenchmarkPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Picker(model.language.text("Family", "族"), selection: $model.benchFamily) {
                Text("F1_additive").tag("F1_additive")
                Text("F2_multiplicative").tag("F2_multiplicative")
                Text("F3_titration").tag("F3_titration")
                Text("F4_nonstationary").tag("F4_nonstationary")
                Text("F5_transport").tag("F5_transport")
                Text("F6_interaction_dial").tag("F6_interaction_dial")
            }
            .frame(maxWidth: 300)
            Stepper("\(model.benchDays) \(model.language.text("days", "天"))",
                    value: $model.benchDays, in: 30...3650, step: 30)
            Text(model.language.text(
                "A record whose emission trajectory is known exactly: de-weather it, then read "
                    + "how much of the event survived.",
                "一条排放轨迹已知的记录：对它去气象化，再看事件有多少被保留下来。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Generate the benchmark", "生成基准")) {
                Task { await model.runBenchmark() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.busy)
            if let series = model.benchSeries {
                SeriesChart(payload: series,
                            names: series.drawable(["value", "observed"], limit: 1),
                            language: model.language)
            }
        }
    }
}

// MARK: - Synthetic control

struct SCMPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Button(model.language.text("Open a panel table…", "打开面板表格…")) { choose() }
                if let path = model.panelPath {
                    Text((path as NSString).lastPathComponent)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            Text(model.language.text(
                "One row per unit and timestamp; the counterfactual is built from the donors "
                    + "before the cutoff, and the effect is read after it.",
                "每行是一个单元与时间戳；反事实由断点前的供体构造，效应在断点后读取。"))
                .foregroundStyle(.secondary)
            HStack {
                TextField(model.language.text("Treated unit", "处理单元"),
                          text: $model.treatedUnit).frame(maxWidth: 160)
                TextField("YYYY-MM-DD", text: $model.cutoff).frame(maxWidth: 140)
                Button(model.language.text("Fit the counterfactual", "拟合反事实")) {
                    Task { await model.runSCM() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.panelPath == nil || model.treatedUnit.isEmpty
                          || model.cutoff.isEmpty || model.busy)
            }
            if let series = model.scmSeries {
                SeriesChart(payload: series, names: series.drawable(["observed", "synthetic"], limit: 2),
                            language: model.language)
            }
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await model.usePanel(url.path) }
        }
    }
}

// MARK: - Steps that read a run archive

/// A run archive is what `do-all --run-path` wrote: the model and the table it was
/// trained on. Each step below loads it and runs the library call that has no CLI
/// command of its own.
struct RunArchiveHeader: View {
    @Bindable var model: AppModel
    var language: Language

    var body: some View {
        HStack {
            Button(language.text("Open a run archive…", "打开运行档案…")) { choose() }
            if let run = model.runArchive {
                Text((run as NSString).lastPathComponent)
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.data]
        if panel.runModal() == .OK, let url = panel.url {
            model.chooseRun(url.path)
        }
    }
}

struct RollingPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            RunArchiveHeader(model: model, language: model.language)
            Text(model.language.text(
                "14-day windows every 7 days, each fitted from its own starts: the trend that "
                    + "does not depend on one model.",
                "14 天窗口、每 7 天滚动，每个窗口独立拟合：不依赖单一模型的趋势。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Run the rolling normalisation", "运行滚动归一化")) {
                Task { await model.runRolling() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.runArchive == nil)
            if let series = model.rollingSeries {
                SeriesChart(
                    payload: series,
                    names: series.drawable(["observed", "window_01", "window_02"], limit: 3),
                    language: model.language)
            }
        }
    }
}

struct PDPPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            RunArchiveHeader(model: model, language: model.language)
            Text(model.language.text(
                "What the model predicts as one covariate is moved, the others held as they are.",
                "其他协变量保持原样时，模型随某一个协变量变化给出的预测。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Compute partial dependence", "计算部分依赖")) {
                Task { await model.runPDP() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.runArchive == nil)
            if let series = model.pdpSeries {
                SeriesChart(
                    payload: series,
                    names: series.drawable(["pdp_mean"], limit: 1),
                    language: model.language)
            }
        }
    }
}

struct UncertaintyPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            RunArchiveHeader(model: model, language: model.language)
            Text(model.language.text(
                "How much of the estimate's spread is the weather resampling, how much the model "
                    + "form, and how much their interaction.",
                "估计值的不确定性中有多少来自气象重采样、多少来自模型形式、多少来自两者交互。"))
                .foregroundStyle(.secondary)
            Button(model.language.text("Decompose the uncertainty", "分解不确定性")) {
                Task { await model.runUncertainty() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.runArchive == nil)
            if !model.uncertaintyText.isEmpty {
                GroupBox(model.language.text("Summary", "汇总")) {
                    Text(model.uncertaintyText)
                        .font(.callout.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }
}

// MARK: - Jobs

struct JobsPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Button(model.language.text("Refresh", "刷新")) {
                    Task { await model.refreshJobs() }
                }
                Spacer()
                Text(model.info?.jobs ?? "").font(.caption).foregroundStyle(.secondary)
            }
            Table(model.jobs) {
                TableColumn("id") { Text($0.id).font(.caption.monospaced()) }
                TableColumn(model.language.text("label", "标签")) { Text($0.label) }
                TableColumn(model.language.text("state", "状态")) { Text($0.state) }
                TableColumn(model.language.text("elapsed", "耗时")) {
                    Text(String(format: "%.0f s", $0.elapsed))
                }
            }
            .frame(minHeight: 220)
            if let job = model.job, job.isFinished {
                GroupBox(model.language.text("Last job", "最近任务")) {
                    Text(job.files.joined(separator: "\n"))
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .task { await model.refreshJobs() }
    }
}

// MARK: - Methods

struct MethodsPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Button(model.language.text("Write the paragraph", "生成段落")) {
                    Task { await model.buildMethods() }
                }
                .buttonStyle(.borderedProminent)
                Spacer()
                Button(model.language.text("Copy", "复制")) {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.methodsText, forType: .string)
                }
                .disabled(model.methodsText.isEmpty)
            }
            GroupBox {
                Text(model.methodsText.isEmpty
                     ? model.language.text("Nothing yet: run a model first.", "还没有：先运行模型。")
                     : model.methodsText)
                    .font(.callout)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
            }
        }
    }
}

// MARK: - Settings

struct SettingsPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        Form {
            TextField(model.language.text("Repository", "仓库路径"), text: $model.enginePath)
                .font(.callout.monospaced())
            LabeledContent("normet", value: model.info?.version ?? "—")
            LabeledContent("Python", value: model.info?.python ?? "—")
            LabeledContent("Jobs", value: model.info?.jobs ?? "—")
            Picker(model.language.text("Language", "语言"), selection: $model.language) {
                ForEach(Language.allCases) { Text($0.label).tag($0) }
            }
            Button(model.language.text("Reconnect", "重新连接")) {
                Task { await model.connect() }
            }
        }
        .formStyle(.grouped)
    }
}

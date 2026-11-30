import Foundation
import Observation

/// What one panel of the workflow is.
enum Panel: String, CaseIterable, Identifiable, Sendable {
    case data, model, normalise, decompose, trend, events, worldModel, rolling, pdp, uncertainty
    case scm, benchmark, polar, report, network, transport, dataStudio, assistant
    case jobs, methods, settings

    // `List(selection:)` matches a row by its `Identifiable` id: with a String
    // id and a `Panel?` selection the two never compared equal, so the rows
    // highlighted and the detail column stayed on the first panel.
    var id: Panel { self }

    func title(_ language: Language) -> String {
        switch self {
        case .data: language.text("Data", "数据")
        case .model: language.text("Model", "模型")
        case .normalise: language.text("Normalise", "归一化")
        case .decompose: language.text("Decompose", "分解")
        case .trend: language.text("Trend", "趋势")
        case .events: language.text("Events", "事件")
        case .worldModel: language.text("World model", "世界模型")
        case .rolling: language.text("Rolling", "滚动")
        case .pdp: language.text("PDP", "部分依赖")
        case .uncertainty: language.text("Uncertainty", "不确定性")
        case .scm: language.text("Synthetic control", "合成控制")
        case .benchmark: language.text("Benchmark", "基准")
        case .polar: language.text("Polar", "极坐标")
        case .report: language.text("Report", "报告")
        case .network: language.text("Network", "网络")
        case .transport: language.text("Transport", "输送")
        case .dataStudio: language.text("Data Studio", "数据工作台")
        case .assistant: language.text("Assistant", "助手")
        case .jobs: language.text("Jobs", "任务")
        case .methods: language.text("Methods", "方法")
        case .settings: language.text("Settings", "设置")
        }
    }

    /// The sidebar's section, so 21 steps read as the workflow they are.
    var group: PanelGroup {
        switch self {
        case .data, .model, .normalise, .decompose, .trend, .events, .rolling, .pdp,
             .uncertainty:
            .workflow
        case .worldModel, .network, .transport, .scm:
            .models
        case .benchmark, .polar, .dataStudio:
            .tools
        case .report, .methods, .jobs, .assistant, .settings:
            .session
        }
    }

    var symbol: String {
        switch self {
        case .data: "tablecells"
        case .model: "function"
        case .normalise: "waveform.path.ecg"
        case .decompose: "chart.bar.doc.horizontal"
        case .trend: "chart.line.uptrend.xyaxis"
        case .events: "bolt"
        case .worldModel: "circle.hexagongrid"
        case .rolling: "calendar.badge.clock"
        case .pdp: "chart.xyaxis.line"
        case .uncertainty: "square.stack.3d.up"
        case .scm: "point.3.connected.trianglepath.dotted"
        case .benchmark: "testtube.2"
        case .polar: "wind"
        case .report: "doc.richtext"
        case .network: "point.3.filled.connected.trianglepath.dotted"
        case .transport: "wind.circle"
        case .dataStudio: "antenna.radiowaves.left.and.right"
        case .assistant: "bubble.left.and.text.bubble.right"
        case .jobs: "list.bullet.rectangle"
        case .methods: "text.quote"
        case .settings: "gearshape"
        }
    }

    var shortcutNumber: Int? {
        switch self {
        case .data: 1
        case .model: 2
        case .normalise: 3
        case .decompose: 4
        case .trend: 5
        case .events: 6
        case .worldModel: 7
        case .rolling: 8
        case .scm: 9
        default: nil
        }
    }
}

/// The sidebar's sections: the workflow's own order, then what extends it.
enum PanelGroup: String, CaseIterable, Identifiable, Sendable {
    case workflow, models, tools, session

    var id: String { rawValue }

    func title(_ language: Language) -> String {
        switch self {
        case .workflow: language.text("Workflow", "工作流")
        case .models: language.text("Models", "模型")
        case .tools: language.text("Tools", "工具")
        case .session: language.text("Session", "会话")
        }
    }

    // The assistant is not a step in the sidebar: it is the column beside the panel.
    var panels: [Panel] { Panel.allCases.filter { $0.group == self && $0 != .assistant } }
}

/// The session: the engine connection, the table loaded into it, the job on the
/// engine, and the result being read.
///
/// Every number shown is the engine's: the app starts `normet` jobs and draws
/// their files. Nothing is computed here beyond laying points out on a chart.
@MainActor
@Observable
final class AppModel {
    // Connection
    var client: BridgeClient?
    var info: EngineInfo?
    var status: String = ""
    var errorText: String?
    var enginePath: String = ""

    // Language
    var language: Language = .english

    // Table
    var examples: [ExampleTable] = []
    var table: TableSummary?
    var tablePath: String?
    var tableReading: String = ""

    // The run's settings
    var target: String = ""
    var covariates: Set<String> = []
    var backend: String = "lightgbm"
    var samples: Int = 100
    var decomposeMethod: String = "emission"
    var metHead: String = "gam"

    // The engine's work
    var job: JobStatus?
    var jobs: [JobStatus] = []
    var series: SeriesPayload?
    var seriesColumn: String = "normalised"
    var reading: String = ""
    var methodsText: String = ""

    // Trend
    var trendText: String = ""

    // The assistant's conversation
    var messages: [ChatMessage] = []
    var draft: String = ""
    var assistantModel: String = ""
    var assistantConfigured = false
    var assistantSending = false
    var assistantProviders: [AssistantProvider] = []
    var assistantProviderId: String = ""
    var assistantEffort: String = "auto"
    /// What the chosen agent serves now; a provider's own list is the fallback.
    var assistantCatalogue: [AssistantModel] = []
    var assistantCatalogueError: String = ""
    var assistantReadingModels = false
    var assistantKey: String = ""
    var assistantBaseURL: String = ""
    /// The assistant's column, shown beside the panel (as cume's is).
    var showAssistant = true
    var showPalette = false

    // Fetching meteorology for a station
    var metSite: String = ""
    var metLat: String = ""
    var metLon: String = ""
    var metFrom: String = "2020-01-01"
    var metTo: String = "2020-12-31"

    // A multi-receptor footprint inversion
    var footprintSpecs: String = ""
    var transportSeries: String?
    var inversionText: String = ""

    // A network of stations: the multisite world model's split
    var networkPanelPath: String?
    var networkSamples: Int = 60
    var networkSites: NetworkPayload?

    // A rendered HTML report of a run archive
    var reportRun: String?
    var reportPath: String?

    // The polar binning of the loaded table
    var polar: PolarPayload?
    var polarValue: String = "value"
    var polarWindDirection: String = "wd"
    var polarWindSpeed: String = "ws"

    // A synthetic benchmark: a record whose true emission trajectory is known
    var benchFamily: String = "F1_additive"
    var benchDays: Int = 180
    var benchSeries: SeriesPayload?

    // Synthetic control on a panel table
    var panelPath: String?
    var treatedUnit: String = ""
    var cutoff: String = ""
    var scmSeries: SeriesPayload?

    // Steps that read a run archive (they are library calls, not CLI commands)
    var runArchive: String?
    var rollingSeries: SeriesPayload?
    var pdpSeries: SeriesPayload?
    var uncertaintyText: String = ""

    /// The sidebar's selection. Optional because `List`'s single-selection binding
    /// is `Binding<Value?>`: with a non-optional one the rows highlight but the
    /// detail view never changes.
    var panel: Panel? = .data
    var busy: Bool { job.map { !$0.isFinished } ?? false }

    private var pollTask: Task<Void, Never>?

    // MARK: - Connection

    func connect() async {
        let config = EngineConfig.startup(saved: enginePath.isEmpty ? nil : enginePath)
        enginePath = config.repoRoot
        guard config.isValid else {
            errorText = "No engine at \(config.repoRoot): expected \(config.bridgeScript)"
            return
        }
        let client = BridgeClient(config: config)
        do {
            trace("connect: python=\(config.pythonPath) bridge=\(config.bridgeScript)")
            try await client.start()
            trace("connect: started")
            self.client = client
            let info = try await client.call("info")
            trace("connect: info replied")
            self.info = EngineInfo(info)
            let raw = try await client.call("examples")
            examples = raw.arrayValue?.compactMap(ExampleTable.init) ?? []
            status = "normet \(self.info?.version ?? "?") · \(self.info?.python ?? "")"
        } catch {
            errorText = error.localizedDescription
        }
    }

    // MARK: - Table

    func load(example key: String) async {
        await perform {
            let raw = try await self.call("load", ["example": .string(key)])
            self.table = TableSummary(raw)
            self.tablePath = nil
            await self.inspectExample(key)
        }
    }

    func load(path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.table = TableSummary(raw)
            self.tablePath = path
            let reading = try await self.call("inspect", ["path": .string(path)])
            self.tableReading = reading["text"]?.stringValue ?? ""
            self.adoptDefaults()
        }
    }

    private func inspectExample(_ key: String) async {
        guard let raw = try? await call("materialise", ["example": .string(key)]) else { return }
        if let path = raw["path"]?.stringValue {
            self.tablePath = path
            if let reading = try? await call("inspect", ["path": .string(path)]) {
                self.tableReading = reading["text"]?.stringValue ?? ""
            }
        }
        self.adoptDefaults()
    }

    private func adoptDefaults() {
        target = table?.targetFields.first?.name ?? table?.numericFields.first?.name ?? ""
        covariates = Set(table?.metFields.map(\.name) ?? [])
    }

    // MARK: - Jobs

    func runDoAll() async {
        guard let path = tablePath, !target.isEmpty else { return }
        var command = [
            "do-all", path, "--target", target,
            "--covariates", covariates.sorted().joined(separator: ","),
            "--backend", backend, "--n-samples", String(samples),
            "--out", "normalised.csv", "--run-path", "run",
        ]
        if decomposeMethod == "dml" { command += ["--normalise-method", "dml"] }
        await start(command, label: "do-all")
    }

    func runDecompose() async {
        guard let input = job?.outputPath ?? usableNormalisedPath(), !target.isEmpty else { return }
        let command = [
            "decompose", input, "--target", target,
            "--covariates", covariates.sorted().joined(separator: ","),
            "--method", decomposeMethod, "--out", "decomposition.csv",
        ]
        await start(command, label: "decompose")
    }

    func runEvents() async {
        guard let input = job?.outputPath ?? usableNormalisedPath() else { return }
        let command = [
            "events", input, "--value-col", seriesColumn,
            "--method", "iqr", "--out", "events.csv",
        ]
        await start(command, label: "events")
    }

    func runWorldModel() async {
        guard let path = tablePath, !target.isEmpty else { return }
        let command = [
            "world-model", path, "--target", target,
            "--met", covariates.sorted().joined(separator: ","),
            "--met-head", metHead, "--n-samples", String(samples),
            "--out", "world_model.csv", "--summary", "world_model_summary.json",
        ]
        await start(command, label: "world-model")
    }

    private func usableNormalisedPath() -> String? {
        guard let job, job.isFinished else { return nil }
        return job.files.first { $0.hasSuffix("normalised.csv") || $0.hasSuffix("world_model.csv") }
    }

    private func start(_ command: [String], label: String) async {
        await perform {
            let raw = try await self.call("start", [
                "command": .array(command.map { .string($0) }),
                "label": .string(label),
            ])
            self.job = JobStatus(raw["job"] ?? .null)
            self.reading = ""
            self.series = nil
            self.startPolling()
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while true {
                guard let self, let id = self.job?.id, self.job?.isFinished == false else {
                    break
                }
                try? await Task.sleep(for: .milliseconds(700))
                guard let raw = try? await self.call("job", ["id": .string(id)]) else { break }
                self.job = JobStatus(raw)
            }
            if let self {
                await self.finishJob()
            }
        }
    }

    private func finishJob() async {
        guard let job, job.isFinished else { return }
        if job.state == "done", let path = job.outputPath {
            await readResult(path)
            if job.label == "scm" { scmSeries = series }  // the SCM panel draws its own
            if job.label == "benchmark" { benchSeries = series }
            if job.label == "invert",
               let summary = job.files.first(where: { $0.hasSuffix("summary.json") }) {
                await readInversion(summary)
            }
            if job.label == "report" {
                reportPath = job.files.first { $0.hasSuffix(".html") }
            }
        }
        JobNotice.callBack(language.text("\(job.label) · \(job.state)", "\(job.label) · \(job.state)"))
        await refreshJobs()
    }

    // MARK: - Results

    func readResult(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            self.series = SeriesPayload(raw)
            let kind = path.contains("world_model") ? "world_model" : "normalised"
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string(kind)])
            self.reading = reading["text"]?.stringValue ?? ""
        }
    }

    func runTrend() async {
        guard let series else { return }
        await perform {
            let raw = try await self.call("trend", [
                "path": .string(series.path), "column": .string(self.seriesColumn),
            ])
            self.trendText = raw["text"]?.stringValue ?? ""
        }
    }

    func refreshJobs() async {
        guard client != nil else { return }
        if let raw = try? await call("jobs") {
            jobs = raw.arrayValue?.compactMap(JobStatus.init) ?? []
        }
    }

    func cancelJob() async {
        guard let id = job?.id else { return }
        if let raw = try? await call("cancel", ["id": .string(id)]) {
            job = JobStatus(raw)
        }
    }

    // MARK: - Assistant

    /// Whether the bridge has answered: the assistant's header reads its agents only
    /// once it has.
    var isConnected: Bool { info != nil && client != nil }

    func loadAssistantProviders() async {
        guard client != nil else { return }
        guard let raw = try? await call("assistant_providers") else { return }
        var listed = (raw["providers"]?.arrayValue ?? [])
            .compactMap(AssistantProvider.init)
        // The window lists the command-line agents beside the API providers; they are
        // shown here too, and marked, because the app speaks to API models only.
        for agent in raw["agents"]?.arrayValue ?? [] {
            guard let object = agent.objectValue, let id = object["id"]?.stringValue else {
                continue
            }
            listed.append(
                AssistantProvider(
                    id: "cli:" + id,
                    label: (object["label"]?.stringValue ?? id) + " (CLI)",
                    kind: "cli",
                    models: (object["models"]?.arrayValue ?? []).compactMap(AssistantModel.init),
                    keySet: true,
                    installed: object["installed"]?.boolValue ?? false)
            )
        }
        assistantProviders = listed
        guard assistantProviderId.isEmpty else { return }
        // What can answer now, best first: a cluster with a live forward, a cluster,
        // a local server with models, a provider whose key is set, then any.
        let ranked = assistantProviders.sorted { lhs, rhs in
            func score(_ provider: AssistantProvider) -> Int {
                switch provider.kind {
                // A live forward can answer at once; a cluster with none cannot.
                case "hpc": return provider.models.isEmpty ? 4 : 6
                case "local": return provider.models.isEmpty ? 2 : 5
                // A command-line agent answers from its own plan, not from a key.
                case "cli": return provider.installed ? 3 : 0
                default: return provider.keySet ? 3 : 1
                }
            }
            return score(lhs) > score(rhs)
        }
        if let best = ranked.first { selectProvider(best.id) }
    }

    /// The models of the provider chosen in the header; empty for a remote API, which
    /// names its models itself.
    var assistantProviderModels: [AssistantModel] {
        if !assistantCatalogue.isEmpty { return assistantCatalogue }
        return assistantProviders.first { $0.id == assistantProviderId }?.models ?? []
    }

    /// Read what the chosen agent serves now: a cluster's forwards, a local server's
    /// catalogue, the window's list for an API provider. A server that does not
    /// answer keeps its reason, so the header says why nothing is offered.
    func loadAssistantModels(refresh: Bool = false) async {
        guard client != nil, !assistantProviderId.isEmpty else { return }
        assistantReadingModels = true
        defer { assistantReadingModels = false }
        var params: [String: JSONValue] = ["provider": .string(assistantProviderId)]
        if !assistantBaseURL.isEmpty { params["base_url"] = .string(assistantBaseURL) }
        if !assistantKey.isEmpty { params["api_key"] = .string(assistantKey) }
        if refresh { params["refresh"] = .bool(true) }
        guard let raw = try? await call("assistant_models", params) else { return }
        assistantCatalogue = (raw["models"]?.arrayValue ?? []).compactMap(AssistantModel.init)
        assistantCatalogueError = raw["error"]?.stringValue ?? ""
        // Keep the chosen model if it is still served; else take the first that answers.
        if !assistantCatalogue.contains(where: { $0.name == assistantModel }) {
            if let first = assistantCatalogue.first(where: { $0.name.hasPrefix(assistantProviderId) })
                ?? assistantCatalogue.first {
                assistantModel = first.name
                assistantConfigured = true
                assistantEffort = "auto"
            }
        }
    }

    /// The efforts the chosen model accepts; "auto" always.
    var assistantEfforts: [String] {
        let model = assistantProviderModels.first { $0.name == assistantModel }
        return ["auto"] + (model?.efforts ?? [])
    }

    func selectProvider(_ id: String) {
        assistantProviderId = id
        assistantEffort = "auto"
        assistantCatalogue = []
        assistantCatalogueError = ""
        if let first = assistantProviders.first(where: { $0.id == id })?.models.first {
            assistantModel = first.name
            assistantConfigured = true
        } else {
            // A remote API names its models itself; the field takes the name.
            assistantModel = assistantModel.hasPrefix(id + ":") ? assistantModel : id + ":"
            assistantConfigured = false
        }
    }

    func loadAssistantInfo() async {
        guard client != nil else { return }
        if let raw = try? await call("assistant_info") {
            let configured = raw["model"]?.stringValue ?? ""
            if assistantModel.isEmpty { assistantModel = configured }
            assistantConfigured = !assistantModel.isEmpty
        }
    }

    func newChat() {
        messages.removeAll()
        draft = ""
    }

    /// Ask, showing the answer as the engine works on it.
    ///
    /// The reply carries the final text; the events before it say what was called
    /// and what each model turn said, so the column fills in instead of waiting.
    func sendMessage() async {
        let question = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty, !assistantSending else { return }
        draft = ""
        messages.append(ChatMessage(role: .user, text: question))
        var answer = ChatMessage(role: .assistant, text: "")
        let answerId = answer.id
        messages.append(answer)
        assistantSending = true
        defer { assistantSending = false }
        do {
            var params: [String: JSONValue] = [
                "question": .string(question), "stream": .int(Int.random(in: 1...1_000_000)),
            ]
            if !assistantModel.isEmpty { params["model"] = .string(assistantModel) }
            if assistantEffort != "auto" { params["effort"] = .string(assistantEffort) }
            // What the answers are about: the window gives its assistant the same two,
            // so `inspect_data` reads the table on screen rather than a guess.
            if let path = tablePath { params["data_path"] = .string(path) }
            if let run = runArchive { params["results_path"] = .string(run) }
            if !assistantKey.isEmpty { params["key"] = .string(assistantKey) }
            if !assistantBaseURL.isEmpty { params["base_url"] = .string(assistantBaseURL) }
            let raw = try await call("ask_stream", params, onEvent: { event in
                await self.apply(event: event, to: answerId)
            })
            if let note = raw["note"]?.stringValue, !note.isEmpty {
                self.setText(note, of: answerId, steps: ["no model"])
                return
            }
            let text = raw["text"]?.stringValue ?? ""
            answer.text = text.isEmpty ? "…" : text
            if let index = messages.firstIndex(where: { $0.id == answerId }) {
                messages[index] = answer
            }
            assistantProviders = assistantProviders  // a model answered: the catalogue stands
        } catch {
            self.setText(error.localizedDescription, of: answerId, steps: ["failed"], failed: true)
        }
    }

    /// One event from a running answer: what it called, or what it said so far.
    private func apply(event: JSONValue, to id: UUID) async {
        guard let object = event.objectValue else { return }
        switch object["type"]?.stringValue {
        case "tool":
            let name = object["name"]?.stringValue ?? "tool"
            let failed = !(object["error"]?.stringValue ?? "").isEmpty
            appendStep(failed ? "\(name) ✗" : name, to: id)
        case "model":
            if let text = object["text"]?.stringValue, !text.isEmpty {
                setText(text, of: id)
            }
            if let calls = object["calls"]?.arrayValue, !calls.isEmpty {
                for call in calls {
                    if let name = call["name"]?.stringValue { appendStep(name, to: id) }
                }
            }
        default:
            break
        }
    }

    private func appendStep(_ step: String, to id: UUID) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else { return }
        if messages[index].steps.last != step { messages[index].steps.append(step) }
    }

    private func setText(_ text: String, of id: UUID, steps: [String] = [],
                         failed: Bool = false) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else { return }
        messages[index].text = text
        messages[index].failed = failed
        if !steps.isEmpty { messages[index].steps = steps }
    }

    /// Stop the answer that is running: the engine stops between turns.
    func stopAssistant() {
        Task { try? await clientWriteOnly("ask_stop") }
    }

    private func clientWriteOnly(_ method: String) async throws {
        guard let client else { return }
        try await client.writeOnly(method)
    }

    // MARK: - Data Studio

    func fetchMeteo() async {
        guard let lat = Double(metLat), let lon = Double(metLon), !metSite.isEmpty else { return }
        await perform {
            let raw = try await self.call("fetch_meteo", [
                "sites": .array([
                    .object([
                        "site": .string(self.metSite),
                        "lat": .double(lat),
                        "lon": .double(lon),
                    ])
                ]),
                "date_from": .string(self.metFrom),
                "date_to": .string(self.metTo),
            ])
            if let path = raw["path"]?.stringValue {
                await self.load(path: path)
                self.panel = .data
            }
        }
    }

    // MARK: - Transport

    func runInversion() async {
        guard let series = transportSeries else { return }
        let specs = footprintSpecs
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard !specs.isEmpty else { return }
        var command = ["invert-footprints"]
        for spec in specs { command += ["--footprint", spec] }
        command += ["--series", series, "--out", "inversion"]
        await start(command, label: "invert")
    }

    func readInversion(_ summary: String) async {
        await perform {
            let raw = try await self.call("inversion", ["path": .string(summary)])
            self.inversionText = raw["text"]?.stringValue ?? ""
        }
    }

    // MARK: - Network

    func useNetworkPanel(_ path: String) {
        networkPanelPath = path
        networkSites = nil
    }

    func runNetwork() async {
        guard let path = networkPanelPath else { return }
        await perform {
            let raw = try await self.call("network", [
                "path": .string(path),
                "met_cols": .array(self.covariates.sorted().map { .string($0) }),
                "samples": .int(self.networkSamples),
                "factors": .int(1),
            ])
            self.networkSites = NetworkPayload(raw)
        }
    }

    // MARK: - Report

    func useReportRun(_ path: String) {
        reportRun = path
        reportPath = nil
    }

    func runReport() async {
        guard let run = reportRun else { return }
        let command = ["report", run, "--out", "report.html"]
        await start(command, label: "report")
        if let job = job, let html = job.files.first(where: { $0.hasSuffix(".html") }) {
            reportPath = html
        }
    }

    // MARK: - Polar

    func runPolar() async {
        guard let path = tablePath else { return }
        await perform {
            let raw = try await self.call("polar", [
                "path": .string(path),
                "value_col": .string(self.polarValue),
                "wd_col": .string(self.polarWindDirection),
                "ws_col": .string(self.polarWindSpeed),
            ])
            self.polar = PolarPayload(raw)
        }
    }

    // MARK: - Benchmarks

    func runBenchmark() async {
        let command = [
            "benchmark", "--family", benchFamily, "--n-days", String(benchDays),
            "--out", "benchmark/benchmark.csv",
        ]
        await start(command, label: "benchmark")
    }

    // MARK: - Synthetic control

    func usePanel(_ path: String) async {
        panelPath = path
        scmSeries = nil
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            let table = TableSummary(raw)
            // The unit column is the one whose values repeat: a panel is one row
            // per unit and timestamp, so its first object column is the unit.
            self.treatedUnit = ""
            self.cutoff = ""
            self.status = table.map { "\($0.rows) rows · \($0.columns.prefix(4).joined(separator: ", "))" } ?? ""
        }
    }

    func runSCM() async {
        guard let panel = panelPath, !treatedUnit.isEmpty, !cutoff.isEmpty else { return }
        let command = [
            "scm", panel, "--treated", treatedUnit, "--cutoff", cutoff,
            "--backend", "ascm", "--out", "scm.csv",
        ]
        await start(command, label: "scm")
    }

    // MARK: - Run-archive steps

    func chooseRun(_ path: String) {
        runArchive = path
        rollingSeries = nil
        pdpSeries = nil
        uncertaintyText = ""
        status = path
    }

    func runRolling() async {
        guard let run = runArchive else { return }
        await perform {
            let raw = try await self.call("rolling", [
                "run": .string(run), "window_days": .int(14), "step_days": .int(7),
                "n_samples": .int(self.samples),
            ])
            self.rollingSeries = SeriesPayload(raw["series"] ?? .null)
        }
    }

    func runPDP() async {
        guard let run = runArchive else { return }
        await perform {
            let raw = try await self.call("pdp", [
                "run": .string(run), "vars": .array(self.covariates.sorted().map { .string($0) }),
            ])
            self.pdpSeries = SeriesPayload(raw["series"] ?? .null)
        }
    }

    func runUncertainty() async {
        guard let run = runArchive else { return }
        await perform {
            let raw = try await self.call("uncertainty", [
                "run": .string(run), "n_models": .int(5), "n_samples": .int(self.samples),
            ])
            self.uncertaintyText = raw["text"]?.stringValue ?? ""
        }
    }

    // MARK: - Methods

    func buildMethods() async {
        var ran: [String: JSONValue] = [:]
        ran["build_model"] = .object([
            "backend": .string(backend),
            "covariates": .array(covariates.sorted().map { .string($0) }),
            "split_method": .string("random"),
            "train_fraction": .double(0.75),
            "args": .array([.null, .string(target)]),
        ])
        ran["normalise"] = .object([
            "n_samples": .int(samples),
            "variables_resample": .array(covariates.sorted().map { .string($0) }),
            "args": .array([.null, .null]),
        ])
        var infoObject: [String: JSONValue] = [
            "version": .string(self.info?.version ?? ""),
            "target": .string(target),
            "ran": .object(ran),
        ]
        if let table {
            infoObject["rows"] = .int(table.rows)
            if let start = table.start { infoObject["start"] = .string(String(start.prefix(10))) }
            if let end = table.end { infoObject["end"] = .string(String(end.prefix(10))) }
        }
        await perform {
            let raw = try await self.call("methods", ["info": .object(infoObject)])
            self.methodsText = raw["text"]?.stringValue ?? ""
        }
    }

    // MARK: - Plumbing

    private func call(_ method: String, _ params: [String: JSONValue] = [:],
                      onEvent: (@Sendable (JSONValue) async -> Void)? = nil) async throws
        -> JSONValue
    {
        guard let client else { throw BridgeError.notStarted }
        return try await client.call(method, params, onEvent: onEvent)
    }

    private func perform(_ body: @escaping @MainActor () async throws -> Void) async {
        errorText = nil
        do {
            try await body()
        } catch {
            errorText = error.localizedDescription
        }
    }
}


/// Who said it.
enum ChatRole: Sendable, Equatable { case user, assistant }

/// One line of the assistant's conversation, as the column draws it: the answer in
/// Markdown, what it ran first, and whether it failed.
struct ChatMessage: Identifiable, Sendable, Equatable {
    let id = UUID()
    var role: ChatRole
    var text: String
    var steps: [String] = []
    var failed = false
}


/// A line appended to `~/.normet/native-launch.log`: what the launch did, for a
/// start-up that hangs and cannot show a banner.
func trace(_ text: String) {
    let url = URL(fileURLWithPath: NSHomeDirectory() + "/.normet/native-launch.log")
    let line = text + "\n"
    if let handle = try? FileHandle(forWritingTo: url) {
        handle.seekToEndOfFile()
        handle.write(Data(line.utf8))
        try? handle.close()
    } else {
        try? line.write(to: url, atomically: true, encoding: .utf8)
    }
}

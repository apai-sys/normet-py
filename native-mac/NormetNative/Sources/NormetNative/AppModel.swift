import Foundation
import Observation
import UniformTypeIdentifiers

/// What one panel of the workflow is.
enum Panel: String, CaseIterable, Identifiable, Sendable {
    case overview
    case data, model, normalise, decompose, trend, events, worldModel, rolling, pdp, uncertainty
    case scm, benchmark, polar, report, network, transport, dataStudio, assistant
    case jobs, methods, settings

    // `List(selection:)` matches a row by its `Identifiable` id: with a String
    // id and a `Panel?` selection the two never compared equal, so the rows
    // highlighted and the detail column stayed on the first panel.
    var id: Panel { self }

    func title(_ language: Language) -> String {
        switch self {
        case .overview: language.text("Overview", "概览")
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
        case .overview:
            .home
        case .data, .model, .normalise, .decompose, .trend, .events, .worldModel,
             .rolling, .pdp, .uncertainty:
            .workflow
        case .network, .transport, .scm:
            .models
        case .benchmark, .polar, .dataStudio:
            .tools
        case .report, .methods, .jobs, .assistant:
            .session
        case .settings:
            .app
        }
    }

    var symbol: String {
        switch self {
        case .overview: "rectangle.3.group"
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

/// The sidebar's sections: the front page, the workflow's own order, what extends
/// it, and the app's settings at the foot.
enum PanelGroup: String, CaseIterable, Identifiable, Sendable {
    case home, workflow, models, tools, session, app

    var id: String { rawValue }

    func title(_ language: Language) -> String {
        switch self {
        case .home: language.text("Start", "开始")
        case .workflow: language.text("Workflow", "工作流")
        case .models: language.text("Models", "扩展模型")
        case .tools: language.text("Tools", "工具")
        case .session: language.text("Session", "会话")
        case .app: language.text("App", "应用")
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
    /// True while the bridge is being started.
    var connecting = false
    private var launched = false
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
    /// The calendar predictors ticked for the next fit.
    var timeVariables: Set<String> = Set(AppModel.calendarVariables)
    var backend: String = "lightgbm"
    /// The training settings. They are the analyst's preference, so a new table
    /// keeps them.
    var lightgbm = LightGBMSettings()
    var flaml = FlamlSettings()
    var split = SplitSettings()
    var samples: Int = 100
    /// How Normalise works: "standard" (Monte Carlo over the trained model) or
    /// "dml" (its own out-of-fold models).
    var normaliseEngine: String = "standard"
    /// Where the analyst's choice of resampled variables differs from the engine's
    /// default, which is every predictor but the calendar.
    var resampleOverrides: [String: Bool] = [:]
    /// Where the draws come from: the "record" itself or a "custom" dataset.
    var poolSource: String = "record"
    var poolPath: String?
    var poolTable: TableSummary?
    /// Which part `decompose` attributes: "emission" or "meteorology".
    var decomposeMethod: String = "emission"
    var metHead: String = "gam"

    // The engine's work
    var job: JobStatus?
    var jobs: [JobStatus] = []
    var series: SeriesPayload?
    var seriesColumn: String = "normalised"
    var reading: String = ""
    var methodsText: String = ""
    /// The last normalised (or world-model) table a job wrote or the analyst opened.
    var normalisedPath: String?
    /// The labels of the jobs that finished successfully on this table.
    var completed: Set<String> = []
    /// The model the last training saved, and its statistics on each split.
    var trained: TrainedModel?
    var fitStatistics: [FitStatistic] = []
    /// What made the normalised series on screen, when a Normalise run of this window did.
    var normalisation: NormaliseRecord?
    /// The newest run archive holding a fitted model.
    var latestRun: String?
    /// The newest archive holding a normalised result.
    var latestResultRun: String?
    /// A failed job whose notice the analyst closed.
    var dismissedJobID: String?

    // The other steps' own results
    var decompositionSeries: SeriesPayload?
    var decompositionReading: String = ""
    var eventsTable: TableSummary?
    var eventsReading: String = ""

    // Trend
    var trendText: String = ""
    var trendResult: TrendNumbers?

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
    var pdpCurves: [PDPCurve] = []
    var pdpPath: String?
    var uncertaintyText: String = ""

    /// The sidebar's selection. Optional because `List`'s single-selection binding
    /// is `Binding<Value?>`: with a non-optional one the rows highlight but the
    /// detail view never changes.
    var panel: Panel? = .overview
    var busy: Bool { job.map { !$0.isFinished } ?? false }

    private var pollTask: Task<Void, Never>?
    /// What the running `train` or `normalise` job was given, kept until it finishes.
    private var pendingFit: FitSettings?
    private var pendingNormalise: NormaliseRecord?

    // MARK: - Connection

    /// True the first time only. A window's `.task` runs again each time the
    /// window is reopened, and the launch's work belongs to the app.
    func beginLaunch() -> Bool {
        if launched { return false }
        launched = true
        return true
    }

    /// Start an engine and make it the one the app talks to; the one it replaces
    /// is stopped.
    func connect() async {
        guard !connecting else { return }
        connecting = true
        defer { connecting = false }
        // A job is followed by the engine that started it, and an answer is read
        // from it: replacing a live engine would leave the job running with nothing
        // to record its end, or cut the answer off.
        if busy || assistantSending, let current = client, await current.isRunning {
            errorText = busy
                ? language.text(
                    "A job is running. Reconnect after it has finished.",
                    "有任务正在运行，请在任务结束后重新连接。")
                : language.text(
                    "The assistant is answering. Stop it, or reconnect after it has finished.",
                    "助手正在回答，请先停止，或在回答结束后重新连接。")
            return
        }
        let config = EngineConfig.startup(saved: enginePath.isEmpty ? nil : enginePath)
        enginePath = config.repoRoot
        guard config.isValid else {
            errorText = "No engine at \(config.repoRoot): expected \(config.bridgeScript)"
            return
        }
        let next = BridgeClient(config: config)
        errorText = nil
        do {
            trace("connect: python=\(config.pythonPath) bridge=\(config.bridgeScript)")
            try await next.start()
            trace("connect: started")
            let info = try await next.call("info")
            trace("connect: info replied")
            let raw = try await next.call("examples")
            // Not awaited: a request still on the old engine finishes first.
            if let old = client { Task { await old.stop() } }
            client = next
            // The engine that was following an unfinished job has stopped.
            if busy {
                pollTask?.cancel()
                job = nil
            }
            self.info = EngineInfo(info)
            examples = raw.arrayValue?.compactMap(ExampleTable.init) ?? []
            status = "normet \(self.info?.version ?? "?") · \(self.info?.python ?? "")"
        } catch {
            await next.stop()
            errorText = error.localizedDescription
        }
    }

    // MARK: - Table

    func load(example key: String) async {
        await perform {
            let raw = try await self.call("load", ["example": .string(key)])
            self.resetResults()
            self.table = TableSummary(raw)
            self.tablePath = nil
            await self.inspectExample(key)
        }
    }

    func load(path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.resetResults()
            self.table = TableSummary(raw)
            self.tablePath = path
            self.tableReading = ""
            let reading = try await self.call("inspect", ["path": .string(path)])
            self.tableReading = reading["text"]?.stringValue ?? ""
            self.adoptDefaults()
        }
    }

    /// A new table: what was read from the last one no longer describes anything.
    private func resetResults() {
        series = nil
        reading = ""
        normalisedPath = nil
        completed = []
        trained = nil
        fitStatistics = []
        normalisation = nil
        resampleOverrides = [:]
        // A resample dataset belongs to a site: it does not carry over to another table.
        poolSource = "record"
        poolPath = nil
        poolTable = nil
        decompositionSeries = nil
        decompositionReading = ""
        eventsTable = nil
        eventsReading = ""
        trendText = ""
        trendResult = nil
        methodsText = ""
        polar = nil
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
        timeVariables = Set(Self.calendarVariables)
        ensurePolarColumns()
    }

    /// The calendar predictors the engine derives from the timestamps.
    static let calendarVariables = ["date_unix", "day_julian", "weekday", "hour"]

    /// The ticked covariates, without the target and the calendar.
    var covariateList: [String] {
        covariates.subtracting([target] + Self.calendarVariables).sorted()
    }

    /// The ticked calendar predictors, in the engine's order.
    var timeList: [String] { Self.calendarVariables.filter(timeVariables.contains) }

    /// What a model is fitted on: the ticked covariates and calendar predictors; all
    /// of the calendar by default, as the Qt window fits it. Without any of it a model
    /// has only the covariates to learn from, and resampling all of them leaves a nearly
    /// flat series with no trend or events.
    var predictorList: [String] { covariateList + timeList }

    /// Whether a model can be fitted now: a table, a target, a covariate, usable
    /// training settings and no job.
    var canFit: Bool {
        tablePath != nil && !target.isEmpty && !covariateList.isEmpty && !busy
            && trainingProblem == nil
    }

    /// What is wrong with the training settings of the chosen backend, if anything.
    var trainingProblem: (String, String)? {
        (backend == "flaml" ? flaml.problem : lightgbm.problem) ?? split.problem
    }

    /// Put the chosen backend's settings and the data split back to the defaults.
    func restoreTrainingDefaults() {
        if backend == "flaml" { flaml = FlamlSettings() } else { lightgbm = LightGBMSettings() }
        split = SplitSettings()
    }

    var trainingIsDefault: Bool {
        let backendIsDefault =
            backend == "flaml" ? flaml == FlamlSettings() : lightgbm == LightGBMSettings()
        return backendIsDefault && split == SplitSettings()
    }

    /// An emission decomposition attributes the signal to the calendar predictors,
    /// so it needs at least one of them.
    var canDecompose: Bool {
        canFit && (decomposeMethod != "emission" || !timeList.isEmpty)
    }

    /// Keep the polar pickers on columns the table has.
    func ensurePolarColumns() {
        let names = table?.numericFields.map(\.name) ?? []
        guard !names.isEmpty else { return }
        func pick(_ current: String, _ preferred: [String]) -> String {
            if names.contains(current) { return current }
            return preferred.first { names.contains($0) } ?? names[0]
        }
        polarValue = pick(polarValue, [target])
        polarWindDirection = pick(polarWindDirection, ["wd", "wind_direction"])
        polarWindSpeed = pick(polarWindSpeed, ["ws", "wind_speed"])
    }

    /// Keep the trend's column on one the current series has.
    func ensureSeriesColumn() {
        guard let columns = series?.columns.keys.sorted(), !columns.isEmpty,
              !columns.contains(seriesColumn)
        else { return }
        seriesColumn = columns.first { $0 == "normalised" }
            ?? columns.first { $0.contains("normalised") } ?? columns[0]
    }

    // MARK: - Normalise settings

    /// What a fit started now would be given.
    var fitSettings: FitSettings {
        FitSettings(
            table: tablePath ?? "", target: target, covariates: covariateList,
            timeVariables: timeList, backend: backend, split: split,
            modelConfig: backend == "flaml" ? flaml.modelConfig : lightgbm.modelConfig)
    }

    /// The trained model's statistics on one split: "training" or "testing".
    func statistic(_ split: String) -> FitStatistic? {
        fitStatistics.first { $0.split == split }
    }

    /// The trained model no longer matches what is ticked on Model.
    var modelIsStale: Bool { trained.map { $0.settings != fitSettings } ?? false }

    /// The series on screen came from a model that has since been replaced.
    var seriesIsFromEarlierModel: Bool {
        guard let used = normalisation?.modelRun, let current = trained?.runPath else {
            return false
        }
        return used != current
    }

    /// The predictors a normalisation can resample: the trained model's, or, for DML,
    /// which fits its own, the ones ticked on Model. DML keeps the slow calendar in its
    /// own baseline, so its trees never see it.
    var normalisePredictors: [String] {
        if normaliseEngine == "dml" {
            return predictorList.filter { !["date_unix", "day_julian"].contains($0) }
        }
        return trained?.settings.predictors ?? []
    }

    func resamples(_ name: String) -> Bool {
        resampleOverrides[name] ?? !Self.calendarVariables.contains(name)
    }

    var resampleList: [String] { normalisePredictors.filter(resamples) }

    /// Tick all or none of the predictors, or (nil) go back to the engine's default.
    func resampleAll(_ on: Bool?) {
        guard let on else { return resampleOverrides = [:] }
        for name in normalisePredictors { resampleOverrides[name] = on }
    }

    /// Ticked variables the resample dataset cannot supply: absent from its columns,
    /// and not a calendar variable it can derive from its dates.
    var poolMissing: [String] {
        guard poolSource == "custom", let pool = poolTable else { return [] }
        let dated = pool.columns.contains("date")
        return resampleList.filter {
            !pool.columns.contains($0) && !(dated && Self.calendarVariables.contains($0))
        }
    }

    /// DML reads the resample dataset's dates.
    var poolNeedsDate: Bool {
        guard normaliseEngine == "dml", poolSource == "custom", let pool = poolTable else {
            return false
        }
        return !pool.columns.contains("date")
    }

    private var poolReady: Bool {
        poolSource == "record" || (poolTable != nil && poolMissing.isEmpty && !poolNeedsDate)
    }

    /// Whether Normalise can run now: a model (or, for DML, the means to fit one),
    /// something to resample, a dataset that can supply it, and no job.
    var canNormalise: Bool {
        let model = normaliseEngine == "dml" ? canFit : trained != nil
        return model && !busy && !resampleList.isEmpty && poolReady
    }

    /// The formats the engine reads a resample dataset from.
    static let poolTypes: [UTType] =
        [.commaSeparatedText, .tabSeparatedText, .plainText, .spreadsheet]
        + ["parquet", "feather"].compactMap { UTType(filenameExtension: $0) }

    func choosePool(_ path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.poolTable = TableSummary(raw)
            self.poolPath = path
            self.poolSource = "custom"
        }
    }

    /// The chosen dataset, as a record of what is resampled from.
    private var chosenPool: PoolRecord? {
        guard poolSource == "custom", let path = poolPath, let pool = poolTable else {
            return nil
        }
        return PoolRecord(
            path: path, rows: pool.rows,
            start: pool.start.map { String($0.prefix(10)) },
            end: pool.end.map { String($0.prefix(10)) })
    }

    // MARK: - Jobs

    /// Fit one model and save it; nothing is normalised yet.
    func runTrain() async {
        guard canFit, let path = tablePath else { return }
        let fit = fitSettings
        pendingFit = fit
        let command =
            ["train", path, "--target", fit.target,
             "--covariates", fit.predictors.joined(separator: ",")]
            + fit.options
            + ["--run-path", "model", "--out", "model_statistics.csv"]
        await start(command, label: "train")
    }

    /// The command Normalise runs, and the record of it; nil while it cannot run.
    func normaliseRequest() -> (command: [String], record: NormaliseRecord)? {
        guard canNormalise else { return nil }
        let dml = normaliseEngine == "dml"
        let fit: FitSettings
        var command: [String]
        if dml {
            guard let path = tablePath else { return nil }
            fit = fitSettings
            command =
                ["do-all", path, "--target", fit.target,
                 "--covariates", fit.predictors.joined(separator: ",")]
                + fit.options + ["--normalise-method", "dml"]
        } else {
            guard let trained else { return nil }
            fit = trained.settings
            command = ["normalise", trained.runPath]
        }
        command += [
            "--resample-vars", resampleList.joined(separator: ","),
            "--n-samples", String(samples),
            "--out", "normalised.csv", "--run-path", "run",
        ]
        let pool = chosenPool
        if let pool { command += ["--resample-data", pool.path] }
        let record = NormaliseRecord(
            engine: normaliseEngine, fit: fit, modelRun: dml ? nil : trained?.runPath,
            samples: samples, variables: resampleList, pool: pool)
        return (command, record)
    }

    func runNormalise() async {
        guard let request = normaliseRequest() else { return }
        pendingNormalise = request.record
        await start(request.command, label: "normalise")
    }

    /// `normet decompose` fits its own model, so it reads the data table (with the
    /// target and covariates), not a normalised result.
    func runDecompose() async {
        guard canDecompose, let path = tablePath else { return }
        let fit = fitSettings
        let command =
            ["decompose", path, "--target", fit.target,
             "--covariates", fit.predictors.joined(separator: ",")]
            + fit.options
            + ["--method", decomposeMethod, "--n-samples", String(samples),
               "--out", "decomposition.csv"]
        await start(command, label: "decompose")
    }

    func runEvents() async {
        guard let input = normalisedPath else { return }
        ensureSeriesColumn()
        let command = [
            "events", input, "--value-col", seriesColumn,
            "--method", "iqr", "--out", "events.csv",
        ]
        await start(command, label: "events")
    }

    func runWorldModel() async {
        guard let path = tablePath, !target.isEmpty, !covariateList.isEmpty else { return }
        let command = [
            "world-model", path, "--target", target,
            "--met", covariateList.joined(separator: ","),
            "--met-head", metHead, "--n-samples", String(samples),
            "--out", "world_model.csv", "--summary", "world_model_summary.json",
        ]
        await start(command, label: "world-model")
    }

    private func start(_ command: [String], label: String) async {
        await perform {
            let raw = try await self.call("start", [
                "command": .array(command.map { .string($0) }),
                "label": .string(label),
            ])
            self.job = JobStatus(raw["job"] ?? .null)
            self.clearResult(of: label)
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
                // Cancelled when its engine is replaced: the new one knows nothing
                // of this job and must not be asked about it.
                if Task.isCancelled { return }
                guard let raw = try? await self.call("job", ["id": .string(id)]) else { break }
                if Task.isCancelled { return }
                self.job = JobStatus(raw)
            }
            if let self {
                await self.finishJob()
            }
        }
    }

    /// The result a new job of this label replaces.
    private func clearResult(of label: String) {
        completed.remove(label)
        switch label {
        case "train":
            trained = nil
            fitStatistics = []
        case "normalise", "world-model":
            series = nil
            reading = ""
            normalisedPath = nil
            normalisation = nil
            trendText = ""
            trendResult = nil
        case "decompose":
            decompositionSeries = nil
            decompositionReading = ""
        case "events":
            eventsTable = nil
            eventsReading = ""
        case "scm": scmSeries = nil
        case "benchmark": benchSeries = nil
        case "invert": inversionText = ""
        case "report": reportPath = nil
        default: break
        }
    }

    /// Read what a finished job wrote into the panel that asked for it.
    private func finishJob() async {
        guard let job, job.isFinished else { return }
        if job.state == "done" {
            await adopt(job)
        }
        JobNotice.callBack(language.text("\(job.label) · \(job.state)", "\(job.label) · \(job.state)"))
        await refreshJobs()
    }

    private func adopt(_ job: JobStatus) async {
        func file(_ suffix: String) -> String? { job.files.first { $0.hasSuffix(suffix) } }
        switch job.label {
        case "train":
            // A model of a table that is no longer open describes nothing here.
            guard let fit = pendingFit, fit.table == tablePath, let run = file(".joblib")
            else { return }
            trained = TrainedModel(runPath: run, settings: fit)
            latestRun = run
            latestResultRun = nil
            if let path = file("/model_statistics.csv") { await readStatistics(path) }
        case "normalise":
            guard var record = pendingNormalise, record.fit.table == tablePath else { return }
            if let path = file("/normalised.csv") { await readResult(path) }
            if let run = file(".joblib") {
                latestResultRun = run
                // A DML archive keeps no model the run-archive steps can use.
                if record.engine != "dml" { latestRun = run }
            }
            if let meta = file(".meta.json"),
                let data = FileManager.default.contents(atPath: meta),
                let metadata = try? JSONDecoder().decode(JSONValue.self, from: data)
            {
                record.pool?.adopt(archive: metadata)
            }
            normalisation = record
        case "world-model":
            if let path = file("/world_model.csv") ?? job.outputPath { await readResult(path) }
        case "decompose":
            if let path = job.outputPath { await readDecomposition(path) }
        case "events":
            if let path = job.outputPath { await readEvents(path) }
        case "scm":
            if let path = job.outputPath { scmSeries = await readSeries(path) }
        case "benchmark":
            // `benchmark --out` names a folder holding the table and its truth.
            benchSeries = await readSeries(job.folder + "/benchmark/benchmark.csv")
        case "invert":
            await readInversion(job.folder + "/inversion/summary.json")
        case "report":
            reportPath = file(".html")
        default:
            if let path = job.outputPath { await readResult(path) }
        }
        completed.insert(job.label)
    }

    // MARK: - Results

    private func readStatistics(_ path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.fitStatistics = TableSummary(raw)?.preview.compactMap(FitStatistic.init) ?? []
        }
    }

    /// A normalised table: a `normalise` or `world-model` output, or one opened by hand.
    func readResult(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            self.series = SeriesPayload(raw)
            if path != self.normalisedPath { self.normalisation = nil }
            self.normalisedPath = path
            self.ensureSeriesColumn()
            let kind = path.hasSuffix("world_model.csv") ? "world_model" : "normalised"
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string(kind)])
            self.reading = reading["text"]?.stringValue ?? ""
        }
    }

    private func readSeries(_ path: String) async -> SeriesPayload? {
        var payload: SeriesPayload?
        await perform {
            payload = SeriesPayload(try await self.call("series", ["path": .string(path)]))
        }
        return payload
    }

    private func readDecomposition(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            self.decompositionSeries = SeriesPayload(raw)
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string("decomposition")])
            self.decompositionReading = reading["text"]?.stringValue ?? ""
        }
    }

    private func readEvents(_ path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.eventsTable = TableSummary(raw)
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string("events")])
            self.eventsReading = reading["text"]?.stringValue ?? ""
        }
    }

    func runTrend() async {
        guard let series else { return }
        ensureSeriesColumn()
        await perform {
            let raw = try await self.call("trend", [
                "path": .string(series.path), "column": .string(self.seriesColumn),
            ])
            self.trendText = raw["text"]?.stringValue ?? ""
            self.trendResult = TrendNumbers(raw, column: self.seriesColumn)
            self.completed.insert("trend")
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
                "met_cols": .array(self.covariateList.map { .string($0) }),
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
            "--out", "benchmark",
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
        pdpCurves = []
        pdpPath = nil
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
                "run": .string(run), "vars": .array(self.covariateList.map { .string($0) }),
            ])
            self.pdpCurves = raw["curves"]?.arrayValue?.compactMap(PDPCurve.init) ?? []
            self.pdpPath = raw["path"]?.stringValue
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

    /// What the Methods paragraph is written from: the normalisation that made the
    /// series on screen, else the trained model and the settings ticked now.
    func methodsInfo() -> [String: JSONValue] {
        let fit = normalisation?.fit ?? trained?.settings ?? fitSettings
        let engine = normalisation?.engine ?? normaliseEngine
        let draws = normalisation?.samples ?? samples
        let pool = normalisation == nil ? chosenPool : normalisation?.pool
        var ran: [String: JSONValue] = [:]
        // DML's trees never see the slow calendar, and it holds no test set out.
        let seen =
            engine == "dml"
            ? fit.predictors.filter { !["date_unix", "day_julian"].contains($0) }
            : fit.predictors
        var build: [String: JSONValue] = [
            "backend": .string(fit.backend),
            "covariates": .array(seen.map { .string($0) }),
            "split_method": .string(fit.split.method),
            "train_fraction": .double(fit.split.trainFraction),
            "seed": .int(fit.split.seed),
            "model_config": .object(fit.modelConfig),
            "args": .array([.null, .string(fit.target)]),
        ]
        if engine == "dml" { build["out_of_fold"] = .bool(true) }
        ran["build_model"] = .object(build)
        var step: [String: JSONValue] = ["n_samples": .int(draws)]
        if let pool {
            step["resample_rows"] = .int(pool.rows)
            if let start = pool.start { step["resample_start"] = .string(start) }
            if let end = pool.end { step["resample_end"] = .string(end) }
        }
        if engine == "dml" {
            ran["dml_normalise_frame"] = .object(step)
        } else {
            let variables =
                normalisation?.variables ?? (resampleList.isEmpty ? fit.covariates : resampleList)
            step["variables_resample"] = .array(variables.map { .string($0) })
            step["args"] = .array([.null, .null])
            ran["normalise"] = .object(step)
        }
        var infoObject: [String: JSONValue] = [
            "version": .string(self.info?.version ?? ""),
            "target": .string(fit.target),
            "ran": .object(ran),
        ]
        // The held-out scores belong to the saved model, which DML does not use.
        if engine != "dml", trained?.settings == fit,
            let test = statistic("testing"),
            let r2 = test.r2, let rmse = test.rmse, let rows = test.rows
        {
            infoObject["test"] = .object([
                "r2": .double(r2), "rmse": .double(rmse), "n": .int(rows),
            ])
        }
        if let table {
            infoObject["rows"] = .int(table.rows)
            if let start = table.start { infoObject["start"] = .string(String(start.prefix(10))) }
            if let end = table.end { infoObject["end"] = .string(String(end.prefix(10))) }
            if table.step.count == 2 {
                infoObject["step"] = .string(table.step[0])
                infoObject["step_zh"] = .string(table.step[1])
            }
        }
        return infoObject
    }

    func buildMethods() async {
        let infoObject = methodsInfo()
        await perform {
            let raw = try await self.call("methods", [
                "info": .object(infoObject), "lang": .string(self.language.rawValue),
            ])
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

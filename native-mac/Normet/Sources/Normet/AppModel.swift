import AppKit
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
    /// Where the column's visibility is kept between launches.
    static let showAssistantKey = "normet.showAssistant"
    /// Where the window's appearance is kept between launches.
    static let appearanceKey = "normet.appearance"
    /// Where the language choice is kept between launches.
    static let languageChoiceKey = "normet.languageChoice"

    /// The preferences this launch writes to; a test passes its own suite, so it
    /// never touches the analyst's.
    @ObservationIgnored private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        self.showAssistant =
            defaults.object(forKey: Self.showAssistantKey) as? Bool ?? true
        self.appearance =
            AppearanceChoice(rawValue: defaults.string(forKey: Self.appearanceKey) ?? "")
            ?? .system
        self.languageChoice =
            LanguageChoice(rawValue: defaults.string(forKey: Self.languageChoiceKey) ?? "")
            ?? .system
        self.language = self.languageChoice.resolve()
        // The remembered choice takes effect before the window is drawn.
        Self.applyAppearance(self.appearance)
    }

    // Connection
    var client: BridgeClient?
    var info: EngineInfo?
    var status: String = ""
    var errorText: String?
    /// True while the bridge is being started.
    var connecting = false
    private var launched = false
    var enginePath: String = ""
    /// A YAML config every job that accepts one reads before the page's own
    /// flags, which win. Empty sends none.
    var configPath: String = ""

    // Language
    /// The text language the views read; `languageChoice` is what the analyst
    /// chose, and Follow System resolves through it.
    var language: Language = .english

    /// What the analyst chose; the window follows the Mac until they pick.
    var languageChoice: LanguageChoice = .system {
        didSet {
            guard languageChoice != oldValue else { return }
            defaults.set(languageChoice.rawValue, forKey: Self.languageChoiceKey)
            language = languageChoice.resolve()
        }
    }

    // Appearance
    /// The window's light or dark: the Mac's until the analyst chooses, then their
    /// choice, remembered (Theme.swift's AppearanceChoice).
    var appearance: AppearanceChoice = .system {
        didSet {
            guard appearance != oldValue else { return }
            defaults.set(appearance.rawValue, forKey: Self.appearanceKey)
            Self.applyAppearance(appearance)
        }
    }

    /// Set the whole app's appearance; nil follows the Mac. AppKit gives it to every
    /// window of the app (the main one and Settings), the menus, and Theme's dynamic
    /// `NSColor`s, which resolve through the effective appearance.
    static func applyAppearance(_ choice: AppearanceChoice) {
        NSApplication.shared.appearance = choice.nsAppearance
    }

    /// Help ▸ User Manual: the book in the window's language from the checkout's
    /// docs/manual, else the copy on GitHub -- what the Qt window's Help opens
    /// (`src/normet/gui/manual.py`).
    func openManual() {
        let book = language == .chinese ? "normet_manual_zh.pdf" : "normet_manual.pdf"
        let local = URL(fileURLWithPath: enginePath)
            .appendingPathComponent("docs/manual/\(book)")
        if FileManager.default.fileExists(atPath: local.path) {
            NSWorkspace.shared.open(local)
        } else if let url = URL(
            string: "https://github.com/apai-sys/normet-py/raw/main/docs/manual/\(book)")
        {
            NSWorkspace.shared.open(url)
        }
    }

    // Table
    var examples: [ExampleTable] = []
    var table: TableSummary?
    /// The working table every job reads: the file opened, or the one an attach
    /// and the Exclude box built from it.
    var tablePath: String?
    /// The table's timestamp column when it is not named `date`; empty picks the
    /// first name the engine recognises, and `date` is the CLI's default.
    var dateColumn: String = ""
    var tableReading: String = ""
    /// The file the working table is made from: the table opened, or the last
    /// attach's result (before the Exclude box is applied).
    var sourcePath: String?
    /// The Exclude box's lines. Applying them leaves the rows out of every step.
    var exclusionText: String = ""
    var exclusionSpans: [ExclusionSpan] = []
    var rowsLeftOut: Int = 0
    /// The meteorology table last attached, and what it added.
    var metAttachment: MetAttachment?
    /// The trajectory feature table last joined, and what it added.
    var trajectoryJoin: TrajectoryJoin?
    /// The Data Studio station download: the picker table written by
    /// `station_list` (the fetch resolves codes off this file) and the merged
    /// AQ + met panel written by `station_fetch`. They are independent of the
    /// working table until the analyst opens the panel.
    var stationListTable: TableSummary?
    var stationListPath: String?
    var stationListRows: Int = 0
    var stationDataTable: TableSummary?
    var stationDataPath: String?
    var stationDataRows: Int = 0
    var stationDataStations: Int = 0
    var stationDataPollutants: [String] = []
    /// Bumped whenever the working table's rows change: a model fitted at another
    /// revision was fitted on other rows.
    var tableRevision = 0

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
    /// How Normalise was asked to work: "standard" (the trained model, averaged
    /// without random draws: the fast track), "mc" (the trained model, random draws)
    /// or "dml" (its own out-of-fold models). `effectiveEngine` is what would run.
    var normaliseEngine: String = "standard"
    /// How the fast track integrates the weather: the engine's own route
    /// ("auto"), the deterministic stratified track ("fast"), or the world
    /// model's analytical quadrature ("exact"). Monte Carlo is its own engine.
    var normaliseIntegration: String = "auto"
    /// The strata the fast track averages over.
    var normaliseStrata: Int = 160
    /// The contiguous temporal blocks the cross-fit engine predicts out of fold.
    var crossfitFolds: Int = 5
    /// Stop when the Monte-Carlo convergence criterion holds instead of drawing a
    /// fixed count (`normet.normalise_auto`). The empty tolerance and zero streak
    /// leave the engine's own defaults (3% / 3 checks, or 0.5% / 5 for "global").
    var normaliseAuto = false
    var normaliseConvergenceMetric: String = "series"
    var normaliseTolerance: String = ""
    var normaliseStreak: Int = 0
    var normaliseBatchSize: Int = 100
    var normaliseMaxSamples: Int = 5000
    /// The DML path's variance reduction and autocorrelation-aware draws.
    var normaliseControlVariates = false
    var normaliseBlockMode: String = "independent"
    var normaliseBlockHours: Int = 0
    var normaliseDMLCutoffDays: Double = 0
    var normaliseDMLHarmonics: Int = 0
    /// The chemistry engines read named species columns of the working table. An
    /// empty NO column means the table has no NO leg, which the Ox engine accepts;
    /// `oxO3Column` and `oxNO2Column` empty mean nothing can run yet.
    var oxO3Column: String = ""
    var oxNO2Column: String = ""
    var oxNOColumn: String = ""
    var oxUnit: String = "ug_m3"
    /// The primary tracers whose de-weathered trajectories condition the regime.
    var regimePrecursors: Set<String> = []
    /// Trap 1 (path_conditional): bidirectional thermal/radiative variables held fixed
    /// while pure dispersion variables are resampled conditionally P(M_disp | M_dual).
    var pathThermalVars: Set<String> = []
    var pathConditionalK: Int = 0
    var pathLogTransform: Bool = true
    var pathDecoupleDirectThermal: Bool = false
    var pathHeatingBase: String = ""
    /// Trap 1 & 3 (tracer_ratio): conservative co-emitted primary tracer column & background mode.
    var tracerColumn: String = ""
    var tracerBgMode: String = "quantile"
    /// Trap 3 (simex_eiv): model-agnostic SIMEX measurement-error debiasing settings.
    var simexNoisyVar: String = ""
    var simexNoiseSD: Double = 0.35
    var simexNoiseMode: String = "multiplicative"
    var simexExtrap: String = "quadratic"
    var simexReplicates: Int = 8
    var simexErrorAutocorr: Double = 0.0
    /// The DML settings the chemistry engines share; 0 keeps the engine's own.
    var chemCutoffDays: Double = 0
    var chemSplits: Int = 0
    /// The de-weathering engine behind the chemistry species fit: "dml"
    /// (out-of-fold), "crossfit" or "standard", as `normalise-ox` /
    /// `normalise-regime` name them.
    var chemMethod: String = "dml"
    var chemLogTransform = false
    var chemUnpaired = false
    /// Also write the engine's intermediate pairing tables beside the result.
    var chemWritePairs = false
    /// Where the analyst's choice of resampled variables differs from the engine's
    /// default, which is every predictor but the calendar.
    var resampleOverrides: [String: Bool] = [:]
    /// Where the draws come from: the "record" itself or a "custom" dataset.
    var poolSource: String = "record"
    var poolPath: String?
    var poolTable: TableSummary?
    /// Which part `decompose` attributes: "emission" or "meteorology".
    var decomposeMethod: String = "emission"
    /// How a meteorological run splits observed minus normalised among the players:
    /// "auto" (Shapley when the group field names any, else sequential), "sequential"
    /// (one at a time; the split depends on the order) or "shapley" (every order).
    var decomposeAttribution: String = "auto"
    /// Named groups as `name=col1,col2;name2=col3`, the form the CLI takes. A
    /// ticked covariate named in no group is a player of its own; empty attributes
    /// every covariate alone.
    var decomposeGroups: String = ""
    /// Also compute the second-order Grabisch–Roubens indices, from the exact
    /// Shapley coalition bank the meteorology run already evaluates.
    var decomposeInteractions: Bool = false
    /// Sampled-Shapley budgets for more than ten players; 0 keeps the exact path.
    var decomposePermutations: Int = 0
    /// Which engine attributes a meteorological decomposition: "automl" (the
    /// Model page's backend) or "chronos" (Chronos in context, `icn-decompose`).
    var decomposeEngine: String = "automl"
    /// The ICN estimate a Chronos decomposition attributes: the counterfactual
    /// "level" or the event-preserving "paired" contrast.
    var decomposeEstimate: String = "level"
    /// The Chronos zero-shot engine fits nothing, and each draw is a full
    /// forward pass, so it keeps a draw count of its own (the library's 8) rather
    /// than the tree default of 100. `chronosMode` is "deweather" (past and
    /// future weather resampled) or "icn" (future-only in-context normalisation).
    var chronosMode: String = "deweather"
    /// The ICN estimate: the counterfactual "level" or the event-preserving
    /// "paired" contrast.
    var chronosEstimate: String = "level"
    /// How the observed series is re-based onto the counterfactual weather:
    /// "auto" (the engine's own rule), "additive", "ratio", "log_ratio" or
    /// "rank".
    var chronosPairing: String = "auto"
    /// The predictive fan's point forecast: its "median" or "quantile_mean".
    var chronosPointEstimate: String = "median"
    /// Remove out-of-fold predictable structure from the ICN's factual
    /// residuals (semiparametric residual debiasing).
    var chronosDebiasResidual = false
    /// Run the ICN in log1p space, where the pairing is additive and the result
    /// cannot go negative.
    var chronosLogTransform = false
    /// Gate anchor draws by the anchor's own error, and the scale that decides how
    /// fast the gate closes.
    var chronosGateSurprise = false
    var chronosSurpriseTau: Double = 1.0
    var chronosDraws: Int = 8
    /// torch's device: "auto" (cuda, else mps, else cpu), or one named.
    var chronosDevice: String = "auto"
    /// 0 keeps the checkpoint's own context and prediction lengths.
    var chronosContextLength: Int = 0
    var chronosPredictionLength: Int = 0
    /// Empty keeps the engine's interval levels.
    var chronosQuantiles: String = ""
    /// Keep the raw draws of an ICN run, and read a stored set back instead of
    /// sampling again (the bank branch re-aggregates on CPU).
    var chronosSaveBank = false
    var chronosBankPath: String?
    /// A saved Chronos checkpoint or LoRA adapter directory; nil for the
    /// published checkpoint.
    var chronosModelPath: String?
    /// Fine-tuning the checkpoint to this record: "lora" adapts low-rank
    /// weights, "full" updates every parameter; `finetuneOutput` is the folder
    /// the adapted estimator is written to, and becomes the checkpoint when the
    /// job finishes.
    var finetuneMode: String = "lora"
    var finetuneSteps: Int = 1000
    /// 0 keeps the trainer's own batch size and learning rate.
    var finetuneBatchSize: Int = 0
    var finetuneLearningRate: Double = 0
    var finetuneOutput: String?
    /// The folder "Save checkpoint" writes the page's checkpoint (the built-in
    /// one, or the `chronosModelPath` folder) into, for reuse or archiving.
    var saveEstimatorOutput: String?
    /// The folder the last save wrote, as the card reports it.
    var saveEstimatorNote: String?
    var metHead: String = "gam"
    /// The world model's joint species list; empty fits the page's target alone.
    var worldTargets: String = ""
    var worldModelBackend: String = "separable"
    /// 0 keeps the engine's draw count.
    var worldModelSamples: Int = 0
    var worldModelMethod: String = "auto"
    var worldModelInteractions = false
    var worldModelUnpaired = false
    /// Explicit additive background C_bg mode ("none", "auto", "quantile").
    var worldModelBackground: String = "none"
    /// 0 keeps the engine's seed.
    var worldModelSeed: Int = 0
    /// The archive the last fit saved, which the rollout card loads back.
    var worldModelPath: String?
    /// The rollout window and what-ifs.
    var worldRolloutStart: String = ""
    var worldRolloutEnd: String = ""
    var worldRolloutScenario: String = ""
    var worldRolloutScale: Double = 1.0
    var worldRolloutShifts: String = ""
    var worldRolloutSpeciesScale: String = ""
    var worldRolloutBoots: Int = 0
    var worldRolloutBlockHours: Int = 24
    var worldRolloutCarryover = true
    var worldRolloutPath: String?
    var worldRolloutSummaryPath: String?
    var worldRolloutSpecies: [String] = []
    var worldRolloutSteps: Int = 0
    var worldRolloutPrimary: String = ""
    var worldRolloutMeanDiff: Double?
    var worldRolloutPct: Double?
    var worldRolloutCertRC: Double?
    var worldRolloutCertRho: Double?
    var worldRolloutCertReduction: Double?
    var worldRolloutCertReliable = false
    var worldRolloutTable: TableSummary?
    var worldRolloutSeries: SeriesPayload?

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
    var decompositionComponents: ComponentPayload?
    /// The main effects and pairwise interactions `--interactions` wrote beside
    /// the decomposition, and the engine's reading of that table.
    var decompositionInteractions: TableSummary?
    var decompositionInteractionsReading: String = ""
    /// The summary file behind those cards; the Shapley figure reads the
    /// temporal-σ and signed-mean matrices `--interactions` writes beside it.
    var decompositionInteractionsPath: String?
    /// The meteorological contributions that have a panel.
    var shownContributions: Set<String> = []
    var eventsTable: TableSummary?
    var eventsReading: String = ""
    /// The per-timestamp anomaly scores behind the episodes: the Qt Events
    /// box's score strip, drawn under the episodes table.
    var eventScoreSeries: SeriesPayload?

    // How an episode is flagged
    var eventsMethod: String = "iqr"
    var eventsK: Double = 3.0
    var eventsAlpha: Double = 0.01
    var eventsMinLength: Int = 3
    var eventsDirection: String = "both"
    /// Adaptive conformal inference for the Chronos event method.
    var eventsAdaptive = false
    var eventsContextLength: Int = 0
    var eventsPredictionLength: Int = 0

    // Trend
    var trendText: String = ""
    var trendResult: TrendNumbers?
    var trendSeasonal: String = "auto"
    var trendSegments: Int = 1
    var trendBootstrap: Int = 1000
    var trendAggregate: String = "none"
    var trendScheme: String = "moving"
    var trendEstimator: String = "ols"
    var trendBlock: Int = 0
    /// The bootstrap seed; zero keeps the engine's own, as the CLI does.
    var trendSeed: Int = 0
    var trendBreaks: [TrendSegment] = []
    var trendBreaksP: Double?
    var trendBreaksSignificant = false
    var trendBreakAt: String = ""

    // Rolling and the multi-scale family
    var rollingWindowDays: Int = 14
    var rollingStepDays: Int = 7
    var rollingSamples: Int = 100
    /// Window fits in parallel; 0 lets the engine choose.
    var rollingCores: Int = 0
    var multiscaleSeries: SeriesPayload?
    var multiscaleBands: [MultiscaleBand] = []
    var multiscaleNotes: [String] = []
    var multiscaleDominant: String?
    var multiscaleFastDays: Int = 14
    var multiscaleMesoDays: Int = 90
    var multiscaleSlowDays: Int = 365
    var multiscaleSamples: Int = 100

    // The separability certificate of the normalised series
    var separabilityText: String = ""
    var separabilityRows: [DiagnosticRow] = []
    var separabilityWarnings: [String] = []
    var separabilityWrf: Double?
    /// Whether the certificate also fits the nonlinear weather-response bound.
    var separabilityNonlinear = true
    var separabilitySeed: Int = 0
    // Trap 1 (thermal mediation RKD/HDD) and Trap 3 (diurnal EIV) audit outputs
    var mediationAuditText: String = ""
    var mediationAuditRisk: String = ""
    var mediationAuditWarnings: [String] = []
    var eivAuditText: String = ""
    var eivAuditSeverity: String = ""
    var eivAuditWarnings: [String] = []
    // Trap 3 external-validation Regression Calibration controls
    var calMetColumn: String = ""
    var calRefColumn: String = ""
    var calLogPositive: Bool = true
    var calReplace: Bool = false
    var calSummaryText: String = ""
    // Trap 3 zero-sonde latent BLH RTS Kalman fusion controls
    var fuseBlhColumn: String = ""
    var fuseWsColumn: String = ""
    var fuseTempColumn: String = ""
    var fuseKalmanTau: Double = 4.0
    var fuseReplace: Bool = false
    var fuseSummaryText: String = ""
    /// The physics features added to the working table, when they were.
    var featureAddition: FeatureAddition?
    /// The met-features job's own dials: the unit column the memory state
    /// resets per, its time constant, and the temperature unit.
    var metFeatureGroup = ""
    var metFeatureTau: Double = 12
    var metFeatureTempUnit = "auto"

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
    /// The assistant's column, shown beside the panel (as cume's is). Its choice is
    /// kept, so the window reopens as the analyst left it.
    var showAssistant = true {
        didSet { defaults.set(showAssistant, forKey: Self.showAssistantKey) }
    }
    /// The conversation outlives the column: closing the inspector keeps what was said
    /// and the agent's session; reopening it finds them.
    let assistantChat = ChatModel()
    var showPalette = false

    // Fetching meteorology for a station
    var metSite: String = ""
    var metLat: String = ""
    var metLon: String = ""
    var metFrom: String = "2020-01-01"
    var metTo: String = "2020-12-31"

    // The station download: one network's stations, then AQ + met merged.
    // "uk" reads the openair archives, "eea" the EEA reporting network and
    // "openaq" the keyed OpenAQ v3 API -- the Qt Data Studio's three families.
    var stationProvider = "uk"
    var stationSource = "aurn"
    var stationCountry = ""
    var stationKey = ""
    /// Normet pollutant names, as the archives' own column names write them.
    var stationPollutants = "PM2.5, NO2, O3"
    var stationCodes = ""
    /// Empty dates take the Qt default: three years back from today to three
    /// days ago (the archives run whole years, trimmed to the range).
    var stationFrom = ""
    var stationTo = ""
    /// "openmeteo" (ERA5, no key) or "cds" (needs ~/.cdsapirc).
    var stationMet = "openmeteo"

    // A multi-receptor footprint inversion
    var footprintSpecs: String = ""
    var transportSeries: String?
    var inversionText: String = ""
    var invertDateCol = ""
    var invertUnitCol = ""
    var invertValueCol = ""
    var invertRegionCols = ""
    var invertSpatialAlpha: Double = 0
    var invertSpatialScaleKm: Double = 0
    var invertBootstraps: Int = 0
    var invertSeed: Int = 0

    // Air-mass clustering of back-trajectories
    var clusterTdumps: String = ""
    var clusterMetric = "euclidean"
    var clusterUseRust = false
    var clusterCount = 0
    var clusterMinHours = 0
    var clusterSummarise = true
    var clusterSite = ""
    var clusterMaxClusters = 0
    var clusterPoints = 0
    var clusterZScale: Double = 0
    var clusterTolerance = ""
    var clusterDateCol = ""
    var clusterSummary: ClusterSummaryPayload?
    var clusterCentroids: ClusterCentroidPayload?
    /// The files the cluster job wrote, for the print figure.
    var clusterCentroidsPath: String?
    var clusterSummaryPath: String?
    var clusterLabelsPath: String?
    var clusterTSVPath: String?

    // A result laid out at a journal's print size (normet figure).
    var figureKind: String = "normalise"
    var figurePreset: String = "elsevier"
    /// 0 takes the guide's suggested column width.
    var figureWidth: Double = 0
    /// 0 keeps the height the figure's panels need.
    var figureHeight: Double = 0
    var figureFormat: String = "pdf"
    /// 0 keeps the format's own resolution.
    var figureDPI: Int = 0
    var figureTitle: String = ""
    /// Draw the clustered trajectories over their centroids (cluster figures).
    var figureShowTSV = false
    /// Draw the Shapley signed-mean matrix instead of the temporal σ.
    var figureShapleyMean = false
    /// Letter the figure's panels a b c, as the Qt print view does.
    var figurePanelLetters = false
    /// The lettering: a b c, (a) (b) (c), A B C or (A) (B) (C).
    var figurePanelStyle = "a"
    /// Bold panel letters, as the guides ask.
    var figurePanelBold = true
    /// The first panel's letter, for a figure that is panels c and d of a composite.
    var figurePanelStart = "a"
    /// Write chemical formulas as chemistry writes them, as the Qt print view does.
    var figureFormulas = true
    /// Where every legend sits; empty keeps the layout's place.
    var figureLegendLoc = ""
    /// 0 keeps the layout's own columns; 0 pt takes the guide's text size.
    var figureLegendColumns = 0
    var figureLegendSize: Double = 0
    /// "keep", "on" or "off": the legends' frame.
    var figureLegendFrame = "keep"
    /// 0 keeps the data lines' own width and marker size.
    var figureLineWidth: Double = 0
    var figureMarkerSize: Double = 0
    /// 0 keeps the tick labels' size; empty keeps their rotation (0 turns them flat).
    var figureTickSize: Double = 0
    var figureTickRotation = ""
    /// Where every colour bar stands; empty keeps it where drawn.
    var figureColorbarLoc = ""
    /// Pinned colour-bar size in mm; 0 on either keeps the bar's own.
    var figureColorbarWidth: Double = 0
    var figureColorbarHeight: Double = 0
    var figurePath: String?
    var figureReport: String = ""

    // A network of stations: the multisite world model's split
    var networkPanelPath: String?
    /// The pooled table's own schema; empty keeps the engine's date/ID/value.
    var networkDateCol: String = ""
    var networkUnitCol: String = ""
    var networkValueCol: String = ""
    var networkSamples: Int = 60
    /// The rank of the shared regional plume.
    var networkFactors: Int = 1
    var networkSites: NetworkPayload?

    // The Network page's embedding diagnostics, on the same pooled table:
    // Chronos vectors per site, their silhouette curve and projection.
    /// 0 takes the record's own length, capped at 2048.
    var embedContextLength: Int = 0
    var embedGroupCol: String = ""
    var embedKMin: Int = 2
    var embedKMax: Int = 11
    var embedMetric: String = "euclidean"
    var embedProjection: String = "pca"
    var embedSeed: Int = 0
    var embedVectorsPath: String?
    var embedSilhouettePath: String?
    var embedProjectionPath: String?
    var embedSummaryPath: String?
    var embedSites: Int = 0
    var embedDims: Int = 0
    var embedKScores: Int = 0
    var embedContextUsed: Int = 0
    var embedPoints: [EmbedPoint] = []
    var embedGroups: [String] = []
    var embedSilhouette: SeriesPayload?

    // A rendered HTML report of a run archive
    var reportRun: String?
    var reportTitle: String = ""
    var reportFormat: String = "html"
    /// Attach the figure laid out for print to the HTML report. Only a
    /// browser-displayable figure file can be embedded, so the switch is
    /// offered only when the last figure's format is one.
    var reportEmbedFigure = false
    /// The image formats the report can embed, by file suffix.
    static let embeddableFigureSuffixes: Set<String> = [
        "png", "jpg", "jpeg", "svg", "gif", "webp",
    ]
    var reportPath: String?
    /// The run's statistics CSV, and the decomposition and events CSVs on
    /// screen: a saved session reopens them by path.
    var runStatisticsPath: String?
    var decompositionPath: String?
    var eventsPath: String?
    /// The anomaly score strip written beside the events result, if one ran.
    var eventScorePath: String?
    /// The bash script "Save as Script" wrote, and how many commands it holds.
    var scriptPath: String?
    var scriptCount: Int = 0

    // The Data page's diagnostics of the rows kept: the chosen variable's
    // diurnal/weekly/seasonal cycles and every column's spread.
    var cycleColumn: String = ""
    var cycleProfiles: [CycleProfile] = []
    /// The chosen column over the whole table, reduced to a drawing budget.
    var recordSeries: SeriesPayload?
    var columnStats: [ColumnStats] = []
    var statsRows: Int = 0

    // Chronos gap imputation: fill one column's missing spans with the
    // checkpoint's conditional forecast, shown beside what was observed.
    var imputeColumn: String = ""
    var imputeDirection: String = "bidirectional"
    /// 0 fills every gap; otherwise only gaps no longer than this many steps.
    var imputeMaxGap: Int = 0
    var imputeUseMet = true
    /// Empty keeps the engine's 0.1,0.5,0.9 interval levels.
    var imputeQuantiles: String = ""
    var imputeCalibrate = false
    var imputePath: String?
    var imputeSeries: SeriesPayload?
    var imputeFilled: Int = 0

    // QA/QC screening of the working table's target: negatives, implausible
    // maxima, stuck sensors, IQR outliers and out-of-range meteorology, with a
    // cleaned copy and a count per check.
    /// 0 leaves the upper bound to the engine (off).
    var screenMaxValue: Double = 0
    /// 0 does not look for stuck sensors.
    var screenFlatline: Int = 6
    /// 0 leaves the Tukey fence off.
    var screenIQRRule: Double = 0
    var screenMetBounds = true
    var screenGroup: String = ""
    var screenNegative = "nan"
    /// A nonzero detection floor; 0 keeps the engine's lower bound of 0.
    var screenMinValue: Double = 0
    /// A JSON object of per-column plausibility bounds; empty uses the defaults.
    var screenBounds: String = ""
    var screenSummary: ScreenSummary?
    var screenReading: String = ""
    var screenPath: String?

    // The target's own lag structure and its lead-lag with one driver.
    var lagDriver: String = ""
    var lagMaxLag = 48
    var lagPrewhiten = true
    var lagMaxAR = 24
    var lagAlpha: Double = 0.05
    /// Empty keeps the record's own index; a pandas frequency reindexes it.
    var lagFreq: String = ""
    var lagSummary: LagSummary?
    var lagSummaryPath: String?
    var lagACF: [LagPoint] = []
    var lagPACF: [LagPoint] = []
    var lagCCF: [LagPoint] = []

    // Chronos rolling probabilistic backtest of the checkpoint itself:
    // CRPS, PIT and interval coverage by forecast lead.
    /// 0 asks the checkpoint for its own horizon and stride.
    var backtestHorizon: Int = 0
    var backtestStride: Int = 0
    var backtestCalibrate = false
    var backtestCalibrationFrac: Double = 0.5
    /// Also write every anchor's forecast beside the by-lead summary.
    var backtestPredictions = false
    var backtestSummary: String = ""
    var backtestPath: String?
    var backtestByLead: SeriesPayload?
    /// The per-anchor predictions table, when the run asked for it; the
    /// reliability curve is binned from it after the job lands.
    var backtestPredictionsPath: String?
    var backtestCalibration: CalibrationPayload?

    // The polar binning of the loaded table
    var polar: PolarPayload?
    var polarValue: String = "value"
    var polarWindDirection: String = "wd"
    var polarWindSpeed: String = "ws"
    /// The per-cell statistic: mean, median, p95 or max.
    var polarStatistic: String = "mean"
    /// The Data tab's wind view: the two roses and the polar plot, from one read.
    var windView: WindViewPayload?

    // A synthetic benchmark: a record whose true emission trajectory is known
    var benchFamily: String = "F1_additive"
    var benchDays: Int = 180
    /// The generator's dials; the zeros keep the family's own defaults.
    var benchLambda: Double = 0.5
    var benchFloorQuantile: Double = 0
    var benchSeed: Int = 0
    var benchEventStartDay: Int = 0
    var benchEventDurationDays: Int = 0
    var benchEventReductionPct: Double = 0
    var benchTrendPct: Double = 0
    var benchNoiseSD: Double = 0
    /// Score a shuffled copy too: the null R².
    var benchShuffle = true
    /// The generated record's start date and sampling frequency; empty and
    /// "h" keep the generator's own (2023-01-01, hourly).
    var benchStartDate = ""
    var benchFrequency = "h"
    var benchSeries: SeriesPayload?
    var benchmarkSeriesPath: String?
    var benchmarkScores: BenchmarkScores?
    var benchmarkScoresPath: String?
    // The world-model benchmark (no input table): the F1-F6 families, or
    // F6's interaction sweep, across the world-model variants.
    var benchWMKind = "families"
    var benchWMFamilies =
        "F1_additive, F2_multiplicative, F3_titration, F4_nonstationary, F5_transport, F6_interaction_dial"
    var benchWMLambdas = "0, 0.25, 0.5, 0.75, 1"
    var benchWMMethods = "raw_linear, log1p_linear, separable_wm"
    var benchWMDays = 45
    var benchWMSamples = 80
    var benchWMNoise = 1.2
    /// 0 keeps the harness's own seed.
    var benchWMSeed = 0
    var benchWMPath: String?
    var benchWMSummaryPath: String?
    var benchWMTable: TableSummary?
    var benchWMRows = 0
    var benchWMFamiliesDone: [String] = []
    var benchWMMethodsDone: [String] = []
    var benchWMSweep = false
    var benchWMBest: [WorldBenchBest] = []

    // Synthetic control on a panel table
    var panelPath: String?
    var treatedUnit: String = ""
    var cutoff: String = ""
    /// The estimator and the panel schema; empty fields keep the engine's
    /// defaults (all non-treated units, columns `date`/`ID`/`value`).
    var scmBackend: String = "ascm"
    /// The Bayesian simplex fit's posterior draws per chain; 1000 is the
    /// estimator's own default and is not sent.
    var scmBayesDraws: Int = 1000
    /// The mlscm AutoML dials: the backend and, for FLAML, its iteration
    /// budget. Zero keeps the engine's own budget so old refits are unchanged.
    var scmMLBackend: String = "flaml"
    var scmMLBudget = 0
    var scmDonors: String = ""
    var scmDateCol: String = ""
    var scmUnitCol: String = ""
    var scmOutcomeCol: String = ""
    var scmCovariates: String = ""
    var scmResampleVars: String = ""
    var scmDeweatherMethod: String = "dml"
    var scmSpilloverColumn: String = ""
    var scmSeries: SeriesPayload?
    var scmPath: String?
    /// The fit's own diagnostics (pre/post fit, ATT), read through the
    /// engine's SCM reading once the cutoff is known.
    var scmReadingText = ""
    /// The placebo-in-space reference distribution: the treated effect beside
    /// the placebo band, its permutation p-value and how many placebos ran.
    var scmPlaceboSeries: SeriesPayload?
    var scmPlaceboPath: String?
    var scmPlaceboP: Double?
    var scmPlaceboCount: Int = 0
    /// Abadie's RMSPE-ratio test, carried by a placebo-in-space run.
    var scmRmspeRatio: Double?
    var scmRmspeP: Double?
    var scmRmspeRank: Int?
    var scmRmspeN: Int = 0
    /// "space" refits each donor; "time" refits at earlier pseudo-cutoffs.
    var scmPlaceboPlace = "space"
    var scmPlaceboEvery = 7
    /// The shortest pre-period a time placebo's pseudo-cutoff may keep,
    /// in periods (the engine's default is 30).
    var scmPlaceboMinPre = 30
    /// Every unit fitted in turn as the treated unit: the ranked post-cutoff
    /// ATT table, with the treated unit's rank and pseudo-p among the batch.
    var scmAllTable: TableSummary?
    var scmAllPath: String?
    var scmAllSummaryPath: String?
    var scmAllPseudoP: Double?
    var scmAllRank: Int?
    var scmAllUnits: Int = 0
    /// The panel's latitude and longitude columns; the donor layout reads them.
    var scmLatCol = ""
    var scmLonCol = ""
    var scmConformalPerm = 1000
    /// Refit the synthetic control at every candidate null (the full
    /// Chernozhukov-Wüthrich-Zhu interval) instead of holding the fitted
    /// weights. Needs the panel, not just the fit's CSV.
    var scmConformalRefit = false
    /// The significance level of the fit-checks pre-trend slope test; Qt's
    /// spin box runs 0.001–0.5. The diagnostics reading quotes the engine's
    /// default (0.05), so the check itself carries the analyst's level.
    var scmPretrendAlpha = 0.05
    var scmUncertaintyMethod = "jackknife"
    var scmUncertaintyB = 200
    /// How many of the most similar units "Use as donors" takes.
    var scmSimilarityKeep = 10
    /// How the similarity card ranks units: Chronos embeddings of the
    /// pre-period, or the deweathered JEPA latent dynamics (needs the
    /// covariates field, since both the latent model and the deweathering
    /// read the meteorology).
    var scmSimilarityMethod = "embedding"
    /// The donut-hole sensitivity dials: exclusion radii in km (0 keeps the
    /// full pool) and the smallest pool a specification may keep.
    var scmDonutRadii = "0,25,50,100"
    var scmDonutMinDonors = 3
    /// The donor screen's geometric cuts (empty fields mean no cut) and the
    /// compass-sector count its bearing labels use.
    var scmScreenMinKm = ""
    var scmScreenMaxKm = ""
    var scmScreenSectors = ""
    var scmScreenNSectors = 8
    /// The prepared-panel dials: the coverage floor and the dense grid's
    /// frequency (the other knobs stay at prepare_panel's defaults).
    var scmPrepareMinCoverage = 0.65
    var scmPrepareFreq = "D"
    /// The HonestDiD dials: the restriction class on post-period trend
    /// violations, the robust CI level, an optional horizon (0 keeps every
    /// post-cutoff point) and an optional M grid.
    var scmHonestMethod = "relative_magnitude"
    var scmHonestCI = 0.95
    var scmHonestHorizon = 0
    var scmHonestGrid = ""
    /// The staggered design's dials: the treated units and their cutoffs
    /// ("A=2020-01-01, B=2021-03-01", or dates in the units' order), whether
    /// later-treated units may serve as donors while still untreated, the
    /// pooled engine, and a horizon in panel periods (0 keeps every point).
    var scmStaggeredTreated = ""
    var scmStaggeredCutoffs = ""
    var scmStaggeredIncludeNYT = false
    var scmStaggeredHorizon = 0
    var scmStaggeredBackend = "scm"
    // The inference checks' results. The tables are rebuilt from their paths
    // on restore; the numbers a path cannot carry are kept beside it.
    var scmConformalATT: Double?
    var scmConformalLow: Double?
    var scmConformalHigh: Double?
    var scmConformalP: Double?
    var scmConformalPost: Int = 0
    /// The fitted effect path on event time: pre-period below zero, post
    /// above, as `plot_event_study` draws it.
    var scmEventStudySeries: SeriesPayload?
    var scmEventStudyPath: String?
    var scmEventStudyPre: Int = 0
    var scmEventStudyPost: Int = 0
    /// The fit-checks pre-trend test at the analyst's level: the fitted slope,
    /// its p-value, the RMSPE drift and the engine's plain-language verdict.
    var scmPretrendVerdict = ""
    var scmPretrendP: Double?
    var scmPretrendDrift: Double?
    var scmPretrendN: Int = 0
    /// The HonestDiD sensitivity grid, the baseline ATT with its HAC
    /// standard error, and the two breakdown magnitudes (zero entering the
    /// robust interval and the identified set).
    var scmHonestTable: TableSummary?
    var scmHonestPath: String?
    var scmHonestPoints: [SCMHonestPoint] = []
    var scmHonestATT: Double?
    var scmHonestSE: Double?
    var scmHonestBreakdownM: Double?
    var scmHonestBreakdownMID: Double?
    var scmHonestReference: Double?
    var scmHonestPre: Int = 0
    var scmHonestPost: Int = 0
    /// The restriction class and level the table was fitted with. The dials
    /// above are the next run's; a print figure must label the result it
    /// draws, so the run records what it used.
    var scmHonestMethodDone = ""
    var scmHonestCIDone: Double?
    /// The staggered design's summary, its pooled effect and median, and the
    /// cross-unit event-study points.
    var scmStaggeredTable: TableSummary?
    var scmStaggeredPath: String?
    var scmStaggeredUnits: Int = 0
    var scmStaggeredEffect: Double?
    var scmStaggeredP: Double?
    var scmStaggeredMedian: Double?
    var scmStaggeredEventsPath: String?
    var scmStaggeredPoints: [StaggeredEventPoint] = []
    var scmLooTable: TableSummary?
    var scmLooPath: String?
    var scmUncertaintySeries: SeriesPayload?
    var scmUncertaintyPath: String?
    var scmUncertaintyMethodDone = ""
    var scmUncertaintyPct: Double?
    var scmUncertaintyATT: Double?
    var scmUncertaintyPost: Int = 0
    var scmSimilarityTable: TableSummary?
    var scmSimilarityPath: String?
    var scmSimilarityUnits: [String] = []
    var scmSpatialTable: TableSummary?
    var scmSpatialPath: String?
    var scmSpatialOffsetKm: Double?
    var scmSpatialBearing: Double?
    var scmSpatialFraction: Double?
    var scmSpatialPlaced: Int = 0
    var scmSpatialMissing: Int = 0
    /// The donut-hole refits: the ATT each exclusion radius measures, with
    /// the pool it kept, and the full table for the preview.
    var scmDonutTable: TableSummary?
    var scmDonutPath: String?
    var scmDonutPoints: [SCMDonutPoint] = []
    /// The donor screen's result: the summary table (each donor's distance,
    /// sector and drop reason) and the two pools it sorted.
    var scmScreenTable: TableSummary?
    var scmScreenPath: String?
    var scmScreenKept: [String] = []
    var scmScreenDropped: [String] = []
    /// The densified panel the prepare action wrote, ready to become the
    /// fit's panel table.
    var scmPreparedPath: String?
    var scmPreparedTable: TableSummary?
    var scmPreparedUnits = 0
    var scmPreparedRowsPerUnit = 0
    var scmPreparedDonorRatio: Double?
    // Trajectory preprocessing: the Qt trajectory window's Build and
    // receptor-grid steps, reading the tdump files the cluster card names.
    var trajPrefix = "traj_"
    var trajPhysics = true
    var trajMinHours = 0
    var trajRegionFile: String?
    /// The trajectory cards' shared physics dials: one set, as the Qt
    /// window has one physics form. Empty factor / minimum-BLH strings
    /// take the engine's defaults; the fallback height can be switched
    /// off (sent as null, which the engine distinguishes from an
    /// omission), and the multi-scale horizons are the fixed 0–12 /
    /// 12–36 / 36–72 h bins.
    var footprintBLHCoupled = true
    var footprintDecayHours = ""
    var footprintScavenging = ""
    var physicsBLHFactor = ""
    var physicsMinBLH = ""
    var physicsFallbackOn = true
    var physicsFallbackHeight = 1500.0
    var physicsHorizons = false
    /// Extra source-region files, one NAME=path (or bare path) per line;
    /// the Build card's single picker stays the first file, exactly as
    /// before, so a session without extras reproduces its old tables.
    var trajRegionFiles = ""
    var receptorSeries: String?
    var receptorValueCol = "value"
    var receptorMethod = "wcwt"
    var receptorGridRes = 0.5
    var receptorMinCount = 1
    // The single-receptor source inversion: a footprint matrix regressed on
    // an observed series. The matrix starts as the one the card above built.
    var inversionMatrix: String?
    var inversionSeries: String?
    var inversionValueCol = ""
    var inversionAlpha = ""
    var inversionNonNegative = true
    var inversionBootstraps = 0
    var inversionSeed = 0
    var inversionWindowDays = ""
    var inversionStepDays = ""
    var trajectoryFeaturesTable: TableSummary?
    var trajectoryFeaturesPath: String?
    var trajectoryFeaturesRows: Int = 0
    var trajectoryFeaturesCount: Int = 0
    var receptorGridTable: TableSummary?
    var receptorGridPath: String?
    var receptorGridMethodDone = ""
    var receptorGridMatched: Int = 0
    var receptorGridCells: Int = 0
    /// The time x region footprint matrix, with the region names it carries.
    var footprintTable: TableSummary?
    var footprintPath: String?
    var footprintTimes = 0
    var footprintRegions: [String] = []
    /// The single-receptor inversion: each region's intensity, its moving-block
    /// interval and its share of the transported total, plus the observed /
    /// predicted contributions and (with a window) the sliding intensities.
    var sourceInversionTable: TableSummary?
    var sourceInversionPath: String?
    var sourceInversionContributionsPath: String?
    var sourceInversionSeries: SeriesPayload?
    var sourceInversionRollingTable: TableSummary?
    var sourceInversionRollingPath: String?
    var sourceInversionIntercept: Double?
    var sourceInversionAlpha: Double?
    var sourceInversionR2: Double?
    var sourceInversionRMSE: Double?
    var sourceInversionNObs = 0
    var sourceInversionTop = ""
    var sourceInversionTopShare: Double?
    var sourceInversionRegionsCount = 0
    // HYSPLIT execution: the Qt trajectory window's Generate step. The app
    // only orchestrates a local hyts_std; the executable and ARL files are
    // the user's.
    var hysplitExec: String?
    var hysplitMetDir: String?
    var hysplitWorkDir: String?
    var hysplitFrom = ""
    var hysplitTo = ""
    var hysplitStepH = 6
    var hysplitLat = ""
    var hysplitLon = ""
    var hysplitHeight = 500.0
    var hysplitHoursBack = 72
    var hysplitWorkers = 1
    var hysplitMinHours = 0
    /// Generate-step extras: more receptor sites (NAME, lat, lon per
    /// line; empty keeps the single lat/lon fields), extra start heights,
    /// and the tdump diagnostics to record. They mirror the Qt window's
    /// receptor table, multi-heights line and diagnostic checks.
    var hysplitSiteList = ""
    var hysplitHeights = ""
    var hysplitDiagPressure = true
    var hysplitDiagRainfall = true
    var hysplitDiagBLH = true
    var hysplitDiagRH = true
    var hysplitDiagTemp = true
    var gdasOnMissing = "warn"
    var gdasMissing: [String] = []
    var gdasKnown = true
    var gdasHave: Int = 0
    var hysplitFeaturesTable: TableSummary?
    var hysplitFeaturesPath: String?
    var hysplitFeaturesRows: Int = 0
    var hysplitFeaturesCount: Int = 0
    var hysplitSites: Int = 0
    var hysplitTdumps: Int = 0

    // Steps that read a run archive (they are library calls, not CLI commands)
    var runArchive: String? {
        didSet { runArchiveBackend = runArchive.flatMap(Self.backend(ofArchive:)) }
    }
    /// The backend the chosen archive's sidecar names, when it has one.
    private(set) var runArchiveBackend: String?
    var rollingSeries: SeriesPayload?
    var pdpCurves: [PDPCurve] = []
    var pdpPath: String?
    /// Empty draws the ticked covariates; otherwise the comma-separated list.
    var pdpVariables: String = ""
    /// "pdp" (partial dependence) or "ale" (accumulated local effects).
    var pdpKind: String = "pdp"
    var pdpGridPoints: Int = 50
    var pdpBins: Int = 20
    // Chronos in-context dependence: the forecast model itself, with the
    // historical context held fixed and one covariate intervened on.
    /// Empty moves every numeric met covariate the estimator sees.
    var chronosPDPVars: String = ""
    var chronosPDPAnchors: Int = 8
    var chronosPDPGrid: Int = 25
    /// Zero keeps the estimator's own prediction length.
    var chronosPDPHorizon: Int = 0
    var chronosPDPRange: String = "0.01,0.99"
    var chronosPDPPastOnly: String = ""
    var chronosPDPPath: String?
    var chronosPDPTable: TableSummary?
    var chronosPDPCurves: [PDPCurve] = []
    var chronosPDPVariablesDone: [String] = []
    var chronosPDPRows: Int = 0
    var chronosPDPAnchorsUsed: Int = 0
    // White-box attention: where the target's forecast patches look.
    /// Empty takes the last horizon rows, so the card works unfilled.
    var attentionAnchor: String = ""
    /// Zero keeps the estimator's own prediction length.
    var attentionHorizon: Int = 0
    var attentionPastOnly: String = ""
    /// "all", one layer index, or comma-separated indices.
    var attentionLayers: String = "all"
    var attentionPath: String?
    var attentionTimePath: String?
    var attentionSummaryPath: String?
    var attentionGroupTable: TableSummary?
    var attentionGroups: [AttentionShare] = []
    var attentionTimeSeries: SeriesPayload?
    var attentionTargetShare: Double?
    var attentionCovariateShare: Double?
    var attentionNLayers: Int = 0
    var attentionContextPatches: Int = 0
    var attentionOutputPatches: Int = 0
    var attentionAnchorUsed: String = ""
    var uncertaintyText: String = ""
    var uncertaintyModels: Int = 5
    var uncertaintyBackend: String = "lightgbm"
    /// Comma-separated covariates the weather draws resample; empty lets the
    /// engine take every non-calendar covariate, as `normalise` does.
    var uncertaintyResample: String = ""
    /// Zero keeps the engine's seed; the ensemble's members share it.
    var uncertaintySeed: Int = 0
    /// Zero keeps the handler's single core.
    var uncertaintyCores: Int = 0
    /// A JSON object of backend settings; empty keeps the engine's short search.
    var uncertaintyModelConfig: String = ""

    /// The sidebar's selection. Optional because `List`'s single-selection binding
    /// is `Binding<Value?>`: with a non-optional one the rows highlight but the
    /// detail view never changes.
    var panel: Panel? = .overview
    var busy: Bool { job.map { !$0.isFinished } ?? false }

    private var pollTask: Task<Void, Never>?
    /// What the running `train` or `normalise` job was given, kept until it finishes.
    private var pendingFit: FitSettings?
    private var pendingRevision = 0
    private var pendingNormalise: NormaliseRecord?
    /// What the running `events` job was asked for: the score strip must score
    /// the same column at the same threshold even if the pickers move meanwhile.
    private var pendingEvents: PendingEvents?

    private struct PendingEvents: Sendable {
        var path: String
        var column: String
        var method: String
        var k: Double
    }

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
        if busy || assistantSending || assistantChat.sending,
           let current = client, await current.isRunning {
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
            // Push lines (`{"event": "assistant", "session_id": …}`) reach the chat
            // at once; polling stays the fallback if one is lost.
            await next.onEvent { [weak self] event, sessionID in
                guard event == "assistant" else { return }
                Task { @MainActor in
                    self?.assistantChat.notifyPushEvent(sessionID: sessionID)
                }
            }
            await next.onTermination { [weak self] in
                Task { @MainActor in
                    self?.assistantChat.invalidateSessionForEngineRestart()
                }
            }
            trace("connect: started")
            let info = try await next.call("info")
            trace("connect: info replied")
            let raw = try await next.call("examples")
            // Not awaited: a request still on the old engine finishes first.
            if let old = client { Task { await old.stop() } }
            // The conversation's session lived in the engine that is stopping.
            assistantChat.detach()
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
            self.forgetWorkingTable()
            await self.inspectExample(key)
        }
    }

    func load(path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.resetResults()
            self.table = TableSummary(raw)
            self.tablePath = path
            self.sourcePath = path
            self.forgetWorkingTable()
            self.tableReading = ""
            let reading = try await self.call("inspect", ["path": .string(path)])
            self.tableReading = reading["text"]?.stringValue ?? ""
            self.adoptDefaults()
            await self.loadCycles()
            await self.loadStats()
            await self.loadWindView()
            await self.loadRecord()
        }
    }

    /// A new source table: no exclusions or attachment of the last one describe it.
    private func forgetWorkingTable() {
        exclusionText = ""
        exclusionSpans = []
        rowsLeftOut = 0
        metAttachment = nil
        trajectoryJoin = nil
        tableRevision += 1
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
        decompositionComponents = nil
        shownContributions = []
        featureAddition = nil
        separabilityText = ""
        separabilityRows = []
        separabilityWarnings = []
        separabilityWrf = nil
        mediationAuditText = ""
        mediationAuditRisk = ""
        mediationAuditWarnings = []
        eivAuditText = ""
        eivAuditSeverity = ""
        eivAuditWarnings = []
        calSummaryText = ""
        fuseSummaryText = ""
        multiscaleSeries = nil
        multiscaleBands = []
        multiscaleNotes = []
        multiscaleDominant = nil
        benchmarkScores = nil
        benchmarkScoresPath = nil
        benchSeries = nil
        benchmarkSeriesPath = nil
        cvScores = nil
        cvReading = ""
        eventsTable = nil
        eventsReading = ""
        eventsPath = nil
        eventScoreSeries = nil
        eventScorePath = nil
        decompositionPath = nil
        reportPath = nil
        imputePath = nil
        imputeSeries = nil
        imputeFilled = 0
        screenSummary = nil
        screenReading = ""
        screenPath = nil
        lagSummary = nil
        lagACF = []
        lagPACF = []
        lagCCF = []
        lagSummaryPath = nil
        clusterSummary = nil
        clusterCentroids = nil
        clusterSummaryPath = nil
        clusterCentroidsPath = nil
        clusterLabelsPath = nil
        clusterTSVPath = nil
        backtestSummary = ""
        backtestPath = nil
        backtestByLead = nil
        backtestPredictionsPath = nil
        backtestCalibration = nil
        figurePath = nil
        figureReport = ""
        scmSeries = nil
        scmPath = nil
        scmReadingText = ""
        scmPlaceboSeries = nil
        scmPlaceboPath = nil
        scmPlaceboP = nil
        scmPlaceboCount = 0
        scmRmspeRatio = nil
        scmRmspeP = nil
        scmRmspeRank = nil
        scmRmspeN = 0
        scmAllTable = nil
        scmAllPath = nil
        scmAllSummaryPath = nil
        scmAllPseudoP = nil
        scmAllRank = nil
        scmAllUnits = 0
        scmConformalATT = nil
        scmConformalLow = nil
        scmConformalHigh = nil
        scmConformalP = nil
        scmConformalPost = 0
        scmEventStudySeries = nil
        scmEventStudyPath = nil
        scmEventStudyPre = 0
        scmEventStudyPost = 0
        scmPretrendVerdict = ""
        scmPretrendP = nil
        scmPretrendDrift = nil
        scmPretrendN = 0
        scmHonestTable = nil
        scmHonestPath = nil
        scmHonestPoints = []
        scmHonestATT = nil
        scmHonestSE = nil
        scmHonestBreakdownM = nil
        scmHonestBreakdownMID = nil
        scmHonestReference = nil
        scmHonestPre = 0
        scmHonestPost = 0
        scmHonestMethodDone = ""
        scmHonestCIDone = nil
        scmStaggeredTable = nil
        scmStaggeredPath = nil
        scmStaggeredUnits = 0
        scmStaggeredEffect = nil
        scmStaggeredP = nil
        scmStaggeredMedian = nil
        scmStaggeredEventsPath = nil
        scmStaggeredPoints = []
        scmLooTable = nil
        scmLooPath = nil
        scmUncertaintySeries = nil
        scmUncertaintyPath = nil
        scmUncertaintyMethodDone = ""
        scmUncertaintyPct = nil
        scmUncertaintyATT = nil
        scmUncertaintyPost = 0
        scmSimilarityTable = nil
        scmSimilarityPath = nil
        scmSimilarityUnits = []
        scmSpatialTable = nil
        scmSpatialPath = nil
        scmSpatialOffsetKm = nil
        scmSpatialBearing = nil
        scmSpatialFraction = nil
        scmSpatialPlaced = 0
        scmSpatialMissing = 0
        scmDonutTable = nil
        scmDonutPath = nil
        scmDonutPoints = []
        scmScreenTable = nil
        scmScreenPath = nil
        scmScreenKept = []
        scmScreenDropped = []
        scmPreparedPath = nil
        scmPreparedTable = nil
        scmPreparedUnits = 0
        scmPreparedRowsPerUnit = 0
        scmPreparedDonorRatio = nil
        trajectoryFeaturesTable = nil
        trajectoryFeaturesPath = nil
        trajectoryFeaturesRows = 0
        trajectoryFeaturesCount = 0
        receptorGridTable = nil
        receptorGridPath = nil
        receptorGridMethodDone = ""
        receptorGridMatched = 0
        receptorGridCells = 0
        footprintTable = nil
        footprintPath = nil
        footprintTimes = 0
        footprintRegions = []
        gdasMissing = []
        gdasKnown = true
        gdasHave = 0
        hysplitFeaturesTable = nil
        hysplitFeaturesPath = nil
        hysplitFeaturesRows = 0
        hysplitFeaturesCount = 0
        hysplitSites = 0
        hysplitTdumps = 0
        trendText = ""
        trendResult = nil
        trendBreaks = []
        trendBreaksP = nil
        trendBreaksSignificant = false
        trendBreakAt = ""
        methodsText = ""
        polar = nil
        windView = nil
        recordSeries = nil
    }

    /// Put the result files a saved session was showing back on their pages,
    /// through the same readers the finished jobs use. A file that has since
    /// been deleted leaves its card empty rather than failing the session.
    func restoreSessionResults(_ state: SessionState) async {
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        if let path = state.imputePath, exists(path) {
            await readImputeSeries(path)
            imputeFilled = state.imputeFilled
        }
        if let cleaned = state.screenPath, exists(cleaned) {
            let summary = (cleaned as NSString).deletingLastPathComponent + "/summary.json"
            if exists(summary) { await readScreen(summary: summary, cleaned: cleaned) }
        }
        if let summary = state.lagSummaryPath, exists(summary) {
            let folder = (summary as NSString).deletingLastPathComponent
            let acf = folder + "/acf.csv"
            let pacf = folder + "/pacf.csv"
            let ccf = folder + "/ccf.csv"
            if exists(acf) && exists(pacf) {
                await readLag(
                    summary: summary, acf: acf, pacf: pacf,
                    ccf: exists(ccf) ? ccf : nil)
            }
        }
        if let summary = state.clusterSummaryPath, exists(summary) {
            let centroids =
                state.clusterCentroidsPath
                ?? (summary as NSString).deletingLastPathComponent + "/cluster_centroids.csv"
            if exists(centroids) {
                await readClusters(summary: summary, centroids: centroids)
            }
        }
        if let path = state.backtestPath, exists(path) {
            await readBacktest(path)
            backtestSummary = state.backtestSummary
        }
        if let path = state.backtestPredictionsPath, exists(path) {
            await readBacktestCalibration(path)
        }
        if let path = state.figurePath, exists(path) {
            figurePath = path
            figureReport = state.figureReport
        }
        if let path = state.scmPath, exists(path) { await readSCM(path) }
        if let summary = state.scmAllSummaryPath, exists(summary) {
            await perform {
                self.scmAllSummaryPath = summary
                self.scmAllTable = TableSummary(
                    try await self.call("load", ["path": .string(summary)]))
            }
            scmAllPseudoP = state.scmAllPseudoP
            scmAllRank = state.scmAllRank
            scmAllUnits = state.scmAllUnits
        }
        if state.scmEventStudyPath != nil {
            await perform {
                // The written CSV keeps event time as a plain integer column,
                // which `series` would take for a label-poor numeric column;
                // the handler rebuilds the labelled payload from the fit.
                if let params = self.scmEventStudyParams() {
                    let raw = try await self.call("scm_event_study", params)
                    self.scmEventStudyPath = raw["path"]?.stringValue
                    self.scmEventStudySeries = SeriesPayload(raw)
                    self.scmEventStudyPre = raw["n_pre"]?.intValue ?? 0
                    self.scmEventStudyPost = raw["n_post"]?.intValue ?? 0
                }
            }
        }
        if let path = state.scmPlaceboPath, exists(path) {
            // The written table is what the placebo figure redraws; the
            // card's series came from the fit and is not persisted.
            scmPlaceboPath = path
        }
        if let path = state.scmLooPath, exists(path) {
            await perform {
                self.scmLooPath = path
                self.scmLooTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmUncertaintyPath, exists(path) {
            await perform {
                self.scmUncertaintyPath = path
                self.scmUncertaintySeries = SeriesPayload(
                    try await self.call("series", ["path": .string(path)]))
            }
        }
        if let path = state.scmSimilarityPath, exists(path) {
            await perform {
                self.scmSimilarityPath = path
                self.scmSimilarityTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmSpatialPath, exists(path) {
            await perform {
                self.scmSpatialPath = path
                self.scmSpatialTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmDonutPath, exists(path) {
            await perform {
                self.scmDonutPath = path
                self.scmDonutPoints = state.scmDonutPoints
                self.scmDonutTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmScreenPath, exists(path) {
            await perform {
                self.scmScreenPath = path
                self.scmScreenKept = state.scmScreenKept
                self.scmScreenDropped = state.scmScreenDropped
                self.scmScreenTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmHonestPath, exists(path) {
            await perform {
                self.scmHonestPath = path
                self.scmHonestPoints = state.scmHonestPoints
                self.scmHonestATT = state.scmHonestATT
                self.scmHonestSE = state.scmHonestSE
                self.scmHonestBreakdownM = state.scmHonestBreakdownM
                self.scmHonestBreakdownMID = state.scmHonestBreakdownMID
                self.scmHonestReference = state.scmHonestReference
                self.scmHonestPre = state.scmHonestPre
                self.scmHonestPost = state.scmHonestPost
                self.scmHonestMethodDone = state.scmHonestMethodDone
                self.scmHonestCIDone = state.scmHonestCIDone
                self.scmHonestTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.scmStaggeredPath, exists(path) {
            await perform {
                self.scmStaggeredPath = path
                self.scmStaggeredUnits = state.scmStaggeredUnits
                self.scmStaggeredEffect = state.scmStaggeredEffect
                self.scmStaggeredP = state.scmStaggeredP
                self.scmStaggeredMedian = state.scmStaggeredMedian
                self.scmStaggeredEventsPath = state.scmStaggeredEventsPath
                self.scmStaggeredPoints = state.scmStaggeredPoints
                self.scmStaggeredTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.worldRolloutPath, exists(path) {
            await perform {
                self.worldRolloutPath = path
                self.worldRolloutSummaryPath = state.worldRolloutSummaryPath
                self.worldRolloutSpecies = state.worldRolloutSpecies
                self.worldRolloutSteps = state.worldRolloutSteps
                self.worldRolloutPrimary = state.worldRolloutPrimary
                self.worldRolloutMeanDiff = state.worldRolloutMeanDiff
                self.worldRolloutPct = state.worldRolloutPct
                self.worldRolloutCertRC = state.worldRolloutCertRC
                self.worldRolloutCertRho = state.worldRolloutCertRho
                self.worldRolloutCertReduction = state.worldRolloutCertReduction
                self.worldRolloutCertReliable = state.worldRolloutCertReliable
                self.worldRolloutTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
                self.worldRolloutSeries = SeriesPayload(
                    try await self.call("series", ["path": .string(path)]))
            }
        }
        if let model = state.worldModelPath, exists(model) { worldModelPath = model }
        if let path = state.scmPreparedPath, exists(path) {
            await perform {
                self.scmPreparedPath = path
                self.scmPreparedUnits = state.scmPreparedUnits
                self.scmPreparedRowsPerUnit = state.scmPreparedRowsPerUnit
                self.scmPreparedDonorRatio = state.scmPreparedDonorRatio
                self.scmPreparedTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.trajectoryFeaturesPath, exists(path) {
            await perform {
                self.trajectoryFeaturesPath = path
                self.trajectoryFeaturesTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.receptorGridPath, exists(path) {
            await perform {
                self.receptorGridPath = path
                self.receptorGridTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.footprintPath, exists(path) {
            await perform {
                self.footprintPath = path
                self.footprintTimes = state.footprintTimes
                self.footprintRegions = state.footprintRegions
                self.footprintTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.sourceInversionPath, exists(path) {
            await perform {
                self.sourceInversionPath = path
                self.sourceInversionContributionsPath = state.sourceInversionContributionsPath
                self.sourceInversionRollingPath = state.sourceInversionRollingPath
                self.sourceInversionIntercept = state.sourceInversionIntercept
                self.sourceInversionAlpha = state.sourceInversionAlpha
                self.sourceInversionR2 = state.sourceInversionR2
                self.sourceInversionRMSE = state.sourceInversionRMSE
                self.sourceInversionNObs = state.sourceInversionNObs
                self.sourceInversionTop = state.sourceInversionTop
                self.sourceInversionTopShare = state.sourceInversionTopShare
                self.sourceInversionRegionsCount = state.sourceInversionRegionsCount
                self.sourceInversionTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
                if let contributions = state.sourceInversionContributionsPath,
                    exists(contributions)
                {
                    self.sourceInversionSeries = SeriesPayload(
                        try await self.call("series", ["path": .string(contributions)]))
                }
                if let rolling = state.sourceInversionRollingPath, exists(rolling) {
                    self.sourceInversionRollingTable = TableSummary(
                        try await self.call("load", ["path": .string(rolling)]))
                }
            }
        }
        if let path = state.hysplitFeaturesPath, exists(path) {
            await perform {
                self.hysplitFeaturesPath = path
                self.hysplitFeaturesTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
                self.hysplitFeaturesRows = state.hysplitFeaturesRows
                self.hysplitFeaturesCount = state.hysplitFeaturesCount
                self.hysplitSites = state.hysplitSites
                self.hysplitTdumps = state.hysplitTdumps
            }
        }
        if let path = state.benchmarkSeriesPath, exists(path) {
            benchSeries = await readSeries(path)
        }
        if let path = state.benchmarkScoresPath, exists(path) {
            await readScores(path)
        }
        if let path = state.benchWMPath, exists(path) {
            await perform {
                self.benchWMPath = path
                self.benchWMSummaryPath = state.benchWMSummaryPath
                self.benchWMRows = state.benchWMRows
                self.benchWMFamiliesDone = state.benchWMFamiliesDone
                self.benchWMMethodsDone = state.benchWMMethodsDone
                self.benchWMSweep = state.benchWMSweep
                self.benchWMBest = state.benchWMBest
                self.benchWMTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.chronosPDPPath, exists(path) {
            await perform {
                self.chronosPDPPath = path
                self.chronosPDPCurves = state.chronosPDPCurves
                self.chronosPDPVariablesDone = state.chronosPDPVariablesDone
                self.chronosPDPRows = state.chronosPDPRows
                self.chronosPDPAnchorsUsed = state.chronosPDPAnchorsUsed
                self.chronosPDPTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.attentionPath, exists(path) {
            await perform {
                self.attentionPath = path
                self.attentionTimePath = state.attentionTimePath
                self.attentionSummaryPath = state.attentionSummaryPath
                self.attentionGroups = state.attentionGroups
                self.attentionTimeSeries = state.attentionTimeSeries
                self.attentionTargetShare = state.attentionTargetShare
                self.attentionCovariateShare = state.attentionCovariateShare
                self.attentionNLayers = state.attentionNLayers
                self.attentionContextPatches = state.attentionContextPatches
                self.attentionOutputPatches = state.attentionOutputPatches
                self.attentionAnchorUsed = state.attentionAnchorUsed
                self.attentionGroupTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
            }
        }
        if let path = state.embedVectorsPath, exists(path) {
            await perform {
                self.embedVectorsPath = path
                self.embedSilhouettePath = state.embedSilhouettePath
                self.embedProjectionPath = state.embedProjectionPath
                self.embedSummaryPath = state.embedSummaryPath
                self.embedSites = state.embedSites
                self.embedDims = state.embedDims
                self.embedKScores = state.embedKScores
                self.embedContextUsed = state.embedContextUsed
                self.embedPoints = state.embedPoints
                self.embedGroups = state.embedGroups
                self.embedSilhouette = state.embedSilhouette
            }
        }
        if let path = state.stationListPath, exists(path) {
            await perform {
                self.stationListPath = path
                self.stationListTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
                self.stationListRows = state.stationListRows
            }
        }
        if let path = state.stationDataPath, exists(path) {
            await perform {
                self.stationDataPath = path
                self.stationDataTable = TableSummary(
                    try await self.call("load", ["path": .string(path)]))
                self.stationDataRows = state.stationDataRows
                self.stationDataStations = state.stationDataStations
                self.stationDataPollutants = state.stationDataPollutants
            }
        }
        if let path = state.eventScorePath, exists(path) {
            await readEventScoreSeries(path)
        }
    }

    private func inspectExample(_ key: String) async {
        guard let raw = try? await call("materialise", ["example": .string(key)]) else { return }
        if let path = raw["path"]?.stringValue {
            self.tablePath = path
            self.sourcePath = path
            if let reading = try? await call("inspect", ["path": .string(path)]) {
                self.tableReading = reading["text"]?.stringValue ?? ""
            }
        }
        self.adoptDefaults()
        await self.loadCycles()
        await self.loadStats()
    }

    private func adoptDefaults() {
        target = table?.targetFields.first?.name ?? table?.numericFields.first?.name ?? ""
        covariates = Set(table?.metFields.map(\.name) ?? [])
        timeVariables = Set(Self.calendarVariables)
        // A new table: the chemistry selectors start from its own species columns.
        oxO3Column = ""
        oxNO2Column = ""
        oxNOColumn = ""
        regimePrecursors = []
        pathThermalVars = []
        tracerColumn = ""
        simexNoisyVar = ""
        calMetColumn = ""
        calRefColumn = ""
        fuseBlhColumn = ""
        fuseWsColumn = ""
        fuseTempColumn = ""
        ensureChemistryColumns()
        // The Ox engine takes the NO leg when the table has one; "(none)" is
        // the analyst's explicit choice and is never overwritten.
        if oxNOColumn.isEmpty && numericColumns.contains("NO") { oxNOColumn = "NO" }
        ensurePolarColumns()
        cycleProfiles = []
        columnStats = []
        statsRows = 0
        imputePath = nil
        imputeSeries = nil
        imputeFilled = 0
        backtestSummary = ""
        backtestPath = nil
        backtestByLead = nil
        backtestPredictionsPath = nil
        backtestCalibration = nil
        ensureCycleColumn()
    }

    /// Keep the cycle picker on a numeric column the table has; a new table's
    /// target is the natural first choice.
    private func ensureCycleColumn() {
        let names = table?.numericFields.map(\.name) ?? []
        if !names.contains(cycleColumn) {
            cycleColumn = table?.targetFields.first?.name ?? names.first ?? ""
        }
        if !names.contains(imputeColumn) {
            imputeColumn = table?.targetFields.first?.name ?? names.first ?? ""
        }
    }

    /// The chosen variable's diurnal, weekly and seasonal profiles over the rows
    /// kept; a record whose time step shows no cycle answers none.
    func loadCycles() async {
        guard let path = tablePath, !cycleColumn.isEmpty else {
            cycleProfiles = []
            return
        }
        await perform {
            let raw = try await self.call(
                "cycles",
                ["path": .string(path), "columns": .array([.string(self.cycleColumn)])])
            self.cycleProfiles = (raw["cycles"]?.arrayValue ?? []).compactMap(CycleProfile.init)
        }
    }

    /// Every column's count, missing share and spread over the rows kept.
    func loadStats() async {
        guard let path = tablePath else { return }
        await perform {
            let raw = try await self.call("stats", ["path": .string(path)])
            self.statsRows = raw["rows"]?.intValue ?? 0
            self.columnStats = (raw["columns"]?.arrayValue ?? []).compactMap(ColumnStats.init)
        }
    }

    /// The Data tab's wind view: the wind and pollution roses and the polar
    /// plot, from one read of the table. A table without wind answers
    /// `hasWind` false and the card says what to add, as the Qt page does.
    func loadWindView() async {
        guard let path = tablePath else {
            windView = nil
            return
        }
        ensurePolarColumns()
        await perform {
            let raw = try await self.call(
                "wind",
                [
                    "path": .string(path),
                    "value_col": .string(self.polarValue),
                    "ws_col": .string(self.polarWindSpeed),
                    "wd_col": .string(self.polarWindDirection),
                ])
            self.windView = WindViewPayload(raw)
        }
    }

    /// The Data page's record view: the chosen column over the whole table,
    /// reduced to what a chart can draw, as the Qt data tab's Overview.
    func loadRecord() async {
        guard let path = tablePath, !cycleColumn.isEmpty else {
            recordSeries = nil
            return
        }
        await perform {
            let raw = try await self.call(
                "series",
                ["path": .string(path), "columns": .array([.string(self.cycleColumn)])])
            self.recordSeries = SeriesPayload(raw)
        }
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

    /// Whether the backend ticked on Model is the world model.
    var usesWorldModel: Bool { backend == FitSettings.worldModel }

    /// What is wrong with the training settings of the chosen backend, if anything.
    var trainingProblem: (String, String)? {
        let own: (String, String)? =
            switch backend {
            case "flaml": flaml.problem
            case "lightgbm": lightgbm.problem
            default: nil
            }
        return own ?? split.problem
    }

    /// Put the chosen backend's settings and the data split back to the defaults.
    func restoreTrainingDefaults() {
        switch backend {
        case "flaml": flaml = FlamlSettings()
        case "lightgbm": lightgbm = LightGBMSettings()
        default: break
        }
        split = SplitSettings()
    }

    var trainingIsDefault: Bool {
        let backendIsDefault =
            switch backend {
            case "flaml": flaml == FlamlSettings()
            case "lightgbm": lightgbm == LightGBMSettings()
            default: true
            }
        return backendIsDefault && split == SplitSettings()
    }

    /// A tree model's emission decomposition attributes the signal to the calendar
    /// predictors, so it needs at least one of them; the world model has its own,
    /// and Chronos in context fits nothing.
    var canDecompose: Bool {
        if decomposeChronos {
            return zeroShotReady && decomposeGroupsProblem == nil
        }
        return canFit && (decomposeMethod != "emission" || usesWorldModel || !timeList.isEmpty)
            && decomposeGroupsProblem == nil
    }

    /// Chronos in context attributes a meteorological split directly from the
    /// met columns; it is the alternative to the Model page's AutoML backend.
    var decomposeChronos: Bool {
        decomposeMethod == "meteorology" && decomposeEngine == "chronos"
    }

    /// Only the tree models' meteorological decomposition samples; the others
    /// average without random draws.
    var decompositionDraws: Bool {
        decomposeMethod == "meteorology" && !usesWorldModel && !decomposeChronos
    }

    /// Whether this run attributes to named meteorological players, which is where
    /// the attribution order and the groups apply; the emission split and the
    /// world model's own decomposition do not.
    var decomposeNamesPlayers: Bool {
        decomposeMethod == "meteorology" && (decomposeChronos || !usesWorldModel)
    }

    /// The groups the field names, in its order, merging repeated names; a
    /// covariate in no group is a player of its own. Empty when the field is.
    private var namedDecomposeGroups: [(name: String, members: [String])] {
        var order: [String] = []
        var byName: [String: [String]] = [:]
        for raw in decomposeGroups.split(separator: ";", omittingEmptySubsequences: true) {
            let part = raw.trimmingCharacters(in: .whitespaces)
            guard let equals = part.firstIndex(of: "=") else { continue }
            let name = String(part[..<equals]).trimmingCharacters(in: .whitespaces)
            let members = part[part.index(after: equals)...]
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            guard !name.isEmpty, !members.isEmpty else { continue }
            if byName[name] == nil { order.append(name) }
            byName[name, default: []] += members
        }
        return order.map { ($0, byName[$0] ?? []) }
    }

    /// How many players the engine will attribute to: one per named group, plus
    /// one for each ticked covariate the field leaves out.
    var decomposePlayerCount: Int {
        guard decomposeNamesPlayers else { return 0 }
        let groups = namedDecomposeGroups
        let grouped = Set(groups.flatMap { $0.members })
        return groups.count + covariateList.filter { !grouped.contains($0) }.count
    }

    /// The attribution the engine will use: "auto" resolves to Shapley when the
    /// field groups any player, else sequential — the library's own rule.
    var decomposeEffectiveAttribution: String {
        guard decomposeNamesPlayers else { return "sequential" }
        if decomposeAttribution != "auto" { return decomposeAttribution }
        return namedDecomposeGroups.isEmpty ? "sequential" : "shapley"
    }

    /// Why the engine would reject the group field, in words; nil when it is usable.
    /// The library is the authority — this mirrors its checks so the run button
    /// says why before a minute-long fit fails.
    var decomposeGroupsProblem: String? {
        guard decomposeNamesPlayers else { return nil }
        let text = decomposeGroups.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            let reserved: Set<String> = [
                "date", "observed", "predicted", "emi_total", "met_total", "met_explained",
                "met_base", "met_noise", "residual",
            ]
            var owner: [String: String] = [:]
            for raw in text.split(separator: ";", omittingEmptySubsequences: true) {
                let part = raw.trimmingCharacters(in: .whitespaces)
                guard let equals = part.firstIndex(of: "=") else {
                    return language.text(
                        "Write each group as name=column,column, groups separated by semicolons",
                        "每组写成 名称=列,列，组之间用分号分隔")
                }
                let name = String(part[..<equals]).trimmingCharacters(in: .whitespaces)
                let members = part[part.index(after: equals)...]
                    .split(separator: ",")
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
                guard !name.isEmpty, !members.isEmpty else {
                    return language.text(
                        "Every group needs a name and at least one column",
                        "每组都需要名称和至少一列")
                }
                if reserved.contains(name) {
                    return language.text(
                        "\(name) is a result column; rename the group",
                        "\(name) 是结果列名，请给组换个名称")
                }
                for member in members {
                    if !covariateList.contains(member) {
                        return language.text(
                            "\(member) is not a ticked covariate", "\(member) 不是已勾选的协变量")
                    }
                    if let previous = owner[member], previous != name {
                        return language.text(
                            "\(member) is in two groups (\(previous) and \(name))",
                            "\(member) 同时出现在两个组（\(previous) 和 \(name)）")
                    }
                    owner[member] = name
                }
            }
        }
        if (decomposeEffectiveAttribution == "shapley" || decomposeInteractions)
            && decomposePlayerCount > 10
        {
            return language.text(
                "Exact Shapley over \(decomposePlayerCount) players needs "
                    + "2^\(decomposePlayerCount) normalisations; group them into at most 10",
                "精确 Shapley 对 \(decomposePlayerCount) 个参与者需要 2^\(decomposePlayerCount) 次"
                    + "归一化；请分成不超过 10 个组")
        }
        return nil
    }

    /// Put each recognised covariate in its physical group — wind; temperature and
    /// humidity; boundary layer and pressure; sky and rain — the preset the Qt
    /// window's group editor uses. Unrecognised variables are left alone.
    func suggestDecomposeGroups() {
        let presets: [(name: String, members: Set<String>)] = [
            (
                "Wind",
                ["ws", "wd", "u10", "v10", "u", "v", "wind", "ws_era5", "wd_era5", "wspd", "wdir"]
            ),
            (
                "Temperature and humidity",
                [
                    "t2m", "temp", "d2m", "rh", "rh2m", "temp_era5", "temperature", "humidity",
                    "q", "dewpoint",
                ]
            ),
            (
                "Boundary layer and pressure",
                ["blh", "pblh", "sp", "msl", "pressure", "atmos_pres", "slp"]
            ),
            (
                "Sky and rain",
                ["tcc", "ssrd", "tp", "cloud", "radiation", "rain", "precip", "precipitation"]
            ),
        ]
        var order: [String] = []
        var byName: [String: [String]] = [:]
        for column in covariateList {
            let key = column.lowercased()
            guard let preset = presets.first(where: { $0.members.contains(key) }) else { continue }
            if byName[preset.name] == nil { order.append(preset.name) }
            byName[preset.name, default: []].append(column)
        }
        decomposeGroups = order
            .map { "\($0)=\((byName[$0] ?? []).joined(separator: ","))" }
            .joined(separator: "; ")
    }

    /// The table's numeric columns, as the chemistry selectors offer them.
    var numericColumns: [String] { table?.numericFields.map(\.name) ?? [] }

    /// Keep the chemistry selectors on columns the table has, and seed the
    /// precursor ticks with the usual primary tracers when none are ticked.
    func ensureChemistryColumns() {
        let names = numericColumns
        guard !names.isEmpty else { return }
        if !names.contains(oxO3Column) { oxO3Column = names.contains("O3") ? "O3" : "" }
        if !names.contains(oxNO2Column) { oxNO2Column = names.contains("NO2") ? "NO2" : "" }
        if !oxNOColumn.isEmpty && !names.contains(oxNOColumn) { oxNOColumn = "" }
        regimePrecursors.formIntersection(names)
        if regimePrecursors.isEmpty {
            let usual: Set<String> = ["NO2", "NO", "NOX", "CO", "SO2"]
            regimePrecursors = Set(names.filter { usual.contains($0.uppercased()) })
        }
        pathThermalVars.formIntersection(names)
        if pathThermalVars.isEmpty {
            let thermalNames: Set<String> = [
                "T2M", "TEMP", "AIR_TEMP", "TEMPERATURE", "SSRD", "SRAD", "RH", "D2M",
            ]
            pathThermalVars = Set(names.filter { thermalNames.contains($0.uppercased()) })
        }
        if !names.contains(tracerColumn) {
            let tracerOrder = ["CO", "NOx", "NOX", "NO", "Rn222", "RN222"]
            tracerColumn = tracerOrder.first(where: names.contains) ?? ""
        }
        if !names.contains(simexNoisyVar) {
            let noisyOrder = ["blh", "BLH", "ws", "WS"]
            simexNoisyVar = noisyOrder.first(where: names.contains) ?? (names.first ?? "")
        }
        if !names.contains(calMetColumn) {
            calMetColumn = ["blh", "BLH", "ws", "WS"].first(where: names.contains) ?? ""
        }
        if !names.contains(calRefColumn) {
            calRefColumn =
                names.first(where: { col in
                    let lo = col.lowercased()
                    return col != calMetColumn
                        && (lo.contains("sonde") || lo.contains("lidar") || lo.contains("ref"))
                }) ?? ""
        }
        if !names.contains(fuseBlhColumn) {
            fuseBlhColumn = ["blh", "BLH"].first(where: names.contains) ?? ""
        }
        if !names.contains(fuseWsColumn) {
            fuseWsColumn = ["ws", "WS", "wind_speed"].first(where: names.contains) ?? ""
        }
        if !names.contains(fuseTempColumn) {
            fuseTempColumn =
                ["t2m", "T2M", "temp", "air_temp", "temperature"].first(where: names.contains) ?? ""
        }
    }

    /// Keep the polar pickers on columns the table has.
    ///
    /// Wind is looked for under the names the Qt window searches (case
    /// ignored), and a table of u10/v10 components selects the pair the
    /// bridge makes ws/wd from; only a table with no wind at all falls back
    /// to its first column, where the bridge's reply names the problem. A
    /// pair already on the table is kept, so a deliberate choice survives a
    /// revisit of the page.
    func ensurePolarColumns() {
        let names = table?.numericFields.map(\.name) ?? []
        guard !names.isEmpty else { return }
        let lower = Dictionary(names.map { ($0.lowercased(), $0) }, uniquingKeysWith: { a, _ in a })
        func named(_ candidates: [String]) -> String? {
            candidates.lazy.compactMap { lower[$0] }.first
        }
        let speedNames = ["ws", "wind_speed", "windspeed", "ws10", "wspd"]
        let directionNames = ["wd", "wind_direction", "winddir", "wd10", "wdir"]
        if !names.contains(polarWindSpeed) || !names.contains(polarWindDirection) {
            let speed = named(speedNames)
            let direction = named(directionNames)
            let u = named(["u10"])
            let v = named(["v10"])
            if let speed, let direction {
                polarWindSpeed = speed
                polarWindDirection = direction
            } else if let u, let v {
                polarWindSpeed = u
                polarWindDirection = v
            } else {
                if !names.contains(polarWindSpeed) {
                    polarWindSpeed = speed ?? names[0]
                }
                if !names.contains(polarWindDirection) {
                    polarWindDirection = direction ?? names[0]
                }
            }
        }
        if !names.contains(polarValue) {
            polarValue = names.contains(target) ? target : names[0]
        }
    }

    /// Whether the table carries wind under any name the bridge recognises.
    var tableHasWind: Bool {
        let lower = Set((table?.numericFields.map(\.name) ?? []).map { $0.lowercased() })
        let names = ["ws", "wind_speed", "windspeed", "ws10", "wspd"]
            + ["wd", "wind_direction", "winddir", "wd10", "wdir", "u10", "v10"]
        return names.contains { lower.contains($0) }
    }

    /// Keep the trend's column on one the current series has.
    func ensureSeriesColumn() {
        guard let columns = series?.columns.keys.sorted(), !columns.isEmpty,
              !columns.contains(seriesColumn)
        else { return }
        // The long-term pseudo-column is not in the table: it is
        // date_unix + emi_base, so it stays valid wherever those columns are.
        if seriesColumn == "long-term",
           columns.contains("date_unix"), columns.contains("emi_base")
        { return }
        seriesColumn = columns.first { $0 == "normalised" }
            ?? columns.first { $0.contains("normalised") } ?? columns[0]
    }

    /// Whether the open series table is an emission decomposition, whose
    /// separated long-term component the trend and events pickers offer.
    var hasLongTermSeries: Bool {
        guard let columns = series?.columns else { return false }
        return columns["date_unix"] != nil && columns["emi_base"] != nil
    }

    // MARK: - Normalise settings

    /// What a fit started now would be given. The world model takes neither calendar
    /// predictors nor hyperparameters.
    var fitSettings: FitSettings {
        let config: [String: JSONValue] =
            switch backend {
            case "flaml": flaml.modelConfig
            case "lightgbm": lightgbm.modelConfig
            default: [:]
            }
        return FitSettings(
            table: tablePath ?? "", target: target, covariates: covariateList,
            timeVariables: usesWorldModel ? [] : timeList, backend: backend, split: split,
            modelConfig: config)
    }

    /// The trained model's statistics on one split: "training" or "testing".
    func statistic(_ split: String) -> FitStatistic? {
        fitStatistics.first { $0.split == split }
    }

    /// The trained model no longer matches what is ticked on Model, or was fitted
    /// on another revision of the working table.
    var modelIsStale: Bool {
        trained.map { $0.settings != fitSettings || $0.tableRevision != tableRevision }
            ?? false
    }

    /// The series on screen came from a model that has since been replaced.
    var seriesIsFromEarlierModel: Bool {
        guard let used = normalisation?.modelRun, let current = trained?.runPath else {
            return false
        }
        return used != current
    }

    /// The methods that can be chosen now. Monte Carlo is offered for a tree model;
    /// DML, Ox–NOx and the regime engine fit tree models of their own with the
    /// backend ticked on Model, so they need no trained model either. Chronos is
    /// zero-shot: it is never trained and can run beside any backend.
    var normaliseEngines: [String] {
        var engines = ["standard", "chronos"]
        if trained?.settings.isWorldModel != true { engines.append("mc") }
        if !usesWorldModel {
            engines += ["dml", "crossfit", "ox", "regime", "path", "tracer", "simex"]
        }
        return engines
    }

    /// The method a run would use: the one asked for, where it can be had.
    var effectiveEngine: String {
        normaliseEngines.contains(normaliseEngine) ? normaliseEngine : "standard"
    }

    /// Chronos zero-shot: nothing is trained, the checkpoint conditions on the
    /// meteorology, and the weather is marginalised by resampling.
    var zeroShotEngine: Bool { effectiveEngine == "chronos" }

    /// Engines that take their resample values from the working table itself and
    /// never from a separate dataset: the chemistry, causal-physics engines and Chronos.
    var tableOnlyEngine: Bool { chemistryEngine || causalPhysicsEngine || zeroShotEngine }

    /// The zero-shot run's own readiness: a target and the meteorological
    /// covariates to condition on, with no model to train first.
    var zeroShotReady: Bool {
        tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty && !busy
    }

    /// What the Chronos engine still needs from the table, in words.
    var zeroShotProblem: (String, String)? {
        guard zeroShotEngine else { return nil }
        if fitSettings.target.isEmpty {
            return (
                language.text("Choose a target", "请选择目标列"),
                language.text(
                    "Chronos forecasts the target on the Model page.",
                    "Chronos 预测“模型”页选择的目标。")
            )
        }
        if covariateList.isEmpty {
            return (
                language.text("Tick the meteorological covariates", "请勾选气象协变量"),
                language.text(
                    "Chronos conditions on the met columns; with none, the run is a plain forecast rather than a normalisation.",
                    "Chronos 以气象列为条件；一列都没有时只是普通预测而非归一化。")
            )
        }
        return nil
    }

    /// Fine-tuning needs the table, the met covariates and a folder to write the
    /// adapted checkpoint to; it does not need a trained model.
    var canFinetune: Bool {
        tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty
            && !(finetuneOutput ?? "").isEmpty && !busy
    }

    /// What the adaptation still needs, in words.
    var finetuneProblem: (String, String)? {
        if fitSettings.target.isEmpty {
            return (
                language.text("Choose a target", "请选择目标列"),
                language.text(
                    "The checkpoint adapts to this record's target.",
                    "检查点适配当前记录的目标列。")
            )
        }
        if covariateList.isEmpty {
            return (
                language.text("Tick the meteorological covariates", "请勾选气象协变量"),
                language.text(
                    "The adapted checkpoint conditions on the same meteorology.",
                    "适配后的检查点以相同气象列为条件。")
            )
        }
        if (finetuneOutput ?? "").isEmpty {
            return (
                language.text("Choose an output folder", "请选择输出目录"),
                language.text(
                    "The adapted checkpoint is written there and used from then on.",
                    "适配后的检查点写到该目录，并在完成后直接使用。")
            )
        }
        return nil
    }

    /// The integration the fast track would use: "exact" is the world model's
    /// analytical quadrature, and a choice left from a world model falls back.
    var effectiveIntegration: String {
        normaliseIntegration == "exact" && trained?.settings.isWorldModel != true
            ? "auto" : normaliseIntegration
    }

    /// The engines that fit their own models on the table instead of using the
    /// trained one.
    var normaliseFitsItsOwnModel: Bool {
        ["dml", "crossfit", "ox", "regime", "path", "tracer", "simex"].contains(effectiveEngine)
    }

    /// The two engines of the chemistry module: they read species columns rather
    /// than the model's target, and take their resample values from the table.
    var chemistryEngine: Bool { ["ox", "regime"].contains(effectiveEngine) }

    /// First-principles causal-physics engines addressing Trap 1 (over-adjustment)
    /// and Trap 3 (measurement-error attenuation): path-conditional, tracer-ratio,
    /// and SIMEX EIV debiasing.
    var causalPhysicsEngine: Bool { ["path", "tracer", "simex"].contains(effectiveEngine) }

    /// A world model resamples all of its meteorology together: nothing to tick.
    var resamplesAllTogether: Bool {
        !["dml", "crossfit"].contains(effectiveEngine)
            && !zeroShotEngine && trained?.settings.isWorldModel == true
    }

    /// The predictors a normalisation can resample: the trained model's, or, for the
    /// engines that fit their own, the ones ticked on Model. DML keeps the slow
    /// calendar in its own baseline, so its trees never see it; the chemistry
    /// engines and Chronos take the meteorological covariates only.
    var normalisePredictors: [String] {
        if effectiveEngine == "dml" || effectiveEngine == "crossfit" {
            return predictorList.filter { !["date_unix", "day_julian"].contains($0) }
        }
        if tableOnlyEngine { return covariateList }
        return trained?.settings.predictors ?? []
    }

    func resamples(_ name: String) -> Bool {
        resampleOverrides[name] ?? !Self.calendarVariables.contains(name)
    }

    var resampleList: [String] {
        resamplesAllTogether ? normalisePredictors : normalisePredictors.filter(resamples)
    }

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
        guard effectiveEngine == "dml" || effectiveEngine == "crossfit",
            poolSource == "custom", let pool = poolTable
        else {
            return false
        }
        return !pool.columns.contains("date")
    }

    private var poolReady: Bool {
        // The chemistry engines and Chronos take their resample values from the
        // table itself; their commands have no separate dataset option.
        if tableOnlyEngine { return true }
        return poolSource == "record" || (poolTable != nil && poolMissing.isEmpty && !poolNeedsDate)
    }

    /// What the chosen chemistry engine still needs from the table.
    var chemistryProblem: (String, String)? {
        switch effectiveEngine {
        case "ox":
            if oxO3Column.isEmpty || oxNO2Column.isEmpty {
                return (
                    language.text("Choose the O3 and NO2 columns", "请选择 O3 和 NO2 列"),
                    language.text(
                        "The conserved Ox engine reads ozone and nitrogen dioxide from the table.",
                        "守恒 Ox 引擎从数据表读取臭氧和二氧化氮。")
                )
            }
            if oxO3Column == oxNO2Column {
                return (
                    language.text("O3 and NO2 are the same column", "O3 与 NO2 是同一列"),
                    language.text(
                        "Ox is their sum, so the two species must be different columns.",
                        "Ox 是两者之和，两个物种必须是不同的列。")
                )
            }
            return nil
        case "regime":
            if regimePrecursors.isEmpty {
                return (
                    language.text("Tick at least one precursor", "请至少勾选一个前体物"),
                    language.text(
                        "The regime engine conditions the target on the de-weathered trajectories of its primary tracers.",
                        "体制引擎以一次示踪物去气象化后的轨迹为条件，对目标物去气象化。")
                )
            }
            return nil
        case "path":
            if orderedPathThermal.isEmpty {
                return (
                    language.text("Tick at least one thermal variable", "请至少勾选一个热力/辐射变量"),
                    language.text(
                        "Path-conditional deweathering holds bidirectional thermal variables fixed and conditions dispersion resampling on them.",
                        "条件路径去气象固定双向热力变量，并在其条件下对纯扩散变量重采样。")
                )
            }
            if pathDispersionList.isEmpty {
                return (
                    language.text("Need a dispersion variable outside thermal vars", "至少需要一个热力变量之外的纯扩散变量"),
                    language.text(
                        "Tick at least one pure dispersion variable (e.g. ws, blh) that is not ticked as a thermal variable.",
                        "请至少勾选一个未列入热力变量的纯扩散变量（如 ws、blh）。")
                )
            }
            return nil
        case "tracer":
            if tracerColumn.isEmpty || tracerColumn == fitSettings.target {
                return (
                    language.text("Choose a distinct tracer column", "请选择不同于目标列的示踪物列"),
                    language.text(
                        "Tracer-ratio elimination divides target excess by a co-emitted conservative tracer (CO, NOx, or Rn-222).",
                        "示踪物比值消元法将目标增量除以共排保守示踪物（如 CO、NOx 或 Rn-222）。")
                )
            }
            return nil
        case "simex":
            if simexNoisyVar.isEmpty || simexNoiseSD <= 0 {
                return (
                    language.text("Pick a noisy covariate and positive SD", "请选择含噪协变量并设置正误差标准差"),
                    language.text(
                        "SIMEX perturbs the noisy covariate at increasing variance multiples and extrapolates to zero error.",
                        "SIMEX 在递增误差水平下扰动含噪协变量并外推回零误差极限。")
                )
            }
            return nil
        default:
            return nil
        }
    }

    /// Thermal variables ticked for path-conditional deweathering, in table order.
    var orderedPathThermal: [String] {
        let inTable = numericColumns.filter { pathThermalVars.contains($0) && $0 != fitSettings.target }
        let rest = pathThermalVars.subtracting(inTable).filter { $0 != fitSettings.target }.sorted()
        return inTable + rest
    }

    /// Pure dispersion variables resampled by `path`: resampled covariates excluding thermal vars.
    var pathDispersionList: [String] {
        let therm = Set(orderedPathThermal)
        return resampleList.filter { !therm.contains($0) && $0 != fitSettings.target }
    }

    /// The ticked precursors, in the table's column order.
    var orderedPrecursors: [String] {
        let inTable = numericColumns.filter(regimePrecursors.contains)
        let rest = regimePrecursors.subtracting(inTable).sorted()
        return inTable + rest
    }

    /// Whether Normalise can run now: a model (or, for the engines that fit their
    /// own, the means to fit one; Chronos needs none), the chemistry engine's
    /// columns, something to resample, a dataset that can supply it, and no job.
    var canNormalise: Bool {
        let model: Bool
        if zeroShotEngine {
            model = zeroShotReady
        } else if effectiveEngine == "tracer" {
            model = tablePath != nil && !fitSettings.target.isEmpty && !busy
        } else if effectiveEngine == "simex" {
            model = tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty && !busy
        } else {
            model = normaliseFitsItsOwnModel ? canFit : trained != nil
        }
        let needsResample = effectiveEngine != "tracer" && effectiveEngine != "simex"
        return model && chemistryProblem == nil && zeroShotProblem == nil && !busy
            && (!needsResample || !resampleList.isEmpty) && poolReady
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
        pendingRevision = tableRevision
        let command =
            ["train", path, "--target", fit.target,
             "--covariates", fit.predictors.joined(separator: ",")]
            + fit.options
            + ["--run-path", "model", "--out", "model_statistics.csv"]
        await start(command, label: "train")
    }

    /// The command Normalise runs, and the record of it; nil while it cannot run.
    /// The DML path's variance reduction and block resampling, in CLI form.
    /// `normalise` of a saved model has no such options; only `do-all` does.
    private var dmlNormaliseOptions: [String] {
        var options: [String] = []
        if normaliseControlVariates { options += ["--control-variates"] }
        if normaliseBlockMode != "independent" {
            options += ["--block-mode", normaliseBlockMode]
        }
        if normaliseBlockHours > 0 { options += ["--block-hours", String(normaliseBlockHours)] }
        if normaliseDMLCutoffDays > 0 {
            options += ["--dml-cutoff-days", String(normaliseDMLCutoffDays)]
        }
        if normaliseDMLHarmonics > 0 {
            options += ["--dml-n-harmonics", String(normaliseDMLHarmonics)]
        }
        return options
    }

    /// The checkpoint window the page overrides, in CLI form; empty keeps the
    /// checkpoint's own context and prediction lengths.
    var chronosWindowOptions: [String] {
        var options: [String] = []
        if chronosContextLength > 0 {
            options += ["--context-length", String(chronosContextLength)]
        }
        if chronosPredictionLength > 0 {
            options += ["--prediction-length", String(chronosPredictionLength)]
        }
        return options
    }

    /// The working table's timestamp column: the analyst's choice, else the
    /// first of date, datetime, timestamp and time, else the CLI default `date`.
    var tableDateColumn: String {
        let chosen = dateColumn.trimmingCharacters(in: .whitespaces)
        if !chosen.isEmpty { return chosen }
        // `date` wins over a separate time-of-day column named `time`.
        for hint in ["date", "datetime", "timestamp", "time"] {
            if let match = table?.columns.first(where: { $0.lowercased() == hint }) {
                return match
            }
        }
        return "date"
    }

    /// `--date-col` for the jobs that read the working table. The default is
    /// left implicit so an ordinary table's command line is unchanged.
    var tableDateOptions: [String] {
        let column = tableDateColumn
        return column == "date" ? [] : ["--date-col", column]
    }

    /// `--auto` and its convergence dials. Only non-default values are sent,
    /// so an ordinary command line is unchanged, and the convergence history
    /// is always written into the job folder when sampling adaptively.
    var normaliseAutoOptions: [String] {
        guard normaliseAuto else { return [] }
        var options = ["--auto"]
        if normaliseConvergenceMetric != "series" {
            options += ["--convergence-metric", normaliseConvergenceMetric]
        }
        let tolerance = normaliseTolerance.trimmingCharacters(in: .whitespaces)
        if !tolerance.isEmpty { options += ["--convergence-tol", tolerance] }
        if normaliseStreak > 0 { options += ["--stability-streak", String(normaliseStreak)] }
        if normaliseBatchSize > 0, normaliseBatchSize != 100 {
            options += ["--batch-size", String(normaliseBatchSize)]
        }
        if normaliseMaxSamples > 0, normaliseMaxSamples != 5000 {
            options += ["--max-samples", String(normaliseMaxSamples)]
        }
        options += ["--history-out", "convergence_history.csv"]
        return options
    }

    func normaliseRequest() -> (command: [String], record: NormaliseRecord)? {
        guard canNormalise else { return nil }
        let engine = effectiveEngine
        // The chemistry engines fit their own out-of-fold models on the table, so
        // they take the Model page's settings directly, like DML, and write the
        // result to the job folder without a run archive of their own.
        if chemistryEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            var command = [engine == "ox" ? "normalise-ox" : "normalise-regime", path]
            if engine == "ox" {
                command += [
                    "--o3-col", oxO3Column, "--no2-col", oxNO2Column,
                    "--no-col", oxNOColumn.isEmpty ? "none" : oxNOColumn,
                    "--unit", oxUnit,
                ]
            } else {
                command += [
                    "--target", fit.target,
                    "--precursors", orderedPrecursors.joined(separator: ","),
                ]
            }
            command += [
                "--covariates", covariateList.joined(separator: ","),
                "--resample-vars", resampleList.joined(separator: ","),
                "--method", chemMethod, "--backend", fit.backend,
            ] + fit.modelConfigOptions
            if chemCutoffDays > 0 { command += ["--cutoff-days", String(chemCutoffDays)] }
            if chemSplits > 0 { command += ["--n-splits", String(chemSplits)] }
            if chemLogTransform { command += ["--log-transform"] }
            if chemUnpaired { command += ["--unpaired"] }
            if chemWritePairs {
                command +=
                    engine == "ox"
                    ? ["--ox-out", "ox.csv", "--nox-out", "nox.csv"]
                    : ["--precursors-out", "precursors.csv"]
            }
            command += [
                "--n-samples", String(samples), "--seed", String(fit.split.seed),
                "--out", "normalised.csv",
            ]
            let record = NormaliseRecord(
                engine: engine, fit: fit, modelRun: nil, samples: samples,
                variables: resampleList, pool: nil,
                oxO3: engine == "ox" ? oxO3Column : nil,
                oxNO2: engine == "ox" ? oxNO2Column : nil,
                oxNO: engine == "ox" && !oxNOColumn.isEmpty ? oxNOColumn : nil,
                oxUnit: engine == "ox" ? oxUnit : nil,
                precursors: engine == "regime" ? orderedPrecursors : nil)
            return (command, record)
        }
        if causalPhysicsEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            if engine == "path" {
                var command = [
                    "normalise-path", path,
                    "--target", fit.target,
                    "--dispersion-vars", pathDispersionList.joined(separator: ","),
                    "--thermal-vars", orderedPathThermal.joined(separator: ","),
                    "--backend", fit.backend,
                    "--n-samples", String(samples),
                    "--seed", String(fit.split.seed),
                ] + fit.modelConfigOptions
                if pathConditionalK > 0 {
                    command += ["--conditional-k", String(pathConditionalK)]
                }
                if pathLogTransform { command += ["--log-transform"] }
                if pathDecoupleDirectThermal {
                    command += ["--decouple-direct-thermal"]
                    let trimmedBase = pathHeatingBase.trimmingCharacters(in: .whitespaces)
                    if !trimmedBase.isEmpty, Double(trimmedBase) != nil {
                        command += ["--heating-base", trimmedBase]
                    }
                }
                command += ["--out", "normalised.csv", "--summary-out", "path_summary.txt"]
                let record = NormaliseRecord(
                    engine: engine, fit: fit, modelRun: nil, samples: samples,
                    variables: pathDispersionList, pool: nil)
                return (command, record)
            }
            if engine == "tracer" {
                var command = [
                    "normalise-tracer", path,
                    "--target", fit.target,
                    "--tracer", tracerColumn,
                    "--target-bg", tracerBgMode,
                    "--tracer-bg", tracerBgMode,
                ]
                let dispCols = covariateList.filter { $0 != tracerColumn && $0 != fit.target }
                if !dispCols.isEmpty {
                    command += ["--dispersion-vars", dispCols.joined(separator: ",")]
                }
                command += ["--out", "normalised.csv"]
                let record = NormaliseRecord(
                    engine: engine, fit: fit, modelRun: nil, samples: 1,
                    variables: [tracerColumn], pool: nil)
                return (command, record)
            }
            // engine == "simex"
            var covs = covariateList
            if !covs.contains(simexNoisyVar) { covs.append(simexNoisyVar) }
            let noiseJson = "{\"\(simexNoisyVar)\": \(simexNoiseSD)}"
            var command = [
                "simex-deweather", path,
                "--target", fit.target,
                "--covariates", covs.joined(separator: ","),
                "--noise-sd", noiseJson,
                "--noise-mode", simexNoiseMode,
                "--extrapolant", simexExtrap,
                "--n-sim", String(max(2, simexReplicates)),
                "--method", "world_model",
                "--seed", String(fit.split.seed),
            ]
            if simexErrorAutocorr > 0 {
                let rho = min(0.99, max(0.0, simexErrorAutocorr))
                command += ["--error-autocorr", String(format: "%.2f", rho)]
            }
            command += [
                "--out", "normalised.csv",
                "--curve-out", "simex_curve.csv",
                "--summary-out", "simex_summary.json",
            ]
            let record = NormaliseRecord(
                engine: engine, fit: fit, modelRun: nil, samples: max(2, simexReplicates),
                variables: covs, pool: nil)
            return (command, record)
        }
        // Chronos zero-shot: no saved model and no fit of its own. The met
        // columns are both what it conditions on and what is marginalised; the
        // ticked covariates are exactly that list.
        if zeroShotEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            var command = [
                "deweather", path, "--target", fit.target,
                "--met-vars", resampleList.joined(separator: ","),
                "--method", chronosMode,
            ]
            command += tableDateOptions
            if chronosMode == "icn" {
                command += ["--estimate", chronosEstimate]
                if chronosLogTransform { command += ["--log-transform"] }
                if chronosPairing != "auto" {
                    command += ["--pairing", chronosPairing]
                }
                if chronosPointEstimate != "median" {
                    command += ["--point-estimate", chronosPointEstimate]
                }
                if chronosDebiasResidual { command += ["--debias"] }
                if chronosGateSurprise {
                    command += ["--surprise-tau", String(max(0.05, chronosSurpriseTau))]
                }
            }
            command += ["--n-samples", String(chronosDraws)]
            command += chronosWindowOptions
            if !chronosQuantiles.isEmpty {
                command += ["--quantiles", chronosQuantiles]
            }
            if chronosMode == "icn" {
                // The CLI refuses both at once; a bank to read back wins.
                if chronosSaveBank, chronosBankPath == nil {
                    command += ["--save-bank", "draw_bank.pkl"]
                }
                if let bank = chronosBankPath, !bank.isEmpty { command += ["--bank", bank] }
            }
            if chronosDevice != "auto" { command += ["--device", chronosDevice] }
            if let model = chronosModelPath, !model.isEmpty {
                command += ["--model-path", model]
            }
            command += ["--seed", String(fit.split.seed), "--out", "normalised.csv"]
            let record = NormaliseRecord(
                engine: engine, fit: fit, modelRun: nil, samples: chronosDraws,
                variables: resampleList, pool: nil,
                chronosMethod: chronosMode, chronosEstimate: chronosMode == "icn" ? chronosEstimate : nil)
            return (command, record)
        }
        let selfFitting = engine == "dml" || engine == "crossfit"
        let fit: FitSettings
        var command: [String]
        if selfFitting {
            guard let path = tablePath else { return nil }
            fit = fitSettings
            command =
                ["do-all", path, "--target", fit.target,
                 "--covariates", fit.predictors.joined(separator: ",")]
                + fit.options
            if engine == "dml" {
                command += ["--normalise-method", "dml"] + dmlNormaliseOptions
            } else {
                command += ["--cross-fit"]
                if crossfitFolds != 5 {
                    command += ["--cv-folds", String(crossfitFolds)]
                }
            }
        } else {
            guard let trained else { return nil }
            fit = trained.settings
            // A saved model's draws otherwise inherit the archive's seed; the
            // page's seed is what the analyst sees on Model.
            command = [
                "normalise", trained.runPath, "--seed", String(trained.settings.split.seed),
            ]
        }
        if !resamplesAllTogether {
            command += ["--resample-vars", resampleList.joined(separator: ",")]
        }
        if engine == "mc" {
            command += ["--method", "mc"]
            if !normaliseAuto { command += ["--n-samples", String(samples)] }
        } else if effectiveIntegration != "auto" {
            command += ["--method", effectiveIntegration]
        }
        if normaliseStrata != 160, effectiveIntegration != "exact" {
            command += ["--n-strata", String(normaliseStrata)]
        }
        // The engines that fit their own models run do-all, which has no
        // adaptive-sampling flag; only the saved-model path takes it.
        if !selfFitting { command += normaliseAutoOptions }
        command += ["--out", "normalised.csv", "--run-path", "run"]
        let pool = chosenPool
        if let pool { command += ["--resample-data", pool.path] }
        let record = NormaliseRecord(
            engine: engine, fit: fit, modelRun: ownModelRun(selfFitting: selfFitting),
            samples: samples, variables: resampleList, pool: pool,
            integration: (engine == "standard" || engine == "crossfit")
                && effectiveIntegration != "auto" ? effectiveIntegration : nil,
            strata: engine == "standard" && normaliseStrata != 160 ? normaliseStrata : nil)
        return (command, record)
    }

    /// The trained model a non-DML normalisation used; nil for the engines that
    /// fit their own.
    private func ownModelRun(selfFitting: Bool) -> String? {
        selfFitting ? nil : trained?.runPath
    }

    func runNormalise() async {
        guard let request = normaliseRequest() else { return }
        pendingNormalise = request.record
        await start(request.command, label: "normalise")
    }

    /// The `finetune` job's command line: adapt the checkpoint to this record
    /// and save the adapted estimator where the page's checkpoint will read it.
    /// The router decides the rest (draws, estimate); this step only trains.
    func finetuneRequest() -> [String]? {
        guard canFinetune, let path = tablePath, let output = finetuneOutput else { return nil }
        let fit = fitSettings
        var command = [
            "finetune", path, "--target", fit.target,
            "--met-vars", covariateList.joined(separator: ","),
            "--mode", finetuneMode, "--steps", String(finetuneSteps),
        ]
        command += tableDateOptions
        if finetuneBatchSize > 0 { command += ["--batch-size", String(finetuneBatchSize)] }
        if finetuneLearningRate > 0 {
            command += ["--learning-rate", String(finetuneLearningRate)]
        }
        command += chronosWindowOptions
        if chronosDevice != "auto" { command += ["--device", chronosDevice] }
        if let model = chronosModelPath, !model.isEmpty {
            command += ["--model-path", model]
        }
        command += ["--seed", String(fit.split.seed), "--out", output]
        return command
    }

    func runFinetune() async {
        guard let command = finetuneRequest() else { return }
        await start(command, label: "finetune")
    }

    /// The "Save checkpoint" call's parameters. With `chronosModelPath` it
    /// re-saves that folder; without, it materialises the built-in checkpoint.
    /// The page's device and covariates ride along so the saved sidecar
    /// matches what this page's runs use.
    func saveEstimatorParams() -> [String: JSONValue]? {
        guard let out = saveEstimatorOutput, !out.isEmpty else { return nil }
        var params: [String: JSONValue] = ["out": .string(out)]
        if let path = chronosModelPath, !path.isEmpty {
            params["path"] = .string(path)
        } else if !covariateList.isEmpty {
            params["covariates"] = .array(covariateList.map { .string($0) })
        }
        if chronosDevice != "auto" { params["device"] = .string(chronosDevice) }
        return params
    }

    var canSaveEstimator: Bool {
        !(saveEstimatorOutput ?? "").isEmpty && !busy
    }

    /// Write the page's checkpoint folder out; the reply names what was written.
    func runSaveEstimator() async {
        guard let params = saveEstimatorParams() else { return }
        await perform {
            let raw = try await self.call("save_estimator", params)
            if let path = raw["path"]?.stringValue {
                self.saveEstimatorNote = path
                self.saveEstimatorOutput = path
            }
        }
    }

    /// The `backtest` job's command line: roll the checkpoint over the record
    /// and score its quantiles (CRPS, PIT, coverage by lead). It scores the
    /// model, not a normalisation, so it reads the table directly.
    func backtestRequest() -> [String]? {
        guard canBacktest, let path = tablePath else { return nil }
        var command = ["backtest", path, "--target", fitSettings.target]
        command += tableDateOptions
        if !covariateList.isEmpty {
            command += ["--met-vars", covariateList.joined(separator: ",")]
        }
        if backtestHorizon > 0 { command += ["--horizon", String(backtestHorizon)] }
        if backtestStride > 0 { command += ["--stride", String(backtestStride)] }
        if backtestCalibrate {
            command += ["--calibrate", "--calibration-frac", String(backtestCalibrationFrac)]
        }
        if backtestPredictions {
            command += ["--predictions-out", "backtest_predictions.csv"]
        }
        command += chronosWindowOptions
        if chronosDevice != "auto" { command += ["--device", chronosDevice] }
        if let model = chronosModelPath, !model.isEmpty {
            command += ["--model-path", model]
        }
        command += ["--out", "backtest_by_lead.csv"]
        return command
    }

    var canBacktest: Bool {
        tablePath != nil && !fitSettings.target.isEmpty && !busy
    }

    func runBacktest() async {
        guard let command = backtestRequest() else { return }
        await start(command, label: "backtest")
    }

    private func readBacktest(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            guard let payload = SeriesPayload(raw) else { return }
            self.backtestPath = payload.path
            self.backtestByLead = payload
        }
    }

    /// Bin the per-anchor predictions into a reliability curve. The bridge
    /// writes `calibration.csv` beside the predictions table (the audit trail
    /// stays on disk) and returns the points the chart draws.
    private func readBacktestCalibration(_ path: String) async {
        await perform {
            let raw = try await self.call(
                "calibration",
                ["path": .string(path), "observed": .string("observed"), "predicted": .string("q50")])
            guard let payload = CalibrationPayload(raw) else { return }
            self.backtestPredictionsPath = path
            self.backtestCalibration = payload
        }
    }

    /// The `decompose` job's command line. The step fits its own model, so it
    /// reads the data table (with the target and covariates), not a normalised
    /// result; the attribution and group flags apply to the meteorological split
    /// of a tree model only.
    func decomposeRequest() -> [String]? {
        guard canDecompose, let path = tablePath else { return nil }
        let fit = fitSettings
        if decomposeChronos {
            var command = [
                "icn-decompose", path, "--target", fit.target,
                "--met-vars", covariateList.joined(separator: ","),
                "--estimate", decomposeEstimate,
                // The page's reading and component cards use these columns,
                // which the tree path always writes.
                "--include-diagnostics",
            ]
            command += tableDateOptions
            let groups = decomposeGroups.trimmingCharacters(in: .whitespacesAndNewlines)
            if !groups.isEmpty { command += ["--groups", groups] }
            if decomposeAttribution != "auto" {
                command += ["--attribution", decomposeAttribution]
            }
            if decomposeInteractions {
                command += ["--interactions", "--interactions-out", "interactions.csv"]
            }
            if decomposePermutations > 0 {
                command += ["--n-permutations", String(decomposePermutations)]
            }
            command += chronosWindowOptions
            if chronosDevice != "auto" { command += ["--device", chronosDevice] }
            if let model = chronosModelPath, !model.isEmpty {
                command += ["--model-path", model]
            }
            command += ["--seed", String(fit.split.seed), "--out", "decomposition.csv"]
            return command
        }
        var command =
            ["decompose", path, "--target", fit.target,
             "--covariates", fit.predictors.joined(separator: ",")]
            + fit.options
            + ["--method", decomposeMethod]
        if decomposeNamesPlayers {
            let groups = decomposeGroups.trimmingCharacters(in: .whitespacesAndNewlines)
            if !groups.isEmpty { command += ["--groups", groups] }
            if decomposeAttribution != "auto" { command += ["--attribution", decomposeAttribution] }
            if decomposeInteractions {
                command += ["--interactions", "--interactions-out", "interactions.csv"]
            }
            if decomposePermutations > 0 {
                command += ["--n-permutations", String(decomposePermutations)]
            }
        }
        if decompositionDraws { command += ["--n-samples", String(samples)] }
        command += ["--out", "decomposition.csv"]
        return command
    }

    func runDecompose() async {
        guard let command = decomposeRequest() else { return }
        await start(command, label: "decompose")
    }

    /// The command the Events page runs; nil until the input its method reads
    /// is ready: a normalised series, or the working table for JEPA.
    func eventsRequest() -> [String]? {
        if eventsMethod == "jepa" {
            // JEPA scores the target against its meteorology, so it reads the
            // working table, not normalised.csv (which carries no weather).
            guard let input = tablePath, !target.isEmpty, !covariateList.isEmpty else {
                return nil
            }
            var command = [
                "events", input, "--value-col", target, "--method", "jepa",
                "--covariates", covariateList.joined(separator: ","),
                "--k", String(eventsK),
            ]
            command += tableDateOptions
            command += [
                "--min-length", String(eventsMinLength),
                "--seed", String(fitSettings.split.seed),
                "--out", "events.csv",
            ]
            return command
        }
        guard let input = normalisedPath else { return nil }
        ensureSeriesColumn()
        var command = [
            "events", input, "--value-col", seriesColumn, "--method", eventsMethod,
        ]
        if eventsMethod == "chronos" {
            if !covariateList.isEmpty {
                command += ["--covariates", covariateList.joined(separator: ",")]
            }
            command += ["--alpha", String(eventsAlpha)]
            if eventsAdaptive { command += ["--adaptive"] }
            // Event detection keeps its own window; it falls back to the
            // Chronos card's when left at zero.
            if eventsContextLength == 0 && eventsPredictionLength == 0 {
                command += chronosWindowOptions
            } else {
                if eventsContextLength > 0 {
                    command += ["--context-length", String(eventsContextLength)]
                }
                if eventsPredictionLength > 0 {
                    command += ["--prediction-length", String(eventsPredictionLength)]
                }
            }
            if chronosDevice != "auto" { command += ["--device", chronosDevice] }
            if let model = chronosModelPath, !model.isEmpty {
                command += ["--model-path", model]
            }
            command += ["--seed", String(fitSettings.split.seed)]
        } else {
            command += ["--k", String(eventsK)]
        }
        command += [
            "--min-length", String(eventsMinLength), "--direction", eventsDirection,
            "--out", "events.csv",
        ]
        return command
    }

    func runEvents() async {
        guard let command = eventsRequest() else { return }
        if eventsMethod == "jepa" {
            if let input = tablePath {
                pendingEvents = PendingEvents(
                    path: input, column: target, method: eventsMethod, k: eventsK)
            }
        } else if let input = normalisedPath {
            pendingEvents = PendingEvents(
                path: input, column: seriesColumn, method: eventsMethod, k: eventsK)
        }
        await start(command, label: "events")
    }

    func worldModelCommand() -> [String]? {
        guard let path = tablePath, !target.isEmpty, !covariateList.isEmpty else { return nil }
        let species = worldTargets.trimmingCharacters(in: .whitespaces)
        var command = [
            "world-model", path, "--target", species.isEmpty ? target : species,
            "--met", covariateList.joined(separator: ","),
            "--met-head", metHead, "--model-backend", worldModelBackend,
        ]
        if worldModelSamples > 0 { command += ["--n-samples", String(worldModelSamples)] }
        if worldModelMethod != "auto" { command += ["--method", worldModelMethod] }
        if worldModelInteractions { command += ["--met-interactions"] }
        if worldModelBackground != "none" && !worldModelBackground.isEmpty {
            command += ["--background", worldModelBackground]
        }
        if worldModelUnpaired { command += ["--unpaired"] }
        if worldModelSeed > 0 { command += ["--seed", String(worldModelSeed)] }
        // The archive is what the rollout card loads; the torch and tree heads
        // cannot serialise, so those fits run without one.
        if worldModelBackend == "separable", metHead != "tree" {
            command += ["--model-out", "world_model.json.gz"]
        }
        command += ["--out", "world_model.csv", "--summary", "world_model_summary.json"]
        return command
    }

    func runWorldModel() async {
        guard let command = worldModelCommand() else { return }
        await start(command, label: "world-model")
    }

    /// The rollout's parameters; nil until a fit saved an archive and the
    /// window is named. The shift and scale fields are the table's own
    /// grammar (`ws=*1.2, temp=+2`), parsed by the bridge, so a typo surfaces
    /// as the engine's error rather than a silently dropped term.
    func worldRolloutParams() -> [String: JSONValue]? {
        guard let model = worldModelPath, let table = tablePath else { return nil }
        let start = worldRolloutStart.trimmingCharacters(in: .whitespaces)
        let end = worldRolloutEnd.trimmingCharacters(in: .whitespaces)
        guard !start.isEmpty, !end.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "model": .string(model),
            "path": .string(table),
            "start": .string(start),
            "end": .string(end),
            "disturbance_scale": .double(worldRolloutScale),
            "ar_carryover": .bool(worldRolloutCarryover),
        ]
        let scenario = worldRolloutScenario.trimmingCharacters(in: .whitespaces)
        if !scenario.isEmpty { params["scenario"] = .string(scenario) }
        let shifts = worldRolloutShifts.trimmingCharacters(in: .whitespaces)
        if !shifts.isEmpty { params["met_shifts"] = .string(shifts) }
        let scales = worldRolloutSpeciesScale.trimmingCharacters(in: .whitespaces)
        if !scales.isEmpty { params["species_scale"] = .string(scales) }
        if worldRolloutBoots > 0 {
            params["n_boot"] = .int(worldRolloutBoots)
            params["block_hours"] = .int(worldRolloutBlockHours)
        }
        return params
    }

    func runWorldRollout() async {
        guard let params = worldRolloutParams() else { return }
        await perform {
            let raw = try await self.call("world_rollout", params)
            self.worldRolloutPath = raw["path"]?.stringValue
            self.worldRolloutSummaryPath = raw["summary_path"]?.stringValue
            self.worldRolloutSpecies =
                raw["species"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.worldRolloutSteps = raw["n_steps"]?.intValue ?? 0
            self.worldRolloutPrimary = raw["primary_species"]?.stringValue ?? ""
            self.worldRolloutMeanDiff = raw["mean_diff"]?.doubleValue
            self.worldRolloutPct = raw["pct_change"]?.doubleValue
            let certificate = raw["certificate"]
            self.worldRolloutCertRC = certificate?["latent_rc_score"]?.doubleValue
            self.worldRolloutCertRho = certificate?["latent_rho_lb"]?.doubleValue
            self.worldRolloutCertReduction = certificate?["rho_lb_reduction"]?.doubleValue
            self.worldRolloutCertReliable = certificate?["reliable"]?.boolValue ?? false
            self.worldRolloutTable = TableSummary(raw["table"] ?? .null)
            self.worldRolloutSeries = SeriesPayload(raw["series"] ?? .null)
        }
    }

    /// The commands whose CLI reads a YAML config; the others would reject the
    /// flag. `info` takes none, and neither do the result-only renderers.
    static let configCommands: Set<String> = [
        "do-all", "train", "normalise", "decompose", "deweather", "finetune",
        "icn-decompose", "benchmark", "normalise-ox", "normalise-regime",
        "normalise-path", "normalise-tracer", "simex-deweather",
        "impute", "backtest", "events", "world-model", "scm", "cv",
    ]

    /// A job's command with the session's YAML config appended, when the
    /// command reads one. The page's flags precede it and therefore win.
    func optionsForRun(_ command: [String]) -> [String] {
        let config = configPath.trimmingCharacters(in: .whitespaces)
        guard !config.isEmpty, let name = command.first,
            Self.configCommands.contains(name)
        else { return command }
        return command + ["--config", config]
    }

    private func start(_ command: [String], label: String) async {
        let command = optionsForRun(command)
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

    /// The file behind the result the current page shows, for *Export Current
    /// Result*. Nil where the page holds only text (Trend, Uncertainty,
    /// Methods) or no result yet.
    var currentResultPath: String? {
        switch panel {
        case .normalise, .worldModel: return normalisedPath
        case .decompose: return decompositionPath
        case .events: return eventsPath
        case .rolling: return rollingSeries?.path ?? multiscaleSeries?.path
        case .pdp: return pdpPath
        case .scm: return scmPath
        case .benchmark: return benchmarkSeriesPath ?? benchmarkScoresPath
        case .report: return reportPath
        case .data: return imputePath ?? screenPath
        case .transport: return clusterLabelsPath ?? clusterSummaryPath
        default: return nil
        }
    }

    /// Copy a file where the analyst asks. A destination that exists is
    /// replaced: the save panel has already asked about it.
    func copyFile(from source: String, to destination: String) throws {
        let manager = FileManager.default
        if manager.fileExists(atPath: destination) {
            try manager.removeItem(atPath: destination)
        }
        try manager.copyItem(atPath: source, toPath: destination)
        status = destination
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
            trendBreaks = []
            trendBreaksP = nil
            trendBreaksSignificant = false
            trendBreakAt = ""
            separabilityText = ""
            separabilityRows = []
            separabilityWarnings = []
            separabilityWrf = nil
            eivAuditText = ""
            eivAuditSeverity = ""
            eivAuditWarnings = []
            if label == "world-model" {
                worldModelPath = nil
                worldRolloutPath = nil
                worldRolloutSummaryPath = nil
                worldRolloutSpecies = []
                worldRolloutSteps = 0
                worldRolloutPrimary = ""
                worldRolloutMeanDiff = nil
                worldRolloutPct = nil
                worldRolloutCertRC = nil
                worldRolloutCertRho = nil
                worldRolloutCertReduction = nil
                worldRolloutCertReliable = false
                worldRolloutTable = nil
                worldRolloutSeries = nil
            }
        case "decompose":
            decompositionSeries = nil
            decompositionReading = ""
            decompositionComponents = nil
            decompositionInteractions = nil
            decompositionInteractionsReading = ""
            shownContributions = []
        case "events":
            eventsTable = nil
            eventsReading = ""
            eventScoreSeries = nil
            eventScorePath = nil
        case "scm":
            scmSeries = nil
            scmPath = nil
            scmReadingText = ""
            scmPlaceboSeries = nil
            scmPlaceboPath = nil
            scmPlaceboP = nil
            scmPlaceboCount = 0
            scmRmspeRatio = nil
            scmRmspeP = nil
            scmRmspeRank = nil
            scmRmspeN = 0
            scmAllTable = nil
            scmAllPath = nil
            scmAllSummaryPath = nil
            scmAllPseudoP = nil
            scmAllRank = nil
            scmAllUnits = 0
            scmConformalATT = nil
            scmConformalLow = nil
            scmConformalHigh = nil
            scmConformalP = nil
            scmConformalPost = 0
            scmEventStudySeries = nil
            scmEventStudyPath = nil
            scmEventStudyPre = 0
            scmEventStudyPost = 0
            scmPretrendVerdict = ""
            scmPretrendP = nil
            scmPretrendDrift = nil
            scmPretrendN = 0
            scmHonestTable = nil
            scmHonestPath = nil
            scmHonestPoints = []
            scmHonestATT = nil
            scmHonestSE = nil
            scmHonestBreakdownM = nil
            scmHonestBreakdownMID = nil
            scmHonestReference = nil
            scmHonestPre = 0
            scmHonestPost = 0
            scmHonestMethodDone = ""
            scmHonestCIDone = nil
            scmStaggeredTable = nil
            scmStaggeredPath = nil
            scmStaggeredUnits = 0
            scmStaggeredEffect = nil
            scmStaggeredP = nil
            scmStaggeredMedian = nil
            scmStaggeredEventsPath = nil
            scmStaggeredPoints = []
            scmLooTable = nil
            scmLooPath = nil
            scmUncertaintySeries = nil
            scmUncertaintyPath = nil
            scmUncertaintyMethodDone = ""
            scmUncertaintyPct = nil
            scmUncertaintyATT = nil
            scmUncertaintyPost = 0
            scmSimilarityTable = nil
            scmSimilarityPath = nil
            scmSimilarityUnits = []
            scmSpatialTable = nil
            scmSpatialPath = nil
            scmSpatialOffsetKm = nil
            scmSpatialBearing = nil
            scmSpatialFraction = nil
            scmSpatialPlaced = 0
            scmSpatialMissing = 0
            scmDonutTable = nil
            scmDonutPath = nil
            scmDonutPoints = []
            scmScreenTable = nil
            scmScreenPath = nil
            scmScreenKept = []
            scmScreenDropped = []
            scmPreparedPath = nil
            scmPreparedTable = nil
            scmPreparedUnits = 0
            scmPreparedRowsPerUnit = 0
            scmPreparedDonorRatio = nil
        case "benchmark":
            benchSeries = nil
            benchmarkSeriesPath = nil
        case "benchmark-score":
            benchmarkScores = nil
            benchmarkScoresPath = nil
        case "cv":
            cvScores = nil
            cvReading = ""
        case "invert": inversionText = ""
        case "cluster":
            clusterSummary = nil
            clusterCentroids = nil
            clusterSummaryPath = nil
            clusterCentroidsPath = nil
            clusterLabelsPath = nil
            clusterTSVPath = nil
        case "screen":
            screenSummary = nil
            screenReading = ""
            screenPath = nil
        case "lag":
            lagSummary = nil
            lagACF = []
            lagPACF = []
            lagCCF = []
            lagSummaryPath = nil
        case "impute":
            imputeSeries = nil
            imputePath = nil
            imputeFilled = 0
        case "backtest":
            backtestByLead = nil
            backtestPath = nil
            backtestSummary = ""
            backtestPredictionsPath = nil
            backtestCalibration = nil
        case "figure":
            figurePath = nil
            figureReport = ""
        case "report": reportPath = nil
        default: break
        }
    }

    /// Read what a finished job wrote into the panel that asked for it.
    private func finishJob() async {
        guard let job, job.isFinished else { return }
        if job.state == "done" {
            await adopt(job)
            autosaveSession()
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
            trained = TrainedModel(runPath: run, settings: fit, tableRevision: pendingRevision)
            latestRun = run
            latestResultRun = nil
            if let path = file("/model_statistics.csv") {
                runStatisticsPath = path
                await readStatistics(path)
            }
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
            worldModelPath = file("/world_model.json.gz")
            if let path = file("/world_model.csv") ?? job.outputPath { await readResult(path) }
        case "decompose":
            if let path = job.outputPath {
                decompositionPath = path
                await readDecomposition(path)
            }
        case "events":
            if let path = job.outputPath {
                eventsPath = path
                await readEvents(path)
                if let pending = pendingEvents {
                    pendingEvents = nil
                    await readEventScores(pending, eventsPath: path)
                }
            }
        case "scm":
            if let path = job.outputPath { await readSCM(path) }
        case "benchmark":
            // `benchmark --out` names a folder holding the table and its truth.
            let path = job.folder + "/benchmark/benchmark.csv"
            benchmarkSeriesPath = path
            benchSeries = await readSeries(path)
        case "benchmark-score":
            let path = job.folder + "/benchmark/scores.json"
            benchmarkScoresPath = path
            await readScores(path)
        case "cv":
            if let path = file("/cv_scores.csv") { await readCV(path) }
        case "invert":
            await readInversion(job.folder + "/inversion/summary.json")
        case "cluster":
            await readClusters(
                summary: job.folder + "/clusters/cluster_summary.csv",
                centroids: job.folder + "/clusters/cluster_centroids.csv")
        case "report":
            // The file is HTML or Markdown, by the page's chosen format.
            reportPath = file("." + reportFormat) ?? file(".html") ?? file(".md")
        case "finetune":
            // The adapted checkpoint the job wrote becomes the page's checkpoint,
            // so the next normalisation or decomposition reads it without a second
            // choice (the session keeps it too).
            if let output = finetuneOutput { chronosModelPath = output }
        case "impute":
            if let path = job.outputPath ?? file("/imputed.csv") {
                await readImputeSeries(path)
            }
            // `is_imputed` is written as True/False, which the chart payload reads
            // as text; the engine's own summary line carries the count.
            if let filled = Self.filledCount(in: job.tail) { imputeFilled = filled }
        case "backtest":
            if let path = job.outputPath ?? file("/backtest_by_lead.csv") {
                await readBacktest(path)
            }
            if let path = file("/backtest_predictions.csv") {
                await readBacktestCalibration(path)
            } else {
                backtestPredictionsPath = nil
                backtestCalibration = nil
            }
            // The scores themselves are the console summary; the by-lead file
            // carries the same per lead for the chart.
            if let line = job.tail.split(separator: "\n")
                .last(where: { $0.contains("[backtest] CRPS=") })
            {
                backtestSummary = String(line)
            }
        case "screen":
            await readScreen(
                summary: job.folder + "/screen/summary.json",
                cleaned: job.folder + "/screen/cleaned.csv")
        case "lag":
            await readLag(
                summary: job.folder + "/lag/summary.json",
                acf: job.folder + "/lag/acf.csv",
                pacf: job.folder + "/lag/pacf.csv",
                ccf: file("/lag/ccf.csv"))
        case "figure":
            figurePath = file("." + figureFormat) ?? job.outputPath
            // The preflight warnings and the written line are the console summary.
            figureReport =
                job.tail.split(separator: "\n")
                .filter { $0.contains("[figure]") }
                .joined(separator: "\n")
        default:
            if let path = job.outputPath { await readResult(path) }
        }
        completed.insert(job.label)
    }

    // MARK: - Working table

    /// The Exclude box's lines applied: jobs from now on read a table without those
    /// rows. The bridge writes the rows kept as a file of its own, with a record of
    /// the source and the spans beside it.
    func applyExclusions() async {
        guard let source = sourcePath else { return }
        await perform {
            let lines = self.exclusionLines
            let raw = try await self.call(
                "curate",
                ["path": .string(source), "exclude": .array(lines.map { .string($0) })])
            self.adoptCurated(raw, source: source)
            await self.refreshWorkingTable()
        }
    }

    /// Back to the whole record.
    func clearExclusions() async {
        exclusionText = ""
        await applyExclusions()
    }

    /// Join a second table's columns to the working table by timestamp. A column
    /// the table already has keeps the table's own value; the added ones are ticked
    /// on Model, since attaching them is why they are here.
    func attachMet(path: String) async {
        guard let source = sourcePath else { return }
        await perform {
            let raw = try await self.call(
                "attach_met", ["base": .string(source), "met": .string(path)])
            guard let merged = raw["path"]?.stringValue else { return }
            self.metAttachment = MetAttachment(raw)
            self.sourcePath = merged
            self.tablePath = merged
            self.tableRevision += 1
            self.resetResults()
            for name in (raw["added"]?.arrayValue?.compactMap(\.stringValue) ?? [])
            where !AppModel.calendarVariables.contains(name) && name != self.target {
                self.covariates.insert(name)
            }
            if !self.exclusionLines.isEmpty {
                let curated = try await self.call(
                    "curate",
                    [
                        "path": .string(merged),
                        "exclude": .array(self.exclusionLines.map { .string($0) }),
                    ])
                self.adoptCurated(curated, source: merged)
            }
            await self.refreshWorkingTable()
        }
    }

    /// Join a trajectory feature table to the working table, each row taking
    /// the latest trajectory to have arrived before it (the Qt window's
    /// "Send to main" step). The added columns are ticked on Model.
    func joinTrajectoryFeatures(path: String) async {
        guard let source = sourcePath else { return }
        await perform {
            let dateCol =
                self.table?.fields.first(where: { $0.role == "time" })?.name ?? "date"
            let raw = try await self.call(
                "trajectory_join",
                [
                    "base": .string(source),
                    "features": .string(path),
                    "date_col": .string(dateCol),
                ])
            guard let merged = raw["path"]?.stringValue else { return }
            self.trajectoryJoin = TrajectoryJoin(raw)
            self.sourcePath = merged
            self.tablePath = merged
            self.tableRevision += 1
            self.resetResults()
            for name in (raw["added"]?.arrayValue?.compactMap(\.stringValue) ?? [])
            where !AppModel.calendarVariables.contains(name) && name != self.target {
                self.covariates.insert(name)
            }
            if !self.exclusionLines.isEmpty {
                let curated = try await self.call(
                    "curate",
                    [
                        "path": .string(merged),
                        "exclude": .array(self.exclusionLines.map { .string($0) }),
                    ])
                self.adoptCurated(curated, source: merged)
            }
            await self.refreshWorkingTable()
        }
    }

    private var exclusionLines: [String] {
        exclusionText.split(whereSeparator: \.isNewline).map { String($0) }
    }

    var exclusionLinesAreEmpty: Bool {
        exclusionText.split(whereSeparator: \.isNewline).allSatisfy {
            $0.trimmingCharacters(in: .whitespaces).isEmpty || $0.hasPrefix("#")
        }
    }

    private func adoptCurated(_ raw: JSONValue, source: String) {
        let path = raw["path"]?.stringValue ?? source
        let left = raw["left_out"]?.intValue ?? 0
        if path != tablePath || left != rowsLeftOut { tableRevision += 1 }
        tablePath = path
        exclusionSpans = (raw["spans"]?.arrayValue ?? []).compactMap { ExclusionSpan($0) }
        rowsLeftOut = left
        if let lines = raw["lines"]?.arrayValue?.compactMap(\.stringValue), !lines.isEmpty {
            exclusionText = lines.joined(separator: "\n")
        }
    }

    /// The table's summary and the engine's reading, after its rows changed.
    private func refreshWorkingTable() async {
        guard let path = tablePath else { return }
        if let raw = try? await call("load", ["path": .string(path)]) {
            table = TableSummary(raw)
        }
        if let reading = try? await call("inspect", ["path": .string(path)]) {
            tableReading = reading["text"]?.stringValue ?? tableReading
        }
        ensurePolarColumns()
        ensureCycleColumn()
        await loadCycles()
        await loadStats()
    }

    // MARK: - Walk-forward validation

    var cvScores: SeriesPayload?
    var cvReading: String = ""
    var cvFolds: Int = 5
    var cvGap: Int = 0

    /// The folds' held-out R², in order.
    var cvR2: [Double] { (cvScores?.columns["R2"] ?? []).compactMap { $0 } }

    var cvMedianR2: Double? {
        let values = cvR2.sorted()
        guard !values.isEmpty else { return nil }
        let middle = values.count / 2
        return values.count % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle]
    }

    /// The random split's held-out R², which a walk-forward fold should match.
    var cvHoldoutR2: Double? { statistic("testing")?.r2 }

    /// Over 0.1 R² the split flatters the model: neighbours of a test hour were in
    /// its training rows, and the folds are the honest number.
    var cvFlattersModel: Bool {
        guard let median = cvMedianR2, let holdout = cvHoldoutR2 else { return false }
        return holdout - median > 0.1
    }

    func runCV() async {
        guard canFit, let path = tablePath, !usesWorldModel else { return }
        let fit = fitSettings
        let command =
            ["cv", path, "--target", fit.target,
             "--covariates", fit.predictors.joined(separator: ",")]
            + fit.cvOptions
            + ["--n-splits", String(cvFolds), "--gap", String(cvGap),
               "--out", "cv_scores.csv"]
        await start(command, label: "cv")
    }

    private func readCV(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            self.cvScores = SeriesPayload(raw)
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string("cv")])
            self.cvReading = reading["text"]?.stringValue ?? ""
        }
    }

    // MARK: - Results

    func readStatistics(_ path: String) async {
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

    /// A synthetic-control fit: the charted series and the engine's own
    /// diagnostic reading of it (pre/post fit, ATT, donor concentration).
    func readSCM(_ path: String) async {
        await perform {
            self.scmPath = path
            self.scmSeries = SeriesPayload(try await self.call("series", ["path": .string(path)]))
            self.scmReadingText = ""
            let cutoff = self.cutoff.trimmingCharacters(in: .whitespaces)
            if !cutoff.isEmpty {
                let raw = try await self.call("readings", [
                    "path": .string(path), "kind": .string("scm"),
                    "cutoff": .string(cutoff),
                ])
                self.scmReadingText = raw["text"]?.stringValue ?? ""
            }
        }
    }

    func readDecomposition(_ path: String) async {
        await perform {
            self.decompositionPath = path
            let raw = try await self.call("series", ["path": .string(path)])
            self.decompositionSeries = SeriesPayload(raw)
            let parts = ComponentPayload(
                try await self.call("components", ["path": .string(path)]))
            self.decompositionComponents = parts
            self.shownContributions = parts?.defaultSelection ?? []
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string("decomposition")])
            self.decompositionReading = reading["text"]?.stringValue ?? ""
            // `--interactions` writes its summary beside the decomposition.
            // The app asks for `interactions.csv`; a run made outside the app
            // may still use the CLI's `<stem>_interactions.csv`. One left by an
            // earlier run must not describe this one, so a missing file clears
            // the cards.
            let folder = (path as NSString).deletingLastPathComponent
            let explicit = (folder as NSString).appendingPathComponent("interactions.csv")
            let summary =
                FileManager.default.fileExists(atPath: explicit)
                ? explicit : (path as NSString).deletingPathExtension + "_interactions.csv"
            self.decompositionInteractions = nil
            self.decompositionInteractionsReading = ""
            self.decompositionInteractionsPath = nil
            if FileManager.default.fileExists(atPath: summary) {
                self.decompositionInteractionsPath = summary
                self.decompositionInteractions = TableSummary(
                    try await self.call("load", ["path": .string(summary)]))
                let text = try await self.call(
                    "readings",
                    ["path": .string(summary), "kind": .string("shapley_interactions")])
                self.decompositionInteractionsReading = text["text"]?.stringValue ?? ""
            }
        }
    }

    func readEvents(_ path: String) async {
        await perform {
            self.eventsPath = path
            let raw = try await self.call("load", ["path": .string(path)])
            self.eventsTable = TableSummary(raw)
            let reading = try await self.call(
                "readings", ["path": .string(path), "kind": .string("events")])
            self.eventsReading = reading["text"]?.stringValue ?? ""
        }
    }

    /// The score strip behind an events run: ``normet.anomaly_scores`` over
    /// the column the search scored, with the run's own threshold written as
    /// a constant column. The classical methods only: Chronos's conditional
    /// surprise is not a k-scaled score, so its runs leave the strip out.
    private func readEventScores(_ pending: PendingEvents, eventsPath: String) async {
        if pending.method == "jepa" {
            // The jepa events job writes its strip beside events.csv from the
            // same fit, so the bridge reads that file instead of refitting.
            let stem = (eventsPath as NSString).deletingPathExtension
            let scorePath = stem + "_scores.csv"
            if FileManager.default.fileExists(atPath: scorePath) {
                await readEventScoreSeries(scorePath)
            }
            return
        }
        guard pending.method != "chronos" else { return }
        await perform {
            let raw = try await self.call("anomaly_scores", [
                "path": .string(pending.path),
                "column": .string(pending.column),
                "method": .string(pending.method),
                "threshold": .double(pending.k),
            ])
            self.eventScorePath = raw["path"]?.stringValue
            self.eventScoreSeries = SeriesPayload(raw["series"] ?? .null)
        }
    }

    /// A score strip already on disk, as a saved session reopens it.
    private func readEventScoreSeries(_ path: String) async {
        await perform {
            self.eventScorePath = path
            self.eventScoreSeries = SeriesPayload(
                try await self.call("series", ["path": .string(path)]))
        }
    }

    /// The trend check's parameters; nil until a series is open. The seed is
    /// sent only when the page names one, so zero keeps the engine's own.
    func trendParams() -> [String: JSONValue]? {
        guard let series else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(series.path), "column": .string(seriesColumn),
            "n_bootstrap": .int(trendBootstrap),
            "aggregate": .string(trendAggregate),
            "bootstrap_scheme": .string(trendScheme),
            "estimator": .string(trendEstimator),
        ]
        // "auto" and "none" both leave the engine to decide; the old
        // `?? 24` silently turned None into a daily-cycle test.
        if let period = Int(trendSeasonal) {
            params["seasonal_period"] = .int(period)
        }
        if trendBlock > 0 { params["block_length"] = .int(trendBlock) }
        if trendSeed > 0 { params["seed"] = .int(trendSeed) }
        return params
    }

    /// The segmented fit's parameters, on the same series and seed.
    func trendBreakParams(_ path: String) -> [String: JSONValue] {
        var params: [String: JSONValue] = [
            "path": .string(path), "column": .string(seriesColumn),
            "max_segments": .int(trendSegments),
            "n_bootstrap": .int(trendBootstrap),
        ]
        if trendSeed > 0 { params["seed"] = .int(trendSeed) }
        return params
    }

    func runTrend() async {
        guard let series else { return }
        ensureSeriesColumn()
        if trendSegments > 1 {
            await runTrendBreaks(series.path)
        } else {
            guard let params = trendParams() else { return }
            await perform {
                let raw = try await self.call("trend", params)
                self.trendText = raw["text"]?.stringValue ?? ""
                self.trendResult = TrendNumbers(raw, column: self.seriesColumn)
                self.trendBreaks = []
                self.trendBreaksP = nil
                self.trendBreaksSignificant = false
                self.trendBreakAt = ""
                self.completed.insert("trend")
            }
        }
    }

    private func runTrendBreaks(_ path: String) async {
        let params = trendBreakParams(path)
        await perform {
            let raw = try await self.call("trend_breaks", params)
            self.trendText = raw["text"]?.stringValue ?? ""
            self.trendResult = nil
            self.trendBreaks =
                raw["segments"]?.arrayValue?.compactMap { TrendSegment($0) } ?? []
            self.trendBreaksP = raw["p_value"]?.doubleValue
            self.trendBreaksSignificant = raw["significant"]?.boolValue ?? false
            self.trendBreakAt = raw["best_break"]?.stringValue ?? ""
            self.completed.insert("trend")
        }
    }

    func runMultiscale() async {
        guard let run = runArchive, let result = normalisedPath else { return }
        await perform {
            var params: [String: JSONValue] = [
                "run": .string(run), "result": .string(result),
                "fast_days": .int(self.multiscaleFastDays),
                "meso_days": .int(self.multiscaleMesoDays),
                "slow_days": .int(self.multiscaleSlowDays),
                "n_samples": .int(self.multiscaleSamples),
            ]
            if !self.resamplesAllTogether {
                params["variables"] = .array(self.resampleList.map { .string($0) })
            }
            let raw = try await self.call("multiscale", params)
            self.multiscaleSeries = SeriesPayload(raw["series"] ?? .null)
            self.multiscaleBands =
                raw["bands"]?.arrayValue?.compactMap { MultiscaleBand($0) } ?? []
            self.multiscaleNotes =
                raw["notes"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.multiscaleDominant = raw["dominant"]?.stringValue
            self.completed.insert("multiscale")
        }
    }

    /// The archive the separability check reads: the chosen one, else the one the
    /// normalisation or the training run wrote.
    var separabilityRun: String? {
        // The chemistry engines save no run archive of their own; an archive
        // chosen in the panel still counts.
        if let normalisation, ["ox", "regime"].contains(normalisation.engine) {
            return runArchive
        }
        return runArchive ?? normalisation?.modelRun ?? trained?.runPath
    }

    /// The diagnose call's parameters; nil until a run archive and a
    /// normalised result are chosen. The seed is left out when 0 to keep the
    /// engine's own default.
    func diagnoseParams() -> [String: JSONValue]? {
        guard let run = separabilityRun, let result = normalisedPath else { return nil }
        var params: [String: JSONValue] = [
            "run": .string(run), "result": .string(result),
            "met_cols": .array(covariateList.map { .string($0) }),
            "no_nonlinear": .bool(!separabilityNonlinear),
        ]
        if separabilitySeed > 0 { params["seed"] = .int(separabilitySeed) }
        return params
    }

    func runDiagnose() async {
        guard let params = diagnoseParams() else { return }
        await perform {
            let raw = try await self.call("diagnose", params)
            self.separabilityText = raw["text"]?.stringValue ?? ""
            self.separabilityRows =
                raw["summary"]?.arrayValue?.compactMap { DiagnosticRow($0) } ?? []
            self.separabilityWarnings =
                raw["warnings"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.separabilityWrf = raw["wrf_linear"]?.doubleValue
            self.completed.insert("diagnose")
        }
    }

    /// Parameters for Trap 1 RKD/HDD thermal mediation audit (`audit_mediation`).
    func auditMediationParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty else { return nil }
        let tempCol =
            numericColumns.first {
                ["t2m", "temp", "air_temp", "temperature"].contains($0.lowercased())
            } ?? ""
        guard !tempCol.isEmpty else { return nil }
        let disp = covariateList.filter { $0 != tempCol && $0 != fitSettings.target }
        var params: [String: JSONValue] = [
            "path": .string(path),
            "target": .string(fitSettings.target),
            "temp_col": .string(tempCol),
            "log_transform": .bool(true),
        ]
        if !disp.isEmpty {
            params["dispersion_vars"] = .array(disp.map { .string($0) })
        }
        return params
    }

    func runAuditMediation() async {
        guard let params = auditMediationParams() else { return }
        await perform {
            let raw = try await self.call("audit_mediation", params)
            self.mediationAuditText = raw["text"]?.stringValue ?? ""
            self.mediationAuditRisk = raw["risk"]?.stringValue ?? ""
            self.mediationAuditWarnings =
                raw["warnings"]?.arrayValue?.compactMap(\.stringValue) ?? []
        }
    }

    /// Parameters for Trap 3 diurnal well-mixed layer EIV leakage audit (`audit_eiv`).
    func auditEIVParams() -> [String: JSONValue]? {
        guard let result = normalisedPath else { return nil }
        var params: [String: JSONValue] = ["result": .string(result)]
        if let met = tablePath { params["met_path"] = .string(met) }
        return params
    }

    func runAuditEIV() async {
        guard let params = auditEIVParams() else { return }
        await perform {
            let raw = try await self.call("audit_eiv", params)
            self.eivAuditText = raw["text"]?.stringValue ?? ""
            self.eivAuditSeverity = raw["severity"]?.stringValue ?? ""
            self.eivAuditWarnings =
                raw["warnings"]?.arrayValue?.compactMap(\.stringValue) ?? []
        }
    }

    /// Parameters for Trap 3 external-validation Regression Calibration (`calibrate_met`).
    func calibrateMetParams() -> [String: JSONValue]? {
        guard let source = sourcePath, !calMetColumn.isEmpty, !calRefColumn.isEmpty,
            calMetColumn != calRefColumn
        else { return nil }
        let cond = numericColumns.filter {
            $0 != calMetColumn && $0 != calRefColumn && $0 != fitSettings.target
        }
        return [
            "path": .string(source),
            "met_col": .string(calMetColumn),
            "reference_col": .string(calRefColumn),
            "conditioning_cols": .array(Array(cond.prefix(8)).map { .string($0) }),
            "log_positive": .bool(calLogPositive),
            "replace": .bool(calReplace),
        ]
    }

    func runCalibrateMet() async {
        guard let params = calibrateMetParams() else { return }
        await perform {
            let raw = try await self.call("calibrate_met", params)
            self.calSummaryText = raw["text"]?.stringValue ?? ""
            guard let merged = raw["path"]?.stringValue else { return }
            self.sourcePath = merged
            self.tablePath = merged
            self.tableRevision += 1
            self.resetResults()
            self.calSummaryText = raw["text"]?.stringValue ?? ""
            if let outCol = raw["output_col"]?.stringValue, !outCol.isEmpty {
                self.covariates.insert(outCol)
            }
            await self.refreshWorkingTable()
        }
    }

    /// Parameters for Trap 3 zero-sonde latent BLH RTS Kalman fusion (`fuse_blh`).
    func fuseBlhParams() -> [String: JSONValue]? {
        guard let source = sourcePath, !fuseBlhColumn.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(source),
            "blh_col": .string(fuseBlhColumn),
            "kalman_tau_hours": .double(max(0.5, fuseKalmanTau)),
            "replace": .bool(fuseReplace),
        ]
        if !fuseWsColumn.isEmpty { params["ws_col"] = .string(fuseWsColumn) }
        if !fuseTempColumn.isEmpty { params["temp_col"] = .string(fuseTempColumn) }
        return params
    }

    func runFuseBlh() async {
        guard let params = fuseBlhParams() else { return }
        await perform {
            let raw = try await self.call("fuse_blh", params)
            self.fuseSummaryText = raw["text"]?.stringValue ?? ""
            guard let merged = raw["path"]?.stringValue else { return }
            self.sourcePath = merged
            self.tablePath = merged
            self.tableRevision += 1
            self.resetResults()
            self.fuseSummaryText = raw["text"]?.stringValue ?? ""
            if let outCol = raw["output_col"]?.stringValue, !outCol.isEmpty {
                self.covariates.insert(outCol)
            }
            await self.refreshWorkingTable()
        }
    }

    /// Add the physics (and optionally memory/stability) features the met columns allow to
    /// the working table, and tick them on Model.
    /// The met-features call's parameters; nil until a table is open. The
    /// group, tau, unit and stability flags are sent only when they differ from
    /// the engine's defaults, so an untouched page asks for exactly the default features.
    func metFeaturesParams(includeMemory: Bool, includeStability: Bool = false) -> [String: JSONValue]? {
        guard let source = sourcePath else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(source), "include_memory": .bool(includeMemory),
        ]
        if includeStability { params["include_stability"] = .bool(true) }
        let group = metFeatureGroup.trimmingCharacters(in: .whitespaces)
        if !group.isEmpty { params["group_col"] = .string(group) }
        if metFeatureTau > 0, metFeatureTau != 12.0 {
            params["residence_tau_hours"] = .double(metFeatureTau)
        }
        if metFeatureTempUnit != "auto" {
            params["temp_unit"] = .string(metFeatureTempUnit)
        }
        return params
    }

    func runMetFeatures(includeMemory: Bool, includeStability: Bool = false) async {
        guard let params = metFeaturesParams(
            includeMemory: includeMemory, includeStability: includeStability)
        else { return }
        await perform {
            let raw = try await self.call("met_features", params)
            guard let merged = raw["path"]?.stringValue else { return }
            self.featureAddition = FeatureAddition(raw)
            self.sourcePath = merged
            self.tablePath = merged
            self.tableRevision += 1
            self.resetResults()
            for name in (raw["added"]?.arrayValue?.compactMap(\.stringValue) ?? [])
            where !AppModel.calendarVariables.contains(name) && name != self.target {
                self.covariates.insert(name)
            }
            if !self.exclusionLines.isEmpty {
                let curated = try await self.call("curate", [
                    "path": .string(merged),
                    "exclude": .array(self.exclusionLines.map { .string($0) }),
                ])
                self.adoptCurated(curated, source: merged)
            }
            await self.refreshWorkingTable()
        }
    }

    // MARK: - Gap imputation (Chronos)

    /// The `impute` job's command line: fill one column's missing spans with
    /// the checkpoint's covariate-conditioned forecast. Reaches the same device
    /// and checkpoint as Normalise and Decompose.
    func imputeRequest() -> [String]? {
        guard canImpute, let path = tablePath else { return nil }
        var command = [
            "impute", path, "--target", imputeColumn, "--direction", imputeDirection,
        ]
        command += tableDateOptions
        if imputeUseMet, !covariateList.isEmpty {
            command += ["--met-vars", covariateList.joined(separator: ",")]
        }
        if imputeMaxGap > 0 { command += ["--max-gap", String(imputeMaxGap)] }
        if !imputeQuantiles.isEmpty { command += ["--quantiles", imputeQuantiles] }
        if imputeCalibrate { command += ["--calibrate"] }
        command += chronosWindowOptions
        if chronosDevice != "auto" { command += ["--device", chronosDevice] }
        if let model = chronosModelPath, !model.isEmpty {
            command += ["--model-path", model]
        }
        command += ["--out", "imputed.csv"]
        return command
    }

    var canImpute: Bool {
        tablePath != nil && !imputeColumn.isEmpty && !busy
    }

    func runImpute() async {
        guard let command = imputeRequest() else { return }
        await start(command, label: "impute")
    }

    /// Draw the imputed series beside the observed one. The filled-row count is
    /// the file's own `is_imputed` flags, not the console text.
    private func readImputeSeries(_ path: String) async {
        await perform {
            let raw = try await self.call("series", ["path": .string(path)])
            guard let payload = SeriesPayload(raw) else { return }
            self.imputePath = payload.path
            self.imputeSeries = payload
            self.imputeFilled =
                payload.columns["is_imputed"]?.compactMap { $0 }.filter { $0 > 0.5 }.count ?? 0
        }
    }

    /// The filled-row count from the engine's `[impute] filled N rows` line.
    private static func filledCount(in tail: String) -> Int? {
        guard let range = tail.range(of: #"filled [\d,]+ rows"#, options: .regularExpression)
        else { return nil }
        return Int(tail[range].filter(\.isNumber))
    }

    // MARK: - Data screening and lag structure

    /// The QA/QC screen reads the working table directly: it writes a cleaned
    /// copy and a flags table, and leaves the table the later steps use alone.
    var canScreen: Bool {
        tablePath != nil && !target.isEmpty && !busy
    }

    func screenRequest() -> [String]? {
        guard canScreen, let path = tablePath else { return nil }
        var command = [
            "screen-aq", path, "--target", target, "--negative-action", screenNegative,
        ]
        command += tableDateOptions
        if screenMaxValue > 0 { command += ["--max-value", String(screenMaxValue)] }
        if screenMinValue != 0 { command += ["--min-value", String(screenMinValue)] }
        let bounds = screenBounds.trimmingCharacters(in: .whitespacesAndNewlines)
        if !bounds.isEmpty { command += ["--bounds", bounds] }
        command +=
            screenFlatline > 0
            ? ["--flatline-window", String(screenFlatline)] : ["--no-flatline"]
        if screenIQRRule > 0 { command += ["--iqr-multiplier", String(screenIQRRule)] }
        if screenMetBounds { command += ["--met-bounds"] }
        let group = screenGroup.trimmingCharacters(in: .whitespaces)
        if !group.isEmpty { command += ["--group-col", group] }
        command += ["--out", "screen"]
        return command
    }

    func runScreen() async {
        guard let command = screenRequest() else { return }
        await start(command, label: "screen")
    }

    private func readScreen(summary: String, cleaned: String) async {
        await perform {
            let raw = try await self.call("json", ["path": .string(summary)])
            self.screenSummary = ScreenSummary(raw)
            self.screenPath = cleaned
            let reading = try await self.call(
                "readings", ["path": .string(cleaned), "kind": .string("data")])
            self.screenReading = reading["text"]?.stringValue ?? ""
        }
    }

    /// The lag diagnosis needs only the table; a driver adds the CCF.
    var canLag: Bool {
        tablePath != nil && !target.isEmpty && !busy
    }

    func lagRequest() -> [String]? {
        guard canLag, let path = tablePath else { return nil }
        var command = ["lag", path, "--target", target, "--max-lag", String(lagMaxLag)]
        command += tableDateOptions
        let driver = lagDriver.trimmingCharacters(in: .whitespaces)
        if !driver.isEmpty { command += ["--driver", driver] }
        command += [lagPrewhiten ? "--prewhiten" : "--no-prewhiten"]
        if lagMaxAR != 24 { command += ["--max-ar", String(lagMaxAR)] }
        if lagAlpha != 0.05 { command += ["--alpha", String(lagAlpha)] }
        let freq = lagFreq.trimmingCharacters(in: .whitespaces)
        if !freq.isEmpty { command += ["--freq", freq] }
        command += ["--out", "lag"]
        return command
    }

    func runLag() async {
        guard let command = lagRequest() else { return }
        await start(command, label: "lag")
    }

    private func readLag(summary: String, acf: String, pacf: String, ccf: String?) async {
        await perform {
            let raw = try await self.call("json", ["path": .string(summary)])
            self.lagSummary = LagSummary(raw)
            self.lagSummaryPath = summary
            self.lagACF = LagPoint.decode(
                try await self.call("series", ["path": .string(acf)]))
            self.lagPACF = LagPoint.decode(
                try await self.call("series", ["path": .string(pacf)]))
            if let ccf {
                self.lagCCF = LagPoint.decode(
                    try await self.call("series", ["path": .string(ccf)]))
            } else {
                self.lagCCF = []
            }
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

    /// Write the job history as a bash script the analyst can keep and re-run.
    /// The bridge reads each job's `job.json`, so the script covers runs this
    /// launch did not start; the confirmation is the path the Jobs panel shows.
    func saveScript(to path: String) async {
        await perform {
            let raw = try await self.call("script", ["path": .string(path)])
            self.scriptPath = raw["path"]?.stringValue ?? path
            self.scriptCount = raw["commands"]?.intValue ?? 0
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
            .compactMap { AssistantProvider($0) }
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
                    models: (object["models"]?.arrayValue ?? []).compactMap { AssistantModel($0) },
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
        assistantCatalogue = (raw["models"]?.arrayValue ?? []).compactMap { AssistantModel($0) }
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
                Task { @MainActor in await self.apply(event: event, to: answerId) }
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

    // MARK: - Ask AI from a panel, the palette and the menu

    /// Put a prompt in the assistant's composer and reveal the column; never sends,
    /// so the analyst can edit it first.
    func askAssistant(_ prompt: String) {
        let clean = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        showAssistant = true
        assistantChat.draft = clean
        assistantChat.composerFocusRequest &+= 1
    }

    /// The question this panel invites, in the interface's language.
    func contextualAssistantPrompt() -> String {
        switch panel ?? .overview {
        case .overview:
            return language.text(
                "Summarize what this workspace currently holds: the table, the model, the latest fit and results.",
                "总结当前工作区的状态：表格、模型、最近的拟合与结果。")
        case .data, .dataStudio:
            return language.text(
                "Inspect this dataset: coverage, gaps, variable roles, and which variables look like useful targets and predictors.",
                "检查当前数据集：覆盖范围、缺失、变量角色，以及哪些变量适合作为目标与预测变量。")
        case .model:
            return language.text(
                "Propose a target and predictor set for this table, then train it and read the fit.",
                "为当前表格推荐目标与预测变量组合，然后训练并解读拟合结果。")
        case .normalise:
            return language.text(
                "Normalise the record with the current model and summarize the result.",
                "用当前模型归一化整段记录并总结结果。")
        case .decompose:
            return language.text(
                "Decompose the emission signal and summarize its components and trend.",
                "分解排放信号，并总结各分量与趋势。")
        case .trend:
            return language.text(
                "Read the trend panel and say which changes are real against the record's noise.",
                "解读趋势面板，并说明哪些变化在记录噪声之上是真实的。")
        case .events:
            return language.text(
                "Inspect the event search and summarize the events it found.",
                "检查事件搜索，并总结找到的事件。")
        case .worldModel:
            return language.text(
                "Read the world model and summarize the future covariates it supplies.",
                "解读世界模型，并总结它提供的未来协变量。")
        case .rolling, .pdp, .uncertainty:
            return language.text(
                "Inspect this diagnostic panel and say what it shows and what would change the reading.",
                "检查当前诊断面板，说明它显示了什么，以及哪些因素会改变结论。")
        case .scm, .benchmark, .polar, .network, .transport:
            return language.text(
                "Read this panel and summarize its result for the analysis.",
                "解读当前面板，并总结它对本次分析的意义。")
        case .report:
            return language.text(
                "Draft the methods paragraph and the result summary for the report.",
                "为报告起草方法段落与结果摘要。")
        case .jobs:
            return language.text(
                "Check the jobs panel and report the state of every running or recent job.",
                "查看任务面板，并报告每个运行中或近期任务的进展。")
        case .methods:
            return language.text(
                "Draft a methods paragraph for this analysis with the settings it actually used.",
                "按本次分析实际使用的设置，起草方法段落。")
        case .settings:
            return language.text(
                "Summarize the assistant's current provider, model and what context it receives.",
                "总结助手当前使用的提供方、模型，以及它接收的上下文。")
        case .assistant:
            return assistantChat.suggestedPrompt(self)
        }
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

    /// The ticked pollutant names, split the way the field writes them.
    static func stationPollutantList(_ text: String) -> [String] {
        text.components(separatedBy: CharacterSet(charactersIn: ", \n"))
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// The station codes the fetch downloads, split at commas and newlines.
    static func stationCodeList(_ text: String) -> [String] {
        text.components(separatedBy: CharacterSet(charactersIn: ",\n"))
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// The range the fetch uses: the two fields, or Qt's default of three
    /// years back (Jan 1) to three days ago when both are blank.
    func stationDateRange() -> (String, String) {
        if !stationFrom.isEmpty && !stationTo.isEmpty { return (stationFrom, stationTo) }
        let calendar = Calendar(identifier: .gregorian)
        let today = calendar.startOfDay(for: Date())
        let end = calendar.date(byAdding: .day, value: -3, to: today) ?? today
        let year = calendar.component(.year, from: today)
        let start = calendar.date(from: DateComponents(year: year - 3, month: 1, day: 1)) ?? end
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        return (formatter.string(from: start), formatter.string(from: end))
    }

    /// The station search: the network, its filter and the ticked species.
    func stationListParams() -> [String: JSONValue]? {
        let pollutants = Self.stationPollutantList(stationPollutants)
        guard !pollutants.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "provider": .string(stationProvider),
            "pollutants": .array(pollutants.map { .string($0) }),
        ]
        if stationProvider == "uk" { params["source"] = .string(stationSource) }
        if !stationCountry.isEmpty { params["country"] = .string(stationCountry) }
        if !stationKey.isEmpty { params["api_key"] = .string(stationKey) }
        return params
    }

    /// The fetch reads the written station list (codes resolve off it) and
    /// takes the range, meteorology source and account key along.
    func stationFetchParams() -> [String: JSONValue]? {
        guard let list = stationListPath else { return nil }
        let codes = Self.stationCodeList(stationCodes)
        guard !codes.isEmpty, var params = stationListParams() else { return nil }
        let (from, to) = stationDateRange()
        params["stations_path"] = .string(list)
        params["codes"] = .string(codes.joined(separator: ","))
        params["date_from"] = .string(from)
        params["date_to"] = .string(to)
        params["met"] = .string(stationMet)
        return params
    }

    func runStationList() async {
        guard let params = stationListParams() else { return }
        await perform {
            let raw = try await self.call("station_list", params)
            let table = TableSummary(raw["table"] ?? .null)
            self.stationListPath = raw["path"]?.stringValue
            self.stationListTable = table
            self.stationListRows = raw["rows"]?.intValue ?? 0
            // The first station is the obvious starting point; a numeric
            // OpenAQ id comes back as a number, not a string.
            if self.stationCodes.isEmpty, let first = table?.preview.first?["code"] {
                self.stationCodes = first.stringValue ?? first.intValue.map { String($0) } ?? ""
            }
        }
    }

    func runStationFetch() async {
        guard let params = stationFetchParams() else { return }
        await perform {
            let raw = try await self.call("station_fetch", params)
            self.stationDataPath = raw["path"]?.stringValue
            self.stationDataTable = TableSummary(raw["table"] ?? .null)
            self.stationDataRows = raw["rows"]?.intValue ?? 0
            self.stationDataStations = raw["stations"]?.intValue ?? 0
            self.stationDataPollutants =
                raw["pollutants"]?.arrayValue?.compactMap(\.stringValue) ?? []
        }
    }

    // MARK: - Transport

    /// The joint inversion's command line; nil until footprints and an
    /// observed series are chosen. The optional flags describe the panel
    /// schema and the regionalisation the inversion fits.
    func invertRequest() -> [String]? {
        guard let series = transportSeries else { return nil }
        let specs = footprintSpecs
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard !specs.isEmpty else { return nil }
        var command = ["invert-footprints"]
        for spec in specs { command += ["--footprint", spec] }
        command += ["--series", series]
        if !invertDateCol.isEmpty { command += ["--date-col", invertDateCol] }
        if !invertUnitCol.isEmpty { command += ["--unit-col", invertUnitCol] }
        if !invertValueCol.isEmpty { command += ["--value-col", invertValueCol] }
        if !invertRegionCols.isEmpty { command += ["--region-cols", invertRegionCols] }
        if invertSpatialAlpha != 0 {
            command += ["--spatial-alpha", String(invertSpatialAlpha)]
        }
        if invertSpatialScaleKm > 0 {
            command += ["--spatial-scale-km", String(invertSpatialScaleKm)]
        }
        if invertBootstraps > 0 {
            command += ["--n-bootstrap", String(invertBootstraps)]
        }
        if invertSeed > 0 { command += ["--seed", String(invertSeed)] }
        command += ["--out", "inversion"]
        return command
    }

    func runInversion() async {
        guard let command = invertRequest() else { return }
        await start(command, label: "invert")
    }

    func readInversion(_ summary: String) async {
        await perform {
            let raw = try await self.call("inversion", ["path": .string(summary)])
            self.inversionText = raw["text"]?.stringValue ?? ""
        }
    }

    /// Cluster the back-trajectories into air-mass groups: a tdump glob, the
    /// linkage (Ward over km, or Sirois–Bottenheim angles), and — when the
    /// working table has a target — the target summarised within each group.
    var canCluster: Bool {
        !clusterTdumps.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !busy
    }

    var clusterProblem: (String, String)? {
        if clusterTdumps.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return (
                language.text("Choose the trajectory files", "请选择轨迹文件"),
                language.text(
                    "One HYSPLIT tdump file, or a glob over several, e.g. /data/tdump_*.",
                    "可选择单个 HYSPLIT tdump 文件，或用通配符匹配多个，如 /data/tdump_*。")
            )
        }
        return nil
    }

    func clusterRequest() -> [String]? {
        guard canCluster else { return nil }
        var command = [
            "cluster-trajectories",
            "--tdumps", clusterTdumps.trimmingCharacters(in: .whitespacesAndNewlines),
            "--metric", clusterMetric,
        ]
        if clusterMetric == "angle", clusterUseRust { command += ["--backend", "rust"] }
        if clusterCount > 1 { command += ["--n-clusters", String(clusterCount)] }
        if clusterMinHours > 0 { command += ["--min-hours", String(clusterMinHours)] }
        let site = clusterSite.trimmingCharacters(in: .whitespaces)
        if !site.isEmpty { command += ["--site", site] }
        if clusterMaxClusters > 0 {
            command += ["--max-clusters", String(clusterMaxClusters)]
        }
        if clusterPoints > 0 { command += ["--n-points", String(clusterPoints)] }
        if clusterZScale != 0 { command += ["--z-scale", String(clusterZScale)] }
        if clusterSummarise, let path = tablePath, !target.isEmpty {
            command += ["--series", path, "--value-col", target]
            if !clusterTolerance.isEmpty {
                command += ["--tolerance", clusterTolerance]
            }
            if !clusterDateCol.isEmpty { command += ["--date-col", clusterDateCol] }
        }
        command += ["--out", "clusters"]
        return command
    }

    func runClusters() async {
        guard let command = clusterRequest() else { return }
        await start(command, label: "cluster")
    }

    /// The cluster tables the job wrote, kept as the drawing and reading payloads
    /// and as the paths the print figure reads.
    private func readClusters(summary: String, centroids: String) async {
        await perform {
            let summaryRaw = try await self.call("series", ["path": .string(summary)])
            self.clusterSummary = ClusterSummaryPayload(summaryRaw)
            let centroidRaw = try await self.call("series", ["path": .string(centroids)])
            self.clusterCentroids = ClusterCentroidPayload(centroidRaw)
            let folder = (summary as NSString).deletingLastPathComponent
            self.clusterSummaryPath = summary
            self.clusterCentroidsPath = centroids
            self.clusterLabelsPath = folder + "/cluster_labels.csv"
            self.clusterTSVPath = folder + "/cluster_tsv.csv"
        }
    }

    // MARK: - Network

    func useNetworkPanel(_ path: String) {
        networkPanelPath = path
        networkSites = nil
    }

    /// The network fit's parameters: the pooled table, the Model page's
    /// meteorology and, when named, the table's own schema.
    func networkParams() -> [String: JSONValue]? {
        guard let path = networkPanelPath, !covariateList.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(path),
            "met_cols": .array(covariateList.map { .string($0) }),
            "samples": .int(networkSamples),
            "factors": .int(networkFactors),
        ]
        let date = networkDateCol.trimmingCharacters(in: .whitespaces)
        let unit = networkUnitCol.trimmingCharacters(in: .whitespaces)
        let value = networkValueCol.trimmingCharacters(in: .whitespaces)
        if !date.isEmpty { params["date_col"] = .string(date) }
        if !unit.isEmpty { params["unit_col"] = .string(unit) }
        if !value.isEmpty { params["value_col"] = .string(value) }
        return params
    }

    func runNetwork() async {
        guard let params = networkParams() else { return }
        await perform {
            let raw = try await self.call("network", params)
            self.networkSites = NetworkPayload(raw)
        }
    }

    /// The site embedding card's parameters: the same pooled table and schema
    /// the network fit names. The k range must be real (2 <= LO < HI), or the
    /// card is offered disabled rather than failing after the embedding pass.
    func embedSitesParams() -> [String: JSONValue]? {
        guard let path = networkPanelPath, embedKMin >= 2, embedKMax > embedKMin else {
            return nil
        }
        var params: [String: JSONValue] = [
            "path": .string(path),
            "k_range": .string("\(embedKMin),\(embedKMax)"),
            "metric": .string(embedMetric),
            "projection": .string(embedProjection),
            "seed": .int(embedSeed),
        ]
        let date = networkDateCol.trimmingCharacters(in: .whitespaces)
        let unit = networkUnitCol.trimmingCharacters(in: .whitespaces)
        let value = networkValueCol.trimmingCharacters(in: .whitespaces)
        let group = embedGroupCol.trimmingCharacters(in: .whitespaces)
        if !date.isEmpty { params["date_col"] = .string(date) }
        if !unit.isEmpty { params["site_col"] = .string(unit) }
        if !value.isEmpty { params["value_col"] = .string(value) }
        if !group.isEmpty { params["group_col"] = .string(group) }
        if embedContextLength > 0 {
            params["context_length"] = .int(embedContextLength)
        }
        if chronosDevice != "auto" { params["device"] = .string(chronosDevice) }
        return params
    }

    func runEmbedSites() async {
        guard let params = embedSitesParams() else { return }
        await perform {
            let raw = try await self.call("embed_sites", params)
            self.embedVectorsPath = raw["path"]?.stringValue
            self.embedSilhouettePath = raw["silhouette_path"]?.stringValue
            self.embedProjectionPath = raw["projection_path"]?.stringValue
            self.embedSummaryPath = raw["summary_path"]?.stringValue
            self.embedSites = raw["sites"]?.intValue ?? 0
            self.embedDims = raw["dims"]?.intValue ?? 0
            self.embedKScores = raw["k_scores"]?.intValue ?? 0
            self.embedContextUsed = raw["context_length"]?.intValue ?? 0
            self.embedPoints = raw["points"]?.arrayValue?.compactMap(EmbedPoint.init) ?? []
            self.embedGroups = raw["groups"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.embedSilhouette = SeriesPayload(raw["silhouette"] ?? .null)
        }
    }

    // MARK: - Report

    func useReportRun(_ path: String) {
        reportRun = path
        reportPath = nil
    }

    /// Whether the figure laid out for print can ride in the HTML report:
    /// the file must exist, be a browser-displayable image, and the report
    /// must be HTML — Markdown carries no image bytes.
    var canEmbedFigure: Bool {
        guard reportFormat == "html", let path = figurePath, !path.isEmpty else { return false }
        guard FileManager.default.fileExists(atPath: path) else { return false }
        return Self.embeddableFigureSuffixes.contains(
            (path as NSString).pathExtension.lowercased())
    }

    func reportRequest() -> [String]? {
        guard let run = reportRun else { return nil }
        var command = ["report", run]
        let title = reportTitle.trimmingCharacters(in: .whitespaces)
        if !title.isEmpty { command += ["--title", title] }
        // The report speaks the window's language, as the Qt export does.
        command += ["--lang", language == .chinese ? "zh" : "en"]
        if reportEmbedFigure, canEmbedFigure, let figure = figurePath {
            command += ["--extra-image", figure]
        }
        command += ["--out", "report." + reportFormat]
        return command
    }

    func runReport() async {
        guard let command = reportRequest() else { return }
        await start(command, label: "report")
        if let job = job, let written = job.files.first(where: { $0.hasSuffix("." + reportFormat) }) {
            reportPath = written
        }
    }

    // MARK: - Figure for print

    /// The results on screen that can be laid out for print, in the page's order.
    var availableFigureKinds: [String] {
        var kinds: [String] = []
        if normalisedPath != nil { kinds.append("normalise") }
        if decompositionPath != nil { kinds.append("decomposition") }
        if imputePath != nil { kinds.append("imputation") }
        if clusterCentroidsPath != nil { kinds.append("clusters") }
        if embedVectorsPath != nil { kinds.append("embedding") }
        if attentionPath != nil { kinds.append("attention") }
        // The model-check results the pages already draw: the dependence
        // grids, the synthetic-control fit and its HonestDiD bounds. Appended
        // after the earlier results so a picker that showed one of them
        // keeps its selection.
        if pdpPath != nil { kinds.append("pdp") }
        if chronosPDPPath != nil { kinds.append("chronos-pdp") }
        if scmPath != nil { kinds.append("scm") }
        if scmHonestPath != nil { kinds.append("honest-did") }
        if receptorGridPath != nil { kinds.append("receptor-grid") }
        if sourceInversionPath != nil { kinds.append("footprints") }
        // The world-model results: the what-if rollout (its wide table),
        // the separability landscape (archive + the record on screen) and
        // the interaction heatmap (the summary `--interactions` wrote).
        if worldRolloutPath != nil { kinds.append("world-rollout") }
        if worldModelPath != nil, tablePath != nil { kinds.append("separability-landscape") }
        if decompositionInteractionsPath != nil { kinds.append("shapley") }
        // The causal fit checks and the latent model's event strip: the
        // event-study view of the fit, the placebo bands, the donor-
        // resampling bands, and the innovation scores against the record.
        if scmPath != nil { kinds.append("scm-event-study") }
        if scmPlaceboPath != nil { kinds.append("scm-placebo") }
        if scmUncertaintyPath != nil { kinds.append("scm-uncertainty") }
        if eventsPath != nil, eventScorePath != nil { kinds.append("jepa-anomalies") }
        // The data tab's own views, redrawn from the loaded table: the
        // polar binning, the wind and pollution roses, and the cycle
        // profiles of the column the Data page charts.
        if tablePath != nil {
            kinds.append("polar")
            kinds.append("roses")
        }
        if tablePath != nil, !cycleColumn.isEmpty { kinds.append("cycles") }
        // The record's own target series, with the interval columns a run
        // wrote beside it when the table carries them.
        if tablePath != nil, !target.isEmpty { kinds.append("series") }
        return kinds
    }

    var effectiveFigureKind: String {
        availableFigureKinds.contains(figureKind)
            ? figureKind : (availableFigureKinds.first ?? "normalise")
    }

    private var figureInputPath: String? {
        switch effectiveFigureKind {
        case "normalise": return normalisedPath
        case "decomposition": return decompositionPath
        case "imputation": return imputePath
        case "clusters": return clusterCentroidsPath
        case "embedding": return embedVectorsPath
        case "attention": return attentionPath
        case "pdp": return pdpPath
        case "chronos-pdp": return chronosPDPPath
        case "scm": return scmPath
        case "honest-did": return scmHonestPath
        case "receptor-grid": return receptorGridPath
        case "footprints": return sourceInversionPath
        case "world-rollout": return worldRolloutPath
        case "separability-landscape": return tablePath
        case "shapley": return decompositionInteractionsPath
        case "scm-event-study": return scmPath
        case "scm-placebo": return scmPlaceboPath
        case "scm-uncertainty": return scmUncertaintyPath
        case "jepa-anomalies": return eventScoreSource?.path
        case "polar", "roses", "cycles", "series": return tablePath
        default: return nil
        }
    }

    /// The record and column an events run's score strip was made from: the
    /// JEPA strip comes from the events job itself, scored on the working
    /// table against the fitting target, while a classical strip carries a
    /// JSON record of the series and column the bridge scored — the
    /// normalised record, which is not necessarily the working table.
    private var eventScoreSource: (path: String, column: String)? {
        guard let score = eventScorePath else { return nil }
        if let data = FileManager.default.contents(atPath: score + ".json"),
            let record = try? JSONDecoder().decode(JSONValue.self, from: data),
            let source = record["source"]?.stringValue,
            let column = record["column"]?.stringValue,
            FileManager.default.fileExists(atPath: source)
        {
            return (source, column)
        }
        let column = target.trimmingCharacters(in: .whitespaces)
        if let table = tablePath, !column.isEmpty { return (table, column) }
        return nil
    }

    var canFigure: Bool {
        guard figureInputPath != nil, !busy else { return false }
        if effectiveFigureKind == "clusters" { return clusterSummaryPath != nil }
        if effectiveFigureKind == "scm" {
            return !cutoff.trimmingCharacters(in: .whitespaces).isEmpty
        }
        // The transport maps are drawn from the summary and companion
        // tables their steps write beside the result; without them the
        // figure cannot say what it is (which receptor, which grid).
        if effectiveFigureKind == "receptor-grid", let path = receptorGridPath {
            let summary = (path as NSString).deletingPathExtension + ".json"
            return FileManager.default.fileExists(atPath: summary)
        }
        if effectiveFigureKind == "footprints", let path = sourceInversionPath {
            let contributions = ((path as NSString).deletingLastPathComponent as NSString)
                .appendingPathComponent("source_inversion_contributions.csv")
            return FileManager.default.fileExists(atPath: contributions)
        }
        // The Shapley heatmap is drawn from the two matrices the
        // interactions run writes beside its summary; without them only the
        // time-averaged summary exists and there is nothing to draw.
        if effectiveFigureKind == "shapley", let path = decompositionInteractionsPath {
            let stem = (path as NSString).deletingPathExtension
            return FileManager.default.fileExists(atPath: stem + "_std_matrix.csv")
                && FileManager.default.fileExists(atPath: stem + "_mean_matrix.csv")
        }
        // The three causal figures mark the intervention, so they need the
        // cutoff the fit used (the same field the fit card records).
        if ["scm-event-study", "scm-placebo", "scm-uncertainty"].contains(effectiveFigureKind) {
            return !cutoff.trimmingCharacters(in: .whitespaces).isEmpty
        }
        // The anomaly strip is drawn from the score file and episodes the
        // JEPA events run wrote; without both there is nothing to shade.
        if effectiveFigureKind == "jepa-anomalies", let scores = eventScorePath,
            let episodes = eventsPath
        {
            return eventScoreSource != nil
                && FileManager.default.fileExists(atPath: scores)
                && FileManager.default.fileExists(atPath: episodes)
        }
        return true
    }

    func figureRequest() -> [String]? {
        guard canFigure, let input = figureInputPath else { return nil }
        var command = [
            "figure", input, "--kind", effectiveFigureKind, "--preset", figurePreset,
            "--format", figureFormat,
        ]
        if figureWidth > 0 { command += ["--width-mm", String(figureWidth)] }
        if figureHeight > 0 { command += ["--height-mm", String(figureHeight)] }
        if figureDPI > 0 { command += ["--dpi", String(figureDPI)] }
        if !figureFormulas { command += ["--no-formulas"] }
        if !figureLegendLoc.isEmpty { command += ["--legend-loc", figureLegendLoc] }
        if figureLegendColumns > 0 {
            command += ["--legend-columns", String(figureLegendColumns)]
        }
        if figureLegendSize > 0 { command += ["--legend-size", String(figureLegendSize)] }
        if figureLegendFrame == "on" { command += ["--legend-frame"] }
        if figureLegendFrame == "off" { command += ["--no-legend-frame"] }
        if figureLineWidth > 0 { command += ["--line-width", String(figureLineWidth)] }
        if figureMarkerSize > 0 { command += ["--marker-size", String(figureMarkerSize)] }
        if figureTickSize > 0 { command += ["--tick-size", String(figureTickSize)] }
        let rotation = figureTickRotation.trimmingCharacters(in: .whitespaces)
        if !rotation.isEmpty, Double(rotation) != nil {
            command += ["--tick-rotation", rotation]
        }
        if !figureColorbarLoc.isEmpty { command += ["--colorbar-loc", figureColorbarLoc] }
        if figureColorbarWidth > 0 && figureColorbarHeight > 0 {
            command += ["--colorbar-width-mm", String(figureColorbarWidth)]
            command += ["--colorbar-height-mm", String(figureColorbarHeight)]
        }
        let title = figureTitle.trimmingCharacters(in: .whitespaces)
        if !title.isEmpty { command += ["--title", title] }
        if effectiveFigureKind == "clusters" {
            if let summary = clusterSummaryPath { command += ["--summary", summary] }
            if let labels = clusterLabelsPath { command += ["--labels", labels] }
            if let tsv = clusterTSVPath { command += ["--tsv", tsv] }
            if figureShowTSV { command += ["--show-tsv"] }
        }
        if effectiveFigureKind == "attention" {
            // The groups CSV is the input; the lag profile and the summary
            // sit beside it and the CLI finds them there, so pass them only
            // when the result recorded other paths.
            if let time = attentionTimePath { command += ["--time", time] }
            if let summary = attentionSummaryPath { command += ["--summary", summary] }
        }
        if effectiveFigureKind == "scm" {
            command += ["--cutoff", cutoff.trimmingCharacters(in: .whitespaces)]
        }
        if effectiveFigureKind == "receptor-grid" {
            // The map is drawn from the grid table and its summary; the
            // region outlines the transport card names ride along, as the
            // Qt window's receptor map draws them.
            for path in regionFilePaths { command += ["--region-file", path] }
        }
        if effectiveFigureKind == "world-rollout" {
            // The certificate badge needs the run's summary; a rollout made
            // outside the app may not have one, and the curve still draws.
            if let summary = worldRolloutSummaryPath,
                FileManager.default.fileExists(atPath: summary)
            {
                command += ["--summary", summary]
            }
        }
        if effectiveFigureKind == "separability-landscape", let model = worldModelPath {
            // The landscape re-scores the record on screen, and the archive
            // holds the selected gamma the figure marks.
            command += ["--model", model]
        }
        if effectiveFigureKind == "shapley", figureShapleyMean {
            command += ["--stat", "mean"]
        }
        if figurePanelLetters {
            command += ["--panel-letters", figurePanelStyle]
            let start = figurePanelStart.isEmpty ? "a" : figurePanelStart
            if start != "a" { command += ["--panel-start", start] }
            if !figurePanelBold { command += ["--panel-plain"] }
        }
        if ["scm-event-study", "scm-placebo", "scm-uncertainty"].contains(effectiveFigureKind) {
            command += ["--cutoff", cutoff.trimmingCharacters(in: .whitespaces)]
        }
        if effectiveFigureKind == "scm-event-study", let band = scmPlaceboPath,
            FileManager.default.fileExists(atPath: band)
        {
            // The event study shades the placebo band the placebo card
            // wrote, when one exists.
            command += ["--band", band]
        }
        if effectiveFigureKind == "jepa-anomalies" {
            if let scores = eventScorePath { command += ["--score", scores] }
            if let episodes = eventsPath { command += ["--events", episodes] }
            if let source = eventScoreSource { command += ["--value-col", source.column] }
        }
        if effectiveFigureKind == "polar" || effectiveFigureKind == "roses" {
            command += [
                "--value-col", polarValue,
                "--wd-col", polarWindDirection,
                "--ws-col", polarWindSpeed,
            ]
            if effectiveFigureKind == "polar" {
                command += ["--statistic", polarStatistic]
            }
        }
        if effectiveFigureKind == "cycles" {
            command += ["--value-col", cycleColumn]
        }
        if effectiveFigureKind == "series" {
            command += ["--value-col", target]
        }
        if effectiveFigureKind == "honest-did" {
            // Label the fitted result, not the dials: the run records the
            // class and level it used. A nil breakdown is an infinite M*
            // (the bridge writes null for it), so nothing is marked.
            let method = scmHonestMethodDone.isEmpty ? scmHonestMethod : scmHonestMethodDone
            command += ["--method", method]
            let level = scmHonestCIDone ?? scmHonestCI
            if level > 0 { command += ["--ci-level", String(level)] }
            if let breakdown = scmHonestBreakdownM, breakdown.isFinite {
                command += ["--breakdown-m", String(breakdown)]
            }
        }
        command += ["--out", "figure." + figureFormat]
        return command
    }

    func runFigure() async {
        guard let command = figureRequest() else { return }
        await start(command, label: "figure")
    }

    // MARK: - Polar

    func polarParams() -> [String: JSONValue]? {
        guard let path = tablePath else { return nil }
        return [
            "path": .string(path),
            "value_col": .string(polarValue),
            "wd_col": .string(polarWindDirection),
            "ws_col": .string(polarWindSpeed),
            "statistic": .string(polarStatistic),
        ]
    }

    func runPolar() async {
        guard let params = polarParams() else { return }
        await perform {
            let raw = try await self.call("polar", params)
            self.polar = PolarPayload(raw)
        }
    }

    // MARK: - Benchmarks

    /// The generator dials, in CLI form; the zero values are the engine's own.
    private var benchmarkOptions: [String] {
        var options: [String] = []
        if benchFamily.hasPrefix("F6") {
            options += ["--interaction-lambda", String(benchLambda)]
            if benchFloorQuantile > 0 {
                options += ["--floor-clip-quantile", String(benchFloorQuantile)]
            }
        }
        if benchEventStartDay > 0 { options += ["--event-start-day", String(benchEventStartDay)] }
        if benchEventDurationDays > 0 {
            options += ["--event-duration-days", String(benchEventDurationDays)]
        }
        if benchEventReductionPct > 0 {
            options += ["--event-reduction-pct", String(benchEventReductionPct)]
        }
        if benchTrendPct != 0 { options += ["--trend-pct-per-year", String(benchTrendPct)] }
        if benchNoiseSD > 0 { options += ["--noise-sd", String(benchNoiseSD)] }
        if benchSeed > 0 { options += ["--seed", String(benchSeed)] }
        let start = benchStartDate.trimmingCharacters(in: .whitespaces)
        if !start.isEmpty { options += ["--start-date", start] }
        if benchFrequency != "h" { options += ["--freq", benchFrequency] }
        return options
    }

    /// The command the Benchmark page runs. `evaluate` scores the normalised
    /// series on screen against the generated truth; it needs that series.
    func benchmarkRequest(evaluate: Bool = false) -> [String]? {
        var command =
            ["benchmark", "--family", benchFamily, "--n-days", String(benchDays)]
            + benchmarkOptions
        if evaluate {
            guard let result = normalisedPath else { return nil }
            command += ["--evaluate", result, "--col", seriesColumn]
            if benchShuffle { command += ["--shuffle-control"] }
        }
        command += ["--out", "benchmark"]
        return command
    }

    func runBenchmark() async {
        guard let command = benchmarkRequest() else { return }
        await start(command, label: "benchmark")
    }

    /// Score the normalisation on screen against the benchmark's known truth: how
    /// much of the event survived and how far the level moved. The benchmark is
    /// generated with the settings on the panel, so normalise that record first.
    func runBenchmarkScore() async {
        guard let command = benchmarkRequest(evaluate: true) else { return }
        await start(command, label: "benchmark-score")
    }

    private func readScores(_ path: String) async {
        await perform {
            let raw = try await self.call("json", ["path": .string(path)])
            self.benchmarkScores = BenchmarkScores(raw)
        }
    }

    /// The world-model benchmark needs no table: the harness synthesises
    /// each family. The method list must name at least one method.
    func worldBenchmarkParams() -> [String: JSONValue]? {
        let methods = benchWMMethods.trimmingCharacters(in: .whitespaces)
        guard !methods.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "methods": .string(methods),
            "n_days": .int(benchWMDays),
            "n_samples": .int(benchWMSamples),
            "noise_sd": .double(benchWMNoise),
        ]
        if benchWMKind == "sweep" {
            params["sweep"] = .bool(true)
            let lambdas = benchWMLambdas.trimmingCharacters(in: .whitespaces)
            if !lambdas.isEmpty { params["lambdas"] = .string(lambdas) }
        } else {
            let families = benchWMFamilies.trimmingCharacters(in: .whitespaces)
            if !families.isEmpty { params["families"] = .string(families) }
        }
        if benchWMSeed > 0 { params["seed"] = .int(benchWMSeed) }
        return params
    }

    func runWorldBenchmark() async {
        guard let params = worldBenchmarkParams() else { return }
        await perform {
            let raw = try await self.call("world_benchmark", params)
            self.benchWMPath = raw["path"]?.stringValue
            self.benchWMSummaryPath = raw["summary_path"]?.stringValue
            self.benchWMTable = TableSummary(raw["table"] ?? .null)
            self.benchWMRows = raw["rows"]?.intValue ?? 0
            self.benchWMFamiliesDone =
                raw["families"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.benchWMMethodsDone =
                raw["methods"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.benchWMSweep = raw["sweep"]?.boolValue ?? false
            self.benchWMBest =
                raw["best"]?.arrayValue?.compactMap(WorldBenchBest.init) ?? []
        }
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

    func scmRequest() -> [String]? {
        guard let panel = panelPath, !treatedUnit.isEmpty, !cutoff.isEmpty else { return nil }
        var command = [
            "scm", panel, "--treated", treatedUnit, "--cutoff", cutoff,
            "--backend", scmBackend,
        ]
        let donors = scmDonors.trimmingCharacters(in: .whitespaces)
        if !donors.isEmpty { command += ["--donors", donors] }
        if !scmDateCol.isEmpty { command += ["--date-col", scmDateCol] }
        if !scmUnitCol.isEmpty { command += ["--unit-col", scmUnitCol] }
        if !scmOutcomeCol.isEmpty { command += ["--outcome-col", scmOutcomeCol] }
        if ["deweathered", "transport", "jepa"].contains(scmBackend) {
            if !scmCovariates.isEmpty { command += ["--covariates", scmCovariates] }
        }
        if scmBackend == "deweathered" {
            if !scmResampleVars.isEmpty {
                command += ["--resample-vars", scmResampleVars]
            }
            if scmDeweatherMethod != "dml" {
                command += ["--deweather-method", scmDeweatherMethod]
            }
        }
        if scmBackend == "transport", !scmSpilloverColumn.isEmpty {
            command += ["--spillover-exposure", scmSpilloverColumn]
        }
        if scmBackend == "bayes", scmBayesDraws != 1000 {
            command += ["--draws", String(scmBayesDraws)]
        }
        if scmBackend == "chronos", let model = chronosModelPath, !model.isEmpty {
            command += ["--model-path", model]
        }
        if scmBackend == "mlscm" {
            if scmMLBackend != "flaml" { command += ["--ml-backend", scmMLBackend] }
            if scmMLBudget > 0, scmMLBackend == "flaml" {
                // Qt's budget row: FLAML's iteration cap with the estimator
                // and task it pairs with. Below one the engine's default stays.
                command += [
                    "--model-config",
                    "{\"max_iter\": \(scmMLBudget), \"metric\": \"r2\", "
                        + "\"estimator_list\": [\"lgbm\"], \"task\": \"regression\"}",
                ]
            }
        }
        command += ["--out", "scm.csv"]
        return command
    }

    func runSCM() async {
        guard let command = scmRequest() else { return }
        await start(command, label: "scm")
    }

    // MARK: - Run-archive steps

    func chooseRun(_ path: String) {
        runArchive = path
        rollingSeries = nil
        pdpCurves = []
        pdpPath = nil
        chronosPDPPath = nil
        chronosPDPTable = nil
        chronosPDPCurves = []
        chronosPDPVariablesDone = []
        chronosPDPRows = 0
        chronosPDPAnchorsUsed = 0
        attentionPath = nil
        attentionTimePath = nil
        attentionSummaryPath = nil
        attentionGroupTable = nil
        attentionGroups = []
        attentionTimeSeries = nil
        attentionTargetShare = nil
        attentionCovariateShare = nil
        attentionNLayers = 0
        attentionContextPatches = 0
        attentionOutputPatches = 0
        attentionAnchorUsed = ""
        embedVectorsPath = nil
        embedSilhouettePath = nil
        embedProjectionPath = nil
        embedSummaryPath = nil
        embedSites = 0
        embedDims = 0
        embedKScores = 0
        embedContextUsed = 0
        embedPoints = []
        embedGroups = []
        embedSilhouette = nil
        uncertaintyText = ""
        multiscaleSeries = nil
        multiscaleBands = []
        multiscaleNotes = []
        multiscaleDominant = nil
        status = path
    }

    /// The rolling call's parameters; nil until a run archive is chosen. The
    /// core count is sent only when the page asks for one.
    func rollingParams() -> [String: JSONValue]? {
        guard let run = runArchive else { return nil }
        var params: [String: JSONValue] = [
            "run": .string(run), "window_days": .int(rollingWindowDays),
            "step_days": .int(rollingStepDays),
            "n_samples": .int(rollingSamples),
        ]
        if rollingCores > 0 { params["n_cores"] = .int(rollingCores) }
        return params
    }

    func runRolling() async {
        guard let params = rollingParams() else { return }
        await perform {
            let raw = try await self.call("rolling", params)
            self.rollingSeries = SeriesPayload(raw["series"] ?? .null)
        }
    }

    /// The panel, schema, treated unit and cutoff every SCM check shares;
    /// nil until all are named. An empty donor pool lets the engine take
    /// every non-treated unit, as the page promises.
    private func scmCheckParams() -> [String: JSONValue]? {
        guard let panel = panelPath, !treatedUnit.isEmpty, !cutoff.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(panel),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "unit_col": .string(scmUnitCol.isEmpty ? "ID" : scmUnitCol),
            "outcome_col": .string(scmOutcomeCol.isEmpty ? "value" : scmOutcomeCol),
            "treated": .string(treatedUnit),
            "cutoff": .string(cutoff),
            "backend": .string(scmBackend),
        ]
        let donors = scmDonors
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if !donors.isEmpty {
            params["donors"] = .array(donors.map { .string($0) })
        }
        if scmBackend == "jepa" {
            // The JEPA fit has no default covariates: its donor ranking and
            // deweathering both read these columns, so the checks stay off
            // until the field names at least one.
            let metCols = scmCovariates
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            if metCols.isEmpty { return nil }
            params["met_cols"] = .array(metCols.map { .string($0) })
        }
        if scmBackend == "mlscm" {
            // The refits behind placebo, All Units and uncertainty go through
            // run_scm, so they need the same AutoML settings as the fit.
            params["ml_backend"] = .string(scmMLBackend)
            if scmMLBudget > 0, scmMLBackend == "flaml" {
                params["ml_budget"] = .int(scmMLBudget)
            }
        }
        return params
    }

    /// The placebo card's parameters. Every donor is refitted once, so the
    /// bridge runs it off the protocol thread. Under the Bayesian engine each
    /// refit is an MCMC fit, so the refit checks stay off: the fit carries
    /// its own posterior credible bands instead.
    func scmPlaceboParams() -> [String: JSONValue]? {
        guard scmBackend != "bayes", var params = scmCheckParams() else { return nil }
        params["post_agg"] = .string("mean")
        params["place"] = .string(scmPlaceboPlace)
        params["placebo_every"] = .int(scmPlaceboEvery)
        params["min_pre_period"] = .int(max(scmPlaceboMinPre, 1))
        return params
    }

    func runSCMPlacebo() async {
        guard let params = scmPlaceboParams() else { return }
        await perform {
            let raw = try await self.call("scm_placebo", params)
            self.scmPlaceboSeries = SeriesPayload(raw["series"] ?? .null)
            self.scmPlaceboPath = raw["path"]?.stringValue
            self.scmPlaceboP = raw["p_value"]?.doubleValue
            self.scmPlaceboCount = raw["n_placebos"]?.intValue ?? 0
            let rmspe = raw["rmspe"]
            self.scmRmspeRatio = rmspe?["treated_ratio"]?.doubleValue
            self.scmRmspeP = rmspe?["p_value"]?.doubleValue
            self.scmRmspeRank = rmspe?["rank"]?.intValue
            self.scmRmspeN = rmspe?["n_placebos"]?.intValue ?? 0
        }
    }

    /// The All-Units batch's parameters: every unit is fitted in turn, so it
    /// takes the same panel, treated unit and cutoff the placebo does.
    func scmAllParams() -> [String: JSONValue]? {
        guard scmBackend != "bayes" else { return nil }
        return scmCheckParams()
    }

    func runSCMAll() async {
        guard let params = scmAllParams() else { return }
        await perform {
            let raw = try await self.call("scm_all", params)
            self.scmAllTable = TableSummary(raw["table"] ?? .null)
            self.scmAllPath = raw["path"]?.stringValue
            self.scmAllSummaryPath = raw["summary_path"]?.stringValue
            self.scmAllPseudoP = raw["pseudo_p"]?.doubleValue
            self.scmAllRank = raw["rank"]?.intValue
            self.scmAllUnits = raw["n_units"]?.intValue ?? 0
        }
    }

    /// The fit's CSV is enough for the HAC interval; the refitting variant
    /// reads the panel and the same schema and donors the other checks use.
    func scmConformalParams() -> [String: JSONValue]? {
        guard let fit = scmPath, !cutoff.isEmpty else { return nil }
        if scmConformalRefit {
            // The Bayesian engine refits by MCMC, so the refit-each-null mode
            // stays off; the fitted-weight interval still reads its CSV.
            guard scmBackend != "bayes", var params = scmCheckParams(), let panel = panelPath
            else { return nil }
            params["panel"] = .string(panel)
            params["refit"] = .bool(true)
            params["n_perm"] = .int(scmConformalPerm)
            return params
        }
        return [
            "path": .string(fit),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "cutoff": .string(cutoff),
            "n_perm": .int(scmConformalPerm),
        ]
    }

    /// The event study reads the same fitted path the HAC interval does.
    func scmEventStudyParams() -> [String: JSONValue]? {
        guard let fit = scmPath, !cutoff.isEmpty else { return nil }
        return [
            "path": .string(fit),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "cutoff": .string(cutoff),
        ]
    }

    /// The same fitted path as the event study; only the level is the
    /// analyst's own, as Qt's checks let it be.
    func scmPretrendParams() -> [String: JSONValue]? {
        guard let fit = scmPath, !cutoff.isEmpty else { return nil }
        return [
            "path": .string(fit),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "cutoff": .string(cutoff),
            "alpha": .double(min(max(scmPretrendAlpha, 0.001), 0.5)),
        ]
    }

    /// The HonestDiD bounds run on the fitted effect path and the cutoff; an
    /// empty M grid lets the restriction class pick its own scale, and a zero
    /// horizon keeps every post-cutoff point.
    func scmHonestParams() -> [String: JSONValue]? {
        guard let fit = scmPath, !cutoff.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(fit),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "cutoff": .string(cutoff),
            "method": .string(scmHonestMethod),
            "ci_level": .double(min(max(scmHonestCI, 0.5), 0.999)),
        ]
        if scmHonestHorizon > 0 { params["horizon"] = .int(scmHonestHorizon) }
        let grid = scmHonestGrid.split(separator: ",").compactMap {
            Double($0.trimmingCharacters(in: .whitespaces))
        }
        if !grid.isEmpty { params["m_grid"] = .array(grid.map { .double($0) }) }
        return params
    }

    /// The engines the staggered card offers: the classic family, because
    /// the design refits every treated unit and every placebo separately.
    static let scmStaggeredBackends: [String] = [
        "scm", "ascm", "sdid", "mlscm", "abadie", "did", "mcnnm", "robust",
    ]

    /// The staggered design's parameters; nil until the panel, the treated
    /// units and their cutoffs are named. A cutoff list without "=" runs
    /// positionally alongside the treated units, and the donor pool is every
    /// non-treated unit (the design owns the pool, so the single fit's donor
    /// field is not reused here).
    func scmStaggeredParams() -> [String: JSONValue]? {
        guard let panel = panelPath else { return nil }
        let treated = scmStaggeredTreated
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        let cutoffs = scmStaggeredCutoffs
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard !treated.isEmpty, !cutoffs.isEmpty else { return nil }
        let named = cutoffs.contains { $0.contains("=") }
        if !named && cutoffs.count != treated.count { return nil }
        var params: [String: JSONValue] = [
            "path": .string(panel),
            "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
            "unit_col": .string(scmUnitCol.isEmpty ? "ID" : scmUnitCol),
            "outcome_col": .string(scmOutcomeCol.isEmpty ? "value" : scmOutcomeCol),
            "treated": .array(treated.map { .string($0) }),
            "backend": .string(scmStaggeredBackend),
            "include_not_yet_treated": .bool(scmStaggeredIncludeNYT),
        ]
        if named {
            var pairs: [String: JSONValue] = [:]
            for entry in cutoffs {
                let parts = entry.split(separator: "=", maxSplits: 1).map {
                    $0.trimmingCharacters(in: .whitespaces)
                }
                if parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty {
                    pairs[parts[0]] = .string(parts[1])
                }
            }
            params["cutoffs"] = .object(pairs)
        } else {
            params["cutoffs"] = .array(cutoffs.map { .string($0) })
        }
        if scmStaggeredHorizon > 0 { params["horizon"] = .int(scmStaggeredHorizon) }
        return params
    }

    func scmLooParams() -> [String: JSONValue]? {
        // `loo_weight_stability` refits the classic SCM per donor; the
        // Bayesian engine's MCMC refits are too slow and it bands itself.
        guard scmBackend != "bayes" else { return nil }
        return scmCheckParams()
    }

    func scmUncertaintyParams() -> [String: JSONValue]? {
        guard scmBackend != "bayes", var params = scmCheckParams() else { return nil }
        params["method"] = .string(scmUncertaintyMethod)
        params["B"] = .int(scmUncertaintyB)
        return params
    }

    func scmSimilarityParams() -> [String: JSONValue]? {
        // The embedding ranking reads the panel's pre-period alone. The JEPA
        // ranking fits its latent dynamics (and deweathers the target) on the
        // meteorological columns, so the field must name them first.
        guard var params = scmCheckParams() else { return nil }
        params["method"] = .string(scmSimilarityMethod)
        if scmSimilarityMethod == "jepa" {
            let metCols = scmCovariates
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            if metCols.isEmpty { return nil }
            params["met_cols"] = .array(metCols.map { .string($0) })
        }
        return params
    }

    /// The engines the donut refits accept: each radius fits a new donor
    /// pool, which the Bayesian MCMC cannot repeat cheaply and the fitted
    /// Chronos forecaster does not expose. Shared with the page's hint.
    static let scmDonutBackends: Set<String> = [
        "scm", "ascm", "sdid", "mlscm", "abadie", "did", "mcnnm", "robust",
    ]

    /// The donut-hole refits need the coordinates (the hole is geometric)
    /// and a classic refit engine. The radii line follows the CLI's
    /// `--radii`: comma-separated km, an empty line takes the engine's
    /// default (0, 25, 50, 100).
    func scmDonutParams() -> [String: JSONValue]? {
        guard Self.scmDonutBackends.contains(scmBackend), !scmLatCol.isEmpty,
            !scmLonCol.isEmpty, var params = scmCheckParams()
        else { return nil }
        let radii = scmDonutRadii
            .split(separator: ",")
            .compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        params["radii_km"] = .array((radii.isEmpty ? [0, 25, 50, 100] : radii).map { .double($0) })
        params["lat_col"] = .string(scmLatCol)
        params["lon_col"] = .string(scmLonCol)
        params["min_donors"] = .int(scmDonutMinDonors)
        return params
    }

    /// The donor screen's cuts are all optional; the screen still lists each
    /// donor's distance and sector. The coordinates, however, are the
    /// screen's whole geometry, so an empty field keeps it off.
    func scmScreenParams() -> [String: JSONValue]? {
        guard var params = scmCheckParams(), !scmLatCol.isEmpty, !scmLonCol.isEmpty else {
            return nil
        }
        if let minKm = Double(scmScreenMinKm.trimmingCharacters(in: .whitespaces)) {
            params["min_distance_km"] = .double(minKm)
        }
        if let maxKm = Double(scmScreenMaxKm.trimmingCharacters(in: .whitespaces)) {
            params["max_distance_km"] = .double(maxKm)
        }
        let sectors = scmScreenSectors
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if !sectors.isEmpty {
            params["exclude_sectors"] = .array(sectors.map { .string($0) })
        }
        params["n_sectors"] = .int(scmScreenNSectors)
        return params
    }

    /// The panel preparation reads the same schema and cutoff as the fit;
    /// the coverage floor and grid frequency are the two dials it adds.
    func scmPrepareParams() -> [String: JSONValue]? {
        guard var params = scmCheckParams() else { return nil }
        params["min_coverage"] = .double(scmPrepareMinCoverage)
        params["freq"] = .string(scmPrepareFreq.isEmpty ? "D" : scmPrepareFreq)
        return params
    }

    /// The donor layout needs the panel's coordinates; without them there is
    /// no reading to draw.
    func scmSpatialParams() -> [String: JSONValue]? {
        guard var params = scmCheckParams(), !scmLatCol.isEmpty, !scmLonCol.isEmpty else {
            return nil
        }
        params["lat_col"] = .string(scmLatCol)
        params["lon_col"] = .string(scmLonCol)
        return params
    }

    func runSCMConformal() async {
        guard let params = scmConformalParams() else { return }
        await perform {
            let raw = try await self.call("scm_conformal", params)
            self.scmConformalATT = raw["att"]?.doubleValue
            self.scmConformalLow = raw["low"]?.doubleValue
            self.scmConformalHigh = raw["high"]?.doubleValue
            self.scmConformalP = raw["p_value"]?.doubleValue
            self.scmConformalPost = raw["n_post"]?.intValue ?? 0
        }
    }

    func runSCMEventStudy() async {
        guard let params = scmEventStudyParams() else { return }
        await perform {
            let raw = try await self.call("scm_event_study", params)
            self.scmEventStudySeries = SeriesPayload(raw)
            self.scmEventStudyPath = raw["path"]?.stringValue
            self.scmEventStudyPre = raw["n_pre"]?.intValue ?? 0
            self.scmEventStudyPost = raw["n_post"]?.intValue ?? 0
        }
    }

    func runSCMPretrend() async {
        guard let params = scmPretrendParams() else { return }
        await perform {
            let raw = try await self.call("scm_pre_trend", params)
            self.scmPretrendVerdict = raw["verdict"]?.stringValue ?? ""
            self.scmPretrendP = raw["p_value"]?.doubleValue
            self.scmPretrendDrift = raw["drift"]?.doubleValue
            self.scmPretrendN = raw["n_pre"]?.intValue ?? 0
        }
    }

    func runSCMHonestDiD() async {
        guard let params = scmHonestParams() else { return }
        await perform {
            let raw = try await self.call("scm_honest_did", params)
            self.scmHonestTable = TableSummary(raw["table"] ?? .null)
            self.scmHonestPath = raw["path"]?.stringValue
            self.scmHonestPoints =
                raw["points"]?.arrayValue?.compactMap { SCMHonestPoint($0) } ?? []
            self.scmHonestATT = raw["att"]?.doubleValue
            self.scmHonestSE = raw["se"]?.doubleValue
            self.scmHonestBreakdownM = raw["breakdown_m"]?.doubleValue
            self.scmHonestBreakdownMID = raw["breakdown_m_id"]?.doubleValue
            self.scmHonestReference = raw["reference_scale"]?.doubleValue
            self.scmHonestPre = raw["n_pre"]?.intValue ?? 0
            self.scmHonestPost = raw["n_post"]?.intValue ?? 0
            self.scmHonestMethodDone = raw["method"]?.stringValue ?? ""
            self.scmHonestCIDone = raw["ci_level"]?.doubleValue
        }
    }

    func runSCMStaggered() async {
        guard let params = scmStaggeredParams() else { return }
        await perform {
            let raw = try await self.call("scm_staggered", params)
            self.scmStaggeredTable = TableSummary(raw["table"] ?? .null)
            self.scmStaggeredPath = raw["path"]?.stringValue
            self.scmStaggeredUnits = raw["n_units"]?.intValue ?? 0
            self.scmStaggeredEffect = raw["effect"]?.doubleValue
            self.scmStaggeredP = raw["p_value"]?.doubleValue
            self.scmStaggeredMedian = raw["median_effect"]?.doubleValue
            self.scmStaggeredEventsPath = raw["events_path"]?.stringValue
            self.scmStaggeredPoints =
                raw["events"]?.arrayValue?.compactMap { StaggeredEventPoint($0) } ?? []
        }
    }

    func runSCMLoo() async {
        guard let params = scmLooParams() else { return }
        await perform {
            let raw = try await self.call("scm_loo", params)
            self.scmLooTable = TableSummary(raw["table"] ?? .null)
            self.scmLooPath = raw["path"]?.stringValue
        }
    }

    func runSCMUncertainty() async {
        guard let params = scmUncertaintyParams() else { return }
        await perform {
            let raw = try await self.call("scm_uncertainty", params)
            self.scmUncertaintySeries = SeriesPayload(raw["series"] ?? .null)
            self.scmUncertaintyPath = raw["path"]?.stringValue
            self.scmUncertaintyMethodDone = raw["method"]?.stringValue ?? ""
            self.scmUncertaintyPct = raw["pct_excluded"]?.doubleValue
            self.scmUncertaintyATT = raw["att"]?.doubleValue
            self.scmUncertaintyPost = raw["n_post"]?.intValue ?? 0
        }
    }

    func runSCMSimilarity() async {
        guard let params = scmSimilarityParams() else { return }
        await perform {
            let raw = try await self.call("scm_similarity", params)
            self.scmSimilarityTable = TableSummary(raw["table"] ?? .null)
            self.scmSimilarityPath = raw["path"]?.stringValue
            self.scmSimilarityUnits = raw["units"]?.arrayValue?.compactMap(\.stringValue) ?? []
        }
    }

    func runSCMDONUT() async {
        guard let params = scmDonutParams() else { return }
        await perform {
            let raw = try await self.call("scm_donut", params)
            self.scmDonutTable = TableSummary(raw["table"] ?? .null)
            self.scmDonutPath = raw["path"]?.stringValue
            self.scmDonutPoints = raw["points"]?.arrayValue?.compactMap(SCMDonutPoint.init) ?? []
        }
    }

    func runSCMSCREEN() async {
        guard let params = scmScreenParams() else { return }
        await perform {
            let raw = try await self.call("scm_screen", params)
            self.scmScreenTable = TableSummary(raw["table"] ?? .null)
            self.scmScreenPath = raw["path"]?.stringValue
            self.scmScreenKept = raw["kept"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.scmScreenDropped = raw["dropped"]?.arrayValue?.compactMap(\.stringValue) ?? []
        }
    }

    /// Adopt the screen's surviving units as the donor pool: as with the
    /// ranking, the table only advises until the pool names them.
    func useScreenedDonors() {
        guard !scmScreenKept.isEmpty else { return }
        scmDonors = scmScreenKept.joined(separator: ", ")
    }

    func runSCMPREPARE() async {
        guard let params = scmPrepareParams() else { return }
        await perform {
            let raw = try await self.call("scm_prepare", params)
            self.scmPreparedTable = TableSummary(raw["table"] ?? .null)
            self.scmPreparedPath = raw["path"]?.stringValue
            self.scmPreparedUnits = raw["units"]?.intValue ?? 0
            self.scmPreparedRowsPerUnit = raw["rows_per_unit"]?.intValue ?? 0
            self.scmPreparedDonorRatio = raw["donor_ratio"]?.doubleValue
        }
    }

    /// Adopt the prepared panel as the fit's panel table. Densification
    /// keeps the schema and the treated unit, so neither is cleared.
    func usePreparedPanel() {
        guard let path = scmPreparedPath else { return }
        panelPath = path
        scmSeries = nil
    }

    /// Adopt the ranking's first units as the donor pool: the similarity
    /// table is only a suggestion until it is in the fit's own donor list.
    func useSimilarDonors() {
        let keep = scmSimilarityUnits.prefix(max(1, scmSimilarityKeep))
        guard !keep.isEmpty else { return }
        scmDonors = keep.joined(separator: ", ")
    }

    /// The shared HYSPLIT physics block (the Qt window's one physics
    /// form): BLH coupling, its factor and floor, the fallback height
    /// (switched off it is sent as null — the engine distinguishes that
    /// from an omission) and optional decay/scavenging. Empty strings
    /// keep the engine's defaults.
    private func physicsParams() -> [String: JSONValue] {
        var params: [String: JSONValue] = [
            "blh_coupled": .bool(footprintBLHCoupled),
            "fallback_height_m": physicsFallbackOn ? .double(physicsFallbackHeight) : .null,
        ]
        let factor = physicsBLHFactor.trimmingCharacters(in: .whitespaces)
        if let value = Double(factor), value > 0 { params["blh_factor"] = .double(value) }
        let minBLH = physicsMinBLH.trimmingCharacters(in: .whitespaces)
        if let value = Double(minBLH), value > 0 { params["min_blh_m"] = .double(value) }
        if let decay = Double(footprintDecayHours.trimmingCharacters(in: .whitespaces)) {
            params["decay_hours"] = .double(decay)
        }
        if let scavenging = Double(footprintScavenging.trimmingCharacters(in: .whitespaces)) {
            params["scavenging_coeff"] = .double(scavenging)
        }
        return params
    }

    /// The fixed multi-scale horizon bins, only when the card asks for
    /// them. The footprint matrix and the receptor grid take no horizon
    /// argument, so they merge only ``physicsParams``.
    private func horizonParams() -> [String: JSONValue] {
        guard physicsHorizons else { return [:] }
        return [
            "horizons_h": .array([
                .array([.double(0), .double(12)]),
                .array([.double(12), .double(36)]),
                .array([.double(36), .double(72)]),
            ])
        ]
    }

    /// Source-region files. With no extras the single picker keeps the
    /// legacy ``region_file`` key, so a session without extras rebuilds
    /// its old tables bit-identically; with extras every file becomes a
    /// named row, as the Qt window's region-file table entries are.
    private func regionFileParams() -> [String: JSONValue]? {
        var entries: [JSONValue] = []
        var sawExtras = false
        for line in trajRegionFiles.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            sawExtras = true
            let parts = trimmed.split(
                separator: "=", maxSplits: 1, omittingEmptySubsequences: false
            ).map { $0.trimmingCharacters(in: .whitespaces) }
            if parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty {
                entries.append(.object(["name": .string(parts[0]), "path": .string(parts[1])]))
            } else if parts.count == 1, !parts[0].isEmpty {
                entries.append(
                    .object([
                        "name": .string(Self.fileStem(parts[0])), "path": .string(parts[0]),
                    ]))
            } else {
                return nil
            }
        }
        if !sawExtras {
            if let region = trajRegionFile, !region.isEmpty {
                return ["region_file": .string(region)]
            }
            return [:]
        }
        if let region = trajRegionFile, !region.isEmpty {
            entries.insert(
                .object(["name": .string(Self.fileStem(region)), "path": .string(region)]),
                at: 0)
        }
        return entries.isEmpty ? [:] : ["region_files": .array(entries)]
    }

    private static func fileStem(_ path: String) -> String {
        URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    }

    /// The region outlines the transport cards name, as plain paths: the
    /// single picker first, then each extra row (``name=path`` or a bare
    /// path). The receptor-grid figure draws them exactly as the Qt window
    /// does, and only files still on disk are passed — the CLI validates
    /// every ``--region-file`` it is given.
    private var regionFilePaths: [String] {
        var paths: [String] = []
        if let region = trajRegionFile, !region.isEmpty,
            FileManager.default.fileExists(atPath: region)
        {
            paths.append(region)
        }
        for line in trajRegionFiles.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty else { continue }
            let parts = trimmed.split(
                separator: "=", maxSplits: 1, omittingEmptySubsequences: false
            ).map { $0.trimmingCharacters(in: .whitespaces) }
            let path =
                parts.count == 2 && !parts[1].isEmpty
                ? parts[1] : (parts.count == 1 ? parts[0] : "")
            if !path.isEmpty, FileManager.default.fileExists(atPath: path) {
                paths.append(path)
            }
        }
        return paths
    }

    /// The trajectory feature build's parameters; nil until the cluster
    /// card names the tdump files (or their glob).
    func trajectoryFeaturesParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmingCharacters(in: .whitespaces)
        guard !tdumps.isEmpty, let regions = regionFileParams() else { return nil }
        var params: [String: JSONValue] = [
            "tdumps": .string(tdumps),
            "prefix": .string(trajPrefix.isEmpty ? "traj_" : trajPrefix),
            "physics": .bool(trajPhysics),
        ]
        if trajMinHours > 0 { params["min_hours"] = .double(Double(trajMinHours)) }
        params.merge(regions) { _, new in new }
        params.merge(physicsParams()) { _, new in new }
        params.merge(horizonParams()) { _, new in new }
        return params
    }

    /// The footprint matrix reads the trajectories and every region file
    /// the Build card names; the shared physics dials ride along.
    func footprintMatrixParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmingCharacters(in: .whitespaces)
        guard !tdumps.isEmpty, let regions = regionFileParams(), !regions.isEmpty else {
            return nil
        }
        var params: [String: JSONValue] = ["tdumps": .string(tdumps)]
        if trajMinHours > 0 { params["min_hours"] = .double(Double(trajMinHours)) }
        params.merge(regions) { _, new in new }
        params.merge(physicsParams()) { _, new in new }
        return params
    }

    /// The source inversion reads a footprint matrix and an observed series;
    /// nil until both are named. The alpha box is the engine's three
    /// spellings -- 'auto' when empty, one value, or a candidate grid --
    /// and the window adds the sliding intensities.
    func sourceInversionParams() -> [String: JSONValue]? {
        guard let matrix = inversionMatrix, !matrix.isEmpty,
            let series = inversionSeries, !series.isEmpty
        else { return nil }
        var params: [String: JSONValue] = [
            "footprints": .string(matrix),
            "series": .string(series),
            "date_col": .string(invertDateCol.isEmpty ? "date" : invertDateCol),
            "non_negative": .bool(inversionNonNegative),
        ]
        let value = inversionValueCol.trimmingCharacters(in: .whitespaces)
        if !value.isEmpty { params["value_col"] = .string(value) }
        let alpha = inversionAlpha.trimmingCharacters(in: .whitespaces)
        if !alpha.isEmpty { params["alpha"] = .string(alpha) }
        if inversionBootstraps > 0 { params["n_bootstrap"] = .int(inversionBootstraps) }
        if inversionSeed > 0 { params["seed"] = .int(inversionSeed) }
        if let window = Double(inversionWindowDays.trimmingCharacters(in: .whitespaces)) {
            params["window_days"] = .double(window)
            if let step = Double(inversionStepDays.trimmingCharacters(in: .whitespaces)) {
                params["step_days"] = .double(step)
            }
        }
        return params
    }

    func runSourceInversion() async {
        guard let params = sourceInversionParams() else { return }
        await perform {
            let raw = try await self.call("source_inversion", params)
            self.sourceInversionPath = raw["path"]?.stringValue
            self.sourceInversionContributionsPath = raw["contributions_path"]?.stringValue
            self.sourceInversionRollingPath = raw["rolling_path"]?.stringValue
            self.sourceInversionTable = TableSummary(raw["table"] ?? .null)
            if let rolling = raw["rolling_table"], rolling != .null {
                self.sourceInversionRollingTable = TableSummary(rolling)
            } else {
                self.sourceInversionRollingTable = nil
            }
            self.sourceInversionSeries = SeriesPayload(raw["series"] ?? .null)
            self.sourceInversionIntercept = raw["intercept"]?.doubleValue
            self.sourceInversionAlpha = raw["alpha"]?.doubleValue
            self.sourceInversionR2 = raw["r2"]?.doubleValue
            self.sourceInversionRMSE = raw["rmse"]?.doubleValue
            self.sourceInversionNObs = raw["n_obs"]?.intValue ?? 0
            self.sourceInversionRegionsCount = raw["n_regions"]?.intValue ?? 0
            self.sourceInversionTop = raw["top_region"]?.stringValue ?? ""
            self.sourceInversionTopShare = raw["top_share"]?.doubleValue
        }
    }

    /// The receptor grid needs both the trajectories and a target series to
    /// weight them by; a wide series table keeps only the named value column.
    func receptorGridParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmingCharacters(in: .whitespaces)
        guard !tdumps.isEmpty, let series = receptorSeries, !series.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "tdumps": .string(tdumps),
            "series": .string(series),
            "value_col": .string(receptorValueCol.isEmpty ? "value" : receptorValueCol),
            "date_col": .string(invertDateCol.isEmpty ? "date" : invertDateCol),
            "method": .string(receptorMethod),
            "grid_res": .double(receptorGridRes),
            "min_count": .int(receptorMinCount),
        ]
        if trajMinHours > 0 { params["min_hours"] = .double(Double(trajMinHours)) }
        params.merge(physicsParams()) { _, new in new }
        return params
    }

    func runTrajectoryFeatures() async {
        guard let params = trajectoryFeaturesParams() else { return }
        await perform {
            let raw = try await self.call("trajectory_features", params)
            self.trajectoryFeaturesTable = TableSummary(raw["table"] ?? .null)
            self.trajectoryFeaturesPath = raw["path"]?.stringValue
            self.trajectoryFeaturesRows = raw["rows"]?.intValue ?? 0
            self.trajectoryFeaturesCount = raw["features"]?.intValue ?? 0
        }
    }

    func runReceptorGrid() async {
        guard let params = receptorGridParams() else { return }
        await perform {
            let raw = try await self.call("receptor_grid", params)
            self.receptorGridTable = TableSummary(raw["table"] ?? .null)
            self.receptorGridPath = raw["path"]?.stringValue
            self.receptorGridMethodDone = raw["method"]?.stringValue ?? ""
            self.receptorGridMatched = raw["n_matched"]?.intValue ?? 0
            self.receptorGridCells = raw["n_cells"]?.intValue ?? 0
        }
    }

    func runFootprintMatrix() async {
        guard let params = footprintMatrixParams() else { return }
        await perform {
            let raw = try await self.call("footprint_matrix", params)
            self.footprintTable = TableSummary(raw["table"] ?? .null)
            self.footprintPath = raw["path"]?.stringValue
            self.footprintTimes = raw["times"]?.intValue ?? 0
            self.footprintRegions = raw["regions"]?.arrayValue?.compactMap(\.stringValue) ?? []
            // The matrix is the inversion's regressor; adopt it directly.
            if let path = self.footprintPath { self.inversionMatrix = path }
        }
    }

    /// The GDAS coverage check: what the receptor window needs that the
    /// meteorology folder lacks. Cheap enough to answer while typing.
    func hysplitMissingParams() -> [String: JSONValue]? {
        guard let metDir = hysplitMetDir, !metDir.isEmpty,
            !hysplitFrom.isEmpty, !hysplitTo.isEmpty
        else { return nil }
        return [
            "met_dir": .string(metDir),
            "date_from": .string(hysplitFrom),
            "date_to": .string(hysplitTo),
            "hours_back": .int(hysplitHoursBack),
        ]
    }

    func gdasFetchParams() -> [String: JSONValue]? {
        guard let metDir = hysplitMetDir, !metDir.isEmpty,
            !hysplitFrom.isEmpty, !hysplitTo.isEmpty
        else { return nil }
        return [
            "cache_dir": .string(metDir),
            "date_from": .string(hysplitFrom),
            "date_to": .string(hysplitTo),
            "on_missing": .string(gdasOnMissing),
        ]
    }

    /// The receptors named as ``NAME, lat, lon`` lines; an empty box means
    /// the single lat/lon fields, and a malformed line makes the request
    /// nil so the card says why instead of running a half-specified site.
    private func hysplitSiteRows() -> [[String: JSONValue]]? {
        let text = hysplitSiteList.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return [] }
        var rows: [[String: JSONValue]] = []
        var names = Set<String>()
        for line in text.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let parts = trimmed.split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
            guard parts.count == 3, !parts[0].isEmpty,
                let lat = Double(parts[1]), let lon = Double(parts[2]),
                (-90.0...90.0).contains(lat), (-180.0...180.0).contains(lon),
                names.insert(parts[0]).inserted
            else { return nil }
            rows.append([
                "site": .string(parts[0]), "lat": .double(lat), "lon": .double(lon),
            ])
        }
        return rows
    }

    /// The extra start heights, comma-separated; nil when one entry is not
    /// a positive number.
    private func hysplitHeightList() -> [Double]? {
        let text = hysplitHeights.trimmingCharacters(in: .whitespaces)
        if text.isEmpty { return [] }
        var heights: [Double] = []
        for part in text.split(separator: ",") {
            guard let value = Double(part.trimmingCharacters(in: .whitespaces)), value > 0
            else { return nil }
            heights.append(value)
        }
        return heights
    }

    /// The tdump diagnostics to record, in the Qt window's order; the
    /// bridge writes SETUP.CFG from exactly this list (empty means none).
    private func hysplitDiagnostics() -> [JSONValue] {
        var picked: [JSONValue] = []
        if hysplitDiagPressure { picked.append(.string("pressure")) }
        if hysplitDiagRainfall { picked.append(.string("rainfall")) }
        if hysplitDiagBLH { picked.append(.string("blh")) }
        if hysplitDiagRH { picked.append(.string("rh")) }
        if hysplitDiagTemp { picked.append(.string("temp")) }
        return picked
    }

    /// The back-trajectory run: one or more receptors, every step-hour
    /// between the two dates. The executable and the ARL folder are the
    /// user's, so the card stays disabled until both are named.
    func backTrajectoryParams() -> [String: JSONValue]? {
        guard let exe = hysplitExec, !exe.isEmpty,
            let metDir = hysplitMetDir, !metDir.isEmpty,
            !hysplitFrom.isEmpty, !hysplitTo.isEmpty,
            let sites = hysplitSiteRows(), let heights = hysplitHeightList()
        else { return nil }
        var params: [String: JSONValue] = [
            "met_dir": .string(metDir),
            "hysplit_exec": .string(exe),
            "date_from": .string(hysplitFrom),
            "date_to": .string(hysplitTo),
            "step_h": .int(max(1, hysplitStepH)),
            "height_m": .double(hysplitHeight),
            "hours_back": .int(hysplitHoursBack),
            "prefix": .string(trajPrefix.isEmpty ? "traj_" : trajPrefix),
            "physics": .bool(trajPhysics),
            "n_workers": .int(max(1, hysplitWorkers)),
            "diagnostics": .array(hysplitDiagnostics()),
        ]
        if sites.isEmpty {
            guard let lat = Double(hysplitLat), let lon = Double(hysplitLon) else { return nil }
            params["lat"] = .double(lat)
            params["lon"] = .double(lon)
        } else {
            params["sites"] = .array(sites.map { .object($0) })
        }
        if !heights.isEmpty { params["heights_m"] = .array(heights.map { .double($0) }) }
        if let work = hysplitWorkDir, !work.isEmpty { params["work_dir"] = .string(work) }
        if hysplitMinHours > 0 { params["min_hours"] = .int(hysplitMinHours) }
        params.merge(physicsParams()) { _, new in new }
        params.merge(horizonParams()) { _, new in new }
        return params
    }

    func runHysplitMissing() async {
        guard let params = hysplitMissingParams() else { return }
        await perform {
            let raw = try await self.call("hysplit_missing", params)
            self.gdasMissing = raw["missing"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.gdasKnown = raw["known"]?.boolValue ?? true
            self.gdasHave = raw["have"]?.intValue ?? 0
        }
    }

    func runGDASDownload() async {
        guard let params = gdasFetchParams() else { return }
        await perform {
            _ = try await self.call("gdas1_fetch", params)
            // The check is what the card shows; a download invalidates it.
            await self.runHysplitMissing()
        }
    }

    func runBackTrajectories() async {
        guard let params = backTrajectoryParams() else { return }
        await perform {
            let raw = try await self.call("back_trajectories", params)
            self.hysplitFeaturesTable = TableSummary(raw["table"] ?? .null)
            self.hysplitFeaturesPath = raw["path"]?.stringValue
            self.hysplitFeaturesRows = raw["rows"]?.intValue ?? 0
            self.hysplitFeaturesCount = raw["features"]?.intValue ?? 0
            self.hysplitSites = raw["sites"]?.intValue ?? 0
            self.hysplitTdumps = raw["tdumps"]?.intValue ?? 0
        }
    }

    func runSCMSpatial() async {
        guard let params = scmSpatialParams() else { return }
        await perform {
            let raw = try await self.call("scm_spatial", params)
            self.scmSpatialTable = TableSummary(raw["table"] ?? .null)
            self.scmSpatialPath = raw["path"]?.stringValue
            let summary = raw["summary"]
            self.scmSpatialOffsetKm = summary?["centroid_offset_km"]?.doubleValue
            self.scmSpatialBearing = summary?["centroid_bearing_deg"]?.doubleValue
            self.scmSpatialFraction = summary?["sector_fraction"]?.doubleValue
            self.scmSpatialPlaced = summary?["n_donors_placed"]?.intValue ?? 0
            self.scmSpatialMissing = summary?["n_donors_missing"]?.intValue ?? 0
        }
    }

    /// The response-curve call's parameters: the archive, the variables, and
    /// the dial the chosen kind reads (grid points for PDP, quantile bins for
    /// ALE). ALE evaluates correlated covariates on-manifold instead of
    /// extrapolating; neither kind has values for the other's dial.
    func pdpParams() -> [String: JSONValue]? {
        guard let run = runArchive else { return nil }
        let chosen = pdpVariables
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        var params: [String: JSONValue] = [
            "run": .string(run),
            "vars": .array((chosen.isEmpty ? covariateList : chosen).map { .string($0) }),
            "kind": .string(pdpKind),
        ]
        if pdpKind == "ale" {
            params["bins"] = .int(pdpBins)
        } else {
            params["grid_points"] = .int(pdpGridPoints)
        }
        return params
    }

    func runPDP() async {
        guard let params = pdpParams() else { return }
        await perform {
            let raw = try await self.call("pdp", params)
            self.pdpCurves = raw["curves"]?.arrayValue?.compactMap(PDPCurve.init) ?? []
            self.pdpPath = raw["path"]?.stringValue
        }
    }

    /// The in-context dependence card: the live Chronos estimator, the
    /// working table's target and met covariates, and the dependence dials.
    /// The variables are the ticked covariates unless the analyst names
    /// others; the past-only list is a comma-separated text field because
    /// it names a minority of covariates and is usually empty.
    func chronosPDPParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty else { return nil }
        let chosen = chronosPDPVars
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        var params: [String: JSONValue] = [
            "path": .string(path),
            "target": .string(fitSettings.target),
            "date_col": .string(tableDateColumn),
            "grid_points": .int(chronosPDPGrid),
            "n_anchors": .int(chronosPDPAnchors),
        ]
        if !chosen.isEmpty {
            params["vars"] = .array(chosen.map { .string($0) })
        }
        let range = chronosPDPRange.trimmingCharacters(in: .whitespaces)
        if !range.isEmpty { params["quantile_range"] = .string(range) }
        if chronosPDPHorizon > 0 { params["horizon"] = .int(chronosPDPHorizon) }
        let past = attentionList(chronosPDPPastOnly)
        if !past.isEmpty { params["past_only"] = .array(past.map { .string($0) }) }
        if !covariateList.isEmpty {
            params["met_vars"] = .array(covariateList.map { .string($0) })
        }
        if chronosDevice != "auto" { params["device"] = .string(chronosDevice) }
        if chronosContextLength > 0 { params["context_length"] = .int(chronosContextLength) }
        if chronosPredictionLength > 0 {
            params["prediction_length"] = .int(chronosPredictionLength)
        }
        if let model = chronosModelPath, !model.isEmpty {
            params["model_path"] = .string(model)
        }
        return params
    }

    func runChronosPDP() async {
        guard let params = chronosPDPParams() else { return }
        await perform {
            let raw = try await self.call("chronos_pdp", params)
            self.chronosPDPPath = raw["path"]?.stringValue
            self.chronosPDPTable = TableSummary(raw["table"] ?? .null)
            self.chronosPDPCurves =
                raw["curves"]?.arrayValue?.compactMap(PDPCurve.init) ?? []
            self.chronosPDPVariablesDone =
                raw["variables"]?.arrayValue?.compactMap(\.stringValue) ?? []
            self.chronosPDPRows = raw["rows"]?.intValue ?? 0
            self.chronosPDPAnchorsUsed = raw["n_anchors"]?.intValue ?? 0
        }
    }

    /// The attention card's parameters. The anchor is optional: the bridge
    /// takes the last horizon rows when it is empty, so the card answers a
    /// question before the analyst names a forecast origin.
    func chronosAttentionParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty else { return nil }
        var params: [String: JSONValue] = [
            "path": .string(path),
            "target": .string(fitSettings.target),
            "date_col": .string(tableDateColumn),
        ]
        let anchor = attentionAnchor.trimmingCharacters(in: .whitespaces)
        if !anchor.isEmpty { params["anchor"] = .string(anchor) }
        if attentionHorizon > 0 { params["horizon"] = .int(attentionHorizon) }
        if !covariateList.isEmpty {
            params["met_vars"] = .array(covariateList.map { .string($0) })
        }
        let past = attentionList(attentionPastOnly)
        if !past.isEmpty { params["past_only"] = .array(past.map { .string($0) }) }
        let layers = attentionLayers.trimmingCharacters(in: .whitespaces)
        if !layers.isEmpty, layers.lowercased() != "all" {
            params["layers"] = .string(layers)
        }
        if chronosDevice != "auto" { params["device"] = .string(chronosDevice) }
        if chronosContextLength > 0 { params["context_length"] = .int(chronosContextLength) }
        if chronosPredictionLength > 0 {
            params["prediction_length"] = .int(chronosPredictionLength)
        }
        if let model = chronosModelPath, !model.isEmpty {
            params["model_path"] = .string(model)
        }
        return params
    }

    /// A comma-separated text field as a list of names.
    private func attentionList(_ text: String) -> [String] {
        text.split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    func runChronosAttention() async {
        guard let params = chronosAttentionParams() else { return }
        await perform {
            let raw = try await self.call("chronos_attention", params)
            self.attentionPath = raw["path"]?.stringValue
            self.attentionTimePath = raw["time_path"]?.stringValue
            self.attentionSummaryPath = raw["summary_path"]?.stringValue
            self.attentionGroupTable = TableSummary(raw["table"] ?? .null)
            self.attentionGroups =
                raw["groups"]?.arrayValue?.compactMap(AttentionShare.init) ?? []
            self.attentionTimeSeries = SeriesPayload(raw["time_series"] ?? .null)
            self.attentionTargetShare = raw["target_self_share"]?.doubleValue
            self.attentionCovariateShare = raw["covariate_share"]?.doubleValue
            self.attentionNLayers = raw["n_layers"]?.intValue ?? 0
            self.attentionContextPatches = raw["num_context_patches"]?.intValue ?? 0
            self.attentionOutputPatches = raw["num_output_patches"]?.intValue ?? 0
            self.attentionAnchorUsed = raw["anchor"]?.stringValue ?? ""
        }
    }

    /// Uncertainty compares tree models with one another, which a world model's
    /// archive cannot take part in.
    var uncertaintyUnavailable: Bool { runArchiveBackend == FitSettings.worldModel }

    /// The backend named in the `.meta.json` written beside a run archive.
    static func backend(ofArchive path: String) -> String? {
        let sidecar = (path as NSString).deletingPathExtension + ".meta.json"
        guard let data = FileManager.default.contents(atPath: sidecar),
            let metadata = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        return metadata["config"]?["backend"]?.stringValue
    }

    /// The uncertainty decomposition's parameters: the archive, the ensemble
    /// and the optional resample/seed/core/model-config dials.
    func uncertaintyParams() -> [String: JSONValue]? {
        guard let run = runArchive, !uncertaintyUnavailable else { return nil }
        var params: [String: JSONValue] = [
            "run": .string(run), "n_models": .int(uncertaintyModels),
            "n_samples": .int(samples),
            "backend": .string(uncertaintyBackend),
        ]
        let resample = uncertaintyResample
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if !resample.isEmpty {
            params["variables_resample"] = .array(resample.map { .string($0) })
        }
        if uncertaintySeed > 0 { params["seed"] = .int(uncertaintySeed) }
        if uncertaintyCores > 0 { params["n_cores"] = .int(uncertaintyCores) }
        // An invalid object is left out rather than sent as text: the
        // handler parses JSON and would fail the whole run on a typo.
        let config = uncertaintyModelConfig.trimmingCharacters(in: .whitespaces)
        if !config.isEmpty, let data = config.data(using: .utf8),
            let parsed = try? JSONDecoder().decode(JSONValue.self, from: data),
            parsed.objectValue != nil
        {
            params["model_config"] = parsed
        }
        return params
    }

    func runUncertainty() async {
        guard let params = uncertaintyParams() else { return }
        await perform {
            let raw = try await self.call("uncertainty", params)
            self.uncertaintyText = raw["text"]?.stringValue ?? ""
        }
    }

    // MARK: - Methods

    /// What the Methods paragraph is written from: the normalisation that made the
    /// series on screen, else the trained model and the settings ticked now.
    func methodsInfo() -> [String: JSONValue] {
        let fit = normalisation?.fit ?? trained?.settings ?? fitSettings
        let engine = normalisation?.engine ?? effectiveEngine
        let draws = normalisation?.samples ?? samples
        let pool = normalisation == nil ? chosenPool : normalisation?.pool
        var ran: [String: JSONValue] = [:]
        let chemistry = engine == "ox" || engine == "regime"
        // DML's trees never see the slow calendar, and it holds no test set out;
        // the chemistry engines take the meteorological covariates only.
        let seen =
            engine == "dml"
            ? fit.predictors.filter { !["date_unix", "day_julian"].contains($0) }
            : chemistry ? fit.covariates : fit.predictors
        if !chemistry, engine != "chronos" {
            var build: [String: JSONValue] = [
                "backend": .string(fit.backend),
                "covariates": .array(seen.map { .string($0) }),
                "split_method": .string(fit.split.method),
                "train_fraction": .double(fit.split.trainFraction),
                "seed": .int(fit.split.seed),
                "model_config": .object(fit.modelConfig),
                "args": .array([.null, .string(fit.target)]),
            ]
            if engine == "dml" || engine == "crossfit" {
                build["out_of_fold"] = .bool(true)
            }
            ran["build_model"] = .object(build)
        }
        // Only Monte Carlo draws at random; the Methods paragraph reads it from here.
        var step: [String: JSONValue] = [:]
        if engine == "mc" {
            step["method"] = .string("mc")
            step["n_samples"] = .int(draws)
        }
        if let pool {
            step["resample_rows"] = .int(pool.rows)
            if let start = pool.start { step["resample_start"] = .string(start) }
            if let end = pool.end { step["resample_end"] = .string(end) }
        }
        if chemistry {
            // Named as the Qt window's helpers are, which the paragraph knows.
            let variables = normalisation?.variables ?? resampleList
            step["covariates"] = .array(seen.map { .string($0) })
            step["variables_resample"] = .array(variables.map { .string($0) })
            step["n_samples"] = .int(draws)
            step["method"] = .string("dml")
            step["backend"] = .string(fit.backend)
            if engine == "ox" {
                let o3 = normalisation?.oxO3 ?? oxO3Column
                let no2 = normalisation?.oxNO2 ?? oxNO2Column
                let no = normalisation == nil ? oxNOColumn : (normalisation?.oxNO ?? "")
                step["args"] = .array([
                    .null, .string(o3), .string(no2), no.isEmpty ? .null : .string(no),
                ])
                ran["normalise_ox_frame"] = .object(step)
            } else {
                let precursors = normalisation?.precursors ?? orderedPrecursors
                step["args"] = .array([
                    .null, .string(fit.target),
                    .array(precursors.map { .string($0) }),
                ])
                ran["normalise_regime_frame"] = .object(step)
            }
        } else if engine == "crossfit" {
            // The blocked out-of-fold normalisation: the paragraph knows this
            // step's name and reads the folds, embargo and draws from it.
            let variables = normalisation?.variables ?? resampleList
            step["variables_resample"] = .array(variables.map { .string($0) })
            step["n_samples"] = .int(draws)
            step["n_splits"] = .int(crossfitFolds)
            step["embargo"] = .int(24)
            step["backend"] = .string(fit.backend)
            let integration: String? =
                normalisation == nil
                ? (effectiveIntegration == "auto" ? nil : effectiveIntegration)
                : normalisation?.integration
            if let integration { step["method"] = .string(integration) }
            ran["crossfit_normalise"] = .object(step)
        } else if engine == "dml" {
            ran["dml_normalise_frame"] = .object(step)
        } else if engine == "chronos" {
            // Named as the Qt window's `deweather` call is, which the paragraph
            // knows; args[2] is the met list and args[4] the draw count. The
            // zero-shot engine has its own draw count, not the tree default.
            let variables = normalisation?.variables ?? resampleList
            let method = normalisation?.chronosMethod ?? chronosMode
            let drawn = normalisation?.samples ?? chronosDraws
            step["args"] = .array([
                .null, .null, .array(variables.map { .string($0) }), .null, .int(drawn),
            ])
            step["method"] = .string(method)
            step["n_samples"] = .int(drawn)
            if let estimate = normalisation?.chronosEstimate ?? (method == "icn" ? chronosEstimate : nil)
            {
                step["estimate"] = .string(estimate)
            }
            ran["deweather"] = .object(step)
            // The paragraph's model sentence reads the zero-shot estimator, which
            // the Qt window records as its own step. Here the checkpoint is
            // loaded inside the deweather call, so it rides beside it.
            ran["load_estimator"] = .object([
                "backend": .string("chronos"),
                "args": .array([
                    .null, .string(fit.target),
                    .array(fit.covariates.map { .string($0) }),
                    .array(variables.map { .string($0) }),
                    .string(chronosDevice),
                ]),
            ])
        } else {
            let variables =
                normalisation?.variables ?? (resampleList.isEmpty ? fit.covariates : resampleList)
            step["variables_resample"] = .array(variables.map { .string($0) })
            step["args"] = .array([.null, .null])
            let integration: String? =
                normalisation == nil
                ? (effectiveIntegration == "auto" ? nil : effectiveIntegration)
                : normalisation?.integration
            if let integration { step["method"] = .string(integration) }
            let strata: Int? =
                normalisation == nil
                ? (normaliseStrata == 160 ? nil : normaliseStrata)
                : normalisation?.strata
            if let strata { step["n_strata"] = .int(strata) }
            ran["normalise"] = .object(step)
        }
        var infoObject: [String: JSONValue] = [
            "version": .string(self.info?.version ?? ""),
            // The Ox engine normalises ozone; the record's own target is not its
            // dependent variable.
            "target": .string(
                engine == "ox" ? (normalisation?.oxO3 ?? oxO3Column) : fit.target),
            "ran": .object(ran),
        ]
        // The held-out scores belong to the saved model, which DML and the
        // zero-shot engine do not use.
        if !chemistry, engine != "dml", engine != "chronos", trained?.settings == fit,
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
                      onEvent: (@Sendable (JSONValue) -> Void)? = nil) async throws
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

import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

/// What one panel of the workflow is.
enum Panel: String, CaseIterable, Identifiable, Sendable {
    case overview, data, model, normalise, decompose, trend, events, worldModel, rolling, pdp, uncertainty
    case scm, benchmark, polar, report, network, transport, dataStudio, assistant, jobs, methods, settings

    var id: Panel { self }
    private var meta: (en: String, zh: String, group: PanelGroup, symbol: String, key: Int?) {
        switch self {
        case .overview: ("Overview", "概览", .home, "rectangle.3.group", nil)
        case .data: ("Data", "数据", .workflow, "tablecells", 1)
        case .model: ("Model", "模型", .workflow, "function", 2)
        case .normalise: ("Normalise", "归一化", .workflow, "waveform.path.ecg", 3)
        case .decompose: ("Decompose", "分解", .workflow, "chart.bar.doc.horizontal", 4)
        case .trend: ("Trend", "趋势", .workflow, "chart.line.uptrend.xyaxis", 5)
        case .events: ("Events", "事件", .workflow, "bolt", 6)
        case .worldModel: ("World model", "世界模型", .workflow, "circle.hexagongrid", 7)
        case .rolling: ("Rolling", "滚动", .workflow, "calendar.badge.clock", 8)
        case .pdp: ("PDP", "部分依赖", .workflow, "chart.xyaxis.line", nil)
        case .uncertainty: ("Uncertainty", "不确定性", .workflow, "square.stack.3d.up", nil)
        case .scm: ("Synthetic control", "合成控制", .models, "point.3.connected.trianglepath.dotted", 9)
        case .benchmark: ("Benchmark", "基准", .tools, "testtube.2", nil)
        case .polar: ("Polar", "极坐标", .tools, "wind", nil)
        case .report: ("Report", "报告", .session, "doc.richtext", nil)
        case .network: ("Network", "网络", .models, "point.3.filled.connected.trianglepath.dotted", nil)
        case .transport: ("Transport", "输送", .models, "wind.circle", nil)
        case .dataStudio: ("Data Studio", "数据工作台", .tools, "antenna.radiowaves.left.and.right", nil)
        case .assistant: ("Assistant", "助手", .session, "bubble.left.and.text.bubble.right", nil)
        case .jobs: ("Jobs", "任务", .session, "list.bullet.rectangle", nil)
        case .methods: ("Methods", "方法", .session, "text.quote", nil)
        case .settings: ("Settings", "设置", .app, "gearshape", nil)
        }
    }
    func title(_ language: Language) -> String { language.text(meta.en, meta.zh) }
    var group: PanelGroup { meta.group }
    var symbol: String { meta.symbol }
    var shortcutNumber: Int? { meta.key }
}

enum PanelGroup: String, CaseIterable, Identifiable, Sendable {
    case home, workflow, models, tools, session, app
    var id: String { rawValue }
    func title(_ L: Language) -> String {
        switch self {
        case .home: L.text("Start", "开始"); case .workflow: L.text("Workflow", "工作流")
        case .models: L.text("Models", "扩展模型"); case .tools: L.text("Tools", "工具")
        case .session: L.text("Session", "会话"); case .app: L.text("App", "应用")
        }
    }
    var panels: [Panel] { Panel.allCases.filter { $0.group == self && $0 != .assistant } }
}

private extension String {
    var trimmed: String { trimmingCharacters(in: .whitespaces) }
    var trimmedLines: String { trimmingCharacters(in: .whitespacesAndNewlines) }
    var csvList: [String] { split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty } }
}

private extension Array where Element == String {
    mutating func add(_ flag: String, _ value: String) { let v = value.trimmed; if !v.isEmpty { self += [flag, v] } }
    mutating func add(_ flag: String, _ value: String, unless def: String) { if !value.isEmpty, value != def { self += [flag, value] } }
    mutating func add(_ flag: String, _ value: String?) { if let value, !value.isEmpty { self += [flag, value] } }
    mutating func add(_ flag: String, _ value: Int, above min: Int = 0) { if value > min { self += [flag, String(value)] } }
    mutating func add(_ flag: String, _ value: Double, nonZero: Bool = false) { if nonZero ? value != 0 : value > 0 { self += [flag, String(value)] } }
    mutating func flag(_ name: String, _ on: Bool) { if on { append(name) } }
}

private extension Dictionary where Key == String, Value == JSONValue {
    mutating func put(_ key: String, _ value: String) { let v = value.trimmed; if !v.isEmpty { self[key] = .string(v) } }
    mutating func put(_ key: String, _ value: String?) { if let value, !value.isEmpty { self[key] = .string(value) } }
    mutating func put(_ key: String, _ value: Int) { if value > 0 { self[key] = .int(value) } }
    mutating func put(_ key: String, _ list: [String]) { if !list.isEmpty { self[key] = .array(list.map { .string($0) }) } }
}

/// The session: engine connection, loaded table, running job, and results.
@MainActor @Observable final class AppModel {
    static let showAssistantKey = "normet.showAssistant"
    static let appearanceKey = "normet.appearance"
    static let languageChoiceKey = "normet.languageChoice"
    @ObservationIgnored private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        self.showAssistant = defaults.object(forKey: Self.showAssistantKey) as? Bool ?? true
        self.appearance = AppearanceChoice(rawValue: defaults.string(forKey: Self.appearanceKey) ?? "") ?? .system
        self.languageChoice = LanguageChoice(rawValue: defaults.string(forKey: Self.languageChoiceKey) ?? "") ?? .system
        self.language = self.languageChoice.resolve()
        Self.applyAppearance(self.appearance)
    }

    // Connection, language, appearance
    var client: BridgeClient?; var info: EngineInfo?; var status = ""; var errorText: String?
    var connecting = false; private var launched = false; var enginePath = ""; var configPath = ""
    var language: Language = .english
    var languageChoice: LanguageChoice = .system {
        didSet { guard languageChoice != oldValue else { return }; defaults.set(languageChoice.rawValue, forKey: Self.languageChoiceKey); language = languageChoice.resolve() }
    }
    var appearance: AppearanceChoice = .system {
        didSet { guard appearance != oldValue else { return }; defaults.set(appearance.rawValue, forKey: Self.appearanceKey); Self.applyAppearance(appearance) }
    }
    static func applyAppearance(_ choice: AppearanceChoice) { NSApplication.shared.appearance = choice.nsAppearance }
    func openManual() {
        let book = language == .chinese ? "normet_manual_zh.pdf" : "normet_manual.pdf"
        let local = URL(fileURLWithPath: enginePath).appendingPathComponent("docs/manual/\(book)")
        if FileManager.default.fileExists(atPath: local.path) { NSWorkspace.shared.open(local) }
        else if let url = URL(string: "https://github.com/apai-sys/normet-py/raw/main/docs/manual/\(book)") { NSWorkspace.shared.open(url) }
    }

    // Table, model, normalise, decompose, chronos, world model
    var examples: [ExampleTable] = []; var table: TableSummary?; var tablePath: String?; var dateColumn = ""; var tableReading = ""; var sourcePath: String?
    var exclusionText = ""; var exclusionSpans: [ExclusionSpan] = []; var rowsLeftOut = 0; var metAttachment: MetAttachment?; var trajectoryJoin: TrajectoryJoin?
    var stationListTable: TableSummary?; var stationListPath: String?; var stationListRows = 0; var stationDataTable: TableSummary?; var stationDataPath: String?
    var stationDataRows = 0; var stationDataStations = 0; var stationDataPollutants: [String] = []; var tableRevision = 0
    var target = ""; var covariates: Set<String> = []; var timeVariables: Set<String> = Set(AppModel.calendarVariables); var backend = "lightgbm"
    var lightgbm = LightGBMSettings(); var flaml = FlamlSettings(); var split = SplitSettings()
    var samples = 100; var normaliseEngine = "standard"; var normaliseIntegration = "auto"; var normaliseStrata = 160; var normaliseAnchors = 24; var crossfitFolds = 5
    var normaliseAuto = false; var normaliseConvergenceMetric = "series"; var normaliseTolerance = ""; var normaliseStreak = 0
    var normaliseBatchSize = 100; var normaliseMaxSamples = 5000; var normaliseControlVariates = false; var normaliseBlockMode = "independent"
    var normaliseBlockHours = 0; var normaliseDMLCutoffDays: Double = 0; var normaliseDMLHarmonics = 0
    var oxO3Column = ""; var oxNO2Column = ""; var oxNOColumn = ""; var oxUnit = "ug_m3"; var regimePrecursors: Set<String> = []; var pathThermalVars: Set<String> = []
    var pathConditionalK = 0; var pathLogTransform = true; var pathDecoupleDirectThermal = false; var pathHeatingBase = ""; var tracerColumn = ""; var tracerBgMode = "quantile"
    var simexNoisyVar = ""; var simexNoiseSD: Double = 0.35; var simexNoiseMode = "multiplicative"; var simexExtrap = "quadratic"; var simexReplicates = 8; var simexErrorAutocorr: Double = 0.0
    var chemCutoffDays: Double = 0; var chemSplits = 0; var chemMethod = "dml"; var chemLogTransform = false; var chemUnpaired = false; var chemWritePairs = false
    var resampleOverrides: [String: Bool] = [:]; var poolSource = "record"; var poolPath: String?; var poolTable: TableSummary?
    var decomposeMethod = "emission"; var decomposeAttribution = "auto"; var decomposeGroups = ""; var decomposeInteractions = false
    var decomposePermutations = 0; var decomposeEngine = "automl"; var decomposeEstimate = "level"
    var chronosMode = "deweather"; var chronosEstimate = "level"; var chronosPairing = "auto"; var chronosPointEstimate = "median"
    var chronosDebiasResidual = false; var chronosLogTransform = false; var chronosGateSurprise = false; var chronosSurpriseTau: Double = 1.0
    var chronosDraws = 8; var chronosDevice = "auto"; var chronosContextLength = 0; var chronosPredictionLength = 0; var chronosQuantiles = ""
    var chronosSaveBank = false; var chronosBankPath: String?; var chronosModelPath: String?
    var finetuneMode = "lora"; var finetuneSteps = 1000; var finetuneBatchSize = 0; var finetuneLearningRate: Double = 0; var finetuneOutput: String?
    var saveEstimatorOutput: String?; var saveEstimatorNote: String?; var metHead = "gam"; var worldTargets = ""
    var worldModelBackend = "separable"; var worldModelSamples = 0; var worldModelMethod = "auto"; var worldModelInteractions = false
    var worldModelUnpaired = false; var worldModelBackground = "none"; var worldModelSeed = 0; var worldModelPath: String?
    var worldRolloutStart = ""; var worldRolloutEnd = ""; var worldRolloutScenario = ""; var worldRolloutScale: Double = 1.0
    var worldRolloutShifts = ""; var worldRolloutSpeciesScale = ""; var worldRolloutBoots = 0; var worldRolloutBlockHours = 24
    var worldRolloutCarryover = true; var worldRolloutPath: String?; var worldRolloutSummaryPath: String?; var worldRolloutSpecies: [String] = []
    var worldRolloutSteps = 0; var worldRolloutPrimary = ""; var worldRolloutMeanDiff: Double?; var worldRolloutPct: Double?
    var worldRolloutCertRC: Double?; var worldRolloutCertRho: Double?; var worldRolloutCertReduction: Double?; var worldRolloutCertReliable = false
    var worldRolloutTable: TableSummary?; var worldRolloutSeries: SeriesPayload?
    var job: JobStatus?; var jobs: [JobStatus] = []; var series: SeriesPayload?; var seriesColumn = "normalised"; var reading = ""; var methodsText = ""
    var normalisedPath: String?; var completed: Set<String> = []; var trained: TrainedModel?; var fitStatistics: [FitStatistic] = []
    var normalisation: NormaliseRecord?; var latestRun: String?; var latestResultRun: String?; var dismissedJobID: String?
    var decompositionSeries: SeriesPayload?; var decompositionReading = ""; var decompositionComponents: ComponentPayload?
    var decompositionInteractions: TableSummary?; var decompositionInteractionsReading = ""; var decompositionInteractionsPath: String?
    var shownContributions: Set<String> = []; var eventsTable: TableSummary?; var eventsReading = ""; var eventScoreSeries: SeriesPayload?
    var eventsMethod = "iqr"; var eventsK: Double = 3.0; var eventsAlpha: Double = 0.01; var eventsMinLength = 3
    var eventsDirection = "both"; var eventsAdaptive = false; var eventsContextLength = 0; var eventsPredictionLength = 0
    var trendText = ""; var trendResult: TrendNumbers?; var trendSeasonal = "auto"; var trendSegments = 1; var trendBootstrap = 1000
    var trendAggregate = "none"; var trendScheme = "moving"; var trendEstimator = "ols"; var trendBlock = 0; var trendSeed = 0
    var trendBreaks: [TrendSegment] = []; var trendBreaksP: Double?; var trendBreaksSignificant = false; var trendBreakAt = ""
    var rollingWindowDays = 14; var rollingStepDays = 7; var rollingSamples = 100; var rollingCores = 0
    var multiscaleSeries: SeriesPayload?; var multiscaleBands: [MultiscaleBand] = []; var multiscaleNotes: [String] = []; var multiscaleDominant: String?
    var multiscaleFastDays = 14; var multiscaleMesoDays = 90; var multiscaleSlowDays = 365; var multiscaleSamples = 100
    var separabilityText = ""; var separabilityRows: [DiagnosticRow] = []; var separabilityWarnings: [String] = []; var separabilityMrf: Double?
    var separabilityNonlinear = true; var separabilitySeed = 0
    var mediationAuditText = ""; var mediationAuditRisk = ""; var mediationAuditWarnings: [String] = []
    var eivAuditText = ""; var eivAuditSeverity = ""; var eivAuditWarnings: [String] = []
    var calMetColumn = ""; var calRefColumn = ""; var calLogPositive = true; var calReplace = false; var calSummaryText = ""
    var fuseBlhColumn = ""; var fuseWsColumn = ""; var fuseTempColumn = ""; var fuseKalmanTau: Double = 4.0; var fuseReplace = false; var fuseSummaryText = ""
    var featureAddition: FeatureAddition?; var metFeatureGroup = ""; var metFeatureTau: Double = 12; var metFeatureTempUnit = "auto"
    var messages: [ChatMessage] = []; var draft = ""; var assistantModel = ""; var assistantConfigured = false; var assistantSending = false
    var assistantProviders: [AssistantProvider] = []; var assistantProviderId = ""; var assistantEffort = "auto"
    var assistantCatalogue: [AssistantModel] = []; var assistantCatalogueError = ""; var assistantReadingModels = false
    var assistantKey = ""; var assistantBaseURL = ""
    var showAssistant = true { didSet { defaults.set(showAssistant, forKey: Self.showAssistantKey) } }
    let assistantChat = ChatModel()
    var showPalette = false
    var printFigureRequest: PrintFigureRequest?
    var metSite = ""; var metLat = ""; var metLon = ""; var metFrom = "2020-01-01"; var metTo = "2020-12-31"
    var stationProvider = "uk"; var stationSource = "aurn"; var stationCountry = ""; var stationKey = ""
    var stationPollutants = "PM2.5, NO2, O3"; var stationCodes = ""; var stationFrom = ""; var stationTo = ""; var stationMet = "openmeteo"
    var footprintSpecs = ""; var transportSeries: String?; var inversionText = ""
    var invertDateCol = ""; var invertUnitCol = ""; var invertValueCol = ""; var invertRegionCols = ""
    var invertSpatialAlpha: Double = 0; var invertSpatialScaleKm: Double = 0; var invertBootstraps = 0; var invertSeed = 0
    var clusterTdumps = ""; var clusterMetric = "euclidean"; var clusterUseRust = false; var clusterCount = 0; var clusterMinHours = 0
    var clusterSummarise = true; var clusterSite = ""; var clusterMaxClusters = 0; var clusterPoints = 0; var clusterZScale: Double = 0
    var clusterTolerance = ""; var clusterDateCol = ""; var clusterSummary: ClusterSummaryPayload?; var clusterCentroids: ClusterCentroidPayload?
    var clusterCentroidsPath: String?; var clusterSummaryPath: String?; var clusterLabelsPath: String?; var clusterTSVPath: String?
    var figureKind = "normalise"; var figurePreset = "elsevier"; var figureWidth: Double = 0; var figureHeight: Double = 0; var figureFormat = "pdf"
    var figureDPI = 0; var figureTitle = ""; var figureShowTSV = false; var figureShapleyMean = false; var figurePanelLetters = false
    var figurePanelStyle = "a"; var figurePanelBold = true; var figurePanelStart = "a"; var figureFormulas = true; var figureLegendLoc = ""
    var figureLegendColumns = 0; var figureLegendSize: Double = 0; var figureLegendFrame = "keep"; var figureLineWidth: Double = 0
    var figureMarkerSize: Double = 0; var figureTickSize: Double = 0; var figureTickRotation = ""; var figureColorbarLoc = ""
    var figureColorbarWidth: Double = 0; var figureColorbarHeight: Double = 0; var figurePath: String?; var figureReport = ""
    var networkPanelPath: String?; var networkDateCol = ""; var networkUnitCol = ""; var networkValueCol = ""; var networkSamples = 60
    var networkFactors = 1; var networkSites: NetworkPayload?; var embedContextLength = 0; var embedGroupCol = ""; var embedKMin = 2; var embedKMax = 11
    var embedMetric = "euclidean"; var embedProjection = "pca"; var embedSeed = 0; var embedVectorsPath: String?; var embedSilhouettePath: String?
    var embedProjectionPath: String?; var embedSummaryPath: String?; var embedSites = 0; var embedDims = 0; var embedKScores = 0
    var embedContextUsed = 0; var embedPoints: [EmbedPoint] = []; var embedGroups: [String] = []; var embedSilhouette: SeriesPayload?
    var reportRun: String?; var reportTitle = ""; var reportFormat = "html"; var reportEmbedFigure = false
    static let embeddableFigureSuffixes: Set<String> = ["png", "jpg", "jpeg", "svg", "gif", "webp"]
    var reportPath: String?; var runStatisticsPath: String?; var decompositionPath: String?; var eventsPath: String?
    var eventScorePath: String?; var scriptPath: String?; var scriptCount = 0
    var cycleColumn = ""; var cycleProfiles: [CycleProfile] = []; var recordSeries: SeriesPayload?; var columnStats: [ColumnStats] = []; var statsRows = 0
    var imputeColumn = ""; var imputeDirection = "bidirectional"; var imputeMaxGap = 0; var imputeUseMet = true; var imputeQuantiles = ""
    var imputeCalibrate = false; var imputePath: String?; var imputeSeries: SeriesPayload?; var imputeFilled = 0
    var screenMaxValue: Double = 0; var screenFlatline = 6; var screenIQRRule: Double = 0; var screenMetBounds = true; var screenGroup = ""
    var screenNegative = "nan"; var screenMinValue: Double = 0; var screenBounds = ""; var screenSummary: ScreenSummary?; var screenReading = ""; var screenPath: String?
    var lagDriver = ""; var lagMaxLag = 48; var lagPrewhiten = true; var lagMaxAR = 24; var lagAlpha: Double = 0.05; var lagFreq = ""
    var lagSummary: LagSummary?; var lagSummaryPath: String?; var lagACF: [LagPoint] = []; var lagPACF: [LagPoint] = []; var lagCCF: [LagPoint] = []
    var backtestHorizon = 0; var backtestStride = 0; var backtestCalibrate = false; var backtestCalibrationFrac: Double = 0.5; var backtestPredictions = false
    var backtestSummary = ""; var backtestPath: String?; var backtestByLead: SeriesPayload?; var backtestPredictionsPath: String?; var backtestCalibration: CalibrationPayload?
    var polar: PolarPayload?; var polarValue = "value"; var polarWindDirection = "wd"; var polarWindSpeed = "ws"; var polarStatistic = "mean"; var windView: WindViewPayload?
    var benchFamily = "F1_additive"; var benchDays = 180; var benchLambda: Double = 0.5; var benchFloorQuantile: Double = 0; var benchSeed = 0
    var benchEventStartDay = 0; var benchEventDurationDays = 0; var benchEventReductionPct: Double = 0; var benchTrendPct: Double = 0; var benchNoiseSD: Double = 0
    var benchShuffle = true; var benchStartDate = ""; var benchFrequency = "h"; var benchSeries: SeriesPayload?; var benchmarkSeriesPath: String?
    var benchmarkScores: BenchmarkScores?; var benchmarkScoresPath: String?
    var benchWMKind = "families"; var benchWMFamilies = "F1_additive, F2_multiplicative, F3_titration, F4_nonstationary, F5_transport, F6_interaction_dial"
    var benchWMLambdas = "0, 0.25, 0.5, 0.75, 1"; var benchWMMethods = "raw_linear, log1p_linear, separable_wm"; var benchWMDays = 45; var benchWMSamples = 80
    var benchWMNoise = 1.2; var benchWMSeed = 0; var benchWMPath: String?; var benchWMSummaryPath: String?; var benchWMTable: TableSummary?
    var benchWMRows = 0; var benchWMFamiliesDone: [String] = []; var benchWMMethodsDone: [String] = []; var benchWMSweep = false; var benchWMBest: [WorldBenchBest] = []
    var panelPath: String?; var treatedUnit = ""; var cutoff = ""; var scmBackend = "ascm"; var scmBayesDraws = 1000; var scmMLBackend = "flaml"; var scmMLBudget = 0
    var scmDonors = ""; var scmDateCol = ""; var scmUnitCol = ""; var scmOutcomeCol = ""; var scmCovariates = ""; var scmResampleVars = ""
    var scmDeweatherMethod = "dml"; var scmSpilloverColumn = ""; var scmSeries: SeriesPayload?; var scmPath: String?; var scmReadingText = ""
    var scmPlaceboSeries: SeriesPayload?; var scmPlaceboPath: String?; var scmPlaceboP: Double?; var scmPlaceboCount = 0; var scmRmspeRatio: Double?
    var scmRmspeP: Double?; var scmRmspeRank: Int?; var scmRmspeN = 0; var scmPlaceboPlace = "space"; var scmPlaceboEvery = 7; var scmPlaceboMinPre = 30
    var scmAllTable: TableSummary?; var scmAllPath: String?; var scmAllSummaryPath: String?; var scmAllPseudoP: Double?; var scmAllRank: Int?; var scmAllUnits = 0
    var scmLatCol = ""; var scmLonCol = ""; var scmConformalPerm = 1000; var scmConformalRefit = false; var scmPretrendAlpha = 0.05
    var scmUncertaintyMethod = "jackknife"; var scmUncertaintyB = 200; var scmSimilarityKeep = 10; var scmSimilarityMethod = "embedding"
    var scmDonutRadii = "0,25,50,100"; var scmDonutMinDonors = 3; var scmScreenMinKm = ""; var scmScreenMaxKm = ""; var scmScreenSectors = ""; var scmScreenNSectors = 8
    var scmPrepareMinCoverage = 0.65; var scmPrepareFreq = "D"; var scmHonestMethod = "relative_magnitude"; var scmHonestCI = 0.95; var scmHonestHorizon = 0; var scmHonestGrid = ""
    var scmStaggeredTreated = ""; var scmStaggeredCutoffs = ""; var scmStaggeredIncludeNYT = false; var scmStaggeredHorizon = 0; var scmStaggeredBackend = "ascm"
    var scmConformalATT: Double?; var scmConformalLow: Double?; var scmConformalHigh: Double?; var scmConformalP: Double?; var scmConformalPost = 0
    var scmEventStudySeries: SeriesPayload?; var scmEventStudyPath: String?; var scmEventStudyPre = 0; var scmEventStudyPost = 0
    var scmPretrendVerdict = ""; var scmPretrendP: Double?; var scmPretrendDrift: Double?; var scmPretrendN = 0
    var scmHonestTable: TableSummary?; var scmHonestPath: String?; var scmHonestPoints: [SCMHonestPoint] = []; var scmHonestATT: Double?; var scmHonestSE: Double?
    var scmHonestBreakdownM: Double?; var scmHonestBreakdownMID: Double?; var scmHonestReference: Double?; var scmHonestPre = 0; var scmHonestPost = 0
    var scmHonestMethodDone = ""; var scmHonestCIDone: Double?; var scmStaggeredTable: TableSummary?; var scmStaggeredPath: String?; var scmStaggeredUnits = 0
    var scmStaggeredEffect: Double?; var scmStaggeredP: Double?; var scmStaggeredMedian: Double?; var scmStaggeredEventsPath: String?; var scmStaggeredPoints: [StaggeredEventPoint] = []
    var scmLooTable: TableSummary?; var scmLooPath: String?; var scmUncertaintySeries: SeriesPayload?; var scmUncertaintyPath: String?; var scmUncertaintyMethodDone = ""
    var scmUncertaintyPct: Double?; var scmUncertaintyATT: Double?; var scmUncertaintyPost = 0
    var scmSimilarityTable: TableSummary?; var scmSimilarityPath: String?; var scmSimilarityUnits: [String] = []
    var scmSpatialTable: TableSummary?; var scmSpatialPath: String?; var scmSpatialOffsetKm: Double?; var scmSpatialBearing: Double?; var scmSpatialFraction: Double?
    var scmSpatialPlaced = 0; var scmSpatialMissing = 0; var scmDonutTable: TableSummary?; var scmDonutPath: String?; var scmDonutPoints: [SCMDonutPoint] = []
    var scmScreenTable: TableSummary?; var scmScreenPath: String?; var scmScreenKept: [String] = []; var scmScreenDropped: [String] = []
    var scmPreparedPath: String?; var scmPreparedTable: TableSummary?; var scmPreparedUnits = 0; var scmPreparedRowsPerUnit = 0; var scmPreparedDonorRatio: Double?
    var trajPrefix = "traj_"; var trajPhysics = true; var trajMinHours = 0; var trajRegionFile: String?
    var footprintBLHCoupled = true; var footprintDecayHours = ""; var footprintScavenging = ""; var physicsBLHFactor = ""; var physicsMinBLH = ""
    var physicsFallbackOn = true; var physicsFallbackHeight = 1500.0; var physicsHorizons = false; var trajRegionFiles = ""
    var receptorSeries: String?; var receptorValueCol = "value"; var receptorMethod = "wcwt"; var receptorGridRes = 0.5; var receptorMinCount = 1
    var inversionMatrix: String?; var inversionSeries: String?; var inversionValueCol = ""; var inversionAlpha = ""; var inversionNonNegative = true
    var inversionBootstraps = 0; var inversionSeed = 0; var inversionWindowDays = ""; var inversionStepDays = ""
    var trajectoryFeaturesTable: TableSummary?; var trajectoryFeaturesPath: String?; var trajectoryFeaturesRows = 0; var trajectoryFeaturesCount = 0
    var receptorGridTable: TableSummary?; var receptorGridPath: String?; var receptorGridMethodDone = ""; var receptorGridMatched = 0; var receptorGridCells = 0
    var footprintTable: TableSummary?; var footprintPath: String?; var footprintTimes = 0; var footprintRegions: [String] = []
    var sourceInversionTable: TableSummary?; var sourceInversionPath: String?; var sourceInversionContributionsPath: String?; var sourceInversionSeries: SeriesPayload?
    var sourceInversionRollingTable: TableSummary?; var sourceInversionRollingPath: String?; var sourceInversionIntercept: Double?; var sourceInversionAlpha: Double?
    var sourceInversionR2: Double?; var sourceInversionRMSE: Double?; var sourceInversionNObs = 0; var sourceInversionTop = ""; var sourceInversionTopShare: Double?; var sourceInversionRegionsCount = 0
    var hysplitExec: String?; var hysplitMetDir: String?; var hysplitWorkDir: String?; var hysplitFrom = ""; var hysplitTo = ""; var hysplitStepH = 6
    var hysplitLat = ""; var hysplitLon = ""; var hysplitHeight = 500.0; var hysplitHoursBack = 72; var hysplitWorkers = 1; var hysplitMinHours = 0
    var hysplitSiteList = ""; var hysplitHeights = ""; var hysplitDiagPressure = true; var hysplitDiagRainfall = true; var hysplitDiagBLH = true
    var hysplitDiagRH = true; var hysplitDiagTemp = true; var gdasOnMissing = "warn"; var gdasMissing: [String] = []; var gdasKnown = true; var gdasHave = 0
    var hysplitFeaturesTable: TableSummary?; var hysplitFeaturesPath: String?; var hysplitFeaturesRows = 0; var hysplitFeaturesCount = 0; var hysplitSites = 0; var hysplitTdumps = 0
    var runArchive: String? { didSet { runArchiveBackend = runArchive.flatMap(Self.backend(ofArchive:)) } }
    private(set) var runArchiveBackend: String?; var rollingSeries: SeriesPayload?; var pdpCurves: [PDPCurve] = []; var pdpPath: String?
    var pdpVariables = ""; var pdpKind = "pdp"; var pdpGridPoints = 50; var pdpBins = 20
    var chronosPDPVars = ""; var chronosPDPAnchors = 8; var chronosPDPGrid = 25; var chronosPDPHorizon = 0; var chronosPDPRange = "0.01,0.99"
    var chronosPDPPastOnly = ""; var chronosPDPPath: String?; var chronosPDPTable: TableSummary?; var chronosPDPCurves: [PDPCurve] = []
    var chronosPDPVariablesDone: [String] = []; var chronosPDPRows = 0; var chronosPDPAnchorsUsed = 0
    var attentionAnchor = ""; var attentionHorizon = 0; var attentionPastOnly = ""; var attentionLayers = "all"; var attentionPath: String?
    var attentionTimePath: String?; var attentionSummaryPath: String?; var attentionGroupTable: TableSummary?; var attentionGroups: [AttentionShare] = []
    var attentionTimeSeries: SeriesPayload?; var attentionTargetShare: Double?; var attentionCovariateShare: Double?; var attentionNLayers = 0
    var attentionContextPatches = 0; var attentionOutputPatches = 0; var attentionAnchorUsed = ""
    var uncertaintyText = ""; var uncertaintyModels = 5; var uncertaintyBackend = "lightgbm"; var uncertaintyResample = ""
    var uncertaintySeed = 0; var uncertaintyCores = 0; var uncertaintyModelConfig = ""; var panel: Panel? = .overview
    var showControlsRail = true; var controlsRailWidth: CGFloat = 308
    var dataSubTab = "overview"; var normaliseSubTab = "series"
    var lastPanelByWorkspace: [Workspace: Panel] = [:]
    var cvScores: SeriesPayload?; var cvReading = ""; var cvFolds = 5; var cvGap = 0
    var busy: Bool { job.map { !$0.isFinished } ?? false }
    private var pollTask: Task<Void, Never>?; private var pendingFit: FitSettings?; private var pendingRevision = 0
    private var pendingNormalise: NormaliseRecord?; private var pendingEvents: PendingEvents?
    private struct PendingEvents: Sendable { var path, column, method: String; var k: Double }

    // MARK: - Connection

    func beginLaunch() -> Bool { if launched { return false }; launched = true; return true }

    func connect() async {
        guard !connecting else { return }
        connecting = true; defer { connecting = false }
        if busy || assistantSending || assistantChat.sending, let current = client, await current.isRunning {
            errorText = busy ? language.text("A job is running. Reconnect after it has finished.", "有任务正在运行，请在任务结束后重新连接。")
                             : language.text("The assistant is answering. Stop it, or reconnect after it has finished.", "助手正在回答，请先停止，或在回答结束后重新连接。")
            return
        }
        let config = EngineConfig.startup(saved: enginePath.isEmpty ? nil : enginePath)
        enginePath = config.repoRoot
        guard config.isValid else { errorText = "No engine at \(config.repoRoot): expected \(config.bridgeScript)"; return }
        let next = BridgeClient(config: config); errorText = nil
        do {
            trace("connect: python=\(config.pythonPath) bridge=\(config.bridgeScript)")
            try await next.start()
            await next.onEvent { [weak self] event, sid in guard event == "assistant" else { return }; Task { @MainActor in self?.assistantChat.notifyPushEvent(sessionID: sid) } }
            await next.onTermination { [weak self] in Task { @MainActor in self?.assistantChat.invalidateSessionForEngineRestart() } }
            let info = try await next.call("info"), raw = try await next.call("examples")
            if let old = client { Task { await old.stop() } }
            assistantChat.detach(); client = next
            if busy { pollTask?.cancel(); job = nil }
            self.info = EngineInfo(info); examples = raw.arrayValue?.compactMap(ExampleTable.init) ?? []
            status = "normet \(self.info?.version ?? "?") · \(self.info?.python ?? "")"
        } catch { await next.stop(); errorText = error.localizedDescription }
    }

    // MARK: - Table

    func load(example key: String) async {
        await perform {
            let raw = try await self.call("load", ["example": .string(key)])
            self.resetResults(); self.table = TableSummary(raw); self.tablePath = nil
            self.forgetWorkingTable(); await self.inspectExample(key)
        }
    }

    func load(path: String) async {
        await perform {
            let raw = try await self.call("load", ["path": .string(path)])
            self.resetResults(); self.table = TableSummary(raw); self.tablePath = path; self.sourcePath = path
            self.forgetWorkingTable(); self.tableReading = (try await self.call("inspect", ["path": .string(path)])).s("text", "")
            self.adoptDefaults(); await self.loadCycles(); await self.loadStats(); await self.loadWindView(); await self.loadRecord()
        }
    }

    private func forgetWorkingTable() { exclusionText = ""; exclusionSpans = []; rowsLeftOut = 0; metAttachment = nil; trajectoryJoin = nil; tableRevision += 1 }
    private func clearTrend() { trendText = ""; trendResult = nil; trendBreaks = []; trendBreaksP = nil; trendBreaksSignificant = false; trendBreakAt = "" }
    private func clearSeparability() {
        separabilityText = ""; separabilityRows = []; separabilityWarnings = []; separabilityMrf = nil
        eivAuditText = ""; eivAuditSeverity = ""; eivAuditWarnings = []
    }
    private func clearWorldRollout() {
        worldModelPath = nil; worldRolloutPath = nil; worldRolloutSummaryPath = nil; worldRolloutSpecies = []; worldRolloutSteps = 0
        worldRolloutPrimary = ""; worldRolloutMeanDiff = nil; worldRolloutPct = nil; worldRolloutCertRC = nil; worldRolloutCertRho = nil
        worldRolloutCertReduction = nil; worldRolloutCertReliable = false; worldRolloutTable = nil; worldRolloutSeries = nil
    }
    private func clearSCM() {
        scmSeries = nil; scmPath = nil; scmReadingText = ""; scmPlaceboSeries = nil; scmPlaceboPath = nil; scmPlaceboP = nil; scmPlaceboCount = 0
        scmRmspeRatio = nil; scmRmspeP = nil; scmRmspeRank = nil; scmRmspeN = 0; scmAllTable = nil; scmAllPath = nil; scmAllSummaryPath = nil
        scmAllPseudoP = nil; scmAllRank = nil; scmAllUnits = 0; scmConformalATT = nil; scmConformalLow = nil; scmConformalHigh = nil
        scmConformalP = nil; scmConformalPost = 0; scmEventStudySeries = nil; scmEventStudyPath = nil; scmEventStudyPre = 0; scmEventStudyPost = 0
        scmPretrendVerdict = ""; scmPretrendP = nil; scmPretrendDrift = nil; scmPretrendN = 0; scmHonestTable = nil; scmHonestPath = nil
        scmHonestPoints = []; scmHonestATT = nil; scmHonestSE = nil; scmHonestBreakdownM = nil; scmHonestBreakdownMID = nil; scmHonestReference = nil
        scmHonestPre = 0; scmHonestPost = 0; scmHonestMethodDone = ""; scmHonestCIDone = nil; scmStaggeredTable = nil; scmStaggeredPath = nil
        scmStaggeredUnits = 0; scmStaggeredEffect = nil; scmStaggeredP = nil; scmStaggeredMedian = nil; scmStaggeredEventsPath = nil
        scmStaggeredPoints = []; scmLooTable = nil; scmLooPath = nil; scmUncertaintySeries = nil; scmUncertaintyPath = nil; scmUncertaintyMethodDone = ""
        scmUncertaintyPct = nil; scmUncertaintyATT = nil; scmUncertaintyPost = 0; scmSimilarityTable = nil; scmSimilarityPath = nil
        scmSimilarityUnits = []; scmSpatialTable = nil; scmSpatialPath = nil; scmSpatialOffsetKm = nil; scmSpatialBearing = nil
        scmSpatialFraction = nil; scmSpatialPlaced = 0; scmSpatialMissing = 0; scmDonutTable = nil; scmDonutPath = nil; scmDonutPoints = []
        scmScreenTable = nil; scmScreenPath = nil; scmScreenKept = []; scmScreenDropped = []; scmPreparedPath = nil; scmPreparedTable = nil
        scmPreparedUnits = 0; scmPreparedRowsPerUnit = 0; scmPreparedDonorRatio = nil
    }
    private func clearClusters() { clusterSummary = nil; clusterCentroids = nil; clusterSummaryPath = nil; clusterCentroidsPath = nil; clusterLabelsPath = nil; clusterTSVPath = nil }
    private func clearBacktest() { backtestSummary = ""; backtestPath = nil; backtestByLead = nil; backtestPredictionsPath = nil; backtestCalibration = nil }
    private func clearLag() { lagSummary = nil; lagACF = []; lagPACF = []; lagCCF = []; lagSummaryPath = nil }
    private func clearScreen() { screenSummary = nil; screenReading = ""; screenPath = nil }
    private func clearImpute() { imputePath = nil; imputeSeries = nil; imputeFilled = 0 }
    private func clearMultiscale() { multiscaleSeries = nil; multiscaleBands = []; multiscaleNotes = []; multiscaleDominant = nil }

    private func resetResults() {
        series = nil; reading = ""; normalisedPath = nil; completed = []; trained = nil; fitStatistics = []; normalisation = nil
        resampleOverrides = [:]; poolSource = "record"; poolPath = nil; poolTable = nil
        decompositionSeries = nil; decompositionReading = ""; decompositionComponents = nil; shownContributions = []; featureAddition = nil
        mediationAuditText = ""; mediationAuditRisk = ""; mediationAuditWarnings = []; calSummaryText = ""; fuseSummaryText = ""
        clearSeparability(); clearMultiscale(); clearTrend(); clearSCM(); clearClusters(); clearBacktest(); clearLag(); clearScreen(); clearImpute()
        benchmarkScores = nil; benchmarkScoresPath = nil; benchSeries = nil; benchmarkSeriesPath = nil; cvScores = nil; cvReading = ""
        eventsTable = nil; eventsReading = ""; eventsPath = nil; eventScoreSeries = nil; eventScorePath = nil; decompositionPath = nil
        reportPath = nil; figurePath = nil; figureReport = ""; methodsText = ""; polar = nil; windView = nil; recordSeries = nil
        trajectoryFeaturesTable = nil; trajectoryFeaturesPath = nil; trajectoryFeaturesRows = 0; trajectoryFeaturesCount = 0
        receptorGridTable = nil; receptorGridPath = nil; receptorGridMethodDone = ""; receptorGridMatched = 0; receptorGridCells = 0
        footprintTable = nil; footprintPath = nil; footprintTimes = 0; footprintRegions = []; gdasMissing = []; gdasKnown = true; gdasHave = 0
        hysplitFeaturesTable = nil; hysplitFeaturesPath = nil; hysplitFeaturesRows = 0; hysplitFeaturesCount = 0; hysplitSites = 0; hysplitTdumps = 0
    }

    func restoreSessionResults(_ state: SessionState) async {
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        func loadT(_ path: String?) async -> TableSummary? {
            guard let path, exists(path) else { return nil }
            var out: TableSummary?; await perform { out = TableSummary(try await self.call("load", ["path": .string(path)])) }; return out
        }
        func loadS(_ path: String?) async -> SeriesPayload? { guard let path, exists(path) else { return nil }; return await readSeries(path) }
        if let p = state.imputePath, exists(p) { await readImputeSeries(p); imputeFilled = state.imputeFilled }
        if let cleaned = state.screenPath, exists(cleaned) {
            let s = (cleaned as NSString).deletingLastPathComponent + "/summary.json"; if exists(s) { await readScreen(summary: s, cleaned: cleaned) }
        }
        if let summary = state.lagSummaryPath, exists(summary) {
            let dir = (summary as NSString).deletingLastPathComponent, acf = dir + "/acf.csv", pacf = dir + "/pacf.csv", ccf = dir + "/ccf.csv"
            if exists(acf), exists(pacf) { await readLag(summary: summary, acf: acf, pacf: pacf, ccf: exists(ccf) ? ccf : nil) }
        }
        if let summary = state.clusterSummaryPath, exists(summary) {
            let c = state.clusterCentroidsPath ?? (summary as NSString).deletingLastPathComponent + "/cluster_centroids.csv"
            if exists(c) { await readClusters(summary: summary, centroids: c) }
        }
        if let p = state.backtestPath, exists(p) { await readBacktest(p); backtestSummary = state.backtestSummary }
        if let p = state.backtestPredictionsPath, exists(p) { await readBacktestCalibration(p) }
        if let p = state.scmPath, exists(p) { await readSCM(p) }
        scmAllTable = await loadT(state.scmAllSummaryPath)
        if state.scmEventStudyPath != nil { await runSCMEventStudy() }
        scmLooTable = await loadT(state.scmLooPath); scmUncertaintySeries = await loadS(state.scmUncertaintyPath)
        scmSimilarityTable = await loadT(state.scmSimilarityPath); scmSpatialTable = await loadT(state.scmSpatialPath)
        scmDonutTable = await loadT(state.scmDonutPath); scmScreenTable = await loadT(state.scmScreenPath)
        scmHonestTable = await loadT(state.scmHonestPath); scmStaggeredTable = await loadT(state.scmStaggeredPath)
        worldRolloutTable = await loadT(state.worldRolloutPath); worldRolloutSeries = await loadS(state.worldRolloutPath)
        scmPreparedTable = await loadT(state.scmPreparedPath); trajectoryFeaturesTable = await loadT(state.trajectoryFeaturesPath)
        receptorGridTable = await loadT(state.receptorGridPath); footprintTable = await loadT(state.footprintPath)
        sourceInversionTable = await loadT(state.sourceInversionPath)
        if state.sourceInversionPath.map(exists) == true {
            sourceInversionSeries = await loadS(state.sourceInversionContributionsPath); sourceInversionRollingTable = await loadT(state.sourceInversionRollingPath)
        }
        hysplitFeaturesTable = await loadT(state.hysplitFeaturesPath); benchSeries = await loadS(state.benchmarkSeriesPath)
        if let p = state.benchmarkScoresPath, exists(p) { await readScores(p) }
        benchWMTable = await loadT(state.benchWMPath); chronosPDPTable = await loadT(state.chronosPDPPath)
        attentionGroupTable = await loadT(state.attentionPath); stationListTable = await loadT(state.stationListPath)
        stationDataTable = await loadT(state.stationDataPath)
        if let p = state.eventScorePath, exists(p) { await readEventScoreSeries(p) }
    }

    private func inspectExample(_ key: String) async {
        guard let raw = try? await call("materialise", ["example": .string(key)]) else { return }
        if let path = raw.s("path") {
            tablePath = path; sourcePath = path
            if let r = try? await call("inspect", ["path": .string(path)]) { tableReading = r.s("text", "") }
        }
        adoptDefaults(); await loadCycles(); await loadStats(); await loadWindView(); await loadRecord()
    }

    private func adoptDefaults() {
        target = table?.targetFields.first?.name ?? table?.numericFields.first?.name ?? ""
        covariates = Set(table?.metFields.map(\.name) ?? []); timeVariables = Set(Self.calendarVariables)
        oxO3Column = ""; oxNO2Column = ""; oxNOColumn = ""; regimePrecursors = []; pathThermalVars = []
        tracerColumn = ""; simexNoisyVar = ""; calMetColumn = ""; calRefColumn = ""; fuseBlhColumn = ""; fuseWsColumn = ""; fuseTempColumn = ""
        ensureChemistryColumns()
        if oxNOColumn.isEmpty && numericColumns.contains("NO") { oxNOColumn = "NO" }
        ensurePolarColumns(); cycleProfiles = []; columnStats = []; statsRows = 0
        clearImpute(); clearBacktest(); ensureCycleColumn()
    }

    private func ensureCycleColumn() {
        let names = numericColumns, fallback = table?.targetFields.first?.name ?? names.first ?? ""
        if !names.contains(cycleColumn) { cycleColumn = fallback }
        if !names.contains(imputeColumn) { imputeColumn = fallback }
    }

    func loadCycles() async {
        guard let path = tablePath, !cycleColumn.isEmpty else { cycleProfiles = []; return }
        await rpc("cycles", ["path": .string(path), "columns": .array([.string(cycleColumn)])]) { self.cycleProfiles = $0.list("cycles", CycleProfile.init) }
    }
    func loadStats() async {
        guard let path = tablePath else { return }
        await rpc("stats", ["path": .string(path)]) { self.statsRows = $0.i("rows", 0); self.columnStats = $0.list("columns", ColumnStats.init) }
    }
    func loadWindView() async {
        guard let path = tablePath else { windView = nil; return }
        ensurePolarColumns()
        await rpc("wind", ["path": .string(path), "value_col": .string(polarValue), "ws_col": .string(polarWindSpeed), "wd_col": .string(polarWindDirection)]) {
            self.windView = WindViewPayload($0)
        }
    }
    func loadRecord() async {
        guard let path = tablePath, !cycleColumn.isEmpty else { recordSeries = nil; return }
        await rpc("series", ["path": .string(path), "columns": .array([.string(cycleColumn)])]) { self.recordSeries = SeriesPayload($0) }
    }

    static let calendarVariables = ["date_unix", "day_julian", "weekday", "hour"]
    var covariateList: [String] { covariates.subtracting([target] + Self.calendarVariables).sorted() }
    var timeList: [String] { Self.calendarVariables.filter(timeVariables.contains) }
    var predictorList: [String] { covariateList + timeList }
    var canFit: Bool { tablePath != nil && !target.isEmpty && !covariateList.isEmpty && !busy && trainingProblem == nil }
    var usesWorldModel: Bool { backend == FitSettings.worldModel }
    var trainingProblem: (String, String)? { (backend == "flaml" ? flaml.problem : (backend == "lightgbm" ? lightgbm.problem : nil)) ?? split.problem }
    func restoreTrainingDefaults() {
        if backend == "flaml" { flaml = FlamlSettings() } else if backend == "lightgbm" { lightgbm = LightGBMSettings() }
        split = SplitSettings()
    }
    var trainingIsDefault: Bool {
        (backend == "flaml" ? flaml == FlamlSettings() : (backend == "lightgbm" ? lightgbm == LightGBMSettings() : true)) && split == SplitSettings()
    }
    var canDecompose: Bool {
        decomposeChronos ? (zeroShotReady && decomposeGroupsProblem == nil)
                         : (canFit && (decomposeMethod != "emission" || usesWorldModel || !timeList.isEmpty) && decomposeGroupsProblem == nil)
    }
    var decomposeChronos: Bool { decomposeMethod == "meteorology" && decomposeEngine == "chronos" }
    var decompositionDraws: Bool { decomposeMethod == "meteorology" && !usesWorldModel && !decomposeChronos }
    var decomposeNamesPlayers: Bool { decomposeMethod == "meteorology" && (decomposeChronos || !usesWorldModel) }

    private var namedDecomposeGroups: [(name: String, members: [String])] {
        var order: [String] = [], byName: [String: [String]] = [:]
        for raw in decomposeGroups.split(separator: ";", omittingEmptySubsequences: true) {
            let part = raw.trimmingCharacters(in: .whitespaces)
            guard let eq = part.firstIndex(of: "=") else { continue }
            let name = String(part[..<eq]).trimmed, members = String(part[part.index(after: eq)...]).csvList
            guard !name.isEmpty, !members.isEmpty else { continue }
            if byName[name] == nil { order.append(name) }
            byName[name, default: []] += members
        }
        return order.map { ($0, byName[$0] ?? []) }
    }

    var decomposePlayerCount: Int {
        guard decomposeNamesPlayers else { return 0 }
        let groups = namedDecomposeGroups, grouped = Set(groups.flatMap(\.members))
        return groups.count + covariateList.filter { !grouped.contains($0) }.count
    }
    var decomposeEffectiveAttribution: String {
        guard decomposeNamesPlayers else { return "sequential" }
        return decomposeAttribution != "auto" ? decomposeAttribution : (namedDecomposeGroups.isEmpty ? "sequential" : "shapley")
    }

    var decomposeGroupsProblem: String? {
        guard decomposeNamesPlayers else { return nil }
        let text = decomposeGroups.trimmedLines
        if !text.isEmpty {
            let reserved: Set<String> = ["date", "observed", "predicted", "emi_total", "met_total", "met_explained", "met_base", "met_noise", "residual"]
            var owner: [String: String] = [:]
            for raw in text.split(separator: ";", omittingEmptySubsequences: true) {
                let part = raw.trimmingCharacters(in: .whitespaces)
                guard let eq = part.firstIndex(of: "=") else {
                    return language.text("Write each group as name=column,column, groups separated by semicolons", "每组写成 名称=列,列，组之间用分号分隔")
                }
                let name = String(part[..<eq]).trimmed, members = String(part[part.index(after: eq)...]).csvList
                guard !name.isEmpty, !members.isEmpty else { return language.text("Every group needs a name and at least one column", "每组都需要名称和至少一列") }
                if reserved.contains(name) { return language.text("\(name) is a result column; rename the group", "\(name) 是结果列名，请给组换个名称") }
                for m in members {
                    if !covariateList.contains(m) { return language.text("\(m) is not a ticked covariate", "\(m) 不是已勾选的协变量") }
                    if let prev = owner[m], prev != name { return language.text("\(m) is in two groups (\(prev) and \(name))", "\(m) 同时出现在两个组（\(prev) 和 \(name)）") }
                    owner[m] = name
                }
            }
        }
        if (decomposeEffectiveAttribution == "shapley" || decomposeInteractions) && decomposePlayerCount > 10 {
            return language.text("Exact Shapley over \(decomposePlayerCount) players needs 2^\(decomposePlayerCount) normalisations; group them into at most 10",
                                 "精确 Shapley 对 \(decomposePlayerCount) 个参与者需要 2^\(decomposePlayerCount) 次归一化；请分成不超过 10 个组")
        }
        return nil
    }

    func suggestDecomposeGroups() {
        let presets: [(String, Set<String>)] = [
            ("Wind", ["ws", "wd", "u10", "v10", "u", "v", "wind", "ws_era5", "wd_era5", "wspd", "wdir"]),
            ("Temperature and humidity", ["t2m", "temp", "d2m", "rh", "rh2m", "temp_era5", "temperature", "humidity", "q", "dewpoint"]),
            ("Boundary layer and pressure", ["blh", "pblh", "sp", "msl", "pressure", "atmos_pres", "slp"]),
            ("Sky and rain", ["tcc", "ssrd", "tp", "cloud", "radiation", "rain", "precip", "precipitation"]),
        ]
        var order: [String] = [], byName: [String: [String]] = [:]
        for col in covariateList {
            guard let preset = presets.first(where: { $0.1.contains(col.lowercased()) }) else { continue }
            if byName[preset.0] == nil { order.append(preset.0) }
            byName[preset.0, default: []].append(col)
        }
        decomposeGroups = order.map { "\($0)=\((byName[$0] ?? []).joined(separator: ","))" }.joined(separator: "; ")
    }

    var numericColumns: [String] { table?.numericFields.map(\.name) ?? [] }

    func ensureChemistryColumns() {
        let names = numericColumns; guard !names.isEmpty else { return }
        func pick(_ cur: inout String, _ cands: [String], fallback: String = "") {
            if !names.contains(cur) { cur = cands.first(where: names.contains) ?? fallback }
        }
        pick(&oxO3Column, ["O3"]); pick(&oxNO2Column, ["NO2"])
        if !oxNOColumn.isEmpty && !names.contains(oxNOColumn) { oxNOColumn = "" }
        regimePrecursors.formIntersection(names)
        if regimePrecursors.isEmpty { regimePrecursors = Set(names.filter { Set(["NO2", "NO", "NOX", "CO", "SO2"]).contains($0.uppercased()) }) }
        pathThermalVars.formIntersection(names)
        if pathThermalVars.isEmpty { pathThermalVars = Set(names.filter { Set(["T2M", "TEMP", "AIR_TEMP", "TEMPERATURE", "SSRD", "SRAD", "RH", "D2M"]).contains($0.uppercased()) }) }
        pick(&tracerColumn, ["CO", "NOx", "NOX", "NO", "Rn222", "RN222"])
        pick(&simexNoisyVar, ["blh", "BLH", "ws", "WS"], fallback: names.first ?? "")
        pick(&calMetColumn, ["blh", "BLH", "ws", "WS"])
        if !names.contains(calRefColumn) {
            calRefColumn = names.first { let lo = $0.lowercased(); return $0 != calMetColumn && (lo.contains("sonde") || lo.contains("lidar") || lo.contains("ref")) } ?? ""
        }
        pick(&fuseBlhColumn, ["blh", "BLH"]); pick(&fuseWsColumn, ["ws", "WS", "wind_speed"])
        pick(&fuseTempColumn, ["t2m", "T2M", "temp", "air_temp", "temperature"])
    }

    func ensurePolarColumns() {
        let names = numericColumns; guard !names.isEmpty else { return }
        let lower = Dictionary(names.map { ($0.lowercased(), $0) }, uniquingKeysWith: { a, _ in a })
        func named(_ c: [String]) -> String? { c.lazy.compactMap { lower[$0] }.first }
        if !names.contains(polarWindSpeed) || !names.contains(polarWindDirection) {
            let spd = named(["ws", "wind_speed", "windspeed", "ws10", "wspd"]), dir = named(["wd", "wind_direction", "winddir", "wd10", "wdir"])
            if let spd, let dir { polarWindSpeed = spd; polarWindDirection = dir }
            else if let u = named(["u10"]), let v = named(["v10"]) { polarWindSpeed = u; polarWindDirection = v }
            else {
                if !names.contains(polarWindSpeed) { polarWindSpeed = spd ?? names[0] }
                if !names.contains(polarWindDirection) { polarWindDirection = dir ?? names[0] }
            }
        }
        if !names.contains(polarValue) { polarValue = names.contains(target) ? target : names[0] }
    }

    var tableHasWind: Bool {
        let lower = Set(numericColumns.map { $0.lowercased() })
        return ["ws", "wind_speed", "windspeed", "ws10", "wspd", "wd", "wind_direction", "winddir", "wd10", "wdir", "u10", "v10"].contains(where: lower.contains)
    }

    func ensureSeriesColumn() {
        guard let cols = series?.columns.keys.sorted(), !cols.isEmpty, !cols.contains(seriesColumn) else { return }
        if seriesColumn == "long-term", cols.contains("date_unix"), cols.contains("emi_base") { return }
        seriesColumn = cols.first { $0 == "normalised" } ?? cols.first { $0.contains("normalised") } ?? cols[0]
    }
    var hasLongTermSeries: Bool { series?.columns["date_unix"] != nil && series?.columns["emi_base"] != nil }

    // MARK: - Normalise settings

    var fitSettings: FitSettings {
        FitSettings(table: tablePath ?? "", target: target, covariates: covariateList, timeVariables: usesWorldModel ? [] : timeList,
                    backend: backend, split: split, modelConfig: backend == "flaml" ? flaml.modelConfig : (backend == "lightgbm" ? lightgbm.modelConfig : [:]))
    }
    func statistic(_ split: String) -> FitStatistic? { fitStatistics.first { $0.split == split } }
    var modelIsStale: Bool { trained.map { $0.settings != fitSettings || $0.tableRevision != tableRevision } ?? false }
    var seriesIsFromEarlierModel: Bool { guard let u = normalisation?.modelRun, let c = trained?.runPath else { return false }; return u != c }
    var normaliseEngines: [String] {
        ["standard", "chronos"] + (trained?.settings.isWorldModel != true ? ["mc"] : []) + (usesWorldModel ? [] : ["dml", "crossfit", "ox", "regime", "path", "tracer", "simex"])
    }
    var effectiveEngine: String { normaliseEngines.contains(normaliseEngine) ? normaliseEngine : "standard" }
    var zeroShotEngine: Bool { effectiveEngine == "chronos" }
    var tableOnlyEngine: Bool { chemistryEngine || causalPhysicsEngine || zeroShotEngine }
    var zeroShotReady: Bool { tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty && !busy }

    var zeroShotProblem: (String, String)? {
        guard zeroShotEngine else { return nil }
        if fitSettings.target.isEmpty { return (language.text("Choose a target", "请选择目标列"), language.text("Chronos forecasts the target on the Model page.", "Chronos 预测“模型”页选择的目标。")) }
        if covariateList.isEmpty { return (language.text("Tick the meteorological covariates", "请勾选气象协变量"), language.text("Chronos conditions on the met columns; with none, the run is a plain forecast rather than a normalisation.", "Chronos 以气象列为条件；一列都没有时只是普通预测而非归一化。")) }
        return nil
    }
    var canFinetune: Bool { tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty && !(finetuneOutput ?? "").isEmpty && !busy }
    var finetuneProblem: (String, String)? {
        if fitSettings.target.isEmpty { return (language.text("Choose a target", "请选择目标列"), language.text("The checkpoint adapts to this record's target.", "检查点适配当前记录的目标列。")) }
        if covariateList.isEmpty { return (language.text("Tick the meteorological covariates", "请勾选气象协变量"), language.text("The adapted checkpoint conditions on the same meteorology.", "适配后的检查点以相同气象列为条件。")) }
        if (finetuneOutput ?? "").isEmpty { return (language.text("Choose an output folder", "请选择输出目录"), language.text("The adapted checkpoint is written there and used from then on.", "适配后的检查点写到该目录，并在完成后直接使用。")) }
        return nil
    }
    var effectiveIntegration: String { normaliseIntegration == "exact" && trained?.settings.isWorldModel != true ? "auto" : normaliseIntegration }
    var normaliseFitsItsOwnModel: Bool { ["dml", "crossfit", "ox", "regime", "path", "tracer", "simex"].contains(effectiveEngine) }
    var chemistryEngine: Bool { ["ox", "regime"].contains(effectiveEngine) }
    var causalPhysicsEngine: Bool { ["path", "tracer", "simex"].contains(effectiveEngine) }
    var resamplesAllTogether: Bool { !["dml", "crossfit"].contains(effectiveEngine) && !zeroShotEngine && trained?.settings.isWorldModel == true }
    var normalisePredictors: [String] {
        if effectiveEngine == "dml" || effectiveEngine == "crossfit" { return predictorList.filter { !["date_unix", "day_julian"].contains($0) } }
        return tableOnlyEngine ? covariateList : (trained?.settings.predictors ?? [])
    }
    func resamples(_ name: String) -> Bool { resampleOverrides[name] ?? !Self.calendarVariables.contains(name) }
    var resampleList: [String] { resamplesAllTogether ? normalisePredictors : normalisePredictors.filter(resamples) }
    func resampleAll(_ on: Bool?) { guard let on else { return resampleOverrides = [:] }; normalisePredictors.forEach { resampleOverrides[$0] = on } }
    var poolMissing: [String] {
        guard poolSource == "custom", let pool = poolTable else { return [] }
        let dated = pool.columns.contains("date")
        return resampleList.filter { !pool.columns.contains($0) && !(dated && Self.calendarVariables.contains($0)) }
    }
    var poolNeedsDate: Bool { (effectiveEngine == "dml" || effectiveEngine == "crossfit") && poolSource == "custom" && (poolTable.map { !$0.columns.contains("date") } ?? false) }
    private var poolReady: Bool { tableOnlyEngine || poolSource == "record" || (poolTable != nil && poolMissing.isEmpty && !poolNeedsDate) }

    var chemistryProblem: (String, String)? {
        switch effectiveEngine {
        case "ox":
            if oxO3Column.isEmpty || oxNO2Column.isEmpty { return (language.text("Choose the O3 and NO2 columns", "请选择 O3 和 NO2 列"), language.text("The conserved Ox engine reads ozone and nitrogen dioxide from the table.", "守恒 Ox 引擎从数据表读取臭氧和二氧化氮。")) }
            if oxO3Column == oxNO2Column { return (language.text("O3 and NO2 are the same column", "O3 与 NO2 是同一列"), language.text("Ox is their sum, so the two species must be different columns.", "Ox 是两者之和，两个物种必须是不同的列。")) }
        case "regime" where regimePrecursors.isEmpty:
            return (language.text("Tick at least one precursor", "请至少勾选一个前体物"), language.text("The regime engine conditions the target on the de-weathered trajectories of its primary tracers.", "体制引擎以一次示踪物去气象化后的轨迹为条件，对目标物去气象化。"))
        case "path":
            if orderedPathThermal.isEmpty { return (language.text("Tick at least one thermal variable", "请至少勾选一个热力/辐射变量"), language.text("Path-conditional deweathering holds bidirectional thermal variables fixed and conditions dispersion resampling on them.", "条件路径去气象固定双向热力变量，并在其条件下对纯扩散变量重采样。")) }
            if pathDispersionList.isEmpty { return (language.text("Need a dispersion variable outside thermal vars", "至少需要一个热力变量之外的纯扩散变量"), language.text("Tick at least one pure dispersion variable (e.g. ws, blh) that is not ticked as a thermal variable.", "请至少勾选一个未列入热力变量的纯扩散变量（如 ws、blh）。")) }
        case "tracer" where tracerColumn.isEmpty || tracerColumn == fitSettings.target:
            return (language.text("Choose a distinct tracer column", "请选择不同于目标列的示踪物列"), language.text("Tracer-ratio elimination divides target excess by a co-emitted conservative tracer (CO, NOx, or Rn-222).", "示踪物比值消元法将目标增量除以共排保守示踪物（如 CO、NOx 或 Rn-222）。"))
        case "simex" where simexNoisyVar.isEmpty || simexNoiseSD <= 0:
            return (language.text("Pick a noisy covariate and positive SD", "请选择含噪协变量并设置正误差标准差"), language.text("SIMEX perturbs the noisy covariate at increasing variance multiples and extrapolates to zero error.", "SIMEX 在递增误差水平下扰动含噪协变量并外推回零误差极限。"))
        default: break
        }
        return nil
    }

    var orderedPathThermal: [String] {
        let inTable = numericColumns.filter { pathThermalVars.contains($0) && $0 != fitSettings.target }
        return inTable + pathThermalVars.subtracting(inTable).filter { $0 != fitSettings.target }.sorted()
    }
    var pathDispersionList: [String] { let t = Set(orderedPathThermal); return resampleList.filter { !t.contains($0) && $0 != fitSettings.target } }
    var orderedPrecursors: [String] { let inTable = numericColumns.filter(regimePrecursors.contains); return inTable + regimePrecursors.subtracting(inTable).sorted() }
    var canNormalise: Bool {
        let model: Bool = switch effectiveEngine {
        case "chronos": zeroShotReady
        case "tracer": tablePath != nil && !fitSettings.target.isEmpty && !busy
        case "simex": tablePath != nil && !fitSettings.target.isEmpty && !covariateList.isEmpty && !busy
        default: normaliseFitsItsOwnModel ? canFit : trained != nil
        }
        return model && chemistryProblem == nil && zeroShotProblem == nil && !busy
            && ((effectiveEngine == "tracer" || effectiveEngine == "simex") || !resampleList.isEmpty) && poolReady
    }
    static let poolTypes: [UTType] = [.commaSeparatedText, .tabSeparatedText, .plainText, .spreadsheet] + ["parquet", "feather"].compactMap { UTType(filenameExtension: $0) }
    func choosePool(_ path: String) async { await rpc("load", ["path": .string(path)]) { self.poolTable = TableSummary($0); self.poolPath = path; self.poolSource = "custom" } }
    private var chosenPool: PoolRecord? {
        guard poolSource == "custom", let path = poolPath, let pool = poolTable else { return nil }
        return PoolRecord(path: path, rows: pool.rows, start: pool.start.map { String($0.prefix(10)) }, end: pool.end.map { String($0.prefix(10)) })
    }

    // MARK: - Jobs

    func runTrain() async {
        guard canFit, let path = tablePath else { return }
        let fit = fitSettings; pendingFit = fit; pendingRevision = tableRevision
        await start(["train", path, "--target", fit.target, "--covariates", fit.predictors.joined(separator: ",")] + fit.options + ["--run-path", "model", "--out", "model_statistics.csv"], label: "train")
    }

    private var dmlNormaliseOptions: [String] {
        var o: [String] = []
        o.flag("--control-variates", normaliseControlVariates); o.add("--block-mode", normaliseBlockMode, unless: "independent")
        o.add("--block-hours", normaliseBlockHours); o.add("--dml-cutoff-days", normaliseDMLCutoffDays); o.add("--dml-n-harmonics", normaliseDMLHarmonics)
        return o
    }
    var chronosWindowOptions: [String] {
        var o: [String] = []; o.add("--context-length", chronosContextLength); o.add("--prediction-length", chronosPredictionLength); return o
    }
    private var chronosDeviceAndModelOptions: [String] {
        var o: [String] = []; o.add("--device", chronosDevice, unless: "auto"); o.add("--model-path", chronosModelPath); return o
    }
    var tableDateColumn: String {
        let chosen = dateColumn.trimmed; if !chosen.isEmpty { return chosen }
        for hint in ["date", "datetime", "timestamp", "time"] { if let m = table?.columns.first(where: { $0.lowercased() == hint }) { return m } }
        return "date"
    }
    var tableDateOptions: [String] { let col = tableDateColumn; return col == "date" ? [] : ["--date-col", col] }
    var normaliseAutoOptions: [String] {
        guard normaliseAuto else { return [] }
        var o = ["--auto"]; o.add("--convergence-metric", normaliseConvergenceMetric, unless: "series")
        o.add("--convergence-tol", normaliseTolerance); o.add("--stability-streak", normaliseStreak)
        if normaliseBatchSize > 0, normaliseBatchSize != 100 { o += ["--batch-size", String(normaliseBatchSize)] }
        if normaliseMaxSamples > 0, normaliseMaxSamples != 5000 { o += ["--max-samples", String(normaliseMaxSamples)] }
        return o + ["--history-out", "convergence_history.csv"]
    }

    func normaliseRequest() -> (command: [String], record: NormaliseRecord)? {
        guard canNormalise else { return nil }
        let engine = effectiveEngine
        if chemistryEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            var cmd = [engine == "ox" ? "normalise-ox" : "normalise-regime", path]
            cmd += engine == "ox"
                ? ["--o3-col", oxO3Column, "--no2-col", oxNO2Column, "--no-col", oxNOColumn.isEmpty ? "none" : oxNOColumn, "--unit", oxUnit]
                : ["--target", fit.target, "--precursors", orderedPrecursors.joined(separator: ",")]
            cmd += ["--covariates", covariateList.joined(separator: ","), "--resample-vars", resampleList.joined(separator: ","),
                    "--method", chemMethod, "--backend", fit.backend] + fit.modelConfigOptions
            cmd.add("--cutoff-days", chemCutoffDays); cmd.add("--n-splits", chemSplits); cmd.flag("--log-transform", chemLogTransform); cmd.flag("--unpaired", chemUnpaired)
            if chemWritePairs { cmd += engine == "ox" ? ["--ox-out", "ox.csv", "--nox-out", "nox.csv"] : ["--precursors-out", "precursors.csv"] }
            cmd += ["--n-samples", String(samples), "--seed", String(fit.split.seed), "--out", "normalised.csv"]
            return (cmd, NormaliseRecord(engine: engine, fit: fit, modelRun: nil, samples: samples, variables: resampleList, pool: nil,
                                         oxO3: engine == "ox" ? oxO3Column : nil, oxNO2: engine == "ox" ? oxNO2Column : nil,
                                         oxNO: engine == "ox" && !oxNOColumn.isEmpty ? oxNOColumn : nil,
                                         oxUnit: engine == "ox" ? oxUnit : nil, precursors: engine == "regime" ? orderedPrecursors : nil))
        }
        if causalPhysicsEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            if engine == "path" {
                var cmd = ["normalise-path", path, "--target", fit.target, "--dispersion-vars", pathDispersionList.joined(separator: ","),
                           "--thermal-vars", orderedPathThermal.joined(separator: ","), "--backend", fit.backend,
                           "--n-samples", String(samples), "--seed", String(fit.split.seed)] + fit.modelConfigOptions
                cmd.add("--conditional-k", pathConditionalK); cmd.flag("--log-transform", pathLogTransform)
                if pathDecoupleDirectThermal {
                    cmd.append("--decouple-direct-thermal")
                    let base = pathHeatingBase.trimmed; if !base.isEmpty, Double(base) != nil { cmd += ["--heating-base", base] }
                }
                return (cmd + ["--out", "normalised.csv", "--summary-out", "path_summary.txt"],
                        NormaliseRecord(engine: engine, fit: fit, modelRun: nil, samples: samples, variables: pathDispersionList, pool: nil))
            }
            if engine == "tracer" {
                var cmd = ["normalise-tracer", path, "--target", fit.target, "--tracer", tracerColumn, "--target-bg", tracerBgMode, "--tracer-bg", tracerBgMode]
                let disp = covariateList.filter { $0 != tracerColumn && $0 != fit.target }
                if !disp.isEmpty { cmd += ["--dispersion-vars", disp.joined(separator: ",")] }
                return (cmd + ["--out", "normalised.csv"], NormaliseRecord(engine: engine, fit: fit, modelRun: nil, samples: 1, variables: [tracerColumn], pool: nil))
            }
            var covs = covariateList; if !covs.contains(simexNoisyVar) { covs.append(simexNoisyVar) }
            let nSim = max(2, simexReplicates)
            var cmd = ["simex-deweather", path, "--target", fit.target, "--covariates", covs.joined(separator: ","),
                       "--noise-sd", "{\"\(simexNoisyVar)\": \(simexNoiseSD)}", "--noise-mode", simexNoiseMode,
                       "--extrapolant", simexExtrap, "--n-sim", String(nSim), "--method", "world_model", "--seed", String(fit.split.seed)]
            if simexErrorAutocorr > 0 { cmd += ["--error-autocorr", String(format: "%.2f", min(0.99, max(0.0, simexErrorAutocorr)))] }
            return (cmd + ["--out", "normalised.csv", "--curve-out", "simex_curve.csv", "--summary-out", "simex_summary.json"],
                    NormaliseRecord(engine: engine, fit: fit, modelRun: nil, samples: nSim, variables: covs, pool: nil))
        }
        if zeroShotEngine {
            guard let path = tablePath else { return nil }
            let fit = fitSettings
            var cmd = ["deweather", path, "--target", fit.target, "--met-vars", resampleList.joined(separator: ","), "--method", chronosMode] + tableDateOptions
            if chronosMode == "icn" {
                cmd += ["--estimate", chronosEstimate]; cmd.flag("--log-transform", chronosLogTransform)
                cmd.add("--pairing", chronosPairing, unless: "auto"); cmd.add("--point-estimate", chronosPointEstimate, unless: "median")
                cmd.flag("--debias", chronosDebiasResidual)
                if chronosGateSurprise { cmd += ["--surprise-tau", String(max(0.05, chronosSurpriseTau))] }
            }
            cmd += ["--n-samples", String(chronosDraws)] + chronosWindowOptions; cmd.add("--quantiles", chronosQuantiles)
            if chronosMode == "icn" {
                if chronosSaveBank, chronosBankPath == nil { cmd += ["--save-bank", "draw_bank.pkl"] }
                cmd.add("--bank", chronosBankPath)
            }
            cmd += chronosDeviceAndModelOptions + ["--seed", String(fit.split.seed), "--out", "normalised.csv"]
            return (cmd, NormaliseRecord(engine: engine, fit: fit, modelRun: nil, samples: chronosDraws, variables: resampleList, pool: nil,
                                         chronosMethod: chronosMode, chronosEstimate: chronosMode == "icn" ? chronosEstimate : nil))
        }
        let selfFitting = engine == "dml" || engine == "crossfit"
        let fit: FitSettings; var cmd: [String]
        if selfFitting {
            guard let path = tablePath else { return nil }
            fit = fitSettings
            cmd = ["do-all", path, "--target", fit.target, "--covariates", fit.predictors.joined(separator: ",")] + fit.options
            if engine == "dml" { cmd += ["--normalise-method", "dml"] + dmlNormaliseOptions }
            else { cmd.append("--cross-fit"); if crossfitFolds != 5 { cmd += ["--cv-folds", String(crossfitFolds)] } }
        } else {
            guard let trained else { return nil }
            fit = trained.settings; cmd = ["normalise", trained.runPath, "--seed", String(trained.settings.split.seed)]
        }
        if !resamplesAllTogether { cmd += ["--resample-vars", resampleList.joined(separator: ",")] }
        if engine == "mc" { cmd += ["--method", "mc"]; if !normaliseAuto { cmd += ["--n-samples", String(samples)] } }
        else if effectiveIntegration != "auto" { cmd += ["--method", effectiveIntegration] }
        let approximate = !fit.isWorldModel && ["standard", "crossfit"].contains(engine) && ["auto", "fast"].contains(effectiveIntegration)
        let strata = approximate && normaliseStrata != 160 ? normaliseStrata : nil
        let anchors = approximate && normaliseAnchors != 24 ? normaliseAnchors : nil
        if let strata { cmd += ["--n-strata", String(strata)] }
        if let anchors { cmd += ["--n-anchors", String(anchors)] }
        if !selfFitting { cmd += normaliseAutoOptions }
        cmd += ["--out", "normalised.csv", "--run-path", "run"]
        let pool = chosenPool; cmd.add("--resample-data", pool?.path)
        return (cmd,
                NormaliseRecord(engine: engine, fit: fit, modelRun: selfFitting ? nil : trained?.runPath, samples: samples, variables: resampleList, pool: pool,
                                integration: (engine == "standard" || engine == "crossfit") && effectiveIntegration != "auto" ? effectiveIntegration : nil,
                                strata: strata, anchors: anchors))
    }

    func runNormalise() async { guard let r = normaliseRequest() else { return }; pendingNormalise = r.record; await start(r.command, label: "normalise") }

    func finetuneRequest() -> [String]? {
        guard canFinetune, let path = tablePath, let output = finetuneOutput else { return nil }
        let fit = fitSettings
        var cmd = ["finetune", path, "--target", fit.target, "--met-vars", covariateList.joined(separator: ","), "--mode", finetuneMode, "--steps", String(finetuneSteps)] + tableDateOptions
        cmd.add("--batch-size", finetuneBatchSize); cmd.add("--learning-rate", finetuneLearningRate)
        return cmd + chronosWindowOptions + chronosDeviceAndModelOptions + ["--seed", String(fit.split.seed), "--out", output]
    }
    func runFinetune() async { await runJob("finetune", finetuneRequest()) }

    func saveEstimatorParams() -> [String: JSONValue]? {
        guard let out = saveEstimatorOutput, !out.isEmpty else { return nil }
        var p: [String: JSONValue] = ["out": .string(out)]
        if let path = chronosModelPath, !path.isEmpty { p["path"] = .string(path) } else { p.put("covariates", covariateList) }
        if chronosDevice != "auto" { p["device"] = .string(chronosDevice) }
        return p
    }
    var canSaveEstimator: Bool { !(saveEstimatorOutput ?? "").isEmpty && !busy }
    func runSaveEstimator() async { await rpc("save_estimator", saveEstimatorParams()) { if let p = $0.s("path") { self.saveEstimatorNote = p; self.saveEstimatorOutput = p } } }

    func backtestRequest() -> [String]? {
        guard canBacktest, let path = tablePath else { return nil }
        var cmd = ["backtest", path, "--target", fitSettings.target] + tableDateOptions
        if !covariateList.isEmpty { cmd += ["--met-vars", covariateList.joined(separator: ",")] }
        cmd.add("--horizon", backtestHorizon); cmd.add("--stride", backtestStride)
        if backtestCalibrate { cmd += ["--calibrate", "--calibration-frac", String(backtestCalibrationFrac)] }
        if backtestPredictions { cmd += ["--predictions-out", "backtest_predictions.csv"] }
        return cmd + chronosWindowOptions + chronosDeviceAndModelOptions + ["--out", "backtest_by_lead.csv"]
    }
    var canBacktest: Bool { tablePath != nil && !fitSettings.target.isEmpty && !busy }
    func runBacktest() async { await runJob("backtest", backtestRequest()) }
    private func readBacktest(_ path: String) async { await rpc("series", ["path": .string(path)]) { if let p = SeriesPayload($0) { self.backtestPath = p.path; self.backtestByLead = p } } }
    private func readBacktestCalibration(_ path: String) async {
        await rpc("calibration", ["path": .string(path), "observed": .string("observed"), "predicted": .string("q50")]) {
            if let p = CalibrationPayload($0) { self.backtestPredictionsPath = path; self.backtestCalibration = p }
        }
    }

    private var decomposePlayerOptions: [String] {
        var o: [String] = []
        let groups = decomposeGroups.trimmedLines; if !groups.isEmpty { o += ["--groups", groups] }
        o.add("--attribution", decomposeAttribution, unless: "auto")
        if decomposeInteractions { o += ["--interactions", "--interactions-out", "interactions.csv"] }
        o.add("--n-permutations", decomposePermutations); return o
    }
    func decomposeRequest() -> [String]? {
        guard canDecompose, let path = tablePath else { return nil }
        let fit = fitSettings
        if decomposeChronos {
            return ["icn-decompose", path, "--target", fit.target, "--met-vars", covariateList.joined(separator: ","),
                    "--estimate", decomposeEstimate, "--include-diagnostics"]
                + tableDateOptions + decomposePlayerOptions + chronosWindowOptions + chronosDeviceAndModelOptions + ["--seed", String(fit.split.seed), "--out", "decomposition.csv"]
        }
        var cmd = ["decompose", path, "--target", fit.target, "--covariates", fit.predictors.joined(separator: ",")] + fit.options + ["--method", decomposeMethod]
        if decomposeNamesPlayers { cmd += decomposePlayerOptions }
        if decompositionDraws { cmd += ["--n-samples", String(samples)] }
        return cmd + ["--out", "decomposition.csv"]
    }
    func runDecompose() async { await runJob("decompose", decomposeRequest()) }

    func eventsRequest() -> [String]? {
        if eventsMethod == "jepa" {
            guard let input = tablePath, !target.isEmpty, !covariateList.isEmpty else { return nil }
            return ["events", input, "--value-col", target, "--method", "jepa", "--covariates", covariateList.joined(separator: ","),
                    "--k", String(eventsK)] + tableDateOptions + ["--min-length", String(eventsMinLength), "--seed", String(fitSettings.split.seed), "--out", "events.csv"]
        }
        guard let input = normalisedPath else { return nil }
        ensureSeriesColumn()
        var cmd = ["events", input, "--value-col", seriesColumn, "--method", eventsMethod]
        if eventsMethod == "chronos" {
            if !covariateList.isEmpty { cmd += ["--covariates", covariateList.joined(separator: ",")] }
            cmd += ["--alpha", String(eventsAlpha)]; cmd.flag("--adaptive", eventsAdaptive)
            if eventsContextLength == 0 && eventsPredictionLength == 0 { cmd += chronosWindowOptions }
            else { cmd.add("--context-length", eventsContextLength); cmd.add("--prediction-length", eventsPredictionLength) }
            cmd += chronosDeviceAndModelOptions + ["--seed", String(fitSettings.split.seed)]
        } else { cmd += ["--k", String(eventsK)] }
        return cmd + ["--min-length", String(eventsMinLength), "--direction", eventsDirection, "--out", "events.csv"]
    }
    func runEvents() async {
        guard let cmd = eventsRequest() else { return }
        if eventsMethod == "jepa", let input = tablePath { pendingEvents = PendingEvents(path: input, column: target, method: eventsMethod, k: eventsK) }
        else if let input = normalisedPath { pendingEvents = PendingEvents(path: input, column: seriesColumn, method: eventsMethod, k: eventsK) }
        await start(cmd, label: "events")
    }

    func worldModelCommand() -> [String]? {
        guard let path = tablePath, !target.isEmpty, !covariateList.isEmpty else { return nil }
        let species = worldTargets.trimmed
        var cmd = ["world-model", path, "--target", species.isEmpty ? target : species, "--met", covariateList.joined(separator: ","),
                   "--met-head", metHead, "--model-backend", worldModelBackend]
        cmd.add("--n-samples", worldModelSamples); cmd.add("--method", worldModelMethod, unless: "auto")
        cmd.flag("--met-interactions", worldModelInteractions); cmd.add("--background", worldModelBackground, unless: "none")
        cmd.flag("--unpaired", worldModelUnpaired); cmd.add("--seed", worldModelSeed)
        if worldModelBackend == "separable", metHead != "tree" { cmd += ["--model-out", "world_model.json.gz"] }
        return cmd + ["--out", "world_model.csv", "--summary", "world_model_summary.json"]
    }
    func runWorldModel() async { await runJob("world-model", worldModelCommand()) }

    func worldRolloutParams() -> [String: JSONValue]? {
        guard let model = worldModelPath, let table = tablePath else { return nil }
        let start = worldRolloutStart.trimmed, end = worldRolloutEnd.trimmed; guard !start.isEmpty, !end.isEmpty else { return nil }
        var p: [String: JSONValue] = ["model": .string(model), "path": .string(table), "start": .string(start), "end": .string(end),
                                      "disturbance_scale": .double(worldRolloutScale), "ar_carryover": .bool(worldRolloutCarryover)]
        p.put("scenario", worldRolloutScenario); p.put("met_shifts", worldRolloutShifts); p.put("species_scale", worldRolloutSpeciesScale)
        if worldRolloutBoots > 0 { p["n_boot"] = .int(worldRolloutBoots); p["block_hours"] = .int(worldRolloutBlockHours) }
        return p
    }
    func runWorldRollout() async {
        await rpc("world_rollout", worldRolloutParams()) { raw in
            self.worldRolloutPath = raw.s("path"); self.worldRolloutSummaryPath = raw.s("summary_path"); self.worldRolloutSpecies = raw.strs("species")
            self.worldRolloutSteps = raw.i("n_steps", 0); self.worldRolloutPrimary = raw.s("primary_species", "")
            self.worldRolloutMeanDiff = raw.d("mean_diff"); self.worldRolloutPct = raw.d("pct_change")
            let cert = raw["certificate"]
            self.worldRolloutCertRC = cert?.d("latent_rc_score"); self.worldRolloutCertRho = cert?.d("latent_rho_lb")
            self.worldRolloutCertReduction = cert?.d("rho_lb_reduction"); self.worldRolloutCertReliable = cert?.b("reliable", false) ?? false
            self.worldRolloutTable = raw.table(); self.worldRolloutSeries = raw.series()
        }
    }

    static let configCommands: Set<String> = [
        "do-all", "train", "normalise", "decompose", "deweather", "finetune", "icn-decompose", "benchmark",
        "normalise-ox", "normalise-regime", "normalise-path", "normalise-tracer", "simex-deweather", "impute", "backtest", "events", "world-model", "scm", "cv",
    ]
    func optionsForRun(_ command: [String]) -> [String] {
        let cfg = configPath.trimmed
        return (!cfg.isEmpty && command.first.map(Self.configCommands.contains) == true) ? command + ["--config", cfg] : command
    }
    private func runJob(_ label: String, _ command: [String]?) async { if let command { await start(command, label: label) } }
    private func start(_ command: [String], label: String) async {
        let cmd = optionsForRun(command)
        await rpc("start", ["command": .array(cmd.map { .string($0) }), "label": .string(label)]) { raw in
            self.job = JobStatus(raw["job"] ?? .null); self.clearResult(of: label); self.startPolling()
        }
    }
    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while true {
                guard let self, let id = self.job?.id, self.job?.isFinished == false else { break }
                try? await Task.sleep(for: .milliseconds(700))
                if Task.isCancelled { return }
                guard let raw = try? await self.call("job", ["id": .string(id)]), !Task.isCancelled else { break }
                self.job = JobStatus(raw)
            }
            if let self { await self.finishJob() }
        }
    }

    var currentResultPath: String? {
        switch panel {
        case .normalise, .worldModel: normalisedPath; case .decompose: decompositionPath; case .events: eventsPath
        case .rolling: rollingSeries?.path ?? multiscaleSeries?.path; case .pdp: pdpPath; case .scm: scmPath
        case .benchmark: benchmarkSeriesPath ?? benchmarkScoresPath; case .report: reportPath
        case .data: imputePath ?? screenPath; case .transport: clusterLabelsPath ?? clusterSummaryPath; default: nil
        }
    }
    func copyFile(from source: String, to destination: String) throws {
        let fm = FileManager.default; if fm.fileExists(atPath: destination) { try fm.removeItem(atPath: destination) }
        try fm.copyItem(atPath: source, toPath: destination); status = destination
    }

    private func clearResult(of label: String) {
        completed.remove(label)
        switch label {
        case "train": trained = nil; fitStatistics = []
        case "normalise", "world-model":
            series = nil; reading = ""; normalisedPath = nil; normalisation = nil; clearTrend(); clearSeparability()
            if label == "world-model" { clearWorldRollout() }
        case "decompose": decompositionSeries = nil; decompositionReading = ""; decompositionComponents = nil; decompositionInteractions = nil; decompositionInteractionsReading = ""; shownContributions = []
        case "events": eventsTable = nil; eventsReading = ""; eventScoreSeries = nil; eventScorePath = nil
        case "scm": clearSCM(); case "benchmark": benchSeries = nil; benchmarkSeriesPath = nil
        case "benchmark-score": benchmarkScores = nil; benchmarkScoresPath = nil; case "cv": cvScores = nil; cvReading = ""
        case "invert": inversionText = ""; case "cluster": clearClusters(); case "screen": clearScreen(); case "lag": clearLag()
        case "impute": clearImpute(); case "backtest": clearBacktest(); case "figure": figurePath = nil; figureReport = ""; case "report": reportPath = nil
        default: break
        }
    }

    private func finishJob() async {
        guard let job, job.isFinished else { return }
        if job.state == "done" { await adopt(job); autosaveSession() }
        JobNotice.callBack("\(job.label) · \(job.state)"); await refreshJobs()
    }

    private func adopt(_ job: JobStatus) async {
        func file(_ suffix: String) -> String? { job.files.first { $0.hasSuffix(suffix) } }
        switch job.label {
        case "train":
            guard let fit = pendingFit, fit.table == tablePath, let run = file(".joblib") else { return }
            trained = TrainedModel(runPath: run, settings: fit, tableRevision: pendingRevision); latestRun = run; latestResultRun = nil
            if let p = file("/model_statistics.csv") { runStatisticsPath = p; await readStatistics(p) }
        case "normalise":
            guard var rec = pendingNormalise, rec.fit.table == tablePath else { return }
            if let p = file("/normalised.csv") { await readResult(p) }
            if let run = file(".joblib") { latestResultRun = run; if rec.engine != "dml" { latestRun = run } }
            if let meta = file(".meta.json"), let data = FileManager.default.contents(atPath: meta), let md = try? JSONDecoder().decode(JSONValue.self, from: data) { rec.pool?.adopt(archive: md) }
            normalisation = rec
        case "world-model":
            worldModelPath = file("/world_model.json.gz"); if let p = file("/world_model.csv") ?? job.outputPath { await readResult(p) }
        case "decompose": if let p = job.outputPath { decompositionPath = p; await readDecomposition(p) }
        case "events":
            if let p = job.outputPath { eventsPath = p; await readEvents(p); if let pend = pendingEvents { pendingEvents = nil; await readEventScores(pend, eventsPath: p) } }
        case "scm": if let p = job.outputPath { await readSCM(p) }
        case "benchmark": let p = job.folder + "/benchmark/benchmark.csv"; benchmarkSeriesPath = p; benchSeries = await readSeries(p)
        case "benchmark-score": let p = job.folder + "/benchmark/scores.json"; benchmarkScoresPath = p; await readScores(p)
        case "cv": if let p = file("/cv_scores.csv") { await readCV(p) }
        case "invert": await readInversion(job.folder + "/inversion/summary.json")
        case "cluster": await readClusters(summary: job.folder + "/clusters/cluster_summary.csv", centroids: job.folder + "/clusters/cluster_centroids.csv")
        case "report": reportPath = file("." + reportFormat) ?? file(".html") ?? file(".md")
        case "finetune": if let o = finetuneOutput { chronosModelPath = o }
        case "impute":
            if let p = job.outputPath ?? file("/imputed.csv") { await readImputeSeries(p) }
            if let filled = Self.filledCount(in: job.tail) { imputeFilled = filled }
        case "backtest":
            if let p = job.outputPath ?? file("/backtest_by_lead.csv") { await readBacktest(p) }
            if let p = file("/backtest_predictions.csv") { await readBacktestCalibration(p) } else { backtestPredictionsPath = nil; backtestCalibration = nil }
            if let line = job.tail.split(separator: "\n").last(where: { $0.contains("[backtest] CRPS=") }) { backtestSummary = String(line) }
        case "screen": await readScreen(summary: job.folder + "/screen/summary.json", cleaned: job.folder + "/screen/cleaned.csv")
        case "lag": await readLag(summary: job.folder + "/lag/summary.json", acf: job.folder + "/lag/acf.csv", pacf: job.folder + "/lag/pacf.csv", ccf: file("/lag/ccf.csv"))
        case "figure": figurePath = file("." + figureFormat) ?? job.outputPath; figureReport = job.tail.split(separator: "\n").filter { $0.contains("[figure]") }.joined(separator: "\n")
        default: if let p = job.outputPath { await readResult(p) }
        }
        completed.insert(job.label)
    }

    // MARK: - Working table

    func applyExclusions() async {
        guard let source = sourcePath else { return }
        await rpc("curate", ["path": .string(source), "exclude": .array(exclusionLines.map { .string($0) })]) {
            self.adoptCurated($0, source: source); await self.refreshWorkingTable()
        }
    }
    func clearExclusions() async { exclusionText = ""; await applyExclusions() }

    private func adoptMergedTable(_ merged: String, added: [String], reapplyExclusions: Bool) async throws {
        sourcePath = merged; tablePath = merged; tableRevision += 1; resetResults()
        for name in added where !AppModel.calendarVariables.contains(name) && name != target { covariates.insert(name) }
        if reapplyExclusions, !exclusionLines.isEmpty {
            adoptCurated(try await call("curate", ["path": .string(merged), "exclude": .array(exclusionLines.map { .string($0) })]), source: merged)
        }
        await refreshWorkingTable()
    }
    func attachMet(path: String) async {
        guard let source = sourcePath else { return }
        await rpc("attach_met", ["base": .string(source), "met": .string(path)]) { raw in
            guard let merged = raw.s("path") else { return }
            self.metAttachment = MetAttachment(raw); try await self.adoptMergedTable(merged, added: raw.strs("added"), reapplyExclusions: true)
        }
    }
    func joinTrajectoryFeatures(path: String) async {
        guard let source = sourcePath else { return }
        let dateCol = table?.fields.first(where: { $0.role == "time" })?.name ?? "date"
        await rpc("trajectory_join", ["base": .string(source), "features": .string(path), "date_col": .string(dateCol)]) { raw in
            guard let merged = raw.s("path") else { return }
            self.trajectoryJoin = TrajectoryJoin(raw); try await self.adoptMergedTable(merged, added: raw.strs("added"), reapplyExclusions: true)
        }
    }
    private var exclusionLines: [String] { exclusionText.split(whereSeparator: \.isNewline).map(String.init) }
    var exclusionLinesAreEmpty: Bool { exclusionText.split(whereSeparator: \.isNewline).allSatisfy { $0.trimmingCharacters(in: .whitespaces).isEmpty || $0.hasPrefix("#") } }

    private func adoptCurated(_ raw: JSONValue, source: String) {
        let path = raw.s("path", source), left = raw.i("left_out", 0)
        if path != tablePath || left != rowsLeftOut { tableRevision += 1 }
        tablePath = path; rowsLeftOut = left; exclusionSpans = raw.list("spans", ExclusionSpan.init)
        let lines = raw.strs("lines"); if !lines.isEmpty { exclusionText = lines.joined(separator: "\n") }
    }
    private func refreshWorkingTable() async {
        guard let path = tablePath else { return }
        if let raw = try? await call("load", ["path": .string(path)]) { table = TableSummary(raw) }
        if let r = try? await call("inspect", ["path": .string(path)]) { tableReading = r.s("text", tableReading) }
        ensurePolarColumns(); ensureCycleColumn(); await loadCycles(); await loadStats()
    }

    // MARK: - Walk-forward validation & results

    var cvR2: [Double] { (cvScores?.columns["R2"] ?? []).compactMap { $0 } }
    var cvMedianR2: Double? { let v = cvR2.sorted(); guard !v.isEmpty else { return nil }; let m = v.count / 2; return v.count % 2 == 0 ? (v[m - 1] + v[m]) / 2 : v[m] }
    var cvHoldoutR2: Double? { statistic("testing")?.r2 }
    var cvFlattersModel: Bool { guard let m = cvMedianR2, let h = cvHoldoutR2 else { return false }; return h - m > 0.1 }

    func runCV() async {
        guard canFit, let path = tablePath, !usesWorldModel else { return }
        let fit = fitSettings
        await start(["cv", path, "--target", fit.target, "--covariates", fit.predictors.joined(separator: ",")] + fit.cvOptions
            + ["--n-splits", String(cvFolds), "--gap", String(cvGap), "--out", "cv_scores.csv"], label: "cv")
    }
    private func readReading(_ path: String, kind: String, extra: [String: JSONValue] = [:]) async throws -> String {
        var p = extra; p["path"] = .string(path); p["kind"] = .string(kind)
        return (try await call("readings", p)).s("text", "")
    }
    private func readCV(_ path: String) async {
        await perform { self.cvScores = SeriesPayload(try await self.call("series", ["path": .string(path)])); self.cvReading = try await self.readReading(path, kind: "cv") }
    }
    func readStatistics(_ path: String) async {
        await rpc("load", ["path": .string(path)]) { self.fitStatistics = TableSummary($0)?.preview.compactMap(FitStatistic.init) ?? [] }
    }
    func readResult(_ path: String) async {
        await perform {
            self.series = SeriesPayload(try await self.call("series", ["path": .string(path)]))
            if path != self.normalisedPath { self.normalisation = nil }
            self.normalisedPath = path; self.ensureSeriesColumn()
            self.reading = try await self.readReading(path, kind: path.hasSuffix("world_model.csv") ? "world_model" : "normalised")
        }
    }
    private func readSeries(_ path: String) async -> SeriesPayload? {
        var payload: SeriesPayload?; await perform { payload = SeriesPayload(try await self.call("series", ["path": .string(path)])) }; return payload
    }
    func readSCM(_ path: String) async {
        await perform {
            self.scmPath = path; self.scmSeries = SeriesPayload(try await self.call("series", ["path": .string(path)])); self.scmReadingText = ""
            let cut = self.cutoff.trimmed
            if !cut.isEmpty { self.scmReadingText = try await self.readReading(path, kind: "scm", extra: ["cutoff": .string(cut)]) }
        }
    }
    func readDecomposition(_ path: String) async {
        await perform {
            self.decompositionPath = path; self.decompositionSeries = SeriesPayload(try await self.call("series", ["path": .string(path)]))
            let parts = ComponentPayload(try await self.call("components", ["path": .string(path)]))
            self.decompositionComponents = parts; self.shownContributions = parts?.defaultSelection ?? []
            self.decompositionReading = try await self.readReading(path, kind: "decomposition")
            let explicit = ((path as NSString).deletingLastPathComponent as NSString).appendingPathComponent("interactions.csv")
            let summary = FileManager.default.fileExists(atPath: explicit) ? explicit : (path as NSString).deletingPathExtension + "_interactions.csv"
            self.decompositionInteractions = nil; self.decompositionInteractionsReading = ""; self.decompositionInteractionsPath = nil
            if FileManager.default.fileExists(atPath: summary) {
                self.decompositionInteractionsPath = summary; self.decompositionInteractions = TableSummary(try await self.call("load", ["path": .string(summary)]))
                self.decompositionInteractionsReading = try await self.readReading(summary, kind: "shapley_interactions")
            }
        }
    }
    func readEvents(_ path: String) async {
        await perform {
            self.eventsPath = path; self.eventsTable = TableSummary(try await self.call("load", ["path": .string(path)]))
            self.eventsReading = try await self.readReading(path, kind: "events")
        }
    }
    private func readEventScores(_ pending: PendingEvents, eventsPath: String) async {
        if pending.method == "jepa" {
            let p = (eventsPath as NSString).deletingPathExtension + "_scores.csv"
            if FileManager.default.fileExists(atPath: p) { await readEventScoreSeries(p) }; return
        }
        guard pending.method != "chronos" else { return }
        await rpc("anomaly_scores", ["path": .string(pending.path), "column": .string(pending.column), "method": .string(pending.method), "threshold": .double(pending.k)]) {
            self.eventScorePath = $0.s("path"); self.eventScoreSeries = $0.series()
        }
    }
    private func readEventScoreSeries(_ path: String) async {
        await rpc("series", ["path": .string(path)]) { self.eventScorePath = path; self.eventScoreSeries = SeriesPayload($0) }
    }

    // MARK: - Trend, multiscale, separability, audits & feature transforms

    func trendParams() -> [String: JSONValue]? {
        guard let series else { return nil }
        var p: [String: JSONValue] = ["path": .string(series.path), "column": .string(seriesColumn), "n_bootstrap": .int(trendBootstrap),
                                      "aggregate": .string(trendAggregate), "bootstrap_scheme": .string(trendScheme), "estimator": .string(trendEstimator)]
        // "auto": the library reads the cycle off the record's step, as the Qt app does.
        if let period = Int(trendSeasonal) { p["seasonal_period"] = .int(period) } else if trendSeasonal == "auto" { p["seasonal_period"] = .string("auto") }
        p.put("block_length", trendBlock); p.put("seed", trendSeed); return p
    }
    func trendBreakParams(_ path: String) -> [String: JSONValue] {
        var p: [String: JSONValue] = ["path": .string(path), "column": .string(seriesColumn), "max_segments": .int(trendSegments), "n_bootstrap": .int(trendBootstrap)]
        p.put("seed", trendSeed); return p
    }
    func runTrend() async {
        guard let series else { return }; ensureSeriesColumn()
        if trendSegments > 1 { await runTrendBreaks(series.path); return }
        await rpc("trend", trendParams()) { raw in
            self.trendText = raw.s("text", ""); self.trendResult = TrendNumbers(raw, column: self.seriesColumn)
            self.trendBreaks = []; self.trendBreaksP = nil; self.trendBreaksSignificant = false; self.trendBreakAt = ""; self.completed.insert("trend")
        }
    }
    private func runTrendBreaks(_ path: String) async {
        await rpc("trend_breaks", trendBreakParams(path)) { raw in
            self.trendText = raw.s("text", ""); self.trendResult = nil; self.trendBreaks = raw.list("segments", TrendSegment.init)
            self.trendBreaksP = raw.d("p_value"); self.trendBreaksSignificant = raw.b("significant", false)
            self.trendBreakAt = raw.s("best_break", ""); self.completed.insert("trend")
        }
    }

    func runMultiscale() async {
        guard let run = runArchive, let result = normalisedPath else { return }
        var p: [String: JSONValue] = ["run": .string(run), "result": .string(result), "fast_days": .int(multiscaleFastDays),
                                      "meso_days": .int(multiscaleMesoDays), "slow_days": .int(multiscaleSlowDays), "n_samples": .int(multiscaleSamples)]
        if !resamplesAllTogether { p["variables"] = .array(resampleList.map { .string($0) }) }
        await rpc("multiscale", p) { raw in
            self.multiscaleSeries = raw.series(); self.multiscaleBands = raw.list("bands", MultiscaleBand.init)
            self.multiscaleNotes = raw.strs("notes"); self.multiscaleDominant = raw.s("dominant"); self.completed.insert("multiscale")
        }
    }
    var separabilityRun: String? {
        (normalisation.map { ["ox", "regime"].contains($0.engine) } == true) ? runArchive : (runArchive ?? normalisation?.modelRun ?? trained?.runPath)
    }
    func diagnoseParams() -> [String: JSONValue]? {
        guard let run = separabilityRun, let result = normalisedPath else { return nil }
        var p: [String: JSONValue] = ["run": .string(run), "result": .string(result), "met_cols": .array(covariateList.map { .string($0) }), "no_nonlinear": .bool(!separabilityNonlinear)]
        p.put("seed", separabilitySeed); return p
    }
    func runDiagnose() async {
        await rpc("diagnose", diagnoseParams()) { raw in
            self.separabilityText = raw.s("text", ""); self.separabilityRows = raw.list("summary", DiagnosticRow.init)
            self.separabilityWarnings = raw.strs("warnings"); self.separabilityMrf = raw.d("mrf_linear"); self.completed.insert("diagnose")
        }
    }
    func auditMediationParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty,
              let tempCol = numericColumns.first(where: { ["t2m", "temp", "air_temp", "temperature"].contains($0.lowercased()) }) else { return nil }
        var p: [String: JSONValue] = ["path": .string(path), "target": .string(fitSettings.target), "temp_col": .string(tempCol), "log_transform": .bool(true)]
        p.put("dispersion_vars", covariateList.filter { $0 != tempCol && $0 != fitSettings.target }); return p
    }
    func runAuditMediation() async {
        await rpc("audit_mediation", auditMediationParams()) {
            self.mediationAuditText = $0.s("text", ""); self.mediationAuditRisk = $0.s("risk", ""); self.mediationAuditWarnings = $0.strs("warnings")
        }
    }
    func auditEIVParams() -> [String: JSONValue]? {
        guard let result = normalisedPath else { return nil }
        var p: [String: JSONValue] = ["result": .string(result)]; p.put("met_path", tablePath); return p
    }
    func runAuditEIV() async {
        await rpc("audit_eiv", auditEIVParams()) { self.eivAuditText = $0.s("text", ""); self.eivAuditSeverity = $0.s("severity", ""); self.eivAuditWarnings = $0.strs("warnings") }
    }

    private func runColumnAugment(_ method: String, _ params: [String: JSONValue]?, setSummary: @escaping @MainActor (String) -> Void) async {
        await rpc(method, params) { raw in
            let text = raw.s("text", ""); setSummary(text)
            guard let merged = raw.s("path") else { return }
            let outCol = raw.s("output_col")
            try await self.adoptMergedTable(merged, added: outCol.map { $0.isEmpty ? [] : [$0] } ?? [], reapplyExclusions: false)
            setSummary(text)
        }
    }
    func calibrateMetParams() -> [String: JSONValue]? {
        guard let source = sourcePath, !calMetColumn.isEmpty, !calRefColumn.isEmpty, calMetColumn != calRefColumn else { return nil }
        let cond = numericColumns.filter { $0 != calMetColumn && $0 != calRefColumn && $0 != fitSettings.target }
        return ["path": .string(source), "met_col": .string(calMetColumn), "reference_col": .string(calRefColumn),
                "conditioning_cols": .array(Array(cond.prefix(8)).map { .string($0) }), "log_positive": .bool(calLogPositive), "replace": .bool(calReplace)]
    }
    func runCalibrateMet() async { await runColumnAugment("calibrate_met", calibrateMetParams()) { self.calSummaryText = $0 } }

    func fuseBlhParams() -> [String: JSONValue]? {
        guard let source = sourcePath, !fuseBlhColumn.isEmpty else { return nil }
        var p: [String: JSONValue] = ["path": .string(source), "blh_col": .string(fuseBlhColumn), "kalman_tau_hours": .double(max(0.5, fuseKalmanTau)), "replace": .bool(fuseReplace)]
        p.put("ws_col", fuseWsColumn); p.put("temp_col", fuseTempColumn); return p
    }
    func runFuseBlh() async { await runColumnAugment("fuse_blh", fuseBlhParams()) { self.fuseSummaryText = $0 } }

    func metFeaturesParams(includeMemory: Bool, includeStability: Bool = false) -> [String: JSONValue]? {
        guard let source = sourcePath else { return nil }
        var p: [String: JSONValue] = ["path": .string(source), "include_memory": .bool(includeMemory)]
        if includeStability { p["include_stability"] = .bool(true) }
        p.put("group_col", metFeatureGroup)
        if metFeatureTau > 0, metFeatureTau != 12.0 { p["residence_tau_hours"] = .double(metFeatureTau) }
        if metFeatureTempUnit != "auto" { p["temp_unit"] = .string(metFeatureTempUnit) }
        return p
    }
    func runMetFeatures(includeMemory: Bool, includeStability: Bool = false) async {
        await rpc("met_features", metFeaturesParams(includeMemory: includeMemory, includeStability: includeStability)) { raw in
            guard let merged = raw.s("path") else { return }
            let addition = FeatureAddition(raw)
            try await self.adoptMergedTable(merged, added: raw.strs("added"), reapplyExclusions: true)
            self.featureAddition = addition
        }
    }

    // MARK: - Impute, screen, lag & jobs

    var canImpute: Bool { tablePath != nil && !imputeColumn.isEmpty && !busy }
    func imputeRequest() -> [String]? {
        guard canImpute, let path = tablePath else { return nil }
        var cmd = ["impute", path, "--target", imputeColumn, "--direction", imputeDirection] + tableDateOptions
        if imputeUseMet, !covariateList.isEmpty { cmd += ["--met-vars", covariateList.joined(separator: ",")] }
        cmd.add("--max-gap", imputeMaxGap); cmd.add("--quantiles", imputeQuantiles); cmd.flag("--calibrate", imputeCalibrate)
        return cmd + chronosWindowOptions + chronosDeviceAndModelOptions + ["--out", "imputed.csv"]
    }
    func runImpute() async { await runJob("impute", imputeRequest()) }
    private func readImputeSeries(_ path: String) async {
        await rpc("series", ["path": .string(path)]) { raw in
            guard let p = SeriesPayload(raw) else { return }
            self.imputePath = p.path; self.imputeSeries = p; self.imputeFilled = p.columns["is_imputed"]?.compactMap { $0 }.filter { $0 > 0.5 }.count ?? 0
        }
    }
    private static func filledCount(in tail: String) -> Int? { tail.range(of: #"filled [\d,]+ rows"#, options: .regularExpression).flatMap { Int(tail[$0].filter(\.isNumber)) } }

    var canScreen: Bool { tablePath != nil && !target.isEmpty && !busy }
    func screenRequest() -> [String]? {
        guard canScreen, let path = tablePath else { return nil }
        var cmd = ["screen-aq", path, "--target", target, "--negative-action", screenNegative] + tableDateOptions
        cmd.add("--max-value", screenMaxValue); cmd.add("--min-value", screenMinValue, nonZero: true)
        let bounds = screenBounds.trimmedLines; if !bounds.isEmpty { cmd += ["--bounds", bounds] }
        cmd += screenFlatline > 0 ? ["--flatline-window", String(screenFlatline)] : ["--no-flatline"]
        cmd.add("--iqr-multiplier", screenIQRRule); cmd.flag("--met-bounds", screenMetBounds); cmd.add("--group-col", screenGroup)
        return cmd + ["--out", "screen"]
    }
    func runScreen() async { await runJob("screen", screenRequest()) }
    private func readScreen(summary: String, cleaned: String) async {
        await perform {
            self.screenSummary = ScreenSummary(try await self.call("json", ["path": .string(summary)]))
            self.screenPath = cleaned; self.screenReading = try await self.readReading(cleaned, kind: "data")
        }
    }

    var canLag: Bool { tablePath != nil && !target.isEmpty && !busy }
    func lagRequest() -> [String]? {
        guard canLag, let path = tablePath else { return nil }
        var cmd = ["lag", path, "--target", target, "--max-lag", String(lagMaxLag)] + tableDateOptions
        cmd.add("--driver", lagDriver); cmd.append(lagPrewhiten ? "--prewhiten" : "--no-prewhiten")
        if lagMaxAR != 24 { cmd += ["--max-ar", String(lagMaxAR)] }
        if lagAlpha != 0.05 { cmd += ["--alpha", String(lagAlpha)] }
        cmd.add("--freq", lagFreq); return cmd + ["--out", "lag"]
    }
    func runLag() async { await runJob("lag", lagRequest()) }
    private func readLag(summary: String, acf: String, pacf: String, ccf: String?) async {
        await perform {
            self.lagSummary = LagSummary(try await self.call("json", ["path": .string(summary)])); self.lagSummaryPath = summary
            self.lagACF = LagPoint.decode(try await self.call("series", ["path": .string(acf)]))
            self.lagPACF = LagPoint.decode(try await self.call("series", ["path": .string(pacf)]))
            self.lagCCF = ccf != nil ? LagPoint.decode(try await self.call("series", ["path": .string(ccf!)])) : []
        }
    }

    func refreshJobs() async { guard client != nil, let raw = try? await call("jobs") else { return }; jobs = raw.arrayValue?.compactMap(JobStatus.init) ?? [] }
    func cancelJob() async { guard let id = job?.id, let raw = try? await call("cancel", ["id": .string(id)]) else { return }; job = JobStatus(raw) }
    func saveScript(to path: String) async { await rpc("script", ["path": .string(path)]) { self.scriptPath = $0.s("path", path); self.scriptCount = $0.i("commands", 0) } }

    // MARK: - Assistant

    var isConnected: Bool { info != nil && client != nil }

    func loadAssistantProviders() async {
        guard client != nil, let raw = try? await call("assistant_providers") else { return }
        var listed = raw.list("providers", AssistantProvider.init)
        for agent in raw.arr("agents") {
            guard let o = agent.objectValue, let id = o.s("id") else { continue }
            listed.append(AssistantProvider(id: "cli:" + id, label: o.s("label", id) + " (CLI)", kind: "cli",
                                            models: o.arr("models").compactMap(AssistantModel.init), keySet: true, installed: o.b("installed", false)))
        }
        assistantProviders = listed; guard assistantProviderId.isEmpty else { return }
        func score(_ p: AssistantProvider) -> Int { switch p.kind { case "hpc": p.models.isEmpty ? 4 : 6; case "local": p.models.isEmpty ? 2 : 5; case "cli": p.installed ? 3 : 0; default: p.keySet ? 3 : 1 } }
        if let best = assistantProviders.max(by: { score($0) < score($1) }) { selectProvider(best.id) }
    }
    var assistantProviderModels: [AssistantModel] { assistantCatalogue.isEmpty ? (assistantProviders.first { $0.id == assistantProviderId }?.models ?? []) : assistantCatalogue }
    func loadAssistantModels(refresh: Bool = false) async {
        guard client != nil, !assistantProviderId.isEmpty else { return }
        assistantReadingModels = true; defer { assistantReadingModels = false }
        var p: [String: JSONValue] = ["provider": .string(assistantProviderId)]
        p.put("base_url", assistantBaseURL); p.put("api_key", assistantKey); if refresh { p["refresh"] = .bool(true) }
        guard let raw = try? await call("assistant_models", p) else { return }
        assistantCatalogue = raw.list("models", AssistantModel.init); assistantCatalogueError = raw.s("error", "")
        if !assistantCatalogue.contains(where: { $0.name == assistantModel }),
           let first = assistantCatalogue.first(where: { $0.name.hasPrefix(assistantProviderId) }) ?? assistantCatalogue.first {
            assistantModel = first.name; assistantConfigured = true; assistantEffort = "auto"
        }
    }
    var assistantEfforts: [String] { ["auto"] + (assistantProviderModels.first { $0.name == assistantModel }?.efforts ?? []) }
    func selectProvider(_ id: String) {
        assistantProviderId = id; assistantEffort = "auto"; assistantCatalogue = []; assistantCatalogueError = ""
        if let first = assistantProviders.first(where: { $0.id == id })?.models.first { assistantModel = first.name; assistantConfigured = true }
        else { assistantModel = assistantModel.hasPrefix(id + ":") ? assistantModel : id + ":"; assistantConfigured = false }
    }
    func loadAssistantInfo() async {
        guard client != nil, let raw = try? await call("assistant_info") else { return }
        if assistantModel.isEmpty { assistantModel = raw.s("model", "") }; assistantConfigured = !assistantModel.isEmpty
    }
    func newChat() { messages.removeAll(); draft = "" }
    func sendMessage() async {
        let q = draft.trimmedLines; guard !q.isEmpty, !assistantSending else { return }
        draft = ""; messages.append(ChatMessage(role: .user, text: q))
        var answer = ChatMessage(role: .assistant, text: ""); let aid = answer.id; messages.append(answer)
        assistantSending = true; defer { assistantSending = false }
        do {
            var p: [String: JSONValue] = ["question": .string(q), "stream": .int(Int.random(in: 1...1_000_000))]
            p.put("model", assistantModel); if assistantEffort != "auto" { p["effort"] = .string(assistantEffort) }
            p.put("data_path", tablePath); p.put("results_path", runArchive); p.put("key", assistantKey); p.put("base_url", assistantBaseURL)
            let raw = try await call("ask_stream", p) { ev in Task { @MainActor in await self.apply(event: ev, to: aid) } }
            if let note = raw.s("note"), !note.isEmpty { setText(note, of: aid, steps: ["no model"]); return }
            let text = raw.s("text", ""); answer.text = text.isEmpty ? "…" : text
            if let i = messages.firstIndex(where: { $0.id == aid }) { messages[i] = answer }
            assistantProviders = assistantProviders
        } catch { setText(error.localizedDescription, of: aid, steps: ["failed"], failed: true) }
    }
    private func apply(event: JSONValue, to id: UUID) async {
        guard let o = event.objectValue else { return }
        switch o.s("type") {
        case "tool": let n = o.s("name", "tool"); appendStep(o.s("error", "").isEmpty ? n : "\(n) ✗", to: id)
        case "model":
            if let t = o.s("text"), !t.isEmpty { setText(t, of: id) }
            for c in o.arr("calls") { if let n = c.s("name") { appendStep(n, to: id) } }
        default: break
        }
    }
    private func appendStep(_ step: String, to id: UUID) { if let i = messages.firstIndex(where: { $0.id == id }), messages[i].steps.last != step { messages[i].steps.append(step) } }
    private func setText(_ text: String, of id: UUID, steps: [String] = [], failed: Bool = false) {
        if let i = messages.firstIndex(where: { $0.id == id }) { messages[i].text = text; messages[i].failed = failed; if !steps.isEmpty { messages[i].steps = steps } }
    }
    func stopAssistant() { Task { try? await client?.writeOnly("ask_stop") } }
    func askAssistant(_ prompt: String) {
        let clean = prompt.trimmedLines; guard !clean.isEmpty else { return }
        showAssistant = true; assistantChat.draft = clean; assistantChat.composerFocusRequest &+= 1
    }

    func contextualAssistantPrompt() -> String {
        switch panel ?? .overview {
        case .overview: language.text("Summarize what this workspace currently holds: the table, the model, the latest fit and results.", "总结当前工作区的状态：表格、模型、最近的拟合与结果。")
        case .data, .dataStudio: language.text("Inspect this dataset: coverage, gaps, variable roles, and which variables look like useful targets and predictors.", "检查当前数据集：覆盖范围、缺失、变量角色，以及哪些变量适合作为目标与预测变量。")
        case .model: language.text("Propose a target and predictor set for this table, then train it and read the fit.", "为当前表格推荐目标与预测变量组合，然后训练并解读拟合结果。")
        case .normalise: language.text("Normalise the record with the current model and summarize the result.", "用当前模型归一化整段记录并总结结果。")
        case .decompose: language.text("Decompose the emission signal and summarize its components and trend.", "分解排放信号，并总结各分量与趋势。")
        case .trend: language.text("Read the trend panel and say which changes are real against the record's noise.", "解读趋势面板，并说明哪些变化在记录噪声之上是真实的。")
        case .events: language.text("Inspect the event search and summarize the events it found.", "检查事件搜索，并总结找到的事件。")
        case .worldModel: language.text("Read the world model and summarize the future covariates it supplies.", "解读世界模型，并总结它提供的未来协变量。")
        case .rolling, .pdp, .uncertainty: language.text("Inspect this diagnostic panel and say what it shows and what would change the reading.", "检查当前诊断面板，说明它显示了什么，以及哪些因素会改变结论。")
        case .scm, .benchmark, .polar, .network, .transport: language.text("Read this panel and summarize its result for the analysis.", "解读当前面板，并总结它对本次分析的意义。")
        case .report: language.text("Draft the methods paragraph and the result summary for the report.", "为报告起草方法段落与结果摘要。")
        case .jobs: language.text("Check the jobs panel and report the state of every running or recent job.", "查看任务面板，并报告每个运行中或近期任务的进展。")
        case .methods: language.text("Draft a methods paragraph for this analysis with the settings it actually used.", "按本次分析实际使用的设置，起草方法段落。")
        case .settings: language.text("Summarize the assistant's current provider, model and what context it receives.", "总结助手当前使用的提供方、模型，以及它接收的上下文。")
        case .assistant: assistantChat.suggestedPrompt(self)
        }
    }

    // MARK: - Data Studio, transport, network, report, figure, polar, benchmarks

    func fetchMeteo() async {
        guard let lat = Double(metLat), let lon = Double(metLon), !metSite.isEmpty else { return }
        await rpc("fetch_meteo", ["sites": .array([.object(["site": .string(metSite), "lat": .double(lat), "lon": .double(lon)])]),
                                  "date_from": .string(metFrom), "date_to": .string(metTo)]) {
            if let path = $0.s("path") { await self.load(path: path); self.panel = .data }
        }
    }
    static func stationPollutantList(_ text: String) -> [String] { text.components(separatedBy: CharacterSet(charactersIn: ", \n")).map(\.trimmed).filter { !$0.isEmpty } }
    static func stationCodeList(_ text: String) -> [String] { text.components(separatedBy: CharacterSet(charactersIn: ",\n")).map(\.trimmed).filter { !$0.isEmpty } }
    func stationDateRange() -> (String, String) {
        if !stationFrom.isEmpty && !stationTo.isEmpty { return (stationFrom, stationTo) }
        let cal = Calendar(identifier: .gregorian), today = cal.startOfDay(for: Date()), end = cal.date(byAdding: .day, value: -3, to: today) ?? today
        let start = cal.date(from: DateComponents(year: cal.component(.year, from: today) - 3, month: 1, day: 1)) ?? end
        let fmt = DateFormatter(); fmt.dateFormat = "yyyy-MM-dd"; return (fmt.string(from: start), fmt.string(from: end))
    }
    func stationListParams() -> [String: JSONValue]? {
        let pols = Self.stationPollutantList(stationPollutants); guard !pols.isEmpty else { return nil }
        var p: [String: JSONValue] = ["provider": .string(stationProvider), "pollutants": .array(pols.map { .string($0) })]
        if stationProvider == "uk" { p["source"] = .string(stationSource) }
        p.put("country", stationCountry); p.put("api_key", stationKey); return p
    }
    func stationFetchParams() -> [String: JSONValue]? {
        let codes = Self.stationCodeList(stationCodes)
        guard let list = stationListPath, !codes.isEmpty, var p = stationListParams() else { return nil }
        let (from, to) = stationDateRange()
        p["stations_path"] = .string(list); p["codes"] = .string(codes.joined(separator: ",")); p["date_from"] = .string(from); p["date_to"] = .string(to); p["met"] = .string(stationMet)
        return p
    }
    func runStationList() async {
        await rpc("station_list", stationListParams()) { raw in
            let tbl = raw.table(); self.stationListPath = raw.s("path"); self.stationListTable = tbl; self.stationListRows = raw.i("rows", 0)
            if self.stationCodes.isEmpty, let first = tbl?.preview.first?["code"] { self.stationCodes = first.stringValue ?? first.intValue.map(String.init) ?? "" }
        }
    }
    func runStationFetch() async {
        await rpc("station_fetch", stationFetchParams()) { raw in
            self.stationDataPath = raw.s("path"); self.stationDataTable = raw.table(); self.stationDataRows = raw.i("rows", 0)
            self.stationDataStations = raw.i("stations", 0); self.stationDataPollutants = raw.strs("pollutants")
        }
    }

    func invertRequest() -> [String]? {
        let specs = footprintSpecs.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        guard let series = transportSeries, !specs.isEmpty else { return nil }
        var cmd = ["invert-footprints"] + specs.flatMap { ["--footprint", $0] } + ["--series", series]
        cmd.add("--date-col", invertDateCol); cmd.add("--unit-col", invertUnitCol); cmd.add("--value-col", invertValueCol); cmd.add("--region-cols", invertRegionCols)
        cmd.add("--spatial-alpha", invertSpatialAlpha, nonZero: true); cmd.add("--spatial-scale-km", invertSpatialScaleKm)
        cmd.add("--n-bootstrap", invertBootstraps); cmd.add("--seed", invertSeed); return cmd + ["--out", "inversion"]
    }
    func runInversion() async { await runJob("invert", invertRequest()) }
    func readInversion(_ summary: String) async { await rpc("inversion", ["path": .string(summary)]) { self.inversionText = $0.s("text", "") } }

    var canCluster: Bool { !clusterTdumps.trimmedLines.isEmpty && !busy }
    var clusterProblem: (String, String)? {
        clusterTdumps.trimmedLines.isEmpty ? (language.text("Choose the trajectory files", "请选择轨迹文件"),
            language.text("One HYSPLIT tdump file, or a glob over several, e.g. /data/tdump_*.", "可选择单个 HYSPLIT tdump 文件，或用通配符匹配多个，如 /data/tdump_*。")) : nil
    }
    func clusterRequest() -> [String]? {
        guard canCluster else { return nil }
        var cmd = ["cluster-trajectories", "--tdumps", clusterTdumps.trimmedLines, "--metric", clusterMetric]
        if clusterMetric == "angle", clusterUseRust { cmd += ["--backend", "rust"] }
        cmd.add("--n-clusters", clusterCount, above: 1); cmd.add("--min-hours", clusterMinHours); cmd.add("--site", clusterSite)
        cmd.add("--max-clusters", clusterMaxClusters); cmd.add("--n-points", clusterPoints); cmd.add("--z-scale", clusterZScale, nonZero: true)
        if clusterSummarise, let path = tablePath, !target.isEmpty {
            cmd += ["--series", path, "--value-col", target]; cmd.add("--tolerance", clusterTolerance); cmd.add("--date-col", clusterDateCol)
        }
        return cmd + ["--out", "clusters"]
    }
    func runClusters() async { await runJob("cluster", clusterRequest()) }
    private func readClusters(summary: String, centroids: String) async {
        await perform {
            self.clusterSummary = ClusterSummaryPayload(try await self.call("series", ["path": .string(summary)]))
            self.clusterCentroids = ClusterCentroidPayload(try await self.call("series", ["path": .string(centroids)]))
            let dir = (summary as NSString).deletingLastPathComponent
            self.clusterSummaryPath = summary; self.clusterCentroidsPath = centroids; self.clusterLabelsPath = dir + "/cluster_labels.csv"; self.clusterTSVPath = dir + "/cluster_tsv.csv"
        }
    }

    func useNetworkPanel(_ path: String) { networkPanelPath = path; networkSites = nil }
    func networkParams() -> [String: JSONValue]? {
        guard let path = networkPanelPath, !covariateList.isEmpty else { return nil }
        var p: [String: JSONValue] = ["path": .string(path), "met_cols": .array(covariateList.map { .string($0) }), "samples": .int(networkSamples), "factors": .int(networkFactors)]
        p.put("date_col", networkDateCol); p.put("unit_col", networkUnitCol); p.put("value_col", networkValueCol); return p
    }
    func runNetwork() async { await rpc("network", networkParams()) { self.networkSites = NetworkPayload($0) } }
    func embedSitesParams() -> [String: JSONValue]? {
        guard let path = networkPanelPath, embedKMin >= 2, embedKMax > embedKMin else { return nil }
        var p: [String: JSONValue] = ["path": .string(path), "k_range": .string("\(embedKMin),\(embedKMax)"),
                                      "metric": .string(embedMetric), "projection": .string(embedProjection), "seed": .int(embedSeed)]
        p.put("date_col", networkDateCol); p.put("site_col", networkUnitCol); p.put("value_col", networkValueCol); p.put("group_col", embedGroupCol); p.put("context_length", embedContextLength)
        if chronosDevice != "auto" { p["device"] = .string(chronosDevice) }; return p
    }
    func runEmbedSites() async {
        await rpc("embed_sites", embedSitesParams()) { raw in
            self.embedVectorsPath = raw.s("path"); self.embedSilhouettePath = raw.s("silhouette_path")
            self.embedProjectionPath = raw.s("projection_path"); self.embedSummaryPath = raw.s("summary_path")
            self.embedSites = raw.i("sites", 0); self.embedDims = raw.i("dims", 0); self.embedKScores = raw.i("k_scores", 0)
            self.embedContextUsed = raw.i("context_length", 0); self.embedPoints = raw.list("points", EmbedPoint.init)
            self.embedGroups = raw.strs("groups"); self.embedSilhouette = raw.series("silhouette")
        }
    }

    func useReportRun(_ path: String) { reportRun = path; reportPath = nil }
    var canEmbedFigure: Bool {
        reportFormat == "html" && (figurePath.map { !$0.isEmpty && FileManager.default.fileExists(atPath: $0) && Self.embeddableFigureSuffixes.contains(($0 as NSString).pathExtension.lowercased()) } ?? false)
    }
    func reportRequest() -> [String]? {
        guard let run = reportRun else { return nil }
        var cmd = ["report", run]; cmd.add("--title", reportTitle); cmd += ["--lang", language == .chinese ? "zh" : "en"]
        if reportEmbedFigure, canEmbedFigure, let fig = figurePath { cmd += ["--extra-image", fig] }
        return cmd + ["--out", "report." + reportFormat]
    }
    func runReport() async {
        guard let cmd = reportRequest() else { return }; await start(cmd, label: "report")
        if let w = job?.files.first(where: { $0.hasSuffix("." + reportFormat) }) { reportPath = w }
    }

    private var figureSpecs: [(kind: String, available: Bool, input: String?)] {
        [
            ("normalise", normalisedPath != nil, normalisedPath), ("decomposition", decompositionPath != nil, decompositionPath),
            ("imputation", imputePath != nil, imputePath), ("clusters", clusterCentroidsPath != nil, clusterCentroidsPath),
            ("embedding", embedVectorsPath != nil, embedVectorsPath), ("attention", attentionPath != nil, attentionPath),
            ("pdp", pdpPath != nil, pdpPath), ("chronos-pdp", chronosPDPPath != nil, chronosPDPPath),
            ("scm", scmPath != nil, scmPath), ("honest-did", scmHonestPath != nil, scmHonestPath),
            ("receptor-grid", receptorGridPath != nil, receptorGridPath), ("footprints", sourceInversionPath != nil, sourceInversionPath),
            ("world-rollout", worldRolloutPath != nil, worldRolloutPath),
            ("separability-landscape", worldModelPath != nil && tablePath != nil, tablePath),
            ("shapley", decompositionInteractionsPath != nil, decompositionInteractionsPath),
            ("scm-event-study", scmPath != nil, scmPath), ("scm-placebo", scmPlaceboPath != nil, scmPlaceboPath),
            ("scm-uncertainty", scmUncertaintyPath != nil, scmUncertaintyPath),
            ("jepa-anomalies", eventsPath != nil && eventScorePath != nil, eventScoreSource?.path),
            ("polar", tablePath != nil, tablePath), ("roses", tablePath != nil, tablePath),
            ("cycles", tablePath != nil && !cycleColumn.isEmpty, tablePath),
            ("series", tablePath != nil && !target.isEmpty, tablePath),
        ]
    }
    var availableFigureKinds: [String] { figureSpecs.filter(\.available).map(\.kind) }
    var effectiveFigureKind: String { availableFigureKinds.contains(figureKind) ? figureKind : (availableFigureKinds.first ?? "normalise") }
    private var figureInputPath: String? { figureSpecs.first { $0.kind == effectiveFigureKind }?.input }

    private var eventScoreSource: (path: String, column: String)? {
        guard let score = eventScorePath else { return nil }
        if let data = FileManager.default.contents(atPath: score + ".json"), let rec = try? JSONDecoder().decode(JSONValue.self, from: data),
           let src = rec.s("source"), let col = rec.s("column"), FileManager.default.fileExists(atPath: src) { return (src, col) }
        let col = target.trimmed; return tablePath.flatMap { col.isEmpty ? nil : ($0, col) }
    }

    var canFigure: Bool {
        guard figureInputPath != nil, !busy else { return false }
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        switch effectiveFigureKind {
        case "clusters": return clusterSummaryPath != nil
        case "scm", "scm-event-study", "scm-placebo", "scm-uncertainty": return !cutoff.trimmed.isEmpty
        case "receptor-grid": return receptorGridPath.map { exists(($0 as NSString).deletingPathExtension + ".json") } ?? true
        case "footprints": return sourceInversionPath.map { exists((($0 as NSString).deletingLastPathComponent as NSString).appendingPathComponent("source_inversion_contributions.csv")) } ?? true
        case "shapley": return decompositionInteractionsPath.map { let s = ($0 as NSString).deletingPathExtension; return exists(s + "_std_matrix.csv") && exists(s + "_mean_matrix.csv") } ?? true
        case "jepa-anomalies": guard let sc = eventScorePath, let ev = eventsPath else { return true }; return eventScoreSource != nil && exists(sc) && exists(ev)
        default: return true
        }
    }

    func figureRequest() -> [String]? {
        guard canFigure, let input = figureInputPath else { return nil }
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        var cmd = ["figure", input, "--kind", effectiveFigureKind, "--preset", figurePreset, "--format", figureFormat]
        cmd.add("--width-mm", figureWidth); cmd.add("--height-mm", figureHeight); cmd.add("--dpi", figureDPI)
        cmd.flag("--no-formulas", !figureFormulas); cmd.add("--legend-loc", figureLegendLoc)
        cmd.add("--legend-columns", figureLegendColumns); cmd.add("--legend-size", figureLegendSize)
        cmd.flag("--legend-frame", figureLegendFrame == "on"); cmd.flag("--no-legend-frame", figureLegendFrame == "off")
        cmd.add("--line-width", figureLineWidth); cmd.add("--marker-size", figureMarkerSize); cmd.add("--tick-size", figureTickSize)
        let rot = figureTickRotation.trimmed; if !rot.isEmpty, Double(rot) != nil { cmd += ["--tick-rotation", rot] }
        cmd.add("--colorbar-loc", figureColorbarLoc)
        if figureColorbarWidth > 0 && figureColorbarHeight > 0 { cmd += ["--colorbar-width-mm", String(figureColorbarWidth), "--colorbar-height-mm", String(figureColorbarHeight)] }
        cmd.add("--title", figureTitle)
        switch effectiveFigureKind {
        case "clusters": cmd.add("--summary", clusterSummaryPath); cmd.add("--labels", clusterLabelsPath); cmd.add("--tsv", clusterTSVPath); cmd.flag("--show-tsv", figureShowTSV)
        case "attention": cmd.add("--time", attentionTimePath); cmd.add("--summary", attentionSummaryPath)
        case "scm": cmd += ["--cutoff", cutoff.trimmed]
        case "receptor-grid": cmd += regionFilePaths.flatMap { ["--region-file", $0] }
        case "world-rollout": if let s = worldRolloutSummaryPath, exists(s) { cmd += ["--summary", s] }
        case "separability-landscape": cmd.add("--model", worldModelPath)
        case "shapley": if figureShapleyMean { cmd += ["--stat", "mean"] }
        default: break
        }
        if figurePanelLetters {
            cmd += ["--panel-letters", figurePanelStyle]
            let start = figurePanelStart.isEmpty ? "a" : figurePanelStart; cmd.add("--panel-start", start, unless: "a"); cmd.flag("--panel-plain", !figurePanelBold)
        }
        if ["scm-event-study", "scm-placebo", "scm-uncertainty"].contains(effectiveFigureKind) { cmd += ["--cutoff", cutoff.trimmed] }
        if effectiveFigureKind == "scm-event-study", let band = scmPlaceboPath, exists(band) { cmd += ["--band", band] }
        if effectiveFigureKind == "jepa-anomalies" { cmd.add("--score", eventScorePath); cmd.add("--events", eventsPath); cmd.add("--value-col", eventScoreSource?.column) }
        if effectiveFigureKind == "polar" || effectiveFigureKind == "roses" {
            cmd += ["--value-col", polarValue, "--wd-col", polarWindDirection, "--ws-col", polarWindSpeed]
            if effectiveFigureKind == "polar" { cmd += ["--statistic", polarStatistic] }
        }
        if effectiveFigureKind == "cycles" { cmd += ["--value-col", cycleColumn] }
        if effectiveFigureKind == "series" { cmd += ["--value-col", target] }
        if effectiveFigureKind == "honest-did" {
            cmd += ["--method", scmHonestMethodDone.isEmpty ? scmHonestMethod : scmHonestMethodDone]
            let lvl = scmHonestCIDone ?? scmHonestCI; if lvl > 0 { cmd += ["--ci-level", String(lvl)] }
            if let b = scmHonestBreakdownM, b.isFinite { cmd += ["--breakdown-m", String(b)] }
        }
        return cmd + ["--out", "figure." + figureFormat]
    }
    func runFigure() async { await runJob("figure", figureRequest()) }

    var defaultPrintFigureKind: String {
        let preferred: String? = switch panel ?? .overview {
        case .data:
            switch dataSubTab {
            case "cycles": "cycles"
            case "wind": "roses"
            case "tools": imputePath != nil ? "imputation" : "series"
            default: "series"
            }
        case .normalise: "normalise"
        case .decompose: "decomposition"
        case .events: "jepa-anomalies"
        case .worldModel: worldRolloutPath != nil ? "world-rollout" : (worldModelPath != nil ? "separability-landscape" : "normalise")
        case .pdp: pdpPath != nil ? "pdp" : (chronosPDPPath != nil ? "chronos-pdp" : (attentionPath != nil ? "attention" : nil))
        case .polar: "polar"
        case .scm: scmPath != nil ? "scm" : nil
        case .network: "embedding"
        case .transport:
            clusterCentroidsPath != nil ? "clusters"
                : (sourceInversionPath != nil ? "footprints" : (receptorGridPath != nil ? "receptor-grid" : nil))
        default: nil
        }
        if let preferred, availableFigureKinds.contains(preferred) { return preferred }
        return effectiveFigureKind
    }

    func openPrintFigure(kind: String? = nil) {
        let available = availableFigureKinds
        guard !available.isEmpty else { return }
        let chosen = kind.flatMap { available.contains($0) ? $0 : nil } ?? defaultPrintFigureKind
        figureKind = chosen
        printFigureRequest = PrintFigureRequest(kind: chosen)
    }

    func figureKindLabel(_ kind: String) -> String {
        let L = language
        switch kind {
        case "normalise": return L.text("Normalised series", "归一化序列")
        case "decomposition": return L.text("Decomposition", "分解")
        case "imputation": return L.text("Gap imputation", "缺失填补")
        case "clusters": return L.text("Air-mass clusters", "气团聚类")
        case "embedding": return L.text("Site embedding", "站点嵌入")
        case "attention": return L.text("Chronos attention", "Chronos 注意力")
        case "pdp": return L.text("Partial dependence", "偏依赖")
        case "chronos-pdp": return L.text("Chronos dependence", "Chronos 依赖")
        case "scm": return L.text("Synthetic control", "合成控制")
        case "honest-did": return L.text("HonestDiD bounds", "HonestDiD 区间")
        case "receptor-grid": return L.text("Transport source map", "传输源区地图")
        case "footprints": return L.text("Footprint inversion", "足迹反演")
        case "world-rollout": return L.text("World-model rollout", "世界模型轨迹")
        case "separability-landscape": return L.text("Separability landscape", "可分性景观")
        case "shapley": return L.text("Shapley interactions", "Shapley 交互")
        case "scm-event-study": return L.text("SCM event study", "合成控制事件研究")
        case "scm-placebo": return L.text("SCM placebo bands", "合成控制安慰剂带")
        case "scm-uncertainty": return L.text("SCM uncertainty bands", "合成控制不确定性带")
        case "jepa-anomalies": return L.text("JEPA anomaly strip", "JEPA 异常带")
        case "polar": return L.text("Polar plot", "极坐标图")
        case "roses": return L.text("Wind and pollution roses", "风玫瑰与污染玫瑰")
        case "cycles": return L.text("Cycle profiles", "周期曲线")
        case "series": return L.text("Series", "序列曲线")
        default: return kind
        }
    }

    func printFigureBaseParams(for kind: String) -> [String: JSONValue]? {
        guard let spec = figureSpecs.first(where: { $0.kind == kind }), spec.available, let input = spec.input else {
            return nil
        }
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        var p: [String: JSONValue] = ["input": .string(input), "kind": .string(kind)]
        switch kind {
        case "clusters":
            p.put("summary", clusterSummaryPath)
            p.put("labels_path", clusterLabelsPath)
            p.put("tsv", clusterTSVPath)
            if figureShowTSV { p["show_tsv"] = .bool(true) }
        case "attention":
            p.put("time", attentionTimePath)
            p.put("summary", attentionSummaryPath)
        case "scm", "scm-event-study", "scm-placebo", "scm-uncertainty":
            p.put("cutoff", cutoff.trimmed)
            if kind == "scm-event-study", let band = scmPlaceboPath, exists(band) { p["band"] = .string(band) }
        case "receptor-grid":
            p.put("region_files", regionFilePaths)
        case "world-rollout":
            if let s = worldRolloutSummaryPath, exists(s) { p["summary"] = .string(s) }
        case "separability-landscape":
            p.put("model", worldModelPath)
        case "shapley":
            if figureShapleyMean { p["stat"] = .string("mean") }
        case "jepa-anomalies":
            p.put("score", eventScorePath)
            p.put("events", eventsPath)
            p.put("value_col", eventScoreSource?.column)
        case "polar", "roses":
            p.put("value_col", polarValue)
            p.put("wd_col", polarWindDirection)
            p.put("ws_col", polarWindSpeed)
            if kind == "polar" { p.put("statistic", polarStatistic) }
        case "cycles":
            p.put("value_col", cycleColumn.isEmpty ? target : cycleColumn)
        case "series":
            let col = (panel == .data && !cycleColumn.isEmpty) ? cycleColumn : (target.isEmpty ? cycleColumn : target)
            p.put("value_col", col)
        case "honest-did":
            p.put("method", scmHonestMethodDone.isEmpty ? scmHonestMethod : scmHonestMethodDone)
            let lvl = scmHonestCIDone ?? scmHonestCI
            if lvl > 0 { p["ci_level"] = .double(lvl) }
            if let b = scmHonestBreakdownM, b.isFinite { p["breakdown_m"] = .double(b) }
        default:
            break
        }
        return p
    }

    func polarParams() -> [String: JSONValue]? {
        guard let path = tablePath else { return nil }
        return ["path": .string(path), "value_col": .string(polarValue), "wd_col": .string(polarWindDirection), "ws_col": .string(polarWindSpeed), "statistic": .string(polarStatistic)]
    }
    func runPolar() async { await rpc("polar", polarParams()) { self.polar = PolarPayload($0) } }

    func benchmarkRequest(evaluate: Bool = false) -> [String]? {
        var cmd = ["benchmark", "--family", benchFamily, "--n-days", String(benchDays)]
        if benchFamily.hasPrefix("F6") { cmd += ["--interaction-lambda", String(benchLambda)]; cmd.add("--floor-clip-quantile", benchFloorQuantile) }
        cmd.add("--event-start-day", benchEventStartDay); cmd.add("--event-duration-days", benchEventDurationDays); cmd.add("--event-reduction-pct", benchEventReductionPct)
        cmd.add("--trend-pct-per-year", benchTrendPct, nonZero: true); cmd.add("--noise-sd", benchNoiseSD); cmd.add("--seed", benchSeed)
        cmd.add("--start-date", benchStartDate); cmd.add("--freq", benchFrequency, unless: "h")
        if evaluate { guard let res = normalisedPath else { return nil }; cmd += ["--evaluate", res, "--col", seriesColumn]; cmd.flag("--shuffle-control", benchShuffle) }
        return cmd + ["--out", "benchmark"]
    }
    func runBenchmark() async { await runJob("benchmark", benchmarkRequest()) }
    func runBenchmarkScore() async { await runJob("benchmark-score", benchmarkRequest(evaluate: true)) }
    private func readScores(_ path: String) async { await rpc("json", ["path": .string(path)]) { self.benchmarkScores = BenchmarkScores($0) } }

    func worldBenchmarkParams() -> [String: JSONValue]? {
        let methods = benchWMMethods.trimmed; guard !methods.isEmpty else { return nil }
        var p: [String: JSONValue] = ["methods": .string(methods), "n_days": .int(benchWMDays), "n_samples": .int(benchWMSamples), "noise_sd": .double(benchWMNoise)]
        if benchWMKind == "sweep" { p["sweep"] = .bool(true); p.put("lambdas", benchWMLambdas) } else { p.put("families", benchWMFamilies) }
        p.put("seed", benchWMSeed); return p
    }
    func runWorldBenchmark() async {
        await rpc("world_benchmark", worldBenchmarkParams()) { raw in
            self.benchWMPath = raw.s("path"); self.benchWMSummaryPath = raw.s("summary_path"); self.benchWMTable = raw.table(); self.benchWMRows = raw.i("rows", 0)
            self.benchWMFamiliesDone = raw.strs("families"); self.benchWMMethodsDone = raw.strs("methods")
            self.benchWMSweep = raw.b("sweep", false); self.benchWMBest = raw.list("best", WorldBenchBest.init)
        }
    }

    // MARK: - Synthetic control

    func usePanel(_ path: String) async {
        panelPath = path; scmSeries = nil
        await rpc("load", ["path": .string(path)]) { raw in
            let tbl = TableSummary(raw); self.treatedUnit = ""; self.cutoff = ""
            self.status = tbl.map { "\($0.rows) rows · \($0.columns.prefix(4).joined(separator: ", "))" } ?? ""
        }
    }
    func scmRequest() -> [String]? {
        guard let panel = panelPath, !treatedUnit.isEmpty, !cutoff.isEmpty else { return nil }
        var cmd = ["scm", panel, "--treated", treatedUnit, "--cutoff", cutoff, "--backend", scmBackend]
        cmd.add("--donors", scmDonors); cmd.add("--date-col", scmDateCol); cmd.add("--unit-col", scmUnitCol); cmd.add("--outcome-col", scmOutcomeCol)
        if ["deweathered", "transport", "jepa"].contains(scmBackend) { cmd.add("--covariates", scmCovariates) }
        if scmBackend == "deweathered" { cmd.add("--resample-vars", scmResampleVars); cmd.add("--deweather-method", scmDeweatherMethod, unless: "dml") }
        if scmBackend == "transport" { cmd.add("--spillover-exposure", scmSpilloverColumn) }
        if scmBackend == "bayes", scmBayesDraws != 1000 { cmd += ["--draws", String(scmBayesDraws)] }
        if scmBackend == "chronos" { cmd.add("--model-path", chronosModelPath) }
        if scmBackend == "mlscm" {
            cmd.add("--ml-backend", scmMLBackend, unless: "flaml")
            if scmMLBudget > 0, scmMLBackend == "flaml" { cmd += ["--model-config", "{\"max_iter\": \(scmMLBudget), \"metric\": \"r2\", \"estimator_list\": [\"lgbm\"], \"task\": \"regression\"}"] }
        }
        return cmd + ["--out", "scm.csv"]
    }
    func runSCM() async { await runJob("scm", scmRequest()) }

    private func scmCheckParams() -> [String: JSONValue]? {
        guard let panel = panelPath, !treatedUnit.isEmpty, !cutoff.isEmpty else { return nil }
        var p: [String: JSONValue] = ["path": .string(panel), "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
                                      "unit_col": .string(scmUnitCol.isEmpty ? "ID" : scmUnitCol), "outcome_col": .string(scmOutcomeCol.isEmpty ? "value" : scmOutcomeCol),
                                      "treated": .string(treatedUnit), "cutoff": .string(cutoff), "backend": .string(scmBackend)]
        p.put("donors", scmDonors.csvList)
        if scmBackend == "jepa" { let met = scmCovariates.csvList; if met.isEmpty { return nil }; p["met_cols"] = .array(met.map { .string($0) }) }
        if scmBackend == "mlscm" { p["ml_backend"] = .string(scmMLBackend); if scmMLBudget > 0, scmMLBackend == "flaml" { p["ml_budget"] = .int(scmMLBudget) } }
        return p
    }
    private func scmFitBaseParams() -> [String: JSONValue]? {
        guard let fit = scmPath, !cutoff.isEmpty else { return nil }
        return ["path": .string(fit), "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol), "cutoff": .string(cutoff)]
    }
    func scmPlaceboParams() -> [String: JSONValue]? {
        guard scmBackend != "bayes", var p = scmCheckParams() else { return nil }
        p["post_agg"] = .string("mean"); p["place"] = .string(scmPlaceboPlace); p["placebo_every"] = .int(scmPlaceboEvery); p["min_pre_period"] = .int(max(scmPlaceboMinPre, 1)); return p
    }
    func scmAllParams() -> [String: JSONValue]? { scmBackend == "bayes" ? nil : scmCheckParams() }
    func scmConformalParams() -> [String: JSONValue]? {
        guard var base = scmFitBaseParams() else { return nil }
        if scmConformalRefit {
            guard scmBackend != "bayes", var p = scmCheckParams(), let panel = panelPath else { return nil }
            p["panel"] = .string(panel); p["refit"] = .bool(true); p["n_perm"] = .int(scmConformalPerm); return p
        }
        base["n_perm"] = .int(scmConformalPerm); return base
    }
    func scmEventStudyParams() -> [String: JSONValue]? { scmFitBaseParams() }
    func scmPretrendParams() -> [String: JSONValue]? { scmFitBaseParams().map { var p = $0; p["alpha"] = .double(min(max(scmPretrendAlpha, 0.001), 0.5)); return p } }
    func scmHonestParams() -> [String: JSONValue]? {
        guard var p = scmFitBaseParams() else { return nil }
        p["method"] = .string(scmHonestMethod); p["ci_level"] = .double(min(max(scmHonestCI, 0.5), 0.999)); p.put("horizon", scmHonestHorizon)
        let grid = scmHonestGrid.csvList.compactMap(Double.init); if !grid.isEmpty { p["m_grid"] = .array(grid.map { .double($0) }) }; return p
    }
    static let scmStaggeredBackends = ["ascm", "sdid", "mcnnm", "did"]
    func scmStaggeredParams() -> [String: JSONValue]? {
        let treated = scmStaggeredTreated.csvList, cutoffs = scmStaggeredCutoffs.csvList, named = cutoffs.contains { $0.contains("=") }
        guard let panel = panelPath, !treated.isEmpty, !cutoffs.isEmpty, named || cutoffs.count == treated.count else { return nil }
        var p: [String: JSONValue] = ["path": .string(panel), "date_col": .string(scmDateCol.isEmpty ? "date" : scmDateCol),
                                      "unit_col": .string(scmUnitCol.isEmpty ? "ID" : scmUnitCol), "outcome_col": .string(scmOutcomeCol.isEmpty ? "value" : scmOutcomeCol),
                                      "treated": .array(treated.map { .string($0) }), "backend": .string(scmStaggeredBackend), "include_not_yet_treated": .bool(scmStaggeredIncludeNYT)]
        if named {
            var pairs: [String: JSONValue] = [:]
            for e in cutoffs { let parts = e.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }; if parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty { pairs[parts[0]] = .string(parts[1]) } }
            p["cutoffs"] = .object(pairs)
        } else { p["cutoffs"] = .array(cutoffs.map { .string($0) }) }
        p.put("horizon", scmStaggeredHorizon); return p
    }
    func scmLooParams() -> [String: JSONValue]? { scmBackend == "bayes" ? nil : scmCheckParams() }
    func scmUncertaintyParams() -> [String: JSONValue]? {
        guard scmBackend != "bayes", var p = scmCheckParams() else { return nil }
        p["method"] = .string(scmUncertaintyMethod); p["B"] = .int(scmUncertaintyB); return p
    }
    func scmSimilarityParams() -> [String: JSONValue]? {
        guard var p = scmCheckParams() else { return nil }
        p["method"] = .string(scmSimilarityMethod)
        if scmSimilarityMethod == "jepa" { let met = scmCovariates.csvList; if met.isEmpty { return nil }; p["met_cols"] = .array(met.map { .string($0) }) }
        return p
    }
    static let scmDonutBackends: Set<String> = ["ascm", "sdid", "mcnnm", "did", "scm", "abadie", "robust", "mlscm"]
    func scmDonutParams() -> [String: JSONValue]? {
        guard Self.scmDonutBackends.contains(scmBackend), !scmLatCol.isEmpty, !scmLonCol.isEmpty, var p = scmCheckParams() else { return nil }
        let radii = scmDonutRadii.csvList.compactMap(Double.init)
        p["radii_km"] = .array((radii.isEmpty ? [0, 25, 50, 100] : radii).map { .double($0) })
        p["lat_col"] = .string(scmLatCol); p["lon_col"] = .string(scmLonCol); p["min_donors"] = .int(scmDonutMinDonors); return p
    }
    func scmScreenParams() -> [String: JSONValue]? {
        guard var p = scmCheckParams(), !scmLatCol.isEmpty, !scmLonCol.isEmpty else { return nil }
        if let v = Double(scmScreenMinKm.trimmed) { p["min_distance_km"] = .double(v) }
        if let v = Double(scmScreenMaxKm.trimmed) { p["max_distance_km"] = .double(v) }
        p.put("exclude_sectors", scmScreenSectors.csvList); p["n_sectors"] = .int(scmScreenNSectors); return p
    }
    func scmPrepareParams() -> [String: JSONValue]? {
        scmCheckParams().map { var p = $0; p["min_coverage"] = .double(scmPrepareMinCoverage); p["freq"] = .string(scmPrepareFreq.isEmpty ? "D" : scmPrepareFreq); return p }
    }
    func scmSpatialParams() -> [String: JSONValue]? {
        guard var p = scmCheckParams(), !scmLatCol.isEmpty, !scmLonCol.isEmpty else { return nil }
        p["lat_col"] = .string(scmLatCol); p["lon_col"] = .string(scmLonCol); return p
    }

    func runSCMPlacebo() async {
        await rpc("scm_placebo", scmPlaceboParams()) { r in
            self.scmPlaceboSeries = r.series(); self.scmPlaceboPath = r.s("path"); self.scmPlaceboP = r.d("p_value"); self.scmPlaceboCount = r.i("n_placebos", 0)
            let rm = r["rmspe"]; self.scmRmspeRatio = rm?.d("treated_ratio"); self.scmRmspeP = rm?.d("p_value"); self.scmRmspeRank = rm?.i("rank"); self.scmRmspeN = rm?.i("n_placebos", 0) ?? 0
        }
    }
    func runSCMAll() async {
        await rpc("scm_all", scmAllParams()) { r in
            self.scmAllTable = r.table(); self.scmAllPath = r.s("path"); self.scmAllSummaryPath = r.s("summary_path")
            self.scmAllPseudoP = r.d("pseudo_p"); self.scmAllRank = r.i("rank"); self.scmAllUnits = r.i("n_units", 0)
        }
    }
    func runSCMConformal() async {
        await rpc("scm_conformal", scmConformalParams()) { r in
            self.scmConformalATT = r.d("att"); self.scmConformalLow = r.d("low"); self.scmConformalHigh = r.d("high"); self.scmConformalP = r.d("p_value"); self.scmConformalPost = r.i("n_post", 0)
        }
    }
    func runSCMEventStudy() async {
        await rpc("scm_event_study", scmEventStudyParams()) { r in
            self.scmEventStudySeries = SeriesPayload(r); self.scmEventStudyPath = r.s("path"); self.scmEventStudyPre = r.i("n_pre", 0); self.scmEventStudyPost = r.i("n_post", 0)
        }
    }
    func runSCMPretrend() async {
        await rpc("scm_pre_trend", scmPretrendParams()) { r in
            self.scmPretrendVerdict = r.s("verdict", ""); self.scmPretrendP = r.d("p_value"); self.scmPretrendDrift = r.d("drift"); self.scmPretrendN = r.i("n_pre", 0)
        }
    }
    func runSCMHonestDiD() async {
        await rpc("scm_honest_did", scmHonestParams()) { r in
            self.scmHonestTable = r.table(); self.scmHonestPath = r.s("path"); self.scmHonestPoints = r.list("points", SCMHonestPoint.init)
            self.scmHonestATT = r.d("att"); self.scmHonestSE = r.d("se"); self.scmHonestBreakdownM = r.d("breakdown_m"); self.scmHonestBreakdownMID = r.d("breakdown_m_id")
            self.scmHonestReference = r.d("reference_scale"); self.scmHonestPre = r.i("n_pre", 0); self.scmHonestPost = r.i("n_post", 0)
            self.scmHonestMethodDone = r.s("method", ""); self.scmHonestCIDone = r.d("ci_level")
        }
    }
    func runSCMStaggered() async {
        await rpc("scm_staggered", scmStaggeredParams()) { r in
            self.scmStaggeredTable = r.table(); self.scmStaggeredPath = r.s("path"); self.scmStaggeredUnits = r.i("n_units", 0)
            self.scmStaggeredEffect = r.d("effect"); self.scmStaggeredP = r.d("p_value"); self.scmStaggeredMedian = r.d("median_effect")
            self.scmStaggeredEventsPath = r.s("events_path"); self.scmStaggeredPoints = r.list("events", StaggeredEventPoint.init)
        }
    }
    func runSCMLoo() async { await rpc("scm_loo", scmLooParams()) { self.scmLooTable = $0.table(); self.scmLooPath = $0.s("path") } }
    func runSCMUncertainty() async {
        await rpc("scm_uncertainty", scmUncertaintyParams()) { r in
            self.scmUncertaintySeries = r.series(); self.scmUncertaintyPath = r.s("path"); self.scmUncertaintyMethodDone = r.s("method", "")
            self.scmUncertaintyPct = r.d("pct_excluded"); self.scmUncertaintyATT = r.d("att"); self.scmUncertaintyPost = r.i("n_post", 0)
        }
    }
    func runSCMSimilarity() async {
        await rpc("scm_similarity", scmSimilarityParams()) { self.scmSimilarityTable = $0.table(); self.scmSimilarityPath = $0.s("path"); self.scmSimilarityUnits = $0.strs("units") }
    }
    func runSCMDONUT() async {
        await rpc("scm_donut", scmDonutParams()) { self.scmDonutTable = $0.table(); self.scmDonutPath = $0.s("path"); self.scmDonutPoints = $0.list("points", SCMDonutPoint.init) }
    }
    func runSCMSCREEN() async {
        await rpc("scm_screen", scmScreenParams()) { self.scmScreenTable = $0.table(); self.scmScreenPath = $0.s("path"); self.scmScreenKept = $0.strs("kept"); self.scmScreenDropped = $0.strs("dropped") }
    }
    func useScreenedDonors() { if !scmScreenKept.isEmpty { scmDonors = scmScreenKept.joined(separator: ", ") } }
    func runSCMPREPARE() async {
        await rpc("scm_prepare", scmPrepareParams()) { r in
            self.scmPreparedTable = r.table(); self.scmPreparedPath = r.s("path"); self.scmPreparedUnits = r.i("units", 0)
            self.scmPreparedRowsPerUnit = r.i("rows_per_unit", 0); self.scmPreparedDonorRatio = r.d("donor_ratio")
        }
    }
    func usePreparedPanel() { guard let p = scmPreparedPath else { return }; panelPath = p; scmSeries = nil }
    func useSimilarDonors() { let keep = scmSimilarityUnits.prefix(max(1, scmSimilarityKeep)); if !keep.isEmpty { scmDonors = keep.joined(separator: ", ") } }
    func runSCMSpatial() async {
        await rpc("scm_spatial", scmSpatialParams()) { r in
            self.scmSpatialTable = r.table(); self.scmSpatialPath = r.s("path"); let s = r["summary"]
            self.scmSpatialOffsetKm = s?.d("centroid_offset_km"); self.scmSpatialBearing = s?.d("centroid_bearing_deg")
            self.scmSpatialFraction = s?.d("sector_fraction"); self.scmSpatialPlaced = s?.i("n_donors_placed", 0) ?? 0; self.scmSpatialMissing = s?.i("n_donors_missing", 0) ?? 0
        }
    }

    // MARK: - Run-archive, trajectories & HYSPLIT

    func chooseRun(_ path: String) {
        runArchive = path; rollingSeries = nil; pdpCurves = []; pdpPath = nil
        chronosPDPPath = nil; chronosPDPTable = nil; chronosPDPCurves = []; chronosPDPVariablesDone = []; chronosPDPRows = 0; chronosPDPAnchorsUsed = 0
        attentionPath = nil; attentionTimePath = nil; attentionSummaryPath = nil; attentionGroupTable = nil; attentionGroups = []; attentionTimeSeries = nil
        attentionTargetShare = nil; attentionCovariateShare = nil; attentionNLayers = 0; attentionContextPatches = 0; attentionOutputPatches = 0; attentionAnchorUsed = ""
        embedVectorsPath = nil; embedSilhouettePath = nil; embedProjectionPath = nil; embedSummaryPath = nil; embedSites = 0; embedDims = 0
        embedKScores = 0; embedContextUsed = 0; embedPoints = []; embedGroups = []; embedSilhouette = nil
        uncertaintyText = ""; clearMultiscale(); status = path
    }
    func rollingParams() -> [String: JSONValue]? {
        guard let run = runArchive else { return nil }
        var p: [String: JSONValue] = ["run": .string(run), "window_days": .int(rollingWindowDays), "step_days": .int(rollingStepDays), "n_samples": .int(rollingSamples)]
        p.put("n_cores", rollingCores); return p
    }
    func runRolling() async { await rpc("rolling", rollingParams()) { self.rollingSeries = $0.series() } }

    private func physicsParams() -> [String: JSONValue] {
        var p: [String: JSONValue] = ["blh_coupled": .bool(footprintBLHCoupled), "fallback_height_m": physicsFallbackOn ? .double(physicsFallbackHeight) : .null]
        if let v = Double(physicsBLHFactor.trimmed), v > 0 { p["blh_factor"] = .double(v) }
        if let v = Double(physicsMinBLH.trimmed), v > 0 { p["min_blh_m"] = .double(v) }
        if let v = Double(footprintDecayHours.trimmed) { p["decay_hours"] = .double(v) }
        if let v = Double(footprintScavenging.trimmed) { p["scavenging_coeff"] = .double(v) }
        return p
    }
    private func horizonParams() -> [String: JSONValue] {
        physicsHorizons ? ["horizons_h": .array([[0, 12], [12, 36], [36, 72]].map { .array($0.map { .double($0) }) })] : [:]
    }
    private static func fileStem(_ path: String) -> String { URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent }
    private func regionFileParams() -> [String: JSONValue]? {
        var entries: [JSONValue] = [], sawExtras = false
        for line in trajRegionFiles.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces); if trimmed.isEmpty { continue }
            sawExtras = true
            let parts = trimmed.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            if parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty { entries.append(.object(["name": .string(parts[0]), "path": .string(parts[1])])) }
            else if parts.count == 1, !parts[0].isEmpty { entries.append(.object(["name": .string(Self.fileStem(parts[0])), "path": .string(parts[0])])) }
            else { return nil }
        }
        if !sawExtras { return (trajRegionFile.flatMap { $0.isEmpty ? nil : ["region_file": .string($0)] }) ?? [:] }
        if let r = trajRegionFile, !r.isEmpty { entries.insert(.object(["name": .string(Self.fileStem(r)), "path": .string(r)]), at: 0) }
        return entries.isEmpty ? [:] : ["region_files": .array(entries)]
    }
    private var regionFilePaths: [String] {
        var paths: [String] = []
        if let r = trajRegionFile, !r.isEmpty, FileManager.default.fileExists(atPath: r) { paths.append(r) }
        for line in trajRegionFiles.split(whereSeparator: \.isNewline) {
            let t = line.trimmingCharacters(in: .whitespaces); guard !t.isEmpty else { continue }
            let parts = t.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            let path = parts.count == 2 && !parts[1].isEmpty ? parts[1] : (parts.count == 1 ? parts[0] : "")
            if !path.isEmpty, FileManager.default.fileExists(atPath: path) { paths.append(path) }
        }
        return paths
    }

    func trajectoryFeaturesParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmed; guard !tdumps.isEmpty, let regions = regionFileParams() else { return nil }
        var p: [String: JSONValue] = ["tdumps": .string(tdumps), "prefix": .string(trajPrefix.isEmpty ? "traj_" : trajPrefix), "physics": .bool(trajPhysics)]
        if trajMinHours > 0 { p["min_hours"] = .double(Double(trajMinHours)) }
        p.merge(regions) { _, n in n }; p.merge(physicsParams()) { _, n in n }; p.merge(horizonParams()) { _, n in n }; return p
    }
    func footprintMatrixParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmed; guard !tdumps.isEmpty, let regions = regionFileParams(), !regions.isEmpty else { return nil }
        var p: [String: JSONValue] = ["tdumps": .string(tdumps)]
        if trajMinHours > 0 { p["min_hours"] = .double(Double(trajMinHours)) }
        p.merge(regions) { _, n in n }; p.merge(physicsParams()) { _, n in n }; return p
    }
    func sourceInversionParams() -> [String: JSONValue]? {
        guard let matrix = inversionMatrix, !matrix.isEmpty, let series = inversionSeries, !series.isEmpty else { return nil }
        var p: [String: JSONValue] = ["footprints": .string(matrix), "series": .string(series), "date_col": .string(invertDateCol.isEmpty ? "date" : invertDateCol), "non_negative": .bool(inversionNonNegative)]
        p.put("value_col", inversionValueCol); p.put("alpha", inversionAlpha); p.put("n_bootstrap", inversionBootstraps); p.put("seed", inversionSeed)
        if let w = Double(inversionWindowDays.trimmed) { p["window_days"] = .double(w); if let s = Double(inversionStepDays.trimmed) { p["step_days"] = .double(s) } }
        return p
    }
    func runSourceInversion() async {
        await rpc("source_inversion", sourceInversionParams()) { r in
            self.sourceInversionPath = r.s("path"); self.sourceInversionContributionsPath = r.s("contributions_path"); self.sourceInversionRollingPath = r.s("rolling_path")
            self.sourceInversionTable = r.table(); self.sourceInversionRollingTable = r.table("rolling_table"); self.sourceInversionSeries = r.series()
            self.sourceInversionIntercept = r.d("intercept"); self.sourceInversionAlpha = r.d("alpha"); self.sourceInversionR2 = r.d("r2"); self.sourceInversionRMSE = r.d("rmse")
            self.sourceInversionNObs = r.i("n_obs", 0); self.sourceInversionRegionsCount = r.i("n_regions", 0); self.sourceInversionTop = r.s("top_region", ""); self.sourceInversionTopShare = r.d("top_share")
        }
    }
    func receptorGridParams() -> [String: JSONValue]? {
        let tdumps = clusterTdumps.trimmed; guard !tdumps.isEmpty, let series = receptorSeries, !series.isEmpty else { return nil }
        var p: [String: JSONValue] = ["tdumps": .string(tdumps), "series": .string(series), "value_col": .string(receptorValueCol.isEmpty ? "value" : receptorValueCol),
                                      "date_col": .string(invertDateCol.isEmpty ? "date" : invertDateCol), "method": .string(receptorMethod), "grid_res": .double(receptorGridRes), "min_count": .int(receptorMinCount)]
        if trajMinHours > 0 { p["min_hours"] = .double(Double(trajMinHours)) }
        p.merge(physicsParams()) { _, n in n }; return p
    }
    func runTrajectoryFeatures() async {
        await rpc("trajectory_features", trajectoryFeaturesParams()) { r in
            self.trajectoryFeaturesTable = r.table(); self.trajectoryFeaturesPath = r.s("path"); self.trajectoryFeaturesRows = r.i("rows", 0); self.trajectoryFeaturesCount = r.i("features", 0)
        }
    }
    func runReceptorGrid() async {
        await rpc("receptor_grid", receptorGridParams()) { r in
            self.receptorGridTable = r.table(); self.receptorGridPath = r.s("path"); self.receptorGridMethodDone = r.s("method", "")
            self.receptorGridMatched = r.i("n_matched", 0); self.receptorGridCells = r.i("n_cells", 0)
        }
    }
    func runFootprintMatrix() async {
        await rpc("footprint_matrix", footprintMatrixParams()) { r in
            self.footprintTable = r.table(); self.footprintPath = r.s("path"); self.footprintTimes = r.i("times", 0); self.footprintRegions = r.strs("regions")
            if let p = self.footprintPath { self.inversionMatrix = p }
        }
    }

    func hysplitMissingParams() -> [String: JSONValue]? {
        guard let m = hysplitMetDir, !m.isEmpty, !hysplitFrom.isEmpty, !hysplitTo.isEmpty else { return nil }
        return ["met_dir": .string(m), "date_from": .string(hysplitFrom), "date_to": .string(hysplitTo), "hours_back": .int(hysplitHoursBack)]
    }
    func gdasFetchParams() -> [String: JSONValue]? {
        guard let m = hysplitMetDir, !m.isEmpty, !hysplitFrom.isEmpty, !hysplitTo.isEmpty else { return nil }
        return ["cache_dir": .string(m), "date_from": .string(hysplitFrom), "date_to": .string(hysplitTo), "on_missing": .string(gdasOnMissing)]
    }
    private func hysplitSiteRows() -> [[String: JSONValue]]? {
        let text = hysplitSiteList.trimmedLines; if text.isEmpty { return [] }
        var rows: [[String: JSONValue]] = [], names = Set<String>()
        for line in text.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces); if trimmed.isEmpty { continue }
            let parts = trimmed.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            guard parts.count == 3, !parts[0].isEmpty, let lat = Double(parts[1]), let lon = Double(parts[2]),
                  (-90.0...90.0).contains(lat), (-180.0...180.0).contains(lon), names.insert(parts[0]).inserted else { return nil }
            rows.append(["site": .string(parts[0]), "lat": .double(lat), "lon": .double(lon)])
        }
        return rows
    }
    private func hysplitHeightList() -> [Double]? {
        let text = hysplitHeights.trimmed; if text.isEmpty { return [] }
        var out: [Double] = []
        for part in text.split(separator: ",") { guard let v = Double(part.trimmingCharacters(in: .whitespaces)), v > 0 else { return nil }; out.append(v) }
        return out
    }
    func backTrajectoryParams() -> [String: JSONValue]? {
        guard let exe = hysplitExec, !exe.isEmpty, let metDir = hysplitMetDir, !metDir.isEmpty, !hysplitFrom.isEmpty, !hysplitTo.isEmpty,
              let sites = hysplitSiteRows(), let heights = hysplitHeightList() else { return nil }
        let diags: [JSONValue] = [(hysplitDiagPressure, "pressure"), (hysplitDiagRainfall, "rainfall"), (hysplitDiagBLH, "blh"),
                                  (hysplitDiagRH, "rh"), (hysplitDiagTemp, "temp")].compactMap { $0.0 ? .string($0.1) : nil }
        var p: [String: JSONValue] = ["met_dir": .string(metDir), "hysplit_exec": .string(exe), "date_from": .string(hysplitFrom), "date_to": .string(hysplitTo),
                                      "step_h": .int(max(1, hysplitStepH)), "height_m": .double(hysplitHeight), "hours_back": .int(hysplitHoursBack),
                                      "prefix": .string(trajPrefix.isEmpty ? "traj_" : trajPrefix), "physics": .bool(trajPhysics), "n_workers": .int(max(1, hysplitWorkers)), "diagnostics": .array(diags)]
        if sites.isEmpty { guard let lat = Double(hysplitLat), let lon = Double(hysplitLon) else { return nil }; p["lat"] = .double(lat); p["lon"] = .double(lon) }
        else { p["sites"] = .array(sites.map { .object($0) }) }
        if !heights.isEmpty { p["heights_m"] = .array(heights.map { .double($0) }) }
        p.put("work_dir", hysplitWorkDir); p.put("min_hours", hysplitMinHours)
        p.merge(physicsParams()) { _, n in n }; p.merge(horizonParams()) { _, n in n }; return p
    }
    func runHysplitMissing() async {
        await rpc("hysplit_missing", hysplitMissingParams()) { self.gdasMissing = $0.strs("missing"); self.gdasKnown = $0.b("known", true); self.gdasHave = $0.i("have", 0) }
    }
    func runGDASDownload() async { await rpc("gdas1_fetch", gdasFetchParams()) { _ in await self.runHysplitMissing() } }
    func runBackTrajectories() async {
        await rpc("back_trajectories", backTrajectoryParams()) { r in
            self.hysplitFeaturesTable = r.table(); self.hysplitFeaturesPath = r.s("path"); self.hysplitFeaturesRows = r.i("rows", 0)
            self.hysplitFeaturesCount = r.i("features", 0); self.hysplitSites = r.i("sites", 0); self.hysplitTdumps = r.i("tdumps", 0)
        }
    }

    // MARK: - PDP, Chronos interpretability & uncertainty

    func pdpParams() -> [String: JSONValue]? {
        guard let run = runArchive else { return nil }
        let chosen = pdpVariables.csvList
        var p: [String: JSONValue] = ["run": .string(run), "vars": .array((chosen.isEmpty ? covariateList : chosen).map { .string($0) }), "kind": .string(pdpKind)]
        if pdpKind == "ale" { p["bins"] = .int(pdpBins) } else { p["grid_points"] = .int(pdpGridPoints) }; return p
    }
    func runPDP() async { await rpc("pdp", pdpParams()) { self.pdpCurves = $0.list("curves", PDPCurve.init); self.pdpPath = $0.s("path") } }

    private func addChronosCommonParams(into p: inout [String: JSONValue]) {
        p.put("met_vars", covariateList); if chronosDevice != "auto" { p["device"] = .string(chronosDevice) }
        p.put("context_length", chronosContextLength); p.put("prediction_length", chronosPredictionLength); p.put("model_path", chronosModelPath)
    }
    func chronosPDPParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty else { return nil }
        var p: [String: JSONValue] = ["path": .string(path), "target": .string(fitSettings.target), "date_col": .string(tableDateColumn),
                                      "grid_points": .int(chronosPDPGrid), "n_anchors": .int(chronosPDPAnchors)]
        p.put("vars", chronosPDPVars.csvList); p.put("quantile_range", chronosPDPRange); p.put("horizon", chronosPDPHorizon); p.put("past_only", chronosPDPPastOnly.csvList)
        addChronosCommonParams(into: &p); return p
    }
    func runChronosPDP() async {
        await rpc("chronos_pdp", chronosPDPParams()) { r in
            self.chronosPDPPath = r.s("path"); self.chronosPDPTable = r.table(); self.chronosPDPCurves = r.list("curves", PDPCurve.init)
            self.chronosPDPVariablesDone = r.strs("variables"); self.chronosPDPRows = r.i("rows", 0); self.chronosPDPAnchorsUsed = r.i("n_anchors", 0)
        }
    }
    func chronosAttentionParams() -> [String: JSONValue]? {
        guard let path = tablePath, !fitSettings.target.isEmpty else { return nil }
        var p: [String: JSONValue] = ["path": .string(path), "target": .string(fitSettings.target), "date_col": .string(tableDateColumn)]
        p.put("anchor", attentionAnchor); p.put("horizon", attentionHorizon); p.put("past_only", attentionPastOnly.csvList)
        let layers = attentionLayers.trimmed; if !layers.isEmpty, layers.lowercased() != "all" { p["layers"] = .string(layers) }
        addChronosCommonParams(into: &p); return p
    }
    func runChronosAttention() async {
        await rpc("chronos_attention", chronosAttentionParams()) { r in
            self.attentionPath = r.s("path"); self.attentionTimePath = r.s("time_path"); self.attentionSummaryPath = r.s("summary_path")
            self.attentionGroupTable = r.table(); self.attentionGroups = r.list("groups", AttentionShare.init); self.attentionTimeSeries = r.series("time_series")
            self.attentionTargetShare = r.d("target_self_share"); self.attentionCovariateShare = r.d("covariate_share")
            self.attentionNLayers = r.i("n_layers", 0); self.attentionContextPatches = r.i("num_context_patches", 0)
            self.attentionOutputPatches = r.i("num_output_patches", 0); self.attentionAnchorUsed = r.s("anchor", "")
        }
    }

    var uncertaintyUnavailable: Bool { runArchiveBackend == FitSettings.worldModel }
    static func backend(ofArchive path: String) -> String? {
        let sidecar = (path as NSString).deletingPathExtension + ".meta.json"
        guard let data = FileManager.default.contents(atPath: sidecar), let md = try? JSONDecoder().decode(JSONValue.self, from: data) else { return nil }
        return md["config"]?.s("backend")
    }
    func uncertaintyParams() -> [String: JSONValue]? {
        guard let run = runArchive, !uncertaintyUnavailable else { return nil }
        var p: [String: JSONValue] = ["run": .string(run), "n_models": .int(uncertaintyModels), "n_samples": .int(samples), "backend": .string(uncertaintyBackend)]
        p.put("variables_resample", uncertaintyResample.csvList); p.put("seed", uncertaintySeed); p.put("n_cores", uncertaintyCores)
        let cfg = uncertaintyModelConfig.trimmed
        if !cfg.isEmpty, let data = cfg.data(using: .utf8), let parsed = try? JSONDecoder().decode(JSONValue.self, from: data), parsed.objectValue != nil { p["model_config"] = parsed }
        return p
    }
    func runUncertainty() async { await rpc("uncertainty", uncertaintyParams()) { self.uncertaintyText = $0.s("text", "") } }

    // MARK: - Methods

    func methodsInfo() -> [String: JSONValue] {
        let fit = normalisation?.fit ?? trained?.settings ?? fitSettings, engine = normalisation?.engine ?? effectiveEngine
        let draws = normalisation?.samples ?? samples, pool = normalisation == nil ? chosenPool : normalisation?.pool
        let chemistry = engine == "ox" || engine == "regime"
        let seen = engine == "dml" ? fit.predictors.filter { !["date_unix", "day_julian"].contains($0) } : (chemistry ? fit.covariates : fit.predictors)
        var ran: [String: JSONValue] = [:]
        if !chemistry, engine != "chronos" {
            var build: [String: JSONValue] = ["backend": .string(fit.backend), "covariates": .array(seen.map { .string($0) }),
                                              "split_method": .string(fit.split.method), "train_fraction": .double(fit.split.trainFraction),
                                              "seed": .int(fit.split.seed), "model_config": .object(fit.modelConfig), "args": .array([.null, .string(fit.target)])]
            if engine == "dml" || engine == "crossfit" { build["out_of_fold"] = .bool(true) }
            ran["build_model"] = .object(build)
        }
        var step: [String: JSONValue] = [:]
        if engine == "mc" { step["method"] = .string("mc"); step["n_samples"] = .int(draws) }
        if let pool { step["resample_rows"] = .int(pool.rows); step.put("resample_start", pool.start); step.put("resample_end", pool.end) }
        let integration: String? = normalisation == nil ? (effectiveIntegration == "auto" ? nil : effectiveIntegration) : normalisation?.integration
        let vars = normalisation?.variables ?? resampleList
        if chemistry {
            step["covariates"] = .array(seen.map { .string($0) }); step["variables_resample"] = .array(vars.map { .string($0) })
            step["n_samples"] = .int(draws); step["method"] = .string("dml"); step["backend"] = .string(fit.backend)
            if engine == "ox" {
                let no = normalisation == nil ? oxNOColumn : (normalisation?.oxNO ?? "")
                step["args"] = .array([.null, .string(normalisation?.oxO3 ?? oxO3Column), .string(normalisation?.oxNO2 ?? oxNO2Column), no.isEmpty ? .null : .string(no)])
                ran["normalise_ox_frame"] = .object(step)
            } else {
                step["args"] = .array([.null, .string(fit.target), .array((normalisation?.precursors ?? orderedPrecursors).map { .string($0) })])
                ran["normalise_regime_frame"] = .object(step)
            }
        } else if engine == "crossfit" {
            step["variables_resample"] = .array(vars.map { .string($0) }); step["n_samples"] = .int(draws); step["n_splits"] = .int(crossfitFolds)
            step["embargo"] = .int(24); step["backend"] = .string(fit.backend); step.put("method", integration); ran["crossfit_normalise"] = .object(step)
        } else if engine == "dml" {
            ran["dml_normalise_frame"] = .object(step)
        } else if engine == "chronos" {
            let method = normalisation?.chronosMethod ?? chronosMode, drawn = normalisation?.samples ?? chronosDraws
            step["args"] = .array([.null, .null, .array(vars.map { .string($0) }), .null, .int(drawn)]); step["method"] = .string(method); step["n_samples"] = .int(drawn)
            step.put("estimate", normalisation?.chronosEstimate ?? (method == "icn" ? chronosEstimate : nil)); ran["deweather"] = .object(step)
            ran["load_estimator"] = .object(["backend": .string("chronos"), "args": .array([.null, .string(fit.target), .array(fit.covariates.map { .string($0) }), .array(vars.map { .string($0) }), .string(chronosDevice)])])
        } else {
            let nv = normalisation?.variables ?? (resampleList.isEmpty ? fit.covariates : resampleList)
            step["variables_resample"] = .array(nv.map { .string($0) }); step["args"] = .array([.null, .null]); step.put("method", integration)
            ran["normalise"] = .object(step)
        }
        if !fit.isWorldModel && ["standard", "crossfit"].contains(engine) {
            let key = engine == "crossfit" ? "crossfit_normalise" : "normalise"
            if let strata = (normalisation == nil ? (normaliseStrata == 160 ? nil : normaliseStrata) : normalisation?.strata) { step["n_strata"] = .int(strata) }
            if let anchors = (normalisation == nil ? (normaliseAnchors == 24 ? nil : normaliseAnchors) : normalisation?.anchors) { step["n_anchors"] = .int(anchors) }
            ran[key] = .object(step)
        }
        var out: [String: JSONValue] = ["version": .string(self.info?.version ?? ""), "target": .string(engine == "ox" ? (normalisation?.oxO3 ?? oxO3Column) : fit.target), "ran": .object(ran)]
        if !chemistry, engine != "dml", engine != "chronos", trained?.settings == fit, let t = statistic("testing"), let r2 = t.r2, let rmse = t.rmse, let rows = t.rows {
            out["test"] = .object(["r2": .double(r2), "rmse": .double(rmse), "n": .int(rows)])
        }
        if let table {
            out["rows"] = .int(table.rows)
            if let s = table.start { out["start"] = .string(String(s.prefix(10))) }
            if let e = table.end { out["end"] = .string(String(e.prefix(10))) }
            if table.step.count == 2 { out["step"] = .string(table.step[0]); out["step_zh"] = .string(table.step[1]) }
        }
        return out
    }
    func buildMethods() async { await rpc("methods", ["info": .object(methodsInfo()), "lang": .string(language.rawValue)]) { self.methodsText = $0.s("text", "") } }

    // MARK: - Plumbing

    private func rpc(_ method: String, _ params: [String: JSONValue]?, _ apply: @escaping @MainActor (JSONValue) async throws -> Void) async {
        guard let params else { return }
        await perform { try await apply(try await self.call(method, params)) }
    }
    func callBridge(_ method: String, _ params: [String: JSONValue] = [:]) async throws -> JSONValue {
        try await call(method, params)
    }
    private func call(_ method: String, _ params: [String: JSONValue] = [:], onEvent: (@Sendable (JSONValue) -> Void)? = nil) async throws -> JSONValue {
        guard let client else { throw BridgeError.notStarted }
        return try await client.call(method, params, onEvent: onEvent)
    }
    private func perform(_ body: @escaping @MainActor () async throws -> Void) async {
        errorText = nil; do { try await body() } catch { errorText = error.localizedDescription }
    }
}

// MARK: - Workspace navigation (1:1 parity with cume: 5 primary workspaces + Jobs & Settings)

/// Top-level sidebar destination. Keeps `Panel` as the fine-grained route for shortcuts,
/// Command Palette, deep links and snapshots, while the sidebar shows 5 calm workspaces
/// instead of 21 flat rows — eliminating duplication with the top workspace tab bar.
enum Workspace: String, CaseIterable, Identifiable, Hashable, Sendable {
    case overview, data, workbench, advanced, deliver, jobs, settings

    var id: String { rawValue }
    static let primary: [Workspace] = [.overview, .data, .workbench, .advanced, .deliver]
    static let utility: [Workspace] = [.jobs, .settings]

    var symbol: String {
        switch self {
        case .overview: "rectangle.3.group"
        case .data: "tablecells"
        case .workbench: "slider.horizontal.below.square.and.square.filled"
        case .advanced: "circle.hexagongrid"
        case .deliver: "doc.richtext"
        case .jobs: "list.bullet.rectangle"
        case .settings: "gearshape"
        }
    }

    func title(_ L: Language) -> String {
        switch self {
        case .overview: L.text("Overview", "概览")
        case .data: L.text("Data", "数据")
        case .workbench: L.text("Workbench", "建模工作台")
        case .advanced: L.text("Extended models", "扩展模型")
        case .deliver: L.text("Report & methods", "报告与方法")
        case .jobs: L.text("Jobs", "任务")
        case .settings: L.text("Settings", "设置")
        }
    }

    var panels: [Panel] {
        switch self {
        case .overview: [.overview]
        case .data: [.data, .polar, .dataStudio]
        case .workbench: [.model, .normalise, .decompose, .trend, .events, .rolling, .pdp, .uncertainty]
        case .advanced: [.worldModel, .scm, .network, .transport, .benchmark]
        case .deliver: [.report, .methods]
        case .jobs: [.jobs]
        case .settings: [.settings]
        }
    }

    var defaultPanel: Panel { panels[0] }
}

extension Panel {
    var workspace: Workspace {
        switch self {
        case .overview: .overview
        case .data, .polar, .dataStudio: .data
        case .model, .normalise, .decompose, .trend, .events, .rolling, .pdp, .uncertainty: .workbench
        case .worldModel, .scm, .network, .transport, .benchmark: .advanced
        case .report, .methods, .assistant: .deliver
        case .jobs: .jobs
        case .settings: .settings
        }
    }
}

// MARK: - Workbench HCI pipeline & keyboard helpers

enum PipelineStepState: Equatable, Sendable { case idle, running, done, stale }

extension AppModel {
    static let pipelinePanels: [Panel] = [.data, .model, .normalise, .decompose, .trend, .events, .worldModel, .rolling, .pdp, .uncertainty]
    static let splitPanels: Set<Panel> = [.data, .model, .normalise, .decompose, .trend, .events, .worldModel, .rolling, .pdp, .uncertainty]

    var activeWorkspace: Workspace { (panel ?? .overview).workspace }

    func selectWorkspace(_ workspace: Workspace) {
        if let cur = panel { lastPanelByWorkspace[cur.workspace] = cur }
        if workspace == activeWorkspace { return }
        let target = lastPanelByWorkspace[workspace] ?? workspace.defaultPanel
        panel = workspace.panels.contains(target) ? target : workspace.defaultPanel
    }

    func workspaceState(for workspace: Workspace) -> PipelineStepState {
        let states = workspace.panels.map { stepState(for: $0) }
        if states.contains(.running) { return .running }
        if states.contains(.stale) { return .stale }
        if states.contains(.done) { return .done }
        return .idle
    }

    var activePanelSupportsSplit: Bool { Self.splitPanels.contains(panel ?? .overview) }

    func stepState(for step: Panel) -> PipelineStepState {
        if busy, let j = job {
            let lbl = j.label.lowercased()
            let match: Bool = switch step {
            case .model: lbl.contains("train") || lbl == "cv"
            case .normalise: lbl.contains("normalise") || lbl.contains("deweather") || lbl.contains("diagnose") || lbl.contains("audit")
            case .decompose: lbl.contains("decompose")
            case .trend: lbl.contains("trend")
            case .events: lbl.contains("event")
            case .worldModel: lbl.contains("world")
            case .rolling: lbl.contains("rolling") || lbl.contains("multiscale")
            case .pdp: lbl.contains("pdp") || lbl.contains("attention")
            case .uncertainty: lbl.contains("uncertainty")
            default: false
            }
            if match { return .running }
        }
        switch step {
        case .data: return table != nil ? .done : .idle
        case .model:
            if trained != nil { return modelIsStale ? .stale : .done }
            return (completed.contains("train") || completed.contains("world-model") || normalisation?.engine == "dml") ? .done : .idle
        case .normalise:
            if series != nil || completed.contains("normalise") || completed.contains("world-model") {
                return seriesIsFromEarlierModel ? .stale : .done
            }
            return .idle
        case .decompose: return (decompositionSeries != nil || completed.contains("decompose")) ? .done : .idle
        case .trend: return (trendResult != nil || !trendText.isEmpty || completed.contains("trend")) ? .done : .idle
        case .events: return (eventsTable != nil || completed.contains("events")) ? .done : .idle
        case .worldModel: return (worldModelPath != nil || completed.contains("world-model")) ? .done : .idle
        case .rolling: return (rollingSeries != nil || multiscaleSeries != nil || completed.contains("rolling")) ? .done : .idle
        case .pdp: return (!pdpCurves.isEmpty || !chronosPDPCurves.isEmpty || completed.contains("pdp")) ? .done : .idle
        case .uncertainty: return (!uncertaintyText.isEmpty || completed.contains("uncertainty")) ? .done : .idle
        case .methods: return !methodsText.isEmpty ? .done : .idle
        default: return .idle
        }
    }

    var coreCompletedCount: Int {
        let core: [Panel] = [.data, .model, .normalise, .decompose, .trend, .events, .methods]
        return core.filter { let s = stepState(for: $0); return s == .done || s == .stale }.count
    }

    var suggestedNextPanel: Panel? {
        guard table != nil else { return .data }
        if stepState(for: .model) == .idle { return .model }
        if stepState(for: .normalise) == .idle || stepState(for: .normalise) == .stale { return .normalise }
        if stepState(for: .decompose) == .idle { return .decompose }
        if stepState(for: .trend) == .idle { return .trend }
        if stepState(for: .events) == .idle { return .events }
        if stepState(for: .methods) == .idle { return .methods }
        return nil
    }

    func stepWorkflow(by delta: Int) {
        let list = Self.pipelinePanels
        let cur = panel ?? .overview
        if let idx = list.firstIndex(of: cur) {
            let next = (idx + delta + list.count) % list.count
            panel = list[next]
        } else {
            panel = delta >= 0 ? list.first : list.last
        }
    }

    var currentPanelRunInfo: (title: String, enabled: Bool)? {
        let L = language
        switch panel ?? .overview {
        case .model: return (L.text("Train model", "训练模型"), canFit)
        case .normalise: return (L.text("Normalise", "运行归一化"), canNormalise)
        case .decompose: return (L.text("Decompose", "开始分解"), canDecompose)
        case .trend: return (L.text("Run trend test", "运行趋势检验"), series != nil && !busy)
        case .events:
            let ready = eventsMethod == "jepa" ? (tablePath != nil && !target.isEmpty && !covariateList.isEmpty) : normalisedPath != nil
            return (L.text("Find events", "查找事件"), ready && !busy)
        case .worldModel: return (L.text("Fit world model", "拟合世界模型"), canFit)
        case .rolling: return (L.text("Run rolling", "运行滚动归一化"), runArchive != nil && !busy)
        case .pdp: return (pdpKind == "ale" ? L.text("Compute ALE", "计算 ALE") : L.text("Compute PDP", "计算部分依赖"), runArchive != nil && !busy)
        case .uncertainty: return (L.text("Decompose uncertainty", "分解不确定性"), runArchive != nil && !uncertaintyUnavailable && !busy)
        case .methods: return (L.text("Write Methods", "生成方法学"), !busy)
        default: return nil
        }
    }

    func runCurrentPanel() async {
        endEditing()
        switch panel ?? .overview {
        case .model: if canFit { await runTrain() }
        case .normalise: if canNormalise { await runNormalise() }
        case .decompose: if canDecompose { await runDecompose() }
        case .trend: if series != nil && !busy { await runTrend() }
        case .events:
            let ready = eventsMethod == "jepa" ? (tablePath != nil && !target.isEmpty && !covariateList.isEmpty) : normalisedPath != nil
            if ready && !busy { await runEvents() }
        case .worldModel: if canFit { await runWorldModel() }
        case .rolling: if runArchive != nil && !busy { await runRolling() }
        case .pdp: if runArchive != nil && !busy { await runPDP() }
        case .uncertainty: if runArchive != nil && !uncertaintyUnavailable && !busy { await runUncertainty() }
        case .methods: if !busy { await buildMethods() }
        default: break
        }
    }
}

/// Append a diagnostic line to `~/.normet/native-launch.log`.
func trace(_ text: String) {
    let url = URL(fileURLWithPath: NSHomeDirectory() + "/.normet/native-launch.log"), line = text + "\n"
    if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(Data(line.utf8)); try? h.close() }
    else { try? line.write(to: url, atomically: true, encoding: .utf8) }
}
